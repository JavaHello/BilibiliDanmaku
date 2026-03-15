use std::{convert::Infallible, net::SocketAddr, path::PathBuf, time::Duration};

use anyhow::Result;
use axum::{
    Json, Router,
    extract::{Query, State},
    response::{
        IntoResponse,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use bili_core::{
    analysis, db,
    model_hub::{DownloadModelRequest, download_model_bundle, list_local_models},
    models::{
        AnalysisOverview, ClusterOverview, LocalModelEntry, MessageFilter, QuestionInsight,
        RealtimeAnalysisFrame, SentimentBreakdown, TagConfig, TimelineBucket,
    },
    semantic::{ClusterAnalysisConfig, analyze_clusters_with_tags},
    tag_config::{ensure_tag_config, read_tag_config, write_tag_config},
};
use futures_util::stream::unfold;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue, USER_AGENT};
use serde::Deserialize;
use tower_http::cors::{Any, CorsLayer};

#[derive(Clone)]
pub struct AppState {
    pub db_path: PathBuf,
    pub model_dir: PathBuf,
    pub tag_config_path: PathBuf,
    pub http_client: reqwest::Client,
}

pub async fn serve(
    addr: SocketAddr,
    db_path: PathBuf,
    model_dir: PathBuf,
    tag_config_path: PathBuf,
) -> Result<()> {
    ensure_tag_config(&tag_config_path)?;
    let app = router(AppState {
        db_path,
        model_dir,
        tag_config_path,
        http_client: build_http_client()?,
    });
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/api/health", get(health))
        .route("/api/messages", get(messages))
        .route("/api/messages/timeline", get(timeline))
        .route("/api/analysis/overview", get(overview))
        .route("/api/analysis/questions/top", get(top_questions))
        .route("/api/analysis/sentiment", get(sentiment))
        .route("/api/analysis/clusters", get(clusters))
        .route("/api/models", get(models))
        .route("/api/models/download", post(download_model))
        .route("/api/config/tags", get(get_tag_config).put(update_tag_config))
        .route("/api/analysis/stream", get(realtime_stream))
        .layer(
            CorsLayer::new()
                .allow_methods(Any)
                .allow_headers(Any)
                .allow_origin(Any),
        )
        .with_state(state)
}

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "ok": true }))
}

async fn messages(
    State(state): State<AppState>,
    Query(filter): Query<MessageFilter>,
) -> Result<Json<Vec<bili_core::models::MessageRecord>>, ApiError> {
    let conn = db::open_database(&state.db_path).map_err(ApiError::internal)?;
    let rows = db::list_messages(&conn, &filter).map_err(ApiError::internal)?;
    Ok(Json(rows))
}

#[derive(Debug, Deserialize)]
struct TimelineQuery {
    room_id: Option<i64>,
    start_ts: Option<i64>,
    end_ts: Option<i64>,
    bucket_secs: Option<i64>,
    limit: Option<usize>,
}

async fn timeline(
    State(state): State<AppState>,
    Query(query): Query<TimelineQuery>,
) -> Result<Json<Vec<TimelineBucket>>, ApiError> {
    let tag_config = load_tag_config(&state).map_err(ApiError::internal)?;
    let conn = db::open_database(&state.db_path).map_err(ApiError::internal)?;
    let rows = db::list_messages(
        &conn,
        &MessageFilter {
            room_id: query.room_id,
            start_ts: query.start_ts,
            end_ts: query.end_ts,
            limit: query.limit.or(Some(2_000)),
            ..MessageFilter::default()
        },
    )
    .map_err(ApiError::internal)?;
    Ok(Json(analysis::timeline_with_config(
        &rows,
        query.bucket_secs.unwrap_or(300),
        &tag_config,
    )))
}

#[derive(Debug, Deserialize, Clone)]
struct AnalysisQuery {
    room_id: Option<i64>,
    query: Option<String>,
    exclude_keywords: Option<String>,
    start_ts: Option<i64>,
    end_ts: Option<i64>,
    limit: Option<usize>,
    bucket_secs: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct ClusterQuery {
    room_id: Option<i64>,
    query: Option<String>,
    exclude_keywords: Option<String>,
    start_ts: Option<i64>,
    end_ts: Option<i64>,
    limit: Option<usize>,
    tokenizer_path: String,
    model_path: String,
    k: Option<usize>,
    max_len: Option<usize>,
    samples: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct DownloadModelPayload {
    repo_id: String,
    revision: Option<String>,
    model_file: String,
    tokenizer_file: String,
}

async fn overview(
    State(state): State<AppState>,
    Query(query): Query<AnalysisQuery>,
) -> Result<Json<AnalysisOverview>, ApiError> {
    let tag_config = load_tag_config(&state).map_err(ApiError::internal)?;
    let conn = db::open_database(&state.db_path).map_err(ApiError::internal)?;
    let rows = db::list_messages(
        &conn,
        &MessageFilter {
            room_id: query.room_id,
            query: query.query.clone(),
            exclude_keywords: query.exclude_keywords.clone(),
            start_ts: query.start_ts,
            end_ts: query.end_ts,
            limit: query.limit.or(Some(5_000)),
            ..MessageFilter::default()
        },
    )
    .map_err(ApiError::internal)?;
    Ok(Json(analysis::build_overview_with_config(
        &rows,
        40,
        query.bucket_secs.unwrap_or(300),
        &tag_config,
    )))
}

async fn top_questions(
    State(state): State<AppState>,
    Query(query): Query<AnalysisQuery>,
) -> Result<Json<Vec<QuestionInsight>>, ApiError> {
    let tag_config = load_tag_config(&state).map_err(ApiError::internal)?;
    let conn = db::open_database(&state.db_path).map_err(ApiError::internal)?;
    let rows = db::list_messages(
        &conn,
        &MessageFilter {
            room_id: query.room_id,
            query: query.query.clone(),
            exclude_keywords: query.exclude_keywords.clone(),
            start_ts: query.start_ts,
            end_ts: query.end_ts,
            limit: query.limit.or(Some(5_000)),
            ..MessageFilter::default()
        },
    )
    .map_err(ApiError::internal)?;
    let limit = query.limit.unwrap_or(40).min(40);
    Ok(Json(analysis::top_questions_with_config(
        &rows, limit, &tag_config,
    )))
}

async fn sentiment(
    State(state): State<AppState>,
    Query(query): Query<AnalysisQuery>,
) -> Result<Json<SentimentBreakdown>, ApiError> {
    let tag_config = load_tag_config(&state).map_err(ApiError::internal)?;
    let conn = db::open_database(&state.db_path).map_err(ApiError::internal)?;
    let rows = db::list_messages(
        &conn,
        &MessageFilter {
            room_id: query.room_id,
            query: query.query.clone(),
            exclude_keywords: query.exclude_keywords.clone(),
            start_ts: query.start_ts,
            end_ts: query.end_ts,
            limit: query.limit.or(Some(5_000)),
            ..MessageFilter::default()
        },
    )
    .map_err(ApiError::internal)?;
    Ok(Json(analysis::sentiment_breakdown_with_config(
        &rows,
        &tag_config,
    )))
}

async fn clusters(
    State(state): State<AppState>,
    Query(query): Query<ClusterQuery>,
) -> Result<Json<ClusterOverview>, ApiError> {
    let tag_config = load_tag_config(&state).map_err(ApiError::internal)?;
    let conn = db::open_database(&state.db_path).map_err(ApiError::internal)?;
    let rows = db::list_messages(
        &conn,
        &MessageFilter {
            room_id: query.room_id,
            query: query.query,
            exclude_keywords: query.exclude_keywords,
            start_ts: query.start_ts,
            end_ts: query.end_ts,
            limit: query.limit.or(Some(500)),
            ..MessageFilter::default()
        },
    )
    .map_err(ApiError::internal)?;

    let result = analyze_clusters_with_tags(
        &rows,
        &ClusterAnalysisConfig {
            tokenizer_path: query.tokenizer_path,
            model_path: query.model_path,
            cluster_count: query.k.unwrap_or(8),
            max_length: query.max_len.unwrap_or(32),
            sample_limit: query.samples.unwrap_or(3),
        },
        &tag_config,
    )
    .map_err(ApiError::internal)?;

    Ok(Json(result))
}

async fn models(State(state): State<AppState>) -> Result<Json<Vec<LocalModelEntry>>, ApiError> {
    let items = list_local_models(&state.model_dir).map_err(ApiError::internal)?;
    Ok(Json(items))
}

async fn download_model(
    State(state): State<AppState>,
    Json(payload): Json<DownloadModelPayload>,
) -> Result<Json<LocalModelEntry>, ApiError> {
    let item = download_model_bundle(
        &state.http_client,
        &state.model_dir,
        &DownloadModelRequest {
            repo_id: payload.repo_id,
            revision: payload.revision.unwrap_or_else(|| "main".to_string()),
            model_file: payload.model_file,
            tokenizer_file: payload.tokenizer_file,
        },
    )
    .await
    .map_err(ApiError::internal)?;
    Ok(Json(item))
}

async fn get_tag_config(State(state): State<AppState>) -> Result<Json<TagConfig>, ApiError> {
    let config = load_tag_config(&state).map_err(ApiError::internal)?;
    Ok(Json(config))
}

async fn update_tag_config(
    State(state): State<AppState>,
    Json(payload): Json<TagConfig>,
) -> Result<Json<TagConfig>, ApiError> {
    write_tag_config(&state.tag_config_path, &payload).map_err(ApiError::internal)?;
    Ok(Json(payload))
}

#[derive(Debug, Clone, Deserialize)]
struct RealtimeQuery {
    room_id: Option<i64>,
    query: Option<String>,
    exclude_keywords: Option<String>,
    bucket_secs: Option<i64>,
    window_secs: Option<i64>,
    interval_secs: Option<u64>,
    limit: Option<usize>,
}

async fn realtime_stream(
    State(state): State<AppState>,
    Query(query): Query<RealtimeQuery>,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    let stream = unfold(
        (state, query, true),
        |(state, query, immediate)| async move {
            if !immediate {
                tokio::time::sleep(Duration::from_secs(query.interval_secs.unwrap_or(5).max(1)))
                    .await;
            }

            let payload = build_realtime_frame(&state, &query)
                .and_then(|frame| serde_json::to_string(&frame).map_err(anyhow::Error::from))
                .map(|json| Event::default().event("analysis").data(json))
                .unwrap_or_else(|err| Event::default().event("error").data(err.to_string()));

            Some((Ok(payload), (state, query, false)))
        },
    );

    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

fn build_realtime_frame(state: &AppState, query: &RealtimeQuery) -> Result<RealtimeAnalysisFrame> {
    let tag_config = load_tag_config(state)?;
    let conn = db::open_database(&state.db_path)?;
    let now = now_ts_ms();
    let window_secs = query.window_secs.unwrap_or(300).max(30);
    let window_start = now - window_secs * 1000;
    let rows = db::list_messages(
        &conn,
        &MessageFilter {
            room_id: query.room_id,
            query: query.query.clone(),
            exclude_keywords: query.exclude_keywords.clone(),
            start_ts: Some(window_start),
            end_ts: Some(now),
            limit: query.limit.or(Some(5_000)),
            ..MessageFilter::default()
        },
    )?;

    Ok(RealtimeAnalysisFrame {
        generated_at: now,
        window_start,
        window_end: now,
        overview: analysis::build_overview_with_config(
            &rows,
            40,
            query.bucket_secs.unwrap_or(300),
            &tag_config,
        ),
    })
}

pub struct ApiError {
    message: String,
    status: axum::http::StatusCode,
}

impl ApiError {
    fn internal(err: anyhow::Error) -> Self {
        Self {
            message: err.to_string(),
            status: axum::http::StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> axum::response::Response {
        (
            self.status,
            Json(serde_json::json!({
                "error": self.message,
            })),
        )
            .into_response()
    }
}

fn now_ts_ms() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};

    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

fn build_http_client() -> Result<reqwest::Client> {
    let mut headers = HeaderMap::new();
    headers.insert(USER_AGENT, HeaderValue::from_static("bili_server/0.1"));
    if let Ok(token) = std::env::var("HUGGINGFACE_TOKEN").or_else(|_| std::env::var("HF_TOKEN")) {
        let value = HeaderValue::from_str(&format!("Bearer {token}"))?;
        headers.insert(AUTHORIZATION, value);
    }

    Ok(reqwest::Client::builder().default_headers(headers).build()?)
}

fn load_tag_config(state: &AppState) -> Result<TagConfig> {
    read_tag_config(&state.tag_config_path)
}
