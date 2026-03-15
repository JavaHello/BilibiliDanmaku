use std::{convert::Infallible, net::SocketAddr, path::PathBuf, time::Duration};

use anyhow::Result;
use axum::{
    Json, Router,
    extract::{Query, State},
    response::{
        IntoResponse,
        sse::{Event, KeepAlive, Sse},
    },
    routing::get,
};
use bili_core::{
    analysis, db,
    models::{
        AnalysisOverview, MessageFilter, QuestionInsight, RealtimeAnalysisFrame,
        SentimentBreakdown, TimelineBucket,
    },
};
use futures_util::stream::unfold;
use serde::Deserialize;
use tower_http::cors::{Any, CorsLayer};

#[derive(Clone)]
pub struct AppState {
    pub db_path: PathBuf,
}

pub async fn serve(addr: SocketAddr, db_path: PathBuf) -> Result<()> {
    let app = router(AppState { db_path });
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
    Ok(Json(analysis::timeline(
        &rows,
        query.bucket_secs.unwrap_or(300),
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

async fn overview(
    State(state): State<AppState>,
    Query(query): Query<AnalysisQuery>,
) -> Result<Json<AnalysisOverview>, ApiError> {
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
    Ok(Json(analysis::build_overview(
        &rows,
        40,
        query.bucket_secs.unwrap_or(300),
    )))
}

async fn top_questions(
    State(state): State<AppState>,
    Query(query): Query<AnalysisQuery>,
) -> Result<Json<Vec<QuestionInsight>>, ApiError> {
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
    Ok(Json(analysis::top_questions(&rows, limit)))
}

async fn sentiment(
    State(state): State<AppState>,
    Query(query): Query<AnalysisQuery>,
) -> Result<Json<SentimentBreakdown>, ApiError> {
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
    Ok(Json(analysis::sentiment_breakdown(&rows)))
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
        overview: analysis::build_overview(&rows, 40, query.bucket_secs.unwrap_or(300)),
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
