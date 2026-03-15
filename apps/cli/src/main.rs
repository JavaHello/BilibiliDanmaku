use std::path::PathBuf;

use anyhow::{Context, Result};
use bili_core::{
    db::{insert_message, list_messages, open_database, recent_messages, search_messages},
    models::MessageFilter,
    semantic::{ClusterAnalysisConfig, analyze_clusters},
};
use bili_live::{record_live, resolve_room};
use clap::{Args, Parser, Subcommand};
use reqwest::header::{HeaderMap, HeaderValue, REFERER, USER_AGENT};
use tracing_subscriber::{EnvFilter, fmt};

#[derive(Parser, Debug)]
#[command(name = "bili_cli")]
#[command(about = "Record bilibili live danmaku and query history")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    Record(RecordArgs),
    Search(SearchArgs),
    Recent(RecentArgs),
    Cluster(ClusterArgs),
}

#[derive(Args, Debug)]
struct RecordArgs {
    #[arg(long)]
    room_id: i64,
    #[arg(long, default_value = "danmaku.db")]
    db: PathBuf,
    #[arg(long, default_value_t = false)]
    print: bool,
}

#[derive(Args, Debug)]
struct SearchArgs {
    query: String,
    #[arg(long, default_value = "danmaku.db")]
    db: PathBuf,
    #[arg(long)]
    room_id: Option<i64>,
    #[arg(long)]
    username: Option<String>,
    #[arg(long)]
    exclude_keywords: Option<String>,
    #[arg(long, default_value_t = 20)]
    limit: usize,
}

#[derive(Args, Debug)]
struct RecentArgs {
    #[arg(long, default_value = "danmaku.db")]
    db: PathBuf,
    #[arg(long)]
    room_id: Option<i64>,
    #[arg(long, default_value_t = 20)]
    limit: usize,
}

#[derive(Args, Debug)]
struct ClusterArgs {
    #[arg(long, default_value = "danmaku.db")]
    db: PathBuf,
    #[arg(long)]
    room_id: Option<i64>,
    #[arg(long)]
    query: Option<String>,
    #[arg(long)]
    exclude_keywords: Option<String>,
    #[arg(long)]
    start_ts: Option<i64>,
    #[arg(long)]
    end_ts: Option<i64>,
    #[arg(long, default_value_t = 500)]
    limit: usize,
    #[arg(long)]
    tokenizer: PathBuf,
    #[arg(long)]
    model: PathBuf,
    #[arg(long, default_value_t = 8)]
    k: usize,
    #[arg(long, default_value_t = 32)]
    max_len: usize,
    #[arg(long, default_value_t = 3)]
    samples: usize,
}

#[tokio::main]
async fn main() -> Result<()> {
    init_tracing();

    let cli = Cli::parse();
    match cli.command {
        Command::Record(args) => run_record(args).await,
        Command::Search(args) => run_search(args),
        Command::Recent(args) => run_recent(args),
        Command::Cluster(args) => run_cluster(args),
    }
}

async fn run_record(args: RecordArgs) -> Result<()> {
    let conn = open_database(&args.db)?;
    let client = build_http_client()?;
    let room = resolve_room(&client, args.room_id)
        .await
        .with_context(|| format!("failed to resolve room {}", args.room_id))?;

    eprintln!(
        "recording room {} (real room {}) into {}",
        room.display_room_id,
        room.real_room_id,
        args.db.display()
    );

    record_live(room, |message| {
        if args.print {
            println!(
                "[{}] room={} {}: {}",
                message.sent_at, message.room_id, message.username, message.content
            );
        }
        insert_message(&conn, &message)
    })
    .await
}

fn run_search(args: SearchArgs) -> Result<()> {
    let conn = open_database(&args.db)?;
    let rows = search_messages(
        &conn,
        &args.query,
        args.room_id,
        args.username.as_deref(),
        args.limit,
    )?;

    for row in rows.into_iter().filter(|row| {
        !args
            .exclude_keywords
            .as_deref()
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .any(|keyword| row.content.contains(keyword))
    }) {
        println!(
            "#{:<6} room={:<8} real_room={:<8} ts={} user={} rank={:.3} {}",
            row.id, row.room_id, row.real_room_id, row.sent_at, row.username, row.rank, row.content
        );
    }
    Ok(())
}

fn run_recent(args: RecentArgs) -> Result<()> {
    let conn = open_database(&args.db)?;
    let rows = recent_messages(&conn, args.room_id, args.limit)?;
    for row in rows {
        println!(
            "#{:<6} room={:<8} real_room={:<8} ts={} user={} {}",
            row.id, row.room_id, row.real_room_id, row.sent_at, row.username, row.content
        );
    }
    Ok(())
}

fn run_cluster(args: ClusterArgs) -> Result<()> {
    let conn = open_database(&args.db)?;
    let rows = list_messages(
        &conn,
        &MessageFilter {
            room_id: args.room_id,
            query: args.query,
            exclude_keywords: args.exclude_keywords,
            start_ts: args.start_ts,
            end_ts: args.end_ts,
            limit: Some(args.limit),
            ..MessageFilter::default()
        },
    )?;

    let result = analyze_clusters(
        &conn,
        &rows,
        &ClusterAnalysisConfig {
            tokenizer_path: args.tokenizer.display().to_string(),
            model_path: args.model.display().to_string(),
            cluster_count: args.k,
            max_length: args.max_len,
            sample_limit: args.samples,
        },
    )?;

    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn build_http_client() -> Result<reqwest::Client> {
    let mut headers = HeaderMap::new();
    headers.insert(
        USER_AGENT,
        HeaderValue::from_static("Mozilla/5.0 bili_cli/0.1"),
    );
    headers.insert(
        REFERER,
        HeaderValue::from_static("https://live.bilibili.com/"),
    );

    reqwest::Client::builder()
        .default_headers(headers)
        .build()
        .context("failed to build reqwest client")
}

fn init_tracing() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("bili_cli=info"));
    let _ = fmt().with_env_filter(filter).try_init();
}
