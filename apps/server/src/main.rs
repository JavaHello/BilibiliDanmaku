use std::{net::SocketAddr, path::PathBuf};

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::{EnvFilter, fmt};

mod api;

#[derive(Parser, Debug)]
#[command(name = "bili_server")]
#[command(about = "Serve bilibili danmaku analysis APIs")]
struct Cli {
    #[arg(long, default_value = "127.0.0.1:3000")]
    addr: SocketAddr,
    #[arg(long, default_value = "danmaku.db")]
    db: PathBuf,
    #[arg(long, default_value = "models")]
    model_dir: PathBuf,
    #[arg(long, default_value = "tag-config.json")]
    tag_config: PathBuf,
}

#[tokio::main]
async fn main() -> Result<()> {
    init_tracing();
    let cli = Cli::parse();
    tracing::info!("serving api on {}", cli.addr);
    api::serve(cli.addr, cli.db, cli.model_dir, cli.tag_config).await
}

fn init_tracing() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("bili_server=info"));
    let _ = fmt().with_env_filter(filter).try_init();
}
