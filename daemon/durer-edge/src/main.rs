#![forbid(unsafe_code)]

use std::io;
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use durer_edge::{EdgeConfig, EdgeState, run_mcp_stdio, serve_http};

#[derive(Debug, Parser)]
#[command(
    name = "durer-edge",
    about = "Native Rust MCP & OpenAI Edge gateway for Durer"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Serve Streamable HTTP MCP + pinned OpenAI endpoints
    Http {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8420)]
        port: u16,
        #[arg(long)]
        allow_non_loopback: bool,
        #[arg(long)]
        upstream_url: Option<String>,
        #[arg(long)]
        upstream_api_key: Option<String>,
        #[arg(long)]
        commitd_socket: Option<PathBuf>,
        #[arg(long)]
        pinned_model: Option<String>,
    },
    /// Serve newline-delimited MCP JSON-RPC 2.0 over stdin/stdout
    Stdio {
        #[arg(long)]
        upstream_url: Option<String>,
        #[arg(long)]
        commitd_socket: Option<PathBuf>,
    },
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_writer(io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let res = match cli.command {
        Commands::Http {
            host,
            port,
            allow_non_loopback,
            upstream_url,
            upstream_api_key,
            commitd_socket,
            pinned_model,
        } => {
            let cfg = EdgeConfig {
                host,
                port,
                allow_non_loopback,
                upstream_url,
                upstream_api_key,
                commitd_socket,
                pinned_model,
                ..EdgeConfig::default()
            };
            serve_http(cfg).await
        }
        Commands::Stdio {
            upstream_url,
            commitd_socket,
        } => {
            let cfg = EdgeConfig {
                upstream_url,
                commitd_socket,
                ..EdgeConfig::default()
            };
            match EdgeState::new(cfg) {
                Ok(state) => {
                    let stdin = io::stdin();
                    let stdout = io::stdout();
                    run_mcp_stdio(stdin.lock(), stdout.lock(), &state)
                }
                Err(e) => Err(e),
            }
        }
    };

    if let Err(err) = res {
        eprintln!("durer-edge error: {err}");
        std::process::exit(1);
    }
}
