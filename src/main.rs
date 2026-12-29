mod agent;
mod api;
mod config;
mod error;
mod inference;
mod state;
mod tools;

use config::Config;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    match dotenv::dotenv() {
        Ok(_) => {}
        Err(error) if error.not_found() => {}
        Err(dotenv::Error::LineParse(_, _)) => {
            anyhow::bail!(
                "syntaxe invalide dans .env. Entourez de guillemets les valeurs qui contiennent des espaces."
            );
        }
        Err(error) => return Err(anyhow::Error::new(error).context("lecture de .env")),
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let config = Config::from_env()?;
    tracing::info!(backend=?config.backend,"local inference engine");
    let settings = config.clone();
    let agent = tokio::task::spawn_blocking(move || agent::build(&settings)).await??;
    // Render the same preamble and tool schema as /chat before binding.
    #[cfg(feature = "candle")]
    if matches!(config.backend, config::Backend::Candle { .. }) {
        inference::WARMUP
            .scope((), async { agent.prompt(".").await })
            .await?;
    }
    let state = state::AppState::new(agent);

    let listener = tokio::net::TcpListener::bind(&config.bind_address).await?;
    tracing::info!(
        "rig-agent-api listening on http://{}",
        listener.local_addr()?
    );

    axum::serve(listener, api::router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    tracing::info!("server stopped");
    Ok(())
}

/// Attend Ctrl+C (ou SIGTERM sur les Unix) pour un arrêt propre du serveur.
async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }

    tracing::info!("shutdown signal received");
}
