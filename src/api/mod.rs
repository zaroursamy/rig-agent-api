pub mod chat;
pub mod health;

use axum::Router;
use axum::routing::{get, post};

use crate::state::AppState;

/// Table de routes de l'API.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health::handler))
        .route("/chat", post(chat::handler))
        .with_state(state)
}
