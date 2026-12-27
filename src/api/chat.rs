use axum::Json;
use axum::extract::State;
use rig::completion::Usage;
use serde::{Deserialize, Serialize};

use crate::error::AppError;
use crate::state::AppState;

/// Corps de la requête `POST /chat`.
#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    /// Le message à envoyer à l'agent.
    pub message: String,
}

/// Corps de la réponse `POST /chat`.
#[derive(Debug, Serialize)]
pub struct ChatResponse {
    /// La réponse textuelle de l'agent.
    pub response: String,
    /// Compteur de tokens de l'exécution (input/output/total).
    pub usage: Usage,
}

/// `POST /chat` — exécute l'agent sur le message reçu.
pub async fn handler(
    State(state): State<AppState>,
    Json(request): Json<ChatRequest>,
) -> Result<Json<ChatResponse>, AppError> {
    let message = request.message.trim();
    if message.is_empty() {
        return Err(AppError::Config("le champ `message` est requis".into()));
    }

    tracing::info!(message, "chat request");

    let result = crate::inference::CHAT_SESSION
        .scope(Default::default(), async {
            state.agent.prompt(message).await
        })
        .await?;

    Ok(Json(ChatResponse {
        response: result.output(),
        usage: result.usage,
    }))
}
