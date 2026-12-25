use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};

/// Erreurs applicatives, converties en réponses HTTP par `IntoResponse`.
#[derive(Debug, thiserror::Error)]
pub enum AppError {
    /// L'exécution de l'agent a échoué (provider, outils, boucle).
    #[error("agent run failed: {0}")]
    Agent(#[from] Box<rig::completion::PromptError>),

    /// Erreur de configuration (env manquant ou invalide).
    #[error("configuration error: {0}")]
    Config(String),
}

/// Permet à l'opérateur `?` de convertir un `PromptError` en `AppError`
/// tout en gardant l'enum compact (le `PromptError` est volumineux).
impl From<rig::completion::PromptError> for AppError {
    fn from(error: rig::completion::PromptError) -> Self {
        Self::Agent(Box::new(error))
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        match self {
            AppError::Agent(error) => {
                tracing::error!(%error, "agent run failed");
                (
                    StatusCode::BAD_GATEWAY,
                    "l'agent n'a pas pu traiter la requête",
                )
                    .into_response()
            }
            AppError::Config(error) => {
                tracing::error!(%error, "configuration error");
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "erreur de configuration",
                )
                    .into_response()
            }
        }
    }
}
