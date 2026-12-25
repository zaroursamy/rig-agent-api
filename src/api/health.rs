use axum::http::StatusCode;

/// `GET /health` — sonde de vie simple pour le serveur et les orchestrateurs.
pub async fn handler() -> (StatusCode, &'static str) {
    (StatusCode::OK, "ok")
}
