use std::env;

use crate::error::AppError;

const DEFAULT_PREAMBLE: &str = "Tu es un assistant utile, précis et honnête. \
    Tu réponds en français. Tu utilises les outils disponibles quand ils \
    sont pertinents au lieu de deviner.";

/// Configuration de l'application, lue depuis l'environnement (fichier `.env`).
#[derive(Debug, Clone)]
pub struct Config {
    /// Adresse TCP sur laquelle le serveur HTTP écoute (ex. `127.0.0.1:3000`).
    pub bind_address: String,
    /// Nom du modèle Ollama à utiliser (ex. `qwen3:8b`).
    pub model: String,
    /// Prompt système de l'agent.
    pub preamble: String,
    /// Nombre maximum de tours modèle/outils par requête.
    pub max_turns: usize,
}

impl Config {
    pub fn from_env() -> Result<Self, AppError> {
        let max_turns = env_or("AGENT_MAX_TURNS", "10");
        Ok(Self {
            bind_address: env_or("BIND_ADDRESS", "127.0.0.1:3000"),
            model: env_or("OLLAMA_MODEL", "qwen3.5:2b"),
            preamble: env_or("AGENT_PREAMBLE", DEFAULT_PREAMBLE),
            max_turns: max_turns.parse().map_err(|_| {
                AppError::Config(format!("AGENT_MAX_TURNS doit être un entier, reçu : {max_turns:?}"))
            })?,
        })
    }
}

/// Lit une variable d'environnement, sinon retourne la valeur par défaut.
/// Une variable définie mais vide est considérée comme absente.
fn env_or(key: &str, default: &str) -> String {
    env::var(key)
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| default.to_string())
}
