use std::{env, path::PathBuf};

use crate::error::AppError;

const DEFAULT_PREAMBLE: &str = "Tu es un assistant utile, précis et honnête. \
    Tu réponds en français. Tu utilises les outils disponibles quand ils \
    sont pertinents au lieu de deviner.";

/// Configuration de l'application, lue depuis l'environnement (fichier `.env`).
#[derive(Debug, Clone)]
pub struct Config {
    /// Adresse TCP sur laquelle le serveur HTTP écoute (ex. `127.0.0.1:3000`).
    pub bind_address: String,
    pub model_path: PathBuf,
    pub context_size: usize,
    pub max_tokens: usize,
    /// Prompt système de l'agent.
    pub preamble: String,
    /// Nombre maximum de tours modèle/outils par requête.
    pub max_turns: usize,
}

impl Config {
    pub fn from_env() -> Result<Self, AppError> {
        let max_turns = env_or("AGENT_MAX_TURNS", "10");
        let model_path = ["QWEN4_MODEL_PATH", "LLAMACPP_MODEL_PATH"]
            .into_iter()
            .filter_map(env::var_os)
            .find(|p| !p.is_empty())
            .ok_or_else(|| {
                AppError::Config("définissez QWEN4_MODEL_PATH vers le premier shard GGUF".into())
            })?;
        Ok(Self {
            bind_address: env_or("BIND_ADDRESS", "127.0.0.1:3000"),
            model_path: model_path.into(),
            context_size: positive_integer(
                "QWEN4_CONTEXT_SIZE",
                &env_or("QWEN4_CONTEXT_SIZE", "4096"),
            )?,
            max_tokens: positive_integer("QWEN4_MAX_TOKENS", &env_or("QWEN4_MAX_TOKENS", "512"))?,
            preamble: env_or("AGENT_PREAMBLE", DEFAULT_PREAMBLE),
            max_turns: max_turns.parse().map_err(|_| {
                AppError::Config(format!(
                    "AGENT_MAX_TURNS doit être un entier, reçu : {max_turns:?}"
                ))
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

fn positive_integer(key: &str, value: &str) -> Result<usize, AppError> {
    match value.parse::<usize>() {
        Ok(number) if number > 0 => Ok(number),
        _ => Err(AppError::Config(format!(
            "{key} attend un entier positif, reçu : {value:?}"
        ))),
    }
}
