use std::{env, path::PathBuf};

use crate::error::AppError;

const DEFAULT_PREAMBLE: &str = "Tu es un assistant utile, précis et honnête. \
    Tu réponds en français. Tu utilises les outils disponibles quand ils \
    sont pertinents au lieu de deviner.";

#[cfg(not(any(feature = "candle", feature = "llamacpp")))]
compile_error!("Activez la feature candle ou llamacpp");

#[derive(Debug, Clone, Copy)]
pub enum Backend {
    #[cfg(feature = "candle")]
    Candle { context: usize, max_tokens: usize },
    #[cfg(feature = "llamacpp")]
    LlamaCpp { context: i32, gpu_layers: i32 },
}

impl Backend {
    fn parse(name: &str) -> Result<Self, AppError> {
        match name {
            #[cfg(feature = "candle")]
            "candle" => Ok(Self::Candle {
                context: positive_integer(
                    "QWEN4_CONTEXT_SIZE",
                    &env_or("QWEN4_CONTEXT_SIZE", "4096"),
                )?,
                max_tokens: positive_integer(
                    "QWEN4_MAX_TOKENS",
                    &env_or("QWEN4_MAX_TOKENS", "512"),
                )?,
            }),
            #[cfg(feature = "llamacpp")]
            "llamacpp" => Ok(Self::LlamaCpp {
                context: positive_integer(
                    "LLAMACPP_CONTEXT_SIZE",
                    &env_or("LLAMACPP_CONTEXT_SIZE", "4096"),
                )?,
                gpu_layers: match env_or("LLAMACPP_GPU_LAYERS", "auto").as_str() {
                    "auto" => -1,
                    "all" => -2,
                    value => positive_integer("LLAMACPP_GPU_LAYERS", value)?,
                },
            }),
            _ => Err(AppError::Config(format!(
                "INFERENCE_ENGINE={name:?} inconnu ou non compilé. Activez la feature correspondante (candle ou llamacpp)."
            ))),
        }
    }

    fn model_keys(self) -> [&'static str; 2] {
        match self {
            #[cfg(feature = "candle")]
            Self::Candle { .. } => ["QWEN4_MODEL_PATH", "LLAMACPP_MODEL_PATH"],
            #[cfg(feature = "llamacpp")]
            Self::LlamaCpp { .. } => ["LLAMACPP_MODEL_PATH", "QWEN4_MODEL_PATH"],
        }
    }
}

/// Configuration de l'application, lue depuis l'environnement (fichier `.env`).
#[derive(Debug, Clone)]
pub struct Config {
    /// Adresse TCP sur laquelle le serveur HTTP écoute (ex. `127.0.0.1:3000`).
    pub bind_address: String,
    pub model_path: PathBuf,
    pub backend: Backend,
    /// Prompt système de l'agent.
    pub preamble: String,
    /// Nombre maximum de tours modèle/outils par requête.
    pub max_turns: usize,
}

impl Config {
    pub fn from_env() -> Result<Self, AppError> {
        let max_turns = env_or("AGENT_MAX_TURNS", "10");
        let default = if cfg!(feature = "candle") {
            "candle"
        } else {
            "llamacpp"
        };
        let backend = Backend::parse(&env_or("INFERENCE_ENGINE", default))?;
        let keys = backend.model_keys();
        let model_path = keys
            .into_iter()
            .filter_map(env::var_os)
            .find(|p| !p.is_empty())
            .ok_or_else(|| {
                AppError::Config(format!(
                    "définissez {} vers le fichier GGUF ou son premier segment",
                    keys[0]
                ))
            })?;
        Ok(Self {
            bind_address: env_or("BIND_ADDRESS", "127.0.0.1:3000"),
            model_path: model_path.into(),
            backend,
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

fn positive_integer<T: std::str::FromStr + Ord + Default>(
    key: &str,
    value: &str,
) -> Result<T, AppError> {
    match value.parse::<T>() {
        Ok(number) if number > T::default() => Ok(number),
        _ => Err(AppError::Config(format!(
            "{key} attend un entier positif, reçu : {value:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unknown_or_unavailable_engines() {
        assert!(Backend::parse("unknown").is_err());
        #[cfg(not(feature = "llamacpp"))]
        assert!(Backend::parse("llamacpp").is_err());
        #[cfg(not(feature = "candle"))]
        assert!(Backend::parse("candle").is_err());
    }

    #[test]
    fn prefers_the_selected_engines_model() {
        #[cfg(feature = "candle")]
        assert_eq!(
            Backend::parse("candle").unwrap().model_keys(),
            ["QWEN4_MODEL_PATH", "LLAMACPP_MODEL_PATH"]
        );
        #[cfg(feature = "llamacpp")]
        assert_eq!(
            Backend::parse("llamacpp").unwrap().model_keys(),
            ["LLAMACPP_MODEL_PATH", "QWEN4_MODEL_PATH"]
        );
    }
}
