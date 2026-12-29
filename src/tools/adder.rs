use rig::prelude::*;
use serde::Deserialize;
use serde_json::json;

/// Arguments de l'outil `add`, désérialisés depuis le tool call du modèle.
#[derive(Debug, Deserialize)]
pub struct AdderArgs {
    /// Premier nombre.
    pub a: f64,
    /// Second nombre.
    pub b: f64,
}

/// Erreur de l'outil `add`.
#[derive(Debug, thiserror::Error)]
#[error("addition impossible : {0}")]
pub struct AdderError(String);

/// Outil d'exemple : additionne deux nombres.
///
/// Sert de gabarit pour vos futurs outils (requête DB, appel HTTP, etc.) :
/// décrivez les arguments dans `parameters()`, implémentez la logique dans
/// `call()`, puis enregistrez l'outil via `AgentBuilder::tool(..)` (voir
/// `agent.rs`).
#[derive(Debug, Default)]
pub struct Adder;

impl Tool for Adder {
    const NAME: &'static str = "add";
    type Args = AdderArgs;
    type Output = String;
    type Error = AdderError;

    fn description(&self) -> String {
        "Additionne deux nombres et retourne le résultat. Utilise cet outil \
         pour toute opération arithmétique afin d'éviter les erreurs de calcul."
            .to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {
                "a": { "type": "number", "description": "Le premier nombre" },
                "b": { "type": "number", "description": "Le second nombre" }
            },
            "required": ["a", "b"]
        })
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        if !args.a.is_finite() || !args.b.is_finite() {
            return Err(AdderError("les nombres doivent être finis".into()));
        }
        tracing::info!(
            tool = Self::NAME,
            a = args.a,
            b = args.b,
            result = args.a + args.b,
            "agent tool invoked"
        );
        Ok(format!("{}", args.a + args.b))
    }
}
