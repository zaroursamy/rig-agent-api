# rig-agent-api

API HTTP Axum avec un agent Rig 0.47 et un moteur llama.cpp embarqué.
L’inférence utilise Metal sur Apple Silicon. Le modèle GGUF est chargé au démarrage.

## Structure

```
src/
├── main.rs        # démarrage : dotenv, tracing, serveur axum + arrêt gracieux
├── config.rs      # configuration lue depuis l'environnement (.env)
├── error.rs       # AppError → réponses HTTP (thiserror + IntoResponse)
├── state.rs       # AppState partagé (l'agent rig, construit au boot)
├── agent.rs       # construction de l’agent et enregistrement des outils
├── inference.rs   # transport Rig en mémoire vers le moteur natif
├── tools/
│   └── adder.rs   # outil d'exemple : gabarit pour vos prochains tools
└── api/
    ├── mod.rs     # table de routes
    ├── chat.rs    # POST /chat
    └── health.rs  # GET /health
```

## Démarrage sur Apple Silicon

La compilation demande Rust, CMake 3.24 ou plus et les outils Xcode
(`xcode-select --install`). CMake récupère les sources de llama.cpp v1.1.1 au
premier build et les lie statiquement. Pour utiliser une copie locale de cette
version, passez son chemin via `LLAMACPP_SOURCE_DIR` lors de la compilation.

```sh
cargo build --release
LLAMACPP_MODEL_PATH=/chemin/vers/modele.gguf ./target/release/rig-agent-api
```

Vous pouvez aussi définir `LLAMACPP_MODEL_PATH` dans `.env` et lancer `make run`.
Pour un GGUF découpé, indiquez le premier segment et gardez les suivants dans
le même dossier. L’API écoute sur `BIND_ADDRESS` (`127.0.0.1:3000` par défaut).

`LLAMACPP_GPU_LAYERS` vaut `auto` par défaut. Utilisez `all` si le modèle et son
contexte tiennent en mémoire GPU, ou un entier positif pour régler le nombre de
couches transférées. `LLAMACPP_CONTEXT_SIZE` vaut `4096` par défaut. Les logs
llama.cpp affichent la taille des poids transférés au GPU.

## Endpoints

### `GET /health`

Sonde de vie : `200 ok`.

### `POST /chat`

Une fois l’API démarrée, lancez `make call` pour envoyer le
message de test ci-dessous. Si l'API écoute sur une autre adresse, utilisez
par exemple `make call API_URL=http://127.0.0.1:3001`.

```sh
curl -s http://127.0.0.1:3000/chat \
  -H 'content-type: application/json' \
  -d '{"message": "Combien font 17 + 25 ?"}'
```

```json
{
  "response": "17 + 25 font 42.",
  "usage": { "input_tokens": 123, "output_tokens": 45, "total_tokens": 168 }
}
```

L'agent boucle automatiquement : il appelle les outils enregistrés (`add`,
ici) jusqu'à produire sa réponse finale, dans la limite de `AGENT_MAX_TURNS`.

## Ajouter un outil

1. Créer un module dans `src/tools/` implémentant le trait `rig::tool::Tool`
   (voir `adder.rs` : `NAME`, `Args`, `Output`, `Error`, `description()`,
   `parameters()`, `call()`).
2. L'enregistrer dans `src/agent.rs` via `AgentBuilder::tool(..)`.
