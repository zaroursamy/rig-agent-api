# rig-agent-api

API HTTP Axum avec un agent Rig 0.47 et deux moteurs embarqués au choix, Candle (Qwen4-35B-A3B) et llama.cpp.
L’inférence utilise Metal sur Apple Silicon. Le modèle GGUF est chargé au démarrage.

## Structure

```
src/
├── main.rs        # démarrage : dotenv, tracing, serveur axum + arrêt gracieux
├── config.rs      # configuration lue depuis l'environnement (.env)
├── error.rs       # AppError → réponses HTTP (thiserror + IntoResponse)
├── state.rs       # AppState partagé (l'agent rig, construit au boot)
├── agent.rs       # construction de l’agent et enregistrement des outils
├── inference.rs   # transport Rig commun
├── inference/     # adaptateurs candle.rs et llamacpp.rs
├── tools/
│   └── adder.rs   # outil d'exemple : gabarit pour vos prochains tools
└── api/
    ├── mod.rs     # table de routes
    ├── chat.rs    # POST /chat
    └── health.rs  # GET /health
```

## Démarrage sur Apple Silicon

Installez Rust stable, les outils de ligne de commande Xcode et CMake 3.24+
pour llama.cpp. La première compilation télécharge llama.cpp v1.1.1.
Pour utiliser des sources locales, exportez `LLAMACPP_SOURCE_DIR` avant la compilation.

Par défaut, Cargo inclut les deux moteurs. Un seul modèle est chargé au démarrage.
Pour changer de moteur, arrêtez le service et relancez-le avec l’autre commande.
Le choix via `ENGINE` remplace `INFERENCE_ENGINE` dans le shell ou le fichier `.env`.

```sh
export QWEN4_MODEL_PATH=/chemin/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
make run ENGINE=candle
# ou
make run ENGINE=llamacpp
```

Pour compiler un seul moteur, utilisez l’une des commandes suivantes.
Candle seul ne nécessite pas CMake. Sans sélection explicite, le binaire
utilise le seul moteur compilé. Un moteur explicitement demandé mais absent
provoque une erreur au démarrage.

```sh
cargo build --locked --release --no-default-features --features candle
cargo build --locked --release --no-default-features --features llamacpp
```

Avec un fichier `.env`, utilisez `make run`. Le serveur écoute par défaut sur
`127.0.0.1:3000`. La sonde devient disponible après chargement du modèle.

| Variable | Valeur par défaut et migration |
| --- | --- |
| `INFERENCE_ENGINE` | `candle` par défaut si disponible, ou `llamacpp` |
| `QWEN4_MODEL_PATH` | Premier segment GGUF pour Candle. Repli sur `LLAMACPP_MODEL_PATH` |
| `LLAMACPP_MODEL_PATH` | GGUF pour llama.cpp. Repli sur `QWEN4_MODEL_PATH` |
| `LLAMACPP_GPU_LAYERS` | `auto`, `all` ou un entier positif pour llama.cpp |
| `LLAMACPP_CONTEXT_SIZE` | 4096 tokens pour llama.cpp |
| `QWEN4_CONTEXT_SIZE` | 4096 tokens pour Candle, entrée et sortie comprises |
| `QWEN4_MAX_TOKENS` | 512 tokens générés au plus par appel |
| `AGENT_MAX_TURNS` | 10 appels au modèle par requête, dont la réponse finale |
| `AGENT_PREAMBLE` | Consigne système en français |
| `BIND_ADDRESS` | Adresse et port du serveur HTTP |

### Fonctionnement de Candle

Le modèle décode en mode glouton avec réflexion désactivée. Sur Metal, le moteur traite
le prompt par lots de 32 tokens au maximum. Les projections, le routage
et l’attention dense sont groupés. Dans les 30 couches Gated DeltaNet,
un noyau Metal parcourt les tokens du lot dans l’ordre et conserve l’état
récurrent en registres. Un deuxième noyau applique RMSNorm et la porte
sigmoïde. Les quatre flux utilisent une RMSNorm fusionnée et les experts
fusionnent SiLU et multiplication. La sélection sparse reste séquentielle. Les caches KV
de Candle sont alloués par blocs de 512 tokens, avec des buffers distincts
pour chaque requête. Le moteur conserve un seul préfixe système en mémoire,
outils compris. Avant l’ouverture du port, Rig prépare une requête interne
avec le préambule et les outils configurés. Seul le préfixe système est évalué.
Le log `system cache ready` indique sa taille et le temps de préchauffage GPU.
En cas d’échec, le serveur ne démarre pas.
Si les tokens correspondent exactement, chaque appel reprend
une copie de cet état. Entre les tours d’une même requête, le moteur reprend
aussi l’état du tour précédent si tous ses tokens correspondent au début du
nouveau prompt. Cet état est libéré à la fin de la requête. Un verrou sérialise les inférences sur des threads bloquants.

Le log `local inference` indique l’attente avant exécution (`wait_ms`), le nombre
de tokens réutilisés (`cached_tokens`) sur le total (`prompt_tokens`), le temps
de traitement du prompt hors dernier token (`prefill_ms`) et la génération
du premier token et des suivants (`decode_ms`, `output_tokens`).
Les compteurs HTTP incluent toujours le prompt complet.

Les requêtes longues peuvent donc prendre plusieurs minutes.
Le périmètre se limite au texte sans streaming, vision ni MTP.

## Endpoints

### `GET /health`

Sonde de vie, `200 ok`.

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

Rig exécute les outils enregistrés et réinjecte leurs résultats dans le template. La consommation cumule les appels. Un dépassement de `AGENT_MAX_TURNS` renvoie HTTP 502.

## Ajouter un outil

1. Créer un module dans `src/tools/` implémentant le trait `rig::tool::Tool`
   (voir dans `adder.rs` `NAME`, `Args`, `Output`, `Error`, `description()`,
   `parameters()`, `call()`).
2. L'enregistrer dans `src/agent.rs` via `AgentBuilder::tool(..)`.

## Vérification

Depuis la racine, avec `QWEN4_MODEL_PATH` exporté dans le shell pour les
exemples et tests qui lisent les poids. Seul le serveur lit aussi `.env`.

```sh
cargo test --locked -p qwen4-candle
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
cargo build --locked --release -p qwen4-candle --features metal --examples
target/release/examples/check "$QWEN4_MODEL_PATH"
target/release/examples/check "$QWEN4_MODEL_PATH" tool
cargo test --locked --release -p qwen4-candle --features metal -- --ignored --nocapture --test-threads=1
cargo build --locked --release -p rig-agent-api
INFERENCE_ENGINE=candle python3 scripts/smoke.py
INFERENCE_ENGINE=llamacpp python3 scripts/smoke.py
```

Les deux commandes `check` comparent les entrées aux fixtures de l’oracle
et vérifient le décodage. Elles écrivent le texte rendu sur stdout. Les tests
Metal répètent une génération de 8 tokens avec un contexte de 64 et exercent
la sélection QSA avec les projections réelles et un cache synthétique.
Pour ne charger que quatre couches, ajouter `--lib` avant `--` à la commande
de test Metal. Le test compare les logits après 67 tokens traités un par un
puis par lots, et affiche les durées après synchronisation du GPU.
Le test HTTP démarre temporairement le binaire sur le port 39147, vérifie
`/health`, l’exécution de `add(17,25)`, la transmission du résultat à l’appel
suivant, la réponse, les compteurs et la limite à un tour.

Pour simuler un shard absent sans toucher aux poids, utilisez un lien isolé.

```sh
d=$(mktemp -d)
ln -s "$QWEN4_MODEL_PATH" "$d/first-00001-of-00003.gguf"
QWEN4_MODEL_PATH="$d/first-00001-of-00003.gguf" target/release/rig-agent-api
```

L’erreur doit nommer `first-00002-of-00003.gguf`.

### Parité Metal

`scripts/oracle.c` est réservé au développement et ne fait partie d’aucune
cible Cargo. Pour régénérer les données avec une installation séparée de
llama.cpp v1.1.1, indiquez son dossier source et le dossier des bibliothèques
dynamiques compilées. Une fixture de logits existante permet de sauter cette étape.

```sh
clang -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" scripts/oracle.c \
  -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -llama -o /tmp/qwen-oracle
/tmp/qwen-oracle "$QWEN4_MODEL_PATH" 9707 11 1879 0 > /tmp/qwen.f32
target/release/examples/check "$QWEN4_MODEL_PATH" | /tmp/qwen-oracle "$QWEN4_MODEL_PATH" | diff crates/qwen4-candle/tests/fixtures/simple.ref -
target/release/examples/check "$QWEN4_MODEL_PATH" tool | /tmp/qwen-oracle "$QWEN4_MODEL_PATH" | diff crates/qwen4-candle/tests/fixtures/tool.ref -
```

La commande suivante lit quatre vecteurs successifs de 248 320 float32
little-endian. Les deux moteurs reçoivent le prompt [9707, 11], puis les
tokens forcés 1879 et 0 avec le même cache dans chaque moteur, sans sampling.

```sh
/usr/bin/time -l target/release/examples/parity "$QWEN4_MODEL_PATH" /tmp/qwen.f32
```

Mesures sur Apple M4 Pro, 48 Gio, snapshot ggml-org
`3491e7cd686ae33d406931faf76db98fc6cb9c06`. Le test impose le même
argmax, un écart absolu maximal inférieur à 0,01 et un écart quadratique
moyen (RMS) inférieur à 0,002. Ces seuils laissent environ un ordre de
grandeur de marge pour les différences d’arrondi des réductions Metal.

| Position | Max absolu | RMS | Argmax commun |
| --- | ---: | ---: | ---: |
| 0 | 0,0008142 | 0,0001610 | 50 |
| 1 | 0,0007820 | 0,0001500 | 220 |
| 2 | 0,0007331 | 0,0001344 | 25 |
| 3 | 0,0005912 | 0,0001169 | 198 |

### Poids et mémoire

Le fichier `crates/qwen4-candle/schema.json` décrit les métadonnées et le
répertoire attendu. Chaque tableau de tenseur donne le type GGML numérique
puis les dimensions dans l’ordre Candle. Le premier shard contient uniquement
les métadonnées, le deuxième 118 tenseurs et le troisième 764.

| Format | Tenseurs | Octets GGUF |
| --- | ---: | ---: |
| Q4_K | 120 | 18 119 393 280 |
| Q8_0 | 304 | 2 775 531 520 |
| IQ4_NL | 1 | 11 520 258 048 |
| BF16 | 133 | 380 698 624 |
| F32 | 324 | 90 952 192 |

Les deux tables d’embeddings restent sur disque. Un token lit 16 lignes
IQ4_NL de 72 octets et une ligne Q8_0 de 2 176 octets. Les autres matrices
quantifiées restent compressées. Le routage MoE reste sur le GPU. Les matrices
des 256 experts sont stockées ensemble par projection et le noyau Metal
`kernel_mul_mv_id_q4_K_f32` de Candle lit les huit experts sélectionnés.
Seuls ces huit
experts routés et l’expert partagé participent au calcul de chaque couche.
Les poids BF16 sont étendus en F32. La plus grande copie temporaire de poids
est la projection de sortie Q8_0 de 540 344 320 octets.

Le volume théorique résident est de 21 206 929 920 octets. Avant les optimisations, Metal rapportait
21 207 990 272 octets après chargement et 21 290 106 880 après le test de
génération. Le pic d’empreinte du processus de parité atteint 21,99 Go.
Ces mesures portent sur un contexte court. La parité des logits d’un prompt
dépassant le budget QSA de 2 048 tokens reste à mesurer.

### Benchmark comparatif Metal

Depuis la racine du dépôt, lancez le comparatif avec le modèle configuré
dans l’environnement ou, à défaut, dans `.env` (`QWEN4_MODEL_PATH` ou
`LLAMACPP_MODEL_PATH`).

```sh
make bench-candle-llama
```

La cible compile `scripts/bench.c` dans `target/qwen-bench`. Elle réutilise
les sources de `../llama.cpp` ou les anciennes compilations locales sous
`target/` et l’archive `target/llama-metal/librig_llama_native.a` si disponible.
Sur une installation séparée de llama.cpp, indiquez les mêmes chemins que
pour la parité. Pour réutiliser un exécutable déjà compilé depuis
`scripts/bench.c`, passez son chemin via `LLAMA_BENCH`.

```sh
make bench-candle-llama LLAMA_SRC=/chemin/llama.cpp LLAMA_LIB=/chemin/llama.cpp/build/bin
make bench-candle-llama LLAMA_BENCH=/tmp/qwen-bench
```

Le journal `target/bench-candle-llama.log` permet de vérifier que llama.cpp
place les 41 couches sur le GPU, projection de sortie comprise.

Les deux processus utilisent successivement le même GGUF et les 160 premiers
tokens de `tests/fixtures/tool.ref` dans la crate. Après un passage de chauffe,
le script rapporte les médianes de trois passages avec état remis à zéro.
Le préremplissage inclut la projection du 128e token. Candle traite 127 tokens
par lots de 32 au plus puis le dernier séparément, llama.cpp reçoit les 128
ensemble. Le décodage impose 32 tokens un à un avec synchronisation GPU à
chaque étape. Le chargement, le rendu du chat, l’échantillonnage et HTTP sont exclus.

Mesures locales sur Apple M4 Pro, Qwen4-35B-A3B Q4_K_M, en tokens/s.
La référence Candle utilise le même test ajouté à la révision indiquée.

| Moteur | Préremplissage | Décodage |
| --- | ---: | ---: |
| Candle avant optimisation (`b875e4f`) | 27,65 | 16,08 |
| Candle avec noyaux fusionnés | 125,92 | 32,48 |
| llama.cpp | 500,68 | 48,00 |

Ces chiffres décrivent un contexte court. Le temps de préremplissage de
Candle reste 3,98 fois celui de llama.cpp et le décodage 1,48 fois plus long.

### Audit du binaire Candle seul

```sh
cargo tree --locked -p rig-agent-api --no-default-features --features candle -e normal,build
cargo build --release --locked -vv -p rig-agent-api --no-default-features --features candle
otool -L target/release/rig-agent-api
nm -u target/release/rig-agent-api | grep -E 'llama|__Z|__cxa_'
```

La dernière commande ne doit afficher aucun symbole. Le binaire utilise les
frameworks système de macOS et ne charge ni libc++ ni moteur auxiliaire.
