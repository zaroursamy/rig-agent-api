# Exécuter Qwen4-35B-A3B avec Candle dans rig-agent-api

## Mission

Implémente l’inférence texte de **Qwen4-35B-A3B** en Rust avec Candle. Crée une crate `crates/qwen4-candle` dans le même dépôt et intègre-la à `rig-agent-api` comme dépendance locale. Le résultat attendu est un seul binaire applicatif sur macOS Apple Silicon, avec inférence sur Metal dans le processus de l’API.

Le moteur final doit compiler et fonctionner sans llama.cpp, `llama-cpp-2`, `mistral.rs`, code C++, CMake ni serveur d’inférence auxiliaire. Metal et les frameworks système macOS sont autorisés. llama.cpp peut servir d’oracle de comparaison pendant le développement. Les tests de parité peuvent aussi lire des fixtures produites à l’avance par cet oracle.

Travaille par jalons vérifiables et implémente le code dans cette session. Si un jalon dépend de poids indisponibles, de mémoire ou d’un outil manquant, continue les vérifications indépendantes et indique précisément ce qui reste à valider.

## Point de départ

- Lis les instructions du dépôt et `git status` avant de modifier les fichiers. Le chantier llama.cpp peut déjà contenir des changements locaux à préserver.
- Le package racine `rig-agent-api` utilise Axum et Rig. `src/agent.rs` construit l’agent et enregistre `Adder`, dont le nom d’outil est `add`. `src/inference.rs` relie Rig au moteur embarqué. `build.rs` et `native/` compilent et lient llama.cpp v1.1.1.
- L’API actuelle expose `GET /health` et `POST /chat`. Le chat reçoit `{"message":"..."}` et renvoie `response` et `usage`. La limite de tours est configurée par `AGENT_MAX_TURNS`.
- Le modèle cible est le **GGUF local Q4_K_M en trois parties**, dont la première se nomme `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`. Cherche le chemin dans la configuration locale. Garde les poids hors du dépôt et évite de télécharger un autre checkpoint pour remplacer celui-ci.
- Le checkpoint Hugging Face déclare `qwen4_moe`. Le GGUF local a été identifié comme `general.architecture = qwen4exp`, étiquette que le convertisseur llama.cpp utilise aussi pour Qwen3.8-Flash-Next. Vérifie les métadonnées et les tenseurs réels du checkpoint cible avant de coder. La présence de cette étiquette seule ne valide pas le support de Qwen4.

## Implémentation

### 1. Crate et chargement des poids

- Transforme le manifeste racine en workspace Cargo en gardant le package racine. Ajoute `crates/qwen4-candle` et utilise des versions cohérentes de `candle-core` et `candle-nn`, avec le support Metal activable. Vérifie tôt que la crate peut être testée seule, sans déclencher le build natif de l’API.
- Réutilise les lecteurs GGUF et les opérations quantifiées de Candle quand ils conviennent. À partir du premier shard, résous la série complète, vérifie les index, les métadonnées, les noms de tenseurs, leurs formes et leur type. Signale clairement les shards manquants, les doublons et les formats incompatibles.
- Dresse l’inventaire réel des poids et de leur taille par type. Vérifie la stratégie de mémoire avant le chargement complet, notamment pour la table d’embeddings par couche (PLE). Évite de convertir l’ensemble du checkpoint en poids denses. Mesure les allocations et les copies qui pourraient dupliquer les poids en mémoire.

### 2. Calcul du modèle et parité

- Traduis le calcul du checkpoint officiel en opérations Candle. Utilise Transformers comme référence pour la logique et llama.cpp pour le mapping GGUF, l’ordre des axes et les particularités de la quantification. Vérifie les paramètres dans les métadonnées réelles, notamment la disposition des couches, les états récurrents, l’attention et le routage MoE.
- Implémente les chemins nécessaires à la génération texte du checkpoint, notamment Gated DeltaNet, Qwen Sparse Attention, MoE et les embeddings par couche si présents. Gère le calcul du prompt initial puis le décodage token par token. Initialise ou réinitialise les caches et états de génération à chaque requête indépendante.
- Compare avec une référence calculée sur le **même GGUF**, les **mêmes identifiants de tokens** et les mêmes positions. Vérifie les scores du prochain token (logits) sur un prompt court, puis plusieurs pas de décodage avec le cache. Pour isoler le calcul du sampling, donne aux deux moteurs la même suite de tokens pendant la comparaison. Documente l’écart mesuré et la tolérance retenue pour Metal. Si la comparaison échoue, localise le premier calcul divergent avant de poursuivre.
- Ajoute un test reproductible de génération sur Apple Silicon. Utilise un contexte court au départ et relève la mémoire observée avec le checkpoint réel. Si une opération n’existe pas côté Metal ou si la stratégie mémoire échoue, identifie l’opération ou le tenseur précis et traite ce point dans la crate. Un test sur un petit fixture CPU aide au diagnostic. La validation finale utilise les vrais poids sur Metal.

### 3. Tokenizer et intégration Rig

- Valide le tokenizer du checkpoint et les tokens spéciaux séparément du calcul. Compare les identifiants d’entrée avec la référence pour un message simple et une conversation avec outil. Réutilise un tokenizer et un moteur de templates Rust compatibles avec le checkpoint. Vérifie les fins de tour et les conditions d’arrêt.
- Expose une interface Rust pour charger le modèle, générer et obtenir les compteurs de tokens. Garde Rig, Axum et la logique des outils côté application. Adapte `src/inference.rs` et, si nécessaire, `src/agent.rs` au contrat de Rig installé dans le dépôt. Exécute la génération bloquante hors des tâches async et protège l’état partagé pour que les requêtes simultanées ne mélangent pas leurs caches.
- Applique le template de chat de Qwen4 avec les définitions et résultats des outils. Transmets les appels d’outils structurés à Rig pour que Rig exécute `add` et renvoie son résultat au modèle. Vérifie le contrat JSON de `/chat`, les compteurs de tokens et `AGENT_MAX_TURNS`.
- Mets à jour la configuration et les commandes de démarrage. Permets de garder le chemin du premier shard déjà configuré pendant la migration et documente les changements apportés aux options du moteur. Une fois la parité et l’intégration vérifiées, retire le pont et les étapes de build llama.cpp devenues inutiles. Vérifie le graphe de dépendances, les étapes de compilation et le binaire final pour confirmer l’absence de C++, y compris via les dépendances transitives.

## Critères d’acceptation

- Le package racine compile dans le workspace et son binaire de distribution se lance sans llama.cpp ni processus auxiliaire.
- L’application charge les trois shards locaux du checkpoint cible depuis le chemin du premier, exécute le modèle sur Metal et donne une erreur exploitable si un shard manque.
- La comparaison des logits est reproductible sur le prompt initial et plusieurs pas de génération. Le résultat indique le checkpoint, le dispositif et les écarts mesurés.
- `GET /health` répond, `POST /chat` produit une réponse textuelle avec les compteurs de tokens, et un test observe un **vrai appel** à `add` pour `17 + 25`, suivi d’une réponse qui utilise le résultat `42`. La seule présence de `42` ne suffit pas pour démontrer l’appel.
- Chaque vérification qui exige les poids indique comment la relancer localement. Le compte rendu final distingue les vérifications exécutées des résultats qui restent à mesurer.

Le périmètre couvre ce checkpoint et l’inférence texte de l’API existante. Vision, MTP, streaming et support générique d’autres modèles GGUF sont hors périmètre.

## Références

- [Candle](https://github.com/huggingface/candle)
- [Configuration officielle de Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)
- [Implémentation Qwen4 dans Transformers](https://github.com/huggingface/transformers/pull/51678/files)
- [Support et conversion GGUF de Qwen4 dans llama.cpp](https://github.com/ggml-org/llama.cpp/pull/33626/files)
