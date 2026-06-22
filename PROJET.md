# Wikiloc IA — Doc de référence du projet

> **But du document.** Servir de vue d'ensemble *et* de support d'apprentissage.
> Chaque étape technique est définie, reliée à une donnée concrète, à son rôle dans
> le produit final, et à l'outil GCP qui la porte. Objectif personnel : maîtriser
> chaque notion assez bien pour la **défendre en entretien** (cible = recruteur
> ingénieur IA).

---

## 0. Le produit en une phrase

Une zone de chat où l'utilisateur décrit en langage naturel la randonnée qu'il veut
(« balade facile près de la mer, 2 h, avec les enfants »), et le système répond avec
**3 randonnées du Mexique** tirées de notre corpus Wikiloc, **chacune justifiée**.

### Ce qui doit être visible à l'écran (et pourquoi c'est un choix de portfolio)

| Élément UI | Ce que ça prouve à un recruteur IA |
|---|---|
| **Chips d'attributs** sous la requête (`[difficulté: facile] [proximité: mer] [durée: ~2h]`) | Il y a un vrai **NLU** : on extrait des intentions structurées d'une phrase libre. |
| **Carte géolocalisée** avec les 3 pins | On exploite la **donnée spatiale** (lat/lon), pas juste du texte. |
| **Score de match %** par résultat | Il y a un vrai **retrieval vectoriel scoré** derrière, pas du hasard. |
| **Justification en prose** par carte | La **génération** est ancrée sur des faits récupérés (RAG), pas inventée. |

> Layout : **split deux colonnes** — chat à gauche, carte + 3 cartes-résultats à droite.

---

## 1. Vocabulaire fondateur (à connaître par cœur)

> **RAG (Retrieval-Augmented Generation).** Patron d'architecture où un LLM ne répond
> *pas* depuis sa seule mémoire interne, mais à partir de documents qu'on est allé
> **chercher** (retrieval) dans une base, puis qu'on **injecte** dans son contexte.
> Ici : on récupère les randos pertinentes, puis le LLM rédige la justification à
> partir de leurs vraies données. Avantage : réponses factuelles, traçables, sans
> ré-entraîner de modèle.

> **Embedding.** Un texte transformé en **vecteur** de nombres (ex. 768 dimensions)
> tel que *deux textes de sens proche donnent deux vecteurs proches*. C'est ce qui
> permet de chercher « par le sens » et pas « par mots-clés ». La requête utilisateur
> et chaque rando deviennent des vecteurs comparables.

> **Similarité cosinus.** Mesure d'angle entre deux vecteurs, entre -1 et 1. Proche de
> 1 = sens très proche. C'est le calcul derrière le **score de match %** affiché.

> **Vector store / base vectorielle.** Base de données spécialisée pour stocker des
> millions de vecteurs et retrouver les **k plus proches** d'un vecteur requête très
> vite (recherche ANN, *Approximate Nearest Neighbors*).

> **NLU (Natural Language Understanding).** Extraire d'une phrase libre des
> **attributs structurés** (difficulté, durée, région, thème). C'est ce qui alimente
> les chips et permet de **filtrer/booster** avant ou après le retrieval.

> **Chunking.** Découper un texte long en morceaux de taille maîtrisée avant de
> l'embedder, pour que chaque vecteur reste « focalisé » sur une idée.

> **Reranking.** Re-classer les résultats du retrieval avec un signal plus fin (filtres
> métier, modèle de re-scoring) avant de présenter le top-3.

---

## 2. Les données dont on dispose

Deux fichiers, deux niveaux d'information. **Tout le produit repose dessus.**

### `randos_mexico_top10000.json` — métadonnées structurées (8 807 traces)

Une trace = un objet :

| Champ | Exemple | Type | Rôle dans le produit |
|---|---|---|---|
| `id` | `52106018` | int | Clé primaire, jointure avec l'enrichi. |
| `name` | `"Pico del Agua…"` | str | Titre de la carte-résultat + signal de recherche. |
| `url` | `https://…` | str | Lien « voir sur Wikiloc ». |
| `near` | `"Nuevo León (Mexico)"` | str | **Filtre région** (NLU → localisation). |
| `dist` | `"5,90"` | str (km) | Attribut **durée/distance** (chips, filtre). |
| `slope` | `"783"` | str (m) | **Dénivelé** = proxy de difficulté. |
| `tr` | `95` | int | Nb de fois suivie → **popularité**. |
| `rating` | `4.87` | float | Note moyenne → **qualité**. |
| `nr` | `5` | int | Nb d'avis → fiabilité de la note. |
| `lat` / `lon` | `25.68 / -100.40` | float | **Pins sur la carte**, recherche géo. |
| `author` | `"Eldon cito"` | str | Crédit. |
| `thumb` | `https://…_tn.jpg` | str | Vignette de la carte-résultat. |

### `randos_enriched.jsonl` — contenu scrapé (1 ligne JSON / trace)

Produit par `scrape_descriptions.py` (parsing du HTML SSR de chaque page) :

| Champ | Rôle |
|---|---|
| `description` | **Le carburant sémantique n°1.** ~85 % des traces en ont, ~876 car. en moyenne, 5,1 M de car. au total. C'est ce qu'on embedde. |
| `comments` / `n_comments` | Signal social + sémantique secondaire (vécu, conditions terrain). ~25 % des traces ont ≥1 commentaire. |
| `status` | `ok` / `error` — qualité d'ingestion. |

> **Point clé multilingue (angle d'expert).** Les descriptions mélangent
> **anglais et espagnol** (et un peu de français). Ça **impose un modèle d'embedding
> multilingue** : un modèle anglais-only raterait la moitié du corpus. C'est un des
> 4 points techniques à défendre dans le README.

---

## 3. Le pipeline, étape par étape

Lecture : pour chaque étape → **ce que c'est**, **la donnée**, **le rôle produit**,
**l'outil GCP**, **pourquoi le cloud**.

### Étape 1 — Ingestion / scraping ✅ (fait)

- **Quoi.** Récupérer description + commentaires de chaque page Wikiloc (HTML rendu
  côté serveur, pas d'API). Voir `scrape_descriptions.py` : reprise append-only,
  rate-limiting respectueux, retries avec backoff.
- **Donnée.** `top10000.json` → `randos_enriched.jsonl`.
- **Rôle produit.** Constitue le corpus brut. Sans lui, rien à recommander.
- **GCP.** *Cloud Storage (GCS)* : déposer le `.jsonl` final dans un bucket =
  source de vérité versionnée, accessible par les jobs suivants.
- **Pourquoi le cloud.** Un fichier local n'est pas partageable entre services ;
  un bucket l'est, et survit aux redéploiements.

### Étape 2 — Nettoyage & normalisation

- **Quoi.** Uniformiser : `dist`/`slope` en nombres (virgule → point), dériver une
  **difficulté** (ex. seuils sur dénivelé/distance), normaliser `near` en
  (état, pays), nettoyer les descriptions (retirer le boilerplate type
  « recommandations générales » répété par certains auteurs).
- **Donnée.** Les deux fichiers fusionnés sur `id`.
- **Rôle produit.** Des chips fiables et des filtres qui ne mentent pas.
- **GCP.** *BigQuery* : charger le corpus normalisé en table. Permet d'explorer en
  SQL (combien de randos par état ? distribution des dénivelés ?) et sert de
  **catalogue structuré** que le backend interrogera pour les métadonnées.
- **Pourquoi le cloud.** BigQuery scanne des millions de lignes en SQL sans serveur
  à gérer ; idéal pour l'EDA et comme source des filtres métier.

### Étape 3 — Chunking

- **Quoi.** Découper les descriptions longues en passages cohérents (ex. 200–400
  tokens). Les courtes restent entières.
- **Donnée.** `description` (+ éventuellement les `comments` concaténés).
- **Rôle produit.** Des embeddings plus précis → meilleur retrieval. Une description
  qui parle d'« accès famille » au début et de « passage technique » à la fin ne doit
  pas être noyée dans un seul vecteur moyen.
- **GCP.** Job de traitement (voir étape 9, *Cloud Run Jobs*).
- **Pourquoi le cloud.** Traitement batch reproductible, déclenchable à la demande.

### Étape 4 — Embeddings

- **Quoi.** Transformer chaque chunk (et chaque requête) en vecteur.
- **Donnée.** Chunks de l'étape 3.
- **Rôle produit.** Rend la recherche **sémantique** possible (cœur du produit).
- **GCP.** *Vertex AI Embeddings* — modèle **`text-multilingual-embedding-002`**
  (gère EN/ES/FR, ce qui colle au corpus). **Alternative défendable** :
  `sentence-transformers` open source (ex. `BGE-M3`) auto-hébergé → gratuit, montre
  qu'on maîtrise l'open source ; trade-off = on gère l'infra du modèle.
- **Pourquoi le cloud.** Vertex sert le modèle, scale tout seul, facturé à l'appel ;
  pas de GPU à provisionner pour embedder 8 800 traces.
- **À défendre (README point 1).** *Pourquoi ce modèle ?* → multilingue obligatoire,
  bon compromis dimension/qualité/coût.

### Étape 5 — Indexation dans le vector store

- **Quoi.** Charger tous les vecteurs dans un index ANN interrogeable.
- **Donnée.** Vecteurs de l'étape 4 + `id` en métadonnée (pour retrouver la rando).
- **Rôle produit.** Permet de répondre « top-k randos proches » en millisecondes.
- **GCP.** *Vertex AI Vector Search* (managé, ANN à grande échelle).
  **Alternative low-cost** (recommandée pour un portfolio à 8 800 vecteurs) :
  **pgvector sur Cloud SQL Postgres**, ou même un **index FAISS chargé en mémoire**
  dans le backend. À 8 800 vecteurs, FAISS/pgvector suffisent largement et coûtent
  quasi rien — *et savoir choisir l'outil à l'échelle est exactement le réflexe
  d'ingénieur qu'on veut montrer.*
- **Pourquoi le cloud.** L'index doit être disponible en continu pour le backend ;
  un service managé évite de le reconstruire à chaque démarrage.

### Étape 6 — Compréhension de la requête (NLU → les chips)

- **Quoi.** À partir de la phrase libre, extraire des attributs structurés
  (difficulté, durée cible, proximité mer/montagne, région, public).
- **Donnée.** Le texte tapé par l'utilisateur.
- **Rôle produit.** Alimente les **chips** et permet de **filtrer/booster** le
  retrieval (ex. ne garder que `near` = côte).
- **GCP.** *Vertex AI* — un appel LLM (**Gemini**) en mode *function calling* /
  sortie JSON structurée. **Alternative** : Claude via l'API Anthropic si tu préfères
  ce modèle pour l'extraction.
- **Pourquoi le cloud.** Le modèle est servi et scalé côté fournisseur ; on ne fait
  qu'un appel HTTP.

### Étape 7 — Retrieval + reranking

- **Quoi.** (a) Embedder la requête, (b) chercher les k≈20 plus proches dans l'index,
  (c) **reranker** avec les attributs NLU et les signaux métier (`rating`, `tr`,
  filtre région/distance), (d) garder le **top-3**.
- **Donnée.** Vecteur requête + index + métadonnées BigQuery.
- **Rôle produit.** C'est ce qui décide *quelles* 3 randos s'affichent, et le
  **score de match %**.
- **GCP.** Logique dans le backend (Cloud Run) qui orchestre Vector Search + BigQuery.
- **À défendre (README point 2 & 3).** *Comment on évalue la pertinence ?* (métrique,
  étape 10) et *que se passe-t-il si la requête est floue / hors-domaine ?*
  (seuil de score minimal → message « aucune rando ne correspond vraiment »).

### Étape 8 — Génération des justifications (le « pourquoi »)

- **Quoi.** Pour chaque rando du top-3, rédiger 1–2 phrases expliquant *pourquoi elle
  répond à la demande*, **uniquement à partir de ses vraies données** (description,
  dénivelé, near…). C'est le R-A-**G**.
- **Donnée.** Top-3 + attributs NLU + requête.
- **Rôle produit.** La justification affichée sous chaque carte.
- **GCP.** *Vertex AI* (Gemini) — ou Claude. Prompt qui interdit d'inventer des faits
  hors des données fournies (anti-hallucination).
- **Pourquoi le cloud.** Idem étape 6 : LLM managé, appel à l'usage.

### Étape 9 — Backend / API

- **Quoi.** Un service HTTP (ex. **FastAPI**) qui expose `POST /recommend` :
  reçoit la phrase, orchestre NLU → retrieval → rerank → génération, renvoie un JSON
  (3 randos + chips + scores + justifs) que l'UI affiche.
- **Donnée.** Tout le pipeline.
- **Rôle produit.** Le chef d'orchestre entre l'UI et l'IA.
- **GCP.**
  - *Cloud Run* (service) : héberge l'API en conteneur, **scale-to-zero**.
  - *Cloud Run Jobs* : exécute les batchs one-shot (chunking, embeddings, indexation).
  - *Artifact Registry* : stocke l'image Docker.
  - *Secret Manager* : clés API (Vertex/Anthropic) hors du code.
  - *Cloud Build* : CI/CD (build + déploiement à chaque push).
- **Pourquoi le cloud.** Cf. section 4.

### Étape 10 — Évaluation

- **Quoi.** Se donner un **jeu de requêtes test** avec les randos « idéales »
  attendues, puis mesurer (ex. **Recall@3**, **MRR**, ou jugement LLM-as-judge sur la
  pertinence). Sans métrique, impossible de dire si un changement améliore le système.
- **Donnée.** Requêtes synthétiques + corpus.
- **Rôle produit.** Garantit la qualité ; **point qui distingue un ingénieur d'un
  bricoleur** aux yeux d'un recruteur.
- **GCP.** Résultats stockés/visualisés dans BigQuery.
- **À défendre (README point 2).** *Quelle métrique et pourquoi.*

### Étape 11 — Frontend

- **Quoi.** UI split chat + carte (cf. §0). Carte via une lib JS (ex. MapLibre/Leaflet)
  alimentée par les lat/lon.
- **Donnée.** La réponse JSON de `/recommend`.
- **Rôle produit.** L'expérience elle-même.
- **GCP.** Servi par le même Cloud Run (frontend statique buildé + backend) ou un
  bucket GCS + CDN.

---

## 4. GCP : la vue d'ensemble et le « pourquoi le cloud »

### Qui fait quoi

| Service GCP | Rôle dans le projet |
|---|---|
| **Cloud Storage** | Corpus brut/normalisé, vignettes, artefacts d'index. |
| **BigQuery** | Catalogue structuré des randos + EDA + stockage des évals. |
| **Vertex AI – Embeddings** | Vectorisation multilingue des textes et des requêtes. |
| **Vertex AI – Gemini** | NLU (extraction d'attributs) + génération des justifications. |
| **Vertex AI – Vector Search** *(ou pgvector/FAISS)* | Recherche des k plus proches. |
| **Cloud Run (service)** | API FastAPI, scale-to-zero. |
| **Cloud Run Jobs** | Batchs : chunking, embeddings, (ré)indexation. |
| **Artifact Registry** | Images Docker. |
| **Secret Manager** | Clés API hors du code. |
| **Cloud Build** | CI/CD build + déploiement. |

### Pourquoi le cloud est pertinent *ici précisément*

1. **Scale-to-zero = portfolio quasi gratuit.** Un portfolio reçoit peu de trafic.
   Cloud Run ne facture que pendant les requêtes : 0 visiteur = ~0 €. Impossible avec
   un serveur allumé en permanence.
2. **Modèles managés sans GPU.** Embeddings et LLM via Vertex = pas de machine à
   provisionner ni à maintenir ; on paie à l'appel.
3. **Séparation propre des responsabilités.** GCS (données) / Vertex (modèles) /
   Cloud Run (logique) / BigQuery (métadonnées) : architecture lisible, exactement
   ce qu'on attend d'un système de prod.
4. **C'est la compétence évaluée.** Pour un poste d'ingénieur IA, savoir **déployer**
   un système (conteneur, secrets, CI/CD, service managé) vaut autant que le notebook.
   Le cloud n'est pas un détail d'hébergement, c'est **une partie de la démonstration**.
5. **Reproductibilité.** Tout est déclaré (Dockerfile, jobs, IaC) → le système se
   reconstruit à l'identique ; argument fort en entretien.

> **Garde-fou coût (réflexe d'ingénieur à montrer).** À 8 800 vecteurs, **ne pas**
> sur-dimensionner : pgvector ou FAISS plutôt que Vertex Vector Search (qui facture un
> endpoint always-on). Choisir l'outil à l'échelle du problème *est* le signal de
> maturité.

---

## 5. Les 4 points techniques à défendre dans le README

Repris de l'objectif portfolio — ils doivent transparaître dans le code ET le README :

1. **Choix du modèle d'embedding** — pourquoi multilingue, quel compromis
   dimension/coût/qualité.
2. **Métrique d'évaluation** — Recall@3 / MRR / LLM-judge, et pourquoi.
3. **Robustesse aux requêtes floues / hors-domaine** — seuil de score, message honnête
   plutôt que 3 résultats au hasard.
4. **Traitement du corpus** — nettoyage, chunking, **gestion du multilinguisme**
   EN/ES/FR.

---

## 6. Ordre de construction recommandé

```
[✅ 1] Scraping  ──►  [2] Nettoyage+BigQuery  ──►  [3] Chunking
                                                      │
[6] NLU ◄── [9] Backend FastAPI ◄── [5] Index ◄── [4] Embeddings
   │              │
   └──► [7] Retrieval+rerank ──► [8] Justifications ──► [11] UI
                                        │
                                   [10] Éval (en parallèle dès qu'on a du retrieval)
                                        │
                                   [☁] Déploiement GCP (Cloud Run + CI/CD)
```

**Prochaine étape concrète** : étape 2 (fusion `top10000` + `enriched` sur `id`,
normalisation, chargement BigQuery), dès que le scraping est terminé.
```
```
