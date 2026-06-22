# Wikiloc IA — Retrieval sémantique cross-lingue, mesuré

> Cherchez une randonnée en langage naturel et en français (« sentier ombragé,
> faisable avec des enfants, belle vue ») dans un corpus de **8 807 traces
> Wikiloc du Mexique** dont les textes sont à 82 % en anglais/espagnol. Le cœur
> du projet n'est pas le moteur — c'est sa **mesure** : un harnais d'évaluation
> qui juge ce que le retrieval renvoie réellement, avec une convention
> d'annotation documentée et des métriques qui ne se mentent pas.

**Scope assumé** : embeddings + retrieval top-k + évaluation. Pas d'UI, pas
d'API, pas de génération — la couche produit est volontairement coupée pour
concentrer le projet sur la partie la plus défendable : *comment sait-on
qu'un retrieval sémantique est bon ?*

## Architecture

```
scraping → corpus nettoyé → chunks → embeddings multilingues → index top-k
   ✅           ✅            ✅              ✅                    ✅
                                                                    │
                              harnais d'éval : requêtes qualitatives,
                              jugement du top-k renvoyé, métriques  ⬜
```

Essai immédiat :

```bash
python search.py --show-chunks "sentier ombragé, faisable avec des enfants"
# 1. [0.719] Cows and Bamboo Route — Nuevo León · 5.18 km · easy
#    └ "A route to enjoy with the family. … My kids struggled and
#       enjoyed it in equal measure. One is 8 and the other is 5."
```

Requête en français, corpus en anglais/espagnol : le chunk gagnant du
résultat 3 dit « covered with oaks and pines that will protect you from the
sun's rays » — c'est le retrieval **cross-lingue** en action, en ~10 ms sur
10 494 vecteurs (produit matriciel numpy en mémoire ; à cette échelle,
FAISS ou un vector store managé seraient du sur-équipement).

## Décisions techniques

Les choix ci-dessous sont mesurés sur le corpus réel, pas supposés.

### 1. Le multilinguisme est un fait mesuré, pas une hypothèse

Le besoin réel n'est pas « corpus mélangé » mais **retrieval cross-lingue** :
les requêtes utilisateur sont en français, le corpus est à 72 % en anglais
(4 669 descriptions EN, 635 ES — détection par stopwords). Détail découvert en
inspectant les données : le scraper envoyait `Accept-Language: fr,en`, et
Wikiloc a servi ses **traductions automatiques anglaises** des descriptions
espagnoles d'origine. Conséquence directe : le modèle d'embedding doit être
multilingue (requête FR → documents EN/ES) — un modèle anglais-only
fonctionnerait « par accident » sur le corpus mais raterait la requête.

**Choix mesuré, pas déclaré** (`probe_embeddings.py`, résultats dans
`probe_results.json`). Trois sondes sans labels sur deux candidats Vertex AI :

| Sonde | `text-multilingual-embedding-002` | `gemini-embedding-001` |
|---|---|---|
| A. Alignement cross-lingue FR↔EN/ES (8 paires de traductions, attendu haut) | moy. 0,879 / min 0,840 | **moy. 0,957 / min 0,940** |
| B. Contrastes sémantiques (6 paires opposées, attendu bas) | moy. 0,613 | moy. 0,741 |
| **Séparation** (min aligné − max contraste) | +0,119 ✓ | **+0,139 ✓** |
| C. Voisins réels sur 250 chunks (lecture à l'œil) | correct, mais chunks-titre et bruit remontent | **nettement plus précis** (« almost no sun exposure » pour « ombragé », « too much mud and mire » pour « boueux ») |

Les valeurs absolues de cosinus ne sont pas comparables entre modèles (chaque
modèle a son échelle) ; le signal est la **séparation** et la lecture des
voisins. Verdict : **`gemini-embedding-001`** (3 072 dims), meilleur sur les
trois sondes. Coût accepté en échange : 1 instance par requête API (limite
du modèle) → embedding du corpus plus lent, et 131 Mo de vecteurs (vs 33) —
négligeable à 10 494 chunks.

### 2. Nettoyage du corpus : déduplication floue du boilerplate

Problème observé : certains auteurs préfixent toutes leurs traces du même
paragraphe promotionnel ou d'un disclaimer générique — du bruit pur pour les
embeddings. Pire : la traduction automatique de Wikiloc produit des **variantes**
du même disclaimer (« effort required » / « effort involved »…), donc une
déduplication exacte en rate une partie.

Première tentative : seuiller sur la fréquence exacte (paragraphe ≥ 60 car.
présent dans ≥ 5 documents), puis retirer aussi tout paragraphe à similarité
de Jaccard ≥ 0,7 d'un seed. **Mesure de contrôle : 22 disclaimers passaient
encore** — la traduction automatique fragmentait une même famille en 16
variantes dont aucune n'atteignait seule le seuil de 5 documents, donc aucune
ne devenait seed. Leçon : la déduplication floue doit s'appliquer **au
seuillage**, pas seulement après.

Deuxième leçon, plus dure : une sonde ultérieure (les voisins réels du test
d'embeddings) a révélé une famille encore pire — **230 variantes singleton**
d'un même disclaimer de ~880 caractères, chaque chaîne unique (df = 1), donc
invisible même pour le clustering des paragraphes répétés. La fréquence par
chaîne, même par famille de chaînes, ne suffit pas quand la traduction
automatique rend *chaque* occurrence unique.

Solution finale, par agressivité croissante :
1. **Fréquence exacte** : paragraphe ≥ 60 car. présent dans ≥ 5 documents.
2. **Fréquence par famille** : paragraphes répétés (≥ 2 documents) regroupés
   par clustering Jaccard ≥ 0,7, seuil appliqué à la fréquence cumulée de la
   famille ; balayage Jaccard final contre les seeds.
3. **Fréquence par shingles** : un paragraphe dont ≥ 60 % des 5-grammes de
   mots apparaissent dans ≥ 5 documents distincts est du boilerplate — même
   si sa chaîne exacte est unique. C'est ce niveau qui attrape les 230
   singletons (contrôle anti-faux-positifs : échantillon des 1 143
   paragraphes attrapés en propre → tous du template).
4. **Lignes courtes de template** : en-têtes et checklists (« SEASON: »,
   « - Sunscreen »… répétés dans 80–230 documents) → seuil de fréquence dédié
   (≥ 20 documents), plus suppression des séparateurs sans lettre (`==`).

Résultat : **1 112 397 caractères retirés (~21 % du texte brut)**, résidu
mesuré à 3 variantes extrêmes, sans aucune règle codée en dur sur un texte
particulier — l'approche généralise à un nouvel auteur spammeur sans
modification de code. 109 descriptions se sont révélées être du template pur
(vides après nettoyage).

### 3. Chunking : découpe par paragraphes avec en-tête contextuel

Médiane des descriptions : 42 mots → la majorité tient dans un seul chunk ;
mais 678 dépassent 280 mots (max 3 953) et noieraient leurs signaux dans un
vecteur moyen (« accès famille » au début, « passage technique » à la fin).
Choix de `chunk_corpus.py` :

- **Découpe par paragraphes regroupés** jusqu'à ~220 mots (~290 tokens) — on
  ne coupe jamais un paragraphe, sauf repli phrase puis mots pour les blocs
  sans ponctuation (listes). Les miettes de fin (< 30 mots) sont fusionnées
  avec le chunk précédent.
- **En-tête contextuel** sur chaque chunk (`nom — lieu, état, Mexico`) : un
  passage extrait du milieu d'une description reste rattachable à sa
  randonnée et à sa région dans l'espace d'embedding.
- **Commentaires = chunks séparés** (`source: "comments"`) : vrai signal
  sémantique (conditions de terrain, vécu) mais de nature différente de la
  description — le retrieval pourra les pondérer à part. 33 traces n'ont
  *que* des commentaires comme texte.
- **2 344 traces sans texte ne produisent aucun chunk** : elles restent
  atteignables par les filtres métier (BigQuery), pas par la recherche
  vectorielle — choix assumé plutôt qu'embedder des fiches vides.

Résultat : **10 494 chunks** (8 435 descriptions + 2 059 commentaires),
p50 = 77 mots, max = 264, couvrant 6 429 traces.

### 4. Des métadonnées qui ne mentent pas

- **79 % des traces n'ont aucun avis** (`nr = 0`). Leur note est stockée
  `null`, pas `0` : un tri naïf par note aurait silencieusement enterré
  79 % du corpus. Le reranking utilisera la note *quand elle existe*, avec le
  nombre d'avis comme poids de confiance.
- **Durée estimée** par la règle de Naismith adaptée randonnée
  (4,5 km/h sur plat + 600 m de dénivelé positif par heure) → champ
  `duration_h_est`, qui permet de répondre à « une rando de ~2 h » alors que
  Wikiloc ne fournit pas de durée.
- **Difficulté dérivée** de seuils explicites sur durée estimée + dénivelé
  (easy 21 % / moderate 35 % / hard 27 % / very_hard 17 % — distribution
  équilibrée, donc seuils utilisables comme filtres).
- **Localisation normalisée** : le champ `near` brut contenait 3 229 valeurs
  distinctes, deux orthographes de pays (`Mexico` / `México`, 858 traces) et
  des alias d'états (« Querétaro de Arteaga », « State of Mexico »,
  « Veracruz-Llave »…). Après parsing et rapprochement sans accents vers les
  32 états canoniques : **100 % des traces ont un état exploitable comme
  filtre**.

### 5. Évaluation : juger ce qui est renvoyé, pas une liste fermée

Le design d'éval est le résultat d'un vrai débat, documenté dans
[NOTES.md](NOTES.md). Les principes actés :

- **L'embedding n'est évalué que là où il est irremplaçable** : le qualitatif
  non-structurable (« ombragé », « avec des enfants », « belle vue »,
  « boueux ») présent dans descriptions et commentaires. Les attributs durs
  (dénivelé, durée, région) relèvent de filtres SQL — demander à un embedding
  de les deviner via la prose, c'est mesurer le *discours sur* la trace, pas
  la trace.
- **On juge le top-k réellement renvoyé** (chaque résultat : pertinent
  oui/non pour la requête), jamais une liste pré-annotée de « bonnes
  réponses ». Sur un corpus plein de quasi-doublons, pré-annoter « A doit
  sortir » punit le système quand il renvoie B, tout aussi bon mais jamais
  annoté — la métrique mentirait. Jugement à la main d'abord, LLM-judge
  ensuite pour passer à l'échelle.
- **Pas de « doit sortir premier »** : la cible est « le top-k contient des
  résultats pertinents », pas la position d'un élu parmi des quasi-doublons.
- **La vérité qualitative est une convention, pas un fait** : « ombragé »
  est un jugement d'annotateur. Les critères d'annotation sont donc écrits
  et versionnés avec le jeu de requêtes.

En complément, un **plancher de régression** automatique (self-retrieval sur
requêtes synthétiques, Recall@k) — jamais présenté comme une mesure de
pertinence, seulement comme détecteur de cassure entre deux versions.

*(résultats chiffrés : à venir)*

## Le corpus en chiffres

| Mesure | Valeur |
|---|---|
| Traces | 8 807 (top Mexique par TrailRank) |
| Scraping | 8 804 ok / 3 erreurs (reprise append-only, backoff, rate-limit) |
| Avec description | 6 391 après nettoyage (73 %) |
| Texte total | ~4,2 M caractères après retrait de 21 % de boilerplate |
| Langues | 72 % EN (traduction auto Wikiloc), 10 % ES, 18 % trop courtes |
| Chunks | 10 494 (8 435 descriptions + 2 059 commentaires), p50 = 77 mots |
| Avec ≥ 1 commentaire | 1 800 (20 %) |
| Avec note | 21 % seulement → note jamais utilisée seule |

## Infrastructure (GCP)

Bootstrap entièrement scripté et idempotent : `infra/setup_gcp.sh` (APIs,
bucket GCS source de vérité, dataset + table BigQuery rechargeable). Bucket et
dataset **colocalisés en `europe-west1`** (contrainte BigQuery pour charger
depuis GCS). Coût de cette étape : ~0 € — le corpus (24 Mo) tient largement
dans les free tiers GCS et BigQuery (10 Go de stockage, 1 To de requêtes/mois).

### Le corpus est interrogeable en SQL dans BigQuery

Une fois nettoyé, `corpus.jsonl` n'est pas juste un fichier : il est chargé
comme **catalogue structuré et interrogeable** dans BigQuery. C'est le rôle de
BigQuery dans l'architecture — la source des **filtres métier** (région,
difficulté, durée, note) que le backend croisera avec le retrieval vectoriel.

```
   corpus.jsonl ──► GCS (gs://wikiloc-rag-data) ──► BigQuery wikiloc.trails
   (artefact)        (source de vérité)              (catalogue SQL)
```

Deux tables sont exposées, ce qui illustre un choix d'ingénierie réel :

| Table | Type | Mécanisme | Quand l'utiliser |
|---|---|---|---|
| `wikiloc.trails` | **native** | BigQuery copie les données en stockage colonnaire compressé | Catalogue de prod, requêtes fréquentes → c'est celle que le backend lit |
| `wikiloc.trails_ext` | **externe** | BigQuery lit `corpus.jsonl` dans GCS à chaque requête (zéro copie) | Toujours synchro avec le fichier ; plus lent (re-parse le JSON) |

> **Le compromis à connaître.** Table native = données copiées, requêtes
> rapides, mais à recharger quand la source change. Table externe = lecture
> directe de GCS, toujours à jour, mais re-parse le fichier à chaque requête.
> Pour un catalogue stable interrogé souvent → native ; c'est notre choix de
> prod. La table externe est conservée comme démonstration de la lecture
> directe GCS→BigQuery sans étape de chargement.

Exemple — les filtres métier qui alimenteront le reranking, en une requête SQL
sur les 8 807 traces :

```sql
SELECT name, state, dist_km, duration_h_est, rating
FROM `gen-lang-client-0234305874.wikiloc.trails`
WHERE difficulty = 'easy'
  AND duration_h_est <= 2.5      -- « une balade de ~2 h »
  AND rating >= 4.5              -- bien notée (rating NULL exclu d'office)
ORDER BY rating DESC, n_ratings DESC
LIMIT 20;
```

Accès : console web (`console.cloud.google.com/bigquery`, panneau Explorer →
`wikiloc` → `trails`), CLI (`bq query`), ou client Python
(`google-cloud-bigquery`) côté backend — toutes ces voies tapent la même table.

## Pipeline

| Étape | Script / service | Statut |
|---|---|---|
| 1. Scraping | `scrape_descriptions.py` | ✅ |
| 2. Nettoyage & normalisation | `build_corpus.py` → `corpus.jsonl` | ✅ |
| 2b. Cloud : GCS + BigQuery | `infra/setup_gcp.sh` → table `wikiloc.trails` | ✅ |
| 3. Chunking | `chunk_corpus.py` → `chunks.jsonl` (GCS aussi) | ✅ |
| 4a. Choix du modèle (3 sondes mesurées) | `probe_embeddings.py` → `gemini-embedding-001` | ✅ |
| 4b. Embedding des 10 494 chunks | `embed_chunks.py` → `embeddings.jsonl` (GCS aussi) | ✅ |
| 5. Index + retrieval top-k | `search.py` (numpy en mémoire, ~10 ms) | ✅ |
| 6. Harnais d'éval (requêtes qualitatives, jugement du top-k) | | ⬜ |

> Scope réduit assumé (2026-06-10) : NLU, rerank, génération RAG, API, UI et
> déploiement sont volontairement hors périmètre. Le projet démontre une
> seule chose, à fond : un retrieval sémantique cross-lingue **mesuré**.
