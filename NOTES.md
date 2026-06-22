# NOTES — journal d'apprentissage

> Compagnon du README : ici on note ce qu'on a *appris* à chaque étape,
> y compris les fausses pistes. Le README ne garde que le résultat défendable.

## 2026-06-09 — Étape 3 (chunking) + correctif nettoyage

### Le « 0 disclaimer résiduel » du README était faux

Mesure de contrôle avant de chunker : `grep "Wikiloc is a support tool"
corpus.jsonl` → **22 occurrences**. Diagnostic : la traduction automatique de
Wikiloc avait fragmenté ce disclaimer en **16 variantes, la plus fréquente à
4 documents** — toutes sous le seuil de 5, donc aucune ne devenait seed, et
la passe Jaccard n'avait aucun seed de cette famille à quoi comparer.

**Leçon 1 — vérifier ses propres claims.** Une affirmation chiffrée dans le
README (« 0 résidu ») doit être re-mesurée après coup, avec une sonde
différente de celle qui a servi à développer le nettoyage.

**Leçon 2 — la dédup floue doit s'appliquer au seuillage, pas après.**
Compter la fréquence par chaîne exacte puis « élargir » par similarité ne
suffit pas : il faut compter la fréquence **par famille de variantes**
(clustering Jaccard des paragraphes répétés, seuil sur la fréquence cumulée).
500 paragraphes candidats (df ≥ 2) → clustering glouton O(n²) trivial.

**Leçon 3 — le bruit court existe aussi.** Le seuil de longueur (≥ 60 car.)
laissait passer des templates entiers en miettes : « RECOMMENDATIONS: » (234
docs), « - Sunscreen » (109), « - Thermal blanket » (82)… Ajout d'un seuil de
fréquence dédié aux lignes courtes (≥ 20 docs, plus strict pour épargner les
toponymes) + suppression des lignes sans lettre (`==`).

Bilan : 543 650 → **860 858 caractères retirés** (~16 % du texte), 70
descriptions révélées 100 % template (devenues vides, 6 500 → 6 430 avec
description). Corpus rechargé dans GCS + BigQuery (`--replace`).

### Chunking (`chunk_corpus.py`)

- Calibrage sur mesure réelle : p50 = 42 mots, p90 = 292, max = 3 953 →
  limite à 220 mots (~290 tokens), découpe par paragraphes regroupés.
- **En-tête contextuel** (`nom — lieu, état, Mexico`) préfixé à chaque chunk :
  technique « contextual chunk headers », un passage isolé reste rattachable
  à sa rando/région dans l'espace vectoriel.
- Bug attrapé par les stats de sortie : max = 1 319 mots après la première
  passe → paragraphes sans ponctuation finale (listes) insécables à la
  phrase. Repli par tranches de mots. **Toujours imprimer la distribution de
  sortie, c'est elle qui a révélé le bug.**
- Commentaires en chunks séparés (`source: "comments"`) : pondérables à part
  au retrieval ; 33 traces n'ont que ça comme texte.
- 2 344 traces sans texte → zéro chunk, assumé : atteignables par filtres
  métier BigQuery uniquement.
- Résultat : **10 651 chunks** (8 592 desc + 2 059 comments), p50 = 82 mots,
  max = 264. Poussé sur GCS (`gs://wikiloc-rag-data/corpus/chunks.jsonl`).

### Décision produit (2026-06-10) — mode debug retrieval

Chaque carte-résultat pourra afficher (toggle debug, masqué par défaut) le
**chunk gagnant** : texte brut, `chunk_id`, `source` (description/comments),
score. L'API `POST /recommend` renverra donc `debug.matched_chunks` par
résultat. Raison : quand une reco est mauvaise, c'est le seul moyen de savoir
si le coupable est le retrieval (mauvais chunk remonté) ou la génération
(bon chunk mal interprété). À câbler aux étapes 9 (API) et 11 (UI).

## 2026-06-10 — Pivot de scope + design d'éval (débat socratique)

### Le pivot

Décision : **couper la couche produit** (NLU, rerank, justifications RAG,
API, UI, déploiement). Le projet devient : embeddings + retrieval top-k +
harnais d'éval + README. Raison : c'est la partie la plus défendable, et un
retrieval *mesuré honnêtement* vaut plus qu'un produit complet non évalué.

### Le débat (agent socratique) — ce qui en est sorti

Point de départ : « comment scorer mes embeddings ? ». J'avais identifié
seul le problème des **jugements incomplets** : un résultat non annoté mais
parfait est compté comme une erreur par Recall@k. Le débat a déplié quatre
conclusions, chacune arrachée à une objection :

1. **« Bon embedding » n'a pas de sens hors tâche.** Un embedding est une
   géométrie : il rapproche selon UN axe appris (le lexico-sémantique). La
   question d'ingénieur n'est pas « mes embeddings sont-ils bons » mais
   « quelle part du travail revient à la similarité, et comment je la teste ».
2. **L'embedding capture le discours, pas le réel.** « Accessible à tous »
   écrit par un trailer ≠ rando facile ; le dénivelé, lui, ne ment pas.
   D'où la coupe : **attributs durs → filtres SQL ; qualitatif
   non-structurable (ombragé, vue, enfants, foule, boue) → similarité**.
   C'est sur le qualitatif seul que l'embedding gagne son droit d'exister —
   et donc qu'on l'évalue.
3. **Juger ce qui est renvoyé, pas une liste fermée.** Pré-annoter « sur la
   requête X, la rando A doit sortir » reproduit le problème des jugements
   incomplets (corpus plein de quasi-doublons : B non annotée mais tout
   aussi bonne → punie à tort). Forme correcte : top-k réel → chaque
   résultat jugé pertinent oui/non. Main d'abord, LLM-judge ensuite.
   Corollaire : pas de « doit sortir en premier » — la cible est « le top-k
   contient du pertinent », pas la position d'un élu.
4. **La vérité qualitative est une convention posée, pas un fait déterré.**
   « Ombragé » est *ma* lecture des commentaires. L'obligation qui en
   découle : **documenter les critères d'annotation** et les versionner avec
   le jeu de requêtes.

Limite à garder en tête (non résolue, assumée) : le LLM-judge a ses biais
(circularité si même famille de modèle, position, longueur) → juge d'une
famille différente, et calibration sur l'échantillon jugé à la main.

## 2026-06-10 (suite) — Étape 4a : sondes d'embedding + 3e round de nettoyage

### Les sondes (`probe_embeddings.py`)

Trois tests sans labels sur 2 modèles Vertex. Résultats :
- **A. Cross-lingue** (8 paires de traductions FR↔EN/ES) : gemini 0,957 moy.
  vs text-multilingual 0,879. Les deux passent.
- **B. Contrastes** : séparation +0,139 (gemini) vs +0,119. Leçon au passage :
  les cosinus absolus ne se comparent pas entre modèles (échelles propres) —
  seul l'écart aligné/contraste est un signal.
- **C. Voisins réels** (250 chunks, 5 requêtes qualitatives FR) : gemini
  nettement plus précis (« almost no sun exposure » en #1 sur « ombragé »,
  « too much mud and mire » sur « boueux »). text-multilingual fait remonter
  des chunks-titre et du bruit.

**Verdict : `gemini-embedding-001`** (3 072 dims, batch API = 1 seule
instance/requête — plus lent à indexer, accepté).

### La sonde C a (encore) attrapé le nettoyage en défaut

Le voisin #3 de « ombragé » était… un disclaimer : « Wikiloc is a land
navigation tool… ». Mesure : **232 occurrences, 230 variantes distinctes,
quasi toutes df = 1**. La traduction automatique rend chaque chaîne unique →
invisible pour la fréquence exacte ET pour le clustering des répétés (df ≥ 2).

Correctif : **détection par shingles** (5-grammes de mots). Un paragraphe
dont ≥ 60 % des 5-grammes apparaissent dans ≥ 5 documents = boilerplate,
même si sa chaîne est unique. Contrôle anti-faux-positifs : les 1 143
paragraphes attrapés en propre par cette règle sont tous du template
(échantillon lu à la main ; 1 cas limite : un timing semi-spécifique noyé
dans du template d'auteur).

Bilan cumulé du nettoyage : 543 k → 861 k → **1 112 397 caractères retirés
(~21 % du brut)**, résidu 3 variantes extrêmes. Chunks : 10 494 (p50 = 77
mots). GCS + BigQuery rechargés.

**Leçon (la même, trois fois)** : exact → famille → shingles, chaque sonde
nouvelle a révélé une famille plus dégénérée. Une sonde conçue pour juger
les embeddings a jugé les *données*. C'est exactement pour ça qu'on mesure
au lieu de déclarer.

### Question ouverte pour le harnais d'éval

~1 500 chunks « quasi-vides » (en-tête + ligne-titre) existent. La sonde C
les a vus remonter sur text-multilingual mais pas sur gemini. À trancher par
la mesure : aident-ils (couverture des traces sans texte) ou polluent-ils ?

## 2026-06-10 (suite 2) — Étapes 4b + 5 : embedding complet et retrieval

### Embedding (`embed_chunks.py`)

10 494/10 494 chunks embeddés en 103 min, zéro échec (gemini-embedding-001,
RETRIEVAL_DOCUMENT, 8 threads — l'API n'accepte qu'1 instance/requête pour ce
modèle). Reprise append-only comme le scraper. Vecteurs **normalisés à
l'écriture** → produit scalaire = cosinus directement. 320 Mo, poussé sur GCS.

### Retrieval (`search.py`)

- Index = matrice numpy en mémoire (10 494 × 3 072 ≈ 129 Mo float32),
  cache .npy construit au premier lancement (re-parser 320 Mo de JSON à
  chaque requête serait stupide). **Recherche : ~9 ms** par produit
  matriciel brut. FAISS/pgvector/Vertex Vector Search seraient du
  sur-équipement à cette échelle — choisir l'outil à l'échelle du problème.
- Agrégation chunk → trace par **score max** (si UN passage colle, la trace
  est pertinente ; la moyenne re-noierait ce que le chunking a isolé).
- Requêtes RETRIEVAL_QUERY (asymétrie requête/document gérée par le modèle).

Premier test réel, requête « sentier ombragé pour échapper à la chaleur,
faisable avec des enfants » : les 3 traces parlent d'enfants (avec âges) ou
d'ombre — le #3 gagne sur un chunk « covered with oaks and pines that will
protect you from the sun's rays ». **Cross-lingue FR→EN validé sur corpus
complet.** À noter pour l'éval : les scores top se tassent (0,717–0,719),
la valeur absolue du cosinus ne discriminera pas — encore un argument pour
juger la pertinence du top-k plutôt que seuiller le score.

### Prochaine étape

Étape 6 — le harnais d'éval : ~30 requêtes qualitatives FR, critères
d'annotation écrits, jugement à la main du top-3 renvoyé (pertinent
oui/non), puis LLM-judge calibré sur cet échantillon.
