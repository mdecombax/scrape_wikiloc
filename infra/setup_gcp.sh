#!/usr/bin/env bash
# Bootstrap GCP du projet Wikiloc RAG — idempotent, rejouable.
# Prérequis : gcloud authentifié (`gcloud auth login`), billing lié au projet.
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-gen-lang-client-0234305874}"
REGION="europe-west1"
BUCKET="gs://wikiloc-rag-data"
DATASET="wikiloc"

gcloud config set project "$PROJECT_ID"

# APIs : stockage (corpus), BigQuery (catalogue), Vertex AI (embeddings + LLM).
gcloud services enable \
  storage.googleapis.com \
  bigquery.googleapis.com \
  aiplatform.googleapis.com

# Bucket = source de vérité des artefacts de données.
# Colocalisé avec le dataset BigQuery (chargement direct GCS -> BQ).
gcloud storage buckets create "$BUCKET" \
  --location="$REGION" --uniform-bucket-level-access 2>/dev/null \
  || echo "bucket déjà présent"

gcloud storage cp corpus.jsonl "$BUCKET/corpus/"
# Chunks (étape 3) : entrée du job d'embeddings (étape 4).
[ -f chunks.jsonl ] && gcloud storage cp chunks.jsonl "$BUCKET/corpus/"
# Embeddings (étape 4b) : vecteurs gemini-embedding-001 normalisés.
[ -f embeddings.jsonl ] && gcloud storage cp embeddings.jsonl "$BUCKET/corpus/"

bq mk --dataset --location="$REGION" \
  --description "Corpus randos Wikiloc Mexique" \
  "$PROJECT_ID:$DATASET" 2>/dev/null || echo "dataset déjà présent"

# --replace : la table reflète toujours le dernier corpus.jsonl.
bq load --replace --source_format=NEWLINE_DELIMITED_JSON --autodetect \
  "$PROJECT_ID:$DATASET.trails" "$BUCKET/corpus/corpus.jsonl"

echo "OK — table $PROJECT_ID:$DATASET.trails prête."
