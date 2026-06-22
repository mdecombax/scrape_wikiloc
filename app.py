#!/usr/bin/env python3
"""Interface web pour explorer les vecteurs Wikiloc."""

import json
import os
import random
from pathlib import Path

import google.auth
import google.auth.transport.requests as ga_requests
import numpy as np
import requests
from flask import Flask, jsonify, request, render_template

app = Flask(__name__)

PROJECT_ID = "gen-lang-client-0234305874"
REGION = "us-central1"
MODEL = "gemini-embedding-001"
GCS_BUCKET = "wikiloc-rag-data"
CORPUS_FILE = Path("corpus.jsonl")
CHUNKS_FILE = Path("chunks.jsonl")
CACHE_VECS = Path("index_vecs.npy")
CACHE_IDS = Path("index_chunk_ids.json")
EMB_FILE = Path("embeddings.jsonl")


def _ensure_data():
    """Télécharge les artefacts depuis GCS s'ils sont absents (cas Cloud Run)."""
    needed = [CORPUS_FILE, CHUNKS_FILE, CACHE_VECS, CACHE_IDS]
    if all(p.exists() for p in needed):
        return
    from google.cloud import storage
    bucket = storage.Client().bucket(GCS_BUCKET)
    for p in needed:
        if not p.exists():
            print(f"Téléchargement {p.name} depuis GCS…", flush=True)
            bucket.blob(f"corpus/{p.name}").download_to_filename(str(p))


def _build_chunk_cache():
    print("Construction du cache numpy…", flush=True)
    ids, rows = [], []
    with open(EMB_FILE) as f:
        for line in f:
            o = json.loads(line)
            ids.append(o["chunk_id"])
            rows.append(o["vec"])
    vecs = np.array(rows, dtype=np.float32)
    np.save(CACHE_VECS, vecs)
    CACHE_IDS.write_text(json.dumps(ids))


def _load_all():
    trails = {json.loads(l)["id"]: json.loads(l) for l in open(CORPUS_FILE)}
    chunks = {json.loads(l)["chunk_id"]: json.loads(l) for l in open(CHUNKS_FILE)}

    if not CACHE_VECS.exists() or (EMB_FILE.exists() and CACHE_VECS.stat().st_mtime < EMB_FILE.stat().st_mtime):
        _build_chunk_cache()
    chunk_vecs = np.load(CACHE_VECS)
    chunk_ids = json.loads(CACHE_IDS.read_text())

    # Mean pooling par trace + index des indices chunk par trace
    trail_acc = {}
    chunk_idx_by_trail = {}
    for i, cid in enumerate(chunk_ids):
        tid = chunks[cid]["trail_id"]
        trail_acc.setdefault(tid, []).append(chunk_vecs[i])
        chunk_idx_by_trail.setdefault(tid, []).append(i)

    t_ids = list(trail_acc.keys())
    t_mat = np.array([np.mean(trail_acc[tid], axis=0) for tid in t_ids], dtype=np.float32)
    norms = np.linalg.norm(t_mat, axis=1, keepdims=True)
    t_mat /= np.where(norms > 0, norms, 1)
    t_idx = {tid: i for i, tid in enumerate(t_ids)}

    return trails, chunks, chunk_vecs, chunk_ids, t_ids, t_mat, t_idx, chunk_idx_by_trail


print("Chargement des données…", flush=True)
_ensure_data()
TRAILS, CHUNKS, CHUNK_VECS, CHUNK_IDS, T_IDS, T_MAT, T_IDX, CHUNK_IDX_BY_TRAIL = _load_all()
MEAN_VEC = T_MAT.mean(axis=0)
CHUNK_SCORES_CACHE = {}  # query_hash → chunk scores array (évite de recalculer)
MEAN_VEC /= np.linalg.norm(MEAN_VEC)
print(f"Prêt — {len(TRAILS)} randos, vecteurs {T_MAT.shape}", flush=True)


SOURCE_LABELS = {
    "description": "description",
    "comments": "commentaires",
}


def card(tid, score=None, chunk_scores=None):
    t = TRAILS[tid]
    d = {k: t.get(k) for k in [
        "id", "name", "url", "place", "state", "country",
        "dist_km", "slope_m", "duration_h_est", "difficulty",
        "rating", "n_ratings", "thumb", "trailrank",
    ]}
    if score is not None:
        d["score"] = round(float(score), 3)
    if chunk_scores is not None:
        indices = CHUNK_IDX_BY_TRAIL.get(tid, [])
        if indices:
            best_i = max(indices, key=lambda i: chunk_scores[i])
            c = CHUNKS[CHUNK_IDS[best_i]]
            # Retirer la ligne header "Nom — Lieu\n…"
            text = c["text"]
            body = text.split("\n", 1)[1].strip() if "\n" in text else text
            body = " ".join(body.split())  # normaliser les espaces
            paragraphs = [l.strip() for l in body.split("\n") if l.strip()]
            d["best_chunk"] = {
                "paragraphs": paragraphs,
                "source": SOURCE_LABELS.get(c.get("source", ""), c.get("source", "")),
                "score": round(float(chunk_scores[best_i]), 3),
            }
    return d


def embed_query(text):
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    creds.refresh(ga_requests.Request())
    tok = creds.token
    url = (f"https://{REGION}-aiplatform.googleapis.com/v1/projects/"
           f"{PROJECT_ID}/locations/{REGION}/publishers/google/models/"
           f"{MODEL}:predict")
    r = requests.post(
        url, timeout=30,
        headers={"Authorization": f"Bearer {tok}"},
        json={"instances": [{"content": text, "task_type": "RETRIEVAL_QUERY"}]},
    )
    r.raise_for_status()
    v = np.array(r.json()["predictions"][0]["embeddings"]["values"], dtype=np.float32)
    return v / np.linalg.norm(v)


@app.get("/")
def index():
    return render_template("index.html", n_trails=len(TRAILS))


@app.post("/api/search")
def api_search():
    body = request.json or {}
    query = body.get("query", "").strip()
    k = int(body.get("k", 12))
    if not query:
        return jsonify(error="requête vide"), 400
    try:
        q = embed_query(query)
    except Exception as e:
        return jsonify(error=str(e)), 500
    trail_scores = T_MAT @ q
    chunk_scores = CHUNK_VECS @ q  # scores sur tous les chunks → pour trouver le passage gagnant
    top = np.argsort(-trail_scores)[:k]
    return jsonify(results=[card(T_IDS[i], trail_scores[i], chunk_scores) for i in top])


@app.get("/api/similar/<int:trail_id>")
def api_similar(trail_id):
    k = int(request.args.get("k", 12))
    if trail_id not in T_IDX:
        return jsonify(error="rando introuvable"), 404
    idx = T_IDX[trail_id]
    scores = T_MAT @ T_MAT[idx]
    scores[idx] = -1
    top = np.argsort(-scores)[:k]
    return jsonify(
        results=[card(T_IDS[i], scores[i]) for i in top],
        source=card(trail_id),
    )


@app.get("/api/random")
def api_random():
    tid = random.choice(T_IDS)
    idx = T_IDX[tid]
    scores = T_MAT @ T_MAT[idx]
    scores[idx] = -1
    top = np.argsort(-scores)[:12]
    return jsonify(
        results=[card(T_IDS[i], scores[i]) for i in top],
        source=card(tid),
    )


@app.get("/api/outliers")
def api_outliers():
    k = int(request.args.get("k", 12))
    sims = T_MAT @ MEAN_VEC
    top = np.argsort(sims)[:k]
    return jsonify(results=[card(T_IDS[i], 1 - float(sims[i])) for i in top])


@app.get("/api/central")
def api_central():
    k = int(request.args.get("k", 12))
    sims = T_MAT @ MEAN_VEC
    top = np.argsort(-sims)[:k]
    return jsonify(results=[card(T_IDS[i], float(sims[i])) for i in top])


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
