#!/usr/bin/env python3
"""Étape 4b — Embedding des chunks avec gemini-embedding-001 (Vertex AI).

Entrée :  chunks.jsonl
Sortie :  embeddings.jsonl  (1 ligne = {chunk_id, vec}) — append-only :
          relancer le script reprend là où il s'est arrêté (même réflexe que
          le scraper ; indispensable avec 10 494 requêtes, l'API n'acceptant
          qu'une instance par appel pour ce modèle).

Choix :
  - task_type RETRIEVAL_DOCUMENT (les requêtes utiliseront RETRIEVAL_QUERY).
  - Vecteurs normalisés à l'écriture → le produit scalaire EST le cosinus.
  - Petit pool de threads (l'API tient ~quelques req/s sans 429).
"""

import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

PROJECT_ID = "gen-lang-client-0234305874"
REGION = "us-central1"
MODEL = "gemini-embedding-001"
IN_FILE = "chunks.jsonl"
OUT_FILE = "embeddings.jsonl"
WORKERS = 8

URL = (f"https://{REGION}-aiplatform.googleapis.com/v1/projects/{PROJECT_ID}"
       f"/locations/{REGION}/publishers/google/models/{MODEL}:predict")

_token = None
_token_ts = 0.0
_token_lock = threading.Lock()


def token() -> str:
    global _token, _token_ts
    with _token_lock:
        if _token is None or time.time() - _token_ts > 1800:
            _token = subprocess.run(
                ["gcloud", "auth", "print-access-token"],
                capture_output=True, text=True, check=True).stdout.strip()
            _token_ts = time.time()
        return _token


def embed_one(chunk: dict) -> dict | None:
    body = {"instances": [{"content": chunk["text"],
                           "task_type": "RETRIEVAL_DOCUMENT"}]}
    for attempt in range(6):
        try:
            r = requests.post(URL, json=body, timeout=60,
                              headers={"Authorization": f"Bearer {token()}"})
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        if not r.ok:
            print(f"  ERREUR {chunk['chunk_id']} HTTP {r.status_code}: "
                  f"{r.text[:200]}", file=sys.stderr)
            return None
        vals = r.json()["predictions"][0]["embeddings"]["values"]
        v = np.array(vals, dtype=np.float32)
        v /= np.linalg.norm(v)
        return {"chunk_id": chunk["chunk_id"],
                "vec": [round(float(x), 6) for x in v]}
    print(f"  ABANDON {chunk['chunk_id']} (retries épuisés)", file=sys.stderr)
    return None


def main():
    chunks = [json.loads(l) for l in open(IN_FILE)]
    done = set()
    try:
        with open(OUT_FILE) as f:
            for line in f:
                done.add(json.loads(line)["chunk_id"])
    except FileNotFoundError:
        pass
    todo = [c for c in chunks if c["chunk_id"] not in done]
    print(f"{len(chunks)} chunks, {len(done)} déjà faits, {len(todo)} à embedder")

    write_lock = threading.Lock()
    n_ok = 0
    t0 = time.time()
    with open(OUT_FILE, "a") as out, ThreadPoolExecutor(WORKERS) as pool:
        for res in pool.map(embed_one, todo):
            if res is None:
                continue
            with write_lock:
                out.write(json.dumps(res) + "\n")
                out.flush()
                n_ok += 1
                if n_ok % 500 == 0:
                    rate = n_ok / (time.time() - t0)
                    eta = (len(todo) - n_ok) / rate / 60
                    print(f"  {n_ok}/{len(todo)} ({rate:.1f}/s, ETA {eta:.0f} min)",
                          flush=True)

    print(f"terminé : {n_ok} embeddings ajoutés à {OUT_FILE} "
          f"en {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
