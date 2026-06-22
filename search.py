#!/usr/bin/env python3
"""Étape 5 — Retrieval top-k : requête FR → chunks → traces.

Usage :
  python search.py "sentier ombragé avec des enfants"            # top-3 traces
  python search.py -k 5 --show-chunks "belle vue panoramique"

Architecture assumée (scope du projet) :
  - Index = matrice numpy en mémoire (10 494 × 3 072 float32 ≈ 129 Mo).
    À cette échelle, FAISS/pgvector seraient du sur-équipement : un produit
    matriciel brut répond en ~10 ms. Choisir l'outil à l'échelle du problème.
  - Premier lancement : construit un cache .npy depuis embeddings.jsonl
    (parse JSON 320 Mo ~1 fois, ensuite chargement en <1 s).
  - Agrégation chunk → trace par score MAX : si UN passage colle à la
    requête, la trace est pertinente ; une moyenne re-noierait le signal
    que le chunking a isolé.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests

PROJECT_ID = "gen-lang-client-0234305874"
REGION = "us-central1"
MODEL = "gemini-embedding-001"
EMB_FILE = Path("embeddings.jsonl")
CACHE_VECS = Path("index_vecs.npy")
CACHE_IDS = Path("index_chunk_ids.json")
CHUNKS_FILE = Path("chunks.jsonl")
CORPUS_FILE = Path("corpus.jsonl")


def build_cache():
    print("construction du cache numpy (premier lancement)…", file=sys.stderr)
    ids, rows = [], []
    with open(EMB_FILE) as f:
        for line in f:
            o = json.loads(line)
            ids.append(o["chunk_id"])
            rows.append(o["vec"])
    vecs = np.array(rows, dtype=np.float32)
    np.save(CACHE_VECS, vecs)
    CACHE_IDS.write_text(json.dumps(ids))


def load_index():
    if not CACHE_VECS.exists() or \
            CACHE_VECS.stat().st_mtime < EMB_FILE.stat().st_mtime:
        build_cache()
    vecs = np.load(CACHE_VECS)
    ids = json.loads(CACHE_IDS.read_text())
    return ids, vecs


def embed_query(text: str) -> np.ndarray:
    tok = subprocess.run(["gcloud", "auth", "print-access-token"],
                         capture_output=True, text=True, check=True
                         ).stdout.strip()
    url = (f"https://{REGION}-aiplatform.googleapis.com/v1/projects/"
           f"{PROJECT_ID}/locations/{REGION}/publishers/google/models/"
           f"{MODEL}:predict")
    r = requests.post(url, timeout=30,
                      headers={"Authorization": f"Bearer {tok}"},
                      json={"instances": [{"content": text,
                                           "task_type": "RETRIEVAL_QUERY"}]})
    r.raise_for_status()
    v = np.array(r.json()["predictions"][0]["embeddings"]["values"],
                 dtype=np.float32)
    return v / np.linalg.norm(v)


def search(query: str, k_trails: int = 3, k_chunks: int = 20):
    """Top-k chunks → agrégation par trace (score max). Renvoie la liste
    [(trail, score, [chunks gagnants])] triée."""
    ids, vecs = load_index()
    chunks = {json.loads(l)["chunk_id"]: json.loads(l)
              for l in open(CHUNKS_FILE)}
    trails = {json.loads(l)["id"]: json.loads(l) for l in open(CORPUS_FILE)}

    q = embed_query(query)
    t0 = time.time()
    scores = vecs @ q
    top = np.argsort(-scores)[:k_chunks]
    dt_ms = (time.time() - t0) * 1000

    by_trail = {}
    for i in top:
        c = chunks[ids[i]]
        s = float(scores[i])
        e = by_trail.setdefault(c["trail_id"], {"score": s, "chunks": []})
        e["score"] = max(e["score"], s)
        e["chunks"].append((c, s))
    ranked = sorted(by_trail.items(), key=lambda kv: -kv[1]["score"])
    results = [(trails[tid], e["score"], e["chunks"])
               for tid, e in ranked[:k_trails]]
    return results, dt_ms


def search_chunks(query: str, k: int = 3):
    """Top-k CHUNKS (sans agrégation), avec leur trace parente."""
    ids, vecs = load_index()
    chunks = {json.loads(l)["chunk_id"]: json.loads(l)
              for l in open(CHUNKS_FILE)}
    trails = {json.loads(l)["id"]: json.loads(l) for l in open(CORPUS_FILE)}
    q = embed_query(query)
    t0 = time.time()
    scores = vecs @ q
    top = np.argsort(-scores)[:k]
    dt_ms = (time.time() - t0) * 1000
    return [(chunks[ids[i]], float(scores[i]),
             trails[chunks[ids[i]]["trail_id"]]) for i in top], dt_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=3, help="nb de traces (défaut 3)")
    ap.add_argument("--show-chunks", action="store_true",
                    help="afficher le texte des chunks gagnants")
    ap.add_argument("--by-chunk", action="store_true",
                    help="classer par chunk (pas par trace) : les k meilleurs "
                         "chunks en texte intégral + leur rando parente")
    args = ap.parse_args()

    if args.by_chunk:
        results, dt_ms = search_chunks(args.query, k=args.k)
        print(f"requête : «{args.query}»  (recherche {dt_ms:.0f} ms)\n")
        for rank, (c, s, t) in enumerate(results, 1):
            loc = ", ".join(p for p in [t.get("place"), t.get("state")] if p)
            facts = (f"{t['dist_km']} km · {t['slope_m']} m D+ · "
                     f"~{t['duration_h_est']} h · {t['difficulty']}")
            rating = (f" · ★{t['rating']} ({t['n_ratings']} avis)"
                      if t.get("rating") else "")
            print(f"{'─' * 72}")
            print(f"{rank}. CHUNK {c['chunk_id']} ({c['source']})  "
                  f"score {s:.3f}")
            print(f"   Rando : {t['name']}")
            print(f"   {loc} — {facts}{rating}")
            print(f"   {t['url']}\n")
            for line in c["text"].split("\n"):
                print(f"   | {line}")
            print()
        return

    results, dt_ms = search(args.query, k_trails=args.k)
    print(f"requête : «{args.query}»  (recherche {dt_ms:.0f} ms)\n")
    for rank, (t, score, won) in enumerate(results, 1):
        facts = (f"{t['dist_km']} km · {t['slope_m']} m D+ · "
                 f"~{t['duration_h_est']} h · {t['difficulty']}")
        loc = ", ".join(p for p in [t.get("place"), t.get("state")] if p)
        rating = (f" · ★{t['rating']} ({t['n_ratings']} avis)"
                  if t.get("rating") else "")
        print(f"{rank}. [{score:.3f}] {t['name']}")
        print(f"   {loc} — {facts}{rating}")
        print(f"   {t['url']}")
        for c, s in won:
            head = f"      └ chunk {c['chunk_id']} ({c['source']}) [{s:.3f}]"
            if args.show_chunks:
                body = " ".join(c["text"].split("\n")[1:])[:300]
                print(f"{head}\n        {body}…")
            else:
                print(head)
        print()


if __name__ == "__main__":
    main()
