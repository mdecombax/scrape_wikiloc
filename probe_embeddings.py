#!/usr/bin/env python3
"""Étape 4a — Sondes intrinsèques avant de choisir le modèle d'embedding.

Trois tests, aucun label requis :
  A. Alignement cross-lingue : paires de traductions FR↔EN/ES (domaine rando)
     → cosinus attendu ÉLEVÉ. C'est LA contrainte du projet (requêtes FR,
     corpus 72 % EN / 10 % ES) : un modèle qui échoue ici est éliminé.
  B. Résolution sémantique : paires contrastées (sens opposés, FR vs EN)
     → cosinus attendu BAS. Un modèle qui met tout à 0,9 ne discrimine rien.
     Le signal utile = l'ÉCART entre A et B (séparation), pas les valeurs
     absolues — chaque modèle a sa propre échelle de cosinus.
  C. Voisins réels : échantillon de chunks du corpus + requêtes FR
     qualitatives → top-3 à lire à l'œil. Sanité, pas métrique.

Modèles comparés (Vertex AI, REST + token gcloud) :
  - text-multilingual-embedding-002 (768 d, batch 250)
  - gemini-embedding-001 (3072 d, batch 1 — limite API)
"""

import json
import random
import subprocess
import sys
import time

import numpy as np
import requests

PROJECT_ID = "gen-lang-client-0234305874"
REGION = "us-central1"  # disponibilité des deux modèles
CHUNKS_FILE = "chunks.jsonl"
OUT_FILE = "probe_results.json"
N_SAMPLE_CHUNKS = 250
SEED = 42

# batch limité par les ~20 000 tokens max par requête (chunks ≤ ~350 tokens).
MODELS = {
    "text-multilingual-embedding-002": {"batch": 20},
    "gemini-embedding-001": {"batch": 1},
}

# A — paires alignées (même sens, langues différentes)
ALIGNED = [
    ("balade facile en famille le long de la mer",
     "easy family walk along the sea"),
    ("sentier ombragé, idéal en plein été",
     "shaded trail, ideal in the middle of summer"),
    ("ascension exigeante avec un fort dénivelé",
     "demanding climb with a lot of elevation gain"),
    ("belle vue panoramique au sommet",
     "hermosa vista panorámica en la cima"),
    ("chemin boueux après la pluie",
     "sendero lodoso después de la lluvia"),
    ("randonnée tranquille avec des enfants",
     "quiet hike with kids"),
    ("montée raide dans la forêt de pins",
     "subida empinada por el bosque de pinos"),
    ("cascade impressionnante au bout du sentier",
     "impressive waterfall at the end of the trail"),
]

# B — paires contrastées (sens éloignés/opposés)
CONTRAST = [
    ("balade facile en famille le long de la mer",
     "technical ridge scramble requiring climbing gear"),
    ("sentier ombragé et frais",
     "trail fully exposed to the sun all day"),
    ("boucle courte d'une heure",
     "three-day expedition with high-altitude camping"),
    ("chemin plat et accessible à tous",
     "very steep slope of loose scree"),
    ("forêt humide et brumeuse",
     "arid desert landscape with cacti"),
    ("belle vue panoramique au sommet",
     "ruta dentro de una cueva oscura y estrecha"),
]

# C — requêtes qualitatives FR (le seul terrain où l'embedding est évalué)
QUERIES = [
    "sentier ombragé pour échapper à la chaleur",
    "randonnée faisable avec des enfants",
    "belle vue panoramique au sommet",
    "cascade et baignade",
    "chemin boueux ou glissant par temps de pluie",
]


def get_token() -> str:
    return subprocess.run(["gcloud", "auth", "print-access-token"],
                          capture_output=True, text=True, check=True
                          ).stdout.strip()


class Embedder:
    def __init__(self, model: str, batch: int):
        self.model = model
        self.batch = batch
        self.url = (f"https://{REGION}-aiplatform.googleapis.com/v1/projects/"
                    f"{PROJECT_ID}/locations/{REGION}/publishers/google/"
                    f"models/{model}:predict")
        self.token = get_token()

    def embed(self, texts: list[str], task: str) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), self.batch):
            chunk = texts[i:i + self.batch]
            body = {"instances": [{"content": t, "task_type": task}
                                  for t in chunk]}
            for attempt in range(4):
                r = requests.post(
                    self.url, json=body, timeout=60,
                    headers={"Authorization": f"Bearer {self.token}"})
                if r.status_code == 429:
                    time.sleep(2 ** attempt)
                    continue
                if not r.ok:
                    sys.exit(f"{self.model} HTTP {r.status_code} : "
                             f"{r.text[:500]}")
                break
            else:
                sys.exit(f"quota épuisé sur {self.model}")
            for p in r.json()["predictions"]:
                vecs.append(p["embeddings"]["values"])
        a = np.array(vecs, dtype=np.float32)
        return a / np.linalg.norm(a, axis=1, keepdims=True)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b)


def main():
    # Échantillon de chunks réels, stratifié description/comments.
    random.seed(SEED)
    chunks = [json.loads(l) for l in open(CHUNKS_FILE)]
    desc = [c for c in chunks if c["source"] == "description"]
    comm = [c for c in chunks if c["source"] == "comments"]
    sample = (random.sample(desc, int(N_SAMPLE_CHUNKS * 0.8))
              + random.sample(comm, N_SAMPLE_CHUNKS - int(N_SAMPLE_CHUNKS * 0.8)))

    results = {}
    for model, cfg in MODELS.items():
        print(f"\n{'=' * 70}\nMODÈLE : {model}\n{'=' * 70}")
        emb = Embedder(model, cfg["batch"])

        # A + B — similarité de phrases
        pairs = ALIGNED + CONTRAST
        left = emb.embed([p[0] for p in pairs], "SEMANTIC_SIMILARITY")
        right = emb.embed([p[1] for p in pairs], "SEMANTIC_SIMILARITY")
        sims = [cos(left[i], right[i]) for i in range(len(pairs))]
        a_sims, b_sims = sims[:len(ALIGNED)], sims[len(ALIGNED):]

        print("\nA. Alignement cross-lingue (attendu : élevé)")
        for (fr, xx), s in zip(ALIGNED, a_sims):
            print(f"  {s:.3f}  «{fr}» ↔ «{xx}»")
        print("\nB. Contrastes (attendu : bas)")
        for (fr, xx), s in zip(CONTRAST, b_sims):
            print(f"  {s:.3f}  «{fr}» ↔ «{xx}»")

        sep = min(a_sims) - max(b_sims)
        print(f"\n  aligné   : moyenne {np.mean(a_sims):.3f}  min {min(a_sims):.3f}")
        print(f"  contraste: moyenne {np.mean(b_sims):.3f}  max {max(b_sims):.3f}")
        print(f"  SÉPARATION (min aligné − max contraste) : {sep:+.3f}"
              f"  {'✓' if sep > 0 else '✗ recouvrement'}")

        # C — voisins réels
        print(f"\nC. Voisins réels ({len(sample)} chunks échantillonnés)")
        t0 = time.time()
        docs = emb.embed([c["text"] for c in sample], "RETRIEVAL_DOCUMENT")
        dt = time.time() - t0
        qs = emb.embed(QUERIES, "RETRIEVAL_QUERY")
        neighbors = {}
        for qi, q in enumerate(QUERIES):
            scores = docs @ qs[qi]
            top = np.argsort(-scores)[:3]
            print(f"\n  Requête : «{q}»")
            entries = []
            for rank, di in enumerate(top, 1):
                c = sample[di]
                first = c["text"].split("\n")[0][:70]
                snippet = " ".join(c["text"].split("\n")[1:])[:110]
                print(f"    {rank}. [{scores[di]:.3f}] ({c['source']}) {first}")
                print(f"       {snippet}…")
                entries.append({"chunk_id": c["chunk_id"], "score": float(scores[di]),
                                "source": c["source"], "head": first})
            neighbors[q] = entries

        results[model] = {
            "aligned": {f"{fr} ↔ {xx}": round(s, 4)
                        for (fr, xx), s in zip(ALIGNED, a_sims)},
            "contrast": {f"{fr} ↔ {xx}": round(s, 4)
                         for (fr, xx), s in zip(CONTRAST, b_sims)},
            "aligned_mean": round(float(np.mean(a_sims)), 4),
            "contrast_mean": round(float(np.mean(b_sims)), 4),
            "separation": round(sep, 4),
            "embed_docs_seconds": round(dt, 1),
            "dims": int(docs.shape[1]),
            "neighbors": neighbors,
        }

    with open(OUT_FILE, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nrésultats détaillés : {OUT_FILE}")


if __name__ == "__main__":
    main()
