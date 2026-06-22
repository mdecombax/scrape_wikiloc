#!/usr/bin/env python3
"""Étape 3 — Chunking du corpus avant embeddings.

Entrée :
  - corpus.jsonl   (étape 2 : 1 trace par ligne, texte nettoyé)

Sortie :
  - chunks.jsonl   (1 chunk par ligne : unité d'embedding)

Choix notables :
  - Découpe par paragraphes, regroupés en chunks de MAX_WORDS mots maximum
    (~290 tokens) : on ne coupe jamais au milieu d'un paragraphe, sauf si un
    paragraphe seul dépasse la limite (alors découpe à la phrase). La médiane
    des descriptions étant à 42 mots, la majorité reste en un seul chunk.
  - Chaque chunk est préfixé d'un en-tête contextuel (nom + localisation) :
    un chunk isolé du milieu d'une longue description doit rester rattachable
    à sa randonnée par l'embedding (« contextual chunk headers »).
  - Les commentaires de randonneurs forment des chunks séparés (source =
    "comments") : signal sémantique réel (conditions de terrain, vécu) mais
    de nature différente de la description de l'auteur — le retrieval peut
    les pondérer différemment. 33 traces n'ont que ça comme texte.
  - Les traces sans aucun texte ne produisent pas de chunk : elles restent
    atteignables par les filtres métier (état, difficulté, durée) côté
    BigQuery, pas par la recherche vectorielle.
"""

import json
import re

IN_FILE = "corpus.jsonl"
OUT_FILE = "chunks.jsonl"

# ~290 tokens pour 220 mots : dans la fenêtre 200-400 tokens visée, marge
# comprise, pour les modèles d'embedding multilingues envisagés (étape 4).
MAX_WORDS = 220
# En dessous, un chunk orphelin en fin de description est fusionné avec le
# précédent même si le total dépasse un peu MAX_WORDS (évite les miettes).
MIN_TAIL_WORDS = 30

SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def header(t: dict) -> str:
    loc = ", ".join(p for p in [t.get("place"), t.get("state")] if p)
    return f"{t['name']} — {loc}, Mexico" if loc else f"{t['name']} — Mexico"


def split_oversized(paragraph: str, max_words: int) -> list[str]:
    """Découpe un paragraphe trop long à la phrase, en blocs <= max_words.

    Repli : une « phrase » sans ponctuation finale (liste, texte d'un seul
    tenant) qui dépasse encore la limite est tranchée par paquets de mots.
    """
    sentences = []
    for sent in SENT_SPLIT.split(paragraph):
        words = sent.split()
        if len(words) > max_words:
            sentences.extend(" ".join(words[i:i + max_words])
                             for i in range(0, len(words), max_words))
        else:
            sentences.append(sent)

    parts, current, count = [], [], 0
    for sent in sentences:
        w = len(sent.split())
        if current and count + w > max_words:
            parts.append(" ".join(current))
            current, count = [], 0
        current.append(sent)
        count += w
    if current:
        parts.append(" ".join(current))
    return parts


def pack(paragraphs: list[str], max_words: int) -> list[str]:
    """Regroupe des paragraphes en chunks <= max_words (sans couper)."""
    units = []
    for p in paragraphs:
        if len(p.split()) > max_words:
            units.extend(split_oversized(p, max_words))
        else:
            units.append(p)

    chunks, current, count = [], [], 0
    for u in units:
        w = len(u.split())
        if current and count + w > max_words:
            chunks.append("\n".join(current))
            current, count = [], 0
        current.append(u)
        count += w
    if current:
        tail = "\n".join(current)
        if chunks and count < MIN_TAIL_WORDS:
            chunks[-1] += "\n" + tail
        else:
            chunks.append(tail)
    return chunks


def main():
    n_trails = n_with_chunks = 0
    out = []
    sizes = []
    by_source = {"description": 0, "comments": 0}

    with open(IN_FILE) as f:
        for line in f:
            t = json.loads(line)
            n_trails += 1
            head = header(t)
            seq = 0

            desc = t.get("description") or ""
            paragraphs = [p for p in desc.split("\n") if p.strip()]
            for body in pack(paragraphs, MAX_WORDS):
                text = f"{head}\n{body}"
                out.append({
                    "chunk_id": f"{t['id']}#{seq}",
                    "trail_id": t["id"],
                    "source": "description",
                    "seq": seq,
                    "text": text,
                    "n_words": len(text.split()),
                })
                by_source["description"] += 1
                sizes.append(out[-1]["n_words"])
                seq += 1

            comments = [c["text"] for c in t.get("comments") or [] if c.get("text")]
            for body in pack(comments, MAX_WORDS):
                text = f"{head}\nHiker comments:\n{body}"
                out.append({
                    "chunk_id": f"{t['id']}#{seq}",
                    "trail_id": t["id"],
                    "source": "comments",
                    "seq": seq,
                    "text": text,
                    "n_words": len(text.split()),
                })
                by_source["comments"] += 1
                sizes.append(out[-1]["n_words"])
                seq += 1

            if seq:
                n_with_chunks += 1

    with open(OUT_FILE, "w") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    sizes.sort()
    def pct(p):
        return sizes[int(p / 100 * len(sizes))]

    print(f"chunks écrits : {OUT_FILE} ({len(out)} chunks)")
    print(f"  traces couvertes : {n_with_chunks}/{n_trails} "
          f"({n_trails - n_with_chunks} sans texte → filtres métier seulement)")
    print(f"  par source : {by_source}")
    print(f"  mots/chunk — p50={pct(50)}, p90={pct(90)}, max={sizes[-1]}")
    multi = {}
    for row in out:
        multi[row["trail_id"]] = multi.get(row["trail_id"], 0) + 1
    n_multi = sum(1 for v in multi.values() if v > 1)
    print(f"  traces multi-chunks : {n_multi}")


if __name__ == "__main__":
    main()
