#!/usr/bin/env python3
"""Étape 2 — Fusion + nettoyage + normalisation du corpus Wikiloc.

Entrées :
  - randos_mexico_top10000.json  (métadonnées structurées, 8 807 traces)
  - randos_enriched.jsonl        (description + commentaires scrapés)

Sortie :
  - corpus.jsonl  (1 ligne JSON par trace, champs normalisés, texte nettoyé)

Choix notables :
  - Boilerplate retiré par fréquence documentaire : tout paragraphe ≥ 60 car.
    présent dans ≥ 5 descriptions distinctes est considéré comme générique
    (intros promotionnelles, disclaimers) et supprimé. Généralise mieux que
    des regex codées en dur sur les textes déjà repérés.
  - duration_h_est : règle de Naismith adaptée rando (4,5 km/h sur le plat
    + 600 m de dénivelé positif par heure).
  - rating mis à None quand nr == 0 (79 % du corpus n'a aucun avis ;
    un 0 littéral fausserait tout tri par note).
  - near décomposé en (place, state, country) ; « México » et « Mexico »
    unifiés, états rapprochés d'une liste canonique sans tenir compte des
    accents.
"""

import json
import re
import unicodedata
from collections import Counter

TOP_FILE = "randos_mexico_top10000.json"
ENRICHED_FILE = "randos_enriched.jsonl"
OUT_FILE = "corpus.jsonl"

# Paragraphe considéré comme boilerplate s'il est long et très partagé.
BOILERPLATE_MIN_LEN = 60
BOILERPLATE_MIN_DOCS = 5
# Les lignes courtes (en-têtes de template « SEASON: », items de checklist
# « - Sunscreen »…) échappent au seuil de longueur ; on les retire aussi,
# avec un seuil de fréquence plus exigeant pour épargner les toponymes.
SHORT_BOILERPLATE_MIN_DOCS = 20
# Cas extrême découvert par sonde : 230 variantes singleton d'un même
# disclaimer de ~880 car. (traduction automatique → chaque chaîne unique).
# Détection par shingles : un paragraphe dont la majorité des 5-grammes de
# mots apparaissent dans ≥ 5 documents distincts est du boilerplate, même si
# sa chaîne exacte est unique.
SHINGLE_SIZE = 5
SHINGLE_MIN_DOCS = 5
SHINGLE_BOILERPLATE_FRACTION = 0.6
# Les traductions automatiques de Wikiloc produisent des variantes du même
# disclaimer ; un paragraphe proche d'un boilerplate exact (Jaccard sur les
# mots) est retiré aussi.
BOILERPLATE_JACCARD = 0.7

CANONICAL_STATES = [
    "Aguascalientes", "Baja California", "Baja California Sur", "Campeche",
    "Chiapas", "Chihuahua", "Coahuila", "Colima", "Durango", "Guanajuato",
    "Guerrero", "Hidalgo", "Jalisco", "México", "Mexico City", "Michoacán",
    "Morelos", "Nayarit", "Nuevo León", "Oaxaca", "Puebla", "Querétaro",
    "Quintana Roo", "San Luis Potosí", "Sinaloa", "Sonora", "Tabasco",
    "Tamaulipas", "Tlaxcala", "Veracruz", "Yucatán", "Zacatecas",
]

ES_STOPWORDS = {"el", "la", "los", "las", "de", "que", "es", "en", "un",
                "una", "con", "por", "para", "muy", "se", "del"}
EN_STOPWORDS = {"the", "of", "and", "to", "is", "in", "a", "with", "for",
                "it", "this", "that", "we", "you"}
FR_STOPWORDS = {"le", "les", "des", "est", "et", "dans", "une", "pour",
                "sur", "nous", "vous", "avec"}


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn")


STATE_LOOKUP = {strip_accents(s).lower(): s for s in CANONICAL_STATES}
# Alias fréquents dans `near`.
STATE_LOOKUP["coahuila de zaragoza"] = "Coahuila"
STATE_LOOKUP["michoacan de ocampo"] = "Michoacán"
STATE_LOOKUP["veracruz de ignacio de la llave"] = "Veracruz"
STATE_LOOKUP["veracruz-llave"] = "Veracruz"
STATE_LOOKUP["ciudad de mexico"] = "Mexico City"
STATE_LOOKUP["the federal district"] = "Mexico City"
STATE_LOOKUP["distrito federal"] = "Mexico City"
STATE_LOOKUP["estado de mexico"] = "México"
STATE_LOOKUP["state of mexico"] = "México"
STATE_LOOKUP["queretaro de arteaga"] = "Querétaro"


def parse_near(near: str):
    """'Lieu, État (Pays)' -> (place, state, country). Tolère les variantes."""
    near = (near or "").strip()
    country = None
    m = re.search(r"\(([^)]+)\)\s*$", near)
    if m:
        country = m.group(1).strip()
        near = near[: m.start()].strip().rstrip(",")
        if strip_accents(country).lower() == "mexico":
            country = "Mexico"
    parts = [p.strip() for p in near.split(",") if p.strip()]
    state = None
    place = None
    if parts:
        candidate = STATE_LOOKUP.get(strip_accents(parts[-1]).lower())
        if candidate:
            state = candidate
            place = ", ".join(parts[:-1]) or None
        else:
            place = ", ".join(parts)
    return place, state, country


def to_float(s) -> float | None:
    if s in (None, ""):
        return None
    try:
        return float(str(s).replace(",", "."))
    except ValueError:
        return None


def estimate_duration_h(dist_km, slope_m):
    """Naismith adapté rando : 4,5 km/h à plat + 600 m de D+ par heure."""
    if dist_km is None:
        return None
    hours = dist_km / 4.5 + (slope_m or 0) / 600.0
    return round(hours, 2)


def derive_difficulty(duration_h, slope_m):
    if duration_h is None:
        return None
    slope = slope_m or 0
    if duration_h <= 2.5 and slope < 400:
        return "easy"
    if duration_h <= 5 and slope < 900:
        return "moderate"
    if duration_h <= 8 and slope < 1600:
        return "hard"
    return "very_hard"


def detect_lang(text: str) -> str:
    words = re.findall(r"[a-záéíóúüñàâçèêëîïôûœ']+", text.lower())
    if not words:
        return "unk"
    counts = Counter(words)
    scores = {
        "es": sum(counts[w] for w in ES_STOPWORDS),
        "en": sum(counts[w] for w in EN_STOPWORDS),
        "fr": sum(counts[w] for w in FR_STOPWORDS),
    }
    best_lang, best = max(scores.items(), key=lambda kv: kv[1])
    return best_lang if best > 0 else "unk"


def split_paragraphs(text: str):
    return [p.strip() for p in re.split(r"\n+", text) if p.strip()]


def shingles(p: str) -> set:
    words = p.lower().split()
    return {" ".join(words[i:i + SHINGLE_SIZE])
            for i in range(len(words) - SHINGLE_SIZE + 1)}


def normalize_ws(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text).strip()


def main():
    with open(TOP_FILE) as f:
        top = json.load(f)
    enriched = {}
    with open(ENRICHED_FILE) as f:
        for line in f:
            o = json.loads(line)
            enriched[o["id"]] = o

    # Passe 1 : fréquence documentaire des paragraphes (détection boilerplate).
    para_docs = Counter()
    short_docs = Counter()
    shingle_docs = Counter()
    for o in enriched.values():
        desc = o.get("description") or ""
        doc_shingles = set()
        for p in set(split_paragraphs(desc)):
            p = normalize_ws(p)
            if len(p) >= BOILERPLATE_MIN_LEN:
                para_docs[p] += 1
                doc_shingles |= shingles(p)
            else:
                short_docs[p] += 1
        for s in doc_shingles:  # 1 doc = 1 vote par shingle
            shingle_docs[s] += 1
    common_shingles = {s for s, c in shingle_docs.items()
                       if c >= SHINGLE_MIN_DOCS}
    boilerplate = {p for p, c in para_docs.items() if c >= BOILERPLATE_MIN_DOCS}
    short_boilerplate = {p for p, c in short_docs.items()
                         if c >= SHORT_BOILERPLATE_MIN_DOCS}

    # La traduction automatique fragmente un même disclaimer en variantes dont
    # aucune n'atteint seule le seuil : la fréquence doit donc être comptée par
    # famille de variantes (clustering Jaccard), pas par chaîne exacte.
    def jaccard(a: set, b: set) -> float:
        inter = len(a & b)
        union = len(a) + len(b) - inter
        return inter / union if union else 0.0

    clusters = []  # [(word_set représentant, longueur, df cumulée, membres)]
    candidates = sorted(
        ((p, c) for p, c in para_docs.items() if c >= 2),
        key=lambda pc: -pc[1],
    )
    for p, c in candidates:
        words, plen = set(p.lower().split()), len(p)
        for cl in clusters:
            if not 0.6 * cl[1] <= plen <= 1.7 * cl[1]:
                continue
            if jaccard(words, cl[0]) >= BOILERPLATE_JACCARD:
                cl[2] += c
                cl[3].append(p)
                break
        else:
            clusters.append([words, plen, c, [p]])
    for _, _, df, members in clusters:
        if df >= BOILERPLATE_MIN_DOCS:
            boilerplate.update(members)

    seed_word_sets = [(set(p.lower().split()), len(p)) for p in boilerplate]

    def is_boilerplate(p: str) -> bool:
        if not re.search(r"[a-zA-ZÀ-ɏ]", p):
            return True  # aucune lettre : séparateur décoratif (==, ---, …)
        if p in boilerplate or p in short_boilerplate:
            return True
        if len(p) < BOILERPLATE_MIN_LEN:
            return False
        sh = shingles(p)
        if len(sh) >= 8 and \
                len(sh & common_shingles) / len(sh) >= SHINGLE_BOILERPLATE_FRACTION:
            return True
        words = set(p.lower().split())
        plen = len(p)
        for seed_words, seed_len in seed_word_sets:
            if not 0.6 * seed_len <= plen <= 1.7 * seed_len:
                continue
            inter = len(words & seed_words)
            union = len(words) + len(seed_words) - inter
            if union and inter / union >= BOILERPLATE_JACCARD:
                return True
        return False

    # Passe 2 : fusion + normalisation.
    stats = Counter()
    removed_chars = 0
    out = []
    for t in top:
        tid = t["id"]
        e = enriched.get(tid, {})
        desc_raw = e.get("description") or ""
        kept = [normalize_ws(p) for p in split_paragraphs(desc_raw)]
        cleaned = [p for p in kept if not is_boilerplate(p)]
        removed_chars += sum(len(p) for p in kept) - sum(len(p) for p in cleaned)
        description = "\n".join(cleaned)

        dist_km = to_float(t.get("dist"))
        slope_m = int(to_float(t.get("slope")) or 0)
        nr = t.get("nr") or 0
        place, state, country = parse_near(t.get("near", ""))
        duration_h = estimate_duration_h(dist_km, slope_m)
        difficulty = derive_difficulty(duration_h, slope_m)
        lang = detect_lang(description) if description else None

        comments = [
            {"author": c.get("author"), "date": c.get("date"),
             "text": normalize_ws(c.get("text") or "")}
            for c in (e.get("comments") or [])
            if (c.get("text") or "").strip()
        ]

        out.append({
            "id": tid,
            "name": t.get("name"),
            "url": t.get("url"),
            "place": place,
            "state": state,
            "country": country,
            "dist_km": dist_km,
            "slope_m": slope_m,
            "duration_h_est": duration_h,
            "difficulty": difficulty,
            "trailrank": t.get("tr"),
            "rating": t.get("rating") if nr > 0 else None,
            "n_ratings": nr,
            "lat": t.get("lat"),
            "lon": t.get("lon"),
            "author": t.get("author"),
            "thumb": t.get("thumb") or None,
            "description": description or None,
            "lang": lang,
            "comments": comments,
            "n_comments": len(comments),
            "scrape_status": e.get("status", "missing"),
        })

        stats["total"] += 1
        if description:
            stats["with_description"] += 1
        if state:
            stats["with_state"] += 1
        if comments:
            stats["with_comments"] += 1
        stats[f"difficulty_{difficulty}"] += 1
        if lang:
            stats[f"lang_{lang}"] += 1

    with open(OUT_FILE, "w") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"corpus écrit : {OUT_FILE} ({stats['total']} traces)")
    print(f"paragraphes boilerplate détectés : {len(boilerplate)} longs "
          f"+ {len(short_boilerplate)} courts "
          f"({removed_chars:,} caractères retirés)")
    for k in sorted(stats):
        if k != "total":
            print(f"  {k}: {stats[k]}")


if __name__ == "__main__":
    main()
