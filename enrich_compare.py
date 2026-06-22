#!/usr/bin/env python3
"""
Enrichissement structuré des traces + comparaison multi-modèles.

Pour chaque trace (nom + description), on demande au LLM d'extraire des TAGS
structurés (type de paysage, difficulté, etc.) en JSON. On lance la même tâche
sur plusieurs modèles et on compare qualité / latence / coût.

Modèles supportés :
  - deepseek  (deepseek-chat,           OpenAI-compatible)
  - gemini    (gemini-2.5-flash-lite,   OpenAI-compatible)
  - opus      (claude-opus-4-8,         SDK Anthropic) — nécessite ANTHROPIC_API_KEY

Usage :
  ./venv/bin/python enrich_compare.py --limit 10 --models deepseek gemini
  ./venv/bin/python enrich_compare.py --limit 10 --models deepseek gemini opus
"""

import argparse
import json
import os
import random
import re
import time

from dotenv import load_dotenv

load_dotenv()

INPUT = "randos_enriched.jsonl"
OUTPUT = "enrichment_compare.json"

# Prix $/1M tokens (input, output)
PRICING = {
    "deepseek": (0.14, 0.28),
    "gemini": (0.10, 0.40),
    "opus": (5.00, 25.00),
}

OPENAI_COMPATIBLE = {
    "deepseek": ("https://api.deepseek.com", "deepseek-chat", "DEEPSEEK_API_KEY"),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "gemini-2.5-flash-lite",
        "GEMINI_API_KEY",
    ),
}

SYSTEM = "Tu es un expert en randonnée qui structure des données de traces GPS."

PROMPT = """Voici une trace de randonnée. Extrais des métadonnées structurées.

NOM: {name}

DESCRIPTION:
{description}

Réponds UNIQUEMENT avec un objet JSON valide (aucun texte autour), au format exact :
{{
  "landscape_types": [liste parmi: "montagne","forêt","canyon","désert","cascade","rivière","lac","volcan","côte","grotte","prairie"],
  "difficulty": "facile" | "modéré" | "difficile" | "très difficile",
  "suitable_for_beginners": true | false,
  "water_available": true | false,
  "best_seasons": [liste parmi: "printemps","été","automne","hiver"],
  "keywords": [maximum 8 mots-clés courts en français],
  "summary_fr": "résumé en 1 à 2 phrases en français"
}}"""


def parse_json(text):
    """Extrait le JSON même s'il est entouré de ```json ... ``` ou de texte."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        text = m.group(0)
    return json.loads(text)


def call_openai_compatible(model_key, prompt):
    from openai import OpenAI

    base_url, model_id, env_key = OPENAI_COMPATIBLE[model_key]
    client = OpenAI(api_key=os.getenv(env_key), base_url=base_url)
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
        max_tokens=600,
    )
    dt = time.time() - t0
    usage = resp.usage
    return {
        "data": parse_json(resp.choices[0].message.content),
        "in_tokens": usage.prompt_tokens,
        "out_tokens": usage.completion_tokens,
        "latency_s": round(dt, 2),
    }


def call_opus(prompt):
    import anthropic

    client = anthropic.Anthropic()  # lit ANTHROPIC_API_KEY
    t0 = time.time()
    resp = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=1000,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    dt = time.time() - t0
    text = next((b.text for b in resp.content if b.type == "text"), "")
    return {
        "data": parse_json(text),
        "in_tokens": resp.usage.input_tokens,
        "out_tokens": resp.usage.output_tokens,
        "latency_s": round(dt, 2),
    }


def enrich(model_key, prompt, retries=4):
    """Appel avec retry + backoff. Attend plus longtemps sur un 429 (quota/minute)."""
    last_err = None
    for attempt in range(retries + 1):
        try:
            if model_key == "opus":
                return call_opus(prompt)
            return call_openai_compatible(model_key, prompt)
        except Exception as e:  # noqa: BLE001
            last_err = e
            msg = str(e)
            if "429" in msg or "quota" in msg.lower() or "rate" in msg.lower():
                # Google indique le délai exact : "Please retry in 49.8s" -> on le respecte
                m = re.search(r"retry in ([\d.]+)s", msg)
                wait = (float(m.group(1)) + 1.5) if m else min(8 * (attempt + 1), 50)
            else:
                wait = 2 ** attempt + random.uniform(0, 1)  # JSON cassé, réseau, etc.
            if attempt < retries:
                time.sleep(wait)
    raise last_err


def cost(model_key, in_tok, out_tok):
    pin, pout = PRICING[model_key]
    return (in_tok * pin + out_tok * pout) / 1_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--models", nargs="+", default=["deepseek", "gemini"])
    ap.add_argument("--delay", type=float, default=1.0, help="pause entre traces (s)")
    args = ap.parse_args()

    # Charge les traces scrapées avec une description exploitable
    traces = []
    with open(INPUT, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("status") == "ok" and r.get("description"):
                traces.append(r)
            if len(traces) >= args.limit:
                break
    print(f"{len(traces)} traces à enrichir avec : {', '.join(args.models)}\n")

    results = []
    totals = {m: {"in": 0, "out": 0, "lat": 0.0, "errors": 0} for m in args.models}

    for i, t in enumerate(traces, 1):
        prompt = PROMPT.format(name=t["name"], description=t["description"][:4000])
        entry = {"id": t["id"], "name": t["name"], "models": {}}
        line = f"[{i}/{len(traces)}] {t['name'][:40]:42}"
        for m in args.models:
            try:
                res = enrich(m, prompt)
                entry["models"][m] = res
                totals[m]["in"] += res["in_tokens"]
                totals[m]["out"] += res["out_tokens"]
                totals[m]["lat"] += res["latency_s"]
                line += f" | {m}:{res['latency_s']}s"
            except Exception as e:  # noqa: BLE001
                entry["models"][m] = {"error": str(e)}
                totals[m]["errors"] += 1
                line += f" | {m}:ERR"
        results.append(entry)
        print(line, flush=True)
        if i < len(traces):
            time.sleep(args.delay)

    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Récap : coût extrapolé sur 10k traces
    print("\n" + "=" * 64)
    print(f"{'MODÈLE':<12}{'lat. moy':>10}{'coût/10 traces':>18}{'~coût/10k':>14}")
    print("-" * 64)
    n = len(traces)
    for m in args.models:
        tt = totals[m]
        c10 = cost(m, tt["in"], tt["out"])
        avg_lat = tt["lat"] / max(n - tt["errors"], 1)
        print(f"{m:<12}{avg_lat:>9.2f}s{('$'+format(c10,'.4f')):>18}{('$'+format(c10/n*10000,'.2f')):>14}")
    print("=" * 64)
    print(f"\nDétail complet -> {OUTPUT}")


if __name__ == "__main__":
    main()
