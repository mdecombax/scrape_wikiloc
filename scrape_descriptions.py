#!/usr/bin/env python3
"""
Scrape la description et les commentaires des pages de traces Wikiloc.

Les deux sont rendus côté serveur (SSR) -> on récupère le HTML de la page
et on le parse. Pas d'API, pas d'auth.

Entrée  : randos_mexico_top10000.json  (liste d'objets avec au moins {id, url, name})
Sortie  : randos_enriched.jsonl        (1 ligne JSON par trace, append-only -> reprise gratuite)

Usage :
    python scrape_descriptions.py --limit 10        # test sur 10 traces
    python scrape_descriptions.py                    # tout le fichier d'entrée
    python scrape_descriptions.py --delay 2.0        # 2s entre chaque requête
"""

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup

INPUT_FILE = "randos_mexico_top10000.json"
OUTPUT_FILE = "randos_enriched.jsonl"

HEADERS = {
    # UA réaliste : on évite de se faire bloquer bêtement, sans rien masquer d'autre.
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
}


def load_input(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_done_ids(path):
    """IDs déjà scrapés avec succès -> on les saute (reprise)."""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    done.add(rec["id"])
            except json.JSONDecodeError:
                continue
    return done


def parse_description(soup):
    el = soup.select_one("#trailDescription")
    if el:
        return el.get_text(separator="\n", strip=True)
    return None


def parse_comments(soup):
    comments = []
    for li in soup.select("#comment-list > li.user-comment"):
        text_el = li.select_one("p.commentsText")
        text = text_el.get_text(separator=" ", strip=True) if text_el else None
        if not text:
            continue  # commentaire vide / supprimé

        author_el = li.select_one("span.username a")
        author = author_el.get_text(strip=True) if author_el else None

        user_id = None
        if author_el and author_el.get("href"):
            # .../user.do?id=5637862
            href = author_el["href"]
            if "id=" in href:
                user_id = href.split("id=")[-1].split("&")[0]

        date_el = li.select_one(".comment-date-seen, .comment-date")
        date = date_el.get_text(strip=True) if date_el else None

        comments.append(
            {
                "comment_id": li.get("id", "").replace("comment_", "") or None,
                "author": author,
                "user_id": user_id,
                "date": date,
                "text": text,
                # langue d'origine si Wikiloc l'expose (traduction auto)
                "lang": (text_el.get("data-lang") if text_el else None),
            }
        )
    return comments


def scrape_one(session, url, retries=2):
    last_err = None
    for attempt in range(retries + 1):
        try:
            resp = session.get(url, headers=HEADERS, timeout=20)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "lxml")
                return {
                    "description": parse_description(soup),
                    "comments": parse_comments(soup),
                }
            last_err = f"HTTP {resp.status_code}"
        except requests.RequestException as e:
            last_err = str(e)
        # backoff progressif avant retry
        time.sleep(2 ** attempt + random.uniform(0, 1))
    raise RuntimeError(last_err or "unknown error")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=INPUT_FILE)
    ap.add_argument("--output", default=OUTPUT_FILE)
    ap.add_argument("--limit", type=int, default=None, help="nombre max de traces (test)")
    ap.add_argument("--delay", type=float, default=1.5, help="secondes entre 2 requêtes")
    args = ap.parse_args()

    randos = load_input(args.input)
    done = load_done_ids(args.output)
    print(f"{len(randos)} traces en entrée, {len(done)} déjà faites.")

    todo = [r for r in randos if r["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"À traiter cette session : {len(todo)}\n")

    session = requests.Session()
    ok, ko = 0, 0

    with open(args.output, "a", encoding="utf-8") as out:
        for i, rando in enumerate(todo, 1):
            rid, url = rando["id"], rando["url"]
            name = rando.get("name", "")
            try:
                data = scrape_one(session, url)
                rec = {
                    "id": rid,
                    "url": url,
                    "name": name,
                    "description": data["description"],
                    "comments": data["comments"],
                    "n_comments": len(data["comments"]),
                    "scraped_at": datetime.now(timezone.utc).isoformat(),
                    "status": "ok",
                }
                ok += 1
                desc_len = len(data["description"] or "")
                print(
                    f"[{i}/{len(todo)}] OK  {rid}  "
                    f"desc={desc_len}c  comments={len(data['comments'])}  {name[:40]}"
                )
            except Exception as e:  # noqa: BLE001
                rec = {
                    "id": rid,
                    "url": url,
                    "name": name,
                    "status": "error",
                    "error": str(e),
                    "scraped_at": datetime.now(timezone.utc).isoformat(),
                }
                ko += 1
                print(f"[{i}/{len(todo)}] ERR {rid}  {e}")

            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()  # écrit au fur et à mesure -> rien perdu si on coupe

            # rate-limiting respectueux (sauf après la dernière)
            if i < len(todo):
                time.sleep(args.delay + random.uniform(0, 0.5))

    print(f"\nTerminé. OK={ok}  ERR={ko}  -> {args.output}")


if __name__ == "__main__":
    main()
