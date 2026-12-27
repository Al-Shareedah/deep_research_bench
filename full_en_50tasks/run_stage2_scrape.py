#!/usr/bin/env python3
"""Stage 2: Scrape remaining uncached unique URLs for all 50 English tasks using Jina Reader.

- Pre-populates full_en_50tasks/url_cache.json from pilot_10tasks/url_cache.json
  so the 185 already-cached URLs are NOT re-scraped.
- Scrapes only remaining uncached unique URLs from full_en_50tasks/dedup_pairs.jsonl.
- Saves progress incrementally (every 10 completed URLs and at the end).
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from nrp_client import load_dotenv  # noqa: E402

PILOT_CACHE_PATH = REPO_ROOT / "pilot_10tasks" / "url_cache.json"
DEDUP_PAIRS_PATH = SCRIPT_DIR / "dedup_pairs.jsonl"
CACHE_PATH = SCRIPT_DIR / "url_cache.json"

MAX_RETRIES = 3
HTTP_TIMEOUT_S = 90
MAX_WORKERS = int(os.environ.get("SCRAPE_WORKERS", "8"))


def scrape_one(url: str, api_key: str) -> tuple[str, dict]:
    jina_url = f"https://r.jina.ai/{url}"
    headers = {
        "Accept": "application/json",
        "Authorization": api_key,
        "X-Timeout": "60000",
        "X-With-Generated-Alt": "true",
    }
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        req = urllib.request.Request(jina_url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Jina AI Reader Failed for {url}: {resp.status}")
                body = json.loads(resp.read().decode("utf-8"))
            data = body.get("data", {})
            title = data.get("title", "") or ""
            description = data.get("description", "") or ""
            content = data.get("content", "") or ""
            text = f"{title}\n\n{description}\n\n{content}"
            return url, {"status": "ok", "text": text, "error": None}
        except urllib.error.HTTPError as e:
            last_error = f"Jina AI Reader Failed for {url}: HTTP {e.code}"
            if e.code in (404, 410, 422, 451):
                break
        except Exception as e:
            last_error = str(e)
        if attempt < MAX_RETRIES:
            time.sleep(1.5 * attempt)

    return url, {"status": "error", "text": "", "error": last_error or "unknown error"}


def save_cache(cache: dict[str, dict]) -> None:
    tmp = CACHE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    tmp.replace(CACHE_PATH)


def main() -> None:
    load_dotenv()
    api_key = os.environ.get("JINA_API_KEY", "").strip()
    if not api_key:
        print("ERROR: JINA_API_KEY is not set in environment or .env", file=sys.stderr)
        sys.exit(1)

    if not DEDUP_PAIRS_PATH.exists():
        print(f"ERROR: {DEDUP_PAIRS_PATH} not found. Run Stage 1 first.", file=sys.stderr)
        sys.exit(1)

    # Load existing cache or seed from pilot_10tasks/url_cache.json
    cache: dict[str, dict] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        print(f"Loaded existing {CACHE_PATH} with {len(cache)} URLs")
    if PILOT_CACHE_PATH.exists():
        pilot_cache = json.loads(PILOT_CACHE_PATH.read_text(encoding="utf-8"))
        added = 0
        for u, v in pilot_cache.items():
            if u not in cache:
                cache[u] = v
                added += 1
        if added:
            print(f"Pre-populated {added} URLs from {PILOT_CACHE_PATH}")
            save_cache(cache)

    unique_urls = []
    seen = set()
    with DEDUP_PAIRS_PATH.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            url = json.loads(line).get("url", "")
            if url and url not in seen:
                seen.add(url)
                unique_urls.append(url)

    to_scrape = [u for u in unique_urls if u not in cache]
    print(f"Total unique URLs in 50 tasks: {len(unique_urls)} (already cached: {len(unique_urls) - len(to_scrape)}, to scrape: {len(to_scrape)})")

    if to_scrape:
        done = 0
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = {ex.submit(scrape_one, u, api_key): u for u in to_scrape}
            for fut in as_completed(futures):
                url, entry = fut.result()
                cache[url] = entry
                done += 1
                print(f"[{done}/{len(to_scrape)}] {entry['status']:5s} {url}")
                if done % 10 == 0:
                    save_cache(cache)
        save_cache(cache)

    ok = sum(1 for u in unique_urls if cache.get(u, {}).get("status") == "ok")
    err = len(unique_urls) - ok
    print(f"\nDone Stage 2. Unique URLs: {len(unique_urls)} | ok: {ok} | failed/unreachable: {err}")
    print(f"Saved to {CACHE_PATH}")


if __name__ == "__main__":
    main()
