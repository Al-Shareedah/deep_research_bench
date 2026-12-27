#!/usr/bin/env python3
"""Stage 2: Scrape unique URLs from pilot_10tasks/dedup_pairs.jsonl with Jina Reader.

Mirrors utils/api.py's WebScrapingJinaTool (endpoint https://r.jina.ai/{url},
Accept: application/json, Authorization: $JINA_API_KEY, X-Timeout: 60000,
X-With-Generated-Alt: true) and utils/scrape.py's retry/formatting logic, with
explicit HTTP timeout handling.

Writes pilot_10tasks/url_cache.json mapping each unique url -> {status, text, error}.
Requires JINA_API_KEY in the environment (or in a repo-root .env file).
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PILOT_DIR = Path(__file__).resolve().parent
DEDUP_PAIRS_PATH = PILOT_DIR / "dedup_pairs.jsonl"
CACHE_PATH = PILOT_DIR / "url_cache.json"

MAX_RETRIES = 3
HTTP_TIMEOUT_S = 90
MAX_WORKERS = int(os.environ.get("SCRAPE_WORKERS", "6"))


def load_dotenv_if_present(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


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
        except Exception as e:
            last_error = str(e)
        if attempt < MAX_RETRIES:
            time.sleep(1.5 * attempt)

    return url, {"status": "error", "text": "", "error": last_error or "unknown error"}


def main() -> None:
    load_dotenv_if_present(REPO_ROOT / ".env")
    api_key = os.environ.get("JINA_API_KEY", "").strip()
    if not api_key:
        print("ERROR: JINA_API_KEY is not set in environment or .env", file=sys.stderr)
        sys.exit(1)

    if not DEDUP_PAIRS_PATH.exists():
        print(f"ERROR: {DEDUP_PAIRS_PATH} not found. Run run_stage1_extract_dedup.py first.", file=sys.stderr)
        sys.exit(1)

    unique_urls = []
    seen = set()
    with DEDUP_PAIRS_PATH.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            url = json.loads(line)["url"]
            if url and url not in seen:
                seen.add(url)
                unique_urls.append(url)

    cache: dict[str, dict] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    to_scrape = [u for u in unique_urls if u not in cache]
    print(f"Unique URLs: {len(unique_urls)} (already cached: {len(unique_urls) - len(to_scrape)}, to scrape: {len(to_scrape)})")

    if to_scrape:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = {ex.submit(scrape_one, u, api_key): u for u in to_scrape}
            done = 0
            for fut in as_completed(futures):
                url, entry = fut.result()
                cache[url] = entry
                done += 1
                print(f"[{done}/{len(to_scrape)}] {entry['status']:5s} {url}")

        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    ok = sum(1 for u in unique_urls if cache.get(u, {}).get("status") == "ok")
    err = len(unique_urls) - ok
    print(f"Done. Cached {len(unique_urls)} unique URLs to {CACHE_PATH}: {ok} ok, {err} failed/unreachable")


if __name__ == "__main__":
    main()
