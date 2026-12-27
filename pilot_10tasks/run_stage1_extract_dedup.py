#!/usr/bin/env python3
"""Stage 1: FACT citation extraction & deduplication for pilot_10tasks.

Reads pilot_10tasks/raw_10_en.jsonl, uses the repo's exact English extraction
and deduplication prompts from utils/extract.py and utils/deduplicate.py, calls
OpenAI Chat Completions with gpt-5.4-mini (reasoning_effort="low", matching
utils/api.py), and writes deduplicated (task_id, statement, url) pairs to
pilot_10tasks/dedup_pairs.jsonl.

Requires OPENAI_API_KEY in the environment (or in a repo-root .env file).
Does NOT run Stage 3 (support judgment).
"""

import ast
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PILOT_DIR = Path(__file__).resolve().parent
RAW_PATH = PILOT_DIR / "raw_10_en.jsonl"
EXTRACTED_PATH = PILOT_DIR / "extracted.jsonl"
DEDUP_RAW_PATH = PILOT_DIR / "deduplicated.jsonl"
DEDUP_PAIRS_PATH = PILOT_DIR / "dedup_pairs.jsonl"

OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
MODEL = os.environ.get("FACT_MODEL", "gpt-5.4-mini")
MAX_COMPLETION_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "64000"))
HTTP_TIMEOUT_S = int(os.environ.get("LLM_HTTP_TIMEOUT", "600"))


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


def load_prompt_constant(py_file: Path, var_name: str) -> str:
    """Read a module-level string constant verbatim without importing dependencies."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == var_name:
                    return ast.literal_eval(node.value)
    raise KeyError(f"{var_name} not found in {py_file}")


def remove_urls(input_text: str) -> str:
    pattern = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
    return pattern.sub(r"[\1]", input_text)


def clean_escape(input_text: str) -> str:
    input_text = input_text.replace("\\>", ">")
    input_text = input_text.replace("\\<", "<")
    input_text = input_text.replace("\\+", "+")
    input_text = input_text.replace("\\~", "~")
    return input_text


def call_openai(user_prompt: str, api_key: str, max_retries: int = 3) -> str:
    url = f"{OPENAI_BASE_URL}/chat/completions"
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": user_prompt}],
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "reasoning_effort": "low",
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    last_err = None
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:500]
            last_err = RuntimeError(f"OpenAI HTTP {e.code}: {err_body}")
            print(f"  [attempt {attempt}/{max_retries}] {last_err}", file=sys.stderr)
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(2 ** attempt)
                continue
            raise last_err
        except Exception as e:
            last_err = e
            print(f"  [attempt {attempt}/{max_retries}] {e}", file=sys.stderr)
            if attempt < max_retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"OpenAI call failed after {max_retries} attempts: {last_err}")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    load_dotenv_if_present(REPO_ROOT / ".env")
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("ERROR: OPENAI_API_KEY is not set in environment or .env", file=sys.stderr)
        sys.exit(1)

    extract_prompt_en = load_prompt_constant(REPO_ROOT / "utils" / "extract.py", "prompt_template_en")
    dedup_prompt_en = load_prompt_constant(REPO_ROOT / "utils" / "deduplicate.py", "prompt_template_en")

    raw_rows = load_jsonl(RAW_PATH)
    print(f"Loaded {len(raw_rows)} tasks from {RAW_PATH} (model={MODEL})")

    # --- Extract ---
    extracted_by_id = {row["id"]: row for row in load_jsonl(EXTRACTED_PATH)}
    for row in raw_rows:
        task_id = row["id"]
        if task_id in extracted_by_id:
            print(f"[extract] task {task_id}: already cached, skipping")
            continue
        user_prompt = extract_prompt_en.format(report_text=row["article"])
        print(f"[extract] task {task_id}: calling {MODEL}...")
        record = dict(row)
        for attempt in range(1, 4):
            response = call_openai(user_prompt, api_key)
            cleaned = clean_escape(response.replace("```json", "").replace("```", "")).strip()
            try:
                citations = json.loads(cleaned)
                for c in citations:
                    if isinstance(c, dict) and "fact" in c and isinstance(c["fact"], str):
                        c["fact"] = remove_urls(c["fact"])
                record["citations"] = citations
                print(f"[extract] task {task_id}: extracted {len(citations)} citations")
                break
            except Exception as e:
                print(f"[extract] task {task_id} parse error (attempt {attempt}/3): {e!r}", file=sys.stderr)
        else:
            record["citations"] = "extraction failed"
            print(f"[extract] task {task_id}: extraction failed", file=sys.stderr)

        with EXTRACTED_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        extracted_by_id[task_id] = record

    # --- Deduplicate (matching utils/deduplicate.py grouping by url) ---
    dedup_by_id = {row["id"]: row for row in load_jsonl(DEDUP_RAW_PATH)}
    for row in raw_rows:
        task_id = row["id"]
        if task_id in dedup_by_id:
            print(f"[dedup] task {task_id}: already cached, skipping")
            continue
        record = dict(extracted_by_id[task_id])
        citations = record.get("citations")
        if citations == "extraction failed":
            print(f"[dedup] task {task_id}: skipped (extraction failed)")
            record["citations_deduped"] = {}
        elif not citations:
            print(f"[dedup] task {task_id}: 0 citations")
            record["citations_deduped"] = {}
        else:
            citation_groups: dict[str, list[dict]] = {}
            for c in citations:
                url = c.get("url", "")
                citation_groups.setdefault(url, []).append(c)

            citations_deduped: dict[str, dict] = {}
            for url, group in citation_groups.items():
                if len(group) == 1:
                    citations_deduped[url] = {
                        "facts": [group[0]["fact"]],
                        "url_content": None,
                    }
                    continue
                statements = "\n".join(f"{i+1}. {c['fact']}" for i, c in enumerate(group))
                user_prompt = dedup_prompt_en.format(statements=statements)
                deduped_idx = []
                for attempt in range(1, 4):
                    try:
                        response = call_openai(user_prompt, api_key)
                        deduped_idx = json.loads(response.replace("```json", "").replace("```", "").strip())
                        break
                    except Exception as e:
                        print(f"[dedup] task {task_id} url={url} error (attempt {attempt}/3): {e!r}", file=sys.stderr)
                if not deduped_idx or 0 in deduped_idx or len(deduped_idx) > len(group):
                    deduped_idx = list(range(1, len(group) + 1))
                citations_deduped[url] = {
                    "facts": [group[i - 1]["fact"] for i in deduped_idx],
                    "url_content": None,
                }
            record["citations_deduped"] = citations_deduped
            total_pairs = sum(len(v["facts"]) for v in citations_deduped.values())
            print(f"[dedup] task {task_id}: {len(citations)} -> {total_pairs} pairs across {len(citations_deduped)} URLs")

        with DEDUP_RAW_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        dedup_by_id[task_id] = record

    # --- Flatten to pilot_10tasks/dedup_pairs.jsonl ---
    pair_count = 0
    unique_urls = set()
    with DEDUP_PAIRS_PATH.open("w", encoding="utf-8") as f:
        for row in raw_rows:
            task_id = row["id"]
            deduped = dedup_by_id[task_id].get("citations_deduped", {})
            for url, info in deduped.items():
                unique_urls.add(url)
                for statement in info.get("facts", []):
                    pair = {"task_id": task_id, "statement": statement, "url": url}
                    f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    pair_count += 1

    print(f"Done. Wrote {pair_count} deduplicated (task_id, statement, url) pairs "
          f"across {len(unique_urls)} unique URLs to {DEDUP_PAIRS_PATH}")


if __name__ == "__main__":
    main()
