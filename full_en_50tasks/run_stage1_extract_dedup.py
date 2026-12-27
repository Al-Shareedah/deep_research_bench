#!/usr/bin/env python3
"""Stage 1: Extract & deduplicate citations for all 50 English tasks (IDs 51-100).

- Reuses tasks 51-60 verbatim from pilot_10tasks/dedup_pairs.jsonl.
- Runs extraction & deduplication with deepseek (NRP endpoint, temperature=0.0,
  max_tokens=16384) on tasks 61-100 using the repo's exact prompt_template_en
  from utils/extract.py and utils/deduplicate.py.
- Fully resumable via incremental JSONL checkpoints.
- Writes combined 50-task output to full_en_50tasks/dedup_pairs.jsonl.
"""

import ast
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from nrp_client import DEFAULT_MODEL, NRPClient  # noqa: E402

RAW_DATA_PATH = REPO_ROOT / "data" / "test_data" / "raw_data" / "claude-3-7-sonnet-latest.jsonl"
QUERY_DATA_PATH = REPO_ROOT / "data" / "prompt_data" / "query.jsonl"
PILOT_DEDUP_PAIRS = REPO_ROOT / "pilot_10tasks" / "dedup_pairs.jsonl"

EXTRACTED_CKPT = SCRIPT_DIR / "extracted_61_100.jsonl"
DEDUP_CKPT = SCRIPT_DIR / "deduplicated_61_100.jsonl"
OUT_DEDUP_PAIRS = SCRIPT_DIR / "dedup_pairs.jsonl"

MODEL = os.environ.get("NRP_MODEL", DEFAULT_MODEL)
MAX_TOKENS = 16384
WORKERS = int(os.environ.get("STAGE1_WORKERS", "4"))
STAGE1_EXTRA_BODY = {"chat_template_kwargs": {"thinking": False}}

_write_lock = threading.Lock()


def load_prompt_constant(py_file: Path, var_name: str) -> str:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == var_name:
                    return ast.literal_eval(node.value)
    raise KeyError(f"{var_name} not found in {py_file}")


def remove_urls(input_text: str) -> str:
    return re.compile(r"\[([^\]]+)\]\(([^)]+)\)").sub(r"[\1]", input_text)


def clean_escape(input_text: str) -> str:
    return (
        input_text.replace("\\>", ">")
        .replace("\\<", "<")
        .replace("\\+", "+")
        .replace("\\~", "~")
    )


def strip_json_fence(text: str) -> str:
    t = text.strip()
    if "```" in t:
        t = t.replace("```json", "").replace("```", "").strip()
    return t


def parse_json_array(text: str) -> list:
    cleaned = clean_escape(strip_json_fence(text))
    try:
        val = json.loads(cleaned)
        if isinstance(val, list):
            return val
    except Exception:
        pass
    # Fallback: extract outermost [...] array if model added extra prose.
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        val = json.loads(cleaned[start : end + 1])
        if isinstance(val, list):
            return val
    raise ValueError("Could not parse JSON list from response")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, obj: dict) -> None:
    with _write_lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def extract_task(client: NRPClient, row: dict, extract_prompt_en: str) -> dict:
    task_id = row["id"]
    user_prompt = extract_prompt_en.format(report_text=row["article"])
    record = {"id": task_id, "prompt": row["prompt"]}
    for attempt in range(1, 4):
        try:
            res = client.chat(
                messages=[{"role": "user", "content": user_prompt}],
                model=MODEL,
                temperature=0.0,
                max_tokens=MAX_TOKENS,
                extra_body=STAGE1_EXTRA_BODY,
            )
            citations = parse_json_array(res["content"])
            valid = []
            for c in citations:
                if isinstance(c, dict) and "fact" in c and "url" in c:
                    c = dict(c)
                    if isinstance(c["fact"], str):
                        c["fact"] = remove_urls(c["fact"])
                    valid.append(c)
            record["citations"] = valid
            record["extract_finish_reason"] = res["finish_reason"]
            return record
        except Exception as e:
            print(f"[extract] task {task_id} attempt {attempt}/3 error: {e}", file=sys.stderr)
    record["citations"] = "extraction failed"
    return record


def dedup_task(client: NRPClient, record: dict, dedup_prompt_en: str) -> dict:
    task_id = record["id"]
    citations = record.get("citations")
    out = dict(record)
    if citations == "extraction failed" or not citations:
        out["citations_deduped"] = {}
        return out

    groups: dict[str, list[dict]] = {}
    for c in citations:
        url = str(c.get("url", "")).strip()
        groups.setdefault(url, []).append(c)

    deduped: dict[str, dict] = {}
    for url, group in groups.items():
        if len(group) == 1:
            deduped[url] = {"facts": [group[0]["fact"]], "url_content": None}
            continue
        statements = "\n".join(f"{i+1}. {c['fact']}" for i, c in enumerate(group))
        user_prompt = dedup_prompt_en.format(statements=statements)
        deduped_idx = []
        for attempt in range(1, 4):
            try:
                res = client.chat(
                    messages=[{"role": "user", "content": user_prompt}],
                    model=MODEL,
                    temperature=0.0,
                    max_tokens=MAX_TOKENS,
                    extra_body=STAGE1_EXTRA_BODY,
                )
                parsed = parse_json_array(res["content"])
                if parsed and all(isinstance(x, int) for x in parsed):
                    deduped_idx = parsed
                    break
            except Exception as e:
                print(f"[dedup] task {task_id} url={url} attempt {attempt}/3 error: {e}", file=sys.stderr)
        # Fallback identical to utils/deduplicate.py
        if (
            not deduped_idx
            or any(i <= 0 or i > len(group) for i in deduped_idx)
            or len(deduped_idx) > len(group)
        ):
            deduped_idx = list(range(1, len(group) + 1))
        deduped[url] = {
            "facts": [group[i - 1]["fact"] for i in deduped_idx],
            "url_content": None,
        }

    out["citations_deduped"] = deduped
    return out


def main() -> None:
    query_rows = load_jsonl(QUERY_DATA_PATH)
    en_ids = {q["id"] for q in query_rows if q.get("language") == "en" and 51 <= q["id"] <= 100}
    raw_rows = [r for r in load_jsonl(RAW_DATA_PATH) if r["id"] in en_ids]
    raw_rows.sort(key=lambda r: r["id"])
    print(f"Loaded {len(raw_rows)} English tasks (IDs {raw_rows[0]['id']}..{raw_rows[-1]['id']})")

    # Reuse tasks 51-60 from pilot_10tasks/dedup_pairs.jsonl
    pilot_pairs = [p for p in load_jsonl(PILOT_DEDUP_PAIRS) if 51 <= p["task_id"] <= 60]
    pilot_task_ids = sorted({p["task_id"] for p in pilot_pairs})
    print(f"Reusing {len(pilot_pairs)} pairs from pilot_10tasks for tasks {pilot_task_ids}")

    # Tasks 61-100 to extract & deduplicate with deepseek
    target_rows = [r for r in raw_rows if 61 <= r["id"] <= 100]
    extract_prompt_en = load_prompt_constant(REPO_ROOT / "utils" / "extract.py", "prompt_template_en")
    dedup_prompt_en = load_prompt_constant(REPO_ROOT / "utils" / "deduplicate.py", "prompt_template_en")
    client = NRPClient(timeout=300)

    # --- Extract ---
    extracted_by_id = {r["id"]: r for r in load_jsonl(EXTRACTED_CKPT)}
    to_extract = [r for r in target_rows if r["id"] not in extracted_by_id]
    print(f"[extract] 61-100: already cached={len(extracted_by_id)}, to extract={len(to_extract)} (workers={WORKERS})")

    if to_extract:
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futures = {ex.submit(extract_task, client, r, extract_prompt_en): r["id"] for r in to_extract}
            done = 0
            for fut in as_completed(futures):
                rec = fut.result()
                done += 1
                append_jsonl(EXTRACTED_CKPT, rec)
                extracted_by_id[rec["id"]] = rec
                c_len = len(rec["citations"]) if isinstance(rec["citations"], list) else rec["citations"]
                print(f"[extract] ({done}/{len(to_extract)}) task {rec['id']}: citations={c_len}")

    # --- Deduplicate ---
    dedup_by_id = {r["id"]: r for r in load_jsonl(DEDUP_CKPT)}
    to_dedup = [r for r in target_rows if r["id"] not in dedup_by_id]
    print(f"[dedup] 61-100: already cached={len(dedup_by_id)}, to deduplicate={len(to_dedup)} (workers={WORKERS})")

    if to_dedup:
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futures = {
                ex.submit(dedup_task, client, extracted_by_id[r["id"]], dedup_prompt_en): r["id"]
                for r in to_dedup
            }
            done = 0
            for fut in as_completed(futures):
                rec = fut.result()
                done += 1
                append_jsonl(DEDUP_CKPT, rec)
                dedup_by_id[rec["id"]] = rec
                n_urls = len(rec.get("citations_deduped", {}))
                n_pairs = sum(len(v.get("facts", [])) for v in rec.get("citations_deduped", {}).values())
                orig = len(rec["citations"]) if isinstance(rec.get("citations"), list) else 0
                print(f"[dedup] ({done}/{len(to_dedup)}) task {rec['id']}: {orig} -> {n_pairs} pairs across {n_urls} URLs")

    # --- Combine 51-60 (reused) + 61-100 (deepseek) ---
    all_pairs = list(pilot_pairs)
    for r in target_rows:
        tid = r["id"]
        deduped = dedup_by_id[tid].get("citations_deduped", {})
        for url, info in deduped.items():
            for statement in info.get("facts", []):
                all_pairs.append({"task_id": tid, "statement": statement, "url": url})

    all_pairs.sort(key=lambda p: p["task_id"])
    with OUT_DEDUP_PAIRS.open("w", encoding="utf-8") as f:
        for p in all_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    unique_urls = {p["url"] for p in all_pairs if p.get("url")}
    tasks_present = sorted({p["task_id"] for p in all_pairs})
    failed_extract = [
        r["id"] for r in target_rows if extracted_by_id[r["id"]].get("citations") == "extraction failed"
    ]
    print(f"\nDone Stage 1.")
    print(f"Tasks with pairs: {len(tasks_present)}/50 | Extraction failed: {failed_extract}")
    print(f"Total deduplicated pairs: {len(all_pairs)} | Unique URLs: {len(unique_urls)}")
    print(f"Saved to {OUT_DEDUP_PAIRS}")


if __name__ == "__main__":
    main()
