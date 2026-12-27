#!/usr/bin/env python3
"""Upload, submit, monitor, and download OpenAI Batch API jobs for pilot_10tasks.

Usage:
  python3 pilot_10tasks/submit_batches.py             # Upload & submit both batches
  python3 pilot_10tasks/submit_batches.py --status    # Check status of saved batch IDs
  python3 pilot_10tasks/submit_batches.py --download  # Download completed batch outputs
"""

import argparse
import json
import mimetypes
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PILOT_DIR = Path(__file__).resolve().parent

BASELINE_JSONL = PILOT_DIR / "batch_baseline.jsonl"
FORCE5_JSONL = PILOT_DIR / "batch_force5.jsonl"
BATCH_IDS_PATH = PILOT_DIR / "batch_ids.json"

BASELINE_OUT = PILOT_DIR / "results_baseline.jsonl"
FORCE5_OUT = PILOT_DIR / "results_force5.jsonl"

OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")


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


def get_api_key() -> str:
    load_dotenv_if_present(REPO_ROOT / ".env")
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        print("ERROR: OPENAI_API_KEY not set in environment or .env", file=sys.stderr)
        sys.exit(1)
    return key


def api_json(method: str, path: str, api_key: str, payload: dict | None = None) -> dict:
    url = f"{OPENAI_BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {api_key}"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"OpenAI HTTP {e.code} on {method} {path}: {body}")


def upload_batch_file(file_path: Path, api_key: str) -> str:
    boundary = f"----batchboundary{uuid.uuid4().hex}"
    mime_type = mimetypes.guess_type(file_path.name)[0] or "application/jsonl"
    file_bytes = file_path.read_bytes()

    parts = [
        f"--{boundary}\r\n".encode("utf-8"),
        b'Content-Disposition: form-data; name="purpose"\r\n\r\n',
        b"batch\r\n",
        f"--{boundary}\r\n".encode("utf-8"),
        f'Content-Disposition: form-data; name="file"; filename="{file_path.name}"\r\n'.encode("utf-8"),
        f"Content-Type: {mime_type}\r\n\r\n".encode("utf-8"),
        file_bytes,
        b"\r\n",
        f"--{boundary}--\r\n".encode("utf-8"),
    ]
    body = b"".join(parts)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    }
    req = urllib.request.Request(f"{OPENAI_BASE_URL}/files", data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            return res["id"]
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"OpenAI file upload HTTP {e.code}: {err}")


def download_file_content(file_id: str, dest_path: Path, api_key: str) -> None:
    url = f"{OPENAI_BASE_URL}/files/{file_id}/content"
    headers = {"Authorization": f"Bearer {api_key}"}
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=300) as resp:
        dest_path.write_bytes(resp.read())


def submit_all(api_key: str) -> None:
    for p in (BASELINE_JSONL, FORCE5_JSONL):
        if not p.exists():
            print(f"ERROR: {p} not found. Run build_batches.py first.", file=sys.stderr)
            sys.exit(1)

    record = {}
    for name, path in [("baseline", BASELINE_JSONL), ("force5", FORCE5_JSONL)]:
        print(f"[{name}] Uploading {path.name}...")
        file_id = upload_batch_file(path, api_key)
        print(f"[{name}] Uploaded file_id={file_id}. Creating batch job...")
        batch = api_json(
            "POST",
            "/batches",
            api_key,
            {
                "input_file_id": file_id,
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
                "metadata": {"pilot": "pilot_10tasks", "judge": name},
            },
        )
        print(f"[{name}] Created batch_id={batch['id']} status={batch['status']}")
        record[name] = {
            "batch_id": batch["id"],
            "input_file_id": file_id,
            "input_jsonl": str(path),
            "output_jsonl": str(BASELINE_OUT if name == "baseline" else FORCE5_OUT),
        }

    BATCH_IDS_PATH.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Saved batch IDs to {BATCH_IDS_PATH}")


def check_status(api_key: str, download: bool) -> None:
    if not BATCH_IDS_PATH.exists():
        print(f"ERROR: {BATCH_IDS_PATH} not found. Submit batches first.", file=sys.stderr)
        sys.exit(1)
    record = json.loads(BATCH_IDS_PATH.read_text(encoding="utf-8"))
    for name, info in record.items():
        batch_id = info["batch_id"]
        b = api_json("GET", f"/batches/{batch_id}", api_key)
        counts = b.get("request_counts", {})
        print(
            f"[{name}] id={batch_id} status={b['status']} "
            f"completed={counts.get('completed', 0)}/{counts.get('total', 0)} "
            f"failed={counts.get('failed', 0)}"
        )
        if b.get("output_file_id"):
            info["output_file_id"] = b["output_file_id"]
        if b.get("error_file_id"):
            info["error_file_id"] = b["error_file_id"]
        if download and b["status"] == "completed" and b.get("output_file_id"):
            dest = Path(info["output_jsonl"])
            print(f"  Downloading {b['output_file_id']} -> {dest}...")
            download_file_content(b["output_file_id"], dest, api_key)
            print(f"  Saved {dest} ({dest.stat().st_size:,} bytes)")
        if download and b.get("error_file_id"):
            err_dest = PILOT_DIR / f"errors_{name}.jsonl"
            download_file_content(b["error_file_id"], err_dest, api_key)
            print(f"  Saved errors to {err_dest} ({err_dest.stat().st_size:,} bytes)")

    BATCH_IDS_PATH.write_text(json.dumps(record, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit, poll, and download OpenAI Batch jobs.")
    parser.add_argument("--status", action="store_true", help="Check status of submitted batches.")
    parser.add_argument("--download", action="store_true", help="Check status and download completed outputs.")
    args = parser.parse_args()

    api_key = get_api_key()
    if args.status or args.download:
        check_status(api_key, download=args.download)
    else:
        submit_all(api_key)


if __name__ == "__main__":
    main()
