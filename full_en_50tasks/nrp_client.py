#!/usr/bin/env python3
"""Shared NRP OpenAI-compatible client helper for full_en_50tasks.

Strictly uses NRP_API_KEY and NRP_BASE_URL (never OpenAI's API).
Uses openai.OpenAI(api_key=..., base_url=...) when installed, otherwise falls
back to stdlib urllib calling the identical POST {base_url}/chat/completions
endpoint with exponential backoff retries.
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NRP_BASE_URL = "https://ellm.nrp-nautilus.io/v1"
DEFAULT_MODEL = "deepseek"


def load_dotenv(dotenv_path: Path | None = None) -> None:
    path = dotenv_path or (REPO_ROOT / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def get_nrp_config() -> tuple[str, str]:
    load_dotenv()
    api_key = os.environ.get("NRP_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("NRP_API_KEY is not set in environment or .env")
    base_url = os.environ.get("NRP_BASE_URL", DEFAULT_NRP_BASE_URL).strip() or DEFAULT_NRP_BASE_URL
    md_match = re.match(r"^\[[^\]]+\]\((https?://[^)]+)\)$", base_url)
    if md_match:
        base_url = md_match.group(1).strip()
    return api_key, base_url.rstrip("/")


class NRPClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None, timeout: int = 300):
        env_key, env_url = get_nrp_config()
        self.api_key = api_key or env_key
        self.base_url = (base_url or env_url).rstrip("/")
        self.timeout = timeout
        self._sdk_client = None
        try:
            import openai  # type: ignore
            self._sdk_client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=timeout,
            )
            self.backend = "openai-sdk"
        except ImportError:
            self.backend = "urllib"

    def chat(
        self,
        messages: list[dict],
        model: str = DEFAULT_MODEL,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        response_format: dict | None = None,
        extra_body: dict | None = None,
        max_retries: int = 5,
    ) -> dict:
        """Send a chat completion request with exponential backoff.

        Returns {"content": str, "finish_reason": str, "usage": dict}.
        """
        last_err: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                if self._sdk_client is not None:
                    kwargs: dict = {
                        "model": model,
                        "messages": messages,
                        "temperature": temperature,
                    }
                    if max_tokens is not None:
                        kwargs["max_tokens"] = max_tokens
                    if response_format is not None:
                        kwargs["response_format"] = response_format
                    if extra_body is not None:
                        kwargs["extra_body"] = extra_body
                    resp = self._sdk_client.chat.completions.create(**kwargs)
                    choice = resp.choices[0]
                    content = choice.message.content or ""
                    usage = resp.usage.model_dump() if resp.usage else {}
                    return {
                        "content": content,
                        "finish_reason": choice.finish_reason or "stop",
                        "usage": usage,
                    }
                else:
                    payload: dict = {
                        "model": model,
                        "messages": messages,
                        "temperature": temperature,
                    }
                    if max_tokens is not None:
                        payload["max_tokens"] = max_tokens
                    if response_format is not None:
                        payload["response_format"] = response_format
                    if extra_body is not None:
                        payload.update(extra_body)
                    data = json.dumps(payload).encode("utf-8")
                    req = urllib.request.Request(
                        f"{self.base_url}/chat/completions",
                        data=data,
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json",
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        body = json.loads(resp.read().decode("utf-8"))
                    choice = body["choices"][0]
                    msg = choice.get("message") or {}
                    content = msg.get("content") or ""
                    return {
                        "content": content,
                        "finish_reason": choice.get("finish_reason") or "stop",
                        "usage": body.get("usage") or {},
                    }
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")[:500]
                last_err = RuntimeError(f"NRP HTTP {e.code}: {err_body}")
                if e.code in (400, 401, 403, 404) and "rate" not in err_body.lower():
                    raise last_err
            except Exception as e:
                last_err = e

            if attempt < max_retries:
                wait_s = min(60.0, 2.0 ** attempt)
                print(
                    f"[nrp_client] attempt {attempt}/{max_retries} failed ({last_err}); retrying in {wait_s:.1f}s",
                    file=sys.stderr,
                )
                time.sleep(wait_s)

        raise RuntimeError(f"NRP call failed after {max_retries} attempts: {last_err}")


if __name__ == "__main__":
    client = NRPClient(timeout=60)
    t0 = time.time()
    res = client.chat(
        messages=[
            {"role": "system", "content": "Return valid JSON only."},
            {"role": "user", "content": 'Return {"ok": true, "model_check": "deepseek"}'},
        ],
        model=DEFAULT_MODEL,
        temperature=0.0,
        max_tokens=500,
    )
    dt = time.time() - t0
    print(f"Backend: {client.backend} | Base URL: {client.base_url} | Elapsed: {dt:.2f}s")
    print(f"Finish reason: {res['finish_reason']} | Usage: {res['usage']}")
    print(f"Raw content: {res['content']!r}")
    parsed = json.loads(res["content"].replace("```json", "").replace("```", "").strip())
    print(f"Parsed JSON OK: {parsed}")
