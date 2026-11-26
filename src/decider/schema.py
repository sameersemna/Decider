"""Question validation and answer normalisation.

The canonical format is Ollama's System One schema, so requests can be sent to
``/v1/systemone`` unchanged and every provider returns the same answer shapes:

  choice -> {"type","choice","probabilities","confidence"}
  noul   -> {"type","noul"}                      (probability that the answer is true)
  score  -> {"type","score","legend","probabilities","confidence"}
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import os
import re
from pathlib import Path
from typing import Any

MAX_QUESTIONS = 64
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_TOTAL_IMAGE_BYTES = 8 * 1024 * 1024
_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,100}$")


class DeciderValidationError(ValueError):
    """Raised for requests that no provider could answer (caller error)."""


# ---------------------------------------------------------------- questions

def normalize_questions(questions: Any) -> dict[str, dict[str, Any]]:
    if isinstance(questions, str):
        try:
            questions = json.loads(questions)
        except json.JSONDecodeError as e:
            raise DeciderValidationError(f"questions is not valid JSON: {e}") from None
    if not isinstance(questions, dict) or not questions:
        raise DeciderValidationError("questions must be a non-empty object keyed by question name")
    if len(questions) > MAX_QUESTIONS:
        raise DeciderValidationError(f"at most {MAX_QUESTIONS} questions per request")

    out: dict[str, dict[str, Any]] = {}
    for name, q in questions.items():
        if not _NAME_RE.match(str(name)):
            raise DeciderValidationError(
                f"question name '{name}' must be 1-100 chars of letters, digits, '_', '.', '-'"
            )
        if not isinstance(q, dict):
            raise DeciderValidationError(f"question '{name}' must be an object")
        qtype = q.get("type")
        instr = q.get("instructions")
        if instr is None or (isinstance(instr, str) and not instr.strip()):
            raise DeciderValidationError(f"question '{name}' needs non-empty 'instructions'")
        crit = q.get("criteria")

        if qtype == "choice":
            if isinstance(crit, list):  # bare labels
                crit = {str(k): None for k in crit}
            if not isinstance(crit, dict) or not (2 <= len(crit) <= 255):
                raise DeciderValidationError(f"choice question '{name}' needs 2-255 options in 'criteria'")
            if any(not str(k).strip() for k in crit):
                raise DeciderValidationError(f"choice question '{name}' has a blank option key")
            out[name] = {"type": "choice", "instructions": instr,
                         "criteria": {str(k): v for k, v in crit.items()}}
        elif qtype == "noul":
            entry: dict[str, Any] = {"type": "noul", "instructions": instr}
            if crit is not None:
                if not isinstance(crit, dict) or set(crit) - {"true", "false"}:
                    raise DeciderValidationError(
                        f"noul question '{name}': criteria may only have 'true' and 'false' keys"
                    )
                entry["criteria"] = {k: str(v) for k, v in crit.items()}
            out[name] = entry
        elif qtype == "score":
            if not isinstance(crit, list) or not (2 <= len(crit) <= 10):
                raise DeciderValidationError(
                    f"score question '{name}' needs 'criteria' as a list of 2-10 levels, lowest first"
                )
            out[name] = {"type": "score", "instructions": instr, "criteria": [str(c) for c in crit]}
        else:
            raise DeciderValidationError(
                f"question '{name}' has type '{qtype}'; use 'noul' (yes/no), 'choice' or 'score'"
            )
    return out


def normalize_state(state: Any) -> str:
    if state is None:
        raise DeciderValidationError("state is required")
    if isinstance(state, str):
        if not state.strip():
            raise DeciderValidationError("state must not be blank")
        return state
    return json.dumps(state, ensure_ascii=False)


# ------------------------------------------------------------------- images

_MAGIC = [
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF8", "image/gif"),
]
SUPPORTED_IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp"}


def sniff_mime(raw: bytes) -> str:
    for sig, mime in _MAGIC:
        if raw.startswith(sig):
            return mime
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return "audio/wav"
    return "application/octet-stream"


def load_images(images: list[str] | None) -> list[tuple[str, str]]:
    """Accept file paths, base64 strings or data: URLs. Returns [(base64, mime)]."""
    if not images:
        return []
    if len(images) > MAX_IMAGES:
        raise DeciderValidationError(f"at most {MAX_IMAGES} images per request")
    out: list[tuple[str, str]] = []
    total = 0
    for i, item in enumerate(images):
        if not isinstance(item, str) or not item.strip():
            raise DeciderValidationError(f"image {i} is empty")
        item = item.strip()
        if item.startswith(("http://", "https://")):
            raise DeciderValidationError(
                f"image {i}: URLs are not supported; pass a local file path or base64 data"
            )
        raw: bytes
        expanded = os.path.expanduser(item)
        if len(item) < 4096 and Path(expanded).is_file():
            raw = Path(expanded).read_bytes()
        else:
            if item.startswith("data:") and "," in item:
                item = item.split(",", 1)[1]
            try:
                raw = base64.b64decode(item, validate=True)
            except (binascii.Error, ValueError):
                raise DeciderValidationError(
                    f"image {i} is neither an existing file path nor valid base64"
                ) from None
        if len(raw) > MAX_IMAGE_BYTES:
            raise DeciderValidationError(f"image {i} is larger than 4 MiB")
        total += len(raw)
        mime = sniff_mime(raw)
        if mime not in SUPPORTED_IMAGE_MIMES:
            raise DeciderValidationError(
                f"image {i}: unsupported image type '{mime}'; use PNG, JPEG or WebP"
            )
        out.append((base64.b64encode(raw).decode("ascii"), mime))
    if total > MAX_TOTAL_IMAGE_BYTES:
        raise DeciderValidationError("images exceed 8 MiB in total")
    return out


# ----------------------------------------------------------------- answers

def candidates(q: dict[str, Any]) -> list[str]:
    if q["type"] == "choice":
        return list(q["criteria"].keys())
    if q["type"] == "noul":
        return ["false", "true"]
    return [str(i) for i in range(len(q["criteria"]))]


def entropy_confidence(probs: list[float]) -> float:
    n = len(probs)
    if n < 2:
        return 1.0
    h = -sum(p * math.log(p) for p in probs if p > 0)
    return round(max(0.0, min(1.0, 1 - h / math.log(n))), 4)


def normalize_distribution(raw: Any, keys: list[str]) -> dict[str, float]:
    vals: dict[str, float] = {}
    src = raw if isinstance(raw, dict) else {}
    for k in keys:
        v = src.get(k)
        try:
            f = float(v)
        except (TypeError, ValueError):
            f = 0.0
        vals[k] = f if math.isfinite(f) and f > 0 else 0.0
    s = sum(vals.values())
    if s <= 0:
        return {k: round(1 / len(keys), 6) for k in keys}
    return {k: round(v / s, 6) for k, v in vals.items()}


def answer_from_distribution(q: dict[str, Any], dist: dict[str, float]) -> dict[str, Any]:
    keys = candidates(q)
    probs = [dist[k] for k in keys]
    if q["type"] == "noul":
        return {"type": "noul", "noul": round(dist["true"], 4)}
    if q["type"] == "choice":
        best = max(keys, key=lambda k: (dist[k], -keys.index(k)))  # ties -> first option
        return {"type": "choice", "choice": best, "probabilities": dist,
                "confidence": entropy_confidence(probs)}
    score = sum(int(k) * dist[k] for k in keys)
    return {"type": "score", "score": round(score, 4),
            "legend": {str(i): c for i, c in enumerate(q["criteria"])},
            "probabilities": dist, "confidence": entropy_confidence(probs)}
