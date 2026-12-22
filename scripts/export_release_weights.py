#!/usr/bin/env python3
"""Export a clean, inference-only EMA SpireNet checkpoint for open-source release.

Strips training-only state (`model`, `optimizer`, `rng`, `ret_moments`, training hyperparams),
sanitizes local machine paths inside `extra`, preserves `floors_scale` and all inference metadata,
and verifies `torch.load(..., weights_only=True)` compatibility + SHA-256 digest.

Usage:
    python scripts/export_release_weights.py --input path/to/latest.pt --output dist/WATCHER-4M-v88845-ema.pt
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import torch


def _sanitize_path_field(val: Any, fallback_name: str) -> str:
    if isinstance(val, str) and val.strip():
        return Path(val.replace("\\", "/")).name or fallback_name
    return fallback_name


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_no_abs_paths(obj: Any, path_prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(_check_no_abs_paths(v, f"{path_prefix}.{k}" if path_prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            hits.extend(_check_no_abs_paths(v, f"{path_prefix}[{i}]"))
    elif isinstance(obj, str):
        s = obj.strip()
        if s.startswith(("/home/", "/root/", "/Users/", "/mnt/", "/data/")) or (
            len(s) >= 3 and s[1] == ":" and s[2] in ("\\", "/")
        ):
            hits.append(f"{path_prefix}={s!r}")
    return hits


def export_ema_checkpoint(
    src_path: Path,
    dst_path: Path,
    *,
    dtype: str = "fp32",
    run_name: str | None = None,
) -> dict[str, Any]:
    ck = torch.load(src_path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise ValueError(f"Expected dict checkpoint, got {type(ck).__name__}")
    if "ema" not in ck or not isinstance(ck["ema"], dict):
        raise ValueError("Checkpoint missing 'ema' state_dict")
    if "extra" not in ck or not isinstance(ck["extra"], dict):
        raise ValueError("Checkpoint missing 'extra' metadata")
    if "counters" not in ck or not isinstance(ck["counters"], dict) or "version" not in ck["counters"]:
        raise ValueError("Checkpoint missing 'counters.version'")

    target_dtype: torch.dtype | None = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "keep": None,
    }[dtype]

    ema_out: dict[str, torch.Tensor] = {}
    total_params = 0
    for k, v in ck["ema"].items():
        if not isinstance(v, torch.Tensor):
            raise ValueError(f"Non-tensor entry in ema[{k!r}]: {type(v).__name__}")
        t = v.detach().cpu()
        if target_dtype is not None and t.is_floating_point():
            t = t.to(dtype=target_dtype)
        ema_out[str(k)] = t.contiguous()
        total_params += t.numel()

    src_extra = ck["extra"]
    tok_out = dict(src_extra.get("tokenizer", {}))
    if isinstance(tok_out.get("removal_ratings"), str) and tok_out["removal_ratings"]:
        rr = tok_out["removal_ratings"].replace("\\", "/")
        if rr.startswith("/") or (len(rr) >= 2 and rr[1] == ":"):
            tok_out["removal_ratings"] = Path(rr).name

    extra_out: dict[str, Any] = {
        "model_config": dict(src_extra["model_config"]),
        "tokenizer": tok_out,
        "vocab": _sanitize_path_field(src_extra.get("vocab"), "vocab.json"),
        "catalog": _sanitize_path_field(src_extra.get("catalog"), "catalog.json"),
        "vocab_hash": int(src_extra["vocab_hash"]),
        "catalog_hash": int(src_extra["catalog_hash"]),
        "run": str(run_name if run_name is not None else src_extra.get("run", "")),
        "actor_reset_flags": int(src_extra["actor_reset_flags"]),
    }

    src_counters = ck["counters"]
    counters_out: dict[str, Any] = {
        "version": int(src_counters["version"]),
    }
    for opt_key in ("updates", "samples_seen", "ema_steps"):
        if opt_key in src_counters:
            counters_out[opt_key] = int(src_counters[opt_key])
    if isinstance(src_counters.get("rules"), dict):
        counters_out["rules"] = {
            str(k): (v if isinstance(v, (int, float, str, bool)) else str(v))
            for k, v in src_counters["rules"].items()
        }

    out: dict[str, Any] = {
        "format": int(ck.get("format", 1)),
        "ema": ema_out,
        "counters": counters_out,
        "extra": extra_out,
    }
    if isinstance(ck.get("config"), dict) and "floors_scale" in ck["config"]:
        out["config"] = {"floors_scale": float(ck["config"]["floors_scale"])}

    abs_hits = _check_no_abs_paths({k: v for k, v in out.items() if k != "ema"})
    if abs_hits:
        raise ValueError(f"Sanitization failed; absolute paths remain: {abs_hits}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst_path)

    # Verify weights_only=True loading succeeds cleanly
    reloaded = torch.load(dst_path, map_location="cpu", weights_only=True)
    assert isinstance(reloaded, dict) and set(reloaded["ema"].keys()) == set(ema_out.keys())

    return {
        "src_bytes": src_path.stat().st_size,
        "dst_bytes": dst_path.stat().st_size,
        "params": total_params,
        "version": counters_out["version"],
        "samples_seen": counters_out.get("samples_seen"),
        "sha256": _sha256_file(dst_path),
        "dst_path": str(dst_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export clean inference-only EMA SpireNet checkpoint.")
    parser.add_argument("--input", required=True, type=Path, help="Source training checkpoint (.pt)")
    parser.add_argument("--output", required=True, type=Path, help="Destination release checkpoint (.pt)")
    parser.add_argument(
        "--dtype",
        choices=("fp32", "fp16", "bf16", "keep"),
        default="fp32",
        help="Floating-point dtype for exported EMA tensors (default: fp32 lossless)",
    )
    parser.add_argument("--run-name", default=None, help="Optional override for extra['run']")
    args = parser.parse_args()

    info = export_ema_checkpoint(args.input, args.output, dtype=args.dtype, run_name=args.run_name)
    ratio = info["dst_bytes"] / max(1, info["src_bytes"]) * 100.0
    print(f"Exported: {info['dst_path']}")
    print(f"  Version:      v{info['version']} (samples_seen={info['samples_seen']})")
    print(f"  Params:       {info['params']:,}")
    print(f"  Size:         {info['src_bytes'] / (1024**2):.2f} MiB -> {info['dst_bytes'] / (1024**2):.2f} MiB ({ratio:.1f}%)")
    print(f"  weights_only: OK")
    print(f"  SHA-256:      {info['sha256']}")


if __name__ == "__main__":
    main()
