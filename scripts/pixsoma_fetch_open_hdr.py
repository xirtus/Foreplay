#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""
Stage 1 Open-Data HDR Fetcher & Schema Converter for PixSoma-Cine.

Enforces docs/moonshots/pixsoma-dlss5/OPEN_SOURCE_LICENSE_LEDGER.json before
touching any remote dataset:
  - REFUSES any dataset where `allowed_for_training != true` (e.g., hdm-hdr-2014,
    aces-odt-sample-frames until provenance confirmed, NC/ND datasets, or
    per-asset/per-title unchecked archives).
  - Uses `huggingface_hub` if installed; otherwise prints the exact install and
    download plan cleanly.
  - Converts `.exr`/`.hdr`/`.png` folders (when numpy/torch/OpenEXR/PIL are
    installed) into normalized linear-HDR `.pt` sequence dicts matching
    `pixsoma_colab_train.py`'s `--data-dir` contract, with `non_finite == 0`.
  - Pure-stdlib `--smoke` mode validates ledger enforcement, rejection of
    `hdm-hdr-2014`, `aces-odt-sample-frames`, and NC/ND datasets, and schema checks.

Usage:
  python3 scripts/pixsoma_fetch_open_hdr.py --smoke
  python3 scripts/pixsoma_fetch_open_hdr.py --dry-run --dataset krea2-scene-linear-hdr
  python3 scripts/pixsoma_fetch_open_hdr.py --dataset wildrelight --out-dir /content/pixsoma_hdr --manifest /content/manifest.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER_PATH = REPO_ROOT / "docs" / "moonshots" / "pixsoma-dlss5" / "OPEN_SOURCE_LICENSE_LEDGER.json"

REQUIRED_FRAME_KEYS = ("gbuf", "raw_hdr", "target_hdr", "biome")
GBUFFER_CHANNELS = 16


class LicenseRejectedError(RuntimeError):
    """Raised when a requested dataset is absent from the ledger or disallowed for training."""


class NonFiniteDataError(ValueError):
    """Raised when converted linear-HDR frames contain NaN or Inf values."""


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def load_ledger(ledger_path: Path = DEFAULT_LEDGER_PATH) -> Dict[str, Any]:
    if not ledger_path.exists():
        raise FileNotFoundError(f"License ledger not found: {ledger_path}")
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    if "datasets" not in data or not isinstance(data["datasets"], dict):
        raise ValueError(f"Malformed license ledger (missing 'datasets' object): {ledger_path}")
    return data


def _normalize_dataset_id(raw_id: str, datasets: Dict[str, Dict[str, Any]]) -> str:
    """Resolve exact key or case-insensitive match against ledger id/source."""
    if raw_id in datasets:
        return raw_id
    lowered = raw_id.strip().lower()
    for key, entry in datasets.items():
        if key.lower() == lowered or str(entry.get("source", "")).lower() == lowered:
            return key
    raise LicenseRejectedError(
        f"Dataset '{raw_id}' is NOT listed in OPEN_SOURCE_LICENSE_LEDGER.json. "
        "Add and audit its license before attempting any download."
    )


def assert_dataset_allowed(dataset_id: str, ledger: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    datasets = ledger["datasets"]
    canonical = _normalize_dataset_id(dataset_id, datasets)
    entry = datasets[canonical]
    if entry.get("allowed_for_training") is not True:
        reason = entry.get("license_status", "disallowed")
        lic = entry.get("license", "unknown")
        raise LicenseRejectedError(
            f"REFUSED dataset '{canonical}' (source={entry.get('source')}): "
            f"allowed_for_training={entry.get('allowed_for_training')} "
            f"(status={reason}, license={lic}). "
            "Inspect and clear OPEN_SOURCE_LICENSE_LEDGER.json before downloading."
        )
    return canonical, entry


def select_datasets(
    ledger: Dict[str, Any],
    requested: Optional[Sequence[str]],
) -> List[Tuple[str, Dict[str, Any]]]:
    datasets = ledger["datasets"]
    if requested:
        items: List[str] = []
        for raw in requested:
            items.extend([part.strip() for part in raw.split(",") if part.strip()])
        return [assert_dataset_allowed(item, ledger) for item in items]
    return [
        (key, entry)
        for key, entry in sorted(datasets.items())
        if entry.get("allowed_for_training") is True
    ]


def build_download_plan(
    selected: Sequence[Tuple[str, Dict[str, Any]]],
    out_dir: Path,
) -> List[Dict[str, Any]]:
    plan: List[Dict[str, Any]] = []
    for key, entry in selected:
        platform = str(entry.get("platform", ""))
        source = str(entry.get("source", ""))
        url = str(entry.get("url", ""))
        dest = out_dir / key
        if platform.lower() == "hugging face":
            method = "huggingface_hub.snapshot_download"
            cmd = (
                f"python3 -c \"from huggingface_hub import snapshot_download; "
                f"snapshot_download(repo_id='{source}', repo_type='dataset', local_dir='{dest}')\""
            )
        elif key == "fp-engine-hdr":
            method = "local_engine_export"
            cmd = f"# Drop self-exported reference_pt .pt sequence dicts into {dest}"
        else:
            method = "manual_verified_open_archive"
            cmd = f"# Review per-title credit/README at {url} and place cleared assets in {dest}"
        plan.append(
            {
                "id": key,
                "source": source,
                "platform": platform,
                "url": url,
                "license": entry.get("license"),
                "credit_line": entry.get("credit_line"),
                "caveats": entry.get("caveats", []),
                "allowed_for_training": True,
                "provenance_confirmed": bool(entry.get("provenance_confirmed")),
                "local_dir": str(dest),
                "method": method,
                "command": cmd,
            }
        )
    return plan


def download_hf_dataset(repo_id: str, dest: Path, max_files: Optional[int] = None) -> Dict[str, Any]:
    if not has_module("huggingface_hub"):
        return {
            "status": "skipped_missing_dependency",
            "install_hint": "pip install huggingface_hub",
            "command": (
                f"python3 -c \"from huggingface_hub import snapshot_download; "
                f"snapshot_download(repo_id='{repo_id}', repo_type='dataset', local_dir='{dest}')\""
            ),
        }
    from huggingface_hub import snapshot_download  # type: ignore

    dest.mkdir(parents=True, exist_ok=True)
    kwargs: Dict[str, Any] = {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "local_dir": str(dest),
    }
    if max_files is not None and max_files > 0:
        kwargs["ignore_patterns"] = ["*.tmp", "*.part"]
    local_path = snapshot_download(**kwargs)
    return {"status": "downloaded", "local_path": str(local_path)}


def count_non_finite_nested(value: Any) -> int:
    """Count NaN/Inf values in nested Python lists/tuples/scalars (pure stdlib)."""
    if isinstance(value, (int, float)):
        return 0 if math.isfinite(float(value)) else 1
    if isinstance(value, (list, tuple)):
        return sum(count_non_finite_nested(v) for v in value)
    return 0


def validate_sequence_dict(frame: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a single frame dict against pixsoma_colab_train.py's --data-dir schema."""
    missing = [k for k in REQUIRED_FRAME_KEYS if k not in frame]
    if missing:
        raise ValueError(f"Frame dict missing required keys: {missing}")

    gbuf = frame["gbuf"]
    raw_hdr = frame["raw_hdr"]
    target_hdr = frame["target_hdr"]

    h = len(target_hdr)
    w = len(target_hdr[0]) if h > 0 else 0
    if h == 0 or w == 0:
        raise ValueError("Empty frame dimensions")
    if len(gbuf) != h or len(gbuf[0]) != w or len(gbuf[0][0]) != GBUFFER_CHANNELS:
        raise ValueError(f"Expected gbuf shape [{h}, {w}, {GBUFFER_CHANNELS}]")
    if len(raw_hdr) != h or len(raw_hdr[0]) != w or len(raw_hdr[0][0]) != 3:
        raise ValueError(f"Expected raw_hdr shape [{h}, {w}, 3]")
    if len(target_hdr[0][0]) != 3:
        raise ValueError(f"Expected target_hdr shape [{h}, {w}, 3]")

    nf = (
        count_non_finite_nested(gbuf)
        + count_non_finite_nested(raw_hdr)
        + count_non_finite_nested(target_hdr)
    )
    if nf > 0:
        raise NonFiniteDataError(f"Detected {nf} non-finite values in frame dict (must be 0)")

    return {"height": h, "width": w, "gbuf_channels": GBUFFER_CHANNELS, "non_finite": 0}


def _srgb_to_linear_channel(x: float) -> float:
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def _load_linear_image_numpy(img_path: Path) -> Any:
    """Load .exr/.hdr/.png as float32 [H,W,3] linear RGB using installed optional libs."""
    import numpy as np  # type: ignore

    suffix = img_path.suffix.lower()
    if suffix == ".exr":
        if has_module("OpenEXR") and has_module("Imath"):
            import Imath  # type: ignore
            import OpenEXR  # type: ignore

            exr = OpenEXR.InputFile(str(img_path))
            dw = exr.header()["dataWindow"]
            w = dw.max.x - dw.min.x + 1
            h = dw.max.y - dw.min.y + 1
            pt = Imath.PixelType(Imath.PixelType.FLOAT)
            channels = [np.frombuffer(exr.channel(c, pt), dtype=np.float32).reshape(h, w) for c in ("R", "G", "B")]
            return np.stack(channels, axis=-1)
        if has_module("imageio"):
            import imageio.v3 as iio  # type: ignore

            arr = iio.imread(img_path).astype(np.float32)
            return arr[..., :3]
        raise RuntimeError(f"Cannot read {img_path}: install OpenEXR+Imath or imageio.")

    if suffix == ".hdr":
        if has_module("imageio"):
            import imageio.v3 as iio  # type: ignore

            arr = iio.imread(img_path).astype(np.float32)
            return arr[..., :3]
        raise RuntimeError(f"Cannot read Radiance HDR {img_path}: install imageio.")

    if suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        if has_module("PIL"):
            from PIL import Image  # type: ignore

            arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
            return np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4).astype(np.float32)
        raise RuntimeError(f"Cannot read {img_path}: install Pillow.")

    raise ValueError(f"Unsupported image extension: {suffix}")


def convert_folder_to_pt(
    src_dir: Path,
    out_dir: Path,
    dataset_key: str,
    entry: Dict[str, Any],
    max_items: int = 200,
) -> Dict[str, Any]:
    """Convert .exr/.hdr/.png frames into normalized linear-HDR .pt dicts matching pixsoma_colab_train.py."""
    if not (has_module("numpy") and has_module("torch")):
        return {
            "status": "skipped_missing_dependency",
            "install_hint": "pip install numpy torch OpenEXR Imath imageio Pillow",
            "src_dir": str(src_dir),
            "converted": 0,
        }

    import numpy as np  # type: ignore
    import torch  # type: ignore

    exts = {".exr", ".hdr", ".png"}
    files = sorted(p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)[:max_items]
    out_dir.mkdir(parents=True, exist_ok=True)
    converted = 0
    for idx, img_path in enumerate(files):
        rgb = _load_linear_image_numpy(img_path)
        if not bool(np.isfinite(rgb).all()):
            raise NonFiniteDataError(f"Non-finite pixel detected in {img_path}")
        rgb = np.maximum(rgb, 0.0).astype(np.float32)
        h, w, _ = rgb.shape

        # Minimal linear-HDR G-buffer adapter: direct(3) + soma_gi(3) + albedo(3) + normal(3) + depth(1) + rm(2) + flag(1)
        gbuf = np.zeros((h, w, GBUFFER_CHANNELS), dtype=np.float32)
        gbuf[..., 0:3] = rgb * 0.85
        gbuf[..., 3:6] = rgb * 0.15
        gbuf[..., 6:9] = np.clip(rgb / (np.maximum(rgb.max(axis=-1, keepdims=True), 1e-4)), 0.0, 1.0)
        gbuf[..., 11] = 1.0  # +Z default normal
        gbuf[..., 12] = 0.5  # mid depth
        gbuf[..., 13] = 0.5  # roughness

        item = {
            "gbuf": torch.from_numpy(gbuf),
            "raw_hdr": torch.from_numpy(rgb * 0.90),
            "target_hdr": torch.from_numpy(rgb),
            "biome": f"open:{dataset_key}",
            "dataset": dataset_key,
            "license": entry.get("license"),
            "credit_line": entry.get("credit_line"),
            "source_file": img_path.name,
        }
        torch.save(item, out_dir / f"{dataset_key}_{idx:04d}.pt")
        converted += 1

    return {
        "status": "converted",
        "converted": converted,
        "non_finite": 0,
        "out_dir": str(out_dir),
    }


def run_smoke(ledger_path: Path) -> int:
    """Pure-stdlib verification of ledger enforcement, blocked datasets, and schema validation."""
    ledger = load_ledger(ledger_path)
    datasets = ledger["datasets"]

    # 1. Must refuse banned / unconfirmed / NC-ND datasets
    must_refuse = [
        "hdm-hdr-2014",
        "HdM-HDR-2014",
        "aces-odt-sample-frames",
        "cinetechbench",
        "cinematika",
        "blender-studio-open-movies",
        "loc-national-screening-room",
        "unknown-pirated-dataset",
    ]
    refused_ok: List[str] = []
    for bad in must_refuse:
        try:
            assert_dataset_allowed(bad, ledger)
        except LicenseRejectedError:
            refused_ok.append(bad)
        else:
            raise AssertionError(f"SMOKE FAIL: disallowed dataset '{bad}' was NOT refused!")

    # 2. Must accept verified open datasets and build dry-run plan
    selected = select_datasets(ledger, ["krea2-scene-linear-hdr", "wildrelight", "s2r-hdr", "fp-engine-hdr"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        plan = build_download_plan(selected, tmp_path / "open_hdr")
        assert len(plan) == 4
        assert all(p["allowed_for_training"] is True for p in plan)
        manifest_path = tmp_path / "fetch_manifest.json"
        manifest_path.write_text(json.dumps({"verified_date": ledger.get("verified_date"), "plan": plan}, indent=2) + "\n", encoding="utf-8")
        assert manifest_path.exists()

    # 3. Validate sequence schema & non_finite == 0 guard
    h, w = 4, 4
    valid_frame = {
        "gbuf": [[[0.2] * GBUFFER_CHANNELS for _ in range(w)] for _ in range(h)],
        "raw_hdr": [[[0.18, 0.17, 0.16] for _ in range(w)] for _ in range(h)],
        "target_hdr": [[[0.20, 0.19, 0.18] for _ in range(w)] for _ in range(h)],
        "biome": "open:krea2-scene-linear-hdr",
    }
    schema_stats = validate_sequence_dict(valid_frame)
    assert schema_stats["non_finite"] == 0 and schema_stats["gbuf_channels"] == 16

    bad_frame = {
        "gbuf": valid_frame["gbuf"],
        "raw_hdr": valid_frame["raw_hdr"],
        "target_hdr": [[[float("nan"), 0.1, 0.1] for _ in range(w)] for _ in range(h)],
        "biome": "open:test",
    }
    nan_caught = False
    try:
        validate_sequence_dict(bad_frame)
    except NonFiniteDataError:
        nan_caught = True
    assert nan_caught, "SMOKE FAIL: non-finite guard did not reject NaN frame!"

    print(
        f"[SMOKE PASS] pixsoma_fetch_open_hdr | ledger_entries={len(datasets)} | "
        f"refused={len(refused_ok)}/{len(must_refuse)} (incl. HdM-HDR-2014 & aces-odt-sample-frames) | "
        f"allowed_plan={len(plan)} | schema_ok=True | non_finite_guard=True"
    )
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 Open-Data HDR Fetcher for PixSoma-Cine (MPL-2.0)")
    p.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH, help="Path to OPEN_SOURCE_LICENSE_LEDGER.json")
    p.add_argument("--dataset", action="append", default=None, help="Dataset ID(s) to fetch/plan (repeatable or comma-separated)")
    p.add_argument("--out-dir", type=Path, default=Path("pixsoma_open_hdr"), help="Destination directory for downloads / .pt outputs")
    p.add_argument("--manifest", type=Path, default=None, help="Write JSON manifest here (default: <out-dir>/fetch_manifest.json)")
    p.add_argument("--convert-dir", type=Path, default=None, help="Optional folder of .exr/.hdr/.png frames to convert to .pt")
    p.add_argument("--max-items", type=int, default=200, help="Maximum images to convert when --convert-dir is given")
    p.add_argument("--dry-run", action="store_true", help="Print install + download plan without downloading")
    p.add_argument("--smoke", action="store_true", help="Run pure-stdlib license/schema smoke verification")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        return run_smoke(args.ledger)

    ledger = load_ledger(args.ledger)
    try:
        selected = select_datasets(ledger, args.dataset)
    except LicenseRejectedError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    plan = build_download_plan(selected, args.out_dir)
    results: List[Dict[str, Any]] = []
    hf_installed = has_module("huggingface_hub")

    for item in plan:
        print(f"[ALLOW] {item['id']} ({item['license']}) -> {item['local_dir']}")
        if item["caveats"]:
            for caveat in item["caveats"]:
                print(f"        caveat: {caveat}")
        if args.dry_run or item["method"] != "huggingface_hub.snapshot_download":
            print(f"        plan: {item['command']}")
            results.append({"id": item["id"], "status": "planned_dry_run" if args.dry_run else "manual_or_local"})
        elif not hf_installed:
            print("        install: pip install huggingface_hub")
            print(f"        plan: {item['command']}")
            results.append({"id": item["id"], "status": "skipped_missing_huggingface_hub"})
        else:
            dl = download_hf_dataset(item["source"], Path(item["local_dir"]))
            results.append({"id": item["id"], **dl})

    conversion: Optional[Dict[str, Any]] = None
    if args.convert_dir is not None:
        ds_key, ds_entry = selected[0]
        conversion = convert_folder_to_pt(args.convert_dir, args.out_dir / "pt_pairs", ds_key, ds_entry, args.max_items)
        print(f"[CONVERT] {conversion}")

    manifest_path = args.manifest or (args.out_dir / "fetch_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "ledger_path": str(args.ledger),
        "verified_date": ledger.get("verified_date"),
        "dry_run": bool(args.dry_run),
        "huggingface_hub_installed": hf_installed,
        "plan": plan,
        "results": results,
        "conversion": conversion,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[MANIFEST] Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
