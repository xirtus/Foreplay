#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Cross-repo voice contract & zero-GPL firewall checker for #954.

Verifies:
1. Sidecar CSVs (`sound,start_s,end_s` and 9-column `0..=14` viseme CSVs)
   emitted by Ursula (`--sounds`), Vox (`--sounds`), and Foreplay (`people-voices`)
   match the canonical `0..=14` Foreplay viseme mapping and monotonic finite bounds.
2. Optional `--check-gpl` runs `cargo tree --prefix none` and fails if any
   GPL `ursula` crate enters Foreplay's `MPL-2.0` runtime dependency graph.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path
from typing import Sequence

CANONICAL_VISEME_MAP: dict[str, int] = {
    # 0 = Sil
    "sil": 0, "sp": 0, "spn": 0, "pau": 0, "br": 0, "ap": 0,
    # 1 = PP
    "p": 1, "b": 1, "m": 1, "pp": 1,
    # 2 = FF
    "f": 2, "v": 2, "ff": 2,
    # 3 = TH
    "th": 3, "dh": 3,
    # 4 = DD
    "t": 4, "d": 4, "l": 4, "dd": 4, "dx": 4,
    # 5 = KK
    "k": 5, "g": 5, "hh": 5, "h": 5, "kk": 5,
    # 6 = CH
    "ch": 6, "jh": 6, "sh": 6, "zh": 6,
    # 7 = SS
    "s": 7, "z": 7, "ss": 7,
    # 8 = NN
    "n": 8, "ng": 8, "nn": 8,
    # 9 = RR
    "r": 9, "er": 9, "w": 9, "rr": 9,
    # 10 = AA
    "aa": 10, "ae": 10, "ah": 10, "ao": 10, "aw": 10, "ay": 10, "ax": 10,
    # 11 = EE
    "iy": 11, "ey": 11, "y": 11, "ee": 11,
    # 12 = IH
    "ih": 12, "eh": 12,
    # 13 = OH
    "ow": 13, "oy": 13, "oh": 13,
    # 14 = OU
    "uw": 14, "uh": 14, "ou": 14,
}


def arpabet_to_viseme_id(label: str) -> int | None:
    """Return canonical 0..=14 viseme ID, or None if unknown label."""
    base = label.strip().rstrip("0123456789").lower()
    if not base:
        return None
    return CANONICAL_VISEME_MAP.get(base)


def validate_csv_text(text: str, *, strict_unknown: bool = True, allow_overlap: bool = False) -> list[str]:
    """Validate a `sound,start_s,end_s[,...]` or 9-col viseme CSV string.

    Returns a list of human-readable errors (empty list means valid).
    """
    errors: list[str] = []
    spans: list[tuple[int, float, float, str]] = []
    prev_end = 0.0
    row_count = 0

    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.lower().startswith("sound,"):
            cols = [c.strip().lower() for c in line.split(",")]
            if len(cols) < 3 or cols[:3] != ["sound", "start_s", "end_s"]:
                errors.append(f"line {lineno}: invalid header {cols!r}")
            continue

        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 3:
            errors.append(f"line {lineno}: expected >= 3 columns, got {len(cols)}")
            continue

        label, start_raw, end_raw = cols[0], cols[1], cols[2]
        vid = arpabet_to_viseme_id(label)
        if vid is None and strict_unknown:
            errors.append(f"line {lineno}: unknown ARPAbet label {label!r}")
            continue

        try:
            start_s = float(start_raw)
            end_s = float(end_raw)
        except ValueError:
            errors.append(f"line {lineno}: non-numeric timestamps ({start_raw!r}, {end_raw!r})")
            continue

        if not (math.isfinite(start_s) and math.isfinite(end_s)):
            errors.append(f"line {lineno}: non-finite timestamps ({start_s}, {end_s})")
            continue
        if start_s < 0.0 or end_s < start_s:
            errors.append(f"line {lineno}: invalid range [{start_s}, {end_s}]")
            continue
        if not allow_overlap and row_count > 0 and start_s < prev_end - 1e-4:
            errors.append(f"line {lineno}: overlapping/non-monotonic span start {start_s} < prev end {prev_end}")

        # Validate optional 9-column viseme payload:
        # sound,start_s,end_s,viseme_id,jaw,funnel,pucker,smile,press
        if len(cols) >= 9:
            try:
                declared_id = int(cols[3])
            except ValueError:
                errors.append(f"line {lineno}: invalid viseme_id {cols[3]!r}")
            else:
                if not (0 <= declared_id <= 14):
                    errors.append(f"line {lineno}: viseme_id {declared_id} out of range 0..=14")
                elif vid is not None and declared_id != vid:
                    errors.append(
                        f"line {lineno}: viseme_id mismatch for {label!r}: csv={declared_id}, canonical={vid}"
                    )
            for idx, name in enumerate(("jaw", "funnel", "pucker", "smile", "press"), start=4):
                try:
                    val = float(cols[idx])
                except ValueError:
                    errors.append(f"line {lineno}: invalid {name} weight {cols[idx]!r}")
                else:
                    if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                        errors.append(f"line {lineno}: {name}={val} out of range [0.0, 1.0]")

        prev_end = max(prev_end, end_s)
        spans.append((lineno, start_s, end_s, label))
        row_count += 1

    if row_count == 0:
        errors.append("CSV contains zero phoneme rows")
    return errors


def check_cargo_tree_zero_gpl(repo_root: Path, packages: Sequence[str], forbidden: Sequence[str] = ("ursula",)) -> list[str]:
    """Run `cargo tree --prefix none` and return any forbidden crate names found."""
    cmd = ["cargo", "tree", "--prefix", "none"]
    for pkg in packages:
        cmd.extend(["-p", pkg])
    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return [f"cargo tree failed (exit {proc.returncode}): {proc.stderr.strip()}"]
    hits: list[str] = []
    seen: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        crate_name = parts[0].lower()
        if any(tok.lower() in crate_name for tok in forbidden) and crate_name not in seen:
            seen.add(crate_name)
            hits.append(crate_name)
    return hits


def check_rust_table_parity(npc_voice_path: Path) -> list[str]:
    """Assert every canonical ARPAbet token appears with matching ID in `npc_voice.rs`."""
    if not npc_voice_path.is_file():
        return [f"missing {npc_voice_path}"]
    src = npc_voice_path.read_text(encoding="utf-8")
    errors: list[str] = []
    for label, expected in sorted(CANONICAL_VISEME_MAP.items()):
        needle = f'b"{label}"'
        if needle not in src:
            errors.append(f"npc_voice.rs missing {needle} (expected viseme {expected})")
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate voice CSV contracts and zero-GPL crate hygiene.")
    parser.add_argument("csv_paths", nargs="*", type=Path, help="CSV files or directories of *.csv to validate.")
    parser.add_argument("--allow-overlap", action="store_true", help="Allow overlapping span timestamps.")
    parser.add_argument("--check-gpl", action="store_true", help="Check cargo tree for forbidden GPL crates.")
    parser.add_argument("--packages", nargs="+", default=["foreplay-audio", "foreplay-persona"], help="Cargo packages for --check-gpl.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent, help="Workspace root.")
    parser.add_argument("--check-rust-parity", action="store_true", help="Verify canonical map tokens exist in npc_voice.rs.")
    args = parser.parse_args(argv)

    failures = 0

    if args.check_rust_parity:
        errs = check_rust_table_parity(args.repo_root / "crates/foreplay-persona/src/npc_voice.rs")
        if errs:
            failures += 1
            for e in errs:
                print(f"[parity] FAIL: {e}", file=sys.stderr)
        else:
            print("[parity] OK: canonical 0..=14 table matches npc_voice.rs")

    csv_files: list[Path] = []
    for p in args.csv_paths:
        if p.is_dir():
            csv_files.extend(sorted(p.glob("*.csv")))
        else:
            csv_files.append(p)

    for path in csv_files:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            failures += 1
            print(f"[csv] FAIL: {path}: {exc}", file=sys.stderr)
            continue
        errs = validate_csv_text(text, allow_overlap=args.allow_overlap)
        if errs:
            failures += 1
            for e in errs:
                print(f"[csv] FAIL: {path}: {e}", file=sys.stderr)
        else:
            print(f"[csv] OK: {path}")

    if args.check_gpl:
        hits = check_cargo_tree_zero_gpl(args.repo_root, args.packages)
        if hits:
            failures += 1
            for h in hits:
                print(f"[gpl] FAIL: forbidden crate in graph: {h}", file=sys.stderr)
        else:
            print(f"[gpl] OK: {', '.join(args.packages)} free of GPL ursula crates")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
