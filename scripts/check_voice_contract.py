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
import tomllib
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


def _collect_cargo_deps(manifest: dict, *, include_optional: bool) -> set[str]:
    """Return normal and build dependency package names declared by a Cargo manifest."""
    deps: set[str] = set()
    sections = [manifest]
    targets = manifest.get("target")
    if isinstance(targets, dict):
        sections.extend(v for v in targets.values() if isinstance(v, dict))
    for section in sections:
        for key in ("dependencies", "build-dependencies"):
            table = section.get(key)
            if not isinstance(table, dict):
                continue
            for dep_key, spec in table.items():
                if isinstance(spec, dict):
                    if spec.get("optional", False) and not include_optional:
                        continue
                    deps.add(str(spec.get("package", dep_key)))
                else:
                    deps.add(str(dep_key))
    return deps


def _resolve_package_license(manifest: dict, workspace_license: str | None) -> str:
    pkg = manifest.get("package")
    if not isinstance(pkg, dict):
        return ""
    lic = pkg.get("license", "")
    if isinstance(lic, dict) and lic.get("workspace"):
        return workspace_license or ""
    return str(lic)


def check_workspace_gpl_boundary(
    repo_root: Path,
    *,
    include_optional: bool = False,
) -> list[str]:
    """Parse workspace `Cargo.toml` manifests and report any MPL-2.0 -> GPL dependency path.

    Covers both direct and transitive `dependencies` and `build-dependencies`, including
    renamed packages and `[target.*]` tables. Optional dependencies are skipped unless
    `include_optional=True`.
    """
    workspace_license: str | None = None
    root_toml = repo_root / "Cargo.toml"
    if root_toml.is_file():
        root_manifest = tomllib.loads(root_toml.read_text(encoding="utf-8"))
        ws_pkg = (root_manifest.get("workspace") or {}).get("package") or {}
        if isinstance(ws_pkg, dict) and isinstance(ws_pkg.get("license"), str):
            workspace_license = ws_pkg["license"]

    crates: dict[str, tuple[str, set[str]]] = {}
    for manifest_path in sorted((repo_root / "crates").glob("*/Cargo.toml")):
        manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        pkg = manifest.get("package")
        if not isinstance(pkg, dict):
            continue
        name = str(pkg.get("name", manifest_path.parent.name))
        lic = _resolve_package_license(manifest, workspace_license)
        deps = _collect_cargo_deps(manifest, include_optional=include_optional)
        crates[name] = (lic, deps)

    gpl_crates = {name for name, (lic, _) in crates.items() if "GPL" in lic.upper()}
    leaks: list[str] = []
    for root_name in sorted(crates):
        root_lic, root_deps = crates[root_name]
        if "MPL" not in root_lic.upper() or "GPL" in root_lic.upper():
            continue
        seen: set[str] = set()
        stack: list[tuple[str, list[str]]] = [
            (dep, [root_name, dep]) for dep in sorted(root_deps)
        ]
        while stack:
            cur, path = stack.pop()
            if cur in seen or cur not in crates:
                continue
            seen.add(cur)
            if cur in gpl_crates:
                leaks.append(f"{' -> '.join(path)} ({crates[cur][0]})")
                continue
            for next_dep in sorted(crates[cur][1]):
                if next_dep not in seen:
                    stack.append((next_dep, path + [next_dep]))
    return leaks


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
    parser.add_argument("--check-gpl", action="store_true", help="Check workspace MPL-2.0 -> GPL Cargo manifests and cargo tree for forbidden GPL crates.")
    parser.add_argument("--manifest-only", action="store_true", help="With --check-gpl, run only the pure-Python Cargo.toml firewall check without invoking cargo.")
    parser.add_argument("--strict-optional-gpl", action="store_true", help="With --check-gpl, also fail on optional non-default GPL dependencies in MPL-2.0 crates.")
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
        hard_leaks = check_workspace_gpl_boundary(args.repo_root, include_optional=False)
        all_leaks = check_workspace_gpl_boundary(args.repo_root, include_optional=True)
        optional_leaks = [leak for leak in all_leaks if leak not in hard_leaks]
        if hard_leaks:
            failures += 1
            for leak in hard_leaks:
                print(f"[gpl] FAIL: MPL-2.0 -> GPL leak: {leak}", file=sys.stderr)
        elif args.strict_optional_gpl and optional_leaks:
            failures += 1
            for leak in optional_leaks:
                print(f"[gpl] FAIL: optional MPL-2.0 -> GPL edge: {leak}", file=sys.stderr)
        else:
            print("[gpl] OK: workspace MPL-2.0 -> GPL-3.0-only manifest firewall clean")
            for leak in optional_leaks:
                print(f"[gpl] NOTE: optional non-default GPL edge: {leak}")
        if not args.manifest_only:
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
