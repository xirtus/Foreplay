#!/usr/bin/env python3
"""One-command reference-distance loop: build candidate -> dump -> score -> heatmap.

Examples
--------
  # baseline (no parameter overrides)
  uv run --with numpy --with scipy --with matplotlib \
      python scripts/vulva_reference_distance/run_distance.py --label base

  # change numbers live: environment overrides only apply to this run
  echo 'VULVA_HOOD_AMP_MM,2.2' > /tmp/vulva-params.csv
  uv run --with numpy --with scipy --with matplotlib \
      python scripts/vulva_reference_distance/run_distance.py --label hood-2p2 \
      --csv /tmp/vulva-params.csv

  # or inline:
  ... run_distance.py --label try1 --set VULVA_MINORA_AMP_MM=2.2

Writes docs/people/figures/vulva/vr15-<label>-distance.json and
vr15-<label>-heatmap.png (both derived, safe to commit). The candidate dump
and the reference cache stay in the git-ignored target/vulva-reference/.

The reference cache must already exist (extract once, read-only, with
extract_vicky_reference.py); it is never committed.
"""
import argparse
import csv
import os
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent


def parse_csv(path):
    out = {}
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#") or row[0].strip() in ("parameter", "param", "key"):
                continue
            k = row[0].strip()
            v = row[1].strip() if len(row) > 1 else ""
            if k:
                out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="base")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--csv", default=None, help="CSV of KEY,VALUE parameter overrides")
    ap.add_argument("--outdir", default=str(REPO / "docs/people/figures/vulva"))
    ap.add_argument("--workdir", default=str(REPO / "target/vulva-reference"))
    ap.add_argument("--reference", default=str(REPO / "target/vulva-reference/vicky-reference.npz"))
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--n-ref", type=int, default=4000)
    ap.add_argument("--n-cand", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=1515)
    args = ap.parse_args()

    overrides = {}
    if args.csv:
        overrides.update(parse_csv(args.csv))
    for kv in args.set:
        if "=" not in kv:
            raise SystemExit(f"--set expects KEY=VALUE, got {kv!r}")
        k, v = kv.split("=", 1)
        overrides[k.strip()] = v.strip()
    env = dict(os.environ)
    env.update(overrides)

    work = pathlib.Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    out = pathlib.Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    cand = work / f"candidate-{args.label}.txt"
    js = out / f"vr15-{args.label}-distance.json"
    png = out / f"vr15-{args.label}-heatmap.png"

    if not args.skip_build:
        subprocess.run(
            ["cargo", "build", "--release", "-p", "foreplay-people",
             "--example", "vulva_reference_dump"],
            cwd=REPO, env=env, check=True)
    subprocess.run(
        ["cargo", "run", "--release", "-q", "-p", "foreplay-people",
         "--example", "vulva_reference_dump", "--", str(cand)],
        cwd=REPO, env=env, check=True)

    cmd = [
        sys.executable, str(HERE / "measure.py"),
        "--candidate", str(cand), "--reference", args.reference,
        "--out-json", str(js), "--out-heatmap", str(png),
        "--label", args.label, "--n-ref", str(args.n_ref),
        "--n-cand", str(args.n_cand), "--seed", str(args.seed),
    ]
    subprocess.run(cmd, cwd=REPO, check=True)
    if overrides:
        # Record the parameter overrides in the derived JSON (re-open + add).
        import json
        d = json.loads(js.read_text())
        d["parameter_overrides"] = overrides
        js.write_text(json.dumps(d, indent=1) + "\n")
    print("DONE", js, png)


if __name__ == "__main__":
    main()
