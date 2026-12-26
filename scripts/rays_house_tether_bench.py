#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""One-command bare-metal SexOS RT/GPU benchmark runner over `tether`.

Example:
  python3 scripts/rays_house_tether_bench.py --check
  python3 scripts/rays_house_tether_bench.py --run rays-house-rq --wait 8
  python3 scripts/rays_house_tether_bench.py --run nvk_sexos_speed_check --wait 8 --json out.json

Safety:
  - By default only runs proven-safe binaries listed in SAFE_BINARIES.
  - Pass `--allow-experimental` to invoke unverified or diagnostic binaries
    (such as `nvk_sexos_rayquery_check`, which currently stops at smoke_build -4).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_TETHER_HOST = Path("/Users/xmacbookm5/Projects/Sex/sexwork/tether/tether_host.py")
DEFAULT_TETHER_DIR = Path("/Users/xmacbookm5/Projects/Sex/sexwork/tether/logs")

SAFE_BINARIES = {
    "rays-house-rq": "rayshouse.rq",
    "nvk_sexos_speed_check": "nvk.speed",
}


def run_tether(host_py: Path, log_dir: Path, *args: str, timeout: int = 25) -> str:
    cmd = [sys.executable, str(host_py), "--dir", str(log_dir), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"tether command failed ({proc.returncode}): {proc.stderr or proc.stdout}")
    return proc.stdout


def parse_rayshouse_rq(lines: list[str]) -> dict:
    parsed: dict = {"steps": [], "passed": False}
    for line in lines:
        if "adapter name=" in line:
            parsed["adapter"] = line.strip()
        elif "device ready ms=" in line:
            m = re.search(r"ms=(\d+)", line)
            if m:
                parsed["device_ready_ms"] = int(m.group(1))
        elif "pipeline ready ms=" in line:
            m = re.search(r"ms=(\d+)", line)
            if m:
                parsed["pipeline_ready_ms"] = int(m.group(1))
        elif "step=" in line and "hits=" in line:
            m = re.search(
                r"step=(\d+)\s+(\S+)\s+hits=(\d+)/(\d+)\s+wrong=(\d+)\s+build_ms=([\d.]+)\s+trace_ms=([\d.]+)",
                line,
            )
            if m:
                parsed["steps"].append(
                    {
                        "step": int(m.group(1)),
                        "name": m.group(2),
                        "hits": int(m.group(3)),
                        "total": int(m.group(4)),
                        "wrong": int(m.group(5)),
                        "build_ms": float(m.group(6)),
                        "trace_ms": float(m.group(7)),
                    }
                )
        elif "[rayshouse.rq] PASS" in line:
            parsed["passed"] = True
            m = re.search(r"total_ms=(\d+)", line)
            if m:
                parsed["total_ms"] = int(m.group(1))
    return parsed


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Rays House / NVK checks on bare-metal SexOS via tether.")
    ap.add_argument("--tether-host", type=Path, default=DEFAULT_TETHER_HOST)
    ap.add_argument("--tether-dir", type=Path, default=DEFAULT_TETHER_DIR)
    ap.add_argument("--check", action="store_true", help="Print tether status only.")
    ap.add_argument("--run", dest="binary", help="Binary in /bin on SexOS to run.")
    ap.add_argument("--filter", dest="log_filter", help="Boot-log substring filter for `hw TEXT`.")
    ap.add_argument("--wait", type=float, default=6.0, help="Seconds to wait after launching.")
    ap.add_argument("--allow-experimental", action="store_true")
    ap.add_argument("--json", type=Path, help="Optional path to write JSON receipt.")
    args = ap.parse_args()

    status_raw = run_tether(args.tether_host, args.tether_dir, "status")
    status = json.loads(status_raw)
    if args.check:
        print(json.dumps(status, indent=2))
        return 0 if status.get("connected") else 1

    if not status.get("connected"):
        print(f"error: tether not connected ({status})", file=sys.stderr)
        return 2

    if not args.binary:
        print("error: specify --check or --run <binary>", file=sys.stderr)
        return 2

    if args.binary not in SAFE_BINARIES and not args.allow_experimental:
        print(
            f"error: '{args.binary}' not in SAFE_BINARIES {sorted(SAFE_BINARIES)}; pass --allow-experimental to override.",
            file=sys.stderr,
        )
        return 3

    run_tether(args.tether_host, args.tether_dir, "send", f"run {args.binary}")
    time.sleep(max(args.wait, 0.5))

    needle = args.log_filter or SAFE_BINARIES.get(args.binary, args.binary)
    hw_out = run_tether(args.tether_host, args.tether_dir, "send", f"hw {needle}")
    lines = [ln.rstrip() for ln in hw_out.splitlines() if ln.strip()]

    receipt = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "peer": status.get("peer"),
        "session": status.get("session"),
        "binary": args.binary,
        "filter": needle,
        "lines": lines,
    }
    if args.binary == "rays-house-rq":
        receipt["parsed"] = parse_rayshouse_rq(lines)

    out_text = json.dumps(receipt, indent=2)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(out_text + "\n", encoding="utf-8")
    print(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
