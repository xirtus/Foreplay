#!/usr/bin/env python3
"""Deterministic gate wrapper for the REA evidence-ledger required check.

Runs the stdlib validator, then emits a stable JSON receipt (sorted keys, no
timestamps, no absolute paths). This is a static ledger gate only: it never
executes Cargo tests, GPU work, performance or visual captures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument("--output", type=Path, default=None, help="optional path for the JSON receipt")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    ledger_dir = root / "docs" / "ports" / "convergence" / "rea"
    manifest_path = ledger_dir / "manifest.json"
    validator = root / "scripts" / "verify_rea_evidence_ledger.py"

    if not manifest_path.is_file() or not validator.is_file():
        print("REA gate wrapper: FAILED (missing manifest or validator)", file=sys.stderr)
        return 1

    proc = subprocess.run(
        [sys.executable, str(validator), "--root", str(root)],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print("REA gate wrapper: FAILED (validator rejected the ledger)", file=sys.stderr)
        if proc.stdout:
            print(proc.stdout.rstrip(), file=sys.stderr)
        if proc.stderr:
            print(proc.stderr.rstrip(), file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    ledger_digests = {}
    for role in sorted(files):
        rel = files[role].get("path")
        if not isinstance(rel, str):
            print(f"REA gate wrapper: FAILED (manifest files.{role} has no path)", file=sys.stderr)
            return 1
        path = ledger_dir / rel
        if not path.is_file():
            print(f"REA gate wrapper: FAILED (missing {rel})", file=sys.stderr)
            return 1
        ledger_digests[rel] = sha256(path.read_bytes())

    gate_counts: dict[str, int] = {}
    gates = json.loads((ledger_dir / "gates.json").read_text(encoding="utf-8"))["records"]
    for gate in gates:
        status = gate.get("status", "unknown")
        gate_counts[status] = gate_counts.get(status, 0) + 1
    gpu_gate_executed = any(
        gate.get("kind") in {"runtime", "perf", "visual"} and gate.get("status") == "pass"
        for gate in gates
    )
    record_counts = {
        role: files[role].get("record_count")
        for role in ("sources", "claims", "unknowns", "owners", "gates")
        if role in files
    }
    receipt = {
        "schema": "foreplay.rea-evidence-ledger.gate-receipt",
        "schema_version": "1.0.0",
        "gate": manifest.get("ci", {}).get("required_job_name"),
        "workflow": manifest.get("ci", {}).get("workflow"),
        "status": "pass",
        "validator_command": "python3 scripts/verify_rea_evidence_ledger.py",
        "validator_exit_code": proc.returncode,
        "validator_summary": proc.stdout.strip(),
        "manifest_sha256": sha256(manifest_path.read_bytes()),
        "ledger_files_sha256": ledger_digests,
        "record_counts": record_counts,
        "gate_status_counts": dict(sorted(gate_counts.items())),
        "gpu_checks_executed": gpu_gate_executed,
        "caveat": "Static ledger/citation validation only; no GPU, Cargo, runtime, performance or visual test ran.",
    }
    text = json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
