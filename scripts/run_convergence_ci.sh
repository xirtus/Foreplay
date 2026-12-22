#!/usr/bin/env bash
# Local CPU mirror of the convergence-gates GitHub Actions workflow.
#
# It runs the three REA ledger checks from the "rea-evidence-ledger" job and the
# same `cargo test -p foreplay-ir --locked` command as the path-filtered
# "cargo-foreplay-ir-tests" job. It never runs a GPU, performance or visual
# check: the receipt always records gpu_checks_executed=false and
# gpu_gate_status=skipped-unavailable.
#
# Usage:
#   scripts/run_convergence_ci.sh [--output PATH] [--skip-cargo]
#
# The deterministic JSON receipt is printed to stdout (and written to PATH when
# --output is given). Progress and failure tails go to stderr. Exit status is 0
# only when every executed step exits 0; 1 when a step fails; 2 on bad usage.
set -u -o pipefail

usage() {
  cat <<'EOF'
Usage: scripts/run_convergence_ci.sh [--output PATH] [--skip-cargo]

  --output PATH   also write the deterministic JSON receipt to PATH
  --skip-cargo    skip `cargo test -p foreplay-ir --locked` (receipt status
                  becomes "partial"; useful for a Python-only smoke run)
  -h, --help      show this help

Environment:
  CARGO_TARGET_DIR is passed through to Cargo if set. The receipt contains no
  timestamps or absolute paths, so it is reproducible for the same checkout.
EOF
}

OUTPUT=""
SKIP_CARGO=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output)
      if [ "$#" -lt 2 ]; then
        echo "run_convergence_ci.sh: --output requires a path" >&2
        exit 2
      fi
      OUTPUT="$2"
      shift 2
      ;;
    --output=*)
      OUTPUT="${1#*=}"
      shift
      ;;
    --skip-cargo)
      SKIP_CARGO=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "run_convergence_ci.sh: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$ROOT" || exit 1

WORK="$(mktemp -d "${TMPDIR:-/tmp}/foreplay-convergence-ci.XXXXXX")" || exit 1
cleanup() {
  rm -rf "$WORK"
}
trap cleanup EXIT

STEPS="$WORK/steps.tsv"
: > "$STEPS"

run_step() {
  local id="$1"
  local cmd="$2"
  local log="$WORK/$id.log"
  printf '==> [%s] %s\n' "$id" "$cmd" >&2
  bash -o pipefail -c "$cmd" >"$log" 2>&1
  local code=$?
  if [ "$code" -eq 0 ]; then
    printf '    PASS (exit 0)\n' >&2
  else
    printf '    FAIL (exit %s); last 20 lines:\n' "$code" >&2
    tail -n 20 "$log" >&2 || true
  fi
  printf '%s\t%s\t%s\t%s\n' "$id" "$cmd" "$code" "$id.log" >> "$STEPS"
  return 0
}

run_step \
  "rea-evidence-ledger" \
  "python3 scripts/verify_rea_evidence_ledger.py"

run_step \
  "rea-ledger-validator-self-tests" \
  "python3 docs/ports/convergence/rea/test_ledger_validator.py"

mkdir -p target/convergence-ci || true
run_step \
  "rea-ledger-gate-wrapper" \
  "python3 docs/ports/convergence/rea/gate_wrapper.py --output target/convergence-ci/rea-gate-receipt.json"

if [ "$SKIP_CARGO" -eq 0 ]; then
  run_step \
    "cargo-foreplay-ir-tests" \
    "cargo test -p foreplay-ir --locked"
else
  printf 'cargo-foreplay-ir-tests\tcargo test -p foreplay-ir --locked\tskipped\t-\n' >> "$STEPS"
  printf '==> [cargo-foreplay-ir-tests] skipped (--skip-cargo)\n' >&2
fi

RECEIPT_PATH="$OUTPUT"
if [ -n "$RECEIPT_PATH" ] && [ "${RECEIPT_PATH#/}" = "$RECEIPT_PATH" ]; then
  RECEIPT_PATH="$ROOT/$RECEIPT_PATH"
fi

python3 - "$WORK" "$RECEIPT_PATH" "$ROOT" "$SKIP_CARGO" <<'PY'
import hashlib
import json
import re
import sys
from pathlib import Path

work = Path(sys.argv[1])
output_path = sys.argv[2]
root = Path(sys.argv[3])
skip_cargo = sys.argv[4] == "1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


steps = []
for row in (work / "steps.tsv").read_text(encoding="utf-8").splitlines():
    step_id, command, code, log_name = row.split("\t", 3)
    text = ""
    if log_name != "-":
        log_path = work / log_name
        if log_path.is_file():
            text = log_path.read_text(encoding="utf-8", errors="replace")
    if code == "skipped":
        steps.append({
            "id": step_id,
            "command": command,
            "status": "skipped",
            "exit_code": None,
            "reason": "--skip-cargo",
        })
        continue
    code_int = int(code)
    entry = {
        "id": step_id,
        "command": command,
        "status": "pass" if code_int == 0 else "fail",
        "exit_code": code_int,
    }
    if code_int == 0:
        if step_id == "rea-evidence-ledger":
            match = re.search(r"^REA evidence ledger: OK.*$", text, re.M)
            if match:
                entry["summary"] = match.group(0)
        elif step_id == "rea-ledger-validator-self-tests":
            match = re.search(r"^Ran (\d+) tests? in .*$", text, re.M)
            if match:
                entry["summary"] = f"Ran {match.group(1)} tests: OK"
        elif step_id == "rea-ledger-gate-wrapper":
            entry["summary"] = "deterministic gate receipt written"
            receipt = root / "target" / "convergence-ci" / "rea-gate-receipt.json"
            if receipt.is_file():
                entry["receipt_sha256"] = sha256(receipt)
        elif step_id == "cargo-foreplay-ir-tests":
            results = []
            kind = None
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("Running unittests"):
                    kind = "unit"
                elif stripped.startswith("Running tests/"):
                    kind = "integration"
                elif stripped.startswith("Doc-tests"):
                    kind = "doc"
                match = re.match(
                    r"test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored;",
                    stripped,
                )
                if match:
                    results.append({
                        "kind": kind or "unknown",
                        "status": match.group(1),
                        "passed": int(match.group(2)),
                        "failed": int(match.group(3)),
                        "ignored": int(match.group(4)),
                    })
                    kind = None
            entry["test_results"] = results
            entry["summary"] = "; ".join(
                f"{item['kind']}: {item['passed']} passed, {item['failed']} failed"
                for item in results
            )
    else:
        tail = "\n".join(text.splitlines()[-12:])
        if tail:
            entry["failure_tail"] = tail
    steps.append(entry)

failed = [step["id"] for step in steps if step["status"] == "fail"]
if failed:
    status = "fail"
elif skip_cargo:
    status = "partial"
else:
    status = "pass"

workflow = root / ".github" / "workflows" / "convergence-gates.yml"
wrapper = root / "scripts" / "run_convergence_ci.sh"
receipt = {
    "schema": "foreplay.convergence-ci.local-receipt",
    "schema_version": "1.0.0",
    "wrapper": "scripts/run_convergence_ci.sh",
    "wrapper_sha256": sha256(wrapper),
    "workflow": ".github/workflows/convergence-gates.yml",
    "workflow_sha256": sha256(workflow),
    "status": status,
    "failed_steps": failed,
    "cargo_checks_executed": not skip_cargo,
    "gpu_checks_executed": False,
    "gpu_gate_status": "skipped-unavailable",
    "gpu_caveat": (
        "No GPU, performance or visual gate was executed. This local wrapper never "
        "turns the absence of a GPU into a pass; the workflow's gpu-gate-guard job "
        "only records skipped-unavailable."
    ),
    "not_run": [
        "GitHub Actions (workflow execution, runner provisioning, artifacts)",
        "branch protection / required-check configuration",
        "gpu-gate-guard CI job (CI-only availability record; not a GPU measurement)",
        "foreplay-verifier megawave suite (excluded; see docs/design/continuum-ci-cargo-gates-v1/README.md)",
    ],
    "steps": steps,
}
text = json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
if output_path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
sys.stdout.write(text)
sys.stdout.flush()
raise SystemExit(1 if failed else 0)
PY
