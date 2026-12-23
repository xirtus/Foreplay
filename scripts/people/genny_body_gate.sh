#!/usr/bin/env bash
# One-command six-reference Genny body gate.
#
#   scripts/people/genny_body_gate.sh [RUN_ROOT] [JSON_OUT]
#
# RUN_ROOT holds one directory per reference: vicky, mandy, nicole, jason,
# james, halloween, each with source.fpm + wrapped.fpm (and optionally
# unwrapped.fpm, metric-options.txt) as written by body_wrap_metrics.  The
# default is $GENNY_WRAP_RUNS or the local fitting scratch dir; missing inputs
# fail with a message naming the file.  No reference asset is committed.
set -euo pipefail
cd "$(dirname "$0")/../.."
DEFAULT=/Users/xmacbookm5/Projects/deluxeSoftware/genny-body-fitting/wrap4
ROOT=${1:-${GENNY_WRAP_RUNS:-$DEFAULT}}
OUT=${2:-docs/people/body-wrap-gate.json}
MD=${3:-docs/people/body-wrap-gate.md}
exec cargo run --release -p foreplay-people --example genny_body_gate -- \
  --root "$ROOT" --body-cut-frac 0.88 --out "$OUT" --md "$MD"
