#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
# Turnkey headless Google Colab GPU launcher for Instinct Wave 5.
# Allocates an isolated session, uploads commercial-clean trainers, runs all
# three GPU jobs sequentially, downloads checkpoints + metric JSONs, checks
# SHA-256 checksums, and always releases the VM on exit.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COLAB_BIN="${COLAB_BIN:-/Users/xmacbookm5/.local/bin/colab}"
SESSION="${COLAB_SESSION:-instinct-w5-t4}"
GPU_KIND="${COLAB_GPU:-t4}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/target/instinct-w5-checkpoints}"
VERIFY_RUST=0
ENVS=4096
BAL_EPOCHS=240
MAX_CLIPS=80
PAE_EPOCHS=40
DUAL_EPOCHS=45
FACE_EPOCHS=120

validate_pos_int() {
  local name="$1" val="$2"
  if [[ ! "${val}" =~ ^[1-9][0-9]*$ ]]; then
    echo "invalid ${name}: expected positive integer, got '${val}'" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --gpu) GPU_KIND="$2"; shift 2 ;;
    --envs) ENVS="$2"; shift 2 ;;
    --balance-epochs) BAL_EPOCHS="$2"; shift 2 ;;
    --max-clips) MAX_CLIPS="$2"; shift 2 ;;
    --pae-epochs) PAE_EPOCHS="$2"; shift 2 ;;
    --dual-epochs) DUAL_EPOCHS="$2"; shift 2 ;;
    --face-epochs) FACE_EPOCHS="$2"; shift 2 ;;
    --verify-rust) VERIFY_RUST=1; shift ;;
    -h|--help)
      cat <<'EOF'
usage: run_colab_wave5_suite.sh [OPTIONS]
  --out-dir DIR         Local destination for checkpoints + metrics JSONs
  --session NAME        Isolated Colab session name (default: instinct-w5-t4)
  --gpu KIND            Requested accelerator: t4|l4|a100 (default: t4)
  --envs N              Parallel LIPM envs for FPBAL001 (default: 4096)
  --balance-epochs N    Training epochs for FPBAL001 (default: 240)
  --max-clips N         Max MIT Ajian BVH clips for FPINST10/PAE (default: 80)
  --pae-epochs N        DeepPhase PAE epochs (default: 40)
  --dual-epochs N       FPINST10/FPINSTAH dual-branch epochs (default: 45)
  --face-epochs N       FPFACE01 LOSO epochs (default: 120)
  --verify-rust         Run cargo test verify_w5_checkpoints after download
EOF
      exit 0
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

validate_pos_int "--envs" "${ENVS}"
validate_pos_int "--balance-epochs" "${BAL_EPOCHS}"
validate_pos_int "--max-clips" "${MAX_CLIPS}"
validate_pos_int "--pae-epochs" "${PAE_EPOCHS}"
validate_pos_int "--dual-epochs" "${DUAL_EPOCHS}"
validate_pos_int "--face-epochs" "${FACE_EPOCHS}"

if [[ ! "${SESSION}" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  echo "invalid --session name: '${SESSION}'" >&2
  exit 2
fi
if [[ ! "${GPU_KIND}" =~ ^(t4|l4|a100)$ ]]; then
  echo "invalid --gpu kind: expected t4|l4|a100, got '${GPU_KIND}'" >&2
  exit 2
fi
if [[ ! -x "${COLAB_BIN}" ]]; then
  echo "colab CLI not found or not executable: ${COLAB_BIN}" >&2
  exit 1
fi

PREEXISTED=0
if "${COLAB_BIN}" sessions 2>/dev/null | grep -q "\[${SESSION}\]"; then
  PREEXISTED=1
fi
ATTEMPTED_ALLOC=0
cleanup() {
  if [[ "${ATTEMPTED_ALLOC}" -eq 1 && "${PREEXISTED}" -eq 0 ]]; then
    echo "[w5] releasing Colab session '${SESSION}'..."
    "${COLAB_BIN}" stop -s "${SESSION}" || true
  fi
}
trap cleanup EXIT

mkdir -p "${OUT_DIR}"

if [[ "${PREEXISTED}" -eq 1 ]]; then
  echo "refusing to overwrite pre-existing Colab session '${SESSION}'" >&2
  exit 1
fi

echo "[w5] allocating isolated Colab session '${SESSION}' (--gpu ${GPU_KIND})..."
ATTEMPTED_ALLOC=1
if ! "${COLAB_BIN}" new -s "${SESSION}" --gpu "${GPU_KIND}"; then
  if [[ "${GPU_KIND}" == "t4" ]]; then
    echo "[w5] t4 unavailable, trying l4..."
    "${COLAB_BIN}" new -s "${SESSION}" --gpu l4
  else
    exit 1
  fi
fi

REMOTE_DIR="/content/instinct_w5"
REMOTE_OUT="${REMOTE_DIR}/out"
"${COLAB_BIN}" exec -s "${SESSION}" --timeout 60 <<'EOF'
import os
os.makedirs("/content/instinct_w5/out", exist_ok=True)
print("remote ready: /content/instinct_w5/out")
EOF

for f in \
  fetch_ajian_motions.py \
  colab_train_balance_policy.py \
  colab_train_fpinst10_pae.py \
  colab_train_aispeak_face.py
do
  echo "[w5] uploading ${f}..."
  "${COLAB_BIN}" upload -s "${SESSION}" "${SCRIPT_DIR}/${f}" "${REMOTE_DIR}/${f}"
done

# Upload validated JSON job config so remote Python never interpolates CLI strings.
CFG_FILE="$(mktemp)"
python3 - "${CFG_FILE}" "${ENVS}" "${BAL_EPOCHS}" "${MAX_CLIPS}" "${PAE_EPOCHS}" "${DUAL_EPOCHS}" "${FACE_EPOCHS}" <<'PY'
import json, pathlib, sys
cfg = {
    "remote_dir": "/content/instinct_w5",
    "remote_out": "/content/instinct_w5/out",
    "envs": int(sys.argv[2]),
    "balance_epochs": int(sys.argv[3]),
    "max_clips": int(sys.argv[4]),
    "pae_epochs": int(sys.argv[5]),
    "dual_epochs": int(sys.argv[6]),
    "face_epochs": int(sys.argv[7]),
}
pathlib.Path(sys.argv[1]).write_text(json.dumps(cfg))
PY
"${COLAB_BIN}" upload -s "${SESSION}" "${CFG_FILE}" "${REMOTE_DIR}/job_config.json"
rm -f "${CFG_FILE}"

echo "[w5] running Job A: FPBAL001 differentiable LIPM balance policy..."
"${COLAB_BIN}" exec -s "${SESSION}" --timeout 900 <<'EOF'
import json, subprocess, sys
cfg = json.load(open("/content/instinct_w5/job_config.json"))
subprocess.run([
    sys.executable, f"{cfg['remote_dir']}/colab_train_balance_policy.py",
    "--gpu", "--envs", str(cfg["envs"]), "--epochs", str(cfg["balance_epochs"]),
    "--out-dir", cfg["remote_out"],
], check=True)
EOF

echo "[w5] running Job B: FPPAE001 + FPINST10/FPINSTAH dual GRU + FiLM..."
"${COLAB_BIN}" exec -s "${SESSION}" --timeout 1200 <<'EOF'
import json, subprocess, sys
cfg = json.load(open("/content/instinct_w5/job_config.json"))
subprocess.run([
    sys.executable, f"{cfg['remote_dir']}/colab_train_fpinst10_pae.py",
    "--gpu", "--max-clips", str(cfg["max_clips"]),
    "--epochs-pae", str(cfg["pae_epochs"]), "--epochs-dual", str(cfg["dual_epochs"]),
    "--out-dir", cfg["remote_out"],
], check=True)
EOF

echo "[w5] running Job C: FPFACE01 commercial-clean LOSO trainer..."
"${COLAB_BIN}" exec -s "${SESSION}" --timeout 900 <<'EOF'
import json, subprocess, sys
cfg = json.load(open("/content/instinct_w5/job_config.json"))
subprocess.run([
    sys.executable, f"{cfg['remote_dir']}/colab_train_aispeak_face.py",
    "--gpu", "--epochs", str(cfg["face_epochs"]),
    "--out-dir", cfg["remote_out"],
], check=True)
EOF

for artifact in \
  balance_policy_w5.fpbal001 \
  balance_metrics.json \
  deepphase_w5.fppae001 \
  instinct_w5.fpinst10 \
  instinct_w5.fpinstah \
  fpinst10_metrics.json \
  face_w5.fpface01 \
  face_metrics.json
do
  echo "[w5] downloading ${artifact}..."
  "${COLAB_BIN}" download -s "${SESSION}" "${REMOTE_OUT}/${artifact}" "${OUT_DIR}/${artifact}"
done

echo "[w5] verifying SHA-256 digests against remote metric receipts..."
python3 - "${OUT_DIR}" <<'PY'
import hashlib, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

bm = json.loads((out / "balance_metrics.json").read_text())
fm = json.loads((out / "fpinst10_metrics.json").read_text())
am = json.loads((out / "face_metrics.json").read_text())

fp_shas = fm.get("sha256") or {}
expected_fp = ("deepphase_w5.fppae001", "instinct_w5.fpinst10", "instinct_w5.fpinstah")
missing_fp = [k for k in expected_fp if not fp_shas.get(k)]
if missing_fp:
    print(f"  [MISSING] fpinst10_metrics.json missing sha256 entries: {missing_fp}", file=sys.stderr)
    sys.exit(1)

checks = [
    ("balance_policy_w5.fpbal001", bm.get("sha256")),
    ("deepphase_w5.fppae001", fp_shas["deepphase_w5.fppae001"]),
    ("instinct_w5.fpinst10", fp_shas["instinct_w5.fpinst10"]),
    ("instinct_w5.fpinstah", fp_shas["instinct_w5.fpinstah"]),
    ("face_w5.fpface01", am.get("sha256")),
]

ok = True
for name, expected in checks:
    path = out / name
    actual = sha(path)
    match = bool(expected) and actual == expected
    status = "OK" if match else "MISMATCH"
    print(f"  [{status}] {name}: {actual}")
    if not match:
        ok = False

prov = am.get("dataset_provenance") or {}
if am.get("is_synthetic_fallback") or prov.get("is_synthetic_fallback"):
    print("  [WARN] face_w5.fpface01 used synthetic_arkit_benchmark_fallback (not live AI-SPEAK/MIT data)!")
if not ok:
    sys.exit(1)
PY

if [[ "${VERIFY_RUST}" -eq 1 ]]; then
  echo "[w5] running Rust from_bytes + sensitivity verification..."
  INSTINCT_W5_CHECKPOINTS="${OUT_DIR}" \
  CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0 \
  cargo test --manifest-path "${REPO_ROOT}/Cargo.toml" \
    -p foreplay-motion --lib \
    -- verify_w5_checkpoints --ignored --nocapture
else
  echo "[w5] verify in Rust with:"
  echo "  INSTINCT_W5_CHECKPOINTS=\"${OUT_DIR}\" cargo test --manifest-path \"${REPO_ROOT}/Cargo.toml\" -p foreplay-motion --lib -- verify_w5_checkpoints --ignored --nocapture"
fi
