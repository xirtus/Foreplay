#!/usr/bin/env bash
# Mandatory serialized Cargo wrapper for Foreplay on local Macs (and optional on Linux).
#
# Guarantees:
#   - Serializes concurrent invocations via lockf (macOS) or flock (Linux).
#   - Forces CARGO_BUILD_JOBS=2 to prevent 16 GiB swap thrashing.
#   - Uses the pinned toolchain from rust-toolchain.toml (unless +toolchain is passed).
#   - Enables SCCACHE_DIR + RUSTC_WRAPPER=sccache + CARGO_INCREMENTAL=0 ONLY when
#     `command -v sccache` succeeds (never leaves a stale rustc-wrapper config lie).
#   - Refuses `--workspace` / `--all` on <= 18 GiB hosts unless FP_ALLOW_WORKSPACE=1.
#   - Supports `--check` to print toolchain, sccache, lock, RAM, and disk status
#     without invoking cargo.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR/.." rev-parse --show-toplevel 2>/dev/null || (cd "$SCRIPT_DIR/.." && pwd))"
TOOLCHAIN_FILE="$REPO_ROOT/rust-toolchain.toml"
LOCK_FILE="${FP_CARGO_LOCK:-/tmp/foreplay_cargo.lock}"
OS_NAME="$(uname -s)"
WORKSPACE_RAM_LIMIT_BYTES=$((18 * 1024 * 1024 * 1024))

read_pinned_toolchain() {
    if [ -f "$TOOLCHAIN_FILE" ]; then
        awk -F'"' '/^[[:space:]]*channel[[:space:]]*=/ { print $2; exit }' "$TOOLCHAIN_FILE"
    fi
}

detect_total_mem_bytes() {
    case "$OS_NAME" in
        Darwin)
            sysctl -n hw.memsize 2>/dev/null || echo 0
            ;;
        Linux)
            awk '/^MemTotal:/ { printf "%.0f\n", $2 * 1024; exit }' /proc/meminfo 2>/dev/null || echo 0
            ;;
        *)
            echo 0
            ;;
    esac
}

detect_lock_tool() {
    case "$OS_NAME" in
        Darwin)
            if [ -x /usr/bin/lockf ]; then
                echo "/usr/bin/lockf -k"
            elif command -v lockf >/dev/null 2>&1; then
                echo "$(command -v lockf) -k"
            fi
            ;;
        Linux)
            if command -v flock >/dev/null 2>&1; then
                command -v flock
            elif command -v lockf >/dev/null 2>&1; then
                echo "$(command -v lockf) -k"
            fi
            ;;
        *)
            if command -v flock >/dev/null 2>&1; then
                command -v flock
            elif command -v lockf >/dev/null 2>&1; then
                echo "$(command -v lockf) -k"
            fi
            ;;
    esac
}

print_ram_summary() {
    local total_bytes="$1"
    local total_gib="unknown"
    if [ "$total_bytes" -gt 0 ] 2>/dev/null; then
        total_gib="$(awk -v b="$total_bytes" 'BEGIN { printf "%.1f GiB", b / 1073741824 }')"
    fi
    case "$OS_NAME" in
        Darwin)
            local free_mib swap_line
            free_mib="$(vm_stat 2>/dev/null | awk '
                /page size of/ { ps = $8 }
                /^Pages free:/ { gsub(/\./, "", $3); f = $3 }
                /^Pages speculative:/ { gsub(/\./, "", $3); s = $3 }
                /^Pages inactive:/ { gsub(/\./, "", $3); i = $3 }
                END { if (ps > 0) printf "%.0f MiB free+spec (%.0f MiB reclaimable w/ inactive)", ((f + s) * ps) / 1048576, ((f + s + i) * ps) / 1048576; else print "unknown" }
            ')"
            swap_line="$(sysctl -n vm.swapusage 2>/dev/null || echo "unknown")"
            echo "ram: ${total_gib} total | ${free_mib} | swap: ${swap_line}"
            ;;
        Linux)
            local avail_gib swap_free
            avail_gib="$(awk '/^MemAvailable:/ { printf "%.1f GiB available", $2 / 1048576; exit }' /proc/meminfo 2>/dev/null || echo "unknown")"
            swap_free="$(awk '/^SwapFree:/ { printf "%.1f GiB swap free", $2 / 1048576; exit }' /proc/meminfo 2>/dev/null || echo "unknown")"
            echo "ram: ${total_gib} total | ${avail_gib} | ${swap_free}"
            ;;
        *)
            echo "ram: ${total_gib} total"
            ;;
    esac
}

print_disk_summary() {
    local repo_avail tmp_avail
    repo_avail="$(df -h "$REPO_ROOT" 2>/dev/null | awk 'NR == 2 { print $4 " avail of " $2 " (" $5 " used)" }')"
    tmp_avail="$(df -h /tmp 2>/dev/null | awk 'NR == 2 { print $4 " avail of " $2 " (" $5 " used)" }')"
    echo "disk($REPO_ROOT): ${repo_avail:-unknown}"
    echo "disk(/tmp): ${tmp_avail:-unknown}"
}

PINNED_TOOLCHAIN="$(read_pinned_toolchain)"
TOTAL_MEM_BYTES="$(detect_total_mem_bytes)"
LOCK_CMD="$(detect_lock_tool)"
SCCACHE_BIN="$(command -v sccache || true)"
DEFAULT_SCCACHE_DIR="${SCCACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/sccache}"

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
fi

if [ "${1:-}" = "--check" ]; then
    echo "repo_root: $REPO_ROOT"
    echo "os: $OS_NAME"
    echo "pinned_toolchain: ${PINNED_TOOLCHAIN:-unset (rust-toolchain.toml missing)}"
    if command -v rustup >/dev/null 2>&1; then
        default_tc="$(cd / && rustup default 2>/dev/null || echo "unavailable")"
        echo "default_toolchain: $default_tc"
        if [ -n "$PINNED_TOOLCHAIN" ]; then
            pinned_re="$(printf '%s' "$PINNED_TOOLCHAIN" | sed 's/\./\\./g')"
            if (cd / && rustup toolchain list 2>/dev/null) | awk '{ print $1 }' | grep -Eq "^${pinned_re}(-|$)"; then
                echo "pinned_installed: yes"
            else
                echo "pinned_installed: NO (install: rustup toolchain install ${PINNED_TOOLCHAIN} --profile minimal --component clippy rustfmt)"
            fi
        fi
    else
        echo "default_toolchain: rustup not found"
    fi
    if [ -n "$SCCACHE_BIN" ]; then
        echo "sccache: enabled ($SCCACHE_BIN, SCCACHE_DIR=$DEFAULT_SCCACHE_DIR, CARGO_INCREMENTAL=0)"
    else
        echo "sccache: absent (RUSTC_WRAPPER will be unset; no stale wrapper used)"
    fi
    echo "cargo_build_jobs: 2"
    if [ -n "$LOCK_CMD" ]; then
        echo "lock: $LOCK_CMD $LOCK_FILE"
    else
        echo "lock: MISSING (neither lockf nor flock found)"
    fi
    print_ram_summary "$TOTAL_MEM_BYTES"
    print_disk_summary
    if [ "${FP_ALLOW_WORKSPACE:-0}" = "1" ]; then
        echo "workspace_guard: overridden (FP_ALLOW_WORKSPACE=1)"
    elif [ "$TOTAL_MEM_BYTES" -gt 0 ] && [ "$TOTAL_MEM_BYTES" -le "$WORKSPACE_RAM_LIMIT_BYTES" ]; then
        echo "workspace_guard: active (refuses --workspace/--all on <= 18 GiB host)"
    else
        echo "workspace_guard: standby (host RAM > 18 GiB or unknown)"
    fi
    exit 0
fi

if [ $# -eq 0 ]; then
    echo "Usage: scripts/fp-cargo.sh [--check] <cargo args...>" >&2
    exit 64
fi

# Refuse --workspace / --all before `--` on <= 18 GiB hosts unless explicitly overridden.
has_workspace_flag=0
for arg in "$@"; do
    if [ "$arg" = "--" ]; then
        break
    fi
    if [ "$arg" = "--workspace" ] || [ "$arg" = "--all" ]; then
        has_workspace_flag=1
        break
    fi
done

if [ "$has_workspace_flag" -eq 1 ] && [ "${FP_ALLOW_WORKSPACE:-0}" != "1" ]; then
    if [ "$TOTAL_MEM_BYTES" -gt 0 ] && [ "$TOTAL_MEM_BYTES" -le "$WORKSPACE_RAM_LIMIT_BYTES" ]; then
        mem_gib="$(awk -v b="$TOTAL_MEM_BYTES" 'BEGIN { printf "%.1f", b / 1073741824 }')"
        cat >&2 <<EOF
Refusing --workspace / --all on this ${mem_gib} GiB host (prevents swap thrashing across 81 crates).
Use one of:
  - Target specific crate(s): scripts/fp-cargo.sh check -p <crate>
  - Push a PR to run sharded GitHub Actions CI (.github/workflows/pr-ci.yml)
  - Offload full workspace builds to headless Colab via colab_cargo.py
Override only if intentional: FP_ALLOW_WORKSPACE=1 scripts/fp-cargo.sh $*
EOF
        exit 2
    fi
fi

if [ -z "$LOCK_CMD" ]; then
    echo "ERROR: neither lockf nor flock is installed; refusing unlocked cargo build." >&2
    exit 1
fi

export CARGO_BUILD_JOBS=2

if [ -n "$PINNED_TOOLCHAIN" ]; then
    case "$1" in
        +*) ;;
        *) export RUSTUP_TOOLCHAIN="$PINNED_TOOLCHAIN" ;;
    esac
fi

if [ -n "$SCCACHE_BIN" ]; then
    export SCCACHE_DIR="$DEFAULT_SCCACHE_DIR"
    export RUSTC_WRAPPER="$SCCACHE_BIN"
    export CARGO_INCREMENTAL=0
    mkdir -p "$SCCACHE_DIR"
else
    if [ "${RUSTC_WRAPPER:-}" = "sccache" ]; then
        unset RUSTC_WRAPPER
    fi
fi

if [ "$OS_NAME" = "Darwin" ] && [ -x /usr/bin/lockf ]; then
    exec /usr/bin/lockf -k "$LOCK_FILE" cargo "$@"
elif [ "$LOCK_CMD" = "flock" ] || [ "$(basename "$LOCK_CMD" 2>/dev/null || true)" = "flock" ]; then
    exec flock "$LOCK_FILE" cargo "$@"
else
    # Fallback for non-standard lockf paths.
    # shellcheck disable=SC2086
    exec $LOCK_CMD "$LOCK_FILE" cargo "$@"
fi
