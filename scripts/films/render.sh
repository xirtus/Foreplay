#!/usr/bin/env bash
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Draws a film's frames on this computer. See scripts/films/README.md.
#   render.sh FILM [--clean]
set -euo pipefail

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
stop() { printf '\nStopped: %s\n' "$*" >&2; exit 1; }
free_gb() { df -Pk "$1" | awk 'NR==2 { print int($4 / 1048576) }'; }

room() {
    local left
    left=$(free_gb "$home")
    [ "$left" -ge "$1" ] || stop "only $left GB free on the disk, this needs $1 GB. \
Nothing was deleted. Free some space and paste the line again."
}

# Only what this script made: the marker is written before anything else.
clean() {
    if [ -f "$work/.made-by-render-sh" ]; then
        rm -rf "$work"
        echo "Removed the engine copy and its build ($work)."
    fi
}

main() {
    local film=${1:-} keep=${FILM_FREE_GB:-200}
    [[ "$film" =~ ^[a-z0-9-]+$ ]] || stop "which film? For example: render.sh skate"
    home=${FILM_HOME:-$HOME/Projects/foreplay-films}
    work=$home/work
    local frames=$home/frames/$film repo=https://github.com/xirtus/Foreplay
    local ref=${FILM_REF:-master}
    mkdir -p "$home"
    if [ "${2:-}" = --clean ]; then
        clean
        return
    fi
    # One at a time; a lock left by a dead run does not count.
    if [ -f "$home/running" ] && kill -0 "$(cat "$home/running")" 2>/dev/null; then
        stop "a film is already being drawn (process $(cat "$home/running"))."
    fi
    echo $$ >"$home/running"
    trap 'rm -f "$home/running"' EXIT
    trap 'printf "\nStopped. The frames so far are kept; paste the line again to go on.\n"; exit 130' INT TERM

    command -v git >/dev/null || stop "git is missing."
    [ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
    command -v cargo >/dev/null || stop "Rust is missing. Get it from https://rustup.rs"
    # The build takes about 10 GB.
    if [ -d "$work/target" ]; then room "$keep"; else room $((keep + 15)); fi

    if [ -d "$work" ] && [ ! -f "$work/.made-by-render-sh" ]; then
        stop "$work is there but was not made by this script."
    fi
    mkdir -p "$work" "$frames"
    touch "$work/.made-by-render-sh"
    if [ ! -d "$work/engine/.git" ]; then
        say "Getting a fresh copy of the engine"
        rm -rf "$work/engine"
        git clone --quiet --depth 1 --branch "$ref" "$repo" "$work/engine"
    else
        git -C "$work/engine" fetch --quiet --depth 1 origin "$ref"
        git -C "$work/engine" checkout --quiet --detach FETCH_HEAD
    fi
    local recipe=$work/engine/scripts/films/$film.film
    [ -f "$recipe" ] || stop "there is no film called $film."
    local PACKAGE EXAMPLE WIDTH SHOTS
    . "$recipe"

    local all cores
    all=$(getconf _NPROCESSORS_ONLN)
    cores=$((all - ${FILM_SPARE_CORES:-2}))
    [ "$cores" -ge 1 ] || cores=1
    say "Building (a few minutes the first time), $cores of $all cores"
    export CARGO_TARGET_DIR=$work/target CARGO_NET_GIT_FETCH_WITH_CLI=true FILM_CORES=$cores
    (cd "$work/engine" && nice -n 15 cargo build --locked --release --jobs "$cores" \
        -p "$PACKAGE" --example "$EXAMPLE")

    # A Mac that falls asleep draws nothing.
    local awake=()
    command -v caffeinate >/dev/null && awake=(caffeinate -i)
    local shot
    for shot in $SHOTS; do
        room "$keep"
        say "Shot $shot"
        ${awake[@]+"${awake[@]}"} nice -n 15 "$CARGO_TARGET_DIR/release/examples/$EXAMPLE" \
            film "$frames" "$WIDTH" "$shot"
    done
    say "All frames are done: $frames"
    clean
}

# Read whole before it runs, and nothing below reads the script's own input.
main "$@" </dev/null
