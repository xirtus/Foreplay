#!/bin/sh
# All of Fauna's tests, two programs at a time, each with its own log. 15 to 25
# minutes on 4 cores.   test_all.sh [LOGS]
set -e
cd "$(dirname "$0")/.."
logs=${1:-$(mktemp -d)}
mkdir -p "$logs"
cargo test --release -p foreplay-fauna --lib --tests --no-run 2>&1 | tee "$logs/build.txt" | grep -E "^error" -A9 || true
sed -n 's/.*Executable .*(\(.*\))$/\1/p' "$logs/build.txt" >"$logs/programs.txt"
[ -s "$logs/programs.txt" ] || { echo "it does not build: $logs/build.txt"; exit 1; }
LOGS=$logs xargs -P 2 -I{} sh -c '{} --test-threads 3 >"$LOGS/$(basename {}).log" 2>&1' <"$logs/programs.txt" && bad=0 || bad=1
grep -h "test result\|FAILED\|panicked" -A1 "$logs"/*.log || true
echo "logs: $logs"
exit $bad
