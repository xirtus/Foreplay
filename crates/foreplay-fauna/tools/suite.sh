#!/bin/sh
# All tests of this crate, its test programs side by side: about 12 minutes on
# four cores instead of 25. Draw no pictures meanwhile. Logs lie in the folder
# given; each ends with "exit 0" if it passed.
#   crates/foreplay-fauna/tools/suite.sh LOG_FOLDER
set -e
mkdir -p "$1"
logs=$(cd "$1" && pwd)
cd "$(dirname "$0")/.."
cargo test --release -p foreplay-fauna --no-run --message-format=json > "$logs/built.json"
python3 - "$logs/built.json" > "$logs/programs" <<'P'
import json, sys
for line in open(sys.argv[1]):
    m = json.loads(line)
    if m.get("executable") and m.get("profile", {}).get("test"):
        print(m["target"]["name"], m["executable"])
P
while read -r name program; do
    { "$program" > "$logs/$name.log" 2>&1 && code=0 || code=$?; echo "exit $code" >> "$logs/$name.log"; } &
done < "$logs/programs"
wait
tail -qn1 "$logs"/*.log | sort | uniq -c
! grep -h "FAILED$" "$logs"/*.log
