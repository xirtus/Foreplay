#!/usr/bin/env bash
# cut.sh DIR OUT.mp4: joins the shots of the film "Powder" that lie in DIR as SHOT.mp4, all of them and whole.
set -euo pipefail
dir=$1 out=$2
# It opens quiet, gets steeper and wilder, races, and ends with friends.
order="elk carve storm rollers stop moguls face backflip pipe spin gate race drop tumble steep traila trailb slab falla fallb eyesa eyesb friends"
list=$(mktemp)
for shot in $order; do
    [ -f "$dir/$shot.mp4" ] || { echo "no $shot.mp4 in $dir" >&2; [ -n "${DRAFT:-}" ] && continue; exit 1; }
    echo "file '$(realpath "$dir/$shot.mp4")'" >> "$list"
done
ffmpeg -loglevel error -y -f concat -safe 0 -i "$list" -r 24 -c:v libx264 -crf 17 -preset slow -pix_fmt yuv420p -movflags +faststart "$out"
rm "$list"
ffprobe -v error -show_entries format=duration -of csv=p=0 "$out"
