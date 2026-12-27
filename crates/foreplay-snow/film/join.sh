#!/bin/bash
# Joins all pieces in order, without encoding again: join.sh OUT.mp4 (a whole path)
cd "${HERE:-$(dirname "$0")}"; for f in act[1-8]-*.mp4; do echo "file '$PWD/$f'"; done > /tmp/pieces.txt
ffmpeg -v error -y -f concat -safe 0 -i /tmp/pieces.txt -c copy -movflags +faststart "$1"
