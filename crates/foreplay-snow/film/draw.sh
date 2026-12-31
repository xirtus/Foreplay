#!/bin/bash
# Draws acts of the snow film at 1920x1080, 30 pictures a second, in pieces of 10 seconds.
# draw.sh PROGRAM ACT...   writes to the folder it is in, or to $HERE. Pieces already there are kept: an act
# starts again at the first missing one.
# A scene can end before its longest time: the program stops there, and actN.done says the act is whole.
# Pieces: actN-000.mp4 ... ; join.sh puts them together.
prog=$1; shift; here=${HERE:-$(cd "$(dirname "$0")" && pwd)}; long=(0 768 780 2724 1716 5202 852 5100 1380)
[ -e /opt/lavapipe/lvp_icd.json ] && export VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/opt/lavapipe/lvp_icd.json}
for a in "$@"; do
  [ -e "$here/act$a.done" ] && continue
  p=0; while [ -e "$here/act$a-$(printf %03d $p).mp4" ]; do p=$((p+1)); done
  d=/tmp/film/$a; rm -rf $d; mkdir -p $d
  "$prog" --show $a --size 1920x1080 --film $((p*600)),$((long[a]-1)),2 --shots $d > /tmp/film/$a.log 2>&1 & w=$!
  k=0; over=""
  while [ -z "$over" ]; do
    last=$d/film-$(printf %04d $((k*300+300))).png # the one after: then the piece is whole
    while [ ! -e $last ] && kill -0 $w 2>/dev/null; do sleep 5; done
    [ -e $last ] || { wait $w && over=1 || { echo "act $a stopped early"; break; }; }
    [ -e $d/film-$(printf %04d $((k*300))).png ] || break
    out=act$a-$(printf %03d $((p+k))).mp4
    ffmpeg -v error -y -framerate 30 -start_number $((k*300)) -i $d/film-%04d.png -frames:v 300 -c:v libx264 -crf 16 -preset fast -pix_fmt yuv420p /tmp/film/$out && cp /tmp/film/$out "$here/" || { echo "act $a: piece $((p+k)) could not be made"; over=""; kill $w; break; }
    for i in $(seq $((k*300)) $((k*300+299))); do rm -f $d/film-$(printf %04d $i).png; done
    k=$((k+1))
    [ -n "$over" ] && ls $d | grep -q png && over=""
  done
  [ -n "$over" ] && touch "$here/act$a.done"
done
