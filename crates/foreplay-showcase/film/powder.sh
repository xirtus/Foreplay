#!/usr/bin/env bash
# powder.sh SHOT OUT_DIR: draws one shot of the film "Powder" and makes OUT_DIR/SHOT.mp4 of it.
# SIZE=1280x720 RAYS=3 EVERY=1 SKI_STILLS=target/release/examples/ski_stills
# ALONG makes the camera go down with them instead: metres ahead, to the left, above the hips, degrees high.
# FILM is where the camera stands: degrees from the way down, metres away, share of the picture a skier fills, height.
set -euo pipefail
# Before hours of drawing: is there all that comes after it?
python3 -c "import oidn, numpy, PIL, scipy"
command -v ffmpeg > /dev/null
shot=$1 out=$2 here=$(cd "$(dirname "$0")" && pwd)
size=${SIZE:-1280x720} rays=${RAYS:-3} bin=${SKI_STILLS:-target/release/examples/ski_stills}
forest="SEED=11 SIZE=1400 OPEN=6.5 LONG=130"
# Into a hidden crack between rock towers, from the air and from the helmet. What takes longer than a runner works is
# drawn in two halves, by one build of the program: another compiler (rust-toolchain.toml) lets them land elsewhere. Both name the length of
# the whole, or the camera slows down at the end of the first.
chasm="SLOW=99 FAST=1 FROM_Z=-3.5 SUN=-75 LIGHT=0.36"
eyes="VIEW=eyes RAW=1 MOST=14 GREY=0.32"
trail="SEED=5 BEAT=1.7 FAST=7.5 CREW=3 AS=0 MORE=4 LIGHT=0.65 SUN=-20 HIGH=0.9 FILM=20,12,0.3,1.2 ALONG=9,-0.25,0.75,62"
case $shot in
    backflip) set -- forest 8.1 115 $forest SEED=2 OPEN=12 JUMPS=1 AS=1 LIGHT=0.6 SUN=-50 HIGH=1.3 FILM=-90,10,0.45,0.6 ;;
    storm) set -- forest 1.3 120 $forest SEED=10 OPEN=8 CREW=3 FALLING=1.3 LIGHT=0.62 FILM=25,12,0.34,1.2 ;;
    elk) set -- forest 1.2 125 $forest SEED=4 OPEN=10 CREW=3 HERD=30,7,0,3 LIGHT=0.85 FILM=-20,13,0.23,1.2 ;;
    carve) set -- carve 4.4 105 AS=1 LIGHT=0.55 FILM=20,14,0.42,0.6 ;;
    moguls) set -- moguls 2.0 120 CREW=3 LIGHT=0.5 FILM=20,13,0.36,0.8 ;;
    rollers) set -- rollers 1.9 105 CREW=4 AS=0 LIGHT=0.50 SUN=-70 HIGH=0.27 FILM=60,12,0.34,1.2 ;;
    hole) set -- fall 0.0 120 AS=1 LIGHT=0.55 FILM=25,2.2,0.40,8.5 ;;
    falla) set -- chasm 0.6 125 $chasm VIEW=out UNTIL=63 ;;
    fallb) set -- chasm 0.6 125 $chasm VIEW=out FROM=63 ;;
    eyes) set -- chasm 0.5 130 $chasm $eyes; rays=${RAYS:-10} ;;
    # The snow breaks off round them and goes down with them: the camera sees all of the face.
    slab) set -- steep 0.2 120 LONG=220 STEEP=0.8 SLAB=0.46,0.55,140 SLAB_AT=0.5 AS=0 LIGHT=0.40 SUN=-100 HIGH=0.42 FILM=20,45,0.14,14 ;;
    # Down a narrow bike trail between firs and under dead trunks, the camera ahead of them, in two halves.
    traila) set -- trail 1.3 150 $trail UNTIL=75 ;;
    trailb) set -- trail 1.3 150 $trail FROM=75 ;;
    tumble) set -- tumble 0.3 135 TRIP=0.84 CATCH=0 SLIP=2 RHO=95 AS=1 LIGHT=0.55 FILM=20,9,0.36,1.3 ;;
    spin) set -- jump 0.4 188 TRICK=spin FAST=11.5 AS=1 LIGHT=0.55 FILM=105,10,0.45,4.5 ;;
    stop) set -- groomed 0.7 105 STOP=1.0 AS=1 LIGHT=0.5 FILM=55,8,0.45,0.9 ;;
    friends) set -- friends 1.2 220 CREW=4 AS=0 LIGHT=0.5 FILM=172,9.5,0.42,1.4 ;;
    face) set -- powder 2.5 120 MORE=7 FALL=36 RHO=58 AS=1 LIGHT=0.55 FILM=12,2.6,0.8,1.3 ALONG=1.9,0.35,-0.30,60 ;;
    steep) set -- steep 4.6 188 LONG=200 AS=0 LIGHT=0.40 SUN=-100 HIGH=0.42 FILM=20,80,0.13,32 ;;
    drop) set -- drop 0.6 105 AS=1 LIGHT=0.55 FILM=25,15,0.32,2.2 ;;
    gate) set -- cross 0.5 120 MORE=4 CREW=4 AS=0 LIGHT=0.55 FILM=30,10,0.32,1.6 ;;
    race) set -- cross 7.4 125 MORE=4 CREW=4 AS=0 LIGHT=0.55 FILM=28,15,0.22,2.0 ;;
    pipe) set -- pipe 4.4 120 AS=0 LIGHT=0.5 FILM=15,14,0.36,0.8 ;;
    *) echo "no shot called $shot" >&2; exit 1 ;;
esac
# The physics makes 60 steps a second. 30 pictures take every second one; at 24 they took the 2nd, 5th, 7th, 10th and
# the skiers twitched.
scene=$1 from=$2 frames=$3
shift 3
mkdir -p "$out/$shot"
# See same.c.
same=
if [ "$(uname)" = Linux ] && command -v gcc > /dev/null; then
    same=$(realpath "$out")/same.so
    gcc -O2 -fno-builtin -shared -fPIC "$here/same.c" -o "$same" -lm
fi
env "$@" LD_PRELOAD="$same" GAP=0.0333333 EVERY="${EVERY:-1}" GUIDES="$out/$shot/g" "$bin" "$out/$shot/f.ppm" "$scene" "$from" "${size%x*}" "${size#*x}" "$rays" 0 0 0 0 0 0.02 "$frames"
k=0
for f in "$out/$shot"/f_*.ppm; do
    n=$(basename "$f" .ppm)
    python3 "$here/denoise.py" "$f" "$out/$shot/g_${n#f_}" "$(printf '%s/%s/%04d.png' "$out" "$shot" $k)"
    k=$((k + 1))
done
ffmpeg -loglevel error -y -framerate 30 -i "$out/$shot/%04d.png" -c:v libx264 -crf 16 -preset slow -pix_fmt yuv420p -movflags +faststart "$out/$shot.mp4"
