# wide.sh name  (current repo code)
mkdir -p /tmp/w_$1; cd /tmp/bd; CARGO_TARGET_DIR=/tmp/tcl cargo build --release --offline --bin wide 2>&1 | grep -A6 "^error"; OUT=/tmp/w_$1 /tmp/tcl/release/wide
python3 - $1 <<'P'
import sys
from PIL import Image
S=Image.new('RGB',(300*6,300*3))
for r,n in enumerate(['Tunde','Kenji','Leander']):
  for z in range(3):
    for k,y in enumerate((0,40)): S.paste(Image.open(f'/tmp/w_{sys.argv[1]}/{n}_{z}_{y}.ppm').resize((300,300)),((z*2+k)*300,r*300))
S.save(f'/tmp/w_{sys.argv[1]}.png')
P
