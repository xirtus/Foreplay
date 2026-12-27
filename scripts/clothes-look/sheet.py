import sys,glob,re
from PIL import Image
v=sys.argv[1]
for y in (25,320):
  N=sorted(int(re.search(r'P_(\d+)_',f).group(1)) for f in glob.glob(f'/tmp/h_{v}/P_*_{y}.ppm')); Z=240; S=Image.new('RGB',(Z*8,Z*5))
  for k,n in enumerate(N[:40]): S.paste(Image.open(f'/tmp/h_{v}/P_{n}_{y}.ppm').resize((Z,Z)),(k%8*Z,k//8*Z))
  S.save(f'/tmp/d{y}.png')
