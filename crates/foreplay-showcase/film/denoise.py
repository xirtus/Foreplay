"""denoise.py FRAME.ppm GUIDES OUT.png: takes the grain out of a picture of `ski_stills` (Open Image Denoise, with the
colours and ways out that GUIDES=... wrote beside it). Needs `pip install oidn==0.2.1 numpy pillow`."""
import ctypes
import glob
import os
import sys

import numpy as np
import oidn
from PIL import Image

src, guide, out = sys.argv[1:4]
im = np.asarray(Image.open(src).convert("RGB"))
h, w, _ = im.shape
share = lambda b: np.ascontiguousarray(b.reshape(h, w, 3).astype(np.float32) / 255)
colour = share(im)
albedo = share(np.fromfile(guide + ".c", np.uint8))
normal = np.ascontiguousarray(share(np.fromfile(guide + ".n", np.uint8)) * 2 - 1)
clean = np.zeros_like(colour)
device = oidn.NewDevice()
oidn.CommitDevice(device)
f = oidn.NewFilter(device, "RT")
for name, a in (("color", colour), ("albedo", albedo), ("normal", normal), ("output", clean)):
    oidn.SetSharedFilterImage(f, name, a, oidn.FORMAT_FLOAT3, w, h)
# The package has no call for switches; what it is given is already as a screen shows it.
lib = ctypes.CDLL(glob.glob(os.path.join(os.path.dirname(oidn.__file__), "lib.linux.x64", "libOpenImageDenoise.so.*"))[0])
lib.oidnSetFilter1b.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
lib.oidnSetFilter1b(f, b"srgb", True)
oidn.CommitFilter(f)
oidn.ExecuteFilter(f)
error = oidn.GetDeviceError(device)
if error and error[0]:
    sys.exit(f"denoiser: {error}")
Image.fromarray((clean.clip(0, 1) * 255 + 0.5).astype(np.uint8)).save(out)
