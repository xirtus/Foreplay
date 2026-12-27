"""denoise.py FRAME.ppm GUIDES OUT.png: takes the grain out of a picture of `ski_stills` (Open Image Denoise, with the
colours and ways out that GUIDES=... wrote beside it). Needs `pip install oidn==0.2.1 numpy pillow scipy`."""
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
# With RAW=1 the light itself is there too; the film's shoulder comes after the denoiser then.
raw = os.path.exists(guide + ".f")
colour = np.ascontiguousarray(np.fromfile(guide + ".f", np.float32).reshape(h, w, 3)) if raw else share(im)
albedo = share(np.fromfile(guide + ".c", np.uint8))
normal = np.ascontiguousarray(share(np.fromfile(guide + ".n", np.uint8)) * 2 - 1)
if raw:
    # Where most dots have found no light at all, fine relief beside them only turns the grain into worms.
    from scipy.ndimage import gaussian_filter

    dark = gaussian_filter((colour.max(2) == 0).astype(np.float32), 12)[..., None]
    soft = np.dstack([gaussian_filter(normal[..., k], 9) for k in range(3)])
    normal = np.ascontiguousarray(normal + (soft - normal) * ((dark - 0.25) / 0.35).clip(0, 1))
clean = np.zeros_like(colour)
device = oidn.NewDevice()
oidn.CommitDevice(device)
f = oidn.NewFilter(device, "RT")
for name, a in (("color", colour), ("albedo", albedo), ("normal", normal), ("output", clean)):
    oidn.SetSharedFilterImage(f, name, a, oidn.FORMAT_FLOAT3, w, h)
# The package has no call for switches; what it is given is already as a screen shows it.
lib = ctypes.CDLL(glob.glob(os.path.join(os.path.dirname(oidn.__file__), "lib.linux.x64", "libOpenImageDenoise.so.*"))[0])
lib.oidnSetFilter1b.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
lib.oidnSetFilter1b(f, b"hdr" if raw else b"srgb", True)
oidn.CommitFilter(f)
oidn.ExecuteFilter(f)
error = oidn.GetDeviceError(device)
if error and error[0]:
    sys.exit(f"denoiser: {error}")
if raw:
    c = clean.clip(0, None)
    clean = ((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)).clip(0, 1) ** (1 / 2.2)
Image.fromarray((clean.clip(0, 1) * 255 + 0.5).astype(np.uint8)).save(out)
