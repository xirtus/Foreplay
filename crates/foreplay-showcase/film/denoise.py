"""denoise.py FRAME.ppm GUIDES OUT.png (or --batch F1 G1 O1 F2 G2 O2 ...): takes the grain out of a picture of
`ski_stills` (Open Image Denoise, with the colours and ways out that GUIDES=... wrote beside it). Batch mode reuses one
OIDN device and filter across frames. Needs `pip install oidn==0.2.1 numpy pillow scipy`."""
import ctypes
import glob
import os
import sys

import numpy as np
import oidn
from PIL import Image


def main():
    args = sys.argv[1:]
    if args and args[0] == "--batch":
        rest = args[1:]
        if len(rest) % 3 != 0 or not rest:
            sys.exit("usage: denoise.py --batch FRAME GUIDES OUT [FRAME GUIDES OUT ...]")
        jobs = [(rest[i], rest[i + 1], rest[i + 2]) for i in range(0, len(rest), 3)]
    else:
        if len(args) < 3:
            sys.exit("usage: denoise.py FRAME.ppm GUIDES OUT.png")
        jobs = [(args[0], args[1], args[2])]

    device = oidn.NewDevice()
    oidn.CommitDevice(device)
    lib = ctypes.CDLL(
        glob.glob(os.path.join(os.path.dirname(oidn.__file__), "lib.linux.x64", "libOpenImageDenoise.so.*"))[0]
    )
    lib.oidnSetFilter1b.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]

    filt = None
    filt_key = None
    colour = albedo = normal = clean = None

    for src, guide, out in jobs:
        im = np.asarray(Image.open(src).convert("RGB"))
        h, w, _ = im.shape
        share = lambda b: np.ascontiguousarray(b.reshape(h, w, 3).astype(np.float32) / 255)
        # With RAW=1 the light itself is there too; the film's shoulder comes after the denoiser then.
        raw = os.path.exists(guide + ".f")
        key = (w, h, raw)
        if filt is None or filt_key != key:
            filt = oidn.NewFilter(device, "RT")
            colour = np.zeros((h, w, 3), dtype=np.float32)
            albedo = np.zeros((h, w, 3), dtype=np.float32)
            normal = np.zeros((h, w, 3), dtype=np.float32)
            clean = np.zeros((h, w, 3), dtype=np.float32)
            for name, a in (("color", colour), ("albedo", albedo), ("normal", normal), ("output", clean)):
                oidn.SetSharedFilterImage(filt, name, a, oidn.FORMAT_FLOAT3, w, h)
            lib.oidnSetFilter1b(filt, b"hdr" if raw else b"srgb", True)
            oidn.CommitFilter(filt)
            filt_key = key

        colour[...] = np.fromfile(guide + ".f", np.float32).reshape(h, w, 3) if raw else share(im)
        albedo[...] = share(np.fromfile(guide + ".c", np.uint8))
        n_buf = share(np.fromfile(guide + ".n", np.uint8)) * 2 - 1
        if raw:
            # Where most dots have found no light at all, fine relief beside them only turns the grain into worms, and
            # colours that the picture can't show yet are stamped into it like a mosaic.
            from scipy.ndimage import gaussian_filter

            dark = gaussian_filter((colour.max(2) == 0).astype(np.float32), w / 53)[..., None]
            much = ((dark - 0.05) / 0.15).clip(0, 1)
            soften = lambda b: b + (np.dstack([gaussian_filter(b[..., k], w / 32) for k in range(3)]) - b) * much
            n_buf, albedo[...] = soften(n_buf), soften(albedo)
        normal[...] = n_buf
        oidn.ExecuteFilter(filt)
        error = oidn.GetDeviceError(device)
        if error and error[0]:
            sys.exit(f"denoiser: {error}")
        res = clean
        if raw:
            c = res.clip(0, None)
            res = ((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)).clip(0, 1) ** (1 / 2.2)
        Image.fromarray((res.clip(0, 1) * 255 + 0.5).astype(np.uint8)).save(out)


if __name__ == "__main__":
    main()
