#!/usr/bin/env python3
"""Real skulls to build heads around, from the free collection of CT scans of
413 dogs and wild dogs and 18 cats (Czeibert et al. 2024, CC0,
https://doi.org/10.6084/m9.figshare.c.7296568.v1).

  skull_scan.py list [WORD]         names in the collection, e.g. CARA, WOLF, RFOX
  skull_scan.py fetch NAME FOLDER   one skull (35 to 180 MB) out of the 51 GB archive
  skull_scan.py measure FILE        length, width and height of the bone in mm, and
                                    FILE.png: from above, from the front, from the side

FILE is what `fetch` wrote, a .nii.gz. Bone is everything over 350 Hounsfield
units; specks and the table under the head are left out. The length is taken
along the longest line from nose to back, however the head lay in the scanner.
A lower jaw that was scanned with the skull counts towards the height. Scans
never go into the repository. Needs numpy, and scipy and Pillow for `measure`.
"""
import gzip
import io
import pathlib
import struct
import sys
import urllib.request
import zipfile

ARCHIVE = "https://ndownloader.figshare.com/files/47187529"
BONE = 350


class Remote(io.RawIOBase):
    """A file on a server, read piece by piece."""

    def __init__(self, url):
        self.url, self.at = url, 0
        with self.ask(0, 0) as answer:
            self.size = int(answer.headers["Content-Range"].split("/")[-1])

    def ask(self, first, last):
        want = urllib.request.Request(self.url, headers={"Range": f"bytes={first}-{last}"})
        answer = urllib.request.urlopen(want, timeout=300)
        if answer.status != 206:
            raise OSError("the server sends only the whole archive")
        return answer

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, room):
        last = min(self.size, self.at + len(room)) - 1
        if last < self.at:
            return 0
        with self.ask(self.at, last) as answer:
            data = answer.read()
        room[: len(data)] = data
        self.at += len(data)
        return len(data)


def archive():
    return zipfile.ZipFile(io.BufferedReader(Remote(ARCHIVE), 1 << 22))


def listing(word=""):
    for item in archive().infolist():
        if item.filename.endswith(".nii.gz") and word.upper() in item.filename.upper():
            print(f"{item.file_size >> 20:4} MB  {pathlib.PurePosixPath(item.filename).name}")


def fetch(name, folder):
    scans = archive()
    found = [i for i in scans.infolist() if i.filename.endswith(".nii.gz") and name in i.filename]
    if len(found) != 1:
        sys.exit(f"{len(found)} scans fit {name}, see `list`")
    out = pathlib.Path(folder) / pathlib.PurePosixPath(found[0].filename).name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(scans.read(found[0]))
    print(out)


def measure(path):
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    raw = gzip.open(path).read()
    count = struct.unpack("<8h", raw[40:56])[1:4]
    pitch = struct.unpack("<8f", raw[76:108])[1:4]
    kind = {2: "u1", 4: "<i2", 16: "<f4", 512: "<u2"}[struct.unpack("<h", raw[70:72])[0]]
    start, slope, shift = struct.unpack("<3f", raw[108:120])
    grid = np.frombuffer(raw, kind, count=int(np.prod(count)), offset=int(start)).reshape(count[::-1])
    skip = [max(1, round(0.5 / p)) for p in pitch[::-1]]
    grid = grid[:: skip[0], :: skip[1], :: skip[2]].astype("f4")
    if slope:
        grid = grid * slope + shift
    cell = np.array([p * s for p, s in zip(pitch[::-1], skip)])

    parts, _ = ndimage.label(grid > BONE)
    size = np.bincount(parts.ravel())
    size[0] = 0
    bone = np.isin(parts, np.nonzero(size > 0.08 * size.max())[0])
    bone = bone[ndimage.find_objects(bone.astype(int))[0]]

    # The scanner's axes: along the head, up, and across.
    ahead, up, across = (np.argwhere(bone) * cell).T
    turns = np.radians(np.arange(-50, 50.5, 0.5))
    length, turn = max((np.ptp(ahead * np.cos(t) - up * np.sin(t)), t) for t in turns)
    height = np.ptp(ahead * np.sin(turn) + up * np.cos(turn))
    width = np.ptp(across)
    print(f"length {length:.0f} mm, width {width:.0f}, height {height:.0f}, width / length {width / length:.2f}")

    views = []
    for axis in (1, 0, 2):
        deep = np.where(bone.any(axis), bone.argmax(axis), 0).astype("f4")
        dy, dx = np.gradient(ndimage.gaussian_filter(deep, 0.7))
        light = np.where(bone.any(axis), 255 / np.sqrt(1 + dy**2 + dx**2), 0).astype("u1")
        high, wide = np.array(light.shape) * np.delete(cell, axis) * 2.2
        views.append(Image.fromarray(light).resize((int(wide), int(high))))
    sheet = Image.new("L", (sum(v.width for v in views), max(v.height for v in views)))
    x = 0
    for view in views:
        sheet.paste(view, (x, 0))
        x += view.width
    sheet.save(f"{path}.png")
    print(f"{path}.png")


if __name__ == "__main__":
    calls = {"list": (listing, 0, 1), "fetch": (fetch, 2, 2), "measure": (measure, 1, 1)}
    what, args = (sys.argv + [""])[1], sys.argv[2:]
    if what not in calls or not calls[what][1] <= len(args) <= calls[what][2]:
        sys.exit(__doc__)
    calls[what][0](*args)
