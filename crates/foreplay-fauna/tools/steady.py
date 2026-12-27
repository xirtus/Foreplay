"""python3 steady.py FILM.mp4: says in which seconds the camera shakes or pictures repeat.

A film that looks right in stills can still shake. Run this on every finished film, and look
at 24 pictures in a row as well. Needs ffmpeg and numpy.
"""
import subprocess, sys, numpy as np
W, H, K = 480, 270, 4
f = sys.argv[1]
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-vf", f"scale={W}:{H}:flags=area,format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
a, b = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", f], capture_output=True, text=True).stdout.strip().strip(",").split("/")
fps = int(a) / int(b)
F = np.frombuffer(raw, np.uint8).reshape(-1, H, W)
win = np.outer(np.hanning(H), np.hanning(W)).astype(np.float32)
def spec(x):
    x = x.astype(np.float32); return np.fft.rfft2((x - x.mean()) * win)
v, sure, d, last = [], [], [], spec(F[0])
for p, q in zip(F, F[1:]):
    s = spec(q); c = s * np.conj(last); last = s
    r = np.fft.irfft2(c / (np.abs(c) + 1e-3)); y, x = np.unravel_index(r.argmax(), r.shape)
    v.append(((x - W if x > W / 2 else x) * K, (y - H if y > H / 2 else y) * K))
    sure.append(r.max()); d.append(np.abs(q.astype(np.int16) - p).mean())
v, sure, d = np.array(v, float), np.array(sure), np.array(d)
ok = (sure[1:] > .03) & (sure[:-1] > .03) & (np.abs(v[1:]).max(1) <= 160) & (np.abs(v[:-1]).max(1) <= 160)
flip = ok & (((v[1:] * v[:-1]) < 0) & (np.minimum(np.abs(v[1:]), np.abs(v[:-1])) >= K)).any(1)
n, bad = round(fps), 0
for i in range(0, len(flip), n):
    k, still = int(flip[i:i + n].sum()), int((d[i:i + n] < .02).sum())
    if k >= 4 or 3 <= still < n * .6:
        bad += 1; print(f"{i / fps:6.1f} s: camera reverses {k} times, up to {np.abs(v[1:][i:i + n][ok[i:i + n]]).max(initial=0):.0f} px; {still} repeated frames")
print(f"{'LOOK AT' if bad else 'STEADY:'} {bad} of {len(flip) // n + 1} seconds")
