#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Cuts an episode from its script.

    episode.py script.json [--draft] [--only NAME,NAME] [--from B --to B]

The script lists shots in order. Each shot has a length in beats of the music running at that
moment, so every cut lands on the beat. Finished parts are kept in WORK/<name of the script>/ and
only made again when their line in the script or their file changed.

Shot:   {"id", "clip" (path, or "a.mp4"), "beats", "in" seconds, "speed", "from"/"to" framing
         [x, y, width] in shares of the picture for stills and slow pushes, "grade", "panel": true for
         small clips shown inside a frame, "cut": {"way": "swirl|wave|burst", "beats": n} into the next,
         "slate": [project, date], "text": [[from beat, to beat, "words", style]], "boom": [beats]}
"""
import argparse, hashlib, json, os, pathlib, subprocess, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
FORGE = os.environ.get("FORGE", str(HERE / "forge/target/release/forge"))
FPS = 24


def run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode:
        sys.exit("failed: " + " ".join(map(str, cmd))[:1500] + "\n" + r.stderr[-3000:])
    return r.stdout


def still(p):
    return str(p).lower().endswith((".png", ".jpg", ".jpeg", ".webp"))


def size(p):
    w, h = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", p]).strip().split(",")[:2]
    return int(w), int(h)


def frames(p):
    return int(run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", p]).strip().strip(","))


class Clock:
    """Beats to frames, over songs placed one after the other."""

    def __init__(self, music):
        self.music = music

    def frame(self, beat):
        t = 0.0
        for i, m in enumerate(self.music):
            n = m.get("beats", 1e9)
            if beat <= n or i == len(self.music) - 1:
                return round((t + beat * 60 / m["bpm"]) * FPS)
            beat -= n
            t += n * 60 / m["bpm"]


LOOK = {  # small, honest corrections: contrast and warmth only
    "none": "null",
    "film": "eq=contrast=1.05:saturation=1.06,curves=all='0/0 0.12/0.10 0.5/0.505 0.9/0.915 1/0.99'",
    "sun": "eq=contrast=1.07:saturation=1.05,colorbalance=rh=0.02:bh=-0.03:rm=0.01:bm=-0.01",
    "clear": "eq=contrast=1.10:saturation=1.08:gamma=0.97",
    "deep": "eq=contrast=1.14:saturation=1.02:gamma=0.90",
}


def cut_shot(s, n, W, H, out, draft):
    """One shot as n frames at full size."""
    look = LOOK[s.get("grade", "film")]
    enc = ["-frames:v", n, "-r", FPS, "-c:v", "libx264", "-preset", "veryfast" if draft else "medium", "-crf", "18" if draft else "11", "-pix_fmt", "yuv444p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-an", out]
    src = s["clip"]
    end = ",scale=out_color_matrix=bt709:out_range=tv,format=yuv444p"
    if still(src) and s.get("still_panel"):
        w, h = size(src)
        ph = int(H * 0.72) // 2 * 2
        pw = int(ph * w / h) // 2 * 2
        g = (f"[0:v]split[a][b];[a]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,crop={W // 4}:{H // 4},gblur=14,eq=brightness=-0.18:saturation=0.8,scale={W}:{H}[bg];"
             f"[b]scale={pw}:{ph}:flags=lanczos,unsharp=5:5:0.4:5:5:0,pad={pw + 4}:{ph + 4}:2:2:color=white[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2-{int(H * 0.04)},setsar=1,{look}{end}[o]")
        run(["ffmpeg", "-v", "error", "-y", "-loop", 1, "-framerate", FPS, "-i", src, "-filter_complex", g, "-map", "[o]", *enc])
        return
    if still(src):
        w, h = size(src)
        a, b = s.get("from", [0.5, 0.5, 1.0]), s.get("to", [0.5, 0.5, 0.88])
        # widest 16:9 window that fits, then the framing is a share of it
        bw = min(w, h * W / H)
        k = 1.5 if not draft else 1
        p = f"(0.5-0.5*cos(PI*min(on/{max(n - 1, 1)}\\,1)))" if s.get("ease", True) else f"min(on/{max(n - 1, 1)}\\,1)"
        lerp = lambda i: f"({a[i]}+({b[i]}-{a[i]})*{p})"
        up = max(1.0, W * k / (bw * min(a[2], b[2])))
        # zoompan works on a picture padded to the frame's shape, in whole pixels, so give it a large one
        uw, uh = -(-int(w * up + 2) // 2) * 2, -(-int(h * up + 2) // 2) * 2
        vw, vh = f"({bw * up:.3f}*{lerp(2)})", f"({bw * up * H / W:.3f}*{lerp(2)})"
        x0 = f"clip({lerp(0)}*{uw}-{vw}/2\\,0\\,{uw}-{vw})"
        y0 = f"clip({lerp(1)}*{uh}-{vh}/2\\,0\\,{uh}-{vh})"
        # perspective takes fractions of a pixel, so slow moves do not shake
        q = f"perspective=x0='{x0}':y0='{y0}':x1='{x0}+{vw}':y1='{y0}':x2='{x0}':y2='{y0}+{vh}':x3='{x0}+{vw}':y3='{y0}+{vh}':interpolation=cubic:sense=source:eval=frame"
        vf = f"scale={uw}:{uh}:flags=lanczos,{q},scale={W}:{H}:flags=area,setsar=1,{look}{end}"
        run(["ffmpeg", "-v", "error", "-y", "-loop", 1, "-framerate", FPS, "-i", src, "-vf", vf, *enc])
        return
    w, h = size(src)
    speed = s.get("speed", 1.0)
    rate = s.get("rate", FPS)  # frames of the clip shown a second at speed 1
    pts = f"setpts=N/({rate}*{speed})/TB,fps={FPS}"
    fit = f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}"
    sharp = "" if w >= W else ",unsharp=5:5:0.45:5:5:0"
    grab = ["-ss", f"{s.get('in', 0.0):.4f}", "-i", src]
    if s.get("panel"):
        # a small clip stays small and crisp, over a dark, soft copy of itself
        ph = int(H * 0.74) // 2 * 2
        pw = int(ph * w / h) // 2 * 2
        if pw > W * 0.86:
            pw = int(W * 0.86) // 2 * 2
            ph = int(pw * h / w) // 2 * 2
        g = (f"[0:v]{pts},split[a][b];[a]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,crop={W // 4}:{H // 4},gblur=14,eq=brightness=-0.18:saturation=0.8,scale={W}:{H}:flags=bicubic[bg];"
             f"[b]scale={pw}:{ph}:flags=lanczos,unsharp=5:5:0.5:5:5:0,pad={pw + 4}:{ph + 4}:2:2:color=white@0.9[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2-{int(H * 0.02)},setsar=1,{look}{end}[v]")
        run(["ffmpeg", "-v", "error", "-y", *grab, "-filter_complex", g + ";[v]tpad=stop_mode=clone:stop_duration=20[o]", "-map", "[o]", *enc])
        return
    move = ""
    if "from" in s or "to" in s:
        a, b = s.get("from", [0.5, 0.5, 1.0]), s.get("to", [0.5, 0.5, 1.0])
        p = f"(0.5-0.5*cos(PI*min(on/{max(n - 1, 1)}\\,1)))"
        L = lambda i: f"({a[i]}+({b[i]}-{a[i]})*{p})"
        vw, vh = f"({W}*{L(2)})", f"({H}*{L(2)})"
        x0, y0 = f"clip({L(0)}*{W}-{vw}/2\\,0\\,{W}-{vw})", f"clip({L(1)}*{H}-{vh}/2\\,0\\,{H}-{vh})"
        move = f",perspective=x0='{x0}':y0='{y0}':x1='{x0}+{vw}':y1='{y0}':x2='{x0}':y2='{y0}+{vh}':x3='{x0}+{vw}':y3='{y0}+{vh}':interpolation=cubic:sense=source:eval=frame"
    run(["ffmpeg", "-v", "error", "-y", *grab, "-vf", f"{pts},{fit}{sharp}{move},setsar=1,{look},tpad=stop_mode=clone:stop_duration=20{end}", *enc])


def made(work, name, key, make):
    """Keeps a part until what it was made from changes."""
    h = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]
    p = work / f"{name}-{h}.mp4"
    if not p.exists():
        for o in work.glob(f"{name}-??????????.mp4"):
            o.unlink()
        t = work / f"part-{name}.mp4"
        make(t)
        t.rename(p)
        print("made", name, flush=True)
    return p


# --- captions -----------------------------------------------------------------------------------

def stamp(f):
    t = max(f, 0) / FPS
    return f"{int(t // 3600)}:{int(t // 60) % 60:02d}:{t % 60:05.2f}"


def captions(shots, clock, W, H, path):
    k = H / 1080
    P = lambda x: int(round(x * k))
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: say,Lato,{P(60)},&H00FFFFFF,&H00FFFFFF,&H50000000,&H00000000,-1,0,0,0,100,100,0,0,1,{2.2 * k:.1f},0,1,{P(96)},{P(96)},{P(84)},1
Style: big,Lato Black,{P(190)},&H00FFFFFF,&H00FFFFFF,&H60000000,&H00000000,0,0,0,0,100,100,{-2 * k:.1f},0,1,{2.5 * k:.1f},0,1,{P(90)},{P(90)},{P(150)},1
Style: mid,Lato Black,{P(96)},&H00FFFFFF,&H00FFFFFF,&H60000000,&H00000000,0,0,0,0,100,100,0,0,1,{2 * k:.1f},0,5,{P(120)},{P(120)},0,1
Style: note,Lato,{P(40)},&H00E8E8E8,&H00FFFFFF,&H50000000,&H00000000,0,0,0,0,100,100,0,0,1,{1.8 * k:.1f},0,5,{P(120)},{P(120)},0,1
Style: slate,Geist Mono Medium,{P(25)},&H00FFFFFF,&H00FFFFFF,&H50000000,&H00000000,0,0,0,0,100,100,{1.5 * k:.1f},0,1,{1.5 * k:.1f},0,7,{P(96)},{P(96)},{P(70)},1
Style: cardbig,Lato Black,{P(170)},&H00FFFFFF,&H00FFFFFF,&H60000000,&H00000000,0,0,0,0,100,100,{6 * k:.1f},0,1,0,0,5,0,0,0,1
Style: cardlink,Lato,{P(54)},&H00E0E0E0,&H00FFFFFF,&H50000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
Style: cardnote,Lato,{P(34)},&H00A8A8A8,&H00FFFFFF,&H50000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
Style: blur,Lato,{P(60)},&H58000000,&H00FFFFFF,&H78000000,&H00000000,-1,0,0,0,100,100,0,0,1,{16 * k:.1f},0,1,{P(96)},{P(96)},{P(84)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    beat = 0.0
    for s in shots:
        f = lambda b: clock.frame(beat + b)
        for t in s.get("text", []):
            a, b, words, style = (t + ["say"])[:4]
            words = words.replace("\n", "\\N")
            x, y = f(a), f(b) - 1
            fade = "\\fad(170,130)"
            if style == "say":
                # a soft dark breath behind the words, then the words, rising a little
                ev.append((0, x, y, "blur", f"{{{fade}\\blur{P(26)}}}{words}"))
                ev.append((2, x, y, "say", f"{{{fade}\\move({P(96)},{H - P(84) + P(16)},{P(96)},{H - P(84)},0,260)}}{words}"))
            elif style == "big":
                n, _, rest = words.partition("|")
                ev.append((2, x, y, "big", f"{{{fade}\\fscx92\\fscy92\\t(0,220,0.4,\\fscx100\\fscy100)}}{n}"))
                if rest:
                    ev.append((0, x, y, "blur", f"{{{fade}\\blur{P(26)}}}{rest}"))
                    ev.append((2, x, y, "say", f"{{{fade}}}{rest}"))
            elif style.startswith("card"):
                yy = {"cardbig": 0.42, "cardlink": 0.56, "cardnote": 0.90}[style]
                ev.append((2, x, y, style, f"{{\\fad(400,300)\\pos({W // 2},{int(H * yy)})}}{words}"))
            else:
                ev.append((2, x, y, style, f"{{{fade}}}{words}" if not words.startswith("{") else words))
        if s.get("slate"):
            x, y = f(0), f(s["beats"]) - 1
            ev.append((1, x, y, "slate", "{\\alpha&H20&}" + "    ".join(s["slate"]).upper()))
        beat += s["beats"]
    with open(path, "w") as o:
        o.write(head)
        for l, a, b, st, t in ev:
            o.write(f"Dialogue: {l},{stamp(a)},{stamp(b)},{st},,0,0,0,,{t}\n")


# --- sound --------------------------------------------------------------------------------------

SR = 48000


def load(p, start=0.0, secs=None):
    c = ["ffmpeg", "-v", "error", "-ss", f"{start}", "-i", str(p)] + (["-t", f"{secs}"] if secs else []) + ["-ac", "2", "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(c, capture_output=True, check=True).stdout, np.float32).reshape(-1, 2).copy()


def band(x, lo, hi):
    f = np.fft.rfft(x, axis=0)
    q = np.fft.rfftfreq(len(x), 1 / SR)
    g = 1 / (1 + (q / hi) ** 6) * (1 - 1 / (1 + (q / max(lo, 1)) ** 4) if lo else 1)
    return np.fft.irfft(f * (g[:, None] if x.ndim > 1 else g), len(x), axis=0)


def crash(size, seed, kind="stone"):
    """A hit made from formulas: a low thump, the crack of the hit, and pieces that land after it."""
    r = np.random.default_rng(seed)
    n = int(SR * (1.6 + 2.0 * size))
    t = np.arange(n) / SR
    thump = np.sin(2 * np.pi * (34 * t + 46 * (1 - np.exp(-t * 11)) / 11 * 1.6)) * np.exp(-t * (6.5 - 3 * size)) * (1 - np.exp(-t * 900))
    out = np.stack([thump, thump], 1) * 0.95
    noise = r.normal(size=(n, 2))
    lo, hi = (90, 2400) if kind == "stone" else (300, 6500)
    out += band(noise, lo, hi) * (np.exp(-t * 16) * (1 - np.exp(-t * 1500)))[:, None] * 0.55
    out += band(r.normal(size=(n, 2)), 40, 420) * (np.exp(-t * (3.4 - 1.6 * size)) * (1 - np.exp(-t * 30)))[:, None] * 0.75
    # what falls afterwards
    for _ in range(int(90 * size) + 14):
        a = min(r.gamma(2.0, 0.24 + 0.22 * size), n / SR - 0.2)
        i = int(a * SR)
        m = int(SR * r.uniform(0.03, 0.14))
        u = np.arange(m) / SR
        if kind == "stone":
            f = r.uniform(170, 900)
            g = np.sin(2 * np.pi * f * u) * np.exp(-u * r.uniform(60, 120)) + 0.6 * r.normal(size=m) * np.exp(-u * 130)
        else:
            f = r.uniform(500, 3800)
            g = sum(np.sin(2 * np.pi * f * q * u + r.uniform(0, 6)) * np.exp(-u * r.uniform(25, 60)) for q in (1, 2.76, 5.4)) / 3
        p = r.uniform(0.15, 0.85)
        v = r.uniform(0.02, 0.13) * (1 - a / 5) * (1.0 if kind == "stone" else 0.8)
        out[i:i + m] += (g * v)[:, None][: n - i] * np.array([np.cos(p * np.pi / 2), np.sin(p * np.pi / 2)])
    out[-2400:] *= np.linspace(1, 0, 2400)[:, None]
    return out * (0.35 + 0.65 * size)


def rise(secs, seed):
    """Air drawn in before a hit."""
    r = np.random.default_rng(seed)
    n = int(secs * SR)
    t = np.linspace(0, 1, n)
    x = band(r.normal(size=(n, 2)), 250, 5200)
    return x * (t ** 3 * (1 - np.clip((t - 0.985) / 0.015, 0, 1)))[:, None] * 0.16


def sound(script, clock, total, path):
    mix = np.zeros((total * SR // FPS + SR, 2))
    t = 0.0
    for m in script["music"]:
        secs = m["beats"] * 60 / m["bpm"] if "beats" in m else None
        tail = m.get("tail", 0.0)
        x = load(m["file"], m.get("in", 0.0), secs + tail if secs else None) * 10 ** (m.get("db", 0) / 20)
        a = int(m.get("fade_in", 0.01) * SR)
        x[:a] *= np.linspace(0, 1, a)[:, None] ** 2
        if secs and tail:
            b = int(tail * SR)
            x[-b:] *= np.linspace(1, 0, b)[:, None] ** 1.6
        i = int(round(t * SR))
        n = min(len(x), len(mix) - i)
        mix[i:i + n] += x[:n]
        t += secs or 0
    beat = 0.0
    fx = np.zeros_like(mix)
    for j, s in enumerate(script["shots"]):
        for b in s.get("boom", []):
            at, big, kind = (b + [0.5, "stone"])[:3] if isinstance(b, list) else (b, 0.5, "stone")
            c = crash(big, j * 100 + int(at * 8), kind)
            i = clock.frame(beat + at) * SR // FPS
            n = min(len(c), len(fx) - i)
            fx[i:i + n] += c[:n]
        for b in s.get("rise", []):
            c = rise(b[1], j)
            i = clock.frame(beat + b[0]) * SR // FPS - len(c)
            if i >= 0:
                fx[i:i + len(c)] += c
        for b in s.get("own", []):  # the clip's own sound: [from beat, secs, start in clip, dB]
            c = load(s["clip"], b[2], b[1]) * 10 ** (b[3] / 20)
            e = min(len(c) // 2, SR // 4)
            c[:e] *= np.linspace(0, 1, e)[:, None]
            c[-e:] *= np.linspace(1, 0, e)[:, None]
            i = clock.frame(beat + b[0]) * SR // FPS
            fx[i:i + len(c)] += c[: len(fx) - i]
        beat += s["beats"]
    # the music steps back a little while something breaks
    lvl = np.abs(fx).max(1)
    w = SR // 50
    e = lvl[: len(lvl) // w * w].reshape(-1, w).max(1)
    g, y = np.zeros(len(e)), 0.0
    for i, v in enumerate(e):
        y = max(v, y * 0.955)
        g[i] = y
    duck = np.interp(np.arange(len(mix)), np.arange(len(g)) * w, 1 - 0.42 * np.clip(g / 0.8, 0, 1))
    mix = mix * duck[:, None] + fx * 0.62
    mix = mix[: total * SR // FPS]
    # gentle limiter with look-ahead
    top = 0.84
    need = np.minimum(1, top / np.maximum(np.abs(mix).max(1), 1e-9))
    n = SR // 200
    m = need[: len(need) // n * n].reshape(-1, n).min(1)
    m = np.array([m[max(0, i - 2):i + 3].min() for i in range(len(m))])
    y = 1.0
    for i in range(len(m)):
        y = min(m[i], y + (1 - y) * 0.04)
        m[i] = y
    m = np.convolve(np.pad(m, 2, mode="edge"), np.ones(5) / 5, "valid")
    mix *= np.interp(np.arange(len(mix)), (np.arange(len(m)) + 0.5) * n, m)[:, None]
    mix = np.clip(mix, -0.89, 0.89)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-c:a", "pcm_s24le", str(path)], input=mix.astype(np.float32).tobytes(), check=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("script", type=pathlib.Path)
    a.add_argument("--draft", action="store_true", help="960x540, quick")
    a.add_argument("--work", type=pathlib.Path, default=pathlib.Path("work"))
    a.add_argument("--library", type=pathlib.Path, default=pathlib.Path("library"))
    a.add_argument("--spp", type=int)
    a.add_argument("-o", type=pathlib.Path)
    o = a.parse_args()
    script = json.loads(o.script.read_text())
    W, H = (960, 540) if o.draft else (1920, 1080)
    work = o.work / (o.script.stem + ("-draft" if o.draft else ""))
    work.mkdir(parents=True, exist_ok=True)
    shots = script["shots"]
    for m in script["music"]:
        m["file"] = str(m["file"])
    for s in shots:
        p = pathlib.Path(s["clip"])
        s["clip"] = str(p if p.is_absolute() else o.library / p)
        if not still(s["clip"]):
            a, b = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", s["clip"]]).strip().strip(",").split("/")
            s["clipfps"] = int(a) / int(b)
    clock = Clock(script["music"])
    at = [0]
    beat = 0.0
    for s in shots:
        beat += s["beats"]
        at.append(clock.frame(beat))
    total = at[-1]
    # frames that a breaking cut takes from each side
    half = [0] * (len(shots) + 1)
    for i, s in enumerate(shots[:-1]):
        if "cut" in s:
            b = s["cut"].get("beats", 2)
            c = clock.frame(sum(q["beats"] for q in shots[: i + 1]))
            half[i + 1] = max(4, round(b * (at[i + 1] - at[i]) / s["beats"] / 2))
    parts = []
    for i, s in enumerate(shots):
        lead, tail = half[i], half[i + 1]
        n = at[i + 1] - at[i]
        key = {k: v for k, v in s.items() if k not in ("text", "slate", "boom", "cut", "beats", "rise", "own")} | {"n": n, "tail": tail, "lead": lead, "size": [W, H], "m": os.path.getmtime(s["clip"]), "look": LOOK[s.get("grade", "film")]}
        full = dict(s)
        speed = s.get("speed", 1.0) * s.get("rate", FPS) / FPS
        if not still(s["clip"]) and lead:
            full["in"] = max(0.0, s.get("in", 0.0) - lead / FPS * speed * FPS / s.get("clipfps", FPS))
        body = made(work, s["id"], key, lambda t: cut_shot(full, n + lead + tail, W, H, t, o.draft))
        parts.append((body, 2 * lead, 2 * lead + n - lead - tail))  # what is left after both cuts
        if tail:
            parts.append(i)
    # the breaking cuts
    files = []
    bodies = [p for p in parts if not isinstance(p, int)]
    for p in parts:
        if isinstance(p, int):
            c = shots[p]["cut"]
            h = half[p + 1]
            A, B = bodies[p][0], bodies[p + 1][0]
            start = (half[p] + (at[p + 1] - at[p]) - h) / FPS
            key = [A.name, B.name, c, h]
            spp = o.spp or (5 if o.draft else 10)
            f = made(work, f"cut-{shots[p]['id']}", key, lambda t: run([FORGE, "morph", f"{A}@{start:.4f}", f"{B}@0", "--size", f"{W}x{H}" if o.draft else "1600x900", "--spp", spp, "--secs", f"{2 * h / FPS:.5f}", "--way", c.get("way", "swirl"), "-o", t]))
            files.append((f, 0, 2 * h))
        else:
            files.append(p)
    ass = work / "captions.ass"
    captions(shots, clock, W, H, ass)
    wav = work / "sound.wav"
    sound(script, clock, total, wav)
    cmd = ["ffmpeg", "-v", "error", "-y"]
    g = ""
    for i, (f, a0, a1) in enumerate(files):
        cmd += ["-i", f]
        g += f"[{i}:v]trim=start_frame={a0}:end_frame={a1},setpts=PTS-STARTPTS,scale={W}:{H}:flags=lanczos,setsar=1,format=yuv444p[v{i}];"
    g += "".join(f"[v{i}]" for i in range(len(files))) + f"concat=n={len(files)}:v=1:a=0[c];"
    fo = script.get("fade_out", 1.0)
    g += f"[c]ass={ass}:fontsdir={HERE / 'fonts'},fade=t=in:st=0:d={script.get('fade_in', 0.8)},fade=t=out:st={total / FPS - fo:.3f}:d={fo},format=yuv420p[v]"
    out = o.o or work / "episode.mp4"
    cmd += ["-i", wav, "-filter_complex", g, "-map", "[v]", "-map", f"{len(files)}:a", "-r", FPS, "-c:v", "libx264", "-preset", "veryfast" if o.draft else "slow", "-crf", "22" if o.draft else "17",
            "-profile:v", "high", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", "-t", f"{total / FPS:.4f}", out]
    run(cmd)
    print(out, f"{total / FPS:.1f} s, {frames(out)} frames of {total}")


if __name__ == "__main__":
    main()
