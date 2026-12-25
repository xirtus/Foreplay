"""Times the dive with one part of its shader switched off at a time (swell-bench)."""
import pathlib
import re
import shutil
import subprocess
import tempfile

LOOK = pathlib.Path("crates/foreplay-swell/src/look")
FLAT = "ReefSkin(vec3(0.2), n, 0.9, 1.0)"


def swap(text, *pairs):
    for a, b in pairs:
        assert a in text, a
        text = text.replace(a, b)
    return text


def grey(text, name):
    """The picture `name` paints is one plain grey."""
    head = re.search(r"@fragment fn " + name + r"\(i: \w+\) -> @location\(0\) vec4<f32> \{", text)
    return text[: head.end()] + " if (f.size.x > 0.0) { return vec4(vec3(0.2), 1.0); }\n" + text[head.end() :]


VARIANTS = {
    "as it is": lambda t: t,
    "rock of the floor plain": lambda t: swap(t, ("reef_skin(reef_asked(i.at, n, a, k, px), i.at", f"reef_skin({FLAT}, i.at")),
    "stones and corals plain": lambda t: swap(t, ("r = reef_asked(p, n, a, kind, w);", f"r = {FLAT};")),
    "floor grey": lambda t: grey(t, "floor_fs"),
    "stones grey": lambda t: grey(t, "fs"),
    "plants grey": lambda t: grey(t, "plant_fs"),
    "surface grey": lambda t: grey(t, "top_under"),
    "all grey": lambda t: grey(grey(grey(grey(grey(t, "floor_fs"), "fs"), "plant_fs"), "top_under"), "beast_fs"),
    "plants stand still": lambda t: swap(t, ("let v = surge(own.xyz + vec3(0.0, max(0.15, p.y * more.x * 0.8), 0.0), deep) * gust;", "let v = vec3(0.1) * gust;")),
    "one tap of shadow": lambda t: swap(t, ("k < 9; k++) {\n        let a = f32(k) * 2.399", "k < 1; k++) {\n        let a = f32(k) * 2.399")),
}

shader = (LOOK / "deep.wgsl").read_text()
for name, change in VARIANTS.items():
    with tempfile.TemporaryDirectory() as d:
        for f in LOOK.glob("*.wgsl"):
            shutil.copy(f, d)
        (pathlib.Path(d) / "deep.wgsl").write_text(change(shader))
        cmd = "target/release/swell --shots shots --dive --at 20,-6,10 --aim 0.3,-0.1,-1 --time 0.1 --size 1920x1080 --bench 24"
        out = subprocess.run(cmd.split(), env={"SWELL_SHADERS": d}, capture_output=True, text=True, check=False)
        lines = [l for l in out.stdout.splitlines() if "ms" in l and "step" not in l]
        print(name + ":", *(lines or [out.stderr[-600:]]), sep="\n  ", flush=True)
