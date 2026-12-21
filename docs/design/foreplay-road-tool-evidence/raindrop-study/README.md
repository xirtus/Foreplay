# Raindrop study evidence

**2026-12-21.** Evidence for [Raindrops: liquid-lens light and Houdini-grade splash truth](../../raindrop-houdini-perfection.md).
The three source clips were supplied by the user in `/Users/xmacbookm5/Projects/raindrop/`
and are **not** copied into the repository. These are research stills, not Rainline renders
and not game assets. The stock clip's filename says "No Copyright"; that is a file name,
not a licence review. Source and permission details for public republication remain with
the user-supplied files.

## Source clips

| Short name | Container facts | SHA-256 | What it establishes |
|---|---|---|---|
| Slow Mo Guys droplet collision | 1280×720, 25 fps container, 168.04 s; burned-in label at 42.00 s: “ALL SHOTS FILMED AT 5000FPS (200 TIMES SLOWER THAN REAL TIME)” | `d3035579f0b0f34586b67c27f1709088de170613799e9ee5bfc9160a8b323068` | Controlled coloured-water/milk drop into a liquid pool: cavity → crown → fingers → pinch-off → umbrella sheet. Not rain on pavement. |
| RAIN slow-motion 4K montage | 1920×1080, 30 fps container, 161.87 s; `TIME MASTER` watermark | `46e6606b9b35b42c4c5a1f9c3470216bd0a9c65ce1a52a590eda458dc05a4be0` | Back-lit streaks, wet-leaf and window beads, and short ground-impact fingers; not a measured high-speed capture. |
| Rain stock footage | 1920×1080, 23.976 fps container, 59.03 s | `2fd76e3ac87da8e249818b351cfb76a8fff92b788446d0a14d7e12c9de66e58f` | Real rain on wet pavement: many short splash jets, ground droplets and small bright airborne drops. |

The 5000 fps and 200× figures are claims printed on the Slow Mo Guys clip (and repeated in
its published episode description). The MP4 itself is a 25 fps container, so the physical
capture rate is not recoverable from its metadata. Container frame rates are presentation
rates, not capture-speed measurements. The stock clip has no capture-FPS metadata.

## Exact-time stills from AVFoundation

These files were extracted with macOS AVFoundation at the named source times. They are the
main proof stills linked by the [review report](../../raindrop-houdini-perfection.md) and the
[foreplay-road-tool-review.html](../../foreplay-road-tool-review.html#raindrop-lens).

| File | Source clip | Source time | What it shows |
|---|---|---:|---|
| `slowmo5000-capture-label-42.00s.png` | Slow Mo Guys | 42.00 s | Burned-in “5000 fps / 200× slower” source label. |
| `slowmo5000-crown-75.30s.png` | Slow Mo Guys | 75.30 s | A raised thin crown sheet with a thicker, curled rim. |
| `slowmo5000-crown-75.90s.png` | Slow Mo Guys | 75.90 s | Rim develops distinct fingers. |
| `slowmo5000-crown-77.40s.png` | Slow Mo Guys | 77.40 s | Fingers break into beads/detached droplets; sheet-to-rim-to-drop sequence. |
| `slowmo5000-dyed-crown-109.20s.png` | Slow Mo Guys | 109.20 s | Blue dyed crown; interior colour is transmitted/refracted light, not a flat tint. |
| `rain-streaks-12.95s.png` | 4K montage | 12.95 s | Back-lit falling streaks against dark blurred foliage. |
| `rain-ground-spatter-72.82s.png` | 4K montage | 72.82 s | Wet-ground impacts as short vertical fingers and fine secondary droplets. |
| `rain-stock-spatter-4.72s.png` | stock footage | 4.72 s | Dense near-ground splatter; bright flashes and small fountain shapes dominate. |

## Contact sheets and phase stills from ffmpeg

These extra files were extracted with ffmpeg from the same user-supplied clips. They are
row-major where tiled and support the measurements in the full report and probe.

| File | Frame / extent | What it proves |
|---|---|---|
| [slowmo-5000fps-40-70s-contact.jpg](slowmo-5000fps-40-70s-contact.jpg) | 30 stills, 1 s playback spacing starting at 40 s | Overview of an early controlled impact sequence. |
| [slowmo-5000fps-selected-phases.jpg](slowmo-5000fps-selected-phases.jpg) | 13 stills at 43.0, 46.0, 47.0, 48.0, 50.0, 52.0, 58.0, 60.0, 62.0, 63.0, 64.0, 65.0, 67.0 s playback | Lab → airborne drop → first crater → crown → collapse → jet → detached drop → umbrella. |
| [slowmo-46s-preimpact.jpg](slowmo-46s-preimpact.jpg) | 46.0 s | Free drop before impact; no teardrop tail. |
| [slowmo-47s-impact.jpg](slowmo-47s-impact.jpg) | 47.0 s | First crater/ejecta sheet. |
| [slowmo-48s-crown.jpg](slowmo-48s-crown.jpg) | 48.0 s | Crown with beads at its rim. |
| [slowmo-60s-jet.jpg](slowmo-60s-jet.jpg) | 60.0 s | Collapsed cavity feeds the central Worthington jet. |
| [slowmo-64s-pinchoff.jpg](slowmo-64s-pinchoff.jpg) | 64.0 s | A drop at the jet tip before separation. |
| [slowmo-65s-umbrella.jpg](slowmo-65s-umbrella.jpg) | 65.0 s | Thin umbrella sheet spreading from the jet. |
| [rain-stock-4-8s-motion.jpg](rain-stock-4-8s-motion.jpg) | 16 stills, 4 fps, 4–8 s of the stock clip | Real pavement impacts: many tiny jets, droplets and crowns, not one hero splash. |
| [rain-stock-splash-detail.png](rain-stock-splash-detail.png) | 4.25 s stock frame, cropped 760×420 then enlarged 2× | Bright specular airborne drops, blurred columns and short ground jets. |
| [rain-4k-montage-contact.jpg](rain-4k-montage-contact.jpg) | 16 stills, 10 s spacing | Surface beads/water on leaves and windows; a source of lens-shaped beads, not timing data. |

The 5000 fps clip has a scale-free liquid-pool substrate. Use its phase order and shape
vocabulary, not absolute times/energies; do not quote a millimetre crown height or film
thickness from these stills. Its playback run from 46 to 67 s is about 0.105 s real at the
claimed 200× slowdown, and the sampled crown sequence at 75.30 → 77.40 s is about 10.5 ms real.

## Reproduce the measurements

```sh
python3 scripts/review/raindrop_houdini_probe.py \
  --output docs/design/foreplay-road-tool-evidence/raindrop-study/raindrop-houdini-probe.json
```

The probe reads `crates/foreplay-render/src/precipitation.rs` for the live rain capacity,
extent, size bounds and default shutter. It computes projected sizes, terminal-speed
Weber/Reynolds/Ohnesorge numbers, the exact Snell map through a smooth sphere (IOR 1.333),
and the motion smear at the default 1/48 s shutter. It is a design calculation, not a
render or a solver receipt. It reports both camera references: 1440×900 / 58° vertical FOV
(focal 811.8 px, the planning/sizing convention) and 1440×900 / 53° (focal 902.6 px, the
live capture FOV used by the report). At 53° the 0.3–2.0 m cone is 2.114 m³ with 2.00 expected
drops at 0.92 intensity, and the 4 mm / 0.5 m drop smears 327.8 px at 1/48 s; at 58° the
same numbers are 2.613 m³, 2.47 drops and 294.8 px. The one-diameter shutter threshold
(1/2178.9 s) is independent of field of view.

## Limits

- The 5000 fps clip has no visible scale bar, drop diameter or impact-velocity instrument.
  Use it for **phase order and topology**, not absolute constants.
- Its substrate is a liquid pool. A hard-pavement crown, prompt splash, contact-time and
  film-thickness regime need a dry/wet solid-surface reference separately.
- The stock clip has no capture-fps metadata. Its short jets are read as motion phases
  across sampled frames, not as measured millisecond timings.
- No video pixels are used as a texture, sprite sheet, or shipped asset. No Houdini solve,
  lens shader or GPU timestamp was run for this study.
