# Neptune AAA Fluid Starter Template (`neptune v0.2.0`)

Drop-in starter preset for **Foreplay Engine** projects that want AAA real-time water, waterfalls, infinite oceans, physical mist optics, and spatial hydrodynamic audio running **before you write a single line of gameplay code**.

## What You Get Out of the Box

- **Infinite CDLOD Ocean (`16 m → 50 km`):** 3-cascade GPU IFFT waves (`0.088 ms/frame`, `-52%` VRAM) + frustum-culled clipmap rings with **HPG 2024 hexagonal aperiodic tiling** (zero aerial grid repetition) and Rayleigh/Mie horizon blending.
- **Live Two-Way Multiphase Waterfalls:** Sub-0.08 ms GPU SWE cliff-lip extractor with **2-hop `> 48°` rock-ledge cascades**, **0.028 ms live GPU two-way plunge-pool coupling** (mass + outward radial momentum + boil foam), frustum/distance-LOD culled poured-glass 3D lens ribbons (`IOR = 1.333`), and `262,144` stateless sparkling streaks.
- **Physical Atmospheric Mist Optics:** 1-thread/particle compute-prepped volumetric mist with a `32³` tileable 3D curl-noise LUT (`128 KB`), **42° primary & 52° secondary spectral rainbows**, **Mie backscatter glory**, and **4-tap crepuscular sun shafts**.
- **Morton-Sorted 3D APIC/FLIP + Indirect Anisotropic SSFR:** Single-ComputePass 3D splash physics (`0.658 ms/step`) + liquid-only indirect SSFR (`0.609 ms/frame` @ 720p) + `Rg16Float` TAA/TSR motion vectors across every pass.
- **Zero-Stall 64-Byte Hydrodynamic Audio Feed:** Automatic `NeptuneAudioMix` gains (`waterfall_roar_gain`, `plunge_boil_gain`, `surf_crash_gain`, `ocean_wind_hiss`, `dominant_frequency_hz`, `spatial_source_xyz`) ready for `foreplay-audio`, plus live `FeelSpecKnob` export into Foreplay's Inspector & MCP API.

## Instant 5-Line Integration

```rust
use bevy_math::Vec3;
use foreplay_render::{
    NeptunePlugin, NeptunePresetKind, NeptuneRenderTargets, PerspectiveCamera3D, WgpuRenderDevice,
};

// 1. Attach once during project boot (or load `neptune_preset.json` via `attach_from_json`):
let render_device = WgpuRenderDevice::new_or_fallback();
let mut neptune = NeptunePlugin::attach_to_render_device(
    &render_device,
    NeptunePresetKind::FullConvergence,
    1280,
    720,
)?;

// 2. Inside your frame loop — single call steps ALL physics & renders ALL fluid passes:
neptune.tick_and_render(
    device,
    queue,
    &mut encoder,
    dt,
    &camera,
    1280,
    720,
    sun_dir,
    sun_color,
    &NeptuneRenderTargets {
        color: &hdr_color_view,
        scene_depth: Some(&scene_depth_view),
        scene_color: Some(&opaque_scene_snapshot_view),
        motion_vectors: Some(&taa_mv_view),
    },
);
queue.submit(Some(encoder.finish()));
neptune.notify_submitted();

// 3. Feed spatial audio & Inspector knobs with zero GPU stall:
let audio_mix = neptune.audio_mix(device);
let inspector_knobs = neptune.feel_spec_knobs();
```

## Available Presets

| Preset (`neptune_preset.json`) | Active Subsystems | Apple M5 Metal (`1280×720`) | Total VRAM |
|---|---|---:|---:|
| `"OpenOceanAndCoast"` | 3-cascade IFFT + CDLOD Hex Ocean + Coastal SWE + Curl Waves + Acoustics | **`2.23 ms/frame`** | `16.7 MiB` |
| `"WaterfallAndPlungePool"` | SWE + 2-Hop Lips + Two-Way Plunge + 24k Particles + 262k Streaks + Curl-LUT Vapor + 42°/52° Bow + Acoustics | **`4.58 ms/frame`** | `19.2 MiB` |
| `"FullConvergence"` | All 10 GPU subsystems + 3D Morton FLIP + Indirect SSFR + MVs | **`11.30 ms/frame`** | `48.4 MiB` |

## Standalone Upstream Crate

Neptune is also published as an independent, engine-agnostic `MPL-2.0` Rust crate at **[github.com/xirtus/neptune](https://github.com/xirtus/neptune)** (`v0.2.0`) with granular Cargo features (`ocean`, `swe`, `waterfall`, `particles`, `vapor`, `flip`, `ssfr`, `acoustics`, `world`).
