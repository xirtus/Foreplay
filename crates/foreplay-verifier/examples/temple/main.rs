// SPDX-License-Identifier: GPL-3.0-only
//! Export a replay, run the actual native compute backends, then gate their
//! readbacks and a browser WebGPU capture against the same source and frames.
mod capture;
mod compare;
mod walk;
mod walk_fixture;

use foreplay_player::HydratedGameSession;
use foreplay_porthost::sha256_hex;
use foreplay_render::temple_dispatch::TEMPLE_SEED;
use foreplay_render::temple_gpu::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const PROBE_SEED: u32 = TEMPLE_SEED ^ 0x75ea_d001;
const SCENE: &str =
    include_str!("../../../../templates/coastal-temple-island/coastal_temple_island.fscn");
const SHADERS: [(&str, &str, u32); 4] = [
    ("full.wgsl", FULL_WGSL, 32768),
    ("geometry.wgsl", GEOMETRY_WGSL, 16384),
    ("shade.wgsl", SHADE_WGSL, 16384),
    ("reference.wgsl", REFERENCE_WGSL, 16384),
];
// Spaced viewpoints through the full route, plus a continuous 60 Hz turn
// across the stone threshold. Keep in time order for the browser player.
const TICKS: &[u64] = &[
    0, 60, 180, 300, 420, 540, 560, 562, 564, 566, 568, 570, 572, 574, 576, 578, 580, 582, 584,
    586, 588, 590, 650, 720, 840, 960, 1080, 1200, 1320, 1400, 1520, 1640, 1760, 1880, 2000, 2240,
    2480, 2720, 2960, 3200,
];
const USAGE: &str = "temple export DIR [WIDTHxHEIGHT] | temple metal|vulkan|verify DIR | temple preview DIR metal|vulkan WIDTHxHEIGHT TICK [YAW]";

/// All ranges are scene words. Export this same plan for browser dispatch.
/// The first six entries retain the original whole-bank check.
struct Probe {
    bank: usize,
    name: &'static str,
    words: std::ops::Range<usize>,
    signal: &'static str,
}

impl Probe {
    fn descriptor(&self) -> Value {
        json!({"bank":self.bank, "name":self.name, "offset":self.words.start * 4,
            "size":self.words.len() * 4, "signal":self.signal})
    }
}

fn probe_plan(reference: bool) -> Vec<Probe> {
    let mut plan = Vec::new();
    let mut add = |bank, name, packed, expanded, signal| {
        plan.push(Probe {
            bank,
            name,
            words: if reference { expanded } else { packed },
            signal,
        });
    };
    add(0, "detail", 0..1024, 512..4608, "rgb");
    add(1, "materials", 1024..2560, 4608..7680, "rgb");
    add(2, "lights", 2560..3584, 7680..9728, "rgb");
    add(3, "ocean", 3584..5632, 9728..13824, "rgb");
    add(4, "geometry", 5632..7680, 13824..17709, "rgb");
    add(5, "motionAudio", 7680..8192, 0..512, "both");
    // KAN hidden edges (6×8×5), output edges (8×13×5) and 20×11×2 LUT.
    for (name, start, end) in [
        ("clothHidden", 0, 120),
        ("clothOutput", 120, 380),
        ("clothLut", 380, 600),
        ("brassHidden", 600, 720),
        ("brassOutput", 720, 980),
        ("brassLut", 980, 1200),
        ("surfaces", 1200, 1488),
        ("sky", 1488, 1536),
    ] {
        add(
            1,
            name,
            1024 + start..1024 + end,
            4608 + 2 * start..4608 + 2 * end,
            "rgb",
        );
    }
    add(4, "skeleton", 5632..5812, 13824..14184, "rgb");
    add(5, "motion", 7680..7808, 0..128, "rgb");
    add(5, "voices", 7808..8064, 128..384, "pcm");
    add(5, "score", 8064..8192, 384..512, "pcm");
    if reference {
        // Only the red channel of the expanded sky. A packed scene at this
        // byte offset would be modifying unrelated meshlet geometry.
        plan.push(Probe {
            bank: 1,
            name: "referenceSkyRed",
            words: 7584..7600,
            signal: "rgb",
        });
    }
    plan
}

/// Alternative scenes are verification inputs only. Seed variation alone
/// leaves the fitted networks, LUTs, sky and joint translations unchanged.
fn probe_scene(reference: bool) -> Vec<u32> {
    if reference {
        let mut scene = pack_reference(PROBE_SEED);
        scene[4608..7680].fill(0);
        for joint in scene[13824..14184].chunks_exact_mut(6) {
            joint[3] = (f32::from_bits(joint[3]) + 0.125).to_bits();
        }
        scene
    } else {
        let mut scene = pack_banks(PROBE_SEED);
        scene[1024..2560].fill(0);
        for joint in scene[5632..5812].chunks_exact_mut(3) {
            // x is Q1.14 in the high half of the twist/x pair.
            joint[1] = joint[1].wrapping_add(0x0800_0000);
        }
        scene.to_vec()
    }
}

fn audit_shader(name: &str, source: &str, expected: u32) -> Result<()> {
    use wgpu::naga::{
        AddressSpace, Expression, ShaderStage,
        front::wgsl,
        proc::Layouter,
        valid::{Capabilities, GlobalUse, ValidationFlags, Validator},
    };
    let module = wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    let info = Validator::new(
        ValidationFlags::all(),
        Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
    .validate(&module)
    .map_err(|e| e.emit_to_string(source))?;
    if module.entry_points.len() != 1
        || module.entry_points[0].name != "temple"
        || module.entry_points[0].stage != ShaderStage::Compute
        || module.entry_points[0].workgroup_size != [TILE_SIZE, TILE_SIZE, 1]
    {
        return Err(format!("{name}: unexpected compute interface").into());
    }
    let mut layout = Layouter::default();
    layout.update(module.to_ctx())?;
    let mut bytes = 0;
    let mut banks = [0usize; 6];
    let names = [
        "detail", "material", "lighting", "ocean", "geometry", "modal",
    ];
    let mut bindings = Vec::new();
    for (handle, var) in module.global_variables.iter() {
        if let Some(binding) = var.binding {
            if binding.group != 0 {
                return Err(format!("{name}: unexpected bind group").into());
            }
            bindings.push(binding.binding);
            // A sampler-free shader could still read a material directly
            // from storage per pixel. Only the two staging routines may
            // access binding 0 outside the full-precision reference.
            if binding.binding == 0 && name != "reference.wgsl" {
                for fun in module
                    .functions
                    .iter()
                    .map(|(_, f)| f)
                    .chain([&module.entry_points[0].function])
                {
                    if !matches!(fun.name.as_deref(), Some("stage_geometry" | "stage_shade"))
                        && fun.expressions.iter().any(
                            |(_, e)| matches!(e, Expression::GlobalVariable(h) if *h == handle),
                        )
                    {
                        return Err(format!("{name}: unstaged scene read in {:?}", fun.name).into());
                    }
                }
            }
        }
        match var.space {
            AddressSpace::Handle => return Err(format!("{name}: texture/sampler binding").into()),
            AddressSpace::WorkGroup => {
                if !info.get_entry_point(0)[handle].contains(GlobalUse::READ | GlobalUse::WRITE) {
                    return Err(format!("{name}: bank missing read or write").into());
                }
                let index = names
                    .iter()
                    .position(|&n| Some(n) == var.name.as_deref())
                    .ok_or("unexpected Temple workgroup bank")?;
                banks[index] = layout[var.ty].size as usize;
                bytes += layout[var.ty].size.next_multiple_of(16);
            }
            _ => {}
        }
    }
    bindings.sort_unstable();
    let (active, interface): (&[usize], &[u32]) = match name {
        "full.wgsl" => (&[0, 1, 2, 3, 4, 5], &[0, 1, 2, 4]),
        "geometry.wgsl" => (&[3, 4], &[0, 1, 3]),
        "shade.wgsl" => (&[0, 1, 2, 5], &[0, 1, 2, 3, 4]),
        // The uncompressed path spends 16 KiB on 2,048 complex f32
        // ocean samples. It reads geometry directly from the reference.
        "reference.wgsl" => (&[3], &[0, 1, 2, 4]),
        _ => return Err("unknown shader".into()),
    };
    if bindings != interface
        || banks.iter().enumerate().any(|(i, &n)| {
            n != if name == "reference.wgsl" && i == 3 {
                16384
            } else if active.contains(&i) {
                BANK_BYTES[i]
            } else {
                0
            }
        })
    {
        return Err(
            format!("{name}: incorrect bank layout {banks:?} or bindings {bindings:?}").into(),
        );
    }
    if bytes != expected {
        return Err(format!("{name}: measured {bytes}, expected {expected} bytes").into());
    }
    Ok(())
}

fn dimensions(value: &str) -> Result<(u32, u32)> {
    let (w, h) = value.split_once('x').ok_or(USAGE)?;
    let (w, h) = (w.parse::<u32>()?, h.parse::<u32>()?);
    if w < 16 || h < 16 || u64::from(w) * u64::from(h) > 2560 * 1440 {
        return Err("expected dimensions >= 16 on each axis, at most 3,686,400 pixels".into());
    }
    Ok((w, h))
}

fn replay(width: u32, height: u32, ticks: &[u64]) -> Result<Vec<TempleFrame>> {
    let mut game = HydratedGameSession::from_fscn_str(SCENE).map_err(|e| format!("{e}"))?;
    let mut frames = Vec::with_capacity(ticks.len());
    for &tick in ticks {
        while game.frame_count < tick {
            game.step_120hz();
        }
        let yaw = 0.39 * (tick as f32 / 147.0).sin();
        frames.push(
            game.temple_frame(width, height, yaw)
                .ok_or("missing Temple route")?,
        );
    }
    Ok(frames)
}

struct Bundle {
    dir: PathBuf,
    frames: Vec<TempleFrame>,
    inputs: Value,
    width: u32,
    height: u32,
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    fs::write(path, serde_json::to_string_pretty(value)? + "\n")?;
    Ok(())
}

impl Bundle {
    fn load(dir: PathBuf, export: Option<(u32, u32)>) -> Result<Self> {
        if cfg!(target_endian = "big") {
            return Err("little-endian GPU upload required".into());
        }
        let manifest = dir.join("manifest.json");
        let (width, height) = match export {
            Some(size) => {
                fs::create_dir_all(&dir)?;
                size
            }
            None => {
                let m: Value = serde_json::from_slice(&fs::read(&manifest)?)?;
                dimensions(&format!("{}x{}", m["width"], m["height"]))?
            }
        };
        if u64::from(width) * u64::from(height) * HIT_BYTES as u64 > 128 * 1024 * 1024 {
            return Err("16 KiB replay exceeds portable storage binding size, use preview".into());
        }
        let frames = replay(width, height, TICKS)?;
        let mut inputs = BTreeMap::new();
        let mut require = |name: &str, bytes: &[u8]| -> Result<()> {
            if export.is_some() {
                fs::write(dir.join(name), bytes)?;
            } else if fs::read(dir.join(name))? != bytes {
                return Err(format!(
                    "{name} differs from current replay. Export and capture again."
                )
                .into());
            }
            inputs.insert(name.to_string(), sha256_hex(bytes));
            Ok(())
        };
        for (name, source, expected) in SHADERS {
            audit_shader(name, source, expected)?;
            require(name, source.as_bytes())?;
        }
        require("frames.bin", bytemuck::cast_slice(&frames))?;
        require("banks.bin", bytemuck::cast_slice(&pack_banks(TEMPLE_SEED)))?;
        for (reference, file) in [(false, "probe.bin"), (true, "probe-reference.bin")] {
            require(file, bytemuck::cast_slice(&probe_scene(reference)))?;
        }
        require(
            "probes.json",
            &serde_json::to_vec(&json!({
                "packed": probe_plan(false).iter().map(Probe::descriptor).collect::<Vec<_>>(),
                "reference": probe_plan(true).iter().map(Probe::descriptor).collect::<Vec<_>>(),
            }))?,
        )?;
        let (course, expected) = walk_fixture::generate()?;
        require("walk.bin", bytemuck::cast_slice(&course))?;
        require("walk.expected", bytemuck::cast_slice(&expected))?;
        require("walk.wgsl", walk_fixture::SHADER.as_bytes())?;
        require(
            "reference.bin",
            bytemuck::cast_slice(&pack_reference(TEMPLE_SEED)),
        )?;
        let meta = json!({
            "width": width, "height": height, "frameCount": frames.len(),
            "tileSize": TILE_SIZE, "workgroups": temple_workgroups(width, height),
            "scratchBytes": u64::from(width)*u64::from(height)*HIT_BYTES as u64,
            "seed": TEMPLE_SEED, "ticks": TICKS, "sceneSHA256": sha256_hex(SCENE.as_bytes()),
            "bankBytes": BANK_BYTES,
        });
        require(
            "manifest.json",
            (serde_json::to_string_pretty(&meta)? + "\n").as_bytes(),
        )?;
        Ok(Self {
            dir,
            frames,
            inputs: json!(inputs),
            width,
            height,
        })
    }

    fn invalidate(&self) -> Result<()> {
        write_json(
            &self.dir.join("verification.json"),
            &json!({"passed":false, "status":"incomplete"}),
        )
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or(USAGE)?;
    let dir = PathBuf::from(args.next().ok_or(USAGE)?);
    let args: Vec<_> = args.collect();
    match mode.as_str() {
        "export" if args.len() <= 1 => {
            let size = dimensions(args.first().map_or("256x144", String::as_str))?;
            let bundle = Bundle::load(dir, Some(size))?;
            bundle.invalidate()?;
            println!(
                "{} frames at {}x{}, workgroup bytes 32768 / 16384+16384, no textures",
                bundle.frames.len(),
                size.0,
                size.1
            );
        }
        "metal" | "vulkan" if args.is_empty() => {
            let bundle = Bundle::load(dir, None)?;
            bundle.invalidate()?;
            capture::run(&bundle, &mode)?;
        }
        "verify" if args.is_empty() => {
            let bundle = Bundle::load(dir, None)?;
            bundle.invalidate()?;
            compare::verify(&bundle)?;
        }
        "preview" if args.len() == 3 || args.len() == 4 => {
            let (w, h) = dimensions(&args[1])?;
            let tick = args[2].parse::<u64>()?;
            if tick > 36000 {
                return Err("maximum preview tick is 36000".into());
            }
            let mut frame = replay(w, h, &[tick])?[0];
            if let Some(yaw) = args.get(3) {
                frame.yaw = yaw.parse::<f32>()?.clamp(-0.45, 0.45);
            }
            fs::create_dir_all(&dir)?;
            capture::preview(&dir, &args[0], frame, tick)?;
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shader_budgets_and_replay() {
        for (name, source, expected) in SHADERS {
            audit_shader(name, source, expected).unwrap();
            assert!(audit_shader(name, source, expected - 16).is_err());
        }
        assert_eq!(size_of::<TempleFrame>(), 32);
        assert_eq!(BANK_BYTES.iter().sum::<usize>(), 32768);
        let frames = replay(257, 145, TICKS).unwrap();
        assert!(frames.iter().any(|f| f.impact > 0.5));
        assert!(frames.iter().any(|f| f.hero_z < -34.0));
        assert!(frames.windows(2).all(|p| p[0].time < p[1].time));
    }
}
