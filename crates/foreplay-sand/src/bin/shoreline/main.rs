//! Walk onto the beach: `cargo run --release -p foreplay-sand --features app --bin shoreline`
//!
//! - no arguments: a window with the filmed scenes, and a beach to play on
//! - `--play` or `--game`: start on the beach, to build freely or to hold the tide
//! - `--scene castle`: start with that scene (walk, swash, hands, hole, three, castle, drip, tide)
//! - `--shots DIR`: no window; save pictures of the scenes there. `--frames 60,300` picks the moments
//! - `--bench`: no window; time every scene, sand and picture apart
//! - `--size 1920x1080` in real pixels, `--look fastest|light|balanced|sharp|best|finest`, `--quiet`
//! - `--panels` puts the menus and readings on those pictures, `--play --shots DIR` works through every tool
mod headless;
mod panels;
mod sound;
mod window;

use foreplay_sand::{play::ACTS, render::Look};

pub type Failure = Box<dyn std::error::Error>;

#[derive(Clone, Debug, Default)]
pub struct Options {
    pub size: Option<(u32, u32)>,
    /// None: whatever this machine draws in time
    pub look: Option<Look>,
    pub scene: Option<usize>,
    pub play: bool,
    pub game: bool,
    pub shots: Option<String>,
    pub frames: Option<Vec<u32>>,
    pub bench: bool,
    pub quiet: bool,
    pub panels: bool,
    pub watch: Option<(f32, f32, f32)>,
}
fn options() -> Result<Options, Failure> {
    let mut o = Options::default();
    let mut a = std::env::args().skip(1);
    while let Some(k) = a.next() {
        let mut value = || a.next().ok_or_else(|| format!("{k} needs a value"));
        match k.as_str() {
            "--bench" => o.bench = true,
            "--play" => o.play = true,
            "--game" => (o.play, o.game) = (true, true),
            "--quiet" => o.quiet = true,
            "--panels" => o.panels = true,
            "--shots" => o.shots = Some(value()?),
            "--watch" => {
                let v = value()?;
                let n: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                let [d, deg, h] = n[..] else {
                    return Err("--watch takes DIST,DEG,HEIGHT".into());
                };
                o.watch = Some((d, deg, h));
            }
            "--frames" => {
                let v = value()?;
                o.frames = Some(v.split(',').map(str::parse).collect::<Result<_, _>>()?);
            }
            "--scene" => {
                let v = value()?;
                let i = ACTS.iter().position(|a| a.id == v);
                o.scene = Some(i.ok_or_else(|| format!("no scene is called {v}"))?);
            }
            "--look" => {
                let v = value()?;
                let l = Look::ALL.iter().find(|l| l.name.eq_ignore_ascii_case(&v));
                o.look = Some(*l.ok_or_else(|| format!("no look is called {v}"))?);
            }
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').ok_or("--size takes WIDTHxHEIGHT")?;
                o.size = Some((w.parse()?, h.parse()?));
            }
            _ => return Err(format!("unknown option {k}").into()),
        }
    }
    Ok(o)
}
fn main() -> Result<(), Failure> {
    let o = options()?;
    if o.shots.is_some() || o.bench {
        headless::run(&o)
    } else {
        window::run(o)
    }
}
pub fn device(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), Failure> {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: surface,
        ..Default::default()
    }))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("shoreline"),
        required_features: adapter.features() & wgpu::Features::FLOAT32_FILTERABLE,
        required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
        ..Default::default()
    }))?;
    Ok((adapter, device, queue))
}
