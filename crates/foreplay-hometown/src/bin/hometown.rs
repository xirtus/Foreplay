// SPDX-License-Identifier: MPL-2.0
//! Pictures of a building, without a window.
//!
//! `hometown [--usage office] [--storeys N] [--seed N] [--size WxH] [--samples N] [--shots DIR]
//! [--view NAME]` with views `street`, `corner`, `back`, `cut` (front wall off), `top` (roof off)
//! or `room:KIND`.
//! `--film arm|giant|quake|fire [--frames N] [--every N]` plays a disaster into numbered pictures.

use bevy_math::Vec3;
use foreplay_hometown::creature::{Grip, visit};
use foreplay_hometown::fire::Fire;
use foreplay_hometown::render::gas::Gas;
use foreplay_hometown::frame::{self, Detail};
use foreplay_hometown::ground::Ground;
use foreplay_hometown::layout::{Brief, plan};
use foreplay_hometown::model::{Building, ItemKind, Usage};
use foreplay_hometown::parts::{Frame, Part, PartKind};
use foreplay_hometown::render::debris::Debris;
use foreplay_hometown::render::{Daylight, Eye, Painter, State, read_back};
use foreplay_hometown::wreck::{Limb, Wreck};
use std::path::PathBuf;
use std::time::Instant;

struct Options {
    brief: Brief,
    size: (u32, u32),
    samples: u32,
    dir: PathBuf,
    views: Vec<String>,
    film: Option<(String, u32, u32)>,
}

fn options() -> Options {
    let mut brief = Brief::new(Usage::House);
    let mut o = Options { brief, size: (1280, 720), samples: 2, dir: PathBuf::from("shots"), views: Vec::new(), film: None };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--usage" => {
                let want = val().to_lowercase();
                let Some(u) = Usage::ALL.into_iter().find(|u| format!("{u:?}").to_lowercase() == want) else {
                    panic!("no usage {want}");
                };
                brief = Brief::new(u);
            }
            "--storeys" => brief.storeys = val().parse().expect("number"),
            "--seed" => brief.seed = val().parse().expect("number"),
            "--size" => {
                let s = val();
                let (w, h) = s.split_once('x').expect("WxH");
                o.size = (w.parse().expect("width"), h.parse().expect("height"));
            }
            "--samples" => o.samples = val().parse().expect("number"),
            "--shots" => o.dir = PathBuf::from(val()),
            "--film" => o.film = Some((val(), 240, 1)),
            "--frames" => o.film.as_mut().expect("--film first").1 = val().parse().expect("number"),
            "--every" => o.film.as_mut().expect("--film first").2 = val().parse().expect("number"),
            "--view" => o.views.push(val()),
            _ => panic!("unknown option {a}"),
        }
    }
    if o.views.is_empty() && o.film.is_some() {
        o.views = vec!["corner".into()];
    } else if o.views.is_empty() {
        o.views = ["street", "cut"].map(String::from).to_vec();
    }
    o.brief = brief;
    o
}

/// Where to look from, and which parts to leave out.
fn view(b: &Building, name: &str) -> (Eye, Box<dyn Fn(&Part) -> bool>) {
    let (lo, hi, top) = b.extent();
    let (lo, hi) = (Vec3::new(lo[0] as f32, lo[1] as f32, 0.0), Vec3::new(hi[0] as f32, hi[1] as f32, top as f32));
    let mid = (lo + hi) * 0.5;
    let r = (hi - lo).length();
    let none: Box<dyn Fn(&Part) -> bool> = Box::new(|_| false);
    let eye = |dx: f32, dy: f32, z: f32, fov| Eye { at: Vec3::new(mid.x + dx * r, lo.y + dy * r, z), target: mid - Vec3::Z * hi.z * 0.06, fov };
    match name {
        "street" => (eye(-0.55, -1.0, 1.7, 42.0), none),
        "corner" => (eye(-0.8, -0.75, hi.z * 0.75 + 2.0, 40.0), none),
        "back" => (eye(0.8, 1.9, hi.z * 0.8, 40.0), none),
        "cut" => {
            let y = lo.y + 0.6;
            (eye(-0.18, -0.95, hi.z * 0.62, 40.0), Box::new(move |p| p.center.y - p.reach().y < y && !matches!(p.kind, PartKind::Slab | PartKind::Foundation | PartKind::Item | PartKind::Beam)))
        }
        "top" => {
            let st = &b.storeys[b.storeys.len() - 1];
            let z = (st.elevation + st.height * 0.72) as f32;
            (Eye { at: Vec3::new(mid.x, lo.y - 0.25 * r, hi.z + r * 0.75), target: Vec3::new(mid.x, mid.y, st.elevation as f32), fov: 42.0 }, Box::new(move |p| p.center.z + p.reach().z > z))
        }
        _ => {
            let want = name.strip_prefix("room:").unwrap_or(name).to_lowercase();
            for st in &b.storeys {
                for m in &st.rooms {
                    if format!("{:?}", m.kind).to_lowercase() == want {
                        let (a, z) = m.bounds();
                        let f = st.elevation as f32;
                        let i = 0.45;
                        return (
                            Eye {
                                at: Vec3::new(a[0] as f32 + i, a[1] as f32 + i, f + 1.65),
                                target: Vec3::new(z[0] as f32 - i, z[1] as f32 - i, f + 0.75),
                                fov: 68.0,
                            },
                            none,
                        );
                    }
                }
            }
            panic!("no view {name}");
        }
    }
}

fn main() {
    let o = options();
    let clock = Instant::now();
    let b = plan(&o.brief);
    let f = frame::build(&b, Detail::for_building(&b));
    println!("{} parts, {} joints, {:.0} t in {:.0} ms", f.parts.len(), f.joints.len(), f.mass() / 1000.0, clock.elapsed().as_secs_f32() * 1000.0);
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("graphics adapter");
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: Painter::limits(f.parts.len()).using_resolution(adapter.limits()),
        ..Default::default()
    }))
    .expect("device");
    let mut painter = Painter::new(&dev).expect("painter");
    std::fs::create_dir_all(&o.dir).expect("make shots dir");
    if let Some((scene, frames, every)) = &o.film {
        film(&o, &dev, &queue, &mut painter, &b, f, scene, *frames, *every);
        return;
    }
    for name in &o.views {
        let (eye, hide) = view(&b, name);
        painter
            .set(&dev, &queue, &b, &f.parts, |i| State { hidden: hide(&f.parts[i]), ..Default::default() })
            .expect("parts");
        let clock = Instant::now();
        let t = painter.draw(&dev, &queue, o.size, o.samples, &eye, &Daylight::default(), &mut |_, _| {}).clone();
        let px = read_back(&dev, &queue, &t);
        let path = o.dir.join(format!("{:?}-{}.png", o.brief.usage, name.replace(':', "-")).to_lowercase());
        let img = image::RgbaImage::from_raw(o.size.0, o.size.1, px).expect("size");
        image::DynamicImage::ImageRgba8(img).to_rgb8().save(&path).expect("write picture");
        println!("{} in {:.0} ms", path.display(), clock.elapsed().as_secs_f32() * 1000.0);
    }
}

/// Plays a disaster and writes every `every`-th step as a picture.
#[allow(clippy::too_many_arguments)]
fn film(o: &Options, dev: &wgpu::Device, queue: &wgpu::Queue, painter: &mut Painter, b: &Building, f: Frame, scene: &str, frames: u32, every: u32) {
    let (mut eye, _) = view(b, &o.views[0]);
    let (lo, hi, top) = b.extent();
    if scene == "giant" {
        let mid = Vec3::new(lo[0] as f32 + 1.5, (lo[1] + hi[1]) as f32 * 0.5, top as f32 * 0.62);
        eye = Eye { at: Vec3::new(mid.x + 6.0, mid.y - 24.0, 2.0), target: mid, fov: 46.0 };
    }
    if scene == "fire" {
        let mid = Vec3::new((lo[0] + hi[0]) as f32 * 0.5, lo[1] as f32, top as f32 * 0.98);
        eye = Eye { at: mid + Vec3::new(-9.0, -15.5, -6.2), target: mid, fov: 46.0 };
    }
    let ground = Ground::around(b);
    let mut w = Wreck::new(f, ground, 1.0 / 60.0);
    painter.set(dev, queue, b, &w.parts, |_| State::default()).expect("parts");
    let mut debris = Debris::new(dev, queue, &ground).expect("particles");
    let day = Daylight::default();
    let r = 1.1f32;
    let at = |t: f32| {
        let x = lo[0] as f32 - 3.0 + 9.0 * t;
        (Vec3::new(x, hi[1] as f32, top as f32 * 0.35), Vec3::new(x, lo[1] as f32 - 2.0, top as f32 * 1.2))
    };
    let line = (lo[1] + hi[1]) as f32 * 0.5;
    let giant = |t: f32| visit(t, lo[0] as f32, line, top as f32).bones(|p| ground.height(p.x, p.y));
    let grip = (scene == "giant").then(|| Grip::new(&mut w, &giant(0.0)));
    // a strong quake: a few seconds of rolling waves, mostly sideways
    let quake = |t: f32| {
        let rise = (t / 1.5).min(1.0) * (1.0 - ((t - 9.0) / 4.0).clamp(0.0, 1.0));
        let wave = |f: f32, k: f32| (std::f32::consts::TAU * f * t + k).sin();
        Vec3::new(wave(1.1, 0.0) + 0.7 * wave(2.3, 1.0) + 0.4 * wave(4.7, 2.0), 0.8 * wave(0.9, 3.0) + 0.6 * wave(2.9, 0.5), 0.35 * wave(3.7, 1.5)) * (5.5 * rise)
    };
    let mut fire = (scene == "fire").then(|| {
        let mut f = Fire::new(&w);
        let seat = |k| b.storeys[0].rooms.iter().flat_map(|r| &r.items).find(|i| i.kind == k).map(|i| i.id);
        let first = [ItemKind::Sofa, ItemKind::Desk, ItemKind::Bed].into_iter().find_map(seat).expect("something to burn");
        let at = w.parts.iter().find(|p| p.owner.item == first).expect("its parts").center;
        f.light(&w, at, 0.35);
        f
    });
    let mut gas = fire.is_some().then(|| Gas::new(dev, &w, 0.22));
    if let Some(g) = &mut gas {
        g.sun = day.sun;
    }
    let mut moved = Vec::new();
    if scene == "arm" {
        let (a, b) = at(0.0);
        w.add_limb(Limb { a, b, radius: r });
    }
    let (mut physics, mut worst) = (0.0f32, 0.0f32);
    for i in 0..frames {
        let t = i as f32 / 60.0;
        if scene == "arm" {
            let (a, b) = at(t.min(0.9));
            w.move_limb(0, a, b);
        }
        let bones = if let Some(g) = &grip {
            let bones = giant(t);
            g.follow(&mut w, &bones);
            bones
        } else {
            Vec::new()
        };
        w.step(if scene == "quake" { quake(t) } else { Vec3::ZERO });
        if let Some(f) = &mut fire {
            f.step(&mut w, 1.0 / 60.0);
            debris.soot = (f.flames.len() as f32 / 150.0).min(1.0);
            debris.burn(f, 1.0 / 60.0);
            if let Some(g) = &mut gas {
                let now = w.take_changed();
                f.moved(&w, &now);
                g.feed(f, &w, &now);
                g.step(dev, queue, 1.0 / 60.0);
                moved.extend(now);
            }
        }
        debris.hear(&w.events, &w.parts);
        debris.step(dev, queue, 1.0 / 60.0);
        let ms = w.tally.structure_ms + w.tally.pieces_ms;
        physics += ms;
        worst = worst.max(ms);
        if i % every != 0 {
            continue;
        }
        println!("{i}: {:?}", w.tally);
        if grip.is_some() {
            painter.set_creature(dev, queue, &bones);
        }
        let mut changed = w.take_changed();
        changed.append(&mut moved);
        if let Some(f) = &fire {
            changed.extend(f.touched());
            changed.sort_unstable();
            changed.dedup();
            painter.set_fire_light(queue, b, f, t);
            println!("   fire {:.1} ms, {} flames, {:.1} MW", f.ms, f.flames.len(), f.flames.iter().map(|x| x.power).sum::<f32>() / 1000.0);
        }
        let state = |i: usize| State {
            hidden: w.gone[i],
            broken: w.broken[i],
            wear: w.wear(i),
            burn: fire.as_ref().map_or(0.0, |f| f.char(i)),
            glow: fire.as_ref().map_or(0.0, |f| f.glow(i)),
            ..Default::default()
        };
        painter.update(queue, &w.parts, changed, state).expect("parts");
        let t = painter.draw(dev, queue, o.size, o.samples, &eye, &day, &mut |enc, lit| {
            if let Some(g) = &mut gas {
                g.draw(dev, queue, enc, lit);
            }
            debris.draw(dev, queue, enc, lit);
        }).clone();
        let px = read_back(dev, queue, &t);
        let img = image::RgbaImage::from_raw(o.size.0, o.size.1, px).expect("size");
        image::DynamicImage::ImageRgba8(img).to_rgb8().save(o.dir.join(format!("{scene}-{:04}.png", i / every))).expect("write picture");
    }
    println!("physics {:.1} ms a step, worst {worst:.0}", physics / frames as f32);
}
