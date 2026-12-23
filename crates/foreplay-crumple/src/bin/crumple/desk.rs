// SPDX-License-Identifier: MPL-2.0
//! What the programs here share: reading the command line, skies, saving pictures.

use crate::paint;
use bevy_math::Vec3;
use foreplay_crumple::solver::Wall;
use foreplay_crumple::trace::{Bvh, Camera, Scene, Sky, Studio, develop};
use foreplay_crumple::{CARS, cycles::CYCLES, kit};
use std::error::Error;
use std::path::Path;

/// `--name value` pairs after the command.
#[derive(Debug)]
pub struct Args(pub Vec<String>);

impl Args {
    pub fn text(&self, name: &str) -> Option<&str> {
        self.0.iter().position(|a| a == name).and_then(|i| self.0.get(i + 1)).map(String::as_str)
    }

    pub fn number(&self, name: &str, or: f32) -> Result<f32, Box<dyn Error>> {
        self.text(name).map_or(Ok(or), |s| s.parse().map_err(|_| format!("{name} wants a number, not {s}").into()))
    }

    pub fn place(&self, name: &str, or: Vec3) -> Result<Vec3, Box<dyn Error>> {
        let Some(s) = self.text(name) else { return Ok(or) };
        let v: Vec<f32> = s.split(',').map(str::parse).collect::<Result<_, _>>()?;
        let [x, y, z] = v[..] else { return Err(format!("{name} wants x,y,z").into()) };
        Ok(Vec3::new(x, y, z))
    }

    /// The `k`th word after the command.
    pub fn word(&self, k: usize) -> Result<&str, Box<dyn Error>> {
        self.0.get(k).map(String::as_str).ok_or_else(|| "something is missing; see the top of this file".into())
    }
}

pub fn sky(file: &str, turn: f32, gain: f32) -> Result<Sky, Box<dyn Error>> {
    let img = image::open(file)?.into_rgb32f();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Ok(Sky::new(w, h, img.pixels().map(|p| Vec3::from(p.0)).collect(), turn, gain))
}

pub fn picture(scene: &Scene, sky: &Sky, cam: &Camera, size: (usize, usize), samples: u32, out: &Path) -> Result<(), Box<dyn Error>> {
    picture_on(scene, Some(paint::asphalt()), sky, cam, size, samples, out)
}

/// The same with another endless ground, or none for a scene that brings its own.
pub fn picture_on(scene: &Scene, ground: Option<foreplay_crumple::trace::Look>, sky: &Sky, cam: &Camera, size: (usize, usize), samples: u32, out: &Path) -> Result<(), Box<dyn Error>> {
    let clock = std::time::Instant::now();
    let bvh = Bvh::new(&scene.tris);
    let studio = Studio { scene, bvh: &bvh, sky, ground, exposure: 1.0 };
    let px = studio.shoot_clean(cam, size.0, size.1, samples);
    // under another name first: a picture that is there is a whole one
    let half = out.with_extension("part.png");
    image::save_buffer(&half, &develop(&px), size.0 as u32, size.1 as u32, image::ColorType::Rgb8)?;
    std::fs::rename(half, out)?;
    eprintln!("{} {:.1?}", out.display(), clock.elapsed());
    Ok(())
}

pub fn size(a: &Args) -> Result<(usize, usize), Box<dyn Error>> {
    let (w, h) = a.text("--size").unwrap_or("1280x720").split_once('x').ok_or("--size wants WIDTHxHEIGHT")?;
    Ok((w.parse()?, h.parse()?))
}

/// `--car NAME`; the first of them when nothing is said.
pub fn car(a: &Args) -> Result<kit::Car, Box<dyn Error>> {
    let want = a.text("--car").unwrap_or(CARS[0].name);
    let all = || CARS.iter().copied().chain(CYCLES.iter().map(|c| c.car));
    all().find(|c| c.name == want).ok_or_else(|| format!("no car {want}; there are {}", all().map(|c| c.name).collect::<Vec<_>>().join(", ")).into())
}

/// A road and a wall just ahead of the car.
pub fn stage(items: &[foreplay_crumple::rig::Item]) -> Vec<Wall> {
    let at = |f: fn(Vec3) -> f32| items.iter().flat_map(|p| &p.mesh.points).map(move |p| f(*p));
    let (front, low) = (at(|p| p.z).fold(f32::MIN, f32::max), at(|p| p.y).fold(f32::MAX, f32::min));
    let still = |at: Vec3, normal: Vec3, friction: f32| Wall { at, normal, half: None, velocity: Vec3::ZERO, mass: f32::INFINITY, friction };
    vec![still(Vec3::Y * (low - 0.001), Vec3::Y, 0.7), still(Vec3::Z * (front + 0.02), Vec3::NEG_Z, 0.4)]
}
