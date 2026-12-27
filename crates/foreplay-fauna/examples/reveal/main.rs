//! Fauna, layer by layer: a film of animals whose coat, skin, muscles, organs
//! and bones are taken away one after the other, while they live.
//!
//! `reveal OUT VIEW WIDTH RAYS HEIGHT`. It borrows the scenes of `carcass` and the
//! path tracer of `portrait`, which here can take a slice out of any layer.

#![allow(dead_code)]

#[path = "../portrait/beast.rs"]
mod beast;
#[path = "../carcass/bugs.rs"]
mod bugs;
mod ape;
#[path = "../portrait/eye.rs"]
mod eye;
#[path = "../portrait/floor.rs"]
mod floor;
/// Where a flamingo's picture was measured: all that its inside needs of it.
mod flamingo {
    pub fn at(_: f32, _: f32) -> bevy_math::Vec3 {
        unreachable!("no flamingo is drawn here")
    }
}
#[path = "../portrait/flamingo_inside.rs"]
mod flamingo_inside;
mod hummingbird {
    pub use foreplay_fauna::hummingbird::*;
}
#[path = "../portrait/hummingbird_inside.rs"]
mod hummingbird_inside;
mod face;
mod chase;
#[path = "../carcass/bite.rs"]
mod bite;
#[path = "../carcass/haunch.rs"]
mod haunch;
#[path = "../carcass/hunt.rs"]
mod hunt;
mod layers;
#[path = "../carcass/macaw.rs"]
mod macaw;
#[path = "../carcass/moving.rs"]
mod moving;
#[path = "../portrait/ostrich.rs"]
mod ostrich;
#[path = "../portrait/ostrich_inside.rs"]
mod ostrich_inside;
mod otter;
#[path = "../portrait/primate.rs"]
mod primate;
#[path = "../carcass/scene.rs"]
mod scene;
mod pair;
mod parade;
mod slide;
mod stride;
mod title;
mod trace;
#[path = "../carcass/first.rs"]
mod first;
#[path = "../carcass/trench.rs"]
mod trench;

use bevy_math::{Vec2, Vec3};
use trace::{Corner, Tri, develop};

fn corner(p: Vec3, n: Vec3, colour: Vec3) -> Corner {
    Corner { p, n, colour, uv: Vec2::ZERO }
}

/// A sheet that was made: its first face, and how many go around and along.
#[derive(Clone, Copy)]
pub struct Grid {
    pub first: usize,
    pub nu: usize,
    pub nv: usize,
}

thread_local! {
    /// Every sheet made on this thread, for those who want to bend them by their rings.
    pub static GRIDS: std::cell::RefCell<Vec<Grid>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A sheet of `nu` by `nv` faces.
fn sheet(tris: &mut Vec<Tri>, kind: u16, nu: usize, nv: usize, at: impl Fn(f32, f32) -> Corner) {
    GRIDS.with_borrow_mut(|g| g.push(Grid { first: tris.len(), nu, nv }));
    let grid: Vec<Corner> = (0..=nv).flat_map(|j| (0..=nu).map(move |i| (i, j))).map(|(i, j)| at(i as f32 / nu as f32, j as f32 / nv as f32)).collect();
    for j in 0..nv {
        for i in 0..nu {
            let a = j * (nu + 1) + i;
            let (b, c, d) = (a + 1, a + nu + 1, a + nu + 2);
            for t in [[a, b, c], [b, d, c]] {
                tris.push(Tri { c: t.map(|k| grid[k]), kind });
            }
        }
    }
}

/// Where a surface leans, from its own shape.
fn bent(at: impl Fn(f32, f32) -> Vec3, u: f32, v: f32) -> Vec3 {
    let e = 0.004;
    (at(u + e, v) - at(u - e, v)).cross(at(u, v + e) - at(u, v - e)).normalize_or(Vec3::Y)
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn save(out: &str, pic: &[Vec3], w: usize, light: f32) {
    let mut img = image::RgbImage::new(w as u32, (pic.len() / w) as u32);
    for (i, c) in pic.iter().enumerate() {
        img.put_pixel((i % w) as u32, (i / w) as u32, image::Rgb(develop(*c, light)));
    }
    img.save(out).expect("the picture");
}

fn main() {
    let all: Vec<String> = std::env::args().collect();
    let word = |i: usize, or: &str| all.get(i).map_or(or.to_owned(), Clone::clone);
    let (out, what) = (word(1, "reveal"), word(2, "slide"));
    let w: usize = word(3, "960").parse().expect("a width");
    let rays: usize = word(4, "8").parse().expect("rays");
    let h: usize = word(5, &(w * 9 / 16).to_string()).parse().expect("a height");
    match what.as_str() {
        name if name.ends_with("-going") => slide::go(name.trim_end_matches("-going"), (w, h), rays),
        name if name.starts_with("trench") => scene::draw(&out, name, (w, h), rays),
        name if name.starts_with("carcass-") => {
            trace::ANEW.store(true, std::sync::atomic::Ordering::Relaxed);
            scene::draw(&out, name.trim_start_matches("carcass-"), (w, h), rays);
        }
        "pair" => pair::draw((w, h), rays),
        "parade" => parade::draw((w, h), rays),
        "title" => title::draw((w, h), rays),
        "hunt" => chase::draw((w, h), rays),
        "ostrich" => stride::draw((w, h), rays),
        name if name.ends_with("-face") => face::draw(name, (w, h), rays),
        name if primate::called(name) => ape::draw(name, (w, h), rays),
        _ => slide::draw(&out, &what, (w, h), rays),
    }
}
