//! Pictures of animals opened up, eaten and rotten: `carcass OUT.png VIEW WIDTH RAYS`.
//! It borrows the path tracer, the fur and the ground of `portrait`.

#![allow(dead_code)] // What it borrows can do more than it asks for.

#[path = "../portrait/beast.rs"]
mod beast;
#[path = "../portrait/eye.rs"]
mod eye;
#[path = "../portrait/floor.rs"]
mod floor;
/// The little that fur and floor need of the bird's file.
mod bite;
mod bugs;
mod first;
mod haunch;
mod hunt;
mod macaw;
mod moving;
mod scene;
#[path = "../portrait/trace.rs"]
mod trace;

mod trench;

use bevy_math::{Vec2, Vec3};
use trace::{Corner, Tri, develop};

fn corner(p: Vec3, n: Vec3, colour: Vec3) -> Corner {
    Corner {
        p,
        n,
        colour,
        uv: Vec2::ZERO,
    }
}

/// A sheet of `nu` by `nv` faces.
fn sheet(tris: &mut Vec<Tri>, kind: u16, nu: usize, nv: usize, at: impl Fn(f32, f32) -> Corner) {
    let grid: Vec<Corner> = (0..=nv)
        .flat_map(|j| (0..=nu).map(move |i| (i, j)))
        .map(|(i, j)| at(i as f32 / nu as f32, j as f32 / nv as f32))
        .collect();
    for j in 0..nv {
        for i in 0..nu {
            let a = j * (nu + 1) + i;
            let (b, c, d) = (a + 1, a + nu + 1, a + nu + 2);
            for t in [[a, b, c], [b, d, c]] {
                tris.push(Tri {
                    c: t.map(|k| grid[k]),
                    kind,
                });
            }
        }
    }
}

/// Where a surface leans, from its own shape.
fn bent(at: impl Fn(f32, f32) -> Vec3, u: f32, v: f32) -> Vec3 {
    let e = 0.004;
    (at(u + e, v) - at(u - e, v))
        .cross(at(u, v + e) - at(u, v - e))
        .normalize_or(Vec3::Y)
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn save(out: &str, pic: &[Vec3], w: usize, light: f32) {
    let mut img = image::RgbImage::new(w as u32, (pic.len() / w) as u32);
    for (i, c) in pic.iter().enumerate() {
        img.put_pixel(
            (i % w) as u32,
            (i / w) as u32,
            image::Rgb(develop(*c, light)),
        );
    }
    img.save(out).expect("the picture");
}

fn main() {
    let all: Vec<String> = std::env::args().collect();
    let word = |i: usize, or: &str| all.get(i).map_or(or.to_owned(), Clone::clone);
    let (out, what) = (word(1, "carcass.png"), word(2, "bones"));
    let w: usize = word(3, "900").parse().expect("a width");
    let rays: usize = word(4, "8").parse().expect("rays");
    let h: usize = word(5, &(w * 3 / 4).to_string()).parse().expect("a height");
    scene::draw(&out, &what, (w, h), rays);
}
