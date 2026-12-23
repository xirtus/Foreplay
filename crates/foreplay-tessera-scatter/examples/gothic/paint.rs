// SPDX-License-Identifier: MPL-2.0
//! Paintings for the vaults: every web gets one that was composed for its own outline. The high
//! vaults shine; those of the aisles, tribunes and chapels are lighter, on bare plaster.

use bevy_math::Vec2;
use foreplay_polyamour::building_model::BuildingModel;
use foreplay_polyamour::gothic::{RIB_TINT, WEB_TINT};
use foreplay_polyamour::gothic_landmarks::{CathedralSpec, high_vaults};
use matsynth::ceiling::{Ground, compose};
use matsynth::mural::{Page, Style, Web, grow};

use crate::render::Pages;

/// Metres to the texel on the high vaults, and on the lower ones, which are nearer to the eye.
const STEP: [f32; 2] = [0.010, 0.006];
/// Bays of one shape take turns with this many sets of paintings.
const SETS: usize = 2;
/// Added to the tint of the ribs and bosses of the lower vaults.
const LOW: f32 = 2.0;

/// What is painted on a vault.
#[derive(Clone, Copy)]
pub enum Art {
    /// Scrolls or stars.
    Mural(Style),
    /// Angels making music, in woven frames.
    Angels(Ground),
}

/// Linear to sRGB, 8 bits.
fn byte(c: f32) -> u8 {
    (matsynth::material::to_srgb(c) * 255.0 + 0.5) as u8
}

/// Halves a layer until one side is 1. Colours are averaged as light, the gold in alpha as it is.
pub fn halvings(size: [u32; 2], full: Vec<u8>) -> Vec<Vec<u8>> {
    let lin: Vec<f32> = (0..256).map(|i| matsynth::material::from_srgb(i as f32 / 255.0)).collect();
    let mut out = vec![full];
    let mut level = 0;
    while (size[0] >> level).max(size[1] >> level) > 1 {
        let [w, h] = size.map(|n| (n >> level).max(1) as usize);
        let [a, b] = size.map(|n| (n >> (level + 1)).max(1) as usize);
        let up = &out[level];
        let mut next = vec![0u8; a * b * 4];
        for (n, o) in next.chunks_exact_mut(4).enumerate() {
            let (x, y) = (n % a * 2, n / a * 2);
            let four = [(x, y), ((x + 1).min(w - 1), y), (x, (y + 1).min(h - 1)), ((x + 1).min(w - 1), (y + 1).min(h - 1))].map(|(x, y)| (y * w + x) * 4);
            for k in 0..3 {
                o[k] = byte(four.iter().map(|i| lin[up[i + k] as usize]).sum::<f32>() * 0.25);
            }
            o[3] = (four.iter().map(|i| u32::from(up[i + 3])).sum::<u32>() / 4) as u8;
        }
        out.push(next);
        level += 1;
    }
    out
}

/// The panel that a painting is made for: `edge` runs anticlockwise from the springing, in metres.
struct Plan {
    low: bool,
    web: usize,
    set: usize,
    edge: Vec<Vec2>,
}

impl Plan {
    fn same(&self, o: &Plan) -> bool {
        (self.low, self.web, self.set, self.edge.len()) == (o.low, o.web, o.set, o.edge.len()) && self.edge.iter().zip(&o.edge).all(|(p, q)| p.distance(*q) < 0.01)
    }
}

/// The outline of a web, read off the `uv` of its courses, which lie level and run the whole width.
fn outline(m: &BuildingModel, courses: &[usize]) -> Vec<Vec2> {
    let mut rows: Vec<Vec2> = Vec::new();
    for i in courses {
        let uv = || m.shapes[m.pieces[*i].shape as usize].lods[0].mesh.vertices.iter().map(|v| Vec2::from(v.uv));
        let (low, top) = uv().fold((f32::MAX, f32::MIN), |b, p| (b.0.min(p.y), b.1.max(p.y)));
        let wide = |y: f32| uv().filter(|p| (p.y - y).abs() < 0.02).fold(0.0, |x: f32, p| x.max(p.x));
        rows.extend([low, top].map(|y| Vec2::new(wide(y), y)));
    }
    rows.sort_by(|a, b| a.y.total_cmp(&b.y));
    // two courses meet in a joint: one point is enough
    rows.dedup_by(|b, a| b.y - a.y < 0.04 && { a.x = a.x.max(b.x); true });
    let top = rows.last().map_or(0.0, |p| p.y);
    rows.extend([Vec2::new(0.0, top), Vec2::ZERO]);
    rows
}

/// Paints the vaults: tells their pieces which layer they show, and gives the layers. With them
/// comes the constants of the shader. Where a style is `None` the stone stays bare.
pub fn paint(m: &mut BuildingModel, spec: &CathedralSpec, high: Option<Art>, low: Option<Art>) -> (Pages, String) {
    let foot = high_vaults(spec).iter().flat_map(|v| &v.supports).map(|p| p.y).fold(f64::MAX, f64::min) - 0.5;
    let mut plans: Vec<Plan> = Vec::new();
    let mut seen = [0usize; 2];
    // the pieces come vault by vault, and a boss closes each vault
    let mut vault: Vec<usize> = Vec::new();
    for n in 0..m.pieces.len() {
        let p = &m.pieces[n];
        if p.tint < RIB_TINT {
            continue;
        }
        vault.push(n);
        if p.tint != RIB_TINT + 1.0 {
            continue;
        }
        let is_low = vault.iter().any(|i| f64::from(m.pieces[*i].m[1][3]) < foot);
        let bare = if is_low { low } else { high }.is_none();
        let kind = usize::from(is_low);
        let set = seen[kind] % SETS;
        seen[kind] += 1;
        let web = |i: &usize| (m.pieces[*i].tint >= WEB_TINT).then(|| (m.pieces[*i].tint - WEB_TINT) as usize);
        let webs = vault.iter().filter_map(web).max().map_or(0, |k| k + 1);
        let of: Vec<Vec<usize>> = (0..webs).map(|k| vault.iter().filter(|i| web(i) == Some(k)).copied().collect()).collect();
        for i in &vault {
            m.pieces[*i].tint = if bare { 0.0 } else { m.pieces[*i].tint + LOW * kind as f32 };
        }
        vault.clear();
        for (k, courses) in of.iter().enumerate().filter(|(_, c)| !bare && !c.is_empty()) {
            let plan = Plan { low: is_low, web: k, set, edge: outline(m, courses) };
            let layer = plans.iter().position(|p| p.same(&plan)).unwrap_or_else(|| {
                plans.push(plan);
                plans.len() - 1
            });
            for i in courses {
                m.pieces[*i].tint = WEB_TINT + layer as f32;
            }
        }
    }
    let make = |(n, p): (usize, &Plan)| {
        let Some(art) = (if p.low { low } else { high }) else { unreachable!("bare vaults have no plan") };
        let boss = p.edge[p.edge.len() - 3];
        // the panels round one boss belong together
        let web = Web { edge: p.edge.iter().map(|p| p.to_array()).collect(), root: [p.edge[0].x * 0.5, 0.0], heart: boss.to_array(), seed: n as u32 + 1, note: p.set as u32 };
        let step = STEP[usize::from(p.low)];
        match art {
            Art::Mural(style) => grow(&web, style).paint(step),
            Art::Angels(ground) => compose(&web, ground).paint(step),
        }
    };
    let pages: Vec<Page> = std::thread::scope(|s| {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let (plans, make) = (&plans, &make);
        let hands: Vec<_> = (0..cores).map(|c| s.spawn(move || plans.iter().enumerate().skip(c).step_by(cores).map(|p| (p.0, make(p))).collect::<Vec<_>>())).collect();
        let mut all: Vec<(usize, Page)> = hands.into_iter().flat_map(|h| h.join().expect("a painter fell off the scaffold")).collect();
        all.sort_by_key(|p| p.0);
        all.into_iter().map(|p| p.1).collect()
    });
    let size = [0, 1].map(|k| (pages.iter().map(|p| p.size[k]).max().unwrap_or(1) as u32).div_ceil(4) * 4);
    let layers = pages.iter().map(|p| {
        // plaster where a course reaches past the painting
        let mut full = [byte(0.42), byte(0.36), byte(0.27), 0].repeat((size[0] * size[1]) as usize);
        for (n, d) in p.dots.iter().enumerate().filter(|(_, d)| d.cover > 0.0) {
            let i = ((n / p.size[0]) * size[0] as usize + n % p.size[0]) * 4;
            full[i..i + 4].copy_from_slice(&[byte(d.albedo[0]), byte(d.albedo[1]), byte(d.albedo[2]), (d.metal * 255.0) as u8]);
        }
        halvings(size, full)
    }).collect::<Vec<_>>();
    println!("{} high vaults and {} lower ones, {} paintings of {}x{} texels", seen[0], seen[1], layers.len(), size[0], size[1]);
    // one bit for each layer: does it hang on a lower vault?
    let mut bits = [0u32; 8];
    for (n, _) in plans.iter().enumerate().filter(|(_, p)| p.low) {
        bits[n / 32] |= 1 << (n % 32);
    }
    let bits = bits.map(|b| format!("{b}u")).join(", ");
    let known = format!("const PAGE_TEXELS = vec2f({}.0, {}.0);\nconst PAGE_STEP = vec2f({:?}, {:?});\nconst LOW_PAGES = array<u32, 8>({bits});", size[0], size[1], STEP[0], STEP[1]);
    (Pages { size, endless: false, layers }, known)
}
