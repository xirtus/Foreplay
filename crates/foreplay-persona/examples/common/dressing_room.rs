// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clothes for the photo studio of `living_studio.rs`: threads, stitches,
//! prints, trims and shoes up close, on whoever wears them. For every tool
//! that draws dressed people; it wants that file beside it as `mod studio`.

use bevy_math::{Vec2, Vec3};
use foreplay_anatomy::pose::PoseSpec;
use foreplay_drape::shoe::{Panel, Shod, Sole};
use foreplay_drape::trim::{Piece, Stuff};
use foreplay_people::closet::{Close, Footwear, Garment, Matter, Print, Row, Trim, under_hems};
use foreplay_people::fitted::{Fit, Fitted};
use foreplay_people::ready::Rider;
use foreplay_people::{Dressed, Person, PersonError};
use matsynth::cloth::{Cloth, Spot, cloth, look};
use matsynth::hide::{Hide, hide};
use matsynth::pile::{Pile, pile};

use super::studio::{Garb, Set, Shot, Subject, Woven, shoot_dressed, shoot_set};

/// Threads of a garment and all that goes with them.
pub struct Bolt {
    cloth: Cloth,
    /// The same yarn as rib, for cuffs, hems and collars of knitwear.
    rib: Option<Cloth>,
    print: Print,
    pile: Option<Pile>,
    hide: Option<Hide>,
    /// Gold thread on denim; otherwise the colour of the cloth.
    thread: Option<Vec3>,
    seed: u32,
}

/// Cloths Matsynth has no name for, made from ones it has.
fn weave(name: &str) -> Cloth {
    match name {
        "hide" => cloth("canvas"),
        // fine shirting: combed yarn, forty to the centimetre
        "poplin" => cloth("canvas").map(|c| Cloth { pitch: [0.00024, 0.00034], yarn: [0.00025, 0.00026], plies: 1.0, twist: 900.0, hand: 0.10, fibre: 0.000014, nap: 0.03, odd: 0.0, sheen: 0.05, through: 0.20, ..c }),
        // the yarns of a washed twill differ less from one to the next than those of raw cloth
        "denim" => cloth("denim").map(|c| Cloth { odd: c.odd * 0.3, ..c }),
        // swimwear: bright nylon knitted very fine, over elastane
        "lycra" => cloth("jersey").map(|c| Cloth { pitch: [0.00030, 0.00024], yarn: [0.00017, 0.00017], plies: 1.0, twist: 60.0, hand: 0.03, fibre: 0.000012, nap: 0.0, odd: 0.0, sheen: 0.03, gloss: 0.42, through: 0.03, ..c }),
        n => cloth(n),
    }
    .expect("cloth")
}

fn nap(cloth: &str) -> Option<Pile> {
    match cloth {
        "velvet" => pile("silk velvet"),
        "velour" => pile("velour"),
        _ => None,
    }
}

impl Bolt {
    fn close(g: &Close, seed: u32) -> Self {
        let skin = (g.cloth == "hide").then(|| hide("smooth calf").expect("hide"));
        Self { cloth: Cloth { dye: [g.dye; 3], ..weave(g.cloth) }, rib: None, print: g.print, pile: nap(g.cloth), hide: skin, thread: None, seed }
    }

    fn new(g: &Garment, seed: u32) -> Self {
        let hide = (g.cloth == "hide").then(|| hide("smooth calf").expect("hide"));
        let c = weave(g.cloth);
        let dyed = |c: Cloth| Cloth { dye: [g.dye[0], g.dye[1], if g.cloth == "fair isle" { c.dye[2] } else { (Vec3::from(g.dye[0]) * 1.5 + 0.02).to_array() }], ..c };
        let knit = matches!(g.cloth, "jersey" | "wool knit" | "cable knit" | "fair isle" | "rib knit" | "loose knit");
        let rib = cloth("rib knit").expect("rib");
        // sweatshirts have finer ribs than sweaters
        let rib = if g.cloth == "jersey" { Cloth { pitch: [0.00072, 0.00060], yarn: [0.00036, 0.00036], fibre: 0.000016, nap: 0.12, ..rib } } else { rib };
        Self {
            cloth: dyed(c),
            rib: knit.then(|| dyed(rib)),
            print: g.print,
            pile: nap(g.cloth),
            hide,
            thread: g.cloth.contains("denim").then_some(Vec3::new(0.52, 0.235, 0.045)),
            seed,
        }
    }

    /// Bare cloth at `uv`, metres on the bolt.
    fn plain(&self, uv: Vec2, px: f32, rib: bool) -> Woven {
        if let Some(h) = &self.hide {
            let at = |d: Vec2| matsynth::hide::skin(h, [uv.x + d.x, uv.y + d.y, 0.0], self.seed, px, 0.3);
            let e = (0.5 * px).max(0.00012);
            let slope = Vec2::new(at(Vec2::X * e).height - at(-Vec2::X * e).height, at(Vec2::Y * e).height - at(-Vec2::Y * e).height) / (2.0 * e);
            let s = at(Vec2::ZERO);
            return Woven { albedo: Vec3::from(self.cloth.dye[0]) * s.tone, slope, rough: s.rough, open: 1.0, ..Woven::default() };
        }
        let c = if rib { self.rib.as_ref().unwrap_or(&self.cloth) } else { &self.cloth };
        let at = |d: Vec2| look(c, &Spot { uv: (uv + d).to_array(), px, seed: self.seed, ..Spot::default() });
        let here = at(Vec2::ZERO);
        let e = (0.5 * px).max(0.25 * c.fibre);
        let slope = |d: Vec2| (at(d * e).height - at(-d * e).height) / (2.0 * e);
        let mut albedo = Vec3::from(here.albedo);
        if matches!(c.knit, matsynth::cloth::Knit::Isle) && px > 0.0012 {
            // a knitted picture is far bigger than a stitch, and is still seen where stitches are not
            let k = px / 4.0;
            albedo = (0..16).map(|i| {
                let d = Vec2::new((i % 4) as f32 - 1.5, (i / 4) as f32 - 1.5) * k;
                Vec3::from(look(c, &Spot { uv: (uv + d).to_array(), px: k.min(0.0006), seed: self.seed, ..Spot::default() }).albedo)
            }).sum::<Vec3>() / 16.0;
        }
        if self.print != Print::Plain {
            let ground = Vec3::from(c.dye[0]);
            albedo *= self.print.dye(uv, ground, px) / ground.max(Vec3::splat(1e-3));
        }
        let mut tilt = Vec2::ZERO;
        let mut rough = here.rough.clamp(0.22, 1.0);
        if here.metal > 0.0 {
            // every knot was hammered flat by hand, each a little its own way
            for (size, much) in [(0.0036, 0.36), (0.013, 0.22), (0.041, 0.12)] {
                let k = (1.0 - px / (size * 1.6)).clamp(0.0, 1.0);
                let q = uv / size;
                let n = |o: Vec2| {
                    let c = q.floor() + o;
                    let r = |a: f32, b: f32| ((c.x * a + c.y * b).sin() * 43758.547).rem_euclid(1.0) - 0.5;
                    Vec2::new(r(12.9898, 78.233), r(39.346, 11.135))
                };
                // a knot is one flat, a dent goes over into the next
                let t = if size < 0.005 { Vec2::ZERO } else { let f = q - q.floor(); f * f * (Vec2::splat(3.0) - 2.0 * f) };
                let low = n(Vec2::ZERO).lerp(n(Vec2::X), t.x);
                tilt += low.lerp(n(Vec2::Y).lerp(n(Vec2::ONE), t.x), t.y) * (2.0 * much * k);
                rough = rough.max(0.50 * (1.0 - k) + 0.24 * k);
            }
        }
        // a dress of silver net is sewn over a black slip
        let lined = c.silver > 0.0;
        if lined {
            albedo = albedo.lerp(Vec3::splat(0.010), 1.0 - here.cover);
        }
        Woven {
            albedo,
            slope: Vec2::new(slope(Vec2::X), slope(Vec2::Y)) + tilt * here.metal,
            rough,
            sheen: c.sheen,
            through: c.through,
            open: here.open,
            shine: c.gloss * (1.0 - here.metal),
            air: if lined { 0.0 } else { 1.0 - here.cover },
            metal: here.metal,
            pile: self.pile.map(|p| (p, self.seed)),
        }
    }
}

/// A square of a garment's cloth `wide` metres across, lying flat in the light, `n` pixels a side.
pub fn swatch(g: &Garment, wide: f32, n: usize) -> Vec<u8> {
    let bolt = Bolt::new(g, 5);
    let px = wide / n as f32;
    let light = Vec3::new(-0.45, 0.55, 0.70).normalize();
    (0..n * n).flat_map(|i| {
        let uv = Vec2::new((i % n) as f32, (n - i / n) as f32) * px + Vec2::new(0.31, 1.13);
        let w = bolt.plain(uv, px, false);
        let nrm = Vec3::new(-w.slope.x, -w.slope.y, 1.0).normalize();
        let half = (light + Vec3::Z).normalize();
        let shine = nrm.dot(half).max(0.0).powf(2.0 / w.rough.max(0.2).powi(4)) * (0.04 + w.shine * 0.5 + 0.5 * w.metal);
        let c = w.albedo * (0.30 + 0.95 * nrm.dot(light).max(0.0)) * (0.35 + 0.65 * w.open) * (1.0 - 0.6 * w.air) + shine;
        c.to_array().map(foreplay_persona::skin_shading::encode_srgb)
    }).collect()
}

/// Threads, doubled and stitched hems, and seams sewn flat. `edge` as in
/// `Sewn::edge`, `rise` how the ways to the hem and to the seam grow over the
/// flat cloth. `plain` seams are closed on the inside: a groove, and no stitches beside it.
fn threads(b: &Bolt, uv: Vec2, edge: [f32; 4], rise: [Vec2; 2], px: f32, rib: bool, plain: bool) -> Woven {
    let mut w = b.plain(uv, px, rib);
    let mut g = w.slope;
    let clear = (1.0 - px / 0.0012).clamp(0.0, 1.0);
    // A bump `high` and `wide`, `x` from its middle: how steep it is there.
    let bump = |x: f32, high: f32, wide: f32| -2.0 * high * x / (wide * wide) * (-(x / wide).powi(2)).exp();
    // Doubled cloth ends in a step; the row of stitches pulls a furrow, and
    // between one stitch and the next the cloth rises a little.
    // Ribs are knitted on and have no hem.
    let rows = [(if rib { 1.0 } else { edge[0] }, edge[1], rise[0], 0.018, 0.0007), (if plain { 1.0 } else { edge[2] }, edge[3], rise[1], 0.008, 0.0005)];
    for (far, along, up, wide, thick) in rows {
        let soft = 0.0009_f32.max(px);
        g += up * bump(far - wide - 0.0025, thick * 0.6, soft * 1.6);
        g += up * bump(far - wide, -0.00035, soft);
        let pucker = (along / 0.0165 + (along / 0.047).sin()).sin() * (-((far - wide) / 0.007).powi(2)).exp();
        g += up.perp() * (0.085 * pucker) + up * (0.05 * pucker);
        let off = (far - wide).abs();
        if off < 0.0011 {
            w.open *= 1.0 - 0.45 * (1.0 - off / 0.0011) * clear;
            if off < 0.00028 && (along / 0.0028).fract() < 0.78 {
                w.albedo = w.albedo.lerp(b.thread.unwrap_or(w.albedo * 1.25 + 0.02), clear);
                w.open = 1.0;
            }
        }
        // From further away the stitches run together into a fine shadow, which is still seen.
        let line = (off / 0.0011_f32.max(px * 0.55)).powi(2);
        w.albedo *= 1.0 - 0.42 * (0.0030 / px.max(0.0030)) * (1.0 - clear) * (-line).exp();
        if far < wide {
            w.through *= 0.35;
            w.air *= 0.2;
        }
    }
    // The seam itself: two folds that meet in a groove.
    let deep = 0.0008_f32.max(px * 0.7);
    g += rise[1] * bump(edge[2], -0.0009, deep * 1.5);
    w.open *= 1.0 - 0.6 * (-(edge[2] / deep).powi(2)).exp();
    w.slope = g / (1.0 + (g.length() / 1.2).powi(2)).sqrt();
    w
}

/// Topstitching and the seam beside it, over what is there.
fn sewn_rows(b: &Bolt, w: &mut Woven, rows: &[Row], back: bool, uv: Vec2, px: f32) {
    let clear = (1.0 - px / 0.0014).clamp(0.0, 1.0);
    for r in rows.iter().filter(|r| r.back == back) {
        let (far, along) = r.far(uv);
        if far > 0.02 {
            continue;
        }
        let e = 0.0004;
        let out = Vec2::new(r.far(uv + Vec2::X * e).0 - far, r.far(uv + Vec2::Y * e).0 - far) / e;
        if r.seam {
            let deep = 0.0008_f32.max(px * 0.7);
            w.open *= 1.0 - 0.65 * (-(far / deep).powi(2)).exp();
            let soft = deep * 1.8;
            w.slope += out * (0.9 * (far / soft) * (-(far / soft).powi(2)).exp());
        }
        let first = if r.seam { 0.0024 } else { 0.0 };
        for line in [first, first + r.twin] {
            let off = (far - line).abs();
            let pucker = (along / 0.0021).sin() * (-(off / 0.0016).powi(2)).exp();
            w.slope += out.perp() * (0.10 * pucker * clear);
            if off < 0.0004 && (along / 0.0032).rem_euclid(1.0) < 0.80 {
                w.albedo = w.albedo.lerp(b.thread.unwrap_or(w.albedo * 1.15), 0.4 + 0.6 * clear);
                w.open = w.open.max(0.9);
            } else if off < 0.0009 {
                w.open *= 1.0 - 0.35 * clear;
            }
        }
    }
}

/// What a sewn-on piece is like at `uv`, `edge` metres from its border.
fn trimmed(b: &Bolt, p: &Piece, uv: Vec2, edge: f32, px: f32, worn: f32) -> Woven {
    let silver = Woven { albedo: Vec3::new(0.62, 0.55, 0.43), rough: 0.28, open: 1.0, metal: 1.0, ..Woven::default() };
    match p.stuff {
        Stuff::Reverse => {
            // the pale side of the twill
            let mut w = b.plain(uv, px, false);
            w.albedo = w.albedo.lerp(Vec3::from(b.cloth.dye[1]), 0.62) * (1.0 + 0.12 * cloud(Vec2::new(uv.x / 0.0014, uv.y / 0.02)));
            w.air = 0.0;
            w.open *= 1.0 - 0.5 * (-(edge / 0.0012_f32.max(px * 0.6)).powi(2)).exp();
            w
        }
        Stuff::Cloth => {
            let mut w = b.plain(uv, px, false);
            w.air = 0.0;
            // workwear has two rows of coloured thread, and a dark fold at the border
            let rows: &[f32] = if b.thread.is_some() { &[0.0030, 0.0092] } else { &[0.0035] };
            let off = rows.iter().map(|r| (edge - r).abs()).fold(f32::MAX, f32::min);
            let clear = (1.0 - px / 0.0014).clamp(0.0, 1.0);
            if b.thread.is_some() {
                let rub = (-(edge / 0.007).powi(2)).exp() * (0.45 + 0.6 * cloud(uv / 0.0055));
                w.albedo = washed(w.albedo, rub + warp(uv, px) + worn);
                w.open *= 1.0 - 0.55 * (-(edge / 0.0010_f32.max(px * 0.6)).powi(2)).exp();
            }
            if off < 0.0004 && ((uv.x + uv.y) / 0.0031).rem_euclid(1.0) < 0.78 {
                w.albedo = w.albedo.lerp(b.thread.unwrap_or(w.albedo * 1.15), 0.4 + 0.6 * clear);
            } else if off < 0.0009 {
                w.open *= 1.0 - 0.30 * clear;
            }
            w
        }
        Stuff::Rib => Woven { air: 0.0, ..b.plain(uv, px, true) },
        Stuff::Button => {
            // four holes and the thread across them
            let hole = [Vec2::new(1.0, 1.0), Vec2::new(-1.0, 1.0), Vec2::new(1.0, -1.0), Vec2::new(-1.0, -1.0)].iter().any(|h| uv.distance(*h * 0.0011) < 0.0006);
            let pale = Vec3::from(b.cloth.dye[0]).element_sum() / 3.0;
            let shell = if pale > 0.25 { Vec3::new(0.66, 0.62, 0.56) } else { Vec3::new(0.055, 0.035, 0.022) };
            let vein = 1.0 + 0.25 * (uv.x * 900.0 + (uv.y * 700.0).sin() * 2.0).sin();
            Woven { albedo: if hole { shell * 0.12 } else { shell * vein }, rough: 0.22, open: if hole { 0.5 } else { 1.0 }, ..Woven::default() }
        }
        Stuff::Zip => {
            if uv.x.abs() > 0.0036 {
                return Woven { albedo: Vec3::splat(0.018), ..b.plain(uv, px, false) };
            }
            // teeth from both sides, in turn
            let k = (uv.y / 0.0024).rem_euclid(1.0);
            let left = k < 0.5;
            let on = ((k * 2.0).fract() - 0.5).abs() < 0.38 && if left { uv.x < 0.0014 } else { uv.x > -0.0014 };
            if on { Woven { slope: Vec2::new(0.0, ((k * 2.0).fract() - 0.5) * 1.6), albedo: Vec3::splat(0.60), ..silver } } else { Woven { albedo: Vec3::splat(0.01), rough: 0.6, open: 0.3, ..Woven::default() } }
        }
        Stuff::Webbing => {
            let mut w = b.plain(uv, px, false);
            // tape 25 mm wide every 38 mm, tacked down every 38 mm
            let y = (uv.y / 0.038).rem_euclid(1.0) * 0.038 - 0.019;
            let clear = (1.0 - px / 0.003).clamp(0.0, 1.0);
            let rim = 0.0125 - y.abs();
            if rim > 0.0 {
                w.albedo *= 0.82 + 0.18 * ((uv.x * 4200.0).sin() * clear);
                let tack = ((uv.x / 0.038).rem_euclid(1.0) - 0.5).abs() * 0.038;
                if tack < 0.0012 {
                    w.open *= 0.55;
                }
            }
            w.open *= 1.0 - 0.6 * (-(rim / 0.0011_f32.max(px)).powi(2)).exp();
            w.slope.y += 0.9 * y.signum() * (-(rim / 0.0014).powi(2)).exp() * clear;
            w
        }
        Stuff::Numeral => Woven { albedo: Vec3::splat(0.6), air: 0.0, ..b.plain(uv, px, false) },
        Stuff::Leather | Stuff::Silk | Stuff::Strap => Woven { air: 0.0, ..b.plain(uv, px, false) },
        Stuff::Metal => Woven { slope: uv * 40.0 * (uv.length() * 900.0).sin(), ..silver },
    }
}

fn matter(m: Matter, dye: Vec3, uv: Vec2, px: f32, seed: u32) -> Woven {
    let plain = |name: &str| Bolt { cloth: { let c = cloth(name).expect("cloth"); Cloth { dye: [dye.to_array(), (dye * 0.92).to_array(), (dye * 1.3 + 0.01).to_array()], ..c } }, rib: None, print: Print::Plain, pile: None, hide: None, thread: None, seed };
    match m {
        Matter::Calf | Matter::Grain | Matter::Patent => {
            let h = hide(if m == Matter::Grain { "seat leather" } else { "smooth calf" }).expect("hide");
            let mut w = Bolt { hide: Some(h), ..plain("canvas") }.plain(uv, px, false);
            if m == Matter::Patent {
                w.rough = 0.07;
                w.slope *= 0.1;
            }
            w
        }
        Matter::Suede => {
            let nap = Pile { high: 0.0006, pitch: 0.0005, lean: 0.35, crush: 0.55, stray: 0.75, thick: 5.0, gloss: 0.035 };
            Bolt { pile: Some(nap), ..plain("felt") }.plain(uv, px, false)
        }
        Matter::Canvas => plain("canvas").plain(uv, px, false),
        Matter::Mesh => {
            // two layers of knitted net: round holes in rows, dark behind
            let q = uv / 0.0026;
            let q = Vec2::new(q.x + 0.5 * (q.y.floor() as i32 & 1) as f32, q.y);
            let d = (q - q.floor() - 0.5) * Vec2::new(1.0, 0.8);
            let far = (1.0 - px / 0.0022).clamp(0.0, 1.0);
            let hole = ((0.27 - d.length()) * 12.0).clamp(0.0, 1.0);
            let w = plain("jersey").plain(uv, px, false);
            Woven { albedo: w.albedo * (1.0 - 0.55 * (hole * far + 0.2 * (1.0 - far))), open: 1.0 - 0.5 * hole * far, slope: w.slope * 0.5 - d * (2.2 * far * (-((d.length() - 0.30) / 0.10).powi(2)).exp()), ..w }
        }
    }
}

/// Heavy twill silk with small woven dots, cut on the bias.
fn tie(dye: Vec3, uv: Vec2, px: f32) -> Woven {
    let q = Vec2::from_angle(std::f32::consts::FRAC_PI_4).rotate(uv);
    let c = cloth("silk satin").map(|c| Cloth { dye: [dye.to_array(), (dye * 0.8).to_array(), dye.to_array()], ..c }).expect("cloth");
    let mut w = Bolt { cloth: c, rib: None, print: Print::Plain, pile: None, hide: None, thread: None, seed: 11 }.plain(q, px, false);
    let cell = q / 0.0125;
    let d = (cell - cell.floor() - 0.5).length() * 0.0125;
    let dot = ((0.0016 - d) / px.max(0.0003) + 0.5).clamp(0.0, 1.0);
    w.albedo = w.albedo.lerp(Vec3::new(0.62, 0.56, 0.44), dot);
    w.shine *= 0.6 - 0.3 * dot;
    w.air = 0.0;
    w
}

/// The upper of a shoe.
fn upper(f: &Footwear, s: &Shod, t: usize, b: Vec3, uv: Vec2, px: f32) -> Woven {
    let (panel, far, _) = s.panel(t, b);
    let over = !matches!(panel, Panel::Body | Panel::Inside | Panel::Collar);
    let dye = Vec3::from(match panel {
        Panel::Inside => f.lining,
        Panel::Flash => f.flash,
        Panel::Body | Panel::Collar => f.body,
        // a rubber cap goes with a rubber sole
        Panel::ToeCap if matches!(f.shoe.sole, Sole::Taped { .. }) && f.matter[1] == Matter::Canvas => f.sole,
        _ => f.overlay,
    });
    let rubber = panel == Panel::ToeCap && f.matter[1] == Matter::Canvas;
    let mut w = if rubber {
        Woven { albedo: dye, rough: 0.42, open: 1.0, ..Woven::default() }
    } else if panel == Panel::Inside {
        matter(if f.matter[0] == Matter::Calf { Matter::Calf } else { Matter::Canvas }, dye, uv, px, 5)
    } else {
        matter(f.matter[usize::from(over)], dye, uv, px, 3)
    };
    let clear = (1.0 - px / 0.0014).clamp(0.0, 1.0);
    if over && !rubber && panel != Panel::Gore {
        for line in [0.0022, 0.0046] {
            let off = (far - line).abs();
            if off < 0.00035 && (uv.x + uv.y).rem_euclid(0.0027) < 0.0020 {
                w.albedo = w.albedo.lerp(w.albedo * 1.5 + 0.015, 0.4 + 0.6 * clear);
            } else if off < 0.0008 {
                w.open *= 1.0 - 0.35 * clear;
            }
        }
    }
    if panel == Panel::Body && far < 0.0012 {
        w.open *= 0.55 + 0.45 * far / 0.0012;
    }
    if panel == Panel::Gore {
        w.slope.x += 0.7 * (uv.x * 3600.0).sin() * clear;
        w.open *= 0.75 + 0.25 * (uv.x * 3600.0).cos() * clear;
    }
    w
}

/// The sole of a shoe.
fn under(f: &Footwear, p: Vec3, uv: Vec2, px: f32) -> Woven {
    let clear = (1.0 - px / 0.0014).clamp(0.0, 1.0);
    let mut w = Woven { albedo: Vec3::from(f.sole), rough: 0.50, open: 1.0, ..Woven::default() };
    let side = uv.y;
    match f.shoe.sole {
        Sole::Welted { .. } => {
            w.rough = 0.32;
            // the welt is stitched all round
            if (side - 0.0030).abs() < 0.0007 {
                let k = (uv.x / 0.0032).rem_euclid(1.0);
                w.albedo = if k < 0.72 { w.albedo.lerp(Vec3::from(f.body) * 1.6 + 0.05, 0.5 + 0.5 * clear) } else { w.albedo * 0.5 };
                w.slope.x = (k - 0.36) * 1.8 * clear;
            }
            if p.y < -0.009 {
                // a heel is made of lifts
                w.open *= 1.0 - 0.35 * clear * (-(((p.y / 0.0048).rem_euclid(1.0) - 0.5) / 0.06).powi(2)).exp();
            }
        }
        Sole::Cup { .. } => {
            if (side - 0.0085).abs() < 0.0008 {
                let k = (uv.x / 0.0042).rem_euclid(1.0);
                w.open = if k < 0.70 { 0.95 } else { 0.5 };
                w.slope.y = (side - 0.0085) * 900.0 * clear;
            }
            // fine grain in the wall
            w.slope.x += 0.05 * (uv.x * 5200.0).sin() * clear;
        }
        Sole::Taped { .. } => {
            if (p.y - 0.0125).abs() < 0.0011 {
                w.albedo = if f.matter[1] == Matter::Canvas { Vec3::new(0.30, 0.018, 0.022) } else { Vec3::from(f.body) };
            }
            if p.y < 0.0025 && p.y > -0.012 {
                w.slope.x += 0.35 * (uv.x * 3100.0).sin() * clear;
            }
        }
        Sole::Foam { .. } => {
            // skin of moulded foam
            let q = Vec3::new(uv.x, uv.y, 0.0) * 900.0;
            w.slope = Vec2::new((q.x + (q.y * 0.7).sin()).sin(), (q.y + (q.x * 0.6).cos()).cos()) * (0.06 * clear);
            w.rough = 0.62;
        }
    }
    let low = match f.shoe.sole {
        Sole::Cup { fore, .. } | Sole::Foam { fore, .. } => -fore + 0.0045,
        Sole::Taped { thick } => -thick + 0.0040,
        Sole::Welted { heel, thick, .. } => if heel > 0.015 { -heel - thick + 0.0045 } else { -1.0 },
    };
    if p.y < low {
        w.albedo = Vec3::from(f.tread);
        w.slope.x += 0.8 * (uv.x * 1500.0).sin().signum() * clear * 0.4;
    }
    w
}

/// Smooth noise, -1 to 1.
fn cloud(p: Vec2) -> f32 {
    let (c, f) = (p.floor(), p - p.floor());
    let t = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let n = |x: f32, y: f32| ((((c.x + x) * 12.9898 + (c.y + y) * 78.233).sin() * 43758.547).rem_euclid(1.0) - 0.5) * 2.0;
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    mix(mix(n(0.0, 0.0), n(1.0, 0.0), t.x), mix(n(0.0, 1.0), n(1.0, 1.0), t.x), t.y)
}

/// The streaks of a twill's warp; too fine to see from afar.
fn warp(uv: Vec2, px: f32) -> f32 {
    let near = |size: f32| (1.5 - px / size).clamp(0.0, 1.0);
    0.13 * near(0.0009) * cloud(Vec2::new(uv.x / 0.0009, uv.y / 0.013)) + 0.055 * near(0.0022) * cloud(Vec2::new(uv.x / 0.0022, uv.y / 0.030)) + 0.03 * cloud(Vec2::new(uv.x / 0.006, uv.y / 0.05))
}

/// Indigo with this much worn off, or, less than 0, kept in a fold.
fn washed(blue: Vec3, pale: f32) -> Vec3 {
    if pale > 0.0 { blue.lerp(blue.lerp(Vec3::new(0.30, 0.36, 0.40), 0.62), (pale * 0.75).min(1.0)) } else { blue * (1.0 + 0.7 * pale).max(0.35) }
}

/// Where wear takes the blue out of jeans: the front of the thighs, the seat, the ridges of the
/// creases that sitting presses in at the hips, and what stands up along the seams.
struct Wash {
    /// How far the leg reaches from the middle at each height, in front and behind.
    span: [Vec<[f32; 2]>; 2],
    low: f32,
    fork: f32,
    knee: f32,
}

impl Wash {
    fn new(d: &Dressed, which: usize, g: &Garment) -> Option<Self> {
        let _ = g.design.trousers.filter(|_| g.cloth == "denim")?;
        let s = &d.worn[which].sewn;
        let low = s.flat.iter().flatten().map(|p| p.y).fold(f32::MAX, f32::min);
        let mut span = [vec![[f32::MAX, 0.0f32]; 80], vec![[f32::MAX, 0.0]; 80]];
        for (q, back) in s.flat.iter().zip(&s.back) {
            let (a, b) = (q.iter().map(|p| p.y).fold(f32::MAX, f32::min), q.iter().map(|p| p.y).fold(f32::MIN, f32::max));
            for k in ((a - low) / 0.02) as usize..=(((b - low) / 0.02) as usize).min(79) {
                let e = &mut span[usize::from(*back)][k];
                q.iter().for_each(|p| *e = [e[0].min(p.x.abs()), e[1].max(p.x.abs())]);
            }
        }
        let j = d.measures().joints;
        Some(Self { span, low, fork: d.measures().for_trousers().crotch, knee: j[3].y })
    }

    /// How far across the leg `p` is: 0 at the inner seam, 1 at the outer.
    fn across(&self, p: Vec2, back: bool) -> f32 {
        let k = ((p.y - self.low) / 0.02 - 0.5).clamp(0.0, 78.0);
        let l = &self.span[usize::from(back)];
        let (a, b, t) = (l[k as usize], l[k as usize + 1], k.fract());
        let of = |e: [f32; 2]| if e[1] > e[0] { (p.x.abs() - e[0]) / (e[1] - e[0]) } else { 0.5 };
        (of(a) + (of(b) - of(a)) * t).clamp(0.0, 1.0)
    }

    /// How much paler the cloth is at `p` (less than 0 darker), and which way its creases tilt it.
    fn worn(&self, p: Vec2, back: bool) -> (f32, f32) {
        let u = self.across(p, back);
        let hill = |x: f32, mid: f32, wide: f32| (-((x - mid) / wide).powi(2)).exp();
        let step = |x: f32, a: f32, b: f32| { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) };
        let side = if p.x < 0.0 { 7.3 } else { 0.0 };
        let patchy = 1.0 + 0.30 * cloud(p / 0.045 + side) + 0.15 * cloud(p / 0.014 + side);
        let thigh = self.fork - self.knee;
        let mut pale = if back {
            0.75 * hill(u, 0.50, 0.30) * hill(p.y, self.fork + 0.045, 0.075) + 0.30 * hill(u, 0.5, 0.25) * hill(p.y, self.fork - 0.65 * thigh, 0.45 * thigh)
        } else {
            hill(u, 0.52, 0.27) * step(p.y, self.knee - 0.10, self.knee + 0.45 * thigh) * step(p.y, self.fork + 0.05, self.fork - 0.09)
        } * patchy;
        let mut tilt = 0.0;
        if !back {
            // the creases fan out from between the legs, each a little its own way
            let up = p.y - self.fork;
            let on = step(up, -0.045, -0.01) * step(up, 0.135, 0.085) * step(u, 0.06, 0.28) * (1.0 - 0.5 * step(u, 0.85, 1.0));
            if on > 0.0 {
                let way = (up + 0.022 * (1.0 - u) * (1.0 - u) - 0.018 * u * u) / 0.031 + 0.75 * cloud(Vec2::new(u * 2.6 + side, up / 0.05)) + 0.2 * cloud(Vec2::new(u * 9.0, up / 0.02 + side));
                let turn = way * std::f32::consts::TAU;
                let much = on * (0.65 + 0.55 * cloud(Vec2::new(u * 3.0 + side, way.round() * 3.7))).max(0.0);
                pale += much * (0.60 * (0.5 + 0.5 * turn.cos()).powi(3) - 0.20);
                tilt = -0.13 * much * turn.sin();
            }
        }
        (pale, tilt)
    }
}

/// How a number at the three corners grows over the flat triangle.
fn grows(q: [Vec2; 3], v: [f32; 3]) -> Vec2 {
    let (a, b, x, y) = (q[1] - q[0], q[2] - q[0], v[1] - v[0], v[2] - v[0]);
    (Vec2::new(b.y, -b.x) * x + Vec2::new(-a.y, a.x) * y) / a.perp_dot(b)
}

/// A pose, and the skin in it.
#[derive(Clone, Copy)]
pub struct Stand<'a> {
    pub pose: &'a PoseSpec,
    pub skin: &'a [[f32; 3]],
}

/// Somebody's clothes, ready to be drawn from any side.
pub struct Clothed {
    pub dressed: Dressed,
    sewn: Vec<Garment>,
    bolts: Vec<Bolt>,
    rows: Vec<Vec<Row>>,
    washes: Vec<Option<Wash>>,
    trims: Vec<(usize, Piece)>,
    fits: Vec<(Fitted, Bolt, Close)>,
    fit_at: Vec<Vec<Vec3>>,
    shod: Vec<(Footwear, Shod)>,
    /// Their skin, drawn in where cloth lies on it.
    pub skin: Vec<Vec3>,
    /// Grey clay instead of cloth.
    pub clay: bool,
    /// Garments that are not drawn, by their place in `sewn`.
    pub hidden: Vec<usize>,
    /// The triangles of each garment; those well under another are shrunk to nothing.
    tris: Vec<Vec<[u32; 3]>>,
}

impl Clothed {
    /// `dressed` wears `sewn`; `close` sits on the skin; the shoes are made on the feet as they
    /// `stood`, and ride to `now`. `skin` is the settled living skin, `covered` what a game
    /// leaves out ([`foreplay_people::Ready::covers`]).
    pub fn new(person: &Person, dressed: Dressed, sewn: Vec<Garment>, close: &[(Close, Fit)], shoes: Option<&Footwear>, stood: Stand, now: Option<&PoseSpec>, mut skin: Vec<Vec3>, covered: &[bool]) -> Result<Self, PersonError> {
        let bolts: Vec<_> = sewn.iter().enumerate().map(|(i, g)| Bolt::new(g, i as u32 * 2 + 1)).collect();
        let rows = sewn.iter().enumerate().map(|(i, g)| g.rows(&dressed, i)).collect();
        let washes = sewn.iter().enumerate().map(|(i, g)| Wash::new(&dressed, i, g)).collect();
        let trims = sewn.iter().enumerate().flat_map(|(i, g)| g.finish(&dressed, i).into_iter().map(move |p| (i, p))).collect();
        let fits = close.iter().enumerate().map(|(i, (c, f))| Ok((Fitted::cut(person, f)?, Bolt::close(c, 40 + i as u32), *c))).collect::<Result<Vec<_>, PersonError>>()?;
        let stand = person.bone_matrices(stood.pose)?;
        let ankles = ["talus.L", "talus.R"].map(|n| {
            foreplay_anatomy::pose::bone_index(&person.anatomy, n).map_or(Vec3::ZERO, |i| {
                let h = person.anatomy.bones()[i].head;
                Vec3::from(foreplay_anatomy::pose::affine_point(&stand[i], [h[0], h[1], h[2]]).map(|v| v as f32))
            })
        });
        let bare: Vec<Vec3> = stood.skin.iter().map(|p| Vec3::from(*p)).collect();
        let mut shod: Vec<(Footwear, Shod)> = shoes.into_iter().flat_map(|f| f.pair(&bare, person.triangles(), ankles).into_iter().map(move |s| (*f, s))).collect();
        if let Some(now) = now {
            let mats = person.bone_matrices(now)?;
            for (_, s) in &mut shod {
                for p in [&mut s.upper, &mut s.sole].into_iter().chain(&mut s.tongue).chain(&mut s.laces).chain(&mut s.eyelets) {
                    p.at = Rider::new(person, stood.pose, &p.at)?.on(&mats);
                }
            }
        }
        shod.iter_mut().for_each(|(_, s)| under_hems(&dressed, s));
        let out = foreplay_persona::face_space::vertex_normals(&skin, person.triangles());
        // the later ones over the earlier ones, and all of them under what is sewn
        let fit_at = fits.iter().enumerate().map(|(i, f)| {
            let over: Vec<&Fitted> = fits[i + 1..].iter().map(|f| &f.0).collect();
            let mut at = f.0.beneath(&over, &skin);
            let out = foreplay_persona::face_space::vertex_normals(&at, &f.0.tris);
            dressed.cloth.tuck(&mut at, &out, 0.002);
            at
        }).collect();
        dressed.cloth.tuck(&mut skin, &out, 0.006);
        let tris = (0..dressed.worn.len()).map(|i| {
            let w = &dressed.worn[i];
            let over: Vec<(Vec3, f32, Vec3)> = dressed.worn[i + 1..].iter().zip(&bolts[i + 1..]).filter(|(_, b)| !b.cloth.cover_open()).flat_map(|(o, _)| {
                let at = &dressed.cloth.at[o.point..o.point + o.sewn.at.len()];
                let out = foreplay_drape::trim::normals(at, &o.sewn.tris);
                at.iter().zip(&o.sewn.edge).zip(out).map(|((p, e), n)| (*p, e[0], n)).collect::<Vec<_>>()
            }).collect();
            let mut cells: std::collections::HashMap<[i32; 3], Vec<usize>> = std::collections::HashMap::new();
            let cell = |p: Vec3| (p / 0.03).floor().as_ivec3().to_array();
            over.iter().enumerate().for_each(|(k, (p, ..))| cells.entry(cell(*p)).or_default().push(k));
            let under: Vec<bool> = dressed.cloth.at[w.point..w.point + w.sewn.at.len()].iter().map(|p| {
                let c = cell(*p);
                let near = (0..27).filter_map(|k| cells.get(&[c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1])).flatten().map(|k| (over[*k].0.distance_squared(*p), over[*k]));
                near.min_by(|a, b| a.0.total_cmp(&b.0)).is_some_and(|(_, (q, e, n))| e > 0.035 && (*p - q).dot(n) < 0.002)
            }).collect();
            w.sewn.tris.iter().map(|t| if t.iter().all(|i| under[*i as usize]) { [t[0]; 3] } else { *t }).collect()
        }).collect();
        // a game leaves this skin out
        skin.iter_mut().zip(&out).zip(covered).for_each(|((p, n), c)| *p -= *n * if *c { 0.022 } else { 0.0 });
        fits.iter().for_each(|f| f.0.tuck(&mut skin, if f.1.cloth.cover_open() { 0.0 } else { 0.0045 }));
        Ok(Self { dressed, sewn, bolts, rows, washes, trims, fits, fit_at, shod, skin, clay: false, hidden: vec![], tris })
    }

    /// `subject` in these clothes; its skin should be [`Self::skin`].
    pub fn shoot(&self, subject: &Subject, shot: &Shot) -> Vec<u8> {
        self.garb(|g| shoot_dressed(subject, shot, g))
    }

    /// As [`Self::shoot`], with what [`Self::garb`] gave [`Set::up`].
    pub fn shoot_set(&self, subject: &Subject, shot: &Shot, set: &Set) -> Vec<u8> {
        self.garb(|g| shoot_set(subject, shot, g, set))
    }

    /// Does something with all that is worn.
    pub fn garb<T>(&self, with: impl FnOnce(&[Garb]) -> T) -> T {
        let d = &self.dressed;
        let clay = self.clay;
        let grey = Woven { albedo: Vec3::splat(0.45), rough: 0.7, open: 1.0, ..Woven::default() };
        let looks: Vec<_> = d.worn.iter().zip(&self.sewn).enumerate().map(|(i, (w, g))| {
            let (bolt, rows, wash) = (&self.bolts[i], &self.rows[i], &self.washes[i]);
            let deep = g.design.elastic.deep;
            let high = w.sewn.flat.iter().flatten().map(|p| p.y).fold(f32::MIN, f32::max);
            move |t: usize, b: Vec3, px: f32| {
                if clay {
                    return grey;
                }
                let q = w.sewn.flat[t];
                let ids = w.sewn.tris[t];
                let p = q[0] * b.x + q[1] * b.y + q[2] * b.z;
                let e = [0, 1, 2, 3].map(|j| (0..3).map(|k| w.sewn.edge[ids[k] as usize][j] * b[k]).sum::<f32>());
                let rise = [0, 2].map(|j| grows(q, ids.map(|i| w.sewn.edge[i as usize][j])).clamp_length_max(1.0));
                let (mut uv, past) = w.sewn.bolt(p);
                if w.sewn.back[t] {
                    uv.x += 1.7;
                }
                // a sleeve is cut from another part of the bolt, and set in along the armhole
                let neck = past < 0.0 && p.y > high - 0.20;
                let rib = deep > 0.0 && bolt.rib.is_some() && e[0] < deep && !neck;
                let mut o = threads(bolt, uv, e, rise, px * 1.6, rib, g.design.block.is_some() || g.design.trousers.is_some());
                // cut from pieces, the armhole is a seam already
                if w.sewn.arm.is_some() && g.design.block.is_none() {
                    let far = past.abs();
                    let wide = 0.0010_f32.max(px);
                    o.open *= 1.0 - 0.6 * (-(far / wide).powi(2)).exp();
                    if bolt.thread.is_some() && [0.0026, 0.0086].iter().any(|l| (past + l).abs() < 0.0004) && (p.y / 0.0032).rem_euclid(1.0) < 0.8 {
                        o.albedo = bolt.thread.unwrap_or(o.albedo);
                    }
                }
                if deep > 0.0 && !neck && (g.design.elastic.hem > 0.0 || past > 0.0) && (e[0] - deep).abs() < 0.0012 {
                    o.open *= 0.6;
                }
                // the seam where a sleeve goes into its cuff
                if let Some(cuff) = g.design.block.map(|b| b.cuff).filter(|c| *c > 0.0) && past > 0.0 {
                    let off = (e[0] - cuff).abs();
                    o.open *= 1.0 - 0.6 * (-(off / 0.0012_f32.max(px)).powi(2)).exp();
                }
                if let Some(wash) = wash {
                    let back = w.sewn.back[t];
                    let (mut pale, tilt) = wash.worn(p, back);
                    // the seams: rubbed pale where the cloth is thick, puckered by the thread
                    let rope = |far: f32, along: f32, wide: f32| (-(far / wide).powi(2)).exp() * (0.42 + 0.55 * cloud(Vec2::new(along / 0.0055, far / 0.006)) + 0.25 * cloud(Vec2::new(along / 0.016, 3.1)));
                    pale += rope(e[2], e[3], 0.0075) + rope(e[0], e[1], 0.014);
                    // twill shows its warp: fine streaks along the leg
                    pale += warp(uv, px);
                    o.albedo = washed(o.albedo, pale);
                    o.slope.y += tilt;
                    // the seam inside the leg is sewn down with two rows of thread
                    if p.y < wash.fork + 0.01 && wash.across(p, back) < 0.5 && !back {
                        for l in [0.0030, 0.0092] {
                            if (e[2] - l).abs() < 0.0004 && (e[3] / 0.0032).rem_euclid(1.0) < 0.80 {
                                o.albedo = bolt.thread.unwrap_or(o.albedo);
                            }
                        }
                    }
                }
                sewn_rows(bolt, &mut o, rows, w.sewn.back[t], p, px);
                o
            }
        }).collect();
        let trim_looks: Vec<_> = self.trims.iter().map(|(i, piece)| {
            let (bolt, g, wash) = (&self.bolts[*i], &self.sewn[*i], &self.washes[*i]);
            // what lies behind them
            let back = (piece.at.iter().map(|p| p.z).sum::<f32>() / (piece.at.len().max(1) as f32) < self.dressed.measures().joints[2].z);
            move |t: usize, b: Vec3, px: f32| {
                if clay {
                    return grey;
                }
                let (q, ids) = (piece.flat[t], piece.tris[t]);
                let uv = q[0] * b.x + q[1] * b.y + q[2] * b.z;
                let edge = (0..3).map(|k| piece.edge[ids[k] as usize] * b[k]).sum::<f32>();
                match (piece.stuff, g.trims.iter().find_map(|t| match (t, piece.stuff) { (Trim::Belt(c), Stuff::Leather) | (Trim::Tie(c), Stuff::Silk) => Some(Vec3::from(*c)), _ => None })) {
                    (Stuff::Leather, Some(c)) => Woven { air: 0.0, ..matter(Matter::Calf, c, uv, px * 1.6, 7) },
                    (Stuff::Silk, Some(c)) => tie(c, uv, px * 1.6),
                    _ => trimmed(bolt, piece, uv, edge, px * 1.6, wash.as_ref().map_or(0.0, |w| w.worn(uv, back).0.max(0.0) * ((w.fork + 0.145 - uv.y) / 0.05).clamp(0.0, 1.0))),
                }
            }
        }).collect();
        let mut shoe_parts: Vec<(&Piece, Box<dyn Fn(usize, Vec3, f32) -> Woven + Sync>)> = vec![];
        for (f, s) in &self.shod {
            let f: &Footwear = f;
            let at = |p: &Piece, t: usize, b: Vec3| { let q = p.flat[t]; q[0] * b.x + q[1] * b.y + q[2] * b.z };
            shoe_parts.push((&s.upper, Box::new(move |t, b, px| if clay { grey } else { upper(f, s, t, b, at(&s.upper, t, b), px * 1.6) })));
            shoe_parts.push((&s.sole, Box::new(move |t, b, px| {
                let ids = s.sole.tris[t];
                let p = (0..3).map(|k| s.sole_local[ids[k] as usize] * b[k]).sum::<Vec3>();
                if clay { grey } else { under(f, p, at(&s.sole, t, b), px * 1.6) }
            })));
            if let Some(tongue) = &s.tongue {
                shoe_parts.push((tongue, Box::new(move |t, b, px| if clay { grey } else { matter(f.matter[0], Vec3::from(f.body), at(tongue, t, b), px * 1.6, 9) })));
            }
            let lace = cloth("canvas").map(|c| Cloth { pitch: [0.0008, 0.0008], yarn: [0.0008, 0.0008], dye: [f.lace; 3], ..c }).expect("cloth");
            for l in &s.laces {
                let b = Bolt { cloth: lace, rib: None, print: Print::Plain, pile: None, hide: None, thread: None, seed: 3 };
                shoe_parts.push((l, Box::new(move |t, w, px| if clay { grey } else { Woven { air: 0.0, ..b.plain(at(l, t, w), px * 1.6, false) } })));
            }
            for e in &s.eyelets {
                shoe_parts.push((e, Box::new(move |_, _, _| Woven { albedo: Vec3::new(0.60, 0.57, 0.52), rough: 0.3, open: 1.0, metal: if clay { 0.0 } else { 1.0 }, ..Woven::default() })));
            }
        }
        let fit_looks: Vec<_> = self.fits.iter().map(|(f, bolt, c)| {
            move |t: usize, b: Vec3, px: f32| {
                if clay {
                    return grey;
                }
                let (q, ids) = (f.flat[t], f.tris[t]);
                let uv = q[0] * b.x + q[1] * b.y + q[2] * b.z;
                let edge = (0..3).map(|k| f.edge[ids[k] as usize] * b[k]).sum::<f32>();
                let rise = grows(q, ids.map(|i| f.edge[i as usize])).clamp_length_max(1.0);
                let mut w = bolt.plain(uv, px * 1.6, false);
                if !bolt.cloth.cover_open() {
                    w.air = 0.0;
                }
                // turned over elastic and stitched down
                let wide = if c.band.is_some() { 0.013 } else { 0.0085 };
                if let (Some(b), true) = (c.band, edge < wide) {
                    w.albedo = Vec3::from(b);
                }
                let soft = 0.0008_f32.max(px * 1.5);
                w.slope += rise * (0.55 * ((edge - wide) / soft) * (-((edge - wide) / soft).powi(2)).exp());
                w.open *= 1.0 - 0.35 * (-((edge - wide) / soft).powi(2)).exp();
                w
            }
        }).collect();
        let mut garb: Vec<Garb> = self.fits.iter().zip(&self.fit_at).zip(&fit_looks).map(|(((f, b, _), at), l)| Garb { at, tris: &f.tris, flat: &f.flat, look: l, sheer: !clay && b.cloth.cover_open() }).collect();
        let drawn = |i: &usize| !self.hidden.contains(i);
        garb.extend(d.worn.iter().zip(&looks).zip(&self.bolts).enumerate().filter(|(i, _)| drawn(i)).map(|(i, ((w, l), b))| Garb { at: &d.cloth.at[w.point..w.point + w.sewn.at.len()], tris: &self.tris[i], flat: &w.sewn.flat, look: l, sheer: !clay && b.cloth.cover_open() }));
        garb.extend(self.trims.iter().zip(&trim_looks).filter(|((i, _), _)| drawn(i)).map(|((_, p), l)| Garb { at: &p.at, tris: &p.tris, flat: &p.flat, look: l, sheer: false }));
        garb.extend(shoe_parts.iter().map(|(p, l)| Garb { at: &p.at, tris: &p.tris, flat: &p.flat, look: &**l, sheer: false }));
        with(&garb)
    }
}
