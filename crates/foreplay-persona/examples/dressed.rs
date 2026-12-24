// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A cast member in tailored clothes with real folds and real threads.
//!
//! `cargo run --release -p foreplay-persona --example dressed -- OUT.png key=value ...`
//!
//! * who: `who=Luca`; clothes: `wear=OUTFIT`, or `wear=jeans+t-shirt` by name, inner first
//!   (see `foreplay_people::closet`); `list=1` names them all; `under=NAME+NAME` what sits
//!   on the skin (swimwear, leggings); with that alone, `wear=none`; `pick=SEED dressy=0..1`
//!   chooses for you; `neon=SEED` dyes it all in bright colours
//! * pose: `raise` (arms out, degrees), `elbow`, `turn`, `step`
//! * camera: `yaw`, `pitch`, `at=HEIGHT`, `tall=METRES`, `size=W`, `ratio`
//! * `fine=1` cuts the cloth finer once it hangs, `live=1` wrinkles it by moving first
//! * `early=1` cuts it finer before moving: more and smaller folds, but slow
//! * `crumple=METRES` how high the creases of washing are
//! * `walk=SECONDS` lets the quick clothes of a game walk that long first (`motion=run`);
//!   `exact=1` lets the slow ones do the same and says how far apart they are
//! * `keep=FILE` keeps the worn clothes, so that the next picture is quick

#[path = "common/living_studio.rs"]
mod studio;

use bevy_math::{Vec2, Vec3};
use foreplay_anatomy::pose::Side;
use foreplay_drape::shoe::{Panel, Shod, Sole};
use foreplay_drape::trim::{Piece, Stuff};
use foreplay_people::choices::{Choices, Occasion, Piece as Pick};
use foreplay_people::closet::{CLOSE, CLOSET, Close, Footwear, Garment, Matter, OUTFITS, Print, Row, Trim, close_fit, dress_up, footwear, garment, neon, under_hems};
use foreplay_people::fitted::{Fitted, fit};
use foreplay_people::{Dressed, LivingSkin, Motion, Ready, ready::Rider};
use foreplay_persona::face_cast::{cast_member, cast_person};
use matsynth::cloth::{Cloth, Spot, cloth, look};
use matsynth::hide::{Hide, hide};
use matsynth::pile::{Pile, pile};
use studio::{Camera, Garb, Paint, Shot, Subject, Woven, shoot_dressed, write_png};

const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

fn clothes(set: &str) -> Vec<&'static Garment> {
    if set == "none" {
        return vec![];
    }
    let names: Vec<&str> = OUTFITS.iter().find(|o| o.0 == set.replace('_', " ")).map_or_else(|| set.split('+').collect(), |o| o.1.to_vec());
    names.into_iter().map(|n| garment(&n.replace('_', " ")).unwrap_or_else(|| panic!("no garment called {n}"))).collect()
}

/// Threads of a garment and all that goes with them.
struct Bolt {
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
        // swimwear: bright nylon knitted very fine, over elastane
        "lycra" => cloth("jersey").map(|c| Cloth { pitch: [0.00030, 0.00024], yarn: [0.00017, 0.00017], plies: 1.0, twist: 60.0, hand: 0.03, fibre: 0.000012, nap: 0.0, odd: 0.0, sheen: 0.03, gloss: 0.42, through: 0.03, ..c }),
        n => cloth(n),
    }
    .expect("cloth")
}

impl Bolt {
    fn close(g: &Close, seed: u32) -> Self {
        Self { cloth: Cloth { dye: [g.dye; 3], ..weave(g.cloth) }, rib: None, print: g.print, pile: None, hide: None, thread: None, seed }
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
            pile: match g.cloth { "velvet" => pile("silk velvet"), "velour" => pile("velour"), _ => None },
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

/// Threads, doubled and stitched hems, and seams sewn flat. `edge` as in
/// `Sewn::edge`, `rise` how the ways to the hem and to the seam grow over the
/// flat cloth.
fn threads(b: &Bolt, uv: Vec2, edge: [f32; 4], rise: [Vec2; 2], px: f32, rib: bool) -> Woven {
    let mut w = b.plain(uv, px, rib);
    let mut g = w.slope;
    let clear = (1.0 - px / 0.0012).clamp(0.0, 1.0);
    // A bump `high` and `wide`, `x` from its middle: how steep it is there.
    let bump = |x: f32, high: f32, wide: f32| -2.0 * high * x / (wide * wide) * (-(x / wide).powi(2)).exp();
    // Doubled cloth ends in a step; the row of stitches pulls a furrow, and
    // between one stitch and the next the cloth rises a little.
    // Ribs are knitted on and have no hem.
    let rows = [(if rib { 1.0 } else { edge[0] }, edge[1], rise[0], 0.018, 0.0007), (edge[2], edge[3], rise[1], 0.008, 0.0005)];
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
fn trimmed(b: &Bolt, p: &Piece, uv: Vec2, edge: f32, px: f32) -> Woven {
    let silver = Woven { albedo: Vec3::new(0.62, 0.55, 0.43), rough: 0.28, open: 1.0, metal: 1.0, ..Woven::default() };
    match p.stuff {
        Stuff::Cloth => {
            let mut w = b.plain(uv, px, false);
            w.air = 0.0;
            let off = (edge - 0.0035).abs();
            let clear = (1.0 - px / 0.0014).clamp(0.0, 1.0);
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

/// How a number at the three corners grows over the flat triangle.
fn grows(q: [Vec2; 3], v: [f32; 3]) -> Vec2 {
    let (a, b, x, y) = (q[1] - q[0], q[2] - q[0], v[1] - v[0], v[2] - v[0]);
    (Vec2::new(b.y, -b.x) * x + Vec2::new(-a.y, a.x) * y) / a.perp_dot(b)
}

fn main() {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    // to=night: what they would pick for it themselves, or somebody called id= with their taste
    if let Some(to) = a.iter().find_map(|s| s.strip_prefix("to=")) {
        let of = |k: &str| a.iter().find_map(|s| s.strip_prefix(k));
        let who = cast_member(of("who=").unwrap_or("Luca")).expect("cast member");
        let to = Occasion::ALL.iter().find(|o| o.1 == to).expect("home, day, work, sport, beach, cold or night").0;
        let mut names = [vec![], vec![], vec![]];
        for p in Choices::default().wears(of("id=").unwrap_or(who.name), who.man, to).layers(who.man) {
            match p {
                Pick::Sewn(g) => names[0].push(g.name),
                Pick::Close(c) => names[1].push(c.name),
                Pick::Shoes(f) => names[2].push(f.name),
            }
        }
        let args = ["wear", "under", "shoes"].iter().zip(names).filter(|(k, n)| **k == "wear" || !n.is_empty()).map(|(k, n)| format!("{k}={}", if n.is_empty() { "none".into() } else { n.join("+").replace(' ', "_") }));
        a.extend(args.collect::<Vec<_>>());
    }
    let text = |k: &str| a.iter().filter_map(|s| s.split_once('=')).find(|p| p.0 == k).map(|p| p.1);
    let num = |k: &str, or: f32| text(k).map_or(or, |v| v.parse::<f32>().expect("number"));
    let member = cast_member(text("who").unwrap_or("Luca")).expect("cast member");
    let mut person = cast_person(member).expect("person");
    // The clothes are real, so nothing is painted on the skin.
    person.set_outfit(person.outfit.base_body());
    if text("list").is_some() {
        CLOSET.iter().for_each(|g| println!("{}", g.name));
        CLOSE.iter().for_each(|g| println!("{}", g.name));
        OUTFITS.iter().for_each(|o| println!("{}: {}", o.0, o.1.join(", ")));
    }
    let picked = text("pick").map(|n| dress_up(num("dressy", 0.5), n.parse().expect("number")));
    let set: Vec<&Garment> = picked.as_ref().map_or_else(|| clothes(text("wear").unwrap_or("everyday")), |p| p.0.iter().collect());
    let loud = text("neon").map(|n| neon(&set.iter().map(|g| **g).collect::<Vec<_>>(), n.parse().expect("number")));
    let set: Vec<&Garment> = loud.as_ref().map_or(set, |l| l.iter().collect());
    eprintln!("{}", set.iter().map(|g| g.name).collect::<Vec<_>>().join(", "));

    let mut pose = Motion::Idle.pose(&person.anatomy, 0.0);
    pose.rotate_sym("humerus", Z, num("raise", 0.0));
    for b in ["ulna", "radius"] {
        pose.rotate_side(b, Side::Left, Y, -num("elbow", 0.0));
    }
    for (side, k) in [(Side::Left, 1.0), (Side::Right, -0.7)] {
        pose.rotate_side("femur", side, X, -k * num("step", 0.0));
    }
    let mut body = person.pose(&pose).expect("pose");

    let stood = (pose.clone(), body.clone());
    let mut d = Dressed::new(&person).expect("measures");
    let outfit = OUTFITS.iter().find(|o| text("wear").is_some_and(|w| w.replace('_', " ") == o.0)).map_or("", |o| o.2);
    let pair = footwear(&text("shoes").unwrap_or(outfit).replace('_', " ")).or(picked.as_ref().and_then(|p| p.1));
    if let Some(f) = pair {
        d.leave_room_for_shoes(f.shoe.collar[0]);
    }
    let kept = text("keep").and_then(|f| std::fs::read(f).ok());
    let t = std::time::Instant::now();
    for g in &set {
        // a coarser cut for a quick look
        let g = Garment { design: foreplay_drape::Design { edge: num("edge", g.design.edge), ..g.design }, ..**g };
        if kept.is_some() {
            d.wear_loose(&g.design, &g.fabric);
        } else {
            d.wear(&g.design, &g.fabric);
            eprintln!("{} on, {:.1} s, {} crossings, stretch {:.3?}", g.name, t.elapsed().as_secs_f32(), d.cloth.crossings(), d.cloth.stretch());
        }
    }
    let fine = num("fine", 0.0) as usize;
    if let Some(b) = kept {
        (0..fine).for_each(|_| d.finer());
        for (p, c) in d.cloth.at.iter_mut().zip(b.chunks_exact(12)) {
            *p = Vec3::from_array([0, 4, 8].map(|k| f32::from_le_bytes([c[k], c[k + 1], c[k + 2], c[k + 3]])));
        }
    } else {
        let ease = |s: f32| { let s = s.clamp(0.0, 1.0); s * s * (3.0 - 2.0 * s) };
        for k in 0..50 {
            d.step(&person.pose(&Dressed::towards(&pose, ease((k + 1) as f32 / 50.0))).expect("pose"), 1.0 / 60.0);
        }
        let early = num("early", 0.0) as usize;
        (0..early).for_each(|_| d.finer());
        if num("crumple", 0.0) > 0.0 {
            d.crumple(num("crumple", 0.0), 3);
        }
        // Clothes that have been lived in: bend the arms, sit half down, twist, stand up again.
        let live = num("live", 0.0);
        let long = (90.0 * live) as usize;
        for k in 0..long {
            let s = ease((1.0 - (2.0 * (k + 1) as f32 / long as f32 - 1.0).abs()) * 1.3);
            let mut p = pose.clone();
            for (side, m) in [(Side::Left, 1.0), (Side::Right, 0.85)] {
                for b in ["ulna", "radius"] {
                    p.rotate_side(b, side, Y, -80.0 * s * m);
                }
                p.rotate_side("femur", side, X, -62.0 * s * m);
                p.rotate_side("tibia", side, X, 75.0 * s * m);
            }
            p.rotate("lumbar_3", Y, 14.0 * s);
            p.rotate("thoracic_8", Y, 12.0 * s);
            d.step(&person.pose(&p).expect("pose"), 1.0 / 60.0);
        }
        eprintln!("moved, {:.1} s, {} crossings", t.elapsed().as_secs_f32(), d.cloth.crossings());
        for k in 0..num("frames", 40.0) as usize {
            if k > 0 {
                d.step(&body, 1.0 / 60.0);
            }
        }
        for _ in early..fine {
            d.finer();
            for _ in 0..num("settle", 16.0) as usize {
                d.step(&body, 1.0 / 60.0);
            }
        }
        eprintln!("worn, {:.1} s, {} points, {} crossings, stretch {:.3?}", t.elapsed().as_secs_f32(), d.cloth.at.len(), d.cloth.crossings(), d.cloth.stretch());
        if text("where").is_some() {
            for w in &d.worn {
                let mut worst: Vec<(f32, Vec2, Vec3)> = w.sewn.tris.iter().zip(&w.sewn.flat).map(|(t, q)| {
                    let p = t.map(|i| d.cloth.at[i as usize + w.point]);
                    let s = (0..3).map(|k| p[k].distance(p[(k + 1) % 3]) / q[k].distance(q[(k + 1) % 3])).fold(0.0, f32::max);
                    (s, q[0], p[0])
                }).collect();
                worst.sort_by(|a, b| b.0.total_cmp(&a.0));
                worst.iter().step_by(6).take(10).for_each(|w| eprintln!("  {:.2} at {:.3} worn {:.3}", w.0, w.1, w.2));
            }
        }
        if let Some(f) = text("keep") {
            let b: Vec<u8> = d.cloth.at.iter().flat_map(|p| p.to_array()).flat_map(f32::to_le_bytes).collect();
            std::fs::write(f, b).expect("keep");
        }
    }

    let mut covered = Vec::new();
    // the same clothes as a game wears them, `walk` seconds after starting to walk
    if let Some(long) = text("walk").map(|v| v.parse::<f32>().expect("seconds")) {
        let motion = match text("motion") { Some("run") => Motion::Run, Some("idle") => Motion::Idle, _ => Motion::Walk };
        let t = std::time::Instant::now();
        let mut quick = Ready::new(&person, &pose, &d).expect("ready");
        let b = quick.to_bytes();
        eprintln!("fitted in {:.1} s, {} knots, {:.1} MB", t.elapsed().as_secs_f32(), quick.cloths.iter().map(|c| c.knots()).sum::<usize>(), b.len() as f32 / 1e6);
        quick = Ready::from_bytes(&b).expect("kept");
        let start = pose.clone();
        d.show(&body, &quick);
        let (mut spent, mut drawn, frames) = (0.0, 0.0, (long * 60.0) as usize);
        let exact = text("exact").is_some();
        for k in 0..=frames {
            // half a second to get going
            let go = motion.pose(&person.anatomy, k as f32 / 60.0);
            let s = (k as f32 / 30.0).min(1.0);
            pose = if s < 1.0 { let mut p = start.scaled(1.0 - s); let g = go.scaled(s); p.joints.extend(g.joints); (0..3).for_each(|i| p.root_translation[i] += g.root_translation[i]); p } else { go };
            let mats = person.bone_matrices(&pose).expect("pose");
            body = person.skin(&mats);
            let t = std::time::Instant::now();
            quick.step(&mats, &body, 1.0 / 60.0);
            spent += t.elapsed().as_secs_f32();
            let t = std::time::Instant::now();
            std::hint::black_box(quick.cloths.iter().map(|c| c.mesh()).collect::<Vec<_>>());
            drawn += t.elapsed().as_secs_f32();
            if exact {
                d.step(&body, 1.0 / 60.0);
            }
        }
        eprintln!("quick cloth {:.2} ms a frame, drawn points {:.2} ms", spent / (frames + 1) as f32 * 1e3, drawn / (frames + 1) as f32 * 1e3);
        if exact {
            for (w, c) in d.worn.iter().zip(&quick.cloths) {
                let mut far: Vec<f32> = c.mesh().0.iter().zip(&d.cloth.at[w.point..]).map(|(a, b)| a.distance(*b)).collect();
                far.sort_by(f32::total_cmp);
                eprintln!("  from the exact cloth: half within {:.1} mm, nine of ten within {:.1} mm", far[far.len() / 2] * 1e3, far[far.len() * 9 / 10] * 1e3);
            }
        } else {
            d.show(&body, &quick);
            covered = quick.covers(&person, &stood.1);
        }
    }

    if set.is_empty() {
        assert!(text("under").is_some(), "wear something: under=... or wear=...");
    }
    let clay = text("paint") == Some("clay");
    let grey = Woven { albedo: Vec3::splat(0.45), rough: 0.7, open: 1.0, ..Woven::default() };
    let bolts: Vec<Bolt> = set.iter().enumerate().map(|(i, g)| Bolt::new(g, i as u32 * 2 + 1)).collect();
    let rows: Vec<Vec<Row>> = set.iter().enumerate().map(|(i, g)| g.rows(&d, i)).collect();
    let looks: Vec<_> = d.worn.iter().zip(&set).enumerate().map(|(i, (w, g))| {
        let (bolt, rows) = (&bolts[i], &rows[i]);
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
            let mut o = threads(bolt, uv, e, rise, px * 1.6, rib);
            if w.sewn.arm.is_some() {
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
            sewn_rows(bolt, &mut o, rows, w.sewn.back[t], p, px);
            o
        }
    }).collect();
    let trims: Vec<(usize, Piece)> = set.iter().enumerate().flat_map(|(i, g)| g.finish(&d, i).into_iter().map(move |p| (i, p))).collect();
    let trim_looks: Vec<_> = trims.iter().map(|(i, piece)| {
        let (bolt, g) = (&bolts[*i], set[*i]);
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
                _ => trimmed(bolt, piece, uv, edge, px * 1.6),
            }
        }
    }).collect();
    // what sits on the skin itself
    let closest: Vec<&Close> = text("under").map_or(vec![], |t| t.split('+').map(|n| close_fit(&n.replace('_', " ")).unwrap_or_else(|| panic!("nothing called {n}"))).collect());
    let fits: Vec<(Fitted, Bolt, &Close)> = closest.iter().enumerate().map(|(i, c)| (Fitted::cut(&person, &fit(c.fit).expect("fit")).expect("cut"), Bolt::close(c, 40 + i as u32), *c)).collect();
    // shoes, on the feet as they stand
    let stand = person.bone_matrices(&stood.0).expect("pose");
    let ankles = ["talus.L", "talus.R"].map(|n| {
        let i = foreplay_anatomy::pose::bone_index(&person.anatomy, n).expect("ankle");
        let h = person.anatomy.bones()[i].head;
        Vec3::from(foreplay_anatomy::pose::affine_point(&stand[i], [h[0], h[1], h[2]]).map(|v| v as f32))
    });
    let bare: Vec<Vec3> = stood.1.iter().map(|p| Vec3::from(*p)).collect();
    let mut shod: Vec<(&Footwear, Shod)> = pair.into_iter().flat_map(|f| f.pair(&bare, person.triangles(), ankles).into_iter().map(move |s| (f, s))).collect();
    if text("walk").is_some() {
        let mats = person.bone_matrices(&pose).expect("pose");
        for (_, s) in &mut shod {
            for p in [&mut s.upper, &mut s.sole].into_iter().chain(&mut s.tongue).chain(&mut s.laces).chain(&mut s.eyelets) {
                p.at = Rider::new(&person, &stood.0, &p.at).expect("shoe").on(&mats);
            }
        }
    }
    shod.iter_mut().for_each(|(_, s)| under_hems(&d, s));
    let mut shoe_parts: Vec<(&Piece, Box<dyn Fn(usize, Vec3, f32) -> Woven + Sync>)> = vec![];
    for (f, s) in &shod {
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
    let mut living = LivingSkin::new(&person);
    for _ in 0..8 {
        living.settle(&body);
    }
    let mut skin: Vec<Vec3> = living.settle(&body).iter().map(|p| Vec3::from(*p)).collect();
    let out = foreplay_persona::face_space::vertex_normals(&skin, person.triangles());
    let fit_at: Vec<Vec<Vec3>> = fits.iter().map(|f| f.0.on(&skin)).collect();
    d.cloth.tuck(&mut skin, &out, 0.006);
    // a game leaves this skin out
    skin.iter_mut().zip(&out).zip(&covered).for_each(|((p, n), c)| *p -= *n * if *c { 0.014 } else { 0.0 });
    fits.iter().for_each(|f| f.0.tuck(&mut skin, 0.0045));
    let fit_looks: Vec<_> = fits.iter().map(|(f, bolt, c)| {
        move |t: usize, b: Vec3, px: f32| {
            if clay {
                return grey;
            }
            let (q, ids) = (f.flat[t], f.tris[t]);
            let uv = q[0] * b.x + q[1] * b.y + q[2] * b.z;
            let edge = (0..3).map(|k| f.edge[ids[k] as usize] * b[k]).sum::<f32>();
            let rise = grows(q, ids.map(|i| f.edge[i as usize])).clamp_length_max(1.0);
            let mut w = bolt.plain(uv, px * 1.6, false);
            w.air = 0.0;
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
    let mut garb: Vec<Garb> = fits.iter().zip(&fit_at).zip(&fit_looks).map(|(((f, ..), at), l)| Garb { at, tris: &f.tris, flat: &f.flat, look: l, sheer: false }).collect();
    garb.extend(d.worn.iter().zip(&looks).zip(&bolts).map(|((w, l), b)| Garb { at: &d.cloth.at[w.point..w.point + w.sewn.at.len()], tris: &w.sewn.tris, flat: &w.sewn.flat, look: l, sheer: !clay && b.cloth.cover_open() }));
    garb.extend(trims.iter().zip(&trim_looks).map(|((_, p), l)| Garb { at: &p.at, tris: &p.tris, flat: &p.flat, look: l, sheer: false }));
    garb.extend(shoe_parts.iter().map(|(p, l)| Garb { at: &p.at, tris: &p.tris, flat: &p.flat, look: &**l, sheer: false }));

    let (yaw, pitch) = (num("yaw", 20.0).to_radians(), num("pitch", 3.0).to_radians());
    let dir = Vec3::new(yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos());
    let tall = num("tall", 1.95);
    let target = Vec3::new(num("side", 0.0), num("at", 0.90), 0.0);
    let width = num("size", 600.0) as usize;
    let shot = Shot {
        width,
        height: (width as f32 * num("ratio", 1.6)) as usize,
        camera: Camera::look(target + dir * (tall * 3.0).max(0.8), target, tall),
        samples: num("samples", 2.0) as usize,
        split: num("split", 2.0) as u32,
        exposure: num("exposure", 0.9),
        light_yaw: num("light", 0.0).to_radians(),
    };
    let subject = Subject {
        person: &person,
        living: &living,
        skin,
        folded: true,
        paint: Paint::Skin,
        cloth: &vec![0.0; person.vertex_colors().len()],
        cloth_colour: Vec3::ZERO,
        hair_strands: num("hair", 60_000.0) as usize,
        look_at: None,
        look: Some(member.params()),
    };
    write_png(std::path::Path::new(&a[0]), shot.width, shot.height, &shoot_dressed(&subject, &shot, &garb));
    eprintln!("{} in {:.1} s", a[0], t.elapsed().as_secs_f32());
}
