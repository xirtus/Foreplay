// SPDX-License-Identifier: MPL-2.0
//! What each finish looks like close up: wear, dirt, speckle and gloss, worked out from the place
//! on the piece and the place in the world.

use crate::works::{Coat, Finish as F};
use bevy_math::Vec3;
use foreplay_crumple::trace::noise;

/// A surface as light meets it.
#[derive(Clone, Copy, Debug)]
pub struct Skin {
    pub base: Vec3,
    pub metal: f32,
    pub rough: f32,
    /// Clear layer on top: glaze, gloss paint, water.
    pub coat: f32,
    pub coat_rough: f32,
    /// Share let straight through.
    pub clear: f32,
    pub glow: Vec3,
    pub normal: Vec3,
    /// Share of the light that goes through a thin thing such as a leaf.
    pub through: f32,
}

/// Where a ray met a piece.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub world: Vec3,
    /// On the piece, in its own axes.
    pub own: Vec3,
    pub normal: Vec3,
    pub seed: u32,
    /// Width of a picture point here.
    pub px: f32,
}

fn fbm(p: Vec3) -> f32 {
    noise(p) * 0.5 + noise(p * 2.1 + 7.3) * 0.28 + noise(p * 4.3 + 3.1) * 0.22
}

fn ramp(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Leans the normal by the slope of a bumpy height field with grains of `size`.
fn bumpy(n: Vec3, p: Vec3, size: f32, much: f32, px: f32) -> Vec3 {
    // bumps smaller than a picture point only blur
    let much = much * (1.0 - ramp(0.4, 1.6, px / size));
    if much <= 0.0 {
        return n;
    }
    let q = p / size;
    let c = noise(q);
    let g = Vec3::new(noise(q + Vec3::X * 0.3) - c, noise(q + Vec3::Y * 0.3) - c, noise(q + Vec3::Z * 0.3) - c) / 0.3;
    (n - (g - n * g.dot(n)) * much).normalize_or(n)
}

/// `underground` counts how sheltered the place is: 1 below the street, 0 in the open.
#[must_use]
pub fn skin(c: Coat, s: &Spot) -> Skin {
    let own = (s.seed & 0xffff) as f32 / 65535.0;
    let other = (s.seed >> 16) as f32 / 65535.0;
    let far = |size: f32| 1.0 - ramp(0.5, 2.0, s.px / size);
    let mut k = Skin { base: c.color, metal: 0.0, rough: 0.6, coat: 0.0, coat_rough: 0.05, clear: 0.0, glow: Vec3::ZERO, normal: s.normal, through: 0.0 };
    let broad = fbm(s.world * 0.9);
    let mid = fbm(s.world * 6.0);
    let drift = Vec3::splat(own * 31.0);
    match c.finish {
        F::Tile => {
            // each tile took the kiln a little differently; soot lies on the glaze
            k.base *= 0.90 + 0.14 * own;
            k.base = k.base.lerp(k.base * Vec3::new(1.0, 0.95, 0.82), other * 0.6);
            let soot = ramp(0.42, 0.85, broad * 0.75 + mid * 0.35) * 0.34;
            k.base *= 1.0 - soot;
            k.rough = 0.45;
            k.coat = 1.0 - soot * 1.2;
            k.coat_rough = 0.07 + 0.25 * soot;
            k.normal = bumpy(s.normal, s.world + drift, 0.045, 0.035, s.px);
        }
        F::Glazed => {
            k.base *= 1.0 - 0.25 * ramp(0.5, 0.9, broad);
            k.rough = 0.4;
            k.coat = 0.6;
            k.coat_rough = 0.10;
        }
        F::Mosaic => {
            // the stones are far smaller than a piece: colour each from its place
            let q = (s.own / 0.0165).floor() * 0.731 + drift;
            k.base *= 0.82 + 0.34 * (noise(q * 7.7) * far(0.016) + 0.5 * (1.0 - far(0.016)));
            k.base *= 1.0 - 0.25 * ramp(0.5, 0.9, broad);
            k.rough = 0.4;
            k.coat = 0.6;
            k.coat_rough = 0.12;
        }
        F::Grout | F::Mortar => {
            k.base *= 0.7 + 0.5 * mid;
            k.rough = 0.95;
        }
        F::Concrete | F::Platform => {
            let grain = noise(s.world * 240.0) * far(0.004) + 0.5 * (1.0 - far(0.004));
            k.base *= (0.72 + 0.40 * broad + 0.14 * mid) * (0.86 + 0.28 * grain);
            k.rough = 0.88;
            k.normal = bumpy(s.normal, s.world, 0.006, 0.18, s.px);
            if c.finish == F::Platform && s.normal.y > 0.7 {
                // old chewing gum, one to a cell, and the polish of feet
                let cell = (s.world * Vec3::new(3.1, 0.0, 3.1)).floor();
                let at = Vec3::new(noise(cell * 5.17 + 0.5), 0.0, noise(cell * 3.71 + 9.5));
                let d = ((s.world * Vec3::new(3.1, 0.0, 3.1)) - cell - (at * 0.7 + 0.15) * Vec3::new(1.0, 0.0, 1.0)).length() / 3.1;
                let big = 0.010 + 0.012 * noise(cell * 1.93);
                let gum = (1.0 - ramp(big * 0.8, big, d + 0.004 * noise(s.world * 90.0))) * f32::from(u8::from(noise(cell * 2.37 + 4.0) > 0.42));
                k.base = k.base.lerp(Vec3::splat(0.045), gum * 0.85);
                k.rough = 0.62 + 0.25 * mid;
                k.coat = 0.12 * ramp(0.35, 0.7, broad);
                k.coat_rough = 0.35;
            }
        }
        F::Asphalt => {
            let stone = noise(s.world * 130.0) * far(0.008) + 0.5 * (1.0 - far(0.008));
            k.base *= (0.55 + 0.9 * stone) * (0.75 + 0.5 * broad);
            k.rough = 0.85;
            k.normal = bumpy(s.normal, s.world, 0.008, 0.45, s.px);
        }
        F::Enamel => {
            k.base *= 0.95 + 0.08 * mid;
            k.rough = 0.4;
            k.coat = 1.0;
            k.coat_rough = 0.06 + 0.10 * ramp(0.45, 0.8, broad);
        }
        F::Lacquer => {
            let dust = ramp(0.55, 0.05, s.own.y) * (0.10 + 0.5 * mid) + 0.05 * mid;
            k.base = k.base.lerp(Vec3::new(0.20, 0.17, 0.14), dust * 0.6);
            k.rough = 0.45;
            k.coat = 1.0 - 0.6 * dust;
            k.coat_rough = 0.035 + 0.30 * dust;
        }
        F::OldPaint | F::IronFront => {
            // brush marks and drips under the gloss; chips to older coats and rust
            k.base *= 0.86 + 0.22 * broad;
            k.rough = 0.45;
            k.coat = if c.finish == F::OldPaint { 0.85 } else { 0.25 };
            k.coat_rough = 0.16 + 0.12 * mid;
            k.normal = bumpy(s.normal, s.world * Vec3::new(1.0, 0.35, 1.0), 0.012, 0.09, s.px);
            let chip = ramp(0.755, 0.79, fbm(s.world * 11.0 + 5.0) + 0.10 * noise(s.world * 60.0));
            let low = if c.finish == F::OldPaint { 0.75 } else { 0.35 };
            k.base = k.base.lerp(Vec3::new(0.12, 0.055, 0.03), chip * low);
            k.coat *= 1.0 - chip;
            if c.finish == F::IronFront {
                // rain washes soot down the front
                let streak = fbm(s.world * Vec3::new(5.0, 0.35, 5.0));
                k.base *= 1.0 - 0.38 * ramp(0.45, 0.85, streak) - 0.12 * (1.0 - s.normal.y.max(0.0)) * mid;
            }
        }
        F::Stainless | F::Polished => {
            k.metal = 1.0;
            let brush = noise(Vec3::new(s.own.x * 9.0, s.own.y * 900.0, s.own.z * 900.0) + drift) * far(0.002) + 0.5 * (1.0 - far(0.002));
            k.rough = if c.finish == F::Stainless { 0.27 + 0.12 * broad } else { 0.16 + 0.10 * mid } + 0.05 * brush;
            k.base *= 0.90 + 0.12 * brush;
            if c.finish == F::Stainless {
                // brake dust, thickest low down on the body
                let dust = ramp(0.38, 0.9, broad * 0.8 + mid * 0.3) * 0.35;
                k.base = k.base.lerp(Vec3::new(0.16, 0.12, 0.09), dust);
                k.metal = 1.0 - dust;
                k.rough += 0.3 * dust;
            }
        }
        F::RailHead => {
            k.metal = 1.0;
            k.rough = 0.18;
        }
        F::Rail => {
            // the shapes stand with the running face at the top
            let run = ramp(0.86, 0.97, s.normal.y);
            let r = fbm(s.world * 23.0);
            k.base = (c.color * (0.5 + 1.0 * r)).lerp(Vec3::new(0.55, 0.54, 0.52), run);
            k.metal = run;
            k.rough = 0.9 - 0.68 * run;
        }
        F::Ballast => {
            k.base *= (0.75 + 0.5 * noise(s.world * 150.0)) * (0.7 + 0.6 * broad);
            k.rough = 0.92;
            k.normal = bumpy(s.normal, s.world, 0.006, 0.25, s.px);
        }
        F::Grimy => {
            let dust = ramp(0.35, 0.8, mid * 0.6 + broad * 0.5);
            k.base = k.base.lerp(Vec3::new(0.075, 0.052, 0.036), dust * (0.35 + 0.5 * s.normal.y.max(0.0)));
            k.rough = 0.55 + 0.35 * dust;
            k.normal = bumpy(s.normal, s.world, 0.005, 0.12, s.px);
        }
        F::Rust => {
            let r = fbm(s.world * 23.0);
            k.base = c.color * (0.45 + 1.0 * r);
            k.rough = 0.9;
            k.normal = bumpy(s.normal, s.world, 0.007, 0.3, s.px);
        }
        F::CastIron => {
            k.metal = 0.35;
            k.rough = 0.55;
            k.base *= 0.75 + 0.5 * mid;
            k.normal = bumpy(s.normal, s.world, 0.004, 0.15, s.px);
        }
        F::Rubber => k.rough = 0.75,
        F::Moulded => {
            k.base *= 0.93 + 0.10 * mid;
            k.rough = 0.42;
            k.coat = 0.5;
            k.coat_rough = 0.22;
        }
        F::Speckled => {
            // chips of three tones in a dark sheet, and the dull lane people walk in
            let f = far(0.006);
            let a = noise(s.world * 210.0);
            let b = noise(s.world * 170.0 + 40.0);
            let chip = ramp(0.60, 0.66, a) * f + 0.28 * (1.0 - f);
            let chip2 = ramp(0.68, 0.73, b) * f + 0.12 * (1.0 - f);
            k.base = k.base.lerp(Vec3::new(0.42, 0.38, 0.35), chip * 0.8).lerp(Vec3::new(0.45, 0.17, 0.13), chip2 * 0.5);
            k.base *= 0.72 + 0.4 * broad;
            k.rough = 0.5;
            k.coat = 0.7;
            k.coat_rough = 0.12 + 0.30 * mid;
        }
        F::Glass => {
            k.base = Vec3::new(0.94, 0.97, 0.95) * c.color;
            k.rough = 0.02;
            k.clear = 1.0;
        }
        F::OldGlass => {
            let dust = ramp(0.45, 0.95, broad * 0.7 + fbm(s.world * Vec3::new(3.0, 0.6, 3.0)) * 0.5);
            k.base = Vec3::new(0.86, 0.90, 0.88) * c.color;
            k.rough = 0.05;
            k.clear = 1.0 - 0.10 * dust;
            // rolled glass is never quite flat
            k.normal = bumpy(s.normal, s.world + drift, 0.35, 0.012, s.px);
        }
        F::Lamp => k.glow = c.color,
        F::Wood | F::Creosote | F::Bark => {
            let along = Vec3::new(s.own.x * 2.2, s.own.y * 55.0, s.own.z * 55.0) + drift * 7.0;
            let grain = fbm(along) * far(0.01) + 0.5 * (1.0 - far(0.01));
            k.base *= (0.60 + 0.75 * grain) * (0.85 + 0.3 * own);
            k.rough = if c.finish == F::Wood { 0.5 } else { 0.9 };
            if c.finish == F::Wood {
                k.coat = 0.45;
                k.coat_rough = 0.25;
            }
            k.normal = bumpy(s.normal, s.world, 0.010, 0.10, s.px);
        }
        F::Granite | F::Bluestone => {
            let f = far(0.004);
            let speck = noise(s.world * 330.0) * f + 0.5 * (1.0 - f);
            let salt = if c.finish == F::Granite { 0.7 } else { 0.25 };
            k.base *= (1.0 - salt * 0.5 + salt * speck) * (0.78 + 0.34 * own) * (0.80 + 0.35 * broad);
            k.rough = 0.68 - 0.2 * ramp(0.4, 0.8, mid);
            k.normal = bumpy(s.normal, s.world, 0.014, 0.20, s.px);
        }
        F::Brick => {
            k.base *= 0.66 + 0.62 * own;
            k.base = k.base.lerp(Vec3::splat(k.base.element_sum() / 3.0) * 0.6, 0.45 * ramp(0.55, 0.95, other));
            let soot = ramp(0.4, 0.9, fbm(s.world * Vec3::new(0.8, 0.25, 0.8))) * 0.4;
            k.base *= (1.0 - soot) * (0.80 + 0.4 * noise(s.world * 60.0));
            k.rough = 0.92;
            k.normal = bumpy(s.normal, s.world, 0.007, 0.25, s.px);
        }
        F::Brickwork => {
            let u = if s.normal.z.abs() > s.normal.x.abs() { s.world.x } else { s.world.z };
            let row = (s.world.y / 0.067).floor();
            let q = u / 0.213 + 0.5 * (row.rem_euclid(2.0));
            let (cu, cv) = (q.fract().abs() * 0.213, (s.world.y / 0.067 - row) * 0.067);
            let id = Vec3::new(q.floor() * 0.617 + own * 50.0, row * 0.731, 0.5);
            let near = far(0.05);
            let joint = (1.0 - ramp(0.004, 0.007, cu.min(0.213 - cu).min(cv).min(0.067 - cv)) * near.max(0.0)) * near + 0.18 * (1.0 - near);
            let soot = ramp(0.35, 0.9, fbm(s.world * Vec3::new(0.7, 0.18, 0.7))) * 0.5;
            // rows of slightly different kilns and years, patches laid again, rain marks from the coping
            let years = fbm(Vec3::new(u * 0.22 + own * 90.0, s.world.y * 0.35, 3.0));
            let rows = noise(Vec3::new(own * 70.0, s.world.y * 2.3, u * 0.08));
            k.base *= (0.42 + 0.62 * (noise(id * 7.3) * near + 0.5 * (1.0 - near))) * (0.62 + 0.55 * years + 0.25 * rows) * (1.0 - soot);
            k.base = k.base.lerp(Vec3::new(0.22, 0.20, 0.175), joint * 0.8);
            k.base *= 1.0 - 0.30 * ramp(0.50, 0.85, fbm(Vec3::new(u * 2.6, s.world.y * 0.10, own * 40.0)));
            k.rough = 0.93;
            k.normal = bumpy(s.normal, s.world, 0.007, 0.25, s.px);
        }
        F::Print => {
            k.rough = 0.35;
            k.coat = 0.5;
            k.coat_rough = 0.12;
        }
        F::Plaster => {
            let peel = ramp(0.70, 0.76, fbm(s.world * 1.7) + 0.1 * noise(s.world * 25.0));
            k.base *= 0.80 + 0.25 * broad;
            k.base = k.base.lerp(Vec3::new(0.30, 0.26, 0.21), peel * 0.6);
            k.rough = 0.8;
        }
        F::Cloth => {
            k.base *= 0.85 + 0.3 * mid;
            k.rough = 0.95;
        }
        F::Leaf => {
            k.base *= 0.75 + 0.5 * noise(s.world * 14.0);
            k.rough = 0.45;
            k.through = 0.45;
        }
        F::Earth => {
            k.base *= 0.5 + 0.9 * mid;
            k.rough = 0.95;
        }
        F::Faience => {
            // the glaze lies thinner on the arrises and pooled a little unevenly in the kiln
            k.base *= 0.86 + 0.20 * own;
            k.base = k.base.lerp(k.base * Vec3::new(1.0, 0.93, 0.78), other * 0.55);
            k.base *= 0.95 + 0.10 * mid;
            k.rough = 0.42;
            k.coat = 1.0;
            k.coat_rough = 0.045 + 0.05 * mid;
            k.normal = bumpy(s.normal, s.world + drift, 0.05, 0.030, s.px);
        }
        F::Marble => {
            let warp = Vec3::new(fbm(s.world * 3.1 + drift), fbm(s.world * 3.1 + 17.0), fbm(s.world * 3.1 + 5.0)) * 1.5;
            let vein = (fbm(s.world * 2.3 + warp + drift) - 0.5).abs();
            let hair = (fbm(s.world * 7.0 + warp * 2.0 + drift) - 0.5).abs();
            k.base *= 0.90 + 0.16 * broad;
            k.base = k.base.lerp(k.base * k.base * 0.55, 0.75 * ramp(0.035, 0.0, vein) + 0.40 * ramp(0.03, 0.0, hair) * far(0.01));
            k.rough = 0.5;
            k.coat = 0.85;
            k.coat_rough = 0.10 + 0.06 * mid;
        }
        F::Brass => {
            // rubbed bright where the cloth reaches, brown in the hollows
            k.metal = 1.0;
            let dull = ramp(0.42, 0.85, mid * 0.7 + broad * 0.4);
            k.base = k.base.lerp(k.base * Vec3::new(0.62, 0.50, 0.40), dull * 0.6);
            k.rough = 0.20 + 0.16 * dull;
        }
        F::Gilt => {
            k.metal = 1.0;
            k.base *= 0.80 + 0.28 * (noise(s.world * 47.0) * far(0.02) + 0.5 * (1.0 - far(0.02)));
            k.rough = 0.30;
            k.coat = 0.5;
            k.coat_rough = 0.10;
            k.normal = bumpy(s.normal, s.world, 0.011, 0.16, s.px);
        }
        F::Varnish | F::VarnishUp => {
            let q = if c.finish == F::Varnish { s.own } else { Vec3::new(s.own.y, s.own.x, s.own.z) } + drift * 3.0;
            // figure across the board, pores along it
            let flame = fbm(Vec3::new(q.x * 0.9, q.y * 9.0, q.z * 9.0) + fbm(q * Vec3::new(1.4, 5.0, 5.0)) * 1.6);
            let pore = noise(Vec3::new(q.x * 34.0, q.y * 760.0, q.z * 760.0)) * far(0.003) + 0.5 * (1.0 - far(0.003));
            let ribbon = noise(Vec3::new(q.x * 6.0, q.y * 48.0, q.z * 48.0));
            k.base *= (0.52 + 0.72 * flame + 0.22 * ribbon) * (0.84 + 0.30 * pore) * (0.88 + 0.24 * own);
            k.rough = 0.42;
            k.coat = 0.95;
            k.coat_rough = 0.055 + 0.05 * broad;
            k.normal = bumpy(s.normal, s.world, 0.03, 0.022, s.px);
        }
        F::Cane => {
            // strips over two, under one, in both directions
            let a = s.normal.abs();
            let (u, w) = if a.y > a.x.max(a.z) { (s.own.x, s.own.z) } else if a.x > a.z { (s.own.y, s.own.z) } else { (s.own.x, s.own.y) };
            let (p, q) = (u / 0.0068, w / 0.0068);
            let (i, j) = (p.floor(), q.floor());
            let over = (i + j).rem_euclid(3.0) < 1.5;
            let (across, along, id) = if over { (q - j, p - i, j) } else { (p - i, q - j, i + 91.0) };
            let f = far(0.0068);
            let round = 1.0 - (across * 2.0 - 1.0).powi(2);
            let dip = 1.0 - (along * 2.0 - 1.0).powi(4) * 0.5;
            k.base *= (0.35 + 0.80 * round.max(0.0).sqrt() * dip) * f + 0.93 * (1.0 - f);
            k.base *= 0.84 + 0.30 * noise(Vec3::new(id * 7.31, (if over { p } else { q }) * 0.13, 2.0)) + 0.06 * mid;
            let lean = (across * 2.0 - 1.0) * 0.55 * f;
            let (tu, tw) = if a.y > a.x.max(a.z) { (Vec3::X, Vec3::Z) } else if a.x > a.z { (Vec3::Y, Vec3::Z) } else { (Vec3::X, Vec3::Y) };
            k.normal = (s.normal + if over { tw } else { tu } * lean).normalize_or(s.normal);
            k.rough = 0.45;
            k.coat = 0.6;
            k.coat_rough = 0.16;
        }
        F::Leather => {
            k.base *= 0.75 + 0.4 * mid;
            k.rough = 0.5;
            k.coat = 0.35;
            k.coat_rough = 0.28;
            k.normal = bumpy(s.normal, s.world, 0.0022, 0.25, s.px);
        }
        F::Jewel => {
            // drapery and streaks in the pot metal; the light comes from behind
            let q = s.world + drift;
            let streak = fbm(q * Vec3::new(9.0, 9.0, 26.0) + fbm(q * 5.0) * 2.5);
            k.glow = c.color * (0.42 + 1.15 * streak) * (0.72 + 0.56 * own);
        }
    }
    k.base = k.base.clamp(Vec3::ZERO, Vec3::splat(0.96));
    k
}
