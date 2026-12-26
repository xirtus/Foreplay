// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What the skin of an animal is made of, up close: the tiny teeth of a shark,
//! fish scales, the barbs of a feather, the scutes on a bird's foot.
//!
//! [`touch`] tells how one spot looks, and [`Touch::light`] what it does with a
//! light. [`SKIN_WGSL`] has the same sums for a shader (`pelt_touch`,
//! `pelt_light`), so a portrait and a game show the same animal.
//!
//! A shark's skin is a pile, like velvet or a carpet. Its teeth lie towards the
//! tail like roof tiles, each with a few ridges along it. Seen from ahead it
//! shows their smooth crowns; seen from behind, the dark under their edges.
//! The ridges draw a shine out sideways, round the body. That much is there at
//! any distance; the teeth themselves fade once a pixel is wider than they are.

use bevy_math::{IVec3, Vec2, Vec3, vec2, vec3};

/// The sums of this module for a shader.
pub const SKIN_WGSL: &str = include_str!("../shaders/skin.wgsl");

/// What covers the skin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Cover {
    /// Smooth and wet, with faint ridges and old scratches: whales, dolphins.
    Wet = 0,
    /// Small scales, about 4 mm: a salmon.
    FineScales = 1,
    /// The teeth of a shark's or a ray's skin.
    Denticles = 2,
    /// Feathers: barbs that leave the shaft aslant.
    Barbs = 3,
    /// The fine pebbles on the scutes, toes and webs of a bird's foot.
    Scutes = 4,
    /// Leathery folds: a turtle's neck and flippers.
    Leather = 5,
    /// Bare pebbled skin: paws and noses.
    Paw = 6,
    /// Large scales, about 6 mm: a garibaldi.
    Scales = 7,
    /// Smooth horn with fine streaks along it: bills and claws.
    Horn = 8,
    /// The skin between the locks of a coat ([`crate::fur`]): hairs combed flat, side by side.
    Fur = 9,
    /// The thick loose hide of a wolf eel: pale, with an ink of dark squiggles and spots all over it.
    Mottled = 10,
    /// Bare hide under slime: a moray. Pebbled like fine leather, crimped, with specks.
    Slime = 11,
    /// Loose, dull hide without scales: an anglerfish. Pale threads and small pits along it, hardly any shine.
    Velvet = 12,
}

/// Where on the animal, at rest.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    /// In metres, so that scales keep their true size.
    pub p: Vec3,
    pub n: Vec3,
    /// Which way the skin lies: to the tail, or to the tip of a feather.
    pub grain: Vec3,
    /// How much skin a pixel covers, in metres.
    pub px: f32,
}

/// How a spot looks.
#[derive(Clone, Copy, Debug)]
pub struct Touch {
    /// The skin with its small shapes.
    pub n: Vec3,
    /// To multiply the colour with.
    pub shade: f32,
    /// How far to go to a pale scar, 0 to 1.
    pub scar: f32,
    /// What it mirrors, looked at straight on.
    pub gloss: f32,
    /// How rough a shine is along the lie and across it.
    pub rough: Vec2,
    /// The lie of the skin, square to `n`.
    pub lie: Vec3,
    /// How much darker it is against the lie, and lighter along it.
    pub nap: f32,
}

fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hash(c: IVec3, k: u32) -> f32 {
    let mut h = (c.x as u32).wrapping_mul(0x8DA6_B343)
        ^ (c.y as u32).wrapping_mul(0xD816_3841)
        ^ (c.z as u32).wrapping_mul(0xCB1A_B31F)
        ^ k.wrapping_mul(0x9E37_79B1);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    ((h ^ (h >> 15)) >> 8) as f32 / 16_777_216.0
}

fn noise(p: Vec3) -> f32 {
    let i = p.floor();
    let c = i.as_ivec3();
    let t = p - i;
    let t = t * t * (3.0 - 2.0 * t);
    let mut o = 0.0;
    for k in 0..8 {
        let d = IVec3::new(k & 1, (k >> 1) & 1, k >> 2);
        let w = Vec3::ONE - t + d.as_vec3() * (2.0 * t - 1.0);
        o += hash(c + d, 7) * w.x * w.y * w.z;
    }
    o
}

fn step(x: f32, edge: f32) -> f32 {
    f32::from(u8::from(x >= edge))
}

/// Tiles that lie over each other along `g`, a unit apart: the slope of the
/// one on top across and along the lie, how open it is, and its luck.
fn tiles(q: Vec3, n: Vec3, g: Vec3, wild: f32, ridges: f32) -> [f32; 4] {
    let b = n.cross(g);
    let c = q.floor().as_ivec3();
    let mut best = -1.0;
    let mut out = [0.0, 0.0, 0.45, 0.5];
    for k in 0..27 {
        let i = c + IVec3::new(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
        let stray = vec3(hash(i, 1), hash(i, 2), hash(i, 3)) - 0.5;
        let d = q - (i.as_vec3() + 0.5 + stray * wild);
        let (u, v, z) = (d.dot(b) / 0.68, d.dot(g) / 0.90, d.dot(n));
        let r2 = u * u + v * v;
        if r2 > 1.0 || z.abs() > 0.9 {
            continue;
        }
        let h = 0.50 * v - 0.30 * r2 * r2 - 0.35 * z.abs();
        if h > best {
            best = h;
            let luck = hash(i, 4);
            let rib = ridges * (u * 9.4).sin() * (1.0 - r2);
            out = [
                -1.1 * r2 * u + rib + 0.30 * (luck - 0.5),
                0.42 - 0.9 * r2 * v,
                0.55 + 0.45 * ease(-0.75, -0.10, h),
                luck,
            ];
        }
    }
    out
}

/// Cobbles a unit apart: which way their edge falls, how open, and their luck.
fn cobbles(q: Vec3, soft: f32) -> (Vec3, f32, f32) {
    let c = q.floor().as_ivec3();
    let (mut a, mut b) = ((9.0, Vec3::ZERO), (9.0, Vec3::ZERO));
    let mut luck = 0.5;
    for k in 0..27 {
        let i = c + IVec3::new(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
        let stray = vec3(hash(i, 1), hash(i, 2), hash(i, 3)) - 0.5;
        let d = q - (i.as_vec3() + 0.5 + stray * 0.8);
        let r = d.length();
        if r < a.0 {
            b = a;
            a = (r, d);
            luck = hash(i, 4);
        } else if r < b.0 {
            b = (r, d);
        }
    }
    let gap = b.0 - a.0;
    let fall = a.1 / a.0.max(1e-4) - b.1 / b.0.max(1e-4);
    let edge = 1.0 - ease(0.0, soft, gap);
    (fall * edge, 1.0 - 0.55 * edge, luck)
}

/// Fine lines, `waves` to a unit: how they slope along `across`.
fn lines(q: Vec3, across: Vec3, waves: f32) -> f32 {
    let c = q.floor().as_ivec3();
    let mut o = 0.0;
    for k in 0..27 {
        let i = c + IVec3::new(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
        let stray = vec3(hash(i, 1), hash(i, 2), hash(i, 3));
        let d = q - (i.as_vec3() + stray);
        let r2 = d.length_squared();
        if r2 < 1.0 {
            o += (d.dot(across) * waves * std::f32::consts::TAU).sin() * (1.0 - r2) * (1.0 - r2);
        }
    }
    o
}

/// Old scratches, one or none to a unit: how much of one is here.
fn scratches(q: Vec3, n: Vec3, g: Vec3, often: f32, wide: f32, px: f32) -> f32 {
    let b = n.cross(g);
    let c = q.floor().as_ivec3();
    let mut o: f32 = 0.0;
    for k in 0..27 {
        let i = c + IVec3::new(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
        if hash(i, 5) > often {
            continue;
        }
        let d = q - (i.as_vec3() + vec3(hash(i, 1), hash(i, 2), hash(i, 3)));
        let turn = (hash(i, 6) - 0.5) * 2.4;
        let (x, y) = (d.dot(b), d.dot(g));
        let (s, c) = turn.sin_cos();
        let (u, v) = (c * x + s * y, c * y - s * x);
        let bent = u + 0.12 * v * v;
        let w = wide * (0.5 + hash(i, 8)) * (1.0 - 1.3 * v * v).max(0.0);
        let near = 1.0 - ease(0.4, 1.0, bent.abs() / w.max(px).max(1e-6));
        o = o.max(near * (w / px.max(w).max(1e-6)) * ease(0.8, 0.5, d.dot(n).abs()));
    }
    o
}

/// Spots strewn about, one to a unit: how far off the nearest is, and its luck.
fn strewn(q: Vec3) -> [f32; 2] {
    let c = q.floor().as_ivec3();
    let mut best = [9.0, 0.0];
    for k in 0..27 {
        let i = c + IVec3::new(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
        let stray = vec3(hash(i, 1), hash(i, 2), hash(i, 3)) - 0.5;
        let r = q.distance(i.as_vec3() + 0.5 + stray * 0.8);
        if r < best[0] {
            best = [r, hash(i, 4)];
        }
    }
    best
}

/// How the skin looks at a spot.
#[must_use]
pub fn touch(cover: Cover, s: &Spot) -> Touch {
    let n = s.n;
    let lie = (s.grain - n * s.grain.dot(n)).normalize_or(n.any_orthonormal_vector());
    let b = n.cross(lie);
    let blotch = noise(s.p * 9.0) * 0.6 + noise(s.p * 37.0) * 0.4 - 0.5;
    let mut o = Touch {
        n,
        shade: 1.0 + 0.16 * blotch,
        scar: 0.0,
        gloss: 0.03,
        rough: vec2(0.4, 0.4),
        lie,
        nap: 0.0,
    };
    // How well shapes of this size are seen.
    let seen = |size: f32| 1.0 - ease(0.22, 0.75, s.px / size);
    match cover {
        Cover::Wet => {
            o.gloss = 0.034;
            o.rough = vec2(0.24, 0.27);
            let k = seen(0.0016);
            if k > 0.0 {
                o.n = (n - lie * (0.030 * k * lines(s.p / 0.006, lie, 4.0))).normalize();
            }
            if s.px < 0.012 {
                o.scar = 0.45 * scratches(s.p / 0.16, n, lie, 0.10, 0.006, s.px / 0.16);
            }
        }
        Cover::Horn => {
            o.gloss = 0.045;
            o.rough = vec2(0.26, 0.32);
            let k = seen(0.0005);
            if k > 0.0 {
                let t = lines(s.p / 0.0016, b, 3.5);
                o.n = (n - b * (0.045 * k * t)).normalize();
                o.shade *= 1.0 + 0.05 * k * t;
            }
        }
        Cover::Fur => {
            o.gloss = 0.040;
            o.rough = vec2(0.30, 0.70);
            // tufts of a few millimetres, each over the root of the next, three times as long as wide
            let k = seen(0.0034);
            if k > 0.0 {
                let t = tiles((s.p - lie * (0.67 * s.p.dot(lie))) / 0.0034, n, lie, 0.9, 0.25);
                o.n = (o.n - b * (0.30 * k * t[0]) - lie * (0.22 * k * t[1])).normalize();
                o.shade *= 1.0 + 0.8 * k * (t[2] * (0.90 + 0.2 * t[3]) - 0.93);
            }
            for (size, waves, deep) in [(0.016, 5.0, 0.12), (0.0021, 4.0, 0.22)] {
                let k = seen(size / waves * 1.4);
                if k > 0.0 {
                    let t = lines(s.p / size, b, waves);
                    o.n = (o.n - b * (deep * k * t)).normalize();
                    o.shade *= 1.0 + 0.5 * deep * k * t;
                }
            }
        }
        Cover::Mottled => {
            o.gloss = 0.030;
            o.rough = vec2(0.40, 0.44);
            // Squiggles a few millimetres wide, with ragged edges.
            let q = s.p / 0.0030;
            let w = q + 1.3 * vec3(noise(q * 0.7), noise(q * 0.7 + 7.0), noise(q * 0.7 + 13.0));
            let a = 0.48 * noise(w) + 0.32 * noise(w * 2.1 + 3.0) + 0.20 * noise(w * 4.9 + 9.0);
            // Thicker here and thinner there.
            let much = 0.34 * (noise(s.p * 62.0) - 0.5);
            let k = seen(0.0030);
            let soft = 0.060 + 0.25 * (s.px / 0.0030).min(1.0);
            let mut ink = 0.46 + much + k * (0.94 * ease(0.5 - soft, 0.5 + soft, a + 0.35 * much) - 0.46 - much);
            // Spots among them, few of them large.
            let [d, luck] = strewn(s.p / 0.0125);
            let r = 0.12 + 0.26 * luck * luck;
            ink = ink.max(seen(0.007) * (1.0 - ease(r - 0.05, r + 0.05, d + 0.5 * (a - 0.5))));
            // On the back large ones, each in a pale ring.
            let [d, luck] = strewn(s.p / 0.046 + 5.0);
            let high = ease(0.05, 0.35, n.y) * ease(0.35, 0.40, luck) * seen(0.03);
            let d = d + 0.25 * (a - 0.5);
            let r = 0.15 + 0.12 * luck;
            ink *= 1.0 - high * 0.75 * (1.0 - ease(r + 0.06, r + 0.11, d));
            ink = ink.max(high * (1.0 - ease(r - 0.02, r + 0.03, d)));
            // Blotches where it lies thin show the hide through it.
            o.shade *= 1.0 - (0.74 + 0.36 * noise(s.p * 260.0)).min(0.95) * ink;
            let k = seen(0.0016);
            if k > 0.0 {
                let t = lines(s.p / 0.0050, b, 3.0);
                o.n = (n - b * (0.13 * k * t)).normalize();
                o.shade *= 1.0 - 0.16 * k * ease(0.3, 1.2, -t);
            }
            let k = seen(0.0011);
            if k > 0.0 {
                let (fall, open, _) = cobbles(s.p / 0.0011, 0.5);
                o.n = (o.n - (fall - n * fall.dot(n)) * (0.13 * k)).normalize();
                o.shade *= 1.0 + 0.4 * k * (open - 0.80);
            }
        }
        Cover::Slime => {
            o.gloss = 0.032;
            o.rough = vec2(0.36, 0.42);
            // Clouds, and a net of darker grains.
            let q = s.p / 0.0050;
            let w = q + 0.9 * vec3(noise(q * 0.7), noise(q * 0.7 + 7.0), noise(q * 0.7 + 13.0));
            let a = 0.6 * noise(w) + 0.4 * noise(w * 2.3 + 3.0);
            o.shade *= 1.0 + 0.9 * (noise(s.p * 55.0) - 0.5) + 0.9 * seen(0.004) * (a - 0.5);
            // Crimped across, creased along.
            let k = seen(0.0034);
            if k > 0.0 {
                let t = lines(s.p / 0.0095, lie, 2.6);
                let u = lines(s.p / 0.0130, b, 3.0);
                o.n = (n - (lie * (0.17 * t) + b * (0.22 * u)) * k).normalize();
                o.shade *= 1.0 - k * (0.20 * ease(0.2, 1.2, -t) + 0.30 * ease(0.4, 1.3, -u));
            }
            let k = seen(0.00075);
            if k > 0.0 {
                let (fall, open, luck) = cobbles(s.p / 0.00075, 0.6);
                o.n = (o.n - (fall - n * fall.dot(n)) * (0.16 * k)).normalize();
                o.shade *= 1.0 + 0.40 * k * (open * (0.80 + 0.40 * luck) - 0.80);
            }
            let [d, luck] = strewn(s.p / 0.0085);
            o.shade *= 1.0 + 1.1 * seen(0.0014) * step(luck, 0.70) * (1.0 - ease(0.05, 0.10, d));
        }
        Cover::Velvet => {
            o.gloss = 0.020;
            o.rough = vec2(0.66, 0.78);
            o.nap = 0.05;
            // Clouds a centimetre wide, a little torn.
            let q = s.p / 0.0095;
            let q = q + 0.9 * vec3(noise(q * 1.7), noise(q * 1.7 + 7.0), noise(q * 1.7 + 13.0));
            o.shade *= 1.0 + (0.65 * noise(q) + 0.35 * noise(q * 2.7 + 3.0) - 0.5);
            // Everything finer is drawn out along the lie, and wavers.
            let sway = vec3(noise(s.p * 210.0), noise(s.p * 210.0 + 7.0), noise(s.p * 210.0 + 13.0));
            let q = s.p - lie * (0.60 * s.p.dot(lie)) + 0.0013 * sway;
            // Where the threads lie close, and where the dark hide shows.
            let close = noise(s.p * 330.0 + 21.0);
            let k = seen(0.0012);
            if k > 0.0 {
                let a = 0.6 * noise(q / 0.00060) + 0.4 * noise(q / 0.00028 + 3.0);
                let fold = lines(q / 0.0030, b, 2.2);
                o.n = (n - b * (0.08 * k * fold)).normalize();
                o.shade *= 1.0 + k * (0.75 * (a - 0.5) - 0.06 * ease(0.2, 1.2, -fold));
            }
            let k = seen(0.00055);
            if k > 0.0 {
                // A thread runs where the noise is near its middle, so it is long and thin.
                let a = 0.7 * noise(q / 0.00052 + 5.0) + 0.3 * noise(q / 0.00019 + 11.0);
                let thread = (1.0 - ease(0.0, 0.12, (a - 0.5).abs())) * ease(0.25, 0.80, close);
                o.shade *= 1.0 + k * (0.48 * thread - 0.10);
                // The threads are a little wet.
                o.gloss += 0.025 * k * thread;
            }
            let k = seen(0.00030);
            if k > 0.0 {
                let a = 0.5 * noise(s.p / 0.00016) + 0.5 * noise(s.p / 0.00008 + 9.0);
                o.shade *= 1.0 + 1.1 * k * (a - 0.5);
            }
        }
        Cover::Denticles => {
            o.gloss = 0.030;
            o.rough = vec2(0.36, 0.56);
            o.nap = 0.20;
            // Crowns look a little ahead.
            o.n = (n - lie * 0.10).normalize();
            let size = 0.00030;
            let k = seen(size);
            if k > 0.0 {
                let t = tiles(s.p / size, n, lie, 0.7, 0.55);
                o.n = (n - b * (0.55 * k * t[0]) - lie * (0.10 + k * (0.55 * t[1] - 0.10))).normalize();
                o.shade *= 1.0 + k * (t[2] * (0.92 + 0.16 * t[3]) - 0.93);
                o.rough = o.rough.lerp(vec2(0.24, 0.30), k);
            } else {
                // Grain that is left when the teeth are too small to see.
                let k = seen(0.0032);
                if k > 0.0 {
                    o.shade *= 1.0 + 0.10 * k * (noise(s.p * 1300.0) - 0.5);
                }
            }
            if s.px < 0.012 {
                o.scar = 0.34 * scratches(s.p / 0.13, n, lie, 0.09, 0.007, s.px / 0.13);
            }
        }
        Cover::FineScales | Cover::Scales => {
            // the large scales of a reef fish are full of colour, the small ones mirrors
            let (size, gloss, own) = if cover == Cover::Scales { (0.0062, 0.036, 0.3) } else { (0.0036, 0.085, 0.8) };
            o.gloss = gloss;
            o.rough = vec2(0.34, 0.40);
            o.n = (n - lie * 0.05).normalize();
            let k = seen(size);
            if k > 0.0 {
                let t = tiles(s.p / size, n, lie, 0.35, 0.0);
                o.n = (n - (b * t[0] + lie * t[1]) * (0.15 * k)).normalize();
                o.shade *= 1.0 + k * (t[2] * (0.90 + 0.20 * t[3]) - 0.93);
                // Mirrors of guanine, each turned its own way.
                o.gloss *= 1.0 + k * own * (t[3] - 0.4);
                o.rough = o.rough.lerp(vec2(0.24, 0.27), k);
            }
        }
        Cover::Barbs => {
            o.gloss = 0.022;
            o.rough = vec2(0.55, 0.42);
            o.nap = 0.06;
            let k = seen(0.0011);
            if k > 0.0 {
                // Both vanes of a feather: barbs run out to either side.
                let side = if noise(s.p * 70.0) > 0.5 { 0.55 } else { -0.55 };
                let w = (b + lie * side).normalize();
                let t = lines(s.p / 0.005, w, 5.5);
                o.n = (n - w * (0.17 * k * t)).normalize();
                o.shade *= 1.0 + 0.10 * k * t;
            }
        }
        Cover::Scutes | Cover::Leather | Cover::Paw => {
            let (size, soft, deep) = match cover {
                Cover::Scutes => (0.0007, 0.30, 0.22),
                Cover::Leather => (0.0050, 0.30, 0.34),
                _ => (0.0013, 0.42, 0.34),
            };
            o.gloss = if cover == Cover::Leather { 0.040 } else { 0.034 };
            // The skin of a foot is dull: no bright line where a toe turns away.
            o.rough = if cover == Cover::Scutes { vec2(0.52, 0.52) } else { vec2(0.36, 0.40) };
            let k = seen(size);
            if k > 0.0 {
                let (fall, open, luck) = cobbles(s.p / size, soft);
                let fall = fall - n * fall.dot(n);
                o.n = (n - fall * (deep * k)).normalize();
                let dark = if cover == Cover::Leather { 0.55 } else { 1.0 };
                o.shade *= 1.0 + dark * k * (open * (0.92 + 0.16 * luck) - 0.95);
            }
            // Creases on every one of them.
            let k = seen(size * 0.18);
            if k > 0.0 {
                let t = lines(s.p / (size * 0.5), b, 2.6);
                o.n = (o.n - b * (0.09 * k * t)).normalize();
            }
        }
    }
    o
}

impl Touch {
    /// What the spot does with light from `l` towards an eye at `v`: how much
    /// of its plain light to keep (about 1), and how much it mirrors, with the
    /// slant of the light already in it.
    #[must_use]
    pub fn light(&self, l: Vec3, v: Vec3) -> Vec2 {
        let along = -(v.dot(self.lie) + 0.5 * l.dot(self.lie));
        let plain = (1.0 + self.nap * along).max(0.3);
        let (nl, nv) = (self.n.dot(l), self.n.dot(v).max(0.02));
        if nl <= 0.0 {
            return vec2(plain, 0.0);
        }
        let h = (l + v).normalize_or(self.n);
        let t = (self.lie - self.n * self.lie.dot(self.n)).normalize_or(self.lie);
        let b = self.n.cross(t);
        let a = self.rough * self.rough;
        let (x, y, z) = (h.dot(t) / a.x, h.dot(b) / a.y, h.dot(self.n));
        let d = x * x + y * y + z * z;
        let d = 1.0 / (std::f32::consts::PI * a.x * a.y * d * d);
        let edge = (1.0 - self.rough.x - self.gloss).max(0.0);
        let f = self.gloss + edge * (1.0 - h.dot(v).clamp(0.0, 1.0)).powi(5);
        // Smith's shadowing, short form.
        let r = 0.5 * (a.x + a.y);
        let g = 0.5 / (nl * (nv * (1.0 - r) + r) + nv * (nl * (1.0 - r) + r));
        vec2(plain, d * g * f * nl)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Cover; 13] = [
        Cover::Wet,
        Cover::FineScales,
        Cover::Denticles,
        Cover::Barbs,
        Cover::Scutes,
        Cover::Leather,
        Cover::Paw,
        Cover::Fur,
        Cover::Scales,
        Cover::Horn,
        Cover::Mottled,
        Cover::Slime,
        Cover::Velvet,
    ];

    fn spot(k: usize, px: f32) -> Spot {
        let f = k as f32;
        let n = vec3((f * 0.7).sin(), (f * 1.1).cos(), 0.3).normalize();
        Spot { p: vec3(0.2 + f * 0.0011, 0.4 - f * 0.0007, f * 0.0023), n, grain: Vec3::NEG_Z, px }
    }

    #[test]
    fn the_shader_is_valid() {
        let m = naga::front::wgsl::parse_str(SKIN_WGSL).unwrap_or_else(|e| panic!("{}", e.emit_to_string(SKIN_WGSL)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&m).unwrap();
    }

    #[test]
    fn every_cover_is_sane_at_every_distance() {
        for c in ALL {
            for px in [0.00002, 0.0002, 0.002, 0.02, 0.2] {
                for k in 0..200 {
                    let s = spot(k, px);
                    let t = touch(c, &s);
                    assert!(t.n.is_normalized() && t.n.dot(s.n) > 0.2, "{c:?} {px} {}", t.n.dot(s.n));
                    // what has a pattern of its own is darker in it, and has bright specks
                    let most = if matches!(c, Cover::Mottled | Cover::Slime | Cover::Velvet) { 0.04..3.5 } else { 0.3..1.4 };
                    assert!(most.contains(&t.shade), "{c:?} {px} {}", t.shade);
                    assert!((0.0..=1.0).contains(&t.scar));
                    let got = t.light(vec3(0.3, 0.9, 0.1).normalize(), s.n);
                    assert!(got.is_finite() && got.min_element() >= 0.0);
                }
            }
        }
    }

    #[test]
    fn shark_skin_is_darker_against_the_lie() {
        let s = Spot { p: Vec3::ONE, n: Vec3::Y, grain: Vec3::NEG_Z, px: 0.01 };
        let t = touch(Cover::Denticles, &s);
        let from = |z: f32| t.light(Vec3::Y, vec3(0.0, 1.0, z).normalize()).x;
        assert!(from(1.5) > 1.2 * from(-1.5), "{} {}", from(1.5), from(-1.5));
        // Its shine is drawn out round the body, not along it.
        let shine = |l: Vec3| t.light(l.normalize(), t.n).y;
        assert!(shine(t.n + 0.9 * Vec3::X) > 1.3 * shine(t.n + 0.9 * t.lie));
    }
}
