//! Wardrobe, hair and footwear as distance fields over the body, plus the
//! colour palettes. Garments are offset shells of the smoothed body with
//! sculpted folds (elbow/knee bunching, drape, hems, cuffs, collars), clipped
//! to the region they cover; hair is a clumped shell over the cranium cut at
//! a natural hairline.

use super::body::{BodyField, HEAD_C};
use super::rig::{self, arm_dir};
use super::sdf::*;
use bevy_math::{Vec2, Vec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Top {
    None,
    /// Technical zip jacket with stand collar, raglan accent stripes, rib cuffs.
    Jacket,
    TShirt,
    Tank,
    /// Long-sleeve shirt, sleeves rolled to mid forearm, open collar.
    Shirt,
    /// Full wetsuit (covers legs too).
    Wetsuit,
    /// Sleeveless summer dress (covers to the knee).
    Dress,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bottom {
    None,
    Trousers,
    Shorts,
    SwimShorts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shoes {
    Sneakers,
    Boots,
    Sandals,
    Barefoot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hair {
    Bald,
    Buzz,
    /// Short sides, textured swept-back top.
    Textured,
    /// Shoulder length, loose waves.
    Long,
    /// Hair gathered into a bun.
    Bun,
    Curly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Beard {
    None,
    Stubble,
    Short,
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hat {
    None,
    Cap,
    SunHat,
    Beanie,
}

/// Everything that dresses a body. Colours are sRGB hex.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub skin: u32,
    pub hair_color: u32,
    pub eye_color: u32,
    pub hair: Hair,
    pub beard: Beard,
    pub hat: Hat,
    pub hat_color: u32,
    pub top: Top,
    pub top_color: u32,
    pub accent: u32,
    pub bottom: Bottom,
    pub bottom_color: u32,
    pub shoes: Shoes,
    pub shoe_color: u32,
}

impl Look {
    /// Andreas Xirtus wardrobe: charcoal technical jacket with ember-red accents,
    /// dark slim trousers, sneakers (Mirrors `WardrobeLook::andreas_graphene_default`
    /// (foreplay-assets/src/mannequins.rs): skin #e0ac85, hair #241d19, top #20262e,
    /// accent #e04a2a, bottom #1b2028).
    pub fn andreas() -> Self {
        Self {
            skin: 0xe0ac85,
            hair_color: 0x241d19,
            eye_color: 0x4a2e1c,
            hair: Hair::Textured,
            beard: Beard::Short,
            hat: Hat::None,
            hat_color: 0x333333,
            top: Top::Jacket,
            top_color: 0x20262e,
            accent: 0xe04a2a,
            bottom: Bottom::Trousers,
            bottom_color: 0x1b2028,
            shoes: Shoes::Sneakers,
            shoe_color: 0x2a2f36,
        }
    }
}

/// sRGB hex to linear RGB.
pub fn lin(hex: u32) -> Vec3 {
    let c = |v: u32| {
        let s = v as f32 / 255.0;
        if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
    };
    Vec3::new(c((hex >> 16) & 255), c((hex >> 8) & 255), c(hex & 255))
}

// ------------------------------------------------------------ coverage

/// Arm parameter: distance along the arm axis from the shoulder joint (m, reference).
pub fn arm_t(bf: &BodyField, p: Vec3, side: f32) -> f32 {
    let ua = if side > 0.0 { rig::L_UARM } else { rig::R_UARM };
    (p - bf.j[ua]).dot(arm_dir(side))
}

/// Arm length shoulder -> wrist (reference).
pub fn arm_len(bf: &BodyField, side: f32) -> f32 {
    let (ua, ha) = if side > 0.0 { (rig::L_UARM, rig::L_HAND) } else { (rig::R_UARM, rig::R_HAND) };
    (bf.j[ha] - bf.j[ua]).length()
}

/// Region (negative inside) of a sleeve from the shoulder to `t_end` metres along the arm.
pub fn sleeve_region(bf: &BodyField, p: Vec3, side: f32, t_end: f32) -> f32 {
    let ua = if side > 0.0 { rig::L_UARM } else { rig::R_UARM };
    let a = arm_dir(side);
    let sh = bf.j[ua];
    let end = sh + a * t_end;
    capsule(p, sh - a * 0.06, end, 0.115).max((p - end).dot(a))
}

/// Torso region between `hem` and the neck opening; `sleeveless` cuts at the armholes.
pub fn torso_region(bf: &BodyField, p: Vec3, hem: f32, neck_r: f32, vneck: f32, sleeveless: bool) -> f32 {
    let mut d = (hem - p.y).max(p.y - 1.62).max(p.x.abs() - 0.235);
    // neck opening
    let neck = capsule(p, Vec3::new(0.0, 1.45, -0.034), Vec3::new(0.0, 1.80, -0.012), neck_r);
    d = d.max(-neck);
    if vneck > 0.0 {
        // V opening in front
        let v = p.x.abs() * 1.6 - (p.y - (1.47 - vneck)) * 1.0;
        let front = -p.z + 0.02;
        d = d.max(-(v.max(front)));
    }
    if sleeveless {
        for side in [1.0f32, -1.0] {
            let ua = if side > 0.0 { rig::L_UARM } else { rig::R_UARM };
            let sh = bf.j[ua];
            // armhole plane, tilted so straps sit on the shoulder
            let n = Vec3::new(side * 0.93, 0.36, 0.0).normalize();
            d = d.max((p - (sh - Vec3::new(side * 0.035, 0.0, 0.0))).dot(n));
        }
    }
    d
}

/// Leg region from the waist down to height `hem_y` (reference).
pub fn pants_region(p: Vec3, waist: f32, hem_y: f32) -> f32 {
    (p.y - waist).max(hem_y - p.y).max(p.x.abs() - 0.26)
}

/// Waist height of trousers / shorts.
pub const WAIST: f32 = 1.035;

/// Coverage of the look (negative where some garment covers the body).
pub fn covered(bf: &BodyField, look: &Look, p: Vec3) -> f32 {
    let mut d = 1.0f32;
    match look.top {
        Top::None => {}
        Top::Jacket => {
            d = d.min(torso_region(bf, p, 0.895, 0.071, 0.0, false));
            for s in [1.0f32, -1.0] {
                d = d.min(sleeve_region(bf, p, s, arm_len(bf, s) - 0.012));
            }
        }
        Top::Shirt => {
            d = d.min(torso_region(bf, p, 0.90, 0.066, 0.06, false));
            for s in [1.0f32, -1.0] {
                d = d.min(sleeve_region(bf, p, s, arm_len(bf, s) * 0.68));
            }
        }
        Top::TShirt => {
            d = d.min(torso_region(bf, p, 0.94, 0.068, 0.0, false));
            for s in [1.0f32, -1.0] {
                d = d.min(sleeve_region(bf, p, s, 0.13));
            }
        }
        Top::Tank => d = d.min(torso_region(bf, p, 0.95, 0.074, 0.05, true)),
        Top::Dress => {
            d = d.min(torso_region(bf, p, 0.90, 0.074, 0.07, true));
            d = d.min(pants_region(p, 1.0, 0.47));
        }
        Top::Wetsuit => {
            d = d.min(torso_region(bf, p, 0.80, 0.064, 0.0, false));
            for s in [1.0f32, -1.0] {
                d = d.min(sleeve_region(bf, p, s, arm_len(bf, s) - 0.01));
            }
            d = d.min(pants_region(p, 1.1, 0.085));
        }
    }
    match look.bottom {
        Bottom::None => {}
        Bottom::Trousers => d = d.min(pants_region(p, WAIST, 0.072)),
        Bottom::Shorts => d = d.min(pants_region(p, WAIST, 0.47)),
        Bottom::SwimShorts => d = d.min(pants_region(p, WAIST - 0.03, 0.56)),
    }
    match look.shoes {
        Shoes::Sneakers => d = d.min(p.y - 0.085),
        Shoes::Boots => d = d.min(p.y - 0.17),
        Shoes::Sandals | Shoes::Barefoot => {}
    }
    d
}

// ------------------------------------------------------------ folds

fn ring_folds(p: Vec3, center: Vec3, axis: Vec3, period: f32, width: f32, amp: f32, seed: u32) -> f32 {
    let x = (p - center).dot(axis);
    let w = (-(x / width).powi(2)).exp();
    if w < 0.01 {
        return 0.0;
    }
    let n = vnoise3(p * 40.0, seed) * 4.0;
    (x / period * std::f32::consts::TAU + n).sin() * amp * w
}

/// Fold displacement (positive pushes the cloth outward).
fn cloth_folds(bf: &BodyField, p: Vec3, amp: f32, seed: u32) -> f32 {
    // drape: long vertical streaks + general crumple
    let drape = (fbm3(Vec3::new(p.x * 26.0, p.y * 6.0, p.z * 26.0), 3, seed) - 0.5) * 0.9;
    let crumple = (fbm3(p * 55.0, 2, seed + 7) - 0.5) * 0.45;
    let mut f = (drape + crumple) * amp;
    for side in [1.0f32, -1.0] {
        let (fa, sh) = if side > 0.0 { (rig::L_FARM, rig::L_SHIN) } else { (rig::R_FARM, rig::R_SHIN) };
        let a = arm_dir(side);
        // elbow bunching, strongest on the inner (front) side
        let inner = 0.6 + 0.4 * ((p - bf.j[fa]).normalize_or_zero().z).max(0.0);
        f += ring_folds(p, bf.j[fa] + a * 0.02, a, 0.028, 0.07, amp * 0.55 * inner, seed + 11);
        // knee / back of knee
        f += ring_folds(p, bf.j[sh] - Vec3::Y * 0.01, Vec3::Y, 0.040, 0.07, amp * 0.30, seed + 13);
    }
    f
}

// ------------------------------------------------------------ garments

/// Top garment field (reference metres). `None` if the look has no top.
pub fn top_field(bf: &BodyField, look: &Look, p: Vec3) -> f32 {
    let body = bf.body_under_cloth(p);
    match look.top {
        Top::None => 1.0,
        Top::Jacket => {
            let mut off = 0.010;
            // rib cuffs and hem band hug tighter
            for s in [1.0f32, -1.0] {
                let t = arm_t(bf, p, s);
                let l = arm_len(bf, s);
                if t > 0.2 {
                    off -= 0.006 * sstep(l - 0.07, l - 0.055, t) * sstep(0.10, 0.2, (p.x * s).max(0.0));
                    // sleeve fullness before the cuff
                    off += 0.004 * sstep(l - 0.18, l - 0.10, t) * (1.0 - sstep(l - 0.075, l - 0.06, t));
                }
            }
            off -= 0.005 * sstep(0.945, 0.93, p.y);
            off += 0.004 * sstep(0.96, 1.0, p.y) * sstep(1.06, 1.0, p.y);
            let folds = cloth_folds(bf, p, 0.006, 3);
            // zip groove
            let zip = 0.0012 * (-(p.x / 0.0025).powi(2)).exp() * sstep(0.0, 0.04, p.z);
            let mut d = body - off - folds + zip;
            let mut reg = torso_region(bf, p, 0.895, 0.071, 0.0, false);
            for s in [1.0f32, -1.0] {
                reg = reg.min(sleeve_region(bf, p, s, arm_len(bf, s) - 0.012));
            }
            d = d.max(reg);
            d
        }
        Top::TShirt | Top::Tank | Top::Shirt | Top::Dress => {
            let (off, amp) = match look.top {
                Top::Shirt => (0.008, 0.007),
                Top::Dress => (0.006, 0.005),
                _ => (0.0055, 0.0045),
            };
            let folds = cloth_folds(bf, p, amp, 5);
            let mut d = body - off - folds;
            let reg = match look.top {
                Top::TShirt => {
                    let mut r = torso_region(bf, p, 0.94, 0.068, 0.0, false);
                    for s in [1.0f32, -1.0] {
                        r = r.min(sleeve_region(bf, p, s, 0.13));
                    }
                    r
                }
                Top::Shirt => {
                    let mut r = torso_region(bf, p, 0.90, 0.066, 0.06, false);
                    for s in [1.0f32, -1.0] {
                        r = r.min(sleeve_region(bf, p, s, arm_len(bf, s) * 0.68));
                    }
                    r
                }
                Top::Tank => torso_region(bf, p, 0.95, 0.074, 0.05, true),
                _ => torso_region(bf, p, 0.88, 0.074, 0.07, true),
            };
            d = d.max(reg);
            if look.top == Top::Shirt {
                // rolled cuffs: a fat ring at the sleeve end
                for s in [1.0f32, -1.0] {
                    let a = arm_dir(s);
                    let ua = if s > 0.0 { rig::L_UARM } else { rig::R_UARM };
                    let t = arm_len(bf, s) * 0.68;
                    let c = bf.j[ua] + a * (t - 0.02);
                    let r = round_cone(p, c - a * 0.018, c + a * 0.012, 0.043, 0.040);
                    d = smin(d, r, 0.006);
                }
            }
            if look.top == Top::Dress {
                // skirt: flared loft from the waist to below the knee
                let y0 = 1.0;
                let y1 = 0.47;
                let t = ((y0 - p.y) / (y0 - y1)).clamp(0.0, 1.0);
                let r = Vec2::new(0.150 + 0.11 * t, 0.112 + 0.07 * t);
                let ang = p.z.atan2(p.x);
                let flare = (ang * 9.0 + vnoise3(p * 8.0, 4) * 3.0).sin() * 0.012 * t;
                let sk = ellipse2(Vec2::new(p.x, p.z + 0.01), r + Vec2::splat(flare));
                let skirt = sk.max(p.y - y0).max(y1 - p.y);
                d = smin(d, skirt, 0.02);
            }
            d
        }
        Top::Wetsuit => {
            let mut d = body - 0.0035 - cloth_folds(bf, p, 0.0015, 9);
            let mut reg = torso_region(bf, p, 0.80, 0.064, 0.0, false);
            for s in [1.0f32, -1.0] {
                reg = reg.min(sleeve_region(bf, p, s, arm_len(bf, s) - 0.01));
            }
            reg = reg.min(pants_region(p, 1.1, 0.085));
            d = d.max(reg);
            d
        }
    }
}

/// Stand collar of the jacket (separate fine piece).
pub fn collar_field(look: &Look, p: Vec3) -> f32 {
    if look.top != Top::Jacket {
        return 1.0;
    }
    let axis = capsule(p, Vec3::new(0.0, 1.44, -0.036), Vec3::new(0.0, 1.60, -0.018), 0.0);
    let top = 1.552 + 0.012 * sstep(0.0, -0.06, p.z);
    let r = 0.071 + 0.006 * sstep(1.50, 1.46, p.y);
    ((axis - r).abs() - 0.0042).max(p.y - top).max(1.47 - p.y) - 0.0015
}

/// Bottom garment field.
pub fn bottom_field(bf: &BodyField, look: &Look, p: Vec3) -> f32 {
    let (hem, off, amp) = match look.bottom {
        Bottom::None => return 1.0,
        Bottom::Trousers => (0.072, 0.0075, 0.005),
        Bottom::Shorts => (0.47, 0.016, 0.007),
        Bottom::SwimShorts => (0.56, 0.014, 0.006),
    };
    let body = bf.body_under_cloth(p);
    let mut off = off;
    if look.bottom == Bottom::Trousers {
        // break above the shoe: bunching
        off += 0.004 * sstep(0.16, 0.10, p.y);
    }
    // waistband hugs
    off -= 0.004 * sstep(WAIST - 0.04, WAIST - 0.02, p.y);
    let mut folds = cloth_folds(bf, p, amp, 21);
    if look.bottom == Bottom::Trousers {
        for side in [1.0f32, -1.0] {
            let ft = if side > 0.0 { rig::L_FOOT } else { rig::R_FOOT };
            folds += ring_folds(p, bf.j[ft] + Vec3::Y * 0.06, Vec3::Y, 0.024, 0.04, 0.004, 23);
        }
    }
    let mut d = body - off - folds;
    let waist = if look.bottom == Bottom::SwimShorts { WAIST - 0.03 } else { WAIST };
    d = d.max(pants_region(p, waist, hem));
    // crotch bridge so the legs read as one garment
    let bridge = ellipsoid(p, Vec3::new(0.0, 0.90, -0.01), Vec3::new(0.10, 0.06, 0.085));
    d = smin(d, bridge.max(p.y - waist), 0.02);
    if look.bottom == Bottom::Trousers {
        // cargo pockets on the outer thighs
        for side in [1.0f32, -1.0] {
            let th = if side > 0.0 { rig::L_THIGH } else { rig::R_THIGH };
            let c = bf.j[th] + Vec3::new(side * 0.085, -0.24, 0.005);
            let pocket = round_box(p, c, Vec3::new(0.018, 0.075, 0.062), bevy_math::Quat::IDENTITY, 0.012);
            let shell = body - off - 0.006;
            d = smin(d, pocket.max(shell - 0.004).max(-shell - 0.03), 0.004);
        }
    }
    d
}

/// Belt (only when the top does not cover the waist).
pub fn belt_field(look: &Look, bf: &BodyField, p: Vec3) -> f32 {
    if !matches!(look.bottom, Bottom::Trousers | Bottom::Shorts) || matches!(look.top, Top::Jacket | Top::Wetsuit | Top::Dress) {
        return 1.0;
    }
    let body = bf.body_under_cloth(p);
    let band = (p.y - (WAIST - 0.022)).abs() - 0.016;
    (body - 0.016).max(band).max(-(body - 0.008))
}

// ------------------------------------------------------------ hair

fn hairline(q: Vec3) -> f32 {
    let ax = q.x.abs();
    let front_w = sstep(0.01, 0.065, q.z);
    let back_w = sstep(-0.01, -0.07, q.z);
    let front = 0.066 + 0.012 * sstep(0.012, 0.042, ax);
    let side = 0.036;
    let mut y = side + (front - side) * front_w;
    y += (-0.072 - y) * back_w;
    // sideburns in front of the ears
    let sb = sstep(0.050, 0.062, ax) * sstep(-0.012, 0.0, q.z) * sstep(0.034, 0.022, q.z);
    y += (-0.012 - y) * sb;
    y
}

/// Hair field (reference metres) and its strand-flow coordinate for painting.
pub fn hair_field(look: &Look, p: Vec3) -> f32 {
    let q = p - HEAD_C;
    let c = Vec3::new(0.0, 0.026, -0.014);
    let r = Vec3::new(0.0765, 0.088, 0.100);
    let hl = hairline(q);
    let above = q.y - hl;
    let hat_cut = match look.hat {
        Hat::None => 1.0,
        _ => 0.05 - q.y, // hidden under the hat crown
    };
    let shell = |t: f32| ellipsoid(q, c, r + Vec3::splat(t));
    let d = match look.hair {
        Hair::Bald => return 1.0,
        Hair::Buzz => {
            let t = 0.0022 * sstep(-0.002, 0.008, above) + 0.0006;
            shell(t) - (vnoise3(q * 300.0, 1) - 0.5) * 0.0006
        }
        Hair::Textured => {
            let top = sstep(0.025, 0.085, q.y) * sstep(-0.09, 0.0, q.z + 0.02);
            let mut t = 0.0035 + 0.019 * top + 0.004 * sstep(0.0, 0.05, q.y);
            // quiff lifted at the front
            t += 0.006 * sstep(0.03, 0.075, q.z) * sstep(0.06, 0.09, q.y);
            t *= 0.25 + 0.75 * sstep(0.0, 0.018, above);
            // clumps swept back and up
            let flow = Vec3::new(q.x * 95.0, q.y * 70.0 + q.z * 20.0, q.z * 26.0);
            let clump = fbm3(flow, 3, 17) - 0.5;
            let fine = vnoise3(Vec3::new(q.x * 420.0, q.y * 300.0, q.z * 90.0), 19) - 0.5;
            shell(t) - clump * 0.010 * (0.3 + top) - fine * 0.0012
        }
        Hair::Long | Hair::Bun | Hair::Curly => {
            let t_base = match look.hair {
                Hair::Curly => 0.030,
                Hair::Bun => 0.0105,
                _ => 0.010,
            };
            let mut t = t_base * (0.3 + 0.7 * sstep(0.0, 0.02, above));
            if look.hair == Hair::Curly {
                t += (fbm3(q * 90.0, 3, 23) - 0.5) * 0.018;
            }
            let mut d = shell(t);
            if look.hair == Hair::Long {
                // curtain falling to the shoulders behind the ears
                let back = ellipsoid(q, Vec3::new(0.0, -0.06, -0.045), Vec3::new(0.092, 0.13, 0.075));
                let curtain = back.max(-0.20 - q.y).max(q.z - 0.02);
                d = smin(d, curtain - (fbm3(Vec3::new(q.x * 160.0, q.y * 30.0, q.z * 160.0), 3, 29) - 0.5) * 0.008, 0.02);
            }
            if look.hair == Hair::Bun {
                d = smin(d, sphere(q, Vec3::new(0.0, 0.075, -0.098), 0.040) - (vnoise3(q * 220.0, 31) - 0.5) * 0.004, 0.012);
            }
            d - (vnoise3(Vec3::new(q.x * 380.0, q.y * 160.0, q.z * 380.0), 37) - 0.5) * 0.0015
        }
    };
    // only above the hairline (long hair may fall below it at the back)
    let allowed = if look.hair == Hair::Long { (hl - q.y).min(q.z + 0.005) } else { hl - q.y };
    d.max(allowed).max(-hat_cut)
}

/// Beard field.
pub fn beard_field(look: &Look, bf: &BodyField, p: Vec3) -> f32 {
    let t = match look.beard {
        Beard::Short => 0.0021,
        Beard::Full => 0.011,
        _ => return 1.0,
    };
    let q = p - HEAD_C;
    if (q - Vec3::new(0.0, -0.06, 0.04)).length() > 0.13 {
        return 1.0;
    }
    let reg = beard_region(q);
    let head = bf.head(p).min(bf.neck(p) + 0.002);
    let fuzz = (vnoise3(Vec3::new(q.x * 500.0, q.y * 350.0, q.z * 500.0), 41) - 0.5) * 0.0018;
    let thick = t * (0.35 + 0.65 * sstep(0.0, 0.006, -reg));
    (head - thick - fuzz).max(reg)
}

/// Beard coverage (negative inside) in head coordinates.
pub fn beard_region(q: Vec3) -> f32 {
    // cheek line from the sideburn to the mouth corner
    let cheek = -0.022 - 0.30 * q.z.max(0.0) + 0.012 * sstep(0.02, -0.02, q.z);
    let mut d = q.y - cheek;
    // lower bound on the neck
    d = d.max(-0.118 - q.y + 0.025 * sstep(0.03, -0.03, q.z));
    // behind the jaw angle
    d = d.max(-0.03 - q.z);
    // moustache over the upper lip
    let mo = (q.y + 0.0498).abs() - 0.0052;
    let mo = mo.max(q.x.abs() - 0.029 + 0.25 * (q.y + 0.045).max(0.0)).max(0.072 - q.z);
    d = d.min(mo);
    // keep lips clean
    let lips = ellipse2(Vec2::new(q.x, q.y + 0.0615), Vec2::new(0.027, 0.0105)).max(0.08 - q.z);
    d = d.max(-lips);
    // moustache meets the sideburn-line through the upper lip
    d
}

// ------------------------------------------------------------ hats

pub fn hat_field(look: &Look, p: Vec3) -> f32 {
    let q = p - HEAD_C;
    let c = Vec3::new(0.0, 0.026, -0.014);
    let r = Vec3::new(0.0765, 0.088, 0.100);
    match look.hat {
        Hat::None => 1.0,
        Hat::Cap => {
            let crown = ellipsoid(q, c, r + Vec3::splat(0.014)).max(0.038 - q.y).max(-(ellipsoid(q, c, r + Vec3::splat(0.006))));
            let brim = ellipsoid(q, Vec3::new(0.0, 0.040, 0.105), Vec3::new(0.078, 0.004, 0.075)).max(0.06 - q.z);
            smin(crown, brim, 0.006)
        }
        Hat::Beanie => {
            let crown = ellipsoid(q, c + Vec3::new(0.0, 0.012, 0.0), r + Vec3::splat(0.012)).max(0.030 - q.y);
            let cuff = ellipsoid(q, c, r + Vec3::splat(0.017)).max(0.030 - q.y).max(q.y - 0.055);
            smin(crown, cuff, 0.003) - (q.x * 900.0).sin().abs() * 0.0006
        }
        Hat::SunHat => {
            let crown = ellipsoid(q, c + Vec3::new(0.0, 0.03, 0.0), Vec3::new(0.088, 0.075, 0.105)).max(0.035 - q.y);
            let ri = Vec2::new(q.x, q.z + 0.01).length();
            let droop = (ri - 0.09).max(0.0) * 0.18;
            let brim = (ri - 0.19).max((q.y - (0.040 - droop)).abs() - 0.0025);
            smin(crown, brim, 0.01)
        }
    }
}

// ------------------------------------------------------------ shoes

pub fn shoe_field(look: &Look, bf: &BodyField, p: Vec3, side: f32) -> f32 {
    let (ft, tb) = if side > 0.0 { (rig::L_FOOT, rig::L_TOE) } else { (rig::R_FOOT, rig::R_TOE) };
    let (an, ball) = (bf.j[ft], bf.j[tb]);
    let fwd = Vec3::new(ball.x - an.x, 0.0, ball.z - an.z).normalize();
    let heel = Vec3::new(an.x, 0.0, an.z) - fwd * 0.045;
    let toe = Vec3::new(ball.x, 0.0, ball.z) + fwd * 0.062;
    match look.shoes {
        Shoes::Barefoot => 1.0,
        Shoes::Sandals => {
            let sole = round_cone(p, heel + Vec3::Y * 0.009, toe + Vec3::Y * 0.009 - fwd * 0.02, 0.040, 0.048).max(-p.y).max(p.y - 0.018);
            let strap = (bf.foot(p, side) - 0.004).max(-(bf.foot(p, side) + 0.002)).max((p - (Vec3::new(ball.x, 0.0, ball.z) - fwd * 0.035)).dot(fwd).abs() - 0.012);
            sole.min(strap)
        }
        Shoes::Sneakers | Shoes::Boots => {
            let boot = look.shoes == Shoes::Boots;
            let sole_h = if boot { 0.032 } else { 0.028 };
            let mut sole = round_cone(p, heel + Vec3::Y * 0.016 + fwd * 0.012, toe + Vec3::Y * 0.014 - fwd * 0.03, 0.043, 0.051);
            sole = smax(sole, -p.y, 0.004);
            sole = smax(sole, p.y - sole_h, 0.003);
            // toe spring
            sole = sole.max((p - toe).dot(Vec3::Y) - 0.06);
            let mut up = round_cone(p, heel + Vec3::Y * 0.050 + fwd * 0.018, toe + Vec3::Y * 0.034 - fwd * 0.032, 0.040, 0.038);
            up = smin(up, ellipsoid(p, Vec3::new(ball.x, 0.04, ball.z) + fwd * 0.01, Vec3::new(0.046, 0.030, 0.06)), 0.02);
            let collar_top = if boot { 0.175 } else { 0.105 };
            up = smin(up, round_cone(p, Vec3::new(an.x, 0.05, an.z - 0.008), Vec3::new(an.x, collar_top - 0.02, an.z - 0.012), 0.046, 0.044), 0.025);
            up = up.max(p.y - collar_top);
            // tongue / lace ridge
            let lace = capsule(p, Vec3::new(an.x, 0.085, an.z + 0.03), Vec3::new(ball.x, 0.055, ball.z) - fwd * 0.01, 0.012);
            up = smin(up, lace, 0.012);
            smin(sole, up, 0.006)
        }
    }
}
