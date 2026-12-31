//! What an animal takes up, for others to keep out of: its body in balls, read off its real
//! flesh, that go along with its bones. So two of them can wrestle, drag or walk past each
//! other without one being in the other.

use super::*;

/// How many balls a body has at most.
pub(super) const BALLS: usize = 40;

/// Which part of a body a ball is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Of {
    #[default]
    None,
    Trunk,
    Neck,
    /// Thighs and upper arms.
    Limb,
    /// Below them.
    Shank,
}

/// A ball of the body where it is now.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Ball {
    pub at: Vec3,
    pub wide: f32,
    pub of: Of,
}

pub(super) type Bulk = [Ball; BALLS];

/// Where the balls are on their bones: the bone, and the place from its start.
pub(super) fn bulk(plan: &Plan) -> Vec<(usize, Ball)> {
    let b = &plan.bones;
    let h = plan.hip;
    // How far it is from `p` to the skin that way.
    let out = |p: Vec3, way: Vec3| {
        let step = 0.01 * h;
        (0..80).map(|i| i as f32 * step).find(|t| crate::flesh::field(&plan.flesh, p + way * *t) > 0.0).unwrap_or(0.0)
    };
    let mut all = Vec::new();
    let mut put = |bone: usize, at: Vec3, wide: f32, of: Of| {
        if wide > 0.0 && all.len() < BALLS {
            all.push((bone, Ball { at: at - b[bone].head, wide, of }));
        }
    };
    // The trunk is deeper than it is wide: two balls above each other.
    let spine = [bone::PELVIS, bone::LOIN, bone::CHEST];
    let ends = spine.map(|k| [b[k].head, b[k].tail]).concat();
    let [low, high] = [ends.iter().map(|p| p.z).fold(f32::MAX, f32::min), ends.iter().map(|p| p.z).fold(f32::MIN, f32::max)];
    for i in 0..9 {
        let z = low + (high - low) * i as f32 / 8.0;
        let near = |k: &usize| {
            let (a, c) = (b[*k].head, b[*k].tail);
            let t = if (c.z - a.z).abs() > 1e-4 { ((z - a.z) / (c.z - a.z)).clamp(0.0, 1.0) } else { 0.5 };
            let p = a.lerp(c, t);
            (p, (p.z - z).abs())
        };
        let k = spine.into_iter().min_by(|a, b| near(a).1.total_cmp(&near(b).1)).unwrap_or(bone::LOIN);
        let p = near(&k).0.with_x(0.0).with_z(z);
        let (up, down) = (out(p, Vec3::Y), out(p, Vec3::NEG_Y));
        let mid = p + Vec3::Y * 0.5 * (up - down);
        let (tall, wide) = (0.5 * (up + down), out(mid, Vec3::X));
        let r = wide.min(tall);
        if tall > 1.15 * r {
            put(k, mid + Vec3::Y * (tall - r), r, Of::Trunk);
            put(k, mid - Vec3::Y * (tall - r), r, Of::Trunk);
        } else {
            put(k, mid, r, Of::Trunk);
        }
    }
    for (k, t) in [(bone::NECK, 0.35), (bone::NECK, 0.8), (bone::NAPE, 0.3), (bone::NAPE, 0.8), (bone::HEAD, 0.3)] {
        let p = b[k].head.lerp(b[k].tail, t).with_x(0.0);
        let way = (b[k].tail - b[k].head).normalize_or(Vec3::Z);
        let up = way.cross(Vec3::X);
        let (up, down, wide) = (out(p, up), out(p, -up), out(p, Vec3::X));
        let mid = p + way.cross(Vec3::X) * 0.5 * (up - down);
        put(k, mid, wide.min(0.5 * (up + down)), Of::Neck);
    }
    for leg in &plan.legs {
        for (k, t, of) in [(leg.upper, 0.65, Of::Limb), (leg.lower, 0.2, Of::Shank), (leg.lower, 0.75, Of::Shank), (leg.cannon, 0.4, Of::Shank)] {
            let p = b[k].head.lerp(b[k].tail, t);
            let wide = 0.5 * (out(p, Vec3::X) + out(p, Vec3::NEG_X)).min(out(p, Vec3::Z) + out(p, Vec3::NEG_Z));
            put(k, p, wide, of);
        }
    }
    all
}

/// Where balls have to go together so that none is in a ball of the other any more: never
/// down, and not along `line`, the way the other one lies, or it would slip round it.
pub(super) fn clears(own: impl Iterator<Item = Ball> + Clone, other: &[Ball], line: Vec3) -> Vec3 {
    let along = line.with_y(0.0).normalize_or_zero();
    let mut off = Vec3::ZERO;
    for _ in 0..8 {
        let mut most = (1e-3f32, Vec3::ZERO);
        for a in own.clone() {
            for b in other {
                if b.wide == 0.0 {
                    continue;
                }
                let d = a.at + off - b.at;
                let need = a.wide + b.wide;
                if d.length_squared() >= need * need {
                    continue;
                }
                let on = d.dot(along);
                let across = (d - along * on).with_y(d.y.max(0.0));
                let (way, deep) = (across.normalize_or(Vec3::Y), (need * need - on * on).max(0.0).sqrt() - across.length());
                if deep > most.0 {
                    most = (deep, way);
                }
            }
        }
        if most.1 == Vec3::ZERO {
            break;
        }
        off += most.1 * most.0;
    }
    off
}

/// How far balls have to go along the ground until none is in the other one's body, which
/// lies along `line`: to the side or past an end of it, whichever is nearest and best goes
/// on from where they `were` shoved to.
pub(super) fn beside(own: impl Iterator<Item = Ball> + Clone, other: &[Ball], line: Vec3, were: Vec3) -> Vec3 {
    let along = line.with_y(0.0).normalize_or(Vec3::Z);
    let aside = Vec3::Y.cross(along);
    let far = |way: Vec3| {
        let mut far = 0.0f32;
        for a in own.clone() {
            for b in other.iter().filter(|b| b.wide > 0.0) {
                let d = a.at - b.at;
                let need = a.wide + b.wide;
                let on = d.dot(way);
                let left = need * need - (d.length_squared() - on * on);
                if left > 0.0 {
                    far = far.max(left.sqrt() - on);
                }
            }
        }
        way * far
    };
    let costs = |off: &Vec3| off.length() - 0.8 * off.normalize_or_zero().dot(were);
    let ways = [aside, -aside, along, -along].map(far);
    ways.into_iter().min_by(|a, b| costs(a).total_cmp(&costs(b))).unwrap_or_default()
}

/// As [`beside`], but to the side where `root` is, the hip or shoulder of a leg: on the other
/// side the leg would go through the body.
pub(super) fn beside_near(own: impl Iterator<Item = Ball> + Clone, other: &[Ball], line: Vec3, middle: Vec3, root: Vec3) -> Vec3 {
    let aside = Vec3::Y.cross(line.with_y(0.0).normalize_or(Vec3::Z));
    let side = aside * (root - middle).dot(aside).signum();
    let mut far = 0.0f32;
    for a in own {
        for b in other.iter().filter(|b| b.wide > 0.0) {
            let (d, need) = (a.at - b.at, a.wide + b.wide);
            let on = d.dot(side);
            let left = need * need - (d.length_squared() - on * on);
            if left > 0.0 {
                far = far.max(left.sqrt() - on);
            }
        }
    }
    side * far
}

impl Walker {
    /// Its balls in this pose.
    pub(super) fn bulk_in(&self, joints: &[Joint]) -> Bulk {
        let mut all = [Ball::default(); BALLS];
        for (to, (k, ball)) in all.iter_mut().zip(&self.contacts.get().bulk) {
            let (turn, at) = joints[*k];
            *to = Ball { at: at + turn * ball.at, ..*ball };
        }
        all
    }
}
