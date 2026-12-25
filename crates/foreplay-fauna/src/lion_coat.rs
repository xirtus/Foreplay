//! The coat of a male lion's head, painted where photographs have it, in the
//! millimetres of his [`crate::mask`], and the way his mane falls.

use crate::cat_coat::{BLACK, Cat, WHITE, along};
use crate::cats::Face;
use crate::coat::{Skin, Spot, noise, smooth};
use crate::plan::{Bone, bone};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec3, vec3};

/// How far a place is from a line through others.
pub(crate) fn near(m: Vec3, line: &[[f32; 3]]) -> f32 {
    let v = Vec3::from_array;
    line.windows(2).map(|w| along(m, v(w[0]), v(w[1])).0).fold(f32::MAX, f32::min)
}

/// Straight from mark to mark.
fn curve(x: f32, marks: &[[f32; 2]]) -> f32 {
    let i = marks[1..marks.len() - 1].iter().take_while(|m| x > m[0]).count();
    let ([a, u], [b, v]) = (marks[i], marks[i + 1]);
    u + (v - u) * ((x - a) / (b - a)).clamp(0.0, 1.0)
}

/// How far a place is behind the edge of the face, where the mane begins: 1 is
/// on that edge.
fn edge(m: Vec3) -> f32 {
    let round = (m.x / 113.0).hypot((m.z - 72.0) / if m.z > 72.0 { 150.0 } else { 146.0 });
    round.max(1.0 - (m.y + 190.0) / 130.0)
}

/// How dark the fur is that lies in the shade behind the edge of the jaw.
pub(crate) fn under_jaw(m: Vec3) -> f32 {
    0.38 * smooth(-150.0, -215.0, m.y) * smooth(60.0, 0.0, m.z)
}

/// White close under the eye of a cat, from the black rim down to a ragged
/// edge. `own` is in the cat's millimetres, `k` how far down it goes in the
/// distance from the middle of the face to the eye.
pub(crate) fn under_eye(own: Vec3, who: usize, k: f32, ragged: f32) -> f32 {
    let [x, _, z] = crate::mask::ball(who);
    let (out, up) = ((own.x - x) / x, (own.z - z) / x);
    // The outer end stands higher, as the slit does.
    let up = up - 0.20 * out;
    let far = (out * 0.86).hypot(up);
    smooth(k + 0.05, k - 0.05, far + ragged) * smooth(0.05, -0.08, up)
}

/// How much further the line of the mouth falls at `x` from the middle than a
/// lion's, where the pads hang over it.
pub(crate) fn droop(who: Cat, x: f32) -> f32 {
    let most = match who {
        Cat::Tiger => 12.0,
        Cat::Puma => 12.0,
        Cat::Bobcat => 5.5,
        Cat::Lioness => 7.0,
        Cat::Leopard => 13.5,
        Cat::Lion => 5.0,
    };
    // Steeply at first, then level: each pad is round below.
    let flat = (1.0 - x.abs() / 42.0).max(0.0);
    most * (1.0 - flat * flat)
}

/// The black of the closed mouth, of the groove over it and under the nostrils,
/// where the pads hang over the lips, at `m` on the face, `nose` mm outside the
/// leather. Under the nostrils it runs together to the groove, which narrows on
/// its way down; below the middle of the line the lower lip shows, and to the
/// sides fur closes over it, all of it from `out` on.
pub(crate) fn mouth(who: Cat, m: Vec3, w: f32, nose: f32, out: f32) -> [f32; 3] {
    let line = [[0.0, 12.0, -5.0], [26.0, 9.0, -8.5], [46.0, -6.0, -15.0], [62.0, -40.0, -21.5], [59.0, -80.0, -28.0]];
    let at = m + Vec3::Z * droop(who, m.x);
    // Black down to the floor of the slit as well.
    let deep = near(at + Vec3::Y * 6.0, &line).min(near(at + Vec3::Y * 11.0, &line) + 1.0);
    let far = near(at, &line).min(deep + 9.0 * smooth(44.0, 50.0, m.x)) + 9.0 * smooth(out, out + 6.0, m.x);
    let aside = smooth(10.0, 32.0, m.x);
    let lips = smooth(5.2, 3.0, if who == Cat::Bobcat { 1.5 } else { 0.0 } + far + (0.5 + 1.3 * aside) * w + 0.05 * (m.x - 14.0).max(0.0)) * (1.0 - if who == Cat::Bobcat { 0.0 } else { 0.45 } * smooth(20.0, 46.0, m.x));
    let below = -5.0 - at.z;
    let lower = smooth(1.5, -2.0, below - 8.5 * (1.0 - m.x / 25.0) + 1.6 * w) * smooth(-3.0, 0.0, below) * smooth(26.0, 18.0, m.x) * smooth(-25.0, -10.0, m.y);
    // A lion's leather itself runs out to a long point.
    let lion = who == Cat::Lion;
    let half = if lion { 3.4 } else { 3.2 + 6.0 * smooth(10.0, 27.0, m.z) };
    let groove = smooth(half + 1.0, half - 1.0, m.x + 0.4 * w.abs()) * smooth(-6.0, -3.0, m.z) * if lion { smooth(24.0, 18.0, m.z) } else { smooth(34.0, 28.0, m.z) } * smooth(-22.0, -12.0, m.y);
    let under = smooth(-6.5, -2.5, nose + 0.8 * w) * smooth(47.0, 37.0, m.z) * smooth(-30.0, -18.0, m.y);
    // A mountain lion's and a bobcat's hardly show.
    let shy = match who {
        Cat::Puma => 0.5,
        Cat::Bobcat => 0.65,
        _ => 0.0,
    };
    let lips = lips * (1.0 - shy * smooth(6.0, 24.0, m.x));
    let lower = lower * (1.0 - 1.3 * shy);
    [lips.max(0.9 * lower), groove, under.max(0.9 * smooth(-1.6, -0.2, nose))]
}

/// Whether a place lies on the chin and the lower lip.
fn on_chin(m: Vec3) -> f32 {
    smooth(12.0, 0.0, m.x - 60.0 - 0.45 * (m.z + 20.0).min(0.0)) * smooth(-66.0, -46.0, m.y) * smooth(-84.0, -66.0, m.z) * smooth(0.0, -9.0, m.z + 0.0035 * m.x * m.x)
}

impl crate::plan::Plan {
    /// Which cat it is, if its face was solved from photographs.
    pub(crate) fn masked(&self) -> Option<Cat> {
        match self.skin.wild {
            Some(crate::wild_coat::Wild::Cat(who)) => Some(who),
            _ => None,
        }
    }

    /// Whether its face was solved from photographs and is painted finer than
    /// its skin has corners.
    #[must_use]
    pub fn has_mask(&self) -> bool {
        self.masked().is_some()
    }

    /// One of the dots his whiskers grow from: rows from the top, `back` from
    /// 0 to 1.
    pub(crate) fn dot(&self, side: f32, row: f32, back: f32) -> Vec3 {
        let who = self.masked().unwrap_or(Cat::Lion);
        let (f, which) = (who.face(), crate::mask::of(who));
        let b = self.bones[bone::HEAD];
        let mm = (b.head - b.tail).length() / (Vec3::from_array(Self::poll(f)) - Vec3::from_array(f.tip)).length();
        let up = 21.0 - 8.4 * row - 3.0 * back;
        let [from, to] = [[0.0, -62.0, up], [44.0 + 30.0 * back, -18.0 - 28.0 * back, up]]
            .map(|p| Vec3::from_array(if which == crate::mask::LION { p } else { crate::mask::carried(which, p) }));
        let way = to - from;
        let from = b.tail + Skin::face_way(from - Vec3::from_array(f.tip), &self.bones, f) * mm;
        let way = vec3(side * way.x, way.y, way.z);
        crate::muscle::surface(&self.on(bone::HEAD), from, Skin::face_way(way.normalize(), &self.bones, f))
    }

    /// Colour, length of the hair and roughness at any place on the face of
    /// one that is painted finer than its skin has corners: nothing round the
    /// eyes, where the lids have their own, and on all others.
    #[must_use]
    pub fn painted(&self, pos: Vec3, normal: Vec3) -> Option<(Vec3, f32, f32)> {
        let far = self.eyes.map(|e| e.distance(pos));
        if self.masked().is_none() || far[0].min(far[1]) < 3.1 * self.eye_radius {
            return None;
        }
        let s = self.skin.at(pos, normal, bone::HEAD, &self.bones);
        Some((s.colour, s.hair * self.skin.size, s.rough))
    }
}

impl Skin {
    /// The bare leather: a broad top drawn out to two wings, on a point that
    /// runs down to the groove.
    pub(crate) fn lion_nose(&self, p: &Place, m: Vec3, leather: Vec3, open: f32) -> Result<Spot, f32> {
        let top = curve(m.x, &[[0.0, 48.0], [9.0, 50.0], [18.0, 54.5], [25.0, 55.0], [29.0, 52.0], [31.5, 48.5], [36.0, 51.0], [46.0, 58.0]]);
        let low = curve(m.x, &[[0.0, 15.0], [4.0, 16.0], [8.0, 22.0], [14.0, 31.0], [25.0, 35.0], [45.0, 50.0]]);
        // Theirs is a short, blunt triangle over a longer groove.
        let blunt = curve(m.x, &[[0.0, 25.0], [6.0, 25.5], [11.0, 28.5], [16.0, 32.0], [25.0, 35.0], [45.0, 50.0]]);
        let low = low + (blunt - low) * smooth(1.0, 0.6, open);
        let roof = curve(m.x, &[[0.0, 0.0], [6.0, 22.0], [9.0, 35.0], [12.0, 41.0], [20.0, 47.0], [28.0, 48.5], [30.0, 70.0], [46.0, 70.0]]);
        // Other cats show less of the black slits.
        let shut = (1.0 - open) * (roof.min(48.5) - low).max(0.0);
        let (low, roof) = (low + 0.35 * shut, if m.x < 29.0 { roof - 0.45 * shut } else { roof - 24.0 * (1.0 - open) });
        let out = 46.0 - 14.5 * (1.0 - open);
        let bare = (top - m.z).min(m.z - low).min(out - m.x).min(m.y + 30.0);
        if bare > 0.0 {
            // Black in the nostrils and out along their slits.
            let wing = smooth(1.5, -1.5, m.z - roof);
            let grain = noise(m / 2.2, self.seed + 3);
            let flesh = leather * (1.0 + 0.6 * p.mottle) * (1.0 - 0.65 * smooth(0.15, 0.55, grain));
            let rim = smooth(4.5, 0.5, bare);
            Ok(Spot {
                colour: flesh.lerp(BLACK * 0.9, (0.10 + 0.88 * wing).max(0.70 * rim)),
                hair: 0.0,
                rough: 0.46 + 0.54 * wing,
            })
        } else {
            Err(bare)
        }
    }

    /// The face up to the mane, and the mane as far as the neck.
    pub(crate) fn lion_head(&self, p: &Place, m: Vec3, f: &Face, male: bool) -> Spot {
        let m = if male { m } else { crate::mask::as_lion(crate::mask::LIONESS, m) };
        let m = vec3(m.x.max(0.0), m.y, m.z);
        let (leather, open) = if male { (vec3(0.078, 0.050, 0.041), 1.0) } else { (vec3(0.215, 0.100, 0.074), 0.45) };
        let nose = match self.lion_nose(p, m, leather, open) {
            Ok(nose) if p.on == bone::HEAD => return nose,
            Ok(_) => -9.0,
            Err(far) => far,
        };
        let fine = noise(m / 5.0, self.seed + 1);
        let some = noise(m / 14.0, self.seed + 2);
        let own = p.w * 2.0 + some * 3.0;
        let tan = vec3(0.520, 0.350, 0.175).lerp(vec3(0.370, 0.275, 0.175), self.tint);
        let tan = if male { tan } else { vec3(0.440, 0.300, 0.185) };
        let pale = vec3(0.560, 0.450, 0.300);
        let soot = vec3(0.150, 0.112, 0.078);
        let mut c = tan * (1.0 + 0.4 * p.mottle + 0.10 * fine);
        // Hair lies short and close all over the face.
        let mut hair = 3.6 + 7.4 * smooth(-60.0, -170.0, m.y);

        // Grizzled over the forehead and down the bridge.
        let over = smooth(120.0, 190.0, m.z) * smooth(60.0, 20.0, m.x + own);
        blend(&mut c, soot, over * smooth(0.0, 0.7, some + 0.5 * fine) * 0.45);
        let bridge = smooth(40.0, 24.0, m.x) * smooth(-110.0, -70.0, m.y) * smooth(60.0, 76.0, m.z);
        blend(&mut c, soot, bridge * smooth(-0.1, 0.8, some + 0.4 * fine) * 0.35);
        // A pale rim over the nose.
        blend(&mut c, pale * 0.92, smooth(84.0, 66.0, m.z + own) * smooth(-34.0, -14.0, m.y) * 0.65);
        // Pale over the inner corner of each eye, with a rusty spot in it.
        let brow = near(m, &[[47.0, -122.0, 156.0], [44.0, -128.0, 174.0]]);
        blend(&mut c, pale, smooth(26.0, 9.0, brow + own) * 0.60);
        blend(&mut c, vec3(0.360, 0.165, 0.040), smooth(11.5, 4.5, brow + 0.9 * own + 0.25 * (172.0 - m.z).clamp(0.0, 20.0)) * 0.94);
        // The dark line up the middle of the forehead.
        let line = smooth(6.5, 2.4, (m.x * p.q.x.signum() - 3.4 * noise(vec3(3.0, 7.0, m.z / 26.0), self.seed + 8)).abs() + 1.8 * (0.5 + noise(vec3(9.0, 2.0, m.z / 9.0), self.seed + 8)).max(0.0) + 0.4 * own.abs()) * smooth(146.0, 176.0, m.z + 9.0 * p.w) * smooth(232.0, 205.0, m.z);
        blend(&mut c, BLACK * 1.6, line * if male { (0.86 + 0.4 * fine).clamp(0.4, 0.97) } else { (0.58 + 0.8 * fine + 0.3 * some).clamp(0.15, 0.85) });
        // Sooty under the eyes and down the hollow beside the bridge.
        let hollow = near(m, &[[56.0, -108.0, 96.0], [66.0, -108.0, 66.0], [72.0, -100.0, 34.0]]);
        blend(&mut c, soot * 1.25, smooth(40.0, 10.0, hollow + 2.4 * own) * (0.60 + 0.45 * fine + 0.35 * some).clamp(0.05, 0.92));
        let crease = near(m, &[[45.0, -106.0, 112.0], [44.0, -88.0, 100.0], [46.0, -62.0, 82.0], [50.0, -38.0, 62.0]]);
        blend(&mut c, soot * 0.6, smooth(7.0, 1.5, crease + 0.6 * own) * if male { 0.62 } else { 0.85 });
        // White under the lower lid.
        let under = near(m, &[[48.0, -112.0, 112.0], [60.0, -124.0, 116.5], [73.0, -138.0, 123.0], [86.0, -153.0, 132.0]]);
        blend(&mut c, vec3(0.72, 0.64, 0.54), smooth(10.5, if male { 6.0 } else { 4.0 }, under + 0.5 * own) * smooth(41.0, 49.0, m.x) * if male { 0.97 } else { 0.80 * smooth(86.0, 74.0, m.x) });

        // Patches of darker, greyer hair all over.
        let patch = noise(m / 21.0, self.seed + 5) + 0.6 * noise(m / 9.0, self.seed + 6);
        blend(&mut c, vec3(0.215, 0.160, 0.110), smooth(0.05, 0.75, patch) * 0.42 * smooth(40.0, 70.0, m.z) * smooth(12.0, 26.0, brow));

        // White pads, yellower above and behind, with rows of dark dots.
        let pads = smooth(-86.0, -58.0, m.y) * smooth(58.0, 40.0, m.z);
        blend(&mut c, vec3(0.500, 0.345, 0.185), pads * 0.70);
        let white = smooth(42.0, 24.0, m.z + 0.55 * m.x + own * if male { 1.0 } else { 2.2 }) * smooth(-80.0, -50.0, m.y);
        blend(&mut c, WHITE * 1.22, white * if male { 0.95 } else { 0.82 });
        let row = (m.z - 21.0 + 0.10 * (m.x - 30.0)) / 8.4;
        let step = (m.x - 0.55 * m.y) / 12.0 + 0.5 * row.round();
        let dot = ((row - row.round()) * 1.25).hypot(0.75 * (step - step.round()));
        let rows = smooth(24.0, 32.0, m.x) * smooth(84.0, 70.0, m.x - 0.25 * m.y) * smooth(2.4, 1.7, row.abs());
        blend(&mut c, vec3(0.055, 0.036, 0.026), smooth(0.27, 0.13, dot) * rows * pads * 0.92);

        // Golden cheeks.
        let cheek = smooth(0.72, 1.0, edge(m)) * smooth(110.0, 70.0, m.z);
        blend(&mut c, if male { vec3(0.500, 0.325, 0.150) } else { vec3(0.560, 0.420, 0.270) }, cheek * 0.70);

        // The beard: white, grizzled close under the lip.
        let chin = on_chin(m);
        blend(&mut c, WHITE * 1.25, chin);
        blend(&mut c, soot, chin * smooth(26.0, 6.0, m.x) * smooth(-28.0, -12.0, m.z) * smooth(-0.2, 0.5, fine) * 0.55);
        hair += chin * (4.0 + 13.0 * smooth(-22.0, -48.0, m.z)) * (0.8 + 0.4 * p.w);

        // Black lips, a loose fold at the corner.
        let who = if male { Cat::Lion } else { Cat::Lioness };
        let [lips, groove, _] = mouth(who, m, p.w, nose, 52.0);
        blend(&mut c, BLACK, lips);
        hair *= 1.0 - 0.9 * smooth(0.55, 1.0, lips);

        // Dark close round the leather.
        blend(&mut c, soot * 0.6, smooth(-3.0, -0.4, nose) * 0.75);

        // The groove from the nose to the lip.
        blend(&mut c, BLACK, groove);
        hair *= 1.0 - 0.8 * groove;

        if !male {
            // Longer behind the cheeks, and paler down to the throat.
            hair += 7.0 * smooth(0.95, 1.25, edge(m));
            blend(&mut c, pale, smooth(20.0, -40.0, m.z) * smooth(-60.0, -100.0, m.y) * 0.5);
            return Spot {
                colour: c * (1.0 - under_jaw(m)),
                hair: hair * 0.001 / 1.45,
                rough: 0.62,
            };
        }

        // The mane, golden round the face and dark on the crest and behind.
        // A tuft of it comes down the middle of the forehead.
        let tuft = smooth(30.0, 3.0, m.x + 6.0 * some) * smooth(172.0, 200.0, m.z);
        let from = edge(m) + 0.07 * p.w + 0.07 * some + 0.16 * tuft;
        let mane = smooth(0.99, 1.25, from) * (1.0 - chin);
        let far = smooth(-230.0, -400.0, m.y + 0.35 * m.z.min(0.0) + 24.0 * some);
        let crest = smooth(24.0, 6.0, m.x + 8.0 * some) * smooth(205.0, 232.0, m.z);
        let gold = vec3(0.900, 0.500, 0.220).lerp(vec3(0.700, 0.480, 0.260), self.tint);
        let lock = noise(vec3(m.x / 9.0, m.y / 30.0, m.z / 30.0), self.seed + 9);
        let gold = gold * (1.0 + 0.25 * lock);
        let gold = gold.lerp(BLACK * 2.0, (0.92 * far).max(0.75 * crest));
        blend(&mut c, gold, mane);
        // It covers his ears from in front, but not from behind.
        let [root, tip] = f.ear.map(Vec3::from_array);
        let ear = smooth(20.0, 55.0, along(m, root, tip).0).max(smooth(-262.0, -240.0, m.y));
        let long = 48.0 + 120.0 * smooth(1.10, 1.50, from) + 90.0 * smooth(-225.0, -300.0, m.y) + 20.0 * smooth(190.0, 215.0, m.z);
        hair += mane * long * (0.30 + 0.70 * ear);
        Spot {
            colour: c,
            hair: hair * 0.001 / 1.62,
            rough: 0.62 + 0.38 * groove.max(smooth(-9.0, -3.0, nose)),
        }
    }

    /// Tufts of hair a little darker or paler than their neighbours, `wide` and
    /// `long` in millimetres, that run back from the nose like the hair does.
    pub(crate) fn tufts(&self, m: Vec3, wide: f32, long: f32, key: u64) -> f32 {
        let from = vec3(m.x, 0.0, m.z - 40.0);
        let run = from.length() - 0.6 * m.y;
        let round = from.x.atan2(from.z.abs().max(1.0) * from.z.signum()) * run.max(20.0);
        // At the nose itself they have no direction.
        smooth(24.0, 54.0, from.length()) * noise(vec3(round / wide, run / long, 0.37 * m.y / long), self.seed + key)
    }

    /// Which way the hair of his head lies: back over the face, and then out
    /// from it on all sides, up on the crest and falling at the cheeks.
    pub(crate) fn head_hair(&self, who: Cat, pos: Vec3, bones: &[Bone]) -> Vec3 {
        let f = who.face();
        let one = Self::face_mm(pos / self.size, bones, self.size, f);
        let side = one.x.signum();
        let m = vec3(one.x.abs(), one.y, one.z);
        let m = crate::mask::as_lion(crate::mask::of(who), m);
        let mane = match who {
            Cat::Lion => smooth(0.90, 1.12, edge(m)),
            Cat::Bobcat => 0.3 * smooth(0.92, 1.08, edge(m)) * smooth(160.0, 110.0, m.z),
            Cat::Tiger | Cat::Puma => 0.35 * smooth(0.95, 1.12, edge(m)) * smooth(150.0, 110.0, m.z),
            _ => 0.0,
        };
        let out = vec3(m.x, 0.0, m.z - 70.0).normalize_or(Vec3::Z);
        let fall = smooth(190.0, 60.0, m.z);
        let face = vec3(0.35 * smooth(10.0, 60.0, m.x), -1.0, 0.25 * smooth(40.0, 90.0, m.z) - 0.9 * smooth(44.0, 10.0, m.z) * smooth(-75.0, -45.0, m.y));
        let long = out * vec3(0.95, 1.0, 0.8) + vec3(0.0, -0.55, -0.95 * fall);
        // On the crest it falls back.
        let long = long - Vec3::Y * (0.45 + 0.85 * smooth(-310.0, -390.0, m.y)) * smooth(120.0, 200.0, m.z);
        let way = face.normalize().lerp(long.normalize(), mane);
        let way = way.lerp(vec3(1.05 * m.x / 40.0, 0.55, -1.0), on_chin(m));
        Self::face_way(vec3(way.x * side, way.y, way.z), bones, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Plan, mask};

    #[test]
    fn eyes_lie_where_they_were_measured() {
        for plan in [
            Plan::lion(3),
            Plan::lioness(3),
            Plan::tiger(3),
            Plan::leopard(3),
            Plan::puma(3),
            Plan::bobcat(3),
        ] {
            let who = plan.masked().unwrap();
            let size = plan.skin.size;
            for eye in plan.eyes {
                let at = Skin::face_mm(eye / size, &plan.bones, size, who.face());
                let at = vec3(at.x.abs(), at.y, at.z);
                let ball = Vec3::from_array(mask::ball(mask::of(who)));
                assert!(at.distance(ball) < 4.0, "{who:?}: {at} for {ball}");
            }
        }
    }
}
