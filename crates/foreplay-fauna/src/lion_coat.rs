//! The coat of a male lion's head, painted where photographs have it, in the
//! millimetres of his [`crate::mask`], and the way his mane falls.

use crate::cat_coat::{BLACK, Cat, WHITE, along};
use crate::cats::Face;
use crate::coat::{Skin, Spot, noise, smooth};
use crate::plan::{Bone, bone};
use crate::strokes::{Tone, tones};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec3, vec3};

/// A lion's wrinkles, scars, folds and rows of whiskers, likewise.
static LION: [Tone; 36] = [
    (6.2, 0.70, &[[105.7, -201.5, 116.1], [103.6, -179.7, 100.3], [100.6, -156.2, 87.9], [96.0, -140.8, 74.4], [90.3, -133.3, 58.4]]),
    (3.1, 0.58, &[[34.9, -54.2, 116.5], [40.6, -49.4, 102.7], [45.1, -46.2, 87.2]]),
    (2.1, 0.69, &[[46.2, -50.9, 88.3], [50.0, -63.3, 83.1]]),
    (3.6, 0.52, &[[49.4, -82.0, 100.1], [62.1, -112.7, 87.1], [66.5, -114.6, 76.0]]),
    (2.8, 0.63, &[[62.2, -109.6, 75.8], [71.2, -116.8, 64.8], [76.8, -119.8, 54.2], [79.1, -119.7, 44.3]]),
    (4.1, 0.70, &[[66.4, -106.1, 53.0], [74.8, -113.5, 44.6], [74.2, -99.9, 34.3]]),
    (3.1, 0.46, &[[73.8, -125.3, 86.8], [81.3, -125.9, 71.2]]),
    (13.4, 0.41, &[[74.5, -142.2, 110.5], [84.6, -144.8, 99.5], [84.2, -132.1, 83.1]]),
    (13.4, 0.41, &[[87.5, -156.1, 110.7], [75.2, -133.3, 95.9], [52.2, -84.4, 88.9]]),
    (8.8, 0.39, &[[49.6, -86.6, 101.9], [51.7, -71.8, 80.8], [58.4, -88.5, 60.0]]),
    (2.1, 0.67, &[[57.3, -100.2, 75.4], [67.8, -112.4, 60.7], [74.3, -113.8, 46.2]]),
    (1.8, 0.63, &[[53.1, -71.3, 71.7], [61.5, -94.6, 54.9], [68.9, -100.8, 44.3]]),
    (1.8, 0.58, &[[48.4, -54.9, 82.7], [51.9, -60.1, 69.1]]),
    (3.6, 0.40, &[[100.3, -183.5, 115.0], [97.7, -163.7, 99.9], [94.0, -142.6, 84.4]]),
    (1.5, 0.70, &[[6.8, 6.4, 72.3], [0.0, 5.3, 74.9]]),
    (1.5, 0.70, &[[0.0, 4.4, 76.2], [10.7, 3.7, 76.2]]),
    (1.8, 0.52, &[[45.0, -35.7, 72.9], [44.1, -28.7, 64.5]]),
    (2.8, 0.70, &[[67.1, -59.4, 36.0], [65.0, -46.0, 35.0]]),
    (3.1, 0.70, &[[58.5, -27.3, 32.3], [53.2, -18.3, 31.1]]),
    (2.8, 0.70, &[[50.7, -14.5, 30.6], [47.1, -9.4, 29.8]]),
    (2.8, 0.63, &[[43.1, -4.3, 29.1], [40.0, -0.7, 28.6]]),
    (2.6, 0.70, &[[61.3, -18.6, 19.8], [56.8, -13.0, 18.9]]),
    (2.6, 0.70, &[[52.8, -8.7, 18.2], [48.7, -4.6, 17.5]]),
    (2.1, 0.63, &[[42.0, 1.4, 16.4], [38.5, 4.3, 14.4]]),
    (3.1, 0.40, &[[30.9, 8.8, 15.1], [17.0, 12.1, 11.7]]),
    (2.6, 0.63, &[[61.1, -12.7, 8.3], [48.0, -2.3, 5.0]]),
    (3.1, 0.70, &[[45.1, -6.8, 29.5], [49.5, -14.0, 31.9]]),
    (3.1, 0.70, &[[53.2, -18.3, 31.1], [57.1, -24.7, 32.0]]),
    (3.1, 0.70, &[[61.0, -30.4, 31.5], [64.1, -39.0, 32.7]]),
    (2.8, 0.70, &[[67.7, -49.7, 32.1], [69.1, -59.9, 31.7]]),
    (3.9, 0.46, &[[30.9, 8.8, 16.7], [50.9, -6.2, 16.3], [70.6, -34.8, 18.7]]),
    (3.6, 0.37, &[[38.4, 4.1, 5.3], [55.9, -8.0, 4.5]]),
    (5.4, 0.34, &[[29.1, -190.8, 219.0], [25.5, -155.6, 200.7]]),
    (4.1, 0.40, &[[43.0, -112.6, 144.5], [31.1, -98.2, 153.1]]),
    (4.9, -0.69, &[[87.0, -129.9, 53.8], [103.1, -151.8, 73.6], [109.1, -189.7, 90.0]]),
    (8.8, -0.52, &[[32.1, -125.8, 179.9], [22.1, -112.4, 173.7], [25.1, -97.4, 158.9]]),
];

/// What lies once on the face of a lioness: the line from the eye down beside
/// the bridge, shades of the cheek and the brow, whisker spots, pale edges.
#[rustfmt::skip]
static LIONESS: [Tone; 34] = [
    (1.4, 0.92, &[[33.8, -78.1, 110.7], [32.7, -53.8, 102.7], [32.4, -42.4, 95.5], [35.9, -37.9, 82.9], [40.3, -40.8, 68.7]]),
    (3.9, 0.36, &[[36.2, -47.9, 90.6], [40.2, -42.9, 70.9], [43.4, -36.1, 51.6]]),
    (2.3, 0.36, &[[31.4, -23.1, 81.1], [31.1, -13.1, 69.6], [34.9, -15.1, 55.6]]),
    (5.5, 0.48, &[[0.0, -118.9, 163.5], [0.0, -97.2, 151.0], [0.0, -75.5, 135.5]]),
    (1.6, 0.42, &[[13.4, -111.7, 159.5], [9.9, -97.6, 151.0]]),
    (1.6, 0.42, &[[18.1, -113.1, 159.8], [11.6, -96.4, 150.0]]),
    (2.7, 0.36, &[[37.8, -107.3, 135.8], [51.6, -114.3, 133.9], [66.4, -123.9, 124.3]]),
    (2.7, 0.55, &[[68.7, -124.3, 92.7], [59.3, -115.4, 87.3], [50.2, -102.4, 85.4]]),
    (12.1, 0.36, &[[78.3, -133.2, 95.3], [68.3, -113.4, 70.4], [55.1, -96.1, 60.5]]),
    (3.1, 0.42, &[[69.8, -159.5, 153.0], [87.3, -160.0, 129.6], [98.7, -177.3, 113.6]]),
    (1.2, 0.45, &[[35.3, -13.5, 49.4], [31.6, -2.4, 37.1]]),
    (2.0, -0.55, &[[39.9, -25.1, 51.1], [35.5, -9.4, 40.8], [26.9, 2.9, 36.8]]),
    (3.5, -0.90, &[[70.7, -127.3, 100.5], [58.7, -116.6, 94.0], [38.0, -76.8, 98.7]]),
    (3.1, -0.55, &[[31.4, -78.9, 116.8], [26.5, -60.2, 115.1], [28.0, -45.5, 104.6]]),
    (8.6, -0.70, &[[107.7, -192.6, 93.0], [106.1, -167.8, 41.3], [90.8, -148.4, 17.9], [68.7, -109.4, 14.4]]),
    (7.8, -0.50, &[[105.0, -220.4, 115.6], [107.3, -200.2, 100.9]]),
    (2.1, 0.80, &[[56.2, -35.6, 23.1], [51.6, -23.4, 22.3]]),
    (1.6, 0.75, &[[50.3, -21.2, 22.0], [44.6, -13.0, 20.9]]),
    (2.0, 0.80, &[[42.0, -10.5, 22.9], [35.9, -3.8, 22.1]]),
    (1.6, 0.70, &[[33.1, -1.3, 25.3], [29.1, 2.3, 22.5]]),
    (2.0, 0.75, &[[53.1, -50.5, 37.1], [47.7, -33.5, 39.7]]),
    (1.4, 0.70, &[[44.4, -19.1, 32.7], [40.3, -12.2, 32.2]]),
    (1.4, 0.65, &[[34.5, -4.6, 32.7], [31.0, -0.1, 31.1]]),
    (1.6, 0.65, &[[51.8, -33.7, 31.9], [46.9, -23.8, 33.1]]),
    (1.4, 0.65, &[[51.2, -24.1, 4.9], [45.2, -17.3, 2.3]]),
    (1.4, 0.60, &[[39.2, -8.4, 8.6], [33.5, -4.1, 6.7]]),
    (1.2, 0.85, &[[12.8, -7.8, 87.1], [9.5, -9.0, 88.9]]),
    (1.0, 0.8, &[[7.7, -18.7, 95.5], [8.9, -15.6, 93.4]]),
    (1.8, 0.70, &[[55.2, -48.8, 31.7], [52.2, -34.9, 32.1]]),
    (1.6, 0.60, &[[43.9, -23.0, 38.2], [40.3, -15.2, 36.7]]),
    (2.3, 0.40, &[[27.1, 3.9, 23.5], [12.0, 8.4, 21.9]]),
    (1.8, 0.60, &[[51.6, -21.0, 11.9], [45.5, -13.6, 11.8]]),
    (5.9, 0.35, &[[49.2, -56.1, 47.0], [49.4, -34.2, 36.9]]),
    (4.7, -0.45, &[[37.9, -9.0, 4.1], [29.3, -2.4, 2.7]]),
];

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

/// How much further out than on [`edge`] a lion's mane begins at his temples.
const TEMPLE: f32 = 0.14;

/// Beside the eyes, from the cheekbone up to the ear.
fn temple(m: Vec3) -> f32 {
    smooth(50.0, 80.0, m.x) * smooth(60.0, 95.0, m.z) * smooth(185.0, 160.0, m.z)
}

/// How dark the fur is that lies in the shade behind the edge of the jaw.
pub(crate) fn under_jaw(m: Vec3) -> f32 {
    let below = 0.38 * smooth(-150.0, -215.0, m.y) * smooth(60.0, 0.0, m.z);
    let throat = 0.55 * smooth(-70.0, -86.0, m.z) * smooth(110.0, 70.0, m.x);
    // The neck lies in the shade of the cheeks, close behind them.
    let from = edge(m);
    let behind = 0.36 * smooth(1.08, 1.24, from) * smooth(1.75, 1.40, from) * smooth(125.0, 80.0, m.z);
    below.max(throat).max(behind)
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

/// How much lower the line of the mouth lies at `x` from the middle than the
/// marks have it. The hair of the pads hangs down over the lips, so that the
/// line itself has to lie higher than where a photograph shows it.
pub(crate) fn droop(who: Cat, x: f32) -> f32 {
    let (lift, most) = match who {
        Cat::Tiger => (12.0, 19.0),
        Cat::Puma => (7.0, 5.0),
        Cat::Bobcat | Cat::Lynx => (4.0, 3.5),
        Cat::House => (4.0, 10.0),
        Cat::Lioness => (13.0, 5.5),
        Cat::Leopard => (7.5, 15.0),
        Cat::Lion => (9.0, 6.0),
    };
    // Nearly straight down to both sides on a tiger and a leopard; on the
    // others steeply at first, then level.
    let flat = (1.0 - x.abs() / 42.0).max(0.0);
    let round = if matches!(who, Cat::Tiger | Cat::Leopard) { 1.35 } else { 2.0 };
    most * (1.0 - flat.powf(round)) - lift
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
    let lips = smooth(5.2, 3.0, if matches!(who, Cat::Bobcat | Cat::Lynx | Cat::House) { 1.5 } else { 0.0 } + far + (0.5 + 1.3 * aside) * w + 0.05 * (m.x - 14.0).max(0.0)) * (1.0 - if matches!(who, Cat::Bobcat | Cat::Lynx | Cat::House) { 0.0 } else { 0.45 } * smooth(20.0, 46.0, m.x));
    let below = -5.0 - at.z;
    // How deep it is in the middle, and how far out it runs.
    let (deep, wide) = match who {
        Cat::Tiger => (19.0, 44.0),
        Cat::Leopard => (3.0, 20.0),
        _ => (8.5, 25.0),
    };
    let lower = smooth(1.5, -2.0, below - deep * (1.0 - m.x / wide) + 1.6 * w) * smooth(-3.0, 0.0, below) * smooth(wide + 1.0, wide - 7.0, m.x) * smooth(-25.0, -10.0, m.y);
    // A lion's leather itself runs out to a long point.
    let lion = who == Cat::Lion;
    // The others' ends in a black funnel, widest on a mountain lion.
    let funnel = match who {
        Cat::Puma => 13.0,
        Cat::Lioness => 3.5,
        _ => 8.5,
    };
    let half = if lion { 3.4 } else { 2.8 + funnel * smooth(3.0, 28.0, m.z) };
    let groove = smooth(half + 1.0, half - 1.0, m.x + 0.4 * w.abs()) * smooth(-6.0, -3.0, m.z + droop(who, 0.0)) * if lion { smooth(24.0, 18.0, m.z) } else { smooth(34.0, 28.0, m.z) } * smooth(-22.0, -12.0, m.y);
    let under = smooth(-6.5, -2.5, nose + 0.8 * w) * smooth(47.0, 37.0, m.z) * smooth(-30.0, -18.0, m.y);
    // A mountain lion's and a bobcat's hardly show.
    let shy = match who {
        Cat::Puma => 0.8,
        Cat::Bobcat => 0.65,
        Cat::Lynx => 0.85,
        Cat::House => 0.80,
        Cat::Lioness => 0.60,
        _ => 0.0,
    };
    let lips = lips * (1.0 - shy * smooth(6.0, 24.0, m.x));
    let lower = lower * (1.0 - 1.3 * shy);
    [lips.max(0.9 * lower), groove, under.max(0.9 * smooth(-1.6, -0.2, nose))]
}

/// How dark the hair is under the middle of the mouth: nearly black at the lip,
/// running out hair by hair (`w` is the hair's own) to the tip of the chin.
pub(crate) fn chin_dust(who: Cat, m: Vec3, w: f32) -> f32 {
    let (wide, long) = match who {
        Cat::Tiger => (42.0, 98.0),
        Cat::Leopard => (35.0, 98.0),
        _ => (32.0, 72.0),
    };
    let below = -5.0 - m.z - droop(who, m.x);
    let far = (m.x / wide).hypot(below / long);
    let some = smooth(1.15, 0.1, far);
    (some * (0.60 + 0.75 * w)).clamp(0.0, 0.92) * smooth(-5.0, -1.0, below) * smooth(-100.0, -70.0, m.y)
}

/// The fold where the chin ends and the cheek hangs beside it, `at` mm from the
/// middle at the lip.
pub(crate) fn chin_fold(m: Vec3, at: f32) -> f32 {
    let off = m.x - at - 0.45 * (m.z + 20.0).min(0.0);
    smooth(-3.0, 4.0, off) * (0.45 + 0.55 * smooth(26.0, 6.0, off)) * smooth(70.0, 40.0, off) * smooth(-8.0, -18.0, m.z) * smooth(-84.0, -62.0, m.z)
}

/// Whether a place lies on the chin and the lower lip.
fn on_chin(m: Vec3) -> f32 {
    smooth(12.0, 0.0, m.x - 60.0 - 0.45 * (m.z + 20.0).min(0.0)) * smooth(-106.0, -52.0, m.y) * smooth(-104.0, -80.0, m.z) * smooth(0.0, -9.0, m.z + 0.0035 * m.x * m.x)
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
        let wolf = self.name == "male grey wolf";
        if !wolf && self.masked().is_none() || far[0].min(far[1]) < 3.1 * self.eye_radius {
            return None;
        }
        let s = self.skin.at(pos, normal, bone::HEAD, &self.bones);
        // (A small cat's hair is not made shorter than it is.)
        Some((s.colour, s.hair * self.skin.size.max(1.0), s.rough))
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
        let low = low + (blunt - low) * smooth(1.0, 0.6, open) * if (open - 0.25).abs() < 0.01 { 0.35 } else { 1.0 };
        let roof = curve(m.x, &[[0.0, 0.0], [6.0, 22.0], [9.0, 35.0], [12.0, 41.0], [20.0, 47.0], [28.0, 48.5], [30.0, 70.0], [46.0, 70.0]]);
        // Other cats show less of the black slits.
        let shut = (1.0 - open) * (roof.min(48.5) - low).max(0.0);
        let (low, roof) = (low + 0.35 * shut, if m.x < 29.0 { roof - 0.45 * shut } else { roof - 24.0 * (1.0 - open) });
        let out = 46.0 - 14.5 * (1.0 - open);
        // Beside the leather their slits run out thin.
        let top = top - 7.0 * (1.0 - open) * smooth(12.0, 25.0, m.x);
        let bare = (top - m.z).min(m.z - low).min(out - m.x).min(m.y + 30.0);
        if bare > 0.0 {
            // Black in the nostrils and out along their slits.
            let wing = smooth(1.5, -1.5, m.z - roof);
            let grain = noise(m / 2.2, self.seed + 3);
            let flesh = leather * (1.0 + 0.6 * p.mottle) * (1.0 - 0.65 * smooth(0.15, 0.55, grain));
            let rim = smooth(2.0 + 2.5 * open, 0.5, bare) * (0.45 + 0.55 * open);
            Ok(Spot {
                // A male's are black all over beside the leather.
                colour: flesh.lerp(BLACK * if open >= 1.0 { 0.35 } else { 0.9 }, (0.10 + 0.88 * wing).max(0.70 * rim).max(if open >= 1.0 { smooth(9.0, 15.0, m.x) * wing } else { 0.0 })),
                hair: 0.0,
                rough: 0.46 + 0.54 * wing,
            })
        } else {
            Err(bare)
        }
    }

    /// The face up to the mane, and the mane as far as the neck.
    pub(crate) fn lion_head(&self, p: &Place, m: Vec3, f: &Face, male: bool) -> Spot {
        let true_mm = vec3(m.x.abs(), m.y, m.z);
        let m = crate::mask::as_lion(if male { crate::mask::LION } else { crate::mask::LIONESS }, m);
        let m = vec3(m.x.max(0.0), m.y, m.z);
        let (leather, open) = if male { (vec3(0.078, 0.050, 0.041), 1.0) } else { (vec3(0.215, 0.100, 0.074), 0.25) };
        // His is a little narrower than the one it was traced from.
        let at = vec3(m.x * if male { 1.06 } else { 1.0 }, m.y, m.z);
        let nose = match self.lion_nose(p, at, leather, open) {
            Ok(nose) if p.on == bone::HEAD => return nose,
            Ok(_) => -9.0,
            Err(far) => far,
        };
        let fine = noise(m / 5.0, self.seed + 1);
        let some = noise(m / 14.0, self.seed + 2);
        let own = p.w * 2.0 + some * 3.0;
        let tan = vec3(0.550, 0.375, 0.195).lerp(vec3(0.370, 0.275, 0.175), self.tint);
        let tan = if male { tan } else { vec3(0.338, 0.200, 0.100) };
        let pale = vec3(0.560, 0.450, 0.300);
        let soot = vec3(0.150, 0.112, 0.078);
        let mut c = tan * (1.0 + 0.4 * p.mottle + 0.10 * fine);
        // Hair lies short and close all over the face.
        let mut hair = 3.6 + 7.4 * smooth(-60.0, -170.0, m.y);

        // Grizzled over the forehead and down the bridge.
        let over = smooth(120.0, 190.0, m.z) * smooth(60.0, 20.0, m.x + own);
        blend(&mut c, soot, over * smooth(0.0, 0.7, some + 0.5 * fine) * if male { 0.45 } else { 0.62 });
        let bridge = smooth(40.0, 24.0, m.x) * smooth(-110.0, -70.0, m.y) * smooth(60.0, 76.0, m.z);
        blend(&mut c, soot, bridge * smooth(-0.1, 0.8, some + 0.4 * fine) * if male { 0.35 } else { 0.25 });
        if !male {
            // Hers is a warm brown from the eyes to the nose, as on the photograph.
            let brown = smooth(46.0, 30.0, m.x + 0.6 * own) * smooth(-8.0, -26.0, m.y) * smooth(50.0, 66.0, m.z) * smooth(178.0, 138.0, m.z);
            blend(&mut c, vec3(0.200, 0.106, 0.052) * (1.0 + 0.25 * fine), brown * 0.72);
        }
        // A pale rim over the nose.
        blend(&mut c, pale * 0.92, smooth(84.0, 66.0, m.z + own) * smooth(-34.0, -14.0, m.y) * if male { 0.65 } else { 0.22 });
        // Pale over the inner corner of each eye, with a rusty spot in it.
        let brow = near(vec3(m.x, -125.0 + 0.04 * (m.y + 125.0), m.z), &[[47.0, -125.0, 156.0], [44.0, -125.0, if male { 174.0 } else { 166.0 }]]);
        blend(&mut c, pale, smooth(26.0, 9.0, brow + own) * 0.60);
        blend(&mut c, if male { vec3(0.360, 0.165, 0.040) } else { vec3(0.250, 0.130, 0.045) }, smooth(11.5, 4.5, brow + 0.9 * own + 0.25 * (172.0 - m.z).clamp(0.0, 20.0)) * 0.94);
        // The dark line up the middle of the forehead.
        let line = smooth(6.5, 2.4, (m.x * p.q.x.signum() - 3.4 * noise(vec3(3.0, 7.0, m.z / 26.0), self.seed + 8)).abs() + 1.8 * (0.5 + noise(vec3(9.0, 2.0, m.z / 9.0), self.seed + 8)).max(0.0) + 0.4 * own.abs()) * smooth(146.0, 176.0, m.z + 9.0 * p.w) * smooth(232.0, 205.0, m.z);
        blend(&mut c, BLACK * 1.6, line * if male { (0.86 + 0.4 * fine).clamp(0.4, 0.97) } else { (0.60 + 0.7 * fine + 0.3 * some).clamp(0.20, 0.85) });
        // Sooty under the eyes and down the hollow beside the bridge.
        let hollow = near(m, &[[56.0, -108.0, 96.0], [66.0, -108.0, 66.0], [72.0, -100.0, 34.0]]);
        blend(&mut c, soot * 1.25, if male { 0.36 } else { 0.30 } * smooth(40.0, 10.0, hollow + 2.4 * own) * (0.60 + 0.45 * fine + 0.35 * some).clamp(0.05, 0.92));
        let crease = near(m, &[[45.0, -106.0, 112.0], [44.0, -88.0, 100.0], [46.0, -62.0, 82.0], [50.0, -38.0, 62.0]]);
        blend(&mut c, soot * 0.6, smooth(if male { 7.0 } else { 13.0 }, 1.5, crease + 0.6 * own) * if male { 0.30 } else { 0.26 });
        // White under the lower lid.
        let under = near(m, &[[48.0, -112.0, 112.0], [60.0, -124.0, 116.5], [73.0, -138.0, 123.0], [86.0, -153.0, 132.0]]);
        blend(&mut c, vec3(0.72, 0.64, 0.54), smooth(10.5, if male { 6.0 } else { 4.0 }, under + 0.5 * own) * if male { smooth(41.0, 49.0, m.x) } else { smooth(47.0, 57.0, m.x) } * if male { 0.97 } else { 0.80 * smooth(86.0, 74.0, m.x) });

        // Patches of darker, greyer hair all over.
        let patch = noise(m / 21.0, self.seed + 5) + 0.6 * noise(m / 9.0, self.seed + 6);
        blend(&mut c, vec3(0.215, 0.160, 0.110), smooth(0.05, 0.75, patch) * if male { 0.42 - 0.27 * smooth(52.0, 36.0, m.x) } else { 0.26 } * smooth(40.0, 70.0, m.z) * smooth(12.0, 26.0, brow));

        // White pads, yellower above and behind, with rows of dark dots.
        let pads = smooth(-86.0, -58.0, m.y) * smooth(58.0, 40.0, m.z);
        blend(&mut c, if male { vec3(0.500, 0.345, 0.185) } else { vec3(0.430, 0.265, 0.130) }, pads * 0.70);
        let white = smooth(if male { 42.0 } else { 48.0 }, 24.0, m.z + 0.55 * m.x + own * if male { 1.0 } else { 2.2 }) * smooth(-80.0, -50.0, m.y);
        blend(&mut c, WHITE * 1.22, white * if male { 0.95 } else { 0.90 });
        // What lies on it once.
        {
            let side = p.q.x.signum() * smooth(4.0, 22.0, true_mm.x);
            let slant = crate::mask::before(if male { crate::mask::LION } else { crate::mask::LIONESS }, true_mm) + side * 2.0 * vec3(0.0, noise(true_mm / 25.0, self.seed + 13), noise(true_mm / 25.0, self.seed + 14));
            let [dark, light] = tones(if male { &LION } else { &LIONESS }, vec3(0.0, -134.0, 46.0), slant, 1.2 * p.w + 1.5 * noise(true_mm / 4.0, self.seed + 12));
            // What was shadow beside her bridge on the photograph is relief here.
            let beside = smooth(28.0, 36.0, m.x) * smooth(60.0, 50.0, m.x + 0.6 * (m.z - 108.0).max(0.0)) * smooth(52.0, 62.0, m.z) * smooth(140.0, 126.0, m.z);
            let dark = dark * if male { 1.0 } else { (1.0 - 0.80 * beside) * (1.0 - 0.60 * smooth(58.0, 68.0, m.x) * smooth(40.0, 54.0, m.z) * smooth(112.0, 100.0, m.z)) };
            blend(&mut c, vec3(0.660, 0.530, 0.375), light);
            let ink = vec3(0.190, 0.125, 0.075).lerp(vec3(0.030, 0.022, 0.018), smooth(0.50, 0.85, dark));
            blend(&mut c, ink, dark * (0.95 + 0.35 * fine).clamp(0.4, 1.0));
        }
        if !male {
            // Rows of short dark dashes, from which the whiskers grow.
            hair += 6.0 * smooth(22.0, 6.0, m.z) * smooth(-8.0, -2.0, m.z + droop(Cat::Lioness, m.x)) * smooth(-90.0, -60.0, m.y) * smooth(8.0, 20.0, m.x);
            let row = (m.z - 17.0 + 0.10 * m.y) / 8.5;
            let step = (m.x - 0.55 * m.y) / 12.0 + 0.5 * row.round();
            let dot = ((row - row.round()) * 1.5).hypot(0.75 * (step - step.round()));
            blend(&mut c, soot * 0.45, smooth(0.34, 0.14, dot + 0.05 * p.w) * smooth(20.0, 30.0, m.x) * smooth(-70.0, -52.0, m.y) * smooth(2.7, 2.2, row.abs()) * 0.80);
        }

        // Golden cheeks.
        let cheek = smooth(0.72, 1.0, edge(m)) * smooth(110.0, 70.0, m.z);
        blend(&mut c, if male { vec3(0.500, 0.325, 0.150) } else { vec3(0.560, 0.420, 0.270) }, cheek * 0.70);

        // The beard: white, grizzled close under the lip.
        let chin = on_chin(m + Vec3::X * 9.0);
        blend(&mut c, WHITE * 1.55, chin);
        blend(&mut c, soot * 0.6, chin_dust(if male { Cat::Lion } else { Cat::Lioness }, m, p.w) * if male { 0.32 } else { 0.25 });
        c *= 1.0 - 0.35 * chin_fold(m, 60.0);
        hair += chin * if male { 6.0 + 12.0 * smooth(-22.0, -48.0, m.z) } else { 4.0 + 9.0 * smooth(-12.0, -40.0, m.z) } * (0.8 + 0.4 * p.w);

        // Black lips, a loose fold at the corner.
        let who = if male { Cat::Lion } else { Cat::Lioness };
        let [lips, groove, _] = mouth(who, m, p.w, nose, if male { 52.0 } else { 45.0 });
        // Hers is a dark line in the middle only, lost in the hair to both sides.
        let lips = if male { lips } else { lips * (1.0 - 0.85 * smooth(14.0, 36.0, m.x + 3.0 * p.w)) };
        blend(&mut c, BLACK * 0.4, lips);
        hair *= 1.0 - 0.9 * smooth(0.55, 1.0, lips);

        // Dark close round the leather.
        blend(&mut c, soot * 0.6, smooth(if male { -3.0 } else { -1.6 }, -0.4, nose) * if male { 0.75 } else { 0.15 });

        // The groove from the nose to the lip.
        blend(&mut c, BLACK * 0.5, groove);
        hair *= 1.0 - 0.8 * groove;

        if !male {
            // Longer behind the cheeks, and paler down to the throat.
            let from = edge(m) + 0.03 * p.w + 0.04 * some;
            hair += 7.0 * smooth(0.95, 1.25, from);
            blend(&mut c, vec3(0.640, 0.520, 0.380), smooth(0.70, 1.00, from) * smooth(1.45, 1.05, from) * smooth(150.0, 60.0, m.z) * 0.50 * (1.0 - chin));
            blend(&mut c, pale, smooth(20.0, -40.0, m.z) * smooth(-60.0, -100.0, m.y) * 0.5 * (1.0 - chin));
            return Spot {
                colour: c * (1.0 - under_jaw(m)),
                hair: hair * 0.001 / 1.45,
                rough: 0.62,
            };
        }

        // The mane, golden round the face and dark on the crest and behind.
        // A tuft of it comes down the middle of the forehead.
        let tuft = smooth(30.0, 3.0, m.x + 6.0 * some) * smooth(172.0, 200.0, m.z);
        // Beside the eyes it begins further out, so that the temples are bare.
        let from = edge(m) + 0.07 * p.w + 0.07 * some + 0.16 * tuft - TEMPLE * temple(m);
        let mane = smooth(0.99, 1.25, from) * (1.0 - chin);
        let crest = smooth(24.0, 6.0, m.x + 8.0 * some) * smooth(205.0, 232.0, m.z);
        // Browner over the whole top of the head than beside the cheeks.
        let above = smooth(178.0, 214.0, m.z + 10.0 * some);
        let far = self.mane_dark(true_mm).max(0.62 * crest).max((0.52 + 0.24 * smooth(-215.0, -300.0, m.y)) * above);
        let gold = self.mane_tone(true_mm, far);
        blend(&mut c, gold, mane);
        // It covers his ears from in front, but not from behind.
        let [root, tip] = f.ear.map(Vec3::from_array);
        let ear = smooth(20.0, 55.0, along(m, root, tip).0).max(smooth(-262.0, -240.0, m.y));
        let long = 44.0 + 46.0 * smooth(1.10, 1.50, from) + 26.0 * smooth(-225.0, -300.0, m.y) + 34.0 * smooth(55.0, 100.0, m.x) * smooth(150.0, 80.0, m.z) + 74.0 * smooth(178.0, 212.0, m.z) * smooth(1.00, 1.22, from) * (1.0 - 0.55 * smooth(-250.0, -330.0, m.y));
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
        let mut m = vec3(one.x.abs(), one.y, one.z);
        if who == Cat::Lynx {
            m = crate::mask::over(crate::mask::LYNX, m).1;
        }
        let own = m;
        let m = crate::mask::as_lion(crate::mask::of(who), m);
        let mane = match who {
            Cat::Lion => smooth(0.90, 1.12, edge(m) - TEMPLE * temple(m)),
            Cat::Lynx => 0.85 * smooth(0.98, 1.16, edge(m)) * smooth(150.0, 90.0, m.z),
            Cat::Bobcat => 0.3 * smooth(0.92, 1.08, edge(m)) * smooth(160.0, 110.0, m.z),
            Cat::Tiger => 0.90 * smooth(0.88, 1.08, edge(m)) * smooth(160.0, 110.0, m.z),
            Cat::Puma => 0.35 * smooth(0.95, 1.12, edge(m)) * smooth(150.0, 110.0, m.z),
            _ => 0.0,
        };
        let out = vec3(m.x, 0.0, m.z - 70.0).normalize_or(Vec3::Z);
        let fall = smooth(190.0, 60.0, m.z);
        let face = vec3(0.35 * smooth(10.0, 60.0, m.x), -1.0, 0.25 * smooth(40.0, 90.0, m.z) - 0.9 * smooth(44.0, 10.0, m.z) * smooth(-75.0, -45.0, m.y));
        let wide = if who == Cat::Lion { 1.20 } else { 0.95 };
        let long = out * vec3(wide, 1.0, 0.8) + vec3(0.0, -0.55, -0.95 * fall);
        // On the crest it falls back.
        let long = long - Vec3::Y * (0.45 + 0.85 * smooth(-310.0, -390.0, m.y)) * smooth(120.0, 200.0, m.z);
        let way = face.normalize().lerp(long.normalize(), mane);
        let out = if who == Cat::Lynx { 0.10 } else { 0.55 };
        let way = way.lerp(vec3(1.05 * m.x / 40.0, out, -1.0), on_chin(m));
        let way = if who == Cat::Lynx { Self::lynx_way(own, way) } else { way };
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
            Plan::lynx(3),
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
