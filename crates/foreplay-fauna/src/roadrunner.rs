//! The greater roadrunner. Bill, shank, wing, tail and weight are the means of
//! five measured ones (AVONET): 57.8 mm of bill from the skull, 35.4 from the
//! nostril, 12.5 deep; a shank of 59.5, a wing of 181 from the wrist, a tail of
//! 287, 376 g. The outline is read off one photograph from the side of a wild
//! one on the run (iNaturalist 200370965), its face off one that was given away
//! (2663818). Span and length are those of the books, 0.56 and 0.57 m. Guessed
//! are the size of the ball of the eye and how wide head and body are.

use crate::beak::{Bill, Lid, clouds, seam, sheets, slit, stubs};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Face, Hair, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH,
    Tail,
};
use crate::fowl::{Cut, Fan};
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_motion::animal::air;

const BRONZE: Vec3 = Vec3::new(0.078, 0.052, 0.034);
const INK: Vec3 = Vec3::new(0.013, 0.013, 0.018);
const WHITE: Vec3 = Vec3::new(0.660, 0.620, 0.550);
const BUFF: Vec3 = Vec3::new(0.430, 0.265, 0.140);
/// The loose feathers of breast and belly.
const DUN: Vec3 = Vec3::new(0.400, 0.340, 0.270);

/// The outer feathers of the tail hang below the middle ones, each a little
/// shorter; seen from the side they lie one under the other.
const TRAIN: &[Fan] = &[Fan {
    from: &[[-228.0, -72.0, 4.0], [-290.0, -73.0, 6.0], [-360.0, -72.0, 9.0], [-430.0, -68.0, 12.0], [-485.0, -62.0, 14.0]],
    to: &[[-226.0, -78.0, 9.0], [-280.0, -86.0, 14.0], [-335.0, -96.0, 21.0], [-390.0, -106.0, 28.0], [-436.0, -113.0, 34.0]],
    many: 4,
    half: [15.0, 13.0],
    kind: TAIL,
    tip: 0.25,
    lean: [0.5, 0.9],
    open: 0.0,
}];

static ARM: Arm = Arm {
    shoulder: vec3(27.0, -34.0, -86.0),
    front: &[
        [-20.0, 22.0],
        [16.0, 8.0],
        [40.0, 1.0],
        [78.0, -2.0],
        [96.0, -5.0],
        [112.0, -3.0],
    ],
    thick: &[
        [-20.0, 14.0],
        [16.0, 11.0],
        [40.0, 8.0],
        [78.0, 4.5],
        [112.0, 1.6],
    ],
    chord: 88.0,
    elbow: 40.0,
    wrist: 78.0,
    tips: 112.0,
    size: 0.42,
};

/// Raised but still swept back, between the two photographed poses.
const CREST: [f32; 3] = [0.14, 0.21, 15.0];

/// The pale tips in iNaturalist 200370965, frame 353506088, sit on
/// overlapping vanes. Tight rows on the cheeks widen into longer striped
/// neck feathers. Length, lift and comb are estimates in the bill frame.
fn contour(q: f32, r: f32) -> Option<Cut> {
    if q >= 1.0 {
        return None;
    }
    let side = r.abs();
    // Lengthen the streaks below the eye sooner than the short
    // speckled feathers on the crown.
    let throat = smooth(1.05, 1.65, side);
    let neck = smooth(0.08, 0.75, q + 0.12 * throat);
    let [at, width, _] = CREST;
    let crest = smooth(1.24, 0.74, side) * smooth(width, 0.30 * width, (q - at).abs());
    // The closed vane sets its own rise. Match the long crest on the
    // crown without lifting the short feathers above the eye.
    let long = 5.2 + 15.6 * neck;
    // Downy edges show between the closed streaks on the side of the
    // throat. Keep the same roots and silhouette. Only scattered vanes
    // open into separate barbs, tapering away at the eye and shoulder.
    let bib = throat * smooth(0.15, 0.36, q) * smooth(1.0, 0.82, q);
    let tuft = stubs(vec2(98.0 * q, 20.0 * side), 3.0);
    Some(Cut {
        long,
        half: 1.38 + 2.60 * neck + 1.05 * crest,
        point: 0.25 + 0.23 * neck + 0.16 * crest,
        loose: 0.36 + 0.16 * neck + bib * (0.12 + 0.36 * tuft),
        fall: -0.12 * neck * smooth(0.6, 1.3, side) * smooth(3.1, 2.5, side),
        lift: 0.60 + 3.35 * neck + 26.0 * crest,
        base: 0.2,
        comb: 1.50 + 0.30 * neck,
        lock: (0.14 + 0.30 * throat) * smooth(0.1, 0.38, q),
    })
}

fn paint(s: Spot) -> Vec3 {
    let tone = 0.86 + 0.28 * s.own;
    let odd = s.own - 0.5;
    let hem = smooth(0.62, 0.90, s.v.abs() + 0.10 * odd);
    let end = smooth(0.84, 0.95, s.u + 0.06 * odd);
    // Every wavy barb of its hem ends white.
    let pale = WHITE.lerp(BUFF, 0.25 + 0.5 * s.own);
    match s.kind {
        COVERT | UPPER_COVERT => {
            // A white hem round the end of each.
            let drop = smooth(0.45, 0.70, s.v + 0.10 * odd) * smooth(0.45, 0.70, s.u) + 0.7 * smooth(0.90, 0.95, s.u) * smooth(-0.4, 0.2, s.v);
            let drop = drop.min(1.0);
            BRONZE.lerp(INK, 0.45 * smooth(0.2, 0.7, s.u)).lerp(WHITE, 0.75 * drop) * tone
        }
        TERTIAL => BRONZE.lerp(INK, 0.25 * smooth(0.5, 0.0, s.v.abs())).lerp(pale, 0.80 * hem.max(0.6 * end)) * tone,
        HAND_QUILL | QUILL | ARM_QUILL => {
            // A white bar across the hand, and white ends.
            let hand = s.kind == HAND_QUILL;
            let bar = if hand { smooth(0.40, 0.46, s.u) * smooth(0.60, 0.54, s.u) } else { 0.0 };
            INK.lerp(BRONZE, 0.35).lerp(WHITE, 0.90 * bar.max(end)) * tone
        }
        LINING => INK.lerp(DUN, 0.45) * tone,
        TAIL => {
            // Two bronze ones above, the others black with a green shine and
            // broad white ends.
            let mid = smooth(1.5, 0.5, s.count as f32);
            let c = vec3(0.010, 0.016, 0.018).lerp(BRONZE, 0.85 * mid);
            let tip = smooth(0.86, 0.90, s.u + 0.02 * odd) * (1.0 - 0.75 * mid);
            c.lerp(WHITE, (0.55 * hem * smooth(0.9, 0.4, s.u)).max(0.95 * tip)) * tone
        }
        THIGH => DUN * tone,
        kind => {
            let r = s.r;
            // A dark drop down each feather between buff and white hems, so
            // that neck and breast are streaked; the belly is plain.
            let belly = smooth(1.05, 1.32, s.q + 0.10 * odd) * smooth(1.35, 1.75, r + 0.2 * odd);
            let low = smooth(0.86, 1.06, s.q + 0.10 * odd) * smooth(2.0, 2.6, r);
            let plain = belly.max(low);
            let back = smooth(0.7, 1.1, s.q) * smooth(1.6, 1.2, r);
            let hems = WHITE.lerp(BUFF, (0.70 * smooth(0.12, 0.45, s.q) * smooth(1.35, 1.0, s.q) + 0.5 * odd).clamp(0.0, 1.0));
            let core = INK.lerp(BRONZE, (0.25 + 0.75 * back).min(1.0));
            // On a cheek vane the dark shaft fills the middle. The white
            // edges meet at the end of a few of the shorter feathers.
            let cheek = smooth(0.94, 0.52, s.q);
            let width = 0.40 + 0.08 * cheek + 0.24 * odd;
            let tip = smooth(0.84, 0.98, s.u);
            let vane = smooth(width, width + 0.14, s.v.abs() + 0.10 * tip);
            let hem = smooth(0.36, 0.48, s.v.abs() + 0.10 * smooth(0.90, 1.0, s.u) + 0.14 * odd);
            let wide = hem + (vane - hem) * smooth(1.0, 0.76, s.q);
            // The pale margins on the throat disappear into the soft barbs.
            // Keep the streak down the middle and the pale tip visible.
            let bib = smooth(1.12, 1.70, r) * smooth(0.12, 0.38, s.q) * smooth(1.0, 0.78, s.q);
            let haze = bib * (0.38 - 0.15 * tip + 0.12 * odd);
            let c = core.lerp(hems, wide * (1.0 - 0.45 * back) * (1.0 - haze));
            // The crown is blue black with a fine spot at the end of each.
            let crown = smooth(0.52, 0.42, s.q) * smooth(1.44, 1.05, r + 0.2 * odd);
            let spot = smooth(0.68, 0.30, s.v.abs()) * smooth(0.78, 0.84, s.u);
            let front = smooth(0.44, 0.16, s.q + 0.08 * odd);
            let crest = vec3(0.012, 0.013, 0.024).lerp(BUFF.lerp(WHITE, 0.4), spot * front * smooth(1.05, 0.75, s.own + 0.5 * smooth(0.10, 0.30, s.q)));
            let c = c.lerp(crest, crown);
            // Chin and throat are whitish.
            let chin = smooth(0.42, 0.20, s.q) * smooth(2.2, 2.7, r);
            let c = c.lerp(WHITE * 0.85, 0.75 * chin);
            let c = c.lerp(DUN * (0.92 + 0.16 * s.u), plain);
            c * if kind == MANTLE { tone } else { 0.92 * tone }
        }
    }
}

/// Behind the eye a stripe of naked skin, pale blue and then orange, which
/// the feathers mostly hide.
const STRIPE: [Vec2; 4] = [
    Vec2::new(-7.5, 9.2),
    Vec2::new(-15.0, 8.9),
    Vec2::new(-22.0, 6.0),
    Vec2::new(-28.0, -3.0),
];

/// How far a place lies within that stripe, and how far back.
fn stripe(q: Vec3) -> (f32, f32) {
    let p = vec2(q.z, q.y);
    let mut best = (f32::MAX, 0.0);
    for i in 0..3 {
        let (a, b) = (STRIPE[i], STRIPE[i + 1]);
        let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
        let d = p.distance(a.lerp(b, t));
        if d < best.0 {
            best = (d, i as f32 + t);
        }
    }
    (1.7 - 0.25 * best.1 - best.0, best.1)
}

/// Black bristles round the root of the bill and under the chin.
fn hair(q: Vec3) -> Hair {
    let on = smooth(4.0, 14.0, q.z) * smooth(36.0, 24.0, q.z);
    let low = q.y < 0.0;
    Hair {
        many: 0.10 * on,
        long: if low { 9.0 } else { 6.5 },
        way: if low { vec2(0.75, -0.65) } else { vec2(0.35, 0.95) },
        stand: 0.65,
        colour: if low { vec3(0.30, 0.25, 0.19) } else { INK },
    }
}

const HOLE: [[f32; 2]; 2] = [[33.0, 6.2], [28.0, 5.4]];

/// Slate grey, paler along the edges.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let side = vec2(q.z, q.y);
    let cloud = clouds(side * 0.25);
    let grey = vec3(0.190, 0.190, 0.195) * (1.0 + 0.10 * cloud + 0.08 * sheets(q));
    let pale = vec3(0.330, 0.320, 0.300) * (1.0 + 0.08 * cloud);
    let dark = vec3(0.060, 0.060, 0.064);
    let c = if upper {
        let c = pale.lerp(grey, smooth(0.05, 0.55, h)).lerp(dark, 0.40 * smooth(0.75, 1.0, h));
        c * (1.0 - 0.93 * slit(q, HOLE[0], HOLE[1], [0.8, 1.3]))
    } else {
        pale.lerp(grey, 0.35)
    };
    let dirt = smooth(0.15, 0.60, clouds(side * 0.5 + 7.0));
    let c = c.lerp(vec3(0.200, 0.150, 0.105), 0.22 * dirt);
    c.lerp(vec3(0.240, 0.190, 0.130), 0.6 * smooth(63.0, 68.0, q.z)) * (1.0 - 0.45 * smooth(0.08, 0.0, h))
}

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let edge = 0.18 * smooth(0.10, 0.0, h) * smooth(66.0, 56.0, q.z) + 0.025 * sheets(q);
    if upper {
        edge + 0.9 * slit(q, HOLE[0], HOLE[1], [0.8, 1.3])
    } else {
        edge + 0.10 * seam(q.y + 0.5, 0.5) * smooth(50.0, 30.0, q.z)
    }
}

/// The pale skin follows the inner and lower lid only. Estimated from
/// frame 353506088, with the arc based on the outer edge of Lid::at in
/// the standing bill frame. It ends before the mouth and blue stripe.
fn eyepatch(q: Vec3) -> f32 {
    let arc = &[[2.3, 11.4], [3.7, 8.0], [2.4, 4.5], [-0.2, 2.3], [-4.8, 1.7]];
    let width = 0.58 + 0.87 * smooth(-3.8, 2.0, q.z);
    width * smooth(12.0, 9.0, q.y) - crate::beak::near(arc, vec2(q.z, q.y))
}

/// Follow the outer lid in the bill frame. Its edge is about 6 mm
/// from the eye center and extends another 0.7–1 mm at the corners.
/// The lighter folds in frame 353506088 taper into the darker brow.
/// Their spacing and relief are estimates. Keep the feather roots fixed.
fn orbital(q: Vec2) -> (f32, f32) {
    let p = q - vec2(-3.3, 7.9);
    let dir = p.normalize_or_zero();
    let radius = 6.0 + 0.85 * dir.x.powi(8);
    let out = p.length() - radius;
    let front = smooth(-0.85, 0.62, dir.x - 0.48 * dir.y);
    let lower = smooth(0.40, -0.70, dir.y);
    let light = (0.30 + 0.70 * front) * (0.58 + 0.42 * lower);
    let arc = out + 0.13 * dir.x * dir.y + 0.06 * dir.y;
    let fade = smooth(1.0 + 1.0 * front, 0.20, out) * smooth(-1.25, -0.28, out);
    let folds = (7.0 * arc + 0.7 * dir.x).cos();
    (fade * light, folds)
}

fn skin(q: Vec3) -> (Vec3, f32) {
    let side = vec2(q.z, q.y);
    let grain = stubs(side + 0.3 * q.x, 0.55);
    let (on, back) = stripe(q);
    let blue = vec3(0.260, 0.420, 0.560).lerp(vec3(0.620, 0.660, 0.660), smooth(0.35, 0.0, back));
    let c = blue.lerp(vec3(0.520, 0.120, 0.018), smooth(1.55, 1.95, back));
    let c = vec3(0.075, 0.085, 0.105).lerp(c, smooth(-1.2, 0.2, on));
    let (light, folds) = orbital(side);
    let silver = vec3(0.61, 0.56, 0.46) * (0.90 + 0.10 * folds);
    let colour = (c * (0.86 + 0.24 * grain)).lerp(silver, light);
    let relief = 0.12 * grain * (1.0 - light) + (0.18 + 0.04 * folds) * light;
    (colour, relief)
}

/// In iNaturalist 200370965, frame 353506088, the pale ring peaks
/// about 35 px from the center at 938 px to the bill tip. Its apparent
/// width at half brightness is ~3 px toward the bill, ~6 px behind.
/// Allow for refraction. Keep the dark iris visible outside that ring.
pub(crate) fn collarette(iris: Vec3, p: Vec2, pupil: f32) -> Vec3 {
    let r = p.length();
    let dir = p.normalize_or_zero();
    // The pale band tapers on the bill side. Its edge follows the
    // iris fibers, without carrying bright flecks across the dark zone.
    let rear = 0.5 - 0.5 * dir.x;
    let width = 0.021 + 0.020 * rear;
    let offset = 0.056 + 0.006 * dir.y + 0.003 * clouds(dir * 2.0);
    let band = smooth(1.45, 0.45, (r - pupil - offset).abs() / width);
    let cream = vec3(0.30, 0.24, 0.16) * (0.52 + 0.48 * rear - 0.14 * dir.y);
    // The warm brown is concentrated near the limbus. A broad change
    // in pigment winds slightly as the fibers spread toward the rim.
    let outer = smooth(0.58, 0.69, r) * smooth(0.93, 0.80, r);
    let flow = Vec2::from_angle(1.6 * r).rotate(dir);
    let bronze = vec3(0.044, 0.022, 0.010) * (0.83 + 0.17 * flow.x);
    let dark = vec3(0.004, 0.002, 0.001) + 0.18 * iris.min(bronze);
    // The reference turns from near-black to warm gray at roughly
    // 1.6 times the cream ring radius. Keep the inner crescent dark
    // and taper again at the limbus. This is an albedo estimate.
    let edge = smooth(0.635, 0.83, r) * smooth(1.0, 0.91, r);
    let ash = vec3(0.148, 0.136, 0.115) * (0.92 + 0.08 * flow.y);
    (dark + outer * bronze + edge * ash).lerp(cream, band)
}

pub static ROADRUNNER: Kind = Kind {
    name: "greater roadrunner",
    who: foreplay_eyes::AnimalEye::Roadrunner,
    stand: Shape {
        line: &[
            [1.6, 6.5, 20.1, 12.4, 9.5],
            [-3.5, -8.3, 25.5, 17.6, 13.0],
            [-17.2, -26.0, 28.8, 22.3, 16.7],
            [-34.0, -51.3, 34.2, 36.7, 25.8],
            [-52.1, -76.6, 48.4, 52.1, 35.4],
            [-63.8, -102.5, 58.0, 60.3, 40.4],
            [-70.7, -132.5, 60.9, 58.7, 42.7],
            [-71.3, -163.8, 57.3, 54.6, 40.9],
            [-67.6, -191.9, 39.6, 39.1, 34.5],
            [-63.6, -213.6, 22.3, 22.3, 24.0],
            [-61.8, -226.2, 15.5, 15.5, 20.0],
            [-60.9, -236.4, 10.3, 10.3, 17.0],
            [-61.9, -261.4, 9.0, 9.0, 17.0],
            [-63.9, -296.4, 5.0, 5.0, 19.0],
            [-66.9, -346.4, 3.0, 3.0, 20.0],
            [-69.9, -406.4, 2.0, 2.0, 20.0],
        ],
        marks: [98.0, 240.0, 258.0],
        bow: 0.0,
    },
    fly: Shape {
        line: &[
            [0.1, 7.7, 17.6, 10.8, 11.5],
            [-1.3, 1.0, 19.8, 15.4, 12.8],
            [-2.7, -6.8, 21.9, 19.9, 13.2],
            [-3.9, -15.5, 24.3, 23.7, 13.2],
            [-5.0, -25.3, 25.9, 25.9, 13.0],
            [-6.0, -36.4, 27.9, 27.9, 13.5],
            [-6.9, -48.2, 31.1, 31.1, 16.0],
            [-7.6, -60.3, 35.7, 35.7, 20.0],
            [-8.1, -73.1, 40.5, 40.5, 26.0],
            [-8.6, -87.6, 45.8, 45.8, 32.0],
            [-8.8, -104.5, 52.2, 52.2, 38.0],
            [-8.9, -127.6, 56.4, 56.4, 42.0],
            [-8.9, -153.7, 56.2, 56.2, 43.0],
            [-9.0, -177.6, 52.5, 52.5, 41.0],
            [-9.0, -200.6, 45.1, 45.1, 36.0],
            [-9.0, -217.2, 34.0, 34.0, 30.0],
            [-9.0, -231.5, 22.3, 22.3, 24.0],
            [-9.0, -243.9, 15.5, 15.5, 20.0],
            [-9.0, -253.9, 10.3, 10.3, 17.0],
            [-9.0, -278.4, 9.0, 9.0, 25.5],
            [-9.0, -312.8, 5.0, 5.0, 28.5],
            [-9.0, -361.9, 3.0, 3.0, 30.0],
            [-9.0, -420.7, 2.0, 2.0, 30.0],
        ],
        marks: [96.0, 235.0, 253.0],
        bow: 0.03,
    },
    bill: Bill {
        ridge: &[[17.0, 13.0], [22.0, 12.0], [28.0, 10.8], [35.0, 10.3], [44.0, 9.4], [53.0, 7.7], [59.0, 5.8], [63.6, 3.4], [66.7, 0.5], [68.5, -1.9]],
        mouth: &[[-3.0, -0.6], [0.0, -0.2], [6.8, 0.5], [13.6, 1.2], [28.8, 2.4], [43.9, 2.4], [59.0, 1.7], [65.0, 0.3], [68.4, -2.0]],
        lip: &[[-3.0, -0.8], [0.0, -0.4], [6.8, 0.3], [13.6, 1.0], [28.8, 2.2], [43.9, 2.2], [59.0, 1.5], [63.5, 0.4], [66.0, -0.4]],
        under: &[[-3.0, -6.5], [4.0, -5.2], [12.0, -3.9], [20.0, -3.0], [28.8, -2.7], [43.9, -2.2], [56.0, -1.9], [62.0, -1.3], [65.8, -0.6]],
        gape: &[[-2.5, -0.7], [0.0, -0.3], [3.0, 0.0]],
        bare: &[[27.5, 11.2], [27.0, 8.0], [25.0, 5.0], [20.0, 2.6], [10.0, 1.4], [0.0, 0.5], [-2.0, -0.3], [-2.0, -0.9], [6.0, -0.8], [16.0, -0.4], [24.0, -1.4], [29.0, -3.2]],
        root: &[[-2.5, 3.0], [2.0, 0.0], [8.0, 0.3], [14.0, -0.5]],
        wide: &[[-3.0, 9.4], [8.0, 8.0], [18.0, 6.2], [28.0, 4.9], [40.0, 3.9], [52.0, 2.8], [62.0, 1.6], [68.5, 0.4]],
        eye: vec2(7.9, -3.3),
        jaw: 9.0,
        horn,
        cut,
        skin,
        clear: 0.06,
        wear: 0.35,
    },
    ball: 8.2,
    open: 5.1,
    iris: vec3(0.023, 0.012, 0.006),
    // A daylight pupil inside the pale ring. Globe size remains an estimate.
    pupil: 0.405,
    fleck: (vec3(0.088, 0.054, 0.024), 0.22),
    lid: Lid {
        ring: vec3(0.160, 0.150, 0.132),
        bead: vec3(0.220, 0.205, 0.179),
        beads: 56.0,
        bold: 0.035,
        fat: 0.075,
        corners: [0.14, 0.21],
        shade: 0.055,
        almond: [0.08, 0.965],
    },
    plumes: &[[0.0, 3.0], [0.15, 5.0], [0.4, 9.0], [0.8, 14.0], [1.2, 21.0], [2.0, 27.0], [3.0, 32.0], [4.0, 34.0]],
    slim: 0.36,
    bare: |_, q| stripe(q).0.max(eyepatch(q)),
    brow: 0.35,
    throat: 0.0,
    sleek: 0.60,
    crest: CREST,
    shut: Shut {
        bend: 108.0,
        long: 192.0,
        top: &[[0.0, 0.95], [0.12, 0.70], [0.5, 0.48], [0.8, 0.55], [1.0, 0.90]],
        low: &[[0.0, 1.35], [0.15, 1.62], [0.4, 1.85], [0.7, 1.85], [1.0, 1.75]],
        hand: 118.0,
        arm: 112.0,
        lance: 0.0,
        small: 0.95,
        droop: 0.25,
    },
    arm: &ARM,
    reach: &[[-20.0, 80.0], [40.0, 72.0], [78.0, 62.0], [96.0, 46.0], [112.0, 34.0]],
    hand: &[118.0, 121.0, 125.0, 129.0, 133.0, 137.0, 140.0, 138.0, 128.0, 104.0],
    arms: (12, [124.0, 104.0]),
    fingers: 0.15,
    tail: Tail {
        pairs: 5,
        long: [287.0, 236.0],
        half: 17.0,
        fan: 0.45,
        rest: 0.60,
    },
    legs: Legs {
        hip: vec3(20.0, -92.0, -122.0),
        hock: vec3(24.0, -142.0, -140.0),
        foot: vec3(24.0, -197.0, -118.0),
        thick: 3.4,
        toe: 38.0,
        make: &Foot {
            toes: &[
Toe { turn: -2.85, long: 0.48, fat: 0.80, bones: &[0.60, 0.40], web: 0.0 },
Toe { turn: -0.20, long: 0.74, fat: 0.96, bones: &[0.40, 0.33, 0.27], web: 0.0 },
Toe { turn: 0.20, long: 1.0, fat: 1.0, bones: &[0.36, 0.27, 0.20, 0.17], web: 0.0 },
Toe { turn: 2.75, long: 0.82, fat: 0.92, bones: &[0.32, 0.22, 0.20, 0.26], web: 0.0 },
],
            middle: 2,
            free: 0.0,
            cut: 0.0,
            plates: true,
            deep: 1.05,
            claw: 1.9,
            comb: false,
            grip: 0.15,
            plate: vec3(0.200, 0.215, 0.230),
            grain: vec3(0.170, 0.170, 0.165),
            line: vec3(0.300, 0.300, 0.290),
            worn: vec3(0.330, 0.310, 0.270),
            web: vec3(0.170, 0.170, 0.165),
            vein: vec3(0.150, 0.150, 0.150),
            sole: vec3(0.200, 0.170, 0.135),
            joint: vec3(0.130, 0.130, 0.125),
            horn: [vec3(0.050, 0.046, 0.044), vec3(0.016, 0.015, 0.015)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 255.0,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 9.0,
        way: &air::ROADRUNNER,
        span: 0.478,
        tip: [0.072, 0.20],
        busy: false,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.8,
    },
    hunt: Hunt::Snatch,
    draft: 0.0,
    face: Face {
        deep: 0.73,
        hair: Some(hair),
        through: |q| slit(q, HOLE[0], HOLE[1], [0.8, 1.2]) - 2.0,
        closed: Some(contour),
        train: TRAIN,
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
