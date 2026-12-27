//! The red-tailed hawk of western North America. Sizes are those of a bird
//! between a male and a female: wing chord, tail, tarsus, culmen and weight are
//! measured (Pitzer, Hull, Ernest and Hull 2008, J Field Ornithol 79:71, for
//! those of California's Central Valley). Its outline, bill, eye and marks are
//! read off photographs of wild ones (iNaturalist), of which nothing but the
//! measures is in here. Where no photograph showed it, the depth of the body
//! follows the golden eagle's, smaller by the wing.

use crate::beak::{Bill, Lid, clouds, seam, sheets, slit};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Face, Hair, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH,
    Tail,
};
use crate::shape::spots;
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner, level};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_motion::animal::air;

static ARM: Arm = Arm {
    shoulder: vec3(42.2, 9.5, -84.4),
    front: &[
        [-26.7, 40.7],
        [23.7, 10.5],
        [89.0, 1.3],
        [178.1, -5.3],
        [249.3, -17.1],
        [296.8, -21.0],
        [341.3, -9.2],
    ],
    thick: &[
        [-26.7, 27.6],
        [53.4, 21.0],
        [130.6, 14.4],
        [249.3, 8.6],
        [341.3, 2.6],
    ],
    chord: 131.0,
    elbow: 121.7,
    wrist: 249.3,
    tips: 341.3,
    size: 0.54,
};

const DARK: Vec3 = Vec3::new(0.030, 0.0205, 0.0150);
const BROWN: Vec3 = Vec3::new(0.082, 0.052, 0.034);
const WORN: Vec3 = Vec3::new(0.300, 0.205, 0.130);
const RUST: Vec3 = Vec3::new(0.330, 0.150, 0.062);
const CREAM: Vec3 = Vec3::new(0.660, 0.545, 0.405);
/// Of the tail, from above.
const BRICK: Vec3 = Vec3::new(0.380, 0.118, 0.038);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.76 + 0.48 * s.own;
    let old = smooth(0.45, 0.85, s.own);
    let rim = smooth(0.86, 1.0, s.u);
    let edge = smooth(0.80, 1.0, s.v.abs()).max(rim);
    let shaft = smooth(0.10, 0.02, s.v.abs());
    match s.kind {
        COVERT => {
            // The shoulder feathers have pale blots hidden at their roots,
            // which show where they part: the V on a perched one's back.
            let top = smooth(1.25, 0.85, s.r + 0.3 * (s.own - 0.5));
            let blot = spots(vec2(5.0 * s.u + 31.0 * s.own, 2.2 * s.v + 17.0 * s.own));
            let blot = smooth(0.0, 0.5, blot) * smooth(0.78, 0.55, s.u) * smooth(0.25, 0.5, s.own);
            let c = DARK.lerp(BROWN, 0.15 + 0.50 * old);
            let c = c.lerp(WORN * 1.25, edge * (0.45 + 0.40 * old));
            c.lerp(CREAM, 0.75 * blot * top) * tone * (1.0 - 0.35 * shaft)
        }
        UPPER_COVERT => {
            let c = DARK.lerp(BROWN, 0.4 + 0.5 * old);
            c.lerp(WORN, edge * (0.25 + 0.40 * old)) * tone
        }
        TERTIAL => DARK.lerp(BROWN, 0.25 + 0.40 * old).lerp(WORN, 0.55 * edge) * tone,
        ARM_QUILL | HAND_QUILL | QUILL => {
            // Narrow bars all along, a broad dark one before the pale tip; the
            // open fingers are black.
            let hand = s.kind == HAND_QUILL;
            let finger = if hand { smooth(3.0, 5.5, s.count as f32) } else { 0.0 };
            let bars = smooth(0.20, 0.70, (s.u * 60.0 + 1.2 * s.v.abs() + 0.8 * s.own).sin());
            let end = smooth(0.86, 0.90, s.u);
            let tip = smooth(0.955, 0.985, s.u) * (1.0 - finger);
            let black = finger * smooth(0.50, 0.62, s.u);
            if s.below {
                let pale = vec3(0.560, 0.500, 0.420);
                let c = pale.lerp(vec3(0.105, 0.080, 0.062), bars * (0.75 - 0.5 * finger));
                c.lerp(DARK * 1.2, end.max(black)).lerp(pale, 0.8 * tip) * (0.9 + 0.2 * s.own)
            } else {
                let c = BROWN.lerp(DARK, 0.25 + 0.65 * bars);
                c.lerp(DARK, end.max(black)).lerp(WORN, 0.7 * tip) * tone
            }
        }
        LINING => {
            // The dark bar from the shoulder to the wrist, which no other
            // hawk of its land has, and rust and cream behind it.
            let bar = smooth(0.34, 0.24, s.r) * smooth(0.60, 0.50, s.q);
            let comma = smooth(0.06, 0.01, (s.q - 0.64 - 0.03 * (s.own - 0.5)).abs()) * smooth(0.45, 0.60, s.r);
            let marks = smooth(0.0, 0.5, (s.u * 11.0 + 4.0 * s.own).sin());
            let c = CREAM.lerp(RUST, 0.25 + 0.50 * s.own).lerp(BROWN, 0.32 * marks);
            c.lerp(DARK, bar.max(0.85 * comma)) * tone
        }
        TAIL => {
            let band = smooth(0.885, 0.895, s.u) * smooth(0.935, 0.925, s.u);
            let tip = smooth(0.945, 0.96, s.u);
            let wash = 0.88 + 0.24 * s.own;
            if s.below {
                let c = vec3(0.560, 0.330, 0.205).lerp(BRICK, 0.15);
                c.lerp(DARK * 2.5, 0.55 * band).lerp(CREAM, 0.8 * tip) * wash
            } else {
                let c = BRICK.lerp(vec3(0.42, 0.19, 0.085), 0.4 * edge);
                let c = c.lerp(CREAM, smooth(0.35, 0.05, s.u) * 0.6);
                c.lerp(DARK * 0.8, band).lerp(CREAM * 0.8, tip) * wash
            }
        }
        // Buff trousers with thin rust bars.
        THIGH => {
            let bars = smooth(0.35, 0.8, (s.u * 13.0 + 6.0 * s.own).sin()) * smooth(0.95, 0.75, s.u);
            CREAM.lerp(RUST, 0.22 + 0.45 * bars) * (0.88 + 0.2 * s.own)
        }
        kind => {
            let run = vec2(2.2 * s.u + 61.0 * s.own, 5.0 * s.v.abs() - 4.0 * s.u);
            let run = spots(run + vec2(9.0 * s.v.signum(), 0.0));
            let odd = s.own - 0.5;
            // The hood: grey brown, warm with worn rims down the nape.
            let face = smooth(0.45, 0.15, s.q);
            let nape = smooth(0.30, 0.75, s.q + 0.1 * odd) * smooth(1.25, 0.95, s.q);
            // Its crown is paler than its cheeks and throat.
            let crown = smooth(1.35, 0.75, s.r) * smooth(0.12, 0.35, s.q);
            let hood = BROWN.lerp(vec3(0.062, 0.044, 0.034), face * (1.0 - crown));
            let hood = hood.lerp(WORN * vec3(1.05, 0.92, 0.78), crown * (0.25 + 0.45 * s.own) * smooth(0.3, 0.8, s.u));
            let hood = hood.lerp(WORN * vec3(1.15, 0.90, 0.68), (0.35 * rim + 0.65 * edge) * (0.30 + 0.30 * old) + nape * (0.30 + 0.45 * s.own) * smooth(0.45, 0.85, s.u));
            let back = DARK.lerp(BROWN, 0.45 + 0.4 * old).lerp(WORN, 0.40 * edge);
            let back = if kind == MANTLE { back } else { hood.lerp(back, smooth(1.0, 1.3, s.q)) };
            let back = back * tone * (1.0 + 0.25 * run);
            // Pale below, from the throat's end down, rusty at its sides.
            let side = smooth(2.35, 1.65, s.r + 0.3 * odd);
            let pale = CREAM.lerp(RUST, 0.10 + 0.50 * side * smooth(1.7, 1.0, s.q));
            // Across the belly every feather has a dark drop down its shaft:
            // together they are the belt.
            let belt = smooth(1.08, 1.22, s.q + 0.15 * odd) * smooth(1.80, 1.55, s.q + 0.15 * odd);
            let drop = smooth(0.60, 0.35, s.v.abs() + 0.25 * (s.u - 0.7).abs()) * smooth(0.25, 0.45, s.u);
            let few = smooth(0.10, 0.35, s.own);
            let streak = 0.30 * smooth(0.8, 1.0, s.q) * smooth(0.7, 0.9, s.own) * drop;
            let pale = pale.lerp(BROWN * 0.8, (belt * few * drop).max(streak));
            let pale = pale * (0.90 + 0.2 * s.own) * (1.0 + 0.10 * run);
            let from = 0.70 + 0.12 * odd + 0.25 * smooth(2.6, 1.7, s.r);
            let below = smooth(1.35, 1.75, s.r + 0.25 * odd) * smooth(from, from + 0.16, s.q);
            back.lerp(pale, below)
        }
    }
}

/// How much a place belongs to the bare lores, 0..1: from the cere to the
/// front of the eye, under the brow and over the mouth.
fn lores(q: Vec3) -> f32 {
    let top = level(&[[-23.0, 15.5], [-14.0, 15.4], [-6.0, 14.0], [0.0, 13.0]], q.z);
    let low = level(&[[-26.0, 4.0], [-18.0, 2.0], [-10.0, 0.6], [0.0, 0.0]], q.z);
    let off = 0.6 * clouds(vec2(q.z, q.y) * 0.47);
    let cere = level(
        &[[-0.2, -12.6], [1.8, -3.8], [5.5, -0.2], [9.0, 1.6], [14.8, 1.2]],
        q.y,
    );
    smooth(-24.5, -20.0, q.z + off)
        * smooth(0.2, -0.4, q.z - cere)
        * smooth(top + 1.0, top - 1.0, q.y + off)
        * smooth(low - 1.0, low + 1.0, q.y + off)
}

/// White down lies over the lores, black bristles stand in it, and more
/// stand off forehead and chin.
fn hair(q: Vec3) -> Hair {
    let bare = lores(q);
    let from = vec2(q.z + 19.0, q.y - 6.5 - 1.6 * clouds(vec2(q.z, q.y) * 0.4));
    let round = vec2(from.x.max(1.3), 1.7 * from.y).normalize_or(Vec2::X);
    let chin = smooth(-0.6, -3.8, q.y) * smooth(-21.0, -12.0, q.z) * smooth(9.0, 4.0, q.z);
    let brow = smooth(13.5, 16.5, q.y) * smooth(-28.0, -19.0, q.z);
    let way = vec2(0.75, 0.45).lerp(round, 0.70);
    let way = way.lerp(vec2(-0.2, -1.0), chin).lerp(vec2(-0.7, 0.7), brow);
    // Every third or so is a dark one.
    let dark = smooth(0.10, 0.45, spots(vec2(q.z, q.y) * 2.6)).max(chin).max(brow);
    Hair {
        many: 6.0 * bare + 0.35 * chin + 0.30 * brow,
        long: 2.3 + 1.0 * smooth(-19.0, -8.0, q.z) + 1.6 * chin.max(brow),
        way: way.normalize_or(Vec2::X),
        stand: 0.20 + 0.45 * chin.max(brow),
        colour: vec3(0.56, 0.53, 0.47).lerp(vec3(0.035, 0.028, 0.024), dark),
    }
}

/// Its bill is shaped like the golden eagle's, which has a culmen of 41.4 mm
/// against 26.3. Marks on it are given in the eagle's measures.
const SMALL: f32 = 0.635;

/// A place on it in those: the hawk's bill is deeper at its root and shorter.
fn eagles(q: Vec3) -> Vec3 {
    let z = if q.z > 9.3 { 9.3 + (q.z - 9.3) / 0.80 } else { q.z };
    let y = match (q.y > 0.0, q.z > 9.3) {
        (true, _) => q.y / 1.25,
        (_, true) => q.y / 0.77,
        _ => q.y,
    };
    vec3(q.x, y, z) / SMALL
}

const HOLE: [[f32; 2]; 2] = [[8.2, 12.4], [6.0, 9.6]];

/// Pale blue-grey at its root, black at the hook, and one runs softly into
/// the other.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let q = eagles(q);
    let side = vec2(q.z, q.y);
    let cloud = clouds(side * 0.16);
    // The way down the hook.
    let on = if upper {
        q.z - 0.55 * (q.y - 8.0)
    } else {
        q.z + 12.0
    };
    let on = on + 1.6 * cloud;
    let pale = vec3(0.300, 0.325, 0.325).lerp(vec3(0.40, 0.40, 0.33), smooth(16.0, 6.0, on));
    let slate = vec3(0.120, 0.142, 0.165);
    let black = vec3(0.014, 0.015, 0.018);
    let c = pale
        .lerp(slate, smooth(12.0, 28.0, on))
        .lerp(black, smooth(25.0, 43.0, on));
    let edge = 1.0 - 0.45 * smooth(0.08, 0.0, h);
    // Dark where one looks into the nostril.
    let hole = slit(q, HOLE[0], HOLE[1], [2.2, 1.8]);
    c * (1.0 + 0.10 * cloud) * edge * (1.0 - 0.96 * hole)
}

fn cut(q: Vec3, h: f32, _upper: bool) -> f32 {
    let q = eagles(q);
    3.0 * slit(q, HOLE[0], HOLE[1], [2.1, 1.7])
        + 0.35 * smooth(0.10, 0.0, h) * smooth(26.0, 14.0, q.z)
        + 0.012 * sheets(q)
}

/// The cere and the lips are yellow and waxy, with a hole for the breath; the
/// lores behind them are thin pale skin.
fn skin(q: Vec3) -> (Vec3, f32) {
    let lores = lores(q);
    let q = eagles(q);
    let side = vec2(q.z, q.y);
    let cloud = clouds(side * 0.22);
    let fine = spots(vec2(q.z * 0.9, q.y * 1.8));
    let hole = slit(q, HOLE[0], HOLE[1], [1.7, 1.2]);
    let brim = slit(q, HOLE[0], HOLE[1], [2.8, 2.4]);
    // The rolled lips of the mouth.
    let mouth = level(
        &[[-43.0, -4.1], [-28.4, -3.1], [-14.6, -1.7], [0.0, -0.3]],
        q.z,
    );
    let up = q.y - mouth;
    let along = smooth(-1.0, -10.0, q.z);
    let lip = along * smooth(2.3, 1.4, up.abs());
    let roll = along * (1.0 - ((up.abs() - 1.25) / 1.25).powi(2)).max(0.0).sqrt();
    let c = vec3(0.520, 0.450, 0.130)
        .lerp(vec3(0.43, 0.44, 0.24), smooth(0.1, 0.7, cloud))
        .lerp(vec3(0.60, 0.43, 0.085), lip);
    let c = c.lerp(
        vec3(0.34, 0.32, 0.28) * (1.0 + 0.2 * cloud) * (1.0 - 0.5 * smooth(9.0, 17.0, q.y)),
        lores,
    );
    // Creases fan out behind the nostril.
    let fan = spots(vec2(q.z * 0.35 + 0.3 * q.y, q.y * 1.5 - 0.5 * q.z)) * (1.0 - lores);
    let slot = seam(up, 0.30) * along;
    (
        c * (1.0 + 0.05 * fine + 0.05 * fan) * (1.0 - 0.99 * hole) * (1.0 - 0.7 * slot),
        0.03 * fine + 0.06 * fan + 0.30 * brim - 2.6 * hole + 0.55 * roll - 0.5 * slot
            + 0.35 * (1.0 - lores) * smooth(-14.0, -4.0, q.z),
    )
}

pub static RED_TAILED: Kind = Kind {
    name: "red-tailed hawk",
    who: foreplay_eyes::AnimalEye::Hawk,
    stand: Shape {
        line: &[
            [-0.8, -16.4, 24.5, 17.0, 13.2],
            [-2.2, -26.5, 31.0, 21.4, 17.6],
            [-7.6, -35.9, 36.5, 25.2, 20.6],
            [-16.7, -43.5, 41.0, 27.1, 23.0],
            [-34.6, -52.9, 45.5, 33.4, 27.1],
            [-57.6, -64.4, 56.4, 45.9, 40.2],
            [-87.1, -84.5, 70.6, 60.7, 55.8],
            [-114.3, -116.1, 80.5, 67.7, 64.2],
            [-142.4, -154.9, 77.6, 64.9, 64.9],
            [-167.5, -198.0, 67.7, 50.8, 57.8],
            [-189.1, -240.3, 46.6, 28.2, 40.2],
            [-209.2, -283.4, 28.2, 16.9, 28.2],
            [-226.4, -319.3, 16.3, 9.9, 24.7],
            [-260.9, -423.5, 3.5, 2.1, 29.6],
        ],
        marks: [107.1, 279.1, 301.1],
        bow: 0.06,
    },
    fly: Shape {
        line: &[
            [-0.6, -15.8, 24.0, 13.9, 12.9],
            [0.0, -23.9, 27.0, 15.8, 16.1],
            [0.3, -32.1, 28.0, 18.3, 18.9],
            [0.0, -41.6, 26.5, 21.4, 20.2],
            [-0.6, -52.9, 26.0, 26.5, 23.9],
            [-4.2, -70.2, 29.6, 36.7, 35.3],
            [-7.8, -93.1, 35.3, 45.2, 46.6],
            [-10.7, -121.8, 41.0, 52.2, 55.1],
            [-12.9, -157.8, 42.3, 53.6, 56.4],
            [-14.3, -197.3, 38.1, 46.6, 50.8],
            [-15.0, -233.2, 29.6, 35.3, 41.0],
            [-15.7, -269.1, 19.8, 22.6, 31.1],
            [-16.4, -301.4, 11.3, 12.7, 25.4],
            [-17.9, -337.3, 4.9, 4.9, 36.0],
            [-20.0, -394.8, 2.8, 2.8, 66.0],
            [-24.0, -590.0, 2.1, 2.1, 134.0],
        ],
        marks: [74.3, 253.9, 279.1],
        bow: 0.10,
    },
    bill: Bill {
        ridge: &[
            [-10.2, 22.0],
            [-4.9, 18.8],
            [0.0, 14.8],
            [3.8, 14.5],
            [9.3, 14.0],
            [12.8, 13.5],
            [16.3, 11.4],
            [19.3, 8.4],
            [21.4, 4.6],
            [22.4, 0.8],
            [22.4, -2.0],
            [21.7, -4.5],
            [20.4, -7.0],
            [19.3, -8.8],
            [18.3, -9.9],
        ],
        mouth: &[
            [-10.4, -1.3],
            [-4.9, -0.6],
            [0.0, -0.2],
            [3.8, 0.0],
            [9.3, 0.8],
            [13.6, 0.5],
            [15.9, -0.5],
            [17.1, -1.4],
            [17.9, -2.8],
            [17.9, -4.9],
            [18.0, -7.0],
            [18.1, -9.2],
            [18.2, -9.9],
        ],
        lip: &[
            [-10.2, -1.5],
            [-4.9, -0.8],
            [0.0, -0.4],
            [3.8, -0.2],
            [9.3, 0.5],
            [13.6, 0.1],
            [15.5, -0.8],
            [16.8, -1.8],
            [17.4, -3.0],
        ],
        under: &[
            [-10.2, -17.1],
            [-5.1, -14.0],
            [0.0, -12.1],
            [5.1, -11.1],
            [9.3, -10.3],
            [13.6, -7.6],
            [17.4, -4.3],
        ],
        gape: &[[-23.5, -2.6], [-15.5, -2.0], [-8.0, -1.1], [0.0, -0.2]],
        bare: &[
            [0.0, 14.8],
            [1.1, 9.0],
            [-0.6, 5.5],
            [-3.8, 2.2],
            [-12.6, -0.2],
            [-23.6, -1.5],
            [-24.6, -2.5],
            [-23.9, -3.5],
            [-14.7, -3.5],
            [-3.8, -3.2],
            [-0.6, -3.2],
            [4.9, -7.0],
            [6.5, -10.3],
        ],
        root: &[
            [-7.6, -1.3],
            [-0.6, -0.6],
            [0.6, -0.6],
            [3.4, 6.1],
            [6.1, 9.5],
            [11.2, 11.6],
            [19.1, 11.9],
        ],
        wide: &[
            [-10.2, 11.1],
            [-7.6, 10.8],
            [0.0, 7.6],
            [8.9, 5.4],
            [16.1, 3.8],
            [22.4, 2.5],
        ],
        eye: vec2(13.0, -20.5),
        jaw: 16.5,
        horn,
        cut,
        skin,
        clear: 0.10,
        wear: 0.12,
    },
    ball: 10.4,
    open: 5.9,
    iris: vec3(0.150, 0.058, 0.020),
    pupil: 0.44,
    fleck: (vec3(0.090, 0.040, 0.012), 0.35),
    lid: Lid {
        ring: vec3(0.085, 0.070, 0.045),
        bead: vec3(0.150, 0.126, 0.080),
        beads: 72.0,
        bold: 0.10,
        fat: 0.10,
        corners: [0.26, 0.12],
        shade: 0.14,
        almond: [0.0, 1.0],
    },
    plumes: &[
        [0.0, 4.5],
        [0.2, 9.0],
        [0.5, 19.8],
        [0.8, 29.4],
        [1.3, 35.8],
        [2.0, 39.7],
        [3.0, 44.8],
        [4.0, 42.2],
    ],
    slim: 0.31,
    // Between bill and eye only bristles grow.
    bare: |_, q| lores(q) - 0.45,
    brow: 1.0,
    throat: 0.84,
    sleek: 0.85,
    crest: [0.72, 0.18, 7.5],
    shut: Shut {
        bend: 92.0,
        long: 380.0,
        top: &[[0.0, 0.50], [0.10, 0.28], [0.55, 0.22], [1.0, 0.30]],
        low: &[
            [0.0, 1.70],
            [0.15, 1.98],
            [0.35, 1.94],
            [0.7, 1.55],
            [1.0, 1.15],
        ],
        hand: 262.0,
        arm: 195.0,
        lance: 0.45,
        small: 0.62,
        droop: 0.0,
    },
    arm: &ARM,
    reach: &[
        [-26.7, 141.3],
        [121.7, 131.4],
        [249.3, 113.0],
        [302.7, 84.1],
        [341.3, 60.5],
    ],
    hand: &[
        226.0, 236.0, 254.0, 277.0, 302.0, 325.0, 340.0, 340.0, 318.0, 267.0,
    ],
    arms: (14, [192.0, 178.0]),
    fingers: 0.65,
    tail: Tail {
        pairs: 6,
        long: [231.0, 222.0],
        half: 29.0,
        fan: 0.25,
        rest: 0.24,
    },
    legs: Legs {
        hip: vec3(20.0, -149.0, -134.0),
        hock: vec3(33.0, -226.0, -137.0),
        foot: vec3(33.0, -310.0, -114.0),
        thick: 5.8,
        toe: 45.0,
        make: &Foot {
            toes: &[
                Toe {
                    turn: -2.75,
                    long: 0.70,
                    fat: 1.20,
                    bones: &[0.62, 0.38],
                    web: 0.0,
                },
                Toe {
                    turn: -0.62,
                    long: 0.78,
                    fat: 1.12,
                    bones: &[0.36, 0.32, 0.32],
                    web: 0.0,
                },
                Toe {
                    turn: 0.0,
                    long: 1.0,
                    fat: 0.92,
                    bones: &[0.32, 0.26, 0.20, 0.22],
                    web: 0.0,
                },
                Toe {
                    turn: 0.62,
                    long: 0.80,
                    fat: 0.86,
                    bones: &[0.30, 0.22, 0.20, 0.28],
                    web: 0.0,
                },
            ],
            middle: 2,
            free: 0.0,
            cut: 0.0,
            plates: false,
            deep: 1.05,
            claw: 3.9,
            comb: false,
            grip: 0.85,
            plate: vec3(0.70, 0.47, 0.105),
            grain: vec3(0.62, 0.38, 0.070),
            line: vec3(0.30, 0.170, 0.045),
            worn: vec3(0.76, 0.58, 0.230),
            web: vec3(0.60, 0.38, 0.080),
            vein: vec3(0.50, 0.30, 0.070),
            sole: vec3(0.52, 0.34, 0.110),
            joint: vec3(0.64, 0.38, 0.060),
            horn: [vec3(0.030, 0.029, 0.030), vec3(0.008, 0.008, 0.009)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 268.0,
        boots: 0.42,
    },
    paint,
    manner: Manner {
        speed: 11.5,
        way: &air::HAWK,
        span: 1.28,
        tip: [0.165, 0.216],
        busy: false,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.9,
    },
    // It takes ground squirrels and voles off the ground as a gull takes fish off the water.
    hunt: Hunt::Snatch,
    draft: 0.0,
    face: Face {
        deep: 0.80,
        shelf: &[
            [19.8, 1.6, -1.2, 1.0, 1.0],
            [16.0, 2.7, -0.6, 1.4, 1.8],
            [10.2, 3.6, -0.4, 1.9, 3.8],
            [4.5, 3.8, 0.3, 2.1, 4.7],
            [-1.3, 4.0, 0.4, 2.1, 4.5],
            [-6.4, 3.5, -0.3, 2.0, 3.6],
            [-11.5, 2.6, -0.8, 1.4, 1.7],
            [-15.4, 1.7, -1.4, 0.8, 0.9],
        ],
        hackle: 1.0,
        ruff: 0.0,
        crown: 0.0,
        sheen: 0.25,
        // The orbit, the hollow before it, and the bone of the brow, which
        // spreads the crown over both.
        mould: &[
            [9.0, 0.6, -1.5, 4.5],
            [2.6, 0.0, -0.6, 5.8],
            [7.7, 7.0, 1.7, 4.2],
            [8.3, 10.2, 2.9, 5.1],
            [1.3, 8.0, 2.4, 4.5],
            [-5.1, 7.0, 1.7, 4.5],
            [1.3, 12.2, 2.2, 5.1],
        ],
        hair: Some(hair),
        through: |_| -1.0,
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
