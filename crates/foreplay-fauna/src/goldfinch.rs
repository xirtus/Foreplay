//! American goldfinch, Spinus tristis, breeding male.
//!
//! Five male NHMUK skins in AVONET, supplementary dataset 1, raw data
//! (figshare 16586228). Means in mm: bill 11.26 from skull, 8.05 from
//! nostril (four), 4.56 wide and 6.42 deep, tarsus 13.5, folded wing
//! 70.8, tail 49.6. Mass 12.79 g is the species mean. Primary lengths
//! and secondary endpoints from a different bird, Featherbase 8197,
//! Busching collection, Naumann Museum. Show the nine full primaries.
//! The 8 mm vestige P10 stays hidden in the coverts.
//!
//! Side proportions and colour boundaries after iNaturalist 45486482 and
//! 53187208. Eye diameter, depth and folds, width of head and trunk, foot
//! proportions, shoulder, elbow, hip and flight pose are estimates. So are
//! feather widths, pigment, wear and the spacing of the bars. Cutaway uses
//! the shared avian skeleton, muscles and organs scaled to this loft.

use crate::beak::{Bill, Lid, sheets, slit};
use crate::coat::smooth;
use crate::fowl::Cut;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Face, Hunt, Kind, Legs, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH, Tail,
};
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_motion::animal::air;

const LEMON: Vec3 = vec3(0.88, 0.625, 0.012);
const INK: Vec3 = vec3(0.011, 0.009, 0.013);
const IVORY: Vec3 = vec3(0.76, 0.73, 0.66);

// The short, interlocked cheek feathers give way to the softer breast.
fn contour(q: f32, r: f32) -> Option<Cut> {
    if q >= 1.0 {
        return None;
    }
    let rear = smooth(0.18, 0.94, q);
    let soft = smooth(1.35, 2.7, r.abs()) * rear;
    Some(Cut {
        long: 2.45 + 4.25 * rear,
        half: 0.52 + 1.16 * rear,
        point: 0.51 - 0.24 * rear,
        loose: 0.43 + 0.44 * soft,
        fall: 0.04 * rear,
        lift: 0.18 + 0.64 * rear,
        base: 0.08,
        comb: 1.65,
        lock: 0.20 * rear,
    })
}

fn paint(s: Spot) -> Vec3 {
    let odd = s.own - 0.5;
    let tone = 1.0 + 0.13 * odd;
    let end = s.u + 0.02 * odd;
    let hem = smooth(0.70, 0.94, s.v.abs());
    let coal = INK * (1.0 + 0.25 * s.own);
    let feather = match s.kind {
        QUILL | HAND_QUILL => {
            // A pale thread follows each black outer web.
            let edge = hem * smooth(0.65, 0.94, s.u) * smooth(7.0, 2.0, s.count as f32);
            coal.lerp(IVORY, 0.42 * edge)
        }
        TERTIAL | ARM_QUILL => {
            let edge = hem * smooth(0.52, 0.88, s.u);
            coal.lerp(IVORY, smooth(0.965, 1.0, end).max(0.20 * edge))
        }
        COVERT => {
            // Pale tips of the greater and median coverts resolve into two
            // bars. Across the flank each row ends closer to the shoulder.
            let rank = s.q + 0.076 * (s.r - 1.28);
            let bars = smooth(0.085, 0.052, (rank - 1.46).abs())
                .max(0.66 * smooth(0.076, 0.043, (rank - 1.20).abs()));
            coal.lerp(IVORY, smooth(0.75, 0.93, end) * bars)
        }
        UPPER_COVERT => {
            let bars = smooth(0.11, 0.04, (s.r - 0.96).abs())
                .max(0.78 * smooth(0.09, 0.03, (s.r - 0.70).abs()));
            coal.lerp(IVORY, smooth(0.74, 0.93, end) * bars)
        }
        LINING => IVORY * 0.70,
        THIGH => IVORY.lerp(LEMON, 0.74),
        TAIL => {
            let outer = smooth(1.0, 4.0, s.count as f32);
            let window = smooth(0.58, 0.65, end) * smooth(0.97, 0.91, end);
            coal.lerp(IVORY, window * outer * smooth(0.69, 0.16, s.v))
        }
        _ => {
            // The black forehead ends above the eye, dropping into the lores.
            let limit = 0.53 - 0.26 * smooth(0.32, 1.41, s.r);
            let cap =
                smooth(limit + 0.018, limit - 0.022, s.q + 0.04 * odd) * smooth(1.57, 1.42, s.r);
            let vent = smooth(1.64, 2.06, s.q + 0.08 * odd) * smooth(1.02, 1.85, s.r);
            let back = smooth(0.92, 1.45, s.q) * smooth(1.32, 0.48, s.r);
            let gold = LEMON.lerp(vec3(0.65, 0.48, 0.030), back);
            gold.lerp(IVORY, vent).lerp(INK, cap)
        }
    };
    feather * tone
}

const NARE: [[f32; 2]; 2] = [[2.15, 1.94], [1.18, 2.21]];

fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let pale = smooth(0.12, 0.72, h);
    let orange = vec3(0.76, 0.17, 0.012).lerp(vec3(0.88, 0.345, 0.081), 0.68 * pale);
    let tip = smooth(7.85, 9.65, q.z);
    let hole = if upper {
        slit(q, NARE[0], NARE[1], [0.42, 0.29])
    } else {
        0.0
    };
    orange.lerp(vec3(0.22, 0.10, 0.035), tip) * (1.0 - 0.92 * hole + 0.06 * sheets(q))
}

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let hole = if upper {
        slit(q, NARE[0], NARE[1], [0.32, 0.20])
    } else {
        0.0
    };
    0.09 * smooth(0.14, 0.0, h) + 0.15 * hole + 0.009 * sheets(q)
}

// Frozen controls from the pre-refit crow (633056419). The yellow
// starter used 0.241 throughout. Retain that axial run, shortening
// the vertical drop and rounding the breast as in 53187208. Head
// and tail have their own sections in the measured bill frame.
const fn body([y, z, up, down, width]: [f32; 5]) -> [f32; 5] {
    [
        0.155 * y,
        0.241 * z - 3.2,
        0.332 * up,
        0.347 * down,
        0.31 * width,
    ]
}

// Dorsal trim in mm, estimated from perched male profiles (iNaturalist
// 53187208 and 45486482). Let the crown fall into the mantle sooner,
// keeping the throat, shoulder and axial run of the starter.
const fn nape(section: [f32; 5], trim: f32) -> [f32; 5] {
    let mut ring = body(section);
    ring[2] -= trim;
    ring
}

const PERCHED: [[f32; 5]; 14] = [
    [0.2, -5.6, 8.9, 5.0, 6.7],
    [0.0, -10.2, 10.8, 7.4, 9.1],
    [-1.30, -14.4, 11.4, 9.9, 9.5],
    nape([-18.0, -62.0, 37.0, 42.0, 28.5], 0.8),
    nape([-38.0, -80.0, 41.0, 47.0, 36.0], 1.4),
    nape([-62.0, -102.0, 42.0, 50.0, 43.0], 0.6),
    body([-88.0, -130.0, 40.0, 50.0, 47.0]),
    body([-112.0, -162.0, 37.0, 47.0, 46.0]),
    body([-132.0, -196.0, 32.0, 39.0, 39.0]),
    body([-147.0, -226.0, 24.0, 28.0, 30.0]),
    body([-159.0, -254.0, 15.0, 16.0, 22.0]),
    [-26.2, -72.0, 2.4, 2.9, 6.1],
    [-31.5, -94.0, 1.2, 1.4, 5.4],
    [-39.0, -124.0, 0.7, 0.7, 4.5],
];

// As in crow::trunk, stretch out the same spine in the air.
// Preserve each inter-station distance when changing its slope.
fn extended() -> [[f32; 5]; 14] {
    let mut line = PERCHED;
    for i in 2..line.len() {
        let [y, z, ..] = PERCHED[i];
        let [up, ahead, ..] = PERCHED[i - 1];
        let height = y * 0.22;
        let dy = height - line[i - 1][0];
        let length = (y - up).hypot(z - ahead);
        line[i][0] = height;
        line[i][1] = line[i - 1][1] - (length * length - dy * dy).sqrt();
    }
    line
}

static EXTENDED: std::sync::LazyLock<[[f32; 5]; 14]> = std::sync::LazyLock::new(extended);

static FOOT: Foot = Foot {
    toes: &[
        Toe {
            turn: -0.48,
            long: 0.75,
            fat: 0.95,
            bones: &[0.61, 0.39],
            web: 0.0,
        },
        Toe {
            turn: 0.0,
            long: 1.0,
            fat: 1.0,
            bones: &[0.42, 0.33, 0.25],
            web: 0.0,
        },
        Toe {
            turn: 0.53,
            long: 0.76,
            fat: 0.88,
            bones: &[0.35, 0.27, 0.21, 0.17],
            web: 0.0,
        },
    ],
    middle: 1,
    free: 0.53,
    cut: 0.0,
    plates: true,
    deep: 1.13,
    claw: 2.45,
    comb: false,
    grip: 0.30,
    plate: vec3(0.49, 0.205, 0.116),
    grain: vec3(0.39, 0.135, 0.08),
    line: vec3(0.20, 0.07, 0.04),
    worn: vec3(0.56, 0.28, 0.15),
    web: vec3(0.30, 0.13, 0.085),
    vein: vec3(0.32, 0.13, 0.085),
    sole: vec3(0.49, 0.24, 0.14),
    joint: vec3(0.40, 0.16, 0.08),
    horn: [vec3(0.13, 0.062, 0.041), vec3(0.035, 0.018, 0.012)],
    blot: (Vec3::ZERO, 0.0),
};

// Keep the old bend and wrist fractions. The goldfinch has a more
// rounded outer wing. Pull its leading edge forward near the tip.
const SCALE: f32 = 53.0 / 262.0;
static ARM: Arm = Arm {
    shoulder: vec3(8.3, 0.0, -28.0),
    front: &[
        [-6.1, 5.2],
        [6.1, 0.8],
        [17.8, -2.0],
        [28.3, -3.6],
        [34.8, -4.1],
        [42.1, -3.7],
        [48.5, -2.4],
        [53.0, -1.7],
    ],
    thick: &[
        [-6.1, 3.6],
        [8.1, 2.8],
        [20.2, 2.0],
        [34.8, 1.2],
        [53.0, 0.4],
    ],
    chord: 17.5,
    elbow: 88.0 * SCALE,
    wrist: 172.0 * SCALE,
    tips: 262.0 * SCALE,
    size: 0.081,
};

// The short hand carries long quills. Estimate inner webs in mm from
// the gap between neighbours about three quarters along their shafts,
// with a little extra overlap at the outer end of the fan.
pub(crate) fn primary_half(t: f32) -> f32 {
    5.3 + 0.8 * t
}

// Estimated span within Cornell's range, 78 cm² projected area and
// AVONET mass give about 12 Hz by air::beats. Burst spacing and faster
// escape beat are estimates. Use the existing folding flight rig.
const WAY: air::Way = air::Way {
    beats: [12.2, 15.0],
    span: 0.225,
    shake: 1.5,
    ..air::CROW
};

pub static MALE: std::sync::LazyLock<Kind> = std::sync::LazyLock::new(|| Kind {
    name: "American goldfinch",
    who: foreplay_eyes::AnimalEye::Goldfinch,
    stand: Shape {
        line: &PERCHED,
        marks: [30.0, 61.0, 74.0],
        bow: 0.0,
    },
    fly: Shape {
        line: &*EXTENDED,
        marks: [30.0, 61.0, 74.0],
        bow: 0.0,
    },
    bill: Bill {
        ridge: &[
            [-1.6, 4.7],
            [0.0, 3.65],
            [2.0, 2.64],
            [5.1, 1.12],
            [8.2, -0.72],
            [9.66, -1.72],
        ],
        mouth: &[
            [-1.6, 0.0],
            [0.0, -0.15],
            [3.0, -0.46],
            [7.0, -1.11],
            [9.6, -1.76],
        ],
        lip: &[
            [-1.6, -0.11],
            [0.0, -0.26],
            [3.0, -0.55],
            [7.0, -1.21],
            [9.4, -1.8],
        ],
        under: &[
            [-1.6, -3.0],
            [0.0, -2.77],
            [3.0, -2.58],
            [7.0, -2.20],
            [9.4, -1.93],
        ],
        gape: &[[-2.0, 0.05], [0.0, -0.15], [2.0, -0.32]],
        bare: &[
            [2.8, 3.6],
            [1.8, 3.3],
            [0.0, 2.9],
            [-0.6, 1.3],
            [-2.0, 0.0],
            [-0.7, -1.0],
            [-1.1, -2.65],
            [2.9, -2.9],
        ],
        root: &[[-4.0, -1.25], [0.0, -1.3], [3.0, 0.5], [5.0, 2.0]],
        wide: &[
            [-1.6, 3.4],
            [0.0, 2.28],
            [2.5, 1.98],
            [6.0, 1.14],
            [9.66, 0.15],
        ],
        eye: vec2(3.55, -6.45),
        jaw: 3.4,
        horn,
        cut,
        skin: |_| (vec3(0.52, 0.23, 0.068), 0.0),
        clear: 0.09,
        wear: 0.55,
    },
    ball: 2.8,
    open: 1.9,
    iris: vec3(0.023, 0.012, 0.009),
    pupil: 0.70,
    fleck: (vec3(0.061, 0.032, 0.020), 0.23),
    lid: Lid {
        ring: vec3(0.029, 0.021, 0.016),
        bead: vec3(0.066, 0.055, 0.045),
        beads: 35.0,
        bold: 0.055,
        fat: 0.094,
        corners: [0.06, 0.11],
        shade: 0.045,
        almond: [0.07, 0.965],
    },
    plumes: &[
        [0.0, 2.4],
        [0.4, 4.2],
        [1.0, 6.6],
        [1.6, 9.0],
        [2.5, 11.5],
        [4.0, 10.0],
    ],
    slim: 0.31,
    bare: |_, _| -1.0,
    brow: 0.24,
    throat: 0.25,
    sleek: 0.50,
    crest: [0.45, 0.19, 0.0],
    shut: Shut {
        bend: 26.3,
        long: 70.8,
        top: &[
            [0.0, 1.2],
            [0.23, 0.58],
            [0.53, 0.43],
            [0.85, 0.91],
            [1.0, 1.3],
        ],
        low: &[
            [0.0, 1.45],
            [0.16, 1.91],
            [0.45, 1.91],
            [0.8, 1.68],
            [1.0, 1.5],
        ],
        hand: 53.5,
        arm: 33.4,
        lance: 0.05,
        small: 0.98,
        droop: 0.08,
    },
    arm: &ARM,
    reach: &[[-8.0, 24.0], [17.0, 23.0], [36.0, 21.0], [53.0, 13.0]],
    hand: &[50.5, 51.5, 53.0, 55.0, 58.0, 62.5, 63.0, 62.0, 59.5],
    arms: (9, [48.5, 25.5]),
    fingers: 0.0,
    tail: Tail {
        pairs: 6,
        long: [44.5, 49.6],
        half: 3.0,
        fan: 0.43,
        rest: 0.21,
    },
    legs: Legs {
        hip: vec3(6.6, -22.8, -43.5),
        hock: vec3(7.2, -39.6, -47.7),
        foot: vec3(7.6, -49.8, -38.9),
        thick: 0.80,
        toe: 11.7,
        make: &FOOT,
        tucked: 61.0,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 8.0,
        way: &WAY,
        span: WAY.span,
        tip: [0.141, 0.258],
        busy: true,
        waves: 0.71,
        bow: 0.0,
        gaze: 1.0,
    },
    hunt: Hunt::Snatch,
    draft: 0.0,
    face: Face {
        deep: 0.71,
        closed: Some(contour),
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seabird_life::Perch;
    use crate::wing::Wing;

    #[test]
    fn nine_visible_primaries_overlap_on_each_open_hand() {
        for side in [-1.0, 1.0] {
            let wing = Wing {
                arm: MALE.arm,
                side,
            };
            let rows = MALE.wing(side, true);
            let hand: Vec<_> = rows
                .iter()
                .filter(|f| f.feather.kind == HAND_QUILL)
                .collect();
            assert_eq!(hand.len(), 9);
            // At two thirds of the way out, before the tips separate.
            let mut previous = None;
            for laid in hand {
                let grid = laid.grid(&wing, 2, 6);
                let shaft = grid[4 * 3 + 1].0;
                let [inner, outer] = laid.feather.vane.half;
                if let Some((last, width)) = previous {
                    assert!(shaft.distance(last) < width + inner);
                }
                previous = Some((shaft, outer));
            }
        }
    }

    #[test]
    fn goldfinch_steps_and_closes_both_eyes() {
        let mut bird = Perch::new(&MALE, Vec3::ZERO, 1.0, 0.0);
        bird.goal = Some(Vec3::Z);
        let mut last = [Vec3::ZERO; 2];
        for frame in 0..1200 {
            bird.step(1.0 / 60.0, |_| 0.0, |_| -1.0);
            let pose = bird.pose();
            for (i, joint) in [6, 9].into_iter().enumerate() {
                let foot = pose.joints[joint].1;
                assert!(foot.y > 0.0);
                if frame > 90 && foot.y.max(last[i].y) < 0.00112 && bird.speed > 0.97 * bird.pace {
                    assert!(foot.distance(last[i]) < 0.0015);
                }
                last[i] = foot;
            }
        }
        assert!(bird.goal.is_none());
        bird.eyes.shut = [0.0; 3];
        let open = bird.pose();
        bird.eyes.shut = [1.0; 3];
        let closed = bird.pose();
        for i in open.joints.len() - 6..open.joints.len() {
            let (a, start) = open.joints[i];
            let (b, end) = closed.joints[i];
            assert!(a.angle_between(b) > 1.0 && start.distance(end) < 1e-6);
        }
    }
}
