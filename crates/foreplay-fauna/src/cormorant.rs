//! The double-crested cormorant: black with a bronze back, an orange throat and
//! eyes of green glass. Its outline is measured from photographs in the public
//! domain (iNaturalist 767020088 and 421745330, CC0), the sizes are AVONET's.
//! Nothing of the pictures is in here but the measures.

use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    Bill, COVERT, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, Tail,
};
use crate::shape::spots;
use crate::wing::{Arm, Manner};
use bevy_math::{Vec3, vec2, vec3};

const BLACK: Vec3 = Vec3::new(0.0135, 0.0130, 0.0135);
const BRONZE: Vec3 = Vec3::new(0.056, 0.049, 0.039);
const ORANGE: Vec3 = Vec3::new(0.74, 0.255, 0.028);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.88 + 0.24 * s.own;
    // Every feather of back and wing is bronze within a black hem.
    let hem = smooth(0.52, 0.80, s.v.abs().max(1.15 * s.u - 0.15));
    let scale = (BRONZE * tone).lerp(BLACK * 0.7, hem);
    let green = vec3(0.0110, 0.0165, 0.0155);
    match s.kind {
        MANTLE | COVERT => scale,
        UPPER_COVERT => scale.lerp(BLACK, 0.7 * smooth(0.72, 0.9, s.q)),
        TERTIAL | ARM_QUILL if !s.below => (BRONZE * 0.6 * tone).lerp(BLACK, 0.4 + 0.6 * hem),
        HAND_QUILL | QUILL | TAIL | ARM_QUILL | TERTIAL => BLACK * if s.below { 2.2 } else { 1.1 },
        LINING => BLACK * 1.5 * tone,
        _ => {
            let neck = smooth(1.2, 0.7, s.q);
            BLACK.lerp(green, 0.6) * tone * (1.0 + 0.25 * neck)
        }
    }
}

/// Dark along the ridge, horn below, and the orange skin of the throat.
fn horn(p: Vec3, h: f32, upper: bool) -> Vec3 {
    let streak = spots(vec2(p.z * 0.14, p.y * 1.5)) + 0.5 * spots(vec2(p.z * 0.6, p.y * 3.0));
    let grey = vec3(0.125, 0.105, 0.085) * (1.0 + 0.22 * streak);
    if upper {
        let dark = vec3(0.028, 0.025, 0.024);
        return grey
            .lerp(dark, smooth(0.35, 0.75, h))
            .lerp(ORANGE, smooth(3.0, -3.0, p.z) * smooth(0.6, 0.3, h));
    }
    let skin = ORANGE * (0.95 + 0.10 * streak);
    vec3(0.33, 0.215, 0.105).lerp(skin, smooth(21.0, 8.0, p.z + 5.0 * h))
}

static ARM: Arm = Arm {
    shoulder: vec3(36.0, 8.0, -235.0),
    front: &[
        [-40.0, 38.0],
        [40.0, 8.0],
        [140.0, -20.0],
        [215.0, -42.0],
        [270.0, -46.0],
        [310.0, -34.0],
        [345.0, -12.0],
        [370.0, 8.0],
    ],
    thick: &[
        [-40.7, 26.0],
        [74.0, 19.5],
        [166.5, 13.0],
        [259.0, 7.8],
        [370.0, 2.6],
    ],
    chord: 100.0,
    elbow: 140.0,
    wrist: 270.0,
    tips: 370.0,
    size: 0.474,
};

pub static DOUBLE_CRESTED: Kind = Kind {
    name: "double-crested cormorant",
    stand: Shape {
        line: &[
            [1.0, 4.0, 9.0, 9.0, 8.0],
            [1.0, -8.0, 15.0, 13.0, 13.0],
            [0.0, -26.0, 21.0, 17.0, 17.5],
            [-4.0, -44.0, 24.0, 19.0, 19.0],
            [-14.0, -58.0, 24.0, 21.0, 19.0],
            [-34.0, -66.0, 21.0, 21.0, 18.5],
            [-62.0, -66.0, 19.0, 21.0, 18.5],
            [-94.0, -58.0, 20.0, 24.0, 20.0],
            [-126.0, -50.0, 24.0, 30.0, 24.0],
            [-156.0, -50.0, 34.0, 44.0, 34.0],
            [-188.0, -66.0, 48.0, 60.0, 47.0],
            [-226.0, -92.0, 55.0, 73.0, 55.0],
            [-270.0, -122.0, 57.0, 78.0, 58.0],
            [-316.0, -152.0, 53.0, 76.0, 57.0],
            [-360.0, -182.0, 43.0, 62.0, 50.0],
            [-398.0, -210.0, 30.0, 40.0, 40.0],
            [-428.0, -234.0, 17.0, 20.0, 30.0],
            [-455.0, -262.0, 8.0, 8.0, 24.0],
            [-492.0, -310.0, 5.0, 4.0, 30.0],
            [-520.0, -350.0, 3.0, 3.0, 34.0],
        ],
        marks: [212.0, 500.0, 552.0],
        eye: vec2(4.0, -19.0),
        bow: 0.05,
    },
    fly: Shape {
        line: &[
            [1.0, 4.0, 9.0, 9.0, 8.0],
            [1.0, -8.0, 15.0, 13.0, 13.0],
            [1.0, -26.0, 21.0, 17.0, 17.5],
            [0.0, -46.0, 22.0, 19.0, 18.5],
            [-3.0, -70.0, 20.0, 20.0, 18.0],
            [-8.0, -100.0, 19.0, 21.0, 18.5],
            [-14.0, -140.0, 21.0, 24.0, 21.0],
            [-18.0, -180.0, 28.0, 32.0, 28.0],
            [-20.0, -220.0, 38.0, 46.0, 41.0],
            [-20.0, -265.0, 47.0, 60.0, 55.0],
            [-21.0, -320.0, 51.0, 66.0, 61.0],
            [-22.0, -380.0, 47.0, 60.0, 59.0],
            [-23.0, -435.0, 37.0, 45.0, 50.0],
            [-24.0, -485.0, 24.0, 27.0, 38.0],
            [-25.0, -525.0, 11.0, 12.0, 28.0],
            [-26.0, -560.0, 6.0, 6.0, 28.0],
            [-28.0, -620.0, 4.0, 4.0, 38.0],
            [-30.0, -700.0, 2.5, 2.5, 46.0],
        ],
        marks: [195.0, 470.0, 530.0],
        eye: vec2(4.0, -19.0),
        bow: 0.02,
    },
    bill: Bill {
        ridge: &[
            [-8.0, 7.0],
            [6.0, 6.2],
            [16.0, 5.2],
            [26.0, 4.5],
            [36.0, 4.2],
            [45.0, 4.6],
            [52.0, 4.0],
            [57.0, 0.0],
            [58.0, -7.0],
        ],
        mouth: &[
            [-26.0, -5.0],
            [2.0, -1.0],
            [14.0, -0.2],
            [26.0, 0.0],
            [36.0, -0.4],
            [45.0, -1.0],
            [51.0, -1.8],
            [55.0, -3.5],
            [57.5, -6.5],
        ],
        under: &[
            [-30.0, -13.0],
            [-12.0, -15.0],
            [6.0, -10.5],
            [21.0, -6.4],
            [34.0, -5.4],
            [44.0, -5.2],
            [50.0, -5.0],
            [53.0, -5.0],
            [55.0, -5.0],
        ],
        wide: &[
            [-30.0, 10.0],
            [-8.0, 8.5],
            [6.0, 7.0],
            [20.0, 5.0],
            [40.0, 3.6],
            [54.0, 2.5],
            [58.5, 0.3],
        ],
        horn,
        clear: 0.25,
    },
    ball: 6.6,
    open: 4.5,
    iris: vec3(0.03, 0.34, 0.25),
    pupil: 0.42,
    ring: vec3(0.03, 0.05, 0.06),
    plumes: &[
        [0.0, 4.0],
        [0.15, 5.5],
        [0.7, 9.0],
        [1.0, 16.0],
        [1.5, 30.0],
        [2.0, 36.0],
        [3.0, 34.0],
        [4.0, 30.0],
    ],
    slim: 0.27,
    bare: |_, p| {
        let lore = smooth(-0.6, 0.6, p.z) * 1.5 - (p.y + 1.0).abs();
        let chin = smooth(-1.6, -0.4, p.z) * 1.5 - (p.y + 3.4).abs();
        lore.max(chin)
    },
    naked: |p| ORANGE * (0.80 + 0.2 * smooth(0.0, -2.0, p.y)),
    crest: [0.0, 0.01, 0.0],
    shut: Shut {
        bend: 232.0,
        long: 335.0,
        top: &[[0.0, 0.46], [0.1, 0.24], [0.55, 0.2], [1.0, 0.26]],
        low: &[
            [0.0, 1.7],
            [0.15, 1.86],
            [0.35, 1.74],
            [0.7, 1.42],
            [1.0, 1.1],
        ],
        hand: 262.0,
        arm: 185.0,
        lance: 0.15,
    },
    arm: &ARM,
    reach: &[
        [-40.0, 118.0],
        [110.0, 114.0],
        [270.0, 98.0],
        [330.0, 74.0],
        [370.0, 54.0],
    ],
    hand: &[
        150.0, 157.0, 166.0, 177.0, 190.0, 203.0, 213.0, 218.0, 212.0, 186.0,
    ],
    arms: (18, [136.0, 124.0]),
    fingers: 0.55,
    tail: Tail {
        pairs: 6,
        long: [162.0, 112.0],
        half: 16.0,
        fan: 0.36,
    },
    legs: Legs {
        hip: vec3(30.0, -372.0, -150.0),
        hock: vec3(32.0, -432.0, -152.0),
        foot: vec3(34.0, -492.0, -130.0),
        thick: 5.6,
        toe: 88.0,
        four: true,
        colour: vec3(0.022, 0.021, 0.021),
        web: vec3(0.02, 0.019, 0.019),
        tucked: 480.0,
    },
    paint,
    manner: Manner {
        speed: 14.0,
        rate: 4.6,
        busy: true,
        waves: 0.0,
        sweep: 0.5,
        fold: 0.45,
        bow: 0.0,
        gaze: 0.35,
    },
    hunt: Hunt::Chase,
    draft: 0.60,
};
