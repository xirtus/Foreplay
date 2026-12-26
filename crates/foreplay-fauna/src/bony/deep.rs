//! Fishes of the deep sea: the humpback anglerfish, measured on a female that
//! had come up to the light off Tenerife.

use super::{
    BARE, Coat, Dress, Eye, Film, Fin, Inside, Lure, Mouth, PERCH, Plan, ROWER, SOFT, Scales, Seat,
    Spot, Teeth, Trap, flecks, soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::beside;
use crate::swim::Stroke;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

/// Black as velvet, worn pale in a net of ridges round small dark pits.
fn velvet(p: Vec2) -> Vec3 {
    // Clouds of worn velvet, drawn out a little along the way it is stretched.
    let q = Vec2::from_angle(-0.95).rotate(p) / vec2(1.5, 1.0);
    let cloud = 0.50 * soft_noise(p * 6.0 + 11.0)
        + 0.38 * soft_noise(q * 17.0)
        + 0.34 * soft_noise(q * 44.0 + 5.0)
        + 0.55 * soft_noise(q * 105.0 + 8.0)
        + 0.50 * soft_noise(q * 210.0 + 3.0);
    // Small dark pits, longer than wide, lie close together in it.
    let pit = smooth(0.02, 0.42, soft_noise(q * vec2(62.0, 95.0) + 60.0));
    let cloud = smooth(-0.95, 1.15, cloud) * (1.0 - 0.85 * pit);
    // Folds run up from the corner of the mouth to the arm of the breast fin.
    let run = Vec2::from_angle(-0.85).rotate(p);
    let fold = 1.0 - 2.2 * soft_noise(run * vec2(7.0, 42.0) + 0.6 * soft_noise(p * 11.0)).abs();
    let near = smooth(0.17, 0.05, (p - vec2(0.50, -0.10)).length());
    let cloud = cloud + 0.45 * near * fold.max(0.0).powi(3);
    // Creases cross in a thin pale net where it is worn.
    let bend = q + 0.010 * vec2(soft_noise(p * 40.0), soft_noise(p * 40.0 + 40.0));
    let crease = |k: f32, s: f32| smooth(0.075, 0.0, soft_noise(bend * k + s).abs());
    let net = crease(26.0, 0.0).max(0.8 * crease(55.0, 30.0));
    let net = net * smooth(-0.1, 0.5, soft_noise(p * 9.0 + 90.0));
    // All of it in grains, some of which glint.
    let grain = 0.5 + 0.5 * soft_noise(p * 430.0);
    let glint = smooth(0.70, 0.95, 0.5 + 0.5 * soft_noise(p * 760.0 + 9.0));
    let worn = (cloud + 0.60 * net) * (0.10 + 1.45 * grain * grain) + 0.70 * glint * cloud;
    let hue = vec3(0.020, 0.013, 0.027).lerp(
        vec3(0.036, 0.018, 0.031),
        smooth(-0.2, 0.4, soft_noise(p * 4.0 + 70.0)),
    );
    hue.lerp(vec3(0.225, 0.200, 0.340), (0.80 * worn).clamp(0.0, 1.0))
}

fn hide(s: &Spot) -> Coat {
    let p = s.p;
    let mut c = velvet(p);
    // Darkest over the back, palest on the chin.
    c *= 1.0 - 0.72 * smooth(0.60, 0.84, s.up);
    let chin = smooth(0.17, 0.02, p.x + 0.20 * (p.y + 0.30).max(0.0));
    c = c.lerp(
        vec3(0.460, 0.420, 0.600),
        0.85 * chin * (0.45 + 0.55 * (0.5 + 0.5 * soft_noise(p * 430.0))),
    );
    // Redder low on the throat.
    let red = smooth(-0.30, -0.46, p.y) * smooth(0.18, 0.30, p.x);
    c = c.lerp(c * vec3(2.4, 1.9, 1.9), red);
    // The root of the tail is dark, as the skin on its rays is.
    c = c.lerp(vec3(0.034, 0.016, 0.026), 0.85 * smooth(0.90, 0.99, p.x));
    // Small warts with which it feels the water, white, each its own size.
    let mut on = 0.0f32;
    for (size, many, turn) in [(0.026, 0.80, 0.5), (0.013, 0.90, -1.1)] {
        // Longer than wide, and ragged.
        let q = Vec2::from_angle(turn).rotate(p) / vec2(1.8, 1.0) + 0.0007 * soft_noise(p * 900.0);
        let (d, own) = flecks(q / size + 5.0, 0.95);
        let r = 0.0005 + 0.0008 * (own * 57.0).fract();
        on = on.max(smooth(1.25, 0.75, d * size / r) * smooth(many, many + 0.02, own));
    }
    // One row runs along behind the upper lip.
    let row = (beside(HUMPBACK.mouth.cleft, p).abs() - 0.017).abs();
    let step = ((p.y * 62.0 + 0.5 * soft_noise(p * 40.0)).fract() - 0.5).abs() / 62.0;
    let line = smooth(0.0019, 0.0011, row.hypot(step)) * smooth(0.02, -0.01, p.y);
    c = c.lerp(
        vec3(0.62, 0.58, 0.70),
        0.85 * on.max(line * smooth(0.0, 0.1, p.x - 0.16)),
    );
    // A pale wart before the eye is its nose, with a dark pit over it.
    let from = p - vec2(0.2737, 0.0718);
    let nose = from.length();
    let own = soft_noise(p * 260.0);
    let pit = (from - vec2(0.001, 0.020)).length();
    c *= 1.0 - 0.85 * smooth(0.013, 0.006, pit + 0.004 * own);
    c = c.lerp(
        vec3(0.50, 0.44, 0.60) * (1.0 + 0.5 * own),
        0.85 * smooth(0.0100, 0.0065, nose + 0.0040 * own),
    );
    let mut coat = Coat::dull(c);
    coat.rough = 0.80;
    let wart = smooth(0.012, 0.004, nose + 0.0030 * own);
    let run = Vec2::from_angle(-0.85).rotate(p);
    let fold = 1.0 - 2.2 * soft_noise(run * vec2(7.0, 42.0) + 0.6 * soft_noise(p * 11.0)).abs();
    let near = smooth(0.22, 0.05, (p - vec2(0.50, -0.10)).length());
    coat.lift = 0.0045 * near * fold.max(0.0)
        + 0.0012 * soft_noise(p * 40.0)
        + 0.0007 * soft_noise(p * 130.0)
        + 0.006 * wart
        - 0.004 * smooth(0.013, 0.006, pit)
        + 0.0008 * on;
    coat
}

/// What hangs and swells on it: the arm of the breast fin and the small gill
/// opening behind that.
fn swell(p: Vec2, _: f32) -> [f32; 2] {
    let oval = |at: Vec2, turn: f32, size: Vec2| {
        (Vec2::from_angle(turn).rotate(p - at) / size).length_squared()
    };
    // A lobe that carries the fan of the fin, thickest under its rays.
    let arm = (1.0 - oval(vec2(0.652, 0.160), 0.62, vec2(0.128, 0.072))).max(0.0);
    let arm = arm.powf(0.62);
    let gill = smooth(
        1.05,
        0.70,
        oval(vec2(0.732, 0.092), 0.85, vec2(0.046, 0.022)).sqrt(),
    );
    let fold = smooth(
        1.1,
        0.2,
        oval(vec2(0.548, 0.165), -0.85, vec2(0.056, 0.017)).sqrt(),
    );
    // Loose skin over the belly.
    let loose = smooth(-0.10, -0.30, p.y) * smooth(0.35, 0.50, p.x);
    let bag = soft_noise(p * vec2(9.0, 14.0));
    [
        0.016 * arm - 0.034 * gill - 0.024 * fold + 0.009 * loose * bag,
        gill.max(0.9 * fold),
    ]
}

/// Glass between dark rays.
fn pane(u: f32, v: f32, ray: f32, dark: f32) -> Film {
    let own = soft_noise(vec2(u * 70.0, v * 5.0));
    let bone = vec3(0.030, 0.016, 0.030).lerp(
        vec3(0.15, 0.12, 0.21),
        smooth(0.3, 1.0, v) * (0.55 + 0.45 * own),
    );
    // The skin of the body climbs up the rays and hangs in bays between them.
    let root = smooth(0.17, 0.10, v + dark + 0.02 * own - 0.20 * ray);
    let slim = v.powf(1.3);
    let on = smooth(0.03 + 0.50 * slim, 0.12 + 0.72 * slim, ray).max(root);
    let edge = smooth(0.970, 0.995, v);
    // Fine folds of the glassy skin run out between them and catch the light.
    let fold = smooth(0.35, 0.80, soft_noise(vec2(u * 95.0, v * 3.0 + 7.0))) * smooth(0.2, 0.6, v);
    let colour = vec3(0.050, 0.135, 0.245)
        .lerp(vec3(0.34, 0.42, 0.58), (0.6 * edge).max(0.45 * fold))
        .lerp(bone, on);
    // Above 1, light goes straight on through that share of it.
    let glass = 0.66 * (1.0 - on) * (1.0 - 0.5 * edge) * (1.0 - 0.35 * fold);
    Film {
        colour,
        clear: if on > 0.6 { 0.05 } else { 1.0 + glass },
    }
}

pub static HUMPBACK: Plan = Plan {
    name: "anglerfish",
    long: 130.0,
    back: &[
        [0.0000, -0.2310],
        [0.0059, -0.1956],
        [0.0275, -0.1465],
        [0.0729, -0.0903],
        [0.1121, -0.0562],
        [0.1548, -0.0495],
        [0.1600, -0.0400],
        [0.1615, 0.0190],
        [0.1625, 0.0271],
        [0.1665, 0.0582],
        [0.1891, 0.1026],
        [0.2036, 0.1204],
        [0.2479, 0.1600],
        [0.2921, 0.2001],
        [0.3364, 0.2329],
        [0.3806, 0.2591],
        [0.4248, 0.2760],
        [0.4690, 0.2855],
        [0.5133, 0.2864],
        [0.5576, 0.2816],
        [0.6018, 0.2715],
        [0.6461, 0.2606],
        [0.6903, 0.2525],
        [0.7346, 0.2462],
        [0.7788, 0.2389],
        [0.8230, 0.2317],
        [0.8672, 0.2244],
        [0.9115, 0.2190],
        [0.9557, 0.2163],
        [1.0000, 0.2163],
        [1.0299, 0.2172],
    ],
    belly: &[
        [0.0000, -0.2624],
        [0.0063, -0.2941],
        [0.0344, -0.3439],
        [0.0769, -0.3982],
        [0.1403, -0.4525],
        [0.2036, -0.4887],
        [0.2479, -0.4959],
        [0.3081, -0.5007],
        [0.3782, -0.5094],
        [0.4321, -0.5104],
        [0.4480, -0.4932],
        [0.4690, -0.4443],
        [0.5133, -0.3786],
        [0.5576, -0.3258],
        [0.6018, -0.2851],
        [0.6461, -0.2349],
        [0.6903, -0.1836],
        [0.7346, -0.1413],
        [0.7788, -0.1003],
        [0.8230, -0.0633],
        [0.8672, -0.0386],
        [0.9115, -0.0109],
        [0.9557, 0.0262],
        [1.0000, 0.0525],
        [1.0299, 0.0615],
    ],
    wide: &[
        [0.0, 0.0],
        [0.008, 0.05],
        [0.03, 0.085],
        [0.08, 0.125],
        [0.15, 0.165],
        [0.21, 0.203],
        [0.28, 0.232],
        [0.36, 0.246],
        [0.5, 0.243],
        [0.63, 0.2],
        [0.75, 0.137],
        [0.85, 0.084],
        [0.93, 0.05],
        [0.985, 0.027],
        [1.03, 0.004],
    ],
    full: 0.86,
    mouth: Mouth {
        cleft: &[
            [0.1615, 0.0136],
            [0.1690, 0.0127],
            [0.1864, 0.0109],
            [0.2120, 0.0027],
            [0.2311, -0.0195],
            [0.2593, -0.0800],
            [0.2835, -0.1427],
            [0.3023, -0.2081],
            [0.3096, -0.2443],
            [0.3122, -0.2741],
        ],
        gape: 0.35,
        lip: 0.006,
        tip: -0.1615,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Fangs(17, 0.072),
    },
    cover: &[
        [0.560, 0.120],
        [0.620, 0.090],
        [0.660, 0.040],
        [0.655, -0.030],
        [0.600, -0.080],
    ],
    ridge: &[
        [0.400, 0.050],
        [0.420, 0.000],
        [0.420, -0.050],
        [0.380, -0.100],
    ],
    crisp: 0.0,
    eye: Eye {
        kind: AnimalEye::Angler,
        at: vec2(0.3154, 0.0944),
        open: 0.0180,
        bulge: 0.02,
    },
    nostrils: &[],
    // It has no line along its side, only warts.
    side: &[[1.400, 0.0], [1.500, 0.0]],
    // Nor scales.
    scales: Scales {
        high: 0.010,
        long: 0.80,
        rise: 0.0,
        jitter: 0.0,
        cheek: 0.0,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.663, 0.918),
            rim: &[
                [0.6465, 0.3409],
                [0.6675, 0.3971],
                [0.742, 0.4038],
                [0.8467, 0.3761],
                [0.9255, 0.3824],
                [0.9804, 0.3343],
            ],
            rays: 14.0,
            spines: 14.0,
            cut: 0.13,
            wave: vec2(0.020, 9.0),
            dye: |u, v, ray| pane(u, v, ray, 0.0),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.900, 0.966),
            rim: &[[1.0054, -0.0065], [1.0674, 0.0159], [1.0484, 0.0239]],
            rays: 4.0,
            spines: 4.0,
            cut: 0.30,
            dye: |u, v, ray| pane(u, v, ray, 0.0),
            ..SOFT
        },
        Fin {
            rim: &[
                [1.0441, 0.3825],
                [1.104, 0.3313],
                [1.1612, 0.2419],
                [1.2015, 0.1518],
                [1.2357, 0.0691],
                [1.2539, 0.0253],
            ],
            rays: 9.0,
            spines: 9.0,
            cut: 0.10,
            wave: vec2(0.020, 7.0),
            dye: |u, v, ray| pane(u, v, ray, -0.02),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.573, 0.169),
                base: 0.118,
                off: 0.32,
                hang: -0.95,
                twist: 0.0,
            },
            rim: &[
                [0.0770, 0.0717],
                [0.1211, 0.0884],
                [0.1593, 0.0789],
                [0.2152, 0.0343],
                [0.2423, -0.0251],
                [0.2320, -0.0883],
                [0.1959, -0.1365],
                [0.1639, -0.1523],
            ],
            rays: 21.0,
            spines: 21.0,
            cut: 0.012,
            dye: |u, v, ray| {
                let skin = vec3(0.42, 0.36, 0.36)
                    * velvet(vec2(0.62 + 0.24 * (u - 0.5) * (0.5 + v), 0.21 * v));
                let far = v + 0.05 * soft_noise(vec2(u * 9.0, 2.0));
                let out = smooth(0.46, 0.66, far);
                let own = soft_noise(vec2(u * 60.0, v * 9.0));
                let rib = vec3(0.135, 0.115, 0.185) * (1.0 + 0.5 * own);
                let streak = 0.5 + 0.5 * soft_noise(vec2(u * 170.0, v * 6.0));
                let pane = vec3(0.022, 0.019, 0.046) * (0.6 + 0.9 * streak) + 0.16 * skin;
                let rim = smooth(0.975, 0.995, v);
                let fan = pane
                    .lerp(rib, (0.75 + 0.35 * own) * smooth(0.62, 0.98, ray))
                    .lerp(vec3(0.20, 0.17, 0.27), 0.5 * rim);
                Film {
                    colour: skin.lerp(fan, out),
                    clear: 0.0,
                }
            },
            ..SOFT
        },
    ],
    dress: Dress {
        folds: Some(swell),
        trap: Some(Trap {
            lower: &[
                [0.0000, -0.2308],
                [0.0059, -0.1952],
                [0.0275, -0.1460],
                [0.0729, -0.0897],
                [0.1121, -0.0556],
                [0.1548, -0.0489],
                [0.1783, -0.0597],
                [0.1992, -0.0799],
                [0.2155, -0.1214],
                [0.2421, -0.1792],
                [0.2688, -0.2339],
                [0.2986, -0.2679],
                [0.3122, -0.2741],
            ],
            maw: vec3(0.030, 0.017, 0.030),
            throat: vec2(0.560, -0.080),
        }),
        lure: Some(Lure {
            way: [
                [0.2181, 0.0884],
                [0.2639, 0.1731],
                [0.3097, 0.2577],
                [0.3543, 0.3307],
                [0.3918, 0.4146],
            ],
            stalk: 0.0058,
            bulb: 0.0215,
        }),
        fleshy: 1.0,
        arm: 0.50,
        ..BARE
    },
    finlets: None,
    paint: hide,
    inside: Inside {
        trunk: 8,
        tail: 11,
        spine: &[
            [0.400, 0.170],
            [0.600, 0.150],
            [0.800, 0.125],
            [1.000, 0.135],
        ],
        flesh: vec3(0.62, 0.52, 0.50),
        red: 0.004,
        fingers: 2,
        throat: 6,
        gas: 0.0,
        ..PERCH
    },
    stroke: Stroke {
        fast: 0.6,
        // 0.24 lengths a second, as a dreamer was filmed.
        slow: 0.04,
        rate: 1.4,
        ..ROWER
    },
};
