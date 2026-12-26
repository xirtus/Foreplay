//! Fishes that lie on one side: the California halibut, with both eyes on its
//! left.

use super::body::spread;
use super::open::web;
use super::{
    BARE, Coat, Dress, Eye, Film, Fin, Flat, Inside, Mouth, PERCH, Plan, RUNNER, SOFT, Scales,
    Seat, Spot, Teeth, flecks, past, soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::along;
use crate::swim::Stroke;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

/// Sand and olive with blots, rings and white flecks, all of them over the
/// fins too.
fn sand(p: Vec2, blots: f32) -> Vec3 {
    let cloud = soft_noise(p * vec2(7.0, 8.0));
    let mut c = vec3(0.385, 0.318, 0.212).lerp(
        vec3(0.195, 0.142, 0.078),
        (0.42 + 1.0 * cloud + 0.8 * soft_noise(p * 26.0 + 5.0)).clamp(0.0, 1.0),
    );
    // Blots of three sizes, frayed; the great ones are paler in the middle.
    let bend = p + 0.012 * vec2(soft_noise(p * 24.0), soft_noise(p * 24.0 + 60.0));
    let mut dark = 0.0f32;
    for (wide, share, deep, s) in [
        (0.150f32, 0.72f32, 0.88f32, 3.0f32),
        (0.078, 0.70, 0.84, 21.0),
        (0.034, 0.62, 0.70, 47.0),
    ] {
        let (d, own) = flecks(bend / wide + s, 0.85);
        let r = 0.17 + 0.17 * (own * 7.0).fract();
        let on = smooth(
            r + 0.07,
            r - 0.09,
            d + 0.17 * soft_noise(p * 3.2 / wide) + 0.11 * soft_noise(p * 11.0 / wide),
        );
        let ring = 1.0 - 0.35 * smooth(0.6 * r, 0.1 * r, d);
        dark = dark.max(on * ring * deep * smooth(share, share - 0.12, own));
    }
    c = c.lerp(vec3(0.052, 0.034, 0.016), dark * blots);
    // Pepper, close and small, of two sizes.
    for (wide, s) in [(0.0034, 9.0), (0.0020, 33.0)] {
        let (d, own) = flecks(p / wide + s + 0.5 * soft_noise(p * 160.0), 1.0);
        let r = 0.07 + 0.30 * own * own;
        c = c.lerp(
            vec3(0.074, 0.044, 0.022),
            0.66 * smooth(r + 0.16, r - 0.12, d),
        );
    }
    c *= 1.0 + 0.20 * soft_noise(p * 210.0) + 0.16 * soft_noise(p * 75.0);
    // Snow, thin.
    let (d, own) = flecks(p / 0.030 + 70.0 + 0.10 * soft_noise(p * 130.0), 0.95);
    let r = 0.012 + 0.050 * (own * 5.0).fract().powi(2);
    c.lerp(
        vec3(0.66, 0.60, 0.50),
        0.80 * smooth(r + 0.05, r - 0.03, d) * smooth(0.45, 0.55, own),
    )
}

/// A long fin: pale rays, and behind each a dark clear skin. `k` counts rays.
fn comb(at: Vec2, k: f32, v: f32) -> Film {
    let behind = k - k.floor();
    let own = soft_noise(vec2(k.floor() * 4.3, 2.0));
    let ray = smooth(0.48, 0.12, behind).max(smooth(0.90, 1.0, behind));
    let groove = (-((behind - 0.17) / 0.035).powi(2)).exp();
    let skin = sand(at, 1.0);
    let web = skin * vec3(0.55, 0.56, 0.56) * (1.0 + 0.4 * soft_noise(at * vec2(420.0, 60.0)));
    let bone = skin.lerp(vec3(0.56, 0.46, 0.28), 0.38 + 0.25 * own) * (1.0 - 0.45 * groove);
    let c = web.lerp(bone, ray);
    let c = c.lerp(
        vec3(0.60, 0.55, 0.40),
        0.55 * smooth(0.88, 1.0, v) * smooth(0.14, 0.32, at.x),
    );
    Film {
        // Skin of the back runs a little way out over it.
        colour: skin.lerp(c, smooth(0.0, 0.16, v + 0.05 * own)),
        clear: 0.30 * (1.0 - ray) * smooth(0.1, 0.5, v),
    }
}

/// The same on a fin: `at` is where its rays stand in the plan.
fn sail(at: Vec2, ray: f32, v: f32) -> Film {
    let mut film = web(sand(at, 1.0) * (0.62 + 0.2 * ray), 0.25, ray);
    film.colour = film
        .colour
        .lerp(vec3(0.58, 0.47, 0.29), 0.22 * ray * smooth(0.0, 0.7, v));
    film
}

/// Its tail: freckled skin runs out over broad rays, and clear slits open
/// between them on the way to the rim.
fn fan(u: f32, v: f32) -> Film {
    const RAYS: f32 = 18.0;
    let at = vec2(
        1.0 + 0.27 * v,
        (0.044 - 0.110 * u) * (1.0 - v) + (0.186 - 0.338 * u) * v,
    );
    let mut c = sand(at, 1.0);
    // More blots, in broken rows across the rays.
    let row = 0.5 + 0.5 * ((v + 0.05 * soft_noise(vec2(u * 7.0, 3.0))) * 24.0).sin();
    let own = soft_noise(at * 34.0 + 90.0);
    let blot = smooth(0.35, 0.95, row + 1.1 * own) * smooth(0.15, 0.40, v);
    c = c.lerp(vec3(0.105, 0.066, 0.034), 0.62 * blot);
    // Each ray is a bundle of threads.
    let thread = soft_noise(vec2(u * RAYS * 9.0, v * 5.0));
    c *= 1.0 + 0.34 * thread * smooth(0.25, 0.60, v);
    let k = u * RAYS;
    let near = k.round();
    let lot = 0.5 + 0.5 * soft_noise(vec2(near * 3.7, 11.0));
    let wide = (0.27 * lot - 0.02).max(0.0) * smooth(0.26 + 0.20 * lot, 0.75, v);
    let frayed = 0.05 * soft_noise(vec2(near * 5.1, v * 9.0));
    let slit =
        smooth(wide + 0.05, wide - 0.04, (k - near).abs() + frayed) * smooth(0.0, 0.05, wide);
    // Rays gleam along the slits.
    let hem = (-(((k - near).abs() - wide - 0.07) / 0.045).powi(2)).exp() * smooth(0.0, 0.05, wide);
    c = c.lerp(vec3(0.60, 0.49, 0.29), 0.26 * hem);
    c = c.lerp(
        vec3(0.105, 0.098, 0.088) * (1.0 + 0.9 * thread),
        0.88 * slit,
    );
    // The first and last are cream, and so is the rim.
    let edge = smooth(0.050, 0.012, u.min(1.0 - u) + 0.010 * own);
    c = c.lerp(vec3(0.66, 0.58, 0.38), 0.88 * edge);
    c = c.lerp(vec3(0.52, 0.46, 0.33), 0.55 * smooth(0.90, 1.0, v));
    Film {
        colour: c,
        clear: 0.06 + 0.22 * slit + 0.15 * smooth(0.5, 1.0, v),
    }
}

pub static HALIBUT: Plan = Plan {
    name: "halibut",
    long: 520.0,
    back: &[
        [0.0, 0.004],
        [0.004, 0.012],
        [0.012, 0.019],
        [0.030, 0.029],
        [0.050, 0.039],
        [0.080, 0.053],
        [0.110, 0.066],
        [0.150, 0.086],
        [0.200, 0.115],
        [0.250, 0.144],
        [0.300, 0.165],
        [0.350, 0.179],
        [0.400, 0.189],
        [0.500, 0.200],
        [0.600, 0.193],
        [0.700, 0.165],
        [0.780, 0.131],
        [0.860, 0.094],
        [0.930, 0.062],
        [0.975, 0.046],
        [1.030, 0.044],
    ],
    belly: &[
        [0.0, -0.030],
        [0.003, -0.042],
        [0.010, -0.054],
        [0.025, -0.074],
        [0.045, -0.095],
        [0.070, -0.116],
        [0.100, -0.136],
        [0.150, -0.160],
        [0.200, -0.178],
        [0.250, -0.193],
        [0.300, -0.207],
        [0.380, -0.228],
        [0.480, -0.240],
        [0.580, -0.239],
        [0.680, -0.217],
        [0.780, -0.180],
        [0.860, -0.140],
        [0.930, -0.100],
        [0.975, -0.074],
        [1.030, -0.066],
    ],
    wide: &[
        [0.0, 0.0],
        [0.003, 0.009],
        [0.012, 0.016],
        [0.03, 0.023],
        [0.08, 0.035],
        [0.15, 0.044],
        [0.30, 0.054],
        [0.50, 0.056],
        [0.66, 0.045],
        [0.80, 0.031],
        [0.92, 0.018],
        [0.98, 0.0085],
        [1.005, 0.0035],
        [1.02, 0.0003],
        [1.03, 0.0001],
    ],
    full: 0.80,
    mouth: Mouth {
        cleft: &[
            [0.0, -0.006],
            [0.020, -0.028],
            [0.045, -0.055],
            [0.076, -0.086],
        ],
        gape: 0.05,
        lip: 0.0042,
        tip: -0.004,
        strap: &[[0.014, 0.000], [0.040, -0.033], [0.070, -0.072]],
        strap_wide: 0.0150,
        teeth: Teeth::Cones(16, 0.0036),
    },
    cover: &[
        [0.205, 0.046],
        [0.238, 0.039],
        [0.266, 0.022],
        [0.285, -0.005],
        [0.290, -0.035],
        [0.283, -0.065],
        [0.264, -0.098],
        [0.236, -0.126],
        [0.200, -0.149],
        [0.160, -0.164],
    ],
    ridge: &[
        [0.194, 0.020],
        [0.206, -0.035],
        [0.207, -0.065],
        [0.200, -0.091],
        [0.174, -0.112],
        [0.120, -0.126],
    ],
    crisp: 0.95,
    eye: Eye {
        kind: AnimalEye::Halibut,
        at: vec2(0.0720, -0.0260),
        open: 0.0092,
        bulge: -0.30,
    },
    nostrils: &[[0.0400, 0.0100, 0.0020], [0.0500, 0.0165, 0.0018]],
    side: &[
        [0.285, 0.008],
        [0.300, 0.050],
        [0.325, 0.082],
        [0.360, 0.090],
        [0.400, 0.074],
        [0.440, 0.036],
        [0.480, 0.004],
        [0.540, -0.008],
        [0.700, -0.009],
        [1.000, -0.010],
    ],
    scales: Scales {
        high: 0.0040,
        long: 0.80,
        rise: 0.022,
        jitter: 0.020,
        cheek: 0.9,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.100, 0.966),
            rim: &[
                [0.092, 0.068],
                [0.120, 0.092],
                [0.180, 0.133],
                [0.260, 0.180],
                [0.340, 0.222],
                [0.420, 0.258],
                [0.500, 0.277],
                [0.570, 0.280],
                [0.660, 0.262],
                [0.760, 0.222],
                [0.860, 0.165],
                [0.930, 0.112],
                [0.990, 0.056],
            ],
            rays: 71.0,
            wave: vec2(0.010, 22.0),
            dye: |u, v, _| {
                comb(
                    vec2(0.100 + 0.866 * spread(u), 0.20 + 0.09 * v),
                    71.0 * u,
                    v,
                )
            },
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.300, 0.966),
            rim: &[
                [0.305, -0.226],
                [0.360, -0.258],
                [0.440, -0.297],
                [0.520, -0.319],
                [0.600, -0.326],
                [0.690, -0.311],
                [0.790, -0.268],
                [0.880, -0.205],
                [0.945, -0.145],
                [0.992, -0.090],
            ],
            rays: 54.0,
            wave: vec2(0.010, 17.0),
            dye: |u, v, _| {
                comb(
                    vec2(0.300 + 0.666 * spread(u), -0.24 - 0.09 * v),
                    54.0 * u,
                    v,
                )
            },
            ..SOFT
        },
        Fin {
            rim: &[
                [1.214, 0.186],
                [1.248, 0.110],
                [1.272, 0.050],
                [1.280, 0.000],
                [1.284, -0.050],
                [1.280, -0.100],
                [1.266, -0.152],
            ],
            rays: 18.0,
            bow: 0.0,
            dye: |u, v, _| fan(u, v),
            ..SOFT
        },
        Fin {
            seat: Seat::Pelvic(0.232, 0.262, 0.15),
            rim: &[[0.238, -0.256], [0.262, -0.262], [0.284, -0.238]],
            rays: 6.0,
            dye: |u, v, ray| sail(vec2(0.25 + 0.03 * u, -0.6 - 0.07 * v), ray, v),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.298, -0.014),
                base: 0.030,
                off: 0.24,
                hang: -0.40,
                twist: 0.15,
            },
            rim: &[
                [0.150, 0.006],
                [0.146, -0.022],
                [0.112, -0.050],
                [0.066, -0.052],
            ],
            rays: 11.0,
            dye: |u, v, ray| sail(vec2(0.3 + 0.15 * v, 0.7 - 0.05 * u), ray, v),
            ..SOFT
        },
    ],
    dress: Dress {
        flat: Some(Flat {
            eye: vec2(0.0880, 0.0560),
            sunk: 0.55,
            hills: [vec2(0.0757, -0.0140), vec2(0.0880, 0.0465)],
            wide: 0.0205,
            rise: 0.0125,
            under: 0.62,
            paint: |s| {
                let mut c = Coat::dull(vec3(0.72, 0.67, 0.61));
                c.colour *= 1.0 + 0.08 * soft_noise(s.p * 9.0);
                c.colour = c
                    .colour
                    .lerp(vec3(0.66, 0.46, 0.40), 0.35 * smooth(0.02, -0.03, s.cover));
                c
            },
        }),
        fleshy: 0.90,
        jaw: Some((0.46, vec3(0.52, 0.46, 0.33))),
        ..BARE
    },
    finlets: None,
    paint: halibut,
    inside: Inside {
        trunk: 10,
        tail: 25,
        spine: &[
            [0.200, 0.010],
            [0.400, 0.000],
            [0.700, -0.008],
            [1.000, -0.010],
        ],
        flesh: vec3(0.74, 0.62, 0.54),
        red: 0.010,
        fingers: 4,
        throat: 7,
        gas: 0.0,
        ..PERCH
    },
    stroke: Stroke {
        fast: 1.6,
        // As fast as its cousin, the bastard halibut, was tagged in the sea.
        slow: 0.30,
        rate: 2.2,
        ..RUNNER
    },
};

/// The place on its skin laid out flat, so that no mark is drawn long where the
/// skin turns under.
fn round(s: &Spot) -> Vec2 {
    let deep = (along(HALIBUT.wide, s.p.x) - s.q.z.abs()).max(0.0);
    s.p + Vec2::Y * deep * (s.up - 0.5).signum()
}

fn halibut(s: &Spot) -> Coat {
    // The great blots are few on the head.
    let mut c = Coat::dull(sand(round(s), 1.0 - 0.72 * smooth(0.01, -0.02, s.cover)));
    // The free bone of the upper jaw is pale skin.
    let on = past(HALIBUT.mouth.strap, s.p).abs();
    let there =
        smooth(0.0135, 0.0095, on) * smooth(0.012, 0.030, s.p.x) * smooth(0.082, 0.074, s.p.x);
    c.colour = c.colour.lerp(vec3(0.46, 0.42, 0.33), 0.24 * there);
    // So is the hem of the bone before its gill cover.
    let hem = past(HALIBUT.ridge, s.p).abs();
    let long = smooth(0.014, -0.010, s.p.y) * smooth(0.130, 0.175, s.p.x);
    c.colour = c.colour.lerp(
        vec3(0.56, 0.49, 0.36),
        0.60 * long * smooth(0.0032, 0.0012, hem),
    );
    // Smudges on its cheeks, and olive on the hills of its eyes.
    let head = smooth(0.0, -0.012, s.cover);
    let smudge = smooth(0.10, 0.34, soft_noise(s.p * 44.0 + 17.0));
    c.colour = c
        .colour
        .lerp(vec3(0.120, 0.074, 0.036), 0.55 * head * smudge);
    if let Some(f) = HALIBUT.dress.flat {
        let hill = smooth(0.0, 0.5 * f.rise, f.hill(s.p, 0.0));
        c.colour *= Vec3::ONE.lerp(vec3(0.55, 0.56, 0.49), hill);
    }
    c.rough = 0.30;
    // Its gill cover stands open: behind it a slit, dark red within, and
    // below that the pale skin that folds under the throat. The shoulder
    // behind has a pale hem.
    let low = smooth(-0.070, -0.125, s.p.y);
    let open = smooth(0.004, -0.050, s.p.y) * (0.0125 + 0.008 * low);
    if open > 1e-4 {
        let d = s.cover / open;
        let within = smooth(-0.03, 0.03, d) * smooth(1.06, 0.94, d);
        let red = vec3(0.100, 0.044, 0.024) * (0.25 + 0.85 * smooth(0.05, 0.9, d));
        let folds = 1.0 + 0.10 * soft_noise(vec2(s.cover * 420.0, s.p.y * 30.0));
        let pale = vec3(0.50, 0.46, 0.40) * folds * (0.35 + 0.65 * smooth(0.02, 0.45, d));
        c.colour = c.colour.lerp(red.lerp(pale, low), within);
        let hem = (-((d - 1.10) / 0.13).powi(2)).exp() + (-((d + 0.14) / 0.12).powi(2)).exp();
        c.colour = c.colour.lerp(
            vec3(0.55, 0.47, 0.33),
            0.55 * hem * smooth(0.0, 0.006, open),
        );
        c.lift += 0.0045 * hem - 0.006 * within * (1.0 - 0.5 * low);
    }
    let body = smooth(0.0, 0.006, s.cover);
    c.colour *= 1.0 + 0.10 * (s.own - 0.5) - 0.12 * body * smooth(0.72, 0.98, s.edge);
    c
}
