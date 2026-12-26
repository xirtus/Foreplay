//! The muscles that show through the skin of the hoofed animals. All five have
//! the same ones in the same order, so they are written down once, in points of
//! a cow drawn from the side, and laid over each animal by its bony places.
//!
//! Which muscles show, their outline and how strongly they stand out follow a
//! drawn study sheet. Where the bones are, and so how large each muscle is,
//! comes from the animal's own measured sheet.

use bevy_math::{Mat2, Vec2, vec2};

/// Places that can be felt through the skin, on the drawing: withers, point of
/// the shoulder, elbow, wrist, hip bone, pin bone, stifle, hock, nape, throat,
/// breast, loin and belly.
const DRAWN: [[f32; 2]; 13] = [
    [123.0, 36.0],
    [112.0, 89.0],
    [135.0, 98.0],
    [126.0, 131.0],
    [209.0, 45.0],
    [249.0, 50.0],
    [221.0, 94.0],
    [251.0, 119.0],
    [84.0, 38.0],
    [72.0, 72.0],
    [102.0, 110.0],
    [175.0, 38.0],
    [165.0, 110.0],
];

/// The same places on an animal: height and place ahead, in metres of its sheet.
struct Frame {
    places: [[f32; 2]; 13],
    /// How strongly shoulder and neck, trunk, hindquarters and lower legs show.
    strong: [f32; 4],
}

#[rustfmt::skip]
const COW: Frame = Frame {
    places: [[1.42, 0.30], [0.95, 0.58], [0.80, 0.35], [0.45, 0.44], [1.28, -0.45], [1.26, -0.87], [0.82, -0.50],
        [0.55, -0.86], [1.42, 1.00], [1.15, 1.14], [0.66, 0.62], [1.42, -0.10], [0.60, -0.10]],
    strong: [1.3, 1.1, 1.2, 1.1],
};

#[rustfmt::skip]
const BUFFALO: Frame = Frame {
    places: [[1.40, 0.32], [0.93, 0.555], [0.70, 0.34], [0.38, 0.45], [1.26, -0.46], [1.17, -0.86], [0.73, -0.50],
        [0.48, -0.88], [1.38, 1.00], [1.08, 1.10], [0.60, 0.60], [1.39, -0.10], [0.53, -0.10]],
    strong: [3.2, 2.4, 3.4, 2.6],
};

#[rustfmt::skip]
const BISON: Frame = Frame {
    places: [[1.76, 0.42], [0.93, 0.555], [0.72, 0.34], [0.38, 0.45], [1.27, -0.46], [1.13, -0.86], [0.72, -0.51],
        [0.47, -0.88], [1.46, 1.05], [0.98, 1.02], [0.62, 0.62], [1.52, -0.10], [0.60, -0.10]],
    strong: [2.4, 1.8, 2.4, 1.8],
};

#[rustfmt::skip]
const PIG: Frame = Frame {
    places: [[0.80, 0.24], [0.50, 0.42], [0.40, 0.225], [0.19, 0.30], [0.80, -0.33], [0.70, -0.64], [0.42, -0.36],
        [0.23, -0.60], [0.74, 0.66], [0.42, 0.64], [0.36, 0.40], [0.87, -0.08], [0.32, -0.05]],
    strong: [0.6, 0.35, 0.65, 0.5],
};

#[rustfmt::skip]
const BOAR: Frame = Frame {
    places: [[0.90, 0.25], [0.55, 0.42], [0.44, 0.225], [0.19, 0.30], [0.80, -0.22], [0.69, -0.49], [0.47, -0.22],
        [0.26, -0.46], [0.84, 0.58], [0.52, 0.62], [0.47, 0.42], [0.91, -0.03], [0.46, 0.03]],
    strong: [0.8, 0.7, 1.0, 0.9],
};

/// A muscle: its outline in points of the drawing, how far a broad one stands out
/// on a cow in millimetres, and which part of the body it belongs to.
type Muscle = (&'static [[f32; 2]], f32, usize);

#[rustfmt::skip]
const MUSCLES: &[Muscle] = &[
    // Trapezius, before and behind the spine of the shoulder blade.
    (&[[85.0, 38.0], [104.0, 37.0], [120.0, 38.0], [117.0, 50.0], [112.0, 67.0], [100.0, 57.0]], 7.0, 0),
    (&[[125.0, 37.0], [145.0, 38.0], [163.0, 40.0], [145.0, 46.0], [122.0, 53.0], [119.0, 51.0]], 7.0, 0),
    // From the back of the head down to the arm.
    (&[[84.0, 41.0], [100.0, 58.0], [111.0, 69.0], [111.0, 92.0], [103.0, 88.0], [92.0, 74.0], [80.0, 56.0], [76.0, 48.0]], 8.0, 0),
    // Under it, down the throat to the breastbone.
    (&[[73.0, 64.0], [82.0, 72.0], [92.0, 84.0], [103.0, 97.0], [99.0, 100.0], [90.0, 88.0], [80.0, 76.0], [72.0, 70.0]], 7.0, 0),
    // The muscles on the shoulder blade, and the deltoid.
    (&[[121.0, 57.0], [131.0, 51.0], [131.0, 59.0], [123.0, 76.0], [112.0, 92.0], [111.0, 80.0], [113.0, 66.0]], 11.0, 0),
    // Triceps: its long head and its outer head.
    (&[[131.0, 60.0], [134.0, 72.0], [137.0, 88.0], [133.0, 94.0], [126.0, 86.0], [120.0, 82.0], [126.0, 70.0]], 13.0, 0),
    (&[[119.0, 83.0], [127.0, 88.0], [133.0, 95.0], [131.0, 100.0], [122.0, 99.0], [112.0, 93.0]], 13.0, 0),
    // The breast.
    (&[[98.0, 92.0], [112.0, 98.0], [118.0, 109.0], [108.0, 111.0], [98.0, 106.0], [92.0, 94.0]], 7.0, 0),
    // Latissimus, a broad sheet that gathers behind the shoulder.
    (&[[133.0, 52.0], [150.0, 45.0], [158.0, 41.0], [168.0, 48.0], [175.0, 62.0], [160.0, 71.0], [138.0, 84.0], [135.0, 70.0], [131.0, 58.0]], 7.0, 1),
    // The slanting muscle of the belly.
    (&[[176.0, 63.0], [190.0, 55.0], [204.0, 53.0], [205.0, 65.0], [200.0, 80.0], [186.0, 97.0], [168.0, 101.0], [152.0, 98.0], [139.0, 92.0], [138.0, 87.0], [156.0, 75.0]], 7.0, 1),
    // The breast behind the elbow.
    (&[[138.0, 94.0], [150.0, 100.0], [158.0, 108.0], [137.0, 109.0]], 5.0, 1),
    // Under the loin.
    (&[[172.0, 48.0], [185.0, 45.0], [203.0, 45.0], [196.0, 51.0], [185.0, 55.0], [176.0, 54.0]], 6.0, 1),
    // The tensor before the thigh.
    (&[[208.0, 50.0], [213.0, 58.0], [221.0, 66.0], [216.0, 71.0], [215.0, 82.0], [217.0, 92.0], [211.0, 82.0], [208.0, 66.0]], 11.0, 2),
    // Gluteus over the hip.
    (&[[211.0, 42.0], [222.0, 40.0], [230.0, 45.0], [235.0, 54.0], [233.0, 66.0], [222.0, 60.0], [213.0, 51.0]], 11.0, 2),
    // Biceps of the thigh, in two slips.
    (&[[230.0, 41.0], [240.0, 42.0], [245.0, 52.0], [246.0, 64.0], [241.0, 76.0], [227.0, 89.0], [229.0, 76.0], [235.0, 62.0], [235.0, 52.0]], 13.0, 2),
    (&[[242.0, 76.0], [244.0, 84.0], [240.0, 99.0], [227.0, 92.0], [228.0, 88.0]], 11.0, 2),
    // Semitendinosus, down the back of the thigh.
    (&[[246.0, 51.0], [251.0, 56.0], [251.0, 75.0], [246.0, 96.0], [242.0, 99.0], [245.0, 82.0], [247.0, 66.0]], 12.0, 2),
    // The long muscles of the shin.
    (&[[226.0, 101.0], [232.0, 103.0], [243.0, 117.0], [243.0, 123.0], [233.0, 112.0]], 9.0, 3),
    (&[[233.0, 102.0], [242.0, 101.0], [245.0, 109.0], [250.0, 118.0], [245.0, 116.0]], 9.0, 3),
    // The long muscles of the forearm.
    (&[[114.0, 96.0], [121.0, 102.0], [122.0, 115.0], [126.0, 128.0], [121.0, 127.0], [119.0, 112.0]], 9.0, 3),
    (&[[124.0, 103.0], [129.0, 102.0], [130.0, 118.0], [129.0, 128.0], [126.0, 126.0], [123.0, 112.0]], 9.0, 3),
    (&[[130.0, 103.0], [135.0, 103.0], [134.0, 118.0], [131.0, 128.0], [130.0, 116.0]], 9.0, 3),
];

/// How far inside its edge a muscle has come to its full height, in points.
const ROUND: f32 = 7.0;

/// One muscle on an animal: its outline (height, ahead), how far it stands out in
/// millimetres and how far inside its edge it does so, in metres.
pub(crate) struct Slab {
    edge: Vec<Vec2>,
    high: f32,
    round: f32,
}

/// The muscles of a hoofed animal from the side, in metres of its sheet; none
/// for anyone else.
pub(crate) fn slabs(name: &str) -> Vec<Slab> {
    let frame = match name {
        "cow" | "bull" => COW,
        "buffalo" => BUFFALO,
        "bison" => BISON,
        "pig" => PIG,
        "boar" => BOAR,
        _ => return Vec::new(),
    };
    let slab = |&(edge, high, part): &Muscle| {
        let laid = rounded(edge).into_iter().map(|p| frame.lay(p));
        let (edge, big): (Vec<_>, Vec<_>) = laid.unzip();
        Slab {
            high: high * frame.strong[part],
            round: ROUND * big.iter().sum::<f32>() / big.len() as f32,
            edge,
        }
    };
    MUSCLES.iter().map(slab).collect()
}

/// How far the muscles lift the skin at a place, in millimetres: nothing at their
/// edges, so that a groove runs where two meet, and round from there.
pub(crate) fn swell(all: &[Slab], p: Vec2) -> f32 {
    all.iter().map(|s| s.high * s.rise(p)).fold(0.0, f32::max)
}

impl Slab {
    /// 0 outside, rising to 1 well inside.
    fn rise(&self, p: Vec2) -> f32 {
        let (mut close, mut inside) = (0.0_f32, false);
        for (i, &a) in self.edge.iter().enumerate() {
            let b = self.edge[(i + 1) % self.edge.len()];
            let t = ((p - a).dot(b - a) / a.distance_squared(b)).clamp(0.0, 1.0);
            // All of its edge counts, the nearest most, or a ridge would run
            // where one side comes nearer than the other.
            close += a.distance(b) * p.distance_squared(a.lerp(b, t)).max(1e-9).powf(-2.5);
            if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (b.x - a.x) * (p.y - a.y) / (b.y - a.y) {
                inside = !inside;
            }
        }
        if !inside {
            return 0.0;
        }
        // Beside a long straight edge this is the way to it.
        let near = (4.0 / (3.0 * close)).sqrt().sqrt();
        // The skin runs over the grooves, not into them.
        let skin = 0.10 * self.round;
        let t = ((near.hypot(skin) - skin) / self.round).min(1.0);
        t * (2.0 - t)
    }
}

/// The outline with its corners taken off.
fn rounded(edge: &[[f32; 2]]) -> Vec<Vec2> {
    let mut all: Vec<Vec2> = edge.iter().map(|&p| Vec2::from_array(p)).collect();
    for _ in 0..2 {
        all = (0..all.len())
            .flat_map(|i| {
                let (a, b) = (all[i], all[(i + 1) % all.len()]);
                [a.lerp(b, 0.2), a.lerp(b, 0.8)]
            })
            .collect();
    }
    all
}

impl Frame {
    /// Where a point of the drawing lies on this animal, and how many metres a
    /// point is there. Each place is moved, turned and stretched as the bony
    /// places round it were, the nearest ones counting most.
    fn lay(&self, p: Vec2) -> (Vec2, f32) {
        let pairs = || {
            DRAWN.iter().zip(&self.places).map(|(&from, &to)| {
                let from = Vec2::from_array(from);
                (
                    1.0 / (from.distance_squared(p) + 9.0),
                    from,
                    Vec2::from_array(to),
                )
            })
        };
        let all: f32 = pairs().map(|(w, ..)| w).sum();
        let from = pairs().map(|(w, a, _)| a * w).sum::<Vec2>() / all;
        let to = pairs().map(|(w, _, b)| b * w).sum::<Vec2>() / all;
        let outer = |a: Vec2, b: Vec2| Mat2::from_cols(a * b.x, a * b.y);
        let (mut spread, mut moved) = (Mat2::ZERO, Mat2::ZERO);
        for (w, a, b) in pairs() {
            spread += outer((a - from) * w, a - from);
            moved += outer((b - to) * w, a - from);
        }
        let turn = moved * spread.inverse();
        (to + turn * (p - from), turn.determinant().abs().sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muscles_lie_on_the_animal() {
        for (name, high, long) in [
            ("cow", 1.45, 2.4),
            ("bison", 1.85, 2.4),
            ("pig", 0.95, 1.5),
            ("boar", 0.95, 1.3),
        ] {
            let all = slabs(name);
            for s in &all {
                assert!(
                    s.high > 0.0 && (0.01..0.15).contains(&s.round),
                    "{name}: {}",
                    s.round
                );
                for p in &s.edge {
                    assert!(
                        (0.2..high).contains(&p.x) && p.y.abs() < 0.5 * long,
                        "{name}: {p}"
                    );
                }
                let middle = s.edge.iter().sum::<Vec2>() / s.edge.len() as f32;
                assert!(swell(&all, middle) >= 0.0 && swell(&all, Vec2::ZERO) == 0.0);
            }
        }
        // Bony places stay near where they were measured.
        for f in [COW, BUFFALO, BISON, PIG, BOAR] {
            for (a, b) in DRAWN.iter().zip(f.places) {
                let off = f.lay(Vec2::from_array(*a)).0.distance(Vec2::from_array(b));
                assert!(off < 0.06, "{off}");
            }
        }
    }
}
