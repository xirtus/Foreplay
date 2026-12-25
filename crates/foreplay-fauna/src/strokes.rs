//! Dark marks on a head, drawn as strokes that run out to a point.

use crate::cat_coat::along;
use bevy_math::Vec3;
use std::sync::OnceLock;

/// Half the width of a stroke in the middle, and its line, in millimetres.
pub(crate) type Stroke = (f32, &'static [[f32; 3]]);

/// Places are compared as seen from the middle of the head, so that a stroke
/// lies on the skin wherever that is.
pub(crate) struct Strokes {
    lines: &'static [Stroke],
    middle: Vec3,
    seen: OnceLock<Vec<(f32, Vec<Vec3>)>>,
}

impl Strokes {
    pub(crate) const fn new(lines: &'static [Stroke], middle: Vec3) -> Self {
        Self {
            lines,
            middle,
            seen: OnceLock::new(),
        }
    }

    fn see(&self, m: Vec3) -> (Vec3, f32) {
        let far = m.distance(self.middle).max(1.0) / 120.0;
        ((m - self.middle) / far, far)
    }

    /// How deep in the nearest one a place is, in millimetres: black above 0.
    pub(crate) fn inside(&self, m: Vec3, wobble: f32) -> f32 {
        let lines = self.seen.get_or_init(|| {
            let see = |l: &[[f32; 3]]| l.iter().map(|p| self.see(Vec3::from_array(*p)).0).collect();
            self.lines.iter().map(|(half, l)| (*half, see(l))).collect()
        });
        let (m, k) = self.see(m);
        let mut best = -99.0_f32;
        for (half, line) in lines {
            let n = (line.len() - 1) as f32;
            for (i, w) in line.windows(2).enumerate() {
                let (far, t) = along(m, w[0], w[1]);
                let t = (i as f32 + t) / n;
                let wide = 1.5 * half * (4.0 * t * (1.0 - t)).max(0.0).powf(0.45);
                best = best.max(wide - far * k + wobble * (0.4 + 0.1 * half));
            }
        }
        best
    }
}

/// Half the width of a soft stroke, how dark it is or, below 0, how pale, and
/// its line: creases, ridges and shades that no pattern makes.
pub(crate) type Tone = (f32, f32, &'static [[f32; 3]]);

/// How dark and how pale a place is by all of them.
pub(crate) fn tones(all: &[Tone], middle: Vec3, m: Vec3, wobble: f32) -> [f32; 2] {
    let see = |p: Vec3| (p - middle) * 120.0 / p.distance(middle).max(1.0);
    let k = m.distance(middle).max(1.0) / 120.0;
    let at = see(m);
    let mut out = [0.0_f32; 2];
    for (half, how, line) in all {
        let n = (line.len() - 1) as f32;
        let mut most = 0.0_f32;
        for (i, w) in line.windows(2).enumerate() {
            let (far, t) = along(at, see(Vec3::from_array(w[0])), see(Vec3::from_array(w[1])));
            let t = (i as f32 + t) / n;
            let wide = 1.5 * half * (4.0 * t * (1.0 - t)).max(0.0).powf(0.30);
            let far = far * k + wobble * (0.2 + 0.10 * half);
            most = most.max(1.0 - (far / wide.max(0.05)).clamp(0.0, 1.35) / 1.35);
        }
        let most = most * most * (3.0 - 2.0 * most);
        let k = usize::from(*how < 0.0);
        out[k] = out[k].max((1.7 * most).min(1.0) * how.abs());
    }
    out
}
