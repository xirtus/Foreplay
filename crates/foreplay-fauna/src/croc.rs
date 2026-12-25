//! The crocodile and the alligator: one body, two heads. Both heads are lofted
//! from outlines read off photographs laid on a grid (iNaturalist, only looked
//! at): seen from the side, the back of the head and the line of the mouth;
//! seen from above, how wide it is. The crocodile's snout is narrow, with a
//! notch behind the nostrils that holds the fourth tooth of the lower jaw; the
//! alligator's is broad and round and closes over all of its lower teeth.
//!
//! In the space of the head the tip of the snout is the origin, ahead is +z,
//! up +y and left +x, and the head is one long.

use crate::garibaldi::along;
use crate::shape::{cut, egg, flow, hash, join, noise};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Croc {
    /// Of the Nile.
    Crocodile,
    /// Of the Mississippi.
    Alligator,
}

type Line = [[f32; 2]];

/// The outlines of a head, over the way back from the tip of its snout.
pub(crate) struct Form {
    /// Half its width.
    wide: &'static Line,
    /// Its top along the middle, without brows and the flat roof behind them.
    top: &'static Line,
    /// Where the lips meet.
    lips: &'static Line,
    /// Under the lower jaw.
    chin: &'static Line,
    /// The flat roof of the skull: half its width, and how high.
    roof: &'static Line,
    /// The knob the nostrils sit on: how far back, how high, how wide.
    knob: [f32; 3],
    /// Between and before the brows.
    brow: f32,
    eye: Vec3,
    /// Teeth that show: how far back, how long, 1 from above or -1 from below.
    teeth: &'static [[f32; 3]],
}

const NILE: Form = Form {
    wide: &[
        [0.00, 0.060],
        [0.04, 0.064],
        [0.09, 0.077],
        [0.14, 0.075],
        [0.195, 0.057],
        [0.25, 0.066],
        [0.33, 0.082],
        [0.41, 0.092],
        [0.50, 0.106],
        [0.60, 0.130],
        [0.70, 0.160],
        [0.80, 0.192],
        [0.90, 0.210],
        [1.00, 0.205],
        [1.15, 0.190],
    ],
    top: &[
        [0.00, 0.020],
        [0.05, 0.034],
        [0.10, 0.044],
        [0.16, 0.044],
        [0.20, 0.046],
        [0.25, 0.049],
        [0.30, 0.058],
        [0.35, 0.070],
        [0.40, 0.086],
        [0.45, 0.101],
        [0.50, 0.116],
        [0.60, 0.120],
        [0.70, 0.106],
        [0.80, 0.092],
        [0.90, 0.080],
        [1.00, 0.070],
        [1.15, 0.070],
    ],
    lips: &[
        [0.00, -0.030],
        [0.05, -0.036],
        [0.10, -0.052],
        [0.14, -0.056],
        [0.17, -0.046],
        [0.205, -0.022],
        [0.24, -0.040],
        [0.30, -0.055],
        [0.36, -0.059],
        [0.405, -0.052],
        [0.455, -0.022],
        [0.50, -0.040],
        [0.55, -0.053],
        [0.60, -0.055],
        [0.65, -0.052],
        [0.70, -0.036],
        [0.73, -0.016],
        [0.76, 0.008],
        [0.80, 0.023],
        [0.85, 0.027],
        [0.90, 0.019],
        [0.97, 0.004],
    ],
    chin: &[
        [0.00, -0.055],
        [0.05, -0.080],
        [0.10, -0.099],
        [0.15, -0.106],
        [0.20, -0.114],
        [0.25, -0.127],
        [0.30, -0.139],
        [0.40, -0.151],
        [0.50, -0.160],
        [0.60, -0.172],
        [0.70, -0.188],
        [0.80, -0.196],
        [0.90, -0.190],
        [1.00, -0.180],
        [1.15, -0.180],
    ],
    roof: &[
        [0.56, 0.030],
        [0.62, 0.062],
        [0.68, 0.078],
        [0.76, 0.112],
        [0.84, 0.122],
        [0.91, 0.126],
        [0.94, 0.120],
    ],
    knob: [0.105, 0.080, 0.036],
    brow: 0.176,
    eye: vec3(0.092, 0.121, -0.675),
    teeth: &[
        [0.045, 0.020, 1.0],
        [0.075, 0.030, 1.0],
        [0.118, 0.026, 1.0],
        [0.150, 0.044, 1.0],
        [0.212, 0.044, -1.0],
        [0.258, 0.024, 1.0],
        [0.288, 0.030, 1.0],
        [0.325, 0.036, 1.0],
        [0.375, 0.048, 1.0],
        [0.418, 0.026, 1.0],
        [0.448, 0.026, -1.0],
        [0.478, 0.040, -1.0],
        [0.512, 0.024, -1.0],
        [0.545, 0.018, 1.0],
        [0.580, 0.017, 1.0],
        [0.612, 0.016, 1.0],
        [0.645, 0.013, 1.0],
    ],
};

const MISSISSIPPI: Form = Form {
    wide: &[
        [0.00, 0.086],
        [0.04, 0.106],
        [0.08, 0.128],
        [0.13, 0.148],
        [0.20, 0.163],
        [0.30, 0.175],
        [0.40, 0.180],
        [0.50, 0.187],
        [0.60, 0.198],
        [0.70, 0.213],
        [0.80, 0.232],
        [0.90, 0.238],
        [1.00, 0.222],
        [1.15, 0.205],
    ],
    top: &[
        [0.00, 0.020],
        [0.05, 0.034],
        [0.10, 0.038],
        [0.15, 0.032],
        [0.20, 0.032],
        [0.30, 0.037],
        [0.40, 0.050],
        [0.45, 0.064],
        [0.50, 0.082],
        [0.55, 0.098],
        [0.60, 0.106],
        [0.70, 0.098],
        [0.80, 0.086],
        [0.90, 0.076],
        [1.00, 0.066],
        [1.15, 0.060],
    ],
    lips: &[
        [0.00, -0.058],
        [0.03, -0.071],
        [0.08, -0.084],
        [0.13, -0.080],
        [0.18, -0.071],
        [0.23, -0.082],
        [0.28, -0.094],
        [0.32, -0.090],
        [0.36, -0.075],
        [0.41, -0.064],
        [0.45, -0.066],
        [0.50, -0.080],
        [0.55, -0.085],
        [0.60, -0.079],
        [0.65, -0.066],
        [0.70, -0.045],
        [0.75, -0.016],
        [0.80, 0.005],
        [0.85, 0.013],
        [0.90, 0.006],
        [0.97, -0.010],
    ],
    chin: &[
        [0.00, -0.084],
        [0.05, -0.108],
        [0.10, -0.130],
        [0.15, -0.147],
        [0.20, -0.158],
        [0.30, -0.172],
        [0.40, -0.186],
        [0.50, -0.197],
        [0.60, -0.209],
        [0.70, -0.220],
        [0.80, -0.219],
        [0.90, -0.205],
        [1.00, -0.195],
        [1.15, -0.195],
    ],
    roof: &[
        [0.54, 0.030],
        [0.60, 0.062],
        [0.68, 0.078],
        [0.76, 0.120],
        [0.84, 0.132],
        [0.91, 0.134],
        [0.94, 0.126],
    ],
    knob: [0.105, 0.061, 0.052],
    brow: 0.160,
    eye: vec3(0.098, 0.110, -0.680),
    teeth: &[
        [0.040, 0.013, 1.0],
        [0.072, 0.016, 1.0],
        [0.108, 0.030, 1.0],
        [0.145, 0.014, 1.0],
        [0.185, 0.013, 1.0],
        [0.222, 0.018, 1.0],
        [0.262, 0.022, 1.0],
        [0.310, 0.044, 1.0],
        [0.348, 0.018, 1.0],
        [0.382, 0.014, 1.0],
        [0.440, 0.011, 1.0],
        [0.474, 0.012, 1.0],
        [0.505, 0.013, 1.0],
        [0.535, 0.017, 1.0],
        [0.565, 0.011, 1.0],
        [0.595, 0.009, 1.0],
        [0.622, 0.008, 1.0],
    ],
};

/// The ball of the eye, for a head that is one long, and the share that is
/// clear.
pub const BALL: f32 = 0.0300;
pub const CLEAR: f32 = 0.82 * BALL;

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The same on both sides.
#[must_use]
pub fn both(q: Vec3) -> Vec3 {
    vec3(q.x.abs(), q.y, q.z)
}

/// Distance to a full half round, `w` to the side and `h` up from its foot,
/// closed ahead over the last `nose`.
fn dome(x: f32, y: f32, ahead: f32, r: Vec3, n: f32) -> f32 {
    let v = vec3(x.abs(), y.max(0.0), ahead.max(0.0)) / r;
    let sum = v.x.powf(n) + v.y.powf(n) + v.z.powf(n);
    if sum < 1e-6 {
        return -r.min_element();
    }
    let f = sum.powf(1.0 / n);
    // How fast it grows there.
    let k = f.powf(1.0 - n);
    let g = vec3(v.x.powf(n - 1.0), v.y.powf(n - 1.0), v.z.powf(n - 1.0)) * k / r;
    (f - 1.0) / g.length().max(1.0 / r.max_element())
}

impl Croc {
    pub(crate) fn form(self) -> &'static Form {
        match self {
            Self::Crocodile => &NILE,
            Self::Alligator => &MISSISSIPPI,
        }
    }

    #[must_use]
    pub fn sight(self) -> AnimalEye {
        match self {
            Self::Crocodile => AnimalEye::Crocodile,
            Self::Alligator => AnimalEye::Alligator,
        }
    }

    /// How long a head is, in metres: of a beast of 3.7 and of 3.2 m.
    #[must_use]
    pub fn long(self) -> f32 {
        match self {
            Self::Crocodile => 0.52,
            Self::Alligator => 0.43,
        }
    }

    /// The middle of the ball of its left eye.
    #[must_use]
    pub fn eye_at(self) -> Vec3 {
        self.form().eye
    }

    /// Where its left eye looks: out, a little ahead and up.
    #[must_use]
    pub fn gaze(self) -> Vec3 {
        vec3(0.88, 0.20, 0.36).normalize()
    }

    /// A place from the middle of the ball: towards the nose, up, and out.
    #[must_use]
    pub fn from_eye(self, m: Vec3) -> Vec3 {
        let g = vec3(0.90, 0.26, 0.22).normalize();
        let up = (Vec3::Y - g * g.y).normalize();
        let fore = g.cross(up);
        let fore = fore * fore.z.signum();
        let e = m - self.eye_at();
        vec3(e.dot(fore), e.dot(up), e.dot(g))
    }

    /// The line of the mouth at a place: how far above it.
    #[must_use]
    pub fn mouth(self, q: Vec3) -> f32 {
        let line = self.form().lips;
        let s = -q.z;
        let rise = (along(line, s + 0.008) - along(line, s - 0.008)) / 0.016;
        (q.y - along(line, s)) / (1.0 + rise * rise).sqrt()
    }

    /// Distance to its head.
    #[must_use]
    pub fn head(self, q: Vec3) -> f32 {
        let f = self.form();
        let m = both(q);
        let s = (-q.z).clamp(0.0, 1.15);
        // The front closes round.
        let nose = match self {
            Self::Crocodile => 0.050,
            Self::Alligator => 0.080,
        };
        let ahead = q.z + nose;
        let back = -join(-s, -nose, 0.050);
        let (w, t, l, b) = (
            along(f.wide, back),
            along(f.top, back),
            along(f.lips, s.max(0.02)),
            along(f.chin, back),
        );
        let upper = dome(m.x, q.y - l, ahead, vec3(w, t - l, nose), 2.7).max(l - q.y - 0.004);
        let under = 0.94 - 0.03 * smooth(0.25, 0.10, s);
        let lower = dome(m.x, l - q.y, ahead + 0.008, vec3(w * under, l - b, nose), 2.3)
            .max(q.y - l - 0.004);
        let mut d = join(upper, lower, 0.006);
        // The flat roof behind the eyes, with a sharp edge over the ear.
        let r = along(f.roof, s);
        let high = f.brow - 0.018 - 0.020 * smooth(0.72, 0.93, s);
        let side = m.x - r;
        let over = q.y - high + 0.10 * (m.x / 0.12).powi(2) * 0.02;
        let ends = (s - 0.925 - 0.02 * (m.x / 0.12)).max(0.60 - s);
        let roof = -join(-join_in(side, over, 0.014), -ends, 0.030);
        d = join(d, roof.max(high - 0.060 - q.y), 0.030);
        // The brows stand up over the eyes, a dip lies between them.
        let e = m - f.eye;
        let brow = egg(e - vec3(-0.020, 0.013, 0.022), vec3(0.046, 0.043, 0.105));
        d = join(d, brow, 0.030);
        d = cut(d, egg(q - vec3(0.0, f.brow + 0.022, -0.665), vec3(0.030, 0.050, 0.10)), 0.030);
        // The knob of the nostrils, and the nostrils: two half moons.
        let [kz, ky, kw] = f.knob;
        let n = q - vec3(0.0, ky - 0.026, -kz);
        d = join(d, egg(n, vec3(kw * 1.25, 0.026, 0.056)), 0.034);
        let h = vec2(m.x - 0.011, q.z + kz + 0.002);
        let h = vec2(h.x * 0.90 + h.y * 0.43, h.y * 0.90 - h.x * 0.43);
        let bow = (h.y - 60.0 * 0.12 * h.x * h.x).abs() - 0.0022;
        let hole = bow.max(h.x.abs() - 0.0085).max((q.y - ky).abs() - 0.012);
        d = cut(d, hole, 0.0050);
        // The ear: a slit under the edge of the roof, closed by a long flap.
        let at = vec3(along(f.roof, s) + 0.004, high - 0.026, 0.0);
        let ear = (vec2(m.x - at.x, (q.y - at.y) * 1.0).length() - 0.0055)
            .max((s - 0.835).abs() - 0.065);
        d = cut(d, ear, 0.010);
        // The lips do not quite meet.
        let gap = self.mouth(q).abs() - 0.0016;
        let deep = 0.020 * smooth(0.98, 0.90, s);
        let sides = (d + deep) * -1.0;
        d = cut(d, gap.max(-d - deep).max(-sides - 1.0), 0.0045);
        // Bulges over the roots of the great teeth.
        if d.abs() < 0.04 {
            for t in f.teeth {
                let near = (s - t[0]) / (0.012 + 0.25 * t[1]);
                let y = (self.mouth(q) * t[2] - 0.022) / 0.024;
                let on = (-(near * near) - y * y).exp() * smooth(0.02, 0.05, m.x);
                d -= 0.16 * t[1] * on;
            }
            // Low ridges and hollows of the bone under a thin skin.
            let v = q * vec3(1.0, 1.0, 0.62);
            let bone = 0.35 + 0.65 * smooth(0.85, 0.60, s) * smooth(-0.02, 0.02, self.mouth(q));
            d += bone * (0.0030 * noise(v * 34.0) + 0.0016 * noise(v * 71.0));
        }
        self.socket(d, m)
    }

    /// How far outside the opening between the lids a place is.
    #[must_use]
    pub fn slit(self, e: Vec3) -> f32 {
        // Long, drawn out to a corner ahead that dips and to one behind.
        let p = vec2(e.x, e.y - 0.05 * e.x);
        let tall = if p.y > 0.0 { 0.0150 } else { 0.0170 };
        let r = vec2(0.0360, tall);
        let (a, b) = ((p / r).length(), (p / (r * r)).length());
        if b < 1e-4 {
            return -tall;
        }
        a * (a - 1.0) / b
    }

    fn socket(self, d: f32, m: Vec3) -> f32 {
        let e = self.from_eye(m);
        let out = e.length();
        if out > 0.11 {
            return d;
        }
        // The lids lie over the ball as two hoods, the upper one thick and
        // stiff with a ledge along its edge.
        let hood = out - BALL - 0.0062;
        let mut d = d + (join(d, hood, 0.016) - d) * smooth(0.085, 0.050, out);
        d += (hood - d) * smooth(0.052, 0.030, out);
        let s = self.slit(e);
        let top = smooth(-0.003, 0.004, e.y - 0.05 * e.x);
        let ledge = (s - 0.0062).hypot(out - BALL - 0.0040) - 0.0052;
        d = join(d, ledge.max(-e.z) + 0.0030 * (1.0 - top), 0.0035);
        // Folds that run along with the lids.
        let own = noise(e * 90.0);
        for (at, deep, wide) in [(0.0135, 0.0026, 0.0018), (0.0215, 0.0022, 0.0022), (0.0310, 0.0018, 0.0026)] {
            let x = (s - at - 0.0014 * own) / wide;
            d += deep * (-x * x).exp() * smooth(0.0, 0.010, e.z) * smooth(0.006, 0.0, d.abs());
        }
        let hole = s - 0.0004 - 0.35 * (out - BALL).clamp(0.0, 0.005);
        d = cut(d, hole.max(-e.z), 0.0014);
        // The edge runs on into the ball.
        let lap = (out - BALL - 0.0005 - 0.0022 * smooth(0.0, 0.0030, s))
            .max(-0.0010 - s)
            .max(-e.z);
        d = join(d, lap, 0.0010);
        // What lies behind the ball is filled.
        join(d, out - BALL * 0.90, 0.001)
    }

    /// Its teeth that show: the root on the line of the lips, the tip, and how
    /// thick the root is, on the left side.
    #[must_use]
    pub fn teeth(self) -> Vec<(Vec3, Vec3, f32)> {
        let f = self.form();
        let mut all = Vec::new();
        for (k, &[s, long, from]) in f.teeth.iter().enumerate() {
            let own = |o: f32| hash(vec3(k as f32, o, 3.0)) - 0.5;
            let y = along(f.lips, s);
            // Out to where the skin is.
            let mut x = along(f.wide, s) * 1.15;
            for _ in 0..60 {
                let d = self.head(vec3(x, y + from * 0.010, -s));
                if d < 0.0005 {
                    break;
                }
                x -= d.max(0.0004) * 0.7;
            }
            let thick = 0.15 * long + 0.0020;
            let root = vec3(x - 0.30 * thick, y + from * 0.006, -s);
            let tip = root
                + vec3(0.05 + 0.10 * own(1.0), -from, 0.10 + 0.25 * own(2.0)) * (long + 0.006);
            all.push((root, tip, thick));
        }
        all
    }
}

/// Where both are, with a round edge.
fn join_in(a: f32, b: f32, k: f32) -> f32 {
    -join(-a, -b, k)
}

/// Cells of skin: how near a place is to the seam between two, 0 at the seam,
/// and which cell it is in.
#[must_use]
pub fn cells(p: Vec3) -> (f32, f32) {
    let i = (p - 0.5).floor();
    let f = p - i;
    let (mut one, mut two, mut own) = (9.0f32, 9.0f32, 0.0);
    for k in 0..8 {
        let o = vec3((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32);
        let c = i + o;
        let at = vec3(hash(c), hash(c + 17.3), hash(c - 41.9));
        let d = (o + 0.18 + 0.64 * at - f).length_squared();
        if d < one {
            (two, one) = (one, d);
            own = hash(c + 5.5);
        } else {
            two = two.min(d);
        }
    }
    (two.sqrt() - one.sqrt(), own)
}

/// Swirls it for the patterns on its hide.
pub(crate) fn bent(p: Vec3, by: f32, size: f32) -> Vec3 {
    p + by * flow(p * size)
}

/// Whether a place across and along lies in a row of `n`.
#[must_use]
pub fn row(x: f32, n: f32) -> Vec2 {
    let k = (x * n).floor();
    vec2(k, x * n - k)
}
