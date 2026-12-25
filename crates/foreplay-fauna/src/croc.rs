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
use crate::mould::Mould;
use crate::plan::Flesh;
use crate::shape::{cut, egg, flow, hash, join, limb, noise};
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
        [0.00, 0.066],
        [0.04, 0.074],
        [0.09, 0.087],
        [0.14, 0.086],
        [0.195, 0.071],
        [0.25, 0.078],
        [0.33, 0.093],
        [0.41, 0.103],
        [0.50, 0.117],
        [0.60, 0.138],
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
        [0.60, 0.128],
        [0.70, 0.126],
        [0.80, 0.120],
        [0.90, 0.112],
        [1.00, 0.104],
        [1.15, 0.104],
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
        [0.50, -0.168],
        [0.60, -0.188],
        [0.70, -0.206],
        [0.80, -0.212],
        [0.90, -0.210],
        [1.00, -0.206],
        [1.15, -0.206],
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
    knob: [0.105, 0.083, 0.046],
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
        [0.05, 0.046],
        [0.10, 0.052],
        [0.15, 0.042],
        [0.20, 0.032],
        [0.30, 0.037],
        [0.40, 0.050],
        [0.45, 0.064],
        [0.50, 0.082],
        [0.55, 0.098],
        [0.60, 0.112],
        [0.70, 0.112],
        [0.80, 0.113],
        [0.90, 0.112],
        [1.00, 0.106],
        [1.15, 0.102],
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
        [0.50, -0.204],
        [0.60, -0.224],
        [0.70, -0.240],
        [0.80, -0.240],
        [0.90, -0.234],
        [1.00, -0.230],
        [1.15, -0.230],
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
    knob: [0.105, 0.080, 0.056],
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
        let lower = dome(
            m.x,
            l - q.y,
            ahead + 0.008,
            vec3(w * under, l - b, nose),
            2.3,
        )
        .max(q.y - l - 0.004);
        let mut d = join(upper, lower, 0.006);
        // The flat roof behind the eyes, with a sharp edge over the ear.
        let r = along(f.roof, s);
        let high = f.brow - 0.018 - 0.020 * smooth(0.72, 0.93, s);
        let side = m.x - r;
        let over = q.y - high + 0.10 * (m.x / 0.12).powi(2) * 0.02;
        let ends = (s - 0.925 - 0.02 * (m.x / 0.12)).max(0.60 - s);
        let roof = -join(-join_in(side, over, 0.014), -ends, 0.030);
        d = join(d, roof.max(high - 0.060 - q.y), 0.040);
        // The great muscle that shuts the jaws swells behind their corner.
        let bite = egg(
            m - vec3(along(f.wide, 0.84) - 0.052, -0.088, -0.845),
            vec3(0.074, 0.098, 0.150),
        );
        d = join(d, bite, 0.030);
        // The brows stand up over the eyes, a dip lies between them.
        let e = m - f.eye;
        let brow = egg(e - vec3(-0.020, 0.013, 0.022), vec3(0.046, 0.043, 0.105));
        d = join(d, brow, 0.030);
        d = cut(
            d,
            egg(
                q - vec3(0.0, f.brow + 0.022, -0.665),
                vec3(0.030, 0.050, 0.10),
            ),
            0.030,
        );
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
        let ear =
            (vec2(m.x - at.x, (q.y - at.y) * 1.0).length() - 0.0055).max((s - 0.835).abs() - 0.065);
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
        // An almond: long, with a corner ahead that dips and one behind.
        let long = if self == Self::Alligator {
            0.0405
        } else {
            0.0350
        };
        let p = vec2(e.x - 0.0010, e.y - 0.07 * e.x);
        // A crocodile looks out from under a lowered lid.
        let above = if self == Self::Crocodile {
            0.0128
        } else {
            0.0150
        };
        let tall = if p.y > 0.0 { above } else { 0.0166 };
        let t = p.x / long;
        let over = (p.x.abs() - long).max(0.0);
        let k = t.abs().min(1.0);
        let edge = tall * (1.0 - k * k);
        let lean = 2.0 * tall * k / long * (1.0 - k.powi(6));
        let up = (p.y.abs() - edge) / (1.0 + lean * lean).sqrt();
        up.max(0.0).hypot(over) + up.min(0.0)
    }

    fn socket(self, d: f32, m: Vec3) -> f32 {
        let e = self.from_eye(m);
        let out = e.length();
        if out > 0.11 {
            return d;
        }
        // The lids lie over the ball as two hoods in one long swelling, the
        // upper one thick and stiff with a ledge along its edge.
        let s = self.slit(e);
        let top = smooth(-0.003, 0.004, e.y - 0.07 * e.x);
        let swell = egg(
            e - vec3(0.0, 0.002, 0.0),
            vec3(0.066, 0.039 + 0.006 * top, BALL + 0.0062),
        );
        let mut d = join(d, swell, 0.026);
        let hood = out - BALL - 0.0048;
        let on = smooth(0.0110, 0.0030, s) * smooth(0.042, 0.034, out) * smooth(0.0, 0.010, e.z);
        d += (hood - d) * on;
        let ledge = (s - 0.0055).hypot(out - BALL - 0.0030) - 0.0050;
        d = join(d, ledge.max(-e.z) + 0.0016 * (1.0 - top), 0.0045);
        // Folds that run along with the lids.
        let own = noise(e * 70.0);
        for (at, deep, wide) in [(0.0135, 0.0022, 0.0016), (0.0225, 0.0016, 0.0020)] {
            let x = (s - at - 0.0022 * own) / wide;
            let part = smooth(-0.5, 0.4, noise(e * 45.0 + at * 900.0));
            d += deep
                * part
                * (-x * x).exp()
                * smooth(0.0, 0.010, e.z)
                * smooth(0.006, 0.0, d.abs());
        }
        let hole = s - 0.0004 - 0.35 * (out - BALL).clamp(0.0, 0.005);
        d = cut(d, hole.max(-e.z), 0.0014);
        // The edge runs on into the ball.
        let lap = (out - BALL - 0.0005 - 0.0022 * smooth(0.0, 0.0030, s))
            .max(-0.0010 - s)
            .max(-e.z);
        d = join(d, lap, 0.0010);
        // What lies behind the ball is filled, and so are the corners: dark skin
        // that meets the ball where its clear part ends.
        let corner = egg(e, vec3(0.047, 0.030, BALL * 0.70));
        join(d.min(corner), out - BALL * 0.90, 0.001)
    }

    /// Cracks between the large plates of its cheeks, and the small dark organs
    /// it feels the water with: how much of each there is.
    fn marks(self, q: Vec3) -> (f32, f32) {
        let gator = self == Self::Alligator;
        let s = -q.z;
        let low = smooth(0.02, -0.01, self.mouth(q));
        let jaw = low.max(smooth(0.055, 0.030, self.mouth(q).abs())) * smooth(1.02, 0.94, s);
        let many = if gator { 21.0 } else { 23.0 };
        let (gap, _) = cells(bent(q, 0.010, 14.0) * vec3(1.0, 1.0, 0.85) * many);
        let on = if gator {
            0.16
        } else {
            // Fainter over the round muscle of the jaw.
            0.80 - 0.52 * smooth(0.70, 0.80, s)
        };
        let crack = smooth(0.085, 0.0, gap) * on * (0.35 + 0.65 * jaw);
        let i = q * 62.0;
        let c = (i - 0.5).floor();
        let mut near = 9.0f32;
        for k in 0..8 {
            let at = c + vec3((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32);
            let own = vec3(hash(at), hash(at + 9.1), hash(at - 23.7));
            near = near.min((at + 0.5 + 0.55 * (own - 0.5) - i).length());
        }
        let dot = smooth(0.26, 0.15, near) * jaw * smooth(0.92, 0.70, s);
        (crack, dot)
    }

    /// Fine relief of its head, one long.
    fn relief(self, q: Vec3) -> f32 {
        let (crack, dot) = self.marks(q);
        let e = self.from_eye(both(q));
        let near = smooth(0.030, 0.016, self.slit(e)) * smooth(-0.010, 0.006, e.z);
        let s = -q.z;
        // Bone under thin skin: pits and short ridges that run along.
        let v = q * vec3(1.0, 1.0, 0.5);
        let bone = smooth(0.0, 0.03, self.mouth(q)) * (1.0 - near);
        let mut up = -0.0024 * crack * (1.0 - near) + 0.0010 * dot * (1.0 - near);
        up += bone * (0.0016 * noise(v * 95.0) - 0.0010 * smooth(0.25, 0.55, noise(q * 110.0)));
        // The throat and the skin round the eyes lie in small beads.
        let throat = smooth(0.84, 0.97, s);
        if throat > 0.0 {
            up += 0.0016 * throat * (smooth(0.0, 0.40, cells(q * 58.0).0) - 0.5);
        }
        if near > 0.0 {
            // One row of beads edges the lids.
            let k = self.slit(e);
            let turn = (e.y / 0.0170).atan2(e.x / 0.0350);
            let row = (-((k - 0.0050) / 0.0024).powi(2)).exp();
            up += 0.0009 * row * (turn * 27.0 + 2.0 * noise(e * 60.0)).cos();
            // Small flat scales on the lids, drawn out along them.
            let flat = vec3(e.x * 0.62, k, e.z * 0.5) * 165.0;
            up += 0.0007
                * near
                * smooth(0.0065, 0.0095, k)
                * (smooth(0.0, 0.55, cells(bent(flat, 0.35, 0.6)).0) - 0.5);
            up += 0.0005 * near * noise(e * 330.0);
        }
        up
    }

    /// The colour of its head, and how wet it is.
    fn face_dye(self, q: Vec3) -> (Vec3, f32) {
        let gator = self == Self::Alligator;
        let m = both(q);
        let blot = noise(q * 14.0) + 0.6 * noise(q * 33.0) + 0.3 * noise(q * 80.0);
        let lip = self.mouth(q);
        let s = -q.z;
        let (top, side, pale, dark) = if gator {
            (
                vec3(0.052, 0.053, 0.050),
                vec3(0.075, 0.072, 0.062),
                vec3(0.46, 0.33, 0.15),
                vec3(0.016, 0.016, 0.016),
            )
        } else {
            (
                vec3(0.092, 0.075, 0.043),
                vec3(0.215, 0.176, 0.098),
                vec3(0.45, 0.38, 0.24),
                vec3(0.024, 0.019, 0.013),
            )
        };
        let b = along(self.form().chin, s.max(0.0));
        let y = q.y + 0.010 * blot;
        let mut c = side.lerp(top, smooth(0.015, 0.075, y + 0.03 * blot));
        // Pale along the lips and under the jaw.
        let rim = smooth(0.040, 0.012, lip.abs() + 0.012 * blot) * smooth(0.86, 0.62, s);
        let low = smooth(b + 0.125, b + 0.045, q.y + 0.010 * blot);
        c = c.lerp(pale, rim.max(low) * if gator { 0.88 } else { 0.70 });
        // Dark blotches.
        let spot = smooth(0.12, 0.42, noise(q * 17.0 + 3.0) + 0.5 * noise(q * 41.0));
        c = c.lerp(dark, spot * if gator { 0.62 } else { 0.50 });
        let (crack, dot) = self.marks(q);
        c *= 1.0 - 0.50 * crack;
        c = c.lerp(dark, 0.80 * dot);
        let mut wet = 0.40;
        // Inside the lips.
        c = c.lerp(
            vec3(0.30, 0.13, 0.095),
            smooth(0.0045, 0.0015, lip.abs()) * 0.32 * smooth(0.86, 0.70, s),
        );
        let e = self.from_eye(m);
        if e.length() < 0.09 {
            let k = self.slit(e) + 0.0009 * noise(e * 260.0);
            let low = smooth(0.002, -0.004, e.y);
            let skin = if gator {
                vec3(0.050, 0.047, 0.042)
            } else {
                vec3(0.125, 0.099, 0.052)
            };
            let fleck = smooth(
                -0.02,
                0.18,
                noise(vec3(e.x * 0.6, k, e.z) * 150.0) + 0.3 * noise(e * 60.0),
            );
            let lid = skin.lerp(dark, if gator { 0.3 } else { 0.75 } * fleck);
            c = c.lerp(lid, smooth(0.034, 0.018, k));
            // The beaded edge is pale, the lower more than the upper.
            let edge = smooth(
                0.0075 + 0.0075 * low,
                0.0050 + 0.0020 * low,
                k + 0.0022 * noise(e * 120.0),
            );
            c = c.lerp(
                pale * vec3(1.05, 1.0, 0.95),
                edge * if gator {
                    0.72 + 0.12 * low
                } else {
                    0.21 + 0.23 * low
                },
            );
            c *= 1.0 - 0.75 * smooth(0.0026, 0.0010, k) * smooth(-0.0060, -0.0010, k).max(0.6);
            wet += 0.6 * smooth(0.0050, 0.0015, k);
        }
        (c, wet)
    }

    /// The line of the lips and the edge of the lower jaw, this far back.
    pub(crate) fn jaw(self, s: f32) -> (f32, f32) {
        let f = self.form();
        (along(f.lips, s), along(f.chin, s))
    }

    /// The middle of the knob its nostrils are in.
    pub(crate) fn nose(self) -> Vec3 {
        let f = self.form();
        vec3(0.0, along(f.top, f.knob[0]), -f.knob[0])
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
            let thick = 0.15 * long + 0.0036;
            let root = vec3(x - 0.30 * thick, y + from * 0.006, -s);
            let tip =
                root + vec3(0.05 + 0.10 * own(1.0), -from, 0.10 + 0.25 * own(2.0)) * (long + 0.006);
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

/// The same for pads laid in staggered rows, no two quite alike.
fn tiles(p: Vec2, other: bool) -> (f32, f32) {
    let row = p.x.floor();
    let (mut one, mut two, mut own) = (9.0f32, 9.0f32, 0.0);
    for i in -1..=1 {
        let a = row + i as f32;
        let shift = 0.5 * (a * 0.5).fract().abs() * 2.0;
        let col = (p.y - shift).floor();
        for j in -1..=1 {
            let c = col + j as f32;
            let id = vec3(a, c, if other { 31.0 } else { 7.0 });
            let at =
                vec2(a + 0.5, c + shift + 0.5) + 0.34 * vec2(hash(id) - 0.5, hash(id + 11.7) - 0.5);
            let d = (at - p).length_squared();
            if d < one {
                (two, one, own) = (one, d, hash(id - 5.3));
            } else if d < two {
                two = d;
            }
        }
    }
    (two.sqrt() - one.sqrt(), own)
}

/// Swirls it for the patterns on its hide.
pub(crate) fn bent(p: Vec3, by: f32, size: f32) -> Vec3 {
    p + by * flow(p * size)
}

/// How it holds itself: flat on its belly, or up on its legs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stance {
    Lying,
    High,
}

/// Where the middle between its shoulders and hips is, back from the snout.
const MIDDLE: f32 = 2.46;
const SHOULDER: f32 = 1.66;
const HIP: f32 = 3.32;
/// The end of its tail.
pub const TAIL: f32 = 7.15;

const GIRTH: [[f32; 2]; 16] = [
    [0.90, 0.200],
    [1.05, 0.212],
    [1.20, 0.226],
    [1.40, 0.260],
    [1.65, 0.300],
    [2.00, 0.365],
    [2.40, 0.400],
    [2.80, 0.375],
    [3.20, 0.290],
    [3.55, 0.245],
    [4.00, 0.205],
    [4.60, 0.155],
    [5.30, 0.100],
    [6.00, 0.056],
    [6.70, 0.026],
    [7.15, 0.012],
];
const BACK_LOW: [[f32; 2]; 13] = [
    [0.90, 0.312],
    [1.05, 0.312],
    [1.20, 0.328],
    [1.50, 0.385],
    [2.00, 0.440],
    [2.50, 0.452],
    [3.00, 0.415],
    [3.40, 0.375],
    [4.00, 0.310],
    [5.00, 0.215],
    [6.00, 0.130],
    [6.70, 0.070],
    [7.15, 0.026],
];
const BELLY_LOW: [[f32; 2]; 6] = [
    [0.90, 0.000],
    [1.10, 0.000],
    [1.40, -0.008],
    [2.00, -0.012],
    [3.40, -0.012],
    [7.15, -0.004],
];
const BACK_HIGH: [[f32; 2]; 14] = [
    [0.90, 0.730],
    [1.05, 0.726],
    [1.20, 0.734],
    [1.50, 0.768],
    [2.00, 0.802],
    [2.50, 0.820],
    [3.00, 0.805],
    [3.40, 0.745],
    [3.80, 0.640],
    [4.30, 0.495],
    [5.00, 0.330],
    [6.00, 0.175],
    [6.70, 0.085],
    [7.15, 0.026],
];
const BELLY_HIGH: [[f32; 2]; 13] = [
    [0.90, 0.412],
    [1.05, 0.398],
    [1.20, 0.374],
    [1.50, 0.322],
    [2.00, 0.275],
    [2.50, 0.255],
    [3.00, 0.285],
    [3.40, 0.315],
    [3.80, 0.250],
    [4.30, 0.120],
    [5.00, 0.020],
    [6.00, 0.000],
    [7.15, 0.000],
];

/// The skin of a whole one, to ask how far a place is from it. In metres,
/// standing on y = 0 with its middle at the origin, ahead is +z.
#[derive(Debug)]
pub struct Hide {
    pub who: Croc,
    pub stance: Stance,
    legs: Mould,
    /// Points along its middle seen from above, one each [`STEP`].
    way: Vec<Vec2>,
    claws: Vec<(Vec3, Vec3, f32)>,
    /// The flesh of each leg, and which of its four bones it is on.
    limbs: [Vec<(usize, Flesh)>; 4],
    toes: Vec<(usize, [Vec3; 3], f32)>,
}

const STEP: f32 = 0.05;

/// A place on its body: how far back, how far to its left, and how high, in
/// lengths of its head.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub s: f32,
    pub x: f32,
    pub y: f32,
}

/// The armour at a place: how high it stands there, and how near the seams.
#[derive(Clone, Copy, Debug, Default)]
pub struct Plate {
    pub up: f32,
    pub seam: f32,
    /// Chance of that one plate, 0..1.
    pub own: f32,
}

impl Hide {
    #[must_use]
    pub fn new(who: Croc, stance: Stance) -> Self {
        // Lying, the tail is laid in a lazy bend.
        let bend = |s: f32| match stance {
            Stance::Lying => {
                0.10 * smooth(1.6, 3.2, s) * (s * 1.3).sin() + 0.62 * smooth(3.6, 5.6, s)
                    - 0.95 * smooth(5.4, 7.2, s)
            }
            Stance::High => 0.0,
        };
        let mut at = Vec2::ZERO;
        let mut way = Vec::new();
        for k in 0..=(9.0 / STEP) as usize {
            way.push(at);
            let turn = bend(k as f32 * STEP);
            at += vec2(turn.sin(), -turn.cos()) * STEP;
        }
        let mid = way[(MIDDLE / STEP) as usize];
        for p in &mut way {
            *p -= mid;
        }
        let mut one = Self {
            who,
            stance,
            legs: Mould::new(&[], 1.0),
            way,
            claws: Vec::new(),
            limbs: Default::default(),
            toes: Vec::new(),
        };
        for k in 0..4 {
            one.leg(k);
        }
        let flesh: Vec<Flesh> = one.limbs.iter().flatten().map(|f| f.1).collect();
        one.legs = Mould::new(&flesh, 0.06);
        one
    }

    fn long(&self) -> f32 {
        self.who.long()
    }

    /// How high the tip of the snout is held.
    fn held(&self) -> f32 {
        match (self.stance, self.who) {
            (Stance::Lying, Croc::Crocodile) => 0.206,
            (Stance::Lying, Croc::Alligator) => 0.234,
            (Stance::High, _) => 0.625,
        }
    }

    /// From the world to the space of the head, one long.
    #[must_use]
    pub fn to_head(&self, p: Vec3) -> Vec3 {
        let p = p / self.long();
        let tip = self.way[0];
        // The head goes on the way the neck goes.
        let ahead = (self.way[0] - self.way[16]).normalize();
        let q = vec2(p.x, p.z) - tip;
        vec3(
            q.dot(vec2(ahead.y, -ahead.x)),
            p.y - self.held(),
            q.dot(ahead),
        )
    }

    #[must_use]
    pub fn from_head(&self, q: Vec3) -> Vec3 {
        let ahead = (self.way[0] - self.way[16]).normalize();
        let flat = self.way[0] + vec2(ahead.y, -ahead.x) * q.x + ahead * q.z;
        vec3(flat.x, q.y + self.held(), flat.y) * self.long()
    }

    #[must_use]
    pub fn spot(&self, p: Vec3) -> Spot {
        let p = p / self.long();
        let q = vec2(p.x, p.z);
        // The way hardly bends: walk to the nearest piece of it.
        let mut k = ((MIDDLE - p.z) / STEP).clamp(0.0, self.way.len() as f32 - 2.0) as usize;
        let near = |k: usize| self.way[k].distance_squared(q);
        for jump in [16usize, 4, 1] {
            loop {
                let here = near(k);
                if k + jump < self.way.len() - 1 && near(k + jump) < here {
                    k += jump;
                } else if k >= jump && near(k - jump) < here {
                    k -= jump;
                } else {
                    break;
                }
            }
        }
        let (a, b) = (self.way[k.max(1) - 1], self.way[k + 1]);
        let t = (b - a).normalize();
        let v = q - self.way[k];
        Spot {
            s: k as f32 * STEP + v.dot(t),
            x: -t.perp_dot(v),
            y: p.y,
        }
    }

    /// The world place of a spot.
    #[must_use]
    pub fn place(&self, at: Spot) -> Vec3 {
        let f = (at.s / STEP).clamp(1.0, self.way.len() as f32 - 2.0);
        let k = f as usize;
        let t = (self.way[k + 1] - self.way[k - 1]).normalize();
        let on = self.way[k] + t * (f - k as f32) * STEP;
        // Left of the way back is to the right of it seen from the tail.
        let flat = on + vec2(t.y, -t.x) * -at.x;
        vec3(flat.x, at.y, flat.y) * self.long()
    }

    /// Half its width, its back and its belly there.
    #[must_use]
    pub fn girth(&self, s: f32) -> (f32, f32, f32) {
        let broad = match self.who {
            Croc::Crocodile => 1.0,
            Croc::Alligator => 1.0 + 0.09 * smooth(0.95, 1.5, s),
        };
        let w = along(&GIRTH, s) * broad;
        // Its flat head is held higher, and the nape goes up to it.
        let nape = match self.who {
            Croc::Crocodile => 0.0,
            Croc::Alligator => 0.022 * smooth(1.55, 1.10, s),
        };
        match self.stance {
            // It spreads where it lies.
            Stance::Lying => (
                w * (1.0 + 0.10 * smooth(1.5, 2.1, s) * smooth(3.4, 2.9, s)),
                along(&BACK_LOW, s) + nape,
                along(&BELLY_LOW, s),
            ),
            Stance::High => (
                w * 0.94,
                along(&BACK_HIGH, s) + nape * 0.4,
                along(&BELLY_HIGH, s),
            ),
        }
    }

    /// The joints of a leg, in lengths of its head: 0 and 1 in front, 2 and 3
    /// behind, left first.
    #[must_use]
    pub fn joints(&self, leg: usize) -> [Vec3; 5] {
        let front = leg < 2;
        let side = if leg % 2 == 0 { 1.0 } else { -1.0 };
        // Lying, no leg lies like the other.
        let own = [0.0, 0.10, 0.0, -0.12][leg];
        let at = match (self.stance, front) {
            (Stance::Lying, true) => [
                [0.215, 0.205, 0.00],
                [0.455, 0.185, -0.17 - 0.6 * own],
                [0.600, 0.052, 0.03 + own],
                [0.685, 0.026, 0.12 + own],
                [0.790, 0.008, 0.23 + 1.4 * own],
            ],
            (Stance::Lying, false) => [
                [0.170, 0.205, 0.00],
                [0.470, 0.230, 0.23 + own],
                [0.500, 0.060, -0.12 + own],
                [0.640, 0.030, 0.00 + 1.3 * own],
                [0.800, 0.008, 0.16 + 1.8 * own],
            ],
            (Stance::High, true) => [
                [0.215, 0.520, 0.00],
                [0.345, 0.350, -0.140],
                [0.335, 0.095, -0.020],
                [0.345, 0.035, 0.070],
                [0.365, 0.010, 0.190],
            ],
            (Stance::High, false) => [
                [0.170, 0.560, 0.00],
                [0.350, 0.370, 0.210],
                [0.330, 0.105, -0.090],
                [0.350, 0.038, 0.060],
                [0.385, 0.010, 0.240],
            ],
        };
        let s = if front { SHOULDER } else { HIP };
        at.map(|[x, y, z]| {
            self.place(Spot {
                s: s - z,
                x: x * side,
                y,
            }) / self.long()
        })
    }

    fn leg(&mut self, k: usize) {
        let h = self.long();
        let front = k < 2;
        let side = if k % 2 == 0 { 1.0 } else { -1.0 };
        let j = self.joints(k);
        let mut flesh = Vec::new();
        let mut put = |on: usize, a: Vec3, b: Vec3, ra: f32, rb: f32, soft: f32| {
            flesh.push((
                on,
                Flesh {
                    bone: 0,
                    a: a * h,
                    b: b * h,
                    ra: ra * h,
                    rb: rb * h,
                    wide: 1.0,
                    soft: soft * h,
                },
            ));
        };
        let r: [f32; 4] = if front {
            [0.125, 0.082, 0.056, 0.046]
        } else {
            [0.165, 0.112, 0.062, 0.050]
        };
        // Muscle bellies between the joints.
        let bulge = |a: Vec3, b: Vec3, t: f32| a.lerp(b, t);
        put(0, j[0], bulge(j[0], j[1], 0.45), r[0], r[0] * 0.94, 0.05);
        put(0, bulge(j[0], j[1], 0.45), j[1], r[0] * 0.92, r[1], 0.05);
        put(1, j[1], bulge(j[1], j[2], 0.35), r[1], r[1] * 1.02, 0.04);
        put(1, bulge(j[1], j[2], 0.35), j[2], r[1] * 1.0, r[2], 0.03);
        put(2, j[2], j[3], r[2], r[3], 0.03);
        // Toes: five in front, four behind, the inner three with claws.
        let way = (j[4] - j[3]).normalize();
        let flat = vec3(way.x, 0.0, way.z).normalize();
        let out = vec3(flat.z, 0.0, -flat.x) * side;
        let n = if front { 5 } else { 4 };
        let reach = (j[4] - j[3]).length();
        let (mut claws, mut toes) = (Vec::new(), Vec::new());
        for i in 0..n {
            let t = i as f32 / (n - 1) as f32 - 0.5;
            let long = reach * (1.12 - 1.5 * (t + 0.02).powi(2));
            let fan = if front { 1.35 } else { 0.95 };
            let to = (flat * (fan * t).cos() + out * (fan * t).sin()).normalize();
            let root = j[3] + out * t * if front { 0.075 } else { 0.090 } - flat * 0.01;
            let mid = root + to * long * 0.52 + Vec3::Y * 0.020;
            let end = vec3(root.x, 0.018, root.z) + to * long;
            let thick = if front { 0.0290 } else { 0.0330 };
            put(3, root, mid, thick * 1.12, thick * 0.92, 0.016);
            put(3, mid, end, thick * 0.94, thick * 0.60, 0.008);
            toes.push((k, [root, mid, end].map(|p| p * h), thick * h));
            if i < 3 {
                let tip = end + to * 0.062 - Vec3::Y * 0.012;
                claws.push((end * h, tip * h, thick * 0.55 * h));
            }
        }
        self.claws.extend(claws);
        self.toes.extend(toes);
        self.limbs[k] = flesh;
    }

    /// The flesh of a leg in metres, with the bone of it that each is on.
    pub(crate) fn limb(&self, leg: usize) -> impl Iterator<Item = (usize, Flesh)> {
        self.limbs[leg].iter().copied()
    }

    /// Every toe: its leg, its root, its knuckle and its end, and how thick.
    pub(crate) fn toes(&self) -> &[(usize, [Vec3; 3], f32)] {
        &self.toes
    }

    /// Claws: root, tip and how thick at the root.
    #[must_use]
    pub fn claws(&self) -> &[(Vec3, Vec3, f32)] {
        &self.claws
    }

    /// The armour over its back and tail. `x` is measured along the skin from
    /// the ridge of its back.
    #[must_use]
    pub fn plate(&self, at: Spot, w: f32) -> Plate {
        let s = at.s;
        let x = at.x.abs();
        let gator = self.who == Croc::Alligator;
        let mut p = Plate::default();
        if s < 1.03 {
            return p;
        }
        // Rows from neck to tail; they get shorter towards its end.
        let long = 0.108;
        let v = if s < HIP + 0.25 {
            s / long
        } else {
            (HIP + 0.25) / long + (s - HIP - 0.25) / (long * (1.0 - 0.06 * (s - HIP)))
        };
        let k = v.floor();
        let v = v - k;
        // A plate rises to its back edge, which overhangs the next.
        let peak = (v / 0.80).min(1.0).powf(1.5) * smooth(1.0, 0.86, v);
        let seam = |t: f32, wide: f32| smooth(wide, 0.0, t.min(1.0 - t));
        if s > 1.62 {
            // Columns with keels, side by side; the outer ones end sooner.
            let wide = if gator { 0.080 } else { 0.094 };
            let own = hash(vec3(k, 1.0, at.x.signum()));
            let half =
                0.36 * smooth(1.42, 2.05, s) * smooth(4.3, 2.9, s) + 0.090 + 0.05 * (own - 0.5);
            let half = half.min(w * 0.93);
            let u = x / wide;
            let c = u.floor();
            let f = u - c;
            if (c + 0.5) * wide < half {
                let own = hash(vec3(k, c, at.x.signum()));
                let edge = smooth(half, half - 2.0 * wide, x);
                let keel = (1.0 - ((f - 0.5).abs() / 0.36).min(1.0)).powf(1.4);
                let tall =
                    if gator { 0.036 } else { 0.028 } * (0.70 + 0.5 * own) * (0.55 + 0.45 * edge);
                let flat = 0.009 * smooth(0.0, 0.10, f.min(1.0 - f)) * smooth(1.0, 0.92, v);
                p.up += (tall * keel * (0.20 + 0.80 * peak) + flat) * smooth(1.60, 1.76, s);
                p.seam = seam(v, 0.09).max(seam(f, 0.07));
                p.own = own;
            }
        }
        // The shields of the neck: four great ones and one more on each side,
        // and a row of small ones right behind the head.
        let mut shield = |cs: f32, cx: f32, rs: f32, rx: f32, tall: f32| {
            let (a, b) = ((s - cs) / rs, (x - cx) / rx);
            let r = (a.abs().powi(3) + b.abs().powi(3)).cbrt();
            if r < 1.15 {
                let keel = (1.0 - (b.abs() / 0.55).min(1.0)).powf(1.5) * smooth(-1.0, 0.7, a);
                p.up = p
                    .up
                    .max(tall * (0.45 * smooth(1.0, 0.75, r) + 0.8 * keel * smooth(1.0, 0.8, r)));
                p.seam = p.seam.max(smooth(0.86, 1.0, r) * smooth(1.15, 1.02, r));
                p.own = hash(vec3(cs, cx, 1.0));
            }
        };
        let big = if gator { 0.040 } else { 0.034 };
        shield(1.335, 0.048, 0.055, 0.045, big);
        shield(1.450, 0.046, 0.054, 0.043, big);
        shield(1.375, 0.140, 0.050, 0.038, big * 0.8);
        shield(1.125, 0.045, 0.028, 0.026, 0.020);
        shield(1.135, 0.110, 0.028, 0.026, 0.020);
        p
    }

    /// Along the tail the two outer keels grow into crests, which meet in one:
    /// upright saws that stand on it. Distance in lengths of its head.
    fn crest(&self, at: Spot) -> f32 {
        let s = at.s;
        if !(3.45..TAIL + 0.05).contains(&s) {
            return 9.0;
        }
        let (_, top, _) = self.girth(s);
        let long = 0.108 * (1.0 - 0.055 * (s - 3.45));
        let v = (s - 3.45) / long;
        let (k, v) = (v.floor(), v.fract());
        let own = hash(vec3(k, 8.0, at.x.signum()));
        let one = smooth(5.1, 5.6, s);
        let apart = 0.115 * smooth(5.45, 3.7, s);
        let tall = (0.030 + 0.088 * smooth(3.5, 5.3, s)) * (1.0 - 0.45 * smooth(6.0, 7.1, s));
        let tall = tall * (0.88 + 0.24 * own) * (1.0 + 0.10 * one);
        // It leans back and ends in a rounded point.
        let saw = ((v + 0.10) / 0.86).clamp(0.0, 1.0).powf(1.15) * smooth(1.02, 0.90, v);
        let up = at.y - (top - 0.012);
        let edge = (up - 0.012 - tall * saw) * 0.62;
        let thick = 0.0125 - 0.009 * (up / tall.max(0.01)).clamp(0.0, 1.0);
        let lean = 0.10 * up;
        let side = (at.x.abs() - apart - lean * (1.0 - one)).abs() - thick;
        join_in(side, edge, 0.008).max(-up - 0.030)
    }

    /// Distance to its trunk and tail, in lengths of its head.
    fn trunk(&self, at: Spot) -> f32 {
        let (w, t, b) = self.girth(at.s);
        let s = at.s;
        // Widest low down; the back is a broad flat arch, the tail a blade.
        let blade = smooth(3.6, 5.2, s);
        let mid = b + (t - b) * (0.42 + 0.06 * blade);
        let n = 2.35 - 0.35 * blade;
        let (h, n) = if at.y > mid {
            (t - mid, n)
        } else {
            (mid - b, n + 0.5 * f32::from(self.stance == Stance::Lying))
        };
        let v = vec2(at.x.abs() / w, (at.y - mid).abs() / h);
        let sum = v.x.powf(n) + v.y.powf(n);
        if sum < 1e-6 {
            return -w.min(h);
        }
        let f = sum.powf(1.0 / n);
        let k = f.powf(1.0 - n);
        let g = vec2(v.x.powf(n - 1.0) / w, v.y.powf(n - 1.0) / h) * k;
        let d = (f - 1.0) / g.length().max(1.0 / w.max(h));
        let ends = (0.86 - s).max(s - TAIL);
        d.max(ends * 0.8)
    }

    /// The scales between the plates: how high it stands in the middle of one,
    /// 0..1, how near the seam, and the chance of that one.
    #[must_use]
    pub fn scale(&self, p: Vec3, at: Spot) -> (f32, f32, f32) {
        let h = self.long();
        let q = p / h;
        let (w, t, b) = self.girth(at.s);
        let on_leg = self.legs.far(p) < self.trunk(at) * h - 0.01;
        let up = (at.y - b) / (t - b);
        if !on_leg && up < 0.22 && at.x.abs() < w * 0.93 {
            // The belly is tiled in straight rows.
            let (a, c) = (at.s / 0.062, at.x / 0.058);
            let edge = |v: f32| (v - v.floor()).min(1.0 - (v - v.floor()));
            let e = edge(a).min(edge(c));
            return (
                smooth(0.0, 0.16, e),
                smooth(0.09, 0.0, e),
                hash(vec3(a.floor(), c.floor(), 4.0)),
            );
        }
        if !on_leg && at.s > HIP + 0.45 {
            // The tail in hoops of upright tiles.
            let a = (at.s - 3.45) / (0.108 * (1.0 - 0.055 * (at.s - 3.45)));
            let c = at.y / (0.050 + 0.010 * hash(vec3(a.floor(), 2.0, 6.0))) + 0.5 * a.floor();
            let edge = |v: f32| (v - v.floor()).min(1.0 - (v - v.floor()));
            let e = edge(a).min(edge(c) * 0.55);
            return (
                smooth(0.0, 0.14, e),
                smooth(0.07, 0.0, e),
                hash(vec3(a.floor(), c.floor(), 14.0)),
            );
        }
        if on_leg {
            let (gap, own) = cells(bent(q, 0.006, 9.0) * 27.0);
            return (smooth(0.0, 0.42, gap), smooth(0.17, 0.02, gap), own);
        }
        // Oval pads in slanting rows round its neck and flanks.
        let mid = b + (t - b) * 0.42;
        let turn = ((at.y - mid) / (t - mid)).atan2(at.x.abs() / w);
        let q = bent(q, 0.005, 9.0) - q;
        let wide = 0.045;
        let v = vec2(at.s + q.z, turn * 0.27 + q.y + 0.25 * (at.s - 1.0));
        let (gap, own) = tiles(v / vec2(wide * 1.18, wide * 0.92), at.x < 0.0);
        (smooth(0.0, 0.30, gap), smooth(0.15, 0.03, gap), own)
    }

    /// Its colour there, and how wet it is.
    #[must_use]
    pub fn dye(&self, p: Vec3) -> (Vec3, f32) {
        let h = self.long();
        let at = self.spot(p);
        let q = self.to_head(p);
        let g = p / h;
        let gator = self.who == Croc::Alligator;
        let (w, t, b) = self.girth(at.s.max(0.9));
        let blot = noise(g * 5.0) + 0.55 * noise(g * 12.0) + 0.3 * noise(g * 31.0);
        let (back, flank, belly, dark) = if gator {
            (
                vec3(0.050, 0.050, 0.046),
                vec3(0.080, 0.074, 0.058),
                vec3(0.43, 0.35, 0.19),
                vec3(0.018, 0.018, 0.017),
            )
        } else {
            (
                vec3(0.098, 0.082, 0.043),
                vec3(0.215, 0.178, 0.088),
                vec3(0.47, 0.40, 0.23),
                vec3(0.022, 0.020, 0.013),
            )
        };
        // Up on the body, 0 the belly and 1 the ridge.
        let on_head = smooth(1.02, 0.96, at.s);
        let line = if on_head > 0.0 {
            smooth(-0.17, 0.05, q.y)
        } else {
            0.0
        };
        let up = ((at.y - b) / (t - b)) * (1.0 - on_head) + line * on_head;
        let on_leg = on_head == 0.0 && self.legs.far(p) < self.trunk(at) * h - 0.006;
        let up = if on_leg { 0.34 + 0.75 * at.y } else { up } + 0.08 * blot;
        let neck = 0.20 * smooth(1.7, 1.2, at.s) * (1.0 - on_head);
        let mut c = belly
            .lerp(flank, smooth(0.12 + neck, 0.36 + neck, up))
            .lerp(back, smooth(0.45 + 0.6 * neck, 0.80, up));
        let plate = if at.s > 1.02 && up > 0.35 {
            self.plate(at, w)
        } else {
            Plate::default()
        };
        let (_, seam, own) = if at.s > 0.98 {
            self.scale(p, at)
        } else {
            (0.0, 0.0, 0.5)
        };
        let (seam, own) = if plate.up > 0.0 {
            (plate.seam, plate.own)
        } else {
            (seam, own)
        };
        c *= 0.80 + 0.40 * own;
        // Dark blotches that come in bands, whole scales at a time.
        let band = (at.s * 11.0 + 1.4 * noise(g * 2.6)).sin();
        let spot = noise(g * 8.0 + own * 0.9) + (0.16 + 0.30 * smooth(3.0, 4.2, at.s)) * band;
        let much = if gator { 0.35 } else { 0.80 };
        c = c.lerp(
            dark,
            much * smooth(0.08, 0.45, spot) * smooth(0.16, 0.36, up) * (1.0 - 0.6 * on_head),
        );
        // Dirt in the seams, keels rubbed pale.
        c *= 1.0 - 0.55 * seam;
        c = c.lerp(flank * 1.25, 0.45 * smooth(0.016, 0.034, plate.up));
        let mut wet = 0.35;
        if on_head > 0.0 {
            let (face, w) = self.who.face_dye(q);
            c = c.lerp(face, on_head);
            wet += (w - wet) * on_head;
        }
        for &(a, b, r) in &self.claws {
            if crate::shape::limb(p, a.lerp(b, 0.18), b, r, r * 0.12) < 0.002 {
                c = vec3(0.050, 0.040, 0.030);
            }
        }
        // Mud that dried on it.
        let mud = smooth(0.15, 0.75, noise(g * 3.3 + 7.0) + 0.5 * noise(g * 15.0))
            * smooth(0.62, 0.10, at.y * h / 0.2);
        (
            c.lerp(vec3(0.20, 0.155, 0.100), 0.55 * mud),
            wet * (1.0 - 0.6 * mud),
        )
    }

    /// Fine relief of the skin, in metres.
    #[must_use]
    pub fn wrinkle(&self, p: Vec3) -> f32 {
        let h = self.long();
        let q = self.to_head(p);
        let g = p / h;
        if q.z > -0.99 {
            return h * self.who.relief(q) + 0.000_10 * noise(p * 700.0);
        }
        let fine = -0.0002 * smooth(0.10, 0.0, cells(g * 120.0).0);
        // Horn grows in ridges.
        fine + 0.0005 * noise(g * vec3(130.0, 60.0, 40.0)) + 0.0004 * noise(g * 210.0)
    }

    /// Distance to the skin, in metres.
    #[must_use]
    pub fn far(&self, p: Vec3) -> f32 {
        let h = self.long();
        let at = self.spot(p);
        let mut d = self.trunk(at) * h;
        let legs = self.legs.far(p);
        d = join(d, legs, 0.050 * h * 2.0);
        if d.abs() < 0.10 * h * 2.0 && at.s > 1.02 {
            let (w, t, b) = self.girth(at.s);
            let top = smooth(0.40, 0.72, (at.y - b) / (t - b));
            if top > 0.0 && legs > -0.02 {
                d -= self.plate(at, w).up * h * top * smooth(1.02, 1.10, at.s);
            }
            d = join(d, self.crest(at) * h, 0.014 * h);
        }
        if d.abs() < 0.02 && at.s > 0.98 {
            d -= 0.0052 * h * self.scale(p, at).0 * smooth(0.98, 1.12, at.s);
        }
        let q = self.to_head(p);
        if q.z > -1.12 {
            // The jaws end in a fold before the neck.
            let head = self.who.head(q) * h;
            let neck = smooth(-1.10, -0.98, q.z);
            d = join(
                d,
                head + (1.0 - neck) * 0.06 * h,
                (0.012 + 0.05 * (1.0 - neck)) * h,
            );
        }
        for &(a, b, r) in &self.claws {
            if p.distance_squared(a) < 0.01 {
                d = join(d, limb(p, a, b, r, r * 0.12), 0.004);
            }
        }
        if d.abs() < 0.03 {
            d += 0.0030 * noise(p * 9.0) + 0.0012 * noise(p * 26.0);
        }
        d
    }
}
