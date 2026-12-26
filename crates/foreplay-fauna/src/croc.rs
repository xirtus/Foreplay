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
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Croc {
    /// Of the Nile.
    Crocodile,
    /// Of the Mississippi.
    Alligator,
}

type Line = [[f32; 2]];

/// The edge of an alligator's lids, traced on a photograph: ahead and up from the
/// middle of the ball. High behind the middle, both corners low.
#[rustfmt::skip]
const ALLIGATOR_LIDS: [[f32; 2]; 40] = [
    [0.0366, -0.0074], [0.0340, -0.0051], [0.0297, -0.0025], [0.0256, 0.0008], [0.0215, 0.0043],
    [0.0179, 0.0075], [0.0146, 0.0105], [0.0112, 0.0129], [0.0077, 0.0149], [0.0037, 0.0160],
    [-0.0006, 0.0165], [-0.0047, 0.0164], [-0.0088, 0.0155], [-0.0130, 0.0139], [-0.0171, 0.0118],
    [-0.0205, 0.0097], [-0.0239, 0.0072], [-0.0278, 0.0040], [-0.0315, 0.0006], [-0.0351, -0.0034],
    [-0.0370, -0.0069], [-0.0347, -0.0086], [-0.0308, -0.0096], [-0.0274, -0.0106], [-0.0239, -0.0116],
    [-0.0205, -0.0130], [-0.0171, -0.0146], [-0.0137, -0.0159], [-0.0102, -0.0169], [-0.0061, -0.0174],
    [-0.0019, -0.0176], [0.0022, -0.0176], [0.0063, -0.0173], [0.0105, -0.0167], [0.0146, -0.0160],
    [0.0187, -0.0152], [0.0228, -0.0142], [0.0271, -0.0127], [0.0311, -0.0110], [0.0348, -0.0093],
];

/// The edge of a crocodile's lids, traced in the same way: flat above, with a long
/// corner that dips ahead.
#[rustfmt::skip]
const CROCODILE_LIDS: [[f32; 2]; 45] = [
    [0.0457, -0.0120], [0.0444, -0.0092], [0.0406, -0.0055], [0.0370, -0.0022], [0.0348, 0.0001],
    [0.0329, 0.0020], [0.0306, 0.0036], [0.0280, 0.0050], [0.0249, 0.0060], [0.0212, 0.0068],
    [0.0164, 0.0074], [0.0109, 0.0078], [0.0054, 0.0081], [-0.0001, 0.0083], [-0.0056, 0.0085],
    [-0.0104, 0.0085], [-0.0142, 0.0084], [-0.0173, 0.0081], [-0.0199, 0.0074], [-0.0219, 0.0064],
    [-0.0235, 0.0050], [-0.0250, 0.0036], [-0.0268, 0.0022], [-0.0286, 0.0007], [-0.0294, -0.0008],
    [-0.0286, -0.0023], [-0.0268, -0.0038], [-0.0250, -0.0054], [-0.0235, -0.0071], [-0.0219, -0.0088],
    [-0.0199, -0.0106], [-0.0172, -0.0124], [-0.0140, -0.0142], [-0.0104, -0.0156], [-0.0066, -0.0167],
    [-0.0024, -0.0174], [0.0022, -0.0177], [0.0074, -0.0173], [0.0129, -0.0165], [0.0180, -0.0156],
    [0.0224, -0.0149], [0.0264, -0.0142], [0.0306, -0.0136], [0.0364, -0.0133], [0.0423, -0.0131],
];

/// The outlines of a head, over the way back from the tip of its snout.
pub(crate) struct Form {
    /// Half its width. Across the joints of the jaw 322 wild Nile crocodiles
    /// measure 28 cm at a length of 3.7 m (Warner 2015, table 1,
    /// https://researchspace.ukzn.ac.za/handle/10413/13305); this one 26. The
    /// alligator's follows a CT scan of a young one's whole head (Witmer lab,
    /// https://zenodo.org/records/21244897), a little slimmer, as grown ones are.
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
        [0.60, 0.145],
        [0.70, 0.174],
        [0.80, 0.212],
        [0.90, 0.240],
        [1.00, 0.246],
        [1.15, 0.226],
    ],
    top: &[
        [0.00, -0.030],
        [0.02, 0.000],
        [0.05, 0.026],
        [0.10, 0.044],
        [0.16, 0.044],
        [0.20, 0.046],
        [0.25, 0.042],
        [0.30, 0.056],
        [0.35, 0.060],
        [0.40, 0.075],
        [0.45, 0.089],
        [0.50, 0.108],
        [0.60, 0.113],
        [0.70, 0.108],
        [0.80, 0.102],
        [0.90, 0.094],
        [1.00, 0.086],
        [1.15, 0.086],
    ],
    lips: &[
        [0.00, -0.040],
        [0.05, -0.044],
        [0.10, -0.053],
        [0.14, -0.056],
        [0.17, -0.046],
        [0.205, -0.022],
        [0.24, -0.040],
        [0.30, -0.065],
        [0.36, -0.077],
        [0.405, -0.063],
        [0.455, -0.022],
        [0.50, -0.040],
        [0.55, -0.053],
        [0.60, -0.055],
        [0.65, -0.052],
        [0.70, -0.027],
        [0.73, -0.003],
        [0.76, 0.017],
        [0.80, 0.022],
        [0.85, 0.017],
        [0.90, 0.007],
        [0.97, -0.004],
    ],
    chin: &[
        [0.00, -0.055],
        [0.05, -0.080],
        [0.10, -0.108],
        [0.15, -0.119],
        [0.20, -0.128],
        [0.25, -0.143],
        [0.30, -0.161],
        [0.40, -0.179],
        [0.50, -0.191],
        [0.60, -0.208],
        [0.70, -0.246],
        [0.80, -0.272],
        [0.90, -0.279],
        [1.00, -0.270],
        [1.15, -0.252],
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
    knob: [0.108, 0.066, 0.037],
    brow: 0.156,
    eye: vec3(0.092, 0.102, -0.660),
    teeth: &[
        [0.062, 0.032, 1.0],
        [0.120, 0.042, 1.0],
        [0.168, 0.022, 1.0],
        [0.198, 0.044, -1.0],
        [0.221, 0.024, 1.0],
        [0.247, 0.030, 1.0],
        [0.276, 0.034, 1.0],
        [0.313, 0.038, 1.0],
        [0.361, 0.052, 1.0],
        [0.398, 0.018, 1.0],
        [0.420, 0.018, -1.0],
        [0.456, 0.040, -1.0],
        [0.479, 0.020, 1.0],
        [0.499, 0.015, -1.0],
        [0.518, 0.024, 1.0],
        [0.552, 0.022, 1.0],
        [0.590, 0.016, 1.0],
        [0.625, 0.012, 1.0],
    ],
};

const MISSISSIPPI: Form = Form {
    wide: &[
        [0.00, 0.086],
        [0.04, 0.106],
        [0.08, 0.128],
        [0.13, 0.148],
        [0.20, 0.163],
        [0.30, 0.182],
        [0.40, 0.194],
        [0.50, 0.205],
        [0.60, 0.217],
        [0.70, 0.232],
        [0.80, 0.250],
        [0.90, 0.258],
        [1.00, 0.248],
        [1.15, 0.225],
    ],
    top: &[
        [0.00, 0.016],
        [0.05, 0.042],
        [0.10, 0.048],
        [0.15, 0.040],
        [0.20, 0.036],
        [0.30, 0.031],
        [0.40, 0.040],
        [0.45, 0.052],
        [0.50, 0.069],
        [0.55, 0.088],
        [0.60, 0.103],
        [0.70, 0.096],
        [0.80, 0.092],
        [0.90, 0.093],
        [1.00, 0.088],
        [1.15, 0.086],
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
        [0.10, -0.139],
        [0.15, -0.165],
        [0.20, -0.181],
        [0.30, -0.204],
        [0.40, -0.226],
        [0.50, -0.249],
        [0.60, -0.269],
        [0.70, -0.285],
        [0.80, -0.284],
        [0.90, -0.278],
        [1.00, -0.274],
        [1.15, -0.274],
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
    knob: [0.098, 0.066, 0.054],
    brow: 0.136,
    eye: vec3(0.097, 0.103, -0.706),
    teeth: &[
        [0.086, 0.030, 1.0],
        [0.124, 0.013, 1.0],
        [0.168, 0.010, 1.0],
        [0.198, 0.020, 1.0],
        [0.241, 0.018, 1.0],
        [0.290, 0.046, 1.0],
        [0.333, 0.020, 1.0],
        [0.369, 0.016, 1.0],
        [0.432, 0.019, 1.0],
        [0.466, 0.021, 1.0],
        [0.495, 0.021, 1.0],
        [0.528, 0.025, 1.0],
        [0.560, 0.019, 1.0],
        [0.583, 0.016, 1.0],
        [0.606, 0.015, 1.0],
        [0.628, 0.013, 1.0],
    ],
};

/// The ball of the eye, for a head that is one long, and the share that is
/// clear; both times [`Croc::eyed`].
pub const BALL: f32 = 0.0300;
pub const CLEAR: f32 = 0.90 * BALL;

/// Whether a crocodile's flank has a bump in that row and column.
fn own_flank(row: f32, column: f32, x: f32) -> bool {
    hash(vec3(row, column, 5.0 * x.signum())) > 0.55
}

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

/// The furrow under the soft pad behind the corner of a crocodile's mouth.
const CHEEK: &Line = &[
    [0.700, -0.022],
    [0.785, -0.042],
    [0.854, -0.041],
    [0.917, -0.030],
    [0.965, -0.026],
];

/// The edge of the flap over an alligator's ear.
const FLAP: &Line = &[
    [0.74, 0.108],
    [0.78, 0.090],
    [0.84, 0.072],
    [0.87, 0.065],
    [0.90, 0.062],
    [0.925, 0.065],
    [0.95, 0.074],
];

/// Where a crocodile's jaw ends behind, from its throat up.
const HINGE: &Line = &[
    [-0.250, 0.780],
    [-0.180, 0.855],
    [-0.115, 0.940],
    [-0.030, 0.972],
    [0.040, 0.988],
    [0.090, 1.010],
];

impl Croc {
    /// How far behind the fold at the end of its jaws a place is.
    fn behind(self, q: Vec3) -> f32 {
        -q.z - along(HINGE, q.y) - 0.004 * noise(q * 17.0)
    }

    /// 0 on its head and 1 where the scales of the neck lie.
    fn neck(self, q: Vec3) -> f32 {
        if self == Self::Crocodile {
            smooth(-0.004, 0.010, self.behind(q))
        } else {
            smooth(0.98, 1.12, -q.z)
        }
    }

    /// How far a crocodile's cheek stands out: a roll over the corner of its
    /// mouth that ends in a knob, a soft pad under it, and a pit behind.
    fn cheek(self, q: Vec3) -> f32 {
        let s = -q.z;
        if !(0.66..1.0).contains(&s) || q.y.abs() > 0.12 {
            return 0.0;
        }
        let bell = |x: f32| (-x * x).exp();
        let lip = along(self.form().lips, s);
        let low = along(CHEEK, s);
        let roll =
            bell((q.y - lip - 0.017) / 0.012) * smooth(0.67, 0.75, s) * smooth(0.918, 0.888, s);
        let knob = bell(vec2((s - 0.888) / 0.020, (q.y - 0.024) / 0.013).length());
        let t = ((q.y - low) / (lip - low).max(0.004)).clamp(0.0, 1.0);
        let pad = 4.0 * t * (1.0 - t) * smooth(0.70, 0.76, s) * smooth(0.935, 0.89, s);
        let furrow = bell((q.y - low) / 0.0036) * smooth(0.695, 0.72, s) * smooth(0.975, 0.95, s);
        let under =
            bell((q.y - low + 0.013) / 0.008) * smooth(0.82, 0.88, s) * smooth(0.975, 0.94, s);
        let pit = bell(vec2((s - 0.918) / 0.027, (q.y + 0.060) / 0.0075).length());
        0.0215 * roll + 0.0150 * knob + 0.0135 * pad - 0.0105 * furrow + 0.0050 * under
            - 0.0190 * pit
    }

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

    /// How large its eyes are beside the crocodile's.
    #[must_use]
    pub fn eyed(self) -> f32 {
        match self {
            Self::Crocodile => 1.0,
            Self::Alligator => 1.32,
        }
    }

    /// A place from the middle of the ball: towards the nose, up, and out.
    #[must_use]
    pub fn from_eye(self, m: Vec3) -> Vec3 {
        let g = vec3(0.90, 0.26, 0.22).normalize();
        let up = (Vec3::Y - g * g.y).normalize();
        let fore = g.cross(up);
        let fore = fore * fore.z.signum();
        let e = (m - self.eye_at()) / self.eyed();
        vec3(e.dot(fore), e.dot(up), e.dot(g))
    }

    /// How far above the upper lip a place is, or how far below the lower one
    /// (less than nothing there). Between the two it is 0.
    #[must_use]
    pub fn mouth(self, q: Vec3) -> f32 {
        let s = -q.z;
        let (up, low) = self.lips(s);
        let (a, b) = (self.lips(s + 0.004), self.lips(s - 0.004));
        let flat = |rise: f32| (1.0 + (rise / 0.008).powi(2)).sqrt();
        if q.y > up {
            (q.y - up) / flat(a.0 - b.0)
        } else if q.y < low {
            (q.y - low) / flat(a.1 - b.1)
        } else {
            0.0
        }
    }

    /// How high the edges of its upper and its lower lip are there. An
    /// alligator's meet. A crocodile's go in scallops: each tooth comes out of
    /// the tip of its own swollen pad, and the lip across from it makes room.
    fn lips(self, s: f32) -> (f32, f32) {
        let f = self.form();
        let y = along(f.lips, s);
        if self == Self::Alligator || s > 0.70 {
            return (y, y);
        }
        let (mut up, mut low) = (y, y);
        for &[at, long, from] in f.teeth {
            let near = (s - at) / (0.0095 + 0.16 * long);
            if near.abs() > 3.0 {
                continue;
            }
            let on = (-near * near).exp();
            if from > 0.0 {
                up -= on * (0.0030 + 0.20 * long);
                low -= on * (0.0050 + 0.52 * long);
            } else {
                up += on * (0.0040 + 0.42 * long);
                low -= on * (0.0010 + 0.30 * long);
            }
        }
        (up, low.min(up))
    }

    /// How far the swollen pads of a crocodile's lips stand out: round ones that
    /// meet in creases, the upper lip's or the lower one's.
    fn pad(self, s: f32, y: f32, upper: bool) -> f32 {
        let teeth = self.form().teeth;
        let mut most = 0.0f32;
        let mut cap = |at: f32, half: f32, over: f32, tall: f32, high: f32| {
            let lip = self.lips(at);
            let from = if upper { lip.0 } else { lip.1 };
            let r = vec2((s - at) / half, (y - from - over) / tall).length_squared();
            if r < 1.0 {
                most = most.max(high * (1.0 - r).powf(0.55));
            }
        };
        if upper {
            for &[at, long, from] in teeth {
                if from > 0.0 {
                    cap(
                        at,
                        0.0125 + 0.20 * long,
                        0.010,
                        0.024 + 0.40 * long,
                        0.0095 + 0.14 * long,
                    );
                }
            }
        } else {
            for two in teeth.windows(2) {
                let half = 0.5 * (two[1][0] - two[0][0]);
                cap(two[0][0] + half, half * 1.12, -0.014, 0.032, 0.0120);
            }
            for &[at, long, from] in teeth {
                if from < 0.0 {
                    cap(at, 0.012 + 0.20 * long, -0.010, 0.036, 0.0130);
                }
            }
        }
        most
    }

    /// The groove between two neighbouring pads of its lips: 1 in it. The upper
    /// lip's pads each hold a tooth, the lower lip's stand between those.
    fn seam(self, s: f32, upper: bool) -> f32 {
        let teeth = self.form().teeth;
        let mut least = f32::INFINITY;
        for two in teeth.windows(2) {
            let mid = 0.5 * (two[0][0] + two[1][0]);
            if upper {
                least = least.min((s - mid).abs());
            }
        }
        if !upper {
            for t in teeth {
                least = least.min((s - t[0]).abs());
            }
        }
        smooth(0.0052, 0.0, least)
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
        let upper = dome(m.x, q.y - l, ahead, vec3(w, t - l, nose), 2.7).max(l - q.y);
        let under = 0.94 - 0.03 * smooth(0.25, 0.10, s);
        let lower = dome(
            m.x,
            l - q.y,
            ahead
                + if self == Self::Crocodile {
                    0.016
                } else {
                    0.011
                },
            vec3(w * under, l - b, nose),
            2.3,
        )
        .max(q.y - l - 0.004);
        let mut d = join(upper, lower, 0.006);
        // The flat roof behind the eyes, with a sharp edge over the ear.
        let r = along(f.roof, s);
        let croc = self == Self::Crocodile;
        let high = if croc {
            f.brow - 0.012 - 0.006 * smooth(0.72, 0.93, s)
        } else {
            f.brow - 0.007 - 0.010 * smooth(0.80, 0.95, s)
        };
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
        d = join(
            d,
            bite,
            if self == Self::Crocodile {
                0.030
            } else {
                0.055
            },
        );
        // The brows stand up over the eyes, a dip lies between them.
        let e = m - f.eye;
        let brow = if croc {
            // Steep in front, highest there, and lower over the eye itself.
            join(
                egg(e - vec3(-0.022, 0.004, 0.020), vec3(0.046, 0.034, 0.090)),
                egg(e - vec3(-0.024, 0.006, 0.070), vec3(0.042, 0.039, 0.052)),
                0.045,
            )
        } else {
            egg(e - vec3(-0.022, 0.012, 0.026), vec3(0.044, 0.026, 0.086))
        };
        d = join(d, brow, if croc { 0.024 } else { 0.055 });
        if croc {
            // The lids end ahead in a knob of bone.
            d = join(
                d,
                egg(e - vec3(0.002, 0.003, 0.060), vec3(0.018, 0.017, 0.014)),
                0.010,
            );
        }
        d = cut(
            d,
            egg(
                q - vec3(0.0, f.brow + 0.022, -0.665),
                vec3(0.030, 0.050, 0.10),
            ),
            0.030,
        );
        // The knob of the nostrils: a crocodile's a flat button, an alligator's
        // runs out into the snout. The nostrils in it are two half moons.
        let [kz, ky, kw] = f.knob;
        let n = q - vec3(0.0, ky - 0.026, -kz);
        d = if croc {
            join(d, egg(n, vec3(kw * 1.20, 0.028, 0.044)), 0.013)
        } else {
            join(d, egg(n, vec3(kw * 1.25, 0.026, 0.056)), 0.060)
        };
        let (apart, large) = if croc { (0.018, 1.25) } else { (0.045, 2.1) };
        let h = vec2(m.x - apart, q.z + kz + 0.006) / large;
        let h = vec2(h.x * 0.90 + h.y * 0.43, h.y * 0.90 - h.x * 0.43);
        let bow = (h.y - 60.0 * 0.12 * h.x * h.x).abs() - 0.0026;
        let hole = bow.max(h.x.abs() - 0.0085) * large;
        if q.y > 0.0 {
            d = cut(d, hole.max(-d - 0.016), 0.0030);
        }
        // The ear: a slit under the edge of the roof, closed by a long flap.
        d = if croc {
            // Its flap is a thick rolled rim of the roof over a deep fold.
            let over = q.y - (0.114 - 0.17 * (s - 0.775));
            let on = smooth(0.755, 0.785, s) * smooth(0.905, 0.885, s) * smooth(0.03, 0.0, d.abs());
            d + on
                * (0.0036 * (-(over / 0.0046).powi(2)).exp()
                    - 0.0130 * (-((over - 0.0140) / 0.0090).powi(2)).exp())
        } else {
            // An alligator's flap is long: the slit under it starts at the eye.
            let line = along(FLAP, s);
            let on = smooth(0.735, 0.755, s) * smooth(0.965, 0.93, s) * smooth(0.03, 0.0, d.abs());
            let over = q.y - line;
            let cap = (-((over - 0.030) / 0.026).powi(2)).exp() * smooth(0.77, 0.85, s);
            // The flap stands over it, with a soft lower lip along its edge.
            let sill = (-((over + 0.0125) / 0.0060).powi(2)).exp() * smooth(0.87, 0.82, s);
            d + on
                * (0.0135 * (-(over / 0.0062).powi(2)).exp() * (1.0 + 0.5 * smooth(0.88, 0.78, s))
                    - 0.0045 * cap
                    - 0.0035 * sill)
        };
        // The lips do not quite meet.
        let mut gap = self.mouth(q).abs() - if croc { 0.0016 } else { 0.0006 };
        if gap < 0.0 {
            let (up, low) = self.lips(s);
            gap = gap.min((q.y - up).max(low - q.y) * 0.8);
        }
        let mut deep = 0.020 * smooth(0.98, 0.90, s);
        if !croc {
            // At the very tip the lips are pressed shut: only a groove shows.
            // And behind the last tooth.
            deep = 0.0014 + (deep - 0.0014) * smooth(0.090, 0.200, s) * smooth(0.670, 0.620, s);
        }
        d = cut(d, gap.max(-d - deep), 0.0045);
        // Bulges over the roots of the great teeth.
        if d.abs() < 0.04 {
            let lip = self.mouth(q);
            let out = smooth(0.02, 0.05, m.x);
            if self == Self::Alligator {
                for t in f.teeth {
                    let near = (s - t[0]) / (0.012 + 0.25 * t[1]);
                    let y = (lip * t[2] - 0.022) / 0.024;
                    d -= 0.16 * t[1] * (-(near * near) - y * y).exp() * out;
                }
            } else {
                let on = out * smooth(0.70, 0.62, s);
                d -= self.pad(s, q.y, lip >= 0.0) * on;
            }
            // Low ridges and hollows of the bone under a thin skin.
            let v = q * vec3(1.0, 1.0, 0.62);
            let bone = 0.35 + 0.65 * smooth(0.85, 0.60, s) * smooth(-0.02, 0.02, self.mouth(q));
            // A crocodile's plates are smooth: only its snout is rough.
            let calm = if self == Self::Crocodile {
                1.0 - 0.72 * smooth(0.42, 0.62, s)
            } else {
                1.0
            };
            d += calm * bone * (0.0030 * noise(v * 34.0) + 0.0016 * noise(v * 71.0));
        }
        self.socket(d, m)
    }

    /// How far outside the opening between the lids a place is.
    #[must_use]
    pub fn slit(self, e: Vec3) -> f32 {
        let p = vec2(e.x, e.y);
        // Far from the eye only that it is far matters.
        if p.length() > 0.095 {
            return p.length() - 0.050;
        }
        let edge: &[[f32; 2]] = match self {
            Self::Crocodile => &CROCODILE_LIDS,
            Self::Alligator => &ALLIGATOR_LIDS,
        };
        let (mut near, mut inside) = (f32::MAX, false);
        let mut a = Vec2::from(edge[edge.len() - 1]);
        for &b in edge {
            let b = Vec2::from(b);
            let (way, to) = (b - a, p - a);
            let t = (to.dot(way) / way.length_squared()).clamp(0.0, 1.0);
            near = near.min((to - way * t).length_squared());
            if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) / way.y * way.x {
                inside = !inside;
            }
            a = b;
        }
        near.sqrt() * if inside { -1.0 } else { 1.0 }
    }

    /// How high a place is over the line from corner to corner of the lids.
    fn above(self, e: Vec3) -> f32 {
        match self {
            Self::Crocodile => e.y + 0.0052 + 0.149 * e.x,
            Self::Alligator => e.y + 0.0072,
        }
    }

    /// The part of the ball that its third lid leaves free: 1 on its
    /// edge, less inside.
    fn oval(self, e: Vec3) -> f32 {
        let (at, half) = match self {
            Self::Crocodile => (vec2(0.0040, -0.0045), vec2(0.0268, 0.0185)),
            Self::Alligator => (vec2(-0.0026, -0.0018), vec2(0.0206, 0.0142)),
        };
        ((vec2(e.x, e.y) - at) / half).length()
    }

    /// The line on which an alligator's lids meet ahead of the opening: how
    /// much of it there is at a place from the ball.
    fn fold(self, e: Vec3) -> f32 {
        let x = e.x - 0.040;
        let line = e.y + 0.0078 + 0.30 * x + 3.0 * x.max(0.0).powi(2);
        let wide = 0.0024 + 0.0034 * smooth(0.015, 0.030, x);
        smooth(0.0, 0.006, x) * smooth(0.036, 0.026, x) * (-(line / wide).powi(2)).exp()
    }

    fn socket(self, d: f32, m: Vec3) -> f32 {
        let e = self.from_eye(m);
        if e.length() > 0.11 {
            return d;
        }
        self.lids(d / self.eyed(), e) * self.eyed()
    }

    /// The skin round the ball, in the measure of [`Self::from_eye`].
    fn lids(self, d: f32, e: Vec3) -> f32 {
        let out = e.length();
        // The lids lie over the ball as two hoods in one long swelling, the
        // upper one thick and stiff with a ledge along its edge.
        let s = self.slit(e);
        let gator = self == Self::Alligator;
        let top = smooth(-0.003, 0.004, self.above(e));
        let swell = egg(
            e - vec3(0.0, 0.002, 0.0),
            vec3(
                if gator { 0.076 } else { 0.056 },
                0.039 + 0.006 * top,
                BALL + if gator { 0.0062 } else { 0.0100 },
            ),
        );
        let mut // A crocodile's stands out of its head on its own.
        d = join(d, swell, if gator { 0.026 } else { 0.013 });
        let hood = out - BALL - 0.0048;
        let on = smooth(0.0110, 0.0030, s) * smooth(0.042, 0.034, out) * smooth(0.0, 0.010, e.z);
        d += (hood - d) * on;
        let ledge = (s - 0.0055).hypot(out - BALL - 0.0030) - 0.0050;
        d = join(d, ledge.max(-e.z) + 0.0016 * (1.0 - top), 0.0045);
        if self == Self::Crocodile {
            // Thick smooth lids: one deep crease round the upper one, one under
            // the lower, and a slit that runs on from the corner behind.
            let up = smooth(-0.004, 0.006, self.above(e));
            let round = vec2(
                e.x / if e.x > 0.0 { 0.0660 } else { 0.0370 },
                (e.y + 0.10 * e.x) / (0.0275 + 0.0035 * up),
            );
            let x = (round.length() - 1.0) * 0.030 / 0.0019;
            let own = noise(e * 48.0);
            let x = x + 0.9 * own;
            // Deep under the brow and below the front corner, shallow elsewhere.
            let part = 0.62 + 0.38 * (e.y.atan2(e.x) * 2.0 - 1.3).cos();
            let crease = (-x * x).exp() * smooth(0.0, 0.010, e.z) * (1.5 - 0.5 * up) * part;
            d += 0.0078 * crease * smooth(0.006, 0.0, d.abs());
            // Thin wrinkles run along with the lids.
            let run = noise(vec3(s * 520.0, 4.0 * e.y.atan2(e.x), 2.0)) + 0.6 * own;
            d += 0.0009
                * run
                * smooth(0.0045, 0.0080, s)
                * smooth(0.030, 0.018, s)
                * smooth(0.006, 0.0, d.abs());
            // The upper lid hangs over the ball like a visor.
            let visor = (s - 0.0028).hypot(out - BALL - 0.0030) - 0.0030;
            d = join(d, visor.max(-e.z) + 0.006 * (1.0 - up), 0.0040);
            let back = -e.x - 0.029;
            let line = e.y + 0.0005 + 0.295 * back;
            let on = smooth(-0.002, 0.004, back) * smooth(0.090, 0.055, back);
            let wide = 0.0050 - 0.0030 * smooth(0.0, 0.070, back);
            d += 0.0125 * on * (-(line / wide).powi(2)).exp() * smooth(0.012, 0.0, d.abs());
        } else {
            // Ahead the lids run on, closed, down to a pit before the eye.
            d += 0.0075 * self.fold(e) * smooth(0.010, 0.0, d.abs());
            // Folds that run along with the lids.
            let own = noise(e * 70.0);
            for (at, deep, wide) in [(0.0125, 0.0150, 0.0030), (0.0245, 0.0034, 0.0024)] {
                let x = (s - at - 0.0022 * own) / wide;
                // Deep above the ball, only a line below it.
                let part = smooth(-0.9, 0.0, noise(e * 45.0 + at * 900.0))
                    .max(0.7 * smooth(0.02, 0.01, at))
                    * (0.25 + 0.75 * top);
                d += deep
                    * part
                    * (-x * x).exp()
                    * smooth(0.0, 0.010, e.z)
                    * smooth(0.006, 0.0, d.abs());
            }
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
        // An alligator's corners are full of skin, almost level with the lids.
        let corner = egg(
            e,
            if self == Self::Crocodile {
                vec3(0.047, 0.030, BALL * 0.74)
            } else {
                vec3(0.066, 0.036, BALL * 0.86)
            },
        );
        // The third lid, folded back, leaves an oval of the ball free.
        let free = (1.0 - self.oval(e)) * 0.0150;
        let third = join_in(out - BALL * 1.11, free, 0.0010);
        let corner = join_in(corner, free, 0.0010);
        join(d.min(corner), third, 0.0015).min(out - BALL * 0.80)
    }

    /// Where a crocodile has no plates but thin skin on rough bone: over a line
    /// that climbs from its snout to under the eye.
    fn bony(self, q: Vec3) -> f32 {
        if self == Self::Alligator {
            return 0.0;
        }
        let s = -q.z;
        let line = 0.053 + 0.145 * (s - 0.48).clamp(-0.20, 0.20) + 0.006 * noise(q * 24.0);
        smooth(line - 0.006, line + 0.006, q.y) * smooth(0.36, 0.46, s) * smooth(0.98, 0.93, s)
    }

    /// Cracks between the large plates of its cheeks, and the small dark organs
    /// it feels the water with: how much of each there is.
    fn marks(self, q: Vec3) -> (f32, f32, f32) {
        let gator = self == Self::Alligator;
        let s = -q.z;
        let lip = self.mouth(q);
        let low = smooth(0.02, -0.01, lip);
        let jaw = low.max(smooth(0.055, 0.030, self.mouth(q).abs())) * smooth(1.02, 0.94, s);
        // The soft pad behind the mouth has smaller ones.
        let soft = !gator && lip < 0.0 && s > 0.70 && q.y > along(CHEEK, s);
        let many = if gator {
            21.0
        } else if soft {
            47.0
        } else {
            31.0
        };
        let gap = if gator {
            cells(bent(q, 0.010, 14.0) * vec3(1.0, 1.0, 0.85) * many).0
        } else {
            // Laid over the skin, not through it: down the side, then on over
            // the snout or under the chin.
            let over = 0.8 * (along(self.form().wide, s) - q.x.abs() - 0.040).max(0.0);
            let v = if lip > 0.0 { q.y + over } else { q.y - over };
            // Its other side is not the mirror of this one.
            let p = if q.x > 0.0 {
                vec2(q.z, v)
            } else {
                let q = bent(q, 0.022, 9.0);
                vec2(q.z + 0.013, v + 0.011)
            };
            62.0 * plates(p)
        };
        let on = if gator { 0.05 } else { 0.80 };
        // Close to a crocodile's lips the pads round its teeth are the plates.
        let pads = if gator || s > 0.66 {
            0.0
        } else {
            smooth(0.034, 0.022, self.mouth(q).abs())
        };
        let crack = smooth(if gator { 0.085 } else { 0.060 }, 0.0, gap)
            * on
            * if gator { 0.35 + 0.65 * jaw } else { 1.0 }
            * (1.0 - pads);
        // The roll over the corner of the mouth is one smooth fold.
        let roll = (q.y - along(self.form().lips, s) - 0.017) / 0.013;
        let crack = if gator || s < 0.70 {
            crack
        } else {
            crack
                * (1.0
                    - 0.85 * (-roll * roll).exp() * smooth(0.70, 0.76, s) * smooth(0.93, 0.90, s))
        };
        let crack =
            crack.max(0.35 * pads * self.seam(s, self.mouth(q) > 0.0)) * (1.0 - self.bony(q));
        let i = q * if gator { 122.0 } else { 116.0 };
        let c = (i - 0.5).floor();
        let mut near = 9.0f32;
        for k in 0..8 {
            let at = c + vec3((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32);
            let own = vec3(hash(at), hash(at + 9.1), hash(at - 23.7));
            near = near.min((at + 0.5 + 0.55 * (own - 0.5) - i).length());
        }
        let jaw = if gator {
            jaw
        } else {
            jaw.max(smooth(1.0, 0.9, s)) * (1.0 - 0.45 * smooth(0.40, 0.70, s))
        };
        let size = if gator { 0.32 } else { 0.24 };
        let dot = smooth(size, size - if gator { 0.07 } else { 0.12 }, near)
            * jaw
            * smooth(0.92, 0.70, s);
        // Its plates are pillows.
        let pillow = if gator {
            0.0
        } else {
            smooth(-0.06, 0.36, gap) * (1.0 - pads) * (0.70 + 0.30 * jaw) * (1.0 - self.bony(q))
        };
        if gator {
            return (crack, dot, pillow);
        }
        let on = 1.0 - self.neck(q);
        (crack * on, dot * on, pillow * on)
    }

    /// How far down on an alligator's throat a place is: 1 where it is scaled.
    fn under(self, q: Vec3) -> f32 {
        let s = -q.z;
        let edge = along(self.form().chin, s.max(0.0)) + 0.036 + 0.006 * noise(q * 22.0);
        smooth(edge + 0.006, edge - 0.010, q.y) * smooth(0.06, 0.14, s)
    }

    /// How far inside its scale a place on the throat is.
    fn shield(self, q: Vec3) -> f32 {
        cells(bent(q, 0.006, 24.0) * vec3(1.0, 1.0, 0.72) * 66.0).0
    }

    /// Fine relief of its head, one long.
    fn relief(self, q: Vec3) -> f32 {
        let (crack, dot, pillow) = self.marks(q);
        let e = self.from_eye(both(q));
        let near = smooth(0.030, 0.016, self.slit(e)) * smooth(-0.010, 0.006, e.z);
        let s = -q.z;
        // Bone under thin skin: pits and short ridges that run along.
        let v = q * vec3(1.0, 1.0, 0.5);
        let bone = smooth(0.0, 0.03, self.mouth(q)) * (1.0 - near);
        let pit = if self == Self::Alligator {
            -0.0002
        } else {
            -0.0001
        };
        let mut up = if self == Self::Crocodile {
            -0.0012
        } else {
            -0.0024
        } * crack
            * (1.0 - near)
            + pit * dot * (1.0 - near);
        up += 0.0052 * pillow * (1.0 - near);
        let pits = if self == Self::Alligator {
            0.0004
        } else {
            0.0002
        };
        let calm = if self == Self::Crocodile {
            1.0 - 0.80 * smooth(0.42, 0.62, s)
        } else {
            1.0
        };
        let coarse = if self == Self::Alligator {
            0.0006
        } else {
            0.0016
        };
        up +=
            bone * (coarse * calm * noise(v * 95.0) - pits * smooth(0.25, 0.55, noise(q * 110.0)));
        if self == Self::Crocodile {
            up += (1.0 - near) * (0.00026 * noise(q * 180.0) + 0.00020 * noise(q * 390.0));
            // Dents and short ridges in the bone of the brow.
            let rough = noise(q * vec3(70.0, 70.0, 45.0)) + 0.6 * noise(q * 150.0);
            up += 0.0020 * self.bony(q) * (1.0 - near) * rough;
        }
        if self == Self::Alligator {
            // Fine wrinkles that run along its snout and cheeks.
            let w = bent(q, 0.012, 11.0) * vec3(1.0, 1.0, 0.22);
            up += 0.0002 * (1.0 - near) * noise(w * 130.0) + 0.0001 * noise(q * 260.0);
            // And here and there scales so small that they only take off the shine.
            let grit = cells(bent(q, 0.003, 60.0) * 190.0).0;
            let some = smooth(-0.1, 0.4, noise(q * 17.0));
            up += 0.0002 * some * (1.0 - near) * (smooth(0.0, 0.40, grit) - 0.5);
            // Low bumps on the snout, large flat scales round the nostrils.
            let knob = smooth(0.20, 0.12, s) * smooth(0.040, 0.065, self.mouth(q));
            up += 0.0026 * knob * (smooth(0.0, 0.34, cells(bent(q, 0.010, 20.0) * 29.0).0) - 0.6);
            // Soft oval pads, some proud and some hardly there.
            let pad = cells(bent(q, 0.010, 12.0) * vec3(38.0, 38.0, 21.0)).0;
            let own = smooth(-0.25, 0.45, noise(q * 26.0));
            up += 0.0034 * bone * own * smooth(0.0, 0.50, pad);
            // Thick knobbly scales sit on its brow.
            let brow = smooth(0.026, 0.044, e.y) * smooth(0.115, 0.075, e.length());
            up += 0.0075 * brow * (smooth(0.0, 0.42, cells(bent(q, 0.006, 20.0) * 44.0).0) - 0.4);
            up += 0.0050 * self.under(q) * (smooth(0.0, 0.30, self.shield(q)) - 0.6);
            // The skin over the muscle that shuts the jaws hangs in soft folds
            // that run back and down from the corner of the mouth.
            let along = q.z * 0.94 + q.y * 0.34;
            let cross = q.y * 0.94 - q.z * 0.34 + 0.35 * (q.z + 0.86).powi(2) / 0.16;
            let fold = noise(vec3(cross * 44.0 + 1.2 * noise(q * 14.0), along * 7.0, 3.0))
                + 0.5 * noise(vec3(cross * 96.0, along * 15.0 + noise(q * 20.0), 9.0));
            up += 0.0046 * smooth(0.70, 0.82, s) * smooth(-0.012, -0.045, self.mouth(q)) * fold;
        }
        // The throat and the skin round the eyes lie in small beads.
        let throat = smooth(0.84, 0.97, s);
        if throat > 0.0 {
            up += 0.0016 * throat * (smooth(0.0, 0.40, cells(q * 58.0).0) - 0.5);
        }
        if near > 0.0 && self == Self::Alligator {
            // One row of beads edges the lids.
            let k = self.slit(e);
            let row = (-((k - 0.0045) / 0.0030).powi(2)).exp();
            let bead = cells(vec3(e.x, k * 1.4, 0.0) * 215.0).0;
            up += 0.0022 * row * (smooth(0.02, 0.30, bead) - 0.5);
            // Small flat scales on the lids, drawn out along them.
            let flat = vec3(e.x * 0.62, k, e.z * 0.5) * 165.0;
            up += 0.0007
                * near
                * smooth(0.0065, 0.0095, k)
                * (smooth(0.0, 0.55, cells(bent(flat, 0.35, 0.6)).0) - 0.5);
            up += 0.0005 * near * noise(e * 330.0);
            // The front of the brow is knobbly.
            let brow = (vec2(e.x - 0.050, e.y - 0.044) / vec2(0.050, 0.026)).length();
            up += 0.0120
                * smooth(1.0, 0.4, brow)
                * (smooth(0.0, 0.45, cells(bent(q, 0.008, 30.0) * 46.0).0) - 0.25);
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
                vec3(0.088, 0.093, 0.097),
                vec3(0.112, 0.114, 0.112),
                vec3(0.530, 0.335, 0.175),
                vec3(0.016, 0.016, 0.016),
            )
        } else {
            (
                vec3(0.225, 0.162, 0.078),
                vec3(0.405, 0.308, 0.160),
                vec3(0.575, 0.435, 0.200),
                vec3(0.024, 0.019, 0.013),
            )
        };
        let b = along(self.form().chin, s.max(0.0));
        let y = q.y + 0.010 * blot;
        let from = if gator { 0.015 } else { -0.004 };
        let mut c = side.lerp(top, smooth(from, from + 0.060, y + 0.03 * blot));
        // Pale along the lips and under the jaw.
        let fade = 0.007 * noise(q * 60.0) + 0.011 * noise(q * 140.0) + 0.009 * noise(q * 260.0);
        let rim = if gator && lip > 0.0 {
            smooth(0.036, 0.004, lip + 0.007 * blot + fade)
        } else {
            smooth(
                0.040,
                0.010,
                lip.abs() + if gator { 0.004 } else { 0.012 } * blot,
            )
        } * if gator {
            1.0 - 0.75 * smooth(0.60, 0.74, s) - 0.25 * smooth(0.74, 0.86, s)
        } else {
            smooth(0.86, 0.62, s)
        };
        let low = smooth(b + 0.125, b + 0.045, q.y + 0.010 * blot);
        let low = if gator {
            // Grey comes down over its cheeks and breaks up into flecks.
            let fleck = 0.6 * noise(q * 60.0) + 0.5 * noise(q * 140.0) + 0.3 * noise(q * 14.0);
            let grey = smooth(0.24, 0.50, s) * smooth(b + 0.040, b + 0.080, q.y);
            let under = smooth(0.004, -0.004, lip);
            low.max(smooth(0.62, 0.40, s))
                * under
                * (1.0 - smooth(-0.60, 0.50, grey - 0.45 + 0.6 * fleck))
        } else {
            low
        };
        // The plates over its upper teeth are paler and greyer.
        let pale = if gator {
            pale
        } else {
            pale.lerp(vec3(0.500, 0.396, 0.238), smooth(-0.004, 0.010, lip))
        };
        if gator {
            // The grey of its lower jaw is a warm one.
            c = c.lerp(vec3(0.165, 0.142, 0.112), 0.7 * smooth(0.0, -0.030, lip));
        }
        c = c.lerp(pale, rim.max(low) * if gator { 0.88 } else { 0.70 });
        if !gator {
            // Old water and iron stain the lower jaw orange.
            let rust = smooth(0.004, -0.012, lip) * smooth(0.92, 0.45, s) * smooth(-0.03, 0.03, s);
            let own = smooth(-0.45, 0.45, noise(q * 9.0 + 5.0) + 0.6 * noise(q * 27.0));
            c = c.lerp(vec3(0.56, 0.235, 0.040), 0.80 * rust * own);
        }
        // Dark blotches.
        let spot = smooth(0.12, 0.42, noise(q * 17.0 + 3.0) + 0.5 * noise(q * 41.0));
        let spot = if gator {
            // Torn black patches along its lips, hardly any elsewhere.
            let torn = noise(q * 21.0 + 8.0) + 0.5 * noise(q * 60.0) + 0.3 * noise(q * 130.0);
            0.92 * smooth(0.42, 0.47, torn)
                * smooth(0.075, 0.045, lip.abs())
                * smooth(0.5, 0.3, s)
                * smooth(0.002, -0.004, lip)
                + 0.22 * spot
        } else {
            0.09 * spot
        };
        c = c.lerp(dark, spot.min(1.0));
        let (crack, dot, _) = self.marks(q);
        c *= if gator {
            Vec3::splat(1.0 - 0.50 * crack)
        } else {
            // Olive dirt lies in them.
            Vec3::ONE - crack * vec3(0.76, 0.80, 0.88)
        };
        // On its grey skin they hardly show.
        let much = if gator {
            0.40 + 0.52 * rim.max(low)
        } else {
            0.92
        };
        c = c.lerp(dark, much * dot);
        if !gator {
            // Mud and old skin pepper the top of its snout and its forehead.
            let grain = noise(q * 330.0) + 0.8 * noise(q * 610.0) + 0.3 * noise(q * 60.0);
            let up = smooth(0.020, 0.062, lip + 0.016 * blot)
                * smooth(0.03, 0.12, s)
                * smooth(0.98, 0.84, s);
            c = c.lerp(
                vec3(0.070, 0.050, 0.024),
                0.72 * up * smooth(0.28, 0.54, grain),
            );
            c = c.lerp(vec3(0.52, 0.44, 0.27), 0.12 * smooth(0.25, 0.80, -grain));
        }
        if gator {
            // Dry skin: dust in the hollows, and pale scratches along it.
            let v = bent(q, 0.010, 13.0) * vec3(1.0, 1.0, 0.30);
            let line = 1.0 - smooth(0.0, 0.10, noise(v * 150.0).abs());
            let own = smooth(0.05, 0.45, noise(q * 38.0 + 4.0));
            c = c.lerp(vec3(0.235, 0.230, 0.215), 0.55 * line * own);
            c *= 1.0 + 0.12 * noise(q * 190.0) + 0.07 * noise(q * 420.0);
            // Dark lines between the flat scales round its nostrils, the pads on
            // its snout and the knobs of its brow.
            let line = |gap: f32| smooth(0.13, 0.02, gap);
            let knob = smooth(0.24, 0.14, s) * smooth(0.040, 0.065, lip);
            let brow = smooth(0.026, 0.044, self.from_eye(m).y)
                * smooth(0.115, 0.075, self.from_eye(m).length());
            let own = smooth(-0.25, 0.45, noise(q * 26.0)) * smooth(0.03, 0.06, lip);
            let seams = (knob * line(cells(bent(q, 0.010, 20.0) * 29.0).0))
                .max(brow * line(cells(bent(q, 0.006, 20.0) * 44.0).0))
                .max(0.45 * own * line(cells(bent(q, 0.010, 12.0) * vec3(38.0, 38.0, 21.0)).0));
            c *= 1.0 - 0.50 * seams;
        }
        // Its smooth back of the nose shines under the sky.
        let mut wet = if gator {
            0.44 + 0.12 * noise(q * 30.0)
                + 0.16 * smooth(0.045, 0.090, lip) * smooth(0.055, 0.075, self.from_eye(m).length())
        } else {
            0.54
        };
        // Inside the lips.
        c = c.lerp(
            vec3(0.30, 0.13, 0.095),
            smooth(0.0045, 0.0015, lip.abs())
                * if gator { 0.32 } else { 0.16 }
                * if gator {
                    smooth(0.66, 0.56, s)
                } else {
                    smooth(0.86, 0.70, s)
                },
        );
        if !gator {
            // Dark in the hollows between them.
            c = c.lerp(
                vec3(0.045, 0.026, 0.016),
                0.60 * smooth(0.0020, 0.0004, lip.abs()) * smooth(0.90, 0.70, s),
            );
        }
        if gator {
            // Yellow scales with dark skin between them under the jaw.
            let under = self.under(q);
            let plate = vec3(0.460, 0.350, 0.150).lerp(pale, 0.4 + 0.4 * noise(q * 40.0));
            let gap = smooth(0.17, 0.05, self.shield(q));
            c = c.lerp(
                plate.lerp(vec3(0.050, 0.040, 0.020), 0.88 * gap),
                0.90 * under,
            );
            // No light comes in under the flap of its ear.
            let over = q.y - along(FLAP, s) - 0.002;
            let on =
                smooth(0.735, 0.755, s) * smooth(0.965, 0.93, s) * smooth(0.0, 0.03, m.x - 0.06);
            let wide = 0.0085 - 0.0045 * smooth(0.80, 0.92, s);
            c *= 1.0 - 0.90 * on * (-(over / wide).powi(2)).exp();
            // Its nostrils are black inside.
            let n = vec2(m.x - 0.045, q.z + 0.104).length();
            c *= 1.0 - 0.93 * smooth(0.021, 0.013, n) * smooth(0.0575, 0.0530, q.y + 0.10 * n);
            // Where the grey of its snout ends, it is black in blotches.
            let own = 0.6 * blot + noise(q * 52.0);
            let band = (-((lip - 0.047) / 0.018).powi(2)).exp() * smooth(0.40, 0.16, s);
            c = c.lerp(dark, 0.85 * band * smooth(-0.35, 0.35, own));
        }
        let e = self.from_eye(m);
        if e.length() < if gator { 0.13 } else { 0.09 } {
            let k = self.slit(e) + 0.0009 * noise(e * 260.0);
            let low = smooth(0.002, -0.003, self.above(e));
            let skin = if gator {
                vec3(0.090, 0.088, 0.083)
            } else {
                vec3(0.205, 0.150, 0.084)
            };
            let fleck = smooth(
                -0.02,
                0.18,
                noise(vec3(e.x * 0.6, k, e.z) * 150.0) + 0.3 * noise(e * 60.0),
            );
            let lid = skin.lerp(dark, if gator { 0.3 } else { 0.10 } * fleck);
            c = c.lerp(lid, smooth(0.034, 0.018, k));
            // The beaded edge is pale, the lower more than the upper.
            let edge = smooth(
                0.0075 + 0.0075 * low,
                0.0050 + 0.0020 * low,
                k + 0.0022 * noise(e * 120.0),
            );
            // No beads ahead of an alligator's front corner: a dark knob.
            let edge = if gator {
                edge * smooth(0.056, 0.046, e.x)
            } else {
                edge
            };
            c = c.lerp(
                if gator {
                    vec3(0.440, 0.310, 0.165).lerp(vec3(0.520, 0.420, 0.250), low)
                } else {
                    pale * vec3(1.05, 1.0, 0.95)
                },
                edge * if gator {
                    // One row of small flat beads, with fine dark lines between.
                    let gap = cells(vec3(e.x, k * 1.4, 0.0) * 215.0).0;
                    let own = 0.75 + 0.35 * noise(e * 110.0);
                    (0.80 + 0.10 * low) * own * (0.35 + 0.65 * smooth(0.02, 0.14, gap))
                } else {
                    0.04 + 0.12 * low
                },
            );
            c *= 1.0
                - if gator { 0.75 } else { 0.45 }
                    * smooth(0.0026, 0.0010, k)
                    * smooth(-0.0060, -0.0010, k).max(0.6);
            if gator {
                // Outside the beads runs a dark brown furrow, and below the eye
                // and behind it a row of yellow plates with black cracks.
                let furrow =
                    (-((k - 0.0118 + 0.0013 * low) / (0.0060 - 0.0034 * low)).powi(2)).exp();
                c = c.lerp(
                    vec3(0.009, 0.005, 0.003),
                    (0.55 + 0.43 * (1.0 - low)) * furrow,
                );
                let ends = (low * smooth(0.054, 0.040, e.x)).max(0.40 * smooth(0.022, 0.034, -e.x));
                let plates = smooth(0.0110, 0.0130, k)
                    * smooth(0.0215, 0.0175, k + 0.003 * noise(e * 90.0))
                    * ends;
                let gap = cells(bent(q, 0.004, 40.0) * 88.0).0;
                let own = smooth(-0.35, 0.15, noise(e * 75.0));
                c = c.lerp(
                    vec3(0.420, 0.355, 0.240) * smooth(0.02, 0.15, gap),
                    (0.85 - 0.50 * low) * plates * own,
                );
                // Between the lids and the ball it is dark.
                c = c.lerp(vec3(0.020, 0.015, 0.012), smooth(0.0016, 0.0002, k));
                // In both corners lies its third lid, folded back: smooth, wet,
                // blue-grey skin that closes over the eye from ahead.
                let third = smooth(0.0004, -0.0010, k) * smooth(1.00, 1.16, self.oval(e));
                let tone = vec3(0.036, 0.038, 0.039) * (1.0 + 0.22 * noise(e * 60.0));
                let deep = smooth(-0.0060, -0.0005, k);
                let tone = tone * (1.0 - 0.55 * deep);
                c = c.lerp(tone, 0.95 * third);
                c *= 1.0 - 0.80 * smooth(1.12, 1.00, self.oval(e)) * smooth(0.0016, 0.0002, k);
                // Tan plates in the strip that runs back under the flap of the ear.
                let line = e.y + 0.008 - 0.44 * (e.x + 0.046);
                let strip = (-(line / 0.0070).powi(2)).exp()
                    * smooth(-0.034, -0.044, e.x)
                    * smooth(-0.122, -0.085, e.x + 0.010 * noise(e * 80.0));
                let gap = cells(bent(q, 0.004, 40.0) * 75.0).0;
                c = c.lerp(
                    vec3(0.190, 0.155, 0.110) * (0.25 + 0.75 * smooth(0.02, 0.16, gap)),
                    0.80 * strip,
                );
                let fold = self.fold(e);
                c *= 1.0 - 0.8 * smooth(0.35, 0.8, fold);
            } else {
                // So is the slit behind the corner.
                let back = -e.x - 0.029;
                let line = (e.y + 0.0005 + 0.295 * back).abs();
                let on = smooth(-0.002, 0.004, back) * smooth(0.080, 0.045, back);
                c *= 1.0 - 0.85 * on * smooth(0.0040, 0.0012, line);
                let corner = smooth(0.020, 0.034, e.x.abs()) * smooth(0.0030, -0.0005, k);
                c = c.lerp(vec3(0.145, 0.060, 0.034), 0.75 * corner);
                // Olive dirt lies in the groove under the pale lower lid.
                let under =
                    (-((k - 0.0130) / 0.0050).powi(2)).exp() * smooth(0.0, -0.006, self.above(e));
                c = c.lerp(vec3(0.050, 0.032, 0.012), 0.92 * under);
                // And in the crease round the hood of the upper one.
                let round = vec2(
                    e.x / if e.x > 0.0 { 0.0660 } else { 0.0370 },
                    (e.y + 0.10 * e.x) / 0.0310,
                );
                let x = (round.length() - 1.0) * 0.030 / 0.0022 + 0.9 * noise(e * 48.0);
                let part = smooth(0.0, 0.006, self.above(e)) * smooth(0.0, 0.010, e.z);
                c = c.lerp(vec3(0.060, 0.038, 0.017), 0.80 * part * (-x * x).exp());
            }
            wet += if gator {
                0.12 * smooth(0.0010, -0.0015, k)
            } else {
                0.6 * smooth(0.0050, 0.0015, k)
            };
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

    /// How much of a tooth's length stands clear of the lip.
    fn bare(self) -> f32 {
        if self == Self::Crocodile { 1.32 } else { 1.12 }
    }

    /// Its teeth that show: the root on the line of the lips, the tip, and how
    /// thick the root is, on the left side.
    #[must_use]
    pub fn teeth(self) -> Vec<(Vec3, Vec3, f32)> {
        let f = self.form();
        let mut all = Vec::new();
        for (k, &[s, long, from]) in f.teeth.iter().enumerate() {
            let own = |o: f32| hash(vec3(k as f32, o, 3.0)) - 0.5;
            let (up, low) = self.lips(s);
            let y = if from > 0.0 { up } else { low };
            // Out to where the skin is, at a height.
            let skin = |y: f32| {
                let mut x = along(f.wide, s) * 1.15;
                for _ in 0..60 {
                    let d = self.head(vec3(x, y, -s));
                    if d < 0.0005 {
                        break;
                    }
                    x -= d.max(0.0004) * 0.7;
                }
                x
            };
            let thick = if self == Self::Crocodile {
                0.25 * long + 0.0074
            } else {
                0.26 * long + 0.0040 + 0.0025 * smooth(0.40, 0.48, s)
            };
            // Its root is inside the gum. It comes out from under the edge of
            // the lip and lies on the skin across from it.
            let root = skin(y + from * 0.012).min(skin(y + from * 0.005)) - thick - 0.0045;
            let root = vec3(root, y + from * 0.012, -s);
            let end = y - from * (self.bare() * long + 0.002);
            let tip = vec3(
                skin(end).max(root.x) + (0.45 + 0.3 * own(1.0)) * thick,
                end,
                root.z + (0.10 + 0.25 * own(2.0)) * long,
            );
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

/// The middles of the plates on the cheek and jaws of one Nile crocodile, seen
/// from its side in a photograph: ahead and up, one head long.
const PLATES: [[f32; 2]; 394] = [
    [-0.959, 0.190],
    [-1.006, 0.188],
    [-1.083, 0.184],
    [-0.946, 0.155],
    [-1.062, 0.130],
    [-1.034, 0.130],
    [-1.018, 0.123],
    [-1.038, 0.104],
    [-0.978, 0.114],
    [-1.058, 0.105],
    [-1.008, 0.104],
    [-0.962, 0.097],
    [-1.080, 0.081],
    [-0.901, 0.085],
    [-0.876, 0.084],
    [-0.848, 0.084],
    [-0.991, 0.077],
    [-0.735, 0.082],
    [-0.950, 0.075],
    [-1.051, 0.071],
    [-0.921, 0.076],
    [-0.757, 0.080],
    [-1.031, 0.071],
    [-0.630, 0.076],
    [-0.649, 0.068],
    [-0.705, 0.072],
    [-1.080, 0.060],
    [-0.593, 0.075],
    [-0.972, 0.064],
    [-0.998, 0.061],
    [-0.573, 0.072],
    [-0.857, 0.064],
    [-0.772, 0.062],
    [-0.949, 0.056],
    [-0.750, 0.061],
    [-0.804, 0.060],
    [-0.896, 0.057],
    [-0.912, 0.054],
    [-1.027, 0.050],
    [-0.601, 0.052],
    [-0.677, 0.057],
    [-0.981, 0.044],
    [-1.067, 0.038],
    [-0.627, 0.051],
    [-0.997, 0.038],
    [-0.455, 0.054],
    [-0.703, 0.044],
    [-0.477, 0.049],
    [-0.433, 0.049],
    [-0.520, 0.046],
    [-0.781, 0.040],
    [-1.016, 0.026],
    [-0.817, 0.038],
    [-0.853, 0.034],
    [-0.932, 0.032],
    [-0.652, 0.036],
    [-0.745, 0.033],
    [-0.874, 0.029],
    [-0.997, 0.022],
    [-1.037, 0.019],
    [-0.393, 0.038],
    [-0.730, 0.029],
    [-0.686, 0.030],
    [-0.360, 0.038],
    [-0.567, 0.032],
    [-0.901, 0.021],
    [-1.054, 0.012],
    [-0.956, 0.012],
    [-0.238, 0.031],
    [-0.808, 0.013],
    [-0.717, 0.014],
    [-0.504, 0.020],
    [-0.623, 0.016],
    [-0.782, 0.012],
    [-0.322, 0.024],
    [-0.672, 0.014],
    [-0.139, 0.029],
    [-0.868, 0.007],
    [-0.270, 0.023],
    [-0.650, 0.012],
    [-0.597, 0.013],
    [-0.845, 0.005],
    [-0.532, 0.012],
    [-0.932, 0.000],
    [-0.977, -0.002],
    [-0.458, 0.012],
    [-0.092, 0.025],
    [-0.702, 0.005],
    [-0.822, 0.001],
    [-1.008, -0.006],
    [-0.892, -0.002],
    [-0.198, 0.017],
    [-0.757, 0.001],
    [-1.027, -0.009],
    [-0.476, 0.007],
    [-0.168, 0.017],
    [-0.501, 0.003],
    [-0.031, 0.022],
    [-1.078, -0.014],
    [-1.046, -0.013],
    [-0.669, -0.001],
    [-0.568, 0.001],
    [-0.373, 0.006],
    [-0.865, -0.009],
    [-0.410, 0.002],
    [-0.810, -0.009],
    [-0.839, -0.013],
    [-0.745, -0.011],
    [-0.790, -0.013],
    [-0.954, -0.018],
    [-0.700, -0.013],
    [-0.684, -0.013],
    [-0.631, -0.014],
    [-0.897, -0.020],
    [-0.299, -0.004],
    [-0.775, -0.018],
    [-0.880, -0.023],
    [-0.587, -0.020],
    [-0.524, -0.017],
    [-0.814, -0.026],
    [-0.185, -0.008],
    [-0.442, -0.019],
    [-0.101, -0.007],
    [-0.745, -0.028],
    [-0.835, -0.030],
    [-1.006, -0.037],
    [-0.666, -0.027],
    [-0.246, -0.016],
    [-0.490, -0.024],
    [-1.022, -0.041],
    [-0.274, -0.018],
    [-0.716, -0.032],
    [-0.768, -0.033],
    [-0.785, -0.033],
    [-0.329, -0.022],
    [-0.955, -0.041],
    [-0.040, -0.013],
    [-1.052, -0.049],
    [-0.979, -0.047],
    [-0.163, -0.023],
    [-0.919, -0.045],
    [-0.701, -0.040],
    [-0.535, -0.042],
    [-0.609, -0.041],
    [-0.734, -0.044],
    [-0.876, -0.049],
    [-0.638, -0.043],
    [-0.128, -0.027],
    [-0.404, -0.038],
    [-1.067, -0.059],
    [-0.655, -0.048],
    [-0.459, -0.042],
    [-0.812, -0.052],
    [-0.946, -0.058],
    [-0.571, -0.048],
    [-0.685, -0.051],
    [-0.966, -0.060],
    [-0.992, -0.061],
    [-0.197, -0.046],
    [-0.764, -0.055],
    [-0.837, -0.057],
    [-1.009, -0.065],
    [-0.436, -0.048],
    [-0.022, -0.034],
    [-0.254, -0.043],
    [-0.478, -0.052],
    [-0.093, -0.041],
    [-0.171, -0.054],
    [-0.924, -0.067],
    [-0.716, -0.063],
    [-0.335, -0.052],
    [-1.031, -0.074],
    [-0.674, -0.063],
    [-0.821, -0.067],
    [-0.289, -0.053],
    [-0.599, -0.065],
    [-0.803, -0.070],
    [-0.220, -0.054],
    [-0.885, -0.075],
    [-1.051, -0.082],
    [-0.626, -0.074],
    [-0.371, -0.062],
    [-0.463, -0.065],
    [-0.496, -0.067],
    [-0.970, -0.081],
    [-0.520, -0.069],
    [-1.076, -0.087],
    [-0.660, -0.073],
    [-0.132, -0.057],
    [-0.780, -0.077],
    [-0.558, -0.072],
    [-0.580, -0.073],
    [-0.932, -0.083],
    [-0.095, -0.067],
    [-0.745, -0.079],
    [-0.913, -0.083],
    [-0.402, -0.070],
    [-0.833, -0.082],
    [-0.233, -0.066],
    [-0.984, -0.090],
    [-0.690, -0.082],
    [-0.250, -0.070],
    [-0.596, -0.080],
    [-0.860, -0.087],
    [-0.206, -0.069],
    [-0.541, -0.082],
    [-0.038, -0.066],
    [-0.882, -0.092],
    [-1.006, -0.099],
    [-0.427, -0.082],
    [-0.810, -0.092],
    [-0.069, -0.070],
    [-0.479, -0.085],
    [-0.282, -0.081],
    [-0.130, -0.078],
    [-0.165, -0.081],
    [-0.233, -0.084],
    [-0.401, -0.099],
    [-0.922, -0.104],
    [-0.681, -0.098],
    [-0.959, -0.107],
    [-0.266, -0.088],
    [-0.519, -0.096],
    [-0.708, -0.101],
    [-0.317, -0.090],
    [-1.026, -0.113],
    [-0.054, -0.083],
    [-0.727, -0.105],
    [-0.648, -0.103],
    [-0.765, -0.106],
    [-0.619, -0.103],
    [-0.208, -0.092],
    [-1.049, -0.119],
    [-0.337, -0.097],
    [-0.152, -0.092],
    [-0.584, -0.108],
    [-0.787, -0.114],
    [-0.368, -0.103],
    [-0.971, -0.122],
    [-0.566, -0.111],
    [-0.492, -0.110],
    [-0.084, -0.096],
    [-0.546, -0.113],
    [-0.849, -0.122],
    [-1.075, -0.131],
    [-0.299, -0.107],
    [-0.811, -0.121],
    [-0.946, -0.127],
    [-0.137, -0.102],
    [-0.114, -0.102],
    [-0.177, -0.105],
    [-0.993, -0.131],
    [-0.742, -0.123],
    [-0.269, -0.110],
    [-0.454, -0.116],
    [-0.895, -0.128],
    [-0.607, -0.121],
    [-0.347, -0.114],
    [-0.707, -0.125],
    [-0.677, -0.124],
    [-0.647, -0.124],
    [-0.214, -0.112],
    [-0.631, -0.125],
    [-0.239, -0.115],
    [-1.026, -0.140],
    [-0.926, -0.137],
    [-0.766, -0.134],
    [-0.572, -0.130],
    [-0.520, -0.131],
    [-0.275, -0.127],
    [-0.538, -0.136],
    [-1.046, -0.152],
    [-0.612, -0.138],
    [-0.644, -0.140],
    [-0.446, -0.134],
    [-0.349, -0.132],
    [-0.809, -0.146],
    [-0.959, -0.152],
    [-1.074, -0.157],
    [-0.937, -0.152],
    [-0.872, -0.151],
    [-0.465, -0.141],
    [-0.259, -0.135],
    [-0.990, -0.158],
    [-0.320, -0.138],
    [-0.775, -0.154],
    [-0.481, -0.151],
    [-0.557, -0.147],
    [-0.841, -0.154],
    [-0.574, -0.148],
    [-1.022, -0.163],
    [-0.912, -0.159],
    [-0.513, -0.149],
    [-0.294, -0.143],
    [-0.721, -0.155],
    [-0.396, -0.146],
    [-0.656, -0.155],
    [-0.367, -0.149],
    [-0.165, -0.141],
    [-0.201, -0.144],
    [-0.418, -0.152],
    [-0.685, -0.160],
    [-0.454, -0.156],
    [-0.782, -0.174],
    [-1.044, -0.179],
    [-0.543, -0.164],
    [-0.559, -0.165],
    [-0.595, -0.166],
    [-0.808, -0.172],
    [-0.240, -0.158],
    [-0.926, -0.178],
    [-0.902, -0.177],
    [-0.315, -0.161],
    [-0.858, -0.177],
    [-0.950, -0.182],
    [-0.333, -0.165],
    [-0.638, -0.174],
    [-1.018, -0.187],
    [-0.468, -0.172],
    [-1.062, -0.190],
    [-0.442, -0.171],
    [-0.981, -0.187],
    [-0.366, -0.170],
    [-0.511, -0.175],
    [-0.744, -0.190],
    [-0.671, -0.180],
    [-0.703, -0.182],
    [-0.419, -0.179],
    [-0.865, -0.192],
    [-1.040, -0.200],
    [-0.455, -0.185],
    [-0.893, -0.197],
    [-0.922, -0.202],
    [-0.543, -0.194],
    [-0.945, -0.210],
    [-0.474, -0.206],
    [-0.676, -0.200],
    [-1.012, -0.211],
    [-0.384, -0.193],
    [-0.851, -0.206],
    [-0.834, -0.207],
    [-0.983, -0.213],
    [-0.598, -0.202],
    [-0.717, -0.205],
    [-0.816, -0.208],
    [-0.647, -0.204],
    [-0.772, -0.207],
    [-0.571, -0.205],
    [-1.049, -0.220],
    [-1.073, -0.223],
    [-0.621, -0.209],
    [-0.872, -0.215],
    [-0.494, -0.206],
    [-0.698, -0.213],
    [-0.792, -0.217],
    [-0.551, -0.212],
    [-0.901, -0.223],
    [-0.855, -0.225],
    [-1.010, -0.240],
    [-0.740, -0.223],
    [-0.815, -0.225],
    [-0.603, -0.220],
    [-0.674, -0.222],
    [-0.653, -0.224],
    [-0.940, -0.233],
    [-0.966, -0.236],
    [-0.867, -0.235],
    [-0.988, -0.240],
    [-1.072, -0.247],
    [-0.837, -0.238],
    [-1.023, -0.255],
    [-1.046, -0.248],
    [-0.821, -0.247],
    [-0.909, -0.252],
    [-0.858, -0.253],
    [-0.945, -0.256],
    [-0.969, -0.259],
    [-0.792, -0.254],
    [-0.994, -0.262],
    [-0.731, -0.255],
    [-0.751, -0.257],
    [-0.704, -0.257],
    [-0.875, -0.262],
    [-0.837, -0.263],
    [-0.898, -0.265],
    [-1.048, -0.272],
    [-1.071, -0.273],
    [-1.002, -0.277],
    [-0.872, -0.280],
    [-0.766, -0.281],
    [-0.804, -0.282],
    [-0.911, -0.286],
    [-0.959, -0.288],
    [-0.839, -0.288],
];

/// How far a place on the side of a crocodile's head is from the nearest crack
/// between its plates, in heads; every corner is rounded off. Where the
/// photograph shows none, plates of the same size go on.
fn plates(p: Vec2) -> f32 {
    const CELL: f32 = 0.030;
    const WIDE: i32 = 48;
    const HIGH: i32 = 40;
    static MIDDLES: OnceLock<Vec<Vec<Vec2>>> = OnceLock::new();
    let slot = |p: Vec2| {
        let c = ((p + vec2(1.30, 0.80)) / CELL).floor();
        (c.x as i32, c.y as i32)
    };
    let map = MIDDLES.get_or_init(|| {
        let mut all: Vec<Vec2> = PLATES.iter().map(|&p| p.into()).collect();
        for i in -45..4 {
            for j in -28..14 {
                let id = vec3(i as f32, j as f32, 3.0);
                let own = vec2(hash(id), hash(id + 13.1)) - 0.5;
                let at = vec2(i as f32 + 0.5 * (j & 1) as f32, 0.9 * j as f32) + 0.55 * own;
                let at = at * 0.029;
                if all.iter().all(|o| o.distance(at) > 0.027) {
                    all.push(at);
                }
            }
        }
        let mut map = vec![Vec::new(); (WIDE * HIGH) as usize];
        for p in all {
            let (x, y) = slot(p);
            if (0..WIDE).contains(&x) && (0..HIGH).contains(&y) {
                map[(y * WIDE + x) as usize].push(p);
            }
        }
        map
    });
    let (x, y) = slot(p);
    let mut near = [Vec2::splat(9.0); 24];
    let mut count = 0;
    for j in (y - 2).max(0)..=(y + 2).min(HIGH - 1) {
        for i in (x - 2).max(0)..=(x + 2).min(WIDE - 1) {
            for &m in &map[(j * WIDE + i) as usize] {
                if count < near.len() && m.distance_squared(p) < 0.0036 {
                    near[count] = m;
                    count += 1;
                }
            }
        }
    }
    let near = &near[..count];
    let Some(&own) = near
        .iter()
        .min_by(|a, b| a.distance_squared(p).total_cmp(&b.distance_squared(p)))
    else {
        return 0.03;
    };
    let mut edge = 0.03f32;
    for &m in near {
        let way = m - own;
        if way.length_squared() > 1e-7 {
            edge = join(edge, (0.5 * (own + m) - p).dot(way.normalize()), 0.0030);
        }
    }
    edge.max(0.0)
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
            (Stance::Lying, Croc::Crocodile) => 0.254,
            (Stance::Lying, Croc::Alligator) => 0.282,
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
        // Every length below is of its head, as the photographs gave them; how
        // thick that makes it comes from the tape. 5092 alligators' tails and
        // 462 chests (https://doi.org/10.1038/s41598-024-56798-5) go with a
        // tail of 65 cm round at 3.07 m. No girths of grown Nile crocodiles
        // were found: they are an alligator's of that length made stouter
        // until it weighs what 3.7 m of crocodile weigh (Graham 1968: 202 kg
        // at 3.66 m on average).
        let rear = smooth(3.15, 3.70, s);
        let stout = match self.who {
            Croc::Crocodile => 1.0 + 0.11 * smooth(1.00, 1.60, s) + 0.11 * rear,
            Croc::Alligator => 1.0 + 0.07 * rear,
        };
        let w = along(&GIRTH, s) * broad * stout;
        // Its flat head is held higher, and the nape goes up to it.
        let nape = match self.who {
            Croc::Crocodile => 0.066 * smooth(1.80, 1.15, s),
            Croc::Alligator => 0.068 * smooth(1.75, 1.10, s),
        };
        let (w, top, low) = match self.stance {
            // It spreads where it lies.
            Stance::Lying => (
                w * (1.0 + 0.10 * smooth(1.5, 2.1, s) * smooth(3.4, 2.9, s)),
                along(&BACK_LOW, s) + nape,
                // Its end is hidden inside the head.
                along(&BELLY_LOW, s) + 0.060 * smooth(1.08, 0.94, s),
            ),
            Stance::High => (
                w * 0.94,
                along(&BACK_HIGH, s) + nape * 0.4,
                along(&BELLY_HIGH, s),
            ),
        };
        // Lying, it grows upwards only.
        let deep = (top - low) * stout;
        match self.stance {
            Stance::Lying => (w, low + deep, low),
            Stance::High => {
                let middle = 0.5 * (top + low);
                (w, middle + 0.5 * deep, middle - 0.5 * deep)
            }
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
                [0.450, 0.150, -0.27 - 0.6 * own],
                [0.560, 0.066, -0.03 + own],
                [0.615, 0.034, 0.07 + own],
                [0.700, 0.008, 0.19 + 1.4 * own],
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
                    flush: false,
                },
            ));
        };
        // As thick beside the head as on five photographs of both kinds.
        let r: [f32; 4] = if front {
            [0.140, 0.112, 0.076, 0.056]
        } else {
            [0.180, 0.142, 0.086, 0.064]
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
            let thick = if front { 0.0330 } else { 0.0385 };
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
                    if gator { 0.042 } else { 0.046 } * (0.70 + 0.5 * own) * (0.55 + 0.45 * edge);
                let flat = 0.009 * smooth(0.0, 0.10, f.min(1.0 - f)) * smooth(1.0, 0.92, v);
                p.up += (tall * keel * (0.20 + 0.80 * peak) + flat) * smooth(1.60, 1.76, s);
                p.seam = seam(v, 0.09).max(seam(f, 0.07));
                p.own = own;
            } else if !gator && own_flank(k, c, at.x) && x < w * 0.99 {
                // Lone oval bumps on its flanks, each amid small scales.
                let (a, b) = ((v - 0.5) / 0.42, (f - 0.5) / 0.36);
                let r = a * a + b * b;
                if r < 1.0 {
                    let on = smooth(1.70, 1.95, s) * smooth(3.5, 3.2, s);
                    p.up += 0.026 * (1.0 - r).sqrt() * on;
                    p.own = hash(vec3(k, c, 3.0 * at.x.signum()));
                }
            }
        }
        // The shields of the neck: four great ones and one more on each side,
        // and a row of small ones right behind the head.
        let mut shield = |cs: f32, cx: f32, rs: f32, rx: f32, tall: f32| {
            let (a, b) = ((s - cs) / rs, (x - cx) / rx);
            let r = (a.abs().powi(3) + b.abs().powi(3)).cbrt();
            if r < 1.15 {
                let keel = if gator {
                    (1.0 - (b.abs() / 0.55).min(1.0)).powf(1.5) * smooth(-1.0, 0.7, a)
                } else {
                    // A crocodile's are round knobs.
                    (1.0 - 0.8 * a * a - b * b).max(0.0).sqrt() * smooth(-1.4, 0.2, a)
                };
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
        let small = if gator { 0.020 } else { 0.034 };
        let at = if gator { 1.125 } else { 1.075 };
        shield(at, 0.045, 0.030, 0.026, small);
        shield(at + 0.010, 0.110, 0.030, 0.026, small);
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
        let ends = (0.86 - s).max(s - TAIL) * 0.8;
        if sum < 1e-6 {
            return ends.max(-w.min(h));
        }
        let f = sum.powf(1.0 / n);
        let k = f.powf(1.0 - n);
        let g = vec2(v.x.powf(n - 1.0) / w, v.y.powf(n - 1.0) / h) * k;
        let d = (f - 1.0) / g.length().max(1.0 / w.max(h));
        d.max(ends)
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
        if !on_leg && at.s > 1.02 && up < 0.22 && at.x.abs() < w * 0.93 {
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
            let (gap, own) = cells(bent(q, 0.006, 9.0) * 20.0);
            return (smooth(0.0, 0.42, gap), 0.5 * smooth(0.13, 0.02, gap), own);
        }
        // Oval pads in slanting rows round its neck and flanks.
        let mid = b + (t - b) * 0.42;
        let turn = ((at.y - mid) / (t - mid)).atan2(at.x.abs() / w);
        let q = bent(q, 0.005, 9.0) - q;
        let v = vec2(at.s + q.z, turn * 0.27 + q.y + 0.25 * (at.s - 1.0));
        let laid = |wide: f32| {
            let (gap, own) = tiles(v / vec2(wide * 1.18, wide * 0.92), at.x < 0.0);
            let round = if self.who == Croc::Crocodile {
                0.46
            } else {
                0.30
            };
            (smooth(-0.10, round, gap), smooth(0.13, 0.02, gap), own)
        };
        // A crocodile's neck has smaller ones than its flanks.
        let neck = if self.who == Croc::Crocodile {
            smooth(1.62, 1.46, at.s)
        } else {
            0.0
        };
        if neck <= 0.0 {
            return laid(0.045);
        }
        let small = laid(0.031);
        if neck >= 1.0 {
            return small;
        }
        let large = laid(0.045);
        let mix = |a: f32, b: f32| a + (b - a) * neck;
        (
            mix(large.0, small.0),
            mix(large.1, small.1),
            if neck > 0.5 { small.2 } else { large.2 },
        )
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
                vec3(0.150, 0.124, 0.074),
                vec3(0.250, 0.205, 0.120),
                vec3(0.47, 0.40, 0.23),
                vec3(0.022, 0.020, 0.013),
            )
        };
        // The neck of a Nile crocodile is as golden as its cheeks.
        let gold = if gator { 0.0 } else { smooth(1.65, 1.10, at.s) };
        let back = back.lerp(vec3(0.330, 0.245, 0.130), gold);
        let flank = flank.lerp(vec3(0.480, 0.375, 0.185), gold);
        // Up on the body, 0 the belly and 1 the ridge.
        let on_head = if gator {
            smooth(1.02, 0.96, at.s)
        } else if q.z > -1.20 {
            1.0 - self.who.neck(q)
        } else {
            0.0
        };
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
        let (_, seam, own) = if on_head < 1.0 {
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
        let much = if gator { 0.35 } else { 0.68 };
        c = c.lerp(
            dark,
            much * (1.0 - 0.75 * gold)
                * smooth(0.08, 0.45, spot)
                * smooth(0.16, 0.36, up)
                * (1.0 - 0.6 * on_head),
        );
        if !gator && at.s < 1.5 {
            // The stain runs on over its throat.
            let own = smooth(-0.5, 0.4, noise(g * 7.0 + 2.0) + 0.5 * own);
            c = c.lerp(
                vec3(0.42, 0.190, 0.055),
                0.55 * own * smooth(-0.07, -0.16, q.y) * smooth(1.5, 1.05, at.s),
            );
        }
        // Dirt in the seams, keels rubbed pale.
        c *= 1.0 - if gator { 0.55 } else { 0.78 } * seam;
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
        if q.z > -0.99 && (self.who == Croc::Alligator || self.who.neck(q) < 0.5) {
            return h * self.who.relief(q) + 0.000_10 * noise(p * 700.0);
        }
        let fine = -0.0002 * smooth(0.10, 0.0, cells(g * 120.0).0);
        // Horn grows in ridges.
        let rough = if self.who == Croc::Crocodile {
            0.35 + 0.65 * smooth(-1.2, -1.7, q.z)
        } else {
            1.0
        };
        let horn = noise(g * vec3(130.0, 60.0, 40.0)) + 0.8 * noise(g * 210.0);
        fine + 0.0005 * rough * horn
    }

    /// Distance to the skin, in metres.
    #[must_use]
    pub fn far(&self, p: Vec3) -> f32 {
        let h = self.long();
        let at = self.spot(p);
        let mut d = self.trunk(at) * h;
        let legs = self.legs.far(p);
        d = join(d, legs, 0.055 * h);
        if d.abs() < 0.10 * h * 2.0 && at.s > 1.02 {
            let (w, t, b) = self.girth(at.s);
            let top = smooth(0.40, 0.72, (at.y - b) / (t - b));
            if top > 0.0 && legs > -0.02 {
                d -= self.plate(at, w).up * h * top * smooth(1.02, 1.10, at.s);
            }
            d = join(d, self.crest(at) * h, 0.014 * h);
        }
        let q = self.to_head(p);
        if q.z > -1.12 {
            // The jaws end in a fold before the neck.
            let head = self.who.head(q) * h;
            let neck = smooth(-1.10, -0.98, q.z);
            d = join(
                d,
                head + (1.0 - neck) * 0.06 * h,
                if self.who == Croc::Crocodile {
                    0.012 + 0.034 * smooth(-0.78, -0.98, q.z)
                } else {
                    0.012 + 0.05 * (1.0 - neck)
                } * h,
            );
        }
        let near = q.z > -1.20;
        let on = if near { self.who.neck(q) } else { 1.0 };
        if on > 0.0 && d.abs() < 0.02 && at.s > 0.78 {
            let tall = if self.who == Croc::Crocodile {
                0.0052 + 0.0038 * smooth(2.0, 1.5, at.s)
            } else {
                0.0052
            };
            d -= tall * h * self.scale(p, at).0 * on;
        }
        if self.who == Croc::Crocodile && near && d.abs() < 0.03 {
            d -= self.who.cheek(q) * h * smooth(0.05, 0.10, q.x.abs());
            // The skin folds where the jaws end and the neck begins.
            let line = self.who.behind(q);
            let on = smooth(-0.24, -0.17, q.y) * smooth(0.04, -0.06, q.y);
            d += 0.0085 * h * on * (-(line / 0.007).powi(2)).exp();
            d -= 0.0050 * h * on * (-((line + 0.024) / 0.018).powi(2)).exp();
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
