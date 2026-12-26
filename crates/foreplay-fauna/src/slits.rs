//! The opening between the lids of those whose heads are grown another way than the rest:
//! elephant, hippopotamus, crocodile and alligator. Their lids lie in the shape of the head
//! itself; here they are measured there, so that they can [shut](Plan::with_lids).

use crate::Plan;
use crate::coat::smooth;
use crate::croc::Croc;
use crate::jaws::{ALONG, Apart};
use crate::sight::{Beside, CROC, DRAWN, HEAVY, MAMMAL, Thick};
use bevy_math::{Quat, Vec3, vec2, vec3};

/// To here from the middle of the ball, in its radii, the corners of the slit may lie.
pub(crate) const REACHES: f32 = 2.2;

/// Beside the slit the lid is measured, in radii of the ball; it lies at least so far out.
const EDGE: f32 = 0.18;
const DEEP: f32 = 0.40;

/// Over so many steps beside a corner the skin still goes with the lids.
const BESIDE: f32 = 6.0;

/// One of those heads.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Own {
    Elephant,
    Hippo,
    Croc(Croc),
}

impl Own {
    pub(crate) fn of(plan: &Plan) -> Option<Self> {
        match plan.name {
            "elephant" => Some(Self::Elephant),
            "hippopotamus" => Some(Self::Hippo),
            _ => crate::croc_body::who(plan).map(Self::Croc),
        }
    }

    /// How its lids share the way to each other, and how thick they lie.
    pub(crate) fn lids(self) -> ([f32; 2], Thick) {
        match self {
            Self::Croc(_) => (CROC, DRAWN),
            _ => (MAMMAL, HEAVY),
        }
    }

    /// How far the slit falls towards the nose.
    fn slope(self) -> f32 {
        match self {
            Self::Elephant => 0.24,
            Self::Hippo => 0.32,
            Self::Croc(Croc::Crocodile) => 0.149,
            Self::Croc(Croc::Alligator) => 0.0,
        }
    }

    /// A place in the space of its head, from the middle of the ball: towards the nose, up,
    /// and out.
    fn from_eye(self, m: Vec3) -> Vec3 {
        match self {
            Self::Elephant => crate::elephant::from_eye(m),
            Self::Hippo => crate::hippo::from_eye(m),
            Self::Croc(who) => who.from_eye(m),
        }
    }

    fn slit(self, e: Vec3) -> f32 {
        match self {
            Self::Elephant => crate::elephant::slit(e),
            Self::Hippo => crate::hippo::slit(e),
            Self::Croc(who) => who.slit(e),
        }
    }

    /// Lids whose corners lie far further in than their middle slide past each other there if
    /// they are measured as turns about the ball: measured as if they lay in one plane, so far
    /// out in radii of the ball, they go as far as they are apart.
    pub(crate) fn flat(self) -> Option<f32> {
        (self == Self::Elephant).then_some(0.92)
    }

    fn ball(self) -> f32 {
        match self {
            Self::Elephant => crate::elephant::BALL,
            Self::Hippo => crate::hippo::BALL,
            Self::Croc(_) => crate::croc::BALL,
        }
    }

    /// Towards the nose along the slit, up across it, and out, on the standing animal.
    pub(crate) fn axes(self, side: f32) -> [Vec3; 3] {
        let hangs = Quat::from_rotation_x(if self == Self::Hippo { crate::hippo::HANG } else { 0.0 });
        let zero = self.from_eye(Vec3::ZERO);
        // The three rows of the turn into the space of the eye, whose scale does not matter.
        let rows = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| self.from_eye(a) - zero);
        let row = |k: usize| vec3(rows[0][k], rows[1][k], rows[2][k]).normalize();
        let (fore, up, out) = (row(0), row(1), row(2));
        let slope = self.slope();
        let put = |v: Vec3| hangs * (v.normalize() * vec3(side, 1.0, 1.0));
        [put(fore - up * slope), put(up + fore * slope), put(out)]
    }

    /// A place `x` along the slit and `y` across it, in radii of the ball.
    fn at(self, x: f32, y: f32) -> Vec3 {
        let nose = vec2(1.0, -self.slope()).normalize();
        ((nose * x + nose.perp() * y) * self.ball()).extend(0.0)
    }

    /// How far outside the opening of its lids such a place lies, in radii of the ball.
    pub(crate) fn beside(self, x: f32, y: f32) -> f32 {
        let e = self.at(x, y);
        // The lids of a hippopotamus are turned outwards.
        let rim = if self == Self::Hippo { crate::hippo::rim(e) } else { 0.0 };
        (self.slit(e) - rim) / self.ball()
    }

    /// How much such a place belongs to the flesh between the lids, which sinks in with the
    /// ball.
    pub(crate) fn within(self, x: f32, y: f32) -> f32 {
        within(self.slit(self.at(x, y)) / self.ball())
    }

    /// How far the skin of the standing animal is, inside less than 0.
    fn far(self, p: Vec3) -> f32 {
        match self {
            Self::Elephant => crate::elephant::hide().far(p),
            Self::Hippo => crate::hippo::hide().far(p),
            Self::Croc(who) => crate::croc_body::hide(who).far(p),
        }
    }

    /// How far apart its lids are, from the outer corner to the inner one.
    pub(crate) fn apart(self, plan: &Plan) -> Apart {
        let [nose, up, out] = self.axes(1.0);
        let (eye, ball) = (plan.eyes[0] / plan.skin.size, plan.eye_radius / plan.skin.size);
        match self.flat() {
            Some(flat) => apart(&|x, y| self.beside(x, y), &|d| d.z - flat),
            None => apart(&|x, y| self.beside(x, y), &|d| self.far(eye + (nose * d.x + up * d.y + out * d.z) * ball)),
        }
    }
}

/// How much of a place so far beside the slit is flesh between the lids.
pub(crate) fn within(beside: f32) -> f32 {
    smooth(-0.06, -0.28, beside)
}

/// How far apart the lids of a head are that lie in its own shape, from the outer corner to
/// the inner one: `beside` as in [`Beside`], and `far` how far the skin is from a place, inside
/// less than 0. Both count from the middle of the ball in its radii.
pub(crate) fn apart(beside: Beside, far: &dyn Fn(Vec3) -> f32) -> Apart {
    // How far the edge of a lid lies out before the middle of the ball.
    let deep = |x: f32, y: f32| (0..=80).map(|k| 2.0 - k as f32 / 40.0).find(|&z| far(vec3(x, y, z)) < 0.0).unwrap_or(0.0).max(DEEP);
    let mut apart = [[f32::NAN; 2]; ALONG];
    for (i, at) in apart.iter_mut().enumerate() {
        let x = (2.0 * i as f32 / (ALONG - 1) as f32 - 1.0) * REACHES;
        let open = (-90..=90).map(|k| k as f32 / 60.0).filter(|&y| beside(x, y) < 0.0);
        let [low, high] = open.fold([f32::MAX, f32::MIN], |[a, b], y| [a.min(y), b.max(y)]);
        if low < high {
            *at = [(low, low - EDGE), (high, high + EDGE)].map(|(y, over)| f32::atan2(y, deep(x, over)));
        }
    }
    // Beyond the corners they lie on each other.
    let is = |i: &usize| !apart[*i][0].is_nan();
    let ends = [(0..ALONG).find(is), (0..ALONG).rev().find(is)].map(Option::unwrap_or_default);
    let shut = ends.map(|i| 0.5 * (apart[i][0] + apart[i][1]));
    // The skin beside the corners goes along with them, less and less.
    let last = ends.map(|i| 0.5 * (apart[i][1] - apart[i][0]));
    for (i, at) in apart.iter_mut().enumerate() {
        for (k, by) in [ends[0].saturating_sub(i), i.saturating_sub(ends[1])].into_iter().enumerate().filter(|(_, by)| *by > 0) {
            let half = last[k] * (1.0 - by as f32 / BESIDE).max(0.0);
            *at = [shut[k] - half, shut[k] + half];
        }
    }
    apart
}
