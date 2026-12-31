//! What injuries leave on somebody's skin: bruises that turn blue, green and yellow as the days
//! go by, swelling, scrapes and their scabs, cuts, blood under a nose, dressings and plaster.
//!
//! Every place is found on the shared body all people are made from, so a black eye sits on the
//! same eye for everybody. [`super::skin::SkinCoat::marked`] lays them on.
//!
//! Colours: a bruise is yellow only after 18 hours (Langlois and Gresham 1991, 369 photographs,
//! doi 10.1016/0379-0738(91)90154-b), and no colour tells its age for sure (Maguire 2005,
//! doi 10.1136/adc.2003.044073), so each bruise goes at its own pace here. How strong each
//! colour gets and how much a place swells is a GUESS.
use super::gash;
use bevy_math::Vec3;
use foreplay_eris::living::life::{DAY, Time};
use foreplay_eris::living::wounds::{Care, Injury, Site, Wound};
use foreplay_people::basis::Basis;
use std::f32::consts::TAU;

/// Clean gauze and plaster.
const WHITE: [f32; 3] = [0.74, 0.72, 0.66];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// Blood under whole skin.
    Bruise,
    /// The top of the skin is gone.
    Scrape,
    /// Open, or closed under a scab.
    Cut,
    /// It has run from there and nobody has washed it off.
    Blood,
    /// Gauze taped over it.
    Dressing,
    /// Plaster round the forearm and wrist, or from below the knee to the toes.
    Plaster,
    /// Gauze wound round the forearm.
    Bandage,
    /// Skin and flesh laid open ([`gash`]).
    Open(gash::Kind),
}

/// One thing to see on somebody.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mark {
    pub site: Site,
    pub left: bool,
    pub kind: Kind,
    /// How big and strong, 0 to 1.
    pub bad: f32,
    /// How old it is, and when nothing is left of it.
    pub days: f32,
    pub gone: f32,
}

/// What can be seen of `injury` at the time `now`.
pub fn seen(injury: &Injury, now: Time) -> Vec<Mark> {
    use Wound::*;
    let f = injury.what.facts();
    let days = (now - injury.since) as f32 / DAY as f32;
    let looked_after = injury.care == Care::Treated;
    // A bruise is gone in two weeks or so, whatever lies under it.
    let bruise = |site: Site, bad: f32| Mark { site, left: injury.left, kind: Kind::Bruise, bad, days, gone: (6.0 + 11.0 * bad).min(16.0) };
    let on = |kind: Kind, bad: f32, gone: f32| Mark { site: f.spot, left: injury.left, kind, bad, days, gone };
    // GUESS: blood is washed off within three hours, an open cut wears gauze for five days.
    let bled = |bad: f32| on(Kind::Blood, bad, 0.13);
    let cut = |bad: f32| if looked_after && days < 5.0 { on(Kind::Dressing, bad, 5.0) } else { on(Kind::Cut, bad, f.days) };
    let all = match injury.what {
        BlackEye => vec![bruise(Site::Eye, 0.55)],
        EyeSocket => vec![bruise(Site::Eye, 1.0), bled(0.4)],
        SplitBrow => vec![cut(0.7), bruise(Site::Eye, 0.25)],
        Nosebleed => vec![bled(0.7)],
        // The blood of a broken nose sinks into both lower lids.
        BrokenNose => vec![bruise(Site::Nose, 0.7), bruise(Site::Eye, 0.35), Mark { left: !injury.left, ..bruise(Site::Eye, 0.3) }, bled(1.0)],
        SplitLip => vec![on(Kind::Cut, 0.4, f.days), bruise(Site::Mouth, 0.3)],
        LostTooth => vec![bruise(Site::Mouth, 0.5)],
        BrokenJaw => vec![bruise(Site::Mouth, 1.0)],
        Bump | Concussion => vec![bruise(Site::Head, 0.4)],
        CrackedSkull if looked_after && days < 12.0 => vec![on(Kind::Dressing, 1.0, 12.0), bruise(Site::Eye, 0.5)],
        CrackedSkull => vec![on(Kind::Cut, 1.0, 14.0), bruise(Site::Head, 0.9)],
        Knuckles => vec![on(Kind::Scrape, 0.5, f.days)],
        BruisedKnee | BruisedShin => vec![on(Kind::Scrape, 0.4, f.days), bruise(f.spot, 0.4)],
        // GUESS: an open wound is closed by a scab on the third day, or left with a red line when the gauze comes off.
        DeepCut if !looked_after && days < 2.5 => vec![on(Kind::Open(gash::Kind::Slash), 1.0, 2.5)],
        CutHand | DeepCut | CutFoot => vec![cut(0.8)],
        TornArm if looked_after && days < 21.0 => vec![on(Kind::Bandage, 1.0, 21.0)],
        TornArm if days < 6.0 => vec![on(Kind::Open(gash::Kind::Bite), 1.0, 6.0)],
        TornArm => vec![on(Kind::Cut, 1.0, f.days)],
        BrokenWrist | BrokenHand if looked_after && days < f.days => vec![on(Kind::Plaster, 1.0, f.days)],
        // GUESS: a shin is in plaster for as long as they are on crutches, whether it was nailed or not.
        BrokenAnkle | BrokenShin if looked_after && days < 42.0 => vec![Mark { site: Site::Foot, ..on(Kind::Plaster, 1.0, 42.0) }],
        FingerOut | CrushedFinger | LostFingertip | LostFinger if looked_after && days < 12.0 => vec![on(Kind::Dressing, 1.0, 12.0)],
        // Nothing shows outside.
        StrainedBack | PulledThigh | TornSpleen => vec![],
        ShotArm if looked_after && days < 21.0 => vec![on(Kind::Dressing, 1.0, 21.0), on(Kind::Bandage, 0.9, 21.0), bruise(Site::Shoulder, 0.8)],
        ShotArm => vec![on(Kind::Cut, 1.0, f.days), bruise(Site::Shoulder, 0.9)],
        ShotLeg if looked_after && days < 21.0 => vec![on(Kind::Dressing, 1.0, 21.0), bruise(Site::Thigh, 0.85)],
        ShotLeg => vec![on(Kind::Cut, 1.0, f.days), bruise(Site::Thigh, 0.95)],
        ShotBody if looked_after && days < 28.0 => vec![on(Kind::Dressing, 1.0, 28.0), bruise(Site::Belly, 0.9)],
        ShotBody => vec![on(Kind::Cut, 1.0, f.days), bruise(Site::Belly, 1.0)],
        TornLeg if looked_after && days < 21.0 => vec![on(Kind::Dressing, 1.0, 21.0), bruise(Site::Thigh, 0.75)],
        TornLeg => vec![on(Kind::Cut, 1.0, f.days), bruise(Site::Thigh, 0.85)],
        TornBack if looked_after && days < 18.0 => vec![on(Kind::Dressing, 0.9, 18.0), bruise(Site::Back, 0.7)],
        TornBack => vec![on(Kind::Cut, 0.9, f.days), bruise(Site::Back, 0.8)],
        LostArm if looked_after && days < 35.0 => vec![on(Kind::Dressing, 1.0, 35.0), bruise(Site::Shoulder, 0.9)],
        LostArm => vec![on(Kind::Cut, 1.0, f.days), bruise(Site::Shoulder, 1.0)],
        _ => vec![bruise(f.spot, f.worst.max(0.3))],
    };
    let mut out: Vec<Mark> = all.into_iter().filter(|m| m.days < m.gone).collect();
    // Persistent faded scar when a lasting injury has mostly healed or reached its permanent floor.
    let external = !matches!(injury.what, StrainedBack | PulledThigh | TornSpleen);
    if external && injury.stays > 0.0 && (days >= f.days * 0.75 || injury.bad <= injury.stays + 0.01) {
        let already_marked = out.iter().any(|m| matches!(m.kind, Kind::Cut | Kind::Open(_) | Kind::Dressing | Kind::Bandage | Kind::Plaster));
        if !already_marked {
            let gone = f.days.max(1.0);
            out.push(Mark {
                site: f.spot,
                left: injury.left,
                kind: Kind::Cut,
                bad: (injury.stays * 0.35).clamp(0.12, 0.35),
                days: gone * 0.85,
                gone,
            });
        }
    }
    out
}

/// The same marks on somebody of `age` years. Nobody under 18 is ever shown with open flesh:
/// their wound is covered.
pub fn fit_for(age: f32, marks: &[Mark]) -> Vec<Mark> {
    let covered = |m: &Mark| match m.kind {
        Kind::Open(gash::Kind::Slash) => Mark { kind: Kind::Dressing, ..*m },
        Kind::Open(gash::Kind::Bite) => Mark { kind: Kind::Bandage, ..*m },
        _ => *m,
    };
    marks.iter().map(|m| if age < 18.0 { covered(m) } else { *m }).collect()
}

/// What a mark does to one point of the skin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Touch {
    /// Light taken out of red, green and blue: colour times `exp(-taken)`.
    pub taken: Vec3,
    /// How far the skin stands out, metres.
    pub out: f32,
    /// How much of it gauze or plaster covers, 0 to 1; the edge is at a half.
    pub cover: f32,
    /// Blood that came through that, 0 to 1.
    pub seeps: f32,
}

impl Touch {
    pub fn is_nothing(&self) -> bool {
        self.taken.max_element() < 0.004 && self.out < 1e-5 && self.cover < 0.01
    }

    pub fn on(&self, skin: Vec3) -> Vec3 {
        skin * (-self.taken).exp()
    }

    /// The colour of what covers it.
    pub fn cover(&self) -> [f32; 3] {
        (Vec3::from(WHITE) * (-Vec3::new(0.30, 1.5, 1.6) * self.seeps).exp()).to_array()
    }
}

/// Where the places are on the shared body.
pub struct Places {
    side: f32,
    eye: Vec3,
    nose: Vec3,
    neck: Vec3,
    shoulder: Vec3,
    elbow: Vec3,
    wrist: Vec3,
    knuckles: Vec3,
    thumb: Vec3,
    index: Vec3,
    hip: Vec3,
    knee: Vec3,
    ankle: Vec3,
    ball: Vec3,
}

impl Places {
    pub fn new(left: bool) -> Self {
        let b = Basis::builtin();
        let joint = |name: &str| {
            let name = format!("{}{name}", if left { "l_" } else { "r_" });
            let i = b.joints.iter().position(|j| j.name == name).or_else(|| b.joints.iter().position(|j| j.name.starts_with(&name)));
            Vec3::from(b.joint_rest[i.unwrap_or_else(|| panic!("the shared body has no joint {name}"))])
        };
        let eye = joint("eye");
        let nose = b.base.iter().map(|p| Vec3::from(*p)).filter(|p| p.x.abs() < 0.02 && (0.0..0.07).contains(&(eye.y - p.y))).max_by(|a, b| a.z.total_cmp(&b.z)).unwrap_or(eye);
        let (shoulder, hip) = (joint("uparm"), joint("upleg"));
        Self { side: eye.x.signum(), eye, nose, neck: Vec3::new(0.0, shoulder.y + 0.05, shoulder.z), shoulder, elbow: joint("lowarm"), wrist: joint("wrist"), knuckles: joint("middle1"), thumb: joint("thumb3"), index: joint("index1"), hip, knee: joint("lowleg"), ankle: joint("foot"), ball: joint("ball") }
    }

    /// The middle of the limb that an open wound is on, the way out of it there, along it to the
    /// fingers, and how thick it is round.
    pub fn open(&self, kind: gash::Kind) -> (Vec3, Vec3, Vec3, f32) {
        let (thumb, across) = (self.thumb - self.wrist, self.index - self.knuckles);
        let along = (self.knuckles - self.wrist).normalize();
        // The thumb lies to the side of the palm.
        let back = across.cross(along).normalize();
        let back = if back.dot(thumb) > 0.0 { -back } else { back };
        match kind {
            gash::Kind::Slash => (self.wrist.lerp(self.knuckles, 0.62) + across * 0.2, back, along, 0.035),
            gash::Kind::Bite => {
                let along = (self.wrist - self.elbow).normalize();
                (self.elbow.lerp(self.wrist, 0.50), back.reject_from(along).normalize(), along, 0.040)
            }
        }
    }

    /// The middle of a place and how far it reaches along x, y and z.
    fn of(&self, site: Site) -> (Vec3, Vec3) {
        let s = self.side;
        let trunk = |t: f32| self.hip.y + (self.neck.y - self.hip.y) * t;
        let v = Vec3::new;
        match site {
            Site::Eye => (self.eye + v(0.004 * s, -0.007, 0.012), v(0.027, 0.021, 0.035)),
            Site::Nose => (self.nose + v(0.0, 0.012, -0.012), v(0.017, 0.024, 0.026)),
            Site::Mouth => (self.nose + v(0.014 * s, -0.034, -0.014), v(0.017, 0.014, 0.024)),
            Site::Head => (self.eye + v(0.020 * s, 0.042, -0.002), v(0.024, 0.022, 0.05)),
            Site::Chest => (v(0.085 * s, trunk(0.55), self.hip.z + 0.10), v(0.065, 0.055, 0.10)),
            Site::Belly => (v(0.03 * s, trunk(0.24), self.hip.z + 0.12), v(0.06, 0.05, 0.10)),
            Site::Back => (v(0.05 * s, trunk(0.28), self.hip.z - 0.12), v(0.07, 0.07, 0.10)),
            Site::Shoulder => (self.shoulder.lerp(self.elbow, 0.22) + v(0.03 * s, 0.01, 0.01), Vec3::splat(0.058)),
            Site::Hand => (self.knuckles, Vec3::splat(0.030)),
            Site::Thigh => (self.hip.lerp(self.knee, 0.5) + v(0.05 * s, 0.0, 0.04), v(0.06, 0.08, 0.06)),
            Site::Knee => (self.knee + v(0.0, 0.0, 0.05), v(0.045, 0.05, 0.05)),
            Site::Shin => (self.knee.lerp(self.ankle, 0.45) + v(0.0, 0.0, 0.045), v(0.035, 0.06, 0.04)),
            Site::Foot => (self.ankle + v(0.03 * s, -0.01, 0.01), v(0.04, 0.035, 0.05)),
        }
    }
}

/// 0 at `a`, 1 at `b`.
fn step(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth noise, 0 to 1, one bump per unit.
fn noise(p: Vec3) -> f32 {
    let (cell, f) = (p.floor(), p - p.floor());
    let f = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let at = |x: f32, y: f32, z: f32| {
        let c = (cell + Vec3::new(x, y, z)).as_ivec3();
        let h = (c.x as u32).wrapping_mul(0x9E37_79B1) ^ (c.y as u32).wrapping_mul(0x85EB_CA77) ^ (c.z as u32).wrapping_mul(0xC2B2_AE3D);
        let h = (h ^ h >> 15).wrapping_mul(0x2C1B_3C6D);
        (h ^ h >> 13) as f32 / u32::MAX as f32
    };
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let face = |z: f32| mix(mix(at(0.0, 0.0, z), at(1.0, 0.0, z), f.x), mix(at(0.0, 1.0, z), at(1.0, 1.0, z), f.x), f.y);
    mix(face(0.0), face(1.0), f.z)
}

/// The colour of a bruise `days` old that is `gone` after so many; strength 1.
fn bruise(days: f32, gone: f32) -> Vec3 {
    let left = 1.0 - step(0.35 * gone, gone, days);
    // Fresh blood is red, without air it turns blue, and then the body takes it apart.
    let red = Vec3::new(0.05, 0.75, 0.60) * (0.35 + 0.65 * step(0.0, 0.15, days)) * (-days / 0.9).exp();
    let blue = Vec3::new(1.00, 1.20, 0.62) * step(0.05, 0.8, days) * (1.0 - step(0.22 * gone, 0.72 * gone, days));
    let green = Vec3::new(0.42, 0.20, 0.42) * step(1.5, 0.4 * gone.max(5.0), days) * left;
    let yellow = Vec3::new(0.10, 0.30, 0.95) * step(0.75, 0.4 * gone.max(4.0), days) * left;
    red + blue + green + yellow
}

impl Mark {
    /// What it does at `p` of the shared body.
    fn at(&self, places: &Places, p: Vec3) -> Touch {
        let mut out = Touch::default();
        if self.days >= self.gone && !matches!(self.kind, Kind::Dressing | Kind::Plaster | Kind::Bandage) {
            return out;
        }
        if matches!(self.kind, Kind::Open(_)) {
            return out;
        }
        if self.kind == Kind::Plaster && self.site == Site::Foot {
            // One piece from below the knee, round the heel, to where the toes begin.
            let (knee, ankle, ball) = (places.knee, places.ankle, places.ball);
            let shin = ankle - knee;
            let down = (p - knee).dot(shin) / shin.length_squared();
            let foot = ball - ankle;
            let ahead = (p - ankle).dot(foot) / foot.length_squared();
            let near = (p - knee - shin * down.clamp(0.0, 1.0)).length().min((p - ankle - foot * ahead.clamp(0.0, 1.0)).length());
            if near < 0.13 {
                let end = if down > 0.8 { 1.0 - step(0.86, 0.99, ahead) } else { 1.0 };
                out.cover = step(0.12, 0.23, down) * end;
                out.out = 0.0065 * out.cover;
            }
            return out;
        }
        if matches!(self.kind, Kind::Plaster | Kind::Bandage) {
            // From below the elbow to the knuckles; fingers and thumb stay free. Gauze ends at the wrist.
            let wound = self.kind == Kind::Bandage;
            let (from, to) = if wound { (places.elbow.lerp(places.wrist, 0.28), places.elbow.lerp(places.wrist, 0.88)) } else { (places.elbow.lerp(places.wrist, 0.22), places.wrist.lerp(places.knuckles, 0.72)) };
            let axis = to - from;
            let along = (p - from).dot(axis) / axis.length_squared();
            let off = (p - from - axis * along).length();
            if off < 0.085 {
                // An even edge needs a slope as wide as the triangles of the arm.
                let soft = if wound { 0.11 } else { 0.02 };
                out.cover = step(-soft, soft, along) * (1.0 - step(1.0 - soft, 1.0 + soft, along));
                // Each turn of the gauze lies over half of the one before.
                let turn = (along * axis.length() / 0.028 + (p - from).dot(axis.any_orthonormal_vector()).atan2(0.04) / TAU).rem_euclid(1.0);
                if wound {
                    // It seeps through where the wound is, less from day to day.
                    let (middle, way, ..) = places.open(gash::Kind::Bite);
                    let d = p - middle - way * 0.03;
                    let d = d.length() / 0.030 + 0.35 * (noise(p * 45.0) - 0.5);
                    out.seeps = (1.0 - step(0.35, 1.0, d)) * (1.0 - step(1.0, 9.0, self.days));
                }
                out.out = if wound { 0.0022 + 0.0011 * turn } else { 0.0055 } * out.cover;
            }
            return out;
        }
        let (mut middle, reach) = places.of(self.site);
        if self.site == Site::Eye && matches!(self.kind, Kind::Cut | Kind::Dressing) {
            // On the bone over the eye.
            middle = places.eye + Vec3::new(0.012 * places.side, 0.020, 0.0);
        }
        let d = (p - middle) / reach;
        if d.length_squared() > 9.0 {
            return out;
        }
        let odd = self.site as u8 as f32 * 3.7 + if self.left { 11.0 } else { 0.0 };
        let rough = noise(p * 85.0 + odd) - 0.5;
        let fine = noise(p * 260.0 + odd) - 0.5;
        let grown = 0.62 + 0.55 * self.bad.clamp(0.0, 1.0);
        let r = d.length() / grown;
        match self.kind {
            Kind::Bruise => {
                let there = 1.0 - step(0.45, 1.25, r + 0.55 * rough + 0.15 * fine);
                // The rim is thinner, so it clears first.
                let age = self.days * (0.85 + 0.35 * r.min(1.5) + 0.3 * rough);
                out.taken = bruise(age, self.gone) * there * (0.55 + 0.75 * self.bad) * (1.0 + 0.5 * fine);
                let swollen = step(0.0, 0.1, self.days) * (1.0 - step(1.0, 4.0, self.days));
                let most = match self.site {
                    Site::Eye | Site::Mouth => 0.0050,
                    Site::Nose | Site::Hand => 0.0035,
                    _ => 0.0060,
                };
                out.out = most * (0.4 + 0.6 * self.bad) * swollen * (1.0 - step(0.1, 1.25, r));
            }
            Kind::Scrape => {
                let there = (1.0 - step(0.35, 0.75, r)) * step(0.36, 0.6, rough + 0.5 + 0.35 * fine);
                let healed = 1.0 - step(0.6 * self.gone, self.gone, self.days);
                let raw = Vec3::new(0.25, 1.5, 1.35);
                let scab = Vec3::new(1.0, 1.75, 1.9);
                out.taken = raw.lerp(scab, step(0.1, 1.2, self.days)) * there * healed;
            }
            Kind::Cut => {
                // A line that slants over the place, with a red rim.
                let way = Vec3::new(places.side * 0.85, -0.5, 0.0).normalize();
                let v = p - middle;
                let along = v.dot(way);
                let across = (v - way * along - Vec3::Z * v.z).length() + 0.0012 * fine;
                let long = 0.004 + 0.009 * self.bad;
                let ends = 1.0 - step(0.7 * long, long, along.abs());
                let healed = 1.0 - step(0.5 * self.gone, self.gone, self.days);
                let red = Vec3::new(0.35, 1.9, 1.8).lerp(Vec3::new(1.1, 1.9, 2.0), step(0.1, 1.5, self.days));
                let near = f32::from(v.z.abs() < 0.03);
                out.taken = (red * (1.0 - step(0.0012, 0.0042, across)) + Vec3::new(0.02, 0.35, 0.28) * (1.0 - step(0.002, 0.010, across))) * ends * healed * near;
            }
            Kind::Blood => {
                // Out of one nostril, down over the lip.
                let x = p.x - places.nose.x - places.side * 0.0075 - 0.002 * (noise(p * 130.0 + odd) - 0.5);
                let down = places.nose.y - 0.008 - p.y;
                let far = 0.014 + 0.030 * self.bad;
                let there = (1.0 - step(0.0008, 0.0036, x.abs() + 0.0015 * fine)) * step(0.0, 0.004, down) * (1.0 - step(0.75 * far, far, down)) * f32::from(p.z > places.nose.z - 0.045);
                out.taken = Vec3::new(1.05, 3.4, 3.0) * there * (1.0 - step(0.6 * self.gone, self.gone, self.days));
            }
            Kind::Dressing => {
                let (wide, high) = if matches!(self.site, Site::Eye | Site::Head) { (0.0165, 0.0075) } else { (0.022, 0.017) };
                let v = p - middle;
                let inside = 1.0 - (v.x.abs() / wide).max(v.y.abs() / high);
                out.cover = step(-0.4, 0.4, inside) * f32::from(v.z.abs() < 0.04);
                out.out = 0.0016 * out.cover;
            }
            Kind::Plaster | Kind::Bandage | Kind::Open(_) => {}
        }
        out
    }
}

/// What all of `marks` do together at the points `on` of the shared body.
pub fn touches(marks: &[Mark], on: &[Vec3]) -> Vec<Touch> {
    let mut out = vec![Touch::default(); on.len()];
    let sides = [Places::new(false), Places::new(true)];
    for m in marks {
        for (t, p) in out.iter_mut().zip(on) {
            let more = m.at(&sides[usize::from(m.left)], *p);
            t.taken = t.taken.max(more.taken);
            t.out = t.out.max(more.out);
            t.cover = t.cover.max(more.cover);
            t.seeps = t.seeps.max(more.seeps);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body() -> Vec<Vec3> {
        Basis::builtin().base.iter().map(|p| Vec3::from(*p)).collect()
    }

    fn mark(site: Site, kind: Kind, days: f32) -> Mark {
        Mark { site, left: true, kind, bad: 0.6, days, gone: 14.0 }
    }

    /// The colour of light skin under the strongest point of a bruise.
    fn colour(days: f32) -> Vec3 {
        let all = touches(&[mark(Site::Eye, Kind::Bruise, days)], &body());
        let most = all.iter().map(|t| t.taken).max_by(|a, b| a.element_sum().total_cmp(&b.element_sum())).unwrap();
        Vec3::new(0.62, 0.42, 0.32) * (-most).exp()
    }

    #[test]
    fn nobody_under_18_shows_open_flesh() {
        let mark = |kind| Mark { site: Site::Hand, left: true, kind, bad: 1.0, days: 0.1, gone: 2.5 };
        let all = [mark(Kind::Open(gash::Kind::Slash)), mark(Kind::Open(gash::Kind::Bite)), mark(Kind::Bruise)];
        for age in [4.0, 12.0, 17.9] {
            assert_eq!(fit_for(age, &all).iter().map(|m| m.kind).collect::<Vec<_>>(), [Kind::Dressing, Kind::Bandage, Kind::Bruise]);
        }
        assert_eq!(fit_for(18.0, &all), all);
    }

    #[test]
    fn a_bruise_goes_from_red_to_blue_to_yellow_and_away() {
        let [fresh, next, week, gone] = [0.05, 1.5, 8.0, 14.5].map(colour);
        println!("fresh {fresh}, next day {next}, a week {week}, gone {gone}");
        assert!(fresh.x > 1.6 * fresh.z && fresh.x > 0.5, "red at first");
        assert!(next.x < 0.6 * fresh.x && next.z > 0.8 * next.y, "dark and blue the next day");
        assert!(week.x > 1.15 * next.x && week.z < 0.55 * week.y, "yellow after a week");
        assert!((gone - Vec3::new(0.62, 0.42, 0.32)).length() < 0.01, "and gone");
        // Nothing yellow before 18 hours: no less blue against green than fresh blood has.
        let young = colour(0.6);
        assert!(young.z / young.y > 0.9 * fresh.z / fresh.y, "{young}");
    }

    #[test]
    fn every_place_has_skin_and_stays_small() {
        let on = body();
        for site in [Site::Eye, Site::Nose, Site::Mouth, Site::Head, Site::Chest, Site::Belly, Site::Back, Site::Shoulder, Site::Hand, Site::Thigh, Site::Knee, Site::Shin, Site::Foot] {
            for left in [false, true] {
                let t = touches(&[Mark { left, ..mark(site, Kind::Bruise, 1.0) }], &on);
                let hit = t.iter().filter(|t| t.taken.max_element() > 0.25).count();
                let side: f32 = t.iter().zip(&on).map(|(t, p)| t.taken.y * p.x).sum();
                println!("{site:?} {left}: {hit} of {} points", on.len());
                assert!(hit > 6 && hit < on.len() / 9, "{site:?}: {hit}");
                if !matches!(site, Site::Nose) {
                    assert_eq!(side > 0.0, Places::new(left).side > 0.0, "{site:?} on the right side of the body");
                }
            }
        }
    }

    #[test]
    fn a_broken_ankle_is_in_plaster_from_the_knee_to_the_toes() {
        let mut i = Injury::new(Wound::BrokenAnkle, true, 0, 0);
        assert!(seen(&i, DAY).iter().all(|m| m.kind != Kind::Plaster), "nobody has seen to it");
        i.care = Care::Treated;
        let m = *seen(&i, 7 * DAY).iter().find(|m| m.kind == Kind::Plaster).expect("plaster");
        assert!(seen(&i, 43 * DAY).iter().all(|m| m.kind != Kind::Plaster));
        let places = Places::new(true);
        let cover = |p: Vec3| m.at(&places, p).cover;
        let back = Vec3::Z * -0.04;
        assert!(cover(places.knee) < 0.01 && cover(places.knee.lerp(places.ankle, 0.5) + back) > 0.99);
        assert!(cover(places.ankle + back) > 0.99, "the heel");
        assert!(cover(places.ankle.lerp(places.ball, 0.6)) > 0.99, "the instep");
        assert!(cover(places.ankle.lerp(places.ball, 1.25)) < 0.01, "the toes");
        let other = Places::new(false);
        assert!(cover(other.ankle) < 0.01, "not the other foot");
    }

    #[test]
    fn plaster_goes_round_the_arm_and_leaves_the_fingers() {
        let on = body();
        let t = touches(&[mark(Site::Hand, Kind::Plaster, 3.0)], &on);
        let at = Places::new(true);
        let inside = |p: Vec3| t.iter().zip(&on).filter(|(_, q)| q.distance(p) < 0.05).map(|(t, _)| t.cover).fold((1.0f32, 0.0f32), |a, c| (a.0.min(c), a.1.max(c)));
        assert!(inside(at.elbow.lerp(at.wrist, 0.6)).0 > 0.9, "all round");
        let tips = at.knuckles + (at.knuckles - at.wrist) * 0.9;
        assert!(inside(tips).1 < 0.1, "no plaster on the fingers");
    }

    #[test]
    fn open_wounds_lie_on_the_back_of_hand_and_arm() {
        for left in [true, false] {
            let at = Places::new(left);
            for kind in [gash::Kind::Slash, gash::Kind::Bite] {
                let (middle, out, along, _) = at.open(kind);
                assert!(out.dot(along).abs() < 0.05 && (out.length() - 1.0).abs() < 1e-3);
                let far = |way: Vec3| body().iter().filter(|p| (**p - middle).reject_from(way).length() < 0.012 && p.distance(middle) < 0.08).map(|p| (*p - middle).dot(way)).fold(0.0, f32::max);
                println!("{kind:?} left {left}: {out}, {:.0} mm out", far(out) * 1e3);
                assert!((0.004..0.06).contains(&far(out)), "no skin there");
                // The palm side is where the thumb closes to.
                assert!((at.thumb - at.wrist).dot(out) < 0.0);
            }
        }
        let bitten = |treated: bool, days: f32| {
            let mut i = Injury::new(Wound::TornArm, true, 0, 0);
            if treated {
                i.care = Care::Treated;
            }
            seen(&i, (days * DAY as f32) as Time)[0].kind
        };
        assert_eq!([bitten(false, 0.1), bitten(true, 3.0), bitten(true, 25.0)], [Kind::Open(gash::Kind::Bite), Kind::Bandage, Kind::Cut]);
    }

    #[test]
    fn severe_wounds_emit_visible_marks_and_respect_under_18_gate() {
        let on = body();
        for wound in [Wound::ShotArm, Wound::ShotLeg, Wound::ShotBody, Wound::TornLeg, Wound::TornBack, Wound::LostArm] {
            for treated in [false, true] {
                let mut injury = Injury::new(wound, true, 0, 0);
                if treated {
                    injury.care = Care::Treated;
                }
                let marks = seen(&injury, 2 * DAY);
                assert!(!marks.is_empty(), "{wound:?} treated={treated} must emit visible marks");
                assert!(marks.iter().all(|m| !matches!(m.kind, Kind::Open(_))), "{wound:?} must not emit open flesh");
                let fitted = fit_for(12.0, &marks);
                assert!(fitted.iter().all(|m| !matches!(m.kind, Kind::Open(_))));
                let t = touches(&fitted, &on);
                let visible = t.iter().filter(|x| !x.is_nothing()).count();
                assert!(visible > 0, "{wound:?} treated={treated} must affect body skin vertices");
            }
        }
    }

    #[test]
    fn lasting_injuries_leave_persistent_faded_scar() {
        for wound in [Wound::SplitBrow, Wound::DeepCut, Wound::BrokenArm, Wound::ShotArm, Wound::TornLeg, Wound::LostArm] {
            let mut injury = Injury::new(wound, false, 0, 0);
            injury.care = Care::Treated;
            injury.bad = injury.stays;
            let f = wound.facts();
            // Well past acute healing window: persistent scar remains.
            let later = ((f.days + 60.0) * DAY as f32) as Time;
            let marks = seen(&injury, later);
            assert_eq!(marks.len(), 1, "{wound:?} should keep one persistent scar after healing");
            let scar = marks[0];
            assert_eq!(scar.kind, Kind::Cut);
            assert!(scar.days < scar.gone && scar.days / scar.gone > 0.8);
            assert!((0.12..=0.35).contains(&scar.bad), "scar bad should stay subtle: {}", scar.bad);
        }
        // Temporary injury with stays == 0 leaves no scar after healing.
        let bruise_only = Injury::new(Wound::BlackEye, true, 0, 0);
        assert!(seen(&bruise_only, 40 * DAY).is_empty());
    }
}
