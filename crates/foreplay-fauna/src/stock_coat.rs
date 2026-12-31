//! Coats, bare noses and horns of cattle, pigs and their wild kin.

use crate::coat::{Skin, Spot, noise, smooth};
use crate::plan::{Bone, bone, dice};
use bevy_math::{Vec2, Vec3, vec3, vec2};

/// Breeds of cow, by their coat and their build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Breed {
    /// Black and white, the milk cow. No two have the same marks.
    Holstein,
    /// Small and fawn, dark in the face, with a pale ring round the muzzle.
    Jersey,
    /// Mouse brown with a pale muzzle and pale ears.
    BrownSwiss,
    /// Red with a white face, white feet and a white belly.
    Hereford,
    /// All black, without horns.
    Angus,
    /// Red and white, with a white face.
    Simmental,
    /// Long red hair, a fringe over the eyes and wide horns.
    Highland,
}

impl Breed {
    pub const ALL: [Self; 7] = [
        Self::Holstein,
        Self::Jersey,
        Self::BrownSwiss,
        Self::Hereford,
        Self::Angus,
        Self::Simmental,
        Self::Highland,
    ];

    /// The breed this seed was born in; most are black and white.
    pub fn pick(seed: u64) -> Self {
        let own = dice(seed, 60);
        if own < 0.40 {
            Self::Holstein
        } else {
            Self::ALL[1 + ((own - 0.40) / 0.60 * 6.0) as usize % 6]
        }
    }

    /// 0 is bred for milk, 1 for meat.
    pub(crate) fn beef(self) -> f32 {
        match self {
            Self::Holstein | Self::Jersey => 0.0,
            Self::BrownSwiss => 0.25,
            Self::Simmental => 0.60,
            Self::Highland => 0.70,
            Self::Hereford | Self::Angus => 1.0,
        }
    }

    pub(crate) fn size(self) -> f32 {
        match self {
            Self::Holstein | Self::BrownSwiss => 1.0,
            Self::Simmental => 0.98,
            Self::Hereford | Self::Angus => 0.93,
            Self::Jersey => 0.86,
            Self::Highland => 0.80,
        }
    }

    /// Curls on the poll, and how long they are.
    pub(crate) fn curls(self) -> u64 {
        match self {
            Self::Highland => 260,
            Self::Angus | Self::Hereford | Self::Simmental => 90,
            // A dairy cow has only a smooth tuft.
            Self::Holstein => 0,
            _ => 50,
        }
    }

    pub(crate) fn fringe(self) -> f32 {
        if self == Self::Highland { 0.24 } else { 0.020 }
    }

    /// In millimetres of the skull. Most farm cows have none.
    pub(crate) fn horns(self, bull: bool) -> Vec<([f32; 3], f32)> {
        let k = if bull { 1.35 } else { 1.0 };
        let path: &[([f32; 3], f32)] = match self {
            Self::Hereford => &[
                ([78.0, -448.0, 168.0], 30.0),
                ([128.0, -452.0, 172.0], 28.0),
                ([185.0, -440.0, 168.0], 25.0),
                ([235.0, -405.0, 162.0], 20.0),
                ([262.0, -355.0, 168.0], 14.0),
                ([268.0, -305.0, 184.0], 8.0),
                ([264.0, -272.0, 200.0], 2.0),
            ],
            Self::Highland => &[
                ([78.0, -448.0, 168.0], 34.0),
                ([150.0, -458.0, 176.0], 33.0),
                ([250.0, -450.0, 172.0], 30.0),
                ([350.0, -420.0, 190.0], 27.0),
                ([430.0, -400.0, 250.0], 22.0),
                ([475.0, -410.0, 340.0], 16.0),
                ([500.0, -440.0, 420.0], 9.0),
                ([515.0, -470.0, 480.0], 2.5),
            ],
            _ => &[],
        };
        path.iter().map(|&(p, r)| (p, r * k)).collect()
    }
}

/// Breeds of pig, by colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sty {
    /// Pink, with ears that stand.
    LargeWhite,
    /// Pink with a few black spots and ears over its eyes.
    OldSpot,
    /// Black with a pink band over the shoulders.
    Saddleback,
    /// Rust red.
    Duroc,
    /// Black with white feet and a white nose.
    Berkshire,
}

impl Sty {
    pub const ALL: [Self; 5] = [
        Self::LargeWhite,
        Self::OldSpot,
        Self::Saddleback,
        Self::Duroc,
        Self::Berkshire,
    ];

    /// The breed this seed was born in; half are pink.
    pub fn pick(seed: u64) -> Self {
        let own = dice(seed, 61);
        if own < 0.5 {
            Self::LargeWhite
        } else {
            Self::ALL[1 + ((own - 0.5) * 8.0) as usize % 4]
        }
    }

    pub(crate) fn lop(self) -> bool {
        matches!(self, Self::OldSpot | Self::Saddleback)
    }
}

/// Whose coat it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Cow(Breed),
    Pig(Sty),
    Boar,
    /// The American one, with a cape and a beard.
    Bison,
    /// The African one, under a helmet of horn.
    Buffalo,
    /// The wildebeest.
    Gnu,
    /// Thomson's gazelle.
    Gazelle,
    /// The Masai giraffe.
    Giraffe,
    /// The Rocky Mountain bighorn.
    Bighorn,
    Llama,
}

/// The coat of one of them, and where its poll and its nose are on the skull.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Coat {
    pub kind: Kind,
    pub bull: bool,
    pub poll: [f32; 2],
    pub nose: [f32; 2],
}

const WHITE: Vec3 = vec3(0.74, 0.705, 0.64);
const PINK: Vec3 = vec3(0.730, 0.510, 0.505);
const BLACK: Vec3 = vec3(0.0135, 0.0110, 0.0100);

fn blend(c: &mut Vec3, to: Vec3, k: f32) {
    *c = c.lerp(to, k.clamp(0.0, 1.0));
}

/// Where a point is, with the numbers a coat is painted by.
struct Place<'a> {
    q: Vec3,
    n: Vec3,
    on: usize,
    /// On the skull, in millimetres: out, up, ahead. Out is never less than 0.
    m: Vec3,
    /// Wobble, so that no border is a clean line, and a mottle.
    w: f32,
    mottle: f32,
    bones: &'a [Bone],
}

impl Coat {
    /// How thin the skin is over the bones: 1 on a dairy cow, 0 on a fat bull.
    pub(crate) fn thin(&self) -> f32 {
        match self.kind {
            Kind::Cow(b) => (1.0 - 0.65 * b.beef()) * if self.bull { 0.6 } else { 1.0 },
            _ => 1.0,
        }
    }

    /// From the head as it is carried to millimetres of the skull.
    fn mm(&self, q: Vec3, head: Bone, size: f32) -> Vec3 {
        let (a, b) = (head.head / size, head.tail / size);
        let was = (self.nose[0] - self.poll[0], self.nose[1] - self.poll[1]);
        let k = was.0.hypot(was.1) / a.distance(b);
        let turn = was.1.atan2(was.0) - (b.y - a.y).atan2(b.z - a.z);
        let (s, c) = turn.sin_cos();
        let (z, y) = ((q.z - a.z) * k, (q.y - a.y) * k);
        vec3(
            (q.x * k).abs(),
            self.poll[1] + s * z + c * y,
            self.poll[0] + c * z - s * y,
        )
    }
}

/// How far out of line the edge of bare skin runs here.
fn edge_of(p: &Place) -> f32 {
    0.012 * p.w
}

impl Skin {
    pub(crate) fn stock(seed: u64, coat: Coat) -> Self {
        Self {
            stock: Some(coat),
            ..Self::white_tail(seed)
        }
    }

    pub(crate) fn stock_at(
        &self,
        coat: &Coat,
        q: Vec3,
        n: Vec3,
        on: usize,
        bones: &[Bone],
    ) -> Spot {
        let place = Place {
            q,
            n,
            on,
            m: coat.mm(q, bones[bone::HEAD], self.size),
            w: noise(q * 16.0, self.seed + 1),
            mottle: noise(q * 7.0, self.seed) * 0.08 + noise(q * 30.0, self.seed) * 0.07,
            bones,
        };
        let mut spot = match coat.kind {
            Kind::Cow(breed) => self.cow_at(breed, coat.bull, &place),
            Kind::Pig(breed) => self.pig_at(breed, &place),
            Kind::Boar => self.boar_at(&place),
            Kind::Gnu => self.gnu_at(&place),
            Kind::Gazelle => self.gazelle_at(&place),
            Kind::Giraffe => self.giraffe_at(&place),
            Kind::Bighorn => self.bighorn_at(&place),
            Kind::Llama => self.llama_at(&place),
            Kind::Bison | Kind::Buffalo => self.wild_ox_at(coat.kind == Kind::Bison, &place),
        };
        spot.colour = spot.colour.max(Vec3::ZERO);
        spot.hair *= self.size;
        spot
    }

    /// The black patches of a Holstein, 0 to 1: a few great ones to a side,
    /// with round lobes, laid out as on photographs.
    fn blot(&self, q: Vec3, edge: f32) -> f32 {
        // Ahead, up, half as long, half as high.
        const SIDES: [&[[f32; 4]]; 3] = [
            &[
                [-0.50, 1.13, 0.095, 0.145],
                [0.11, 1.33, 0.190, 0.170],
                [0.08, 1.09, 0.200, 0.170],
                [0.02, 0.89, 0.290, 0.200],
                [0.60, 1.10, 0.180, 0.190],
                [0.74, 1.00, 0.170, 0.150],
                [0.98, 1.17, 0.185, 0.290],
                [0.42, 0.54, 0.036, 0.080],
            ],
            &[
                [-0.66, 1.26, 0.190, 0.200],
                [-0.40, 1.10, 0.130, 0.120],
                [-0.06, 0.93, 0.150, 0.170],
                [0.30, 1.28, 0.210, 0.200],
                [0.44, 1.06, 0.160, 0.140],
                [1.00, 1.22, 0.170, 0.240],
            ],
            &[
                [-0.42, 1.24, 0.240, 0.220],
                [-0.20, 1.02, 0.250, 0.200],
                [-0.62, 0.90, 0.110, 0.160],
                [0.66, 1.16, 0.220, 0.260],
                [0.50, 0.92, 0.130, 0.120],
                [0.96, 1.25, 0.210, 0.230],
            ],
        ];
        let own = |k: u64| dice(self.seed, 800 + k) - 0.5;
        let bent = q + vec3(
            0.0,
            0.075 * noise(q * 5.1, self.seed + 8),
            0.075 * noise(q * 5.3, self.seed + 9),
        );
        let mut near = 9.0f32;
        for side in 0..2u64 {
            let here = if side == 1 { q.x < 0.0 } else { q.x >= 0.0 };
            // One that reaches the ridge of the back runs a little way over it.
            let over = if here { 0.0 } else { 9.0 * q.x.abs() };
            for (i, [z, y, long, high]) in
                SIDES[((self.seed + side) % 3) as usize].iter().enumerate()
            {
                let k = 40 * side + 4 * i as u64;
                let d = Vec2::new(
                    (bent.z - z - 0.05 * own(k)) / long,
                    (bent.y - y - 0.05 * own(k + 1)) / high,
                );
                near = near.min(d.length() + over);
            }
        }
        // Its border is ragged: tongues of hair reach over from both sides.
        let rag = 0.036 * noise(q * vec3(34.0, 34.0, 60.0), self.seed + 91)
            + 0.035 * noise(q * vec3(90.0, 90.0, 150.0), self.seed + 92);
        smooth(1.015, 0.985, near + 3.0 * edge + rag)
    }

    /// Whether a breed is white here, 0 to 1.
    fn white(&self, breed: Breed, p: &Place) -> f32 {
        let (q, m) = (p.q, p.m);
        let own = |k: u64| dice(self.seed, 80 + k);
        let edge = p.w * 0.018 + noise(q * 60.0, self.seed + 4) * 0.006;
        let limb = p.on >= bone::LEGS;
        let face = p.on == bone::HEAD;
        // Great patches, drawn out of round by a second noise.
        let lump = q + vec3(
            0.0,
            noise(q * 3.1, self.seed + 8),
            noise(q * 3.3, self.seed + 9),
        ) * 0.16;
        let sum = noise(lump * 2.3 + 3.0, self.seed + 6)
            + 0.60 * noise(lump * vec3(5.6, 5.0, 6.2), self.seed + 7)
            + 0.20 * noise(q * 13.0, self.seed + 10)
            + 1.6 * edge;
        let patch = |least: f32| smooth(least - 0.022, least + 0.022, sum);
        match breed {
            Breed::Holstein => {
                let mut white = 1.0 - self.blot(q, edge);
                if face {
                    white = if own(1) < 0.3 {
                        // A dark head with a star that may run down into a blaze.
                        let long = 60.0 + 330.0 * own(3);
                        let wide = 17.0 + 26.0 * own(2);
                        let down =
                            smooth(-400.0, -372.0, m.z) * smooth(-372.0 + long, -392.0 + long, m.z);
                        let half = wide * (1.0 + 0.7 * smooth(-280.0, -350.0, m.z)) + 9.0 * p.w;
                        down * smooth(half + 3.0, half - 3.0, m.x)
                    } else {
                        // White from between the ears to the muzzle, narrowest
                        // under the eyes.
                        let half = 31.0
                            + 34.0 * smooth(-215.0, -330.0, m.z)
                            + 38.0 * smooth(-320.0, -400.0, m.z)
                            + 24.0 * smooth(-150.0, -80.0, m.z)
                            + 24.0 * (own(2) - 0.5)
                            + 11.0 * p.w;
                        smooth(half + 3.0, half - 3.0, m.x)
                    } * smooth(0.0, 0.25, p.n.z.max(p.n.y));
                    // And on the chin.
                    white = white
                        .max(smooth(-12.0, -22.0, m.y + 6.0 * p.w) * smooth(-150.0, -120.0, m.z));
                }
                // White below the knees and under the belly.
                if limb {
                    let high = if q.z > -0.1 { 0.52 } else { 0.60 }
                        + 0.20 * noise(vec3(q.x.signum(), q.z.signum(), 0.0) * 7.7, self.seed + 2);
                    white = white.max(smooth(high + 0.012, high - 0.012, q.y + edge * 2.0));
                }
                // And often down the throat, along the edge of the dewlap.
                if !face && !limb && own(1) >= 0.3 {
                    let ahead = q.z - 0.815 - 0.83 * (q.y - 0.870) + 1.6 * edge;
                    white = white.max(smooth(0.045, 0.061, ahead) * smooth(0.74, 0.80, q.z));
                }
                white.max(smooth(
                    0.700,
                    0.672,
                    q.y + edge * 2.0 + 0.10 * noise(q * 4.0, self.seed + 3),
                ))
            }
            Breed::Simmental => {
                let mut white = patch(0.20) * smooth(1.25, 1.10, q.y + edge);
                if face {
                    // Red round the eye now and then.
                    let eye = m.distance(vec3(100.0, 128.0, -285.0));
                    white = smooth(-440.0, -425.0, m.z + 8.0 * p.w)
                        * smooth(38.0 * own(3) - 4.0, 38.0 * own(3) + 4.0, eye + 6.0 * p.w);
                }
                if limb {
                    white = white.max(smooth(0.50, 0.47, q.y + edge * 2.0));
                }
                white.max(smooth(0.71, 0.68, q.y + edge * 2.0))
            }
            Breed::Hereford => {
                let mut white = 0.0f32;
                if face {
                    white = smooth(-470.0, -440.0, m.z + 10.0 * p.w).min(smooth(
                        -60.0,
                        -30.0,
                        m.y + 0.18 * (m.z + 400.0) + 60.0,
                    ));
                }
                if p.on == bone::NAPE || p.on == bone::NECK || p.on == bone::CHEST {
                    // Down the throat to the brisket, and a line on the withers.
                    let throat = smooth(0.30, 0.65, p.n.y * -0.6 + p.n.z * 0.6 + p.w * 0.15)
                        * smooth(0.50, 0.60, q.z);
                    let crest = smooth(0.055, 0.035, q.x.abs() + edge)
                        * smooth(0.55, 0.85, p.n.y)
                        * smooth(0.45, 0.55, q.z);
                    white = throat.max(crest);
                }
                if limb {
                    white = white.max(smooth(0.42, 0.38, q.y + edge * 2.0));
                }
                white.max(smooth(0.72, 0.69, q.y + edge * 2.0))
            }
            _ => 0.0,
        }
    }

    fn cow_at(&self, breed: Breed, bull: bool, p: &Place) -> Spot {
        let (q, m) = (p.q, p.m);
        let limb = p.on >= bone::LEGS;
        let face = p.on == bone::HEAD;
        let base = match breed {
            Breed::Holstein | Breed::Angus => BLACK,
            Breed::Jersey => vec3(0.300, 0.150, 0.066),
            Breed::BrownSwiss => vec3(0.215, 0.148, 0.094),
            Breed::Hereford => vec3(0.165, 0.046, 0.018),
            Breed::Simmental => vec3(0.290, 0.105, 0.036),
            Breed::Highland => vec3(0.270, 0.098, 0.030),
        } * (0.88 + 0.26 * self.tint);
        let bright = base.max_element() > 0.05;
        let mut c = base * (1.0 + p.mottle);
        let mut hair = match breed {
            Breed::Highland => 0.085,
            Breed::Hereford | Breed::Angus => 0.013,
            _ => 0.0095,
        };
        if bright && !face {
            // Darker on the neck and the shoulder, paler under and inside.
            let front = smooth(0.35, 0.95, q.z) * if bull { 0.8 } else { 0.35 };
            blend(
                &mut c,
                base * 0.38,
                front * f32::from(u8::from(p.on <= bone::NAPE || q.y > 0.7)),
            );
            blend(
                &mut c,
                base * 1.5 + 0.03,
                smooth(0.86, 0.68, q.y + p.w * 0.02) * 0.55,
            );
        }
        if breed == Breed::Jersey || breed == Breed::BrownSwiss {
            if limb {
                let inside = smooth(0.15, 0.75, -p.n.x * q.x.signum());
                blend(&mut c, base * 1.7 + 0.08, inside * 0.7);
                if breed == Breed::Jersey {
                    blend(
                        &mut c,
                        base * 0.30,
                        smooth(0.52, 0.38, q.y) * smooth(0.0, 0.6, p.n.z) * 0.7,
                    );
                }
            }
            if face {
                let dark = smooth(95.0, 45.0, m.x + p.w * 8.0) * smooth(-330.0, -150.0, m.z);
                blend(&mut c, base * 0.42, dark * 0.75);
                let eye = m.distance(vec3(102.0, 128.0, -288.0));
                blend(
                    &mut c,
                    base * 1.7 + 0.08,
                    smooth(56.0, 34.0, eye + p.w * 6.0) * 0.8,
                );
            }
        }
        let white = self.white(breed, p);
        let clean = WHITE * (1.0 + 0.6 * p.mottle);
        blend(&mut c, clean, white);
        if limb || p.on <= bone::PELVIS {
            // What a meadow leaves on her legs.
            blend(
                &mut c,
                vec3(0.20, 0.145, 0.085),
                smooth(0.34, 0.06, q.y + p.w * 0.05) * 0.30,
            );
        }
        if limb {
            hair *= 1.0 - 0.45 * smooth(0.75, 0.45, q.y);
            // Knees and hocks are worn to grey skin where she lies on them.
            let at = if q.z > 0.0 {
                vec3(0.151 * q.x.signum(), 0.455, 0.505)
            } else {
                vec3(0.185 * q.x.signum(), 0.540, -0.800)
            };
            let worn = smooth(0.062, 0.040, q.distance(at) + 0.020 * p.w) * white;
            blend(&mut c, vec3(0.215, 0.165, 0.130), 0.75 * worn);
            hair *= 1.0 - 0.6 * worn;
        }
        // The udder is bare, pink and soft, with a little down.
        let milk = !bull
            && p.on == bone::PELVIS
            && q.x.abs() < 0.24 + 0.04 * smooth(0.80, 0.74, q.y)
            && q.z > -0.76
            && q.z < -0.10;
        if milk {
            // Its edge climbs from the belly to the fold of the flank.
            let high = 0.63 + 0.21 * smooth(-0.12, -0.38, q.z);
            let bare = smooth(high + 0.02, high - 0.02, q.y + edge_of(p));
            let floor = 0.65 - 0.131 * (1.28 - 0.52 * breed.beef());
            let teat = smooth(floor + 0.005, floor - 0.015, q.y);
            let skin = vec3(0.80, 0.675, 0.60).lerp(vec3(0.60, 0.36, 0.30), teat);
            blend(&mut c, skin * (1.0 + p.mottle), bare);
            hair *= 1.0 - 0.75 * bare - 0.25 * teat;
        }
        if p.on == bone::TAIL {
            hair *= 1.1;
        }
        let pale_nose = matches!(breed, Breed::Hereford | Breed::Simmental | Breed::Highland);
        if face {
            hair *= 1.0 - 0.45 * smooth(-430.0, -300.0, m.z);
            hair += 0.010 * smooth(-395.0, -440.0, m.z) * smooth(110.0, 170.0, m.y);
            // A pale band round the muzzle.
            if matches!(breed, Breed::Jersey | Breed::BrownSwiss) {
                let band = smooth(-104.0, -74.0, m.z + p.w * 8.0);
                blend(&mut c, vec3(0.66, 0.60, 0.51), band * 0.92);
            }
            hair *= 1.0 - 0.55 * smooth(-110.0, -40.0, m.z);
            let bare = mirror(m * vec3(0.70, 1.0, 1.0), p.w);
            if bare > 0.0 {
                // Fine plates with wet furrows between them.
                let plate = cells(m / 5.2, self.seed);
                let dark = vec3(0.020, 0.017, 0.017);
                let pink = vec3(0.47, 0.245, 0.195);
                let spot = smooth(
                    0.18,
                    0.30,
                    noise(m * 0.07, self.seed + 12) + 0.3 * noise(m * 0.2, self.seed + 13),
                );
                let own = if pale_nose {
                    pink
                } else if breed == Breed::Holstein {
                    // Slate, and pink where the white of the face runs into it.
                    let slate = vec3(0.0125, 0.0120, 0.0145);
                    pink.lerp(slate, 0.05 * spot + 0.95)
                } else {
                    dark
                };
                let skin = own * (0.72 + 0.50 * plate);
                blend(&mut c, skin, bare);
                hair *= 1.0 - bare;
                return Spot {
                    colour: c,
                    hair,
                    rough: 0.62 - 0.36 * bare,
                };
            }
        }
        if let Some(horn) = self.hoof(p, white > 0.5 || pale_nose) {
            return horn;
        }
        Spot {
            colour: c,
            hair,
            rough: 0.62,
        }
    }

    /// The horn of a hoof with its rings: `None` above it.
    fn hoof(&self, p: &Place, pale: bool) -> Option<Spot> {
        if p.on < bone::LEGS {
            return None;
        }
        let foot = p.bones[p.on];
        let toe = foot.tail / self.size;
        let q = p.q;
        // The edge of the hair slants down from the front to the heel.
        let edge = 0.082 - 0.30 * (toe.z - 0.060 - q.z).max(0.0);
        let dew = q.y < 0.117 && q.z < toe.z - 0.151 + 0.35 * (q.y - 0.105);
        if q.y > edge + p.w * 0.004 && !dew {
            return None;
        }
        let horn = if pale {
            vec3(0.200, 0.140, 0.092)
        } else {
            vec3(0.045, 0.036, 0.031)
        };
        let ring = 1.0 + 0.22 * noise(vec3(q.x * 9.0, q.y * 170.0 + q.z * 30.0, 0.0), self.seed);
        let mud = smooth(0.030, 0.004, q.y + p.w * 0.01);
        Some(Spot {
            colour: (horn * ring).lerp(vec3(0.10, 0.072, 0.045), 0.6 * mud),
            hair: 0.0,
            rough: 0.46 + 0.3 * mud,
        })
    }

    pub(crate) fn stock_ear(&self, coat: &Coat, across: f32, up: f32, inside: bool) -> Spot {
        let rim = smooth(0.62, 0.95, across.abs()).max(smooth(0.78, 0.98, up));
        let breed = match coat.kind {
            Kind::Cow(breed) => breed,
            Kind::Boar | Kind::Bison | Kind::Buffalo | Kind::Gnu | Kind::Gazelle | Kind::Giraffe | Kind::Bighorn | Kind::Llama => {
                let (back, front, long) = match coat.kind {
                    Kind::Boar => (vec3(0.022, 0.017, 0.014), vec3(0.125, 0.078, 0.060), 0.050),
                    Kind::Bison => (vec3(0.022, 0.013, 0.009), vec3(0.030, 0.019, 0.013), 0.060),
                    Kind::Bighorn => (vec3(0.220, 0.145, 0.095), vec3(0.420, 0.340, 0.270), 0.012),
                    Kind::Llama => (vec3(0.115, 0.055, 0.030), vec3(0.190, 0.125, 0.095), 0.014),
                    Kind::Gazelle => {
                        // Grey, and black down in the cup: a stem that runs out
                        // into three frayed fingers between combs of white hair.
                        let q = vec2(across, 2.4 * up);
                        let fray = 0.05 * noise(vec3(across * 4.0, up * 34.0, 3.0), self.seed + 77) + 0.04 * noise(vec3(across * 9.0, up * 70.0, 5.0), self.seed + 78);
                        let finger = |a: Vec2, b: Vec2, wide: [f32; 2]| {
                            let t = ((q - a).dot(b - a) / a.distance_squared(b)).clamp(0.0, 1.0);
                            q.distance(a.lerp(b, t)) - wide[0] - (wide[1] - wide[0]) * t
                        };
                        let far = finger(vec2(0.10, 0.10), vec2(0.06, 0.95), [0.16, 0.40])
                            .min(finger(vec2(0.04, 0.90), vec2(-0.02, 2.00), [0.38, 0.09]))
                            .min(finger(vec2(0.14, 0.80), vec2(0.54, 1.62), [0.30, 0.07]))
                            .min(finger(vec2(-0.05, 0.70), vec2(-0.60, 1.35), [0.30, 0.07]));
                        let within = vec3(0.400, 0.435, 0.455).lerp(vec3(0.016, 0.013, 0.012), 0.97 * smooth(0.05, -0.04, far + fray));
                        (vec3(0.440, 0.465, 0.480), within, 0.010)
                    }
                    Kind::Giraffe => {
                        // White, with a patch of long black hair down in the cup.
                        let q = vec3(across * 5.0, up * 4.0, 7.0);
                        let fray = 0.16 * noise(q, self.seed + 73) + 0.10 * noise(q * vec3(4.0, 1.0, 1.0), self.seed + 74);
                        let dark = smooth(0.62, 0.30, Vec2::new(across / 0.80, (up - 0.36) / 0.52).length() * 0.62 + fray);
                        let within = vec3(0.74, 0.70, 0.65).lerp(vec3(0.010, 0.008, 0.008), 0.985 * dark);
                        (vec3(0.70, 0.64, 0.57), within, 0.012)
                    }
                    Kind::Gnu => {
                        // Tan hair in long strokes, with the dark skin between them.
                        let fray = 0.10 * (across * 33.0 + 7.0 * up).sin();
                        let bar = smooth(0.18, 0.06, (across.abs() - 0.34 + 0.16 * up).abs() + fray) * smooth(0.92, 0.66, up + fray);
                        let within = vec3(0.520, 0.375, 0.250).lerp(vec3(0.045, 0.032, 0.026), 0.88 * bar);
                        (vec3(0.095, 0.064, 0.045), within, 0.016)
                    }
                    _ => (vec3(0.040, 0.036, 0.034), vec3(0.115, 0.080, 0.068), 0.028),
                };
                // A boar's cup stands open: short fur all over, and the long
                // bristles only at the tip.
                let long = match coat.kind {
                    Kind::Boar => 0.018 + 0.042 * smooth(0.62, 0.95, up),
                    _ => long,
                };
                // Dark ribs fan out inside the broad ear of a buffalo.
                let ribs = if coat.kind == Kind::Buffalo {
                    let fan = (across * 9.0 / (0.5 + 0.5 * up) + 1.5).sin();
                    0.55 * smooth(0.55, 0.95, fan) * smooth(0.10, 0.30, up)
                } else {
                    0.0
                };
                return Spot {
                    colour: if inside {
                        front.lerp(back, (0.6 * rim).max(ribs))
                    } else {
                        back
                    },
                    hair: long
                        * (if inside {
                            0.12 + 0.70 * rim
                        } else {
                            0.25 + 0.75 * rim
                        })
                        * self.size,
                    rough: 0.60,
                };
            }
            Kind::Pig(breed) => {
                let dark = matches!(breed, Sty::Saddleback | Sty::Berkshire);
                let red = breed == Sty::Duroc;
                // Down in the cup it is dark, and earth and wax lie there.
                let q = vec3(across * 3.0, up * 4.0, 0.0);
                let ragged =
                    0.30 * noise(q, self.seed + 71) + 0.15 * noise(q * 3.0, self.seed + 72);
                let deep = Vec2::new(
                    (across - 0.02 - 0.7 * (up - 0.34)) / 0.55,
                    (up - 0.34) / 0.42,
                )
                .length();
                // Flushed round it, and paler out to the lobe.
                let flush = smooth(2.2, 0.7, deep + ragged);
                let deep = smooth(1.15, 0.12, deep + 1.5 * ragged);
                // Dusky at the edges, where the sun and the flies get at it.
                let dusk = 0.5 * rim * smooth(0.1, 0.9, 0.5 + ragged * 2.0);
                let thin = vec3(0.70, 0.300, 0.270)
                    .lerp(vec3(0.400, 0.115, 0.105), 0.90 * flush)
                    .lerp(vec3(0.300, 0.190, 0.140), dusk)
                    // Brown at the shoulder of the front edge, pale at the tip.
                    .lerp(
                        vec3(0.250, 0.150, 0.100),
                        0.6 * smooth(0.45, 0.95, across) * smooth(0.40, 0.55, up),
                    )
                    .lerp(vec3(0.600, 0.440, 0.390), 0.9 * smooth(0.70, 0.90, up))
                    // Skin like the head's where it grows out of it.
                    .lerp(PINK, smooth(0.24, 0.08, up))
                    .lerp(vec3(0.014, 0.008, 0.009), 0.98 * deep);
                let c = match (dark, red) {
                    (true, _) => vec3(0.030, 0.026, 0.026),
                    (_, true) => vec3(0.230, 0.085, 0.040),
                    _ if inside => thin,
                    _ => PINK,
                };
                return Spot {
                    colour: c,
                    hair: if inside {
                        0.003 * (1.0 - deep) + 0.009 * rim.max(smooth(0.30, 0.14, up))
                    } else {
                        0.010
                    } * self.size,
                    rough: 0.50,
                };
            }
        };
        let base = match breed {
            Breed::Holstein | Breed::Angus => BLACK,
            Breed::Jersey => vec3(0.200, 0.100, 0.046),
            Breed::BrownSwiss => vec3(0.180, 0.124, 0.080),
            Breed::Hereford => vec3(0.165, 0.046, 0.018),
            Breed::Simmental => vec3(0.290, 0.105, 0.036),
            Breed::Highland => vec3(0.270, 0.098, 0.030),
        };
        let pink = vec3(0.40, 0.20, 0.155);
        let pale = match breed {
            Breed::BrownSwiss | Breed::Jersey => vec3(0.60, 0.52, 0.42),
            Breed::Holstein | Breed::Angus => BLACK * 3.0,
            _ => base * 1.3,
        };
        let c = if inside {
            // Black hair from both edges closes over the skin of a dark one.
            let over = if matches!(breed, Breed::Holstein | Breed::Angus) {
                0.90
            } else {
                0.45
            };
            pink.lerp(pale, over + (0.95 - over) * rim)
        } else {
            base
        };
        let long = if breed == Breed::Highland {
            0.10
        } else {
            0.026
        };
        Spot {
            colour: c,
            hair: if inside {
                long * (0.35 + 0.65 * rim)
            } else {
                0.010 + 0.35 * long * rim
            } * self.size,
            rough: 0.62,
        }
    }

    /// The colour of one lock on the tail or the poll.
    pub(crate) fn stock_lock(&self, coat: &Coat, tail: bool, id: u64) -> Spot {
        let shade = 0.80 + 0.45 * dice(self.seed + 21, id);
        let breed = match coat.kind {
            Kind::Cow(breed) => breed,
            kind => {
                let own = dice(self.seed + 22, id);
                let c = match kind {
                    Kind::Boar => {
                        vec3(0.020, 0.016, 0.013).lerp(vec3(0.110, 0.080, 0.052), 0.5 * own * own)
                    }
                    Kind::Bison if !tail => {
                        vec3(0.040, 0.037, 0.038).lerp(vec3(0.165, 0.150, 0.145), own * own)
                    }
                    Kind::Gnu if !tail && crate::wildebeest::beard(id).is_some() => {
                        // Straw under the chin, rust behind it.
                        let back = crate::wildebeest::beard(id).unwrap_or(0.0);
                        vec3(0.260, 0.160, 0.085)
                            .lerp(vec3(0.640, 0.510, 0.340), own.sqrt())
                            .lerp(vec3(0.150, 0.075, 0.040), 0.85 * smooth(0.35, 0.85, back))
                    }
                    Kind::Giraffe if !tail && crate::giraffe::mane(id) => {
                        vec3(0.170, 0.074, 0.034).lerp(vec3(0.420, 0.205, 0.095), own)
                    }
                    _ => vec3(0.014, 0.011, 0.010),
                };
                return Spot {
                    colour: c * shade,
                    hair: 0.030 * self.size,
                    // Wool does not shine.
                    rough: if matches!(kind, Kind::Bison) && !tail {
                        0.85
                    } else {
                        0.5
                    },
                };
            }
        };
        let c = match (breed, tail) {
            (Breed::Holstein | Breed::Simmental | Breed::Hereford, true)
            | (Breed::Hereford | Breed::Simmental, false) => WHITE * 0.9,
            // The tuft on the poll belongs to the blaze.
            (Breed::Holstein, false) if dice(self.seed, 81) >= 0.3 => WHITE * 0.9,
            (Breed::Angus | Breed::Holstein, _) => BLACK * 1.5,
            (Breed::Jersey, true) => BLACK * 2.0,
            (Breed::Jersey, false) => vec3(0.150, 0.075, 0.035),
            (Breed::BrownSwiss, _) => vec3(0.110, 0.075, 0.048),
            (Breed::Highland, _) => vec3(0.330, 0.130, 0.042),
        };
        Spot {
            colour: c * shade,
            hair: 0.030 * self.size,
            rough: 0.5,
        }
    }

    /// Colours of a horn at its root, along it and at its tip.
    pub(crate) fn horn(&self) -> [Vec3; 3] {
        match self.stock.map(|c| c.kind) {
            Some(Kind::Boar) => [
                vec3(0.30, 0.215, 0.120),
                vec3(0.62, 0.54, 0.40),
                vec3(0.66, 0.60, 0.48),
            ],
            Some(Kind::Bison) => [
                vec3(0.085, 0.078, 0.072),
                vec3(0.108, 0.106, 0.106),
                vec3(0.022, 0.019, 0.018),
            ],
            Some(Kind::Buffalo) => [
                vec3(0.165, 0.158, 0.148),
                vec3(0.040, 0.042, 0.047),
                vec3(0.018, 0.018, 0.019),
            ],
            Some(Kind::Gazelle) => [
                vec3(0.092, 0.078, 0.067),
                vec3(0.080, 0.070, 0.062),
                vec3(0.020, 0.017, 0.016),
            ],
            Some(Kind::Bighorn) => [
                vec3(0.260, 0.180, 0.105),
                vec3(0.330, 0.235, 0.140),
                vec3(0.190, 0.135, 0.085),
            ],
            Some(Kind::Gnu) => [
                vec3(0.105, 0.080, 0.061),
                vec3(0.070, 0.054, 0.043),
                vec3(0.018, 0.015, 0.014),
            ],
            _ => [
                vec3(0.30, 0.235, 0.155),
                vec3(0.50, 0.42, 0.30),
                vec3(0.030, 0.024, 0.020),
            ],
        }
    }

    /// Where along its horns the colour of the root goes over into the middle's.
    pub(crate) fn horn_turns(&self) -> [f32; 2] {
        if self.stock.is_some_and(|c| c.kind == Kind::Buffalo) { [0.26, 0.50] } else { [0.0, 0.40] }
    }

    /// How rough the roots of its horns are, thin as they are.
    pub(crate) fn gnarled(&self) -> f32 {
        if self.stock.is_some_and(|c| c.kind == Kind::Gnu) { 0.75 } else { 0.0 }
    }

    /// How many rings its horns have.
    pub(crate) fn ringed(&self) -> f32 {
        match self.stock.map(|c| c.kind) {
            Some(Kind::Gazelle) => 27.0,
            Some(Kind::Bighorn) => 44.0,
            _ => 0.0,
        }
    }

    /// The moist skin along the lips and in the nostrils.
    pub(crate) fn wet(&self) -> Vec3 {
        let dark = vec3(0.021, 0.017, 0.017);
        match self.stock.map(|c| c.kind) {
            Some(Kind::Cow(Breed::Hereford | Breed::Simmental | Breed::Highland)) => {
                vec3(0.36, 0.17, 0.135)
            }
            Some(Kind::Pig(b)) if !matches!(b, Sty::Saddleback | Sty::Berkshire) => {
                vec3(0.42, 0.185, 0.145)
            }
            // Its lips are hairy to the edge.
            Some(Kind::Giraffe) => vec3(0.110, 0.062, 0.040),
            _ => dark,
        }
    }

    /// The bare edge of the lids.
    pub(crate) fn lid(&self) -> Vec3 {
        match self.stock.map(|c| c.kind) {
            Some(Kind::Pig(Sty::LargeWhite | Sty::OldSpot)) => vec3(0.66, 0.430, 0.395),
            Some(Kind::Pig(Sty::Duroc)) => vec3(0.16, 0.070, 0.045),
            _ => vec3(0.009, 0.007, 0.0065),
        }
    }

    /// Whether its skin shows through a few thin hairs.
    pub fn sparse(&self) -> bool {
        matches!(self.stock.map(|c| c.kind), Some(Kind::Pig(_)))
    }

    /// What is left of the colour of a hair once it stands in its fur.
    pub(crate) fn deep_fur(&self) -> f32 {
        match self.stock.map(|c| c.kind) {
            Some(Kind::Bison) => 0.17,
            Some(Kind::Boar) => 0.27,
            Some(Kind::Buffalo) => 0.50,
            _ => 1.0,
        }
    }

    /// How pale a pig's bare skin is: 1 pink, 0 black.
    pub fn pale(&self) -> f32 {
        match self.stock.map(|c| c.kind) {
            Some(Kind::Pig(Sty::LargeWhite | Sty::OldSpot)) => 1.0,
            Some(Kind::Pig(Sty::Duroc)) => 0.4,
            _ => 0.0,
        }
    }

    /// Grizzled bristles: black at the root, straw at the tip.
    fn boar_at(&self, p: &Place) -> Spot {
        let (q, m) = (p.q, p.m);
        // The brow belongs to the face, whichever bone carries it.
        let face = p.on == bone::HEAD || (p.on == bone::NAPE && m.z > -420.0 && m.y > -60.0);
        let limb = p.on >= bone::LEGS;
        let dark = vec3(0.020, 0.016, 0.013);
        let straw = vec3(0.385, 0.232, 0.150) * (0.8 + 0.4 * self.tint);
        let salt = 0.5 + 0.32 * noise(q * vec3(90.0, 75.0, 55.0), self.seed + 6)
            + 0.18 * noise(q * vec3(230.0, 190.0, 150.0), self.seed + 7);
        let mut c = dark.lerp(straw, 0.18 + 0.68 * salt * salt) * (1.0 + 0.9 * p.mottle);
        // Darker along the ridge, paler low on the flank.
        blend(&mut c, dark, 0.65 * smooth(0.70, 0.90, q.y + 0.03 * p.w));
        let mut hair = 0.042 + 0.022 * smooth(0.60, 0.85, q.y) * smooth(-0.35, 0.10, q.z);
        if limb {
            // The legs turn black where they leave the body.
            blend(&mut c, dark, 0.95 * smooth(0.53, 0.38, q.y + 0.04 * p.w));
            hair *= 0.24 + 0.60 * smooth(0.30, 0.66, q.y);
            let toe = p.bones[p.on].tail / self.size;
            let high = 0.043 - 0.25 * (toe.z - 0.030 - q.z).max(0.0);
            let dew = q.y < 0.056 && q.z < toe.z - 0.080;
            if q.y < high + 0.002 * p.w || dew {
                let mud = smooth(0.030, 0.0, q.y + 0.01 * p.w);
                return Spot {
                    colour: vec3(0.038, 0.032, 0.028).lerp(vec3(0.10, 0.072, 0.045), 0.6 * mud),
                    hair: 0.0,
                    rough: 0.55,
                };
            }
        }
        if p.on == bone::TAIL {
            hair = 0.014;
            // Its tassel is pale.
            blend(&mut c, vec3(0.360, 0.270, 0.215), 0.7 * smooth(0.52, 0.42, q.y));
        }
        if face {
            // Pale from the corner of the mouth back over the cheek; the
            // snout, the brow and round the eye are nearly black.
            let cheek = smooth(-90.0, -150.0, m.z + 14.0 * p.w)
                * smooth(100.0, 60.0, m.y + 12.0 * p.w)
                * smooth(-330.0, -270.0, m.z);
            blend(
                &mut c,
                vec3(0.350, 0.235, 0.165),
                0.90 * cheek * (0.5 + 0.5 * salt),
            );
            let top =
                smooth(56.0, 30.0, m.x) * smooth(-70.0, -130.0, m.z) * smooth(-290.0, -220.0, m.z);
            blend(&mut c, straw * 1.15, 0.85 * top * (0.3 + 0.7 * salt));
            // The whole mask is silvery: pale tips on dark skin.
            let mask = smooth(-60.0, -110.0, m.z + 10.0 * p.w) * smooth(-300.0, -240.0, m.z);
            blend(
                &mut c,
                vec3(0.450, 0.330, 0.255),
                0.86 * mask * (0.40 + 0.60 * salt),
            );
            blend(&mut c, dark, 0.60 * smooth(-100.0, -45.0, m.z + 12.0 * p.w));
            // Brown skin shows through on the last of the snout.
            let snout = smooth(-60.0, -18.0, m.z + 8.0 * p.w);
            blend(&mut c, vec3(0.075, 0.052, 0.044), 0.65 * snout);
            // Dark rust between the ears.
            let crown =
                smooth(-125.0, -160.0, m.z + 14.0 * p.w) * smooth(138.0, 160.0, m.y + 8.0 * p.w);
            blend(&mut c, vec3(0.070, 0.040, 0.027), 0.90 * crown);
            // Dark round the corner of the mouth and the pouch of the tusk.
            let pouch = m.distance(vec3(48.0, 26.0, -92.0));
            blend(&mut c, dark, 0.85 * smooth(48.0, 24.0, pouch + 8.0 * p.w));
            let eye = m.distance(vec3(56.0, 106.0, -190.0));
            blend(&mut c, dark, 0.80 * smooth(40.0, 24.0, eye + 5.0 * p.w));
            let coat = hair;
            hair = 0.013 + 0.012 * smooth(-215.0, -310.0, m.z) + 0.018 * cheek + 0.016 * crown;
            // Nothing hangs over the eye.
            hair *= 0.35 + 0.65 * smooth(26.0, 60.0, eye);
            hair += (coat - hair) * smooth(-300.0, -410.0, m.z);
            hair *= 1.0 - 0.70 * snout;
            let disc = smooth(-5.0, 4.0, m.z - 0.22 * (m.y - 42.0) - 11.0);
            if disc > 0.0 {
                let pore = cells(vec3(m.x, m.y, 0.0) / 3.4, self.seed);
                let raw = vec3(0.030, 0.022, 0.020) * (0.75 + 0.35 * pore) * (1.0 + 1.5 * p.mottle);
                blend(&mut c, raw, disc);
                let soil = smooth(
                    0.10,
                    0.55,
                    noise(m * 0.09, self.seed + 15) + 0.4 * noise(m * 0.35, self.seed + 16),
                );
                blend(&mut c, vec3(0.085, 0.060, 0.040), soil * 0.5 * disc);
                hair *= 1.0 - disc;
                return Spot {
                    colour: c,
                    hair,
                    rough: 0.60 - 0.22 * disc * (1.0 - soil),
                };
            }
        }
        Spot {
            colour: c,
            hair,
            rough: 0.50,
        }
    }

    /// The two buffaloes. `bison` has a woolly front and a short-haired back;
    /// the other a thin black coat with old mud in it.
    fn wild_ox_at(&self, bison: bool, p: &Place) -> Spot {
        let (q, mut m) = (p.q, p.m);
        if bison {
            m.z = crate::buffalo::unblunt(m.z);
        }
        let face = p.on == bone::HEAD;
        let limb = p.on >= bone::LEGS;
        let fore = limb && q.z > 0.0;
        let edge = 0.05 * p.w + 0.02 * noise(q * 50.0, self.seed + 4);
        let (mut c, mut hair);
        if bison {
            let bare = vec3(0.092, 0.081, 0.075);
            let dark = vec3(0.086, 0.074, 0.069);
            let cape = vec3(0.115, 0.093, 0.080)
                .lerp(vec3(0.170, 0.108, 0.064), 0.7 * dice(self.seed, 83));
            // The cape ends in a line behind the shoulder.
            let front = smooth(-0.12, 0.18, q.z + edge - 0.12 * (q.y - 1.0));
            c = bare * (1.0 + 1.2 * p.mottle);
            // The wool itself grows shorter little by little, or it would end in
            // a step.
            let wool = smooth(-0.34, 0.24, q.z + edge - 0.12 * (q.y - 1.0));
            // Over the hump it is short and crimped; it hangs only lower down.
            let hump = smooth(0.95, 1.35, q.y + edge) * smooth(0.95, 0.60, q.z);
            hair = 0.0065 + (0.0635 - 0.034 * hump) * wool;
            let clump = 0.5 + 0.5 * noise(q * vec3(13.0, 9.0, 13.0), self.seed + 5);
            let high = smooth(0.92, 1.30, q.y + edge) * smooth(0.95, 0.60, q.z);
            blend(&mut c, dark.lerp(cape, high) * (0.65 + 0.7 * clump), front);
            if limb {
                blend(&mut c, dark, smooth(0.95, 0.75, q.y) * 0.8);
                hair = if fore {
                    0.026 + 0.104 * smooth(0.16, 0.62, q.y)
                } else {
                    hair.clamp(0.0075, 0.012)
                };
            }
            if face || p.on == bone::NAPE {
                // The head is the blackest of it.
                let black = vec3(0.062, 0.057, 0.056);
                c = black.lerp(vec3(0.112, 0.082, 0.066), smooth(40.0, 150.0, m.y) * clump);
                hair = 0.046 + 0.046 * smooth(-140.0, -330.0, m.z);
                hair *= 0.25 + 0.75 * smooth(-40.0, -90.0, m.z);
                let eye = (m - vec3(130.0, 118.0, -268.0)).length();
                hair *= 0.06 + 0.94 * smooth(40.0, 88.0, eye);
                // Bare grey lids stand out of the black wool.
                blend(&mut c, vec3(0.082, 0.070, 0.063), 0.6 * smooth(46.0, 26.0, eye));
            }
        } else {
            c = vec3(0.064, 0.061, 0.062) * (1.0 + 1.6 * p.mottle) * if face { 0.72 } else { 1.0 };
            hair = 0.0075;
            // Dust and dry mud, thickest on the back and the flank.
            let cake = noise(q * 3.2, self.seed + 14)
                + 0.5 * noise(q * 9.0, self.seed + 15)
                + 0.25 * noise(q * 31.0, self.seed + 16);
            let mud = smooth(-0.05, 0.45, cake + 0.25 * smooth(0.9, 1.35, q.y));
            blend(
                &mut c,
                vec3(0.150, 0.130, 0.112),
                mud * if face { 0.15 } else { 0.34 },
            );
            // Reddish skin shows under the belly and between the legs.
            let under = smooth(-0.35, -0.9, p.n.y) * smooth(0.55, 0.75, q.y);
            if !face {
                blend(&mut c, vec3(0.170, 0.088, 0.054), 0.65 * under);
            }
            if face {
                hair = 0.0065;
                let eye = m.distance(vec3(106.0, 126.0, -285.0));
                blend(
                    &mut c,
                    vec3(0.165, 0.148, 0.138),
                    0.6 * smooth(52.0, 30.0, eye + 6.0 * p.w),
                );
                // Folds of old skin run round the eye.
                let ring = ((eye + 9.0 * noise(m * 0.05, self.seed + 21)) * 0.95).sin();
                let folds =
                    smooth(0.35, 0.95, ring) * smooth(66.0, 44.0, eye) * smooth(20.0, 28.0, eye);
                blend(&mut c, vec3(0.018, 0.016, 0.016), 0.75 * folds);
                // And across the bridge of the nose, over the wet skin.
                let ring =
                    ((m.z + 0.25 * m.y + 6.0 * noise(m * 0.06, self.seed + 22)) * 0.85).sin();
                let folds = smooth(0.45, 0.95, ring)
                    * smooth(-150.0, -120.0, m.z)
                    * smooth(-62.0, -84.0, m.z);
                blend(
                    &mut c,
                    vec3(0.020, 0.018, 0.018),
                    0.55 * folds * smooth(50.0, 80.0, m.y),
                );
                // Hair hangs from the jaw.
                hair += 0.035 * smooth(-20.0, -70.0, m.y);
            } else if p.on <= bone::NAPE {
                hair += 0.008 * smooth(-0.35, -0.95, p.n.y);
            }
        }
        if p.on == bone::TAIL {
            hair = 0.012;
        }
        if limb {
            blend(
                &mut c,
                vec3(0.120, 0.092, 0.064),
                smooth(0.30, 0.05, q.y + 0.05 * p.w) * 0.35,
            );
            if let Some(horn) = self.hoof(p, false) {
                return horn;
            }
        }
        if face {
            let bare = mirror(m * vec3(if bison { 1.0 } else { 0.76 }, 1.0, 1.0), p.w);
            if bare > 0.0 {
                let plate = cells(m / 5.2, self.seed);
                blend(
                    &mut c,
                    vec3(0.034, 0.030, 0.030) * (0.7 + 0.6 * plate),
                    bare,
                );
                hair *= 1.0 - bare;
                return Spot {
                    colour: c,
                    hair,
                    rough: 0.62 - 0.38 * bare,
                };
            }
        }
        Spot {
            colour: c,
            hair,
            rough: if bison { 0.85 } else { 0.60 },
        }
    }

    /// Cinnamon above and white below, with a black band between them, and a
    /// face striped in white, black and red.
    /// How far inside a dark patch: below 0 on the pale net between them. The
    /// patches are `wide` metres from one to the next, with ragged lobes.
    fn patches(&self, q: Vec3, wide: f32, k: u64) -> (f32, f32) {
        let p = q / wide;
        let shift = |f: f32, n: u64| {
            vec3(
                noise(p * f, self.seed + n),
                noise(p * f + 7.1, self.seed + n),
                noise(p * f - 3.7, self.seed + n),
            )
        };
        let bent = p + shift(1.7, k) * 0.34 + shift(4.6, k + 1) * 0.12;
        let (gap, own) = crate::croc::cells(bent + 31.0);
        let ragged = 0.13 * noise(p * 5.2, self.seed + k + 2) + 0.07 * noise(p * 12.0, self.seed + k + 3);
        (gap - 0.12 + ragged, own)
    }

    /// The patches of a giraffe, `wide` metres from one to the next, with a
    /// net between them that is as wide everywhere: how far inside one, in
    /// shares of `wide`, and its own number. `net` is half as wide as the net.
    fn quilt(&self, q: Vec3, wide: f32, k: u64, net: f32) -> (f32, f32) {
        let p = q / wide;
        let sway = |f: f32, n: u64| {
            vec3(
                noise(p * f, self.seed + n),
                noise(p * f + 7.1, self.seed + n),
                noise(p * f - 3.7, self.seed + n),
            )
        };
        let p = p + 0.10 * sway(1.6, k) + 0.045 * sway(4.5, k + 1);
        let cell = p.floor();
        let mut mids = [(Vec3::ZERO, 9.0f32, 0u64); 27];
        let mut own = 0;
        for i in 0..27 {
            let at = cell + vec3((i % 3) as f32, (i / 3 % 3) as f32, (i / 9) as f32) - Vec3::ONE;
            let id = (at.x as i64 * 73_856_093) ^ (at.y as i64 * 19_349_663) ^ (at.z as i64 * 83_492_791);
            let id = id as u64 & 0xffff_ffff;
            let own_at = |n: u64| 0.14 + 0.72 * dice(self.seed + k + n, id);
            let mid = at + vec3(own_at(1), own_at(2), own_at(3));
            mids[i] = (mid, (p - mid).length_squared(), id);
            if mids[i].1 < mids[own].1 {
                own = i;
            }
        }
        let mine = mids[own].0;
        let gap = mids
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != own)
            .map(|(_, m)| (0.5 * (mine + m.0) - p).dot((m.0 - mine).normalize_or_zero()))
            .fold(9.0, f32::min);
        // Notches cut into its edge.
        let ragged = 0.075 * noise(p * 4.6, self.seed + k + 2) + 0.035 * noise(p * 11.0, self.seed + k + 3);
        (gap - net + ragged, dice(self.seed + k + 5, mids[own].2))
    }

    /// Single spots, about `wide` metres from one to the next and none like
    /// another: how far inside one, in shares of `wide`, and its own number.
    fn spots(&self, q: Vec3, wide: f32, k: u64) -> (f32, f32) {
        let p = q / wide;
        let p = p + 0.16 * vec3(noise(p * 1.7, self.seed + k), noise(p * 1.7 + 5.3, self.seed + k), noise(p * 1.7 - 2.9, self.seed + k));
        let cell = p.floor();
        let mut best = (-1.0f32, 0.0);
        for i in 0..27 {
            let at = cell + vec3((i % 3) as f32, (i / 3 % 3) as f32, (i / 9) as f32) - Vec3::ONE;
            let id = (at.x as i64 * 73_856_093) ^ (at.y as i64 * 19_349_663) ^ (at.z as i64 * 83_492_791);
            let own = |n: u64| dice(self.seed + k + n, id as u64 & 0xffff_ffff);
            let mid = at + vec3(0.2 + 0.6 * own(1), 0.2 + 0.6 * own(2), 0.2 + 0.6 * own(3));
            let inside = 0.47 + 0.16 * own(4) - (p - mid).length();
            if inside > best.0 {
                best = (inside, own(5));
            }
        }
        let ragged = 0.12 * noise(p * 3.2, self.seed + k + 6) + 0.06 * noise(p * 10.0, self.seed + k + 7);
        (best.0 + ragged, best.1)
    }

    fn giraffe_at(&self, p: &Place) -> Spot {
        let q = p.q;
        if p.on == bone::HEAD {
            return self.giraffe_face(p);
        }
        let limb = p.on >= bone::LEGS;
        let neck = smooth(2.35, 2.95, q.y + 0.35 * (q.z - 0.6)) * smooth(0.45, 0.80, q.z);
        let cream = vec3(0.640, 0.490, 0.335).lerp(vec3(0.560, 0.440, 0.320), neck) * (1.0 + 0.6 * p.mottle);
        // Greyer towards the head, as the face is.
        let near = smooth(3.02, 3.42, q.y) * neck;
        let cream = cream.lerp(vec3(0.380, 0.330, 0.298) * (1.0 + 0.9 * p.mottle), near);
        // Rust brown on the body, darker up the neck.
        let brown = vec3(0.170, 0.080, 0.037).lerp(vec3(0.090, 0.043, 0.024), neck).lerp(vec3(0.032, 0.019, 0.015), near);
        // Counted on four photographs from the side: a dozen from breast to
        // rump, larger ones on the neck, small ones down the legs, and always
        // a narrow net between them.
        let body = self.quilt(q * vec3(0.4, 1.0, 1.0), 0.128, 40, 0.066);
        let mut high = self.quilt(q * vec3(0.5, 0.85, 1.0), 0.128, 50, 0.105);
        // Near the head they come apart into rounder spots.
        let round = self.spots(q * vec3(1.0, 0.80, 0.90), 0.076, 54);
        high.0 += (round.0 - 0.05 - high.0) * smooth(3.10, 3.40, q.y);
        let low = self.quilt(q * vec3(0.8, 0.9, 1.0), 0.066, 60, 0.095);
        let leg = if limb { smooth(1.55, 1.20, q.y) } else { 0.0 };
        let up = smooth(0.60, 0.90, q.z + 0.6 * (q.y - 2.5)) * (1.0 - leg);
        // Tan down the legs.
        let mut c = cream.lerp(vec3(0.400, 0.255, 0.145) * (1.0 + 0.6 * p.mottle), 0.8 * leg);
        let depth = body.0 * (1.0 - leg - up).max(0.0) + low.0 * leg + high.0 * up;
        let own = if leg > 0.5 {
            low.1
        } else if up > 0.5 {
            high.1
        } else {
            body.1
        };
        // Thinner under the belly, inside the legs and down to the feet.
        let under = smooth(-0.35, -0.90, p.n.y) * smooth(1.90, 1.55, q.y);
        let within = smooth(0.1, 0.7, -p.n.x * q.x.signum()) * smooth(1.90, 1.70, q.y);
        let depth = depth - 0.45 * under - 0.50 * within - 0.16 * smooth(0.75, 0.20, q.y) * leg;
        c = c.lerp(vec3(0.600, 0.500, 0.390) * (1.0 + 0.6 * p.mottle), 0.7 * under.max(0.7 * within));
        let dark = smooth(-0.030, 0.030, depth);
        // Many are darkest in the middle, and no two alike.
        let deep = smooth(0.05, 0.36, depth + 0.10 * p.w);
        let patch = brown * (0.75 + 0.60 * own) * (1.0 - 0.45 * deep) * (1.0 + 1.2 * p.mottle);
        let faint = 1.0 - 0.45 * smooth(0.60, 0.20, q.y) * leg;
        blend(&mut c, patch, dark * faint);
        // Behind the jaw and below the ear the loose skin hangs in folds that
        // run down the neck, each a dark line of its own length.
        let across = q.z + 0.55 * (q.y - 3.40) + 0.010 * noise(q * 14.0, self.seed + 21);
        let line = noise(vec3(across * 150.0, q.y * 3.2, q.x * 5.0), self.seed + 22) + 0.35 * noise(vec3(across * 290.0, q.y * 6.0, 0.0), self.seed + 23);
        c *= 1.0 - 0.55 * smooth(0.12, 0.42, line) * smooth(3.24, 3.42, q.y) * neck;
        let mut hair = 0.012 - 0.006 * neck;
        if p.on == bone::TAIL {
            hair = 0.014;
        }
        if limb {
            hair = 0.010;
            let foot = p.bones[p.on].tail / self.size;
            let rim = 0.128 - 0.30 * (foot.z - 0.085 - q.z).max(0.0);
            if q.y < rim + p.w * 0.005 {
                let ring = 1.0 + 0.22 * noise(vec3(q.x * 5.0, q.y * 90.0 + q.z * 18.0, 0.0), self.seed);
                let dust = smooth(0.06, 0.0, q.y + 0.02 * p.w);
                return Spot {
                    colour: (vec3(0.070, 0.054, 0.043) * ring).lerp(vec3(0.21, 0.145, 0.088), 0.55 * dust),
                    hair: 0.0,
                    rough: 0.55,
                };
            }
        }
        Spot { colour: c, hair, rough: 0.58 }
    }

    fn giraffe_face(&self, p: &Place) -> Spot {
        // Out, up and ahead in millimetres.
        let m = p.m;
        let grain = noise(m * 0.10, self.seed + 4);
        let broad = noise(m * 0.022, self.seed + 5);
        // Hairs of two colours stand mixed wherever one patch goes over into
        // the next, in short strokes that run to the back.
        let tick = noise(m * vec3(0.42, 0.42, 0.15), self.seed + 9);
        let fleck = noise(m * vec3(0.90, 0.90, 0.36), self.seed + 10);
        let edge = 7.0 * p.w + 4.0 * grain + 7.0 * tick + 5.0 * fleck;
        let along = -m.z;
        let mut c = vec3(0.325, 0.284, 0.262) * (1.0 + 0.8 * p.mottle + 0.45 * tick + 0.30 * fleck);
        // The bridge and the brow are tan to rust, with a dark blaze down the middle.
        let top = 55.0 + 0.74 * (along - 64.0).clamp(0.0, 275.0);
        let dusk = smooth(104.0, 52.0, top - m.y + 1.3 * edge + 22.0 * broad) * smooth(560.0, 470.0, along);
        let fox = smooth(-0.35, 0.45, noise(m * vec3(0.05, 0.05, 0.016), self.seed + 8) + 0.4 * grain + 0.7 * tick + 0.4 * fleck);
        blend(&mut c, vec3(0.200, 0.128, 0.084).lerp(vec3(0.330, 0.165, 0.074), fox), 0.90 * dusk);
        let blotch = smooth(0.10, 0.26, noise(m * vec3(0.030, 0.034, 0.020), self.seed + 6) + 0.25 * grain + 0.35 * tick);
        let wide = 34.0 + 18.0 * smooth(230.0, 330.0, along) - 60.0 * smooth(372.0, 420.0, along);
        let blaze = smooth(wide + 13.0, wide - 9.0, m.x + 1.2 * edge + 13.0 * broad);
        let brow = smooth(250.0, 290.0, along) * smooth(400.0, 372.0, along);
        blend(&mut c, vec3(0.010, 0.008, 0.008) * (1.0 + 0.5 * grain), (0.95 * dusk).max(0.95 * brow * smooth(130.0, 160.0, m.y)) * blaze.max(0.75 * blotch));
        // Dark grey round the muzzle.
        let nose = smooth(262.0, 120.0, along + 1.5 * edge + 26.0 * broad) * smooth(-26.0, 4.0, m.y + edge);
        blend(&mut c, vec3(0.088, 0.068, 0.060) * (1.0 + 0.5 * grain + 0.9 * tick + 0.5 * fleck), 0.88 * nose * (1.0 - 0.85 * dusk * blaze));
        // Rust on the lips and the chin.
        let lip = smooth(74.0, 44.0, along + 0.60 * m.y.max(0.0) + 0.25 * m.x.abs() + edge + 9.0 * broad).max(smooth(-8.0, -20.0, m.y + 0.5 * edge) * smooth(165.0, 120.0, along + edge));
        blend(&mut c, vec3(0.370, 0.140, 0.046) * (1.0 + 0.8 * grain + 0.5 * tick), 0.94 * lip);
        // A dark pore under each whisker.
        let pore = self.patches(m * 0.001, 0.0095, 90);
        blend(&mut c, vec3(0.040, 0.018, 0.012), 0.75 * lip.max(0.6 * nose * smooth(150.0, 110.0, along)) * smooth(0.20, 0.32, pore.0) * smooth(0.35, 0.55, pore.1));
        // Loose skin over the cheek teeth lies in long folds with dark lines.
        let run = vec3(m.x * 0.02, (m.y - 0.36 * (along - 130.0)) * 0.105, along * 0.011);
        let fold = smooth(0.02, 0.26, noise(run, self.seed + 7) + 0.25 * grain);
        let side = smooth(110.0, 160.0, along) * smooth(330.0, 270.0, along) * smooth(16.0, -10.0, (m.y - 0.36 * (along - 130.0) - 24.0).abs() - 26.0);
        blend(&mut c, vec3(0.120, 0.074, 0.054), 0.40 * fold * side);
        // Small dark spots on the cheek, bigger towards the neck.
        let big = self.spots(m * 0.001, 0.036, 70);
        let fine = self.spots(m * vec3(1.0, 0.80, 1.0) * 0.001, 0.0195, 80);
        let behind = smooth(378.0, 392.0, along + 0.15 * (m.y - 116.0)) * smooth(34.0, 58.0, m.y);
        let (inside, own) = if behind > 0.5 { fine } else { big };
        let inside = inside - 0.05 * behind;
        let cheek = smooth(150.0, 215.0, along + 2.0 * edge - 0.5 * (m.y - 10.0).max(0.0)) * (1.0 - 0.8 * dusk).max(0.95 * behind) * smooth(-74.0, -50.0, m.y + edge);
        // No spots by the eye; its lids have their own colours, in `lids`.
        let (z, y) = (m.z + 362.0, m.y - 116.0);
        let patch = vec2((z + 0.28 * y) / 47.0, (y - 0.26 * z) / if y > 0.26 * z { 10.0 } else { 11.5 }).length();
        let back = smooth(0.0, -25.0, z);
        let near = smooth(2.5 - 1.0 * back, 2.0 - 0.75 * back, patch);
        blend(&mut c, vec3(0.026, 0.016, 0.014) * (0.7 + 0.7 * own), 0.98 * cheek * (1.0 - near) * smooth(0.03, 0.08, inside));
        // Folds of skin over the eye, in bows round it, and across the nose
        // behind the nostrils.
        let far = vec2((z + 4.0) / 1.45, y).length() + 2.2 * grain + 4.0 * broad;
        let bow = smooth(0.25, 0.95, (far * 0.80).sin()) * smooth(27.0, 33.0, far) * smooth(84.0, 60.0, far) * smooth(4.0, 18.0, y - 0.2 * z);
        let across = smooth(0.35, 0.95, ((along + 0.35 * m.y + 3.0 * grain + 6.0 * broad) * 0.72).sin())
            * smooth(100.0, 112.0, along) * smooth(158.0, 132.0, along) * smooth(30.0, 48.0, m.y);
        c *= 1.0 - 0.72 * bow.max(0.8 * across);
        // White at the root of the ear.
        blend(&mut c, vec3(0.48, 0.43, 0.39) * (1.0 + 0.5 * tick), 0.60 * smooth(48.0, 24.0, vec3(m.x - 100.0, m.y - 105.0, m.z + 500.0).length() + edge));
        // A pale swollen rim round the nostril.
        let hole = vec2(((-m.z - 75.0) * 0.76 + (m.y - 42.0) * 0.64) / 34.0, ((m.z + 75.0) * 0.64 + (m.y - 42.0) * 0.76) / 16.5).length();
        blend(&mut c, vec3(0.330, 0.178, 0.084), 0.75 * smooth(1.02, 0.84, hole) * smooth(9.0, 17.0, m.x + 0.4 * edge));
        let slit = vec2(((-m.z - 75.0) * 0.76 + (m.y - 42.0) * 0.64) / 31.0, ((m.z + 75.0) * 0.64 + (m.y - 42.0) * 0.76) / 12.5).length();
        blend(&mut c, vec3(0.014, 0.010, 0.010), smooth(1.0, 0.80, slit) * smooth(7.0, 11.0, m.x));
        // The horns: brown, then black at the end, as is the knob between them.
        let horn = smooth(205.0, 232.0, m.y + edge) * smooth(395.0, 420.0, along);
        blend(&mut c, vec3(0.210, 0.112, 0.062), 0.85 * horn);
        blend(&mut c, vec3(0.020, 0.016, 0.015), smooth(230.0, 266.0, m.y + 1.6 * edge) * horn);
        blend(&mut c, vec3(0.030, 0.022, 0.019), 0.85 * smooth(228.0, 240.0, m.y + 0.6 * edge) * smooth(395.0, 380.0, along));
        // The crest behind them is brown, and darkest where the mane begins.
        let crest = smooth(425.0, 465.0, along + edge) * smooth(150.0, 192.0, m.y + 1.2 * edge) * (1.0 - horn);
        blend(&mut c, vec3(0.205, 0.105, 0.058).lerp(vec3(0.045, 0.026, 0.020), smooth(500.0, 560.0, along + edge)), 0.86 * crest);
        // Short on the muzzle, longer behind.
        let hair = (0.0036 + 0.0046 * smooth(120.0, 380.0, along)) * (0.40 + 0.60 * smooth(0.95, 1.3, patch)) + 0.008 * smooth(244.0, 270.0, m.y) * horn + 0.006 * smooth(228.0, 244.0, m.y) * smooth(395.0, 380.0, along);
        Spot { colour: c, hair, rough: 0.58 }
    }

    /// What is bare below the hair of a cloven foot, if the point lies there.
    fn hoofed(&self, p: &Place, high: f32) -> Option<Spot> {
        let foot = p.bones[p.on].tail / self.size;
        let rim = high - 0.30 * (foot.z - 0.026 - p.q.z).max(0.0);
        (p.q.y < rim + p.w * 0.002).then_some(Spot {
            colour: vec3(0.036, 0.029, 0.025) * (1.0 + 0.2 * p.w),
            hair: 0.0,
            rough: 0.45,
        })
    }

    /// Brown, darker on the legs, with a white rump, a white muzzle and white
    /// down the back of every leg.
    fn bighorn_at(&self, p: &Place) -> Spot {
        let (q, m) = (p.q, p.m);
        let coat = vec3(0.225, 0.165, 0.120).lerp(vec3(0.300, 0.230, 0.172), self.tint) * (1.0 + 0.7 * p.mottle);
        let dark = vec3(0.075, 0.045, 0.030) * (1.0 + 0.9 * p.mottle);
        let white = vec3(0.780, 0.720, 0.620) * (1.0 + 0.4 * p.mottle);
        let edge = 0.012 * p.w + 0.006 * noise(q * vec3(60.0, 60.0, 30.0), self.seed + 4);
        if p.on == bone::HEAD {
            let mut c = coat.lerp(coat * 1.25, smooth(-40.0, -160.0, m.z));
            blend(&mut c, white, smooth(-62.0, -36.0, m.z + 260.0 * edge));
            // Dark between white muzzle and eye, and the wet skin of the nose.
            blend(&mut c, dark, 0.35 * smooth(26.0, 10.0, (m.z + 92.0).abs()));
            let nose = smooth(1.15, 0.85, vec3(m.x / 16.0, (m.y - 33.0) / 9.0, (m.z + 4.0) / 12.0).length());
            blend(&mut c, vec3(0.030, 0.022, 0.020), 0.9 * nose);
            let hair = (0.006 + 0.012 * smooth(-150.0, -260.0, m.z)) * (1.0 - nose);
            return Spot { colour: c, hair, rough: 0.62 };
        }
        if p.on == bone::TAIL {
            return Spot { colour: dark, hair: 0.018, rough: 0.62 };
        }
        let mut c = coat;
        let mut hair = 0.024;
        // The rump: a round white patch seen from behind.
        let far = vec3(q.x * 1.05, (q.y - 0.800) * 0.88, (q.z + 0.600) * 0.95).length() + edge;
        let limb = p.on >= bone::LEGS;
        if limb {
            let low = smooth(0.66, 0.46, q.y + edge);
            blend(&mut c, dark, 0.60 * low);
            let back = smooth(0.15, 0.65, -p.n.z + 0.15 * p.w);
            let inner = smooth(0.2, 0.7, -p.n.x * q.x.signum());
            blend(&mut c, white, back.max(0.45 * inner) * smooth(0.58, 0.46, q.y));
            hair = 0.010 + 0.012 * smooth(0.45, 0.62, q.y);
            if let Some(bare) = self.hoofed(p, 0.052) {
                return bare;
            }
        } else {
            blend(&mut c, white, 0.85 * smooth(-0.70, -0.92, p.n.y) * smooth(0.62, 0.56, q.y));
            // Darker down the throat.
            if q.z > 0.40 {
                blend(&mut c, dark, 0.45 * smooth(0.1, 0.8, p.n.z - p.n.y));
                hair = 0.028;
            }
        }
        if q.z < -0.25 {
            blend(&mut c, white, smooth(0.232, 0.212, far));
        }
        Spot { colour: c, hair, rough: 0.66 }
    }

    /// Wool in long locks on neck and trunk, short hair on face and legs.
    fn llama_at(&self, p: &Place) -> Spot {
        let (q, m) = (p.q, p.m);
        // One in three is white, the others are of some brown.
        let brown = vec3(0.150, 0.066, 0.036).lerp(vec3(0.250, 0.130, 0.070), self.tint);
        let base = if dice(self.seed, 880) < 0.33 { vec3(0.700, 0.620, 0.500) } else { brown };
        let lock = noise(q * vec3(26.0, 9.0, 26.0), self.seed + 5);
        let c = base * (1.0 + 0.9 * p.mottle + 0.22 * lock);
        let short = base * 0.55 * (1.0 + 0.7 * p.mottle);
        if p.on == bone::HEAD {
            let back = smooth(-150.0, -262.0, m.z + 14.0 * p.w);
            let mut c = short.lerp(c, back);
            blend(&mut c, base * 0.22, 0.8 * smooth(-90.0, -20.0, m.z));
            let nose = smooth(1.1, 0.8, vec3(m.x / 13.0, (m.y - 33.0) / 7.0, (m.z + 3.0) / 9.0).length());
            blend(&mut c, vec3(0.026, 0.020, 0.018), 0.9 * nose);
            return Spot { colour: c, hair: (0.006 + 0.026 * back * back) * (1.0 - nose), rough: 0.66 };
        }
        if p.on >= bone::LEGS {
            if q.y < 0.070 {
                return crate::llama::slipper(q, p.n, p.bones[p.on].tail / self.size, self.seed, short);
            }
            let wool = smooth(0.48, 0.66, q.y + 0.03 * p.w);
            return Spot { colour: short.lerp(c, wool), hair: 0.011 + 0.050 * wool, rough: 0.72 };
        }
        let neck = smooth(0.50, 0.62, q.z);
        let hair = (0.072 - 0.024 * neck) * (0.80 + 0.35 * lock);
        Spot { colour: c, hair: if p.on == bone::TAIL { 0.050 } else { hair }, rough: 0.74 }
    }

    fn gazelle_at(&self, p: &Place) -> Spot {
        let q = p.q;
        let face = p.on == bone::HEAD;
        let limb = p.on >= bone::LEGS;
        let white = vec3(0.90, 0.86, 0.79) * (1.0 + 0.4 * p.mottle);
        let black = vec3(0.020, 0.0155, 0.0135) * (1.0 + 2.0 * p.mottle);
        let back = vec3(0.500, 0.235, 0.100) * (1.0 + 0.7 * p.mottle);
        let tan = vec3(0.640, 0.455, 0.300) * (1.0 + 0.5 * p.mottle);
        // Ragged by a few millimetres, as hair ends.
        let edge = 0.0030 * p.w + 0.0022 * noise(q * vec3(90.0, 90.0, 40.0), self.seed + 4);
        let mut hair = 0.0075;
        if face {
            return self.gazelle_face(p, white, black, tan);
        }
        let mut c;
        if p.on == bone::TAIL {
            c = back.lerp(black, smooth(0.632, 0.618, q.y));
            hair = 0.009;
            return Spot { colour: c, hair, rough: 0.55 };
        }
        // The lower edge of the red back, and the band under it, which falls
        // from the flank to the elbow.
        let fall = |z: f32| 0.603 - 0.405 * (z + 0.214) - 0.10 * (z + 0.05).powi(2);
        let line = fall(q.z.clamp(-0.26, 0.24));
        let above = q.y - line + edge;
        c = tan.lerp(back, smooth(0.052, 0.100, above + 0.012 * p.w));
        let trunk = q.z < 0.205 && p.on < bone::NECK && !limb || limb && q.y > 0.40 && q.z < 0.20;
        if q.z > 0.16 || p.on == bone::NECK || p.on == bone::NAPE {
            // Breast and neck: tan all round, white down the front.
            let fore = smooth(0.16, 0.28, q.z);
            let high = smooth(0.46, 0.64, q.y - 0.55 * (q.z - 0.25).max(0.0));
            c = c.lerp(tan.lerp(back, 0.70 * high * (1.0 - 0.6 * smooth(0.70, 0.84, q.y))), fore);
            // Cream where it comes up to the cheek.
            blend(&mut c, tan.lerp(white, 0.75), 0.80 * smooth(0.755, 0.845, q.y - 0.35 * (q.z - 0.44) + 2.0 * edge) * smooth(-0.55, 0.25, p.n.z));
            let under = smooth(0.036, 0.012, q.x.abs() + 1.2 * edge) * smooth(0.25, -0.15, p.n.y - 0.75 * p.n.z.max(0.0));
            blend(&mut c, white, under * fore * smooth(0.0, 0.2, p.n.z - p.n.y + 0.2));
        }
        if trunk {
            let thick = 0.034 * smooth(-0.235, -0.190, q.z) * (1.0 - 0.45 * smooth(0.02, 0.19, q.z));
            blend(&mut c, white, smooth(0.003, -0.003, above));
            let band = smooth(thick + 0.003, thick - 0.003, above.abs()) * smooth(0.196, 0.182, q.z + edge) * smooth(-0.228, -0.214, q.z + 2.0 * edge);
            // The thigh behind the band is tan down to the white of its front edge.
            let front = -0.215 + 0.60 * (0.52 - q.y).clamp(0.0, 0.13);
            let thigh = smooth(front + 0.010, front - 0.010, q.z + 2.0 * edge) * smooth(0.0, 0.03, q.x.abs() - 0.034);
            blend(&mut c, tan.lerp(back, 0.35 + 0.65 * smooth(0.55, 0.65, q.y + 0.010 * p.w)), thigh * smooth(0.30, 0.36, q.y));
            blend(&mut c, black, band);
        } else if q.y < 0.40 && !limb {
            blend(&mut c, white, smooth(0.395, 0.385, q.y + edge));
        }
        // The white seat, edged with a thin dark line.
        let seat = -0.392 + 0.10 * (0.62 - q.y).max(0.0) - 0.35 * (q.x.abs() - 0.045).max(0.0);
        let into = seat - q.z + edge;
        if p.on == bone::PELVIS || limb && q.z < 0.0 && q.y > 0.34 {
            blend(&mut c, white, smooth(-0.002, 0.004, into) * smooth(0.665, 0.650, q.y));
            blend(&mut c, black, 0.75 * smooth(0.007, 0.002, (into + 0.004).abs()) * smooth(0.64, 0.61, q.y) * smooth(0.44, 0.50, q.y));
        }
        if limb {
            // Tan down the front and the outside, white behind and within.
            let shin = p.n.z * 0.75 + p.n.x * q.x.signum() * 0.60;
            let low = smooth(0.42, 0.37, q.y);
            let stripe = tan.lerp(white, 0.18).lerp(white, smooth(0.35, 0.0, shin + 0.12 * p.w));
            c = c.lerp(stripe, low);
            blend(&mut c, tan * 0.62, 0.5 * low * smooth(0.10, 0.05, q.y) * smooth(0.0, 0.5, shin));
            hair = 0.0045;
            let foot = p.bones[p.on].tail / self.size;
            let rim = 0.036 - 0.30 * (foot.z - 0.026 - q.z).max(0.0);
            let dew = q.y < 0.056 && q.z < foot.z - 0.063 + 0.35 * (q.y - 0.048);
            if q.y < rim + p.w * 0.002 || dew {
                return Spot {
                    colour: vec3(0.032, 0.026, 0.023) * (1.0 + 0.2 * p.w),
                    hair: 0.0,
                    rough: 0.42,
                };
            }
        }
        Spot { colour: c, hair, rough: 0.56 }
    }

    fn gazelle_face(&self, p: &Place, white: Vec3, black: Vec3, tan: Vec3) -> Spot {
        // Out, up and ahead in millimetres.
        let m = p.m;
        let edge = 1.6 * p.w + 1.4 * noise(p.q * 190.0, self.seed + 4);
        let red = vec3(0.270, 0.148, 0.076) * (1.0 + 1.2 * p.mottle);
        // The white of the face is greyer than that of the belly.
        let white = white * vec3(0.84, 0.84, 0.84);
        let mut c = tan.lerp(white, 0.62);
        // White under the jaw and round the mouth.
        blend(&mut c, white, smooth(6.0, -6.0, m.y + edge - 0.06 * (-m.z - 40.0)));
        blend(&mut c, white, smooth(-40.0, -26.0, m.z + edge));
        let eye = vec2(m.z + 122.0, m.y - 47.0);
        // White from the horn round the eye and down to the side of the nose.
        let along = -m.z;
        let middle = 47.0 - 0.27 * (122.0 - along) + 0.10 * (along - 122.0).max(0.0);
        let pale = smooth(17.0, 12.0, (m.y - middle - 8.0).abs() + edge) * smooth(158.0, 146.0, along + edge);
        blend(&mut c, white, pale.max(smooth(27.0, 21.0, eye.length() + edge)));
        // The black line: down from the corner of the eye to the gland, ahead
        // from there, brown and thin where it ends.
        let q = vec2(along, m.y);
        let brown = vec3(0.150, 0.082, 0.042) * (1.0 + 1.2 * p.mottle);
        const LINE: [[f32; 3]; 6] = [[114.0, 45.0, 4.0], [106.0, 35.0, 5.0], [95.0, 27.5, 8.5], [76.0, 28.5, 7.5], [58.0, 23.0, 5.0], [38.0, 13.0, 2.0]];
        let far = LINE.windows(2).fold(99.0f32, |far, w| {
            let (a, b) = (vec2(w[0][0], w[0][1]), vec2(w[1][0], w[1][1]));
            let t = ((q - a).dot(b - a) / a.distance_squared(b)).clamp(0.0, 1.0);
            far.min(q.distance(a.lerp(b, t)) - w[0][2] - (w[1][2] - w[0][2]) * t)
        });
        let worn = 0.55 + 0.42 * smooth(44.0, 66.0, along) + 0.10 * noise(p.q * 120.0, self.seed + 71);
        blend(&mut c, brown.lerp(black, smooth(52.0, 72.0, along + 2.0 * edge)), worn * smooth(1.8, -1.8, far + 1.1 * edge));
        // Down the middle of the face: cream between the horns, with a brown line
        // on either side, then red, black over the nose, and tan before it.
        let half = 11.5 + 0.055 * (along - 40.0).max(0.0);
        let on = smooth(half + 2.0, half - 2.0, m.x + edge) * smooth(4.0, 14.0, m.y - 0.20 * along);
        let hue = tan.lerp(red, 0.35)
            .lerp(black, 0.90 * smooth(24.0, 32.0, along + edge))
            .lerp(red, smooth(48.0, 66.0, along + 3.0 * edge))
            .lerp(white.lerp(tan, 0.45), 0.85 * smooth(100.0, 138.0, along + 6.0 * edge));
        blend(&mut c, hue, on * smooth(5.0, 12.0, along));
        let side = (m.x - 21.0 - 0.06 * (along - 94.0)).abs() + 0.8 * edge;
        blend(&mut c, vec3(0.180, 0.092, 0.045), 0.85 * smooth(5.0, 2.0, side) * smooth(90.0, 100.0, along) * smooth(156.0, 146.0, along) * smooth(50.0, 58.0, m.y));
        // Dark skin round the eye.
        blend(&mut c, black, 0.92 * smooth(1.10, 0.80, (eye / vec2(9.0, 5.0)).length() + 0.05 * p.w));
        // Behind the horns, and on into the neck without an edge.
        blend(&mut c, tan, smooth(150.0, 166.0, along + edge) * smooth(20.0, 40.0, m.y));
        blend(&mut c, tan.lerp(white, 0.75 * smooth(20.0, -10.0, m.y)), smooth(128.0, 176.0, along + 4.0 * edge) * smooth(60.0, 30.0, m.y));
        let mut hair = 0.0050 * (0.4 + 0.6 * smooth(12.0, 26.0, eye.length()));
        // Bare black skin between and round the nostrils.
        let bare = {
            // A narrow band that rises to each nostril like a wide V, and a stem
            // down to the lip.
            let rise = m.y - 0.75 * m.x + 0.4 * p.w;
            let band = smooth(-24.0, -17.0, m.z + 0.7 * p.w) * smooth(12.0, 15.0, rise) * smooth(25.0, 21.5, rise);
            band.max(smooth(3.4, 2.0, m.x + 0.3 * p.w) * smooth(6.0, 8.0, m.y) * smooth(24.0, 20.0, m.y) * smooth(-14.0, -9.0, m.z))
        };
        blend(&mut c, vec3(0.034, 0.027, 0.025), bare);
        hair *= 1.0 - bare;
        Spot { colour: c, hair, rough: 0.58 - 0.26 * bare }
    }

    /// Slate and brown with dark bars down the neck and the ribs, a black face
    /// and legs of tan.
    fn gnu_at(&self, p: &Place) -> Spot {
        let (q, m) = (p.q, p.m);
        let face = p.on == bone::HEAD;
        let limb = p.on >= bone::LEGS;
        let wide = noise(q * 2.4, self.seed + 14);
        let slate = vec3(0.250, 0.216, 0.190);
        let brown = vec3(0.150, 0.100, 0.066);
        let mut c = slate.lerp(brown, (0.30 + 0.5 * wide).clamp(0.0, 1.0)) * (1.0 + 1.3 * p.mottle);
        let mut hair = 0.011;
        // The rump and the top of the back are the palest, the belly dark.
        blend(&mut c, vec3(0.330, 0.282, 0.242), 0.60 * smooth(-0.12, -0.42, q.z) * smooth(0.82, 1.05, q.y));
        blend(&mut c, vec3(0.062, 0.046, 0.036), 0.72 * smooth(0.84, 0.68, q.y + 0.03 * p.w));
        if !face {
            // The bars: upright on the ribs, leaning back up the neck, each of
            // its own width, forked and broken.
            let lean = 0.16 * smooth(0.45, 0.80, q.z);
            let along = q.z - lean * (q.y - 1.1) / 0.2
                + 0.030 * noise(q * vec3(4.0, 4.0, 4.0), self.seed + 24)
                + 0.012 * noise(q * vec3(13.0, 8.0, 13.0), self.seed + 25);
            let bar = (along / 0.056 * std::f32::consts::TAU).sin()
                + 0.55 * noise(vec3(along * 24.0, q.y * 2.6, 3.0), self.seed + 26);
            let reach = smooth(-0.30, 0.02, q.z)
                * smooth(0.66, 0.86, q.y + 0.06 * wide)
                * smooth(1.34, 1.24, q.y + 0.03 * p.w);
            let own = 0.72 + 0.5 * noise(vec3(along * 9.0, 1.0, 1.0), self.seed + 27);
            blend(&mut c, vec3(0.040, 0.031, 0.026), 0.85 * reach * own * smooth(0.05, 0.85, bar));
            // Under the mane the neck is black.
            if q.z > 0.12 {
                blend(&mut c, vec3(0.022, 0.018, 0.016), 0.85 * smooth(0.045, 0.018, q.x.abs()) * smooth(1.18, 1.26, q.y));
            }
        }
        if p.on == bone::NAPE || p.on == bone::NECK {
            hair = 0.014 + 0.012 * smooth(1.10, 0.98, q.y);
        }
        if limb {
            // Tan from the elbow and the thigh down, darker on the front edge.
            let tan = vec3(0.240, 0.165, 0.112) * (1.0 + p.mottle);
            blend(&mut c, tan, 0.80 * smooth(0.86, 0.62, q.y + 0.04 * p.w));
            blend(&mut c, vec3(0.085, 0.054, 0.036), 0.55 * smooth(0.22, 0.09, q.y + 0.03 * p.w));
            hair = 0.007;
        }
        if p.on == bone::TAIL {
            c = vec3(0.150, 0.118, 0.094).lerp(BLACK * 1.4, smooth(1.03, 0.95, q.y));
            hair = 0.010;
        }
        if face {
            let edge = 9.0 * p.w + 5.0 * noise(q * 70.0, self.seed + 4);
            let cheek = vec3(0.235, 0.150, 0.096) * (1.0 + 1.2 * p.mottle);
            // Long hair in wet looking strands, slate where it catches the light.
            let strand = noise(m * vec3(0.16, 0.16, 0.022), self.seed + 31) + 0.5 * noise(m * vec3(0.40, 0.40, 0.05), self.seed + 32);
            let mask = vec3(0.0270, 0.0265, 0.0300) * (1.0 + 2.0 * p.mottle) * (1.0 + 2.8 * smooth(-0.1, 0.5, strand));
            // Black down the whole front of the face, brown behind the mouth
            // and on the cheek.
            let low = m.y - (30.0 + 0.27 * (-m.z - 120.0).max(0.0));
            let front = smooth(-26.0, 22.0, low + edge).max(smooth(-215.0, -120.0, m.z + edge));
            c = cheek.lerp(mask, 0.94 * front);
            // Rust over the brow, between the eyes and the horns.
            blend(&mut c, vec3(0.190, 0.102, 0.062), 0.80 * smooth(-315.0, -410.0, m.z + edge + 24.0 * strand) * smooth(90.0, 30.0, m.x));
            // Paler hair around the eye.
            let eye = m.distance(vec3(80.0, 140.0, -339.0));
            blend(&mut c, vec3(0.230, 0.150, 0.095), 0.75 * smooth(46.0, 30.0, eye + 5.0 * p.w) * smooth(16.0, 24.0, eye));
            // Fox red hair along the edge of the jaw, that stands out beside the mask.
            let jaw = smooth(84.0, 24.0, m.y + edge) * smooth(-70.0, -105.0, m.z) * smooth(-400.0, -330.0, m.z);
            blend(&mut c, vec3(0.360, 0.175, 0.078) * (1.0 + 1.5 * p.mottle), 0.75 * jaw);
            hair = 0.017 + 0.010 * smooth(-0.3, 0.5, strand) * smooth(-90.0, -150.0, m.z) + 0.026 * jaw + 0.042 * smooth(-90.0, -330.0, m.z) * smooth(50.0, 120.0, m.y) * smooth(72.0, 30.0, m.x);
            hair *= 0.45 + 0.55 * smooth(18.0, 48.0, eye);
            // Only a rim around the nostrils and the lips is bare.
            let bare = smooth(-62.0, -34.0, m.z + 4.0 * p.w) * smooth(-34.0, -14.0, m.y);
            hair *= 1.0 - 0.62 * bare;
            blend(&mut c, vec3(0.150, 0.118, 0.106), 0.95 * bare);
            return Spot { colour: c, hair, rough: 0.46 };
        }
        if limb && let Some(horn) = self.hoof(p, false) {
            return horn;
        }
        Spot { colour: c, hair, rough: 0.58 }
    }

    /// Skin with a thin coat over it. The hair lets most of it be seen.
    fn pig_at(&self, breed: Sty, p: &Place) -> Spot {
        let (q, m) = (p.q, p.m);
        let face = p.on == bone::HEAD;
        let limb = p.on >= bone::LEGS;
        let edge = 0.03 * p.w + 0.010 * noise(q * 45.0, self.seed + 4);
        let black = vec3(0.024, 0.021, 0.021);
        // Blood near the skin: redder where it is thin, folds or lies on the ground.
        let mut skin = PINK * (1.0 + 0.8 * p.mottle);
        let flush = 0.35 * smooth(-0.2, 0.6, noise(q * 5.0, self.seed + 5));
        blend(&mut skin, vec3(0.70, 0.400, 0.360), flush);
        blend(
            &mut skin,
            vec3(0.62, 0.360, 0.300),
            smooth(0.34, 0.20, q.y + edge) * 0.5,
        );
        let spots = noise(q * 4.3 + 2.0, self.seed + 6) + 0.4 * noise(q * 11.0, self.seed + 7);
        let mut hair = 0.018;
        let dark = match breed {
            Sty::LargeWhite => 0.0,
            Sty::OldSpot => smooth(0.60, 0.64, spots + edge),
            Sty::Saddleback => {
                let band = smooth(0.135, 0.105, (q.z - 0.285 + 0.5 * edge).abs());
                1.0 - band.max(f32::from(u8::from(limb && q.z > 0.0)))
            }
            Sty::Duroc => 0.0,
            Sty::Berkshire => {
                let sock = smooth(0.17, 0.15, q.y + edge);
                let nose = if face {
                    smooth(-60.0, -40.0, m.z + 14.0 * p.w)
                } else {
                    0.0
                };
                1.0 - sock.max(nose)
            }
        };
        let mut c = skin;
        if breed == Sty::Duroc {
            blend(
                &mut c,
                vec3(0.200, 0.070, 0.030) * (1.0 + 2.0 * p.mottle),
                0.88,
            );
            hair = 0.024;
        }
        blend(&mut c, black * (1.0 + 2.0 * p.mottle), dark);
        // Dry earth and old skin, in soft patches on the flanks.
        let dust = smooth(0.05, 0.75, noise(q * 4.5 + 9.0, self.seed + 8))
            * smooth(0.86, 0.60, q.y)
            * f32::from(u8::from(!face));
        blend(
            &mut c,
            vec3(0.575, 0.375, 0.285),
            0.50 * dust * (1.0 - dark),
        );
        // Rubbed brown on the point of the shoulder and low on the ham, where it
        // lies and leans.
        if !face {
            let near = |at: Vec3, r: f32| {
                let d = (vec3(0.0, q.y, q.z) - at) / r;
                smooth(
                    1.0,
                    0.15,
                    d.length() + 0.45 * noise(q * 7.0, self.seed + 81),
                )
            };
            let rubbed =
                near(vec3(0.0, 0.45, 0.40), 0.27).max(0.7 * near(vec3(0.0, 0.42, -0.50), 0.17));
            let rubbed = rubbed
                * smooth(0.07, 0.15, q.x.abs())
                * (0.8 + 0.4 * noise(q * 26.0, self.seed + 82));
            blend(
                &mut c,
                vec3(0.440, 0.220, 0.145),
                0.55 * rubbed * (1.0 - dark),
            );
            hair *= 1.0 - 0.45 * rubbed;
        }
        // Pink and nearly bare where the legs meet the body, and under the throat.
        if !face {
            let near = |y: f32, z: f32, r: f32| {
                let d = vec3(0.0, q.y - y, q.z - z).length() / r;
                smooth(1.0, 0.2, d + 0.35 * noise(q * 9.0, self.seed + 83))
            };
            let fold = near(0.40, 0.17, 0.12)
                .max(near(0.44, -0.24, 0.13))
                .max(0.8 * near(0.43, 0.47, 0.13));
            blend(
                &mut c,
                vec3(0.62, 0.315, 0.280),
                0.55 * fold * (1.0 - dark),
            );
            hair *= 1.0 - 0.4 * fold;
        }
        // Longer bristles stand along the neck and the back.
        hair *= 1.0 + 1.5 * smooth(0.075, 0.0, q.x.abs()) * smooth(0.60, 0.72, q.y);
        // It lies in the mud.
        let mud = smooth(0.30, 0.02, q.y + 0.06 * p.w) * 0.55
            + 0.25 * smooth(0.35, 0.7, noise(q * 6.0, self.seed + 14)) * smooth(0.62, 0.35, q.y);
        blend(
            &mut c,
            vec3(0.120, 0.082, 0.052),
            mud * (0.5 + 0.3 * smooth(0.36, 0.20, q.y)),
        );
        if face {
            hair = 0.010 + 0.016 * smooth(-150.0, -240.0, m.z);
            // Bare and flushed round the eye, on the lips and behind the disc.
            let eye = vec3(0.0, m.y - 106.0, m.z + 150.0).length() / 26.0;
            let flush = smooth(1.5, 0.5, eye).max(0.6 * smooth(-55.0, -10.0, m.z));
            blend(
                &mut c,
                vec3(0.60, 0.270, 0.235),
                0.40 * flush * (1.0 - dark),
            );
            hair *= 1.0 - 0.6 * smooth(1.4, 0.7, eye);
            let disc = smooth(-6.0, 6.0, m.z - 0.22 * (m.y - 16.0) - 27.0);
            if disc > 0.0 {
                let pore = cells(vec3(m.x, m.y, 0.0) / 3.4, self.seed);
                let raw = vec3(0.66, 0.330, 0.285).lerp(black, dark);
                let raw = raw * (0.80 + 0.28 * pore) * (1.0 + 1.2 * p.mottle);
                blend(&mut c, raw, disc);
                // Earth on it from the last thing it dug for.
                let soil = smooth(
                    0.15,
                    0.55,
                    noise(m * 0.09, self.seed + 15) + 0.4 * noise(m * 0.35, self.seed + 16),
                );
                blend(&mut c, vec3(0.095, 0.065, 0.042), soil * 0.30 * disc);
                hair *= 1.0 - disc;
                return Spot {
                    colour: c,
                    hair,
                    rough: 0.60 - 0.24 * disc * (1.0 - soil),
                };
            }
        }
        // Bare and rosy in the fold between the jowl and the neck.
        if matches!(p.on, bone::HEAD | bone::NAPE) {
            let fold = ((m.z + 292.0 + 0.25 * (m.y - 60.0)) / 20.0).powi(2);
            let long = smooth(-40.0, 10.0, m.y) * smooth(160.0, 110.0, m.y);
            let fold = 0.30 * (-fold).exp() * long * (1.0 - dark);
            blend(&mut c, vec3(0.62, 0.310, 0.275), fold);
            hair *= 1.0 - 0.5 * fold;
        }
        if limb {
            hair *= 1.0 - 0.45 * smooth(0.34, 0.20, q.y);
            let toe = p.bones[p.on].tail / self.size;
            let high = 0.043 - 0.25 * (toe.z - 0.030 - q.z).max(0.0);
            let dew = q.y < 0.056 && q.z < toe.z - 0.080;
            if q.y < high + 0.002 * p.w || dew {
                let horn = if dark > 0.5 {
                    vec3(0.040, 0.034, 0.030)
                } else {
                    vec3(0.260, 0.185, 0.125)
                };
                let ring = 1.0 + 0.2 * noise(vec3(q.x * 12.0, q.y * 260.0, 0.0), self.seed);
                let mud = smooth(0.030, 0.0, q.y + 0.01 * p.w);
                return Spot {
                    colour: (horn * ring).lerp(vec3(0.10, 0.072, 0.045), 0.7 * mud),
                    hair: 0.0,
                    rough: 0.55,
                };
            }
        }
        Spot {
            colour: c,
            hair,
            rough: 0.52,
        }
    }
}

/// The wet mirror of a cow, 1 inside it: from the lip up between the nostrils.
fn mirror(m: Vec3, w: f32) -> f32 {
    let half = 45.0 + 14.0 * smooth(72.0, 52.0, m.y) - 14.0 * smooth(38.0, 6.0, m.y);
    let top = 81.0 - 5.0 * (m.x / 40.0).powi(2);
    let to = (half - m.x).min(top - m.y).min(m.y - 1.0).min(m.z + 46.0) + w * 1.6;
    smooth(-1.0, 1.2, to)
}

/// 0 on the furrows between small plates, 1 in the middle of one.
fn cells(p: Vec3, seed: u64) -> f32 {
    let c = p.floor();
    let (mut a, mut b) = (9.0f32, 9.0f32);
    for i in 0..27 {
        let o = c + vec3((i % 3) as f32, (i / 3 % 3) as f32, (i / 9) as f32) - 1.0;
        let id = o.to_array().iter().fold(7u64, |id, &n| {
            id.wrapping_mul(1031).wrapping_add((n as i64 + 512) as u64)
        });
        let at = o
            + 0.15
            + 0.7
                * vec3(
                    dice(seed, 3 * id),
                    dice(seed, 3 * id + 1),
                    dice(seed, 3 * id + 2),
                );
        let d = p.distance(at);
        if d < a {
            (a, b) = (d, a);
        } else {
            b = b.min(d);
        }
    }
    smooth(0.02, 0.35, b - a)
}
