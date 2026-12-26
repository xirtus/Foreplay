//! An animal on paper: joints from real measurements, and flesh on the bones.

use crate::coat::Skin;
use crate::paws::Paw;
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

/// One bone, from joint to joint, standing at rest.
#[derive(Clone, Copy, Debug)]
pub struct Bone {
    pub parent: Option<usize>,
    pub head: Vec3,
    pub tail: Vec3,
}

/// Muscle, fat or bone under the skin: a cone with round ends, tied to a bone.
#[derive(Clone, Copy, Debug)]
pub struct Flesh {
    pub bone: usize,
    pub a: Vec3,
    pub b: Vec3,
    pub ra: f32,
    pub rb: f32,
    /// Width over depth: a deer's chest is much deeper than it is wide.
    pub wide: f32,
    /// How softly it runs into its neighbours, in metres. Below zero it goes on
    /// from the one before, without a swelling where they meet.
    pub soft: f32,
    /// Where it lies flush with its neighbours it does not swell the skin: only
    /// creases are filled. Set by [`Plan::flush`].
    pub flush: bool,
}

/// The bones of one leg, from the top down.
#[derive(Clone, Copy, Debug)]
pub struct Leg {
    /// The shoulder blade, which slides on the ribs. Hind legs have none.
    pub blade: Option<usize>,
    pub upper: usize,
    pub lower: usize,
    pub cannon: usize,
    pub foot: usize,
    pub front: bool,
    /// It stands on the whole sole, heel and all.
    pub sole: bool,
}

/// Where the bones of a four-legged animal are in [`Plan::bones`].
pub mod bone {
    pub const PELVIS: usize = 0;
    pub const LOIN: usize = 1;
    pub const CHEST: usize = 2;
    pub const NECK: usize = 3;
    pub const NAPE: usize = 4;
    pub const HEAD: usize = 5;
    pub const EAR_L: usize = 6;
    pub const EAR_R: usize = 7;
    pub const TAIL: usize = 8;
    /// First bone of the first leg. Legs come left front, right front, left
    /// hind, right hind.
    pub const LEGS: usize = 9;
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub name: &'static str,
    pub seed: u64,
    pub bones: Vec<Bone>,
    pub flesh: Vec<Flesh>,
    /// What is cut out of the flesh: nostrils and the line of the mouth.
    pub hollows: Vec<Flesh>,
    pub legs: [Leg; 4],
    /// What it weighs, in kilograms.
    pub mass: f32,
    /// Hip height, which sets every stride.
    pub hip: f32,
    /// Lowest point of the lips, on the head bone.
    pub mouth: Vec3,
    pub eyes: [Vec3; 2],
    pub eye_radius: f32,
    /// Whose eyes they are: iris, pupil and white.
    pub sight: AnimalEye,
    /// Which way the left eye looks.
    pub gaze: Vec3,
    /// How clearly the muscles show through at rest: 1 a fit thoroughbred, 0 a
    /// round mouse.
    pub lean: f32,
    /// Pairs of ribs.
    pub ribs: u8,
    /// Antlers, as branches: points and radii.
    pub antlers: Vec<Vec<(Vec3, f32)>>,
    /// Mane, tail and forelock.
    pub locks: Vec<Lock>,
    /// Width of the ear, in ear lengths, and how far round its root it closes:
    /// 3.14 is a tube.
    pub ear: [f32; 2],
    /// Bends of neck, nape and head when it goes easy, and all the way down.
    pub easy: [f32; 3],
    /// The same when it lifts its head and looks.
    pub high: [f32; 3],
    pub graze: [f32; 3],
    /// How far it lets its shoulders down to graze.
    pub bow: f32,
    /// How far the tail goes up in alarm, in radians.
    pub flag: f32,
    /// How it goes, from slow to fast.
    pub gaits: Vec<Gait>,
    pub skin: Skin,
    /// Front and hind paws; none for hooves.
    pub paws: Option<[Paw; 2]>,
    /// Where the whiskers grow, and how long the longest are.
    pub whiskers: (Vec3, f32),
}

/// Long hair that falls: where it grows, and which way it sets out.
#[derive(Clone, Copy, Debug)]
pub struct Lock {
    pub bone: usize,
    pub root: Vec3,
    pub way: Vec3,
    pub long: f32,
    pub wide: f32,
}

/// One way of going. Parts of a stride run from 0 to 1.
#[derive(Clone, Copy, Debug)]
pub struct Gait {
    pub name: &'static str,
    /// It pays from this Froude number on.
    pub from: f32,
    /// When each leg lands: left front, right front, left hind, right hind.
    pub lands: [f32; 4],
    /// The part of the stride a foot spends on the ground, for a kind that
    /// `ways.rs` does not name.
    pub duty: f32,
    /// How high a foot is lifted, in hip heights.
    pub lift: f32,
    /// Up and down: how far in hip heights, how often a stride, lowest when.
    pub bob: [f32; 3],
    /// Nose up and down: how far in radians, how often, nose highest when.
    pub rock: [f32; 3],
    /// Bend of the back: how far, and most rounded when.
    pub arch: [f32; 2],
    /// Side to side.
    pub sway: f32,
    /// 0 at ease, 1 flat out: neck out, ears back.
    pub rush: f32,
    /// Length of a stride against that of most animals of its height, for a
    /// kind that `ways.rs` does not name.
    pub stride: f32,
    /// How far a foot tips over its toes before it leaves the ground: 1 for a
    /// hoof, little for a broad pad.
    pub tip: f32,
}

pub(crate) fn mirror(v: Vec3) -> Vec3 {
    vec3(-v.x, v.y, v.z)
}

/// A number in 0..1 that is always the same for the same seed and slot.
pub(crate) fn dice(seed: u64, slot: u64) -> f32 {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ slot.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 31;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 29;
    (x >> 40) as f32 / (1u64 << 24) as f32
}

/// Everything in one leg on the left side, top to bottom.
pub(crate) struct Limb {
    pub blade: Option<Vec3>,
    pub joints: [Vec3; 5],
}

impl Plan {
    /// Whether it is a wolf, a coyote or a fox.
    #[must_use]
    pub fn is_dog(&self) -> bool {
        self.drawn_lids() || self.name == "grey wolf"
    }

    /// Whether its lids, brows and hairs are drawn as those of the male wolf,
    /// the last of the wolves to be compared with photographs.
    #[must_use]
    pub fn drawn_lids(&self) -> bool {
        matches!(self.name, "male grey wolf" | "coyote" | "red fox" | "cartoon fox")
    }

    /// The fastest it can go, in m/s, where that is known. A hippopotamus
    /// makes 30 km/h on land.
    #[must_use]
    pub fn top(&self) -> f32 {
        match self.sight {
            AnimalEye::Hippo => 8.3 * (self.hip / 0.92).sqrt(),
            // The fastest of 42 Asian ones filmed (Hutchinson and others 2003).
            AnimalEye::Elephant => 6.8,
            // Freshwater crocodiles were timed at up to 4.7 (Webb and Gans
            // 1982); for these two it is a guess.
            AnimalEye::Crocodile => 3.9 * (self.hip / 0.29).sqrt(),
            AnimalEye::Alligator => 3.0 * (self.hip / 0.24).sqrt(),
            _ => f32::INFINITY,
        }
    }

    /// Put the bones together. `spine` is loin, back, neck, nape, poll, nose;
    /// limbs, ear and tail are given for the left side.
    pub(crate) fn frame(
        spine: [Vec3; 6],
        rump: Vec3,
        ear: [Vec3; 2],
        tail: [Vec3; 2],
        front: &Limb,
        hind: &Limb,
    ) -> (Vec<Bone>, [Leg; 4]) {
        use bone::*;
        let [loin, back, neck, nape, poll, nose] = spine;
        let mut bones = vec![
            (None, loin, rump),
            (Some(PELVIS), loin, back),
            (Some(LOIN), back, neck),
            (Some(CHEST), neck, nape),
            (Some(NECK), nape, poll),
            (Some(NAPE), poll, nose),
            (Some(HEAD), ear[0], ear[1]),
            (Some(HEAD), mirror(ear[0]), mirror(ear[1])),
            (Some(PELVIS), tail[0], tail[1]),
        ];
        let mut legs = [Leg {
            blade: None,
            upper: 0,
            lower: 0,
            cannon: 0,
            foot: 0,
            front: false,
            sole: false,
        }; 4];
        for (i, leg) in legs.iter_mut().enumerate() {
            let limb = if i < 2 { front } else { hind };
            let side = |v: Vec3| if i % 2 == 0 { v } else { mirror(v) };
            let mut parent = if i < 2 { CHEST } else { PELVIS };
            if let Some(top) = limb.blade {
                bones.push((Some(parent), side(top), side(limb.joints[0])));
                parent = bones.len() - 1;
                leg.blade = Some(parent);
            }
            let mut ids = [0; 4];
            for (k, id) in ids.iter_mut().enumerate() {
                bones.push((Some(parent), side(limb.joints[k]), side(limb.joints[k + 1])));
                parent = bones.len() - 1;
                *id = parent;
            }
            [leg.upper, leg.lower, leg.cannon, leg.foot] = ids;
            leg.front = i < 2;
        }

        let bones = bones
            .into_iter()
            .map(|(parent, head, tail)| Bone { parent, head, tail });
        (bones.collect(), legs)
    }

    /// Take the coat off an animal whose trunk, neck and legs were read off
    /// photographs with their hair on: skin lies `coat` metres under that
    /// outline, less on thin legs, where the hair is short. The coat grows on
    /// top of it again.
    pub(crate) fn undress(&mut self, coat: f32) {
        self.skin.deep = coat;
        for f in &mut self.flesh {
            if !(bone::HEAD..=bone::EAR_R).contains(&f.bone) {
                // The head keeps its coat: the neck runs up into it.
                let near = |b: usize| if b == bone::NAPE { 0.25 } else { 1.0 };
                let joint = if f.bone == bone::NECK { near(bone::NAPE) } else { near(f.bone) };
                f.ra -= near(f.bone) * coat.min(0.25 * f.ra);
                f.rb -= joint * coat.min(0.25 * f.rb);
            }
        }
    }

    /// Join the soft parts of trunk, neck and legs without swelling them. Two
    /// parts melted into each other used to lift the skin wherever they
    /// overlapped, a quarter of their softness for each pair, and that made
    /// every animal a tenth to a quarter too heavy. A head is drawn part by
    /// part over photographs as it is, and keeps its joins.
    pub(crate) fn flush(&mut self) {
        for f in &mut self.flesh {
            f.flush = !(bone::HEAD..=bone::EAR_R).contains(&f.bone);
        }
    }

    /// Join the rounds of trunk and neck over a good length of skin, however
    /// hard they were set on each other: a neck on a chest leaves a groove
    /// otherwise. Where they lie flush, that adds nothing.
    pub(crate) fn run_on(&mut self) {
        let far = 0.08 * self.hip;
        for f in &mut self.flesh {
            let round = f.a.x == 0.0 && f.b.x == 0.0 && f.wide > 0.0;
            if round && f.soft >= 0.0 && f.bone <= bone::NAPE {
                f.soft = f.soft.max(far);
            }
        }
    }

    /// The same animal, bigger or smaller.
    pub fn scale(&mut self, k: f32) {
        for b in &mut self.bones {
            b.head *= k;
            b.tail *= k;
        }
        for f in self.flesh.iter_mut().chain(&mut self.hollows) {
            f.a *= k;
            f.b *= k;
            f.ra *= k;
            f.rb *= k;
            f.soft *= k;
        }
        for p in self.antlers.iter_mut().flatten() {
            p.0 *= k;
            p.1 *= k;
        }
        for e in &mut self.eyes {
            *e *= k;
        }
        for l in &mut self.locks {
            l.root *= k;
            l.long *= k;
            l.wide *= k;
        }
        for p in self.paws.iter_mut().flatten() {
            p.wide *= k;
            p.toe *= k;
            p.claw *= k;
        }
        self.whiskers.0 *= k;
        self.whiskers.1 *= k;
        self.eye_radius *= k;
        self.mouth *= k;
        self.hip *= k;
        self.mass *= k * k * k;
        self.skin.size *= k;
        self.skin.deep *= k;
    }

    /// Which way the eye on this side looks, 1 left, -1 right.
    pub(crate) fn look_way(&self, side: f32) -> Vec3 {
        vec3(self.gaze.x * side, self.gaze.y, self.gaze.z).normalize()
    }

    /// Flesh round the eyeballs, for the lids to lie on.
    pub(crate) fn sockets(&mut self) {
        // Thin round the eye of a hare, whose ball stands out of its lids.
        let [round, soft] = match self.sight {
            foreplay_eyes::AnimalEye::Hare | foreplay_eyes::AnimalEye::Squirrel => [0.80, 0.45],
            // The skin of a mask already lies on them.
            _ if self.flesh.iter().any(|f| f.wide < 0.0) => [0.97, 0.25],
            _ => [1.05, 0.7],
        };
        for eye in self.eyes {
            self.flesh.push(Flesh {
                bone: bone::HEAD,
                a: eye,
                b: eye,
                ra: self.eye_radius * round,
                rb: self.eye_radius * round,
                wide: 1.0,
                soft: self.eye_radius * soft,
                flush: false,
            });
        }
    }

    /// How high it stands at the shoulder.
    pub fn shoulder(&self) -> f32 {
        self.legs[0]
            .blade
            .map_or(self.hip, |b| self.bones[b].head.y)
    }
}
