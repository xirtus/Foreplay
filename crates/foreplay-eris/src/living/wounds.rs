//! What exactly is hurt, how it heals, and what somebody does about it.
//!
//! A blow comes in one way ([`How`]) at one place ([`Site`]) and with so much force. These
//! three decide what gives: a fist to the nose bleeds it or breaks it, a fall on the hand
//! sprains the wrist or breaks it. Dice only choose the place, and only when nobody saw
//! where the blow landed.
//!
//! Then it is up to the one who is hurt. Pain, a friend and a wound that does not mend
//! speak for the clinic; an empty purse, a shift that starts, pride and trouble with the
//! police speak against it. What nobody looks after heals slower and leaves more behind,
//! and a joint that is out stays out.
//!
//! How long things take is from public medical advice (NHS and NHS inform for nose, ribs,
//! ankle, hand, shoulder, sprains and head). Where on the body a fist lands is from 539
//! victims seen in a British hospital (Shepherd and others 1990); for cyclists hit by a car
//! from American emergency rooms (PMC2598373); for skiers PMC6299353; for machines the
//! American work statistics, by which 94 in 100 lost parts are fingers.
//!
//! The force at which something gives, on this world's scale of 0 to 1, is a GUESS, set so
//! that the outcome is that of life: bare hands leave bruises, and break something only when
//! they are trained or when somebody goes down on the pavement. Bones are broken by cars,
//! heights, machines and age.

use crate::inner::{Source, Word};
use crate::living::land::PlaceId;
use crate::living::life::*;
use crate::living::nature::YEAR;
use crate::living::story::{EventId, What};
use crate::living::stuff::{Spot, Stuff};
use crate::living::world::World;

/// What an injury gets in the way of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Leg,
    Arm,
    Back,
    Eye,
    Face,
    Chest,
    Belly,
    Head,
}

impl Part {
    pub const ALL: [Self; 8] = [
        Self::Leg,
        Self::Arm,
        Self::Back,
        Self::Eye,
        Self::Face,
        Self::Chest,
        Self::Belly,
        Self::Head,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Leg => "leg",
            Self::Arm => "arm",
            Self::Back => "back",
            Self::Eye => "eye",
            Self::Face => "face",
            Self::Chest => "chest",
            Self::Belly => "belly",
            Self::Head => "head",
        }
    }
}

/// What it is that is hurt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tissue {
    Skin,
    Muscle,
    Joint,
    Bone,
    /// Something inside: the brain, the spleen.
    Organ,
}

impl Tissue {
    pub fn name(self) -> &'static str {
        match self {
            Self::Skin => "skin",
            Self::Muscle => "muscle",
            Self::Joint => "joint",
            Self::Bone => "bone",
            Self::Organ => "organ",
        }
    }
}

/// How a blow comes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// A fist or a foot.
    Fist,
    Fall,
    Car,
    /// Glass on the ground.
    Sharp,
    Shot,
    /// The teeth and claws of an animal.
    Teeth,
    /// On foot or on a bicycle, by a car.
    RunOver,
    /// On skis, a board, or at any speed on one's own feet.
    Ski,
    /// Caught in something that turns.
    Machine,
}

/// Where a blow lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    Eye,
    Nose,
    Mouth,
    Head,
    Chest,
    Belly,
    Back,
    Shoulder,
    Hand,
    Thigh,
    Knee,
    Shin,
    Foot,
}

impl Blow {
    pub fn new(how: How, hard: f32) -> Self {
        Self {
            how,
            spot: None,
            hard,
        }
    }

    pub fn at(mut self, spot: Site) -> Self {
        self.spot = Some(spot);
        self
    }
}

/// One blow. `spot` is `None` when nobody saw where it landed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blow {
    pub how: How,
    pub spot: Option<Site>,
    /// 0 to 1. A hard fist is 0.3.
    pub hard: f32,
}

/// Who can help with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Needs {
    /// Rest and time.
    Nothing,
    /// A nurse, for so many hours, and home again.
    Nurse(u8),
    /// A bed at the clinic, for so many hours.
    Bed(u8),
}

macro_rules! wounds {
    ($($id:ident $name:literal $part:ident $tissue:ident $spot:ident [$($how:ident)*]
        $force:literal $worst:literal $days:literal $needs:ident$(($h:literal))? $stays:literal;)*) => {
        /// An injury with a name.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Wound { $($id),* }

        impl Wound {
            pub const ALL: &[Self] = &[$(Self::$id),*];

            pub const fn facts(self) -> Facts {
                match self {
                    $(Self::$id => Facts {
                        name: $name, part: Part::$part, tissue: Tissue::$tissue,
                        spot: Site::$spot, by: &[$(How::$how),*], force: $force,
                        worst: $worst, days: $days, needs: Needs::$needs$(($h))?, stays: $stays,
                    }),*
                }
            }
        }
    };
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Facts {
    pub name: &'static str,
    pub part: Part,
    pub tissue: Tissue,
    pub spot: Site,
    pub by: &'static [How],
    /// It takes a blow this hard.
    pub force: f32,
    /// How much it is in the way on the first day, 0 to 1.
    pub worst: f32,
    /// Until it is as good as it will get, when it is looked after.
    pub days: f32,
    pub needs: Needs,
    /// The share of `worst` that is left for good when nobody looks after it.
    pub stays: f32,
}

// name, what it hampers, tissue, where, how; force, worst, days, needs, what stays.
wounds! {
    BlackEye "a black eye" Eye Skin Eye [Fist Fall Car RunOver Ski] 0.0 0.25 14.0 Nothing 0.0;
    SplitBrow "a split eyebrow" Face Skin Eye [Fist Fall Car RunOver Ski] 0.17 0.3 10.0 Nurse(1) 0.35;
    EyeSocket "a broken eye socket" Eye Bone Eye [Fist Fall Car RunOver Ski] 0.46 0.7 45.0 Bed(24) 0.5;
    Nosebleed "a bloody nose" Face Skin Nose [Fist Fall Car RunOver Ski] 0.0 0.15 3.0 Nothing 0.0;
    BrokenNose "a broken nose" Face Bone Nose [Fist Fall Car RunOver Ski] 0.27 0.45 21.0 Nurse(1) 0.3;
    SplitLip "a split lip" Face Skin Mouth [Fist Fall Car RunOver Ski] 0.0 0.2 7.0 Nothing 0.0;
    LostTooth "a tooth knocked out" Face Bone Mouth [Fist Fall Car RunOver Ski] 0.24 0.3 10.0 Nothing 0.4;
    BrokenJaw "a broken jaw" Face Bone Mouth [Fist Fall Car RunOver Ski] 0.44 0.75 45.0 Bed(24) 0.5;
    Bump "a bump on the head" Head Skin Head [Fist Fall Car RunOver Ski] 0.0 0.1 6.0 Nothing 0.0;
    Concussion "a concussion" Head Organ Head [Fist Fall Car RunOver Ski] 0.3 0.6 14.0 Nurse(4) 0.15;
    CrackedSkull "a cracked skull" Head Bone Head [Fist Fall Car RunOver Ski] 0.62 0.95 80.0 Bed(120) 0.6;
    BruisedRibs "bruised ribs" Chest Muscle Chest [Fist Fall Car RunOver Ski] 0.0 0.25 14.0 Nothing 0.0;
    CrackedRib "a cracked rib" Chest Bone Chest [Fist Fall Car RunOver Ski] 0.3 0.5 35.0 Nurse(2) 0.1;
    BrokenRibs "several broken ribs" Chest Bone Chest [Fist Fall Car RunOver Ski] 0.56 0.85 42.0 Bed(72) 0.3;
    BruisedBelly "a bruised belly" Belly Muscle Belly [Fist Fall Car RunOver Ski] 0.0 0.2 10.0 Nothing 0.0;
    TornSpleen "a torn spleen" Belly Organ Belly [Fist Fall Car RunOver Ski] 0.54 1.0 60.0 Bed(120) 0.4;
    StrainedBack "a strained back" Back Muscle Back [Fist Fall Car RunOver Ski Machine] 0.0 0.35 14.0 Nothing 0.0;
    BrokenVertebra "a broken vertebra" Back Bone Back [Fall Car RunOver Ski] 0.6 0.9 70.0 Bed(72) 0.6;
    BruisedShoulder "a bruised shoulder" Arm Muscle Shoulder [Fist Fall Car RunOver Ski Machine] 0.0 0.2 10.0 Nothing 0.0;
    ShoulderOut "a dislocated shoulder" Arm Joint Shoulder [Fist Fall Car RunOver Ski] 0.32 0.95 98.0 Nurse(3) 0.7;
    LostArm "a lost arm" Arm Bone Shoulder [Machine] 0.97 1.0 120.0 Bed(168) 0.75;
    BrokenArm "a broken arm" Arm Bone Shoulder [Fall Car RunOver Ski Machine] 0.5 0.95 56.0 Bed(24) 0.5;
    Knuckles "skinned knuckles" Arm Skin Hand [Fist] 0.0 0.1 6.0 Nothing 0.0;
    FingerOut "a dislocated finger" Arm Joint Hand [Fist] 0.17 0.35 28.0 Nurse(2) 0.4;
    BrokenHand "a broken hand" Arm Bone Hand [Fist] 0.27 0.55 28.0 Nurse(2) 0.4;
    SprainedWrist "a sprained wrist" Arm Joint Hand [Fall Car RunOver Ski] 0.0 0.35 14.0 Nothing 0.0;
    BrokenWrist "a broken wrist" Arm Bone Hand [Fall Car RunOver Ski] 0.28 0.7 42.0 Nurse(3) 0.4;
    CutHand "a cut hand" Arm Skin Hand [Sharp Machine] 0.0 0.15 8.0 Nothing 0.0;
    DeepCut "a deep cut in the hand" Arm Skin Hand [Sharp Machine] 0.3 0.4 16.0 Nurse(1) 0.3;
    CrushedFinger "a crushed finger" Arm Bone Hand [Machine] 0.55 0.5 35.0 Nurse(3) 0.4;
    LostFingertip "a lost fingertip" Arm Bone Hand [Machine] 0.97 0.5 28.0 Nurse(3) 0.12;
    LostFinger "a lost finger" Arm Bone Hand [Machine] 0.992 0.7 45.0 Bed(24) 0.2;
    DeadLeg "a bruised thigh" Leg Muscle Thigh [Fist Fall Car RunOver Ski] 0.0 0.3 10.0 Nothing 0.0;
    PulledThigh "a pulled thigh muscle" Leg Muscle Thigh [Fall Ski] 0.16 0.5 21.0 Nothing 0.1;
    BrokenThigh "a broken thigh bone" Leg Bone Thigh [Fall Car RunOver Ski] 0.66 1.0 140.0 Bed(144) 0.7;
    BruisedKnee "a bruised knee" Leg Skin Knee [Fist Fall Car RunOver Ski] 0.0 0.2 8.0 Nothing 0.0;
    TwistedKnee "a twisted knee" Leg Joint Knee [Fist Fall Car RunOver Ski] 0.2 0.6 42.0 Nurse(2) 0.3;
    BruisedShin "a bruised shin" Leg Skin Shin [Fist Fall Car RunOver Ski] 0.0 0.2 8.0 Nothing 0.0;
    BrokenShin "a broken shin bone" Leg Bone Shin [Fist Fall Car RunOver Ski] 0.5 1.0 112.0 Bed(48) 0.6;
    SprainedAnkle "a sprained ankle" Leg Joint Foot [Fist Fall Car RunOver Ski Machine] 0.0 0.45 14.0 Nothing 0.0;
    BrokenAnkle "a broken ankle" Leg Bone Foot [Fall Car RunOver Ski] 0.3 0.85 49.0 Nurse(4) 0.5;
    CutFoot "a cut foot" Leg Skin Foot [Sharp] 0.0 0.2 8.0 Nothing 0.0;
    ShotArm "a shot through the arm" Arm Muscle Shoulder [Shot] 0.0 0.9 60.0 Bed(48) 0.5;
    ShotLeg "a shot through the leg" Leg Muscle Thigh [Shot] 0.0 0.9 60.0 Bed(48) 0.5;
    ShotBody "a shot in the belly" Belly Organ Belly [Shot] 0.0 1.0 90.0 Bed(168) 0.5;
    TornArm "a torn arm" Arm Muscle Shoulder [Teeth] 0.0 0.8 42.0 Bed(24) 0.5;
    TornLeg "a torn leg" Leg Muscle Thigh [Teeth] 0.0 0.8 42.0 Bed(24) 0.5;
    TornBack "a torn back" Back Skin Back [Teeth] 0.0 0.6 30.0 Bed(24) 0.4;
}

impl How {
    pub const ALL: [Self; 9] = [
        Self::Fist,
        Self::Fall,
        Self::Car,
        Self::Sharp,
        Self::Shot,
        Self::Teeth,
        Self::RunOver,
        Self::Ski,
        Self::Machine,
    ];

    /// Where such a blow lands, and how often. The fist is measured (face first, one arm
    /// in seven); the others are a GUESS.
    fn lands(self) -> &'static [(Site, u32)] {
        use Site::*;
        match self {
            Self::Fist => &[
                (Eye, 21),
                (Nose, 20),
                (Mouth, 20),
                (Head, 13),
                (Chest, 9),
                (Belly, 5),
                (Shoulder, 5),
                (Thigh, 3),
                (Shin, 2),
                (Knee, 2),
            ],
            Self::Fall => &[
                (Hand, 30),
                (Foot, 24),
                (Knee, 14),
                (Back, 10),
                (Shoulder, 8),
                (Thigh, 7),
                (Head, 7),
            ],
            Self::Car => &[
                (Chest, 26),
                (Head, 18),
                (Back, 14),
                (Knee, 12),
                (Shin, 10),
                (Hand, 8),
                (Shoulder, 7),
                (Belly, 5),
            ],
            Self::Sharp => &[(Foot, 2), (Hand, 1)],
            Self::Shot => &[(Thigh, 4), (Shoulder, 3), (Belly, 2)],
            Self::Teeth => &[(Shoulder, 4), (Thigh, 4), (Back, 2)],
            Self::RunOver => &[
                (Head, 20),
                (Eye, 5),
                (Mouth, 4),
                (Nose, 3),
                (Shin, 13),
                (Knee, 9),
                (Foot, 4),
                (Thigh, 2),
                (Chest, 9),
                (Back, 9),
                (Belly, 4),
                (Shoulder, 7),
                (Hand, 7),
            ],
            Self::Ski => &[
                (Knee, 34),
                (Shoulder, 14),
                (Hand, 14),
                (Head, 13),
                (Shin, 9),
                (Back, 7),
                (Foot, 5),
                (Chest, 4),
            ],
            Self::Machine => &[(Hand, 70), (Back, 14), (Foot, 9), (Shoulder, 7)],
        }
    }
}

impl How {
    /// Where such a blow lands, for a number from 0 to 1.
    pub fn lands_at(self, chance: f32) -> Site {
        let all = self.lands();
        let mut left = chance * all.iter().map(|s| s.1).sum::<u32>() as f32;
        for s in all {
            left -= s.1 as f32;
            if left < 0.0 {
                return s.0;
            }
        }
        all[0].0
    }
}

impl Wound {
    /// What gives when `how` lands on `spot` with this force: the worst that it is enough for.
    pub fn from(how: How, spot: Site, hard: f32) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .filter(|w| {
                let f = w.facts();
                f.spot == spot && f.by.contains(&how) && f.force <= hard
            })
            .max_by(|a, b| a.facts().force.total_cmp(&b.facts().force))
    }

    /// Worth telling others about.
    pub fn is_bad(self) -> bool {
        self.facts().worst >= 0.3
    }

    /// Hourly blood-loss rate (on the 0..=1 health scale) while this wound is open and untreated.
    /// GUESS: scaled so untreated arterial/organ hemorrhage kills in ~5-11 hours while minor
    /// lacerations self-clot and concussions, bruises, sprains and closed fractures do not bleed.
    pub const fn bleed_rate(self) -> f32 {
        match self {
            Self::LostArm => 0.18,
            Self::ShotBody => 0.14,
            Self::TornSpleen => 0.11,
            Self::ShotLeg => 0.09,
            Self::ShotArm | Self::TornLeg => 0.06,
            Self::TornArm => 0.05,
            Self::TornBack => 0.035,
            Self::LostFinger => 0.025,
            Self::DeepCut => 0.02,
            Self::CrackedSkull => 0.015,
            Self::LostFingertip => 0.012,
            Self::SplitBrow | Self::CrushedFinger => 0.008,
            Self::CutHand | Self::CutFoot => 0.004,
            _ => 0.0,
        }
    }

    pub fn name(self) -> &'static str {
        self.facts().name
    }

    /// Where on the body it is, with the side: "the left ankle".
    pub fn place(self, left: bool) -> String {
        let side = if left { "left" } else { "right" };
        match self.facts().spot {
            Site::Eye => format!("the {side} eye"),
            Site::Nose => "the nose".into(),
            Site::Mouth => "the mouth".into(),
            Site::Head => "the head".into(),
            Site::Chest => format!("the {side} side of the chest"),
            Site::Belly => "the belly".into(),
            Site::Back => "the back".into(),
            Site::Shoulder => format!("the {side} arm"),
            Site::Hand => format!("the {side} hand"),
            Site::Thigh => format!("the {side} thigh"),
            Site::Knee => format!("the {side} knee"),
            Site::Shin => format!("the {side} shin"),
            Site::Foot => format!("the {side} foot"),
        }
    }

    /// What is done about it at the clinic.
    pub fn treatment(self) -> &'static str {
        use Tissue::*;
        match self {
            Self::ShoulderOut => "put back in place, and a sling",
            Self::FingerOut => "put back in place, and a bandage",
            Self::BrokenArm => "set, and a sling",
            Self::BrokenNose => "set straight",
            Self::Concussion => "watched for some hours, then rest",
            Self::CrackedRib => "something for the pain, and rest",
            Self::TwistedKnee => "a brace",
            _ => match self.facts().tissue {
                Bone => "set and put in plaster",
                Skin => "cleaned and stitched",
                Muscle => "cleaned, stitched and dressed",
                Joint => "a bandage",
                Organ => "an operation",
            },
        }
    }
}

/// What was done about an injury.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Care {
    #[default]
    None,
    /// It should be seen to, and they will not go. For now.
    Refused(Against),
    Treated,
}

/// What speaks loudest against going to the clinic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Against {
    #[default]
    Pride,
    Money,
    Work,
    Police,
}

impl Against {
    pub const ALL: [Self; 4] = [Self::Pride, Self::Money, Self::Work, Self::Police];

    pub fn words(self) -> &'static str {
        match self {
            Self::Pride => "says it is nothing",
            Self::Money => "cannot pay for it",
            Self::Work => "has to work",
            Self::Police => "does not want to be asked how it happened",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Injury {
    pub what: Wound,
    pub left: bool,
    /// How much it is in the way now, 0 to 1.
    pub bad: f32,
    /// What will be left of it.
    pub stays: f32,
    pub care: Care,
    pub since: Time,
    pub event: EventId,
}

/// Less than this left of an injury is an ache in bad weather, not a limp.
const TRACE: f32 = 0.12;

impl Injury {
    pub fn new(what: Wound, left: bool, since: Time, event: EventId) -> Self {
        let f = what.facts();
        Self {
            what,
            left,
            bad: f.worst,
            stays: f.worst * f.stays,
            care: Care::None,
            since,
            event,
        }
    }

    pub fn part(&self) -> Part {
        self.what.facts().part
    }

    /// Somebody should look at it, and nobody has.
    pub fn is_open(&self) -> bool {
        self.care != Care::Treated && self.what.facts().needs != Needs::Nothing
    }

    /// It is gone, whatever anybody does.
    pub fn is_lost(&self) -> bool {
        use Wound::{LostArm, LostFinger, LostFingertip};
        matches!(self.what, LostArm | LostFinger | LostFingertip)
    }

    /// A joint that is out of place, until somebody puts it back.
    pub fn is_out(&self) -> bool {
        self.is_open() && matches!(self.what, Wound::ShoulderOut | Wound::FingerOut)
    }

    /// The arm hangs in a sling from the clinic: up to three weeks after a dislocation (nhs.uk).
    /// GUESS: four weeks after a broken upper arm, and the first week of a plaster.
    pub fn in_a_sling(&self, now: Time) -> bool {
        let days = match self.what {
            Wound::ShoulderOut => 21,
            Wound::BrokenArm => 28,
            Wound::BrokenWrist => 7,
            _ => 0,
        };
        self.care == Care::Treated && now < self.since + days * DAY
    }

    /// This leg takes no weight, and they go on two crutches: up to six weeks after a broken ankle
    /// ([NHS Fife](https://nhsfife.org/services/all-services/patient-advice/ankle-fractures-non-weight-bearing)).
    /// GUESS: as long after a broken shin or thigh. The surgeon decides, and the leaflets name no number.
    pub fn on_crutches(&self, now: Time) -> bool {
        let days = match self.what {
            Wound::BrokenAnkle | Wound::BrokenShin | Wound::BrokenThigh => 42,
            _ => 0,
        };
        self.care == Care::Treated && now < self.since + days * DAY
    }

    /// How much of it goes away in a day.
    fn mends(&self) -> f32 {
        let f = self.what.facts();
        let pace = match (self.is_out(), self.is_open()) {
            (true, _) => 0.0,
            // GUESS: without a cast or stitches it takes half as long again.
            (_, true) => 0.66,
            _ => 1.0,
        };
        pace * f.worst / f.days
    }

    /// Days until it is as good as it will get, or `None` if it does not mend by itself.
    pub fn days_left(&self) -> Option<f32> {
        let m = self.mends();
        (m > 0.0).then(|| ((self.bad - self.stays) / m).max(0.0))
    }

    /// Healed as far as it will.
    pub fn is_old(&self) -> bool {
        self.stays > 0.0 && self.bad <= self.stays
    }

    fn treat(&mut self) {
        self.care = Care::Treated;
        if !self.is_lost() {
            self.stays *= 0.12;
        }
        if self.stays < 0.05 {
            self.stays = 0.0;
        }
        // Back in its place it hurts half as much at once.
        if matches!(self.what, Wound::ShoulderOut | Wound::FingerOut) {
            self.bad *= 0.5;
        }
    }
}

impl Person {
    /// Has learned to hit, for years: about one in twelve. It takes nerve and practice.
    pub fn is_trained(&self) -> bool {
        self.nature.bold > 0.62 && self.nature.diligent > 0.62
    }

    /// How much an injury to this part gets in the way, 0 to 1.
    pub fn hampered(&self, part: Part) -> f32 {
        self.injuries
            .iter()
            .filter(|i| i.part() == part)
            .fold(0.0, |m, i| m.max(i.bad))
    }

    /// The worst that somebody should look at, and nobody has.
    pub fn worst_open(&self) -> Option<&Injury> {
        self.injuries
            .iter()
            .filter(|i| i.is_open() && !i.is_old())
            .max_by(|a, b| a.bad.total_cmp(&b.bad))
    }
}

/// What the clinic asks for it, in cents.
fn price(needs: Needs) -> i64 {
    match needs {
        Needs::Nothing => 0,
        Needs::Nurse(h) => 4_000 + 2_000 * i64::from(h),
        Needs::Bed(h) => 9_000 + 400 * i64::from(h),
    }
}

/// At this speed half of those who are hit die, miles an hour.
const HALF_DIE: f32 = 40.6;

/// How fast the car was for this body, in miles an hour: the same one breaks a leg of the one
/// and only throws over the other. `luck` is from 0 to 1.
fn felt_speed(speed: f32, age: u32, luck: f32) -> f32 {
    // In the study 50 of 100 die at 40.6 mph and 75 at 48.
    let luck = 7.4 / 3f32.ln() * (luck / (1.0 - luck)).ln();
    // Nobody is hurt more than the car can: at a walk it only pushes.
    let mph = speed * 2.237;
    let age = 11.8 * (age as f32 - 45.0) / 40.0;
    (mph + (luck + age) * (mph / 20.0).min(1.0)).max(0.0)
}

impl World {
    /// `id` takes a blow. It may kill.
    pub(crate) fn struck(&mut self, id: Id, blow: Blow, from: Option<Id>, cause: EventId) {
        self.weakens(id, blow.hard, from, cause);
        if self.beings[id as usize].alive && self.is_person(id) {
            self.wounds(id, blow, from, cause);
        }
    }

    /// Takes so much health from `id`.
    pub(crate) fn weakens(&mut self, id: Id, by: f32, from: Option<Id>, cause: EventId) {
        let b = &mut self.beings[id as usize];
        b.health -= by;
        b.threads.body = cause;
        if b.health <= 0.02 {
            self.die(id, from, cause);
        }
    }

    /// Where a blow of this kind lands when nobody saw it.
    pub(crate) fn lands(&mut self, how: How) -> Site {
        let at = self.rng.unit();
        how.lands_at(at)
    }

    /// Something happened to `id` in the game: a fall from a wall, a car, a ski slope.
    pub fn accident(&mut self, id: Id, blow: Blow) {
        if self.is_person(id) && self.beings[id as usize].alive {
            self.own_dice(id.into());
            self.feel(id);
            let here = self.beings[id as usize].at;
            let e = self.note(What::Accident, id, None, Some(here), 0, blow.how as i64);
            self.struck(id, blow, None, e);
        }
    }

    /// A car hits `id` on foot at `speed` metres a second; `by` drove it, if they live here.
    /// The bumper takes the leg, the bonnet the body, and then there is the road. How bad it
    /// is follows the speed as counted by Tefft 2013 (doi 10.1016/j.aap.2012.07.022): half
    /// of those hit at 33 mph are badly hurt, half of those at 40.6 mph die, and somebody of
    /// seventy is as badly off as somebody of thirty at 11.8 mph more.
    pub fn run_over(&mut self, id: Id, speed: f32, by: Option<Id>) -> Option<EventId> {
        if !self.is_person(id) || !self.beings[id as usize].alive {
            return None;
        }
        self.own_dice(id.into());
        self.feel(id);
        let here = self.beings[id as usize].at;
        let e = self.note(What::Accident, id, by, Some(here), 0, How::RunOver as i64);
        let felt = felt_speed(speed, self.who(id).age, self.rng.range(0.004, 0.996));
        // What it does to somebody well: at this speed it kills half of them.
        let harm = 0.98 * (felt / HALF_DIE).powi(2);
        let bumper = [Site::Shin, Site::Knee, Site::Shin, Site::Foot][self.rng.below(4)];
        // GUESS: half as hard on the leg and the road, as on what hits the bonnet.
        let hard = (felt / 60.0).min(1.0);
        let ground = How::Fall.lands_at(self.rng.unit());
        let body = self.lands(How::RunOver);
        self.weakens(id, harm, by, e);
        for (how, spot, hard) in [
            (How::RunOver, body, hard),
            (How::RunOver, bumper, 0.6 * hard),
            (How::Fall, ground, 0.5 * hard),
        ] {
            if self.beings[id as usize].alive {
                let spot = Some(spot);
                self.wounds(id, Blow { how, spot, hard }, by, e);
            }
        }
        let around = self.witnesses(here, id, by.unwrap_or(id));
        let severe = harm >= 0.2 || !self.beings[id as usize].alive || !self.can_stand(id);
        if let Some(driver) = by.filter(|&d| d != id && self.is_person(d)) {
            if self.beings[id as usize].alive {
                let drop = if severe { -0.6 } else { -0.4 };
                self.warm(id, driver, drop, e);
                if severe {
                    let now = self.now;
                    let t = self.who_mut(id).tie_mut(driver);
                    t.foes = true;
                    t.fought = now;
                    t.sore = e;
                }
            }
            if severe {
                let dead = !self.beings[id as usize].alive;
                let reporter = around
                    .first()
                    .copied()
                    .or_else(|| self.beings[id as usize].alive.then_some(id));
                if let Some(reporter) = reporter {
                    let days = if dead { 40.0 } else { 6.0 };
                    let fine = if dead { 80_000 } else { 30_000 };
                    self.beings[driver as usize].threads.law = e;
                    self.report(reporter, e, here, driver, true, days, fine);
                }
            }
        }
        let b = &self.beings[id as usize];
        if b.alive && (b.health < 0.45 || !self.can_stand(id)) {
            self.somebody_helps(id, &around, here, e);
        }
        Some(e)
    }

    /// A live bystander in the game saw `victim` get hurt (possibly `by` someone): registers
    /// shock/hearsay, grudge, police report (when severe and not yet reported), and clinic help.
    ///
    /// Pass the explicit incident [`EventId`] whenever known (e.g. returned from
    /// [`Self::run_over`]) so subsequent rescue/abandonment events never replace the harm
    /// witnesses record; when `None`, falls back to `victim`'s body thread while unwrapping any
    /// trailing `What::Helped` / `What::LeftLying` event back to its underlying incident.
    pub fn witness_harm(
        &mut self,
        witness: Id,
        victim: Id,
        by: Option<Id>,
        severe: bool,
        cause: Option<EventId>,
    ) {
        if witness == victim
            || Some(witness) == by
            || !self.is_person(witness)
            || !self.is_person(victim)
            || !self.beings[witness as usize].alive
            || matches!(
                self.beings[witness as usize].act,
                Act::Sleep | Act::Jail | Act::Heal
            )
        {
            return;
        }
        self.own_dice(witness.into());
        let offender = by.filter(|&d| d != victim && d != witness && self.is_person(d));
        let mut cause = cause.unwrap_or_else(|| self.beings[victim as usize].threads.body);
        if cause != 0 && (cause as usize) < self.book.events.len() {
            let ev = &self.book.events[cause as usize];
            if matches!(ev.what, What::Helped | What::LeftLying) {
                cause = ev.cause;
            }
        }
        let here = self.beings[victim as usize].at;
        let worth = if severe { -0.8 } else { -0.45 };
        if cause != 0 {
            let about = offender.unwrap_or(victim);
            let now = f64::from(self.now);
            if self.who_mut(witness).hearsay.learn(Word {
                event: cause,
                about,
                worth,
                source: Source::Saw,
                passed: 0,
                when: now,
            }) {
                self.hears_of_danger(witness, cause, if severe { 0.7 } else { 0.4 });
                if let Some(d) = offender {
                    self.warm(witness, d, worth * 0.4, cause);
                }
            }
        } else if let Some(d) = offender {
            self.warm(witness, d, worth * 0.4, 0);
        }
        if severe
            && cause != 0
            && let Some(d) = offender
        {
            let recently_reported = self.cases.iter().any(|c| {
                c.open
                    && c.who == d
                    && (c.crime == cause
                        || self.book.events[c.crime as usize].when + 10 * MINUTE >= self.now)
            });
            if !recently_reported {
                let dead = !self.beings[victim as usize].alive;
                let days = if dead { 40.0 } else { 6.0 };
                let fine = if dead { 80_000 } else { 30_000 };
                self.beings[d as usize].threads.law = cause;
                self.report(witness, cause, here, d, true, days, fine);
            }
        }
        let already_rescued = if cause != 0 && (cause as usize) < self.book.events.len() {
            let cause_when = self.book.events[cause as usize].when;
            self.book
                .events
                .iter()
                .rev()
                .take_while(|ev| ev.when >= cause_when)
                .any(|ev| matches!(ev.what, What::Helped | What::LeftLying) && ev.cause == cause)
        } else {
            false
        };
        let b = &self.beings[victim as usize];
        let already_healing = b.act == Act::Heal
            || b.trip
                .as_ref()
                .is_some_and(|t| t.plan.act == Act::Heal);
        if b.alive && !already_healing && !already_rescued && (b.health < 0.45 || !self.can_stand(victim)) {
            self.somebody_helps(victim, &[witness], here, cause);
        }
    }

    /// Hyperextension of a joint past its comfort limit by `past_rad` radians (e.g. from a
    /// physics ragdoll or grapple). Ignores non-finite or small angles (`< 0.15` rad, ~8.6 deg).
    ///
    /// GUESS: biomechanical damage bands past the physiological stop:
    /// - `0.15..=0.45` rad (~8.6-25.8 deg): soft ligament/muscle strain or sprain
    /// - `0.45..=0.80` rad (~25.8-45.8 deg): joint dislocation or severe ligament twist
    /// - `> 0.80` rad (> 45.8 deg): peri-articular / limb fracture
    pub fn joint_strain(&mut self, id: Id, spot: Site, past_rad: f32, by: Option<Id>) {
        if !past_rad.is_finite()
            || past_rad < 0.15
            || !self.is_person(id)
            || !self.beings[id as usize].alive
            || self.who(id).age < 18
        {
            return;
        }
        self.own_dice(id.into());
        self.feel(id);
        let (how, target, hard, drop) = if past_rad <= 0.45 {
            let hard = match spot {
                Site::Knee => 0.12,
                Site::Hand => 0.16,
                Site::Foot | Site::Thigh => 0.18,
                Site::Shoulder | Site::Back => 0.20,
                _ => 0.15,
            };
            (How::Fall, spot, hard, 0.04)
        } else if past_rad <= 0.80 {
            match spot {
                Site::Hand => (How::Fist, Site::Hand, 0.20, 0.10),
                Site::Foot => (How::Fall, Site::Foot, 0.22, 0.10),
                _ => (How::Fall, spot, 0.35, 0.10),
            }
        } else {
            let (target, hard) = match spot {
                Site::Knee => (Site::Shin, 0.65),
                Site::Hand | Site::Foot => (spot, 0.55),
                Site::Shoulder | Site::Shin => (spot, 0.65),
                Site::Back => (spot, 0.70),
                Site::Thigh => (spot, 0.72),
                _ => (spot, 0.68),
            };
            (How::Fall, target, hard, 0.20)
        };
        let here = self.beings[id as usize].at;
        let from = by.filter(|&d| d != id && self.is_person(d));
        let e = self.note(What::Accident, id, from, Some(here), 0, how as i64);
        self.weakens(id, drop, from, e);
        if self.beings[id as usize].alive {
            self.wounds(id, Blow::new(how, hard).at(target), from, e);
            if let Some(d) = from {
                self.warm(id, d, -0.25, e);
            }
        }
    }

    /// Whether the legs, the back and the head of `id` let them get up.
    pub fn can_stand(&self, id: Id) -> bool {
        let b = &self.beings[id as usize];
        let floors = |i: &Injury| {
            let f = i.what.facts();
            i.is_open()
                && matches!(f.needs, Needs::Bed(_))
                && matches!(f.part, Part::Leg | Part::Back | Part::Head)
        };
        b.alive
            && !(self.is_person(id)
                && (b.health < 0.25 || self.who(id).injuries.iter().any(floors)))
    }

    /// Hours at work with things that cut, turn and fall. Tired, drunk and hurting people
    /// get caught more often, and what tired them is the cause.
    pub(crate) fn works_safely(&mut self, id: Id, trade: Trade, hours: f32) {
        // Injuries for 100 people in a year at work, about as counted: farms, mills and
        // workshops most. A year here is short, and as much happens in it.
        let (how, yearly) = match trade {
            Trade::Hand => (How::Machine, 5.0),
            Trade::Mill => (How::Machine, 4.0),
            Trade::Mechanic => (How::Machine, 4.0),
            Trade::Cook => (How::Sharp, 3.5),
            Trade::Nurse | Trade::Officer => (How::Fall, 3.5),
            _ => return,
        };
        let b = &self.beings[id as usize];
        let p = self.who(id);
        let slip = 1.0
            + 2.0 * (b.tired - 0.6).max(0.0)
            + 4.0 * p.drunk
            + p.strain.0
            + p.hampered(Part::Arm);
        let shift = hours / (8.0 * 0.7 * YEAR as f32);
        if !self.rng.chance(yearly / 100.0 * shift * slip) {
            return;
        }
        let why = if slip > 1.5 { self.strained_by(id) } else { 0 };
        // Most of it is small.
        let hard = self.rng.unit().powi(4);
        let e = self.note(
            What::Accident,
            id,
            None,
            Some(self.beings[id as usize].at),
            why,
            how as i64,
        );
        self.weakens(id, 0.35 * hard, None, e);
        if self.beings[id as usize].alive {
            let blow = Blow::new(how, hard);
            self.wounds(id, blow, None, e);
        }
    }

    /// What this blow does to the body of `id`.
    pub(crate) fn wounds(&mut self, id: Id, blow: Blow, from: Option<Id>, cause: EventId) {
        let spot = match blow.spot {
            Some(s) => s,
            None => self.lands(blow.how),
        };
        // Fists bruise. To break a face takes somebody who has learned to hit.
        let bare = blow.how == How::Fist && spot != Site::Hand;
        let untrained = from.is_some_and(|f| self.is_person(f) && !self.who(f).is_trained());
        let hits = if bare && untrained { 0.54 } else { 1.0 };
        // Old bones break sooner. GUESS: by a third at eighty.
        let age = self.who(id).age as f32;
        let hard = blow.hard * hits * (1.0 + ((age - 50.0) / 90.0).max(0.0));
        let Some(mut what) = Wound::from(blow.how, spot, hard) else {
            return;
        };
        if what == Wound::LostArm && !self.rules.lost_limbs {
            what = Wound::BrokenArm;
        }
        let left = self.rng.chance(0.5);
        let now = self.now;
        // The same place again: only the worse of the two counts.
        let same = |i: &Injury| {
            let (f, g) = (i.what.facts(), what.facts());
            f.spot == g.spot && f.tissue == g.tissue && i.left == left
        };
        if let Some(i) = self.who(id).injuries.iter().position(same) {
            if self.who(id).injuries[i].bad >= what.facts().worst {
                return;
            }
            self.who_mut(id).injuries.remove(i);
        }
        let mut event = cause;
        if what.is_bad() {
            let from = from.filter(|&f| f != id);
            let here = self.beings[id as usize].at;
            event = self.note(What::Injured, id, from, Some(here), cause, what as i64);
            self.beings[id as usize].threads.body = event;
        }
        self.who_mut(id)
            .injuries
            .push(Injury::new(what, left, now, event));
    }

    pub(crate) fn injuries_hour(&mut self, id: Id) {
        let mut settled = Vec::new();
        // Whoever walks to work on it keeps it from mending.
        let b = &self.beings[id as usize];
        let on_it = b.trip.is_some() || matches!(b.act, Act::Work | Act::Patrol);
        let in_clinic = b.act == Act::Heal && b.trip.is_none();
        let now = self.now;
        let mut total_bleed = 0.0f32;
        let mut worst_bleed = 0.0f32;
        let mut bleed_cause: EventId = 0;
        self.who_mut(id).injuries.retain_mut(|i| {
            if i.bad > i.stays {
                let rest = if on_it && i.part() == Part::Leg {
                    0.5
                } else {
                    1.0
                };
                i.bad = (i.bad - rest * i.mends() / 24.0).max(i.stays);
                if i.bad == i.stays && i.stays > 0.0 {
                    settled.push(*i);
                }
            }
            if !in_clinic && i.care != Care::Treated && !i.is_old() {
                let rate = i.what.bleed_rate();
                if rate > 0.0 {
                    let f = i.what.facts();
                    let scale = (i.bad / f.worst.max(1e-4)).clamp(0.0, 1.0);
                    // GUESS: minor external lacerations clot over ~8 hours; major vascular or
                    // internal organ hemorrhage continues until treated at a clinic.
                    let clot = if rate <= 0.025 && i.what != Wound::CrackedSkull {
                        let age_h = now.saturating_sub(i.since) as f32 / HOUR as f32;
                        (1.0 - age_h / 8.0).max(0.0)
                    } else {
                        1.0
                    };
                    let b_rate = rate * scale * clot;
                    if b_rate > 0.0 {
                        total_bleed += b_rate;
                        if b_rate > worst_bleed {
                            worst_bleed = b_rate;
                            bleed_cause = i.event;
                        }
                    }
                }
            }
            i.bad > 0.0
        });
        for i in settled {
            self.note(What::Maimed, id, None, None, i.event, i.what as i64);
        }
        // Open vascular or internal hemorrhage does not wait.
        if total_bleed > 0.0 {
            let health = self.beings[id as usize].health;
            // GUESS: hypovolemic shock accelerates deterioration below 35% health.
            let shock = if health < 0.35 {
                1.0 + 1.5 * ((0.35 - health) / 0.35)
            } else {
                1.0
            };
            let loss = total_bleed * shock;
            let cause = if bleed_cause != 0 {
                bleed_cause
            } else {
                self.beings[id as usize].threads.body
            };
            self.weakens(id, loss, None, cause);
            if loss >= 0.04
                && self.beings[id as usize].alive
                && self.beings[id as usize].trip.is_none()
            {
                let here = self.beings[id as usize].at;
                self.spill(
                    Spot::At(here),
                    Stuff::Blood,
                    (loss * 1200.0).min(400.0),
                    cause,
                    Some(id),
                );
            }
        }
    }

    /// How much draws `id` to the clinic, 0 to 1, for how long, and what speaks loudest
    /// against it. `None` if nothing has to be seen to.
    pub fn draws_to_clinic(&self, id: Id, urged: f32) -> Option<(f32, Time, Against)> {
        let p = self.who(id);
        let i = p.worst_open()?;
        let f = i.what.facts();
        let hours = match f.needs {
            Needs::Nothing => return None,
            Needs::Nurse(h) | Needs::Bed(h) => Time::from(h),
        };
        // It does not get better by itself, and with every day that is clearer.
        let days = (self.now - i.since) as f32 / DAY as f32;
        let bed = if matches!(f.needs, Needs::Bed(_)) {
            0.35
        } else {
            0.0
        };
        let sorry = if i.is_out() { 0.12 } else { 0.04 };
        let pulls = i.bad + bed + urged + (sorry * days).min(0.5);
        let work = p.job.map_or(0.0, |j| {
            let s = self.jobs[j as usize].shift(self.now);
            let soon = s.0 < self.now + 3 * HOUR;
            if soon {
                0.1 + 0.25 * p.nature.diligent
            } else {
                0.0
            }
        });
        let law = self.beings[id as usize].threads.law;
        let hides = law != 0 && p.jailed_until <= self.now && p.record > 0;
        let against = [
            (0.4 * p.nature.bold, Against::Pride),
            (0.35 * p.poor(), Against::Money),
            (work, Against::Work),
            (if hides { 0.3 } else { 0.0 }, Against::Police),
        ];
        let most = against
            .iter()
            .fold(against[0], |a, b| if b.0 > a.0 { *b } else { a });
        let no: f32 = 0.15 + against.iter().map(|a| a.0).sum::<f32>();
        // Whoever cannot stand is not asked.
        if f.worst >= 0.95 && bed > 0.0 {
            return Some((1.0, hours * HOUR, most.1));
        }
        Some(((pulls - no).clamp(-1.0, 1.0), hours * HOUR, most.1))
    }

    /// `id` thinks about going. True if they want to.
    pub(crate) fn minds_wound(&mut self, id: Id, urged: f32) -> Option<Time> {
        let (pull, hours, why) = self.draws_to_clinic(id, urged)?;
        if pull > 0.0 {
            return Some(hours);
        }
        let i = *self.who(id).worst_open()?;
        if i.care == Care::None {
            let n = i.what as i64 * 4 + why as i64;
            self.note(What::RefusedCare, id, None, None, i.event, n);
        }
        for j in &mut self.who_mut(id).injuries {
            if j.is_open() {
                j.care = Care::Refused(why);
            }
        }
        None
    }

    /// The nurse sees to everything that has to be seen to.
    pub(crate) fn treated(&mut self, id: Id, at: PlaceId) {
        let Some(worst) = self.who(id).worst_open().copied() else {
            return;
        };
        let mut bill = 0;
        for i in &mut self.who_mut(id).injuries {
            if i.is_open() && !i.is_old() {
                bill += price(i.what.facts().needs);
                i.treat();
            }
        }
        self.who_mut(id).bills += bill;
        let n = worst.what as i64;
        let e = self.note(What::Treated, id, None, Some(at), worst.event, n);
        self.beings[id as usize].threads.body = e;
    }

    /// What is wrong with somebody, in words: the worst first.
    pub fn ails(&self, id: Id) -> Vec<String> {
        if !self.is_person(id) {
            return Vec::new();
        }
        let mut all: Vec<&Injury> = self.who(id).injuries.iter().collect();
        all.sort_by(|a, b| b.bad.total_cmp(&a.bad));
        all.iter().map(|i| self.ail(i)).collect()
    }

    fn ail(&self, i: &Injury) -> String {
        let (name, place) = (i.what.name(), i.what.place(i.left));
        if i.is_lost() && i.is_old() {
            return format!("{name}, {place}: healed over");
        }
        if i.is_old() {
            return if i.stays > TRACE {
                format!("{name} long ago, {place}: it never healed right")
            } else {
                format!("{name} long ago, {place}: it still aches now and then")
            };
        }
        let days = (self.now - i.since) / DAY;
        let ago = match days {
            0 => "today".into(),
            1 => "yesterday".into(),
            n => format!("{n} days ago"),
        };
        let care = match i.care {
            Care::Treated => format!("; at the clinic: {}", i.what.treatment()),
            Care::Refused(why) => format!("; will not see a nurse: {}", why.words()),
            Care::None if i.is_open() => "; nobody has looked at it yet".into(),
            Care::None => String::new(),
        };
        let bad = if i.stays > TRACE && !i.is_lost() {
            ", and it will not heal right"
        } else {
            ""
        };
        let left = match i.days_left() {
            None => "it will not go back by itself".into(),
            Some(d) if d < 1.5 => "nearly healed".into(),
            Some(d) => format!("{} more days{bad}", d.round()),
        };
        format!("{name}, {place}, {ago}{care}; {left}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_blow_decides_what_gives() {
        use {How::*, Wound::*};
        for (how, spot, hard, what) in [
            (Fist, Site::Nose, 0.1, Nosebleed),
            (Fist, Site::Nose, 0.3, BrokenNose),
            (Fist, Site::Shoulder, 0.35, ShoulderOut),
            (Fall, Site::Foot, 0.1, SprainedAnkle),
            (Fall, Site::Foot, 0.4, BrokenAnkle),
            (Car, Site::Chest, 0.7, BrokenRibs),
        ] {
            assert_eq!(Wound::from(how, spot, hard), Some(what));
        }
        // Every blow finds something wherever it can land.
        for how in How::ALL {
            for (spot, _) in how.lands() {
                assert!(Wound::from(how, *spot, 0.0).is_some(), "{how:?} {spot:?}");
            }
        }
    }

    /// A thousand people of about thirty, and what happened to each.
    fn thousand(mut hit: impl FnMut(&mut World, Id)) -> [u32; 5] {
        let mut w = World::small(1);
        let id = (0..w.beings.len() as Id)
            .find(|&i| w.is_person(i) && (20..40).contains(&w.who(i).age))
            .unwrap();
        // Somebody hurt, something broken, out of joint, needs a bed, a part is gone.
        let mut n = [0; 5];
        for _ in 0..1000 {
            w.who_mut(id).injuries.clear();
            hit(&mut w, id);
            let all = &w.who(id).injuries;
            let any = |f: &dyn Fn(&Injury) -> bool| u32::from(all.iter().any(f));
            n[0] += any(&|_| true);
            n[1] += any(&|i| i.what.facts().tissue == Tissue::Bone);
            n[2] += any(&Injury::is_out);
            n[3] += any(&|i| matches!(i.what.facts().needs, Needs::Bed(_)));
            n[4] += any(&Injury::is_lost);
        }
        n
    }

    /// Bare hands bruise. Those who learned to hit break more, and a car far more.
    #[test]
    fn what_breaks_bones_is_what_breaks_them_in_life() {
        let fight = |trained: bool| {
            thousand(move |w, id| {
                let other = (0..w.beings.len() as Id)
                    .find(|&i| w.is_person(i) && i != id)
                    .unwrap();
                let n = &mut w.who_mut(other).nature;
                (n.bold, n.diligent) = if trained { (0.9, 0.9) } else { (0.5, 0.5) };
                let bad = w.rng.range(0.12, 0.48);
                for (who, blow) in w.blows_of(other, id, [0.05, bad]) {
                    if who == id {
                        w.wounds(id, blow, Some(other), 0);
                    }
                }
            })
        };
        let by = |how: How, most: f32| {
            thousand(move |w, id| {
                let hard = most * w.rng.unit();
                w.wounds(id, Blow::new(how, hard), None, 0);
            })
        };
        let (plain, trained) = (fight(false), fight(true));
        let (car, ski, fall) = (
            by(How::RunOver, 0.62),
            by(How::Ski, 0.55),
            by(How::Fall, 0.3),
        );
        let work = thousand(|w, id| {
            let hard = w.rng.unit().powi(4);
            w.wounds(id, Blow::new(How::Machine, hard), None, 0);
        });
        println!("of 1000: hurt, broken, out of joint, needs a bed, lost a part");
        for (what, n) in [
            ("a fight", plain),
            ("a trained fighter", trained),
            ("hit by a car on a bicycle", car),
            ("a bad fall on skis", ski),
            ("a fall in the street", fall),
            ("caught in a machine", work),
        ] {
            println!("{what:>26}: {n:?}");
        }
        assert_eq!(plain[0], 1000);
        assert!((10..70).contains(&plain[1]), "a fight mostly bruises");
        assert!(trained[1] > plain[1] * 3 && trained[1] < 400);
        // About 14 in 100 of all, and 12 to 13 stay in hospital.
        assert!((100..260).contains(&car[1]) && (60..190).contains(&car[3]));
        assert!(car[1] > plain[1] * 3 && fall[1] < car[1]);
        assert!((1..15).contains(&work[4]), "rare, and it happens");
    }

    /// The faster the car, the worse, and as much worse as in life.
    #[test]
    fn a_car_does_what_its_speed_does() {
        let mut w = World::small(3);
        w.advance(DAY);
        let id = (0..w.beings.len() as Id)
            .find(|&i| w.is_person(i) && (35..55).contains(&w.who(i).age))
            .unwrap();
        for (mph, least, most) in [
            (6.0, 0, 5),
            (24.1, 40, 180),
            (40.6, 380, 620),
            (54.6, 820, 960),
        ] {
            let (mut dead, mut lie, mut broken) = (0, 0, 0);
            for k in 0..1000 {
                let mut w = w.clone();
                w.seed = k * 7919 + 1;
                w.who_mut(id).injuries.clear();
                w.beings[id as usize].health = 1.0;
                w.run_over(id, mph / 2.237, None);
                dead += u32::from(!w.beings[id as usize].alive);
                lie += u32::from(!w.can_stand(id));
                broken += u32::from(
                    w.who(id)
                        .injuries
                        .iter()
                        .any(|i| i.what.facts().tissue == Tissue::Bone),
                );
            }
            println!(
                "{mph} mph, of 1000: {dead} die, {lie} do not get up, {broken} live with something broken"
            );
            assert!((least..=most).contains(&dead));
        }
    }

    #[test]
    fn a_shoulder_stays_out_until_somebody_puts_it_back() {
        let mut i = Injury::new(Wound::ShoulderOut, true, 0, 0);
        assert_eq!(i.days_left(), None);
        i.treat();
        assert!(i.days_left().is_some_and(|d| (30.0..98.0).contains(&d)));
    }

    #[test]
    fn a_sling_comes_from_the_clinic_and_goes_again() {
        let mut i = Injury::new(Wound::ShoulderOut, true, 0, 0);
        assert!(!i.in_a_sling(DAY), "nobody has put it back");
        i.treat();
        assert!(i.in_a_sling(DAY) && !i.in_a_sling(22 * DAY));
        let mut i = Injury::new(Wound::SprainedAnkle, true, 0, 0);
        i.treat();
        assert!(!i.in_a_sling(DAY));
    }

    #[test]
    fn crutches_are_for_broken_legs_that_were_seen_to() {
        for what in Wound::ALL.iter().copied() {
            let mut i = Injury::new(what, true, 0, 0);
            assert!(!i.on_crutches(DAY), "{what:?}: from the clinic");
            i.treat();
            let broken = matches!(what, Wound::BrokenAnkle | Wound::BrokenShin | Wound::BrokenThigh);
            assert_eq!(i.on_crutches(40 * DAY), broken, "{what:?}");
            assert!(!i.on_crutches(43 * DAY));
        }
    }

    /// The proud, the poor and those with a shift do not go, and pay for it later.
    #[test]
    fn not_everybody_goes_to_the_clinic() {
        let mut w = World::small(3);
        w.advance(DAY);
        let all: Vec<Id> = (0..w.beings.len() as Id)
            .filter(|&i| w.is_person(i) && w.who(i).age >= 18)
            .collect();
        let (mut went, mut not) = (0, 0);
        for id in all {
            w.wounds(
                id,
                Blow {
                    how: How::Fall,
                    spot: Some(Site::Hand),
                    hard: 0.3,
                },
                None,
                0,
            );
            if w.minds_wound(id, 0.0).is_some() {
                went += 1;
                let at = w.beings[id as usize].at;
                w.treated(id, at);
            } else {
                not += 1;
            }
            let words = w.ails(id).remove(0);
            if went + not < 9 {
                println!("{words}");
            }
            // In the end nobody keeps an arm out of joint for ever, and with a friend they go sooner.
            let i = w.who(id).injuries[0];
            assert!(i.care != Care::None);
        }
        assert!(went > 3 && not > 3, "{went} went, {not} did not");
    }
}
