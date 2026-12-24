// SPDX-License-Identifier: MPL-2.0
//! Brinewick, an original non-combat coastal settlement. No content dependencies.
//!
//! Behavior references: docs/ports/hyper-gamedev-suite/01_feature_audit.md
//! domains 6–8 and the local editor property inventory. Mirrors the roles of
//! AC_CH_Perception_Abstract, AC_Memory, AC_CH_Companion_Abstract,
//! AC_CH_Fishing_Abstract, AC_CH_Farming_Abstract and AC_Biome_WeatherManager.
//!
//! * #33–38 schedule-based local decisions, memory, perception, companion orders,
//!   group standing and individual dispositions. Senses use zone adjacency.
//! * #39–40 and #42–46 arrival and activity checks, permission gate, structural
//!   placement, farming, timed fishing, renewable timber and carrying capacity.
//! * #47–50, #53–55 calendar, season, daylight, coastal weather, map discovery,
//!   region changes, wind power and local interaction activation.
//!
//! Scope excludes lockpicking (#41), map loading or level streaming (#51–52),
//! renderer mesh changes, navmesh pathfinding and physical line traces. The
//! caller supplies actual zone entries. Quantities belong to this local economy.

pub use crate::building_survival::{CropStage, WeatherKind};
use crate::{BuildGridGraph, BuildMaterial, CropPlot, CropSpec, FactionStandingMatrix, GridCoord};
use serde::{Deserialize, Serialize};

pub const TICKS_PER_SECOND: u32 = 120;
const SECOND: u64 = TICKS_PER_SECOND as u64;
const HOUR: u64 = SECOND * 10;
const DAY: u64 = HOUR * 24;
const OPENING: u64 = 8 * HOUR;
const MAX_TIME: u64 = (u32::MAX as u64 - 1) * DAY - OPENING;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Region {
    Harbor,
    Grove,
    Garden,
    Pier,
    Beacon,
}
impl Region {
    pub const ALL: [Self; 5] = [
        Self::Harbor,
        Self::Grove,
        Self::Garden,
        Self::Pier,
        Self::Beacon,
    ];
    pub const fn name(self) -> &'static str {
        match self {
            Self::Harbor => "Harbor",
            Self::Grove => "Grove",
            Self::Garden => "Garden",
            Self::Pier => "Pier",
            Self::Beacon => "Beacon",
        }
    }
    const fn bit(self) -> u8 {
        1 << self as u8
    }
    fn adjacent(self, other: Self) -> bool {
        use Region::*;
        matches!(
            (self, other),
            (Harbor, Garden | Pier)
                | (Garden | Pier, Harbor)
                | (Garden, Grove)
                | (Grove, Garden)
                | (Beacon, Grove | Pier)
                | (Grove | Pier, Beacon)
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Activity {
    Travel(Region),
    Talk,
    Recruit,
    WaitHere,
    Follow,
    GatherWood,
    Build,
    Plant,
    Water,
    Harvest,
    Cast,
    Reel,
    CancelFishing,
    DonateFish,
    DonateHarvest,
    TogglePower,
    Unlock,
    Wait,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub message: &'static str,
    /// Number of goods obtained or consumed, if applicable.
    pub quantity: u32,
    pub discovered: Option<Region>,
    pub elapsed_ticks: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("Visit the {0:?} first")]
    Location(Region),
    #[error("There is nobody here right now")]
    NobodyHere,
    #[error("Donate food at the Harbor first")]
    NeedTrust,
    #[error("Ask Mara to join you at the Harbor")]
    NoCompanion,
    #[error("Already done")]
    Already,
    #[error("Gather a bundle of three logs at the Grove")]
    NeedTimber,
    #[error("Wait for the grove to recover")]
    Regrowing,
    #[error("Build the beacon first")]
    NeedBeacon,
    #[error("Plant a seed in the Garden first")]
    NeedCrop,
    #[error("Water the plot and give the crop time to ripen")]
    Unripe,
    #[error("No stock available")]
    NoStock,
    #[error("You cannot carry any more")]
    Capacity,
    #[error("Cast from the Pier first")]
    NoLine,
    #[error("Wait for the float to dip")]
    NoBite,
    #[error("Reel in or cancel first")]
    Busy,
    #[error("This settlement state is invalid")]
    Invalid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Resident {
    Mara,
    Sol,
    Ivo,
}
impl Resident {
    pub const ALL: [Self; 3] = [Self::Mara, Self::Sol, Self::Ivo];
    pub const fn name(self) -> &'static str {
        match self {
            Self::Mara => "Mara",
            Self::Sol => "Sol",
            Self::Ivo => "Ivo",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Duty {
    Welcome,
    Tend,
    Ferry,
    CheckLamp,
    Rest,
    Escort,
    StandBy,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Memory {
    Greeting,
    Timber,
    BeaconBuilt,
    Contribution,
    Light,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Journal {
    last_seen: Option<u64>,
    last_heard: Option<u64>,
    last: Option<Memory>,
    greeted: bool,
    gifts: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentStatus {
    pub resident: Resident,
    pub region: Region,
    pub duty: Duty,
    pub disposition: i32,
    pub last_memory: Option<Memory>,
    pub remembers_greeting: bool,
    pub witnessed_gifts: u32,
    pub recently_seen: bool,
    pub heard_work: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Station {
    Undiscovered,
    Dormant,
    Active,
    Regrowing,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Status {
    pub region: Region,
    pub ticks: u64,
    pub day: u32,
    pub hour: u8,
    pub minute: u8,
    pub daylight: f32,
    pub weather: WeatherKind,
    pub wood: u32,
    pub fish: u32,
    pub harvest: u32,
    pub seeds: u32,
    pub built: bool,
    pub powered: bool,
    pub unlocked: bool,
    pub companion: bool,
    pub following: bool,
    pub trust: i32,
    pub grove_trust: i32,
    pub crop: CropStage,
    pub fishing: bool,
    pub bite: bool,
    /// Number of visited stations, including the starting Harbor.
    pub discovered: u8,
    pub soil: f32,
    pub growth: f32,
    pub supply: u8,
    pub load: u8,
    pub irrigation: bool,
    pub timber_ready: bool,
    pub bite_in_ticks: u32,
    pub bite_remaining_ticks: u32,
}
impl Status {
    pub const fn weather_name(&self) -> &'static str {
        use WeatherKind::*;
        match self.weather {
            Clear => "Clear",
            PartlyCloudy => "Sun breaks",
            Cloudy => "Cloudy",
            Overcast => "Overcast",
            Foggy => "Sea fog",
            LightRain => "Drizzle",
            Rainy => "Rain",
            Blizzard => "Blizzard",
            HailStorm => "Hail",
            SandStorm => "Sandstorm",
        }
    }
    pub const fn crop_name(&self) -> &'static str {
        use CropStage::*;
        match self.crop {
            Empty => "Empty",
            Seed => "Seed",
            Sprout => "Sprout",
            Mature => "Maturing",
            Harvestable => "Ready",
            Withered => "Withered",
        }
    }
    pub fn hint(&self) -> &'static str {
        if self.fishing {
            return if self.bite {
                "Reel now while the float dips"
            } else {
                "Wait for a bite at the Pier"
            };
        }
        if !self.built {
            if self.wood < 3 {
                return if self.timber_ready {
                    "Gather three logs at the Grove"
                } else {
                    "Wait for the grove to recover"
                };
            }
            return "Build a wind beacon at the Beacon";
        }
        if !self.powered {
            return "Switch on the wind grid at the Beacon";
        }
        if self.trust < 20 {
            if self.fish > 0 {
                return "Donate the catch at the Harbor";
            }
            if self.harvest > 0 {
                return "Donate produce at the Harbor";
            }
            if self.region == Region::Pier {
                return "Cast a line and wait for the float to dip";
            }
            return match self.crop {
                CropStage::Empty | CropStage::Withered => "Plant in the Garden or fish at the Pier",
                CropStage::Harvestable => "Harvest the Garden",
                _ if self.soil < 0.65 => "Water the Garden",
                _ => "Wait for the crop to ripen",
            };
        }
        if !self.companion {
            return "Recruit Mara at the Harbor";
        }
        if !self.unlocked {
            return "Unlock the beacon gallery with your harbor pass";
        }
        "The gallery is open. Explore together or tend the Garden"
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Line {
    opens: u64,
    expires: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Escort {
    Home,
    Following,
    Waiting(Region),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Settlement {
    #[serde(deserialize_with = "restore")]
    state: LocalState,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct LocalState {
    seed: u64,
    ticks: u64,
    region: Region,
    map: u8,
    wood: u32,
    fish: u32,
    harvest: u32,
    seeds: u32,
    plot: CropPlot,
    grove_ready: u64,
    line: Option<Line>,
    built: bool,
    switch: bool,
    unlocked: bool,
    escort: Escort,
    trust: i32,
    grove_trust: i32,
    journals: [Journal; 3],
}

fn crop() -> CropSpec {
    CropSpec::standard("starroot", "starroot.seed", "starroot.food", 2, 5.)
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
fn add(stock: &mut u32, n: u32) -> Result<(), Error> {
    *stock = stock.checked_add(n).ok_or(Error::Capacity)?;
    Ok(())
}
fn use_stock(stock: &mut u32) -> Result<(), Error> {
    *stock = stock.checked_sub(1).ok_or(Error::NoStock)?;
    Ok(())
}

impl Settlement {
    pub fn new(seed: u64) -> Self {
        Self {
            state: LocalState {
                seed,
                ticks: 0,
                region: Region::Harbor,
                map: Region::Harbor.bit(),
                wood: 0,
                fish: 0,
                harvest: 0,
                seeds: 3,
                plot: CropPlot::new("kitchen garden"),
                grove_ready: 0,
                line: None,
                built: false,
                switch: false,
                unlocked: false,
                escort: Escort::Home,
                trust: 0,
                grove_trust: 0,
                journals: [Journal::default(); 3],
            },
        }
    }
    fn clock(&self) -> u64 {
        self.state.ticks + OPENING
    }
    fn hour(&self) -> u8 {
        ((self.clock() / HOUR) % 24) as u8
    }
    fn weather(&self) -> WeatherKind {
        use WeatherKind::*;
        let roll = mix(self.state.seed ^ (self.clock() / (HOUR * 3))) % 10;
        match roll {
            0..=2 => Clear,
            3..=4 => PartlyCloudy,
            5 => Cloudy,
            6 => Overcast,
            7 => Foggy,
            8 => LightRain,
            _ => Rainy,
        }
    }
    fn sunlight(&self) -> f32 {
        // Seven-day seasons. A triangular dawn/dusk ramp avoids platform trig.
        let half_hours = [6., 7., 6., 5.][(self.clock() / DAY / 7 % 4) as usize];
        let hour = (self.clock() % DAY) as f32 / HOUR as f32;
        let sun = ((half_hours - (hour - 12.).abs()) * 0.5).clamp(0., 1.);
        let sky = match self.weather() {
            WeatherKind::Clear => 1.,
            WeatherKind::PartlyCloudy => 0.9,
            WeatherKind::Cloudy => 0.8,
            WeatherKind::Rainy | WeatherKind::Foggy => 0.56,
            _ => 0.68,
        };
        sun * sky
    }
    fn supply(&self) -> u8 {
        if !self.state.switch {
            return 0;
        }
        match self.weather() {
            WeatherKind::Clear | WeatherKind::Foggy => 2,
            WeatherKind::Rainy => 4,
            _ => 3,
        }
    }
    pub fn station(&self, region: Region) -> Station {
        if self.state.map & region.bit() == 0 {
            Station::Undiscovered
        } else if self.state.region != region {
            Station::Dormant
        } else if region == Region::Grove && self.state.grove_ready > self.state.ticks {
            Station::Regrowing
        } else {
            Station::Active
        }
    }
    pub fn resident(&self, resident: Resident) -> ResidentStatus {
        use Duty::{CheckLamp, Ferry, Rest, StandBy, Tend, Welcome};
        use Region::*;
        let (region, duty) = match resident {
            Resident::Mara => match self.state.escort {
                Escort::Home => (Harbor, Welcome),
                Escort::Following => (self.state.region, Duty::Escort),
                Escort::Waiting(r) => (r, StandBy),
            },
            Resident::Sol if (6..17).contains(&self.hour()) => (Garden, Tend),
            Resident::Sol if (17..20).contains(&self.hour()) => (Grove, Tend),
            Resident::Ivo
                if (5..18).contains(&self.hour()) && self.weather() != WeatherKind::Foggy =>
            {
                (Pier, Ferry)
            }
            Resident::Ivo
                if (18..23).contains(&self.hour()) || self.weather() == WeatherKind::Foggy =>
            {
                (Beacon, CheckLamp)
            }
            _ => (Harbor, Rest),
        };
        let j = self.state.journals[resident as usize];
        let recent =
            |t: Option<u64>| t.is_some_and(|x| self.state.ticks.saturating_sub(x) < SECOND * 8);
        let faction = if resident == Resident::Sol {
            self.state.grove_trust
        } else {
            self.state.trust
        };
        ResidentStatus {
            resident,
            region,
            duty,
            disposition: (faction + if j.greeted { 3 } else { 0 } + j.gifts.min(12) as i32)
                .clamp(-100, 100),
            last_memory: j.last,
            remembers_greeting: j.greeted,
            witnessed_gifts: j.gifts,
            recently_seen: recent(j.last_seen),
            heard_work: recent(j.last_heard),
        }
    }
    pub fn status(&self) -> Status {
        let supply = self.supply();
        let lamp = supply >= 2 && self.sunlight() < 0.5;
        let irrigation = supply >= 3 && self.growing();
        Status {
            region: self.state.region,
            ticks: self.state.ticks,
            day: (1 + self.clock() / DAY) as u32,
            hour: self.hour(),
            minute: ((self.clock() % HOUR) * 60 / HOUR) as u8,
            weather: self.weather(),
            daylight: self.sunlight(),
            wood: self.state.wood,
            fish: self.state.fish,
            harvest: self.state.harvest,
            seeds: self.state.seeds,
            built: self.state.built,
            powered: self.state.switch,
            unlocked: self.state.unlocked,
            companion: self.state.escort != Escort::Home,
            following: self.state.escort == Escort::Following,
            trust: self.state.trust,
            grove_trust: self.state.grove_trust,
            crop: self.state.plot.stage,
            fishing: self.state.line.is_some(),
            bite: self
                .state
                .line
                .is_some_and(|l| self.state.ticks >= l.opens && self.state.ticks < l.expires),
            bite_in_ticks: self
                .state
                .line
                .map_or(0, |l| l.opens.saturating_sub(self.state.ticks) as u32),
            bite_remaining_ticks: self.state.line.map_or(0, |l| {
                l.expires.saturating_sub(self.state.ticks.max(l.opens)) as u32
            }),
            discovered: self.state.map.count_ones() as u8,
            soil: self.state.plot.soil_hydration as f32,
            growth: self.state.plot.growth_progress as f32,
            supply,
            load: u8::from(self.state.switch) + u8::from(lamp) + u8::from(irrigation),
            irrigation,
            timber_ready: self.state.grove_ready <= self.state.ticks,
        }
    }
    pub fn hint(&self) -> &'static str {
        self.status().hint()
    }
    fn growing(&self) -> bool {
        matches!(
            self.state.plot.stage,
            CropStage::Seed | CropStage::Sprout | CropStage::Mature
        )
    }

    /// Advance the absolute 120 Hz clock. Crops update at fixed, whole-second
    /// boundaries, including while the player is in a different region. Dormant
    /// plots and long absences cost no updates after a crop withers.
    pub fn advance(&mut self, ticks: u32) {
        let end = self
            .state
            .ticks
            .saturating_add(u64::from(ticks))
            .min(MAX_TIME);
        if self.state.ticks / SECOND < end / SECOND
            && (self.growing() || self.state.plot.stage == CropStage::Harvestable)
        {
            let spec = crop();
            while self.state.ticks / SECOND < end / SECOND
                && (self.growing() || self.state.plot.stage == CropStage::Harvestable)
            {
                self.state.ticks = (self.state.ticks / SECOND + 1) * SECOND;
                let power = self.supply();
                if power >= 3 && self.growing() {
                    self.state.plot.water(0.05);
                }
                let light = self.sunlight().max(if power >= 2 { 0.68 } else { 0. });
                self.state
                    .plot
                    .tick(
                        1.,
                        self.weather().default_precipitation(),
                        light as f64,
                        18.,
                        &spec,
                    )
                    .expect("validated settlement has one crop kind");
                // Use fixed decimal precision for matching JSON round-trips.
                for v in [
                    &mut self.state.plot.soil_hydration,
                    &mut self.state.plot.growth_progress,
                    &mut self.state.plot.hydration_quality_accum,
                ] {
                    *v = (*v * 1_000_000.).round() / 1_000_000.;
                }
            }
        }
        self.state.ticks = end;
        if self.state.line.is_some_and(|l| end >= l.expires) {
            self.state.line = None;
        }
    }

    fn observe(&mut self, what: Memory, loud: bool) {
        for who in Resident::ALL {
            let there = self.resident(who).region;
            let seen = there == self.state.region;
            let heard = loud
                && (seen
                    || (there.adjacent(self.state.region) && self.weather() != WeatherKind::Rainy));
            let j = &mut self.state.journals[who as usize];
            if seen {
                j.last_seen = Some(self.state.ticks);
            }
            if heard {
                j.last_heard = Some(self.state.ticks);
            }
            if seen || heard {
                j.last = Some(what);
            }
            if seen && what == Memory::Contribution {
                j.gifts = j.gifts.saturating_add(1);
            }
        }
    }

    fn reputation(&mut self, group: &str, delta: i32) -> Result<(), Error> {
        // Persist compact balances instead of a tuple-keyed map in JSON.
        let mut matrix = FactionStandingMatrix::new();
        matrix.register_faction("quay", "Quay guild", self.state.trust);
        matrix.register_faction("grove", "Seed keepers", self.state.grove_trust);
        matrix.set_directed_relation("quay", "grove", 0.25);
        matrix
            .adjust_reputation(group, delta)
            .map_err(|_| Error::Invalid)?;
        self.state.trust = matrix.standing("quay").ok_or(Error::Invalid)?;
        self.state.grove_trust = matrix.standing("grove").ok_or(Error::Invalid)?;
        Ok(())
    }

    fn require(&self, region: Region) -> Result<(), Error> {
        if self.state.region == region {
            Ok(())
        } else {
            Err(Error::Location(region))
        }
    }

    /// Preflight building uses the same occupied slots and support rules as
    /// ordinary runtime construction. The fixed plan is rebuilt on demand.
    pub fn beacon_plan() -> Result<BuildGridGraph, Error> {
        let mut graph = BuildGridGraph::new();
        let pad = GridCoord::new(0, 0, 0);
        graph
            .place_foundation(pad, BuildMaterial::Wood)
            .map_err(|_| Error::Invalid)?;
        graph
            .place_center_pillar(pad, BuildMaterial::Wood, false)
            .map_err(|_| Error::Invalid)?;
        Ok(graph)
    }

    /// Actions are committed only as a complete transaction. Polling status,
    /// failing a check or leaving a station cannot duplicate a reward.
    pub fn interact(&mut self, action: Activity) -> Result<Outcome, Error> {
        let mut staged = self.clone();
        let outcome = staged.apply(action)?;
        *self = staged;
        Ok(outcome)
    }

    fn apply(&mut self, action: Activity) -> Result<Outcome, Error> {
        use Activity::*;
        use Region::*;
        let mut quantity = 0;
        let mut discovered = None;
        let started = self.state.ticks;
        if self.state.line.is_some() && !matches!(action, Travel(_) | Reel | CancelFishing | Wait) {
            return Err(Error::Busy);
        }
        let message = match action {
            Travel(dest) => {
                if self.state.region == dest {
                    return Err(Error::Already);
                }
                self.state.line = None;
                self.state.region = dest;
                if self.state.map & dest.bit() == 0 {
                    discovered = Some(dest);
                    self.state.map |= dest.bit();
                }
                "Arrived"
            }
            Talk => {
                let who = Resident::ALL
                    .into_iter()
                    .find(|r| self.resident(*r).region == self.state.region)
                    .ok_or(Error::NobodyHere)?;
                let familiar = self.state.journals[who as usize].greeted;
                self.state.journals[who as usize].greeted = true;
                self.observe(Memory::Greeting, false);
                match (who, familiar) {
                    (Resident::Mara, _) if self.state.trust >= 20 => {
                        "Mara offers you a pass to the beacon gallery."
                    }
                    (Resident::Mara, false) => {
                        "Mara needs fish or fresh produce for the quay kitchen."
                    }
                    (Resident::Mara, true) => {
                        "Mara remembers you. The old beacon needs three logs."
                    }
                    (Resident::Sol, _) => {
                        "Sol waters at dawn. The pump runs when the wind picks up."
                    }
                    (Resident::Ivo, _) => "Ivo says to reel the moment the float dips.",
                }
            }
            Recruit => {
                self.require(Harbor)?;
                if self.state.escort != Escort::Home {
                    return Err(Error::Already);
                }
                if self.state.trust < 20 {
                    return Err(Error::NeedTrust);
                }
                self.state.escort = Escort::Following;
                "Mara joins you and helps carry timber."
            }
            WaitHere => {
                match self.state.escort {
                    Escort::Home => return Err(Error::NoCompanion),
                    Escort::Waiting(_) => return Err(Error::Already),
                    _ => {}
                }
                self.state.escort = Escort::Waiting(self.state.region);
                "Mara will wait here."
            }
            Follow => {
                match self.state.escort {
                    Escort::Home => return Err(Error::NoCompanion),
                    Escort::Waiting(r) => self.require(r)?,
                    _ => return Err(Error::Already),
                }
                self.state.escort = Escort::Following;
                "Mara follows you."
            }
            GatherWood => {
                self.require(Grove)?;
                if self.state.ticks < self.state.grove_ready {
                    return Err(Error::Regrowing);
                }
                let capacity = if self.state.escort == Escort::Following {
                    6
                } else {
                    3
                };
                if self.state.wood >= capacity {
                    return Err(Error::Capacity);
                }
                self.state.grove_ready = self.state.ticks + SECOND * 60;
                quantity = 3;
                add(&mut self.state.wood, quantity)?;
                self.observe(Memory::Timber, true);
                self.reputation("grove", -2)?;
                "Gathered three logs. New saplings need time."
            }
            Build => {
                self.require(Beacon)?;
                if self.state.built {
                    return Err(Error::Already);
                }
                let plan = Self::beacon_plan()?;
                quantity = 1 + plan.piece_count() as u32;
                self.state.wood = self
                    .state
                    .wood
                    .checked_sub(quantity)
                    .ok_or(Error::NeedTimber)?;
                self.state.built = true;
                self.observe(Memory::BeaconBuilt, true);
                "Raised the beacon mast. Switch on the wind grid."
            }
            TogglePower => {
                self.require(Beacon)?;
                if !self.state.built {
                    return Err(Error::NeedBeacon);
                }
                self.state.switch = !self.state.switch;
                self.observe(Memory::Light, false);
                if self.state.switch {
                    "Wind grid online. Night lamps have priority."
                } else {
                    "Wind grid offline."
                }
            }
            Unlock => {
                self.require(Beacon)?;
                if !self.state.built {
                    return Err(Error::NeedBeacon);
                }
                if self.state.unlocked {
                    return Err(Error::Already);
                }
                if self.state.trust < 20 {
                    return Err(Error::NeedTrust);
                }
                self.state.unlocked = true;
                "Opened the gallery. The tide clock is visible again."
            }
            Plant => {
                self.require(Garden)?;
                if self.state.plot.stage == CropStage::Withered {
                    self.state
                        .plot
                        .clear_withered()
                        .map_err(|_| Error::Invalid)?;
                    add(&mut self.state.seeds, 1)?;
                }
                if self.state.plot.stage != CropStage::Empty {
                    return Err(Error::Already);
                }
                use_stock(&mut self.state.seeds)?;
                self.state.plot.plant(&crop()).map_err(|_| Error::Invalid)?;
                self.state.plot.soil_hydration = 0.15;
                quantity = 1;
                "Planted starroot. Water it before waiting."
            }
            Water => {
                self.require(Garden)?;
                if !self.growing() {
                    return Err(Error::NeedCrop);
                }
                if self.state.plot.soil_hydration >= 1.0 {
                    return Err(Error::Already);
                }
                self.state.plot.water(1.);
                "Soil watered."
            }
            Harvest => {
                self.require(Garden)?;
                let goods = self
                    .state
                    .plot
                    .harvest(&crop())
                    .map_err(|_| Error::Unripe)?;
                quantity = goods.quantity;
                add(&mut self.state.seeds, 1)?;
                add(&mut self.state.harvest, quantity)?;
                "Lifted ripe starroot and saved a seed."
            }
            Cast => {
                self.require(Pier)?;
                let delay = SECOND + mix(self.state.seed ^ self.state.ticks) % SECOND;
                self.state.line = Some(Line {
                    opens: self.state.ticks + delay,
                    expires: self.state.ticks + 5 * SECOND,
                });
                "Line cast. Watch the float."
            }
            Reel => {
                self.require(Pier)?;
                let line = self.state.line.ok_or(Error::NoLine)?;
                if self.state.ticks < line.opens {
                    return Err(Error::NoBite);
                }
                if self.state.ticks >= line.expires {
                    return Err(Error::NoLine);
                }
                add(&mut self.state.fish, 1)?;
                self.state.line = None;
                quantity = 1;
                "Landed a silver bream."
            }
            CancelFishing => {
                self.state.line.take().ok_or(Error::NoLine)?;
                "Line stowed."
            }
            DonateFish | DonateHarvest => {
                self.require(Harbor)?;
                use_stock(if action == DonateFish {
                    &mut self.state.fish
                } else {
                    &mut self.state.harvest
                })?;
                self.reputation("quay", 20)?;
                self.observe(Memory::Contribution, false);
                quantity = 1;
                "The quay kitchen accepts your gift. You earned a harbor pass."
            }
            Wait => {
                if let Some(line) = self.state.line {
                    if self.state.ticks >= line.opens {
                        return Err(Error::Busy);
                    }
                    self.advance((line.opens - self.state.ticks) as u32);
                    "The float dipped. Reel now."
                } else {
                    self.advance(TICKS_PER_SECOND * 20);
                    "Two hours pass."
                }
            }
        };
        Ok(Outcome {
            message,
            quantity,
            discovered,
            elapsed_ticks: (self.state.ticks - started) as u32,
        })
    }
}

fn restore<'de, D: serde::Deserializer<'de>>(input: D) -> Result<LocalState, D::Error> {
    let s = LocalState::deserialize(input)?;
    let p = &s.plot;
    let occupied = p.stage != CropStage::Empty;
    let valid = s.ticks <= MAX_TIME
        && s.map < 32
        && s.map & Region::Harbor.bit() != 0
        && s.map & s.region.bit() != 0
        && s.wood <= 6
        && s.wood % 3 == 0
        && s.seeds == if occupied { 2 } else { 3 }
        && (!s.switch || s.built)
        && (!s.unlocked || (s.built && s.trust >= 20))
        && (s.escort == Escort::Home || s.trust >= 20)
        && (0..=5000).contains(&s.trust)
        && (-3000..=5000).contains(&s.grove_trust)
        && s.grove_ready <= s.ticks + 60 * SECOND
        && s.line.is_none_or(|line| {
            s.region == Region::Pier
                && line.opens < line.expires
                && line.expires > s.ticks
                && line.expires <= s.ticks + 5 * SECOND
                && (361..=480).contains(&(line.expires - line.opens))
        })
        && s.journals.iter().all(|j| {
            [j.last_seen, j.last_heard]
                .into_iter()
                .flatten()
                .all(|t| t <= s.ticks)
        })
        && p.planted_crop_id.as_deref() == occupied.then_some("starroot")
        && [p.soil_hydration, p.growth_progress, p.fertilizer_bonus]
            .into_iter()
            .all(|v| (0.0..=1.0).contains(&v))
        && [
            p.dry_stress_seconds,
            p.harvestable_age_seconds,
            p.hydration_quality_accum,
            p.growth_ticks_accum,
        ]
        .into_iter()
        .all(|v| v.is_finite() && v >= 0.);
    if valid {
        Ok(s)
    } else {
        Err(serde::de::Error::custom("inconsistent settlement snapshot"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Activity::*;
    use Region::*;

    fn success(game: &mut Settlement, plan: &[Activity]) {
        for &action in plan {
            game.interact(action)
                .unwrap_or_else(|e| panic!("{action:?}: {e}"));
        }
    }

    fn refusal(game: &mut Settlement, action: Activity, error: Error) {
        let before = game.clone();
        assert_eq!(game.interact(action), Err(error));
        assert_eq!(*game, before);
    }

    #[test]
    fn supplies_open_the_beacon_and_mara_can_stay_behind() {
        let mut game = Settlement::new(283);
        refusal(&mut game, Recruit, Error::NeedTrust);
        assert_eq!(game.station(Grove), Station::Undiscovered);
        success(&mut game, &[Talk, Travel(Grove), GatherWood]);
        assert!(game.resident(Resident::Mara).remembers_greeting);
        assert_eq!(game.station(Grove), Station::Regrowing);
        refusal(&mut game, GatherWood, Error::Regrowing);
        success(&mut game, &[Travel(Beacon), Build, TogglePower]);
        refusal(&mut game, Build, Error::Already);
        refusal(&mut game, Unlock, Error::NeedTrust);
        assert_eq!(game.status().wood, 0);
        success(&mut game, &[Travel(Garden), Plant, Water]);
        refusal(&mut game, Harvest, Error::Unripe);
        success(&mut game, &[Wait, Harvest]);
        refusal(&mut game, Harvest, Error::Unripe);
        success(&mut game, &[Travel(Pier), Cast]);
        refusal(&mut game, Reel, Error::NoBite);
        success(&mut game, &[Wait, Reel]);
        refusal(&mut game, Reel, Error::NoLine);
        success(&mut game, &[Travel(Harbor), DonateFish, Recruit]);
        refusal(&mut game, DonateFish, Error::NoStock);
        assert_eq!(game.status().trust, 20);
        assert_eq!(game.status().grove_trust, 3);
        assert_eq!(game.resident(Resident::Mara).witnessed_gifts, 1);
        success(&mut game, &[Travel(Beacon), Unlock, WaitHere, Travel(Pier)]);
        assert_eq!(game.resident(Resident::Mara).region, Beacon);
        refusal(&mut game, Follow, Error::Location(Beacon));
        success(&mut game, &[Travel(Beacon), Follow]);
        let s = game.status();
        assert!(s.following && s.unlocked && s.powered && s.built);
        assert_eq!(s.discovered, 5);
        assert!(s.harvest >= 2);
        assert_eq!(Settlement::beacon_plan().unwrap().piece_count(), 2);
    }

    #[test]
    fn fishing_window_is_half_open_and_travel_cancels() {
        for seed in 0..64 {
            let mut game = Settlement::new(seed);
            success(&mut game, &[Travel(Pier), Cast]);
            let wait = game.status().bite_in_ticks;
            assert!((120..240).contains(&wait));
            game.advance(wait - 1);
            refusal(&mut game, Reel, Error::NoBite);
            game.advance(1);
            assert!(game.status().bite);
            game.advance(600 - wait);
            refusal(&mut game, Reel, Error::NoLine);
            success(&mut game, &[Cast]);
            game.advance(240);
            success(&mut game, &[Reel, Cast, Travel(Garden), Travel(Pier)]);
            refusal(&mut game, Reel, Error::NoLine);
            assert_eq!(game.status().fish, 1);
        }
    }

    #[test]
    fn rain_masks_adjacent_work_and_the_clock_expires_recent_cues() {
        let mut heard = 0;
        let mut masked = 0;
        for seed in 0..64 {
            let mut game = Settlement::new(seed);
            assert_eq!(game.resident(Resident::Sol).region, Garden);
            success(&mut game, &[Travel(Grove), GatherWood]);
            let sol = game.resident(Resident::Sol);
            assert!(!sol.recently_seen);
            if game.status().weather == WeatherKind::Rainy {
                masked += 1;
                assert!(!sol.heard_work);
            } else {
                heard += 1;
                assert!(sol.heard_work);
                assert_eq!(sol.last_memory, Some(Memory::Timber));
            }
            game.advance(8 * TICKS_PER_SECOND);
            assert!(!game.resident(Resident::Sol).heard_work);
            game.advance(52 * TICKS_PER_SECOND);
            assert_eq!(game.station(Grove), Station::Active);
            refusal(&mut game, GatherWood, Error::Capacity);
        }
        assert!(heard > 0 && masked > 0);
    }

    #[test]
    fn saved_cast_retains_its_deadline_and_the_restored_catch_is_consumed_once() {
        let mut first = Settlement::new(4);
        success(&mut first, &[Travel(Pier), Cast]);
        first.advance(96);
        let bytes = serde_json::to_vec(&first).unwrap();
        let mut loaded: Settlement = serde_json::from_slice(&bytes).unwrap();
        for game in [&mut first, &mut loaded] {
            success(game, &[Wait, Reel, Travel(Harbor), DonateFish]);
            refusal(game, DonateFish, Error::NoStock);
        }
        assert_eq!(first, loaded);
        let mut data = serde_json::from_slice::<serde_json::Value>(&bytes).unwrap();
        data["line"]["expires"] = 0.into();
        assert!(serde_json::from_value::<Settlement>(data).is_err());
    }

    #[test]
    fn calendar_grid_and_growth_are_step_invariant_across_restore() {
        let mut a = Settlement::new(398);
        success(&mut a, &[Travel(Garden), Plant, Water]);
        a.advance(171);
        let saved = serde_json::to_string(&a).unwrap();
        let mut b: Settlement = serde_json::from_str(&saved).unwrap();
        a.advance(2503);
        for _ in 0..2503 {
            b.advance(1);
        }
        assert_eq!(a, b);
        assert_eq!(b.status().crop, CropStage::Harvestable);
        let mut altered = serde_json::to_value(&a).unwrap();
        altered["switch"] = true.into();
        assert!(serde_json::from_value::<Settlement>(altered).is_err());
        let mut w = Settlement::new(1);
        assert!(w.status().daylight > 0.5);
        w.advance(12 * HOUR as u32);
        assert_eq!(w.status().daylight, 0.);
        success(
            &mut w,
            &[
                Travel(Grove),
                GatherWood,
                Travel(Beacon),
                Build,
                TogglePower,
                Travel(Garden),
                Plant,
                Water,
                Wait,
            ],
        );
        assert_eq!(w.status().crop, CropStage::Harvestable);
        assert!(w.status().load <= w.status().supply);
        assert_eq!(w.resident(Resident::Sol).duty, Duty::Rest);
        w.advance(4 * HOUR as u32);
        assert_eq!(w.status().day, 2);
    }
}
