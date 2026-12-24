// SPDX-License-Identifier: MPL-2.0
//! A 120 Hz local exploration controller. All mutable replay state is plain data.
//!
//! Mirrors the feature roles of AC_CH_Extended_Movement_Abstract and
//! AC_CH_FirstPersonCamera catalogued in docs/ports/hyper-gamedev-suite/
//! 01_feature_audit.md, domain 1. Covers #1 ground/jump/vault, #2 view,
//! #4 surface/dive, #5 impact recovery, #6 riding and #7 relocation.
//! View orientation is shared with first person. Weapon motion (#3), physical
//! ragdolls, network prediction and animation playback are separate concerns.
//!
//! Coordinates are feet centres in metres, Y up. Supply a continuous floor and
//! a deterministic occupancy test for a standing capsule at the queried radius.
//! This callback path uses bounded substeps and X/Z sliding. It does not provide
//! an exact sweep against arbitrarily thin vertical details. For Rapier spaces,
//! use traversal::TraversalPlan and character_controller's native geometry tests.

use crate::mover2::forward_from_yaw;
use crate::parkour_climb::{SwimController, SwimFeelSpec, SwimInput, SwimMode, WaterVolume};
use crate::traversal::TraversalAgent;
use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// Optional support and propulsion supplied by a mounted game.
/// Ledge is the verified landing point; swimming uses m/s at full input.
#[derive(Default, Clone, Copy, Debug)]
pub struct Traversal {
    pub landing: Option<Vec3>,
    pub swim_speed: Option<[f32; 2]>,
}

pub const RADIUS: f32 = 0.33;
pub const HZ: u32 = 120;
const DT: f32 = 1. / HZ as f32;
const GRAVITY: f32 = -19.;
const STEP: f32 = 0.22;
const CHECK: f32 = 0.05;
const LIMIT: f32 = 100_000.;
const VAULT_TICKS: u8 = 72;

/// Ground speeds in meters per second and horizontal acceleration in m/s².
/// Mounted, swim and recovery speeds belong to their respective controllers.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MovementTuning {
    pub walk: f32,
    pub sprint: f32,
    pub acceleration: f32,
}
impl Default for MovementTuning {
    fn default() -> Self {
        Self {
            walk: 3.8,
            sprint: 6.4,
            acceleration: 30.,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Input {
    /// World-space XZ intent. Y is dive / ascend while swimming.
    pub movement: Vec3,
    /// Radian deltas for yaw (right positive) and pitch (up positive).
    pub look: Vec2,
    pub sprint: bool,
    /// Edge pulses for discrete actions.
    pub jump: bool,
    pub hop: bool,
    pub vault: bool,
    pub toggle_mount: bool,
    pub toggle_view: bool,
    /// Local water surface height. None denotes dry terrain.
    pub water: Option<f32>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    #[default]
    Grounded,
    Airborne,
    Swimming,
    Vaulting,
    Recovering,
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Report {
    /// False means no part of the tick was committed.
    pub valid: bool,
    pub blocked: bool,
    pub jumped: bool,
    pub vaulted: bool,
    pub landed: bool,
    pub impact_speed: f32,
    pub sprinting: bool,
    pub distance: f32,
    pub submerged: bool,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Jetpack {
    must_release: bool,
    equipped: bool,
    thrust: bool,
    active: bool,
    elapsed: u32,
    capacity: u32,
    climb: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Vault {
    from: Vec3,
    to: Vec3,
    top: f32,
    elapsed: u8,
}

impl Vault {
    fn rise(self) -> f32 {
        self.to.y - self.from.y
    }
    // Long ascents use a different clock from short cross-obstacle vaults.
    // A legacy vault can end at most STEP above its start.
    fn phases(self) -> [u8; 3] {
        match self.rise() {
            h if h > 1.45 => [144, 222, 240],
            h if h > STEP + 0.001 => [66, 126, 144],
            _ => [18, 54, VAULT_TICKS],
        }
    }
    fn sample(self, t: u8) -> Vec3 {
        // Lift, traverse and settle. Linear in space per phase, eased in time.
        let (mut a, mut b) = (self.from, self.to);
        a.y = self.top;
        b.y = self.top;
        let [up, across, end] = self.phases();
        let (start, end, s) = match t {
            _ if t <= up => (self.from, a, t as f32 / up as f32),
            _ if t <= across => (a, b, (t - up) as f32 / (across - up) as f32),
            _ => (b, self.to, (t - across) as f32 / (end - across) as f32),
        };
        start.lerp(end, s * s * (3. - 2. * s))
    }
}

struct World<H, B> {
    height: H,
    blocked: B,
}
fn finite(x: f32) -> bool {
    x.is_finite() && x.abs() <= LIMIT
}
fn point(p: Vec3) -> bool {
    p.is_finite() && p.abs().max_element() <= LIMIT
}
fn flat(p: Vec3) -> Vec3 {
    Vec3::new(p.x, 0., p.z)
}

impl<H: Fn(f32, f32) -> f32, B: Fn(Vec3, f32) -> bool> World<H, B> {
    fn ground(&self, p: Vec3) -> Option<f32> {
        if !point(p) {
            return None;
        }
        let y = (self.height)(p.x, p.z);
        finite(y).then_some(y)
    }

    fn support(&self, p: Vec3) -> Option<f32> {
        let y = self.ground(p)?;
        if p.y > y + 0.02 && (self.blocked)(p - Vec3::Y * 0.02, RADIUS) {
            Some(p.y)
        } else {
            Some(y)
        }
    }

    fn segment(&self, a: Vec3, b: Vec3) -> Option<bool> {
        let n = ((b - a).length() / CHECK).ceil().max(1.) as u32;
        if n > 128 {
            return None;
        }
        for i in 1..=n {
            let p = a.lerp(b, i as f32 / n as f32);
            if p.y + 0.001 < self.ground(p)? || (self.blocked)(p, RADIUS) {
                return Some(false);
            }
        }
        Some(true)
    }

    fn pass(&self, pos: Vec3, delta: Vec3, grounded: bool) -> Option<Option<Vec3>> {
        let mut next = pos + delta;
        let floor = self.ground(next)?;
        let rise = floor - pos.y;
        if grounded {
            // Measure the grade along the steepest component. Measuring along
            // travel alone would permit creeping up a cliff by strafing.
            let grade = delta.length() * 0.9 + 0.0001;
            if rise > 0. {
                let uphill = if delta.x.abs() > 1e-6 && delta.z.abs() > 1e-6 {
                    let corner = self.ground(Vec3::new(next.x, pos.y, pos.z))?;
                    Vec3::new((corner - pos.y) / delta.x, 0., (floor - corner) / delta.z)
                } else {
                    delta.normalize_or_zero() * (rise / delta.length().max(1e-6))
                };
                if rise > grade || uphill.length_squared() > 0.9 * 0.9 {
                    // Allow a short vertical step only onto a flat tread.
                    if rise > STEP
                        || (self.ground(next + uphill.normalize_or_zero() * RADIUS)? - floor).abs()
                            > 0.03
                    {
                        return Some(None);
                    }
                }
            }
            if rise >= -grade {
                next.y = floor;
            }
        } else if rise > 0.001 {
            return Some(None);
        }
        if (self.blocked)(next, RADIUS) {
            Some(None)
        } else {
            Some(Some(next))
        }
    }

    fn ascent(&self, from: Vec3, to: Vec3, dir: Vec3) -> Option<Option<Vault>> {
        let span = flat(to - from);
        if !point(to)
            || !(0.4..=2.55).contains(&(to.y - from.y))
            || !(0.45..=2.).contains(&span.length())
            || span.normalize_or_zero().dot(dir) < 0.98
        {
            return Some(None);
        }
        let plan = Vault {
            from,
            to,
            top: to.y + 0.08,
            elapsed: 0,
        };
        let mut p = from;
        for tick in plan.phases() {
            let next = plan.sample(tick);
            if !self.segment(p, next)? {
                return Some(None);
            }
            p = next;
        }
        Some(Some(plan))
    }

    fn plan(&self, start: Vec3, dir: Vec3) -> Option<Option<Vault>> {
        let agent = TraversalAgent::default();
        let mut crossed = false;
        let mut clear = 0;
        for i in 1..=36 {
            let distance = i as f32 * 0.08;
            let p = start + dir * distance;
            let floor = self.ground(p)?;
            if floor > start.y + STEP || (self.blocked)(p, RADIUS) {
                if !crossed && distance > agent.reach {
                    return Some(None);
                }
                crossed = true;
                clear = 0;
            } else if crossed {
                clear += 1;
                if clear < 3 {
                    continue;
                }
                if start.y - floor > agent.max_drop {
                    return Some(None);
                }
                let to = Vec3::new(p.x, floor, p.z);
                let plan = Vault {
                    from: start,
                    to,
                    top: start.y + 1.32,
                    elapsed: 0,
                };
                let mut prev = start;
                for t in [18, 54, VAULT_TICKS] {
                    let dest = plan.sample(t);
                    if !self.segment(prev, dest)? {
                        return Some(None);
                    }
                    prev = dest;
                }
                return Some(Some(plan));
            } else if distance > agent.reach {
                break;
            }
        }
        Some(None)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expedition {
    pub position: Vec3,
    pub velocity: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub stamina: f32,
    pub first_person: bool,
    pub mounted: bool,
    pub mode: Mode,
    pub oxygen: f32,
    exhausted: bool,
    recovery: u8,
    cooldown: u8,
    vault: Option<Vault>,
    swim: SwimMode,
    #[serde(default)]
    jetpack: Jetpack,
}

impl Expedition {
    /// Add the vertical speed of a mounted overlap pad in m/s. The next
    /// movement step still sweeps the capsule and applies normal gravity.
    pub fn pad_launch(&mut self, speed: f32) -> bool {
        let sum = self.velocity.y + speed;
        if !matches!(self.mode, Mode::Grounded | Mode::Airborne)
            || self.mounted
            || self.jetpack.active
            || !(0.1..=15.).contains(&speed)
            || !(-80.0..=30.).contains(&sum)
        {
            return false;
        }
        self.velocity.y = sum;
        self.mode = Mode::Airborne;
        true
    }
    /// Normalized controller time for pose sampling. This never advances
    /// the sweep or applies animation root travel to the capsule.
    pub fn vault_progress(&self) -> Option<f32> {
        self.vault
            .map(|v| f32::from(v.elapsed) / f32::from(v.phases()[2]))
    }

    /// Rise and normalized heading of a ledge ascent, excluding low vaults.
    pub fn ascent(&self) -> Option<(f32, Vec3)> {
        let v = self.vault?;
        (v.rise() > STEP + 0.001).then(|| (v.rise(), flat(v.to - v.from).normalize_or_zero()))
    }
    pub fn new(feet: Vec3) -> Self {
        Self {
            position: feet,
            velocity: Vec3::ZERO,
            yaw: 0.,
            pitch: 0.,
            stamina: 100.,
            first_person: false,
            mounted: false,
            mode: Mode::Grounded,
            oxygen: SwimFeelSpec::default().max_oxygen,
            exhausted: false,
            recovery: 0,
            cooldown: 0,
            vault: None,
            swim: SwimMode::Dry,
            jetpack: Jetpack::default(),
        }
    }
    /// Validate a deserialized traversal state before resuming simulation.
    /// The host also checks map identity, surface geometry and permissions.
    pub fn valid_checkpoint(&self) -> bool {
        let jet = self.jetpack;
        let plausible = point(self.position)
            && point(self.velocity)
            && self.velocity.abs().max_element() <= 128.
            && finite(self.yaw)
            && (-1.43..=1.43).contains(&self.pitch)
            && (0.0..=100.).contains(&self.stamina)
            && (0.0..=30.).contains(&self.oxygen)
            && self.cooldown <= HZ as u8
            && self.recovery <= 100
            && (self.recovery == 0 || self.mode == Mode::Recovering)
            && jet.elapsed <= jet.capacity
            && jet.capacity <= 600 * HZ
            && (0.0..=20.).contains(&jet.climb)
            && (!jet.equipped || jet.capacity > 0 && jet.climb > 0.)
            && (!jet.thrust || jet.equipped && !jet.must_release)
            && (!jet.active
                || jet.thrust && !self.mounted && self.mode == Mode::Airborne && jet.elapsed > 0);
        if !plausible {
            return false;
        }
        match self.vault {
            None => self.mode != Mode::Vaulting,
            Some(v) => {
                self.mode == Mode::Vaulting
                    && !self.mounted
                    && (1..v.phases()[2]).contains(&v.elapsed)
                    && point(v.from)
                    && point(v.to)
                    && finite(v.top)
                    && (if v.rise() > STEP + 0.001 {
                        (0.4..=2.55).contains(&v.rise())
                            && (0.45..=2.).contains(&flat(v.to - v.from).length())
                            && (v.top - (v.to.y + 0.08)).abs() < 0.001
                    } else {
                        (v.top - (v.from.y + 1.32)).abs() < 0.001
                    })
                    && v.from.distance(v.to) < 10.
                    && v.sample(v.elapsed).distance(self.position) < 0.001
            }
        }
    }
    pub fn forward(&self) -> Vec3 {
        let (s, c) = self.pitch.sin_cos();
        forward_from_yaw(-self.yaw) * c + Vec3::Y * s
    }
    /// Unobstructed view rig. The renderer can shorten the boom for occlusion.
    pub fn camera(&self) -> (Vec3, Vec3) {
        let eye = self.position + Vec3::Y * if self.mounted { 2.16 } else { 1.58 };
        if self.first_person {
            (eye, eye + self.forward())
        } else {
            (
                eye - self.forward() * 3.8 + Vec3::Y * 0.78,
                eye + self.forward() * 1.2,
            )
        }
    }
    pub fn recovery_ticks(&self) -> u8 {
        self.recovery
    }
    /// Mirrors the locally mounted AC_Jetpack component's action roles.
    /// Equipment and the jump button are independent. Capacity uses whole
    /// 120 Hz ticks. Toggling the equipment in flight cannot refill the tank.
    /// The host supplies speed in m/s, time in seconds and checks permissions.
    pub fn set_jetpack(
        &mut self,
        equipped: bool,
        thrust: bool,
        vertical_speed: f32,
        max_seconds: f32,
    ) -> bool {
        if !(0.0..=20.).contains(&vertical_speed)
            || !(0.0..=600.).contains(&max_seconds)
            || (equipped && (vertical_speed == 0. || max_seconds < DT))
        {
            return false;
        }
        self.jetpack.equipped = equipped;
        self.jetpack.must_release &= equipped && thrust;
        self.jetpack.thrust = equipped && thrust && !self.jetpack.must_release;
        self.jetpack.capacity = (max_seconds * HZ as f32).round() as u32;
        self.jetpack.climb = vertical_speed;
        self.jetpack.active &= self.jetpack.thrust;
        true
    }

    pub fn jetpack_seconds(&self) -> f32 {
        self.jetpack.capacity.saturating_sub(self.jetpack.elapsed) as f32 * DT
    }

    /// True if the last committed step applied lift and it remains enabled.
    pub fn jetpack_active(&self) -> bool {
        self.jetpack.active
    }
    pub fn teleport_cooldown(&self) -> u8 {
        self.cooldown
    }

    /// A scripted destination is snapped to dry ground. Reject occupied
    /// capsules, sharp ledges, active vaults and repeat requests within 1s.
    /// Unlock and map permissions belong to the caller.
    pub fn teleport(
        &mut self,
        destination: Vec3,
        height: impl Fn(f32, f32) -> f32,
        blocked: impl Fn(Vec3, f32) -> bool,
    ) -> bool {
        if self.cooldown != 0 || self.vault.is_some() || !point(destination) {
            return false;
        }
        let mut p = destination;
        p.y = height(p.x, p.z);
        if !finite(p.y) || blocked(p, RADIUS) {
            return false;
        }
        for d in [Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z] {
            let probe = p + d * RADIUS;
            let y = height(probe.x, probe.z);
            if !finite(y) || (p.y - y).abs() > 0.30 {
                return false;
            }
        }
        self.position = p;
        self.velocity = Vec3::ZERO;
        self.mode = Mode::Grounded;
        self.swim = SwimMode::Dry;
        self.recovery = 0;
        self.mounted = false;
        self.jetpack.active = false;
        self.jetpack.thrust = false;
        self.cooldown = HZ as u8;
        true
    }

    fn spend(&mut self, amount: f32) {
        self.stamina = (self.stamina - amount).max(0.);
        if self.stamina <= 0. {
            self.exhausted = true;
        }
    }

    /// One deterministic tick. Invalid terrain, non-finite input or loss of
    /// clearance rolls the entire change back, including stamina and view.
    pub fn step(
        &mut self,
        input: Input,
        height: impl Fn(f32, f32) -> f32,
        blocked: impl Fn(Vec3, f32) -> bool,
    ) -> Report {
        self.step_tuned(input, MovementTuning::default(), height, blocked)
    }

    /// Apply an opt-in movement profile to one tick. Invalid tuning is
    /// rejected before sampling the world. Speed zero is permitted for roots.
    pub fn step_tuned(
        &mut self,
        input: Input,
        tuning: MovementTuning,
        height: impl Fn(f32, f32) -> f32,
        blocked: impl Fn(Vec3, f32) -> bool,
    ) -> Report {
        self.step_traversal(input, tuning, Traversal::default(), height, blocked)
    }

    /// A host may supply a verified support point from a ledge trace when
    /// `input.vault` is pressed. The controller independently checks reach,
    /// direction and the full swept path. A missing landing keeps low vaults.
    pub fn step_traversal(
        &mut self,
        input: Input,
        tuning: MovementTuning,
        traversal: Traversal,
        height: impl Fn(f32, f32) -> f32,
        blocked: impl Fn(Vec3, f32) -> bool,
    ) -> Report {
        if !(0.0..=40.).contains(&tuning.walk)
            || !(0.0..=40.).contains(&tuning.sprint)
            || !(0.0..=1000.).contains(&tuning.acceleration)
            || tuning.acceleration == 0.
            || traversal
                .swim_speed
                .is_some_and(|[a, b]| !(0.1..=7.).contains(&a) || !(a..=7.).contains(&b))
        {
            return Report::default();
        }
        let mut next = *self;
        let Some(report) = next.simulate(input, tuning, traversal, &World { height, blocked })
        else {
            return Report::default();
        };
        *self = next;
        report
    }

    /// As `step_traversal`, also allowing an explicit vault request while
    /// falling towards a host-traced ledge. Ordinary steps never auto-grab.
    /// The supplied floor query must include the proposed landing. Failed
    /// catches continue the fall. Invalid steps leave the original state intact.
    pub fn step_with_air_catch(
        &mut self,
        input: Input,
        tuning: MovementTuning,
        traversal: Traversal,
        height: impl Fn(f32, f32) -> f32,
        blocked: impl Fn(Vec3, f32) -> bool,
    ) -> Report {
        if self.mode == Mode::Airborne
            && self.velocity.y < 0.
            && self.stamina >= 20.
            && !self.jetpack.equipped
            && !self.mounted
            && input.vault
            && input.water.is_none_or(|level| level < self.position.y)
            && let Some(to) = traversal.landing
            && let Some(heading) = flat(input.movement).try_normalize()
        {
            let world = World {
                height: &height,
                blocked: &blocked,
            };
            if point(to)
                && world.ground(to).is_some_and(|h| (h - to.y).abs() < 0.02)
                && let Some(Some(plan)) = world.ascent(self.position, to, heading)
            {
                let mut staged = *self;
                staged.vault = Some(plan);
                staged.mode = Mode::Vaulting;
                staged.spend(20.);
                let mut result = staged.step_traversal(input, tuning, traversal, height, blocked);
                if result.valid {
                    result.vaulted = true;
                    *self = staged;
                }
                return result;
            }
        }
        self.step_traversal(input, tuning, traversal, height, blocked)
    }

    fn simulate<H: Fn(f32, f32) -> f32, B: Fn(Vec3, f32) -> bool>(
        &mut self,
        input: Input,
        tuning: MovementTuning,
        traversal: Traversal,
        world: &World<H, B>,
    ) -> Option<Report> {
        if !point(input.movement)
            || !input.look.is_finite()
            || input.water.is_some_and(|y| !finite(y))
            || !self.yaw.is_finite()
            || !self.pitch.is_finite()
            || !point(self.velocity)
            || !(0.0..=100.).contains(&self.stamina)
            || !(0.0..=30.).contains(&self.oxygen)
        {
            return None;
        }
        let start = self.position;
        self.jetpack.active = false;
        let floor = world.support(start)?;
        if start.y + 0.001 < floor || (world.blocked)(start, RADIUS) {
            return None;
        }
        self.yaw = (self.yaw + input.look.x + PI).rem_euclid(TAU) - PI;
        self.pitch = (self.pitch + input.look.y).clamp(-1.43, 1.43);
        if input.toggle_view {
            self.first_person = !self.first_person;
        }
        self.cooldown = self.cooldown.saturating_sub(1);
        let mut report = Report {
            valid: true,
            ..Report::default()
        };
        let wish = flat(input.movement).clamp_length_max(1.);
        let swimming = input
            .water
            .is_some_and(|y| y - floor >= 1.25 && y - start.y >= 0.64);
        if self.vault.is_none() {
            if swimming {
                self.mounted = false;
                self.recovery = 0;
                self.mode = Mode::Swimming;
            } else {
                self.swim = SwimMode::Dry;
                self.oxygen = (self.oxygen + 6. * DT).min(30.);
                if start.y > floor + 0.025 || matches!(self.mode, Mode::Airborne | Mode::Swimming) {
                    self.mode = Mode::Airborne;
                    self.recovery = 0;
                } else if self.velocity.y <= 0. {
                    self.mode = if self.recovery > 0 {
                        Mode::Recovering
                    } else {
                        Mode::Grounded
                    };
                    self.position.y = floor;
                    self.velocity.y = 0.;
                }
            }
            if self.mode == Mode::Grounded {
                if input.toggle_mount {
                    self.mounted = !self.mounted;
                }
                if input.vault && !self.mounted && self.stamina >= 20. {
                    let dir = wish
                        .try_normalize()
                        .unwrap_or_else(|| forward_from_yaw(-self.yaw));
                    self.vault = if let Some(to) = traversal.landing {
                        world.ascent(start, to, dir)?
                    } else {
                        world.plan(start, dir)?
                    };
                    if self.vault.is_some() {
                        self.spend(20.);
                        self.mode = Mode::Vaulting;
                        report.vaulted = true;
                    } else {
                        report.blocked = true;
                    }
                } else if (input.jump || input.hop)
                    && self.stamina >= 10.
                    && !(self.jetpack.thrust
                        && self.jetpack.equipped
                        && !self.mounted
                        && self.jetpack.elapsed < self.jetpack.capacity)
                {
                    self.velocity.y = if input.jump { 6.35 } else { 3.65 };
                    self.spend(10.);
                    self.mode = Mode::Airborne;
                    report.jumped = true;
                }
            }
        }

        if self.jetpack.equipped
            && self.jetpack.thrust
            && !self.mounted
            && self.jetpack.elapsed < self.jetpack.capacity
            && matches!(self.mode, Mode::Grounded | Mode::Airborne)
            && self.vault.is_none()
        {
            self.mode = Mode::Airborne;
            self.jetpack.active = true;
            self.jetpack.elapsed += 1;
            // Host policy: brake a fall at a bounded rate, then sustain
            // the requested climb. Never instantly erase a hard impact.
            self.velocity.y = (self.velocity.y + 36. * DT).min(self.jetpack.climb);
        }

        if let Some(mut plan) = self.vault {
            if plan.elapsed >= plan.phases()[2]
                || !point(plan.from)
                || !point(plan.to)
                || !finite(plan.top)
            {
                return None;
            }
            plan.elapsed += 1;
            let next = plan.sample(plan.elapsed);
            if world.segment(start, next)? {
                self.position = next;
                self.velocity = (next - start) * HZ as f32;
                if plan.elapsed == plan.phases()[2] {
                    self.vault = None;
                    self.mode = Mode::Grounded;
                    self.velocity = Vec3::ZERO;
                    report.landed = true;
                } else {
                    self.vault = Some(plan);
                }
            } else {
                self.vault = None;
                self.mode = Mode::Airborne;
                self.velocity = Vec3::ZERO;
                report.blocked = true;
            }
        } else {
            let sprint = input.sprint
                && !self.exhausted
                && wish.length_squared() > 0.01
                && matches!(self.mode, Mode::Grounded | Mode::Swimming);
            report.sprinting = sprint;
            if sprint {
                self.spend(18. * DT);
            } else if self.mode == Mode::Grounded && !report.jumped {
                self.stamina = (self.stamina + 12. * DT).min(100.);
                if self.stamina >= 25. {
                    self.exhausted = false;
                }
            }
            if self.mode == Mode::Swimming {
                let mut feel = SwimFeelSpec::default();
                let fluid = WaterVolume {
                    surface_y: input.water?,
                    floor_y: floor,
                    ..Default::default()
                };
                if let Some([cruise, fast]) = traversal.swim_speed {
                    // SwimController applies drag *after* adding propulsion.
                    // Solve u (1 - dt (a + b u)) = v for the pre-drag speed u
                    // so full input sustains v with no hard velocity clamp.
                    let force = |v: f32| {
                        let linear = 1. - DT * fluid.linear_drag;
                        let u = 2. * v
                            / (linear
                                + (linear * linear - 4. * DT * fluid.quadratic_drag * v).sqrt());
                        (u - v) * HZ as f32
                    };
                    feel.surface_accel = force(cruise);
                    feel.dive_accel = feel.surface_accel;
                    feel.sprint_multiplier = force(fast) / feel.surface_accel;
                }
                let mut swimmer = SwimController::new(start + Vec3::Y * feel.half_height, feel);
                swimmer.mode = self.swim;
                swimmer.velocity = self.velocity.clamp_length_max(7.);
                swimmer.oxygen = self.oxygen;
                let swim = swimmer.step(
                    DT,
                    &fluid,
                    &SwimInput {
                        move_forward: -wish.z,
                        move_right: wish.x,
                        vertical_input: input.movement.y.clamp(-1., 1.),
                        sprint,
                        ..Default::default()
                    },
                    GRAVITY,
                );
                self.velocity = swimmer.velocity;
                self.oxygen = swimmer.oxygen;
                self.swim = swimmer.mode;
                report.submerged = swim.is_head_submerged;
            } else {
                if self.recovery > 0 {
                    self.recovery -= 1;
                }
                let speed = match self.mode {
                    Mode::Recovering => 0.,
                    _ if self.mounted => {
                        if sprint {
                            11.
                        } else {
                            8.
                        }
                    }
                    _ if sprint => tuning.sprint,
                    _ => tuning.walk,
                };
                let accel = if self.mode == Mode::Airborne {
                    tuning.acceleration.min(7.)
                } else {
                    tuning.acceleration
                };
                self.velocity += (wish * speed - flat(self.velocity)).clamp_length_max(accel * DT);
            }
            self.integrate(world, &mut report)?;
        }
        report.distance = flat(self.position - start).length();
        if !point(self.position)
            || !point(self.velocity)
            || !self.yaw.is_finite()
            || !self.pitch.is_finite()
            || (world.blocked)(self.position, RADIUS)
            || self.position.y + 0.001 < world.ground(self.position)?
        {
            return None;
        }
        Some(report)
    }

    fn integrate<H: Fn(f32, f32) -> f32, B: Fn(Vec3, f32) -> bool>(
        &mut self,
        world: &World<H, B>,
        report: &mut Report,
    ) -> Option<()> {
        let delta = flat(self.velocity) * DT;
        let n = (delta.length() / CHECK).ceil().max(1.) as u32;
        if n > 16 {
            return None;
        }
        for _ in 0..n {
            let grounded = matches!(
                self.mode,
                Mode::Grounded | Mode::Recovering | Mode::Swimming
            );
            let d = flat(self.velocity) * (DT / n as f32);
            if let Some(p) = world.pass(self.position, d, grounded)? {
                self.position = p;
            } else {
                report.blocked = true;
                // Resolve components after a failed full move. Prefer the larger
                // component so diagonal inputs retain the unobstructed tangent.
                let mut axes = [Vec3::X, Vec3::Z];
                if d.z.abs() > d.x.abs() {
                    axes.swap(0, 1);
                }
                for axis in axes {
                    let amount = axis.dot(d);
                    if amount == 0. {
                        continue;
                    }
                    if let Some(p) = world.pass(self.position, axis * amount, grounded)? {
                        self.position = p;
                    } else {
                        self.velocity -= axis * axis.dot(self.velocity);
                    }
                }
            }
        }
        let floor = world.support(self.position)?;
        if matches!(self.mode, Mode::Grounded | Mode::Recovering) && self.position.y > floor + 0.025
        {
            self.mode = Mode::Airborne;
            self.recovery = 0;
        }
        if self.mode == Mode::Airborne && !self.jetpack.active {
            self.velocity.y = (self.velocity.y + GRAVITY * DT).max(-40.);
        }
        if self.mode == Mode::Airborne || self.mode == Mode::Swimming {
            let dy = self.velocity.y * DT;
            let n = (dy.abs() / 0.018).ceil().max(1.) as u32;
            if n > 64 {
                return None;
            }
            for _ in 0..n {
                let next = self.position + Vec3::Y * (dy / n as f32);
                let contact = (world.blocked)(next, RADIUS);
                if next.y <= floor || contact {
                    if !contact {
                        self.position.y = floor;
                    } else {
                        report.blocked = true;
                    }
                    if self.mode == Mode::Airborne && self.velocity.y < 0. {
                        report.landed = true;
                        self.jetpack.active = false;
                        self.jetpack.must_release |= self.jetpack.thrust;
                        self.jetpack.thrust = false;
                        self.jetpack.elapsed = 0;
                        report.impact_speed = -self.velocity.y;
                        self.mode = Mode::Grounded;
                        if report.impact_speed >= 10. {
                            self.mode = Mode::Recovering;
                            self.mounted = false;
                            self.recovery = (report.impact_speed * 3.).min(100.) as u8;
                            self.velocity = Vec3::ZERO;
                        }
                    }
                    self.velocity.y = 0.;
                    break;
                }
                self.position = next;
            }
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn airborne_catch_is_opt_in_and_rechecks_clearance() {
        let start = Vec3::Y;
        let mut hero = Expedition::new(start);
        hero.mode = Mode::Airborne;
        hero.velocity.y = -1.;
        let input = Input {
            movement: Vec3::X,
            vault: true,
            ..Default::default()
        };
        let landing = Traversal {
            landing: Some(Vec3::new(1., 2., 0.)),
            ..Default::default()
        };
        let floor = |x, _| if x > 0.6 { 2. } else { 0. };
        let tuning = MovementTuning::default();
        let mut legacy = hero;
        assert!(
            !legacy
                .step_traversal(input, tuning, landing, floor, empty)
                .vaulted
        );
        let mut wrong = hero;
        assert!(
            !wrong
                .step_with_air_catch(input, tuning, landing, level, empty)
                .vaulted
        );
        let mut rising = hero;
        rising.velocity.y = 1.;
        assert!(
            !rising
                .step_with_air_catch(input, tuning, landing, floor, empty)
                .vaulted
        );
        let mut reversed = hero;
        let away = Input {
            movement: -Vec3::X,
            ..input
        };
        assert!(
            !reversed
                .step_with_air_catch(away, tuning, landing, floor, empty)
                .vaulted
        );
        let mut obstructed = hero;
        let roof = |v: Vec3, _| v.y >= 2.05;
        assert!(
            !obstructed
                .step_with_air_catch(input, tuning, landing, floor, roof)
                .vaulted
        );
        assert_eq!(obstructed.stamina, 100.);
        let mut invalid = hero;
        let bad = MovementTuning {
            acceleration: f32::NAN,
            ..tuning
        };
        assert!(
            !invalid
                .step_with_air_catch(input, bad, landing, floor, empty)
                .valid
        );
        assert_eq!(invalid, hero);
        assert!(
            hero.step_with_air_catch(input, tuning, landing, floor, empty)
                .vaulted
        );
        assert!(hero.valid_checkpoint());
        assert_eq!(hero.stamina, 80.);
        obstructed = hero;
        for _ in 1..144 {
            assert!(hero.step(Input::default(), floor, empty).valid);
            if obstructed.mode == Mode::Vaulting {
                assert!(obstructed.step(Input::default(), floor, roof).valid);
            }
        }
        assert_eq!(obstructed.mode, Mode::Airborne);
        assert_eq!(hero.mode, Mode::Grounded);
        assert_eq!(hero.position, landing.landing.unwrap());
    }

    #[test]
    fn checkpoint_rejects_impossible_private_state() {
        let mut p = Expedition::new(Vec3::ZERO);
        assert!(p.valid_checkpoint());
        p.jetpack.elapsed = 2;
        assert!(!p.valid_checkpoint());
        p.jetpack.elapsed = 0;
        p.mode = Mode::Vaulting;
        assert!(!p.valid_checkpoint());
        let plan = Vault {
            from: Vec3::ZERO,
            to: Vec3::X,
            top: 1.32,
            elapsed: 10,
        };
        p.vault = Some(plan);
        assert!(!p.valid_checkpoint());
        p.position = plan.sample(10);
        assert!(p.valid_checkpoint());
        p.velocity.x = f32::NAN;
        assert!(!p.valid_checkpoint());
    }

    #[test]
    fn authored_speeds_and_transactional_rejection() {
        let mut e = Expedition::new(Vec3::ZERO);
        let tune = MovementTuning {
            walk: 5.,
            sprint: 7.,
            acceleration: 15.,
        };
        let mut input = Input {
            movement: Vec3::X,
            ..Default::default()
        };
        assert!(e.step_tuned(input, tune, level, empty).valid);
        assert!((e.velocity.x - 15. * DT).abs() < 1e-6);
        for _ in 0..60 {
            e.step_tuned(input, tune, level, empty);
        }
        assert_eq!(e.velocity.x, 5.);
        input.sprint = true;
        for _ in 0..30 {
            e.step_tuned(input, tune, level, empty);
        }
        assert_eq!(e.velocity.x, 7.);
        let before = e;
        assert!(
            !e.step_tuned(
                input,
                MovementTuning {
                    walk: f32::NAN,
                    ..tune
                },
                level,
                empty
            )
            .valid
        );
        assert_eq!(e, before);
    }

    #[test]
    fn timed_thruster_masks_water_mount_and_rolls_back() {
        let mut e = Expedition::new(Vec3::ZERO);
        assert!(e.set_jetpack(true, true, 2., 15.));
        let start = e;
        assert!(!e.step(Input::default(), |_, _| f32::NAN, empty).valid);
        assert_eq!(e, start);
        let mut wet = e;
        wet.step(
            Input {
                water: Some(2.),
                ..Default::default()
            },
            level,
            empty,
        );
        assert!(!wet.jetpack_active());
        assert_eq!(wet.mode, Mode::Swimming);
        let mut mounted = e;
        mounted.step(
            Input {
                toggle_mount: true,
                ..Default::default()
            },
            level,
            empty,
        );
        assert!(!mounted.jetpack_active());
        assert!(mounted.mounted);
        for _ in 0..1800 {
            assert!(e.step(Input::default(), level, empty).valid);
            assert!(e.jetpack_active());
        }
        assert_eq!(e.jetpack_seconds(), 0.);
        assert!((29.8..30.1).contains(&e.position.y));
        e.set_jetpack(false, false, 2., 15.);
        e.set_jetpack(true, true, 2., 15.);
        let mut landed = false;
        for _ in 0..400 {
            let r = e.step(Input::default(), level, empty);
            assert!(!e.jetpack_active());
            if r.landed {
                assert!(r.impact_speed > 25.);
                assert_eq!(e.mode, Mode::Recovering);
                landed = true;
            }
        }
        assert!(landed && e.jetpack_seconds() >= 15.);
        assert_eq!(e.mode, Mode::Grounded);
        e.set_jetpack(true, false, 2., 15.);
        e.set_jetpack(true, true, 2., 15.);
        assert!(e.step(Input::default(), level, empty).valid);
        assert!(e.jetpack_active());
    }

    fn empty(_: Vec3, _: f32) -> bool {
        false
    }
    fn level(_: f32, _: f32) -> f32 {
        0.
    }
    fn floor(x: f32, _z: f32) -> f32 {
        0.18 * x.clamp(0., 4.) - 0.65 * (x - 5.).clamp(0., 5.)
    }
    fn walls(p: Vec3, r: f32) -> bool {
        p.z.abs() + r >= 2.75 || p.x.abs() + r >= 15.
    }
    fn replay(m: &mut Expedition, lo: u32, hi: u32) -> (usize, usize, usize, usize) {
        let (mut slides, mut swims, mut landings, mut slopes) = (0, 0, 0, 0);
        for t in lo..hi {
            let side = if t % 1800 < 900 { 1. } else { -1. };
            let action = Input {
                movement: Vec3::new(side, 0., 0.4 * side),
                sprint: t % 700 < 180,
                jump: t % 1800 == 100,
                water: Some(0.),
                toggle_view: t % 444 == 0,
                look: Vec2::new(0.003, 0.0001),
                toggle_mount: t % 1800 == 1750,
                ..Default::default()
            };
            let report = m.step(action, floor, walls);
            assert!(report.valid, "tick {t}: {m:?}");
            assert!(!walls(m.position, RADIUS));
            assert!(m.position.y >= floor(m.position.x, m.position.z) - 0.001);
            assert!((0.0..=100.).contains(&m.stamina));
            slides += usize::from(report.blocked && report.distance > 0.001);
            swims += usize::from(m.mode == Mode::Swimming);
            landings += usize::from(report.landed);
            slopes += usize::from(m.mode == Mode::Grounded && m.position.y > 0.1);
        }
        (slides, swims, landings, slopes)
    }

    #[test]
    fn deterministic_replay_and_mid_water_rollback() {
        let mut a = Expedition::new(Vec3::ZERO);
        let counts = replay(&mut a, 0, 500);
        assert!(
            counts.0 > 0 && counts.1 > 0 && counts.2 > 0 && counts.3 > 0,
            "{counts:?}"
        );
        assert_eq!(a.mode, Mode::Swimming);
        let mut saved = a;
        let post = replay(&mut a, 500, 8400);
        assert!(post.1 > 0 && post.2 >= 3 && post.3 > 0, "{post:?}");
        assert_eq!(post, replay(&mut saved, 500, 8400));
        assert_eq!(saved, a);
        let mut fresh = Expedition::new(Vec3::ZERO);
        replay(&mut fresh, 0, 8400);
        assert_eq!(fresh, a);
    }

    #[test]
    fn checked_ascent_rejects_bad_landings_and_interrupts_on_a_moving_ceiling() {
        let mut hero = Expedition::new(Vec3::ZERO);
        let input = Input {
            movement: Vec3::X,
            vault: true,
            ..Default::default()
        };
        let climb = |hero: &mut Expedition, to: Vec3, ceiling: f32| {
            hero.step_traversal(
                input,
                MovementTuning::default(),
                Traversal {
                    landing: Some(to),
                    ..Default::default()
                },
                level,
                |p, r| p.y > ceiling || (p.x + r > 0.72 && p.y < 2.5),
            )
        };
        let landing = Vec3::new(1.2, 2.5, 0.);
        for (to, max) in [
            (Vec3::splat(f32::NAN), 5.),
            (landing, 2.52),
            (-landing, 5.),
            (landing + Vec3::Y, 5.),
            (landing + Vec3::X * 4., 5.),
        ] {
            let mut test = hero;
            let report = climb(&mut test, to, max);
            assert!(report.valid && report.blocked && !report.vaulted);
            assert_eq!(test.stamina, 100.);
        }
        assert!(climb(&mut hero, landing, 5.).vaulted);
        let mut cut = hero;
        for _ in 0..72 {
            cut.step(Input::default(), level, |p, _| p.y > 0.5);
        }
        assert!(cut.ascent().is_none() && cut.position.y <= 0.5 && cut.position.x == 0.);
        for _ in 1..120 {
            hero.step(Input::default(), level, empty);
        }
        assert_eq!(hero.vault_progress(), Some(0.5));
        assert!(hero.valid_checkpoint());
        let mut forged = hero;
        forged.vault.as_mut().unwrap().top += 0.5;
        assert!(!forged.valid_checkpoint());
        let mut copy = hero;
        for _ in 120..240 {
            assert!(hero.step(Input::default(), level, empty).valid);
            copy.step(Input::default(), level, empty);
            assert_eq!(hero, copy);
        }
        assert!(hero.position.distance(landing) < 0.001 && hero.mode == Mode::Grounded);
    }

    #[test]
    fn swimming_tuning_approaches_both_speeds_and_allows_real_dives() {
        let mut e = Expedition::new(Vec3::new(0., -1.35, 0.));
        let run = |e: &mut Expedition, sprint: bool, y: f32| {
            let i = Input {
                movement: Vec3::new(1., y, 0.),
                water: Some(0.),
                sprint,
                ..Default::default()
            };
            assert!(
                e.step_traversal(
                    i,
                    MovementTuning::default(),
                    Traversal {
                        swim_speed: Some([3., 4.5]),
                        ..Default::default()
                    },
                    |_, _| -20.,
                    empty
                )
                .valid
            )
        };
        for (sprint, goal) in [(false, 3.), (true, 4.5)] {
            for _ in 0..300 {
                run(&mut e, sprint, 0.);
            }
            assert_eq!(e.mode, Mode::Swimming);
            assert!((e.velocity.x - goal).abs() < 0.02, "{:?}", e.velocity);
        }
        for _ in 0..180 {
            run(&mut e, false, -1.);
        }
        assert!(e.position.y < -2. && e.oxygen < 30.);
        for _ in 0..480 {
            run(&mut e, false, 1.);
        }
        assert!(e.position.y > -1.45 && e.oxygen == 30.);
    }

    #[test]
    fn vault_requires_clearance_and_rechecks_dynamic_obstacles() {
        let hurdle = |p: Vec3, r: f32| p.y < 0.9 && p.x + r >= 0.78 && p.x - r <= 1.1;
        let intent = Input {
            movement: Vec3::X,
            vault: true,
            ..Default::default()
        };
        let mut hero = Expedition::new(Vec3::ZERO);
        let start = hero.step(intent, level, hurdle);
        assert!(start.valid && start.vaulted);
        assert_eq!(hero.stamina, 80.);
        let mut interrupted = hero;
        for _ in 1..72 {
            let report = hero.step(Input::default(), level, hurdle);
            assert!(report.valid && !hurdle(hero.position, RADIUS));
        }
        assert!(hero.position.x > 1.43);
        assert_eq!(hero.mode, Mode::Grounded);
        assert_eq!(hero.position.y, 0.);
        let ceiling = |p: Vec3, r: f32| p.y > 0.55 || hurdle(p, r);
        for _ in 0..20 {
            let report = interrupted.step(Input::default(), level, ceiling);
            assert!(report.valid && !ceiling(interrupted.position, RADIUS));
        }
        assert_ne!(interrupted.mode, Mode::Vaulting);
        let mut blocked = Expedition::new(Vec3::ZERO);
        let report = blocked.step(intent, level, ceiling);
        assert!(report.valid && report.blocked && !report.vaulted);
        assert_eq!(blocked.stamina, 100.);
    }

    #[test]
    fn fall_recovers_and_hop_is_lower_than_jump() {
        let mut h = Expedition::new(Vec3::Y * 8.);
        let mut hard = false;
        for _ in 0..150 {
            let r = h.step(Input::default(), level, empty);
            assert!(r.valid);
            if r.landed {
                assert!(r.impact_speed > 15.);
                assert_eq!(h.mode, Mode::Recovering);
                assert!(h.recovery_ticks() > 0);
                hard = true;
                break;
            }
        }
        assert!(hard);
        assert!(
            !h.step(
                Input {
                    jump: true,
                    ..Default::default()
                },
                level,
                empty
            )
            .jumped
        );
        for _ in 0..101 {
            h.step(Input::default(), level, empty);
        }
        assert_eq!(h.mode, Mode::Grounded);
        let apex = |jump: bool| {
            let mut m = h;
            assert!(
                m.step(
                    Input {
                        jump,
                        hop: !jump,
                        ..Default::default()
                    },
                    level,
                    empty
                )
                .jumped
            );
            let mut height = 0f32;
            for _ in 0..110 {
                m.step(Input::default(), level, empty);
                height = height.max(m.position.y);
            }
            assert_eq!(m.mode, Mode::Grounded);
            height
        };
        assert!(apex(true) > apex(false) * 2.);
    }

    #[test]
    fn safe_teleport_camera_stamina_and_mount() {
        let mut m = Expedition::new(Vec3::ZERO);
        assert!(!m.teleport(Vec3::X * 15., floor, walls));
        assert!(m.teleport(Vec3::new(3., 900., 0.), floor, walls));
        assert_eq!(m.position.y, floor(3., 0.));
        let old = m;
        assert!(!m.teleport(Vec3::ZERO, floor, walls));
        assert!(
            !m.step(
                Input {
                    toggle_mount: true,
                    ..Default::default()
                },
                |_, _| f32::NAN,
                walls
            )
            .valid
        );
        assert_eq!(m, old);
        let mounted = Input {
            toggle_mount: true,
            look: Vec2::new(PI / 2., 0.),
            toggle_view: true,
            ..Default::default()
        };
        m.step(mounted, floor, walls);
        assert!(m.mounted && m.first_person);
        let (eye, target) = m.camera();
        assert!((target - eye - Vec3::X).length() < 1e-5);
        for _ in 1..120 {
            m.step(
                Input {
                    movement: Vec3::X,
                    ..Default::default()
                },
                floor,
                walls,
            );
        }
        assert!(m.position.x > 8.);
        assert!(m.teleport(Vec3::ZERO, level, empty));
        assert!(!m.mounted);
        let run = Input {
            movement: Vec3::X,
            sprint: true,
            ..Default::default()
        };
        for _ in 0..680 {
            m.step(run, level, empty);
        }
        assert!(!m.step(run, level, empty).sprinting);
        for _ in 0..260 {
            m.step(Input::default(), level, empty);
        }
        assert!(m.step(run, level, empty).sprinting);
    }

    #[test]
    fn steep_grade_clips_forward_while_retaining_the_tangent() {
        let mut m = Expedition::new(Vec3::ZERO);
        let cliff = |x: f32, _: f32| 2. * x.max(0.);
        for _ in 0..90 {
            let r = m.step(
                Input {
                    movement: Vec3::X + Vec3::Z,
                    ..Default::default()
                },
                cliff,
                empty,
            );
            assert!(r.valid && r.blocked);
        }
        assert_eq!(m.position.x, 0.);
        assert!(m.position.z > 1.);
    }
}
