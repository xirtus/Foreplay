// SPDX-License-Identifier: MPL-2.0
//! Fixed-step Rainline walking, boot planting, and grounded slides.

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_gameplay::SIM_DT;
use foreplay_physics::xtricky_snow::seasonal::{SeasonalContact, SeasonalContactKind};
use foreplay_terrain::contact_trail::{
    ContactKind, ContactStamp, StampReceipt, TrailError, TrailMaterial,
    emitters::{BootContact, BootPrintTracker},
};

use super::{
    contact_trail::drive::{DriveSession, SUPPORT_ID, base_height},
    deep_snow::{BodySweepReceipt, Field, SnowWalkResistance},
    foot_surface::{self, BOOT_HALF_LENGTH_M, BOOT_HALF_WIDTH_M, FootZone},
    live_reach::walking_support,
    mud_trail, seasonal_play,
};

pub(crate) const STANDING_EYE_M: f32 = 1.68;
const SLIDING_EYE_M: f32 = 0.87;
const SLIDE_ENTRY_MPS: f32 = 3.8;
const SLIDE_EXIT_MPS: f32 = 0.8;
const SLIDE_PATCH_SPACING_M: f32 = 0.19;
const BOOT_STANCE_HALF_WIDTH_M: f32 = 0.102;
pub(crate) const PLAYER_WEIGHT_N: f32 = 755.0;
/// Matches the seasonal boot-plant wait; the shared field uses the same
/// duration as the reference load dose for its exponential compaction.
const BOOT_CONTACT_S: f32 = 0.07;
const SLIDE_CONTACT_S: f32 = 0.05;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WalkInput {
    pub direction: Vec2,
    pub sprint: bool,
    pub slide: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WalkEvents {
    pub steps: u8,
    pub slide_stamps: u8,
    pub step_at: Option<Vec2>,
    pub(super) snow_plant: Option<SnowPlant>,
    pub slide_at: Option<Vec2>,
    pub speed_mps: f32,
    pub sliding: bool,
    /// Present when this step moved enough snow to cut/move a body trough.
    pub body_sweep: Option<BodySweepReceipt>,
    /// Shared-field PowderSnow response used for the current speed limiter.
    pub snow_resistance: Option<SnowWalkResistance>,
}

/// A step that changed the seasonal contact field, with its pre-compaction depth.
#[derive(Clone, Copy, Debug)]
pub(super) struct SnowPlant {
    pub foot: usize,
    pub center: Vec2,
    pub forward: Vec2,
    pub penetration_m: f32,
}

#[derive(Default)]
pub(super) struct Walking {
    velocity: Vec2,
    last_position: Option<Vec2>,
    settle_eye: bool,
    slide_held: bool,
    slide: Option<Slide>,
    boots: [BootPrintTracker; 2],
    stride_m: f32,
    next_foot: usize,
    plant: Option<Plant>,
}

struct Slide {
    age_s: f32,
    previous_mark: Vec2,
    work_j: f32,
}

struct Plant {
    foot: usize,
    age_s: f32,
    contact: BootContact,
}

impl Walking {
    pub(super) fn settle_after_weather_change(&mut self) {
        self.lift_feet();
        self.settle_eye = true;
    }

    pub(super) fn player_tick(
        &mut self,
        eye: &mut Vec3,
        input: WalkInput,
        session: &mut DriveSession,
    ) -> Result<WalkEvents, String> {
        session.advance_weather()?;
        self.step(eye, input, session, None, |p, eye_y, session| {
            mud_trail::support_height(p).map_or_else(
                || walking_support(None, None, p.x, p.y, eye_y),
                |_| {
                    base_height(p)
                        + session
                            .trail()
                            .sample(SUPPORT_ID, p.to_array())
                            .height_delta_m()
                },
            )
        })
    }

    pub(super) fn shared_snow_tick(
        &mut self,
        eye: &mut Vec3,
        input: WalkInput,
        session: &mut DriveSession,
        field: &mut Field,
    ) -> Result<WalkEvents, String> {
        self.step(eye, input, session, Some(field), |p, eye_y, session| {
            mud_trail::support_height(p).map_or_else(
                || walking_support(None, None, p.x, p.y, eye_y),
                |_| {
                    base_height(p)
                        + session
                            .trail()
                            .sample(SUPPORT_ID, p.to_array())
                            .height_delta_m()
                },
            )
        })
    }

    fn step(
        &mut self,
        eye: &mut Vec3,
        input: WalkInput,
        session: &mut DriveSession,
        mut shared: Option<&mut Field>,
        fallback_bed: impl Fn(Vec2, f32, &DriveSession) -> f32,
    ) -> Result<WalkEvents, String> {
        let from = eye.xz();
        if self
            .last_position
            .is_some_and(|last| last.distance_squared(from) > 0.16)
        {
            *self = Self::default();
        }
        self.last_position = Some(from);
        if input.direction == Vec2::ZERO
            && self.velocity == Vec2::ZERO
            && !self.settle_eye
            && self.slide.is_none()
            && self.plant.is_none()
        {
            self.slide_held = input.slide;
            return Ok(WalkEvents::default());
        }
        let support = deformable_support(session, shared.as_deref(), from);
        let pack = shared
            .as_deref()
            .and_then(|field| field.boot_contact(from))
            .or_else(|| {
                session.seasonal_contact(from, SeasonalContactKind::Boot, self.velocity.length())
            });
        let load_n = PLAYER_WEIGHT_N * if input.sprint { 1.13 } else { 1.0 };
        let snow_resistance = shared
            .as_deref()
            .and_then(|field| field.walk_resistance(from, load_n));
        let speed_scale = snow_resistance.map_or_else(
            || (1.0 - pack.map_or(0.0, |response| response.penetration_m * 2.6)).max(0.4),
            |resistance| resistance.speed_scale,
        );
        let sliding_pressed = input.slide && !self.slide_held;
        self.slide_held = input.slide;
        if sliding_pressed
            && self.velocity.length() >= SLIDE_ENTRY_MPS * speed_scale
            && support.is_some()
        {
            self.lift_feet();
            self.slide = Some(Slide {
                age_s: 0.0,
                previous_mark: from,
                work_j: 0.0,
            });
        }

        let direction = self.velocity.normalize_or_zero();
        let mut slide_force_n = 0.0;
        if self.slide.is_some()
            && let Some((support_id, material)) = support
        {
            let mu = match material {
                TrailMaterial::Snow => 0.29,
                TrailMaterial::Sand => 0.57,
                TrailMaterial::Mud => 0.43,
            };
            let sample = session.foot_trail().sample(support_id, from.to_array());
            let grip_wetness = session.walk_wetness(support_id, from, material);
            let base_grip = mu * sample.grip_multiplier(material, grip_wetness);
            let friction = if support_id == seasonal_play::SUPPORT_ID {
                shared
                    .as_deref()
                    .and_then(|field| field.boot_contact(from))
                    .or_else(|| {
                        session.seasonal_contact(
                            from,
                            SeasonalContactKind::Slide,
                            self.velocity.length(),
                        )
                    })
                    .map_or(base_grip, |response| {
                        (response.grip * 0.54 + response.drag * 0.11).clamp(0.09, 0.75)
                    })
            } else {
                base_grip
            };
            slide_force_n = PLAYER_WEIGHT_N * friction;
            let ahead = from + direction * 0.13;
            let bed = |p: Vec2| ground_height(session, shared.as_deref(), p, eye.y, &fallback_bed);
            let grade = ((bed(ahead) - bed(from)) / 0.13).clamp(-0.42, 0.42);
            let speed =
                (self.velocity.length() - (friction + grade) * 9.81 * SIM_DT).clamp(0.0, 6.4);
            self.velocity = direction * speed;
        } else {
            self.slide = None;
            let ice = load_bearing_ice(session, from);
            let speed = (if input.sprint { 5.2 } else { 2.75 }) * speed_scale;
            let desired = input.direction.clamp_length_max(1.0) * speed;
            let acceleration = if desired == Vec2::ZERO { 25.0 } else { 19.0 };
            let acceleration =
                acceleration * ice.map_or(1.0, |ice| (ice.skate_friction * 6.0).clamp(0.12, 0.65));
            self.velocity += (desired - self.velocity).clamp_length_max(acceleration * SIM_DT);
        }

        let to =
            (from + self.velocity * SIM_DT).clamp(Vec2::new(-46.0, -63.0), Vec2::new(46.0, 62.0));
        let before = ground_height(session, shared.as_deref(), from, eye.y, &fallback_bed);
        let after = ground_height(session, shared.as_deref(), to, eye.y, &fallback_bed);
        let wall = shared
            .as_deref()
            .is_some_and(|field| field.blocks_wall(from, to));
        let position = if after - before < 0.34 && !wall {
            to
        } else {
            from
        };
        let travel = position.distance(from);
        self.last_position = Some(position);
        eye.x = position.x;
        eye.z = position.y;
        if travel <= 0.0002 {
            self.velocity = Vec2::ZERO;
        }

        let mut events = WalkEvents {
            snow_resistance,
            ..WalkEvents::default()
        };
        if let Some(mut slide) = self.slide.take() {
            slide.age_s += SIM_DT;
            slide.work_j += slide_force_n * travel;
            let speed = self.velocity.length();
            let done = speed < SLIDE_EXIT_MPS
                || slide.age_s >= 1.35
                || deformable_support(session, shared.as_deref(), position).is_none();
            let distance = slide.previous_mark.distance(position);
            if distance >= SLIDE_PATCH_SPACING_M || (done && distance >= 0.068) {
                if self.slide_stamp(
                    session,
                    shared.as_deref_mut(),
                    slide.previous_mark,
                    position,
                    slide.work_j,
                )? {
                    events.slide_at = Some(position);
                    events.slide_stamps = 1;
                }
                slide.previous_mark = position;
                slide.work_j = 0.0;
            }
            if !done {
                self.slide = Some(slide);
            }
        } else if deformable_support(session, shared.as_deref(), position).is_some() {
            if let Some(field) = shared.as_deref_mut() {
                let receipt = field.body_sweep(
                    from,
                    position,
                    self.velocity.normalize_or(Vec2::Y),
                    self.velocity.length(),
                );
                if receipt.removed_kg > 0.0 {
                    events.body_sweep = Some(receipt);
                }
            }
            self.tick_boots(
                session,
                shared.as_deref_mut(),
                position,
                travel,
                input.sprint,
                &mut events,
            )?;
        } else {
            self.lift_feet();
        }

        let height = if self.slide.is_some() {
            SLIDING_EYE_M
        } else {
            STANDING_EYE_M
        };
        let target_eye =
            ground_height(session, shared.as_deref(), position, eye.y, &fallback_bed) + height;
        eye.y += (target_eye - eye.y) * (1.0 - (-14.0 * SIM_DT).exp());
        self.settle_eye = (target_eye - eye.y).abs() > 0.001;
        events.speed_mps = self.velocity.length();
        events.sliding = self.slide.is_some();
        Ok(events)
    }

    fn tick_boots(
        &mut self,
        session: &mut DriveSession,
        mut shared: Option<&mut Field>,
        position: Vec2,
        travel: f32,
        sprint: bool,
        events: &mut WalkEvents,
    ) -> Result<(), String> {
        if let Some(plant) = &mut self.plant {
            plant.age_s += SIM_DT;
            if plant.age_s >= BOOT_CONTACT_S {
                let foot = plant.foot;
                let contact = BootContact {
                    load_n: PLAYER_WEIGHT_N * if sprint { 1.13 } else { 0.96 },
                    ..plant.contact
                };
                self.apply_boot(session, foot, contact)?;
                self.plant = None;
            }
        }
        if travel <= 0.0002 {
            return Ok(());
        }

        self.stride_m += travel;
        let spacing = if sprint { 0.82 } else { 0.62 };
        if self.stride_m < spacing {
            return Ok(());
        }
        self.stride_m -= spacing;
        let direction = self.velocity.normalize_or(Vec2::Y);
        let across = Vec2::new(direction.y, -direction.x);
        let foot = self.next_foot;
        let sign = if foot == 0 { -1.0 } else { 1.0 };
        let center = position + across * (sign * BOOT_STANCE_HALF_WIDTH_M) + direction * 0.075;
        let Some((support_id, material)) = deformable_support(session, shared.as_deref(), center)
        else {
            return Ok(());
        };
        if ![
            center + direction * BOOT_HALF_LENGTH_M * 1.55,
            center - direction * BOOT_HALF_LENGTH_M * 1.55,
            center + across * BOOT_HALF_WIDTH_M * 1.55,
            center - across * BOOT_HALF_WIDTH_M * 1.55,
        ]
        .into_iter()
        .all(|point| {
            deformable_support(session, shared.as_deref(), point)
                .is_some_and(|(id, _)| id == support_id)
        }) {
            return Ok(());
        }
        let contact = BootContact {
            support_id,
            center_xz_m: center.to_array(),
            forward_xz: direction.to_array(),
            half_length_m: BOOT_HALF_LENGTH_M,
            half_width_m: BOOT_HALF_WIDTH_M,
            load_n: PLAYER_WEIGHT_N * if sprint { 0.93 } else { 0.78 },
            material,
            wetness: session.walk_wetness(support_id, center, material),
        };
        let snow_plant = (support_id == seasonal_play::SUPPORT_ID).then(|| SnowPlant {
            foot,
            center,
            forward: direction,
            penetration_m: shared
                .as_deref()
                .and_then(|field| field.boot_contact_loaded(center, contact.load_n))
                .or_else(|| {
                    session.seasonal_contact(
                        center,
                        SeasonalContactKind::Boot,
                        self.velocity.length(),
                    )
                })
                .map_or(0.0, |response| response.penetration_m),
        });
        self.boots[foot] = BootPrintTracker::default();
        let shared_ground = shared
            .as_deref()
            .is_some_and(|field| field.contains(center));
        let changed =
            if let Some(field) = shared.as_deref_mut().filter(|field| field.contains(center)) {
                field.pack_boot(center, direction, contact.load_n, BOOT_CONTACT_S)
            } else {
                self.apply_boot(session, foot, contact)?
            };
        if changed || snow_plant.is_some() {
            self.plant = (!shared_ground).then_some(Plant {
                foot,
                age_s: 0.0,
                contact,
            });
            self.next_foot ^= 1;
            events.snow_plant = snow_plant;
        }
        if changed {
            if support_id == seasonal_play::SUPPORT_ID && !shared_ground {
                session.apply_seasonal_contact(
                    center,
                    SeasonalContact {
                        kind: SeasonalContactKind::Boot,
                        load_n: contact.load_n,
                        area_m2: 4.0 * BOOT_HALF_LENGTH_M * BOOT_HALF_WIDTH_M,
                        speed_mps: self.velocity.length(),
                        slip_work_j: 0.0,
                    },
                );
            }
            events.steps = 1;
            events.step_at = Some(center);
        }
        Ok(())
    }

    fn apply_boot(
        &mut self,
        session: &mut DriveSession,
        foot: usize,
        contact: BootContact,
    ) -> Result<bool, String> {
        let center = Vec2::from_array(contact.center_xz_m);
        let snow_contact = if contact.support_id == seasonal_play::SUPPORT_ID {
            session.season.as_ref().and_then(|season| {
                season.granular_contact(
                    center,
                    SeasonalContact {
                        kind: SeasonalContactKind::Boot,
                        load_n: contact.load_n,
                        area_m2: 4.0 * contact.half_length_m * contact.half_width_m,
                        speed_mps: self.velocity.length(),
                        slip_work_j: 0.0,
                    },
                    0.67,
                )
            })
        } else {
            None
        };
        let mut changed = false;
        session.write_walk_contact(contact.support_id, center, |trail| {
            let receipt = match snow_contact {
                Some(profile) => {
                    self.boots[foot].update_granular_snow(trail, Some(contact), profile)?
                }
                None => self.boots[foot].update(trail, Some(contact))?,
            };
            changed = receipt.is_some_and(|stamp| stamp.changed_cells > 0);
            Ok(receipt.unwrap_or_default())
        })?;
        Ok(changed)
    }

    fn slide_stamp(
        &self,
        session: &mut DriveSession,
        mut shared: Option<&mut Field>,
        from: Vec2,
        to: Vec2,
        work_j: f32,
    ) -> Result<bool, String> {
        let center = from.midpoint(to);
        let Some((support_id, material)) = deformable_support(session, shared.as_deref(), center)
        else {
            return Ok(false);
        };
        if [from, to].into_iter().any(|p| {
            !deformable_support(session, shared.as_deref(), p)
                .is_some_and(|(id, _)| id == support_id)
        }) {
            return Ok(false);
        }
        if let Some(field) = shared.as_deref_mut().filter(|field| field.contains(center)) {
            return Ok(field.pack_boot(center, to - from, PLAYER_WEIGHT_N * 0.89, SLIDE_CONTACT_S));
        }
        let stamp = ContactStamp {
            support_id,
            start_xz_m: from.to_array(),
            end_xz_m: to.to_array(),
            direction_xz: (to - from).normalize_or(Vec2::Y).to_array(),
            half_length_m: 0.196,
            half_width_m: 0.234,
            load_n: PLAYER_WEIGHT_N * 0.89,
            slip_work_j: work_j,
            kind: ContactKind::Slide,
            material,
            wetness: session.walk_wetness(support_id, center, material),
        };
        let slide_load = SeasonalContact {
            kind: SeasonalContactKind::Slide,
            load_n: stamp.load_n,
            area_m2: 4.0 * stamp.half_length_m * stamp.half_width_m,
            speed_mps: self.velocity.length(),
            slip_work_j: work_j,
        };
        let snow_contact = if support_id == seasonal_play::SUPPORT_ID {
            session
                .season
                .as_ref()
                .and_then(|season| season.granular_contact(center, slide_load, 0.24))
        } else {
            None
        };
        let mut changed = false;
        session.write_walk_contact(
            support_id,
            center,
            |trail| -> Result<StampReceipt, TrailError> {
                let receipt = match snow_contact {
                    Some(profile) => trail.apply_granular_snow_stamp(stamp, profile)?,
                    None => trail.apply_stamp(stamp)?,
                };
                changed = receipt.changed_cells > 0;
                Ok(receipt)
            },
        )?;
        if changed && support_id == seasonal_play::SUPPORT_ID {
            session.apply_seasonal_contact(center, slide_load);
        }
        Ok(changed)
    }

    fn lift_feet(&mut self) {
        if self.plant.take().is_some() {
            self.boots = Default::default();
        }
        self.stride_m = 0.0;
    }
}

fn load_bearing_ice(
    session: &DriveSession,
    point: Vec2,
) -> Option<super::seasonal_water::WinterIceContact> {
    session
        .drainage()
        .ice_support_at(point, PLAYER_WEIGHT_N, 0.034)
        .filter(|ice| ice.carries_load)
}

fn deformable_support(
    session: &DriveSession,
    shared: Option<&Field>,
    point: Vec2,
) -> Option<(u64, TrailMaterial)> {
    if let Some(contact) = shared.and_then(|field| field.boot_contact(point)) {
        return (contact.surface_height_m - contact.bed_height_m > 0.009)
            .then_some((seasonal_play::SUPPORT_ID, TrailMaterial::Snow));
    }
    if let Some(season) = &session.season {
        if load_bearing_ice(session, point).is_some() {
            return None;
        }
        if season
            .sample(point)
            .is_some_and(|sample| sample.snow_depth_m + sample.crust_depth_m > 0.009)
        {
            return Some((seasonal_play::SUPPORT_ID, TrailMaterial::Snow));
        }
    }
    legacy_support(session, point).map(|zone| (zone.support_id, zone.material))
}

fn legacy_support(session: &DriveSession, point: Vec2) -> Option<&'static FootZone> {
    foot_surface::support_at(point).filter(|zone| {
        session.season.as_ref().is_none_or(|season| {
            season.season() != seasonal_play::Season::Winter && zone.material != TrailMaterial::Snow
        })
    })
}

fn ground_height(
    session: &DriveSession,
    shared: Option<&Field>,
    p: Vec2,
    eye_y: f32,
    fallback: &impl Fn(Vec2, f32, &DriveSession) -> f32,
) -> f32 {
    if let Some(contact) = shared.and_then(|field| field.boot_contact(p)) {
        return contact.support_height_m;
    }
    if let Some(ice) = load_bearing_ice(session, p) {
        return ice.height_m.max(fallback(p, eye_y, session));
    }
    if let Some(response) = session.seasonal_contact(p, SeasonalContactKind::Boot, 0.0)
        && response.surface_height_m - response.bed_height_m > 0.009
    {
        let tread = session
            .foot_trail()
            .sample(seasonal_play::SUPPORT_ID, p.to_array());
        let carved_surface_m = response.surface_height_m + tread.height_delta_m();
        let support_m = response.support_height_m.min(carved_surface_m);
        return fallback(p, eye_y, session) + (support_m - response.bed_height_m).max(0.0);
    }
    legacy_support(session, p).map_or_else(
        || fallback(p, eye_y, session),
        |surface| {
            surface.height(p)
                + session
                    .trail()
                    .sample(SUPPORT_ID, p.to_array())
                    .height_delta_m()
                + session
                    .foot_trail()
                    .sample(surface.support_id, p.to_array())
                    .height_delta_m()
                    * surface.edge_weight(p)
        },
    )
}
