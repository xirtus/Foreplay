// SPDX-License-Identifier: MPL-2.0
//! The normal Rainline climate and the native four-season review.

use crate::rainline::{
    World,
    contact_trail::{drainage::TrailDrainage, drive::base_height},
    ground, mud_trail, road, season_visual,
    snow_clumps::{ClumpSave, SnowClumps, SolidTransfer, TireThrow},
    snow_ledge::{LedgeSave, SnowLedge},
};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_physics::xtricky_snow::seasonal::{
    SeasonalCheckpoint, SeasonalContact, SeasonalContactResponse, SeasonalSample, SeasonalSnowpack,
    SeasonalSurface, SeasonalTerrain, WeatherLedger,
};
use foreplay_terrain::contact_trail::{
    ContactStamp, ContactTrail, StampReceipt, granular_snow::GranularSnowContact,
};
use serde::{Deserialize, Serialize};

pub(crate) use foreplay_physics::xtricky_snow::seasonal::{Season, SeasonalContactKind};

pub(crate) const SUPPORT_ID: u64 = 1604;
pub(crate) const DETAIL_SIDE: u32 = 256;
pub(crate) const DETAIL_SIDE_M: f32 = DETAIL_SIDE as f32 * crate::rainline::foot_surface::FOOT_CELL_M;
const GEOMETRY_TILE_SIDE: i32 = 32;
const GEOMETRY_TILE_M: f32 = DETAIL_SIDE_M / GEOMETRY_TILE_SIDE as f32;
const PACK_ORIGIN: Vec2 = Vec2::new(-50.0, -68.75);
const PACK_SIZE: [usize; 2] = [85, 110];
const PACK_PITCH_M: f32 = 1.25;
const AUTO_SEASON_SECONDS: u32 = 85;
const MAX_SHED_CAPS: usize = 128;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ShedCaps {
    ids: Vec<u32>,
    transferred_kg: f64,
}

impl ShedCaps {
    fn is_empty(&self) -> bool {
        self.ids.is_empty() && self.transferred_kg == 0.0
    }

    fn valid(&self) -> bool {
        self.ids.len() <= MAX_SHED_CAPS
            && self.ids.windows(2).all(|pair| pair[0] < pair[1])
            && self.transferred_kg.is_finite()
            && self.transferred_kg >= 0.0
            && self.ids.is_empty() == (self.transferred_kg == 0.0)
    }
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SeasonSave {
    pack: SeasonalCheckpoint,
    season_seconds: u32,
    automatic: bool,
    #[serde(default)]
    clumps: ClumpSave,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ledge: Option<LedgeSave>,
    #[serde(default, skip_serializing_if = "ShedCaps::is_empty")]
    shed_caps: ShedCaps,
}

#[cfg(test)]
pub(super) fn storage_budget_fixture() -> SeasonSave {
    let pack = SeasonalSnowpack::from_terrain(
        PACK_ORIGIN,
        PACK_SIZE,
        PACK_PITCH_M,
        Season::Winter,
        |_| SeasonalTerrain {
            bed_height_m: 1.0,
            shelter: 0.7,
            rockiness: 0.2,
            retention: 0.8,
        },
    )
    .unwrap();
    let origin = Vec3::new(27.0, 4.8, 33.0);
    let mut ledge = SnowLedge::new(origin, Vec2::Y);
    let crown = origin.with_y(ledge.height_at(origin.xz()).unwrap());
    for _ in 0..12 {
        ledge.contact(crown, Vec2::Y, 1_900.0, 3.0);
        ledge.step(|_| origin.y);
    }
    assert!(ledge.receipt().active > 0);
    SeasonSave {
        pack: pack.checkpoint(),
        season_seconds: 80,
        automatic: true,
        clumps: crate::rainline::snow_clumps::storage_budget_fixture(),
        ledge: Some(ledge.checkpoint()),
        shed_caps: ShedCaps::default(),
    }
}

#[cfg(test)]
#[test]
fn snow_ledge_season_checkpoint_accepts_old_journals() {
    let mut legacy = serde_json::to_value(storage_budget_fixture()).unwrap();
    assert!(legacy.as_object_mut().unwrap().remove("ledge").is_some());
    let restored: SeasonSave = serde_json::from_value(legacy.clone()).unwrap();
    assert!(restored.ledge.is_none());
    assert_eq!(serde_json::to_value(restored).unwrap(), legacy);
}

pub(super) struct RainlineSeason {
    pack: SeasonalSnowpack,
    season_seconds: u32,
    automatic: bool,
    revision: u64,
    last_weather: WeatherLedger,
    melt_to_neptune_kg: f64,
    clumps: SnowClumps,
    ledge: Option<SnowLedge>,
    shed_caps: ShedCaps,
}

impl RainlineSeason {
    pub(super) fn new(world: &World, saved: Option<SeasonSave>) -> Result<Self, String> {
        let terrain = cook_exposure(world);
        let mut pack = SeasonalSnowpack::from_terrain(
            PACK_ORIGIN,
            PACK_SIZE,
            PACK_PITCH_M,
            Season::Summer,
            |p| terrain[index(p)],
        )
        .map_err(|error| error.to_string())?;
        let (season_seconds, automatic, clumps, ledge, shed_caps) = match saved {
            Some(saved) => {
                pack.restore(saved.pack)
                    .map_err(|error| error.to_string())?;
                (
                    saved.season_seconds,
                    saved.automatic,
                    SnowClumps::restore(saved.clumps)?,
                    saved.ledge.map(SnowLedge::restore).transpose()?,
                    saved.shed_caps,
                )
            }
            None => (0, false, SnowClumps::default(), None, ShedCaps::default()),
        };
        if !shed_caps.valid() || shed_caps.transferred_kg > clumps.receipt().emitted_kg {
            return Err("the saved crown snow transfers do not balance".into());
        }
        if ledge
            .as_ref()
            .is_some_and(|ledge| !ledge.clears_road(road::clears_causeway))
        {
            return Err("the saved snow ledge overlaps the protected Causeway".into());
        }
        Ok(Self {
            pack,
            season_seconds,
            automatic,
            revision: 1,
            last_weather: WeatherLedger::default(),
            melt_to_neptune_kg: 0.0,
            clumps,
            ledge,
            shed_caps,
        })
    }

    pub(super) fn checkpoint(&self) -> SeasonSave {
        SeasonSave {
            pack: self.pack.checkpoint(),
            season_seconds: self.season_seconds,
            automatic: self.automatic,
            clumps: self.clumps.checkpoint(),
            ledge: self.ledge.as_ref().map(SnowLedge::checkpoint),
            shed_caps: self.shed_caps.clone(),
        }
    }

    pub(super) fn clumps(&self) -> &SnowClumps {
        &self.clumps
    }

    pub(super) fn shed_snow_cap_ids(&self) -> &[u32] {
        &self.shed_caps.ids
    }

    pub(super) fn shed_snow_cap_mass_kg(&self) -> f64 {
        self.shed_caps.transferred_kg
    }

    pub(super) fn shed_snow_cap(
        &mut self,
        id: u32,
        position: Vec3,
        velocity: Vec3,
        kg: f64,
    ) -> f64 {
        let Err(index) = self.shed_caps.ids.binary_search(&id) else {
            return 0.0;
        };
        if self.season() != Season::Winter
            || self.shed_caps.ids.len() >= MAX_SHED_CAPS
            || !position.is_finite()
            || !road::clears_causeway(position.xz(), 4.0)
            || self.pack.sample_material(position.xz()).is_none()
        {
            return 0.0;
        }
        let accepted = self.clumps.shed_cap(position, velocity, kg);
        if accepted > 0.0 {
            self.shed_caps.ids.insert(index, id);
            self.shed_caps.transferred_kg += accepted;
        }
        accepted
    }

    pub(super) fn snow_ledge(&self) -> Option<&SnowLedge> {
        self.ledge.as_ref()
    }

    pub(super) fn set_snow_ledge(&mut self, ledge: SnowLedge) {
        self.ledge = Some(ledge);
    }

    pub(super) fn snow_ledge_mut(&mut self) -> Option<&mut SnowLedge> {
        self.ledge.as_mut()
    }

    pub(super) fn step_snow_debris(&mut self, support: impl Fn(Vec2, f32) -> f32) {
        let pack = &self.pack;
        let surface = |point| {
            let depth = pack
                .sample_material(point)
                .map_or(0.0, |snow| snow.snow_depth_m + snow.crust_depth_m);
            support(point, depth)
        };
        self.clumps.step(&surface);
        if let Some(ledge) = &mut self.ledge {
            ledge.step(surface);
        }
        let deposited = self.clumps.deposit_cap_landings(|position, kg, density| {
            if road::clears_causeway(position, 0.14) {
                self.pack.receive_solid_snow(position, kg, density)
            } else {
                0.0
            }
        });
        if deposited {
            self.revision += 1;
        }
    }

    pub(super) fn eject_tire_clumps(
        &mut self,
        stamp: ContactStamp,
        contact: &StampReceipt,
        snow: &SeasonalSample,
        slip: Vec3,
    ) {
        let point = Vec2::from_array(stamp.end_xz_m);
        let center_y = base_height(point) + snow.snow_depth_m + snow.crust_depth_m;
        let wetness = snow.liquid_fraction;
        let crust = snow.surface == SeasonalSurface::Crust;
        let dirt = match snow.surface {
            SeasonalSurface::Slush => 0.72,
            SeasonalSurface::WetSnow => wetness * 0.55,
            _ => 0.0,
        };
        let relative_speed = slip.xz().length();
        let density = if crust {
            560.0
        } else {
            snow.density_kg_m3.max(130.0 + wetness * 185.0)
        };
        // Keep the bulk of the excavated volume in the existing rim and
        // compaction solution. Only open-air material leaves the parent pack.
        let moved_volume = (contact.excavated_m3 - contact.rim_added_m3).max(0.0);
        let ejected_fraction = 0.05 + 0.26 * (relative_speed / 3.0).clamp(0.0, 1.0);
        let old_revision = self.clumps.revision();
        self.clumps.throw_from_tire(
            TireThrow {
                position: Vec3::new(point.x, center_y, point.y),
                direction: if relative_speed > 0.20 {
                    slip.xz()
                } else {
                    -Vec2::from_array(stamp.direction_xz)
                },
                speed_mps: relative_speed,
                half_width_m: stamp.half_width_m,
                requested_kg: moved_volume * f64::from(density * ejected_fraction),
                density_kg_m3: density,
                material: [
                    snow.compaction.max(if crust { 0.72 } else { 0.0 }),
                    wetness,
                    dirt,
                ],
            },
            |transfer| match transfer {
                SolidTransfer::Detach { position, kg } => {
                    self.pack.detach_solid_snow(position, kg, crust)
                }
                SolidTransfer::Deposit {
                    position,
                    kg,
                    density_kg_m3,
                } => {
                    if road::clears_causeway(position, 0.14) {
                        self.pack.receive_solid_snow(position, kg, density_kg_m3)
                    } else {
                        0.0
                    }
                }
            },
        );
        self.revision += u64::from(self.clumps.revision() != old_revision);
    }

    pub(super) fn revision(&self) -> u64 {
        self.revision
    }

    pub(super) fn season(&self) -> Season {
        self.pack.season()
    }

    pub(super) fn temperature_c(&self) -> f32 {
        self.season().climate().air_temperature_c
    }

    pub(super) fn automatically_cycles(&self) -> bool {
        self.automatic
    }

    pub(super) fn toggle_automatic(&mut self) {
        self.automatic = !self.automatic;
        self.season_seconds = 0;
    }

    pub(super) fn preview(&mut self, season: Season, water: &mut TrailDrainage) {
        if season == Season::Winter && self.season() != Season::Winter {
            self.shed_caps = ShedCaps::default();
        }
        self.last_weather = self.pack.preview_season(season);
        self.season_seconds = 0;
        self.revision += 1;
        self.transfer_melt(water);
        if season == Season::Summer {
            self.last_weather.evaporated_kg += self
                .pack
                .dry_open_ground(72_000.0, season.climate().sunlight);
            self.last_weather.mass_after_kg = self.pack.mass_kg();
        }
        // A season selection advances the water's thermal state as well as the
        // pack. Both operations use their normal conservative update paths.
        water.step_seasonal_ice(self.temperature_c(), 28_800.0);
    }

    pub(super) fn step_second(&mut self, water: &mut TrailDrainage) -> bool {
        self.season_seconds = self.season_seconds.saturating_add(1);
        let switched = self.automatic && self.season_seconds >= AUTO_SEASON_SECONDS;
        if switched {
            self.preview(self.season().next(), water);
        } else {
            self.last_weather = self.pack.step_weather(1.0);
            self.transfer_melt(water);
            water.step_seasonal_ice(self.temperature_c(), 45.0);
            self.revision += 1;
        }
        switched
    }

    fn transfer_melt(&mut self, water: &mut TrailDrainage) {
        let accepted_kg = self.pack.export_runoff(30.0, |point, kg| {
            water.receive_seasonal_melt(point, kg * 0.001) * 1000.0
        });
        self.melt_to_neptune_kg += accepted_kg;
        self.last_weather.runoff_kg += accepted_kg;
        self.last_weather.mass_after_kg = self.pack.mass_kg();
    }

    pub(super) fn sample(&self, point: Vec2) -> Option<SeasonalSample> {
        self.pack.sample(point)
    }

    pub(super) fn melt_delivered_kg(&self) -> f64 {
        self.melt_to_neptune_kg
    }

    pub(super) fn mass_kg(&self) -> f64 {
        self.pack.mass_kg()
    }

    pub(super) fn last_weather(&self) -> WeatherLedger {
        self.last_weather
    }

    pub(super) fn contact(
        &self,
        point: Vec2,
        contact: SeasonalContact,
    ) -> Option<SeasonalContactResponse> {
        self.pack.contact(point, contact)
    }

    pub(super) fn apply_contact(&mut self, point: Vec2, contact: SeasonalContact) {
        self.pack.apply_contact(point, contact);
        self.revision += 1;
    }

    pub(super) fn granular_contact(
        &self,
        point: Vec2,
        load: SeasonalContact,
        residual_cut: f32,
    ) -> Option<GranularSnowContact> {
        let snow = self.pack.sample(point)?;
        let response = self.pack.contact(point, load)?;
        let wet = snow.liquid_fraction;
        // Liquid bridges hold granular snow together at intermediate wetness.
        // The effect drops off towards saturation, where the mix becomes slush.
        let liquid_bridge = 4.0 * wet * (1.0 - wet);
        let crust = (snow.crust_depth_m / 0.035).clamp(0.0, 1.0);
        let downslope = (Vec2::new(snow.normal.x, snow.normal.z) / snow.normal.y.max(0.25))
            .clamp_length_max(1.8);
        Some(GranularSnowContact {
            cut_depth_m: response.penetration_m * residual_cut,
            downslope_xz: downslope.to_array(),
            compaction: snow.compaction,
            cohesion: (0.10 + 0.56 * liquid_bridge + 0.34 * crust).clamp(0.0, 1.0),
            crust_failed: response.crust_failed,
        })
    }

    pub(super) fn collect_snowball_snow(&mut self, point: Vec2, requested_kg: f64) -> f64 {
        if self.season() != Season::Winter || !road::clears_causeway(point, PACK_PITCH_M * 1.5) {
            return 0.0;
        }
        let collected = self.pack.detach_solid_snow(point, requested_kg, false);
        self.revision += u64::from(collected > 0.0);
        collected
    }

    pub(super) fn author_deep_walk_fixture(&mut self, lane: super::deep_snow::Lane) {
        use foreplay_physics::xtricky_snow::seasonal::SnowColumn;

        self.pack.author_columns(|point| {
            let depth = lane.depth(point);
            (depth > 0.02 && super::road::clears_causeway(point, PACK_PITCH_M * 1.5)).then_some(
                SnowColumn {
                    powder_depth_m: depth,
                    powder_density_kg_m3: 173.0,
                    crust_depth_m: 0.0,
                    liquid_kg_m2: depth * 0.3,
                    temperature_c: -8.0,
                },
            )
        });
        self.revision += 1;
    }

    pub(super) fn author_tire_fixture(&mut self, route: &super::contact_trail::drive::Route) {
        use foreplay_physics::xtricky_snow::seasonal::SnowColumn;

        self.pack.author_columns(|point| {
            let (station, distance) = route.nearest(point);
            if !(0.0..=14.0).contains(&station)
                || distance > 3.4
                || !super::road::clears_causeway(point, PACK_PITCH_M * 1.5)
            {
                return None;
            }
            let falloff = 1.0 - smooth(2.15, 3.4, distance);
            let variation = 0.94 + 0.06 * (point.x * 2.1 + point.y * 0.9).sin();
            let (depth, density, crust, liquid, temperature) = if station < 5.3 {
                (0.102, 115.0, 0.0, 0.1, -8.0)
            } else if station < 9.25 {
                (0.078, 172.0, 0.011, 0.25, -3.0)
            } else {
                (0.043, 290.0, 0.0, 9.8, 0.1)
            };
            Some(SnowColumn {
                powder_depth_m: depth * falloff * variation,
                powder_density_kg_m3: density,
                crust_depth_m: crust * falloff * variation,
                liquid_kg_m2: liquid * falloff,
                temperature_c: temperature,
            })
        });
        self.revision += 1;
    }

    pub(super) fn compact_wheel_sweep(&mut self, point: Vec2, load: SeasonalContact, seconds: f32) {
        self.pack.compact_wheel_sweep(point, load, seconds);
        self.revision += 1;
    }

    pub(super) fn atlas(&self) -> season_visual::SeasonAtlas {
        season_visual::SeasonAtlas::sample(|point| {
            self.pack.sample_material(point).map_or([0.0; 4], |sample| {
                [
                    sample.snow_depth_m + sample.crust_depth_m,
                    sample.compaction,
                    sample.liquid_fraction,
                    sample.cover,
                ]
            })
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SnowContactWindow {
    pub min: Vec2,
    marked_rows: [u32; GEOMETRY_TILE_SIDE as usize],
}

impl SnowContactWindow {
    pub(crate) fn max(&self) -> Vec2 {
        self.min + DETAIL_SIDE_M
    }

    fn tile(&self, point: Vec2) -> bevy_math::IVec2 {
        ((point - self.min) / GEOMETRY_TILE_M)
            .floor()
            .as_ivec2()
            .clamp(
                bevy_math::IVec2::ZERO,
                bevy_math::IVec2::splat(GEOMETRY_TILE_SIDE - 1),
            )
    }

    fn mark(&mut self, point: Vec2, margin: f32) {
        let low = self.tile(point - margin);
        let high = self.tile(point + margin);
        let mask = (u32::MAX << low.x) & (u32::MAX >> (31 - high.x));
        for z in low.y..=high.y {
            self.marked_rows[z as usize] |= mask;
        }
    }

    pub(crate) fn overlaps(&self, min: Vec2, max: Vec2) -> bool {
        let low = self.tile(min);
        let high = self.tile(max);
        let mask = (u32::MAX << low.x) & (u32::MAX >> (31 - high.x));
        self.marked_rows[low.y as usize..=high.y as usize]
            .iter()
            .any(|row| row & mask != 0)
    }
}

pub(super) struct SnowDetailAtlas {
    pub coordinates: [f32; 4],
    pub texels: Vec<[f32; 4]>,
    pub contact_window: SnowContactWindow,
}

pub(super) fn detail_atlas(trail: &ContactTrail, center: Vec2) -> Option<SnowDetailAtlas> {
    let min = center - Vec2::splat(DETAIL_SIDE_M * 0.5);
    let max = min + Vec2::splat(DETAIL_SIDE_M);
    let spacing = DETAIL_SIDE_M / DETAIL_SIDE as f32;
    let margin = trail.config().cell_size_m;
    let mut bounds: Option<(Vec2, Vec2)> = None;
    let mut window = SnowContactWindow {
        min,
        marked_rows: [0; GEOMETRY_TILE_SIDE as usize],
    };
    for (position, sample) in trail.cells(SUPPORT_ID) {
        let position = Vec2::from_array(position);
        if position.cmpge(min - margin).all() && position.cmple(max + margin).all() {
            bounds = Some(bounds.map_or((position, position), |(a, b)| {
                (a.min(position), b.max(position))
            }));
            if sample.depth_m + sample.rim_m > 0.0002 {
                window.mark(position, 1.4 * margin);
            }
        }
    }
    let (first, last) = bounds?;
    let a = ((first - margin - min) / spacing)
        .floor()
        .as_ivec2()
        .max(bevy_math::IVec2::ZERO);
    let b = ((last + margin - min) / spacing)
        .ceil()
        .as_ivec2()
        .min(bevy_math::IVec2::splat(DETAIL_SIDE as i32 - 1));
    let mut texels = vec![[0.0; 4]; DETAIL_SIDE as usize * DETAIL_SIDE as usize];
    for z in a.y..=b.y {
        for x in a.x..=b.x {
            let position = min + (Vec2::new(x as f32, z as f32) + 0.5) * spacing;
            let sample = trail.sample(SUPPORT_ID, position.to_array());
            let edge = (position - min).min(max - position).min_element();
            let weight = smooth(0.0, 0.22, edge);
            texels[(z as u32 * DETAIL_SIDE + x as u32) as usize] = [
                sample.depth_m * weight,
                sample.rim_m * weight,
                sample.compaction * weight,
                sample.water_depth_m * weight,
            ];
        }
    }
    Some(SnowDetailAtlas {
        coordinates: season_visual::atlas_coordinates(min, max),
        texels,
        contact_window: window,
    })
}

pub(super) fn weights(season: Season) -> [f32; 4] {
    match season {
        Season::Spring => [1.0, 0.0, 0.0, 0.0],
        Season::Summer => [0.0, 1.0, 0.0, 0.0],
        Season::Autumn => [0.0, 0.0, 1.0, 0.0],
        Season::Winter => [0.0, 0.0, 0.0, 1.0],
    }
}

fn index(p: Vec2) -> usize {
    let grid = ((p - PACK_ORIGIN) / PACK_PITCH_M).round().as_ivec2();
    let x = grid.x.clamp(0, PACK_SIZE[0] as i32 - 1) as usize;
    let z = grid.y.clamp(0, PACK_SIZE[1] as i32 - 1) as usize;
    z * PACK_SIZE[0] + x
}

fn position(x: usize, z: usize) -> Vec2 {
    PACK_ORIGIN + Vec2::new(x as f32, z as f32) * PACK_PITCH_M
}

fn bed(point: Vec2) -> f32 {
    if mud_trail::support_height(point).is_some() {
        base_height(point)
    } else {
        road::ground_height(point.x, point.y)
    }
}

fn cook_exposure(world: &World) -> Vec<SeasonalTerrain> {
    let [width, height] = PACK_SIZE;
    let ground: Vec<_> = (0..height)
        .flat_map(|z| (0..width).map(move |x| bed(position(x, z))))
        .collect();
    let mut canopy = vec![0_u16; ground.len()];
    // Sample the actual Flora foliage vertices; a clamped count gives shelter
    // independent of how densely a single scanned branch was tessellated.
    for vertex in world.solid.vertices.iter().step_by(31) {
        if matches!(
            vertex.surface,
            13 | 16..=18 | 20 | 22 | 24 | 26 | 29 | 38 | 39
        ) {
            let [x, y, z] = vertex.position;
            let slot = index(Vec2::new(x, z));
            if y > ground[slot] + 1.4 {
                canopy[slot] = canopy[slot].saturating_add(1);
            }
        }
    }
    let mut terrain = Vec::with_capacity(ground.len());
    for z in 0..height {
        for x in 0..width {
            let p = position(x, z);
            let here = ground[z * width + x];
            let y = |x: usize, z: usize| ground[z * width + x];
            let left = y(x.saturating_sub(1), z);
            let right = y((x + 1).min(width - 1), z);
            let near = y(x, z.saturating_sub(1));
            let far = y(x, (z + 1).min(height - 1));
            let gradient = Vec2::new(right - left, far - near) / (2.0 * PACK_PITCH_M);
            let steep = smooth(0.36, 1.18, gradient.length());
            let concavity = ((left + right + near + far) * 0.25 - here).clamp(-0.7, 0.7);
            let lee = (y((x + 3).min(width - 1), z.saturating_sub(2)) - here).clamp(-1.0, 1.8);
            let crown = f32::from(canopy[z * width + x].min(120));
            let shelter =
                (0.18 + crown * 0.004 + 0.22 * lee.max(0.0) + concavity * 0.24).clamp(0.0, 1.0);
            let channel = smooth(1.9, 4.4, (p.x - ground::river_x(p.y)).abs());
            let shoreline = smooth(-0.08, 0.7, here - ground::river_surface(p.y));
            let water_exposure = 1.0 - (1.0 - channel) * (1.0 - shoreline);
            let rough = (p.x * 0.43 + p.y * 0.29).sin() * (p.y * 0.23 - p.x * 0.18).cos();
            let retention = ((0.80 + 0.23 * rough + 0.27 * concavity + 0.17 * lee)
                * (1.0 - 0.82 * steep)
                * water_exposure)
                .clamp(0.0, 1.0);
            terrain.push(SeasonalTerrain {
                bed_height_m: here,
                shelter,
                rockiness: (steep + (-concavity).max(0.0) * 0.42).min(1.0),
                retention,
            });
        }
    }
    terrain
}

fn smooth(start: f32, end: f32, value: f32) -> f32 {
    let t = ((value - start) / (end - start)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
