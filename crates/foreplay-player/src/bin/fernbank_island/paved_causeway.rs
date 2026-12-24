// SPDX-License-Identifier: MPL-2.0

//! Surveyed coastal road fixture. The same triangles serve the island renderer
//! and road support queries, with row ownership fixed at the abutment pins.

use std::sync::Mutex;

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_ir::road::RoadMaterial;
use foreplay_player::road_neptune::transfer_road_outlet_to_neptune;
use foreplay_terrain::roads::{
    RoadSpline, RoadWidthProfile,
    corridor::RoadCorridorStyle,
    surface_state::{RoadDrainOutlet, RoadRainStep, RoadSurfaceState},
};
use neptune::ShallowWaterGrid;
use serde::Serialize;

use super::world_gen::{COASTAL_ROAD_HALF_WIDTH_M, IslandWorld, ROAD_RIBBON_LIFT_M};

pub(super) const FIRST_KNOT: usize = 98;
pub(super) const LAST_KNOT: usize = 116;
const PITCH: f32 = 0.25;
pub(super) const EDGE: f32 = COASTAL_ROAD_HALF_WIDTH_M;
pub(super) const APRON: f32 = 8.0;
const COLS: usize = (2.0 * APRON / PITCH) as usize + 1;
const OUTFALL: Vec2 = Vec2::new(-18.0, -200.0);
const OUTFALL_CELL: [u32; 2] = [2, 2];
pub(super) const OUTFALL_ID: &str = "fernbank.south-river-mouth.deck-scupper";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(super) enum SupportId {
    #[serde(rename = "fernbank.coast.west-approach")]
    WestApproach,
    #[serde(rename = "fernbank.south-river-mouth.deck")]
    BridgeDeck,
    #[serde(rename = "fernbank.coast.east-approach")]
    EastApproach,
    #[serde(rename = "fernbank.alpine-ford.bed")]
    AlpineBed,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RoadHit {
    pub point: Vec3,
    pub normal: Vec3,
    pub fraction: f32,
    pub id: SupportId,
    pub offset: f32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Section {
    pub arc: f32,
    pub center: Vec3,
    pub tangent: Vec2,
    pub bank: f32,
    pub crown: f32,
}

#[derive(Debug)]
pub(super) struct PavedCauseway {
    pub sections: Vec<Section>,
    pub vertices: Vec<Vec3>,
    pub deck: std::ops::Range<usize>,
    drain: Mutex<PavedDrain>,
}

#[derive(Debug)]
struct PavedDrain {
    state: RoadSurfaceState,
    grid: ShallowWaterGrid,
    initial_depth: f32,
}

#[derive(Debug, Serialize, PartialEq)]
pub(super) struct RainReceipt {
    pub rainfall_m3: f64,
    pub accepted_m3: f64,
    pub queued_m3: f64,
    pub stored_on_deck_m3: f64,
    pub stored_at_outfall_m3: f64,
    pub closure_error_m3: f64,
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn bridge_segment(a: Vec3, b: Vec3) -> bool {
    let middle = (a + b) * 0.5;
    middle.z < -172.0 && (middle.x + 18.0).abs() <= 27.0
}

impl PavedCauseway {
    pub fn cook(world: &IslandWorld) -> Result<Self, String> {
        let surveyed = world.road_spline();
        let knots = &surveyed[FIRST_KNOT..=LAST_KNOT];
        let plan = RoadSpline::new(
            knots.iter().map(|pt| pt.xz()).collect(),
            RoadWidthProfile::default(),
        );
        let samples = plan.sample_c2(PITCH);
        let pins: Vec<usize> = knots
            .iter()
            .map(|knot| {
                samples
                    .iter()
                    .position(|sample| sample.position.distance_squared(knot.xz()) < 1e-6)
                    .ok_or_else(|| "Causeway spline missed a survey pin".to_owned())
            })
            .collect::<Result<_, _>>()?;
        let west = knots
            .windows(2)
            .position(|pair| bridge_segment(pair[0], pair[1]))
            .ok_or("missing west abutment")?;
        let east = knots
            .windows(2)
            .rposition(|pair| bridge_segment(pair[0], pair[1]))
            .ok_or("missing east abutment")?
            + 1;
        let deck = pins[west]..pins[east];
        let last_arc = samples.last().ok_or("empty Causeway survey")?.arc_length;
        let west_arc = samples[deck.start].arc_length;
        let east_arc = samples[deck.end].arc_length;
        let mut segment = 0;
        let mut sections = Vec::with_capacity(samples.len());
        let mut vertices = Vec::with_capacity(samples.len() * COLS);
        for (row, sample) in samples.iter().enumerate() {
            if row > pins[segment + 1] {
                segment += 1;
            }
            let s = sample.arc_length;
            let [a, b] = [knots[segment], knots[segment + 1]];
            let t = (s - samples[pins[segment]].arc_length)
                / (samples[pins[segment + 1]].arc_length - samples[pins[segment]].arc_length);
            let mut tangent = sample.tangent;
            if row == 0 {
                tangent = (a - surveyed[FIRST_KNOT - 1]).xz().normalize();
            } else if row + 1 == samples.len() {
                tangent = (surveyed[LAST_KNOT + 1] - b).xz().normalize();
            }
            let right = Vec2::new(tangent.y, -tangent.x);
            let center_y = a.y + (b.y - a.y) * t + ROAD_RIBBON_LIFT_M;
            let join = smooth(s.min(last_arc - s) / 8.0);
            let distance_from_deck = (west_arc - s).max(s - east_arc).max(0.0);
            let land = smooth(distance_from_deck / 5.0);
            let bank_factor = ((sample.curvature.abs() - 0.001) / 0.012).clamp(0.0, 1.0);
            let bank = -sample.curvature.signum() * bank_factor * 0.055 * join * land;
            let crown = (0.038 + land * (0.052 - 0.09 * bank_factor)) * join;
            sections.push(Section {
                arc: s,
                center: Vec3::new(sample.position.x, center_y + crown, sample.position.y),
                tangent,
                bank,
                crown,
            });
            for col in 0..COLS {
                let offset = Self::offset(col);
                let xz = sample.position + right * offset;
                let ground = world.terrain_height(xz.x, xz.y);
                let cross = (offset / EDGE).clamp(-1.0, 1.0);
                let style = RoadCorridorStyle::ASPHALT_ROAD;
                let section = style.cross_section(s, offset, EDGE);
                let settled_patch =
                    -0.032 * (-((s - 20.0) / 1.9).powi(2) - ((offset - 1.2) / 0.9).powi(2)).exp();
                let lip = -0.012 * (-((s - west_arc) / 0.25).powi(2)).exp();
                let rumble_band = (1.0 - ((offset + 3.75) / 0.25).abs()).max(0.0)
                    * smooth((s - 26.0) / 2.0)
                    * smooth((39.0 - s) / 2.0);
                let rumble = -0.011
                    * rumble_band
                    * (0.5 + 0.5 * (s * std::f32::consts::TAU / 0.80).cos()).powi(2);
                let shoulder = ((offset.abs() - EDGE).max(0.0) / (APRON - EDGE)).clamp(0.0, 1.0);
                let pavement_y = center_y
                    + crown * (1.0 - cross * cross)
                    + (bank + (1.0 - land) * 0.008 * join) * offset.clamp(-EDGE, EDGE)
                    + (settled_patch + lip + rumble + section.wheel_relief_m * land) * join;
                let apron_y = pavement_y + land * join * section.relief_m - shoulder * 0.15;
                let y = if offset.abs() <= EDGE {
                    pavement_y
                } else {
                    apron_y + (ground - apron_y) * smooth(shoulder)
                };
                vertices.push(Vec3::new(xz.x, y, xz.y));
            }
        }
        let surface = Surf {
            sections: &sections,
            vertices: &vertices,
            deck: deck.clone(),
        };
        let drain = PavedDrain::new(world, &surface)?;
        Ok(Self {
            sections,
            vertices,
            deck,
            drain: Mutex::new(drain),
        })
    }

    pub fn offset(col: usize) -> f32 {
        col as f32 * PITCH - APRON
    }

    pub fn columns(&self) -> usize {
        COLS
    }

    pub fn strip_id(&self, row: usize) -> SupportId {
        self.surface().strip_id(row)
    }

    pub fn triangles(row: usize, col: usize) -> [[usize; 3]; 2] {
        let a = row * COLS + col;
        [[a, a + COLS, a + 1], [a + 1, a + COLS, a + COLS + 1]]
    }

    fn surface(&self) -> Surf<'_> {
        Surf {
            sections: &self.sections,
            vertices: &self.vertices,
            deck: self.deck.clone(),
        }
    }

    pub fn raycast(&self, from: Vec3, to: Vec3) -> Option<RoadHit> {
        self.surface().raycast(from, to)
    }

    pub fn support_at(&self, point: Vec2) -> Option<RoadHit> {
        self.surface().support_at(point)
    }

    pub fn water_depth(&self, point: Vec2) -> f32 {
        self.drain
            .lock()
            .expect("Causeway water owner")
            .state
            .water_depth_at(point)
            .unwrap_or(0.0)
    }

    pub fn outfall_height_delta(&self, point: Vec2) -> f32 {
        let drain = self.drain.lock().expect("Causeway water owner");
        let weight = (1.0 - (point - OUTFALL).abs().max_element() / drain.grid.cell_size).max(0.0);
        weight * (drain.outfall_depth() - drain.initial_depth)
    }

    pub fn advance_drain(&self, dt: f64, rain_m_per_s: f64) -> Result<RainReceipt, String> {
        self.drain
            .lock()
            .expect("Causeway water owner")
            .step(dt, rain_m_per_s)
    }

    pub fn outlet_survey(&self) -> (RoadDrainOutlet, Vec2, [u32; 2]) {
        let drain = self.drain.lock().expect("Causeway water owner");
        (
            drain.state.outlets()[0].outlet,
            drain.grid.origin_xz,
            OUTFALL_CELL,
        )
    }
}

struct Surf<'a> {
    sections: &'a [Section],
    vertices: &'a [Vec3],
    deck: std::ops::Range<usize>,
}

impl Surf<'_> {
    fn strip_id(&self, row: usize) -> SupportId {
        if row < self.deck.start {
            SupportId::WestApproach
        } else if row < self.deck.end {
            SupportId::BridgeDeck
        } else {
            SupportId::EastApproach
        }
    }

    fn support_at(&self, point: Vec2) -> Option<RoadHit> {
        self.raycast(
            Vec3::new(point.x, 15.0, point.y),
            Vec3::new(point.x, -15.0, point.y),
        )
    }

    fn raycast(&self, from: Vec3, to: Vec3) -> Option<RoadHit> {
        if from.z.min(to.z) > -155.0 || from.z.max(to.z) < -207.0 {
            return None;
        }
        let lo = from.x.min(to.x);
        let hi = from.x.max(to.x);
        let start = self
            .sections
            .partition_point(|s| s.center.x < lo - APRON)
            .saturating_sub(1);
        let end = self
            .sections
            .partition_point(|s| s.center.x <= hi + APRON)
            .min(self.sections.len() - 1);
        let dir = to - from;
        let mut best: Option<RoadHit> = None;
        for row in start..end {
            for col in 0..COLS - 1 {
                let id = self.strip_id(row);
                if id == SupportId::BridgeDeck && Self::outside_deck(col) {
                    continue;
                }
                for indices in PavedCauseway::triangles(row, col) {
                    let [a, b, c] = indices.map(|i| self.vertices[i]);
                    if from.x.min(to.x) > a.x.max(b.x).max(c.x)
                        || from.x.max(to.x) < a.x.min(b.x).min(c.x)
                        || from.z.min(to.z) > a.z.max(b.z).max(c.z)
                        || from.z.max(to.z) < a.z.min(b.z).min(c.z)
                    {
                        continue;
                    }
                    let ab = b - a;
                    let ac = c - a;
                    let p = dir.cross(ac);
                    let det = ab.dot(p);
                    if det.abs() < 1e-7 {
                        continue;
                    }
                    let delta = from - a;
                    let u = delta.dot(p) / det;
                    let q = delta.cross(ab);
                    let v = dir.dot(q) / det;
                    let fraction = ac.dot(q) / det;
                    if u < -1e-5
                        || v < -1e-5
                        || u + v > 1.00001
                        || !(0.0..=1.0).contains(&fraction)
                        || best.is_some_and(|hit| fraction >= hit.fraction)
                    {
                        continue;
                    }
                    let [b_offset, c_offset, a_offset] = [indices[1], indices[2], indices[0]]
                        .map(|i| PavedCauseway::offset(i % COLS));
                    best = Some(RoadHit {
                        point: from + dir * fraction,
                        normal: ab.cross(ac).normalize_or_zero(),
                        fraction,
                        id,
                        offset: a_offset + u * (b_offset - a_offset) + v * (c_offset - a_offset),
                    });
                }
            }
        }
        best
    }

    fn outside_deck(col: usize) -> bool {
        PavedCauseway::offset(col) < -EDGE || PavedCauseway::offset(col + 1) > EDGE
    }
}

impl PavedDrain {
    fn new(world: &IslandWorld, surface: &Surf<'_>) -> Result<Self, String> {
        let origin = OUTFALL - Vec2::splat(2.0);
        let mut grid = ShallowWaterGrid::new(5, 5, 1.0, origin, 0.0);
        for z in 0..grid.height {
            for x in 0..grid.width {
                let p = origin + Vec2::new(x as f32, z as f32);
                let sample = world.sample_fluid(Vec3::new(p.x, 0.05, p.y), 1.0);
                let bed = world.terrain_height(p.x, p.y);
                grid.bed_height[z * grid.width + x] = bed;
                grid.water_depth[z * grid.width + x] = sample.depth;
            }
        }
        let bed = grid.effective_bed_height(2, 2);
        let initial_depth = grid.water_depth[2 * grid.width + 2];
        if initial_depth <= 0.1 {
            return Err("Fernbank bridge outfall must reach the wetted river mouth".into());
        }
        let state_origin = Vec2::new(-51.0, -204.0);
        let inlet = (0..9)
            .flat_map(|x| {
                (0..8).map(move |z| Vec2::new(4.25 + x as f32 * 0.5, -192.75 + z as f32 * 0.5))
            })
            .filter_map(|candidate| surface.support_at(candidate))
            .filter(|hit| hit.id == SupportId::BridgeDeck && hit.offset < -3.65)
            .min_by(|a, b| a.point.y.total_cmp(&b.point.y))
            .ok_or("the east abutment has no downhill scupper seat")?
            .point
            .xz();
        let outlet = RoadDrainOutlet {
            inlet_xz_m: inlet.to_array(),
            receiver_xyz_m: [OUTFALL.x, bed, OUTFALL.y],
        };
        let state = RoadSurfaceState::from_support_grid(
            state_origin,
            [132, 40],
            0.5,
            RoadMaterial::Asphalt,
            &[outlet],
            |point| {
                surface
                    .support_at(point)
                    .filter(|hit| hit.id == SupportId::BridgeDeck)
                    .map(|hit| hit.point.y)
            },
        )
        .map_err(|err| format!("paved outfall {OUTFALL_ID}: {err}"))?;
        Ok(Self {
            state,
            grid,
            initial_depth,
        })
    }

    fn outfall_depth(&self) -> f32 {
        let [x, z] = OUTFALL_CELL;
        self.grid.water_depth[z as usize * self.grid.width + x as usize]
    }

    fn step(&mut self, dt: f64, rate: f64) -> Result<RainReceipt, String> {
        let starting = self.state.stored_water_m3()
            + self.state.queued_outflow_m3()
            + f64::from(self.outfall_depth() - self.initial_depth);
        let rain = self
            .state
            .step_water(RoadRainStep {
                dt_s: dt,
                rain_m_per_s: rate,
                infiltration_m_per_s: 0.0,
                evaporation_m_per_s: 0.0,
            })
            .map_err(|err| err.to_string())?;
        let transfer = transfer_road_outlet_to_neptune(
            &mut self.state,
            0,
            &mut self.grid,
            OUTFALL_CELL,
            (self.initial_depth + 0.18).min(5.0),
        )?;
        let stored = self.state.stored_water_m3();
        let queued = self.state.queued_outflow_m3();
        let receiver = f64::from(self.outfall_depth() - self.initial_depth);
        Ok(RainReceipt {
            rainfall_m3: rain.rainfall_m3,
            accepted_m3: transfer.accepted_m3,
            stored_on_deck_m3: stored,
            queued_m3: queued,
            stored_at_outfall_m3: receiver,
            closure_error_m3: starting + rain.rainfall_m3 - stored - queued - receiver,
        })
    }
}
