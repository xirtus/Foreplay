// SPDX-License-Identifier: GPL-3.0-only

use std::collections::VecDeque;

use bevy_math::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};

// Compile the engine's kernel in isolation so the reference proof uses the
// same covariance and segment integration as Foreplay.
#[path = "../../../crates/foreplay-core/src/causal_field/gaussian.rs"]
#[allow(dead_code)]
mod gaussian;
use gaussian::GaussianKernel3;

const PAGE_SIZE_M: f32 = 16.0;
const SECONDS_PER_DAY: f64 = 86_400.0;
const MARK_CUTOFF: f32 = 0.012;
const MIN_STEP_M: f32 = 0.28;
const DUST_LIFETIME_S: f64 = 8.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Support {
    /// Authoritative road strip/deck or terrain support identity.
    pub id: u64,
    /// A changed pavement cook can invalidate deposited material.
    pub revision: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Surface {
    Asphalt,
    Concrete,
    Dirt,
    Gravel,
}

impl Surface {
    fn rubber_half_life_days(self) -> f64 {
        match self {
            Self::Asphalt => 14.0,
            Self::Concrete => 8.0,
            Self::Dirt | Self::Gravel => unreachable!("loose material has no rubber marks"),
        }
    }

    fn accepts_rubber(self) -> bool {
        matches!(self, Self::Asphalt | Self::Concrete)
    }

    fn dust_color(self) -> Vec3 {
        match self {
            Self::Dirt => Vec3::new(0.61, 0.40, 0.22),
            Self::Gravel => Vec3::new(0.57, 0.48, 0.34),
            _ => Vec3::ZERO,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub support: Support,
    pub surface: Surface,
    pub position: Vec3,
    pub normal: Vec3,
    pub velocity_mps: Vec3,
    pub load_n: f32,
    pub slip_work_j: f32,
    pub tire_width_m: f32,
    /// Water height above this particular wheel support, in metres.
    pub water_depth_m: f32,
    /// Evaluated causal footprint dust rate, in normalized units per second.
    pub causal_dust_rate: f32,
}

impl Contact {
    fn valid(self) -> bool {
        self.position.is_finite()
            && self.normal.is_normalized()
            && self.velocity_mps.is_finite()
            && self.load_n.is_finite()
            && self.load_n > 75.0
            && self.slip_work_j.is_finite()
            && self.slip_work_j >= 0.0
            && self.tire_width_m.is_finite()
            && (0.08..=0.8).contains(&self.tire_width_m)
            && self.water_depth_m.is_finite()
            && self.water_depth_m >= 0.0
            && self.causal_dust_rate.is_finite()
            && self.causal_dust_rate >= 0.0
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct Exposure {
    time_s: f64,
    rain_s: f64,
    passes: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Mark {
    center: Vec3,
    rotation: Quat,
    sigma: Vec3,
    optical_depth: f32,
    surface: Surface,
    deposited: Exposure,
}

impl Mark {
    fn remaining(&self, now: Exposure) -> f32 {
        let time = (now.time_s - self.deposited.time_s) / SECONDS_PER_DAY;
        let rain = (now.rain_s - self.deposited.rain_s) / (3.0 * 3_600.0);
        let traffic = (now.passes - self.deposited.passes) / 4_000.0;
        let half_lives = time / self.surface.rubber_half_life_days() + rain + traffic;
        self.optical_depth * (-half_lives.max(0.0)).exp2() as f32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct PageKey {
    support: Support,
    x: i32,
    z: i32,
}

impl PageKey {
    fn at(support: Support, point: Vec3) -> Self {
        Self {
            support,
            x: (point.x / PAGE_SIZE_M).floor() as i32,
            z: (point.z / PAGE_SIZE_M).floor() as i32,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct Page {
    key: PageKey,
    traffic_passes: f64,
    marks: Vec<Mark>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Budgets {
    pub pages: usize,
    pub marks_per_page: usize,
    pub dust_puffs: usize,
}

impl Default for Budgets {
    fn default() -> Self {
        Self {
            pages: 256,
            marks_per_page: 192,
            dust_puffs: 96,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Trail {
    anchor: Contact,
    work_j: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Wheel {
    trail: Option<Trail>,
    dust_support: Option<Support>,
    dust_credits: f32,
}

#[derive(Clone, Copy, Debug)]
struct Puff {
    born_s: f64,
    center: Vec3,
    kick: Vec3,
    wind: Vec3,
    color: Vec3,
    mass: f32,
}

impl Puff {
    fn volume(self, now_s: f64) -> Option<DustVolume> {
        let age = (now_s - self.born_s) as f32;
        let sigma = Vec3::new(0.22, 0.11, 0.34) + Vec3::new(0.38, 0.22, 0.56) * age;
        let center = self.center
            + self.kick * (1.0 - (-age * 1.7).exp())
            + (self.wind + Vec3::Y * 0.14) * age;
        let volume = (2.0 * std::f32::consts::PI).powf(1.5) * sigma.element_product();
        let peak_extinction = self.mass * (-age / 2.4).exp2() / volume;
        GaussianKernel3::new(center, sigma, Quat::IDENTITY).map(|kernel| DustVolume {
            center,
            radius_m: 4.0 * sigma.max_element(),
            kernel,
            peak_extinction,
            color: self.color,
        })
    }
}

/// Reference owner for a single contact stream of four wheels.
pub struct Effects {
    budgets: Budgets,
    now: Exposure,
    pages: Vec<Page>,
    wheels: [Wheel; 4],
    dust: VecDeque<Puff>,
}

#[derive(Serialize, Deserialize)]
struct SavedMap {
    version: u32,
    time_s: f64,
    rain_s: f64,
    pages: Vec<Page>,
}

impl Effects {
    pub fn new(budgets: Budgets) -> Self {
        Self {
            budgets,
            now: Exposure::default(),
            pages: Vec::new(),
            wheels: [Wheel::default(); 4],
            dust: VecDeque::new(),
        }
    }

    /// Advance the world clock once per simulation tick. Rain is a normalized
    /// wash dose, accumulated in effective seconds at full rainfall.
    pub fn advance(&mut self, seconds: f64, rain: f64) {
        if !seconds.is_finite() || seconds < 0.0 || !rain.is_finite() {
            return;
        }
        self.now.time_s += seconds;
        self.now.rain_s += seconds * rain.clamp(0.0, 1.0);
        self.dust
            .retain(|puff| self.now.time_s - puff.born_s < DUST_LIFETIME_S);
    }

    /// Apply accumulated traffic to the addressed support page. A host can
    /// count wheel crossings or use a road density schedule at coarse cadence.
    pub fn add_traffic(&mut self, support: Support, position: Vec3, passes: u32) {
        let key = PageKey::at(support, position);
        if let Some(page) = self.pages.iter_mut().find(|page| page.key == key) {
            page.traffic_passes += f64::from(passes);
        }
    }

    pub fn deposit(&mut self, wheel: usize, hit: Option<Contact>, dt_s: f32, wind: Vec3) {
        if wheel >= self.wheels.len() || !dt_s.is_finite() || dt_s <= 0.0 || dt_s > 0.1 {
            return;
        }
        let Some(hit) = hit.filter(|hit| hit.valid()) else {
            self.wheels[wheel] = Wheel::default();
            return;
        };
        self.deposit_rubber(wheel, hit, dt_s);
        self.emit_dust(wheel, hit, dt_s, wind);
    }

    fn deposit_rubber(&mut self, wheel: usize, hit: Contact, dt_s: f32) {
        // Wet pavement suppresses transferred rubber. The sampled film can
        // later wet a completed mark without erasing it immediately.
        if !hit.surface.accepts_rubber()
            || hit.water_depth_m >= 0.004
            || hit.slip_work_j <= 120.0 * dt_s
        {
            self.wheels[wheel].trail = None;
            return;
        }
        let Some(trail) = &mut self.wheels[wheel].trail else {
            self.wheels[wheel].trail = Some(Trail {
                anchor: hit,
                work_j: 0.0,
            });
            return;
        };
        let delta = hit.position - trail.anchor.position;
        let distance = delta.length();
        if trail.anchor.support != hit.support
            || trail.anchor.surface != hit.surface
            || trail.anchor.normal.dot(hit.normal) < 0.90
            || distance > 4.0
        {
            *trail = Trail {
                anchor: hit,
                work_j: 0.0,
            };
            return;
        }
        trail.work_j += hit.slip_work_j;
        if distance < MIN_STEP_M {
            return;
        }
        let start = trail.anchor;
        let work_per_meter = trail.work_j / distance;
        *trail = Trail {
            anchor: hit,
            work_j: 0.0,
        };

        let normal = (start.normal + hit.normal).normalize();
        let tangent = (delta - normal * delta.dot(normal)).normalize_or_zero();
        if tangent == Vec3::ZERO {
            return;
        }
        let lateral = normal.cross(tangent);
        let rotation = Quat::from_mat3(&Mat3::from_cols(lateral, normal, tangent)).normalize();
        let softness = (1.0 - hit.water_depth_m / 0.004).powi(2);
        let optical_depth = (work_per_meter / 2_400.0).clamp(0.0, 1.1) * softness;
        if optical_depth <= MARK_CUTOFF {
            return;
        }
        let center = start.position.lerp(hit.position, 0.5);
        let sigma = Vec3::new(hit.tire_width_m / 4.2, 0.025, 0.60 * distance);
        self.push_mark(
            PageKey::at(hit.support, center),
            Mark {
                center,
                rotation,
                sigma,
                optical_depth,
                surface: hit.surface,
                deposited: self.now,
            },
        );
    }

    fn push_mark(&mut self, key: PageKey, mut mark: Mark) {
        if self.budgets.pages == 0 || self.budgets.marks_per_page == 0 {
            return;
        }
        let index = if let Some(index) = self.pages.iter().position(|page| page.key == key) {
            index
        } else {
            if self.pages.len() == self.budgets.pages {
                let index = self
                    .pages
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        self.page_strength(a).total_cmp(&self.page_strength(b))
                    })
                    .map(|(index, _)| index)
                    .expect("full page budget");
                self.pages.swap_remove(index);
            }
            self.pages.push(Page {
                key,
                traffic_passes: 0.0,
                marks: Vec::new(),
            });
            self.pages.len() - 1
        };
        let page = &mut self.pages[index];
        let now = Exposure {
            passes: page.traffic_passes,
            ..self.now
        };
        page.marks.retain(|mark| mark.remaining(now) > MARK_CUTOFF);
        if page.marks.len() == self.budgets.marks_per_page {
            let (index, faintest) = page
                .marks
                .iter()
                .enumerate()
                .map(|(i, mark)| (i, mark.remaining(now)))
                .min_by(|(_, a), (_, b)| a.total_cmp(b))
                .expect("full mark budget");
            if mark.optical_depth < faintest {
                return;
            }
            page.marks.swap_remove(index);
        }
        mark.deposited = now;
        page.marks.push(mark);
    }

    fn page_strength(&self, page: &Page) -> f32 {
        let now = Exposure {
            passes: page.traffic_passes,
            ..self.now
        };
        page.marks
            .iter()
            .map(|mark| mark.remaining(now))
            .fold(0.0, f32::max)
    }

    fn emit_dust(&mut self, wheel: usize, hit: Contact, dt_s: f32, wind: Vec3) {
        let state = &mut self.wheels[wheel];
        if hit.surface.accepts_rubber()
            || hit.water_depth_m >= 0.002
            || hit.causal_dust_rate == 0.0
            || hit.velocity_mps.length_squared() < 1.0
            || self.budgets.dust_puffs == 0
        {
            state.dust_support = None;
            state.dust_credits = 0.0;
            return;
        }
        if state.dust_support != Some(hit.support) {
            state.dust_support = Some(hit.support);
            state.dust_credits = 0.0;
        }
        let moisture = (1.0 - hit.water_depth_m / 0.002).powi(2);
        let motion = ((hit.velocity_mps.length() - 1.0) / 9.0).clamp(0.0, 1.0);
        state.dust_credits += dt_s * hit.causal_dust_rate.min(12.0) * moisture * motion;
        // The prototype batches emission to bound per-wheel object creation.
        if state.dust_credits >= 0.055 {
            if self.dust.len() == self.budgets.dust_puffs {
                self.dust.pop_front();
            }
            self.dust.push_back(Puff {
                born_s: self.now.time_s,
                center: hit.position + hit.normal * 0.18,
                kick: -hit.velocity_mps.clamp_length_max(18.0) * 0.035 + hit.normal * 0.21,
                wind: if wind.is_finite() {
                    wind.clamp_length_max(18.0)
                } else {
                    Vec3::ZERO
                },
                color: hit.surface.dust_color(),
                mass: state.dust_credits * 2.0,
            });
            state.dust_credits = 0.0;
        }
    }

    pub fn capture_marks(&self) -> Vec<MarkSplat> {
        self.pages
            .iter()
            .flat_map(|page| {
                let now = Exposure {
                    passes: page.traffic_passes,
                    ..self.now
                };
                page.marks.iter().filter_map(move |mark| {
                    let optical_depth = mark.remaining(now);
                    (optical_depth > MARK_CUTOFF)
                        .then(|| {
                            GaussianKernel3::new(mark.center, mark.sigma, mark.rotation).map(
                                |kernel| MarkSplat {
                                    support: page.key.support,
                                    center: mark.center,
                                    radius_m: 3.0 * mark.sigma.max_element(),
                                    kernel,
                                    optical_depth,
                                },
                            )
                        })
                        .flatten()
                })
            })
            .collect()
    }

    pub fn capture_dust(&self) -> Vec<DustVolume> {
        self.dust
            .iter()
            .filter_map(|puff| puff.volume(self.now.time_s))
            .collect()
    }

    pub fn save(&self, output: impl std::io::Write) -> serde_json::Result<()> {
        #[derive(Serialize)]
        struct MapRef<'a> {
            version: u32,
            time_s: f64,
            rain_s: f64,
            pages: &'a [Page],
        }
        serde_json::to_writer(
            output,
            &MapRef {
                version: 1,
                time_s: self.now.time_s,
                rain_s: self.now.rain_s,
                pages: &self.pages,
            },
        )
    }

    /// Optionally filter obsolete supports by checking the current map cook.
    pub fn load(
        input: impl std::io::Read,
        budgets: Budgets,
        support_exists: impl Fn(Support) -> bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let saved: SavedMap = serde_json::from_reader(input)?;
        if saved.version != 1
            || !saved.time_s.is_finite()
            || !saved.rain_s.is_finite()
            || saved.time_s < 0.0
            || !(0.0..=saved.time_s).contains(&saved.rain_s)
        {
            return Err("unsupported road effects save".into());
        }
        let mut effects = Self::new(budgets);
        effects.now = Exposure {
            time_s: saved.time_s,
            rain_s: saved.rain_s,
            passes: 0.0,
        };
        for mut page in saved
            .pages
            .into_iter()
            .filter(|page| support_exists(page.key.support))
        {
            if effects.pages.len() == budgets.pages {
                break;
            }
            if !page.traffic_passes.is_finite()
                || page.traffic_passes < 0.0
                || effects
                    .pages
                    .iter()
                    .any(|previous| previous.key == page.key)
            {
                continue;
            }
            let now = Exposure {
                passes: page.traffic_passes,
                ..effects.now
            };
            page.marks.retain(|mark| {
                mark.surface.accepts_rubber()
                    && (0.0..=now.passes).contains(&mark.deposited.passes)
                    && (0.0..=now.time_s).contains(&mark.deposited.time_s)
                    && (0.0..=now.rain_s).contains(&mark.deposited.rain_s)
                    && (MARK_CUTOFF..=1.1).contains(&mark.optical_depth)
                    && GaussianKernel3::new(mark.center, mark.sigma, mark.rotation).is_some()
                    && PageKey::at(page.key.support, mark.center) == page.key
                    && mark.remaining(now) > MARK_CUTOFF
            });
            page.marks.truncate(budgets.marks_per_page);
            if !page.marks.is_empty() {
                effects.pages.push(page);
            }
        }
        Ok(effects)
    }
}

pub struct MarkSplat {
    pub support: Support,
    center: Vec3,
    radius_m: f32,
    kernel: GaussianKernel3,
    optical_depth: f32,
}

impl MarkSplat {
    pub fn optical_depth(&self, support: Support, world_position: Vec3) -> f32 {
        if support != self.support
            || world_position.distance_squared(self.center) > self.radius_m.powi(2)
        {
            return 0.0;
        }
        let weight = self
            .kernel
            .weight_within_three_sigma(world_position)
            .unwrap_or(0.0) as f32;
        self.optical_depth * weight
    }
}

pub struct DustVolume {
    pub center: Vec3,
    radius_m: f32,
    kernel: GaussianKernel3,
    peak_extinction: f32,
    pub color: Vec3,
}

impl DustVolume {
    pub fn optical_depth(&self, eye: Vec3, visible_end: Vec3) -> f32 {
        let ray = visible_end - eye;
        let ray_length_squared = ray.length_squared();
        if ray_length_squared == 0.0 {
            return 0.0;
        }
        let near = ((self.center - eye).dot(ray) / ray_length_squared).clamp(0.0, 1.0);
        if (eye + near * ray).distance_squared(self.center) > self.radius_m.powi(2) {
            return 0.0;
        }
        self.peak_extinction
            * self
                .kernel
                .segment_integral(eye, visible_end)
                .unwrap_or(0.0) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DECK: Support = Support {
        id: 21,
        revision: 1,
    };
    const ROAD_BELOW: Support = Support {
        id: 22,
        revision: 1,
    };

    fn hit(support: Support, surface: Surface, point: Vec3, film_m: f32) -> Contact {
        Contact {
            support,
            surface,
            position: point,
            normal: Vec3::Y,
            velocity_mps: Vec3::Z * 14.0,
            load_n: 4_000.0,
            slip_work_j: 160.0,
            tire_width_m: 0.23,
            water_depth_m: film_m,
            causal_dust_rate: 1.5,
        }
    }

    fn run_line(effects: &mut Effects, surface: Surface, film_m: f32) {
        for index in 0..49 {
            effects.advance(1.0 / 60.0, 0.0);
            let contact = hit(
                DECK,
                surface,
                Vec3::new(0.0, 3.0, index as f32 * 0.23),
                film_m,
            );
            effects.deposit(0, Some(contact), 1.0 / 60.0, Vec3::X);
        }
    }

    fn mean_peak(effects: &Effects) -> f32 {
        let marks = effects.capture_marks();
        marks.iter().map(|mark| mark.optical_depth).sum::<f32>() / marks.len() as f32
    }

    #[test]
    fn contact_loss_and_support_changes_stop_strokes() {
        let mut fx = Effects::new(Budgets::default());
        let deck = hit(DECK, Surface::Asphalt, Vec3::Y * 3.0, 0.0);
        let lower = hit(ROAD_BELOW, Surface::Asphalt, Vec3::Z, 0.0);
        fx.deposit(0, Some(deck), 0.016, Vec3::ZERO);
        fx.deposit(0, Some(lower), 0.016, Vec3::ZERO);
        assert!(fx.capture_marks().is_empty());
        fx.deposit(
            0,
            Some(Contact {
                position: deck.position + Vec3::Z * 0.5,
                ..deck
            }),
            0.016,
            Vec3::ZERO,
        );
        assert!(fx.capture_marks().is_empty());
        fx.deposit(0, None, 0.016, Vec3::ZERO);
        fx.deposit(0, Some(deck), 0.016, Vec3::ZERO);
        assert!(fx.capture_marks().is_empty());
    }

    #[test]
    fn bridge_marks_cannot_project_to_road_or_new_revision() {
        let mut fx = Effects::new(Budgets::default());
        run_line(&mut fx, Surface::Asphalt, 0.0);
        let marks = fx.capture_marks();
        let splat = marks.first().expect("must write loaded deck");
        assert!(splat.optical_depth(DECK, splat.center) > 0.1);
        assert_eq!(splat.optical_depth(ROAD_BELOW, splat.center), 0.0);
        assert_eq!(
            splat.optical_depth(
                Support {
                    revision: 2,
                    ..DECK
                },
                splat.center
            ),
            0.0
        );
        assert_eq!(splat.optical_depth(DECK, splat.center.with_y(0.0)), 0.0);
    }

    #[test]
    fn marks_persist_and_rain_traffic_dose_decay_independently() {
        let mut fx = Effects::new(Budgets::default());
        run_line(&mut fx, Surface::Asphalt, 0.0);
        let fresh = mean_peak(&fx);
        fx.advance(7.0 * SECONDS_PER_DAY, 0.0);
        assert!((mean_peak(&fx) / fresh - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
        fx.advance(3.0 * 3_600.0, 1.0);
        let after_rain = mean_peak(&fx);
        assert!((after_rain / fresh - 0.351).abs() < 0.005);
        fx.add_traffic(DECK, Vec3::ZERO, 4_000);
        assert!((mean_peak(&fx) / after_rain - 0.5).abs() < 1e-5);
    }

    #[test]
    fn water_suppresses_both_deposits_and_loose_surface_dust() {
        let mut dry = Effects::new(Budgets::default());
        let mut damp = Effects::new(Budgets::default());
        let mut flooded = Effects::new(Budgets::default());
        for (fx, film) in [(&mut dry, 0.0), (&mut damp, 0.0008), (&mut flooded, 0.005)] {
            run_line(fx, Surface::Asphalt, film);
            run_line(fx, Surface::Gravel, film);
        }
        assert!(!dry.capture_marks().is_empty());
        assert!(mean_peak(&damp) < mean_peak(&dry));
        assert!(flooded.capture_marks().is_empty());
        assert!(!dry.capture_dust().is_empty());
        assert!(damp.capture_dust().len() < dry.capture_dust().len());
        assert!(flooded.capture_dust().is_empty());
        let puff = &dry.capture_dust()[0];
        let eye = puff.center - Vec3::Z * 2.0;
        assert!(
            puff.optical_depth(eye, puff.center + Vec3::Z * 2.0)
                > puff.optical_depth(eye, eye + Vec3::Z * 0.1)
        );
        dry.advance(8.0, 0.0);
        assert!(dry.capture_dust().is_empty());
        assert!(!dry.capture_marks().is_empty());
    }

    #[test]
    fn reload_preserves_only_matching_permanent_supports() {
        let mut fx = Effects::new(Budgets::default());
        run_line(&mut fx, Surface::Asphalt, 0.0);
        run_line(&mut fx, Surface::Dirt, 0.0);
        fx.advance(1_000.0, 0.25);
        fx.add_traffic(DECK, Vec3::ZERO, 250);
        let mut bytes = Vec::new();
        fx.save(&mut bytes).unwrap();
        let loaded = Effects::load(bytes.as_slice(), Budgets::default(), |support| {
            support == DECK
        })
        .unwrap();
        assert_eq!(mean_peak(&loaded), mean_peak(&fx));
        assert!(loaded.capture_dust().is_empty());
        let recooked = Effects::load(bytes.as_slice(), Budgets::default(), |support| {
            support.revision == 2
        })
        .unwrap();
        assert!(recooked.capture_marks().is_empty());
    }

    #[test]
    fn storage_is_bounded_by_page_and_transient_budgets() {
        let budgets = Budgets {
            pages: 2,
            marks_per_page: 3,
            dust_puffs: 2,
        };
        let mut fx = Effects::new(budgets);
        for page in 0..10 {
            let support = Support { id: page, ..DECK };
            for step in 0..12 {
                let pos = Vec3::new(page as f32 * PAGE_SIZE_M, 0.0, step as f32 * 0.45);
                fx.deposit(
                    0,
                    Some(hit(support, Surface::Asphalt, pos, 0.0)),
                    0.016,
                    Vec3::ZERO,
                );
            }
        }
        run_line(&mut fx, Surface::Dirt, 0.0);
        assert_eq!(fx.pages.len(), 2);
        assert!(fx.pages.iter().all(|page| page.marks.len() <= 3));
        assert_eq!(fx.dust.len(), 2);
        let mut bytes = Vec::new();
        fx.save(&mut bytes).unwrap();
        let loaded = Effects::load(
            bytes.as_slice(),
            Budgets {
                pages: 1,
                marks_per_page: 1,
                dust_puffs: 1,
            },
            |_| true,
        )
        .unwrap();
        assert_eq!(loaded.pages.len(), 1);
        assert_eq!(loaded.capture_marks().len(), 1);
    }
}
