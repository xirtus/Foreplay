//! Terrain-shaped seasonal snow with one ledger for snow, crust and liquid.

use base64::{Engine as _, engine::general_purpose::STANDARD};
use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::{error::Error, fmt};

const MIN_DENSITY: f32 = 65.0;
const MAX_DENSITY: f32 = 620.0;
const CRUST_DENSITY: f32 = 820.0;
const MAX_CELLS: usize = 262_144;
const MAX_CELL_MASS: f32 = 20_000.0;
const SAVE_VERSION: u8 = 1;
const SAVE_BYTES_PER_CELL: usize = 19;
const DENSITY_ORIGIN_BITS: u32 = MIN_DENSITY.to_bits();
// Nonnegative mass omits the sign, and the density bit interval fits in 25
// bits. The remaining channels retain their original floating-point bits.
const SAVE_CHANNEL_BITS: [usize; 5] = [31, 25, 31, 31, 32];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Season {
    Spring,
    #[default]
    Summer,
    Autumn,
    Winter,
}

impl Season {
    pub const fn next(self) -> Self {
        match self {
            Self::Spring => Self::Summer,
            Self::Summer => Self::Autumn,
            Self::Autumn => Self::Winter,
            Self::Winter => Self::Spring,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Spring => "Spring",
            Self::Summer => "Summer",
            Self::Autumn => "Autumn",
            Self::Winter => "Winter",
        }
    }

    pub const fn climate(self) -> SeasonalClimate {
        match self {
            Self::Spring => SeasonalClimate {
                air_temperature_c: 6.0,
                precipitation_kg_m2_s: 0.0006,
                wind_mps: Vec2::new(2.4, -0.9),
                sunlight: 0.58,
                vegetation_dormancy: 0.30,
            },
            Self::Summer => SeasonalClimate {
                air_temperature_c: 20.0,
                precipitation_kg_m2_s: 0.0,
                wind_mps: Vec2::new(1.1, -0.5),
                sunlight: 0.82,
                vegetation_dormancy: 0.0,
            },
            Self::Autumn => SeasonalClimate {
                air_temperature_c: 8.0,
                precipitation_kg_m2_s: 0.0009,
                wind_mps: Vec2::new(3.3, -1.6),
                sunlight: 0.46,
                vegetation_dormancy: 0.62,
            },
            Self::Winter => SeasonalClimate {
                air_temperature_c: -5.6,
                precipitation_kg_m2_s: 0.00035,
                wind_mps: Vec2::new(4.4, -1.8),
                sunlight: 0.32,
                vegetation_dormancy: 1.0,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeasonalClimate {
    pub air_temperature_c: f32,
    pub precipitation_kg_m2_s: f32,
    pub wind_mps: Vec2,
    pub sunlight: f32,
    pub vegetation_dormancy: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeasonalTerrain {
    /// Elevation of the existing terrain, in metres.
    pub bed_height_m: f32,
    /// Shelter from moving air and direct sun, from zero to one.
    pub shelter: f32,
    /// Extent to which the surface is solid exposed mineral.
    pub rockiness: f32,
    /// Local ability to retain snow, from zero to one.
    pub retention: f32,
}

impl Default for SeasonalTerrain {
    fn default() -> Self {
        Self {
            bed_height_m: 0.0,
            shelter: 0.0,
            rockiness: 0.0,
            retention: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SeasonalSurface {
    #[default]
    BareGround,
    Powder,
    PackedSnow,
    WetSnow,
    Slush,
    Crust,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeasonalSample {
    pub bed_height_m: f32,
    /// Height of undisturbed support, prior to contact penetration.
    pub surface_height_m: f32,
    pub snow_depth_m: f32,
    pub crust_depth_m: f32,
    pub solid_water_kg_m2: f32,
    pub liquid_water_kg_m2: f32,
    /// Retained liquid fraction by water-equivalent mass, from zero to one.
    pub liquid_fraction: f32,
    pub density_kg_m3: f32,
    pub compaction: f32,
    pub temperature_c: f32,
    pub cover: f32,
    pub surface: SeasonalSurface,
    pub normal: Vec3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SeasonalContactKind {
    #[default]
    Boot,
    Slide,
    Ski,
    Skate,
    Wheel,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeasonalContact {
    pub kind: SeasonalContactKind,
    pub load_n: f32,
    pub area_m2: f32,
    pub speed_mps: f32,
    pub slip_work_j: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SeasonalContactResponse {
    pub bed_height_m: f32,
    pub surface_height_m: f32,
    pub support_height_m: f32,
    pub penetration_m: f32,
    pub pressure_pa: f32,
    pub grip: f32,
    pub drag: f32,
    pub spray: f32,
    pub crust_failed: bool,
}

/// Authored material values for a seasonal snow column. Liquid and solid
/// occupy the same projected area, with each mass recorded separately.
#[derive(Clone, Copy, Debug)]
pub struct SnowColumn {
    pub powder_depth_m: f32,
    pub powder_density_kg_m3: f32,
    pub crust_depth_m: f32,
    pub liquid_kg_m2: f32,
    pub temperature_c: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WeatherLedger {
    pub mass_before_kg: f64,
    pub mass_after_kg: f64,
    pub snowfall_kg: f64,
    pub rainfall_kg: f64,
    pub drifted_kg: f64,
    pub melt_kg: f64,
    pub refrozen_kg: f64,
    #[serde(default)]
    pub evaporated_kg: f64,
    #[serde(default)]
    pub runoff_kg: f64,
}

impl WeatherLedger {
    pub fn residual_kg(self) -> f64 {
        self.mass_after_kg - self.mass_before_kg - self.snowfall_kg - self.rainfall_kg
            + self.evaporated_kg
            + self.runoff_kg
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeasonalError {
    InvalidGrid,
    InvalidTerrain,
    InvalidCheckpoint,
}

impl fmt::Display for SeasonalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidGrid => "invalid seasonal snow grid",
            Self::InvalidTerrain => "invalid seasonal snow terrain",
            Self::InvalidCheckpoint => "seasonal checkpoint does not match the authored snow grid",
        })
    }
}

impl Error for SeasonalError {}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SeasonalCheckpoint {
    version: u8,
    origin: [f32; 2],
    dimensions: [usize; 2],
    cell_size_m: f32,
    season: Season,
    runoff_cursor: usize,
    /// Packed lossless rows in the order of the authoritative grid.
    cells: String,
}

#[derive(Clone, Copy, Debug, Default)]
struct Cell {
    snow: f32,
    density: f32,
    crust: f32,
    liquid: f32,
    temperature: f32,
}

impl Cell {
    fn encode(self) -> [u8; SAVE_BYTES_PER_CELL] {
        let channels = [
            self.snow.to_bits() & 0x7fff_ffff,
            self.density.to_bits() - DENSITY_ORIGIN_BITS,
            self.crust.to_bits() & 0x7fff_ffff,
            self.liquid.to_bits() & 0x7fff_ffff,
            self.temperature.to_bits(),
        ];
        let mut row = [0; SAVE_BYTES_PER_CELL];
        let mut bit = 0;
        for (channel, width) in channels.into_iter().zip(SAVE_CHANNEL_BITS) {
            let mut used = 0;
            while used < width {
                let offset = bit % 8;
                let count = (8 - offset).min(width - used);
                let mask = (1 << count) - 1;
                row[bit / 8] |= (((channel >> used) & mask) as u8) << offset;
                bit += count;
                used += count;
            }
        }
        row
    }

    fn decode(row: &[u8]) -> Self {
        let mut channels = [0_u32; 5];
        let mut bit = 0;
        for (channel, width) in channels.iter_mut().zip(SAVE_CHANNEL_BITS) {
            let mut used = 0;
            while used < width {
                let offset = bit % 8;
                let count = (8 - offset).min(width - used);
                let mask = ((1_u16 << count) - 1) as u8;
                *channel |= u32::from((row[bit / 8] >> offset) & mask) << used;
                bit += count;
                used += count;
            }
        }
        let [snow, density, crust, liquid, temperature] = channels;
        Self {
            snow: f32::from_bits(snow),
            density: f32::from_bits(density + DENSITY_ORIGIN_BITS),
            crust: f32::from_bits(crust),
            liquid: f32::from_bits(liquid),
            temperature: f32::from_bits(temperature),
        }
    }

    fn valid(self) -> bool {
        [self.snow, self.crust, self.liquid]
            .into_iter()
            .all(|mass| (0.0..=MAX_CELL_MASS).contains(&mass))
            && (MIN_DENSITY..=MAX_DENSITY).contains(&self.density)
            && (-100.0..=100.0).contains(&self.temperature)
    }

    fn add_powder(&mut self, mass: f32, density: f32) -> f32 {
        let added = mass.min(MAX_CELL_MASS - self.snow).max(0.0);
        if added > 0.0 {
            let volume = self.snow / self.density + added / density;
            self.snow += added;
            self.density = (self.snow / volume).clamp(MIN_DENSITY, MAX_DENSITY);
        }
        added
    }

    fn compactness(self) -> f32 {
        ((self.density - 95.0) / (MAX_DENSITY - 95.0)).clamp(0.0, 1.0)
    }

    fn free_liquid(self) -> f32 {
        // Wet pore space retains the first few percent of the remaining pack.
        (self.liquid - self.snow * (0.036 - 0.016 * self.compactness())).max(0.0)
    }
}

#[derive(Clone, Copy, Debug)]
struct Site {
    bed: f32,
    slope: Vec2,
    exposure: f32,
    shelter: f32,
    stone: f32,
    retention: f32,
    drift: f32,
}

#[derive(Clone, Debug)]
pub struct SeasonalSnowpack {
    origin: Vec2,
    dimensions: [usize; 2],
    pitch: f32,
    season: Season,
    site: Vec<Site>,
    cells: Vec<Cell>,
    runoff_cursor: usize,
    drift_delta: Vec<[f32; 2]>,
}

impl SeasonalSnowpack {
    pub fn from_bed(
        origin: Vec2,
        dimensions: [usize; 2],
        cell_size_m: f32,
        season: Season,
        bed: impl Fn(Vec2) -> f32,
    ) -> Result<Self, SeasonalError> {
        Self::from_terrain(origin, dimensions, cell_size_m, season, |point| {
            SeasonalTerrain {
                bed_height_m: bed(point),
                ..SeasonalTerrain::default()
            }
        })
    }

    pub fn from_terrain(
        origin: Vec2,
        dimensions: [usize; 2],
        cell_size_m: f32,
        season: Season,
        terrain: impl Fn(Vec2) -> SeasonalTerrain,
    ) -> Result<Self, SeasonalError> {
        let [width, height] = dimensions;
        let len = width
            .checked_mul(height)
            .filter(|len| *len <= MAX_CELLS)
            .ok_or(SeasonalError::InvalidGrid)?;
        if width < 2 || height < 2 || !(0.1..=64.0).contains(&cell_size_m) || !origin.is_finite() {
            return Err(SeasonalError::InvalidGrid);
        }
        let position = |x: usize, z: usize| origin + Vec2::new(x as f32, z as f32) * cell_size_m;
        let mut input = Vec::with_capacity(len);
        for z in 0..height {
            for x in 0..width {
                let sample = terrain(position(x, z));
                if !sample.bed_height_m.is_finite()
                    || ![sample.shelter, sample.rockiness, sample.retention]
                        .into_iter()
                        .all(f32::is_finite)
                {
                    return Err(SeasonalError::InvalidTerrain);
                }
                input.push(sample);
            }
        }
        let at = |x, z| input[z * width + x];
        let mut site = Vec::with_capacity(len);
        let prevailing = Season::Winter.climate().wind_mps.normalize();
        for z in 0..height {
            for x in 0..width {
                let current = at(x, z);
                let point = position(x, z);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(width - 1);
                let z0 = z.saturating_sub(1);
                let z1 = (z + 1).min(height - 1);
                let west = at(x0, z).bed_height_m;
                let east = at(x1, z).bed_height_m;
                let north = at(x, z0).bed_height_m;
                let south = at(x, z1).bed_height_m;
                let slope = Vec2::new(
                    (east - west) / ((x1 - x0) as f32 * cell_size_m),
                    (south - north) / ((z1 - z0) as f32 * cell_size_m),
                );
                let depression =
                    ((west + east + north + south) * 0.25 - current.bed_height_m) / cell_size_m;
                let lee = (-slope.dot(prevailing) * 0.72 + 0.8 * depression).clamp(-1.0, 1.0);
                let shelter = (current.shelter.clamp(0.0, 1.0)
                    + 0.56 * depression.max(0.0)
                    + 0.31 * lee.max(0.0))
                .clamp(0.0, 1.0);
                let exposure =
                    (0.83 + 0.45 * slope.dot(prevailing) - 0.80 * shelter).clamp(0.0, 1.0);
                let stone = current.rockiness.clamp(0.0, 1.0);
                let incline = (1.0 + slope.length_squared()).sqrt().recip();
                let pockets =
                    (0.76 + 0.22 * value_noise(point * 0.18) + 0.31 * value_noise(point * 0.061))
                        .clamp(0.16, 1.35);
                let edge_cells = x.min(width - 1 - x).min(z.min(height - 1 - z));
                let feather = smooth(0.0, 3.0, edge_cells as f32);
                let retention = feather
                    * current.retention.clamp(0.0, 1.0)
                    * smooth(0.42, 0.84, incline)
                    * (1.0 - stone * (0.71 - shelter * 0.42));
                site.push(Site {
                    bed: current.bed_height_m,
                    slope,
                    exposure,
                    shelter,
                    stone,
                    retention,
                    drift: pockets
                        * (0.83 + 0.39 * shelter + 0.55 * lee.max(0.0)
                            - 0.29 * lee.abs() * exposure),
                });
            }
        }
        let mut pack = Self {
            origin,
            dimensions,
            pitch: cell_size_m,
            season,
            site,
            cells: vec![
                Cell {
                    density: 150.0,
                    temperature: season.climate().air_temperature_c,
                    ..Cell::default()
                };
                len
            ],
            runoff_cursor: 0,
            drift_delta: vec![[0.0; 2]; len],
        };
        pack.preview_season(season);
        Ok(pack)
    }

    pub fn season(&self) -> Season {
        self.season
    }

    pub fn dimensions(&self) -> [usize; 2] {
        self.dimensions
    }

    pub fn cell_size_m(&self) -> f32 {
        self.pitch
    }

    pub fn origin(&self) -> Vec2 {
        self.origin
    }

    pub fn set_season(&mut self, season: Season) {
        self.season = season;
    }

    /// Accelerated climate exposure for a season selector. Existing excess
    /// solid water becomes locally retained liquid until a provider accepts it.
    pub fn preview_season(&mut self, season: Season) -> WeatherLedger {
        self.season = season;
        let climate = season.climate();
        let mass_before_kg = self.mass_kg();
        let area = self.area();
        let mut ledger = WeatherLedger {
            mass_before_kg,
            ..Default::default()
        };
        for (site, cell) in self.site.iter().zip(&mut self.cells) {
            let (target, density) = match season {
                Season::Winter => (
                    43.0 * site.drift * site.retention,
                    110.0 + 105.0 * site.exposure,
                ),
                Season::Spring => (
                    9.5 * site.drift * site.retention * smooth(0.24, 0.78, site.shelter),
                    340.0,
                ),
                Season::Autumn => (
                    0.75 * site.retention * smooth(0.62, 0.96, site.shelter),
                    230.0,
                ),
                Season::Summer => (0.0, 150.0),
            };
            if target > cell.snow {
                ledger.snowfall_kg +=
                    area * f64::from(cell.add_powder(target - cell.snow, density));
            } else {
                let melt = (cell.snow - target).min(MAX_CELL_MASS - cell.liquid);
                cell.snow -= melt;
                cell.liquid += melt;
                ledger.melt_kg += area * f64::from(melt);
            }
            if season != Season::Winter {
                let melt = cell.crust.min(MAX_CELL_MASS - cell.liquid);
                cell.crust -= melt;
                cell.liquid += melt;
                ledger.melt_kg += area * f64::from(melt);
            }
            if cell.snow > 0.0 {
                cell.density = density;
            }
            cell.temperature = local_temperature(*site, climate);
        }
        ledger.mass_after_kg = self.mass_kg();
        ledger
    }

    pub fn step_weather(&mut self, dt_s: f32) -> WeatherLedger {
        self.step_forcing(dt_s, self.season.climate())
    }

    pub fn step_forcing(&mut self, dt_s: f32, climate: SeasonalClimate) -> WeatherLedger {
        let before = self.mass_kg();
        let mut ledger = WeatherLedger {
            mass_before_kg: before,
            mass_after_kg: before,
            ..Default::default()
        };
        if !(0.0..=600.0).contains(&dt_s)
            || dt_s == 0.0
            || !(-80.0..=80.0).contains(&climate.air_temperature_c)
            || !(0.0..=10.0).contains(&climate.precipitation_kg_m2_s)
            || !(0.0..=1.0).contains(&climate.sunlight)
            || !climate.wind_mps.is_finite()
        {
            return ledger;
        }
        let area = self.area();
        let precip = dt_s * climate.precipitation_kg_m2_s;
        let thermal_alpha = 1.0 - (-dt_s / 9.0).exp();
        for (site, cell) in self.site.iter().zip(&mut self.cells) {
            cell.temperature +=
                (local_temperature(*site, climate) - cell.temperature) * thermal_alpha;
            let cold = 1.0 - smooth(-0.7, 1.8, cell.temperature);
            let snow = cell.add_powder(precip * cold * site.retention, 95.0 + 45.0 * (1.0 - cold));
            let rain = (precip * (1.0 - cold)).min(MAX_CELL_MASS - cell.liquid);
            cell.liquid += rain;
            ledger.snowfall_kg += area * f64::from(snow);
            ledger.rainfall_kg += area * f64::from(rain);
            if cell.temperature > 0.0 {
                let dose = cell.temperature * (0.0016 + climate.sunlight * 0.0014) * dt_s;
                let melt = dose.min(MAX_CELL_MASS - cell.liquid);
                let snow_melt = cell.snow.min(melt);
                let crust_melt = cell.crust.min((melt - snow_melt) * 0.72);
                cell.snow -= snow_melt;
                cell.crust -= crust_melt;
                cell.liquid += snow_melt + crust_melt;
                ledger.melt_kg += area * f64::from(snow_melt + crust_melt);
            } else {
                let frozen = cell
                    .liquid
                    .min(-cell.temperature * dt_s * 0.0028)
                    .min(MAX_CELL_MASS - cell.crust);
                cell.liquid -= frozen;
                cell.crust += frozen;
                ledger.refrozen_kg += area * f64::from(frozen);
            }
            let settle = 1.0 - (-dt_s * (0.00019 + 0.00006 * cell.temperature.max(0.0))).exp();
            cell.density += (320.0 - cell.density).max(0.0) * settle;
        }
        ledger.drifted_kg = self.transfer_drift(climate.wind_mps, dt_s);
        ledger.evaporated_kg = self.dry_open_ground(dt_s, climate.sunlight);
        ledger.mass_after_kg = self.mass_kg();
        ledger
    }

    /// Remove exposed surface water after receivers have had an opportunity to
    /// take runoff. A snow-covered cell retains its liquid for melt or refreeze.
    pub fn dry_open_ground(&mut self, dt_s: f32, sunlight: f32) -> f64 {
        if !dt_s.is_finite() || dt_s <= 0.0 || !(0.0..=1.0).contains(&sunlight) {
            return 0.0;
        }
        let area = self.area();
        self.site
            .iter()
            .zip(&mut self.cells)
            .map(|(site, cell)| {
                let before = cell.liquid;
                let exposed = (1.0 - (cell.snow + cell.crust) / 1.0).clamp(0.0, 1.0);
                let warm = cell.temperature.max(0.0);
                let drying = dt_s
                    * warm
                    * (0.000018 + 0.000055 * sunlight)
                    * exposed
                    * (0.5 + 0.5 * site.exposure);
                cell.liquid = (before - drying).max(0.0);
                area * (f64::from(before) - f64::from(cell.liquid))
            })
            .sum()
    }

    fn transfer_drift(&mut self, wind: Vec2, dt_s: f32) -> f64 {
        let speed = wind.length();
        if speed < 0.25 || !speed.is_finite() {
            return 0.0;
        }
        let direction = wind / speed;
        let axis = direction.abs();
        let axis_sum = axis.x + axis.y;
        let maximum = (speed * dt_s * 0.016 / self.pitch).min(0.35);
        let [width, height] = self.dimensions;
        self.drift_delta.fill([0.0; 2]);
        let mut moved = 0.0;
        for z in 0..height {
            for x in 0..width {
                let index = z * width + x;
                let source = self.cells[index];
                let site = self.site[index];
                let loose = (1.0 - source.compactness()).powi(2);
                let wet_hold =
                    (1.0 - source.liquid / (source.snow * 0.12).max(0.1)).clamp(0.0, 1.0);
                let available = source.snow * loose * wet_hold * site.exposure * maximum;
                if available <= 1.0e-7 {
                    continue;
                }
                let sign_x = direction.x.signum() as isize;
                let sign_z = direction.y.signum() as isize;
                for (dx, dz, weight) in [
                    (sign_x, 0, axis.x / axis_sum),
                    (0, sign_z, axis.y / axis_sum),
                ] {
                    let Some(nx) = x.checked_add_signed(dx).filter(|nx| *nx < width) else {
                        continue;
                    };
                    let Some(nz) = z.checked_add_signed(dz).filter(|nz| *nz < height) else {
                        continue;
                    };
                    if weight <= 0.0 {
                        continue;
                    }
                    let dst = nz * width + nx;
                    let receiver = self.site[dst];
                    let capacity =
                        MAX_CELL_MASS - self.cells[dst].snow - self.drift_delta[dst][0].max(0.0);
                    let capture = receiver.retention * (0.55 + 0.45 * receiver.shelter);
                    let transfer = (available * weight * capture).min(capacity).max(0.0);
                    self.drift_delta[index][0] -= transfer;
                    self.drift_delta[index][1] -= transfer / source.density;
                    self.drift_delta[dst][0] += transfer;
                    self.drift_delta[dst][1] += transfer / source.density;
                    moved += f64::from(transfer);
                }
            }
        }
        for (cell, [mass, volume]) in self.cells.iter_mut().zip(self.drift_delta.iter().copied()) {
            if mass != 0.0 || volume != 0.0 {
                let depth = (cell.snow / cell.density + volume).max(1.0e-8);
                cell.snow = (cell.snow + mass).max(0.0);
                if cell.snow > 0.0 {
                    cell.density = (cell.snow / depth).clamp(MIN_DENSITY, MAX_DENSITY);
                }
            }
        }
        moved * self.area()
    }

    fn area(&self) -> f64 {
        f64::from(self.pitch).powi(2)
    }

    pub fn mass_kg(&self) -> f64 {
        let total: f64 = self
            .cells
            .iter()
            .map(|cell| f64::from(cell.snow) + f64::from(cell.crust) + f64::from(cell.liquid))
            .sum();
        total * self.area()
    }

    /// Moves solid water-equivalent mass out of one terrain cell. The result
    /// is the measured mass removed from the stored pack, in kilograms.
    pub fn detach_solid_snow(&mut self, position: Vec2, kg: f64, break_crust: bool) -> f64 {
        let Some(grid) = self.grid(position) else {
            return 0.0;
        };
        if !kg.is_finite() || kg <= 0.0 {
            return 0.0;
        }
        let area = self.area();
        let [x, z] = grid.round().to_array().map(|value| value as usize);
        let cell = &mut self.cells[z * self.dimensions[0] + x];
        let mut remaining_kg = kg;
        let first = if break_crust {
            &mut cell.crust
        } else {
            &mut cell.snow
        };
        let old = *first;
        let target = (f64::from(old) - remaining_kg / area).max(0.0);
        *first = target as f32;
        if f64::from(*first) < target {
            *first = first.next_up().min(old);
        }
        remaining_kg -= (f64::from(old) - f64::from(*first)) * area;
        if break_crust && remaining_kg > 0.0 {
            let old = cell.snow;
            let target = (f64::from(old) - remaining_kg / area).max(0.0);
            cell.snow = target as f32;
            if f64::from(cell.snow) < target {
                cell.snow = cell.snow.next_up().min(old);
            }
            remaining_kg -= (f64::from(old) - f64::from(cell.snow)) * area;
        }
        kg - remaining_kg
    }

    /// Commits a settled fragment to the receiving layer. The caller keeps
    /// any mass that exceeds the cell capacity or representable precision.
    pub fn receive_solid_snow(&mut self, position: Vec2, kg: f64, density_kg_m3: f32) -> f64 {
        let Some(grid) = self.grid(position) else {
            return 0.0;
        };
        if !kg.is_finite() || kg <= 0.0 || !density_kg_m3.is_finite() {
            return 0.0;
        }
        let area = self.area();
        let [x, z] = grid.round().to_array().map(|value| value as usize);
        let cell = &mut self.cells[z * self.dimensions[0] + x];
        let before = cell.snow;
        let maximum = (f64::from(before) + kg / area).min(f64::from(MAX_CELL_MASS)) as f32;
        let mut after = maximum;
        if (f64::from(after) - f64::from(before)) * area > kg {
            after = after.next_down().max(before);
        }
        let density = density_kg_m3.clamp(MIN_DENSITY, MAX_DENSITY);
        let added = after - before;
        if added > 0.0 {
            cell.density =
                (after / (before / cell.density + added / density)).clamp(MIN_DENSITY, MAX_DENSITY);
            cell.snow = after;
        }
        (f64::from(after) - f64::from(before)) * area
    }

    /// Transfer kg of liquid to the water owner. The provider returns accepted
    /// kg. Rejected water stays in the corresponding terrain cell.
    pub fn export_runoff(&mut self, max_kg: f64, accept: impl FnMut(Vec2, f64) -> f64) -> f64 {
        self.export_runoff_bounded(max_kg, self.cells.len(), accept)
    }

    pub fn export_runoff_bounded(
        &mut self,
        max_kg: f64,
        max_sites: usize,
        mut accept: impl FnMut(Vec2, f64) -> f64,
    ) -> f64 {
        if !max_kg.is_finite() || max_kg <= 0.0 || max_sites == 0 {
            return 0.0;
        }
        let area = self.area();
        let mut accepted = 0.0;
        let mut sites = 0;
        for _ in 0..self.cells.len() {
            if sites >= max_sites || max_kg - accepted <= 1.0e-8 {
                break;
            }
            let index = self.runoff_cursor;
            self.runoff_cursor = (index + 1) % self.cells.len();
            let position = self.point(index);
            let cell = &mut self.cells[index];
            let offered = (f64::from(cell.free_liquid()) * area).min(max_kg - accepted);
            if offered < 1.0e-7 {
                continue;
            }
            sites += 1;
            let request = accept(position, offered);
            if request.is_finite() && request > 0.0 {
                let received = request.min(offered);
                cell.liquid = (cell.liquid - (received / area) as f32).max(0.0);
                accepted += received;
            }
        }
        accepted
    }

    fn point(&self, index: usize) -> Vec2 {
        let width = self.dimensions[0];
        self.origin + Vec2::new((index % width) as f32, (index / width) as f32) * self.pitch
    }

    fn grid(&self, position: Vec2) -> Option<Vec2> {
        let grid = (position - self.origin) / self.pitch;
        let upper = Vec2::new(
            (self.dimensions[0] - 1) as f32,
            (self.dimensions[1] - 1) as f32,
        );
        let epsilon = Vec2::splat(1.0e-4);
        (grid.is_finite() && grid.cmpge(-epsilon).all() && grid.cmple(upper + epsilon).all())
            .then(|| grid.clamp(Vec2::ZERO, upper))
    }

    fn envelope(&self, grid: Vec2) -> SeasonalSample {
        let [width, height] = self.dimensions;
        let x = (grid.x.floor() as usize).min(width - 2);
        let z = (grid.y.floor() as usize).min(height - 2);
        let tx = (grid.x - x as f32).clamp(0.0, 1.0);
        let tz = (grid.y - z as f32).clamp(0.0, 1.0);
        let index = z * width + x;
        let corners = [
            (index, (1.0 - tx) * (1.0 - tz)),
            (index + 1, tx * (1.0 - tz)),
            (index + width, (1.0 - tx) * tz),
            (index + width + 1, tx * tz),
        ];
        let mut sample = SeasonalSample::default();
        let mut snow = 0.0;
        let mut slope = Vec2::ZERO;
        let mut rock = 0.0;
        for (i, weight) in corners {
            let site = self.site[i];
            let cell = self.cells[i];
            sample.bed_height_m += weight * site.bed;
            sample.snow_depth_m += weight * cell.snow / cell.density;
            sample.crust_depth_m += weight * cell.crust / CRUST_DENSITY;
            sample.liquid_water_kg_m2 += weight * cell.liquid;
            sample.temperature_c += weight * cell.temperature;
            sample.solid_water_kg_m2 += weight * (cell.snow + cell.crust);
            sample.compaction += weight * cell.snow * cell.compactness();
            snow += weight * cell.snow;
            slope += weight * site.slope;
            rock += weight * site.stone;
        }
        let depth = sample.snow_depth_m + sample.crust_depth_m;
        sample.density_kg_m3 = if depth > 1.0e-6 {
            sample.solid_water_kg_m2 / depth
        } else {
            0.0
        };
        sample.compaction = if snow > 1.0e-6 {
            sample.compaction / snow
        } else {
            0.0
        };
        sample.surface_height_m = sample.bed_height_m + depth;
        sample.normal = Vec3::new(-slope.x, 1.0, -slope.y).normalize();
        let coverage_depth = 0.045 + 0.12 * rock + 0.027 * slope.length().min(1.0);
        sample.cover = smooth(0.002, coverage_depth, depth);
        let wetness = sample.liquid_water_kg_m2
            / (sample.solid_water_kg_m2 + sample.liquid_water_kg_m2).max(1.0e-6);
        sample.liquid_fraction = wetness;
        sample.surface = if depth < 0.002 {
            SeasonalSurface::BareGround
        } else if sample.crust_depth_m > 0.004 {
            SeasonalSurface::Crust
        } else if wetness > 0.20 {
            SeasonalSurface::Slush
        } else if wetness > 0.035 {
            SeasonalSurface::WetSnow
        } else if sample.compaction > 0.34 {
            SeasonalSurface::PackedSnow
        } else {
            SeasonalSurface::Powder
        };
        sample
    }

    pub fn sample(&self, position: Vec2) -> Option<SeasonalSample> {
        let grid = self.grid(position)?;
        let mut center = self.envelope(grid);
        let max = Vec2::new(
            (self.dimensions[0] - 1) as f32,
            (self.dimensions[1] - 1) as f32,
        );
        let low = (grid - Vec2::splat(0.36)).max(Vec2::ZERO);
        let high = (grid + Vec2::splat(0.36)).min(max);
        let h = |x, z| self.envelope(Vec2::new(x, z)).surface_height_m;
        let slope_x = (h(high.x, grid.y) - h(low.x, grid.y)) / ((high.x - low.x) * self.pitch);
        let slope_z = (h(grid.x, high.y) - h(grid.x, low.y)) / ((high.y - low.y) * self.pitch);
        center.normal = Vec3::new(-slope_x, 1.0, -slope_z).normalize();
        Some(center)
    }

    /// Sample bulk surface and optical properties using the terrain normal.
    /// Dense render uploads can derive the snow normal from adjacent depths.
    pub fn sample_material(&self, position: Vec2) -> Option<SeasonalSample> {
        self.grid(position).map(|grid| self.envelope(grid))
    }

    pub fn contact(
        &self,
        position: Vec2,
        contact: SeasonalContact,
    ) -> Option<SeasonalContactResponse> {
        if !contact.load_n.is_finite()
            || contact.load_n < 0.0
            || !contact.area_m2.is_finite()
            || !(0.00001..=40.0).contains(&contact.area_m2)
            || !contact.speed_mps.is_finite()
            || !contact.slip_work_j.is_finite()
        {
            return None;
        }
        let snow = self.envelope(self.grid(position)?);
        let pressure = (contact.load_n / contact.area_m2).min(8_000_000.0);
        let wetness = snow.liquid_water_kg_m2
            / (snow.solid_water_kg_m2 + snow.liquid_water_kg_m2).max(1.0e-6);
        let crust_failed =
            snow.crust_depth_m >= 0.004 && pressure > (4500.0 + 2_000_000.0 * snow.crust_depth_m);
        let crust_bearing = snow.crust_depth_m >= 0.004 && !crust_failed;
        let resistance = (850.0 + 31_000.0 * snow.compaction.powf(1.45)) * (1.0 - 0.5 * wetness);
        let depth = snow.snow_depth_m + snow.crust_depth_m;
        let penetration = if crust_bearing {
            0.0
        } else {
            depth * (1.0 - (-pressure / resistance.max(200.0)).exp())
        };
        let grip = match snow.surface {
            SeasonalSurface::BareGround => 0.80,
            SeasonalSurface::Powder => 0.47,
            SeasonalSurface::PackedSnow => 0.72,
            SeasonalSurface::WetSnow => 0.55,
            SeasonalSurface::Slush => 0.35,
            SeasonalSurface::Crust if crust_bearing => 0.24,
            SeasonalSurface::Crust => 0.44,
        };
        let drag = match contact.kind {
            SeasonalContactKind::Ski | SeasonalContactKind::Skate => 0.05,
            SeasonalContactKind::Boot | SeasonalContactKind::Wheel => 0.17,
            SeasonalContactKind::Slide => 0.10,
        };
        Some(SeasonalContactResponse {
            bed_height_m: snow.bed_height_m,
            surface_height_m: snow.surface_height_m,
            support_height_m: (snow.surface_height_m - penetration).max(snow.bed_height_m),
            penetration_m: penetration,
            pressure_pa: pressure,
            grip,
            drag: drag + (penetration * 1.8 + 0.66 * wetness).min(1.0) * snow.cover,
            spray: (contact.speed_mps.abs()
                * penetration
                * (1.0 - snow.compaction)
                * (1.0 + wetness))
                .clamp(0.0, 1.0),
            crust_failed,
        })
    }

    /// Compact conserved snow within the bulk layer. Foot imprint detail can
    /// use this response while keeping its own high-frequency shape.
    pub fn apply_contact(
        &mut self,
        position: Vec2,
        contact: SeasonalContact,
    ) -> Option<SeasonalContactResponse> {
        let response = self.contact(position, contact)?;
        let [x, z] = self
            .grid(position)?
            .round()
            .to_array()
            .map(|coordinate| coordinate as usize);
        let cell = &mut self.cells[z * self.dimensions[0] + x];
        if response.crust_failed {
            let shattered = cell.add_powder(cell.crust, CRUST_DENSITY);
            cell.crust -= shattered;
        }
        let footprint = (contact.area_m2 / (self.pitch * self.pitch)).clamp(0.0, 1.0);
        let compression =
            (response.pressure_pa / (response.pressure_pa + 5000.0)) * footprint.sqrt() * 0.19;
        let slip = (contact.slip_work_j.max(0.0) * 0.00017).min(0.065);
        if cell.snow > 0.0 && response.penetration_m > 0.0 {
            cell.density += (MAX_DENSITY - cell.density) * (compression + slip);
        }
        Some(response)
    }

    /// Replace authored columns. A `None` sample retains the current terrain column.
    pub fn author_columns(&mut self, mut sample: impl FnMut(Vec2) -> Option<SnowColumn>) {
        for index in 0..self.cells.len() {
            let Some(input) = sample(self.point(index)) else {
                continue;
            };
            let cell = Cell {
                snow: input.powder_depth_m * input.powder_density_kg_m3,
                density: input.powder_density_kg_m3,
                crust: input.crust_depth_m * CRUST_DENSITY,
                liquid: input.liquid_kg_m2,
                temperature: input.temperature_c,
            };
            if cell.valid() {
                self.cells[index] = cell;
            }
        }
    }

    /// Compact from integrated load time and work. The rate composes when the
    /// same loading of a column is split into multiple tire sweeps.
    pub fn compact_wheel_sweep(&mut self, position: Vec2, load: SeasonalContact, seconds: f32) {
        let Some(response) = self.contact(position, load) else {
            return;
        };
        let Some(grid) = self.grid(position) else {
            return;
        };
        let [x, z] = grid
            .round()
            .to_array()
            .map(|coordinate| coordinate as usize);
        let cell = &mut self.cells[z * self.dimensions[0] + x];
        if response.crust_failed {
            let shattered = cell.add_powder(cell.crust, CRUST_DENSITY);
            cell.crust -= shattered;
        }
        if cell.snow > 0.0 && response.penetration_m > 0.0 {
            let area = (load.area_m2 / (self.pitch * self.pitch)).min(1.0).sqrt();
            let pressure = response.pressure_pa / (response.pressure_pa + 5000.0);
            let dose =
                0.64 * pressure * area * seconds.max(0.0) + 0.00017 * load.slip_work_j.max(0.0);
            cell.density += (MAX_DENSITY - cell.density) * -(-dose).exp_m1();
        }
    }

    pub fn checkpoint(&self) -> SeasonalCheckpoint {
        let mut packed = Vec::with_capacity(self.cells.len() * SAVE_BYTES_PER_CELL);
        for cell in &self.cells {
            packed.extend(cell.encode());
        }
        SeasonalCheckpoint {
            version: SAVE_VERSION,
            origin: self.origin.to_array(),
            dimensions: self.dimensions,
            cell_size_m: self.pitch,
            season: self.season,
            runoff_cursor: self.runoff_cursor,
            cells: STANDARD.encode(packed),
        }
    }

    pub fn restore(&mut self, checkpoint: SeasonalCheckpoint) -> Result<(), SeasonalError> {
        let packed_len = self.cells.len() * SAVE_BYTES_PER_CELL;
        if checkpoint.version != SAVE_VERSION
            || checkpoint.origin != self.origin.to_array()
            || checkpoint.dimensions != self.dimensions
            || checkpoint.cell_size_m != self.pitch
            || checkpoint.runoff_cursor >= self.cells.len()
            || checkpoint.cells.len() != 4 * packed_len.div_ceil(3)
        {
            return Err(SeasonalError::InvalidCheckpoint);
        }
        let packed = STANDARD
            .decode(checkpoint.cells)
            .map_err(|_| SeasonalError::InvalidCheckpoint)?;
        if packed.len() != packed_len
            || !packed
                .chunks_exact(SAVE_BYTES_PER_CELL)
                .all(|row| row[SAVE_BYTES_PER_CELL - 1] & 0xc0 == 0 && Cell::decode(row).valid())
        {
            return Err(SeasonalError::InvalidCheckpoint);
        }
        self.cells
            .iter_mut()
            .zip(packed.chunks_exact(SAVE_BYTES_PER_CELL))
            .for_each(|(cell, row)| *cell = Cell::decode(row));
        self.season = checkpoint.season;
        self.runoff_cursor = checkpoint.runoff_cursor;
        Ok(())
    }
}

fn local_temperature(site: Site, climate: SeasonalClimate) -> f32 {
    (climate.air_temperature_c + climate.sunlight * (3.4 * (1.0 - site.shelter) + 1.7 * site.stone)
        - 1.7 * site.shelter
        - 0.006 * site.bed.max(0.0))
    .clamp(-95.0, 95.0)
}

fn smooth(low: f32, high: f32, value: f32) -> f32 {
    let t = ((value - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn value_noise(point: Vec2) -> f32 {
    let cell = point.floor();
    let t = point - cell;
    let blend = t * t * (Vec2::splat(3.0) - 2.0 * t);
    let corner = |x: i32, z: i32| {
        let bits = (x as u32).wrapping_mul(0x9e37_79b9) ^ (z as u32).wrapping_mul(0x85eb_ca6b);
        let mixed = (bits ^ (bits >> 16)).wrapping_mul(0x7feb_352d);
        ((mixed ^ (mixed >> 15)) & 0xffff) as f32 / 32767.5 - 1.0
    };
    let [x, z] = cell.to_array().map(|v| v as i32);
    let mix = |a, b, w| a + (b - a) * w;
    mix(
        mix(corner(x, z), corner(x.wrapping_add(1), z), blend.x),
        mix(
            corner(x, z.wrapping_add(1)),
            corner(x.wrapping_add(1), z.wrapping_add(1)),
            blend.x,
        ),
        blend.y,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snow_wheel_compaction_composes_across_sweep_partitions() {
        let init = || {
            let mut pack =
                SeasonalSnowpack::from_bed(Vec2::ZERO, [3, 3], 1.25, Season::Winter, |_| 0.0)
                    .unwrap();
            pack.author_columns(|_| {
                Some(SnowColumn {
                    powder_depth_m: 0.18,
                    powder_density_kg_m3: 120.0,
                    crust_depth_m: 0.0,
                    liquid_kg_m2: 0.0,
                    temperature_c: -8.0,
                })
            });
            pack
        };
        let point = Vec2::splat(1.25);
        let load = SeasonalContact {
            kind: SeasonalContactKind::Wheel,
            load_n: 750.0,
            area_m2: 0.018,
            speed_mps: 0.0,
            slip_work_j: 30.0,
        };
        let mut one = init();
        let mass = one.mass_kg();
        one.compact_wheel_sweep(point, load, 0.30);
        let mut many = init();
        for _ in 0..36 {
            many.compact_wheel_sweep(
                point,
                SeasonalContact {
                    slip_work_j: 30.0 / 36.0,
                    ..load
                },
                0.30 / 36.0,
            );
        }
        let a = one.sample(point).unwrap();
        let b = many.sample(point).unwrap();
        assert!(a.density_kg_m3 > 120.0);
        assert!((a.density_kg_m3 - b.density_kg_m3).abs() <= 0.001);
        assert_eq!(one.mass_kg(), mass);
        assert_eq!(many.mass_kg(), mass);
    }

    fn fixture(season: Season) -> SeasonalSnowpack {
        SeasonalSnowpack::from_terrain(Vec2::splat(-6.0), [25, 25], 0.5, season, |p| {
            SeasonalTerrain {
                bed_height_m: p.x * 0.18 + 0.3 * (p.y * 0.6).sin(),
                shelter: smooth(-3.0, 2.0, p.x),
                rockiness: 1.0 - smooth(-3.0, 1.0, p.x),
                retention: 1.0,
            }
        })
        .unwrap()
    }

    #[test]
    fn cover_shapes_agree_with_bed_and_weather_and_unsupported_fringe_is_zero() {
        let mut pack = fixture(Season::Winter);
        let bare = pack.sample(Vec2::new(-6.0, 0.0)).unwrap();
        assert_eq!(bare.snow_depth_m, 0.0);
        assert!(pack.sample(Vec2::new(-6.01, 0.0)).is_none());
        let windward = pack.sample(Vec2::new(-2.5, 0.0)).unwrap();
        let sheltered = pack.sample(Vec2::new(2.5, 0.0)).unwrap();
        assert!(sheltered.snow_depth_m > windward.snow_depth_m * 1.7);
        assert!(sheltered.surface_height_m > sheltered.bed_height_m);
        assert!(sheltered.normal.is_normalized());
        let thaw = pack.preview_season(Season::Summer);
        assert!(thaw.melt_kg > 0.0 && thaw.residual_kg().abs() < 0.001);
        let after = pack.sample(Vec2::new(2.5, 0.0)).unwrap();
        assert_eq!(
            after.bed_height_m.to_bits(),
            sheltered.bed_height_m.to_bits()
        );
        assert_eq!(
            after.surface_height_m.to_bits(),
            after.bed_height_m.to_bits()
        );
        assert!(after.liquid_water_kg_m2 > 0.0);
    }

    #[test]
    fn drift_and_contact_redistribute_volume_without_leaking_mass() {
        let mut pack = fixture(Season::Winter);
        let climate = SeasonalClimate {
            precipitation_kg_m2_s: 0.0,
            ..Season::Winter.climate()
        };
        let weather = pack.step_forcing(12.0, climate);
        assert!(weather.drifted_kg > 0.1 && weather.residual_kg().abs() < 0.001);
        let p = Vec2::new(1.5, 1.0);
        let foot = SeasonalContact {
            load_n: 750.0,
            area_m2: 0.023,
            ..Default::default()
        };
        let ski = SeasonalContact {
            kind: SeasonalContactKind::Ski,
            area_m2: 0.24,
            ..foot
        };
        assert!(
            pack.contact(p, foot).unwrap().penetration_m
                > pack.contact(p, ski).unwrap().penetration_m
        );
        let mass = pack.mass_kg();
        let earlier = pack.sample(p).unwrap();
        let response = pack.apply_contact(p, foot).unwrap();
        assert!(response.support_height_m >= earlier.bed_height_m);
        assert_eq!(pack.mass_kg(), mass);
        let later = pack.sample(p).unwrap();
        assert!(later.snow_depth_m < earlier.snow_depth_m && later.compaction > earlier.compaction);
    }

    #[test]
    fn provider_debits_only_accepted_mass_and_snapshot_replays_exactly() {
        let mut pack = fixture(Season::Winter);
        let transition = pack.preview_season(Season::Spring);
        assert!(transition.melt_kg > 0.0);
        let before = pack.mass_kg();
        assert_eq!(pack.export_runoff_bounded(2.0, 8, |_, _| 0.0), 0.0);
        assert_eq!(pack.mass_kg(), before);
        let exported = pack.export_runoff(2.0, |_, offered| offered * 0.65);
        assert!(exported > 1.99);
        assert!((before - pack.mass_kg() - exported).abs() < 0.0001);
        let saved = pack.checkpoint();
        let mut restored = fixture(Season::Summer);
        restored.restore(saved.clone()).unwrap();
        assert_eq!(restored.checkpoint(), saved);
        assert_eq!(restored.step_weather(2.0), pack.step_weather(2.0));
        assert_eq!(restored.checkpoint(), pack.checkpoint());
        let mut invalid = saved;
        let mut packed = STANDARD.decode(invalid.cells).unwrap();
        packed[3 * SAVE_BYTES_PER_CELL..4 * SAVE_BYTES_PER_CELL].fill(255);
        invalid.cells = STANDARD.encode(packed);
        let before = restored.checkpoint();
        assert_eq!(
            restored.restore(invalid),
            Err(SeasonalError::InvalidCheckpoint)
        );
        assert_eq!(restored.checkpoint(), before);
    }

    #[test]
    fn rainline_extent_checkpoint_is_lossless_within_journal_headroom() {
        let mut pack = SeasonalSnowpack::from_bed(
            Vec2::new(-49.0, -68.0),
            [105, 137],
            1.0,
            Season::Winter,
            |p| p.x * 0.12,
        )
        .unwrap();
        pack.cells[500] = Cell {
            snow: 1.7823,
            density: 346.358,
            crust: 9.0493,
            liquid: 3.927,
            temperature: -3.078,
        };
        let checkpoint = pack.checkpoint();
        assert_eq!(checkpoint.cells.len(), 364_420);
        pack.preview_season(Season::Summer);
        pack.restore(checkpoint.clone()).unwrap();
        assert_eq!(pack.checkpoint(), checkpoint);
    }
}
