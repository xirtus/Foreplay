//! Offline map schema and georeferenced terrain for the bay showcase.
use crate::layout::Layout;
use bevy_math::{IVec2, Vec2};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
pub(super) struct Geography {
    pub origin: [f64; 2],
    pub bounds: [f32; 4],
    pub roads: Vec<Way>,
    pub paths: Vec<Way>,
    pub buildings: Vec<Building>,
    pub shoreline: Vec<Vec<[f32; 2]>>,
    pub pois: Vec<Poi>,
    #[serde(default)]
    pub walls: Vec<Way>,
    #[serde(default)]
    pub piers: Vec<Way>,
    #[serde(default)]
    pub ferries: Vec<Way>,
    dem: Elevation,
}

#[derive(Deserialize)]
pub(super) struct Way {
    pub id: u64,
    pub kind: String,
    pub pts: Vec<[f32; 2]>,
    #[serde(default)]
    pub width: Option<f32>,
    #[serde(default)]
    pub lanes: Option<u8>,
    #[serde(default)]
    pub bridge: bool,
    #[serde(default)]
    pub tunnel: bool,
}

#[derive(Deserialize)]
pub(super) struct Building {
    pub id: u64,
    pub pts: Vec<[f32; 2]>,
    pub height: Option<f32>,
    pub levels: Option<f32>,
    pub name: Option<String>,
    #[serde(default)]
    pub kind: String,
}

#[derive(Deserialize)]
pub(super) struct Poi {
    pub id: String,
    pub kind: String,
    pub name: String,
    pub pt: [f32; 2],
}

#[derive(Deserialize)]
struct Elevation {
    file: String,
    min_x: f32,
    min_z: f32,
    step: f32,
    width: usize,
    height: usize,
    water_mask: String,
}

pub(super) struct Ground {
    elevation: Elevation,
    metres: Vec<i16>,
    water: Vec<u8>,
}

impl Geography {
    pub fn load() -> Result<(Self, Ground), String> {
        let root = std::env::var_os("FP_KOTOR_GEO")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../templates/kotor-bay/geo")
            });
        let bytes = read(&root.join("region.json"))?;
        let geo: Self = serde_json::from_slice(&bytes)
            .map_err(|e| format!("Kotor geographic manifest: {e}"))?;
        let dem = &geo.dem;
        let height_bytes = read(&root.join(&dem.file))?;
        let water = read(&root.join(&dem.water_mask))?;
        let cells = dem
            .width
            .checked_mul(dem.height)
            .ok_or("Kotor DEM dimensions overflow")?;
        if dem.width < 2
            || dem.height < 2
            || !(10.0..=90.0).contains(&dem.step)
            || height_bytes.len() / 2 != cells
            || height_bytes.len() % 2 != 0
            || water.len() != cells
            || water.iter().any(|value| *value > 1)
        {
            return Err("Kotor DEM and water mask do not match their grid definition".into());
        }
        let metres = height_bytes
            .chunks_exact(2)
            .map(|bytes| i16::from_le_bytes([bytes[0], bytes[1]]))
            .collect();
        let elevation = Elevation {
            min_x: dem.min_x,
            min_z: dem.min_z,
            step: dem.step,
            width: dem.width,
            height: dem.height,
            file: String::new(),
            water_mask: String::new(),
        };
        Ok((
            geo,
            Ground {
                elevation,
                metres,
                water,
            },
        ))
    }

    pub fn project(&self, lat: f64, lon: f64) -> Vec2 {
        let x = (self.origin[1] - lon) * 111_195.0 * self.origin[0].to_radians().cos();
        let z = (lat - self.origin[0]) * 111_195.0;
        Vec2::new(x as f32, z as f32)
    }
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

impl Ground {
    pub fn height(&self, point: Vec2) -> f32 {
        let e = &self.elevation;
        let pos = (point - Vec2::new(e.min_x, e.min_z)) / e.step;
        if pos.x < 0.0
            || pos.y < 0.0
            || pos.x >= (e.width - 1) as f32
            || pos.y >= (e.height - 1) as f32
        {
            return -45.0;
        }
        let i = pos.x.floor() as usize + pos.y.floor() as usize * e.width;
        let f = pos.fract();
        let sample = |k| {
            if self.water[k] == 1 {
                -6.0
            } else {
                f32::from(self.metres[k]).max(0.65)
            }
        };
        let near = sample(i) + f.x * (sample(i + 1) - sample(i));
        let far = sample(i + e.width) + f.x * (sample(i + e.width + 1) - sample(i + e.width));
        near + f.y * (far - near)
    }

    pub fn layout(&self, bounds: [f32; 4]) -> Layout {
        let step = self.elevation.step;
        let half_x = (bounds[0].abs().max(bounds[2].abs()) / step).ceil() as usize;
        let half_z = (bounds[1].abs().max(bounds[3].abs()) / step).ceil() as usize;
        Layout::with_grid(half_x * 2 + 1, half_z * 2 + 1, step)
    }
}

pub(super) const TILE: f32 = 48.0;

#[derive(Default)]
pub(super) struct Index {
    tiles: HashMap<IVec2, Vec<usize>>,
}

impl Index {
    pub fn insert(&mut self, id: usize, low: Vec2, high: Vec2) {
        let lo = tile(low);
        let hi = tile(high);
        for x in lo.x..=hi.x {
            for z in lo.y..=hi.y {
                self.tiles.entry(IVec2::new(x, z)).or_default().push(id);
            }
        }
    }

    pub fn near(&self, point: Vec2) -> impl Iterator<Item = usize> + '_ {
        self.tiles.get(&tile(point)).into_iter().flatten().copied()
    }
}

fn tile(p: Vec2) -> IVec2 {
    (p / TILE).floor().as_ivec2()
}

pub(super) fn xz(p: bevy_math::Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

pub(super) fn at(p: Vec2, y: f32) -> bevy_math::Vec3 {
    bevy_math::Vec3::new(p.x, y, p.y)
}

pub(super) fn project_segment(p: Vec2, a: Vec2, b: Vec2) -> (Vec2, f32) {
    let axis = b - a;
    let t = ((p - a).dot(axis) / axis.length_squared().max(0.000001)).clamp(0.0, 1.0);
    (a + axis * t, t)
}

pub(super) fn point_inside(p: Vec2, points: &[Vec2]) -> bool {
    let mut inside = false;
    for (a, b) in points
        .iter()
        .copied()
        .zip(points.iter().copied().cycle().skip(1))
    {
        if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (b.x - a.x) * (p.y - a.y) / (b.y - a.y) {
            inside = !inside;
        }
    }
    inside
}

pub(super) fn bounds(points: &[Vec2]) -> (Vec2, Vec2) {
    points.iter().copied().fold(
        (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN)),
        |(lo, hi), p| (lo.min(p), hi.max(p)),
    )
}
