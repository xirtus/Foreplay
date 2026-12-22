// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_CH_Footsteps::SurfaceTypeCheck and the wet/shallow overlap
//! triggers on LI_Footsteps. Queries are derived from IR, never journaled.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
pub enum StepSurface {
    Default,
    Grass,
    Rock,
    Wood,
    Sand,
    Snow,
    Water,
    Cloth,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Footing {
    pub surface: StepSurface,
    pub splash: bool,
    pub shallow: bool,
}
#[derive(Debug, Deserialize)]
struct File {
    version: u8,
    property_sha256: String,
    pads: BTreeMap<u32, (StepSurface, [f32; 3])>,
}

#[derive(Debug)]
struct Region {
    id: u32,
    center: Vec3,
    inverse: bevy_math::Mat4,
    half: Vec3,
    surface: StepSurface,
}
impl Region {
    fn contains(&self, p: Vec3) -> bool {
        let q = self.inverse.transform_point3(p).abs();
        if self.id == 69 || self.id == 77 {
            q.cmple(self.half).all()
        } else {
            q.x <= self.half.x && q.y <= self.half.y && q.z <= self.half.z + 35.
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct Walkway {
    regions: Vec<Region>,
    bounds: Option<(Vec3, Vec3)>,
}
impl Walkway {
    pub(super) fn load(root: &Path, scene: &IrScene, properties: &str) -> Result<Self, String> {
        let mut r = Self::default();
        let dir = root.join("scene/audio/steps");
        if !dir
            .join("index.json")
            .try_exists()
            .map_err(|e| e.to_string())?
        {
            return Ok(r);
        }
        let raw = read(&dir, "index.json")?;
        let f: File = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if f.version != 1 || f.property_sha256 != properties || f.pads.len() != 21 {
            return Err("Surface manifest".into());
        }
        for n in scene.nodes.values() {
            let p = &n.properties;
            if p.get("package_id") != Some(&IrValue::I64(1689))
                || p.get("hidden") == Some(&IrValue::Bool(true))
            {
                continue;
            }
            let Some(IrValue::I64(export)) = p.get("export_id") else {
                continue;
            };
            let id = u32::try_from(*export).map_err(|_| "Surface id")?;
            let (surface, half) = match (id, n.class_name.as_str()) {
                (69, "BP_ShallowWater_Trigger_C") | (77, "BP_WetFootsteps_Trigger_C") => {
                    (StepSurface::Default, [320.; 3])
                }
                _ => {
                    let Some(&spec) = f.pads.get(&id) else {
                        continue;
                    };
                    spec
                }
            };
            let matrix = social::matrix(p)?;
            let inverse = matrix.inverse();
            let center = matrix.transform_point3(Vec3::ZERO);
            let half = Vec3::from_array(half);
            if !inverse.is_finite()
                || !center.is_finite()
                || !half.is_finite()
                || half.min_element() < 0.
                || half.max_element() > 1250.
                || r.regions.iter().any(|v| v.id == id)
            {
                return Err("Invalid surface transform".into());
            }
            let span = matrix.x_axis.truncate().abs() * half.x
                + matrix.y_axis.truncate().abs() * half.y
                + matrix.z_axis.truncate().abs() * half.z
                + Vec3::Y * 0.5;
            let (lo, hi) = r.bounds.unwrap_or((center, center));
            r.bounds = Some((lo.min(center - span), hi.max(center + span)));
            r.regions.push(Region {
                id,
                center,
                inverse,
                half,
                surface,
            });
        }
        if !r.regions.is_empty() && r.regions.len() != 23 {
            return Err("Missing surface panels".into());
        }
        Ok(r)
    }
    pub(super) fn target(&self, id: u32) -> Option<Vec3> {
        self.regions.iter().find(|r| r.id == id).map(|r| r.center)
    }
}
impl PlayState {
    /// Surface under the feet and independent trigger flags, within the
    /// demonstration walkway. Outside it the regular movement bank applies.
    pub fn footing(&self, feet: Vec3) -> Option<Footing> {
        let (lo, hi) = self.walkway.bounds?;
        if !feet.cmpge(lo).all() || !feet.cmple(hi).all() {
            return None;
        }
        let mut floor = Footing {
            surface: StepSurface::Default,
            splash: false,
            shallow: false,
        };
        for region in &self.walkway.regions {
            if !region.contains(feet) {
                continue;
            }
            match region.id {
                69 => floor.shallow = true,
                77 => floor.splash = true,
                _ => floor.surface = region.surface,
            }
        }
        if floor.shallow {
            floor.surface = StepSurface::Water;
        }
        Some(floor)
    }
}
