//! Editable primary guide bindings for imported hair-card styles.

use std::collections::BTreeMap;

use bevy_math::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub(super) const EXTRAS_KEY: &str = "foreplayProceduralGroom";
const VERSION: u32 = 1;
const MAX_BINDINGS: usize = 4096;
const MAX_ROOT_DISTANCE_M: f32 = 0.065;
pub(in crate::persona_studio) const MIN_DENSITY: f32 = 0.25;
pub(in crate::persona_studio) const MAX_DENSITY: f32 = 1.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(super) struct PrimitiveId {
    pub node: u32,
    pub primitive: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(super) struct GuideId {
    pub cards: PrimitiveId,
    pub card: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
struct TriangleId {
    surface: PrimitiveId,
    vertices: [u32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct RootBinding {
    guide: GuideId,
    triangle: TriangleId,
    weights: [f32; 3],
    offset_m: [f32; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(in crate::persona_studio) struct GroomRecipe {
    version: u32,
    pub fringe_density: f32,
    pub body_density: f32,
    bindings: Vec<RootBinding>,
}

impl Default for GroomRecipe {
    fn default() -> Self {
        Self {
            version: VERSION,
            fringe_density: 1.0,
            body_density: 1.0,
            bindings: Vec::new(),
        }
    }
}

impl GroomRecipe {
    pub(super) fn read(source: &Value) -> Result<Self, String> {
        let Some(value) = source.get("extras").and_then(|extra| extra.get(EXTRAS_KEY)) else {
            return Ok(Self::default());
        };
        let recipe: Self = serde_json::from_value(value.clone())
            .map_err(|error| format!("Read Persona groom: {error}"))?;
        recipe.validate()?;
        Ok(recipe)
    }

    pub(super) fn write(&self, source: &mut Value) -> Result<(), String> {
        if *self == Self::default() {
            return Ok(());
        }
        self.validate()?;
        let extras = &mut source["extras"];
        if extras.is_null() {
            *extras = serde_json::json!({});
        }
        let extras = extras
            .as_object_mut()
            .ok_or("Saving the Persona groom requires a GLB extras object")?;
        extras.insert(
            EXTRAS_KEY.into(),
            serde_json::to_value(self).map_err(|e| e.to_string())?,
        );
        Ok(())
    }

    pub(in crate::persona_studio) fn is_authored(&self) -> bool {
        *self != Self::default()
    }

    pub(in crate::persona_studio) fn copy_bindings(&mut self, other: &Self) {
        self.bindings.clone_from(&other.bindings);
    }

    fn validate(&self) -> Result<(), String> {
        if self.version != VERSION
            || self.bindings.len() > MAX_BINDINGS
            || self
                .bindings
                .windows(2)
                .any(|pair| pair[0].guide >= pair[1].guide)
            || [self.fringe_density, self.body_density]
                .iter()
                .any(|x| !(MIN_DENSITY..=MAX_DENSITY).contains(x))
            || self.bindings.iter().any(|bind| {
                bind.weights.iter().any(|x| !(0.0..=1.0).contains(x))
                    || (bind.weights.iter().sum::<f32>() - 1.0).abs() > 0.0001
                    || bind.offset_m.iter().any(|x| !x.is_finite())
                    || (Vec3::from_array(bind.offset_m).length_squared()
                        > MAX_ROOT_DISTANCE_M.powi(2))
            })
        {
            return Err("Invalid Persona groom version, density, or root bindings".into());
        }
        Ok(())
    }
}

struct Triangle {
    points: [Vec3; 3],
    axes: [Vec3; 3],
    min: Vec3,
    max: Vec3,
}

impl Triangle {
    fn new(points: [Vec3; 3]) -> Option<Self> {
        let ab = points[1] - points[0];
        let ac = points[2] - points[0];
        let tangent = ab.try_normalize()?;
        let normal = ab.cross(ac).try_normalize()?;
        let axes = [tangent, normal.cross(tangent), normal];
        let [a, b, c] = points;
        Some(Self {
            points,
            axes,
            min: a.min(b.min(c)),
            max: a.max(b.max(c)),
        })
    }

    fn position(&self, weights: [f32; 3]) -> Vec3 {
        self.points.iter().zip(weights).map(|(&p, w)| p * w).sum()
    }

    fn nearest_weights(&self, root: Vec3) -> [f32; 3] {
        // Try the projected point first. If it lies beyond one of the
        // triangle edges, the closest boundary is one of its three segments.
        let [a, b, c] = self.points;
        let ab = b - a;
        let ac = c - a;
        let ap = root - a;
        let ab2 = ab.length_squared();
        let ac2 = ac.length_squared();
        let cross = ab.dot(ac);
        let denom = ab2 * ac2 - cross * cross;
        let v = (ac2 * ap.dot(ab) - cross * ap.dot(ac)) / denom;
        let w = (ab2 * ap.dot(ac) - cross * ap.dot(ab)) / denom;
        let u = 1.0 - v - w;
        if u >= 0.0 && v >= 0.0 && w >= 0.0 {
            return [u, v, w];
        }

        let mut best = [1.0, 0.0, 0.0];
        let mut distance = f32::INFINITY;
        for (i, j) in [(0, 1), (1, 2), (2, 0)] {
            let edge = self.points[j] - self.points[i];
            let t = ((root - self.points[i]).dot(edge) / edge.length_squared()).clamp(0.0, 1.0);
            let error = root.distance_squared(self.points[i] + t * edge);
            if error < distance {
                distance = error;
                best = [0.0; 3];
                best[i] = 1.0 - t;
                best[j] = t;
            }
        }
        best
    }
}

#[derive(Clone, Debug)]
pub(in crate::persona_studio) struct GroomPreview {
    pub recipe: GroomRecipe,
    pub restored: usize,
    pub fitted: usize,
    pub unresolved: usize,
}

impl std::fmt::Display for GroomPreview {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Scalp roots · {} restored · {} fitted · {} unresolved",
            self.restored, self.fitted, self.unresolved
        )
    }
}

pub(super) struct GroomRoots {
    triangles: BTreeMap<TriangleId, Triangle>,
    recipe: GroomRecipe,
    restored: usize,
    visited_bindings: usize,
    fitted: Vec<RootBinding>,
    unresolved: usize,
}

impl GroomRoots {
    pub(super) fn new(recipe: GroomRecipe) -> Self {
        Self {
            triangles: BTreeMap::new(),
            recipe,
            restored: 0,
            visited_bindings: 0,
            fitted: Vec::new(),
            unresolved: 0,
        }
    }

    pub(super) fn surface(
        &mut self,
        id: PrimitiveId,
        points: &[Vec3],
        indices: &[u32],
        inverse_turn: Mat4,
        minimum_y: f32,
    ) {
        for tri in indices.chunks_exact(3) {
            let vertices = [tri[0], tri[1], tri[2]];
            let points =
                vertices.map(|index| inverse_turn.transform_point3(points[index as usize]));
            if points.iter().any(|point| point.y < minimum_y) {
                continue;
            }
            if let Some(triangle) = Triangle::new(points) {
                self.triangles.insert(
                    TriangleId {
                        surface: id,
                        vertices,
                    },
                    triangle,
                );
            }
        }
    }

    pub(super) fn density(&self, fringe: bool) -> f32 {
        if fringe {
            self.recipe.fringe_density
        } else {
            self.recipe.body_density
        }
    }

    pub(super) fn root(&mut self, guide: GuideId, source: Vec3) -> Vec3 {
        if let Ok(index) = self
            .recipe
            .bindings
            .binary_search_by_key(&guide, |binding| binding.guide)
        {
            self.visited_bindings += 1;
            let bind = self.recipe.bindings[index];
            if let Some(triangle) = self.triangles.get(&bind.triangle) {
                let offset: Vec3 = triangle
                    .axes
                    .iter()
                    .zip(bind.offset_m)
                    .map(|(&axis, length)| axis * length)
                    .sum();
                let point = triangle.position(bind.weights) + offset;
                if point.distance_squared(source) <= MAX_ROOT_DISTANCE_M.powi(2) {
                    self.restored += 1;
                    return point;
                }
            }
            // A saved anchor remains visible to the artist even if the source
            // topology no longer contains its original triangle.
            self.unresolved += 1;
            return source;
        }

        if let Some(binding) = self.fit(guide, source) {
            self.fitted.push(binding);
        } else {
            self.unresolved += 1;
        }
        source
    }

    fn fit(&self, guide: GuideId, source: Vec3) -> Option<RootBinding> {
        if self.recipe.bindings.len() + self.fitted.len() >= MAX_BINDINGS {
            return None;
        }
        let mut nearest = None;
        let mut limit = MAX_ROOT_DISTANCE_M.powi(2);
        for (&triangle, surface) in &self.triangles {
            let bound = (surface.min - source)
                .max(source - surface.max)
                .max(Vec3::ZERO);
            if bound.length_squared() >= limit {
                continue;
            }
            let weights = surface.nearest_weights(source);
            let offset = source - surface.position(weights);
            let distance = offset.length_squared();
            if distance < limit {
                limit = distance;
                nearest = Some(RootBinding {
                    guide,
                    triangle,
                    weights,
                    offset_m: surface.axes.map(|axis| axis.dot(offset)),
                });
            }
        }
        nearest
    }

    pub(super) fn finish(mut self) -> GroomPreview {
        let fitted = self.fitted.len();
        self.unresolved += self
            .recipe
            .bindings
            .len()
            .saturating_sub(self.visited_bindings);
        self.recipe.bindings.append(&mut self.fitted);
        self.recipe
            .bindings
            .sort_unstable_by_key(|binding| binding.guide);
        GroomPreview {
            recipe: self.recipe,
            restored: self.restored,
            fitted,
            unresolved: self.unresolved,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persisted_primary_root_follows_its_original_scalp_triangle() {
        let card = PrimitiveId {
            node: 5,
            primitive: 1,
        };
        let skin = PrimitiveId {
            node: 2,
            primitive: 0,
        };
        let guide = GuideId {
            cards: card,
            card: 22,
        };
        let original = Vec3::new(0.003, 0.006, 0.002);
        let surface = [Vec3::ZERO, Vec3::X * 0.01, Vec3::Y * 0.01];
        let mut roots = GroomRoots::new(GroomRecipe::default());
        roots.surface(skin, &surface, &[0, 1, 2], Mat4::IDENTITY, -1.0);
        assert_eq!(roots.root(guide, original), original);
        let initial = roots.finish();
        assert_eq!(
            (initial.fitted, initial.restored, initial.unresolved),
            (1, 0, 0)
        );

        let mut edited = initial.recipe;
        edited.fringe_density = 0.65;
        let mut document = serde_json::json!({"extras":{"unrelated":42}});
        edited.write(&mut document).unwrap();
        assert_eq!(document["extras"]["unrelated"], 42);
        let reopened = GroomRecipe::read(&document).unwrap();
        assert_eq!(reopened, edited);
        let mut roots = GroomRoots::new(reopened.clone());
        let shift = Vec3::new(0.003, -0.002, 0.005);
        roots.surface(
            skin,
            &surface.map(|p| p + shift),
            &[0, 1, 2],
            Mat4::IDENTITY,
            -1.0,
        );
        assert!(roots.root(guide, original).distance(original + shift) < 0.000001);
        let restored = roots.finish();
        assert_eq!(
            (restored.fitted, restored.restored, restored.unresolved),
            (0, 1, 0)
        );

        let mut wrong_topology = GroomRoots::new(reopened.clone());
        wrong_topology.surface(skin, &surface, &[1, 0, 2], Mat4::IDENTITY, -1.0);
        assert_eq!(wrong_topology.root(guide, original), original);
        let unresolved = wrong_topology.finish();
        assert_eq!(unresolved.recipe, reopened);
        assert_eq!(unresolved.unresolved, 1);
    }
}
