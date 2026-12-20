//! Adapters between the pinned generators and the island's shared mesh and support data.

use bevy_math::{Quat, Vec2, Vec3, Vec3Swizzles};
use causeway::roads::corridor::RoadCorridorStyle;
use foreplay_flora_git::{grow, species};
use rockforge::{RockRecipe, cook_rock_recipe, rock_recipe::RockFormation};

use crate::{
    layout::{Layout, RoadKind},
    mesh::{Content, Mesh, Paint, mat},
    play::world::{Cells, ROAD_RIBBON_LIFT},
    vegetation::{bark, cell},
};

pub(crate) struct FloraRecipe {
    pub(crate) name: &'static str,
    species: &'static species::Species,
    seed: u64,
    height: f32,
}

impl FloraRecipe {
    const fn new(
        name: &'static str,
        species: &'static species::Species,
        seed: u64,
        height: f32,
    ) -> Self {
        Self {
            name,
            species,
            seed,
            height,
        }
    }
}

/// Existing island placements with a matching recipe in the pinned Flora revision.
pub(crate) const FLORA_RECIPES: &[FloraRecipe] = &[
    FloraRecipe::new("broadleaf_a", &species::OAK, 61, 11.0),
    FloraRecipe::new("broadleaf_b", &species::BEECH, 62, 9.0),
    FloraRecipe::new("broadleaf_c", &species::MAPLE, 63, 14.0),
    FloraRecipe::new("scots_pine_a", &species::PINE, 24, 19.0),
    FloraRecipe::new("scots_pine_b", &species::PINE, 25, 23.0),
    FloraRecipe::new("fern_a", &species::FERN, 81, 1.2),
    FloraRecipe::new("fern_b", &species::FERN, 82, 0.9),
];

/// Replace the prototypes in place so the authored placements and render flags are retained.
pub(crate) fn grow_island_flora(content: &mut Content) {
    let mut prototypes = 0;
    let mut placements = 0;
    for set in &mut content.instanced {
        let Some(recipe) = FLORA_RECIPES.iter().find(|recipe| recipe.name == set.name) else {
            continue;
        };
        let tree = grow::grow(recipe.species, recipe.seed);
        let mesh = if recipe.species.form == species::Form::Fern {
            flora_fern_mesh(&tree, mesh_bounds(&set.mesh).1.y)
        } else {
            flora_tree_mesh(&tree, recipe, set.mesh.triangle_count())
        };
        if mesh.indices.is_empty() {
            eprintln!("[flora] {} produced no geometry", set.name);
            continue;
        }
        set.mesh = mesh;
        content
            .instanced_providers
            .insert(set.name.clone(), "flora");
        prototypes += 1;
        placements += set.instances.len();
    }
    eprintln!("[flora] {prototypes} prototypes, {placements} placements use Flora geometry");
}

fn unpack_oct(packed: u32) -> Vec3 {
    let component = |x| (f32::from(x as i16) / 32767.0).max(-1.0);
    let x = component(packed);
    let z = component(packed >> 16);
    let y = 1.0 - x.abs() - z.abs();
    let n = if y >= 0.0 {
        Vec3::new(x, y, z)
    } else {
        Vec3::new((1.0 - z.abs()).copysign(x), y, (1.0 - x.abs()).copysign(z))
    };
    n.normalize_or(Vec3::Y)
}

fn flora_tree_mesh(tree: &grow::TreeModel, recipe: &FloraRecipe, legacy_triangles: usize) -> Mesh {
    let scale = recipe.height / tree.height.max(0.1);
    let pine = recipe.species.leaf == species::LeafShape::PineTuft;
    let mut mesh = if pine {
        let Some(trunk) = flora_pine_trunk(tree, scale, legacy_triangles / 2) else {
            return Mesh::new();
        };
        trunk
    } else {
        flora_broadleaf_bark(tree, recipe.species.bark, scale)
    };

    // Use a bounded prefix of the ranked blades with area compensation. The
    // island's existing leaf atlas supplies high-frequency cutout detail.
    let leaf_budget = if pine {
        (legacy_triangles - mesh.triangle_count()) / 2
    } else {
        900
    };
    let (atlas_cell, tint) = if pine {
        (cell::PINE_CLUMP, [1.0, 1.0, 1.0])
    } else {
        (cell::BROADLEAF, [0.84, 0.95, 0.79])
    };
    let count = tree.leaves.len().min(leaf_budget);
    let compensation = (tree.leaves.len() as f32 / count.max(1) as f32)
        .sqrt()
        .min(6.0);
    for leaf in &tree.leaves[..count] {
        let n = unpack_oct(leaf.normal);
        let axis = unpack_oct(leaf.axis);
        let size = leaf.size * scale * compensation;
        let base = Vec3::from(leaf.pos) * scale;
        let half_width = size * (0.35 + 0.27 * ((leaf.wind >> 16) & 255) as f32 / 127.0);
        let paint = Paint::new(mat::FOLIAGE, tint)
            .aux(atlas_cell as f32)
            .ao(((leaf.rank_ao >> 16) & 255) as f32 / 255.0)
            .wind(0.7);
        foliage_quad(
            &mut mesh,
            [base, base + axis * size],
            n,
            half_width,
            [1.0, 0.0],
            [&paint, &paint],
        );
    }
    mesh
}

fn flora_bark_paint(color: [f32; 3], wind: u32) -> Paint {
    Paint::new(mat::BARK, color)
        .ao((wind & 255) as f32 / 255.0)
        .wind(((wind >> 8) & 255) as f32 / 255.0 * 0.16)
}

fn flora_broadleaf_bark(tree: &grow::TreeModel, color: [f32; 3], scale: f32) -> Mesh {
    let mut mesh = Mesh::new();
    let mut bark_vertices = vec![None; tree.bark.len()];
    for &index in &tree.bark_index[..tree.bark_counts[3] as usize] {
        let index = index as usize;
        let vertex = *bark_vertices[index].get_or_insert_with(|| {
            let branch = tree.bark[index];
            let p = Vec3::from(branch.pos) * scale;
            let uv = Vec2::new(p.z.atan2(p.x) / std::f32::consts::TAU, p.y);
            mesh.vertex(
                p,
                unpack_oct(branch.normal),
                uv,
                &flora_bark_paint(color, branch.wind),
            )
        });
        mesh.indices.push(vertex);
    }
    mesh
}

fn flora_pine_trunk(tree: &grow::TreeModel, scale: f32, triangle_budget: usize) -> Option<Mesh> {
    // The pinned pine model's coarsest bark tier is a single leader tube.
    // Sample its rings over the full height. Truncating the index list would
    // leave its high canopy floating above an incomplete trunk.
    let trunk = &tree.bark_index[..tree.bark_counts[3] as usize];
    let &[first, next_ring, next_side, ..] = trunk else {
        return None;
    };
    let stride = next_ring.checked_sub(first)? as usize;
    if !(4..=17).contains(&stride) || next_side != first + 1 {
        return None;
    }
    let source_sides = stride - 1;
    let source_segments = trunk.len() / (6 * source_sides);
    let last_vertex = first as usize + (source_segments + 1) * stride - 1;
    if last_vertex >= tree.bark.len() || trunk.last().copied() != Some(last_vertex as u32) {
        return None;
    }
    let sides = source_sides.min(6);
    let segments = source_segments.min(triangle_budget / (2 * sides));
    if segments == 0 {
        return None;
    }

    let mut mesh = Mesh::new();
    for row in 0..=segments {
        let ring = first as usize + row * source_segments / segments * stride;
        for side in 0..=sides {
            let branch = tree.bark[ring + side * source_sides / sides];
            let p = Vec3::from(branch.pos) * scale;
            let uv = Vec2::new(side as f32 / sides as f32, p.y);
            let paint = flora_bark_paint(species::PINE.bark, branch.wind).aux(bark::PINE_PLATES);
            mesh.vertex(p, unpack_oct(branch.normal), uv, &paint);
        }
    }
    let row = sides as u32 + 1;
    for span in 0..segments as u32 {
        for side in 0..sides as u32 {
            let a = span * row + side;
            mesh.quad_idx(a, a + row, a + row + 1, a + 1);
        }
    }
    Some(mesh)
}

fn flora_fern_mesh(tree: &grow::TreeModel, height: f32) -> Mesh {
    // Flora emits four sections per arch. Its segments include 15% overlap for
    // independent cutouts. Here the island atlas spans the full frond, so join
    // the sections at the native step and sample a quarter of the art per step.
    const SECTIONS: f32 = 4.0;
    const STEP_FRACTION: f32 = 1.0 / 1.15;
    let top = tree
        .leaves
        .iter()
        .map(|leaf| leaf.pos[1] + unpack_oct(leaf.axis).y * leaf.size * STEP_FRACTION)
        .fold(0.1, f32::max);
    let scale = height / top;
    let mut mesh = Mesh::new();
    for leaf in &tree.leaves {
        let n = unpack_oct(leaf.normal);
        let axis = unpack_oct(leaf.axis);
        let base = Vec3::from(leaf.pos) * scale;
        let step = leaf.size * scale * STEP_FRACTION;
        // Flora's flex byte encodes 0.4 + 0.6 times the section centre.
        let flex = (leaf.wind & 255) as f32 / 255.0;
        let section = ((flex - 0.4) / 0.6 * SECTIONS)
            .floor()
            .clamp(0.0, SECTIONS - 1.0);
        let t = [section / SECTIONS, (section + 1.0) / SECTIONS];
        let paint = Paint::new(mat::FOLIAGE, [1.0, 1.0, 1.0])
            .aux(cell::FERN as f32)
            .ao(((leaf.rank_ao >> 16) & 255) as f32 / 255.0);
        foliage_quad(
            &mut mesh,
            [base, base + axis * step],
            n,
            step * SECTIONS * 0.30,
            [1.0 - t[0], 1.0 - t[1]],
            [&paint.wind(t[0]), &paint.wind(t[1])],
        );
    }
    mesh
}

fn foliage_quad(
    mesh: &mut Mesh,
    points: [Vec3; 2],
    normal: Vec3,
    half_width: f32,
    v: [f32; 2],
    paint: [&Paint; 2],
) {
    let side = normal.cross(points[1] - points[0]).normalize_or(Vec3::X) * half_width;
    let a = mesh.vertex(points[0] - side, normal, Vec2::new(0.0, v[0]), paint[0]);
    let b = mesh.vertex(points[0] + side, normal, Vec2::new(1.0, v[0]), paint[0]);
    let c = mesh.vertex(points[1] + side, normal, Vec2::new(1.0, v[1]), paint[1]);
    let d = mesh.vertex(points[1] - side, normal, Vec2::new(0.0, v[1]), paint[1]);
    mesh.quad_idx(a, d, c, b);
}

fn mesh_bounds(mesh: &Mesh) -> (Vec3, Vec3) {
    mesh.vertices.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), v| {
            let p = Vec3::from(v.pos);
            (lo.min(p), hi.max(p))
        },
    )
}

#[cfg(test)]
mod flora_tests {
    use super::*;

    #[test]
    fn flora_replaces_only_matching_island_prototypes() {
        let layout = Layout::new();
        let mut content = crate::vegetation::build(&layout);
        let legacy = content.instanced.clone();
        grow_island_flora(&mut content);

        assert_eq!(content.instanced_providers.len(), FLORA_RECIPES.len());
        assert_eq!(content.instanced.len(), legacy.len());
        for (before, after) in legacy.iter().zip(&content.instanced) {
            let name = &after.name;
            assert_eq!(before.name, *name);
            assert_eq!(before.casts_shadow, after.casts_shadow, "{name}");
            assert_eq!(before.instances.len(), after.instances.len(), "{name}");
            for (before, after) in before.instances.iter().zip(&after.instances) {
                assert_eq!(before.matrix(), after.matrix(), "{name}");
                assert_eq!(before.tint, after.tint, "{name}");
                assert_eq!(before.phase, after.phase, "{name}");
            }

            let Some(recipe) = FLORA_RECIPES.iter().find(|recipe| recipe.name == *name) else {
                assert!(!content.instanced_providers.contains_key(name), "{name}");
                assert_eq!(before.mesh.indices, after.mesh.indices, "{name}");
                assert_eq!(
                    before.mesh.vertices.len(),
                    after.mesh.vertices.len(),
                    "{name}"
                );
                continue;
            };
            assert_eq!(
                content.instanced_providers.get(name),
                Some(&"flora"),
                "{name}"
            );
            assert!(!after.instances.is_empty(), "{name}");
            assert_ne!(before.mesh.indices, after.mesh.indices, "{name}");
            assert!(
                after
                    .mesh
                    .indices
                    .iter()
                    .all(|&i| (i as usize) < after.mesh.vertices.len()),
                "{name}"
            );
            assert!(
                after
                    .mesh
                    .vertices
                    .iter()
                    .all(|v| Vec3::from(v.pos).is_finite()),
                "{name}"
            );

            let fern = recipe.species.form == species::Form::Fern;
            let pine = recipe.species.leaf == species::LeafShape::PineTuft;
            if fern || pine {
                assert!(
                    after.mesh.triangle_count() <= before.mesh.triangle_count(),
                    "{name}"
                );
            }
            if fern {
                assert!(!after.casts_shadow, "{name}");
                assert!(
                    after
                        .mesh
                        .vertices
                        .iter()
                        .all(|v| v.mat == mat::FOLIAGE && v.aux == cell::FERN as f32),
                    "{name}"
                );
                assert!(
                    (mesh_bounds(&before.mesh).1.y - mesh_bounds(&after.mesh).1.y).abs() < 0.01,
                    "{name}"
                );
            }
            if pine {
                let top = after
                    .mesh
                    .vertices
                    .iter()
                    .filter(|v| v.mat == mat::BARK)
                    .map(|v| v.pos[1])
                    .fold(0.0, f32::max);
                assert!(
                    top > recipe.height * 0.90,
                    "{name}: leader only reaches {top} m"
                );
                assert!(
                    after
                        .mesh
                        .vertices
                        .iter()
                        .any(|v| v.mat == mat::BARK && v.aux == bark::PINE_PLATES),
                    "{name}"
                );
                assert!(
                    after
                        .mesh
                        .vertices
                        .iter()
                        .any(|v| v.mat == mat::FOLIAGE && v.aux == cell::PINE_CLUMP as f32),
                    "{name}"
                );
            }
            eprintln!(
                "[flora] {name}: {} instances, {} -> {} triangles per mesh",
                after.instances.len(),
                before.mesh.triangle_count(),
                after.mesh.triangle_count()
            );
        }
        let mut scene = crate::scene::Scene {
            layout,
            content,
            roads: Mesh::new(),
            inland_water: Mesh::new(),
            atlas: image::RgbaImage::default(),
        };
        let options = crate::launch::LaunchOptions {
            plugins: Some(vec!["flora".into()]),
            ..Default::default()
        };
        assert!(crate::asset_receipt::verify_scene(&scene, &options).is_ok());
        scene.content.instanced_providers.remove("scots_pine_a");
        assert_eq!(
            crate::asset_receipt::verify_scene(&scene, &options).unwrap_err(),
            "Fernbank requires flora geometry for scots_pine_a",
        );
    }
}

/// Cook rock forms inside the placement envelopes already authored for the island.
pub(crate) const ROCKFORGE_RECIPES: &[(&str, RockFormation, u64)] = &[
    ("boulder_round", RockFormation::RiverCobble, 101),
    ("boulder_slab", RockFormation::SlateSlabs, 102),
    ("boulder_block", RockFormation::BlockyGranite, 103),
    ("boulder_long", RockFormation::LayeredSandstone, 104),
    ("boulder_shard", RockFormation::ColumnarBasalt, 105),
    ("boulder_flat", RockFormation::SlateSlabs, 106),
    ("boulder_cube", RockFormation::Limestone, 107),
];

pub(crate) fn cook_boulders(content: &mut Content) {
    let mut rocks = 0;
    for set in &mut content.instanced {
        let Some(&(_, formation, seed)) = ROCKFORGE_RECIPES.iter().find(|(name, _, _)| *name == set.name) else {
            continue;
        };
        let mut recipe = RockRecipe::preset(formation, 2.0, 1.5, seed);
        recipe.subdivisions = 10;
        let pieces = cook_rock_recipe(&recipe).unwrap_or_else(|error| {
            panic!("invalid bundled RockForge preset {}: {error}", set.name)
        });
        let mut mesh = Mesh::new();
        for part in pieces {
            let base = mesh.vertices.len() as u32;
            for v in part.mesh.vertices {
                let p = v.position + part.world_offset;
                let tint = 0.8 + v.strata * 0.16 + v.mineral * 0.1;
                let paint =
                    Paint::new(mat::ROCK, [tint, tint * 0.95, tint * 0.87]).ao(v.crevice_ao);
                mesh.vertex(p, v.normal, p.xz(), &paint);
            }
            mesh.indices
                .extend(part.mesh.indices.into_iter().map(|i| base + i));
        }
        let (lo, hi) = mesh_bounds(&mesh);
        let (old_lo, old_hi) = mesh_bounds(&set.mesh);
        let scale = (old_hi - old_lo) / (hi - lo).max(Vec3::splat(1e-4));
        for v in &mut mesh.vertices {
            v.pos = ((Vec3::from(v.pos) - lo) * scale + old_lo).to_array();
            v.normal = (Vec3::from(v.normal) / scale)
                .normalize_or(Vec3::Y)
                .to_array();
        }
        set.mesh = mesh;
        content.instanced_providers.insert(set.name.clone(), "rockforge");
        rocks += set.instances.len();
    }
    eprintln!("[rockforge] {rocks} boulders use RockForge geometry");
}

/// Acceleration over exactly the same triangles that the renderer receives.
pub(crate) struct RoadSupport {
    cells: Cells,
    triangles: Vec<([Vec3; 3], foreplay_gameplay::Surface)>,
    roads: usize,
    bridge_decks: usize,
}

impl RoadSupport {
    /// Indexed surface triangles for carriageways, bridge decks and approaches.
    pub(crate) fn triangle_counts(&self) -> (usize, usize, usize) {
        (self.roads, self.bridge_decks, self.triangles.len() - self.roads - self.bridge_decks)
    }

    pub(crate) fn at(
        &self,
        point: Vec2,
        terrain: f32,
        max_lift: f32,
    ) -> Option<(f32, foreplay_gameplay::Surface)> {
        self.top(point, terrain, terrain + max_lift, 0..self.roads)
    }

    /// A bridge is a separate level. Query with the caller's vertical
    /// reach so people and vehicles in the river can stay under the deck.
    pub(crate) fn crossing_at(
        &self,
        point: Vec2,
        terrain: f32,
        ceiling: f32,
    ) -> Option<(f32, foreplay_gameplay::Surface)> {
        self.top(point, terrain, ceiling, self.roads..self.triangles.len())
    }

    fn top(
        &self,
        point: Vec2,
        terrain: f32,
        ceiling: f32,
        triangles: std::ops::Range<usize>,
    ) -> Option<(f32, foreplay_gameplay::Surface)> {
        self.cells
            .at(point)
            .iter()
            .map(|&id| id as usize)
            .filter(|id| triangles.contains(id))
            .filter_map(|id| {
                let ([a, b, c], material) = self.triangles[id];
                let ab = b.xz() - a.xz();
                let ac = c.xz() - a.xz();
                let q = point - a.xz();
                let det = ab.perp_dot(ac);
                if det.abs() < 1e-7 {
                    return None;
                }
                let u = q.perp_dot(ac) / det;
                let v = ab.perp_dot(q) / det;
                let height = a.y + u * (b.y - a.y) + v * (c.y - a.y);
                (u >= -1e-5 && v >= -1e-5 && u + v <= 1.00001 && height > terrain && height <= ceiling)
                    .then_some((height, material))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
    }
}

/// Stone arch carriageway dimensions shared with the harbour builder.
pub(crate) const BRIDGE_HALF_WIDTH: f32 = 3.5;
pub(crate) const BRIDGE_SURFACE_OFFSET: f32 = -0.04;
pub(crate) const BRIDGE_PAINT: Paint = Paint::new(mat::COBBLE, [0.7, 0.68, 0.64]);

/// Fit Causeway cross-sections to the authored centres, preserving bridges and route endpoints.
pub(crate) fn cook_roads(layout: &Layout) -> (Mesh, RoadSupport) {
    let mut mesh = Mesh::new();
    for road in &layout.roads {
        let (style, material) = match road.kind {
            RoadKind::Asphalt => (RoadCorridorStyle::ASPHALT_ROAD, mat::ASPHALT),
            RoadKind::Lane => (RoadCorridorStyle::COBBLE_LANE, mat::COBBLE),
            _ => continue,
        };
        let n = road.pts.len();
        if n < 2 {
            continue;
        }
        let length = n + usize::from(road.closed);
        let half = road.width * 0.5;
        let shoulder = style.shoulder_m;
        let offsets = [
            -half - shoulder - 0.9,
            -half - shoulder,
            -half,
            -half * 0.5,
            0.0,
            half * 0.5,
            half,
            half + shoulder,
            half + shoulder + 0.9,
        ];
        let mut chainage = 0.0;
        for row in 0..length {
            let i = row % n;
            let center = road.pts[i];
            let prev = if row > 0 || road.closed {
                road.pts[(i + n - 1) % n]
            } else {
                center
            };
            let next = if i + 1 < n || road.closed {
                road.pts[(i + 1) % n]
            } else {
                center
            };
            let dir = (next - prev).xz().normalize_or(Vec2::X);
            let side = Vec2::new(-dir.y, dir.x);
            if row != 0 {
                chainage += (center - prev).xz().length();
            }
            let base = mesh.vertices.len() as u32;
            for offset in offsets {
                let xz = center.xz() + side * offset;
                let section = style.cross_section(chainage, offset, half);
                let deck = center.y + ROAD_RIBBON_LIFT;
                let terrain = layout.h(xz.x, xz.y);
                let outside = (offset.abs() - half).max(0.0);
                let edge = (outside / (shoulder + 0.9)).min(1.0);
                let capped_deck = deck + 0.07 * (1.0 - (offset.abs() / half).min(1.0).powi(2));
                let height = capped_deck
                    + (terrain.min(deck) - 0.06 - capped_deck) * edge
                    + section.relief_m * (1.0 - edge);
                let tint = 1.0 - edge * (0.16 + section.drainage * 0.14);
                let paint = Paint::new(material, [tint; 3]);
                let uv = if material == mat::COBBLE {
                    xz
                } else {
                    Vec2::new(offset, chainage)
                };
                mesh.vertex(Vec3::new(xz.x, height, xz.y), Vec3::Y, uv, &paint);
            }
            if row != 0 {
                let stride = offsets.len() as u32;
                for col in 0..stride - 1 {
                    let a = base + col - stride;
                    let b = base + col;
                    mesh.quad_idx(a, b, b + 1, a + 1);
                }
            }
        }
    }
    let roads = mesh.triangle_count();
    let (bridge_decks, bridge_approaches) = cook_bridge_surfaces(layout, &mut mesh);
    mesh.recompute_normals();
    let mut cells = Cells::new();
    let triangles: Vec<_> = mesh
        .indices
        .chunks_exact(3)
        .enumerate()
        .map(|(index, tri)| {
            let [a, b, c] = std::array::from_fn(|i| Vec3::from(mesh.vertices[tri[i] as usize].pos));
            cells.insert(
                index as u32,
                a.xz().min(b.xz()).min(c.xz()),
                a.xz().max(b.xz()).max(c.xz()),
            );
            let surface = if mesh.vertices[tri[0] as usize].mat == mat::COBBLE {
                foreplay_gameplay::Surface::Cobble
            } else {
                foreplay_gameplay::Surface::Asphalt
            };
            ([a, b, c], surface)
        })
        .collect();
    eprintln!(
        "[causeway] {roads} road, {bridge_decks} bridge deck and {bridge_approaches} bridge approach triangles provide render and gameplay support"
    );
    (mesh, RoadSupport { triangles, cells, roads, bridge_decks })
}

fn cook_bridge_surfaces(layout: &Layout, mesh: &mut Mesh) -> (usize, usize) {
    let initial = mesh.triangle_count();
    let mut approaches = Vec::new();
    for &(center, yaw, span) in &layout.bridges {
        let rotation = Quat::from_rotation_y(yaw);
        let along = rotation * Vec3::Z;
        let side = rotation * Vec3::X * BRIDGE_HALF_WIDTH;
        let half_length = span * 0.5 + 6.0;
        let deck = center + Vec3::Y * BRIDGE_SURFACE_OFFSET;
        let start = deck - along * half_length;
        let end = deck + along * half_length;
        mesh.quad_metric([start - side, end - side, end + side, start + side], &BRIDGE_PAINT);

        for sign in [-1.0, 1.0] {
            let edge = deck + along * (sign * half_length);
            let mut bank = edge + along * (sign * 7.0);
            let end_lift = deck.y - layout.h(edge.x, edge.z);
            bank.y = layout.h(bank.x, bank.z) + 0.02;
            if (0.08..1.2).contains(&end_lift) && bank.y < deck.y {
                approaches.push(if sign > 0.0 { (edge, bank, side) } else { (bank, edge, side) });
            }
        }
    }
    let decks = mesh.triangle_count() - initial;
    let paint = Paint::new(mat::ASPHALT, [0.88; 3]);
    for (start, end, side) in approaches {
        let length = (end - start).xz().length();
        let hw = BRIDGE_HALF_WIDTH;
        mesh.quad(
            [start - side, end - side, end + side, start + side],
            [Vec2::new(-hw, 0.0), Vec2::new(-hw, length), Vec2::new(hw, length), Vec2::new(hw, 0.0)],
            &paint,
        );
    }
    (decks, mesh.triangle_count() - initial - decks)
}
