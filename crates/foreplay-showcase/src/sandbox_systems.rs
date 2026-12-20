//! Adapters between the pinned generators and the island's shared mesh and support data.

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use causeway::roads::corridor::RoadCorridorStyle;
use foreplay_flora_git::{grow, species};
use rockforge::{RockRecipe, cook_rock_recipe, rock_recipe::RockFormation};

use crate::{
    layout::{Layout, RoadKind},
    mesh::{Content, Mesh, Paint, mat},
    play::world::{Cells, ROAD_RIBBON_LIFT},
    vegetation::cell,
};

/// Use the island's authored woodland clearances and Flora's actual branch and leaf geometry.
pub(crate) fn grow_broadleaves(content: &mut Content) {
    let mut trees = 0;
    for set in &mut content.instanced {
        let (species, seed, height) = match set.name.as_str() {
            "broadleaf_a" => (&species::OAK, 61, 11.0),
            "broadleaf_b" => (&species::BEECH, 62, 9.0),
            "broadleaf_c" => (&species::MAPLE, 63, 14.0),
            _ => continue,
        };
        set.mesh = flora_mesh(&grow::grow(species, seed), species, height);
        trees += set.instances.len();
    }
    eprintln!("[flora] {trees} broadleaf trees use Flora geometry");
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

fn flora_mesh(tree: &grow::TreeModel, species: &species::Species, height: f32) -> Mesh {
    let mut mesh = Mesh::new();
    let scale = height / tree.height.max(0.1);
    for bark in &tree.bark {
        let p = Vec3::from(bark.pos) * scale;
        let uv = Vec2::new(p.z.atan2(p.x) / std::f32::consts::TAU, p.y);
        let paint = Paint::new(mat::BARK, species.bark)
            .ao((bark.wind & 255) as f32 / 255.0)
            .wind(((bark.wind >> 8) & 255) as f32 / 255.0 * 0.16);
        mesh.vertex(p, unpack_oct(bark.normal), uv, &paint);
    }
    // The thickest branches form the first LOD prefix.
    mesh.indices
        .extend_from_slice(&tree.bark_index[..tree.bark_counts[3] as usize]);

    // Use a bounded prefix of the ranked blades with area compensation. The
    // island's existing leaf atlas supplies high-frequency cutout detail.
    let count = tree.leaves.len().min(900);
    let compensation = (tree.leaves.len() as f32 / count.max(1) as f32)
        .sqrt()
        .min(6.0);
    for leaf in &tree.leaves[..count] {
        let n = unpack_oct(leaf.normal);
        let axis = unpack_oct(leaf.axis);
        let side = n.cross(axis).normalize_or(Vec3::X);
        let size = leaf.size * scale * compensation;
        let centre = Vec3::from(leaf.pos) * scale + axis * size * 0.5;
        let half_width = size * (0.35 + 0.27 * ((leaf.wind >> 16) & 255) as f32 / 127.0);
        let paint = Paint::new(mat::FOLIAGE, [0.84, 0.95, 0.79])
            .aux(cell::BROADLEAF as f32)
            .ao(((leaf.rank_ao >> 16) & 255) as f32 / 255.0)
            .wind(0.7);
        let a = mesh.vertex(
            centre - side * half_width - axis * size * 0.5,
            n,
            Vec2::new(0.0, 1.0),
            &paint,
        );
        let b = mesh.vertex(
            centre + side * half_width - axis * size * 0.5,
            n,
            Vec2::ONE,
            &paint,
        );
        let c = mesh.vertex(
            centre + side * half_width + axis * size * 0.5,
            n,
            Vec2::X,
            &paint,
        );
        let d = mesh.vertex(
            centre - side * half_width + axis * size * 0.5,
            n,
            Vec2::ZERO,
            &paint,
        );
        mesh.quad_idx(a, d, c, b);
    }
    mesh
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

/// Cook rock forms inside the placement envelopes already authored for the island.
pub(crate) fn cook_boulders(content: &mut Content) {
    let mut rocks = 0;
    for set in &mut content.instanced {
        let (formation, seed) = match set.name.as_str() {
            "boulder_round" => (RockFormation::RiverCobble, 101),
            "boulder_slab" => (RockFormation::SlateSlabs, 102),
            "boulder_block" => (RockFormation::BlockyGranite, 103),
            "boulder_long" => (RockFormation::LayeredSandstone, 104),
            "boulder_shard" => (RockFormation::ColumnarBasalt, 105),
            "boulder_flat" => (RockFormation::SlateSlabs, 106),
            "boulder_cube" => (RockFormation::Limestone, 107),
            _ => continue,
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
        rocks += set.instances.len();
    }
    eprintln!("[rockforge] {rocks} boulders use RockForge geometry");
}

/// Acceleration over exactly the same triangles that the renderer receives.
pub(crate) struct RoadSupport {
    cells: Cells,
    triangles: Vec<([Vec3; 3], foreplay_gameplay::Surface)>,
}

impl RoadSupport {
    pub(crate) fn at(
        &self,
        point: Vec2,
        terrain: f32,
        max_lift: f32,
    ) -> Option<(f32, foreplay_gameplay::Surface)> {
        self.cells
            .at(point)
            .iter()
            .filter_map(|&id| {
                let ([a, b, c], material) = self.triangles[id as usize];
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
                (u >= -1e-5
                    && v >= -1e-5
                    && u + v <= 1.00001
                    && height > terrain
                    && height - terrain < max_lift)
                    .then_some((height, material))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
    }
}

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
        "[causeway] {} rendered road triangles also provide wheel and player support",
        triangles.len()
    );
    (mesh, RoadSupport { triangles, cells })
}
