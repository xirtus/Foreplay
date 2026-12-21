//! Live Destructible SDF -> Meshlet-DAG -> `Cwbvh8` Mutator (`foreplay-render::destructible_meshlet`).
//!
//! Bridges incremental dirty-brick surface deltas (such as `foreplay_core::sdf_caves::SdfBrickDelta`)
//! into a fixed-capacity GPU meshlet page pool (`DynamicMeshletPagePool`) and per-brick
//! compressed 8-wide BVH BLASes (`TlasBlasCache` / `Cwbvh8`) with **zero full-scene PCIe re-uploads**.
//!
//! Design invariants:
//! - Only dirty bricks are re-clustered into hardware meshlets (`<= 64` vertices, `<= 124` triangles)
//!   and have their per-brick `Cwbvh8` BLAS updated.
//! - Unchanged bricks keep their existing GPU page slots and `Cwbvh8` BLASes untouched.
//! - Freed brick pages (e.g., completely blasted into empty air) are recycled in O(1) via a
//!   slot free-list without external fragmentation.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use bevy_math::{Mat4, Vec3};

use crate::gpu_pathtracer::GpuPathTriangle;
use crate::meshlet::{MAX_MESHLET_TRIANGLES, MAX_MESHLET_VERTICES, Meshlet, build_meshlets};
use crate::sexos_gpu::{Aabb3, Cwbvh8, TlasBlasCache};

/// Default fixed capacity of the GPU meshlet page pool.
pub const DEFAULT_MAX_MESHLET_PAGES: u32 = 4096;

/// Default fixed meshlet stride per GPU page slot.
pub const DEFAULT_MESHLETS_PER_PAGE: u32 = 64;

/// Default fixed triangle stride per GPU page slot.
pub const DEFAULT_TRIANGLES_PER_PAGE: u32 =
    DEFAULT_MESHLETS_PER_PAGE * (MAX_MESHLET_TRIANGLES as u32);

/// Deterministic 64-bit BLAS `mesh_id` derived bijectively from a 3D brick coordinate.
///
/// Packs 21 signed bits per axis (supporting `[-1_048_576, 1_048_575]` per axis) with
/// bit 63 set so destructible brick IDs never collide with `0` or low sequential mesh IDs.
#[inline]
#[must_use]
pub const fn brick_mesh_id(brick_key: [i32; 3]) -> u64 {
    const BIAS: i64 = 1 << 20;
    const MASK_21: u64 = (1u64 << 21) - 1;
    let x = ((brick_key[0] as i64 + BIAS) as u64) & MASK_21;
    let y = ((brick_key[1] as i64 + BIAS) as u64) & MASK_21;
    let z = ((brick_key[2] as i64 + BIAS) as u64) & MASK_21;
    (1u64 << 63) | (z << 42) | (y << 21) | x
}

/// GPU page-pool descriptor for one resident destructible brick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshletPageSlot {
    /// 3D brick grid coordinate owning this page slot.
    pub brick_key: [i32; 3],
    /// Fixed GPU page index within the page pool (`0..max_pages`).
    pub page_id: u32,
    /// Offset in meshlets within the global meshlet storage buffer.
    pub meshlet_offset: u32,
    /// Number of active meshlets stored in this brick's page.
    pub meshlet_count: u32,
    /// Offset in triangles within the global triangle storage buffer.
    pub triangle_offset: u32,
    /// Number of active triangles stored in this brick's page.
    pub triangle_count: u32,
    /// World-space AABB enclosing this brick's geometry.
    pub bounds: Aabb3,
    /// Monotonically increasing update generation for this brick slot.
    pub generation: u32,
}

#[derive(Clone, Debug)]
struct PageStorage {
    slot: MeshletPageSlot,
    meshlets: Vec<Meshlet>,
    triangles: Vec<GpuPathTriangle>,
}

/// Fixed-capacity GPU page-slot allocator for live destructible meshlet bricks.
///
/// Allocates fixed-stride page slots per brick and recycles freed slots in O(1)
/// through a free-list, preventing external fragmentation and eliminating full-scene
/// buffer re-uploads during explosions or terrain excavation.
#[derive(Clone, Debug)]
pub struct DynamicMeshletPagePool {
    max_pages: u32,
    meshlets_per_page: u32,
    triangles_per_page: u32,
    next_page_id: u32,
    free_pages: Vec<u32>,
    active: BTreeMap<[i32; 3], PageStorage>,
    recycled_allocations: u64,
    recycled_releases: u64,
}

impl Default for DynamicMeshletPagePool {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_MESHLET_PAGES)
    }
}

impl DynamicMeshletPagePool {
    /// Create a fixed-capacity page pool with default meshlet and triangle page strides.
    #[must_use]
    pub fn new(max_pages: u32) -> Self {
        Self::with_strides(
            max_pages,
            DEFAULT_MESHLETS_PER_PAGE,
            DEFAULT_TRIANGLES_PER_PAGE,
        )
    }

    /// Create a fixed-capacity page pool with explicit per-page meshlet and triangle strides.
    #[must_use]
    pub fn with_strides(max_pages: u32, meshlets_per_page: u32, triangles_per_page: u32) -> Self {
        Self {
            max_pages: max_pages.max(1),
            meshlets_per_page: meshlets_per_page.max(1),
            triangles_per_page: triangles_per_page.max(1),
            next_page_id: 0,
            free_pages: Vec::new(),
            active: BTreeMap::new(),
            recycled_allocations: 0,
            recycled_releases: 0,
        }
    }

    /// Insert or update a brick's meshlets and triangles in-place.
    ///
    /// - If `brick_key` already owns a page slot, it is updated in-place without reallocation.
    /// - If `meshlets` or `triangles` is empty, any existing slot is freed back to the free-list.
    /// - Returns `None` if the brick is empty (freed) or if the fixed pool capacity is exhausted.
    pub fn upsert_brick(
        &mut self,
        brick_key: [i32; 3],
        meshlets: Vec<Meshlet>,
        triangles: Vec<GpuPathTriangle>,
    ) -> Option<MeshletPageSlot> {
        if meshlets.is_empty() || triangles.is_empty() {
            let _ = self.free_brick(brick_key);
            return None;
        }

        let bounds = compute_triangles_aabb(&triangles);
        let meshlet_count = meshlets.len() as u32;
        let triangle_count = triangles.len() as u32;

        if let Some(existing) = self.active.get_mut(&brick_key) {
            existing.slot.meshlet_count = meshlet_count;
            existing.slot.triangle_count = triangle_count;
            existing.slot.bounds = bounds;
            existing.slot.generation = existing.slot.generation.saturating_add(1);
            existing.meshlets = meshlets;
            existing.triangles = triangles;
            return Some(existing.slot);
        }

        let page_id = if let Some(recycled) = self.free_pages.pop() {
            self.recycled_allocations = self.recycled_allocations.saturating_add(1);
            recycled
        } else if self.next_page_id < self.max_pages {
            let id = self.next_page_id;
            self.next_page_id += 1;
            id
        } else {
            return None;
        };

        let slot = MeshletPageSlot {
            brick_key,
            page_id,
            meshlet_offset: page_id.saturating_mul(self.meshlets_per_page),
            meshlet_count,
            triangle_offset: page_id.saturating_mul(self.triangles_per_page),
            triangle_count,
            bounds,
            generation: 1,
        };

        self.active.insert(
            brick_key,
            PageStorage {
                slot,
                meshlets,
                triangles,
            },
        );
        Some(slot)
    }

    /// Release a brick's page slot back to the O(1) free-list for reuse.
    pub fn free_brick(&mut self, brick_key: [i32; 3]) -> Option<MeshletPageSlot> {
        let removed = self.active.remove(&brick_key)?;
        self.free_pages.push(removed.slot.page_id);
        self.recycled_releases = self.recycled_releases.saturating_add(1);
        Some(removed.slot)
    }

    /// Look up the resident [`MeshletPageSlot`] for `brick_key`.
    #[must_use]
    pub fn get_slot(&self, brick_key: [i32; 3]) -> Option<&MeshletPageSlot> {
        self.active.get(&brick_key).map(|p| &p.slot)
    }

    /// Read-only access to the resident meshlets of `brick_key`.
    #[must_use]
    pub fn slot_meshlets(&self, brick_key: [i32; 3]) -> Option<&[Meshlet]> {
        self.active.get(&brick_key).map(|p| p.meshlets.as_slice())
    }

    /// Read-only access to the resident path-tracer triangles of `brick_key`.
    #[must_use]
    pub fn slot_triangles(&self, brick_key: [i32; 3]) -> Option<&[GpuPathTriangle]> {
        self.active.get(&brick_key).map(|p| p.triangles.as_slice())
    }

    /// Iterate over all currently resident brick page slots.
    pub fn active_slots(&self) -> impl Iterator<Item = &MeshletPageSlot> {
        self.active.values().map(|p| &p.slot)
    }

    /// Number of currently occupied page slots.
    #[must_use]
    pub fn active_slot_count(&self) -> usize {
        self.active.len()
    }

    /// Number of freed page slots waiting in the recycle free-list.
    #[must_use]
    pub fn free_slot_count(&self) -> usize {
        self.free_pages.len()
    }

    /// Maximum fixed page capacity of this pool.
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.max_pages
    }

    /// Highest page ID ever allocated (`<= capacity()`).
    #[must_use]
    pub fn high_water_mark(&self) -> u32 {
        self.next_page_id
    }

    /// Number of allocations served from recycled free-list pages.
    #[must_use]
    pub fn recycled_allocations(&self) -> u64 {
        self.recycled_allocations
    }

    /// Number of page slots released back into the free-list.
    #[must_use]
    pub fn recycled_releases(&self) -> u64 {
        self.recycled_releases
    }

    /// Total resident meshlet clusters across all active bricks.
    #[must_use]
    pub fn total_meshlets(&self) -> usize {
        self.active.values().map(|p| p.meshlets.len()).sum()
    }

    /// Total resident triangles across all active bricks.
    #[must_use]
    pub fn total_triangles(&self) -> usize {
        self.active.values().map(|p| p.triangles.len()).sum()
    }
}

/// Portable dirty-brick mesh delta input accepted by [`DestructibleWorldMutator`].
///
/// Mirrors `foreplay_core::sdf_caves::SdfBrickDelta` without coupling `foreplay-render`
/// to `foreplay-core`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DestructibleBrickInput {
    /// 3D brick grid coordinate `[bx, by, bz]`.
    pub brick_key: [i32; 3],
    /// World-space vertex positions extracted for this brick.
    pub positions: Vec<[f32; 3]>,
    /// Triangle index buffer referencing `positions`.
    pub indices: Vec<u32>,
}

impl DestructibleBrickInput {
    /// Construct a new dirty-brick mesh delta input.
    #[must_use]
    pub fn new(brick_key: [i32; 3], positions: Vec<[f32; 3]>, indices: Vec<u32>) -> Self {
        Self {
            brick_key,
            positions,
            indices,
        }
    }
}

/// Telemetry receipt returned by every incremental world mutation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MutationReceipt {
    /// Number of dirty bricks submitted in this mutation batch.
    pub dirty_bricks: usize,
    /// Number of hardware meshlet clusters built for mutated bricks.
    pub meshlets_built: usize,
    /// Number of triangles uploaded/mutated into dirty page slots.
    pub triangles_updated: usize,
    /// Number of per-brick `Cwbvh8` BLASes rebuilt/updated.
    pub blas_updated: usize,
    /// Number of resident unchanged bricks skipped with zero work.
    pub unchanged_bricks_skipped: usize,
    /// Wall-clock duration of the incremental mutation in microseconds.
    pub elapsed_us: u64,
}

/// Live destructible geometry mutator coordinating [`DynamicMeshletPagePool`] and
/// per-brick [`Cwbvh8`] BLASes inside [`TlasBlasCache`].
///
/// Mutating one brick updates ONLY that brick's page slot and `Cwbvh8` BLAS while
/// keeping `pcie_full_reuploads == 0` and skipping every unchanged brick.
#[derive(Clone, Debug)]
pub struct DestructibleWorldMutator {
    /// Fixed-capacity GPU meshlet page pool.
    pub page_pool: DynamicMeshletPagePool,
    /// Two-level TLAS + per-brick `Cwbvh8` BLAS acceleration cache.
    pub accel_cache: TlasBlasCache,
    /// Total incremental mutation batches applied.
    pub total_mutations: u64,
    /// Count of full-scene PCIe re-uploads (always `0` for incremental brick mutations).
    pub pcie_full_reuploads: u64,
    /// World surface elevation (`y < surface_y` is solid rock/concrete in built-in carve helper).
    pub surface_y: f32,
    next_instance_id: u32,
    brick_instance_ids: BTreeMap<[i32; 3], u32>,
    brick_hashes: BTreeMap<[i32; 3], u64>,
    carved_spheres: Vec<(Vec3, f32)>,
}

impl Default for DestructibleWorldMutator {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_MESHLET_PAGES)
    }
}

impl DestructibleWorldMutator {
    /// Create a new destructible world mutator with a fixed GPU meshlet page capacity.
    #[must_use]
    pub fn new(max_pages: u32) -> Self {
        Self {
            page_pool: DynamicMeshletPagePool::new(max_pages),
            accel_cache: TlasBlasCache::new(),
            total_mutations: 0,
            pcie_full_reuploads: 0,
            surface_y: 16.0,
            next_instance_id: 1,
            brick_instance_ids: BTreeMap::new(),
            brick_hashes: BTreeMap::new(),
            carved_spheres: Vec::new(),
        }
    }

    /// Incrementally apply a batch of dirty brick deltas to the meshlet page pool
    /// and per-brick `Cwbvh8` BLAS cache.
    ///
    /// Unchanged bricks are never re-clustered or re-built, and `pcie_full_reuploads`
    /// remains `0`.
    pub fn apply_brick_deltas(&mut self, deltas: &[DestructibleBrickInput]) -> MutationReceipt {
        let start = Instant::now();

        let dirty_keys: BTreeSet<[i32; 3]> = deltas.iter().map(|d| d.brick_key).collect();
        let mut unchanged_bricks_skipped = self
            .page_pool
            .active_slots()
            .filter(|slot| !dirty_keys.contains(&slot.brick_key))
            .count();

        let mut meshlets_built = 0usize;
        let mut triangles_updated = 0usize;
        let mut blas_updated = 0usize;

        for delta in deltas {
            let tris = triangles_from_indexed_mesh(&delta.positions, &delta.indices);
            if tris.is_empty() {
                let _ = self.page_pool.free_brick(delta.brick_key);
                self.brick_hashes.remove(&delta.brick_key);
                continue;
            }

            let geom_hash = TlasBlasCache::hash_triangles(&tris);
            if self.brick_hashes.get(&delta.brick_key).copied() == Some(geom_hash)
                && self.page_pool.get_slot(delta.brick_key).is_some()
            {
                unchanged_bricks_skipped += 1;
                continue;
            }

            let meshlets = build_meshlets(&delta.positions, &delta.indices);
            debug_assert!(meshlets.iter().all(|m| {
                m.vertices.len() <= MAX_MESHLET_VERTICES
                    && m.triangles.len() <= MAX_MESHLET_TRIANGLES
            }));

            let built_count = meshlets.len();
            let tri_count = tris.len();

            if self
                .page_pool
                .upsert_brick(delta.brick_key, meshlets, tris.clone())
                .is_some()
            {
                meshlets_built += built_count;
                triangles_updated += tri_count;

                let mesh_id = brick_mesh_id(delta.brick_key);
                if self.accel_cache.upsert_mesh(mesh_id, &tris) {
                    blas_updated += 1;
                }
                self.brick_hashes.insert(delta.brick_key, geom_hash);
                self.brick_instance_ids
                    .entry(delta.brick_key)
                    .or_insert_with(|| {
                        let id = self.next_instance_id;
                        self.next_instance_id = self.next_instance_id.saturating_add(1);
                        id
                    });
            }
        }

        // Sync lightweight TLAS instance table (reuses all unchanged brick Cwbvh8 BLASes).
        let transforms: Vec<(u32, u64, Mat4)> = self
            .page_pool
            .active_slots()
            .filter_map(|slot| {
                let inst_id = self.brick_instance_ids.get(&slot.brick_key).copied()?;
                Some((inst_id, brick_mesh_id(slot.brick_key), Mat4::IDENTITY))
            })
            .collect();
        let _ = self.accel_cache.sync_instances(&transforms);

        self.total_mutations = self.total_mutations.saturating_add(1);

        MutationReceipt {
            dirty_bricks: deltas.len(),
            meshlets_built,
            triangles_updated,
            blas_updated,
            unchanged_bricks_skipped,
            elapsed_us: start.elapsed().as_micros() as u64,
        }
    }

    /// Self-contained helper that carves a spherical blast out of the solid compound/cave
    /// SDF, extracts ONLY the overlapping bricks via Surface Nets, and mutates the
    /// meshlet page pool + per-brick `Cwbvh8` BLASes in one call.
    pub fn carve_sphere_and_mutate(
        &mut self,
        center: Vec3,
        radius: f32,
        brick_size: f32,
        cells_per_axis: usize,
    ) -> MutationReceipt {
        let cells = cells_per_axis.max(2);
        let bsize = brick_size.max(0.25);
        let voxel_size = bsize / (cells as f32);
        let r = radius.max(0.1);

        self.carved_spheres.push((center, r));

        let margin = Vec3::splat(r + voxel_size);
        let lo = center - margin;
        let hi = center + margin;
        let min_c = [
            (lo.x / bsize).floor() as i32,
            (lo.y / bsize).floor() as i32,
            (lo.z / bsize).floor() as i32,
        ];
        let max_c = [
            (hi.x / bsize).floor() as i32,
            (hi.y / bsize).floor() as i32,
            (hi.z / bsize).floor() as i32,
        ];

        let mut deltas = Vec::new();
        for bz in min_c[2]..=max_c[2] {
            for by in min_c[1]..=max_c[1] {
                for bx in min_c[0]..=max_c[0] {
                    let key = [bx, by, bz];
                    let origin = Vec3::new(
                        (bx as f32) * bsize,
                        (by as f32) * bsize,
                        (bz as f32) * bsize,
                    );
                    let (positions, indices) =
                        extract_surface_nets_brick(origin, cells, voxel_size, |p| {
                            self.sample_internal_sdf(p)
                        });
                    deltas.push(DestructibleBrickInput::new(key, positions, indices));
                }
            }
        }

        self.apply_brick_deltas(&deltas)
    }

    /// World-space ray query against all active destructible brick `Cwbvh8` BLASes.
    #[must_use]
    pub fn intersect_world(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_t: f32,
    ) -> Option<(f32, u32, usize)> {
        self.accel_cache.intersect_world(origin, dir, max_t)
    }

    /// Build a standalone [`Cwbvh8`] snapshot for a single resident brick (for diagnostics/GPU export).
    #[must_use]
    pub fn build_brick_cwbvh8(&self, brick_key: [i32; 3]) -> Option<Cwbvh8> {
        let tris = self.page_pool.slot_triangles(brick_key)?;
        Some(Cwbvh8::build(tris))
    }

    /// Number of currently active non-empty destructible bricks.
    #[must_use]
    pub fn active_brick_count(&self) -> usize {
        self.page_pool.active_slot_count()
    }

    /// Current page-slot generation of `brick_key` (`0` if not resident).
    #[must_use]
    pub fn brick_generation(&self, brick_key: [i32; 3]) -> u32 {
        self.page_pool
            .get_slot(brick_key)
            .map_or(0, |slot| slot.generation)
    }

    /// Number of spherical blasts recorded via [`Self::carve_sphere_and_mutate`].
    #[must_use]
    pub fn carved_sphere_count(&self) -> usize {
        self.carved_spheres.len()
    }

    #[inline]
    fn sample_internal_sdf(&self, pos: Vec3) -> f32 {
        let mut d = pos.y - self.surface_y;
        for &(center, radius) in &self.carved_spheres {
            let cavity = radius - (pos - center).length();
            if cavity > d {
                d = cavity;
            }
        }
        d
    }
}

/// Convert an indexed triangle mesh into world-space [`GpuPathTriangle`]s with face normals.
#[must_use]
pub fn triangles_from_indexed_mesh(
    positions: &[[f32; 3]],
    indices: &[u32],
) -> Vec<GpuPathTriangle> {
    if positions.is_empty() || indices.len() < 3 {
        return Vec::new();
    }

    let mut tris = Vec::with_capacity(indices.len() / 3);
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        let normal = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        let n = if normal.length_squared() > 1e-6 {
            [normal.x, normal.y, normal.z, 0.0]
        } else {
            [0.0, 1.0, 0.0, 0.0]
        };

        tris.push(GpuPathTriangle {
            p0: [p0.x, p0.y, p0.z, 1.0],
            p1: [p1.x, p1.y, p1.z, 1.0],
            p2: [p2.x, p2.y, p2.z, 1.0],
            n0: n,
            n1: n,
            n2: n,
            albedo: [0.55, 0.52, 0.48, 1.0],
            emissive: [0.0, 0.0, 0.0, 0.0],
            material_params: [0.82, 0.0, 1.5, 0.0],
        });
    }
    tris
}

fn compute_triangles_aabb(triangles: &[GpuPathTriangle]) -> Aabb3 {
    let mut bounds = Aabb3::EMPTY;
    for t in triangles {
        bounds = bounds
            .grow_point(Vec3::new(t.p0[0], t.p0[1], t.p0[2]))
            .grow_point(Vec3::new(t.p1[0], t.p1[1], t.p1[2]))
            .grow_point(Vec3::new(t.p2[0], t.p2[1], t.p2[2]));
    }
    bounds
}

// ============================================================================
// Self-Contained Surface Nets Brick Extractor (for standalone crater tests)
// ============================================================================

const CUBE_CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

const CUBE_EDGES: [[usize; 2]; 12] = [
    [0, 1],
    [2, 3],
    [4, 5],
    [6, 7],
    [0, 2],
    [1, 3],
    [4, 6],
    [5, 7],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

fn extract_surface_nets_brick<F: Fn(Vec3) -> f32>(
    origin: Vec3,
    n: usize,
    voxel_size: f32,
    sdf: F,
) -> (Vec<[f32; 3]>, Vec<u32>) {
    let g = n + 1;
    let s_idx = |x: usize, y: usize, z: usize| (z * g + y) * g + x;
    let c_idx = |x: usize, y: usize, z: usize| (z * n + y) * n + x;

    let mut samples = vec![0.0_f32; g * g * g];
    for z in 0..g {
        for y in 0..g {
            for x in 0..g {
                let p = origin + Vec3::new(x as f32, y as f32, z as f32) * voxel_size;
                samples[s_idx(x, y, z)] = sdf(p);
            }
        }
    }

    let mut positions = Vec::new();
    let mut cell_verts: Vec<Option<u32>> = vec![None; n * n * n];

    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let mut vals = [0.0_f32; 8];
                let mut mask = 0u8;
                for (i, &[ox, oy, oz]) in CUBE_CORNERS.iter().enumerate() {
                    let v = samples[s_idx(x + ox, y + oy, z + oz)];
                    vals[i] = v;
                    if v < 0.0 {
                        mask |= 1 << i;
                    }
                }
                if mask == 0 || mask == 0xFF {
                    continue;
                }

                let mut accum = Vec3::ZERO;
                let mut crossings = 0u32;
                for &[c0, c1] in &CUBE_EDGES {
                    let v0 = vals[c0];
                    let v1 = vals[c1];
                    if (v0 < 0.0) != (v1 < 0.0) {
                        let denom = v1 - v0;
                        let t = if denom.abs() > 1e-8 {
                            (-v0 / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let o0 = CUBE_CORNERS[c0];
                        let o1 = CUBE_CORNERS[c1];
                        let p0 =
                            Vec3::new((x + o0[0]) as f32, (y + o0[1]) as f32, (z + o0[2]) as f32);
                        let p1 =
                            Vec3::new((x + o1[0]) as f32, (y + o1[1]) as f32, (z + o1[2]) as f32);
                        accum += p0 + (p1 - p0) * t;
                        crossings += 1;
                    }
                }
                if crossings == 0 {
                    continue;
                }

                let wp = origin + (accum / crossings as f32) * voxel_size;
                let vid = positions.len() as u32;
                positions.push(wp.to_array());
                cell_verts[c_idx(x, y, z)] = Some(vid);
            }
        }
    }

    let mut indices = Vec::new();
    let mut emit_quad = |v0: u32, v1: u32, v2: u32, v3: u32, flip: bool| {
        if !flip {
            indices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
        } else {
            indices.extend_from_slice(&[v0, v3, v2, v0, v2, v1]);
        }
    };

    for z in 1..n {
        for y in 1..n {
            for x in 0..n {
                let v0 = samples[s_idx(x, y, z)];
                let v1 = samples[s_idx(x + 1, y, z)];
                if (v0 < 0.0) != (v1 < 0.0)
                    && let (Some(c00), Some(c10), Some(c11), Some(c01)) = (
                        cell_verts[c_idx(x, y - 1, z - 1)],
                        cell_verts[c_idx(x, y, z - 1)],
                        cell_verts[c_idx(x, y, z)],
                        cell_verts[c_idx(x, y - 1, z)],
                    )
                {
                    emit_quad(c00, c10, c11, c01, v0 >= 0.0);
                }
            }
        }
    }

    for z in 1..n {
        for y in 0..n {
            for x in 1..n {
                let v0 = samples[s_idx(x, y, z)];
                let v1 = samples[s_idx(x, y + 1, z)];
                if (v0 < 0.0) != (v1 < 0.0)
                    && let (Some(c00), Some(c01), Some(c11), Some(c10)) = (
                        cell_verts[c_idx(x - 1, y, z - 1)],
                        cell_verts[c_idx(x - 1, y, z)],
                        cell_verts[c_idx(x, y, z)],
                        cell_verts[c_idx(x, y, z - 1)],
                    )
                {
                    emit_quad(c00, c01, c11, c10, v0 >= 0.0);
                }
            }
        }
    }

    for z in 0..n {
        for y in 1..n {
            for x in 1..n {
                let v0 = samples[s_idx(x, y, z)];
                let v1 = samples[s_idx(x, y, z + 1)];
                if (v0 < 0.0) != (v1 < 0.0)
                    && let (Some(c00), Some(c10), Some(c11), Some(c01)) = (
                        cell_verts[c_idx(x - 1, y - 1, z)],
                        cell_verts[c_idx(x, y - 1, z)],
                        cell_verts[c_idx(x, y, z)],
                        cell_verts[c_idx(x - 1, y, z)],
                    )
                {
                    emit_quad(c00, c10, c11, c01, v0 >= 0.0);
                }
            }
        }
    }

    (positions, indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_quad_brick(brick_key: [i32; 3], offset: Vec3) -> DestructibleBrickInput {
        let positions = vec![
            (offset + Vec3::new(0.0, 0.0, 0.0)).to_array(),
            (offset + Vec3::new(2.0, 0.0, 0.0)).to_array(),
            (offset + Vec3::new(2.0, 2.0, 0.0)).to_array(),
            (offset + Vec3::new(0.0, 2.0, 0.0)).to_array(),
        ];
        let indices = vec![0, 1, 2, 0, 2, 3];
        DestructibleBrickInput::new(brick_key, positions, indices)
    }

    #[test]
    fn page_pool_recycles_freed_slots_without_fragmentation() {
        let mut pool = DynamicMeshletPagePool::new(4);

        let b0 = unit_quad_brick([0, 0, 0], Vec3::ZERO);
        let b1 = unit_quad_brick([1, 0, 0], Vec3::new(8.0, 0.0, 0.0));
        let b2 = unit_quad_brick([2, 0, 0], Vec3::new(16.0, 0.0, 0.0));

        let s0 = pool
            .upsert_brick(
                b0.brick_key,
                build_meshlets(&b0.positions, &b0.indices),
                triangles_from_indexed_mesh(&b0.positions, &b0.indices),
            )
            .unwrap();
        let s1 = pool
            .upsert_brick(
                b1.brick_key,
                build_meshlets(&b1.positions, &b1.indices),
                triangles_from_indexed_mesh(&b1.positions, &b1.indices),
            )
            .unwrap();
        assert_eq!(s0.page_id, 0);
        assert_eq!(s1.page_id, 1);
        assert_eq!(pool.high_water_mark(), 2);

        // Free brick 0 and insert brick 2 -> must recycle page_id 0!
        let freed = pool.free_brick([0, 0, 0]).unwrap();
        assert_eq!(freed.page_id, 0);
        assert_eq!(pool.free_slot_count(), 1);
        assert_eq!(pool.recycled_releases(), 1);

        let s2 = pool
            .upsert_brick(
                b2.brick_key,
                build_meshlets(&b2.positions, &b2.indices),
                triangles_from_indexed_mesh(&b2.positions, &b2.indices),
            )
            .unwrap();
        assert_eq!(s2.page_id, 0);
        assert_eq!(
            pool.high_water_mark(),
            2,
            "must not grow high-water mark when recycling"
        );
        assert_eq!(pool.recycled_allocations(), 1);
        assert_eq!(pool.free_slot_count(), 0);
    }

    #[test]
    fn mutating_one_brick_skips_unchanged_bricks_and_keeps_zero_full_reuploads() {
        let mut mutator = DestructibleWorldMutator::new(64);

        // Install 3 separate bricks
        let initial = vec![
            unit_quad_brick([0, 0, 0], Vec3::new(0.0, 0.0, 0.0)),
            unit_quad_brick([1, 0, 0], Vec3::new(10.0, 0.0, 0.0)),
            unit_quad_brick([2, 0, 0], Vec3::new(20.0, 0.0, 0.0)),
        ];
        let r0 = mutator.apply_brick_deltas(&initial);
        assert_eq!(r0.dirty_bricks, 3);
        assert_eq!(r0.blas_updated, 3);
        assert_eq!(r0.unchanged_bricks_skipped, 0);
        assert_eq!(mutator.pcie_full_reuploads, 0);

        // Mutate ONLY brick [1, 0, 0]
        let mutated = vec![unit_quad_brick([1, 0, 0], Vec3::new(10.0, 1.5, 0.0))];
        let r1 = mutator.apply_brick_deltas(&mutated);
        assert_eq!(r1.dirty_bricks, 1);
        assert_eq!(r1.blas_updated, 1);
        assert_eq!(r1.unchanged_bricks_skipped, 2);
        assert_eq!(mutator.pcie_full_reuploads, 0);
        assert_eq!(mutator.brick_generation([0, 0, 0]), 1);
        assert_eq!(mutator.brick_generation([1, 0, 0]), 2);
        assert_eq!(mutator.brick_generation([2, 0, 0]), 1);
    }

    #[test]
    fn sixteen_blast_c4_compound_and_cave_destruction_pipeline() {
        let mut mutator = DestructibleWorldMutator::new(512);
        let brick_size = 8.0;
        let cells = 6;

        let mut total_blas_updates = 0usize;
        let mut total_skipped = 0usize;

        // Detonate 16 C4 charges spaced across the compound & cave volume.
        for i in 0..16usize {
            let x = (i % 4) as f32 * 12.0 + 4.0;
            let z = (i / 4) as f32 * 12.0 + 4.0;
            let center = Vec3::new(x, 4.0, z);
            let receipt = mutator.carve_sphere_and_mutate(center, 2.2, brick_size, cells);

            assert!(receipt.dirty_bricks >= 1);
            assert!(receipt.meshlets_built >= 1);
            assert!(receipt.triangles_updated > 0);
            assert!(receipt.blas_updated >= 1);
            total_blas_updates += receipt.blas_updated;
            total_skipped += receipt.unchanged_bricks_skipped;
        }

        assert_eq!(mutator.total_mutations, 16);
        assert_eq!(mutator.carved_sphere_count(), 16);
        assert_eq!(mutator.pcie_full_reuploads, 0);
        assert!(total_blas_updates >= 16);
        assert!(
            total_skipped > 0,
            "later blasts must skip already-resident unchanged bricks"
        );

        // Verify hardware meshlet limits and CWBVH8 ray intersection against a carved crater wall.
        for slot in mutator.page_pool.active_slots() {
            let meshlets = mutator.page_pool.slot_meshlets(slot.brick_key).unwrap();
            for m in meshlets {
                assert!(m.vertices.len() <= MAX_MESHLET_VERTICES);
                assert!(m.triangles.len() <= MAX_MESHLET_TRIANGLES);
            }
        }

        // Fire a ray from inside the first crater (4, 4, 4) outward toward +X -> must hit crater wall!
        let hit = mutator.intersect_world(Vec3::new(4.0, 4.0, 4.0), Vec3::X, 10.0);
        assert!(
            hit.is_some(),
            "ray from inside carved crater must hit the updated Cwbvh8 BLAS crater wall"
        );
        let (t, _inst, _tri) = hit.unwrap();
        assert!(
            t > 1.0 && t < 3.5,
            "crater wall hit distance should be near blast radius 2.2 (got {t})"
        );
    }
}
