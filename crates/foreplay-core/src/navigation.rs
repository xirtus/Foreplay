//! TileMapLayer, GridMap, and 2D/3D Navigation Servers (AStarGrid2D & NavMesh3D).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

// -----------------------------------------------------------------------------
// 2D TileMapLayer & 3D GridMap Sparse Storage
// -----------------------------------------------------------------------------

/// Single tile cell placed inside a `TileMapLayer`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TileCell {
    pub source_id: i32,
    pub atlas_coords: [i32; 2],
    pub alternative_tile: i32,
    pub terrain_mask: u16,
}

impl TileCell {
    pub fn new(source_id: i32, atlas_coords: [i32; 2]) -> Self {
        Self {
            source_id,
            atlas_coords,
            alternative_tile: 0,
            terrain_mask: 0,
        }
    }
}

/// Sparse 2D TileMap Layer storing cell data and terrain autotile matching.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct TileMapLayer {
    pub cells: BTreeMap<[i32; 2], TileCell>,
}

impl TileMapLayer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_cell(&mut self, coords: [i32; 2], cell: TileCell) {
        self.cells.insert(coords, cell);
    }

    pub fn get_cell(&self, coords: [i32; 2]) -> Option<&TileCell> {
        self.cells.get(&coords)
    }

    pub fn remove_cell(&mut self, coords: [i32; 2]) -> Option<TileCell> {
        self.cells.remove(&coords)
    }

    pub fn len(&self) -> usize {
        self.cells.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// Resolves an autotile atlas coordinate from a 4-bit cardinal or 8-bit surrounding terrain bitmask.
    /// Bit flags: 1 = North, 2 = East, 4 = South, 8 = West.
    pub fn autotile_lookup(surrounding_cardinal_mask: u8) -> [i32; 2] {
        match surrounding_cardinal_mask & 0x0F {
            0b0000 => [0, 0], // Isolated tile
            0b0001 => [0, 1], // N
            0b0010 => [1, 0], // E
            0b0011 => [1, 1], // NE corner
            0b0100 => [0, 2], // S
            0b0101 => [0, 3], // N-S vertical corridor
            0b0110 => [1, 2], // SE corner
            0b0111 => [1, 3], // E-T-junction
            0b1000 => [2, 0], // W
            0b1001 => [2, 1], // NW corner
            0b1010 => [3, 0], // E-W horizontal corridor
            0b1011 => [3, 1], // N-T-junction
            0b1100 => [2, 2], // SW corner
            0b1101 => [2, 3], // W-T-junction
            0b1110 => [3, 2], // S-T-junction
            0b1111 => [3, 3], // Full center 4-way cross
            _ => [0, 0],
        }
    }
}

/// Single 3D voxel block cell placed inside a `GridMap`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GridCell {
    pub item: i32,
    pub orientation: u8,
}

impl GridCell {
    pub fn new(item: i32) -> Self {
        Self {
            item,
            orientation: 0,
        }
    }
}

/// Sparse 3D GridMap storing block cell placements.
#[derive(Clone, PartialEq, Debug)]
pub struct GridMap {
    pub cell_size: [f32; 3],
    pub cells: BTreeMap<[i32; 3], GridCell>,
}

impl Default for GridMap {
    fn default() -> Self {
        Self {
            cell_size: [2.0, 2.0, 2.0],
            cells: BTreeMap::new(),
        }
    }
}

impl GridMap {
    pub fn new(cell_size: [f32; 3]) -> Self {
        Self {
            cell_size,
            cells: BTreeMap::new(),
        }
    }

    pub fn set_cell(&mut self, coords: [i32; 3], cell: GridCell) {
        self.cells.insert(coords, cell);
    }

    pub fn get_cell(&self, coords: [i32; 3]) -> Option<&GridCell> {
        self.cells.get(&coords)
    }

    pub fn remove_cell(&mut self, coords: [i32; 3]) -> Option<GridCell> {
        self.cells.remove(&coords)
    }

    /// Converts integer block coordinates into world 3D position (cell center).
    pub fn map_to_world(&self, coords: [i32; 3]) -> [f32; 3] {
        [
            (coords[0] as f32 + 0.5) * self.cell_size[0],
            (coords[1] as f32 + 0.5) * self.cell_size[1],
            (coords[2] as f32 + 0.5) * self.cell_size[2],
        ]
    }

    /// Converts world 3D position into integer block grid coordinates.
    pub fn world_to_map(&self, pos: [f32; 3]) -> [i32; 3] {
        [
            (pos[0] / self.cell_size[0]).floor() as i32,
            (pos[1] / self.cell_size[1]).floor() as i32,
            (pos[2] / self.cell_size[2]).floor() as i32,
        ]
    }
}

// -----------------------------------------------------------------------------
// NavigationServer2D (AStarGrid2D)
// -----------------------------------------------------------------------------

/// Octile diagonal pathfinding movement policy.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DiagonalMode {
    #[default]
    Always,
    Never,
    OnlyIfNoObstacles,
}

/// 2D Grid-based pathfinder matching Godot 4's `AStarGrid2D`.
#[derive(Clone, PartialEq, Debug)]
pub struct AStarGrid2D {
    pub region_min: [i32; 2],
    pub region_max: [i32; 2],
    pub cell_size: [f32; 2],
    pub solid_cells: BTreeSet<[i32; 2]>,
    pub weight_scale: BTreeMap<[i32; 2], f32>,
    pub diagonal_mode: DiagonalMode,
}

impl Default for AStarGrid2D {
    fn default() -> Self {
        Self {
            region_min: [0, 0],
            region_max: [64, 64],
            cell_size: [32.0, 32.0],
            solid_cells: BTreeSet::new(),
            weight_scale: BTreeMap::new(),
            diagonal_mode: DiagonalMode::Always,
        }
    }
}

impl AStarGrid2D {
    pub fn new(min: [i32; 2], max: [i32; 2], cell_size: [f32; 2]) -> Self {
        Self {
            region_min: min,
            region_max: max,
            cell_size,
            solid_cells: BTreeSet::new(),
            weight_scale: BTreeMap::new(),
            diagonal_mode: DiagonalMode::Always,
        }
    }

    pub fn set_point_solid(&mut self, point: [i32; 2], solid: bool) {
        if solid {
            self.solid_cells.insert(point);
        } else {
            self.solid_cells.remove(&point);
        }
    }

    pub fn is_point_solid(&self, point: [i32; 2]) -> bool {
        self.solid_cells.contains(&point)
    }

    pub fn set_point_weight(&mut self, point: [i32; 2], weight: f32) {
        self.weight_scale.insert(point, weight.max(1.0));
    }

    pub fn is_in_bounds(&self, p: [i32; 2]) -> bool {
        p[0] >= self.region_min[0]
            && p[0] <= self.region_max[0]
            && p[1] >= self.region_min[1]
            && p[1] <= self.region_max[1]
    }

    /// Finds the shortest walkable path in grid coordinates using A* with octile distance heuristic.
    pub fn find_path(&self, start: [i32; 2], target: [i32; 2]) -> Option<Vec<[i32; 2]>> {
        if !self.is_in_bounds(start) || !self.is_in_bounds(target) {
            return None;
        }
        if self.is_point_solid(start) || self.is_point_solid(target) {
            return None;
        }
        if start == target {
            return Some(vec![start]);
        }

        #[derive(Copy, Clone, PartialEq)]
        struct NodeState {
            f_score: f32,
            g_score: f32,
            pos: [i32; 2],
        }

        impl Eq for NodeState {}

        impl Ord for NodeState {
            fn cmp(&self, other: &Self) -> Ordering {
                other.f_score.partial_cmp(&self.f_score).unwrap_or(Ordering::Equal)
            }
        }

        impl PartialOrd for NodeState {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let mut dist: BTreeMap<[i32; 2], f32> = BTreeMap::new();
        let mut parent: BTreeMap<[i32; 2], [i32; 2]> = BTreeMap::new();
        let mut heap: BinaryHeap<NodeState> = BinaryHeap::new();

        dist.insert(start, 0.0);
        heap.push(NodeState {
            f_score: 0.0,
            g_score: 0.0,
            pos: start,
        });

        let neighbors_deltas: &[([i32; 2], f32)] = match self.diagonal_mode {
            DiagonalMode::Never => &[
                ([1, 0], 1.0),
                ([-1, 0], 1.0),
                ([0, 1], 1.0),
                ([0, -1], 1.0),
            ],
            DiagonalMode::Always | DiagonalMode::OnlyIfNoObstacles => &[
                ([1, 0], 1.0),
                ([-1, 0], 1.0),
                ([0, 1], 1.0),
                ([0, -1], 1.0),
                ([1, 1], std::f32::consts::SQRT_2),
                ([-1, 1], std::f32::consts::SQRT_2),
                ([1, -1], std::f32::consts::SQRT_2),
                ([-1, -1], std::f32::consts::SQRT_2),
            ],
        };

        while let Some(NodeState {
            f_score: _,
            g_score,
            pos,
        }) = heap.pop()
        {
            if pos == target {
                let mut path = Vec::new();
                let mut curr = target;
                path.push(curr);
                while let Some(&p) = parent.get(&curr) {
                    path.push(p);
                    curr = p;
                }
                path.reverse();
                return Some(path);
            }

            if let Some(&best) = dist.get(&pos)
                && g_score > best
            {
                continue;
            }

            for &(delta, base_step_cost) in neighbors_deltas {
                let next_pos = [pos[0] + delta[0], pos[1] + delta[1]];
                if !self.is_in_bounds(next_pos) || self.is_point_solid(next_pos) {
                    continue;
                }

                // If OnlyIfNoObstacles, verify adjacent cardinals aren't solid
                if self.diagonal_mode == DiagonalMode::OnlyIfNoObstacles
                    && delta[0] != 0
                    && delta[1] != 0
                {
                    let side1 = [pos[0] + delta[0], pos[1]];
                    let side2 = [pos[0], pos[1] + delta[1]];
                    if self.is_point_solid(side1) || self.is_point_solid(side2) {
                        continue;
                    }
                }

                let weight = self.weight_scale.get(&next_pos).copied().unwrap_or(1.0);
                let next_cost = g_score + base_step_cost * weight;

                if next_cost < dist.get(&next_pos).copied().unwrap_or(f32::INFINITY) {
                    dist.insert(next_pos, next_cost);
                    parent.insert(next_pos, pos);

                    // Octile heuristic
                    let dx = (target[0] - next_pos[0]).abs() as f32;
                    let dy = (target[1] - next_pos[1]).abs() as f32;
                    let h = (dx + dy) + (std::f32::consts::SQRT_2 - 2.0) * dx.min(dy);

                    heap.push(NodeState {
                        f_score: next_cost + h,
                        g_score: next_cost,
                        pos: next_pos,
                    });
                }
            }
        }

        None
    }

    /// World-space path lookup mapping cell centers to [f32; 2].
    pub fn find_path_world(&self, start: [f32; 2], target: [f32; 2]) -> Option<Vec<[f32; 2]>> {
        let grid_start = [
            (start[0] / self.cell_size[0]).floor() as i32,
            (start[1] / self.cell_size[1]).floor() as i32,
        ];
        let grid_target = [
            (target[0] / self.cell_size[0]).floor() as i32,
            (target[1] / self.cell_size[1]).floor() as i32,
        ];

        let path = self.find_path(grid_start, grid_target)?;
        let mut world_path = Vec::with_capacity(path.len());
        for p in path {
            world_path.push([
                (p[0] as f32 + 0.5) * self.cell_size[0],
                (p[1] as f32 + 0.5) * self.cell_size[1],
            ]);
        }
        Some(world_path)
    }
}

// -----------------------------------------------------------------------------
// NavigationServer3D (NavMesh3D)
// -----------------------------------------------------------------------------

/// 3D Navigation Mesh consisting of connected convex polygons with A* centroid pathfinding.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct NavMesh3D {
    pub vertices: Vec<[f32; 3]>,
    pub polygons: Vec<Vec<usize>>,
}

impl NavMesh3D {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_polygon(&mut self, polygon_vertices: Vec<[f32; 3]>) -> usize {
        let mut indices = Vec::with_capacity(polygon_vertices.len());
        for v in polygon_vertices {
            // Find existing matching vertex or insert
            let mut found_idx = None;
            for (i, existing) in self.vertices.iter().enumerate() {
                let d2 = (existing[0] - v[0]).powi(2)
                    + (existing[1] - v[1]).powi(2)
                    + (existing[2] - v[2]).powi(2);
                if d2 < 1e-6 {
                    found_idx = Some(i);
                    break;
                }
            }

            let idx = match found_idx {
                Some(i) => i,
                None => {
                    self.vertices.push(v);
                    self.vertices.len() - 1
                }
            };
            indices.push(idx);
        }

        self.polygons.push(indices);
        self.polygons.len() - 1
    }

    pub fn polygon_centroid(&self, poly_idx: usize) -> Option<[f32; 3]> {
        let indices = self.polygons.get(poly_idx)?;
        if indices.is_empty() {
            return None;
        }

        let mut sum = [0.0f32; 3];
        for &idx in indices {
            let v = *self.vertices.get(idx)?;
            sum[0] += v[0];
            sum[1] += v[1];
            sum[2] += v[2];
        }
        let count = indices.len() as f32;
        Some([sum[0] / count, sum[1] / count, sum[2] / count])
    }

    /// Returns the nearest walkable polygon. Prefer containment in XZ, resolving
    /// overlapping floors by height. Off mesh, retain the nearest-centroid fallback.
    pub fn find_closest_polygon(&self, point: [f32; 3]) -> Option<usize> {
        closest(
            self,
            self.polygons
                .iter()
                .enumerate()
                .filter_map(|(i, _)| Face::new(self, i)),
            point,
        )
    }

    /// Only a full boundary edge with opposite interiors forms a portal.
    pub fn are_polygons_adjacent(&self, p0: usize, p1: usize) -> bool {
        let (Some(a), Some(b)) = (Face::new(self, p0), Face::new(self, p1)) else {
            return false;
        };
        self.shared_edge(a, b).is_some()
    }

    fn shared_edge(&self, a: Face, b: Face) -> Option<[usize; 2]> {
        if a.id == b.id {
            return None;
        }
        a.edges(self).find(|&[l, r]| {
            b.edges(self).any(|e| e == [r, l])
                && !self.polygons.iter().enumerate().any(|(id, ids)| {
                    id != a.id
                        && id != b.id
                        && ids.contains(&l)
                        && ids.contains(&r)
                        && Face::new(self, id)
                            .is_some_and(|f| f.edges(self).any(|e| e == [l, r] || e == [r, l]))
                })
        })
    }

    fn portal(&self, from: Face, to: Face, [l, r]: [usize; 2]) -> Portal {
        let a = from.slope;
        let b = to.slope;
        // Vertex heights are f32. Avoid spurious grade changes from rounding
        // the vertices of a single inclined plane.
        let scale = a.into_iter().chain(b).map(f64::abs).fold(0.0, f64::max);
        let crease = (0..2).any(|i| (a[i] - b[i]).abs() > 8.0 * f32::EPSILON as f64 * scale);
        Portal {
            left: self.vertices[l],
            right: self.vertices[r],
            crease,
        }
    }

    /// Index the shared edges once for a batch of queries. The borrow keeps
    /// public vertex and polygon edits from invalidating the index.
    pub fn prepare(&self) -> NavMeshQuery<'_> {
        NavMeshQuery::new(self)
    }

    /// Select a corridor with centroid A* and pull a taut path through its
    /// portals. For repeated lookups use [Self::prepare].
    pub fn find_path(&self, start: [f32; 3], target: [f32; 3]) -> Option<Vec<[f32; 3]>> {
        // At most one portal: no graph or A* storage is necessary.
        if self.polygons.len() <= 2 {
            let faces = [Face::new(self, 0), Face::new(self, 1)];
            let locate = |p| closest(self, faces.iter().flatten().copied(), p);
            let a = faces[locate(start)?]?;
            let b = faces[locate(target)?]?;
            if a.id == b.id {
                return Some(vec![start, target]);
            }
            let edge = self.shared_edge(a, b)?;
            return Some(pull(start, &[self.portal(a, b, edge), Portal::end(target)]));
        }
        self.prepare().find_path(start, target)
    }
}

type Point = [f32; 3];

fn distance_sq(a: Point, b: Point) -> f64 {
    (0..3).map(|i| (a[i] as f64 - b[i] as f64).powi(2)).sum()
}

// Mirrors dtTriArea2D (Detour/Include/DetourCommon.h), with the conventional
// XZ cross-product sign (positive turns go left) and widened arithmetic.
fn turn(a: Point, b: Point, c: Point) -> f64 {
    (b[0] as f64 - a[0] as f64) * (c[2] as f64 - a[2] as f64)
        - (b[2] as f64 - a[2] as f64) * (c[0] as f64 - a[0] as f64)
}

#[derive(Debug, Copy, Clone)]
struct Face {
    id: usize,
    center: Point,
    slope: [f64; 2],
    clockwise: bool,
    min: [f32; 2],
    max: [f32; 2],
}

impl Face {
    fn new(mesh: &NavMesh3D, id: usize) -> Option<Self> {
        let ids = mesh.polygons.get(id)?;
        let center = mesh.polygon_centroid(id)?;
        let a = mesh.vertices[ids[0]];
        let mut min = [a[0], a[2]];
        let mut max = min;
        let mut area: f64 = 0.0;
        let mut slope = [0.0; 2];
        // Pick the widest projected triangle of the fan, allowing collinear
        // edge subdivisions. Reject flat-in-XZ and non-finite faces.
        let mut b = a;
        for &idx in &ids[1..] {
            let c = mesh.vertices[idx];
            for (i, axis) in [0, 2].into_iter().enumerate() {
                min[i] = min[i].min(c[axis]);
                max[i] = max[i].max(c[axis]);
            }
            let det = turn(a, b, c);
            if det.abs() > area.abs() {
                area = det;
                let dy_b = b[1] as f64 - a[1] as f64;
                let dy_c = c[1] as f64 - a[1] as f64;
                let d = |k: usize| {
                    dy_b * (c[k] as f64 - a[k] as f64) - dy_c * (b[k] as f64 - a[k] as f64)
                };
                slope = [d(2) / det, -d(0) / det];
            }
            b = c;
        }
        (area != 0.0 && center.iter().all(|v| v.is_finite())).then_some(Self {
            id,
            center,
            slope,
            clockwise: area < 0.0,
            min,
            max,
        })
    }

    // Mirrors dtNavMeshQuery::getPortalPoints (Detour/Source/DetourNavMeshQuery.cpp).
    // Normalize each boundary so it runs left to right when exiting the face.
    fn edges(self, mesh: &NavMesh3D) -> impl Iterator<Item = [usize; 2]> + '_ {
        let ids = &mesh.polygons[self.id];
        ids.iter()
            .zip(ids.iter().cycle().skip(1))
            .filter_map(move |(&a, &b)| {
                let (u, v) = (mesh.vertices[a], mesh.vertices[b]);
                (u[0] != v[0] || u[2] != v[2]).then_some(if self.clockwise {
                    [a, b]
                } else {
                    [b, a]
                })
            })
    }

    fn contains(self, mesh: &NavMesh3D, p: Point) -> bool {
        p[0] >= self.min[0]
            && p[0] <= self.max[0]
            && p[2] >= self.min[1]
            && p[2] <= self.max[1]
            && self
                .edges(mesh)
                .all(|[a, b]| turn(mesh.vertices[a], mesh.vertices[b], p) <= 0.0)
    }
}

fn closest(mesh: &NavMesh3D, faces: impl Iterator<Item = Face>, p: Point) -> Option<usize> {
    if !p.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut best = None;
    let mut best_distance = f64::INFINITY;
    let mut inside = false;
    for face in faces {
        let distance = if face.contains(mesh, p) {
            let a = mesh.vertices[mesh.polygons[face.id][0]];
            let y = a[1] as f64
                + face.slope[0] * (p[0] as f64 - a[0] as f64)
                + face.slope[1] * (p[2] as f64 - a[2] as f64);
            if !inside {
                inside = true;
                best_distance = f64::INFINITY;
            }
            (p[1] as f64 - y).abs()
        } else if inside {
            continue;
        } else {
            distance_sq(face.center, p)
        };
        if distance < best_distance {
            best = Some(face.id);
            best_distance = distance;
            if inside && distance == 0.0 {
                break;
            }
        }
    }
    best
}

#[derive(Clone, Copy, Debug, Default)]
struct Link {
    to: usize,
    edge: [usize; 2],
}

/// Borrowed adjacency and face geometry for a manifold mesh of planar
/// convex polygons. Polygon ids are indices into the source mesh.
#[derive(Debug)]
pub struct NavMeshQuery<'a> {
    mesh: &'a NavMesh3D,
    faces: Vec<Option<Face>>,
    offsets: Vec<usize>,
    links: Vec<Link>,
}

impl<'a> NavMeshQuery<'a> {
    fn new(mesh: &'a NavMesh3D) -> Self {
        let faces: Vec<_> = (0..mesh.polygons.len())
            .map(|id| Face::new(mesh, id))
            .collect();
        let mut edges = Vec::with_capacity(mesh.polygons.iter().map(Vec::len).sum());
        for face in faces.iter().flatten() {
            edges.extend(face.edges(mesh).map(|edge| (edge, face.id)));
        }
        let key = |&([a, b], _): &([usize; 2], usize)| (a.min(b), a.max(b));
        edges.sort_unstable_by_key(key);
        // Only pairs with opposing interiors form portals. Leave boundary
        // edges and ambiguous non-manifold seams closed.
        let portals = edges.chunk_by(|a, b| key(a) == key(b)).filter_map(|group| {
            let &[([l, r], from), ([u, v], to)] = group else {
                return None;
            };
            (from != to && [l, r] == [v, u]).then_some((from, to, [l, r]))
        });

        // Count and prefix-sum incident links. Write backwards from each
        // face's exclusive end, leaving offsets pointing at the first link.
        let mut offsets = vec![0; faces.len() + 1];
        for (a, b, _) in portals.clone() {
            offsets[a] += 1;
            offsets[b] += 1;
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut links = vec![Link::default(); offsets[faces.len()]];
        for (a, b, [l, r]) in portals.rev() {
            offsets[a] -= 1;
            offsets[b] -= 1;
            links[offsets[a]] = Link {
                to: b,
                edge: [l, r],
            };
            links[offsets[b]] = Link {
                to: a,
                edge: [r, l],
            };
        }
        Self {
            mesh,
            faces,
            offsets,
            links,
        }
    }

    fn neighbors(&self, poly: usize) -> &[Link] {
        &self.links[self.offsets[poly]..self.offsets[poly + 1]]
    }

    fn edge(&self, from: usize, to: usize) -> Option<[usize; 2]> {
        self.faces.get(from)?;
        self.neighbors(from)
            .iter()
            .find(|link| link.to == to)
            .map(|link| link.edge)
    }

    /// Check the indexed portals. Edges incident on more than two faces are closed.
    pub fn are_polygons_adjacent(&self, from: usize, to: usize) -> bool {
        self.edge(from, to).is_some()
    }

    /// Return original endpoints and intervening corners. Creases between
    /// planes contribute a waypoint at the projected path's crossing.
    pub fn find_path(&self, start: [f32; 3], target: [f32; 3]) -> Option<Vec<[f32; 3]>> {
        let locate = |p| closest(self.mesh, self.faces.iter().flatten().copied(), p);
        let start_poly = locate(start)?;
        let target_poly = locate(target)?;
        if start_poly == target_poly {
            return Some(vec![start, target]);
        }

        let end = Portal::end(target);
        if let Some(edge) = self.edge(start_poly, target_poly) {
            let portal = self
                .mesh
                .portal(self.faces[start_poly]?, self.faces[target_poly]?, edge);
            return Some(pull(start, &[portal, end]));
        }

        #[derive(Copy, Clone, PartialEq)]
        struct PolyNode {
            f_score: f64,
            poly: usize,
        }

        impl Eq for PolyNode {}
        impl Ord for PolyNode {
            fn cmp(&self, other: &Self) -> Ordering {
                other
                    .f_score
                    .total_cmp(&self.f_score)
                    .then_with(|| other.poly.cmp(&self.poly))
            }
        }
        impl PartialOrd for PolyNode {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let mut dist = vec![f64::INFINITY; self.faces.len()];
        let mut parent = vec![None; self.faces.len()];
        let mut heap = BinaryHeap::new();
        dist[start_poly] = 0.0;
        heap.push(PolyNode {
            f_score: 0.0,
            poly: start_poly,
        });
        let goal = self.faces[target_poly]?.center;
        while let Some(PolyNode { poly, f_score }) = heap.pop() {
            let center = self.faces[poly]?.center;
            if f_score > dist[poly] + distance_sq(center, goal).sqrt() {
                continue;
            }
            if poly == target_poly {
                // Build in reverse, starting with a zero-width final portal.
                let mut portals = vec![end];
                let mut curr = poly;
                while let Some(Link { to: prev, edge }) = parent[curr] {
                    portals.push(self.mesh.portal(self.faces[prev]?, self.faces[curr]?, edge));
                    curr = prev;
                }
                portals.reverse();
                return Some(pull(start, &portals));
            }
            for &Link { to, edge } in self.neighbors(poly) {
                let next = self.faces[to]?.center;
                let cost = dist[poly] + distance_sq(center, next).sqrt();
                if cost < dist[to] {
                    dist[to] = cost;
                    parent[to] = Some(Link { to: poly, edge });
                    heap.push(PolyNode {
                        poly: to,
                        f_score: cost + distance_sq(next, goal).sqrt(),
                    });
                }
            }
        }
        None
    }
}

#[derive(Clone, Copy)]
struct Portal {
    left: Point,
    right: Point,
    crease: bool,
}

impl Portal {
    fn end(target: Point) -> Self {
        Self {
            left: target,
            right: target,
            crease: false,
        }
    }
}

// A grazing path can close the funnel exactly along a wall. Discard
// the intermediate corner only if the 3D segments continue straight.
fn append_point(path: &mut Vec<Point>, end: Point) {
    if path.last() == Some(&end) {
        return;
    }
    if let [.., a, b] = path.as_slice() {
        let ab: [f64; 3] = std::array::from_fn(|k| b[k] as f64 - a[k] as f64);
        let bc: [f64; 3] = std::array::from_fn(|k| end[k] as f64 - b[k] as f64);
        if (0..3).all(|i| {
            let j = (i + 1) % 3;
            ab[i] * bc[j] == ab[j] * bc[i] && ab[i] * bc[i] >= 0.
        }) {
            path.pop();
        }
    }
    path.push(end);
}

// Mirrors dtNavMeshQuery::appendPortals (Detour/Source/DetourNavMeshQuery.cpp).
// Cross a change of grade on the actual shared edge, preserving the XZ line.
fn append_segment(path: &mut Vec<Point>, portals: &[Portal], end: Point) {
    let start = *path.last().unwrap();
    for &Portal {
        left,
        right,
        crease,
    } in portals
    {
        if !crease {
            continue;
        }
        let a = turn(start, end, left);
        let b = turn(start, end, right);
        if a == b {
            continue;
        }
        let t = (a / (a - b)).clamp(0.0, 1.0);
        let p = std::array::from_fn(|i| (left[i] as f64 * (1.0 - t) + right[i] as f64 * t) as f32);
        append_point(path, p);
    }
    append_point(path, end);
}

// Mirrors dtNavMeshQuery::findStraightPath (Detour/Source/DetourNavMeshQuery.cpp,
// recastnavigation 9f4ce644). Tighten either leg until it crosses the opposite
// one, then commit the opposite corner and restart just beyond that portal.
fn pull(start: Point, portals: &[Portal]) -> Vec<Point> {
    let mut path = vec![start];
    let mut apex = start;
    let mut begin = 0;
    while begin < portals.len() {
        let mut i = begin;
        let (mut left, mut right) = (apex, apex);
        let (mut li, mut ri) = (begin, begin);
        let (corner, index) = loop {
            let p = portals[i];
            if turn(apex, right, p.right) >= 0.0 {
                if right != apex && turn(apex, left, p.right) >= 0.0 {
                    break (left, li);
                }
                right = p.right;
                ri = i;
            }
            if turn(apex, left, p.left) <= 0.0 {
                if left != apex && turn(apex, right, p.left) <= 0.0 {
                    break (right, ri);
                }
                left = p.left;
                li = i;
            }
            if i + 1 == portals.len() {
                break (p.left, i);
            }
            i += 1;
        };
        append_segment(&mut path, &portals[begin..index], corner);
        apex = corner;
        begin = index + 1;
    }
    path
}

#[cfg(test)]
mod navigation_tests {
    use super::*;

    fn tile(x: f32, z: f32) -> Vec<Point> {
        vec![
            [x, 0., z],
            [x + 1., 0., z],
            [x + 1., 0., z + 1.],
            [x, 0., z + 1.],
        ]
    }

    fn corridor(cells: &[(i32, i32)], reversed: usize) -> NavMesh3D {
        let mut mesh = NavMesh3D::new();
        for (i, &(x, z)) in cells.iter().enumerate() {
            let mut points = tile(x as f32, z as f32);
            if reversed & (1 << i) != 0 {
                points.reverse();
            }
            mesh.add_polygon(points);
        }
        mesh
    }

    #[test]
    fn straight_corridor_and_portal_endpoints() {
        let mut mesh = corridor(&[(0, 0), (1, 0), (2, 0), (3, 0)], 5);
        let query = mesh.prepare();
        for (a, b) in [
            ([0.2, 0., 0.2], [3.7, 0., 0.6]),
            ([1., 0., 0.5], [3.7, 0., 0.2]),
            ([0., 0., 0.], [4., 0., 0.]),
            ([1., 0., 1.], [3., 0., 1.]),
        ] {
            assert_eq!(query.find_path(a, b), Some(vec![a, b]));
            assert_eq!(query.find_path(b, a), Some(vec![b, a]));
        }
        mesh.polygons[1].clear();
        assert_eq!(mesh.find_path([0.5, 0., 0.5], [3.5, 0., 0.5]), None);
    }

    #[test]
    fn mixed_winding_l_bend_in_both_directions() {
        let a = [0.5, 0., 0.5];
        let b = [2.5, 0., 2.5];
        let corner = [2., 0., 1.];
        for mask in 0..32 {
            let mesh = corridor(&[(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)], mask);
            assert!(mesh.are_polygons_adjacent(0, 1));
            assert_eq!(mesh.find_path(a, b), Some(vec![a, corner, b]));
            assert_eq!(mesh.find_path(b, a), Some(vec![b, corner, a]));
        }
    }

    #[test]
    fn alternating_bends_restart_from_each_inner_corner() {
        let mesh = corridor(
            &[(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (3, 2), (4, 2)],
            83,
        );
        let a = [0.5, 0., 0.5];
        let b = [4.5, 0., 2.5];
        assert_eq!(
            mesh.find_path(a, b),
            Some(vec![a, [2., 0., 1.], [3., 0., 2.], b])
        );
    }

    #[test]
    fn diagonal_point_and_degenerate_contacts_are_closed() {
        let mut mesh = corridor(&[(0, 0), (1, 1)], 0);
        // The diagonal of the square is an edge of this triangle.
        mesh.add_polygon(vec![[0., 0., 0.], [1., 0., 1.], [0., 0., 2.]]);
        mesh.add_polygon(vec![[1., 0., 0.], [1., 0., 0.], [1., 0., 1.]]);
        mesh.add_polygon(vec![]);
        mesh.polygons.push(vec![0, 1, usize::MAX]);
        for id in 0..mesh.polygons.len() {
            assert!(!mesh.are_polygons_adjacent(0, id));
        }
        assert_eq!(mesh.find_path([0.8, 0., 0.2], [0.1, 0., 1.5]), None);
        assert_eq!(mesh.find_path([0.8, 0., 0.2], [1.5, 0., 1.5]), None);
        assert_eq!(mesh.find_path([f32::NAN, 0., 0.], [1., 0., 0.]), None);
    }

    #[test]
    fn containment_wins_over_centroid_distance_and_stacked_floors() {
        let mut mesh = NavMesh3D::new();
        mesh.add_polygon(vec![
            [0., 0., 0.],
            [100., 0., 0.],
            [100., 0., 1.],
            [0., 0., 1.],
        ]);
        mesh.add_polygon(tile(100.1, 0.));
        mesh.add_polygon(
            tile(99., 0.)
                .into_iter()
                .map(|[x, _, z]| [x, 3. + z, z])
                .collect(),
        );
        let end = [99.9, 0., 0.5];
        assert_eq!(mesh.find_closest_polygon(end), Some(0));
        assert_eq!(mesh.find_path(end, [100.2, 0., 0.5]), None);
        assert_eq!(mesh.find_path(end, [99.9, 3.5, 0.5]), None);
    }

    #[test]
    fn nonmanifold_edges_do_not_connect_any_pair() {
        let mut mesh = corridor(&[(0, 0), (1, 0)], 0);
        mesh.add_polygon(vec![[1., 0., 0.], [1., 0., 1.], [2., 1., 0.5]]);
        let query = mesh.prepare();
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            assert!(!mesh.are_polygons_adjacent(a, b));
            assert!(!query.are_polygons_adjacent(a, b));
        }
        assert_eq!(query.find_path([0.5, 0., 0.5], [1.5, 0., 0.5]), None);
    }

    #[test]
    fn triangulated_incline_roundoff_keeps_a_straight_line() {
        let mut mesh = NavMesh3D::new();
        for x in 0..6 {
            let [a, b, c, d] = tile(x as f32, 0.)[..] else {
                unreachable!()
            };
            mesh.add_polygon(vec![a, b, c]);
            mesh.add_polygon(vec![d, c, a]);
        }
        for [x, y, z] in &mut mesh.vertices {
            *y = 0.1 * *x + 0.3 * *z;
        }
        let a = [0.25, 0.25, 0.75];
        let b = [5.75, 0.65, 0.25];
        assert_eq!(mesh.find_path(a, b), Some(vec![a, b]));
    }

    #[test]
    fn boundary_path_keeps_each_change_of_grade_once() {
        let mut mesh = corridor(&[(0, 0), (1, 0), (2, 0), (3, 0)], 9);
        for [x, y, z] in &mut mesh.vertices {
            *y = *x % 2.0 + *z;
        }
        let q = mesh.prepare();
        let a = [1., 1., 0.];
        let b = [2., 0., 0.];
        let c = [3., 1., 0.];
        let d = [4., 0., 0.];
        assert_eq!(q.find_path(a, d), Some(vec![a, b, c, d]));
        assert_eq!(q.find_path(d, a), Some(vec![d, c, b, a]));
        // Preserve the original two-endpoint convention for a stationary query.
        assert_eq!(q.find_path(a, a), Some(vec![a, a]));
    }

    #[test]
    fn sloped_planes_keep_corner_height_and_crossings_at_grade_changes() {
        let mut mesh = corridor(&[(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)], 0);
        for [x, y, z] in &mut mesh.vertices {
            *y = *x + *z;
        }
        let a = [0.5, 1., 0.5];
        let b = [2.5, 5., 2.5];
        assert_eq!(mesh.find_path(a, b), Some(vec![a, [2., 3., 1.], b]));
        let c = [2.5, 3., 0.5];
        assert_eq!(mesh.find_path(a, c), Some(vec![a, c]));

        let mut ridge = corridor(&[(0, 0), (1, 0)], 1);
        for [x, y, _] in &mut ridge.vertices {
            *y = 1. - (*x - 1.).abs();
        }
        let a = [0.25, 0.25, 0.125];
        let b = [1.75, 0.25, 0.625];
        assert_eq!(ridge.find_path(a, b), Some(vec![a, [1., 1., 0.375], b]));
    }
}
