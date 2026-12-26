use super::geo::{Geography, Ground, Index, Way, at, bounds, point_inside, project_segment, xz};
use super::islands::Islands;
use crate::layout::{Grid, Layout, Road, RoadKind};
use crate::play::traffic::Traffic;
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::{ContactPatch, Surface, SurfaceResponse, WaterSample, WorldQuery};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Track {
    Asphalt,
    Lane,
    Paving,
    Steps,
    Trail,
    Pier,
}

#[derive(Clone, Copy)]
pub(super) struct Edge {
    pub a: Vec3,
    pub b: Vec3,
    pub distance: f32,
    pub half: f32,
    pub kind: Track,
    pub tunnel: bool,
    pub bridge: bool,
}

impl Edge {
    pub fn width(self, t: f32) -> f32 {
        let s = self.station(t);
        let variation = if self.kind == Track::Lane { 0.15 } else { 0.05 };
        self.half + (s * 0.37).sin() * variation + (s * 0.91).cos() * variation * 0.24
    }

    pub fn station(self, t: f32) -> f32 {
        self.distance + xz(self.a).distance(xz(self.b)) * t
    }

    pub fn grade(self, t: f32, offset: f32) -> f32 {
        let s = self.station(t);
        let w = self.width(t);
        let x = (offset / w).clamp(-1.15, 1.15);
        let center = self.a.y + (self.b.y - self.a.y) * t;
        if !matches!(self.kind, Track::Asphalt | Track::Lane) {
            return center - 0.012 * offset + 0.012 * (s * 1.8).sin();
        }
        let crown = 0.035 + 0.019 * (s * 0.11).sin();
        let bank = 0.023 * (s * 0.09).cos() + 0.009 * (s * 0.21).sin();
        let gutter = ((x.abs() - 0.69) / 0.25).clamp(0.0, 1.0);
        center - crown * x * x + bank * offset - gutter * 0.027 + 0.011 * (s * 1.17 + x * 1.4).sin()
    }

    pub fn hit(self, p: Vec2) -> (f32, f32, f32) {
        let a = xz(self.a);
        let b = xz(self.b);
        let (q, t) = project_segment(p, a, b);
        let fwd = (b - a).normalize_or(Vec2::Y);
        let across = Vec2::new(fwd.y, -fwd.x);
        (q.distance(p), t, (p - q).dot(across))
    }
}

pub(super) struct Solid {
    pub pts: Vec<Vec2>,
    pub bottom: f32,
    pub top: f32,
}

pub(super) struct BayWorld {
    terrain: Grid<f32>,
    pub islands: Islands,
    pub edges: Vec<Edge>,
    pub solids: Vec<Solid>,
    edge_index: Index,
    solid_index: Index,
}

impl BayWorld {
    pub fn new(geo: &Geography, ground: &Ground) -> (Self, Layout) {
        let mut layout = ground.layout(geo.bounds);
        let islands = Islands::from_geo(geo);
        for z in 0..layout.height.nz {
            for x in 0..layout.height.nx {
                let p = layout.height.world(x, z);
                let height = islands.terrain(p, ground.height(p));
                let slope = (ground.height(p + Vec2::X * 27.0) - ground.height(p - Vec2::X * 27.0))
                    .hypot(ground.height(p + Vec2::Y * 27.0) - ground.height(p - Vec2::Y * 27.0))
                    / 54.0;
                let cover = 0.9 - (slope * 0.62).min(0.82);
                let index = layout.height.idx(x, z);
                layout.height.data[index] = height;
                layout.masks.data[index] = [0.0, 0.0, 0.0, if height > 2.0 { cover } else { 0.0 }];
            }
        }

        let mut world = Self {
            terrain: layout.height.clone(),
            islands,
            edges: Vec::new(),
            solids: Vec::new(),
            edge_index: Index::default(),
            solid_index: Index::default(),
        };
        for way in geo.roads.iter().chain(&geo.paths).chain(&geo.piers) {
            world.add_way(way);
        }
        (world, layout)
    }

    fn add_way(&mut self, way: &Way) {
        let (kind, default_width): (Track, f32) = match way.kind.as_str() {
            "motorway" | "trunk" | "primary" | "secondary" => (Track::Asphalt, 7.0),
            "tertiary" => (Track::Asphalt, 5.8),
            "residential" => (Track::Lane, 4.4),
            "track" => (Track::Trail, 2.7),
            "pedestrian" => (Track::Paving, 3.7),
            "living_street" => (Track::Lane, 3.7),
            "steps" => (Track::Steps, 1.65),
            "footway" | "cycleway" => (Track::Paving, 1.7),
            "path" | "bridleway" => (Track::Trail, 1.4),
            "pier" => (Track::Pier, 2.3),
            _ => (Track::Lane, 3.5),
        };
        let width = way
            .width
            .unwrap_or_else(|| match way.lanes {
                Some(1) => default_width.min(3.55_f32),
                Some(n) if n > 2 => 2.95 * f32::from(n),
                _ => default_width,
            })
            .clamp(0.65, 19.0);
        let half = width * 0.5;
        let mut pts = Vec::new();
        for pair in way.pts.windows(2) {
            let a = Vec2::from_array(pair[0]);
            let b = Vec2::from_array(pair[1]);
            let n = (a.distance(b) / 6.0).ceil() as usize;
            for i in 0..n {
                pts.push(a.lerp(b, i as f32 / n as f32));
            }
        }
        if let Some(point) = way.pts.last() {
            pts.push(Vec2::from_array(*point));
        }
        let Some((&first, &last)) = pts.first().zip(pts.last()) else {
            return;
        };
        let mut distance = 0.0;
        let mut mileage = vec![0.0];
        for pair in pts.windows(2) {
            distance += pair[0].distance(pair[1]);
            mileage.push(distance);
        }
        let length = distance.max(0.01);
        let ends = [
            self.bare_height(first).max(1.6),
            self.bare_height(last).max(1.6),
        ];
        let mut profile = Vec::with_capacity(pts.len());
        for (i, (&point, station)) in pts.iter().zip(mileage).enumerate() {
            let t = station / length;
            let ground = self.bare_height(point);
            // Grade the mapped narrow bend against both sides of the 30 m
            // hillside surface. A centerline-only sample cuts the uphill
            // wheel track into the coarse terrain when crossfall is steep.
            let hard_shoulder = if way.id == 197886345 {
                let tangent = (pts[(i + 1).min(pts.len() - 1)] - pts[i.saturating_sub(1)])
                    .normalize_or(Vec2::Y);
                let across = Vec2::new(tangent.y, -tangent.x);
                let raised = self
                    .bare_height(point + across * half * 0.88)
                    .max(self.bare_height(point - across * half * 0.88));
                (raised - ground - 0.09).clamp(0.0, 0.68)
            } else {
                0.0
            };
            let height = if way.tunnel {
                ends[0] + (ends[1] - ends[0]) * t
            } else if kind == Track::Pier {
                1.28
            } else if way.bridge {
                let grade = ends[0] + (ends[1] - ends[0]) * t;
                grade.max(1.25).max(ground + 0.26)
            } else {
                (ground + hard_shoulder).max(0.72) + if kind == Track::Trail { 0.06 } else { 0.15 }
            };
            profile.push(at(point, height));
        }
        distance = 0.0;
        for pair in profile.windows(2) {
            let [a, b] = [pair[0], pair[1]];
            let span = xz(a).distance(xz(b));
            if span < 0.01 {
                continue;
            }
            self.edge_index.insert(
                self.edges.len(),
                xz(a).min(xz(b)) - Vec2::splat(half + 10.0),
                xz(a).max(xz(b)) + Vec2::splat(half + 10.0),
            );
            self.edges.push(Edge {
                a,
                b,
                half,
                distance,
                kind,
                tunnel: way.tunnel,
                bridge: way.bridge,
            });
            distance += span;
        }
    }

    pub fn bare_height(&self, p: Vec2) -> f32 {
        if !self.terrain.contains(p) {
            return -45.0;
        }
        // Match the terrain renderer's two triangles in each grid quad.
        let [x, z, step] = self.terrain.geometry();
        let pos = (p + Vec2::new(x, z)) / step;
        let i = (pos.x as usize).min(self.terrain.nx - 2);
        let j = (pos.y as usize).min(self.terrain.nz - 2);
        let st = pos - Vec2::new(i as f32, j as f32);
        let a = self.terrain.data[self.terrain.idx(i, j)];
        let b = self.terrain.data[self.terrain.idx(i + 1, j)];
        let c = self.terrain.data[self.terrain.idx(i, j + 1)];
        let d = self.terrain.data[self.terrain.idx(i + 1, j + 1)];
        let height = if st.x + st.y <= 1.0 {
            a + (b - a) * st.x + (c - a) * st.y
        } else {
            d + (c - d) * (1.0 - st.x) + (b - d) * (1.0 - st.y)
        };
        self.islands.terrain(p, height)
    }

    pub fn add_solid(&mut self, solid: Solid) {
        let (lo, hi) = bounds(&solid.pts);
        let pad = Vec2::splat(3.0);
        self.solid_index
            .insert(self.solids.len(), lo - pad, hi + pad);
        self.solids.push(solid);
    }

    pub fn near_edges(&self, p: Vec2) -> impl Iterator<Item = Edge> + '_ {
        self.edge_index.near(p).map(|i| self.edges[i])
    }

    pub fn road_near(&self, p: Vec2, motor_only: bool) -> Option<(Edge, f32, f32)> {
        self.near_edges(p)
            .filter(|edge| {
                !edge.tunnel && (!motor_only || matches!(edge.kind, Track::Asphalt | Track::Lane))
            })
            .map(|edge| {
                let (dist, t, _) = edge.hit(p);
                (edge, dist, t)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    pub fn spawn_near(&self, p: Vec2, motor_only: bool) -> Option<(Vec3, f32)> {
        let mut best = None;
        let mut score = f32::INFINITY;
        for edge in &self.edges {
            if edge.tunnel || (motor_only && !matches!(edge.kind, Track::Lane | Track::Asphalt)) {
                continue;
            }
            let (dist, t, _) = edge.hit(p);
            if dist >= score {
                continue;
            }
            let pos = at(xz(edge.a.lerp(edge.b, t)), edge.grade(t, 0.0));
            let radius = if motor_only { 1.25 } else { 0.31 };
            if self.blocked(pos, radius) || pos.y < 0.4 {
                continue;
            }
            let dir = edge.b - edge.a;
            score = dist;
            best = Some((pos, dir.x.atan2(dir.z)));
        }
        best
    }

    pub fn traffic(&self, geo: &Geography, near: Vec2) -> Traffic {
        // The existing intersection builder is quadratic. Keep only nearby
        // wider corridors here and leave the single-lane encounter to its preset.
        let mut layout = Layout::with_grid(2, 2, 1.0);
        let mut routes: Vec<_> = geo
            .roads
            .iter()
            .filter(|way| {
                matches!(way.kind.as_str(), "primary" | "secondary" | "tertiary")
                    && !way.tunnel
                    && !way.bridge
                    && way.pts.len() >= 3
            })
            .filter_map(|way| {
                let distance = way
                    .pts
                    .iter()
                    .map(|pt| near.distance(Vec2::from_array(*pt)))
                    .fold(f32::INFINITY, f32::min);
                (distance < 1_600.0).then_some((distance, way))
            })
            .collect();
        routes.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, way) in routes.into_iter().take(12) {
            let pts = way
                .pts
                .iter()
                .copied()
                .map(Vec2::from_array)
                .map(|p| at(p, self.height(p.x, p.y)))
                .collect();
            layout.roads.push(Road {
                pts,
                width: way.width.unwrap_or(6.2),
                kind: RoadKind::Asphalt,
                closed: false,
            });
        }
        Traffic::new(&layout)
    }

    fn floor(&self, point: Vec2, ceiling: Option<f32>) -> f32 {
        let ground = self.bare_height(point);
        let mut best = None;
        let mut score = f32::INFINITY;
        for edge in self.near_edges(point) {
            let (distance, t, side) = edge.hit(point);
            let width = edge.width(t);
            if distance > width + 0.35 || (edge.tunnel && ceiling.is_none()) {
                continue;
            }
            let floor = edge.grade(t, side);
            if edge.tunnel && ceiling.is_none_or(|y| y > floor + 4.5) {
                continue;
            }
            if edge.bridge && ceiling.is_some_and(|y| floor > y + 0.5 && ground + 0.5 < floor) {
                continue;
            }
            let weight = distance / width;
            if weight >= score {
                continue;
            }
            let blend = ((distance - width + 0.04) / 0.39).clamp(0.0, 1.0);
            score = weight;
            best = Some(floor + (ground - floor) * blend);
        }
        best.unwrap_or(ground)
    }

    fn collision(&self, p: Vec3, radius: f32, height: f32) -> Vec2 {
        let mut push = Vec2::ZERO;
        let q = xz(p);
        for i in self.solid_index.near(q) {
            let solid = &self.solids[i];
            if p.y + height <= solid.bottom || p.y >= solid.top - 0.008 {
                continue;
            }
            let mut nearest = (Vec2::ZERO, f32::INFINITY);
            for (a, b) in solid
                .pts
                .iter()
                .copied()
                .zip(solid.pts.iter().copied().cycle().skip(1))
            {
                let (contact, _) = project_segment(q, a, b);
                let distance = q.distance_squared(contact);
                if distance < nearest.1 {
                    nearest = (contact, distance);
                }
            }
            let distance = nearest.1.sqrt();
            if distance > radius && !point_inside(q, &solid.pts) {
                continue;
            }
            let outward = q - nearest.0;
            let inside = point_inside(q, &solid.pts);
            let direction = if inside { -outward } else { outward };
            let depth = if inside {
                radius + distance
            } else {
                radius - distance
            };
            if depth > push.length() {
                push = direction.normalize_or(Vec2::X) * depth;
            }
        }
        push
    }
}

impl WorldQuery for BayWorld {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.floor(Vec2::new(x, z), None)
    }
    fn normal(&self, x: f32, z: f32) -> Vec3 {
        let step = 0.065;
        Vec3::new(
            self.height(x - step, z) - self.height(x + step, z),
            2.0 * step,
            self.height(x, z - step) - self.height(x, z + step),
        )
        .normalize()
    }
    fn ground_below(&self, p: Vec3) -> f32 {
        let floor = self.floor(xz(p), Some(p.y));
        self.solid_index
            .near(xz(p))
            .filter_map(|i| {
                let solid = &self.solids[i];
                (solid.top <= p.y + 0.045
                    && solid.top > floor
                    && solid.top - solid.bottom < 1.65
                    && point_inside(xz(p), &solid.pts))
                .then_some(solid.top)
            })
            .fold(floor, f32::max)
    }
    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.blocked_span(p, r, 1.8)
    }
    fn blocked_span(&self, p: Vec3, r: f32, h: f32) -> bool {
        self.collision(p, r, h).length_squared() > 0.000001
    }
    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        self.push_out_span(p, r, 1.8)
    }
    fn push_out_span(&self, p: Vec3, r: f32, h: f32) -> Vec2 {
        self.collision(p, r, h)
    }
    fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<WaterSample> {
        None
    }
    fn surface_response(&self, patch: &ContactPatch, _t: f32) -> SurfaceResponse {
        let p = xz(patch.center);
        let surface = self.surface(p.x, p.y);
        if let Some((edge, distance, t)) = self
            .road_near(p, true)
            .filter(|(edge, distance, t)| *distance < edge.width(*t))
        {
            return super::contact::tire(edge, distance, t, patch);
        }
        SurfaceResponse::from_legacy(surface, None, patch)
    }

    fn surface(&self, x: f32, z: f32) -> Surface {
        let point = Vec2::new(x, z);
        if let Some((edge, distance, t)) = self
            .road_near(point, false)
            .filter(|(e, d, t)| *d <= e.width(*t))
        {
            return match edge.kind {
                Track::Asphalt | Track::Lane if distance < edge.width(t) * 0.80 => Surface::Asphalt,
                Track::Asphalt | Track::Lane | Track::Paving | Track::Steps => Surface::Cobble,
                Track::Trail => Surface::Dirt,
                Track::Pier => Surface::Rock,
            };
        }
        if self.bare_height(point) < 1.0 {
            Surface::Rock
        } else {
            Surface::Grass
        }
    }
}
