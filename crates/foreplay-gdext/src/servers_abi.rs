// SPDX-License-Identifier: MPL-2.0
//! Godot 4.4 `RenderingServer`, `PhysicsServer3D`, and `NavigationServer3D` C-ABI Server States.
//!
//! Backs both `global_get_singleton` + `classdb_get_method_bind` + `object_method_bind_call`
//! singleton dispatch and direct typed C-ABI hooks resolved by [`crate::c_abi::gdext_get_proc_address`].

use crate::c_abi::GDExtensionBool;
use foreplay_core::navigation::NavMesh3D;
use foreplay_ir::IrValue;
use std::collections::HashMap;
use std::sync::{LazyLock, RwLock};

const IDENTITY_TRANSFORM_3D: [f32; 12] =
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

fn insert_rid<T>(next_rid: &mut u64, map: &mut HashMap<u64, T>, val: T) -> u64 {
    *next_rid = next_rid.saturating_add(1).max(1);
    map.insert(*next_rid, val);
    *next_rid
}

// ---------------------------------------------------------------------------
// 1. RenderingServer State
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct GdExtViewport {
    pub width: u32,
    pub height: u32,
    pub clear_color: [f32; 4],
    pub camera_rid: u64,
}

#[derive(Debug, Clone)]
pub struct GdExtRenderInstance {
    pub base_rid: u64,
    pub scenario_rid: u64,
    pub transform: [f32; 12],
    pub visible: bool,
}

#[derive(Debug, Default)]
pub struct GdExtRenderingServerState {
    next_rid: u64,
    pub viewports: HashMap<u64, GdExtViewport>,
    pub meshes: HashMap<u64, u32>,
    pub materials: HashMap<u64, [f32; 4]>,
    pub cameras: HashMap<u64, [f32; 12]>,
    pub lights: HashMap<u64, [f32; 4]>,
    pub scenarios: HashMap<u64, bool>,
    pub instances: HashMap<u64, GdExtRenderInstance>,
}

impl GdExtRenderingServerState {
    pub fn viewport_create(&mut self) -> u64 {
        let vp = GdExtViewport {
            width: 1280,
            height: 720,
            clear_color: [0.08, 0.09, 0.12, 1.0],
            camera_rid: 0,
        };
        insert_rid(&mut self.next_rid, &mut self.viewports, vp)
    }

    pub fn mesh_create(&mut self) -> u64 {
        insert_rid(&mut self.next_rid, &mut self.meshes, 0)
    }

    pub fn material_create(&mut self) -> u64 {
        insert_rid(&mut self.next_rid, &mut self.materials, [1.0; 4])
    }

    pub fn camera_create(&mut self) -> u64 {
        insert_rid(&mut self.next_rid, &mut self.cameras, IDENTITY_TRANSFORM_3D)
    }

    pub fn directional_light_create(&mut self) -> u64 {
        insert_rid(&mut self.next_rid, &mut self.lights, [1.0; 4])
    }

    pub fn scenario_create(&mut self) -> u64 {
        insert_rid(&mut self.next_rid, &mut self.scenarios, true)
    }

    pub fn instance_create(&mut self) -> u64 {
        let inst = GdExtRenderInstance {
            base_rid: 0,
            scenario_rid: 0,
            transform: IDENTITY_TRANSFORM_3D,
            visible: true,
        };
        insert_rid(&mut self.next_rid, &mut self.instances, inst)
    }

    pub fn free_rid(&mut self, rid: u64) -> bool {
        self.viewports.remove(&rid).is_some()
            || self.meshes.remove(&rid).is_some()
            || self.materials.remove(&rid).is_some()
            || self.cameras.remove(&rid).is_some()
            || self.lights.remove(&rid).is_some()
            || self.scenarios.remove(&rid).is_some()
            || self.instances.remove(&rid).is_some()
    }

    pub fn dispatch(&mut self, method: &str, args: &[IrValue]) -> Option<IrValue> {
        match method {
            "viewport_create" => Some(IrValue::I64(self.viewport_create() as i64)),
            "viewport_set_size" => {
                let (rid, w, h) = (
                    arg_u64(args, 0)?,
                    arg_i64(args, 1)?.max(1) as u32,
                    arg_i64(args, 2)?.max(1) as u32,
                );
                if let Some(vp) = self.viewports.get_mut(&rid) {
                    (vp.width, vp.height) = (w, h);
                }
                Some(IrValue::Nil)
            }
            "viewport_set_clear_color" => {
                if let (Some(vp), Some(IrValue::Color(c))) =
                    (self.viewports.get_mut(&arg_u64(args, 0)?), args.get(1))
                {
                    vp.clear_color = *c;
                }
                Some(IrValue::Nil)
            }
            "viewport_attach_camera" | "viewport_set_camera" => {
                if let Some(vp) = self.viewports.get_mut(&arg_u64(args, 0)?) {
                    vp.camera_rid = arg_u64(args, 1).unwrap_or(0);
                }
                Some(IrValue::Nil)
            }
            "mesh_create" => Some(IrValue::I64(self.mesh_create() as i64)),
            "material_create" => Some(IrValue::I64(self.material_create() as i64)),
            "camera_create" => Some(IrValue::I64(self.camera_create() as i64)),
            "directional_light_create" => {
                Some(IrValue::I64(self.directional_light_create() as i64))
            }
            "scenario_create" => Some(IrValue::I64(self.scenario_create() as i64)),
            "instance_create" => Some(IrValue::I64(self.instance_create() as i64)),
            "instance_set_base" => {
                if let Some(i) = self.instances.get_mut(&arg_u64(args, 0)?) {
                    i.base_rid = arg_u64(args, 1).unwrap_or(0);
                }
                Some(IrValue::Nil)
            }
            "instance_set_scenario" => {
                if let Some(i) = self.instances.get_mut(&arg_u64(args, 0)?) {
                    i.scenario_rid = arg_u64(args, 1).unwrap_or(0);
                }
                Some(IrValue::Nil)
            }
            "instance_set_transform" => {
                if let (Some(i), Some(p)) = (
                    self.instances.get_mut(&arg_u64(args, 0)?),
                    arg_vec3(args, 1),
                ) {
                    i.transform[9..12].copy_from_slice(&p);
                }
                Some(IrValue::Nil)
            }
            "free_rid" => Some(IrValue::Bool(self.free_rid(arg_u64(args, 0).unwrap_or(0)))),
            "get_rendering_info" => Some(IrValue::I64(self.instances.len() as i64)),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// 2. PhysicsServer3D State
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub enum GdExtPhysicsShape {
    Sphere(f32),
    Box([f32; 3]),
    Capsule { radius: f32, height: f32 },
}

#[derive(Debug, Clone)]
pub struct GdExtPhysicsBody {
    pub space_rid: u64,
    pub mode: i32,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub shapes: Vec<u64>,
    pub collision_layer: u32,
    pub collision_mask: u32,
}

#[derive(Debug, Default)]
pub struct GdExtPhysicsServer3DState {
    next_rid: u64,
    pub spaces: HashMap<u64, bool>,
    pub areas: HashMap<u64, u64>,
    pub bodies: HashMap<u64, GdExtPhysicsBody>,
    pub shapes: HashMap<u64, GdExtPhysicsShape>,
}

impl GdExtPhysicsServer3DState {
    pub fn space_create(&mut self) -> u64 {
        insert_rid(&mut self.next_rid, &mut self.spaces, true)
    }

    pub fn area_create(&mut self) -> u64 {
        insert_rid(&mut self.next_rid, &mut self.areas, 0)
    }

    pub fn body_create(&mut self) -> u64 {
        let body = GdExtPhysicsBody {
            space_rid: 0,
            mode: 2,
            position: [0.0; 3],
            velocity: [0.0; 3],
            shapes: Vec::new(),
            collision_layer: 1,
            collision_mask: 1,
        };
        insert_rid(&mut self.next_rid, &mut self.bodies, body)
    }

    pub fn sphere_shape_create(&mut self, radius: f32) -> u64 {
        insert_rid(
            &mut self.next_rid,
            &mut self.shapes,
            GdExtPhysicsShape::Sphere(radius.max(0.01)),
        )
    }

    pub fn box_shape_create(&mut self, he: [f32; 3]) -> u64 {
        let shape = GdExtPhysicsShape::Box([he[0].max(0.01), he[1].max(0.01), he[2].max(0.01)]);
        insert_rid(&mut self.next_rid, &mut self.shapes, shape)
    }

    pub fn capsule_shape_create(&mut self, radius: f32, height: f32) -> u64 {
        let shape = GdExtPhysicsShape::Capsule {
            radius: radius.max(0.01),
            height: height.max(0.02),
        };
        insert_rid(&mut self.next_rid, &mut self.shapes, shape)
    }

    pub fn step_space(&mut self, space_rid: u64, dt: f32) {
        if !self.spaces.get(&space_rid).copied().unwrap_or(false) || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        for body in self.bodies.values_mut() {
            if body.space_rid == space_rid && body.mode == 2 {
                body.velocity[1] -= 9.81 * dt;
                for i in 0..3 {
                    body.position[i] += body.velocity[i] * dt;
                }
            }
        }
    }

    pub fn intersect_ray(
        &self,
        space_rid: u64,
        from: [f32; 3],
        to: [f32; 3],
        mask: u32,
    ) -> Option<(u64, [f32; 3], [f32; 3])> {
        let dir = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
        let mut best_t = 1.0_f32 + 1e-5;
        let mut best: Option<(u64, [f32; 3], [f32; 3])> = None;

        for (&body_rid, body) in &self.bodies {
            if body.space_rid != space_rid || (body.collision_layer & mask) == 0 {
                continue;
            }
            for &shape_rid in &body.shapes {
                let Some(&shape) = self.shapes.get(&shape_rid) else {
                    continue;
                };
                let hit = match shape {
                    GdExtPhysicsShape::Sphere(r) => ray_sphere(from, dir, body.position, r),
                    GdExtPhysicsShape::Box(he) => ray_aabb(
                        from,
                        dir,
                        [
                            body.position[0] - he[0],
                            body.position[1] - he[1],
                            body.position[2] - he[2],
                        ],
                        [
                            body.position[0] + he[0],
                            body.position[1] + he[1],
                            body.position[2] + he[2],
                        ],
                    ),
                    GdExtPhysicsShape::Capsule { radius, height } => {
                        ray_sphere(from, dir, body.position, (height * 0.5).max(radius))
                    }
                };
                if let Some((t, normal)) = hit
                    && t < best_t
                {
                    best_t = t;
                    best = Some((
                        body_rid,
                        [
                            from[0] + dir[0] * t,
                            from[1] + dir[1] * t,
                            from[2] + dir[2] * t,
                        ],
                        normal,
                    ));
                }
            }
        }
        best
    }

    pub fn free_rid(&mut self, rid: u64) -> bool {
        self.spaces.remove(&rid).is_some()
            || self.areas.remove(&rid).is_some()
            || self.bodies.remove(&rid).is_some()
            || self.shapes.remove(&rid).is_some()
    }

    pub fn dispatch(&mut self, method: &str, args: &[IrValue]) -> Option<IrValue> {
        match method {
            "space_create" => Some(IrValue::I64(self.space_create() as i64)),
            "space_set_active" => {
                self.spaces
                    .insert(arg_u64(args, 0)?, arg_bool(args, 1).unwrap_or(true));
                Some(IrValue::Nil)
            }
            "area_create" => Some(IrValue::I64(self.area_create() as i64)),
            "body_create" => Some(IrValue::I64(self.body_create() as i64)),
            "body_set_mode" => {
                if let Some(b) = self.bodies.get_mut(&arg_u64(args, 0)?) {
                    b.mode = arg_i64(args, 1).unwrap_or(2) as i32;
                }
                Some(IrValue::Nil)
            }
            "body_set_space" => {
                if let Some(b) = self.bodies.get_mut(&arg_u64(args, 0)?) {
                    b.space_rid = arg_u64(args, 1).unwrap_or(0);
                }
                Some(IrValue::Nil)
            }
            "body_set_state" => {
                if let (Some(b), Some(v)) =
                    (self.bodies.get_mut(&arg_u64(args, 0)?), arg_vec3(args, 2))
                {
                    match arg_i64(args, 1).unwrap_or(0) {
                        0 => b.position = v,
                        1 => b.velocity = v,
                        _ => {}
                    }
                }
                Some(IrValue::Nil)
            }
            "body_get_state" => {
                let rid = arg_u64(args, 0)?;
                let st = arg_i64(args, 1).unwrap_or(0);
                Some(IrValue::Vec3(self.bodies.get(&rid).map_or([0.0; 3], |b| {
                    if st == 1 { b.velocity } else { b.position }
                })))
            }
            "body_apply_central_impulse" => {
                if let (Some(b), Some(imp)) =
                    (self.bodies.get_mut(&arg_u64(args, 0)?), arg_vec3(args, 1))
                {
                    for (vel, delta) in b.velocity.iter_mut().zip(imp) {
                        *vel += delta;
                    }
                }
                Some(IrValue::Nil)
            }
            "sphere_shape_create" => Some(IrValue::I64(
                self.sphere_shape_create(arg_f32(args, 0).unwrap_or(0.5)) as i64,
            )),
            "box_shape_create" => Some(IrValue::I64(
                self.box_shape_create(arg_vec3(args, 0).unwrap_or([0.5; 3])) as i64,
            )),
            "capsule_shape_create" => Some(IrValue::I64(self.capsule_shape_create(
                arg_f32(args, 0).unwrap_or(0.4),
                arg_f32(args, 1).unwrap_or(1.8),
            ) as i64)),
            "body_add_shape" => {
                let (body, shape) = (arg_u64(args, 0)?, arg_u64(args, 1)?);
                if let Some(b) = self.bodies.get_mut(&body) {
                    b.shapes.push(shape);
                }
                Some(IrValue::Nil)
            }
            "intersect_ray" => {
                let (Some(from), Some(to)) = (arg_vec3(args, 1), arg_vec3(args, 2)) else {
                    return Some(IrValue::Nil);
                };
                let mask = arg_u64(args, 3).unwrap_or(u32::MAX as u64) as u32;
                match self.intersect_ray(arg_u64(args, 0)?, from, to, mask) {
                    Some((body, pt, normal)) => {
                        let mut map = std::collections::BTreeMap::new();
                        map.insert("rid".into(), IrValue::I64(body as i64));
                        map.insert("position".into(), IrValue::Vec3(pt));
                        map.insert("normal".into(), IrValue::Vec3(normal));
                        Some(IrValue::Map(map))
                    }
                    None => Some(IrValue::Nil),
                }
            }
            "free_rid" => Some(IrValue::Bool(self.free_rid(arg_u64(args, 0).unwrap_or(0)))),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// 3. NavigationServer3D State (Backed by `foreplay_core::navigation::NavMesh3D`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct GdExtNavMap {
    pub active: bool,
    pub cell_size: f32,
    pub regions: Vec<u64>,
    pub agents: Vec<u64>,
    pub merged_mesh: NavMesh3D,
}

#[derive(Debug, Clone, Default)]
pub struct GdExtNavRegion {
    pub map_rid: u64,
    pub mesh: NavMesh3D,
}

#[derive(Debug, Clone)]
pub struct GdExtNavAgent {
    pub map_rid: u64,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub max_speed: f32,
    pub radius: f32,
}

#[derive(Debug, Default)]
pub struct GdExtNavigationServer3DState {
    next_rid: u64,
    pub maps: HashMap<u64, GdExtNavMap>,
    pub regions: HashMap<u64, GdExtNavRegion>,
    pub agents: HashMap<u64, GdExtNavAgent>,
}

impl GdExtNavigationServer3DState {
    pub fn map_create(&mut self) -> u64 {
        let map = GdExtNavMap {
            active: true,
            cell_size: 0.25,
            regions: Vec::new(),
            agents: Vec::new(),
            merged_mesh: NavMesh3D::new(),
        };
        insert_rid(&mut self.next_rid, &mut self.maps, map)
    }

    pub fn region_create(&mut self) -> u64 {
        insert_rid(
            &mut self.next_rid,
            &mut self.regions,
            GdExtNavRegion::default(),
        )
    }

    pub fn agent_create(&mut self) -> u64 {
        let agent = GdExtNavAgent {
            map_rid: 0,
            position: [0.0; 3],
            velocity: [0.0; 3],
            max_speed: 5.0,
            radius: 0.5,
        };
        insert_rid(&mut self.next_rid, &mut self.agents, agent)
    }

    pub fn region_set_map(&mut self, region_rid: u64, map_rid: u64) {
        if let Some(reg) = self.regions.get_mut(&region_rid) {
            let old = reg.map_rid;
            reg.map_rid = map_rid;
            if old != 0
                && let Some(m) = self.maps.get_mut(&old)
            {
                m.regions.retain(|&r| r != region_rid);
            }
        }
        if map_rid != 0
            && let Some(m) = self.maps.get_mut(&map_rid)
            && !m.regions.contains(&region_rid)
        {
            m.regions.push(region_rid);
        }
        self.rebuild_map_mesh(map_rid);
    }

    pub fn region_add_polygon(&mut self, region_rid: u64, verts: Vec<[f32; 3]>) -> Option<usize> {
        let reg = self.regions.get_mut(&region_rid)?;
        let poly_idx = reg.mesh.add_polygon(verts);
        let map_rid = reg.map_rid;
        if map_rid != 0 {
            self.rebuild_map_mesh(map_rid);
        }
        Some(poly_idx)
    }

    fn rebuild_map_mesh(&mut self, map_rid: u64) {
        let Some(region_ids) = self.maps.get(&map_rid).map(|m| m.regions.clone()) else {
            return;
        };
        let mut merged = NavMesh3D::new();
        for reg_rid in region_ids {
            if let Some(reg) = self.regions.get(&reg_rid) {
                for poly in &reg.mesh.polygons {
                    let verts: Vec<[f32; 3]> = poly
                        .iter()
                        .filter_map(|&idx| reg.mesh.vertices.get(idx).copied())
                        .collect();
                    if verts.len() >= 3 {
                        merged.add_polygon(verts);
                    }
                }
            }
        }
        if let Some(map) = self.maps.get_mut(&map_rid) {
            map.merged_mesh = merged;
        }
    }

    pub fn map_get_path(&self, map_rid: u64, origin: [f32; 3], dest: [f32; 3]) -> Vec<[f32; 3]> {
        self.maps
            .get(&map_rid)
            .and_then(|m| m.merged_mesh.find_path(origin, dest))
            .unwrap_or_default()
    }

    pub fn map_get_closest_point(&self, map_rid: u64, point: [f32; 3]) -> Option<[f32; 3]> {
        let map = self.maps.get(&map_rid)?;
        let poly = map.merged_mesh.find_closest_polygon(point)?;
        map.merged_mesh.polygon_centroid(poly)
    }

    pub fn map_step(&mut self, map_rid: u64, dt: f32) {
        let Some(agent_ids) = self
            .maps
            .get(&map_rid)
            .filter(|m| m.active)
            .map(|m| m.agents.clone())
        else {
            return;
        };
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        for aid in agent_ids {
            if let Some(ag) = self.agents.get_mut(&aid) {
                let speed_sq = ag.velocity[0] * ag.velocity[0]
                    + ag.velocity[1] * ag.velocity[1]
                    + ag.velocity[2] * ag.velocity[2];
                let scale = if speed_sq > ag.max_speed * ag.max_speed && speed_sq > 1e-8 {
                    ag.max_speed / speed_sq.sqrt()
                } else {
                    1.0
                };
                for i in 0..3 {
                    ag.position[i] += ag.velocity[i] * scale * dt;
                }
            }
        }
    }

    pub fn free_rid(&mut self, rid: u64) -> bool {
        self.maps.remove(&rid).is_some()
            || self.regions.remove(&rid).is_some()
            || self.agents.remove(&rid).is_some()
    }

    pub fn dispatch(&mut self, method: &str, args: &[IrValue]) -> Option<IrValue> {
        match method {
            "map_create" => Some(IrValue::I64(self.map_create() as i64)),
            "map_set_active" => {
                if let Some(m) = self.maps.get_mut(&arg_u64(args, 0)?) {
                    m.active = arg_bool(args, 1).unwrap_or(true);
                }
                Some(IrValue::Nil)
            }
            "map_is_active" => Some(IrValue::Bool(
                self.maps.get(&arg_u64(args, 0)?).is_some_and(|m| m.active),
            )),
            "map_set_cell_size" => {
                if let Some(m) = self.maps.get_mut(&arg_u64(args, 0)?) {
                    m.cell_size = arg_f32(args, 1).unwrap_or(0.25).max(0.05);
                }
                Some(IrValue::Nil)
            }
            "region_create" => Some(IrValue::I64(self.region_create() as i64)),
            "region_set_map" => {
                self.region_set_map(arg_u64(args, 0)?, arg_u64(args, 1).unwrap_or(0));
                Some(IrValue::Nil)
            }
            "map_get_path" => {
                let (Some(origin), Some(dest)) = (arg_vec3(args, 1), arg_vec3(args, 2)) else {
                    return Some(IrValue::Array(Vec::new()));
                };
                let pts = self
                    .map_get_path(arg_u64(args, 0)?, origin, dest)
                    .into_iter()
                    .map(IrValue::Vec3)
                    .collect();
                Some(IrValue::Array(pts))
            }
            "map_get_closest_point" => {
                let pt = arg_vec3(args, 1).unwrap_or([0.0; 3]);
                Some(IrValue::Vec3(
                    self.map_get_closest_point(arg_u64(args, 0)?, pt)
                        .unwrap_or([0.0; 3]),
                ))
            }
            "agent_create" => Some(IrValue::I64(self.agent_create() as i64)),
            "agent_set_map" => {
                let (agent, map) = (arg_u64(args, 0)?, arg_u64(args, 1).unwrap_or(0));
                if let Some(ag) = self.agents.get_mut(&agent) {
                    ag.map_rid = map;
                }
                if map != 0
                    && let Some(m) = self.maps.get_mut(&map)
                    && !m.agents.contains(&agent)
                {
                    m.agents.push(agent);
                }
                Some(IrValue::Nil)
            }
            "agent_set_position" => {
                if let (Some(ag), Some(p)) =
                    (self.agents.get_mut(&arg_u64(args, 0)?), arg_vec3(args, 1))
                {
                    ag.position = p;
                }
                Some(IrValue::Nil)
            }
            "agent_set_velocity" => {
                if let (Some(ag), Some(v)) =
                    (self.agents.get_mut(&arg_u64(args, 0)?), arg_vec3(args, 1))
                {
                    ag.velocity = v;
                }
                Some(IrValue::Nil)
            }
            "agent_set_max_speed" => {
                if let Some(ag) = self.agents.get_mut(&arg_u64(args, 0)?) {
                    ag.max_speed = arg_f32(args, 1).unwrap_or(5.0).max(0.0);
                }
                Some(IrValue::Nil)
            }
            "agent_set_radius" => {
                if let Some(ag) = self.agents.get_mut(&arg_u64(args, 0)?) {
                    ag.radius = arg_f32(args, 1).unwrap_or(0.5).max(0.05);
                }
                Some(IrValue::Nil)
            }
            "free_rid" => Some(IrValue::Bool(self.free_rid(arg_u64(args, 0).unwrap_or(0)))),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Shared Server Registry & Concise C-ABI Trampolines (39 Server Hooks)
// ---------------------------------------------------------------------------

/// Maximum polygon vertex count accepted across the C-ABI navigation boundary
/// (prevents unbounded allocations / OOM bombs from hostile or corrupted callers).
pub const MAX_NAVMESH_POLYGON_VERTICES: usize = 65_536;

/// Maximum navigation path points copied across the C-ABI boundary per query.
pub const MAX_NAV_PATH_POINTS: usize = 65_536;

#[inline]
fn ffi_guard<R>(fallback: R, f: impl FnOnce() -> R) -> R {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(fallback)
}

#[derive(Debug, Default)]
pub struct GdExtEngineServers {
    pub rendering: GdExtRenderingServerState,
    pub physics3d: GdExtPhysicsServer3DState,
    pub navigation3d: GdExtNavigationServer3DState,
}

static SERVERS: LazyLock<RwLock<GdExtEngineServers>> =
    LazyLock::new(|| RwLock::new(GdExtEngineServers::default()));

pub fn access_servers<R>(f: impl FnOnce(&mut GdExtEngineServers) -> R) -> R {
    let mut lock = SERVERS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(&mut lock)
}

macro_rules! cabi_create {
    ($($fn_name:ident => $field:ident . $method:ident),* $(,)?) => {
        $(
            /// # Safety
            /// Standard C-ABI entrypoint.
            pub unsafe extern "C" fn $fn_name() -> u64 {
                ffi_guard(0, || access_servers(|s| s.$field.$method()))
            }
        )*
    };
}

macro_rules! cabi_free {
    ($($fn_name:ident => $field:ident),* $(,)?) => {
        $(
            /// # Safety
            /// Standard C-ABI entrypoint.
            pub unsafe extern "C" fn $fn_name(rid: u64) -> GDExtensionBool {
                ffi_guard(0, || u8::from(access_servers(|s| s.$field.free_rid(rid))))
            }
        )*
    };
}

macro_rules! cabi_setter {
    ($($fn_name:ident($($arg:ident: $ty:ty),+) => |$srv:ident| $body:expr),* $(,)?) => {
        $(
            /// # Safety
            /// Standard C-ABI entrypoint.
            pub unsafe extern "C" fn $fn_name($($arg: $ty),+) {
                ffi_guard((), || {
                    access_servers(|$srv| $body);
                });
            }
        )*
    };
}

macro_rules! cabi_pod_setter {
    ($($fn_name:ident($rid:ident: u64, $ptr:ident: *const $pod:ty) => |$srv:ident, $val:ident| $body:expr),* $(,)?) => {
        $(
            /// # Safety
            /// Pointer argument must be null or valid for reading `size_of::<$pod>()` bytes (alignment not required).
            pub unsafe extern "C" fn $fn_name($rid: u64, $ptr: *const $pod) {
                if $ptr.is_null() {
                    return;
                }
                ffi_guard((), || {
                    // SAFETY: `$ptr` was checked non-null; `read_unaligned` safely reads POD bytes
                    // without assuming caller alignment across the C-ABI boundary.
                    let $val = unsafe { core::ptr::read_unaligned($ptr) };
                    access_servers(|$srv| $body);
                });
            }
        )*
    };
}

macro_rules! cabi_pod_getter {
    ($($fn_name:ident($rid:ident: u64, $out:ident: *mut $pod:ty) => |$srv:ident| $lookup:expr),* $(,)?) => {
        $(
            /// # Safety
            /// Output pointer must be null or valid for writing `size_of::<$pod>()` bytes (alignment not required).
            pub unsafe extern "C" fn $fn_name($rid: u64, $out: *mut $pod) -> GDExtensionBool {
                if $out.is_null() {
                    return 0;
                }
                ffi_guard(0, || {
                    if let Some(val) = access_servers(|$srv| $lookup) {
                        // SAFETY: `$out` was checked non-null; `write_unaligned` safely writes POD bytes
                        // without assuming caller alignment across the C-ABI boundary.
                        unsafe { core::ptr::write_unaligned($out, val) };
                        1
                    } else {
                        0
                    }
                })
            }
        )*
    };
}

cabi_create! {
    gdext_rendering_server_viewport_create => rendering.viewport_create,
    gdext_rendering_server_mesh_create => rendering.mesh_create,
    gdext_rendering_server_material_create => rendering.material_create,
    gdext_rendering_server_camera_create => rendering.camera_create,
    gdext_rendering_server_directional_light_create => rendering.directional_light_create,
    gdext_rendering_server_instance_create => rendering.instance_create,
    gdext_physics_server_3d_space_create => physics3d.space_create,
    gdext_physics_server_3d_body_create => physics3d.body_create,
    gdext_navigation_server_3d_map_create => navigation3d.map_create,
    gdext_navigation_server_3d_region_create => navigation3d.region_create,
    gdext_navigation_server_3d_agent_create => navigation3d.agent_create,
}

cabi_free! {
    gdext_rendering_server_free_rid => rendering,
    gdext_physics_server_3d_free_rid => physics3d,
    gdext_navigation_server_3d_free_rid => navigation3d,
}

cabi_setter! {
    gdext_rendering_server_viewport_set_size(vp_rid: u64, width: i32, height: i32) => |s| {
        if let Some(vp) = s.rendering.viewports.get_mut(&vp_rid) {
            (vp.width, vp.height) = (width.max(1) as u32, height.max(1) as u32);
        }
    },
    gdext_rendering_server_viewport_set_clear_color(vp_rid: u64, r: f32, g: f32, b: f32, a: f32) => |s| {
        if let Some(vp) = s.rendering.viewports.get_mut(&vp_rid) {
            vp.clear_color = [r, g, b, a];
        }
    },
    gdext_rendering_server_viewport_attach_camera(vp_rid: u64, cam_rid: u64) => |s| {
        if let Some(vp) = s.rendering.viewports.get_mut(&vp_rid) {
            vp.camera_rid = cam_rid;
        }
    },
    gdext_rendering_server_instance_set_base(inst_rid: u64, base_rid: u64) => |s| {
        if let Some(inst) = s.rendering.instances.get_mut(&inst_rid) {
            inst.base_rid = base_rid;
        }
    },
    gdext_physics_server_3d_space_set_active(space_rid: u64, active: GDExtensionBool) => |s| {
        s.physics3d.spaces.insert(space_rid, active != 0);
    },
    gdext_physics_server_3d_body_set_mode(body_rid: u64, mode: i32) => |s| {
        if let Some(b) = s.physics3d.bodies.get_mut(&body_rid) {
            b.mode = mode;
        }
    },
    gdext_physics_server_3d_body_set_space(body_rid: u64, space_rid: u64) => |s| {
        if let Some(b) = s.physics3d.bodies.get_mut(&body_rid) {
            b.space_rid = space_rid;
        }
    },
    gdext_physics_server_3d_body_add_shape(body_rid: u64, shape_rid: u64) => |s| {
        if let Some(b) = s.physics3d.bodies.get_mut(&body_rid) {
            b.shapes.push(shape_rid);
        }
    },
    gdext_physics_server_3d_space_step(space_rid: u64, dt: f32) => |s| {
        s.physics3d.step_space(space_rid, dt);
    },
    gdext_navigation_server_3d_map_set_active(map_rid: u64, active: GDExtensionBool) => |s| {
        if let Some(m) = s.navigation3d.maps.get_mut(&map_rid) {
            m.active = active != 0;
        }
    },
    gdext_navigation_server_3d_region_set_map(region_rid: u64, map_rid: u64) => |s| {
        s.navigation3d.region_set_map(region_rid, map_rid);
    },
    gdext_navigation_server_3d_agent_set_map(agent_rid: u64, map_rid: u64) => |s| {
        if let Some(ag) = s.navigation3d.agents.get_mut(&agent_rid) {
            ag.map_rid = map_rid;
        }
        if map_rid != 0
            && let Some(m) = s.navigation3d.maps.get_mut(&map_rid)
            && !m.agents.contains(&agent_rid)
        {
            m.agents.push(agent_rid);
        }
    },
    gdext_navigation_server_3d_map_step(map_rid: u64, dt: f32) => |s| {
        s.navigation3d.map_step(map_rid, dt);
    },
}

cabi_pod_setter! {
    gdext_rendering_server_instance_set_transform(inst_rid: u64, xform: *const [f32; 12]) => |s, mat| {
        if let Some(i) = s.rendering.instances.get_mut(&inst_rid) {
            i.transform = mat;
        }
    },
    gdext_physics_server_3d_body_set_position(body_rid: u64, pos: *const [f32; 3]) => |s, p| {
        if let Some(b) = s.physics3d.bodies.get_mut(&body_rid) {
            b.position = p;
        }
    },
    gdext_physics_server_3d_body_apply_central_impulse(body_rid: u64, impulse: *const [f32; 3]) => |s, imp| {
        if let Some(b) = s.physics3d.bodies.get_mut(&body_rid) {
            for (vel, delta) in b.velocity.iter_mut().zip(imp) {
                *vel += delta;
            }
        }
    },
    gdext_navigation_server_3d_agent_set_position(agent_rid: u64, pos: *const [f32; 3]) => |s, p| {
        if let Some(ag) = s.navigation3d.agents.get_mut(&agent_rid) {
            ag.position = p;
        }
    },
    gdext_navigation_server_3d_agent_set_velocity(agent_rid: u64, vel: *const [f32; 3]) => |s, v| {
        if let Some(ag) = s.navigation3d.agents.get_mut(&agent_rid) {
            ag.velocity = v;
        }
    },
}

cabi_pod_getter! {
    gdext_physics_server_3d_body_get_position(body_rid: u64, r_pos: *mut [f32; 3]) => |s| {
        s.physics3d.bodies.get(&body_rid).map(|b| b.position)
    },
    gdext_navigation_server_3d_agent_get_position(agent_rid: u64, r_pos: *mut [f32; 3]) => |s| {
        s.navigation3d.agents.get(&agent_rid).map(|a| a.position)
    },
}

/// # Safety
/// Standard C-ABI entrypoint.
pub unsafe extern "C" fn gdext_physics_server_3d_sphere_shape_create(radius: f32) -> u64 {
    ffi_guard(0, || {
        access_servers(|s| s.physics3d.sphere_shape_create(radius))
    })
}

/// # Safety
/// `half_extents` must be null or point to readable `[f32; 3]` bytes (alignment not required).
pub unsafe extern "C" fn gdext_physics_server_3d_box_shape_create(
    half_extents: *const [f32; 3],
) -> u64 {
    ffi_guard(0, || {
        let he = if half_extents.is_null() {
            [0.5; 3]
        } else {
            // SAFETY: `half_extents` was checked non-null; `read_unaligned` safely reads
            // `[f32; 3]` bytes without requiring caller pointer alignment.
            unsafe { core::ptr::read_unaligned(half_extents) }
        };
        access_servers(|s| s.physics3d.box_shape_create(he))
    })
}

/// # Safety
/// Non-null `from`, `to`, `r_hit_pos`, `r_hit_normal`, and `r_hit_body` must point to readable/writable
/// bytes of their respective POD types (alignment not required).
pub unsafe extern "C" fn gdext_physics_server_3d_space_intersect_ray(
    space_rid: u64,
    from: *const [f32; 3],
    to: *const [f32; 3],
    mask: u32,
    r_hit_pos: *mut [f32; 3],
    r_hit_normal: *mut [f32; 3],
    r_hit_body: *mut u64,
) -> GDExtensionBool {
    if from.is_null() || to.is_null() {
        return 0;
    }
    ffi_guard(0, || {
        // SAFETY: Both `from` and `to` were checked non-null; `read_unaligned` avoids alignment UB.
        let (a, b) = unsafe { (core::ptr::read_unaligned(from), core::ptr::read_unaligned(to)) };
        if let Some((body_rid, hit_pos, hit_normal)) =
            access_servers(|s| s.physics3d.intersect_ray(space_rid, a, b, mask))
        {
            if !r_hit_pos.is_null() {
                // SAFETY: `r_hit_pos` verified non-null; `write_unaligned` avoids alignment UB.
                unsafe { core::ptr::write_unaligned(r_hit_pos, hit_pos) };
            }
            if !r_hit_normal.is_null() {
                // SAFETY: `r_hit_normal` verified non-null; `write_unaligned` avoids alignment UB.
                unsafe { core::ptr::write_unaligned(r_hit_normal, hit_normal) };
            }
            if !r_hit_body.is_null() {
                // SAFETY: `r_hit_body` verified non-null; `write_unaligned` avoids alignment UB.
                unsafe { core::ptr::write_unaligned(r_hit_body, body_rid) };
            }
            1
        } else {
            0
        }
    })
}

/// # Safety
/// `vertices` must point to at least `vertex_count` readable `[f32; 3]` items when
/// `3 <= vertex_count <= MAX_NAVMESH_POLYGON_VERTICES` (alignment not required).
pub unsafe extern "C" fn gdext_navigation_server_3d_region_add_polygon(
    region_rid: u64,
    vertices: *const [f32; 3],
    vertex_count: i32,
) -> i32 {
    if vertices.is_null() || vertex_count < 3 {
        return -1;
    }
    let count = vertex_count as usize;
    if count > MAX_NAVMESH_POLYGON_VERTICES {
        return -1;
    }
    ffi_guard(-1, || {
        let mut verts = Vec::with_capacity(count);
        for i in 0..count {
            // SAFETY: `vertices` is non-null, `count <= MAX_NAVMESH_POLYGON_VERTICES` prevents
            // OOM/offset overflow, caller guarantees `count` readable `[f32; 3]` items, and
            // `read_unaligned` avoids alignment UB on packed FFI buffers.
            verts.push(unsafe { core::ptr::read_unaligned(vertices.add(i)) });
        }
        access_servers(|s| {
            s.navigation3d
                .region_add_polygon(region_rid, verts)
                .map_or(-1, |idx| i32::try_from(idx).unwrap_or(-1))
        })
    })
}

/// # Safety
/// `origin` and `dest` must be non-null; `r_points` must have capacity for at least
/// `min(max_points, MAX_NAV_PATH_POINTS)` `[f32; 3]` items when non-null (alignment not required).
pub unsafe extern "C" fn gdext_navigation_server_3d_map_get_path(
    map_rid: u64,
    origin: *const [f32; 3],
    dest: *const [f32; 3],
    r_points: *mut [f32; 3],
    max_points: i32,
) -> i32 {
    if origin.is_null() || dest.is_null() {
        return 0;
    }
    ffi_guard(0, || {
        // SAFETY: `origin` and `dest` verified non-null; `read_unaligned` avoids alignment UB.
        let (a, b) = unsafe {
            (
                core::ptr::read_unaligned(origin),
                core::ptr::read_unaligned(dest),
            )
        };
        let pts = access_servers(|s| s.navigation3d.map_get_path(map_rid, a, b));
        let total = i32::try_from(pts.len()).unwrap_or(i32::MAX);
        if !r_points.is_null() && max_points > 0 {
            let cap = (max_points as usize).min(MAX_NAV_PATH_POINTS);
            let count = pts.len().min(cap);
            for (i, &pt) in pts.iter().take(count).enumerate() {
                // SAFETY: `r_points` verified non-null with caller capacity >= `count <= MAX_NAV_PATH_POINTS`;
                // `write_unaligned` avoids alignment UB on packed FFI output buffers.
                unsafe { core::ptr::write_unaligned(r_points.add(i), pt) };
            }
        }
        total
    })
}

/// # Safety
/// `point` and `r_closest` must be valid readable/writable `[f32; 3]` pointers (alignment not required).
pub unsafe extern "C" fn gdext_navigation_server_3d_map_get_closest_point(
    map_rid: u64,
    point: *const [f32; 3],
    r_closest: *mut [f32; 3],
) -> GDExtensionBool {
    if point.is_null() || r_closest.is_null() {
        return 0;
    }
    ffi_guard(0, || {
        // SAFETY: `point` verified non-null; `read_unaligned` avoids alignment UB.
        let p = unsafe { core::ptr::read_unaligned(point) };
        if let Some(closest) = access_servers(|s| s.navigation3d.map_get_closest_point(map_rid, p))
        {
            // SAFETY: `r_closest` verified non-null; `write_unaligned` avoids alignment UB.
            unsafe { core::ptr::write_unaligned(r_closest, closest) };
            1
        } else {
            0
        }
    })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn arg_i64(args: &[IrValue], idx: usize) -> Option<i64> {
    match args.get(idx) {
        Some(IrValue::I64(i)) => Some(*i),
        Some(IrValue::F64(f)) => Some(*f as i64),
        Some(IrValue::Bool(b)) => Some(i64::from(*b)),
        _ => None,
    }
}

fn arg_u64(args: &[IrValue], idx: usize) -> Option<u64> {
    arg_i64(args, idx).and_then(|v| u64::try_from(v).ok())
}

fn arg_f32(args: &[IrValue], idx: usize) -> Option<f32> {
    match args.get(idx) {
        Some(IrValue::F64(f)) => Some(*f as f32),
        Some(IrValue::I64(i)) => Some(*i as f32),
        _ => None,
    }
}

fn arg_bool(args: &[IrValue], idx: usize) -> Option<bool> {
    match args.get(idx) {
        Some(IrValue::Bool(b)) => Some(*b),
        Some(IrValue::I64(i)) => Some(*i != 0),
        _ => None,
    }
}

fn arg_vec3(args: &[IrValue], idx: usize) -> Option<[f32; 3]> {
    match args.get(idx) {
        Some(IrValue::Vec3(v)) => Some(*v),
        _ => None,
    }
}

fn ray_sphere(
    from: [f32; 3],
    dir: [f32; 3],
    center: [f32; 3],
    radius: f32,
) -> Option<(f32, [f32; 3])> {
    let m = [
        from[0] - center[0],
        from[1] - center[1],
        from[2] - center[2],
    ];
    let b = m[0] * dir[0] + m[1] * dir[1] + m[2] * dir[2];
    let c = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]) - radius * radius;
    if c > 0.0 && b > 0.0 {
        return None;
    }
    let dir_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    if dir_sq <= 1e-12 {
        return None;
    }
    let discr = b * b - dir_sq * c;
    if discr < 0.0 {
        return None;
    }
    let t = ((-b - discr.sqrt()) / dir_sq).max(0.0);
    if t > 1.0 {
        return None;
    }
    let hit = [
        from[0] + dir[0] * t,
        from[1] + dir[1] * t,
        from[2] + dir[2] * t,
    ];
    let n = [hit[0] - center[0], hit[1] - center[1], hit[2] - center[2]];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
    Some((t, [n[0] / len, n[1] / len, n[2] / len]))
}

fn ray_aabb(
    from: [f32; 3],
    dir: [f32; 3],
    min: [f32; 3],
    max: [f32; 3],
) -> Option<(f32, [f32; 3])> {
    let (mut tmin, mut tmax, mut normal) = (0.0_f32, 1.0_f32, [0.0_f32; 3]);
    for i in 0..3 {
        if dir[i].abs() < 1e-7 {
            if from[i] < min[i] || from[i] > max[i] {
                return None;
            }
        } else {
            let inv = 1.0 / dir[i];
            let (mut t1, mut t2) = ((min[i] - from[i]) * inv, (max[i] - from[i]) * inv);
            let mut n = [0.0_f32; 3];
            n[i] = if inv < 0.0 { 1.0 } else { -1.0 };
            if t1 > t2 {
                core::mem::swap(&mut t1, &mut t2);
                n[i] = -n[i];
            }
            if t1 > tmin {
                tmin = t1;
                normal = n;
            }
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some((tmin, normal))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_add_polygon_rejects_oom_bomb_and_invalid_vertex_counts() {
        // SAFETY: Pure C-ABI handle lifecycle calls.
        let reg = unsafe { gdext_navigation_server_3d_region_create() };
        let tri = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];

        // SAFETY: Checking boundary rejection of adversarial/invalid lengths; oversized counts
        // return -1 before dereferencing `vertices`.
        unsafe {
            assert_eq!(
                gdext_navigation_server_3d_region_add_polygon(reg, core::ptr::null(), 3),
                -1
            );
            assert_eq!(
                gdext_navigation_server_3d_region_add_polygon(reg, tri.as_ptr(), -10),
                -1
            );
            assert_eq!(
                gdext_navigation_server_3d_region_add_polygon(reg, tri.as_ptr(), 2),
                -1
            );
            assert_eq!(
                gdext_navigation_server_3d_region_add_polygon(
                    reg,
                    tri.as_ptr(),
                    (MAX_NAVMESH_POLYGON_VERTICES as i32) + 1
                ),
                -1
            );
            // 25.7 GB OOM bomb (`i32::MAX * 12` bytes) must be rejected instantaneously.
            assert_eq!(
                gdext_navigation_server_3d_region_add_polygon(reg, tri.as_ptr(), i32::MAX),
                -1
            );
            // Valid triangle still succeeds.
            assert_eq!(
                gdext_navigation_server_3d_region_add_polygon(reg, tri.as_ptr(), 3),
                0
            );
            assert_eq!(gdext_navigation_server_3d_free_rid(reg), 1);
        }
    }

    #[test]
    fn ffi_pod_entrypoints_handle_unaligned_and_null_pointers_safely() {
        // SAFETY: Test exercises unaligned byte buffers with exact byte sizes matching the POD types.
        unsafe {
            let space = gdext_physics_server_3d_space_create();
            let body = gdext_physics_server_3d_body_create();
            let mut he_buf = [0_u8; 32];
            let he_ptr = he_buf.as_mut_ptr().add(1) as *mut [f32; 3];
            assert_ne!((he_ptr as usize) % core::mem::align_of::<f32>(), 0);
            core::ptr::write_unaligned(he_ptr, [1.0_f32, 1.0, 1.0]);
            let shape = gdext_physics_server_3d_box_shape_create(he_ptr);
            gdext_physics_server_3d_body_set_space(body, space);
            gdext_physics_server_3d_body_add_shape(body, shape);

            // Set & get position via unaligned pointers.
            let mut pos_buf = [0_u8; 32];
            let pos_in = pos_buf.as_mut_ptr().add(1) as *mut [f32; 3];
            core::ptr::write_unaligned(pos_in, [0.0_f32, 0.0, 5.0]);
            gdext_physics_server_3d_body_set_position(body, pos_in);

            let mut out_buf = [0_u8; 32];
            let pos_out = out_buf.as_mut_ptr().add(3) as *mut [f32; 3];
            assert_eq!(gdext_physics_server_3d_body_get_position(body, pos_out), 1);
            assert_eq!(core::ptr::read_unaligned(pos_out), [0.0, 0.0, 5.0]);

            // Raycast with unaligned inputs and unaligned outputs.
            let mut ray_buf = [0_u8; 96];
            let from_p = ray_buf.as_mut_ptr().add(1) as *mut [f32; 3];
            let to_p = ray_buf.as_mut_ptr().add(17) as *mut [f32; 3];
            let hit_pos_p = ray_buf.as_mut_ptr().add(33) as *mut [f32; 3];
            let hit_n_p = ray_buf.as_mut_ptr().add(49) as *mut [f32; 3];
            let hit_body_p = ray_buf.as_mut_ptr().add(65) as *mut u64;
            core::ptr::write_unaligned(from_p, [0.0, 0.0, 0.0]);
            core::ptr::write_unaligned(to_p, [0.0, 0.0, 10.0]);
            assert_eq!(
                gdext_physics_server_3d_space_intersect_ray(
                    space,
                    from_p,
                    to_p,
                    u32::MAX,
                    hit_pos_p,
                    hit_n_p,
                    hit_body_p,
                ),
                1
            );
            assert_eq!(core::ptr::read_unaligned(hit_body_p), body);
            let hit_pos = core::ptr::read_unaligned(hit_pos_p);
            assert!((hit_pos[2] - 4.0).abs() < 1e-4, "hit_pos={hit_pos:?}");

            // Unaligned navmesh polygon + path + closest point.
            let map = gdext_navigation_server_3d_map_create();
            let reg = gdext_navigation_server_3d_region_create();
            gdext_navigation_server_3d_region_set_map(reg, map);
            let mut poly_buf = [0_u8; 64];
            let poly_ptr = poly_buf.as_mut_ptr().add(1) as *mut [f32; 3];
            let tri = [[0.0_f32, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 4.0]];
            for (i, v) in tri.into_iter().enumerate() {
                core::ptr::write_unaligned(poly_ptr.add(i), v);
            }
            assert_eq!(gdext_navigation_server_3d_region_add_polygon(reg, poly_ptr, 3), 0);

            let mut nav_buf = [0_u8; 96];
            let o_ptr = nav_buf.as_mut_ptr().add(1) as *mut [f32; 3];
            let d_ptr = nav_buf.as_mut_ptr().add(17) as *mut [f32; 3];
            let out_pts = nav_buf.as_mut_ptr().add(33) as *mut [f32; 3];
            core::ptr::write_unaligned(o_ptr, [0.5, 0.0, 0.5]);
            core::ptr::write_unaligned(d_ptr, [2.0, 0.0, 0.5]);
            let n_pts = gdext_navigation_server_3d_map_get_path(map, o_ptr, d_ptr, out_pts, 4);
            assert!(n_pts >= 1);
            assert_eq!(
                gdext_navigation_server_3d_map_get_closest_point(map, o_ptr, out_pts),
                1
            );

            // Null pointers return safe fallbacks cleanly.
            assert_eq!(
                gdext_physics_server_3d_body_get_position(body, core::ptr::null_mut()),
                0
            );
            assert_eq!(
                gdext_navigation_server_3d_map_get_path(
                    map,
                    core::ptr::null(),
                    d_ptr,
                    core::ptr::null_mut(),
                    -1
                ),
                0
            );
            assert_eq!(
                gdext_navigation_server_3d_map_get_closest_point(
                    map,
                    core::ptr::null(),
                    core::ptr::null_mut()
                ),
                0
            );

            let _ = gdext_physics_server_3d_free_rid(shape);
            let _ = gdext_physics_server_3d_free_rid(body);
            let _ = gdext_physics_server_3d_free_rid(space);
            let _ = gdext_navigation_server_3d_free_rid(reg);
            let _ = gdext_navigation_server_3d_free_rid(map);
        }
    }

    #[test]
    fn ffi_guard_traps_panics_without_unwinding() {
        let out = ffi_guard(-1_i32, || {
            panic!("simulated FFI boundary panic");
        });
        assert_eq!(out, -1);
    }
}
