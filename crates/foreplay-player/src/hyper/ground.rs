// SPDX-License-Identifier: MPL-2.0
//! Shared render/contact heights. Mirrors LandscapeDataAccess::GetLocalHeight
//! (LandscapeDataAccess.h) and component positioning in LandscapeComponent.h.
//! Query each authored aggregate body where available. Mesh bounds are a
//! fallback for primitives or placements without aggregate shapes.
mod body;
mod boom;
mod faces;
pub mod mesh;
use super::{Placement, bounded, world_position};
use crate::hyper_play::{FixtureRole, PlayState};
use bevy_math::{Mat4, Vec3, vec3};
use std::{collections::BTreeMap, path::Path};

#[derive(Debug)]
pub struct Heightfield {
    origin: Vec3,
    spacing: Vec3,
    values: Vec<u16>,
    pub width: usize,
    pub height: usize,
}
impl Heightfield {
    pub fn grid(&self) -> (Vec3, Vec3, &[u16]) {
        (self.origin, self.spacing, &self.values)
    }
    pub fn load(path: &Path) -> Result<Self, String> {
        Self::parse(&bounded(path, 70 << 20)?)
    }
    pub fn parse(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < 64 || &raw[..8] != b"FPUE5LND" {
            return Err("Landscape header".into());
        }
        let width = u32::from_le_bytes(raw[56..60].try_into().unwrap()) as usize;
        let height = u32::from_le_bytes(raw[60..64].try_into().unwrap()) as usize;
        if width < 2
            || height < 2
            || width
                .checked_mul(height)
                .is_none_or(|n| n > 32_000_000 || raw.len() != 64 + n * 2)
        {
            return Err("Landscape dimensions".into());
        }
        let f = |i: usize| f64::from_le_bytes(raw[i..i + 8].try_into().unwrap()) as f32;
        let origin = world_position(vec3(f(8), f(16), f(24)));
        let spacing = vec3(f(32), f(40), f(48) / 128.) * 0.01;
        if !origin.is_finite() || !spacing.is_finite() || spacing.min_element() <= 0. {
            return Err("Landscape basis".into());
        }
        let values = raw[64..]
            .chunks_exact(2)
            .map(|a| u16::from_le_bytes(a.try_into().unwrap()))
            .collect();
        Ok(Self {
            origin,
            spacing,
            width,
            height,
            values,
        })
    }
    fn elevation(&self, x: usize, y: usize) -> f32 {
        self.origin.y + (self.values[y * self.width + x] as f32 - 32768.) * self.spacing.z
    }
    pub fn vertex(&self, x: usize, y: usize) -> Option<Vec3> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(vec3(
            self.origin.x + y as f32 * self.spacing.y,
            self.elevation(x, y),
            self.origin.z - x as f32 * self.spacing.x,
        ))
    }
    pub fn sample(&self, x: f32, z: f32) -> Option<f32> {
        let a = (self.origin.z - z) / self.spacing.x;
        let b = (x - self.origin.x) / self.spacing.y;
        if !(0.0..=(self.width - 1) as f32).contains(&a)
            || !(0.0..=(self.height - 1) as f32).contains(&b)
        {
            return None;
        }
        let i = (a as usize).min(self.width - 2);
        let j = (b as usize).min(self.height - 2);
        let (u, v) = (a - i as f32, b - j as f32);
        let p = self.elevation(i, j);
        let q = self.elevation(i + 1, j + 1);
        Some(if u > v {
            p * (1. - u) + self.elevation(i + 1, j) * (u - v) + q * v
        } else {
            p * (1. - v) + self.elevation(i, j + 1) * (v - u) + q * u
        })
    }
}

#[derive(Debug)]
struct Volume {
    test: body::Test,
    inv: Mat4,
    lo: Vec3,
    hi: Vec3,
}
impl Volume {
    /// Vertical line against an affine box. Return lower surface, upper surface and upper slope.
    fn interval(&self, x: f32, z: f32) -> Option<(f32, f32, f32)> {
        let p = self.inv.transform_point3(vec3(x, 0., z));
        let dy = self.inv.y_axis.truncate();
        let (mut lo, mut hi, mut normal) = (f32::NEG_INFINITY, f32::INFINITY, 0.);
        for j in 0..3 {
            if dy[j].abs() < 1e-5 {
                if p[j] < self.lo[j] || p[j] > self.hi[j] {
                    return None;
                }
            } else {
                let a = (self.lo[j] - p[j]) / dy[j];
                let b = (self.hi[j] - p[j]) / dy[j];
                lo = lo.max(a.min(b));
                let edge = a.max(b);
                if edge < hi {
                    hi = edge;
                    normal = dy[j].abs() / self.inv.row(j).truncate().length();
                }
                if lo > hi {
                    return None;
                }
            }
        }
        self.test.refine(self.inv, p, dy, lo, hi, normal)
    }
}
const CELL: f32 = 5.;
fn cell(x: f32, z: f32) -> (i32, i32) {
    ((x / CELL).floor() as i32, (z / CELL).floor() as i32)
}
#[derive(Debug, Default)]
pub struct Ground {
    pub landscape: Option<Heightfield>,
    layers: Option<Box<[Ground; 2]>>,
    variant: bool,
    boxes: Vec<Volume>,
    trim: boom::Trim,
    moving: Vec<(usize, Mat4)>,
    complex: faces::Grid,
    hinges: Vec<body::Hinge>,
    pub body_parts: usize,
    grid: BTreeMap<(i32, i32), Vec<usize>>,
    pub without_bounds: usize,
    pub large_meshes: usize,
}
impl Ground {
    pub fn build(
        archive: &Path,
        map: u32,
        main_map: u32,
        placements: &[Placement],
        play: &PlayState,
    ) -> Result<Self, String> {
        Self::build_with_marker(archive, map, main_map, placements, play, None, None)
    }
    pub(super) fn build_with_marker(
        archive: &Path,
        map: u32,
        main_map: u32,
        placements: &[Placement],
        play: &PlayState,
        marker: Option<usize>,
        variants: Option<&BTreeMap<usize, bool>>,
    ) -> Result<Self, String> {
        let scene = archive.join("scene");
        let landscape = if map == main_map {
            Some(Heightfield::load(&scene.join("terrain.fpl"))?)
        } else if map == 8873 {
            Some(Heightfield::load(&scene.join("terrain-8873.fpl"))?)
        } else {
            None
        };
        let bounds: BTreeMap<u32, [[f32; 3]; 2]> =
            serde_json::from_slice(&bounded(&scene.join("mesh-bounds.json"), 16 << 20)?)
                .map_err(|e| e.to_string())?;
        let mut ground = Self {
            landscape,
            ..Default::default()
        };
        let bodies = body::load(&bounded(&scene.join("collision.json"), 16 << 20)?)?;
        let flags = scene.join("contact-meshes.json");
        let complex: Vec<u32> = if flags.try_exists().map_err(|e| e.to_string())? {
            let rows: Vec<u32> =
                serde_json::from_slice(&bounded(&flags, 64 << 10)?).map_err(|e| e.to_string())?;
            if rows.len() > 4096 || rows.windows(2).any(|r| r[0] >= r[1]) {
                return Err("Unordered mesh contacts".into());
            }
            rows
        } else {
            vec![]
        };
        let doors = play
            .fixtures()
            .filter(|f| f.role == FixtureRole::Door)
            .map(|f| f.node)
            .collect::<std::collections::BTreeSet<_>>();
        let mut layers = variants.map(|_| Box::new([Ground::default(), Ground::default()]));
        for (index, p) in placements
            .iter()
            .enumerate()
            .filter(|(_, p)| p.collision || p.mesh == 7171)
        {
            let ground = match (variants.and_then(|v| v.get(&index)), &mut layers) {
                (Some(&alternate), Some(pair)) => &mut pair[usize::from(alternate)],
                _ => &mut ground,
            };
            if !p.collision {
                // SM_ChamferCube trims use no character collision. Restrict
                // only the camera boom at those decorative walls and awnings.
                if !doors.contains(&p.owner) {
                    ground.trim.insert(p.matrix);
                }
                continue;
            }
            let pivot = doors.contains(&p.owner).then(|| p.matrix.w_axis.truncate());
            if pivot.is_none() && complex.binary_search(&p.mesh).is_ok() {
                let path = scene.join("meshes").join(format!("{}.fpm", p.mesh));
                if path.is_symlink() {
                    return Err("Unsafe contact mesh".into());
                }
                ground.complex.add(p.matrix, &bounded(&path, 16 << 20)?)?;
                continue;
            }
            let first = ground.boxes.len();
            if let Some(elements) = bodies.get(&p.mesh) {
                for e in elements {
                    ground.attach(p.matrix * e.local, e.lo, e.hi, e.test.clone(), pivot)?;
                }
                ground.body_parts += ground.boxes.len() - first;
            } else {
                let Some([lo, hi]) = bounds.get(&p.mesh).copied() else {
                    ground.without_bounds += 1;
                    continue;
                };
                let (lo, hi) = (Vec3::from_array(lo), Vec3::from_array(hi));
                if !lo.is_finite() || !hi.is_finite() || lo.cmpgt(hi).any() {
                    return Err("Invalid asset bounds".into());
                }
                ground.attach(p.matrix, lo, hi, body::Test::Box, pivot)?;
            }
            if Some(index) == marker {
                for id in first..ground.boxes.len() {
                    ground.moving.push((id, ground.boxes[id].inv));
                }
            }
            if pivot.is_some() {
                let range = first..ground.boxes.len();
                let inverse = ground.boxes[range.clone()].iter().map(|v| v.inv).collect();
                ground.hinges.push(body::Hinge {
                    owner: p.owner,
                    mesh: p.mesh,
                    part: index,
                    source: p.matrix,
                    model: p.matrix,
                    angle: 0.,
                    range,
                    inverse,
                });
            }
        }
        // Remove the authored static footprint. One moving hull is
        // queried separately, avoiding per-tick broadphase allocations.
        if !ground.moving.is_empty() {
            for ids in ground.grid.values_mut() {
                ids.retain(|i| !ground.moving.iter().any(|(m, _)| m == i));
            }
        }
        ground.layers = layers;
        ground.sync(play);
        Ok(ground)
    }
    pub(super) fn shift_marker(&mut self, offset: Vec3) {
        for &(i, base) in &self.moving {
            self.boxes[i].inv = base * Mat4::from_translation(-offset);
        }
    }
    pub fn sync(&mut self, play: &PlayState) {
        if self.hinges.is_empty() {
            return;
        }
        for f in play.fixtures().filter(|v| v.role == FixtureRole::Door) {
            for h in self.hinges.iter_mut().filter(|h| h.owner == f.node) {
                h.rotate(&mut self.boxes, f.rotation_y(h.mesh));
            }
        }
    }
    pub fn doors(&self) -> impl Iterator<Item = (usize, Mat4)> + '_ {
        self.hinges.iter().map(|h| (h.part, h.model))
    }
    #[cfg(test)]
    fn insert(&mut self, m: Mat4, lo: Vec3, hi: Vec3) -> Result<(), String> {
        self.attach(m, lo, hi, body::Test::Box, None)
    }
    fn attach(
        &mut self,
        m: Mat4,
        lo: Vec3,
        hi: Vec3,
        test: body::Test,
        pivot: Option<Vec3>,
    ) -> Result<(), String> {
        let inv = m.inverse();
        let center = m.transform_point3((lo + hi) * 0.5);
        let r = (hi - lo) * 0.5;
        let ext = m.x_axis.truncate().abs() * r.x
            + m.y_axis.truncate().abs() * r.y
            + m.z_axis.truncate().abs() * r.z;
        if !inv.is_finite() || !ext.is_finite() || !center.is_finite() {
            return Err("Invalid volume".into());
        }
        // A compound landscape, sky shell or complete building cannot act as one solid.
        if ext.max_element() > 220. || (ext.y > 2.3 && ext.x.max(ext.z) > 6.5) {
            self.large_meshes += 1;
            return Ok(());
        }
        let i = self.boxes.len();
        // Cover the full sweep once. Rotating a door updates just the inverse
        // query matrix, never the shared grid or unrelated occupants.
        let (a, b) = if let Some(p) = pivot {
            let v = (center - p).abs() + ext;
            let r = v.x.hypot(v.z);
            if r > 32. {
                return Err("Oversize door sweep".into());
            }
            (cell(p.x - r, p.z - r), cell(p.x + r, p.z + r))
        } else {
            (
                cell(center.x - ext.x, center.z - ext.z),
                cell(center.x + ext.x, center.z + ext.z),
            )
        };
        self.boxes.push(Volume { inv, lo, hi, test });
        for x in a.0..=b.0 {
            for z in a.1..=b.1 {
                self.grid.entry((x, z)).or_default().push(i)
            }
        }
        Ok(())
    }
    pub fn volumes(&self) -> usize {
        self.boxes.len()
    }
    pub fn contact_faces(&self) -> usize {
        self.complex.len()
    }
    pub(super) fn select_instance(&mut self, alternate: bool) {
        self.variant = alternate;
    }
    fn column(&self, x: f32, z: f32) -> impl Iterator<Item = (f32, f32, f32)> + '_ {
        self.local_column(x, z).chain(
            self.layers
                .iter()
                .flat_map(move |pair| pair[usize::from(self.variant)].local_column(x, z)),
        )
    }
    fn local_column(&self, x: f32, z: f32) -> impl Iterator<Item = (f32, f32, f32)> + '_ {
        self.grid
            .get(&cell(x, z))
            .into_iter()
            .flatten()
            .filter_map(move |&i| self.boxes[i].interval(x, z))
            .chain(
                self.moving
                    .iter()
                    .filter_map(move |&(i, _)| self.boxes[i].interval(x, z)),
            )
            .chain(self.complex.column(x, z))
    }
    pub fn floor(&self, x: f32, z: f32, above: f32) -> f32 {
        let terrain = self
            .landscape
            .as_ref()
            .and_then(|t| t.sample(x, z))
            .unwrap_or(-80.);
        self.column(x, z)
            .filter_map(|(_, top, n)| (top <= above && n >= 0.59).then_some(top))
            .fold(terrain, f32::max)
    }
    pub fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.blocked_height(p, r, 1.72)
    }
    pub(super) fn blocked_height(&self, p: Vec3, r: f32, height: f32) -> bool {
        const STEP_HEIGHT: f32 = 0.45;
        if self
            .landscape
            .as_ref()
            .is_some_and(|t| t.sample(p.x, p.z).is_none())
        {
            return true;
        }
        const RING: [(f32, f32); 9] = [
            (0., 0.),
            (1., 0.),
            (-1., 0.),
            (0., 1.),
            (0., -1.),
            (0.707, 0.707),
            (-0.707, 0.707),
            (0.707, -0.707),
            (-0.707, -0.707),
        ];
        RING.iter().any(|(x, z)| {
            self.column(p.x + r * x, p.z + r * z)
                .any(|(bottom, top, _)| top > p.y + STEP_HEIGHT && bottom < p.y + height)
        })
    }
    /// Mirrors AC_TraversalTracer ledge width, front depth and lateral
    /// depth gates. Reject a narrow rail, unsupported edge or sloped lip.
    pub(super) fn ledge(
        &self,
        feet: Vec3,
        dir: Vec3,
        width: f32,
        depth: f32,
        lateral: f32,
    ) -> Option<Vec3> {
        let side = dir.cross(Vec3::Y);
        let top = |p: Vec3| self.floor(p.x, p.z, feet.y + 2.55);
        for i in 1..=23 {
            let lip = feet + dir * (i as f32 * 0.05);
            let y = top(lip);
            if y < feet.y + 0.4 {
                continue;
            }
            let supported = |p: Vec3| (top(p) - y).abs() < 0.045;
            // Follow both sides of the front edge before committing a
            // capsule. Probe the full landing footprint beyond the lip.
            for dx in [-0.5, 0., 0.5] {
                let edge = lip + side * (dx * width);
                let start = (0..=14)
                    .map(|j| j as f32 * lateral / 14.)
                    .find(|&z| supported(edge + dir * z))?;
                if start > depth
                    || ![depth, depth + 0.18, depth + 0.33]
                        .iter()
                        .all(|&z| supported(edge + dir * z))
                {
                    return None;
                }
            }
            let dest = (lip + dir * depth).with_y(y);
            return (!self.blocked(dest, 0.33)).then_some(dest);
        }
        None
    }
    pub fn obstructed(&self, p: Vec3) -> bool {
        self.landscape
            .as_ref()
            .and_then(|f| f.sample(p.x, p.z))
            .is_some_and(|h| p.y <= h + 0.12)
            || self
                .column(p.x, p.z)
                .any(|(lo, hi, _)| lo - 0.1 <= p.y && p.y <= hi + 0.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_heightfield_diagonal_and_boundaries() {
        let mut raw = b"FPUE5LND".to_vec();
        for v in [0f64, 0., 0., 100., 100., 12800.] {
            raw.extend(v.to_le_bytes())
        }
        raw.extend(2u32.to_le_bytes());
        raw.extend(2u32.to_le_bytes());
        for n in [32768u16, 32769, 32769, 32772] {
            raw.extend(n.to_le_bytes())
        }
        let terrain = Heightfield::parse(&raw).unwrap();
        assert_eq!(terrain.sample(0., 0.), Some(0.));
        assert_eq!(terrain.sample(0.5, -0.5), Some(2.));
        assert_eq!(terrain.sample(1., -1.), Some(4.));
        assert_eq!(terrain.sample(1.01, -1.), None);
        assert!(Heightfield::parse(&raw[..raw.len() - 1]).is_err());
    }
    #[test]
    fn crouch_clearance_and_ledge_require_real_footprint() {
        let mut g = Ground::default();
        g.insert(Mat4::IDENTITY, vec3(-1., 1.28, -1.), vec3(1., 1.45, 1.))
            .unwrap();
        assert!(g.blocked(Vec3::ZERO, 0.33));
        assert!(!g.blocked_height(Vec3::ZERO, 0.33, 1.2));
        for (width, depth, can) in [(1., 0.2, false), (0.24, 1., false), (1.2, 1., true)] {
            let mut h = Ground::default();
            h.insert(
                Mat4::IDENTITY,
                vec3(0.6, 0., -width * 0.5),
                vec3(0.6 + depth, 1., width * 0.5),
            )
            .unwrap();
            assert_eq!(h.ledge(Vec3::ZERO, Vec3::X, 0.7, 0.375, 0.7).is_some(), can);
        }
    }
    #[test]
    #[ignore = "mounted Hyper controls, synthetic low tunnel"]
    fn low_ceiling_defers_standing_until_capsule_clears() -> Result<(), String> {
        use crate::hyper::{
            Project,
            session::{CROUCH, Campaign, Command, JUMP, SPRINT},
        };
        let root =
            std::path::PathBuf::from(std::env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("archive")?);
        let project = Project::mount(&root)?;
        let mut game = Campaign::open(&root, &project, project.showcase, Some("5434"))?;
        let base = game.player.position;
        let mut tunnel = Ground::default();
        let frame = Mat4::from_translation(base);
        tunnel.insert(frame, vec3(-8., -1., -8.), vec3(8., 0., 8.))?;
        tunnel.insert(frame, vec3(-1., 1.26, -3.), vec3(1., 1.60, -1.))?;
        game.floor = tunnel;
        let forward = |buttons| Command {
            movement: [0., 0., 1.],
            buttons,
            ..Default::default()
        };
        game.step(Command {
            look: [-game.player.yaw, 0.],
            ..Default::default()
        })?;
        for _ in 0..60 {
            game.step(forward(0))?;
        }
        assert!((base.z - game.player.position.z) < 0.70);
        for _ in 0..60 {
            game.step(forward(CROUCH | SPRINT))?;
        }
        assert!(game.floor.blocked(game.player.position, 0.33));
        assert!(game.player.velocity.length() < 2.26);
        game.step(forward(JUMP))?;
        assert_ne!(game.last_command.buttons & CROUCH, 0);
        assert_eq!(game.player.position.y, base.y);
        for _ in 0..120 {
            game.step(forward(0))?;
        }
        assert_eq!(game.last_command.buttons & CROUCH, 0);
        assert!(base.z - game.player.position.z > 3.33);
        Ok(())
    }
    #[test]
    fn support_finds_rotated_step_below_foot_and_ceiling_above() {
        let mut g = Ground::default();
        g.insert(
            Mat4::from_rotation_y(std::f32::consts::FRAC_PI_4),
            vec3(-0.4, -1., -4.),
            vec3(0.4, 0., 4.),
        )
        .unwrap();
        g.insert(Mat4::from_translation(Vec3::Y * 4.), -Vec3::ONE, Vec3::ONE)
            .unwrap();
        assert_eq!(g.floor(0., 0., 1.), 0.);
        assert_eq!(g.floor(0., 0., 6.), 5.);
        assert_eq!(g.floor(2., 2., 1.), 0.);
        assert!(g.floor(2., -2., 1.) < -60.);
        assert!(!g.blocked(Vec3::ZERO, 0.24));
        assert!(g.blocked(Vec3::Y * 2., 0.24));
    }

    #[test]
    fn stair_climbing_steps_up_smoothly_without_riser_blocking() {
        use foreplay_physics::expedition::{Expedition, Input, MovementTuning};

        let mut g = Ground::default();
        // Base floor slab and 5-step staircase ascending along -Z (0.20m rise, 0.36m tread).
        g.insert(Mat4::IDENTITY, vec3(-2., -0.5, -3.), vec3(2., 0., 2.))
            .unwrap();
        for step in 0..5 {
            let top = (step + 1) as f32 * 0.20;
            let z_max = -(step as f32) * 0.36;
            let z_min = if step == 4 {
                -10.0
            } else {
                -((step + 1) as f32) * 0.36 - 0.6
            };
            g.insert(Mat4::IDENTITY, vec3(-1.5, 0., z_min), vec3(1.5, top, z_max))
                .unwrap();
        }

        let mut player = Expedition::new(vec3(0., 0., 0.45));
        let tuning = MovementTuning::default();
        for _ in 0..150 {
            let ceiling = player.position.y + 0.43;
            let report = player.step_tuned(
                Input {
                    movement: vec3(0., 0., -1.),
                    ..Default::default()
                },
                tuning,
                |x, z| g.floor(x, z, ceiling),
                |p, r| g.blocked(p, r),
            );
            assert!(report.valid);
        }
        assert!(
            player.position.y >= 0.99,
            "expected player to climb to top step (1.00m), got y={}",
            player.position.y
        );
    }
}
