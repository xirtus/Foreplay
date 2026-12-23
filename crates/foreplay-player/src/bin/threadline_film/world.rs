// SPDX-License-Identifier: MPL-2.0
//! Threadline survey and render cook. All distances are metres. The design
//! station is arc length in plan, not odometer distance over the bumps.
use super::{Mesh, Route, TrailSample, Vertex};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_core::{
    pcg::CatmullRomSpline3D,
    seed_tree_pcg::{SeedPath, SeedTreeRng as Rng, splitmix64},
};

#[path = "world/cover.rs"]
mod cover;
#[path = "world/crossings.rs"]
mod crossings;
#[path = "world/ground.rs"]
mod ground;
#[path = "world/objects.rs"]
mod objects;

#[derive(Clone, Copy)]
struct Sheet {
    // (station, elevation, clear width)
    keys: &'static [(f32, f32, f32)],
    // (station at apex, exit bearing in radians, turn length)
    bends: &'static [(f32, f32, f32)],
    // (station, rise, diagonal skew)
    roots: &'static [(f32, f32, f32)],
    deck: Option<(f32, f32)>,
    seed: u64,
}

/// Root positions, rises and skew, followed by the deck start and length.
/// Use the survey itself so a retimed ride cannot desynchronize the hits.
pub(super) fn audio_surface(route: Route) -> (&'static [(f32, f32, f32)], Option<(f32, f32)>) {
    let survey = sheet(route);
    (survey.roots, survey.deck)
}

fn sheet(route: Route) -> Sheet {
    match route {
        Route::Alder => Sheet {
            keys: &[
                (0., 0., 1.80),
                (55., -5., 1.30),
                (108., -12., 1.04),
                (160., -19., 1.48),
                (236., -30., 1.13),
                (375., -48., 1.10),
                (520., -61., 1.70),
            ],
            bends: &[
                (5., -0.85, 9.),
                (19., 0.97, 14.),
                (43., -1.15, 12.),
                (62., 0.24, 8.),
                (75., 1.28, 11.),
                (93., -0.38, 10.),
                (114., -1.25, 8.),
                (129., 0.54, 11.),
                (147., -0.94, 9.),
                (157., 0.96, 9.12),
                (166., -0.48, 9.72),
                (181., -1.24, 8.),
                (198., 1.29, 14.),
                (224., 0.46, 10.),
                (248., -1.17, 10.),
                (268., 0.48, 9.),
                (279., 1.30, 8.),
                (301., -1.29, 14.),
                (335., 1.15, 14.),
                (350., 0.33, 7.),
                (366., -1.08, 10.),
                (380., 0.46, 9.),
                (395., 1.29, 8.),
                (418., -1.29, 17.),
                (441., -0.13, 8.),
                (455., 1.32, 9.),
                (479., -0.87, 16.),
                (500., 0.28, 10.),
            ],
            roots: &[(81., 0.06, 0.32), (293., 0.07, -0.32), (399., 0.09, 0.35)],
            deck: Some((236., 7.)),
            seed: 0xade4,
        },
        Route::Hemlock => Sheet {
            keys: &[
                (0., 0., 1.60),
                (74., -10., 1.16),
                (140., -25., 1.00),
                (220., -44., 1.08),
                (335., -66., 1.22),
                (485., -94., 1.10),
                (640., -109., 1.85),
            ],
            bends: &[
                (4., 1.26, 8.),
                (22., -1.32, 12.),
                (48., 0.94, 11.),
                (63., -0.46, 8.),
                (83., 1.32, 12.),
                (112., -1.26, 11.),
                (135., 0.21, 9.),
                (145., 0.98, 7.),
                (154., -1.18, 12.),
                (173., 0.17, 9.),
                (183., 1.30, 9.),
                (207., -0.93, 12.),
                (227., 0.96, 9.),
                (243., -1.34, 12.),
                (269., 0.26, 10.),
                (286., 1.31, 9.),
                (312., -1.21, 15.),
                (330., -0.09, 9.),
                (348., 1.31, 10.),
                (371., -1.29, 12.),
                (403., 0.71, 12.),
                (418., -0.48, 10.),
                (429., -1.27, 8.),
                (442., 1.23, 12.),
                (461., -0.12, 9.),
                (471., -1.30, 8.),
                (485., 1.30, 9.36),
                (508., -1.34, 15.),
                (536., 0.46, 11.),
                (554., 1.25, 10.),
                (572., -1.27, 12.),
                (601., 0.67, 12.),
                (621., -0.57, 9.),
            ],
            roots: &[
                (14., 0.07, -0.18),
                (72.4, 0.10, 0.53),
                (74.6, 0.18, -0.47),
                (122., 0.08, -0.38),
                (183., 0.09, 0.66),
                (236., 0.09, -0.17),
                (292., 0.12, 0.42),
                (330.5, 0.08, -0.22),
                (333.1, 0.13, 0.61),
                (335.4, 0.18, -0.36),
                (337., 0.09, -0.48),
                (339.6, 0.15, 0.45),
                (419., 0.12, 0.23),
                (466., 0.13, -0.46),
                (536., 0.09, 0.39),
                (589., 0.08, -0.35),
            ],
            deck: None,
            seed: 0xbeef,
        },
        Route::Ravine => Sheet {
            keys: &[
                (0., 0., 1.50),
                (110., -18., 1.08),
                (185., -34., 0.98),
                (260., -51., 1.06),
                (390., -76., 1.18),
                (560., -116., 1.08),
                (780., -142., 1.70),
            ],
            bends: &[
                (7., -1.24, 10.),
                (37., 1.32, 13.),
                (69., -0.63, 11.),
                (81., 0.84, 9.),
                (102., -1.24, 13.),
                (124., 1.21, 11.),
                (149., -1.28, 12.),
                (177., 0.51, 10.),
                (190., -0.81, 8.),
                (203., 1.29, 14.),
                (229., -1.29, 14.),
                (251., -0.48, 9.),
                (272., 1.24, 10.),
                (295., -1.25, 13.),
                (319., 0.36, 11.),
                (330., 1.33, 9.),
                (356., -1.20, 11.),
                (381., -0.12, 9.),
                (398., 1.18, 9.),
                (413., -0.64, 10.),
                (435., 1.28, 13.),
                (463., -1.32, 14.),
                (496., 0.97, 12.),
                (508., -0.45, 9.),
                (519., 1.34, 11.),
                (537., 0.57, 8.),
                (546., 1.25, 7.),
                (560., -1.32, 11.),
                (588., 0.77, 14.),
                (607., -1.26, 12.),
                (632., 0.08, 9.),
                (646., 1.29, 9.),
                (678., -1.28, 12.),
                (696., 0.13, 8.),
                (709., 1.17, 9.),
                (730., -1.32, 14.),
                (753., 0.84, 12.),
                (769., 0.12, 9.),
            ],
            roots: &[
                (31., 0.08, -0.53),
                (153., 0.08, 0.31),
                (231., 0.09, -0.37),
                (343., 0.12, 0.26),
                (345., 0.08, 0.44),
                (442., 0.09, -0.56),
                (606., 0.11, 0.38),
                (701., 0.08, 0.26),
            ],
            deck: Some((260., 5.)),
            seed: 0x51a7e,
        },
    }
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn ease(t: f32) -> f32 {
    let x = t.clamp(0., 1.);
    x * x * (3. - 2. * x)
}
fn ramp(a: f32, b: f32, x: f32) -> f32 {
    ease((x - a) / (b - a))
}
fn mound(x: f32, radius: f32) -> f32 {
    ease(1. - x.abs() / radius)
}

impl Sheet {
    fn rng(&self, cell: i32, layer: i32) -> Rng {
        Rng::from_path(
            self.seed,
            Default::default(),
            SeedPath::world().district(cell).block(layer),
        )
    }

    fn on_deck(&self, s: f32) -> bool {
        self.deck
            .is_some_and(|(start, len)| (start..=start + len).contains(&s))
    }

    fn heading(&self, s: f32, route: Route) -> f32 {
        let mut angle = 0.;
        let mut free = 1.;
        for &(apex, exit, len) in self.bends {
            let t = (s - apex) / len + 0.5;
            if t < 0. {
                break;
            }
            if t < 1. {
                angle = mix(angle, exit, ease(t));
                free = 1. - mound(t - 0.5, 0.50);
                break;
            }
            angle = exit;
        }
        let phase = (self.seed % 29) as f32;
        let mut weave =
            0.20 * (s * 0.42 + phase).sin() + 0.072 * (s * 1.04).sin() + 0.11 * (s * 0.27).sin();
        if matches!(route, Route::Alder) {
            // Integral of this compact heading pulse is a 35 cm offset.
            weave = mix(
                weave,
                0.175 * mound(s - 108., 2.),
                ramp(5., 2., (s - 108.).abs()),
            );
        }
        if let Some((start, len)) = self.deck {
            weave *= ramp(
                len * 0.5 + 0.2,
                len * 0.5 + 4.,
                (s - start - len * 0.5).abs(),
            );
        }
        angle + weave * free * ramp(0., 4., s)
    }

    fn profile(&self, s: f32, route: Route) -> (f32, f32) {
        let i = self
            .keys
            .partition_point(|k| k.0 < s)
            .clamp(1, self.keys.len() - 1);
        let (a, ya, wa) = self.keys[i - 1];
        let (b, yb, wb) = self.keys[i];
        let t = (s - a) / (b - a);
        let mut y = mix(ya, yb, t);
        let width = mix(wa, wb, ease(t));
        let mut detail = ramp(0., 5., (s - a).min(b - s));
        if let Some((start, len)) = self.deck {
            detail *= ramp(
                len * 0.5 + 0.3,
                len * 0.5 + 4.,
                (s - start - len * 0.5).abs(),
            );
        }
        y +=
            detail * (0.23 * (s * 0.26).sin() + 0.065 * (s * 0.78).sin() + 0.014 * (s * 2.1).sin());
        match route {
            Route::Alder => {
                y += 0.39 * mound(s - 53., 2.) + 0.34 * mound(s - 58., 2.2)
                    - 0.17 * mound(s - 104., 2.5)
            }
            Route::Hemlock => {
                y -= 0.12 * (s - 335.) * mound(s - 335., 7.) + 0.08 * (s - 74.) * mound(s - 74., 6.)
            }
            Route::Ravine => {
                y += 0.35 * mound(s - 107., 2.8);
                y = mix(y, -76., ramp(3.4, 0.88, (s - 390.).abs()));
            }
        }
        // Ease the last few metres to level while preserving surveyed drop.
        if i == self.keys.len() - 1 {
            y += ((yb - ya) / (b - a)) * (b - s) * mound(s - b, 8.);
        }
        (y, width)
    }

    fn root_lift(&self, s: f32, side: f32) -> f32 {
        self.roots
            .iter()
            .map(|&(at, rise, skew)| {
                let t = s - at - side * skew;
                rise * mound(t, 0.16 + rise)
            })
            .sum()
    }
}

pub struct World {
    route: Route,
    data: Sheet,
    path: CatmullRomSpline3D,
    ground: ground::Field,
    objects: Vec<objects::Solid>,
}

impl World {
    pub fn new(route: Route) -> Self {
        let data = sheet(route);
        let mut head = Vec3::ZERO;
        let mut points = vec![head];
        for i in 0..(route.length() as usize * 2) {
            let a = data.heading(i as f32 * 0.5 + 0.25, route);
            head += Vec3::new(a.sin(), 0., -a.cos()) * 0.5;
            points.push(head);
        }
        let path = CatmullRomSpline3D::new(points, false);
        let ground = ground::Field::new(route, &data, &path);
        let mut world = Self {
            route,
            data,
            path,
            ground,
            objects: vec![],
        };
        world.objects = world.populate();
        for (i, o) in world.objects.iter().enumerate() {
            if o.near {
                world.ground.cache(i, o.base.xz())
            }
        }
        world
    }

    fn plan(&self, s: f32) -> (Vec3, Vec3) {
        let d = s.clamp(0., self.route.length()) * self.path.total_length() / self.route.length();
        let dir = self.path.sample_tangent(d);
        (
            self.path.sample_position(d) + dir * (s - s.clamp(0., self.route.length())),
            dir,
        )
    }

    fn bank(&self, s: f32) -> f32 {
        let a = self.plan(s - 0.60).1;
        let b = self.plan(s + 0.60).1;
        let mut bank = (a.cross(b).y * 0.94).clamp(-0.42, 0.42);
        if matches!(self.route, Route::Hemlock) {
            bank = mix(bank, -9f32.to_radians(), ramp(6., 2.5, (s - 220.).abs()));
        }
        bank
    }

    pub fn sample(&self, station: f32) -> TrailSample {
        let s = station.clamp(0., self.route.length());
        let (mut position, mut tangent) = self.plan(station);
        let (y, width) = self.data.profile(s, self.route);
        position.y = y + self.data.root_lift(s, 0.);
        // Pitch follows the substrate rather than the leading edge of each root.
        tangent.y = (self.data.profile(s + 0.15, self.route).0
            - self.data.profile(s - 0.15, self.route).0)
            / 0.30;
        TrailSample {
            position,
            tangent: tangent.normalize(),
            width,
            bank: self.bank(s),
        }
    }

    pub(super) fn ride_station(&self, x: f32, z: f32) -> (f32, f32, f32) {
        let hit = self.ground.hit(Vec2::new(x, z));
        (hit.s, hit.side, hit.d)
    }

    pub(super) fn ride_surface(&self, x: f32, z: f32) -> foreplay_physics::bmx::BmxSurface {
        use foreplay_physics::bmx::BmxSurface;
        let p = Vec2::new(x, z);
        let (height, hit) = self.surface(p, true);
        let step = 0.075;
        let gradient = Vec2::new(
            self.height(x + step, z) - self.height(x - step, z),
            self.height(x, z + step) - self.height(x, z - step),
        ) / (2. * step);
        let normal = Vec3::new(-gradient.x, 1., -gradient.y).normalize();
        let wet = self.route == Route::Ravine;
        let slab = self.slab(hit.s) * ramp(1.18, 0.52, hit.d);
        let root = self.data.root_lift(hit.s, hit.side);
        let mut material = 0;
        let mut friction = if wet { 0.72 } else { 0.86 };
        if slab > 0.08 {
            friction = mix(friction, if wet { 0.47 } else { 0.76 }, slab);
            if slab > 0.35 {
                material = 1;
            }
        }
        if root > 0.013 && hit.d < 0.9 {
            friction = mix(
                friction,
                if wet { 0.38 } else { 0.68 },
                ramp(0.013, 0.058, root),
            );
            if root > 0.025 {
                material = 2;
            }
        }
        if self.data.on_deck(hit.s) && hit.d < 0.40 {
            material = 3;
            friction = if wet { 0.55 } else { 0.74 };
        }
        BmxSurface {
            height,
            normal,
            friction,
            material,
        }
    }

    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.surface(Vec2::new(x, z), true).0
    }

    /// Conservative trunk and rock distance within the chase corridor.
    /// Clamped to 3 m outside the support of the local obstacle cache.
    /// Ground and deck checks use `height` independently.
    pub fn clearance(&self, p: Vec3) -> f32 {
        self.ground
            .obstacles(p.xz())
            .iter()
            .fold(3., |d, &i| d.min(self.objects[i].distance(p)))
    }

    pub fn mesh(&self) -> Mesh {
        let mut mesh = Mesh {
            vertices: Vec::with_capacity(self.route.length() as usize * 7400),
            indices: Vec::with_capacity(self.route.length() as usize * 15100),
        };
        self.terrain(&mut mesh);
        self.structures(&mut mesh);
        self.understory(&mut mesh);
        mesh
    }
}

fn vertex(mesh: &mut Mesh, p: Vec3, n: Vec3, c: Vec3, material: f32) -> u32 {
    let i = mesh.vertices.len() as u32;
    mesh.vertices
        .push(Vertex::new(p, n, c.to_array(), material));
    i
}
fn quad(mesh: &mut Mesh, a: u32, b: u32, c: u32, d: u32) {
    mesh.indices.extend_from_slice(&[a, b, c, a, c, d]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn station_contract_and_pinch_clearance() {
        for (route, drop, gap, gate) in [
            (Route::Alder, 61., 1.04, 108.),
            (Route::Hemlock, 109., 1., 140.),
            (Route::Ravine, 142., 0.98, 185.),
        ] {
            let world = World::new(route);
            for &(s, elevation, width) in world.data.keys {
                let frame = world.sample(s);
                assert!(
                    (frame.position.y - elevation).abs() < 0.001,
                    "{route:?} {s}"
                );
                assert!((frame.width - width).abs() < 0.001);
            }
            let mut shortest = f32::INFINITY;
            let mut at = 0.;
            let mut prev = world.sample(0.);
            let mut arc = 0.;
            let mut turns = 0;
            let mut sign = 0.;
            for i in 0..=route.length() as i32 * 20 {
                let s = i as f32 * 0.05;
                let frame = world.sample(s);
                let p = frame.position;
                let gap = 2. * world.clearance(p + Vec3::Y);
                if gap < shortest {
                    shortest = gap;
                    at = s;
                }
                assert!(
                    (world.height(p.x, p.z) - p.y).abs() < 0.01,
                    "{route:?} at {s}"
                );
                assert!((frame.tangent.length() - 1.).abs() < 0.001);
                if frame.tangent.x.abs() > 0.7 && sign != frame.tangent.x.signum() {
                    turns += 1;
                    sign = frame.tangent.x.signum();
                }
                arc += p.xz().distance(prev.position.xz());
                prev = frame;
            }
            assert!((arc - route.length()).abs() < 0.3, "{route:?} {arc}");
            assert!(turns >= 12, "{route:?} {turns}");
            assert!((prev.position.y + drop).abs() < 0.001);
            assert!((shortest - gap).abs() < 0.003, "{route:?} {shortest}");
            assert!((gate - at).abs() < 0.4, "{route:?} {at}");
        }
    }

    #[test]
    fn feature_contacts_and_materials() {
        for route in Route::ALL {
            let world = World::new(route);
            if let Some((s, len)) = world.data.deck {
                let a = world.sample(s);
                let b = world.sample(s + len);
                assert!((a.position.xz().distance(b.position.xz()) - len).abs() < 0.01);
            }
            if matches!(route, Route::Hemlock) {
                assert!((world.sample(220.).bank.to_degrees() + 9.).abs() < 0.01);
                assert!((world.data.root_lift(335.4, 0.) - 0.18).abs() < 0.001);
            }
            let mesh = world.mesh();
            assert!(mesh.indices.len().is_multiple_of(3));
            assert!(mesh.indices.len() / 3 < 4_000_000);
            assert!(
                mesh.indices
                    .iter()
                    .all(|&i| (i as usize) < mesh.vertices.len())
            );
            let mut kinds = [0; 13];
            for v in &mesh.vertices {
                assert!(Vec3::from_array(v.position).is_finite());
                assert!(Vec3::from_array(v.normal).is_normalized());
                kinds[v.material as usize] += 1;
            }
            for kind in [2, 4, 5, 10] {
                assert!(kinds[kind] > 0)
            }
            match route {
                Route::Alder => assert!(kinds[6] > 0),
                Route::Hemlock => assert!(kinds[3] > 0),
                Route::Ravine => {
                    assert!(kinds[7] > 0 && kinds[8] > 0 && kinds[9] > 0 && kinds[12] > 0)
                }
            }
        }
    }
}
