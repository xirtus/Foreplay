// SPDX-License-Identifier: MPL-2.0
//! What stands where.
use bevy_math::{Quat, Vec3, vec3};
use foreplay_quarry::{Lithology, StoneSpec, quarry};
use foreplay_seaflora::kelp::KelpSpec;
use foreplay_seaflora::{
    Dial, SeaLod, SeaMesh, SeaPlant, Style, bed,
    rng::{Rng, plane},
};
use std::collections::BTreeMap;
use std::f32::consts::TAU;

/// Where and which way up; yaw; size; variant.
type Stand = (([f32; 3], [f32; 3]), f32, f32, u32);

pub struct Scene {
    pub eye: Vec3,
    pub target: Vec3,
    pub lens: f32,
    /// Depth of the bed.
    pub depth: f32,
    pub sun: Vec3,
    /// Steady current, and the surge on top.
    pub stream: [f32; 4],
    pub fog: [f32; 4],
    pub tint: [f32; 4],
    /// Half the width of what casts shadows, round the target.
    pub reach: f32,
    pub batches: Vec<Batch>,
    /// Position, normal, colour, own place: 14 numbers a vertex.
    pub ground: Vec<[f32; 14]>,
    pub ground_indices: Vec<u32>,
}

pub struct Batch {
    pub mesh: SeaMesh,
    /// Place and yaw; size, random number, brightness, nothing; which way is up for it.
    pub stands: Vec<[f32; 12]>,
}

/// Height of the sand: ripples the swell has drawn, forked and worn, on lazy humps.
pub fn sand(x: f32, z: f32) -> f32 {
    let hump =
        (plane(x * 0.23, z * 0.23, 3) - 0.5) * 0.5 + (plane(x * 0.9, z * 0.9, 8) - 0.5) * 0.08;
    let bend = plane(x * 0.8, z * 0.8, 5) * 4.5 + plane(x * 2.7, z * 2.7, 6) * 1.6;
    let a = (x * 0.96 + z * 0.29) * 42.0 + bend * 2.2;
    let crest = 1.0 - (a * 0.5).sin().abs();
    let worn = 0.35 + 0.65 * plane(x * 1.3 + 4.0, z * 1.3, 7);
    hump + 0.013 * crest * worn
        + (plane(x * 21.0, z * 21.0, 9) - 0.5) * 0.004
        + (plane(x * 70.0, z * 70.0, 4) - 0.5) * 0.002
}

impl Scene {
    pub fn triangles(&self) -> usize {
        self.batches
            .iter()
            .map(|b| b.mesh.triangles() * b.stands.len())
            .sum()
    }

    pub fn plants(&self) -> usize {
        self.batches.iter().map(|b| b.stands.len()).sum()
    }

    fn reef_water(eye: Vec3, target: Vec3) -> Self {
        Self {
            eye,
            target,
            lens: 0.75,
            depth: 5.0,
            sun: vec3(-0.42, 0.86, 0.29).normalize(),
            stream: [0.19, 0.0, 0.05, 0.22],
            fog: [0.115, 0.032, 0.024, 0.07],
            tint: [0.035, 0.33, 0.42, 0.78],
            reach: 2.0,
            batches: Vec::new(),
            ground: Vec::new(),
            ground_indices: Vec::new(),
        }
    }

    /// Sand from fine near the target to coarse far off.
    fn bed(&mut self, half: f32) {
        let n = 520;
        let place = |k: usize| {
            let t = k as f32 / n as f32 * 2.0 - 1.0;
            t * (0.10 + 0.90 * t.abs().powf(2.2)) * half
        };
        let first = self.ground.len() as u32;
        for j in 0..=n {
            for i in 0..=n {
                let (x, z) = (self.target.x + place(i), self.target.z + place(j));
                let e = 0.004;
                let h = sand(x, z);
                let normal = vec3(
                    sand(x - e, z) - sand(x + e, z),
                    2.0 * e,
                    sand(x, z - e) - sand(x, z + e),
                )
                .normalize();
                self.ground
                    .push(corner(vec3(x, h, z), normal, [0.0; 4], vec3(x, h, z)));
            }
        }
        let w = n as u32 + 1;
        for j in 0..n as u32 {
            for i in 0..n as u32 {
                let a = first + j * w + i;
                self.ground_indices
                    .extend([a, a + w, a + 1, a + 1, a + w, a + w + 1]);
            }
        }
    }

    /// A RockForge stone with its foot in the sand. Gives back points on its open faces.
    fn stone(&mut self, at: [f32; 2], size: Vec3, seed: u64, cells: u32) -> Vec<[Vec3; 2]> {
        let mut spec = StoneSpec::new(Lithology::Limestone, size, seed);
        spec.cells = cells;
        spec.wear = 0.55;
        spec.relief = 1.6;
        let rock = quarry(&spec).expect("a stone within range");
        let lod = &rock.lods[0];
        let first = self.ground.len() as u32;
        let foot = vec3(at[0], sand(at[0], at[1]) - 0.02, at[1]);
        for v in &lod.vertices {
            let p = Vec3::from(v.pos);
            self.ground.push(corner(
                p + foot,
                Vec3::from(v.normal),
                [v.uv[0], v.uv[1], v.aux, rock.lithology as u8 as f32 + 1.0],
                p + vec3(seed as f32, 0.0, 0.0),
            ));
        }
        self.ground_indices
            .extend(lod.indices.iter().map(|i| i + first));
        lod.indices
            .chunks_exact(3)
            .map(|t| {
                let v = |k: usize| &lod.vertices[t[k] as usize];
                [
                    (Vec3::from(v(0).pos) + Vec3::from(v(1).pos) + Vec3::from(v(2).pos)) / 3.0
                        + foot,
                    Vec3::from(v(0).normal),
                ]
            })
            .filter(|[p, n]| n.y > 0.05 && p.y > sand(p.x, p.z) + 0.01)
            .collect()
    }

    fn plant(&mut self, plant: SeaPlant, stands: Vec<Stand>, lods: impl Fn(f32) -> SeaLod) {
        self.styled(&Style::new(plant), stands, lods);
    }

    fn styled(&mut self, style: &Style, stands: Vec<Stand>, lods: impl Fn(f32) -> SeaLod) {
        let mut sorted: BTreeMap<(u32, SeaLod), Vec<[f32; 12]>> = BTreeMap::new();
        for (([x, y, z], up), yaw, scale, variant) in stands {
            let up = Vec3::from(up).normalize();
            let far = self.eye.distance(vec3(x, y, z));
            let bright = 0.85 + 0.3 * plane(x * 0.6, z * 0.6, 31);
            sorted.entry((variant % 12, lods(far))).or_default().push([
                x,
                y,
                z,
                yaw,
                scale,
                variant as f32 / u32::MAX as f32 + (x + z) % 1.0,
                bright,
                0.0,
                up.x,
                up.y,
                up.z,
                0.0,
            ]);
        }
        for ((variant, lod), stands) in sorted {
            self.batches.push(Batch {
                mesh: style.grow(u64::from(variant) + 1, lod),
                stands,
            });
        }
    }

    fn field(&mut self, plant: SeaPlant, half: f32, spacing: f32, cover: f32, seed: u64) {
        let corner = [self.target.x - half, self.target.z - half];
        let stands = bed::meadow(seed, corner, [half * 2.0; 2], spacing, cover);
        let stands = stands
            .iter()
            .map(|s| (([s.x, sand(s.x, s.z), s.z], UP), s.yaw, s.scale, s.variant))
            .collect();
        self.plant(plant, stands, by_distance);
    }

    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "meadow" => {
                let mut s = Self::reef_water(vec3(0.0, 0.62, 3.0), vec3(0.3, 0.32, 0.0));
                s.reach = 4.0;
                s.bed(24.0);
                s.field(SeaPlant::TurtleGrass, 14.0, 0.125, 0.66, 4);
                s.field(SeaPlant::ManateeGrass, 7.0, 0.30, 0.42, 9);
                s.field(SeaPlant::Halimeda, 6.0, 0.7, 0.35, 12);
                s
            }
            "raft" => {
                let mut s = Self::reef_water(vec3(0.0, 3.3, 2.2), vec3(0.1, 4.75, 0.0));
                s.bed(24.0);
                s.reach = 2.5;
                let mut rng = Rng::new(8);
                let stands = (0..700)
                    .filter_map(|_| {
                        let (x, z) = (rng.range(-2.6, 2.6), rng.range(-2.2, 1.6));
                        let thick = plane(x * 0.9 + 3.0, z * 1.4, 2);
                        (thick > 0.5).then(|| {
                            (
                                ([x, s.depth - 0.02 - 0.05 * rng.f(), z], UP),
                                rng.range(0.0, TAU),
                                rng.range(0.8, 1.2),
                                (rng.f() * 9e6) as u32,
                            )
                        })
                    })
                    .collect();
                s.plant(SeaPlant::Sargassum, stands, by_distance);
                s
            }
            "reef" => {
                let mut s = Self::reef_water(vec3(0.25, 0.62, 1.55), vec3(0.0, 0.26, 0.0));
                s.bed(20.0);
                s.reach = 1.8;
                let mut open = s.stone([-0.25, -0.1], vec3(1.1, 0.62, 0.8), 5, 144);
                open.extend(s.stone([0.75, -0.75], vec3(0.9, 0.7, 0.8), 6, 120));
                open.extend(s.stone([0.55, 0.35], vec3(0.36, 0.22, 0.30), 9, 90));
                let mut rng = Rng::new(3);
                let some = |n: usize, scale: [f32; 2], stiff: f32, rng: &mut Rng| -> Vec<Stand> {
                    (0..n)
                        .map(|_| {
                            let [p, n] = open[(rng.f() * open.len() as f32) as usize];
                            (
                                (p.to_array(), (n + Vec3::Y * stiff).to_array()),
                                rng.range(0.0, TAU),
                                rng.range(scale[0], scale[1]),
                                (rng.f() * 9e6) as u32,
                            )
                        })
                        .collect()
                };
                let (turf, disc, film, fan) = (
                    some(2600, [0.7, 1.2], 0.1, &mut rng),
                    some(16, [0.7, 1.1], 1.0, &mut rng),
                    some(14, [0.45, 0.8], 0.8, &mut rng),
                    some(40, [0.6, 1.1], 0.5, &mut rng),
                );
                let (red, pink) = (
                    some(46, [0.35, 0.7], 0.4, &mut rng),
                    some(40, [0.4, 0.75], 0.3, &mut rng),
                );
                s.plant(SeaPlant::SeaComb, red, |_| SeaLod::Hero);
                s.plant(SeaPlant::CoralWeed, pink, |_| SeaLod::Hero);
                s.plant(SeaPlant::Turf, turf, |_| SeaLod::Near);
                s.plant(SeaPlant::Halimeda, disc, |_| SeaLod::Hero);
                s.plant(SeaPlant::SeaLettuce, film, |_| SeaLod::Hero);
                s.plant(SeaPlant::PeacocksTail, fan, |_| SeaLod::Hero);
                s.field(SeaPlant::TurtleGrass, 9.0, 0.18, 0.38, 21);
                s
            }
            "kelp" | "kelp-foot" | "kelp-blade" | "kelp-canopy" | "kelp-far" | "kelp-tip"
            | "cove" | "cove-red" => Self::kelp(name),
            "levels" => {
                let mut s = Self::reef_water(vec3(0.0, 0.5, 1.9), vec3(0.0, 0.16, 0.0));
                s.bed(20.0);
                for (k, plant) in [
                    SeaPlant::TurtleGrass,
                    SeaPlant::Halimeda,
                    SeaPlant::SeaLettuce,
                ]
                .into_iter()
                .enumerate()
                {
                    for (l, lod) in SeaLod::ALL.into_iter().enumerate() {
                        let (x, z) = (l as f32 * 0.42 - 0.63, k as f32 * 0.42 - 0.5);
                        s.plant(plant, vec![(([x, sand(x, z), z], UP), 0.4, 1.0, 2)], |_| {
                            lod
                        });
                    }
                }
                s
            }
            _ => return None,
        })
    }

    /// A cold green cove, 12 m deep.
    fn kelp(name: &str) -> Self {
        let (eye, target, lens, reach) = match name {
            "kelp" => (vec3(0.0, 3.2, 7.5), vec3(0.2, 6.3, 0.0), 1.05, 8.0),
            "kelp-foot" => (vec3(0.5, 0.75, 2.1), vec3(0.0, 0.62, 0.0), 0.8, 2.2),
            "kelp-blade" => (vec3(0.35, 8.4, 1.45), vec3(0.0, 8.75, 0.0), 0.75, 2.0),
            "kelp-canopy" => (vec3(1.0, 9.2, 3.6), vec3(1.4, 11.9, 0.0), 1.0, 5.0),
            "cove" => (vec3(-1.1, 1.75, 3.9), vec3(0.5, 0.85, 0.0), 0.95, 4.0),
            "cove-red" => (vec3(1.15, 1.05, 2.25), vec3(1.0, 0.50, 0.9), 0.75, 1.6),
            "kelp-tip" => (Vec3::Y, Vec3::ZERO, 0.62, 1.2),
            _ => (vec3(0.0, 5.0, 22.0), vec3(0.0, 6.0, 0.0), 0.95, 14.0),
        };
        let mut s = Self::reef_water(eye, target);
        s.depth = 12.0;
        s.sun = vec3(-0.30, 0.90, -0.32).normalize();
        s.lens = lens;
        s.reach = reach;
        s.fog = [0.11, 0.034, 0.050, 0.046];
        s.tint = [0.040, 0.30, 0.22, 1.15];
        s.stream = [0.16, 0.0, 0.03, 0.20];
        s.target.y = 0.0;
        s.bed(40.0);
        s.target = target;
        let mut rng = Rng::new(12);
        let mut stands = Vec::new();
        for (k, [x, z]) in [
            [0.0, 0.0],
            [-2.9, -2.4],
            [3.3, -3.6],
            [-6.0, -5.5],
            [0.9, -7.2],
            [6.9, -7.6],
            [-3.4, -10.5],
            [4.0, -12.5],
            [-9.5, -11.0],
            [10.5, -13.0],
            [0.0, -16.0],
            [-6.5, -17.0],
        ]
        .into_iter()
        .enumerate()
        {
            let size = vec3(
                rng.range(0.9, 1.5),
                rng.range(0.35, 0.6),
                rng.range(0.8, 1.3),
            );
            let open = s.stone([x, z], size, 40 + k as u64 % 4, 90);
            // on the highest point of its rock
            let top = open
                .iter()
                .map(|[p, _]| *p)
                .max_by(|a, b| {
                    (a.y - 0.3 * (a.x - x).hypot(a.z - z))
                        .total_cmp(&(b.y - 0.3 * (b.x - x).hypot(b.z - z)))
                })
                .unwrap_or(vec3(x, sand(x, z), z));
            stands.push((top, rng.range(-0.5, 0.5)));
        }
        if name.starts_with("cove") {
            s.understorey();
        }
        if name == "kelp-tip" {
            // the end of the first young frond of the first plant
            let (top, yaw) = stands[0];
            let spec = KelpSpec {
                depth_m: s.depth - top.y,
                ..Default::default()
            };
            let line = foreplay_seaflora::kelp::rope_points(&spec, 1, 2);
            let end = top + Quat::from_rotation_y(yaw) * line[line.len() - 1];
            s.target = end + vec3(0.0, 0.0, 0.0);
            s.eye = end + vec3(0.25, -0.30, 0.95);
        }
        for (k, (top, yaw)) in stands.into_iter().enumerate() {
            let spec = KelpSpec {
                depth_m: s.depth - top.y,
                ..Default::default()
            };
            let lod = by_distance((s.eye.x - top.x).hypot(s.eye.z - top.z) * 0.8);
            s.batches.push(Batch {
                mesh: foreplay_seaflora::kelp::grow(&spec, k as u64 + 1, lod),
                stands: vec![[
                    top.x,
                    top.y,
                    top.z,
                    yaw,
                    1.0,
                    0.3 * k as f32,
                    1.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                ]],
            });
        }
        s
    }

    /// Rocks between the kelp, and what lives on them in its shade.
    fn understorey(&mut self) {
        let mut open = Vec::new();
        for (k, (at, size)) in [
            ([1.1, 0.7], vec3(1.7, 0.62, 1.2)),
            ([2.9, -0.6], vec3(1.6, 0.95, 1.5)),
            ([-1.5, 0.3], vec3(1.3, 0.55, 1.1)),
            ([1.2, -1.6], vec3(1.9, 0.8, 1.4)),
            ([-0.7, 1.7], vec3(0.8, 0.35, 0.7)),
            ([-3.6, -0.4], vec3(1.7, 0.9, 1.3)),
            ([4.6, -2.8], vec3(2.0, 1.1, 1.8)),
            ([-1.4, -4.6], vec3(2.2, 1.0, 1.7)),
        ]
        .into_iter()
        .enumerate()
        {
            open.extend(self.stone(at, size, 60 + k as u64, 120));
        }
        let mut rng = Rng::new(77);
        // each kind keeps to its own patches, and to the slopes that suit it
        let mut some = |n: usize, patch: u32, level: f32, scale: [f32; 2], stiff: f32| {
            let mut out: Vec<Stand> = Vec::new();
            for _ in 0..n * 60 {
                let [p, n_] = open[(rng.f() * open.len() as f32) as usize];
                if out.len() == n || n_.y < level || plane(p.x * 1.7, p.z * 1.7, patch) < 0.42 {
                    continue;
                }
                out.push((
                    (p.to_array(), (n_ + Vec3::Y * stiff).to_array()),
                    rng.range(0.0, TAU),
                    rng.range(scale[0], scale[1]),
                    (rng.f() * 9e6) as u32 % 24,
                ));
            }
            out
        };
        let stands = [
            (SeaPlant::Turf, some(5200, 1, 0.2, [0.8, 1.4], 0.1)),
            (SeaPlant::CoralWeed, some(380, 2, 0.1, [0.7, 1.25], 0.3)),
            (SeaPlant::SeaComb, some(300, 3, 0.1, [0.7, 1.3], 0.4)),
            (SeaPlant::RedSheet, some(120, 4, 0.2, [0.6, 1.15], 0.5)),
            (SeaPlant::Oarweed, some(64, 5, 0.6, [0.7, 1.1], 2.5)),
            (SeaPlant::WalkingKelp, some(16, 6, 0.7, [0.7, 1.0], 3.0)),
        ];
        for (plant, stands) in stands {
            self.plant(plant, stands, |far| match (plant, far) {
                (SeaPlant::Turf, f) if f < 4.5 => SeaLod::Near,
                (_, f) if f < 2.6 => SeaLod::Hero,
                (_, f) if f < 6.0 => SeaLod::Near,
                _ => SeaLod::Middle,
            });
        }
    }

    /// One kind, close.
    pub fn portrait(style: &Style) -> Self {
        let plant = style.plant();
        let (tall, away) = match plant {
            SeaPlant::TurtleGrass | SeaPlant::ManateeGrass => (0.15, 0.85),
            SeaPlant::Sargassum => (0.0, 0.62),
            SeaPlant::Turf => (0.01, 0.20),
            SeaPlant::PeacocksTail => (0.035, 0.24),
            SeaPlant::Oarweed => (0.42, 1.7),
            SeaPlant::WalkingKelp => (0.62, 2.3),
            SeaPlant::RedSheet => (0.10, 0.62),
            SeaPlant::SeaComb | SeaPlant::CoralWeed => (0.05, 0.27),
            SeaPlant::GiantKelp => (5.8, 9.0),
            _ => (0.07, 0.42),
        };
        // step back from a bigger plant
        let times = |d: Dial| {
            let k = style.knob(d);
            k.map_or(1.0, |k| style.get(d).unwrap_or(k.usual) / k.usual)
        };
        let bigger = match plant {
            SeaPlant::GiantKelp => times(Dial::Depth),
            SeaPlant::Oarweed | SeaPlant::WalkingKelp => {
                times(Dial::Stalk) * 0.6 + times(Dial::Length) * 0.4
            }
            _ => times(Dial::Length),
        };
        let (tall, away) = (tall * bigger, away * bigger.max(0.7));
        let mut s = Self::reef_water(
            vec3(0.0, sand(0.0, 0.0) + tall + away * 0.38, away),
            vec3(0.0, sand(0.0, 0.0) + tall, 0.0),
        );
        if let Some(depth) = style.get(Dial::Depth) {
            s.depth = depth + sand(0.0, 0.0);
            s.reach = away;
            s.lens = 0.95;
            s.fog = [0.11, 0.034, 0.050, 0.046];
            s.tint = [0.040, 0.30, 0.22, 1.15];
            s.eye.y = s.target.y * 0.75;
            s.bed(40.0);
            let stands = [[0.0, 0.0], [-3.4, -3.0], [3.6, -4.2], [0.6, -8.0]];
            let stands = (0..4).zip(stands);
            let stands = stands.map(|(k, [x, z])| (([x, sand(x, z), z], UP), 0.4, 1.0, k));
            s.styled(style, stands.collect(), |far| by_distance(far * 0.4));
            return s;
        }
        s.reach = away * 1.6;
        s.lens = 0.62;
        s.stream[3] = 0.12;
        if plant == SeaPlant::Sargassum {
            s.eye = vec3(0.0, s.depth - 0.30, away);
            s.target = vec3(0.0, s.depth - 0.06, 0.0);
            s.bed(20.0);
            s.styled(
                style,
                vec![(([0.0, s.depth - 0.02, 0.0], UP), 0.0, 1.0, 1)],
                |_| SeaLod::Hero,
            );
            return s;
        }
        s.bed(20.0);
        let mut rng = Rng::new(17);
        let gap = away * 0.36;
        let stands = (0..14)
            .map(|k| {
                let a = k as f32 * 2.4;
                let r = gap * (k as f32).sqrt();
                let (x, z) = (a.cos() * r, a.sin() * r - away * 0.12);
                (
                    ([x, sand(x, z), z], UP),
                    rng.range(0.0, TAU),
                    rng.range(0.85, 1.15),
                    k,
                )
            })
            .collect();
        s.styled(style, stands, |_| SeaLod::Hero);
        s
    }
}

pub fn by_distance(d: f32) -> SeaLod {
    match d {
        d if d < 1.3 => SeaLod::Hero,
        d if d < 5.0 => SeaLod::Near,
        d if d < 11.0 => SeaLod::Middle,
        _ => SeaLod::Far,
    }
}

const UP: [f32; 3] = [0.0, 1.0, 0.0];

fn corner(p: Vec3, n: Vec3, c: [f32; 4], own: Vec3) -> [f32; 14] {
    [
        p.x, p.y, p.z, n.x, n.y, n.z, c[0], c[1], c[2], c[3], own.x, own.y, own.z, 0.0,
    ]
}
