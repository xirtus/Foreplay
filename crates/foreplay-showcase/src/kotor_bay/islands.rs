//! Near-shore geometry for the two mapped Perast islands. A 30 m terrain
//! raster cannot represent the quays and their few-metre dry approaches.
use super::geo::{Geography, at, bounds, point_inside, project_segment};
use crate::mesh::{Content, Mesh, Paint, mat};
use bevy_math::{Vec2, Vec3};

#[derive(Clone, Copy)]
pub(super) struct Landing {
    pub label: &'static str,
    pub beach: Vec2,
    pub moor: Vec2,
    pub datum: f32,
}

pub(super) const LANDINGS: [Landing; 4] = [
    Landing {
        label: "Perast quay",
        beach: Vec2::new(2338.6, 4185.4),
        moor: Vec2::new(2348.9, 4179.0),
        datum: 1.28,
    },
    Landing {
        label: "Our Lady of the Rocks",
        beach: Vec2::new(2940.6, 4053.0),
        moor: Vec2::new(2931.4, 4049.1),
        datum: 1.28,
    },
    Landing {
        label: "St George",
        beach: Vec2::new(2849.2, 3987.1),
        moor: Vec2::new(2843.5, 3995.2),
        datum: 1.28,
    },
    Landing {
        label: "Kotor marina",
        beach: Vec2::new(-3624.5, -2952.6),
        moor: Vec2::new(-3614.5, -2943.0),
        datum: 1.28,
    },
];

struct Island {
    shore: Vec<Vec2>,
    bounds: (Vec2, Vec2),
    datum: f32,
    stone_quay: bool,
}

#[derive(Default)]
pub(super) struct Islands {
    land: Vec<Island>,
}

impl Islands {
    pub fn from_geo(geo: &Geography) -> Self {
        let mut land = Vec::new();
        for (pin, datum, stone_quay) in [
            (Vec2::new(2976.5, 4097.1), 1.42, true),
            (Vec2::new(2814.0, 3955.0), 1.72, false),
        ] {
            let Some(line) = geo.shoreline.iter().find(|line| {
                line.len() >= 4
                    && line.first() == line.last()
                    && point_inside(
                        pin,
                        &line
                            .iter()
                            .copied()
                            .map(Vec2::from_array)
                            .collect::<Vec<_>>(),
                    )
            }) else {
                continue;
            };
            let mut shore: Vec<_> = line[..line.len() - 1]
                .iter()
                .copied()
                .map(Vec2::from_array)
                .collect();
            let signed_area = shore
                .iter()
                .copied()
                .zip(shore.iter().copied().cycle().skip(1))
                .map(|(a, b)| (a - pin).perp_dot(b - pin))
                .sum::<f32>();
            if signed_area < 0.0 {
                shore.reverse();
            }
            land.push(Island {
                bounds: bounds(&shore),
                shore,
                datum,
                stone_quay,
            });
        }
        Self { land }
    }

    pub fn count(&self) -> usize {
        self.land.len()
    }

    pub fn terrain(&self, p: Vec2, base: f32) -> f32 {
        for landing in LANDINGS {
            if p.distance(landing.beach) < 1.40 {
                return landing.datum;
            }
        }
        // The harbour sand grid cannot resolve individual berths. The
        // surveyed-outline quays use a local, authored navigable water strip.
        for landing in LANDINGS {
            let direction = (landing.moor - landing.beach).normalize_or_zero();
            if p.distance(landing.moor) < 9.2 && (p - landing.beach).dot(direction) > 4.5 {
                return base.min(-2.3);
            }
        }
        for island in &self.land {
            let near = Vec2::splat(23.0);
            if p.cmplt(island.bounds.0 - near).any() || p.cmpgt(island.bounds.1 + near).any() {
                continue;
            }
            if point_inside(p, &island.shore) {
                return if island.stone_quay {
                    island.datum
                } else {
                    base.clamp(island.datum, 5.6)
                };
            }
            let nearest = island
                .shore
                .iter()
                .copied()
                .zip(island.shore.iter().copied().cycle().skip(1))
                .map(|(a, b)| p.distance(project_segment(p, a, b).0))
                .fold(f32::INFINITY, f32::min);
            if nearest < 23.0 {
                return base.min(-0.65 - (nearest * 0.23).min(4.8));
            }
        }
        base
    }

    pub fn append(&self, content: &mut Content) {
        let mesh = &mut content.opaque;
        for island in &self.land {
            let ground = if island.stone_quay {
                Paint::new(mat::COBBLE, [0.83, 0.78, 0.69])
            } else {
                Paint::new(mat::ROCK, [0.57, 0.59, 0.48])
            };
            fill(mesh, &island.shore, island.datum, ground);
            let masonry = Paint::new(mat::KOTOR_LIMESTONE, [0.81, 0.77, 0.67]).aux(0.62);
            for (a, b) in island
                .shore
                .iter()
                .copied()
                .zip(island.shore.iter().copied().cycle().skip(1))
            {
                mesh.quad_metric(
                    [
                        at(b, -0.85),
                        at(a, -0.85),
                        at(a, island.datum),
                        at(b, island.datum),
                    ],
                    &masonry,
                );
            }
        }
        let stone = Paint::new(mat::DRESSED_STONE, [0.83, 0.78, 0.70]);
        let metal = Paint::new(mat::IRON, [0.16, 0.14, 0.10]);
        for landing in LANDINGS {
            let free = (landing.moor - landing.beach).normalize();
            let tangent = Vec2::new(-free.y, free.x);
            let a = landing.beach - tangent * 1.70;
            let b = landing.beach + tangent * 1.70;
            let edge = free * 1.05;
            mesh.quad_metric(
                [
                    at(b - edge, landing.datum),
                    at(a - edge, landing.datum),
                    at(a + edge, landing.datum),
                    at(b + edge, landing.datum),
                ],
                &stone,
            );
            for p in [a, b] {
                mesh.cylinder(
                    bevy_math::Mat4::from_translation(at(p, landing.datum)),
                    0.105,
                    0.084,
                    0.40,
                    12,
                    true,
                    &metal,
                );
                mesh.cylinder(
                    bevy_math::Mat4::from_translation(at(p, landing.datum + 0.36)),
                    0.095,
                    0.120,
                    0.065,
                    12,
                    true,
                    &metal,
                );
            }
        }
    }
}

fn fill(mesh: &mut Mesh, shore: &[Vec2], datum: f32, paint: Paint) {
    let mut ring: Vec<_> = (0..shore.len()).collect();
    while ring.len() >= 3 {
        let ear = (0..ring.len()).find_map(|i| {
            let prev = (i + ring.len() - 1) % ring.len();
            let next = (i + 1) % ring.len();
            let tri = [shore[ring[prev]], shore[ring[i]], shore[ring[next]]];
            if (tri[1] - tri[0]).perp_dot(tri[2] - tri[1]) <= 0.0001 {
                return None;
            }
            (!ring
                .iter()
                .enumerate()
                .any(|(j, &p)| j != prev && j != i && j != next && point_inside(shore[p], &tri)))
            .then_some((i, tri))
        });
        let Some((ear, [a, b, c])) = ear else { break };
        let [v0, v1, v2] = [c, b, a].map(|p| mesh.vertex(at(p, datum), Vec3::Y, p, &paint));
        mesh.tri(v0, v1, v2);
        ring.remove(ear);
    }
}
