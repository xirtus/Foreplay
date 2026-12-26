//! Any animal that is not a four-legged one: birds, fish, insects and the rest.
//!
//! A [`Creature`] has its own bones, flesh, feathers, muscles and organs, in
//! whatever number and place its kind has them. It is drawn about a metre long
//! and scaled to its real size, so that a hummingbird gets the same care as a
//! condor.

use crate::coat::Spot;
use crate::feather::Feather;
use crate::flesh::{Body, Net, Vertex, carved, field, lie, slope, steepest};
use crate::gait::Pose;
use crate::lids::Eyeball;
use crate::muscle::{Job, Muscle};
use crate::organs::{Innards, Tissue, hang, smooth_line, volume};
use crate::plan::{Bone, Flesh, Plan, dice};
use crate::skeleton::cast;
use bevy_math::{Quat, Vec3, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{PI, TAU};

/// A place on the skin, at the size the animal is drawn.
pub(crate) struct Look {
    pub q: Vec3,
    pub n: Vec3,
    /// The bone it lies on.
    pub on: usize,
    pub seed: u64,
}

/// An eye, and the ring of skin round it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sight {
    pub who: AnimalEye,
    pub bone: usize,
    pub at: Vec3,
    pub gaze: Vec3,
    pub radius: f32,
    /// How much of the ball shows: the angle from the gaze to the rim.
    pub open: f32,
    pub ring: Vec3,
}

/// A muscle by its holds, each a bone and a place.
#[derive(Clone, Debug)]
pub(crate) struct Meat {
    pub name: &'static str,
    pub job: Job,
    pub limb: usize,
    pub radius: f32,
    pub wide: f32,
    pub holds: Vec<(usize, Vec3)>,
}

#[derive(Clone, Debug)]
pub(crate) enum Shape {
    /// A soft body, and how many thousandths of the animal it weighs; 0 keeps
    /// it the size it was drawn.
    Mass(Vec<Flesh>, f32),
    /// A tube through these points, and its radius.
    Tube(Vec<Vec3>, f32),
}

#[derive(Clone, Debug)]
pub(crate) struct Gut {
    pub name: &'static str,
    pub tissue: Tissue,
    /// The bones it hangs from.
    pub on: Vec<usize>,
    pub shape: Shape,
}

/// What it is doing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    /// Standing, perched, or resting in the water.
    Rest,
    /// Walking, swimming slowly.
    Go,
    /// Flying with beating wings, swimming fast.
    Rush,
    /// Gliding on still wings.
    Glide,
    /// Standing in the air.
    Hover,
}

#[derive(Clone)]
pub struct Creature {
    pub name: &'static str,
    pub seed: u64,
    /// Real size over the size it is drawn at.
    pub size: f32,
    /// Kilograms.
    pub mass: f32,
    pub bones: Vec<Bone>,
    pub flesh: Vec<Flesh>,
    pub hollows: Vec<Flesh>,
    pub(crate) sights: Vec<Sight>,
    pub(crate) paint: fn(&Look) -> Spot,
    pub(crate) feathers: Vec<Feather>,
    /// Fins, wings, tentacles: what is a sheet and not a body.
    pub(crate) extra: fn(&Self, &mut Body, f32),
    pub(crate) bony: Vec<Flesh>,
    pub(crate) meat: Vec<Meat>,
    /// What the muscles lie in, where that is a sheet and not [`Self::flesh`].
    pub(crate) bulk: Vec<Flesh>,
    pub(crate) guts: Vec<Gut>,
    pub(crate) moves: fn(&Self, Act, f32) -> Pose,
    /// Where the feathers of a shut wing lie, against the trunk.
    pub(crate) shut: Vec<Option<(bevy_math::Quat, Vec3)>>,
}

impl std::fmt::Debug for Creature {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Creature")
            .field("name", &self.name)
            .field("seed", &self.seed)
            .field("size", &self.size)
            .field("mass", &self.mass)
            .finish_non_exhaustive()
    }
}

impl Creature {
    /// How it holds itself `time` seconds into this act.
    #[must_use]
    pub fn pose(&self, act: Act, time: f32) -> Pose {
        let mut pose = (self.moves)(self, act, time);
        for j in &mut pose.joints {
            j.1 *= self.size;
        }
        pose.stream *= self.size;
        pose
    }

    fn rest(&self) -> Vec<Vec3> {
        self.bones.iter().map(|b| b.head).collect()
    }

    /// The whole animal, skin, feathers, fins and eyes. `cell` is its smallest
    /// detail in metres.
    #[must_use]
    pub fn grow(&self, cell: f32) -> Body {
        let cell = cell / self.size;
        let fine = (0.005 / cell).clamp(0.25, 1.0);
        let mut body = Body {
            rest: self.rest(),
            ..Default::default()
        };
        let (points, indices) = Net::sample(&self.flesh, &self.hollows, cell).skin();
        body.indices = indices;
        for mut p in points {
            let mut n = Vec3::Y;
            let shape = |p: Vec3| carved(&self.flesh, &self.hollows, p);
            for _ in 0..2 {
                n = steepest(p, shape);
                p -= n * (shape(p) / n.length_squared().max(0.25)).clamp(-cell, cell);
            }
            let mut v = self.dress(p, n.normalize_or(Vec3::Y));
            let bare = crate::coat::smooth(0.0006, 0.0025, -field(&self.flesh, p));
            v.colour = v.colour.lerp(vec3(0.020, 0.010, 0.010), bare);
            v.hair *= 1.0 - bare;
            body.vertices.push(v);
        }
        for s in &self.sights {
            self.eye(&mut body, s, fine);
        }
        for f in &self.feathers {
            f.grow(&mut body, fine);
        }
        (self.extra)(self, &mut body, fine);
        body.muscles = self.muscles();
        body.scale(self.size);
        body
    }

    /// Bones, colour and hair for a point on the skin.
    pub(crate) fn dress(&self, q: Vec3, n: Vec3) -> Vertex {
        let mut pull = vec![0.0f32; self.bones.len()];
        let gaps: Vec<f32> = self.flesh.iter().map(|f| f.distance(q)).collect();
        let least = gaps.iter().copied().fold(f32::MAX, f32::min);
        let mut on = (f32::MAX, 0);
        for (f, &d) in self.flesh.iter().zip(&gaps) {
            let w = (-(d - least) / (0.004 + 0.22 * f.ra.max(f.rb))).exp();
            pull[f.bone] = pull[f.bone].max(w);
            if d < on.0 {
                on = (d, f.bone);
            }
        }
        let mut order: Vec<usize> = (0..pull.len()).collect();
        order.sort_by(|&a, &b| pull[b].total_cmp(&pull[a]));
        order.resize(4, 0);
        let mut weights = [0, 1, 2, 3].map(|i| pull.get(order[i]).copied().unwrap_or(0.0));
        if pull.len() < 4 {
            weights[pull.len()..].fill(0.0);
        }
        let total: f32 = weights.iter().sum();
        let look = Look {
            q,
            n,
            on: on.1,
            seed: self.seed,
        };
        let spot = (self.paint)(&look);
        let b = self.bones[on.1];
        let way = b.tail - b.head;
        // Hair and scales point to the tail, or down a limb.
        let way = if way.z > 0.5 * way.length() {
            -way
        } else {
            way
        };
        Vertex {
            pos: q,
            normal: n,
            colour: spot.colour,
            rough: spot.rough,
            hair: spot.hair,
            grain: lie(way.normalize_or(Vec3::NEG_Z), n),
            loose: 0.0,
            bones: [0, 1, 2, 3].map(|i| order[i] as u8),
            weights: weights.map(|w| w / total),
        }
    }

    /// The ball, and round it a ring of skin that runs out onto the head.
    fn eye(&self, body: &mut Body, s: &Sight, fine: f32) {
        let (at, r, gaze) = (s.at, s.radius, s.gaze.normalize());
        let up = lie(Vec3::Y, gaze);
        let side = gaze.cross(up);
        let round = |a: f32| side * a.cos() + up * a.sin();
        let first = body.vertices.len();
        for v in &mut body.vertices {
            let d = v.pos - at;
            let high = d.dot(gaze);
            let away = (d - gaze * high).length();
            if high > -0.3 * r && d.length() < 3.0 * r && away < (s.open.sin() + 0.45) * r {
                v.pos =
                    at + (d - gaze * high) / away.max(1e-6) * away.min(0.8 * r) - gaze * 0.25 * r;
                v.hair = 0.0;
                v.colour = Vec3::splat(0.01);
            }
        }
        debug_assert!(first <= body.vertices.len());
        let skin = |pos: Vec3, normal: Vec3, colour: Vec3, rough: f32| Vertex {
            pos,
            normal,
            colour,
            rough,
            hair: 0.0,
            grain: lie(Vec3::NEG_Y, normal),
            loose: 0.0,
            bones: [s.bone as u8, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        let n = (16.0 * fine) as usize + 6;
        let from = body.indices.len();
        Plan::sheet(body, n * 2, n, false, |u, v| {
            let (a, b) = (u * TAU, (v - 0.5) * PI);
            let d = vec3(a.cos() * b.cos(), b.sin(), -a.sin() * b.cos());
            skin(at + d * r, d, vec3(0.012, 0.007, 0.004), 0.05)
        });
        body.eyes.push(Eyeball {
            who: s.who,
            bone: s.bone,
            at,
            gaze,
            up,
            radius: r,
            indices: from..body.indices.len(),
        });
        let place = |a: f32, v: f32| {
            let (sin, cos) = s.open.sin_cos();
            if v < 0.25 {
                return at + (round(a) * sin + gaze * cos) * r * (1.012 + 0.21 * v);
            }
            let t = (v - 0.25) / 0.75;
            let base = at + round(a) * r * (1.065 * sin + 0.75 * t);
            let mut out = base + gaze * r;
            for _ in 0..10 {
                let lean = slope(&self.flesh, out).dot(gaze).max(0.35);
                out -= gaze * field(&self.flesh, out) / lean;
            }
            let far = (out - base).dot(gaze) + r * (0.03 - 0.12 * t.powi(6));
            let near = 1.065 * r * cos;
            base + gaze * (near + (far - near) * crate::coat::smooth(0.0, 0.7, t))
        };
        let (n, m) = ((40.0 * fine) as usize + 12, (12.0 * fine) as usize + 6);
        Plan::sheet(body, n, m, false, |u, v| {
            let a = -u * TAU;
            let e = 0.02;
            let pos = place(a, v);
            let du = place(a + e, v) - place(a - e, v);
            let dv = place(a, (v + e).min(1.0)) - place(a, (v - e).max(0.0));
            let n = du.cross(dv).normalize_or(gaze);
            let n = if n.dot(pos - at) < 0.0 { -n } else { n };
            let head = self.dress(pos, n);
            let t = crate::coat::smooth(0.55, 1.0, v);
            let wrinkle = 0.9 + 0.2 * dice(self.seed, (a * 9.0) as i64 as u64 ^ (v * 7.0) as u64);
            let mut spot = skin(pos, n, (s.ring * wrinkle).lerp(head.colour, t), 0.5);
            spot.hair = head.hair * t;
            spot.grain = head.grain;
            spot
        });
    }

    /// Its bones, shells and beaks.
    #[must_use]
    pub fn skeleton(&self, cell: f32) -> Body {
        if self.bony.is_empty() {
            // A jelly has none.
            return Body {
                rest: self.rest().into_iter().map(|p| p * self.size).collect(),
                ..Default::default()
            };
        }
        let mut body = cast(&self.bony, cell / self.size, 1.0, self.seed, self.rest());
        body.scale(self.size);
        body
    }

    #[must_use]
    pub fn muscles(&self) -> Vec<Muscle> {
        let wall = if self.bulk.is_empty() {
            &self.flesh
        } else {
            &self.bulk
        };
        let lay = |m: &Meat| {
            let s = if m.holds[m.holds.len() - 1].1.x < 0.0 {
                -1.0
            } else {
                1.0
            };
            let who = (m.name, m.job, m.limb);
            Muscle::laid(who, [m.radius, m.wide], &m.holds, wall, 1.0, s)
        };
        crate::flesh::each(self.meat.len(), |i| lay(&self.meat[i]))
    }

    /// Organs, vessels and nerves.
    #[must_use]
    pub fn innards(&self, cell: f32) -> Innards {
        let cell = cell / self.size;
        let fine = (0.006 / cell).clamp(0.3, 1.0);
        let mut all = Innards::default();
        all.body.rest = self.rest();
        // Nothing comes nearer to the skin than this.
        let wall = self
            .flesh
            .iter()
            .map(|f| f.ra)
            .fold(0.0, f32::max)
            .min(0.12)
            * 0.1;
        let free = self.bony.is_empty();
        let press = |mut p: Vec3| {
            for _ in 0..if free { 0 } else { 4 } {
                let over = field(&self.flesh, p) + wall;
                if over > 0.0 {
                    p -= slope(&self.flesh, p).normalize_or(Vec3::Y) * over;
                }
            }
            p
        };
        let drawn = self.mass / self.size.powi(3) / 1050.0;
        for g in &self.guts {
            let from = all.body.indices.len();
            match &g.shape {
                Shape::Tube(way, r) => {
                    let path = if way.len() > 2 {
                        smooth_line(way, way.len() * (12.0 * fine) as usize)
                    } else {
                        way.clone()
                    };
                    let path: Vec<Vec3> = path.into_iter().map(press).collect();
                    let frame = (&self.bones[..], 1.0, self.seed);
                    all.tube(frame, &path, &g.on, g.tissue, fine, |_| *r);
                }
                Shape::Mass(blobs, share) => {
                    let middle =
                        blobs.iter().map(|f| f.a + f.b).sum::<Vec3>() / (2 * blobs.len()) as f32;
                    let sized = |k: f32| -> Vec<Flesh> {
                        let one = |f: &Flesh| Flesh {
                            a: middle + (f.a - middle) * k,
                            b: middle + (f.b - middle) * k,
                            ra: f.ra * k,
                            rb: f.rb * k,
                            soft: f.soft * k,
                            ..*f
                        };
                        blobs.iter().map(one).collect()
                    };
                    let mut k = 1.0;
                    for _ in 0..if *share > 0.0 { 3 } else { 0 } {
                        let shape = sized(k);
                        let (points, faces) = Net::sample(&shape, &[], cell * 2.0).skin();
                        let points: Vec<Vec3> = points.into_iter().map(press).collect();
                        let now = volume(&points, &faces).max(1e-9);
                        k *= (share * 1e-3 * drawn / now).cbrt().clamp(0.5, 1.8);
                    }
                    let shape = sized(k);
                    let (points, faces) = Net::sample(&shape, &[], cell).skin();
                    let base = all.body.vertices.len() as u32;
                    for mut p in points {
                        let n = slope(&shape, p);
                        p -= n * (field(&shape, p) / n.length_squared().max(0.25));
                        let q = press(p);
                        let (bones, weights) = hang(&self.bones, 1.0, q, &g.on);
                        let n = n.normalize_or(Vec3::Y);
                        let mottle = crate::coat::noise(q * 30.0, self.seed);
                        all.body.vertices.push(Vertex {
                            pos: q,
                            normal: n,
                            colour: g.tissue.colour() * (1.0 + 0.16 * mottle),
                            rough: 0.32,
                            hair: 0.0,
                            grain: lie(Vec3::NEG_Z, n),
                            loose: 0.0,
                            bones,
                            weights,
                        });
                    }
                    all.body.indices.extend(faces.iter().map(|i| i + base));
                }
            }
            all.close(g.name, g.tissue, from);
        }
        all.body.scale(self.size);
        for o in &mut all.organs {
            o.litres *= self.size.powi(3);
        }
        all
    }
}

/// Flesh, written short.
pub(crate) fn cone(
    bone: usize,
    a: Vec3,
    b: Vec3,
    [ra, rb]: [f32; 2],
    wide: f32,
    soft: f32,
) -> Flesh {
    Flesh {
        bone,
        a,
        b,
        ra,
        rb,
        wide,
        soft,
        flush: false,
    }
}

/// A turn that raises what points ahead by `a`.
pub(crate) fn raise(a: f32) -> Quat {
    Quat::from_rotation_x(-a)
}

/// Nothing more than skin.
pub(crate) fn plain(_: &Creature, _: &mut Body, _: f32) {}
