//! Look at an animal without a graphics card.
//!
//! `cargo run --release -p foreplay-fauna --example fauna_stills -- OUT.png buck stand|walk|trot|gallop|turn|spin|start|stop|graze|alert|lie|rise|sit|howl|wash [frames] [side|front|back|top|head|eye|legs|hill|face|profile] [seed] [skin|clay|muscles|bones|organs|game40000]`
//! `clay` is bare and grey: a coat hides what is wrong with a shape.

use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::optics::{EyeLight, OpenStudio, Surroundings};
use foreplay_eyes::{Eye, EyeRecipe};
use foreplay_fauna::{
    Act, AnimalEye, Body, Creature, Effort, Glance, Grin, Head, Intent, Part, Plan, Pose, Vertex, Walker, bone,
};
use foreplay_fauna::mien::{Feeling, Mood};

const SS: usize = 2;

struct Picture {
    w: usize,
    h: usize,
    colour: Vec<Vec3>,
    depth: Vec<f32>,
}

struct Camera {
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    ahead: Vec3,
    zoom: f32,
    /// Small animals have small shadows and fine hair.
    fine: f32,
}

impl Camera {
    fn new(eye: Vec3, to: Vec3, zoom: f32) -> Self {
        let ahead = (to - eye).normalize();
        let right = ahead.cross(Vec3::Y).normalize();
        Self {
            eye,
            right,
            up: right.cross(ahead),
            ahead,
            zoom,
            fine: 1.0,
        }
    }

    fn see(&self, p: Vec3, pic: &Picture) -> Vec3 {
        let d = p - self.eye;
        let z = d.dot(self.ahead);
        let k = self.zoom * pic.h as f32 / z;
        vec3(
            pic.w as f32 * 0.5 + d.dot(self.right) * k,
            pic.h as f32 * 0.5 - d.dot(self.up) * k,
            z,
        )
    }
}

fn triangle(p: [Vec3; 3], w: usize, h: usize, mut put: impl FnMut(usize, usize, f32, [f32; 3])) {
    let edge = |a: Vec3, b: Vec3, x: f32, y: f32| (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
    let area = edge(p[0], p[1], p[2].x, p[2].y);
    if area.abs() < 1e-9 {
        return;
    }
    let low = p[0].min(p[1]).min(p[2]).max(Vec3::ZERO);
    let high = p[0].max(p[1]).max(p[2]);
    for y in low.y as usize..=(high.y.max(0.0) as usize).min(h - 1) {
        for x in low.x as usize..=(high.x.max(0.0) as usize).min(w - 1) {
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let k = [
                edge(p[1], p[2], fx, fy) / area,
                edge(p[2], p[0], fx, fy) / area,
                edge(p[0], p[1], fx, fy) / area,
            ];
            if k.iter().all(|&k| k >= 0.0) {
                put(x, y, k[0] * p[0].z + k[1] * p[1].z + k[2] * p[2].z, k);
            }
        }
    }
}

/// How much sun reaches a point.
struct Shade {
    side: Vec3,
    up: Vec3,
    sun: Vec3,
    middle: Vec3,
    fine: f32,
    map: Vec<f32>,
}

const MAP: usize = 1400;
const SPAN: f32 = 4.6;

impl Shade {
    fn at(&self, p: Vec3) -> Vec3 {
        let d = p - self.middle;
        let k = MAP as f32 / (SPAN * self.fine);
        vec3(
            d.dot(self.side) * k + MAP as f32 * 0.5,
            d.dot(self.up) * k + MAP as f32 * 0.5,
            -d.dot(self.sun),
        )
    }

    fn lit(&self, p: Vec3, slack: f32) -> f32 {
        let s = self.at(p);
        let mut sum = 0.0;
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                let (x, y) = (s.x as i32 + dx * 2, s.y as i32 + dy * 2);
                let near = if (0..MAP as i32).contains(&x) && (0..MAP as i32).contains(&y) {
                    self.map[y as usize * MAP + x as usize]
                } else {
                    f32::MAX
                };
                sum += f32::from(u8::from(s.z < near + slack));
            }
        }
        sum / 25.0
    }
}

type Posed = Vec<(Vec3, Vec3, Vec3)>;

/// The horse has a second, more detailed skeleton. Keep its bone, cartilage
/// and tooth colours and its joint bindings as we join the three meshes.
fn horse_bones(plan: &Plan) -> Body {
    let mut body = Body::default();
    body.rest = plan.bones.iter().map(|b| b.head).collect();
    // The general side view samples at about 8.5 mm, missing the thin
    // processes along the spine and the spaces between the horse's ribs.
    for layer in plan.bare_bones(0.0035 * plan.skin.size) {
        let base = body.vertices.len() as u32;
        body.indices.extend(layer.faces.into_iter().map(|i| base + i));
        body.vertices.extend(layer.points.into_iter().map(|p| Vertex {
            pos: p.pos,
            normal: p.normal,
            colour: p.colour,
            rough: 0.55,
            hair: 0.0,
            grain: Vec3::Y,
            loose: 0.0,
            bones: p.bones,
            weights: p.weights,
        }));
    }
    body
}

/// The cutaway removes the near legs. Remove their vessels and nerves
/// with them, including the ends where they attach to the trunk.
fn horse_cutaway(all: foreplay_fauna::Innards) -> Body {
    use foreplay_fauna::Tissue::{Artery, Nerve, Vein};

    let mut body = all.body;
    let indices = std::mem::take(&mut body.indices);
    for organ in all.organs {
        let faces = &indices[organ.indices];
        if matches!(organ.tissue, Artery | Vein | Nerve)
            && faces.iter().any(|&i| {
                let v = &body.vertices[i as usize];
                v.bones[0] as usize >= bone::LEGS && v.pos.x > 0.0
            })
        {
            continue;
        }
        body.indices.extend_from_slice(faces);
    }
    body
}

/// The animal in this pose, down to the layer asked for.
fn layer(
    body: &Body,
    bones: Option<&Body>,
    inside: Option<&Body>,
    muscles: bool,
    pose: &Pose,
) -> (Vec<Vertex>, Vec<u32>, Posed) {
    let Some(bones) = bones else {
        return (
            body.vertices.clone(),
            body.indices.clone(),
            body.posed(pose),
        );
    };
    let (mut vertices, mut faces) = (bones.vertices.clone(), bones.indices.clone());
    let mut posed = bones.posed(pose);
    if let Some(inside) = inside {
        // Open on the left: no ribs, shoulder or hip in the way.
        faces = faces
            .chunks(3)
            .filter(|t| {
                let v = &vertices[t[0] as usize];
                let (id, h) = (v.bones[0] as usize, body.rest[0].y);
                let leg = id >= foreplay_fauna::bone::LEGS;
                v.pos.x < if id <= 2 { 0.035 * h } else { 1.0 } && !(leg && v.pos.x > 0.0)
            })
            .flatten()
            .copied()
            .collect();
        let base = vertices.len() as u32;
        vertices.extend(inside.vertices.iter().copied());
        faces.extend(inside.indices.iter().map(|i| i + base));
        posed.extend(inside.posed(pose));
    }
    if muscles {
        for m in &body.muscles {
            m.mesh(&body.rest, pose, &mut vertices, &mut faces);
        }
        let more = &vertices[posed.len()..];
        posed.extend(more.iter().map(|v| (v.pos, v.normal, v.grain)));
    }
    (vertices, faces, posed)
}

fn draw(
    (vertices, indices, posed): &(Vec<Vertex>, Vec<u32>, Posed),
    body: &Body,
    eye: &Eye,
    (pose, middle): (&Pose, Vec3),
    camera: &Camera,
    (w, h): (usize, usize),
    ground: &impl Fn(Vec2) -> f32,
) -> Picture {
    let fine = camera.fine;
    let sun = vec3(0.45, 0.80, 0.42).normalize();
    let side = sun.cross(Vec3::Y).normalize();
    let mut shade = Shade {
        side,
        up: side.cross(sun),
        sun,
        middle,
        fine,
        map: vec![f32::MAX; MAP * MAP],
    };
    for t in indices.chunks(3) {
        let p = [0, 1, 2].map(|k| shade.at(posed[t[k] as usize].0));
        let map = &mut shade.map;
        triangle(p, MAP, MAP, |x, y, z, _| {
            let m = &mut map[y * MAP + x];
            *m = m.min(z);
        });
    }
    let (w, h) = (w * SS, h * SS);
    let mut pic = Picture {
        w,
        h,
        colour: vec![Vec3::ZERO; w * h],
        depth: vec![f32::MAX; w * h],
    };
    // Ground and a pale sky.
    for y in 0..h {
        for x in 0..w {
            let d = camera.ahead * camera.zoom * h as f32
                + camera.right * (x as f32 - w as f32 * 0.5)
                - camera.up * (y as f32 - h as f32 * 0.5);
            let d = d.normalize();
            let i = y * w + x;
            pic.colour[i] =
                vec3(0.62, 0.68, 0.72).lerp(vec3(0.40, 0.52, 0.66), (d.y * 2.0).clamp(0.0, 1.0));
            let mut t = 0.0;
            for _ in 0..40 {
                let p = camera.eye + d * t;
                t += (p.y - ground(vec2(p.x, p.z)))
                    * if d.y < -0.02 { 0.9 / (-d.y + 0.2) } else { 1.0 };
                if t > 60.0 {
                    break;
                }
            }
            if t < 60.0 {
                let p = camera.eye + d * t;
                let line = ((p.x * 2.0).fract().abs() < 0.02 || (p.z * 2.0).fract().abs() < 0.02)
                    as u8 as f32;
                let c = vec3(0.27, 0.27, 0.22)
                    * (0.42 + 0.62 * shade.lit(p, 0.02))
                    * (1.0 - 0.12 * line);
                pic.colour[i] = c.lerp(pic.colour[i], (t / 28.0).min(1.0));
                pic.depth[i] = t * d.dot(camera.ahead);
            }
        }
    }
    let light = |n: Vec3, lit: f32| {
        let sky = 0.5 + 0.5 * n.y;
        vec3(0.40, 0.47, 0.56) * sky
            + vec3(0.17, 0.15, 0.11) * (1.0 - sky)
            + vec3(2.1, 1.95, 1.7) * n.dot(sun).max(0.0) * lit
    };
    for t in indices.chunks(3) {
        let ids = [0, 1, 2].map(|k| t[k] as usize);
        if vertices[ids[0]].rough == 0.05 {
            continue;
        }
        let p = ids.map(|i| camera.see(posed[i].0, &pic));
        let v = ids.map(|i| &vertices[i]);
        let lit = shade.lit(
            (posed[ids[0]].0 + posed[ids[1]].0 + posed[ids[2]].0) / 3.0
                + posed[ids[0]].1 * 0.012 * fine,
            0.004 * fine,
        );
        let (depth, colour) = (&mut pic.depth, &mut pic.colour);
        triangle(p, w, h, |x, y, z, k| {
            let i = y * w + x;
            if z >= depth[i] {
                return;
            }
            depth[i] = z;
            let n = (posed[ids[0]].1 * k[0] + posed[ids[1]].1 * k[1] + posed[ids[2]].1 * k[2])
                .normalize();
            let c = v[0].colour * k[0] + v[1].colour * k[1] + v[2].colour * k[2];
            let rough = if v[0].hair > 0.0 {
                v[0].rough.max(0.42)
            } else {
                v[0].rough
            };
            let half = (sun - camera.ahead).normalize();
            let power = 2.0 / rough.powi(4).max(1e-5);
            let shine =
                n.dot(half).max(0.0).powf(power) * (0.04 * (power + 2.0) / 8.0).min(6.0) * lit;
            let under = if v[0].hair > 0.0 { 0.62 } else { 1.0 };
            colour[i] = c * light(n, lit) * under + Vec3::splat(shine);
        });
    }
    // The eyes: each pixel looks into the ball.
    for ball in &body.eyes {
        let (at, turn) = ball.posed(&body.rest, pose);
        let mm = eye.anatomy.globe_radius / ball.radius;
        let back = turn.inverse();
        let lit = shade.lit(at + turn * Vec3::Z * ball.radius * 1.35, 0.004 * fine);
        let env = OpenStudio {
            top: vec3(0.40, 0.52, 0.66),
            horizon: vec3(0.62, 0.68, 0.72) * 0.8,
            ground: vec3(0.12, 0.11, 0.08),
        };
        // The world's up is not the eye's, so the sky is turned with it.
        let env = Turned { env, turn };
        let lights = [EyeLight {
            dir: back * sun,
            colour: vec3(2.1, 1.95, 1.7) * lit,
            size: 0.03,
        }];
        let mid = camera.see(at, &pic);
        let r = ball.radius * 1.3 * camera.zoom * h as f32 / mid.z;
        for y in (mid.y - r).max(0.0) as usize..((mid.y + r).max(0.0) as usize).min(h) {
            for x in (mid.x - r).max(0.0) as usize..((mid.x + r).max(0.0) as usize).min(w) {
                let d = (camera.ahead * camera.zoom * h as f32
                    + camera.right * (x as f32 + 0.5 - w as f32 * 0.5)
                    - camera.up * (y as f32 + 0.5 - h as f32 * 0.5))
                    .normalize();
                let Some(hit) = eye.trace(back * (camera.eye - at) * mm, back * d, &env, &lights)
                else {
                    continue;
                };
                let z = hit.t / mm * d.dot(camera.ahead);
                let i = y * w + x;
                if z < pic.depth[i] {
                    pic.depth[i] = z;
                    pic.colour[i] = hit.radiance;
                }
            }
        }
    }
    // The coat, hair by hair.
    let mut seed = 1u32;
    let mut dice = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 8) as f32 / (1 << 24) as f32
    };
    // From nearer more of them are seen: enough to cover the skin at the size of
    // a pixel, up to the density of real fur.
    let per_area = |p: Vec3| {
        let per_metre = camera.zoom * h as f32 / SS as f32 / camera.eye.distance(p).max(1e-3);
        420_000.0 / (fine * fine) * (per_metre * fine / 900.0).powi(2).clamp(1.0, 5.0)
    };
    for t in indices.chunks(3) {
        let ids = [0, 1, 2].map(|k| t[k] as usize);
        let p = ids.map(|i| posed[i].0);
        let face = (p[1] - p[0]).cross(p[2] - p[0]);
        if vertices[ids[0]].hair <= 0.0 || posed[ids[0]].1.dot(camera.ahead) > 0.45 {
            continue;
        }
        let count = face.length() * 0.5 * per_area(p[0]);
        for _ in 0..(count + dice()) as usize {
            let (mut a, mut b) = (dice(), dice());
            if a + b > 1.0 {
                (a, b) = (1.0 - a, 1.0 - b);
            }
            let k = [1.0 - a - b, a, b];
            let mix =
                |f: &dyn Fn(usize) -> Vec3| f(ids[0]) * k[0] + f(ids[1]) * k[1] + f(ids[2]) * k[2];
            let root = mix(&|i| posed[i].0);
            let n = mix(&|i| posed[i].1).normalize();
            let lie = mix(&|i| posed[i].2);
            let coat = mix(&|i| Vec3::X * vertices[i].hair).x;
            // Hair falls into tufts about a third as wide as they are long: they
            // lean, shine and end together. The place in the coat, not on the
            // moving animal, says which tuft a hair is in.
            let tuft = {
                let at = mix(&|i| body.vertices[i].pos) / (0.30 * coat).max(0.002 * fine);
                vec3(swell(at, 1.0), swell(at, 7.0), swell(at, 13.0))
            };
            let deep = (coat / (0.030 * fine)).clamp(0.15, 1.0);
            // Every twelfth or so is a guard hair, longer, darker or lighter.
            let guard = dice() < 0.08;
            let own = if guard { 0.45 + 1.25 * dice() } else { 0.55 + 0.85 * dice() };
            let colour = mix(&|i| vertices[i].colour) * own * (1.0 + 0.16 * deep * tuft.x);
            let long = coat * if guard { 1.25 + 0.35 * dice() } else { 0.62 + 0.45 * dice() } * (1.0 + 0.10 * deep * tuft.y);
            // Long hair lies flat along its lock.
            let tame = if long > 0.025 * fine && vertices[ids[0]].rough < 0.5 {
                0.12
            } else {
                1.0
            };
            let stray = vec3(dice() - 0.5, dice() - 0.5, dice() - 0.5) * 0.30 * tame + tuft * 0.20 * deep;
            let way = (lie + n * 0.42 * tame + stray).normalize();
            let lit = shade.lit(root + n * 0.012 * fine, 0.004 * fine);
            let shine = {
                let s = way.dot((sun - camera.ahead).normalize());
                (1.0 - s * s).max(0.0).powf(30.0)
                    * 0.045
                    * lit
                    * (1.6 - vertices[ids[0]].rough).powi(6)
            };
            let steps = 5;
            for j in 0..steps {
                let u = j as f32 / steps as f32;
                let q = root + way * long * u + lie * long * 0.35 * u * u;
                let from = camera.see(q, &pic);
                let to = camera.see(q + way * long / steps as f32, &pic);
                let dots = (to - from).truncate().length().ceil().clamp(1.0, 12.0);
                for e in 0..dots as usize {
                    let s = from.lerp(to, e as f32 / dots);
                    if s.x < 0.0 || s.y < 0.0 || s.x as usize >= w || s.y as usize >= h {
                        continue;
                    }
                    let i = s.y as usize * w + s.x as usize;
                    if s.z <= pic.depth[i] + 0.0015 * fine {
                        pic.depth[i] = pic.depth[i].min(s.z);
                        let c =
                            colour * light((n + way * 0.35 + tuft * 0.18 * deep).normalize(), lit) * (0.30 + 0.90 * u)
                                + Vec3::splat(shine * u);
                        pic.colour[i] = pic.colour[i].lerp(c, 0.92);
                    }
                }
            }
        }
    }
    pic
}

/// Smooth, never repeating waves in -1..1: which way a tuft of hair leans.
fn swell(p: Vec3, key: f32) -> f32 {
    let q = p + vec3((p.y * 0.71 + key).sin(), (p.z * 0.83 + key * 1.7).sin(), (p.x * 0.77 - key).sin()) * 1.3;
    (q.x * 1.9 + key).sin() * (q.y * 1.7 + key * 2.3).sin() * 0.6 + (q.z * 2.1 + q.x * 0.6 - key).sin() * (q.y * 0.9 + key).cos() * 0.6
}

/// The sky and the ground, seen from an eye that is turned with the head.
struct Turned {
    env: OpenStudio,
    turn: bevy_math::Quat,
}

impl Surroundings for Turned {
    fn sky(&self, dir: Vec3) -> Vec3 {
        self.env.sky(self.turn * dir)
    }
    fn visibility(&self, p: Vec3, dir: Vec3) -> f32 {
        // The lids and lashes keep the sky off the upper half and the rim.
        let rim = ((p.z / p.length().max(1e-3) - 0.45) / 0.30).clamp(0.05, 1.0);
        (1.0 - 0.75 * (dir.y * 1.4 - 0.2).clamp(0.0, 1.0)) * rim
    }
    fn irradiance(&self, p: Vec3, n: Vec3) -> Vec3 {
        self.env.irradiance(p, self.turn * n) * 0.55
    }
}

/// Down to the size of the picture, and into the range of a screen.
fn develop(
    pic: &Picture,
    sheet: &mut image::RgbImage,
    (left, top): (usize, usize),
    (w, h): (usize, usize),
) {
    for y in 0..h {
        for x in 0..w {
            let mut c = Vec3::ZERO;
            for j in 0..SS {
                for i in 0..SS {
                    let v = pic.colour[(y * SS + j) * pic.w + x * SS + i];
                    c += v / (v + 0.75) * 1.45;
                }
            }
            let c = (c / (SS * SS) as f32).max(Vec3::ZERO).powf(1.0 / 2.2) * 255.0;
            let at = ((left + x) as u32, (top + y) as u32);
            sheet.put_pixel(at.0, at.1, image::Rgb([c.x as u8, c.y as u8, c.z as u8]));
        }
    }
}

/// A bare branch across under the feet, its top at zero.
fn branch((vertices, faces, posed): &mut (Vec<Vertex>, Vec<u32>, Posed), r: f32, long: f32) {
    let base = vertices.len() as u32;
    let (rows, round) = (40u32, 24u32);
    for i in 0..=rows {
        for j in 0..=round {
            let (t, a) = (
                i as f32 / rows as f32 - 0.5,
                j as f32 / round as f32 * std::f32::consts::TAU,
            );
            let n = vec3(0.0, a.sin(), a.cos());
            let bark = 1.0 + 0.05 * (a * 7.0 + (t * 31.0).sin()).sin();
            let sway = vec3(
                0.0,
                0.25 * r * (t * 5.0).cos() - 1.22 * r,
                0.3 * r * (t * 7.0).sin(),
            );
            let pos = Vec3::X * t * 4.0 * long + n * r * bark + sway;
            vertices.push(Vertex {
                pos,
                normal: n,
                colour: vec3(0.105, 0.075, 0.050) * (0.6 + 0.5 * bark.powi(6)),
                rough: 0.9,
                hair: 0.0,
                grain: Vec3::X,
                loose: 0.0,
                bones: [0; 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
            posed.push((pos, n, Vec3::X));
        }
    }
    let row = round + 1;
    for i in 0..rows {
        for j in 0..round {
            let a = base + i * row + j;
            faces.extend([a, a + 1, a + row, a + 1, a + row + 1, a + row]);
        }
    }
}

/// Birds, fish and all the others that are no four-legged animal.
fn creature(it: &Creature, get: &dyn Fn(usize, &str) -> String) {
    let act = match get(2, "rest").as_str() {
        "walk" | "swim" => Act::Go,
        "fly" | "rush" => Act::Rush,
        "glide" => Act::Glide,
        "hover" => Act::Hover,
        _ => Act::Rest,
    };
    let frames: usize = get(3, "1").parse().unwrap_or(1);
    let (view, depth) = (get(4, "side"), get(6, "skin"));
    let cell: f32 = get(7, "0.006").parse().unwrap_or(0.006);
    let body = it.grow(cell * it.size);
    println!(
        "{}: {} vertices, {} triangles",
        it.name,
        body.vertices.len(),
        body.indices.len() / 3
    );
    let bones = (depth != "skin").then(|| it.skeleton(0.005 * it.size));
    let inside = (depth == "organs").then(|| {
        let all = it.innards(0.005 * it.size);
        for o in all.organs.iter().filter(|o| o.litres > 0.0) {
            let share = o.litres * 1.05 / it.mass * 1000.0;
            println!(
                "  {}: {:.3} ml, {share:.1} thousandths",
                o.name,
                o.litres * 1000.0
            );
        }
        all.body
    });
    let who = body.eyes.first().map_or(AnimalEye::Mouse, |e| e.who);
    let recipe = EyeRecipe::animal(who, it.seed as u32);
    let eye = Eye::new(recipe.anatomy, &recipe.iris, &recipe.sclera);
    let (w, h) = if frames > 1 && matches!(view.as_str(), "eye" | "face" | "head") { (600, 450) } else if frames > 1 { (430, 400) } else { (1200, 900) };
    let columns = frames.min(4);
    let rows = frames.div_ceil(columns);
    let mut sheet = image::RgbImage::new((w * columns) as u32, (h * rows) as u32);
    let beat: f32 = get(8, "1").parse().unwrap_or(1.0);
    for f in 0..frames {
        let pose = it.pose(
            act,
            0.3 * f32::from(u8::from(frames == 1)) + beat * f as f32 / frames as f32,
        );
        let mut shape = layer(
            &body,
            bones.as_ref(),
            inside.as_ref(),
            depth == "muscles",
            &pose,
        );
        let (mut low, mut high) = (Vec3::MAX, Vec3::MIN);
        for p in &shape.2 {
            (low, high) = (low.min(p.0), high.max(p.0));
        }
        let across = high - low;
        let (mut c, mut long) = ((low + high) * 0.5, across.max_element().max(across.y * 1.4));
        let way = match view.as_str() {
            "front" => vec3(0.45, 0.15, 1.0),
            "back" => vec3(0.6, 0.45, -1.0),
            "top" => vec3(0.25, 1.0, 0.1),
            "under" => vec3(0.25, -0.6, 0.6),
            "head" => vec3(0.80, 0.12, 0.70),
            "profile" => vec3(1.0, 0.0, 0.02),
            "three" => vec3(0.9, 0.4, 0.8),
            _ => vec3(1.0, 0.08, 0.14),
        }
        .normalize();
        if matches!(view.as_str(), "head" | "profile") {
            let (turn, start) = pose.joints[bone::HEAD];
            let b = it.bones[bone::HEAD];
            c = start + turn * (b.tail - b.head) * it.size * 0.42;
            long = b.head.distance(b.tail) * it.size * 1.15;
            long = long.max(0.25 * it.size);
        }
        let mut camera = Camera::new(c + way * long * 2.0, c, 2.1);
        camera.fine = (it.size * 1.1).min(1.0);
        if let ("eye", Some(e)) = (view.as_str(), body.eyes.first()) {
            let (at, turn) = e.posed(&body.rest, &pose);
            let from = turn * vec3(0.10, 0.12, 1.0);
            camera = Camera::new(at + from * 16.0 * e.radius, at, 3.4);
            camera.fine = (it.size * 1.1).min(1.0);
        }
        // A tail that hangs below the feet needs a branch to sit on.
        let perched = !matches!(view.as_str(), "head" | "profile")
            && act == Act::Rest
            && low.y < -0.05 * long
            && it.name != "sea otter";
        if perched {
            branch(&mut shape, 0.030 * across.y, across.y);
        }
        let floor = if view == "under" {
            low.y - 40.0 * long
        } else if matches!(act, Act::Rest | Act::Go) && !perched {
            0.0
        } else {
            low.y - 0.5 * long
        };
        let pic = draw(
            &shape,
            &body,
            &eye,
            (&pose, (low + high) * 0.5),
            &camera,
            (w, h),
            &|_| floor,
        );
        develop(&pic, &mut sheet, (f % columns * w, f / columns * h), (w, h));
    }
    sheet
        .save(get(0, "creature.png"))
        .expect("the picture could not be saved");
}

/// What the mouth of an ape does as it feels so, or gives such a call.
fn ape_mouth(name: &str, (mood, much): &(String, f32), eyes: Glance) -> (foreplay_fauna::primate::mouth::Mouth, Glance) {
    let feeling = Feeling::ALL.into_iter().find(|f| format!("{f:?}").to_lowercase() == *mood);
    // Those that nobody has counted make a macaque's faces here, to show that their mouths work.
    let face = foreplay_fauna::mien::apes::face(name).unwrap_or(&foreplay_fauna::mien::apes::MACAQUE);
    let seed = std::env::var("SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut mien = foreplay_fauna::mien::Mien::new(face, seed);
    assert!(feeling.is_some() || mien.utter(Some(&mood.replace('_', " "))), "{name} does not know {mood}");
    mien.loud = *much;
    (0..90).for_each(|_| mien.step(1.0 / 60.0, &feeling.map_or(Mood::default(), |f| Mood::of(f, *much))));
    (foreplay_fauna::primate::mouth::Mouth::of(&mien), foreplay_fauna::primate::mouth::looks(&mien, eyes))
}

/// The bodies that games get of the grown swimmers and birds: `game NAME`
/// shows one from `eye`, `head` or `side`, at rest.
fn game(get: &dyn Fn(usize, &str) -> String) {
    use foreplay_fauna as f;
    let name = get(2, "otter");
    // What the eyes do in each picture; only some have lids that move.
    let eyes = Some(eyes()).filter(|e| !e.is_empty()).unwrap_or(vec![Glance::default()]);
    let ape = f::primate::called(&name).map(|kind| (kind, f::primate::game::Rig::new(kind)));
    // `MOOD="calm;play;hoot"`: an ape's mouth in each picture.
    let moods = if ape.is_some() { moods() } else { Vec::new() };
    let mouths: Vec<_> = moods.iter().cycle().take(if moods.is_empty() { 0 } else { moods.len().max(eyes.len()) }).enumerate().map(|(i, m)| ape_mouth(&name, m, eyes[i % eyes.len()])).collect();
    let eyes = if mouths.is_empty() { eyes } else { mouths.iter().map(|m| m.1).collect() };
    let grown = ape.as_ref().map(|(kind, _)| kind.grow(get(6, "1").parse().unwrap_or(1.0), get(5, "20000").parse().unwrap_or(20_000)));
    let seal = |kind| f::seal_life::Frame::new(kind);
    let seeing = match name.as_str() {
        "seal" => Some(seal(f::seal::HARBOUR).grow_seeing(&f::seal::SILVER)),
        "bull" => Some(seal(f::elephant_seal::BULL).grow_seeing(&f::elephant_seal::SCARRED)),
        "cow" => Some(seal(f::elephant_seal::COW).grow_seeing(&f::elephant_seal::FAWN)),
        "pup" => Some(seal(f::elephant_seal::PUP).grow_seeing(&f::elephant_seal::SLEEK)),
        "sealion" => Some(seal(f::sea_lion::LION).grow_seeing(&f::sea_lion::WET)),
        "manatee" => Some(f::manatee_life::grow_seeing()),
        "orca" => Some(f::dolphin::ORCA_BULL.grow_seeing()),
        "dolphin" => Some(f::dolphin::BOTTLENOSE.grow_seeing()),
        "sperm" => Some(f::dolphin::SPERM_BULL.grow_seeing()),
        "whale" => Some(f::whale::Rorqual::grow_seeing(&f::whale::BLUE, false)),
        "humpback" => Some(f::humpback::HUMPBACK.grow_seeing(false)),
        "turtle" => Some(f::turtle::grow_seeing()),
        "otter" => Some(f::sea_otter::grow_seeing(get(5, "20000").parse().unwrap_or(20_000))),
        _ => None,
    };
    let (seen, lids) = seeing.map_or((None, None), |(body, lids)| (Some(body), Some(lids)));
    let mut body = grown.or(seen).unwrap_or_else(|| match name.as_str() {
        "white" => f::shark::GREAT_WHITE.grow(),
        "leopard" => f::leopard::grow(),
        "ray" => f::batray::grow(),
        "salmon" => f::salmon::grow(),
        "garibaldi" => f::garibaldi::grow(),
        "condor" => f::condor::grow(),
        "crow" => f::crow::grow(),
        "owl" => f::owl::grow(),
        "macaw" => f::macaw::grow(),
        "toucan" => f::toucan::grow(),
        "flamingo" => f::flamingo::grow(),
        _ => f::sea_otter::grow(60_000),
    });
    if ape.is_some() {
        // Its coat is there in locks.
        body.vertices.iter_mut().for_each(|v| v.hair = 0.0);
    }
    // All eyes at one size: the camera does not go near enough to small ones.
    let k = 0.03 / body.eyes.first().map_or(0.03, |e| e.radius);
    for v in &mut body.vertices {
        v.pos *= k;
        v.hair *= k;
    }
    body.rest.iter_mut().for_each(|p| *p *= k);
    for e in &mut body.eyes {
        (e.at, e.radius) = (e.at * k, e.radius * k);
    }
    // Before it was made larger.
    let small: Vec<Vec3> = body.rest.iter().map(|p| *p / k).collect();
    let still = |p: &Vec3| (bevy_math::Quat::IDENTITY, *p);
    let poses: Vec<Pose> = eyes
        .iter()
        .enumerate()
        .map(|(i, glance)| {
            if let Some((kind, rig)) = &ape {
                let mut pose = rig.faces(&(kind.stands)(&rig.build), glance, &mouths.get(i).copied().unwrap_or_default().0);
                pose.joints.iter_mut().for_each(|j| j.1 *= k);
                return pose;
            }
            let mut pose = Pose { joints: small.iter().map(still).collect(), stream: Vec3::ZERO, effort: f::Effort::default() };
            if let Some(lids) = &lids {
                lids.glances(&mut pose, &small, glance);
            }
            pose.joints.iter_mut().for_each(|j| j.1 *= k);
            pose
        })
        .collect();
    let ball = body.eyes.first().expect("it has eyes");
    let recipe = EyeRecipe::animal(ball.who, 3);
    let eye = Eye::new(recipe.anatomy, &recipe.iris, &recipe.sclera);
    // Seen as it stands in the first picture, not from its ball, which moves.
    let (ball_at, turn) = ball.posed(&body.rest, &poses[0]);
    let gaze = turn * Vec3::Z;
    let out = (ball_at * vec3(1.0, 0.0, 0.0)).normalize_or(Vec3::X);
    let far = match get(3, "eye").as_str() {
        "head" => 60.0,
        "side" => 400.0,
        _ => 14.0,
    };
    // A joint by its number, from a hand's breadth or two away.
    let joint = get(3, "")
        .strip_prefix("joint")
        .and_then(|n| n.parse::<usize>().ok());
    let turn: f32 = get(4, "0").parse().unwrap_or(0.0);
    let from = (gaze + 0.5 * out).normalize() * far * ball.radius;
    let (at, from) = joint.map_or((ball_at, from), |j| {
        let far = 0.55 * k;
        let (s, c) = turn.to_radians().sin_cos();
        (body.rest[j], vec3(s, 0.45, c).normalize() * far)
    });
    // An ape's face from the front, or that far round it.
    let (at, from) = if get(3, "") == "face" && ape.is_some() {
        let n = body.rest.len();
        let lips = 0.5 * (poses[0].joints[n - 5].1 + poses[0].joints[n - 2].1);
        let eyes = ball_at * vec3(0.0, 1.0, 1.0);
        (eyes.lerp(lips, 0.6), bevy_math::Quat::from_rotation_y(turn.to_radians()) * (gaze * vec3(0.0, 1.0, 1.0)).normalize() * 9.0 * eyes.distance(lips))
    } else {
        (at, from)
    };
    let mut camera = Camera::new(at + from, at, 3.0);
    camera.fine = 0.2;
    let (w, h) = (900, 675);
    let columns = poses.len().min(4);
    let mut sheet = image::RgbImage::new((w * columns) as u32, (h * poses.len().div_ceil(columns)) as u32);
    for (f, pose) in poses.iter().enumerate() {
        let mut shape = layer(&body, None, None, false, pose);
        // Nothing that reaches behind the camera.
        let ahead = |i: &u32| (shape.2[*i as usize].0 - camera.eye).dot(camera.ahead) > 0.01;
        shape.1 = shape.1.chunks_exact(3).filter(|t| t.iter().all(ahead)).flatten().copied().collect();
        let pic = draw(&shape, &body, &eye, (pose, ball_at), &camera, (w, h), &|_| -99.0);
        develop(&pic, &mut sheet, (f % columns * w, f / columns * h), (w, h));
    }
    sheet
        .save(get(0, "game.png"))
        .expect("the picture could not be saved");
}

/// `GRIN="1 1 0 0.6 0.2;..."`: in each picture the lip up on the left and the right, the corners
/// back, the lower lip down, and the jaws open that far, in radians.
fn grins() -> Vec<(Grin, f32)> {
    let grin = |one: &str| {
        let g: Vec<f32> = one.split(' ').map(|n| n.parse().expect("GRIN are five numbers each")).collect();
        (Grin { snarl: [g[0], g[1]], corner: [g[2]; 2], lower: [g[3]; 2] }, g[4])
    };
    std::env::var("GRIN").map_or(Vec::new(), |all| all.split(';').map(grin).collect())
}

/// `MOOD="calm;threat;fright 0.6;growl;..."`: what it feels in each picture, how strongly, or the
/// call that it gives as loudly as it can.
fn moods() -> Vec<(String, f32)> {
    let mood = |one: &str| {
        let (name, much) = one.split_once(' ').unwrap_or((one, "1"));
        (name.to_owned(), much.parse().expect("MOOD is a feeling and a number"))
    };
    std::env::var("MOOD").map_or(Vec::new(), |all| all.split(';').map(mood).collect())
}

/// `EYES="0 1 0.2 0.1 0 0;..."`: in each picture left and right that far shut, looking that far
/// to its left and up, brow, fright and, if it has one, third lid that far.
fn eyes() -> Vec<Glance> {
    let glance = |one: &str| {
        let e: Vec<f32> = one.split(' ').map(|n| n.parse().expect("EYES are six numbers each")).collect();
        Glance { shut: [e[0], e[1]], looks: vec2(e[2], e[3]), brow: e[4], wide: e[5], third: e.get(6).copied().unwrap_or(0.0), ..Glance::default() }
    };
    std::env::var("EYES").map_or(Vec::new(), |all| all.split(';').map(glance).collect())
}

/// The animal that goes by this name.
fn named(who: &str, seed: u64) -> Plan {
    match who {
        "buck" => Plan::buck(3),
        "horse" => Plan::horse(seed),
        "bear" => Plan::bear(seed),
        "raccoon" => Plan::raccoon(seed),
        "mouse" => Plan::mouse(seed),
        "rat" => Plan::rat(seed),
        "hare" => Plan::hare(seed, 0.0),
        "squirrel" => Plan::squirrel(seed),
        "elk" => Plan::elk(seed),
        "stag" => Plan::stag(seed),
        "elkcow" => Plan::elk_cow(seed),
        "snowhare" => Plan::hare(seed, 1.0),
        "wolf" => Plan::wolf(seed),
        "wolf_male" => Plan::wolf_male(seed),
        "wolf_lean" => Plan::wolf_lean(seed, false),
        "wolf_lean_male" => Plan::wolf_lean(seed, true),
        "labrador" => Plan::labrador(seed),
        "german_shepherd" => Plan::german_shepherd(seed),
        "coyote" => Plan::coyote(seed),
        "coyote_lean" => Plan::coyote_lean(seed),
        "hyena" => Plan::hyena(seed),
        "fox" => Plan::fox(seed),
        "fox_lean" => Plan::fox_lean(seed),
        "foxtoon" => Plan::fox_cartoon(seed),
        "husky" => Plan::husky(seed),
        "dachshund" => Plan::dachshund(seed),
        "greyhound" => Plan::greyhound(seed),
        "bulldog" => Plan::bulldog(seed),
        "polar_bear" => Plan::polar_bear(seed),
        "bullfrog" => Plan::bullfrog(seed),
        "toad" => Plan::toad(seed),
        "bat" => Plan::bat(seed),
        "axolotl" => Plan::axolotl(seed),
        "lynx" => Plan::lynx(seed),
        "cow" => Plan::cow(seed),
        "pig" => Plan::pig(seed),
        "boar" => Plan::boar(seed),
        "bison" => Plan::bison(seed),
        "buffalo" => Plan::buffalo(seed),
        "puma" => Plan::puma(seed),
        "lion" => Plan::lion(seed),
        "lioness" => Plan::lioness(seed),
        "tiger" => Plan::tiger(seed),
        "whitetiger" => Plan::white_tiger(seed),
        "leopard" => Plan::leopard(seed),
        "bobcat" => Plan::bobcat(seed),
        kind if let Some(b) = foreplay_fauna::house::ALL.iter().find(|b| b.name.replace(' ', "_") == kind) => Plan::house_cat(&b.into(), seed),
        "cat" => Plan::house_cat(&(&foreplay_fauna::house::SHORTHAIR).into(), seed),
        "zebra" => Plan::zebra(seed),
        "hippo" => Plan::hippo(seed),
        "elephant" => Plan::elephant(seed),
        "crocodile" => Plan::crocodile(seed),
        "alligator" => Plan::alligator(seed),
        "camel" => Plan::camel(seed),
        "wildebeest" => Plan::wildebeest(seed),
        "gazelle" => Plan::gazelle(seed),
        "bighorn" => Plan::bighorn(seed),
        "llama" => Plan::llama(seed),
        "giraffe" => Plan::giraffe(seed),
        "calf" => Plan::calf(seed, foreplay_fauna::Breed::Holstein),
        "bull" => Plan::bull(seed, foreplay_fauna::Breed::Holstein),
        _ => Plan::deer(3),
    }
}

/// One animal hunts another, from the leap to the meal:
/// `OUT.png puma hunt 12 side 3 deer [from what second] [to]`.
fn hunt(get: &dyn Fn(usize, &str) -> String, cat: &Plan, frames: usize) {
    let prey = named(&get(6, "deer"), 3);
    let (from, to): (f32, f32) = (get(7, "0").parse().unwrap_or(0.0), get(8, "7").parse().unwrap_or(7.0));
    // Close to its jaws the finer skin shows.
    let fine = if ["bite", "paw"].iter().any(|v| get(4, "side").starts_with(v)) { 0.0035 } else { 0.009 };
    let cell = |p: &Plan| fine * (p.hip / 0.5).min(1.0);
    let bodies = [cat.grow(cell(cat)), prey.grow(cell(&prey))];
    let eyes = [cat, &prey].map(|p| {
        let recipe = EyeRecipe::animal(p.sight, p.seed as u32);
        Eye::new(recipe.anatomy, &recipe.iris, &recipe.sclera)
    });
    let ground = |_: Vec2| 0.0;
    let mut a = Walker::new(cat, vec3(-0.75, 0.0, -1.0).normalize() * 9.0, 0.75f32.atan2(1.0));
    let mut b = Walker::new(&prey, Vec3::ZERO, 0.0);
    // From behind and aside, low, then at a run.
    let hit = cat.mass / (cat.mass + prey.mass);
    let small = prey.mass < 0.3 * cat.mass;
    let (w, h) = if frames == 1 { (1280, 960) } else { (640, 480) };
    let columns = frames.min(4);
    let mut sheet = image::RgbImage::new((w * columns) as u32, (h * frames.div_ceil(columns)) as u32);
    let (mut shown, mut struck, mut t) = (0, None::<f32>, 0.0f32);
    let mut eats = false;
    let mut calm = None::<(Vec3, f32)>;
    let dt = 0.005;
    while shown < frames {
        // Over the withers and round the shoulder, teeth in the nape; then the throat.
        let near = -1.0;
        let (paws, bite) = match b.upper().filter(|_| b.fallen() > 0.6) {
            // Small prey is pinned under both paws and held by the nape.
            Some(up) if small => ([b.on(Part::Shoulder, up), b.on(Part::Flank, up)], b.on(Part::Nape, up)),
            Some(up) => ([b.on(Part::Neck, up), b.on(Part::Shoulder, up)], b.on(Part::Throat, up)),
            None => ([b.on(Part::Shoulder, near), b.on(Part::Withers, -near)], b.on(if prey.hip > 1.6 * cat.hip { Part::Neck } else { Part::Nape }, near)),
        };
        let mut want = Intent::go(if t < 0.6 { 1.0 } else { 9.0 }).head(Head::Look(b.on(Part::Nape, near)));
        want.low = f32::from(u8::from(t < 0.6));
        if a.leaping().is_none() && !a.holds() && struck.is_none() && a.reaches_in(paws).is_some_and(|s| s < 0.62) {
            a.leap_on(paws);
        }
        let dead = struck.map_or(0.0, |s| t - s);
        let drags = get(9, "") == "drag" && dead > 5.0;
        if drags && dead > 6.2 {
            // Off with it, the way its head points.
            let up = b.upper().unwrap_or(near);
            want = Intent::go(9.0);
            a.drags(b.on(Part::Nape, up));
        } else if drags {
            let up = b.upper().unwrap_or(near);
            a.hold([b.on(Part::Neck, up), b.on(Part::Shoulder, up)], b.on(Part::Nape, up));
            a.beside(b.trunk_of());
        } else if dead > 7.5 {
            let up = b.upper().unwrap_or(near);
            let at = b.on(Part::Belly, up);
            if !eats {
                // It has walked round to the belly.
                eats = true;
                let out = (at - b.on(Part::Flank, up)).with_y(0.0).normalize();
                a = Walker::new(cat, at + out * 0.75 * (cat.hip / 0.61), (-out.x).atan2(-out.z));
            }
            if get(9, "") == "tear" {
                let out = (a.at - at).with_y(0.0).normalize();
                a.tears(at, out + Vec3::Y * 1.2);
                if a.pulls().is_some_and(|p| p.hard > 0.98) && dead > 11.0 {
                    a.gives();
                }
            } else {
                a.feeds(at);
            }
        } else if a.leaping().is_some() || a.holds() {
            a.hold(paws, bite);
            a.beside(b.trunk_of());
        }
        a.step(dt, &want, ground);
        if eats && get(10, "") == "say" && (t * 5.0).fract() < 0.024 {
            println!("{t:.2} s: teeth at {:.3}, jaws {:.2}, pulls {:.2}", a.bite_at() - b.on(Part::Belly, b.upper().unwrap_or(near)), a.gape(), a.pulls().map_or(0.0, |p| p.hard));
        }
        if get(9, "") == "say" && a.holds() && (t * 20.0).fract() < 0.1 {
            println!("{t:.2} s: teeth {:.3} off, paws {:.3} {:.3}", a.bite_at().distance(bite), a.hooves()[0].distance(paws[0]), a.hooves()[1].distance(paws[1]));
        }
        if a.holds() && struck.is_none() {
            struck = Some(t);
            let falls = b.grabbed(a.at, hit * 7.0);
            println!("hit at {t:.2} s, {:.1} m/s: {}", hit * 7.0, if falls { "it falls" } else { "it stays up" });
        }
        b.fights(1.0 - (dead - 3.0) / 3.5);
        if a.holds() {
            b.held_from(a.at);
        }
        let mut flees = Intent::STAND;
        flees.alarm = f32::from(u8::from(struck.is_some()));
        if drags && dead > 6.2 {
            let up = b.upper().unwrap_or(near);
            let (held, to) = (b.on(Part::Nape, up), a.bite_at());
            if get(10, "") == "say" && (t * 4.0).fract() < 0.02 {
                println!("{t:.2} s: teeth {:.3} off, at {to:.2}", held.distance(to));
            }
            b.dragged(held, to, a.trunk_of());
        }
        b.step(dt, &flees, ground);
        t += dt;
        // The camera goes along calmly, whatever they do.
        let middle = b.on(Part::Withers, near).lerp(a.on(Part::Withers, 1.0), 0.5).with_y(0.55 * (cat.hip / 0.61));
        let apart = a.at.distance(b.at).max(1.5 * cat.hip / 0.61);
        let (was, wide) = calm.unwrap_or((middle, apart));
        calm = Some((was + (middle - was) * 5.0 * dt, wide + (apart - wide) * 5.0 * dt));
        if t >= from + (to - from) * shown as f32 / (frames - 1).max(1) as f32 {
            let (c, far) = calm.unwrap();
            let way = match get(4, "side").as_str() {
                "front" => vec3(0.2, 0.25, 1.0),
                "far" => vec3(1.0, 0.25, 0.1),
                "over" => vec3(0.3, 1.6, 0.3),
                _ => vec3(-0.75, 0.25, 1.0),
            };
            let camera = if get(4, "side").starts_with("paw") {
                // One forepaw on its prey, its left or, with `paws`, its right.
                let leg = cat.legs[usize::from(get(4, "").ends_with('s'))];
                let (turn, at) = a.pose().joints[leg.foot];
                let bone = cat.bones[leg.foot];
                let c = at + turn * (bone.tail - bone.head) * 0.6;
                let from = (turn * vec3(bone.head.x.signum() * 0.8, 1.0, 0.6)).normalize_or(Vec3::Y);
                Camera::new(c + from * 1.6 * cat.hip, c, 3.4)
            } else if get(4, "side").starts_with("bite") {
                // Close to its jaws, from its left or, with `bites`, its right.
                let (turn, at) = a.pose().joints[5];
                let long = cat.bones[5].head.distance(cat.bones[5].tail);
                let c = at + turn * (cat.bones[5].tail - cat.bones[5].head) * 0.8;
                let side = if get(4, "").ends_with('s') { -1.0 } else { 1.0 };
                let from = (turn * vec3(side, 0.0, 0.5)).with_y(0.35).normalize();
                Camera::new(c + from * 5.0 * long, c, 2.0)
            } else {
                Camera::new(c + way.normalize() * 2.2 * far, c, 1.5)
            };
            let mut all: Option<Picture> = None;
            for (k, w2) in [&a, &b].into_iter().enumerate() {
                let pose = w2.pose();
                let shape = layer(&bodies[k], None, None, false, &pose);
                let pic = draw(&shape, &bodies[k], &eyes[k], (&pose, w2.at + Vec3::Y * 0.6), &camera, (w, h), &ground);
                all = Some(match all {
                    None => pic,
                    Some(mut was) => {
                        for i in 0..was.depth.len() {
                            let (one, two) = (was.depth[i], pic.depth[i]);
                            if two < one - 1e-4 || (two - one).abs() <= 1e-4 && pic.colour[i].length() < was.colour[i].length() {
                                (was.depth[i], was.colour[i]) = (two, pic.colour[i]);
                            }
                        }
                        was
                    }
                });
            }
            develop(&all.unwrap(), &mut sheet, (shown % columns * w, shown / columns * h), (w, h));
            shown += 1;
        }
    }
    sheet.save(get(0, "hunt.png")).expect("the picture could not be saved");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |i: usize, or: &str| args.get(i).cloned().unwrap_or(or.into());
    let (out, who, what) = (get(0, "fauna.png"), get(1, "deer"), get(2, "stand"));
    if who == "game" {
        return game(&get);
    }
    let frames: usize = get(3, "1").parse().unwrap_or(1);
    let view = get(4, "side");
    let seed = get(5, "3").parse().unwrap_or(3);
    let it = match who.as_str() {
        "condor" => Some(Creature::condor(seed)),
        "flamingo" => Some(Creature::flamingo(seed)),
        "hummingbird" => Some(Creature::hummingbird(seed)),
        "macaw" => Some(Creature::macaw(seed)),
        "toucan" => Some(Creature::toucan(seed)),
        "sealion" => Some(Creature::sea_lion(seed)),
        "otter" => Some(Creature::sea_otter(seed)),
        "garibaldi" => Some(Creature::garibaldi(seed)),
        "shark" => Some(Creature::leopard_shark(seed)),
        "ray" => Some(Creature::bat_ray(seed)),
        "bee" => Some(Creature::honey_bee(seed)),
        "monarch" => Some(Creature::monarch(seed)),
        "morpho" => Some(Creature::blue_morpho(seed)),
        "jelly" => Some(Creature::moon_jelly(seed)),
        _ => None,
    };
    if let Some(it) = it {
        return creature(&it, &get);
    }
    let plan = named(&who, seed);
    if what == "hunt" {
        return hunt(&get, &plan.with_jaws().with_toes(), frames);
    }
    // `gape`: a cat with its jaws wide open.
    let gapes = what == "gape";
    let plan = if gapes || matches!(what.as_str(), "curl" | "wash" | "stretch" | "howl") || ["JAWS", "EYES", "GRIN", "MOOD"].iter().any(|k| std::env::var_os(k).is_some()) { plan.with_jaws().with_lids() } else { plan };
    let plan = if std::env::var_os("STIFF").is_some() { plan } else { plan.with_toes() };
    // A mouse's paws are lost at a deer's coarseness, so the default follows the size.
    // Nose and lids are lost there as well, where a head is seen from close by.
    let cell = if frames > 1 { 0.009 } else if view == "head" { 0.0032 } else { 0.0055 } * (plan.hip / 0.5).min(1.0);
    let mut body = plan.grow(get(7, "").parse().unwrap_or(cell));
    let depth = get(6, "skin");
    if depth == "clay" {
        for v in &mut body.vertices {
            (v.colour, v.hair, v.rough) = (Vec3::splat(0.42), 0.0, 0.8);
        }
    }
    // `game40000`: with that many locks, as a game draws it.
    if let Some(locks) = depth.strip_prefix("game") {
        body = body.furred(locks.parse().unwrap_or(40_000));
        body.vertices.iter_mut().for_each(|v| v.hair = 0.0);
    }
    println!(
        "{}: {} vertices, {} triangles",
        plan.name,
        body.vertices.len(),
        body.indices.len() / 3
    );
    let bones = !matches!(depth.as_str(), "skin" | "clay") && !depth.starts_with("game");
    let horse = plan.name == "riding horse";
    let hippo_bones = plan.name == "hippopotamus" && depth == "bones";
    let bones = bones.then(|| {
        if horse {
            return horse_bones(&plan);
        }
        plan.skeleton(
            if get(4, "side") == "head" {
                0.003
            } else if who == "giraffe" {
                0.0045
            } else {
                0.007
            } * plan.hip,
        )
    });
    let inside = (depth == "organs").then(|| {
        let all = plan.innards(0.006 * plan.hip);
        for o in all.organs.iter().filter(|o| o.litres > 0.0) {
            println!("  {}: {:.1} ml", o.name, o.litres * 1000.0);
        }
        if horse { horse_cutaway(all) } else { all.body }
    });
    let recipe = EyeRecipe::animal(body.eyes.first().map_or(plan.sight, |e| e.who), plan.seed as u32);
    let eye = Eye::new(recipe.anatomy, &recipe.iris, &recipe.sclera);
    let hill = view == "hill";
    let ground = move |p: Vec2| {
        if hill {
            0.16 * p.y + 0.05 * (p.x * 3.0).sin() * (p.y * 2.6).sin()
        } else {
            0.0
        }
    };
    let pace = (plan.hip / 0.85).min(1.0).sqrt();
    let (speed, head) = match what.as_str() {
        "walk" => (1.25, Head::Easy),
        "trot" | "turn" => (3.2, Head::Easy),
        "start" | "stop" => (8.0, Head::Easy),
        "canter" => (6.0, Head::Easy),
        "gallop" => (if who == "horse" { 13.0 } else { 9.5 }, Head::Easy),
        "graze" => (0.0, Head::Graze),
        "creep" => (0.7, Head::Look(vec3(0.0, 0.5, 40.0))),
        "wait" | "pounce" => (0.0, Head::Look(vec3(0.0, 0.5, 8.0))),
        "hop" | "fold" => (0.0, Head::Easy),
        // Told to go on, one picture each thirtieth of a second, with a camera that goes along evenly.
        "hops" => (0.0, Head::Easy),
        "leap" => (7.0, Head::Easy),
        "howl" => (0.0, Head::Howl),
        "alert" => (0.0, Head::Look(vec3(4.0, 1.0, 5.0))),
        _ => (0.0, Head::Easy),
    };
    let speed = (speed * pace).min(plan.top());
    let alarm = if what == "alert" {
        0.6
    } else if what == "gallop" {
        1.0
    } else {
        0.0
    };
    let turn = match what.as_str() {
        "turn" => 1.3 / pace,
        "spin" => 1.0 / pace,
        _ => 0.0,
    };
    let mut want = Intent {
        speed,
        turn,
        head,
        alarm,
        low: match what.as_str() {
            "creep" | "wait" | "pounce" => 1.0,
            _ => 0.0,
        },
    };
    let mut walker = Walker::new(&plan, Vec3::ZERO, 0.0);
    while walker.speed < speed - 0.01 || walker.gait.fract() != 0.0 {
        walker.step(0.005, &want, ground);
    }
    for _ in 0..600 {
        if gapes {
            walker.opens(1.0);
        }
        walker.step(0.005, &want, ground);
    }
    while speed > 0.0 && walker.phase > 0.02 {
        walker.step(0.001, &want, ground);
    }
    if what == "start" {
        walker = Walker::new(&plan, Vec3::ZERO, 0.0);
        walker.step(0.005, &Intent::STAND, ground);
    } else if what == "stop" {
        want.speed = 0.0;
    }
    let leaps = matches!(what.as_str(), "leap" | "pounce" | "hop");
    if leaps {
        let far = 0.9 * walker.spring();
        assert!(walker.leap(walker.at + Vec3::Z * far), "it leaps {far} m");
        println!("{who} leaps {far:.1} m");
    }
    // `SLOW=6`: six times as slow.
    let slow: f32 = std::env::var("SLOW").map_or(1.0, |s| s.parse().expect("SLOW is a number"));
    // `SKIP=40`: without the first forty, so that several can draw one film.
    let skip: usize = std::env::var("SKIP").map_or(0, |s| s.parse().expect("SKIP is a number"));
    // It stands, sets off into the water and goes round to its left.
    let mut eft = (what == "swim").then(|| {
        let way = foreplay_fauna::herp::called(plan.name).and_then(|k| k.water()).unwrap_or_else(|| panic!("{who} does not swim"));
        walker.at.y = 0.5 * plan.hip + 0.05;
        let mut one = foreplay_fauna::herp::swims::Eft::new(&plan, way, walker.at, 0.0).out_of(walker.pose());
        for _ in 0..8 * skip {
            one.step(1.0 / 240.0 / slow, vec3(0.0, walker.at.y, 40.0), false);
        }
        walker.at = one.hips();
        one
    });
    if what == "hops" {
        want.speed = 0.3;
        walker = Walker::new(&plan, Vec3::ZERO, 0.0);
        for _ in 0..8 * skip {
            walker.step(1.0 / 240.0 / slow, &want, ground);
        }
    }
    let lies = what == "lie";
    walker.rest(lies || what == "rise");
    if lies && frames == 1 {
        walker.settle();
        walker.step(0.005, &want, ground);
    }
    if what == "stretch" {
        walker = Walker::new(&plan, Vec3::ZERO, 0.0);
        walker.step(0.005, &Intent::STAND, ground);
        assert!(walker.stretch(), "{who} does not stretch");
        // `AT=2.4`: that many seconds into it.
        let at: f32 = std::env::var("AT").map_or(0.0, |s| s.parse().expect("AT is a number"));
        for _ in 0..(at / 0.005) as usize {
            walker.step(0.005, &want, ground);
        }
    }
    if what == "curl" {
        walker.asleep();
        for _ in 0..200 {
            walker.step(0.005, &want, ground);
        }
    }
    if matches!(what.as_str(), "sit" | "howl" | "wash") {
        if frames == 1 || what != "sit" {
            walker.seated();
        }
        assert!(walker.sit(true), "{who} does not sit");
        assert!(walker.washes(what == "wash"), "{who} does not wash");
        for _ in 0..if frames == 1 || what != "sit" { 600 } else { 0 } {
            walker.step(0.005, &want, ground);
        }
    }
    if what == "rise" {
        walker.settle();
        for _ in 0..600 {
            walker.step(0.005, &want, ground);
        }
        walker.rest(false);
    }
    // Lying down and getting up take as long as they take.
    let mut takes = if what == "wash" { 6.0 } else if what == "stretch" { 6.4 } else { frames as f32 };
    if frames > 1 && matches!(what.as_str(), "lie" | "rise") {
        let (mut first, to) = (walker.clone(), if lies { 1.0 } else { 0.0 });
        takes = 0.0;
        while first.down() != to {
            first.step(0.01, &want, ground);
            takes += 0.01;
        }
        println!("{who} takes {takes:.1} s");
    }
    if leaps {
        let mut first = walker.clone();
        takes = 0.0;
        while first.leaping().is_some() {
            first.step(0.005, &want, ground);
            takes += 0.005;
        }
        println!("in {takes:.2} s");
    }
    let (w, h) = if frames > 1 && matches!(view.as_str(), "eye" | "face" | "head") { (600, 450) } else if frames > 1 { (430, 400) } else { (1200, 900) };
    let (w, h) = if matches!(what.as_str(), "hops" | "swim") { (960, 540) } else { (w, h) };
    let columns = frames.min(4);
    let rows = frames.div_ceil(columns);
    let mut sheet = image::RgbImage::new((w * columns) as u32, (h * rows) as u32);
    let eyes = eyes();
    let grins = grins();
    let moods = moods();
    for f in 0..frames {
        if !moods.is_empty() {
            let (name, much) = &moods[f % moods.len()];
            let feeling = Feeling::ALL.into_iter().find(|f| format!("{f:?}").to_lowercase() == *name);
            walker.feels(Some(feeling.map_or(Mood::default(), |f| Mood::of(f, *much))));
            let called = walker.utters(feeling.is_none().then_some(name), *much);
            assert!(called || feeling.is_some(), "{who} does not {name}");
            for _ in 0..320 {
                walker.step(0.005, &want, ground);
            }
        }
        if !grins.is_empty() {
            let (grin, gape) = grins[f % grins.len()];
            walker.grins(grin);
            for _ in 0..200 {
                walker.opens(gape);
                walker.step(0.005, &want, ground);
            }
        }
        if !eyes.is_empty() {
            walker.holds_eyes(Some(eyes[f % eyes.len()]));
        }
        // With all of its tail in the picture, if it has one worth the name.
        let nose = plan.bones[5].tail.z;
        let end = plan.bones.iter().map(|b| b.tail.z).fold(f32::MAX, f32::min);
        // Frame the full bull, including the projecting incisors.
        let tailed = hippo_bones || nose - end > 5.0 * plan.hip;
        let long = nose - if tailed { end } else { plan.bones[0].head.z };
        let k = (plan.hip / 0.85).max(long / if tailed { 2.35 } else { 1.75 });
        let mid = if tailed { 0.5 * (nose + end) } else { 0.05 * k };
        let giraffe_fit = (who == "giraffe" && matches!(view.as_str(), "side" | "flat"))
            .then(|| plan.bones[foreplay_fauna::bone::HEAD].head.y);
        let height = giraffe_fit.map_or(0.72 * plan.hip / 0.85, |poll| poll * 0.53);
        let c = walker.at + vec3(0.0, height, mid);
        // It looks up after one that leaps, but keeps the ground in sight.
        let up = walker.pose().joints[0].1.y - walker.at.y - plan.hip;
        let c = if leaps { c + Vec3::Y * 0.6 * up.max(0.0) } else { c };
        // The camera goes round with an animal that turns.
        let turned = Quat::from_rotation_y(walker.yaw);
        let mut camera = match view.as_str() {
            "side" | "flat" if giraffe_fit.is_some() => {
                let poll = giraffe_fit.unwrap();
                if view == "flat" {
                    Camera::new(c + Vec3::X * (9.6 * poll), c, 8.0)
                } else {
                    Camera::new(c + vec3(2.45, 0.15, 0.38) * poll, c, 2.2)
                }
            }
            // From the open side of the ring, and from above.
            "front" if what == "curl" => {
                let side = if plan.seed % 2 == 0 { 1.0 } else { -1.0 };
                let c = c - Vec3::Y * 0.45 * k;
                Camera::new(c + vec3(3.2 * side, 1.7, 0.6) * k, c, 2.3)
            }
            "front" => Camera::new(c + vec3(1.7, 0.35, 3.6) * k, c, 1.9),
            // From so far that nothing is foreshortened, to lay over a photograph.
            "flat" => Camera::new(c + vec3(16.0, 0.0, 0.0) * k, c, 8.0),
            "flatfront" => Camera::new(c + vec3(0.0, 0.0, 16.0) * k, c, 8.0),
            "back" => Camera::new(c + vec3(2.2, 0.7, -3.4) * k, c, 1.9),
            "head" | "face" | "profile" | "chin" => {
                let bone = plan.bones[5];
                let (turn, start) = walker.pose().joints[5];
                let long = bone.head.distance(bone.tail);
                let at = start + turn * (bone.tail - bone.head) * 0.45;
                let from = match view.as_str() {
                    "face" => vec3(0.05, 0.10, 1.0),
                    "profile" => vec3(1.0, 0.0, 0.0),
                    "chin" => vec3(0.70, -0.45, 0.70),
                    // `FROM="1.0 0.2 0.4"`: from anywhere, to lay it beside a photograph.
                    _ if std::env::var_os("FROM").is_some() => {
                        let all: Vec<f32> = std::env::var("FROM").unwrap().split(' ').map(|n| n.parse().expect("FROM is three numbers")).collect();
                        Vec3::from_slice(&all).normalize()
                    }
                    _ => vec3(0.75, 0.10, 0.75),
                };
                let at = if gapes { at + turn * vec3(0.0, -0.45, 0.10) * long } else { at };
                Camera::new(at + from * 4.0 * long, at, 2.9)
            }
            "eye" => {
                // (Not from where the ball looks: that moves in its socket.)
                let (turn, start) = walker.pose().joints[5];
                let ball = &body.eyes[0];
                let at = start + turn * (ball.at - plan.bones[5].head);
                let out = turn * ball.gaze + vec3(0.0, 0.05, 0.25);
                Camera::new(at + out * 26.0 * ball.radius, at, 5.0)
            }
            "top" => Camera::new(c + turned * vec3(1.2, 4.0, 0.2) * k, c, 2.0),
            // The near forepaw or hind paw, from outside and a little ahead.
            "paw" | "hindpaw" => {
                let leg = plan.legs[usize::from(view == "hindpaw") * 2 + usize::from(std::env::var_os("RIGHT").is_some())];
                let bone = plan.bones[leg.foot];
                let (turn, start) = walker.pose().joints[leg.foot];
                let at = start + turn * (bone.tail - bone.head) * 0.45 + Vec3::Y * 0.05 * plan.hip;
                let from = std::env::var("FROM").map_or(vec3(1.0, 0.25, 0.45), |f| {
                    let all: Vec<f32> = f.split(' ').map(|n| n.parse().expect("FROM is three numbers")).collect();
                    Vec3::from_slice(&all)
                });
                Camera::new(at + from * 1.6 * plan.hip, at, 4.2)
            }
            "legs" => Camera::new(
                c + vec3(2.6, -0.2, 0.9) * k,
                c + vec3(0.0, -0.40, 0.0) * k,
                2.2,
            ),
            _ => Camera::new(
                c + turned * vec3(4.2, 0.25, 0.6) * k,
                c,
                if leaps && who == "bullfrog" { 0.85 } else if leaps { 1.35 } else if speed > 5.0 { 1.75 } else { 2.1 },
            ),
        };
        if what == "hops" {
            // A toad is about half a bullfrog.
            let part = if who == "toad" { 0.55 } else { 1.0 };
            let mid = vec3(0.0, 0.09 * part, 0.16 * part + 0.3 * (skip + f) as f32 / 30.0 / slow);
            camera = Camera::new(mid + part * vec3(if part < 1.0 { 1.35 } else { 2.2 }, 0.30, 0.3), mid, 4.8);
        }
        camera.fine = (plan.hip / 0.6).min(1.0);
        if view.starts_with("flat") {
            let zoom = camera.zoom * h as f32 / camera.eye.distance(c);
            println!("flat: {zoom:.2} pixels a metre, middle at {:.4} {:.4}", c.y, c.z);
        }
        // `drawn`: as its body was drawn, before any walker bends it.
        let mut pose = eft.as_ref().map_or_else(|| walker.pose(), |e| e.pose());
        // `bat fold`: from spread to shut.
        if what == "fold" {
            pose = foreplay_fauna::herp::wing::folded(&plan, if frames > 1 { f as f32 / (frames - 1) as f32 } else { 1.0 });
        }
        if what == "drawn" {
            pose.effort = Effort::default();
            for (j, (id, b)) in pose.joints.iter_mut().zip(plan.bones.iter().enumerate()) {
                println!("bone {id}: {:.1} degrees, moved {:.3}", j.0.to_axis_angle().1.to_degrees(), j.1 - walker.at - b.head);
                *j = (Quat::IDENTITY, walker.at + b.head);
            }
        }
        let pic = {
            let shape = layer(
                &body,
                bones.as_ref(),
                inside.as_ref(),
                depth == "muscles",
                &pose,
            );
            let middle = walker.at + Vec3::Y * 0.6 * camera.fine;
            // The bare skull has empty sockets. The eye camera still uses
            // the living eye's position to frame the orbit.
            let visible = if hippo_bones || (horse && depth == "bones") {
                bones.as_ref().unwrap_or(&body)
            } else {
                &body
            };
            draw(
                &shape,
                visible,
                &eye,
                (&pose, middle),
                &camera,
                (w, h),
                &ground,
            )
        };
        develop(&pic, &mut sheet, (f % columns * w, f / columns * h), (w, h));
        if let Some(eft) = &mut eft {
            for _ in 0..8 {
                eft.step(1.0 / 240.0 / slow, vec3(0.0, walker.at.y, 40.0), false);
            }
            walker.at = eft.hips();
        } else if what == "hops" {
            for _ in 0..8 {
                walker.step(1.0 / 240.0 / slow, &want, ground);
            }
        } else if what == "start" || what == "stop" || what == "spin" {
            for _ in 0..30 {
                walker.step(0.004 * pace, &want, ground);
            }
        } else if leaps {
            for _ in 0..50 {
                walker.step(takes / (frames - 1).max(1) as f32 / 50.0, &want, ground);
            }
        } else if speed > 0.0 {
            let t = walker.stride() / speed / frames as f32;
            for _ in 0..100 {
                walker.step(t / 100.0, &want, ground);
            }
        } else {
            for _ in 0..100 {
                walker.step(takes / frames.max(2) as f32 / 90.0, &want, ground);
            }
        }
    }
    sheet.save(out).expect("the picture could not be saved");
}
