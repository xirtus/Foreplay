//! A California condor turning on rising air, in millimetres. In its own frame
//! it looks along +z and its left is +x. The plan of the wings, the white
//! under them and the head are measured from photographs (iNaturalist, CC0 and
//! CC BY; nothing of them is in here but the measures).

use crate::down::{BARB, fluff};
use crate::hummingbird_inside::{BONE, SOFT, look};
use crate::macaw::{hash, noise as spots, quilt, tube};
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{FUR, corner, hair, sheet, smooth};
use bevy_math::{Mat3, Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::Feather3;
use foreplay_fauna::condor::*;
use foreplay_fauna::shape::{both, flow, nets, noise, slope};
use foreplay_fauna::toucan::trail;
use foreplay_fauna::wing::Wing;
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 2;
const HORN: u16 = 3;
const FACE: u16 = 4;
const LEG: u16 = 5;
const CLAW: u16 = 6;
const HIDE: u16 = 7;
const EYE: u16 = 8;
const PLUME: u16 = 64;

/// Head: where it is, and how it is turned. In its own frame it looks along
/// X with its crown at Y; the eyes lie at nothing.
struct Head {
    at: Vec3,
    turn: Quat,
}

pub struct Condor {
    pub tris: Vec<Tri>,
    feathers: Vec<Feather3>,
    head: Head,
    /// Where it hangs in the air, and how it leans into its turn.
    turn: Quat,
}

impl Condor {
    /// `open` shows it without its coat: 1 to the muscles, 2 with its left side
    /// opened to the organs.
    pub fn new(cell: f32, turn: Quat, open: u8, rng: &mut Rng) -> Self {
        let body = trunk();
        let mut tris = Vec::new();
        if open == 0 {
            sheet(&mut tris, HIDE, 160, 260, |u, v| {
                let (a, r) = (1.0 + v * 640.0, u * TAU - PI);
                let n = body.out(a, r);
                let bare = smooth(1.12, 0.95, crop(a, r));
                let full = 9.0 * smooth(1.2, 0.2, crop(a, r));
                let mut c = corner(body.at(a, r) + n * full, n, BLACK);
                c.colour = BLACK.lerp(vec3(0.52, 0.135, 0.120), bare);
                c.uv = vec2(a, r * 90.0);
                c
            });
        }
        let mut kept: Vec<Feather3> = Vec::new();
        for mut f in dress(&body) {
            if open > 0 && f.kind != TAIL {
                continue;
            }
            let tint = 0.8 + 0.5 * hash(f.seed as f32 * 0.37 % 97.0, 5.0);
            if matches!(f.kind, DOWNY | RUFF) {
                let many = if f.kind == RUFF { 26 } else { 44 };
                fluff(
                    &mut tris,
                    &f,
                    &body,
                    16.0,
                    many,
                    |v, _| BLACK * tint * (0.7 + 0.7 * v),
                    rng,
                );
                f.rise[0] -= 0.4;
            }
            let rows = (f.vane.long / 9.0).clamp(7.0, 44.0) as usize;
            let mut grid = Vec::with_capacity((rows + 1) * 9);
            f.grid(&body, 8, rows, |p, uv| {
                grid.push(Corner {
                    p,
                    n: Vec3::ZERO,
                    colour: Vec3::ZERO,
                    uv,
                });
            });
            quilt(&mut tris, grid, 8, rows, PLUME + kept.len() as u16);
            kept.push(f);
        }
        for side in [1.0f32, -1.0] {
            let w = Wing { arm: &ARMS, side };
            leg(&mut tris, side);
            if open == 2 && side > 0.0 {
                continue;
            }
            if open == 0 {
                sheet(&mut tris, HIDE, 120, 260, |u, v| {
                    let x = -36.0 + 1010.0 * v;
                    let s = (2.0 * u - 1.0) * 236.0 * (1.0 - 0.4 * v);
                    let mut c = corner(w.skin(x, s), w.out(x, s), BLACK);
                    if s < 0.0 {
                        c.colour = BLACK.lerp(WHITE * 0.8, lining(x, -s));
                    }
                    c.uv = vec2(x, s);
                    c
                });
            }
            for laid in wing(side) {
                if open > 0 && !laid.quill {
                    continue;
                }
                let rows = (laid.feather.vane.long / 8.0).clamp(7.0, 60.0) as usize;
                let grid = laid
                    .grid(&w, 8, rows)
                    .into_iter()
                    .map(|(p, uv)| Corner {
                        p,
                        n: Vec3::ZERO,
                        colour: Vec3::ZERO,
                        uv,
                    })
                    .collect();
                let mut f = laid.feather;
                f.root = laid.root;
                quilt(&mut tris, grid, 8, rows, PLUME + kept.len() as u16);
                kept.push(f);
            }
        }
        println!("{} feathers", kept.len());
        let head = Head {
            at: NAPE,
            // The body leans into the turn; the head stays nearly level.
            turn: {
                let ahead = (turn * Vec3::Z).with_y(-0.16);
                let x = (turn.inverse() * ahead)
                    .normalize()
                    .lerp(Vec3::Z, 0.25)
                    .normalize();
                let up = Vec3::Y.lerp(turn.inverse() * Vec3::Y, 0.85);
                let y = (up - x * up.dot(x)).normalize();
                Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)))
            },
        };
        // Opened, its neck runs straight on into the skull.
        let head = if open == 0 {
            head
        } else {
            Head {
                at: vec3(0.0, 23.0, 98.0),
                turn: Quat::from_mat3(&Mat3::from_cols(Vec3::Z, Vec3::Y, Vec3::NEG_X)),
            }
        };
        if open == 0 {
            skull(&mut tris, &head, cell, rng);
        } else {
            let put = |q: Vec3| head.at + head.turn * q;
            crate::condor_inside::build(&mut tris, &body, put, open == 2);
            bill(&mut tris, &head, cell);
        }
        for t in &mut tris {
            for c in &mut t.c {
                c.p = turn * c.p;
                c.n = turn * c.n;
                if t.kind >= PLUME {
                    c.colour = turn * c.colour;
                }
            }
        }
        Self {
            tris,
            feathers: kept,
            head,
            turn,
        }
    }

    /// A place of the head in the world.
    pub fn face(&self, q: Vec3) -> Vec3 {
        self.turn * (self.head.at + self.head.turn * q)
    }

    /// A place of the left wing in the world.
    pub fn wing(&self, x: f32, s: f32) -> Vec3 {
        self.turn
            * Wing {
                arm: &ARMS,
                side: 1.0,
            }
            .skin(x, s)
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let make = |colour: Vec3, through: Vec3, rough: f32, gloss: f32, n: Vec3| {
            Some(Matter {
                colour,
                through,
                rough,
                gloss,
                n,
                film: Vec2::ZERO,
            })
        };
        if kind >= PLUME {
            let f = &self.feathers[usize::from(kind - PLUME)];
            let b = f.look(c.uv.x, c.uv.y, fine)?;
            let own = hash(f.seed as f32 * 0.37 % 97.0, 5.0);
            let mut colour = dye(f, b.u, c.uv.x, own);
            if b.shaft > 0.0 && matches!(f.kind, HAND | ARM | TAIL) {
                colour = colour.lerp(vec3(0.15, 0.125, 0.10), 0.55 * (1.0 - 0.8 * b.u));
            }
            colour *= b.shade;
            let along = c.n.cross(c.colour).normalize_or(Vec3::Y);
            let n = (c.n + c.colour * b.lean.x + along * b.lean.y).normalize();
            let (rough, gloss) = match f.kind {
                RUFF => (0.36, 0.045),
                DOWNY => (0.55, 0.025),
                LINING => (0.60, 0.020),
                _ => (0.42, 0.036),
            };
            return make(colour, colour * 0.55, rough, gloss, n);
        }
        let q = self.head.turn.inverse() * (self.turn.inverse() * c.p - self.head.at);
        let near = smooth(0.9, 0.15, fine);
        match kind {
            BONE..=SOFT => {
                let (colour, rough, gloss, n) = look(kind, c);
                make(colour, Vec3::ZERO, rough, gloss, n)
            }
            BARB => make(c.colour, c.colour * 0.5, 0.45, 0.030, c.n),
            FUR => make(c.colour, c.colour * 0.3, 0.45, 0.03, c.n),
            HIDE => make(c.colour, c.colour * 0.1, 0.6, 0.03, c.n),
            FACE | SKIN => {
                // Pores and small creases.
                let bump = flow(q * 1.5) * 0.22 + flow(q * vec3(3.4, 5.2, 5.2)) * 0.16;
                let scurf = smooth(0.42, 0.85, noise(q * 0.9) + 0.4 * noise(q * 2.7));
                let colour = c.colour.lerp(vec3(0.62, 0.50, 0.44), 0.28 * scurf * near);
                make(
                    colour,
                    colour * vec3(0.30, 0.12, 0.08),
                    0.50,
                    0.034,
                    (c.n + self.turn * (self.head.turn * bump) * near).normalize(),
                )
            }
            HORN => {
                let line = noise(vec3(q.x * 0.12, q.y * 0.9, q.z * 0.5));
                let worn = noise(q * 0.35);
                let colour = vec3(0.20, 0.185, 0.175)
                    .lerp(
                        vec3(0.50, 0.44, 0.36),
                        smooth(70.0, 92.0, q.x - 0.4 * q.y - 8.0),
                    )
                    .lerp(vec3(0.070, 0.068, 0.072), smooth(-0.1, 0.8, worn) * 0.6)
                    * (1.0 + 0.14 * line);
                make(
                    colour,
                    colour * 0.08,
                    0.34 + 0.08 * worn,
                    0.045,
                    (c.n + self.turn * (self.head.turn * flow(q * vec3(0.4, 1.6, 1.0))) * 0.07)
                        .normalize(),
                )
            }
            LEG => {
                let plate = (c.uv.y / 6.5).fract();
                let seam = smooth(0.0, 0.16, plate) * smooth(1.0, 0.84, plate);
                let bead = spots(vec2(c.uv.x * 20.0, c.uv.y * 0.5));
                let skin = vec3(0.50, 0.41, 0.335) * (0.9 + 0.2 * bead);
                make(
                    (skin * 0.45).lerp(skin, seam),
                    Vec3::ZERO,
                    0.55,
                    0.03,
                    (c.n + Vec3::splat(0.1 * bead)).normalize(),
                )
            }
            CLAW => make(vec3(0.035, 0.031, 0.029), Vec3::ZERO, 0.35, 0.045, c.n),
            _ => {
                let m = both(q) - LOOK;
                let to = vec3(0.30, 0.03, 0.95).normalize();
                let a = m.normalize_or(to).dot(to).clamp(-1.0, 1.0).acos();
                let ray = noise(m.normalize_or(to) * 16.0);
                let red = vec3(0.25, 0.022, 0.013) * (1.0 + 0.4 * ray);
                let colour = red
                    .lerp(vec3(0.62, 0.13, 0.035), smooth(0.62, 0.50, a) * 0.5)
                    .lerp(Vec3::splat(0.004), smooth(0.47, 0.44, a))
                    .lerp(vec3(0.030, 0.012, 0.010), smooth(0.98, 1.08, a));
                make(colour, Vec3::ZERO, 0.05, 0.042, c.n)
            }
        }
    }
}

fn skull(tris: &mut Vec<Tri>, head: &Head, cell: f32, rng: &mut Rng) {
    let put =
        |q: Vec3, n: Vec3, colour: Vec3| corner(head.at + head.turn * q, head.turn * n, colour);
    let skin = nets(
        vec3(-112.0, -92.0, -52.0),
        vec3(80.0, 46.0, 52.0),
        cell,
        &face,
    );
    let own: Vec<Corner> = skin
        .p
        .iter()
        .map(|&q| {
            let n = slope(&face, q, cell * 0.8);
            put(
                q,
                n,
                blush(q).lerp(vec3(0.030, 0.018, 0.018), 0.8 * brow(q)),
            )
        })
        .collect();
    for t in &skin.tris {
        tris.push(Tri {
            c: t.map(|i| own[i]),
            kind: FACE,
        });
        let q = skin.p[t[0]];
        // Black bristles on the brow, thin fuzz elsewhere.
        let many = 0.40 * brow(q) + 0.004;
        if q.x > -80.0 && rng.next() < many * (cell / 0.7).powi(2) {
            let n = skin.n[t[0]];
            let way = (vec3(-0.8, 0.1, 0.0) + n * 0.7 + flow(q * 0.3) * 0.35).normalize();
            let long = (3.0 + 4.0 * rng.next()) * (0.55 + 0.45 * brow(q));
            hair(
                tris,
                own[t[0]].p,
                head.turn * way * long,
                head.turn * -n * long * 0.25,
                0.10,
                [vec3(0.010, 0.009, 0.009); 2],
                rng,
            );
        }
    }
    bill(tris, head, cell);
}

/// The horn of the bill, and the eyes.
fn bill(tris: &mut Vec<Tri>, head: &Head, cell: f32) {
    let put =
        |q: Vec3, n: Vec3, colour: Vec3| corner(head.at + head.turn * q, head.turn * n, colour);
    let skin = nets(
        vec3(38.0, -50.0, -24.0),
        vec3(104.0, 18.0, 24.0),
        cell,
        &horn,
    );
    for t in &skin.tris {
        let c = t.map(|i| put(skin.p[i], slope(&horn, skin.p[i], cell * 0.8), Vec3::ONE));
        tris.push(Tri { c, kind: HORN });
    }
    for side in [1.0f32, -1.0] {
        let at = LOOK * vec3(1.0, 1.0, side);
        sheet(tris, EYE, 80, 60, |u, v| {
            let d = vec3(
                (u * TAU).cos() * (v * PI).sin(),
                (v * PI).cos(),
                (u * TAU).sin() * (v * PI).sin(),
            );
            put(at + d * BALL, d, Vec3::ONE)
        });
    }
}

/// A leg drawn in under the tail, its toes together.
fn leg(tris: &mut Vec<Tri>, side: f32) {
    let hock = vec3(46.0 * side, -84.0, -410.0);
    let foot = vec3(35.0 * side, -66.0, -520.0);
    tube(
        tris,
        LEG,
        &[
            vec3(52.0 * side, -58.0, -360.0),
            hock,
            hock.lerp(foot, 0.5) - Vec3::Y * 2.0,
            foot,
        ],
        |t| 13.0 - 3.5 * (t * PI).sin(),
        36,
        90,
    );
    for (turn, long) in [(-0.30f32, 82.0f32), (0.0, 108.0), (0.30, 84.0), (2.5, 40.0)] {
        let way = vec3(turn.sin() * 0.7, 0.10, -turn.cos()).normalize();
        let line: Vec<Vec3> = (0..=8)
            .map(|i| {
                let t = i as f32 / 8.0;
                foot + way * long * t - Vec3::Y * (26.0 * t * t - 9.0 * (t * PI).sin())
            })
            .collect();
        tube(
            tris,
            LEG,
            &line,
            |t| (8.2 - 2.6 * t) * (1.0 + 0.10 * (t * 3.0 * TAU).cos()),
            28,
            90,
        );
        let end = line[8];
        let to = (line[8] - line[7]).normalize();
        let claw: Vec<Vec3> = (0..=8)
            .map(|i| {
                let t = i as f32 / 8.0;
                trail(&[[0.0, 0.0], [10.0, -1.0], [18.0, -6.0], [23.0, -14.0]], t)
            })
            .map(|p| end - to * 3.0 + to * p.x + Vec3::Y * p.y)
            .collect();
        tube(
            tris,
            CLAW,
            &claw,
            |t| 4.6 * (1.0 - t).powf(0.8) + 0.4,
            18,
            30,
        );
    }
}
