//! What hockey teams wear over their clothes, as models: helmets and gloves, and what a
//! goalie has: leg pads, catching glove, blocker, mask with its cage and the wide stick.
//! The game draws them; `examples/sports_stills.rs` photographs the same shapes.
//!
//! Goalie gear lies in the axes of [`foreplay_motion::goalie::Gear`]: X across, Y up, Z out of
//! its face, so that a puck bounces off what one sees. Helmet and mask lie round the middle of
//! the head, Z ahead, as in [`super::skis`].
use super::DynDraw;
use super::people::GamePerson;
use super::skis::{Head, square, tube};
use super::sports;
use super::things::{Build, Stuff, noise, rough};
use crate::mesh::Mesh;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_drape::trim::normals;
use foreplay_motion::goalie::{BLOCKER, GLOVE, Gear, PAD, PADDLE};
use foreplay_motion::hockey::Stick;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

const fn solid(rough: f32, coat: f32) -> Stuff {
    Stuff::Solid { rough, coat }
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn soft(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A point of a box with round corners, seen along its length: each side has as many points.
fn corner(a: f32, round: f32) -> (f32, f32) {
    let k = (a.cos().abs().powf(round) + a.sin().abs().powf(round)).powf(-1.0 / round);
    (a.cos() * k, a.sin() * k)
}

/// One of our teams: its name, and its colours as in [`foreplay_people::closet`], linear.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Team {
    pub name: &'static str,
    pub main: [f32; 3],
    pub second: [f32; 3],
    /// Pants, and the leather of the gloves.
    pub dark: [f32; 3],
}

pub const FOXES: Team = Team { name: "Harbour Foxes", main: [0.950, 0.240, 0.004], second: [0.900, 0.700, 0.015], dark: [0.170, 0.040, 0.530] };
pub const HERONS: Team = Team { name: "Fernbank Herons", main: [0.013, 0.530, 0.580], second: [0.860, 0.006, 0.250], dark: [0.018, 0.170, 0.620] };

/// Who plays for them on the island's ice, and their numbers: the skaters of both, centre
/// first, and then the goalies.
pub const LINES: [(&str, Team, u8); 8] = [
    ("Viggo", FOXES, 9),
    ("Ingrid", FOXES, 17),
    ("Tomas", FOXES, 4),
    ("Elke", HERONS, 88),
    ("Idris", HERONS, 21),
    ("Solveig", HERONS, 6),
    ("Amina", FOXES, 31),
    ("Henrik", HERONS, 30),
];
/// Of [`LINES`], the ones who skate.
pub const OUT: usize = 6;
/// The number of the player, who joins the first team.
pub const GUEST: u8 = 10;

/// What `name` of [`LINES`] wears in a match, and its colours: above, below and shoes.
#[must_use]
pub fn uniform(name: &str) -> Option<(String, [[f32; 3]; 3])> {
    let i = LINES.iter().position(|l| l.0 == name)?;
    let (_, team, number) = LINES[i];
    Some((team.outfit(number, i >= OUT), team.colours()))
}

/// Builds with only every so many rows and columns of a shape, for a game.
struct Coarser<'a, B>(&'a mut B, usize);

impl<B: Build> Build for Coarser<'_, B> {
    fn add(&mut self, at: &[Vec3], normals: &[Vec3], colours: &[Vec3], tris: &[[u32; 3]], stuff: Stuff) {
        self.0.add(at, normals, colours, tris, stuff);
    }

    fn painted(&mut self, rows: usize, cols: usize, round: bool, all: &[(Vec3, Vec3)], stuff: Stuff) {
        // The first two and the last two rows shut a tube.
        let keep = |n: usize, ends: usize| -> Vec<usize> { (0..n).filter(|i| n < 16 || *i < ends || *i + ends >= n || i % self.1 == 0).collect() };
        let (r, c) = (keep(rows, 2), keep(cols, if round { 0 } else { 1 }));
        let few: Vec<_> = r.iter().flat_map(|r| c.iter().map(move |c| all[r * cols + c])).collect();
        self.0.painted(r.len(), c.len(), round, &few, stuff);
    }
}

/// Everything of a team that somebody has on in the game besides their clothes.
pub struct Worn {
    team: Team,
    sizes: Sizes,
    head: Arc<Mesh>,
    /// Of a goalie: pad left and right, catching glove, blocker.
    shields: Vec<Arc<Mesh>>,
    /// Hair as it hung last, and the same under the helmet.
    pressed: Option<[Arc<Mesh>; 2]>,
}

impl Worn {
    /// For `one`, who is so big.
    #[must_use]
    pub fn new(one: &GamePerson, size: f32, team: Team, goalie: bool) -> Self {
        let sizes = Sizes::of(one);
        let (main, second) = (Vec3::from(team.main), Vec3::from(team.second));
        let made = |every: usize, f: &dyn Fn(&mut Coarser<'_, Mesh>)| {
            let mut m = Mesh::default();
            f(&mut Coarser(&mut m, every));
            Arc::new(m)
        };
        // Stripes on a helmet need their points.
        let head = made(1, &|s| if goalie { mask(s, &sizes.head, main, second) } else { helmet(s, &sizes.head, main, second) });
        let shields = if goalie { vec![made(3, &|s| leg_pad(s, 1.0, size, &team)), made(3, &|s| leg_pad(s, -1.0, size, &team)), made(3, &|s| catcher(s, size, &team)), made(3, &|s| blocker(s, size, &team))] } else { vec![] };
        Self { team, sizes, head, shields, pressed: None }
    }

    #[must_use]
    pub fn goalie(&self) -> bool {
        !self.shields.is_empty()
    }

    /// The gloves on the hands of `skin`, before its clothes; the hand in a catching glove
    /// draws back.
    pub fn gloves(&self, one: &GamePerson, skin: &mut [[f32; 3]]) -> Mesh {
        let mut m = Mesh::default();
        self.sizes.gloves(&mut m, skin, one.person.triangles(), [!self.goalie(), true], &self.team);
        if self.goalie() {
            self.sizes.hide_hand(skin, true);
        }
        m
    }

    /// The helmet or mask on a skull whose joint is `at` in the world, with the `hair` under it.
    pub fn on_head(&mut self, hair: &mut DynDraw, at: Vec3, turn: Quat) -> DynDraw {
        match &self.pressed {
            Some([was, flat]) if Arc::ptr_eq(was, &hair.mesh) => hair.mesh = flat.clone(),
            _ => {
                let was = hair.mesh.clone();
                self.sizes.press_hair(hair, at, turn);
                self.pressed = Some([was, hair.mesh.clone()]);
            }
        }
        DynDraw { skin: None, mesh: self.head.clone(), model: Mat4::from_rotation_translation(turn, at + turn * self.sizes.middle) }
    }

    /// Pads, glove and blocker where the puck bounces off them.
    pub fn shields<'a>(&'a self, gear: &'a [Gear], world: Mat4) -> impl Iterator<Item = DynDraw> + 'a {
        self.shields.iter().zip(gear).map(move |(m, g)| DynDraw { skin: None, mesh: m.clone(), model: world * Mat4::from_rotation_translation(g.turn, g.at) })
    }

    /// Their stick, of size `size`.
    pub fn stick(&self, s: &mut impl Build, size: f32) {
        if self.goalie() { stick(s, size, 1, &self.team) } else { sports::stick(s, size, 1) }
    }
}

impl Team {
    /// What to paint on until the clothes hang.
    #[must_use]
    pub const fn colours(&self) -> [[f32; 3]; 3] {
        [self.main, self.dark, [0.020, 0.021, 0.024]]
    }

    /// What one of them wears, for [`foreplay_people::tailored::Outfit::parse`]. A goalie's
    /// jersey is wider, for what is under it.
    #[must_use]
    pub fn outfit(&self, number: u8, goalie: bool) -> String {
        let c = |c: [f32; 3]| format!("{} {} {}", c[0], c[1], c[2]);
        let room = if goalie { "; room=0.5" } else { "" };
        let (main, second, dark) = (c(self.main), c(self.second), c(self.dark));
        format!("hockey socks (colour={main}; second={second}), hockey pants (colour={dark}), hockey jersey (colour={main}; second={second}; number={number}{room}), hockey skates (colour=0.020 0.021 0.024)")
    }
}

/// What has to fit somebody: their head, and their hands.
#[derive(Clone, Debug)]
pub struct Sizes {
    pub head: Head,
    /// The middle of the head from the skull's joint, at rest.
    pub middle: Vec3,
    /// Triangles of the skin that are in the gloves, by hand.
    hands: [Vec<[u32; 3]>; 2],
    /// How far a glove stands off each point of the skin, and how dark it is there.
    padded: Vec<Vec2>,
    /// How far beyond the wrist each point is at rest.
    far: Vec<f32>,
}

impl Sizes {
    #[must_use]
    pub fn of(one: &GamePerson) -> Self {
        let (head, middle) = Head::of(one);
        let (a, body) = (&one.person.anatomy, &one.person.body);
        let own: Vec<bool> = body
            .bones
            .iter()
            .map(|b| {
                let n = a.bone_name(b[0] as usize).unwrap_or("");
                ["finger", "metacarpal", "carpal", "hand"].iter().any(|h| n.starts_with(h))
            })
            .collect();
        // At rest the arms point sideways, palms down.
        let rest: Vec<Vec3> = body.rest_positions.iter().map(|p| Vec3::from(*p)).collect();
        let wrist = rest.iter().zip(&own).filter(|(_, h)| **h).map(|(p, _)| p.x.abs()).fold(f32::INFINITY, f32::min);
        let out = normals(&rest, one.person.triangles());
        let cuff = wrist - 0.060;
        let padded = rest
            .iter()
            .zip(&out)
            .map(|(p, n)| {
                let far = p.x.abs() - wrist;
                let back = soft(-0.1, 0.7, n.y);
                // Rolls of foam on the back of the hand and the fingers, thin leather in the palm.
                let roll = (far / 0.027).rem_euclid(1.0);
                let seam = (1.0 - (roll - 0.5).abs() * 2.0).clamp(0.0, 1.0).powf(0.35);
                let foam = mix(0.0030, 0.0065 + 0.0095 * seam, back);
                let open = soft(0.030, -0.010, far);
                let more = mix(foam, 0.017 + 0.006 * back * seam, open);
                Vec2::new(more, mix(1.0, 0.45 + 0.55 * seam, back))
            })
            .collect();
        let hands = [1.0f32, -1.0].map(|side| one.person.triangles().iter().filter(|t| t.iter().all(|i| rest[*i as usize].x * side > cuff)).copied().collect());
        let far = rest.iter().map(|p| p.x.abs() - wrist).collect();
        Self { head, middle, hands, padded, far }
    }

    /// A hand inside a mitt is not seen: it draws back into the wrist.
    pub fn hide_hand(&self, skin: &mut [[f32; 3]], left: bool) {
        let mut ids: Vec<u32> = self.hands[usize::from(!left)].iter().flatten().copied().filter(|i| self.far[*i as usize] > 0.0).collect();
        ids.sort_unstable();
        ids.dedup();
        let wrist: Vec<Vec3> = ids.iter().filter(|i| self.far[**i as usize] < 0.02).map(|i| skin[*i as usize].into()).collect();
        let wrist = wrist.iter().sum::<Vec3>() / wrist.len().max(1) as f32;
        for i in ids {
            let p = &mut skin[i as usize];
            *p = Vec3::from(*p).lerp(wrist, (self.far[i as usize] / 0.012).min(1.0) * 0.97).to_array();
        }
    }

    /// Hair lies flat under a helmet; `hair` hangs on a skull whose joint is `at`, turned by `turn`.
    pub fn press_hair(&self, hair: &mut DynDraw, at: Vec3, turn: Quat) {
        let mid = at + turn * self.middle;
        let back = hair.model.inverse();
        for q in &mut Arc::make_mut(&mut hair.mesh).vertices {
            let p = turn.inverse() * (hair.model.transform_point3(q.pos.into()) - mid);
            let way = p.normalize_or(Vec3::Y);
            // What hangs out below the rim stays free.
            if way.y > -0.45 {
                let most = self.head.shell(way, 0.002).length();
                if p.length() > most {
                    q.pos = back.transform_point3(mid + turn * (way * most)).to_array();
                }
            }
        }
    }

    /// Gloves over the hands of `skin` as they are now; `which` of left and right.
    pub fn gloves(&self, s: &mut impl Build, skin: &[[f32; 3]], tris: &[[u32; 3]], which: [bool; 2], t: &Team) {
        let at: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
        let out = normals(&at, tris);
        let (main, dark) = (Vec3::from(t.main), Vec3::from(t.dark) * 0.35);
        for (tris, _) in self.hands.iter().zip(which).filter(|h| h.1) {
            let mut ids = vec![u32::MAX; at.len()];
            let (mut p, mut c) = (vec![], vec![]);
            let tris: Vec<[u32; 3]> = tris
                .iter()
                .map(|t| {
                    t.map(|i| {
                        let id = &mut ids[i as usize];
                        if *id == u32::MAX {
                            *id = p.len() as u32;
                            let by = self.padded[i as usize];
                            p.push(at[i as usize] + out[i as usize] * by.x);
                            let foam = soft(0.0045, 0.0090, by.x);
                            c.push(dark.lerp(main, foam) * mix(0.55, 1.0, by.y));
                        }
                        *id
                    })
                })
                .collect();
            let n = normals(&p, &tris);
            s.add(&p, &n, &c, &tris, solid(0.62, 0.5));
        }
    }
}

/// A helmet over `h`, with ear guards and holes that let air through.
pub fn helmet(s: &mut impl Build, h: &Head, c: Vec3, trim: Vec3) {
    let (rows, cols) = (64, 160);
    let angle = |i: usize| (i as f32 / cols as f32 * 2.0 - 1.0) * PI;
    // Level over the brow, down round the ears, up at the neck.
    let brow = ((h.eyes[0] + 0.046) / h.front).atan();
    let rim = |a: f32| {
        let a = a.abs();
        mix(mix(brow, -0.52, soft(0.95, 1.30, a)), -0.30, soft(1.85, 2.4, a))
    };
    let way = |u: f32, a: f32| {
        let up = mix(rim(a), PI / 2.0, u);
        v(a.sin() * up.cos(), up.sin(), a.cos() * up.cos())
    };
    let all: Vec<_> = (0..rows * cols)
        .map(|i| {
            let (u, a) = ((i / cols) as f32 / (rows - 1) as f32, angle(i % cols));
            let w = way(u, a);
            // The front half slides into the back one.
            let step = soft(-0.02, 0.015, w.z + 0.10);
            // A raised ridge from front to back, and one round the brow.
            let ridge = soft(0.34, 0.26, w.x.abs()) * soft(0.25, 0.5, w.y);
            let hole = |x: f32, z: f32, wide: f32, long: f32| soft(1.0, 0.72, (((w.x.abs() - x) / wide).powi(2) + ((w.z - z) / long).powi(2)).sqrt()) * f32::from(u8::from(w.y > 0.25));
            let holes = hole(0.12, 0.62, 0.05, 0.13).max(hole(0.46, 0.48, 0.05, 0.14)).max(hole(0.12, -0.55, 0.05, 0.13)).max(hole(0.46, -0.42, 0.05, 0.15));
            let edge = (1.0 - soft(0.0, 0.05, u)).powi(2);
            let p = h.shell(w, 0.025 + 0.004 * step + 0.0045 * ridge - 0.010 * holes - 0.008 * edge);
            let c = c.lerp(trim, soft(0.30, 0.31, w.x.abs()) * soft(0.36, 0.35, w.x.abs()) * soft(0.25, 0.3, w.y));
            (p, c.lerp(v(0.014, 0.014, 0.016), holes.max(edge)) * (0.94 + 0.10 * noise(p * 40.0)))
        })
        .collect();
    s.painted(rows, cols, true, &all, solid(0.20, 1.0));
    let inside: Vec<_> = (0..8 * cols)
        .map(|i| {
            let (u, a) = ((i / cols) as f32 / 7.0, angle(i % cols));
            (h.shell(way(0.10 * u, a), mix(0.017, 0.003, soft(0.0, 0.4, u))), v(0.03, 0.03, 0.035))
        })
        .rev()
        .collect();
    s.painted(8, cols, true, &inside, solid(0.95, 0.2));
    // The strap under the chin.
    let band: Vec<Vec3> = (0..=40)
        .map(|k| {
            let b = (k as f32 / 20.0 - 1.0) * 1.62;
            let w = v(b.sin(), -b.cos().max(-0.2) * 0.92 - 0.28, 0.36 * b.cos() + 0.10).normalize();
            h.shell(w, 0.004 + 0.012 * soft(1.2, 1.6, b.abs()))
        })
        .collect();
    s.pipe(&band, 0.0035, v(0.03, 0.03, 0.034), solid(0.8, 0.3));
}

/// A goalie's mask over `h`: a shell round the whole head, open in front behind a cage of steel.
pub fn mask(s: &mut impl Build, h: &Head, c: Vec3, trim: Vec3) {
    // Seen from the middle of the head the face lies a little below level.
    let (ahead, up) = (v(0.0, -0.20, 1.0).normalize(), v(0.0, 1.0, 0.20).normalize());
    let way = |off: f32, a: f32| ahead * off.cos() + (Vec3::X * a.sin() + up * a.cos()) * off.sin();
    // How wide the window is, at an angle from the brow.
    let window = |a: f32| {
        let (x, y) = (a.sin().abs(), a.cos());
        let tall = if y > 0.0 { 0.56 } else { 0.60 };
        ((x / 0.66).powf(2.6) + (y.abs() / tall).powf(2.6)).powf(-1.0 / 2.6)
    };
    let last = |a: f32| mix(mix(1.16, 1.95, soft(-0.96, -0.80, a.cos())), PI, soft(-0.72, -0.45, a.cos()));
    let shell = |w: Vec3, more: f32| {
        // Room for the chin, which juts out in the shell as well.
        let chin = soft(0.35, 0.95, -w.y) * soft(-0.1, 0.5, w.z);
        h.shell(w, more + 0.020 * chin)
    };
    let (rows, cols) = (70, 144);
    let all: Vec<_> = (0..rows * cols)
        .map(|i| {
            let (u, a) = ((i / cols) as f32 / (rows - 1) as f32, (i % cols) as f32 / cols as f32 * TAU);
            let w = way(mix(window(a), last(a), u), a);
            let edge = (1.0 - soft(0.0, 0.05, u)).powi(2).max((1.0 - soft(0.0, 0.04, 1.0 - u)).powi(2));
            let crown = soft(0.30, 0.20, w.x.abs()) * soft(0.35, 0.6, w.y);
            let hole = soft(1.0, 0.7, (((w.x.abs() - 0.34) / 0.05).powi(2) + ((w.z - 0.42) / 0.14).powi(2)).sqrt()) * f32::from(u8::from(w.y > 0.4));
            let p = shell(w, 0.031 + 0.004 * crown - 0.010 * hole - 0.007 * edge);
            // Feathers of the second colour, swept back from the window.
            let sweep = (w.y * 2.6 - 2.2 * u + 0.35 * (w.x.abs() * 7.0).sin()).rem_euclid(1.0);
            let wing = soft(0.40, 0.44, sweep) * soft(0.86, 0.82, sweep) * soft(0.04, 0.12, u) * soft(0.80, 0.55, u);
            let c = c.lerp(trim, wing);
            (p, c.lerp(v(0.012, 0.012, 0.014), hole.max(0.85 * edge)))
        })
        .collect();
    s.painted(rows, cols, true, &all, solid(0.16, 1.0));
    let inside: Vec<_> = (0..8 * cols)
        .map(|i| {
            let (u, a) = ((i / cols) as f32 / 7.0, (i % cols) as f32 / cols as f32 * TAU);
            (shell(way(mix(window(a), last(a), 0.12 * u), a), mix(0.023, 0.010, soft(0.0, 0.5, u))), v(0.03, 0.03, 0.035))
        })
        .rev()
        .collect();
    s.painted(8, cols, true, &inside, solid(0.95, 0.2));
    // The plate behind, down to the neck.
    let (rows, cols) = (16, 60);
    for (more, dark) in [(0.026, false), (0.012, true)] {
        let mut plate: Vec<_> = (0..rows * cols)
            .map(|i| {
                let (u, b) = ((i / cols) as f32 / (rows - 1) as f32, (i % cols) as f32 / (cols - 1) as f32 * 2.0 - 1.0);
                let low = 2.42 + 0.30 * b.abs().powi(3);
                let w = way(mix(low, PI, u), PI + 1.25 * b);
                (shell(w, more), if dark { v(0.03, 0.03, 0.035) } else { c.lerp(trim, soft(0.30, 0.34, u) * soft(0.50, 0.46, u)) })
            })
            .collect();
        if dark {
            plate.reverse();
        }
        s.painted(rows, cols, false, &plate, solid(if dark { 0.95 } else { 0.16 }, 1.0));
    }
    // The cage: bars across the window, apart where the eyes look through.
    let steel = Stuff::Metal { rough: 0.22 };
    let grey = v(0.62, 0.63, 0.65);
    let bar = |s: &mut _, from: Vec2, to: Vec2| {
        let line: Vec<Vec3> = (0..=16)
            .map(|k| {
                let q = from.lerp(to, k as f32 / 16.0);
                let (off, a) = (q.length(), q.x.atan2(q.y));
                let out = 1.0 - (off / window(a)).powi(4).min(1.0);
                shell(way(off, a), 0.027 + 0.018 * out)
            })
            .collect();
        Build::pipe(s, &line, 0.0021, grey, steel);
    };
    // Where a line ends at the window's edge.
    let reach = |q: Vec2, way: Vec2| {
        let mut far = 0.0;
        while far < 1.2 {
            let p = q + way * far;
            if p.length() > window(p.x.atan2(p.y)) {
                break;
            }
            far += 0.01;
        }
        q + way * far
    };
    for y in [0.34f32, 0.04, -0.13, -0.29, -0.44] {
        let q = Vec2::new(0.0, y);
        bar(s, reach(q, Vec2::NEG_X), reach(q, Vec2::X));
    }
    for x in [-0.42f32, -0.21, 0.0, 0.21, 0.42] {
        let q = Vec2::new(x, 0.0);
        bar(s, Vec2::new(x, 0.04), reach(q, Vec2::NEG_Y));
        if x != 0.0 {
            bar(s, Vec2::new(x, 0.34), reach(q, Vec2::Y));
        }
    }
    for x in [-0.36f32, 0.36] {
        bar(s, Vec2::new(x, 0.04), Vec2::new(x * 1.12, 0.34));
    }
}

/// A leg pad: a tall board that bends over the boot, with a roll at each edge. `side` is 1 for
/// the left leg.
pub fn leg_pad(s: &mut impl Build, side: f32, size: f32, t: &Team) {
    let half = PAD * size;
    let (white, main, second) = (v(0.68, 0.68, 0.65), Vec3::from(t.main), Vec3::from(t.second));
    tube(s, 220, 240, solid(0.42, 0.7), |u, a| {
        let y = mix(-half.y, half.y, u);
        let (q, r) = (y / half.y, |x: f32| x.clamp(0.0, 1.0));
        // Round at the top, narrower over the boot.
        let ends = (1.0 - r((q.abs() - 0.86) / 0.14).powf(2.4)).max(0.0).powf(0.42);
        let wide = half.x * mix(0.90, 1.0, soft(-1.0, -0.55, q)) * mix(1.0, 0.93, soft(0.3, 1.0, q)) * mix(0.62, 1.0, ends);
        let deep = half.z * mix(0.25, 1.0, ends);
        let (x, z) = corner(a, 6.0);
        // The boot break and the knee break are creases across the face.
        let crease = |at: f32| (-((q - at) / 0.018).powi(2)).exp();
        let creases = crease(-0.52).max(crease(0.34)).max(0.7 * crease(0.50));
        let face = soft(0.2, 0.9, z);
        let roll = soft(0.70, 0.80, x.abs()) * face;
        let gutter = (-((x.abs() - 0.70) / 0.03).powi(2)).exp() * face;
        let out = z * deep + (0.007 * roll - 0.005 * gutter - 0.007 * creases * face) * size;
        // Forward over the instep.
        let bend = 0.190 * size * r((-0.26 - q) / 0.74).powf(1.15);
        let p = v(x * wide, y, out + bend);
        // Paint: a wing across the shin, the roll on the outside, two bands over the knee.
        let slant = q + 0.32 * x * side;
        let band = |lo: f32, hi: f32| soft(lo - 0.006, lo + 0.006, slant) * soft(hi + 0.006, hi - 0.006, slant);
        let mut c = white;
        c = c.lerp(main, band(-0.40, 0.10));
        c = c.lerp(second, band(0.14, 0.22));
        c = c.lerp(main, band(0.62, 1.40));
        c = c.lerp(second, soft(0.74, 0.78, x * side) * face);
        let back = soft(0.1, -0.3, z);
        c = c.lerp(v(0.035, 0.036, 0.040), back.max(0.8 * gutter.max(creases * face)));
        // Black marks where pucks have hit.
        let mark = soft(0.80, 0.90, noise(p * v(26.0, 60.0, 1.0) + side)) * face;
        (p, c.lerp(v(0.06, 0.06, 0.06), 0.45 * mark) * (0.93 + 0.12 * noise(p * 90.0)))
    });
    // Straps round the calf.
    for y in [-0.26f32, -0.06, 0.12] {
        let line: Vec<Vec3> = (0..=20)
            .map(|k| {
                let b = (k as f32 / 10.0 - 1.0) * 1.45;
                v(b.sin() * 0.085, y * half.y / 0.42, -half.z - 0.115 * b.cos().max(0.0)) * v(size, 1.0, size)
            })
            .collect();
        s.pipe(&line, 0.0055, v(0.03, 0.03, 0.034), solid(0.85, 0.2));
    }
}

/// The catching glove, open: a cup of leather with a laced pocket between thumb and fingers, for
/// the left hand.
pub fn catcher(s: &mut impl Build, size: f32, t: &Team) {
    let (main, second) = (Vec3::from(t.main), Vec3::from(t.second));
    let tan = v(0.21, 0.105, 0.045);
    let half = GLOVE * size;
    // `r` from the middle of the palm to the rim, `a` round it, 0 to the finger tips.
    let place = |r: f32, a: f32| {
        // Wide between thumb and finger tips, flat at the cuff.
        let pocket = soft(-0.2, 0.8, (a + 0.75).cos());
        let reach = mix(0.86, 1.06, pocket);
        let (x, y) = (a.sin() * half.x * reach, a.cos() * half.y * if a.cos() < 0.0 { 0.74 } else { reach * 0.96 });
        let cup = r.powf(2.2);
        // The thumb and the fingers come forward round the pocket.
        let curl = mix(0.045, 0.085, soft(0.0, 1.0, a.sin().abs()));
        v(x * r, y * r, (-0.034 + curl * cup - 0.020 * pocket * (1.0 - r * r)) * size)
    };
    let (rows, cols) = (40, 120);
    let web = |r: f32, a: f32| soft(0.42, 0.50, r) * soft(0.70, 0.62, ((a + 0.75 + PI).rem_euclid(TAU) - PI).abs()) * soft(0.95, 0.90, r);
    let front: Vec<_> = (0..rows * (cols + 1))
        .map(|i| {
            let (r, a) = ((i / (cols + 1)) as f32 / (rows - 1) as f32, (i % (cols + 1)) as f32 / cols as f32 * TAU);
            let p = place(r, a);
            // Laces in the pocket: two ways across.
            let net = |k: f32| ((p.x + k * p.y) / (0.021 * size)).rem_euclid(1.0) - 0.5;
            let lace = soft(0.20, 0.12, net(1.0).abs()).max(soft(0.20, 0.12, net(-1.0).abs()));
            let leather = tan * (0.75 + 0.45 * noise(p * 70.0)) * mix(0.6, 1.0, soft(0.0, 0.5, r + 0.2 * rough(p * 30.0)));
            let c = leather.lerp(v(0.015, 0.014, 0.014).lerp(v(0.55, 0.52, 0.46), lace), web(r, a));
            (p + Vec3::Z * 0.0016 * lace * web(r, a), c.lerp(main, soft(0.90, 0.93, r)))
        })
        .collect();
    s.painted(rows, cols + 1, false, &front, solid(0.6, 0.5));
    // The back: padded, in the team's colours.
    let back: Vec<_> = (0..rows * (cols + 1))
        .map(|i| {
            let (r, a) = (1.0 - (i / (cols + 1)) as f32 / (rows - 1) as f32, (i % (cols + 1)) as f32 / cols as f32 * TAU);
            let p = place(r, a);
            let thick = 0.030 * size * (1.0 - r.powi(6)).max(0.0).sqrt();
            let out = v(a.sin(), a.cos(), 0.0) * 0.007 * size * (r * PI).sin();
            let p = p + out - Vec3::Z * thick;
            let lane = ((p.x * 0.8 + p.y) / (0.085 * size)).rem_euclid(1.0);
            (p, main.lerp(second, soft(0.60, 0.63, lane) * soft(0.92, 0.89, lane)) * (0.9 + 0.15 * noise(p * 90.0)))
        })
        .collect();
    s.painted(rows, cols + 1, false, &back, solid(0.45, 0.7));
    // The cuff over the wrist.
    tube(s, 30, 64, solid(0.45, 0.7), |u, a| {
        let y = mix(-0.055, -0.205, u) * size;
        let shut = (1.0 - (2.0 * u - 1.0).abs().powi(10)).max(0.0).sqrt();
        let (x, z) = (square(a.sin(), 0.5), square(a.cos(), 0.5));
        let p = v(x * mix(0.078, 0.098, u) * size * mix(0.8, 1.0, shut), y, (-0.040 + z * 0.034 * mix(0.6, 1.0, shut)) * size);
        let edge = soft(0.80, 0.84, u);
        (p, main.lerp(second, edge) * (0.9 + 0.15 * noise(p * 90.0)))
    });
}

/// The board on the back of the stick hand and along the forearm; its top is at the elbow.
pub fn blocker(s: &mut impl Build, size: f32, t: &Team) {
    let half = BLOCKER * size;
    let (white, main, second) = (v(0.68, 0.68, 0.65), Vec3::from(t.main), Vec3::from(t.second));
    tube(s, 130, 200, solid(0.42, 0.7), |u, a| {
        let q = 2.0 * u - 1.0;
        let ends = (1.0 - ((q.abs() - 0.88) / 0.12).max(0.0).powf(2.4)).max(0.0).powf(0.42);
        let (x, z) = corner(a, 6.0);
        // The end over the fingers turns out, to steer pucks to the corner.
        let bend = 0.035 * size * ((-0.45 - q) / 0.55).max(0.0).powi(2);
        let p = v(x * half.x * mix(0.7, 1.0, ends), q * half.y, z * half.z * mix(0.3, 1.0, ends) + bend);
        let face = soft(0.2, 0.9, z);
        let slant = q + 0.25 * x;
        let band = |lo: f32, hi: f32| soft(lo - 0.010, lo + 0.010, slant) * soft(hi + 0.010, hi - 0.010, slant);
        let c = white.lerp(main, band(-0.45, 0.30)).lerp(second, band(0.36, 0.52));
        let c = c.lerp(v(0.035, 0.036, 0.040), soft(0.1, -0.3, z));
        let mark = soft(0.80, 0.90, noise(p * v(26.0, 60.0, 1.0) + 3.0)) * face;
        (p, c.lerp(v(0.06, 0.06, 0.06), 0.45 * mark) * (0.93 + 0.12 * noise(p * 90.0)))
    });
}

/// A goalie's stick, in the axes of [`Stick::frame`]: the lower part of the shaft is a wide
/// paddle, up to the hand.
pub fn stick(s: &mut impl Build, size: f32, low: usize, t: &Team) {
    sports::stick(s, size, low);
    let (long, wood, main) = (PADDLE * size, v(0.42, 0.25, 0.115), Vec3::from(t.main));
    tube(s, 60, 44, solid(0.45, 0.6), |u, a| {
        let y = mix(0.030, long, u);
        let up = soft(1.0, 0.90, u);
        let wide = mix(0.016, 0.045, up) * mix(0.72, 1.0, soft(0.0, 0.06, u));
        let (x, z) = (square(a.cos(), 0.4), square(a.sin(), 0.4));
        let p = v(x * 0.0125, y, z * wide - 0.010 * up);
        let band = soft(0.42, 0.43, u) * soft(0.80, 0.79, u);
        let grain = 0.72 + 0.35 * noise(v(p.x * 260.0, y * 7.0, p.z * 200.0));
        (p, (wood * grain).lerp(main, band * (1.0 - 0.5 * soft(0.55, 0.8, noise(p * 60.0)))))
    });
    // The blade stands higher than a skater's.
    let toe = v(0.0, Stick::LIE, (1.0 - Stick::LIE * Stick::LIE).sqrt());
    let over = v(0.0, toe.z, -toe.y);
    let forehand = if low == 1 { 1.0 } else { -1.0 };
    tube(s, 70, 36, solid(0.75, 0.35), |u, a| {
        let along = mix(-0.012, 2.0 * Stick::HALF + 0.060, u);
        let end = (1.0 - ((u - 0.90) / 0.10).max(0.0).powi(2)).max(0.05).sqrt();
        let (x, y) = (square(a.cos(), 0.45), square(a.sin(), 0.45));
        let curve = forehand * 0.034 * soft(0.25, 1.15, u) * 1.6;
        let p = v(curve + x * 0.0080, 0.0, 0.0) + toe * along + over * (0.045 + 0.043 * y * end);
        let snow = soft(0.55, 0.8, noise(p * 70.0) + 0.2 * (1.0 - y));
        (p, v(0.60, 0.60, 0.57).lerp(v(0.30, 0.31, 0.33), 0.5 * snow) * (0.85 + 0.25 * noise(p * 240.0)))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Mesh;

    fn size(f: impl Fn(&mut Mesh)) -> (Vec3, Vec3) {
        let mut m = Mesh::default();
        f(&mut m);
        assert!(m.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|x| x.is_finite())));
        let p = m.vertices.iter().map(|v| Vec3::from(v.pos));
        p.fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| (a.min(p), b.max(p)))
    }

    /// A puck bounces off [`foreplay_motion::goalie::Gear`]: what one sees is as big.
    #[test]
    fn gear_is_as_big_as_what_stops_the_puck() {
        for (half, (lo, hi)) in [(PAD, size(|m| leg_pad(m, 1.0, 1.0, &FOXES))), (GLOVE, size(|m| catcher(m, 1.0, &FOXES))), (BLOCKER, size(|m| blocker(m, 1.0, &FOXES)))] {
            for (seen, meant) in [(hi.x - lo.x, 2.0 * half.x), (hi.y - lo.y, 2.0 * half.y)] {
                assert!((seen / meant - 1.0).abs() < 0.12, "{lo} {hi} for {half}");
            }
        }
    }

    #[test]
    fn teams_dress_from_the_closet() {
        for t in [FOXES, HERONS] {
            let worn = foreplay_people::tailored::Outfit::parse(&t.outfit(31, true)).unwrap();
            assert_eq!(worn.pieces().len(), 4, "{}", t.name);
        }
    }

    #[test]
    fn helmet_and_mask_are_round_the_head() {
        let h = Head { side: 0.078, top: 0.11, front: 0.10, back: 0.10, eyes: [-0.012, 0.075] };
        for (lo, hi) in [size(|m| helmet(m, &h, Vec3::ONE, Vec3::ONE)), size(|m| mask(m, &h, Vec3::ONE, Vec3::ONE))] {
            assert!(hi.y > h.top && hi.x > h.side && lo.z < -h.back, "{lo} {hi}");
            assert!((hi - lo).max_element() < 0.36, "{lo} {hi}");
        }
    }
}
