// SPDX-License-Identifier: MPL-2.0
//! Quicksand: a spring between the dunes, and a camel that went in too far.
//!
//! The way to read it: firm sand is matt and has ripples, quick sand is smooth and shines. Whoever
//! keeps going crosses a narrow place; whoever stops goes down to the waist, and sinks deeper the more
//! they fight. Lying back and stirring the legs slowly brings them up; then they can scull to firm
//! ground, or call their own camel, which throws the rope and pulls. Planks carry. Things dropped in
//! sink as heavy as they are. In the lee of a dune beside it lies a dry pit, where nothing floats.
//!
//! The forces are those of [`super::quick`], the surface is [`super::soak`]'s.

use super::super::render::{Desert, fill, fill_part, Eye, Guest, Looks, Mood, NAMIB, Pass, Realm, Sky, THING_LAYOUT, THINGS, ThingVertex, Things, kind};
use super::super::{Tread, Wader, turn_to};
use super::dust::{self, Dust};
use super::grit::Cloud;
use super::ground::{Land, Marks};
use super::mount::{Stable, chest};
use super::quick::{STANDS, Block, Effort, Mire, Mired, Plunge, thick};
use super::soak::{PICTURE, Skin, Soak, Stir};
use super::{FIELD, Mill, faces, tempest, tube, wind};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_fauna::{Head, Intent, Plan, Walker, bone};
use foreplay_motion::buried::{Act, gone_ahead, seconds as act_seconds};
use foreplay_motion::mired::{HIPS, Work};
use foreplay_persona::robe::puppet::Puppet;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// The fine square: cells, side of one.
const FINE: (usize, f32) = (512, 0.03);
/// Moments of the body that a puppet of this game has after its walk: how somebody lies who rests,
/// from belly to back; rounds of thrashing, stirring and hauling; getting up from belly and back.
pub const REST: [f32; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];
pub const LOOPS: [(Work, &[f32], usize); 3] = [(Work::Thrash, &[0.0], 6), (Work::Wriggle, &[0.5, 1.0], 5), (Work::Haul, &[-1.0, -0.5], 6)];
pub const RISES: usize = 9;
/// Length of the rope, metres.
const ROPE: f32 = 8.5;
/// How high a camel's belly is over its soles, metres.
const BELLY: f32 = 1.06;
const NODES: usize = 26;
const SKY: Sky = Sky { up: 0.44, around: 2.55, dust: 0.7 };

/// Everything drawn with its own numbers in the shaders.
const LAND: &str = include_str!("mire_land.wgsl");
const COVER: &str = include_str!("mire_cover.wgsl");
const FIRST: &str = include_str!("mire_first.wgsl");
const COLOUR: &str = include_str!("mire_colour.wgsl");
const LEVEL: &str = include_str!("mire_level.wgsl");
const LAST: &str = include_str!("mire_last.wgsl");

/// What the player wants.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wish {
    /// To the right and ahead, as seen, each -1 to 1.
    pub go: [f32; 2],
    pub run: bool,
    pub alone: bool,
}

/// How the player gets about.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
enum Way {
    Afoot,
    In(Mired),
    /// Getting up, from the back or the belly: seconds, where the hips lay.
    Up { sits: bool, t: f32, from: [f32; 2] },
}

/// What lies or stands about and may sink.
#[derive(Clone, Copy, Debug)]
struct Load {
    what: Thing,
    body: Block,
    /// Height of its underside while it falls, and its speed.
    air: Option<(f32, f32)>,
    /// In dry sand: how it goes in.
    plunge: Option<Plunge>,
    seed: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thing {
    Crate,
    Stone,
    Plank,
}

/// Where the rope is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rope {
    /// On the saddle of the camel that stands by.
    Coiled,
    /// On its way to the player, 0 to 1.
    Thrown(f32),
    Held,
    /// Round the camel that is stuck.
    Tied,
}

/// The camel that went in.
#[derive(Clone, Debug)]
struct Stuck {
    walker: Walker,
    plan: Plan,
    at: [f32; 2],
    facing: f32,
    /// How deep its feet are, how firmly they are held, and its speed along the rope and up.
    down: f32,
    set: f32,
    speed: [f32; 2],
    /// Seconds in its round of rest and struggle; how hard it fights now.
    t: f32,
    fights: f32,
    free: bool,
    pitch: f32,
}

/// How it stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Going,
    /// The camel stands on firm ground.
    Won,
}

#[derive(Debug)]
pub struct Quagmire {
    pub desert: Desert,
    pub who: Wader,
    pub state: State,
    pub seconds: f32,
    pub soak: Soak,
    /// The dry pit: middle and radius.
    pub pit: ([f32; 2], f32),
    pub rope: Rope,
    way: Way,
    land: Land,
    marks: Marks,
    skin: Skin,
    picture: wgpu::Texture,
    puppet: Puppet,
    legs: f32,
    stable: Stable,
    helper: (Walker, Plan),
    stuck: Stuck,
    line: Vec<(Vec3, Vec3)>,
    tension: f32,
    loads: Vec<Load>,
    pub grit: Cloud,
    dust: Vec<Dust>,
    green: Green,
    /// Seconds that the surface is behind, and what has pushed into it since.
    later: (f32, Vec<Stir>),
    /// Mud on the walker, corner by corner, and on the two camels.
    mud: [Vec<f32>; 3],
    /// How far each moment of a round shows against rest, and which round.
    busy: f32,
    round: Work,
    thrash: f32,
    beat: f32,
    goes: f32,
    yaw: f32,
    lift: f32,
    pub turn: f32,
    /// Where the camera turns to while the game plays by itself.
    view: f32,
    pub tilt: f32,
    pub far: f32,
    near: f32,
    look: Vec3,
    time: f32,
    frame: u32,
    boil: f32,
    auto: (u32, f32),
}

fn soft(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hyp(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// The spring's place in the dunes that a mill starts from; the same for the game and for the mill.
pub fn place(mill: &mut Mill) -> Soak {
    let s = Soak::site(&mill.dunes, [420.0, 420.0]);
    mill.hold(s);
    s
}

/// Green things by the water, with pipelines of their own since they never change.
#[derive(Debug)]
struct Green {
    pipes: [wgpu::RenderPipeline; 3],
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    count: u32,
}

impl Guest for Green {
    fn scene(&self, pass: &mut wgpu::RenderPass<'_>) {
        self.all(pass, 0);
    }
    fn shadow(&self, pass: &mut wgpu::RenderPass<'_>, dome: bool) {
        self.all(pass, if dome { 2 } else { 1 });
    }
}

impl Green {
    fn new(device: &wgpu::Device, desert: &Desert, t: &Things) -> Self {
        use wgpu::util::DeviceExt;
        let of = |vs, fs, p| desert.pipeline(device, THINGS, vs, fs, &[THING_LAYOUT], p);
        let buffer = |bytes: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("green"), contents: bytes, usage });
        Self {
            pipes: [of("vs_things", Some("fs_things"), Pass::Scene), of("vs_sun", None, Pass::Sun), of("vs_dome", None, Pass::Dome)],
            vertices: buffer(bytemuck::cast_slice(&t.vertices), wgpu::BufferUsages::VERTEX),
            indices: buffer(bytemuck::cast_slice(&t.indices), wgpu::BufferUsages::INDEX),
            count: t.indices.len() as u32,
        }
    }

    fn all(&self, pass: &mut wgpu::RenderPass<'_>, k: usize) {
        pass.set_pipeline(&self.pipes[k]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.count, 0, 0..1);
    }
}

/// Rushes in tufts where the ground is damp and firm.
fn rushes(soak: &Soak, land: &impl Fn([f32; 2]) -> f32) -> Things {
    let mut t = Things::default();
    let c = |k: u32, q: u32| {
        let mut v = k.wrapping_mul(0x9e37_79b9) ^ q.wrapping_mul(0x85eb_ca6b);
        v = (v ^ (v >> 15)).wrapping_mul(0x2c1b_3c6d);
        v = (v ^ (v >> 12)).wrapping_mul(0x297a_2d39);
        (v ^ (v >> 15)) as f32 / u32::MAX as f32
    };
    let mut tufts = 0;
    for k in 0..900u32 {
        // they stand in clumps
        let home = k / 9;
        let (a, r) = (c(home, 1) * TAU, 4.6 + 8.0 * c(home, 2));
        let p = [soak.mid[0] + a.cos() * r + 1.5 * (c(k, 3) - 0.5), soak.mid[1] + a.sin() * r + 1.5 * (c(k, 4) - 0.5)];
        let over = soak.large(p).0 + soak.fine(p);
        if !(0.0..0.34).contains(&over) || soak.quick(p) > 0.22 || c(home, 5) > 0.72 || tufts > 210 {
            continue;
        }
        tufts += 1;
        let tall = 0.45 + 0.65 * c(home, 6) * (0.6 + 0.4 * c(k, 7));
        let foot = Vec3::new(p[0], land(p) - 0.02, p[1]);
        for b in 0..34u32 {
            let q = |n: u32| c(k * 64 + b, 20 + n);
            let (a, lean) = (q(0) * TAU, 0.10 + 0.55 * q(1) * q(1));
            let out = Vec3::new(a.cos(), 0.0, a.sin());
            let side = Vec3::new(-a.sin(), 0.0, a.cos());
            let long = tall * (0.55 + 0.6 * q(2));
            let root = foot + out * 0.07 * q(3);
            let wide = 0.0022 + 0.0016 * q(4);
            let dead = q(5) > 0.72;
            let color = if dead { [0.34, 0.25, 0.11] } else { [0.060 + 0.05 * q(6), 0.105 + 0.05 * q(6), 0.022] };
            let base = t.vertices.len() as u32;
            for j in 0..=5u32 {
                let u = j as f32 / 5.0;
                // it bends over under its own weight and to the wind
                let at = root + Vec3::Y * long * u * (1.0 - 0.25 * lean * u) + (out * lean + Vec3::X * 0.10) * long * u * u;
                let thin = wide * (1.0 - 0.85 * u);
                let brown = if u > 0.85 { 0.6 } else { 0.0 };
                let col = [0, 1, 2].map(|n| (color[n] * (0.55 + 0.6 * u)) * (1.0 - brown) + [0.30, 0.20, 0.09][n] * brown);
                for s in [-1.0, 1.0] {
                    t.vertices.push(ThingVertex { pos: (at + side * thin * s).to_array(), normal: (out * 0.8 + side * s * 0.6 + Vec3::Y * 0.2).normalize().to_array(), uv: [s * 0.01, u * long], color: [col[0], col[1], col[2], 0.05 * u * u], kind: [kind::CLOTH, 8.0, q(7), 0.0] });
                }
                if j < 5 {
                    let i = base + j * 2;
                    t.indices.extend([i, i + 1, i + 2, i + 2, i + 1, i + 3]);
                }
            }
        }
    }
    t
}

impl Quagmire {
    /// `mill` must have been through [`place`], which gave `soak`. `legs` came with the puppet.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target: wgpu::TextureFormat, samples: u32, ripples: &super::Ripples, puppet: Puppet, legs: f32, stable: Stable, mill: &Mill, soak: Soak) -> Self {
        let picture = |n: usize| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("spring"),
                size: wgpu::Extent3d { width: n as u32, height: n as u32, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let still = picture(PICTURE.0);
        fill(queue, &still, &soak.picture());
        let live = picture(FINE.0);
        let pit = Self::pit(&mill.dunes, &soak);
        let numbers = {
            use wgpu::util::DeviceExt;
            let n: [f32; 8] = [soak.mid[0], soak.mid[1], PICTURE.1, soak.level, pit.0[0], pit.0[1], pit.1, 0.0];
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("spring"), contents: bytemuck::cast_slice(&n), usage: wgpu::BufferUsages::UNIFORM })
        };
        let views = [still.create_view(&Default::default()), live.create_view(&Default::default())];
        let realm = Realm { land: LAND, cover: COVER, first: FIRST, colour: COLOUR, level: LEVEL, last: LAST, numbers: &numbers, pictures: [&views[0], &views[1]] };
        let mut desert = Desert::in_realm(device, queue, target, samples, FIELD.0, FINE.0, ripples, &Things::default(), Vec3::ZERO, 8.0, Some(&realm));
        desert.set_sky(queue, &SKY);
        let land = Land::new(mill.dunes.clone(), mill.still());
        desert.set_dunes(queue, &land.now, [0.0; 2], wind());
        let ground = |p: [f32; 2]| land.height(p) + soak.fine(p);
        let on = |a: f32, r: f32| [soak.mid[0] + a.cos() * r, soak.mid[1] + a.sin() * r];
        // the camel is stuck where it is deepest, the other one stands on firm sand nearest to it
        let quickest = |lo: f32, hi: f32| (0..4000).map(|k| on(k as f32 * 2.399, lo + (hi - lo) * (k as f32 / 4000.0))).max_by(|a, b| soak.around(*a).total_cmp(&soak.around(*b))).unwrap_or(soak.mid);
        let bogged = quickest(4.0, 8.5);
        let from_mid = |p: [f32; 2]| (p[1] - soak.mid[1]).atan2(p[0] - soak.mid[0]);
        let a0 = from_mid(bogged);
        let bank = (0..2000).map(|k| on(a0 + (k % 40) as f32 * 0.03 - 0.6, 7.0 + (k / 40) as f32 * 0.14)).filter(|p| soak.quick(*p) < 0.02 && soak.around(*p) < 0.03).min_by(|a, b| hyp(*a, bogged).total_cmp(&hyp(*b, bogged))).unwrap_or(on(a0, 13.0));
        let bank = [bank[0] + a0.cos() * 3.4 - a0.sin() * 1.5, bank[1] + a0.sin() * 3.4 + a0.cos() * 1.5];
        let start = [on(a0 - 0.62, 13.5), on(a0 - 0.75, 13.5)].into_iter().min_by(|a, b| soak.around(*a).total_cmp(&soak.around(*b))).unwrap_or(bank);
        let mut who = Wader::new(start);
        who.facing = (bogged[1] - start[1]).atan2(bogged[0] - start[0]);
        let mount = |k: usize, at: [f32; 2], facing: f32| {
            let plan = stable.mounts[k % stable.mounts.len()].plan();
            (Walker::new(&plan, Vec3::new(at[0], ground(at), at[1]), FRAC_PI_2 - facing), plan)
        };
        let helper = mount(1, bank, a0);
        let (walker, plan) = mount(2, bogged, a0 + 0.35);
        let stuck = Stuck { walker, plan, at: bogged, facing: a0 + 0.35, down: BELLY + 0.22, set: 0.95, speed: [0.0; 2], t: 0.0, fights: 0.0, free: false, pitch: 0.0 };
        let g = |p: [f32; 2]| ground(p);
        let green = Green::new(device, &desert, &rushes(&soak, &g));
        let mut loads = Vec::new();
        let mut put = |what: Thing, at: [f32; 2], facing: f32, seed: f32| {
            let mut l = Load::new(what, at, facing, seed);
            if soak.mire(at, 0.0).deep > 0.3 && what != Thing::Plank {
                // it has been in for a while
                for _ in 0..1500 {
                    l.body.step(soak.mire(at, 0.0), (0.0, [0.0; 2]), 1.0 / 60.0);
                }
                l.body.down[0] += 0.05;
                l.body.down[1] -= 0.03;
            }
            loads.push(l);
        };
        let (s, c) = a0.sin_cos();
        put(Thing::Crate, [bogged[0] - s * 2.9 - c * 0.7, bogged[1] + c * 2.9 - s * 0.7], 0.7, 0.21);
        put(Thing::Crate, [bogged[0] - s * 1.2 - c * 2.7, bogged[1] + c * 1.2 - s * 2.7], 2.0, 0.63);
        let by = [start[0] + 0.4, start[1] + 1.0];
        put(Thing::Plank, by, who.facing + 0.5, 0.4);
        let line = vec![(Vec3::ZERO, Vec3::ZERO); NODES];
        let mut g = Self {
            desert,
            state: State::Going,
            seconds: 0.0,
            soak,
            pit,
            rope: Rope::Coiled,
            way: Way::Afoot,
            marks: Marks::new(FINE.0, FINE.1),
            skin: Skin::new(FINE.0, FINE.1),
            picture: live,
            legs,
            helper,
            stuck,
            line,
            tension: 0.0,
            loads,
            grit: Cloud::default(),
            dust: Vec::new(),
            green,
            later: Default::default(),
            mud: Default::default(),
            busy: 0.0,
            round: Work::Wriggle,
            thrash: 0.0,
            beat: 0.0,
            goes: 0.0,
            yaw: faces(who.facing),
            lift: 0.0,
            turn: who.facing,
            view: who.facing,
            tilt: 0.26,
            far: 5.2,
            near: 1.0,
            look: Vec3::ZERO,
            time: 0.0,
            frame: 0,
            boil: 0.0,
            auto: (0, 0.0),
            land,
            puppet,
            stable,
            who,
        };
        g.marks.follow(g.who.at, 0.0);
        g.skin.follow(g.marks.corner, &g.soak);
        g.look = g.stand();
        g
    }

    /// A loose bed behind a crest, near the spring.
    fn pit(d: &super::super::Dunes, soak: &Soak) -> ([f32; 2], f32) {
        let mut best = (f32::MIN, soak.mid);
        for k in 0..600 {
            let (a, r) = (k as f32 * 2.399, 26.0 + (k % 25) as f32 * 1.4);
            let p = [soak.mid[0] + a.cos() * r, soak.mid[1] + a.sin() * r];
            let e = 1.5;
            let slope = (d.smooth_height(p[0] + e, p[1]) - d.smooth_height(p[0] - e, p[1])).hypot(d.smooth_height(p[0], p[1] + e) - d.smooth_height(p[0], p[1] - e)) / (2.0 * e);
            let score = d.bed(p[0], p[1]).loose - 4.0 * (slope - 0.10).max(0.0) - 0.01 * r;
            if score > best.0 {
                best = (score, p);
            }
        }
        (best.1, 2.4)
    }

    /// The next state of the dunes has come: glide there within `seconds`.
    pub fn arrive(&mut self, queue: &wgpu::Queue, sand: &[f32], still: Vec<f32>, slid: &[f32], looks: &Looks, seconds: f32) {
        if self.land.arrive(sand, still, slid, seconds) {
            self.land.show(&self.desert, queue, looks);
        }
    }

    /// Height of the water, where there is any.
    fn water(&self, p: [f32; 2]) -> f32 {
        if self.soak.large(p).1 > 0.4 { self.soak.level } else { f32::MIN }
    }

    /// Height of the ground without tracks.
    fn bare(&self, p: [f32; 2]) -> f32 {
        self.land.height(p) + self.soak.fine(p)
    }

    fn top(&self, p: [f32; 2]) -> f32 {
        self.bare(p) + self.marks.height(p) + self.skin.height(p)
    }

    /// The ground as it takes a weight.
    fn mire(&self, p: [f32; 2]) -> Mire {
        let r = hyp(p, self.pit.0) / self.pit.1;
        if r < 1.3 {
            return Mire { top: self.bare(p), deep: 3.2 * soft((1.25 - r) / 0.5), wet: false, holds: 1.35e4 };
        }
        let mut m = self.soak.mire(p, self.bare(p));
        // where water stands, the surface is the water's
        m.top = m.top.max(self.water(p) - 0.02);
        m
    }

    /// A plank under this point: which, and the height of its top.
    fn plank(&self, p: [f32; 2]) -> Option<(usize, f32)> {
        self.loads.iter().enumerate().filter(|(_, l)| l.what == Thing::Plank && l.air.is_none()).find_map(|(k, l)| {
            let q = l.from(p);
            let h = l.body.half;
            (q[0].abs() < h.x + 0.05 && q[1].abs() < h.z + 0.10).then(|| (k, self.bare(l.body.at) - l.body.middle() + 2.0 * h.y))
        })
    }

    /// Where the feet or, for who lies, the middle of the body is.
    fn stand(&self) -> Vec3 {
        let p = self.who.at;
        let y = match &self.way {
            Way::In(m) => self.mire(p).top - m.down.min(HIPS * self.legs) * soft(1.0 - m.lie.abs()),
            _ => self.plank(p).map_or_else(|| self.top(p), |k| k.1),
        };
        Vec3::new(p[0], y + self.lift, p[1])
    }

    /// Sticks round the dry pit, put there by somebody who knew.
    fn show_sticks(&self, t: &mut Things) {
        for k in 0..7 {
            let q = |n: f32| ((k as f32 * 7.13 + n) * 12.9898).sin();
            let a = (k as f32 + 0.35 * q(1.0)) / 7.0 * TAU;
            let r = self.pit.1 + 0.75 + 0.2 * q(2.0);
            let p = [self.pit.0[0] + r * a.cos(), self.pit.0[1] + r * a.sin()];
            let foot = Vec3::new(p[0], self.top(p) - 0.12, p[1]);
            let lean = Vec3::new(0.16 * q(3.0), 1.0, 0.16 * q(4.0)) * (0.95 + 0.25 * q(5.0));
            let bend = Vec3::new(q(6.0), 0.0, q(7.0)) * 0.05;
            let line: Vec<Vec3> = (0..7).map(|i| { let u = i as f32 / 6.0; foot + lean * u + bend * (u * PI).sin() }).collect();
            tube(t, &line, Vec3::ZERO, 0.014 + 0.004 * q(8.0), false, kind::WOOD);
        }
    }

    /// Metres to the camel that is stuck and its direction against the camera, radians.
    pub fn goal(&self) -> (f32, f32) {
        let d = [self.stuck.at[0] - self.who.at[0], self.stuck.at[1] - self.who.at[1]];
        (d[0].hypot(d[1]), turn_to(self.turn, d[1].atan2(d[0])))
    }

    /// How deep they are, how they lie, how firmly the legs are held, strength, and 1 if it is dry:
    /// nothing if they are not in it.
    pub fn sunk(&self) -> Option<[f32; 5]> {
        match &self.way {
            Way::In(m) => Some([m.down, m.lie, m.grip(), m.strength, f32::from(u8::from(!self.mire(m.at).wet))]),
            _ => None,
        }
    }

    /// How far the camel is: depth of its feet, grip on its legs, 1 if it is out.
    pub fn camel(&self) -> [f32; 3] {
        [self.stuck.down, self.stuck.set, f32::from(u8::from(self.stuck.free))]
    }

    /// Puts the player somewhere else, on their feet.
    pub fn stand_at(&mut self, at: [f32; 2], facing: f32) {
        self.who = Wader::new(at);
        self.who.facing = facing;
        self.way = Way::Afoot;
        self.turn = facing;
        self.yaw = faces(facing);
        self.marks.follow(at, 0.0);
        self.skin.follow(self.marks.corner, &self.soak);
        self.look = self.stand();
        self.lift = 0.0;
    }

    /// How deep the middle of each load is, metres.
    pub fn loads_down(&self) -> Vec<f32> {
        self.loads.iter().map(|l| l.body.middle()).collect()
    }

    /// How far the game that plays by itself has come.
    pub fn stage(&self) -> u32 {
        self.auto.0
    }

    /// Pull in the rope, N.
    pub fn tension(&self) -> f32 {
        self.tension
    }

    /// One hard kick. In quicksand that is the wrong thing to do; beside the camel it digs its legs free.
    pub fn kick(&mut self) {
        if matches!(self.way, Way::In(_)) {
            self.thrash = 0.75;
        } else if hyp(self.who.at, self.stuck.at) < 2.1 && !self.stuck.free {
            self.stuck.set = (self.stuck.set - 0.07).max(0.25);
            let a = self.frame as f32;
            let p = [self.stuck.at[0] + 0.5 * a.sin(), self.stuck.at[1] + 0.5 * a.cos()];
            let at = Vec3::new(p[0], self.top(p), p[1]);
            self.grit.crown(at, 0.12, 1.5, 1.0, 40);
            self.auto.1 = 0.0;
        }
    }

    /// Calls for the rope, ties it, or lets it go.
    pub fn call(&mut self) {
        self.rope = match self.rope {
            Rope::Coiled if hyp(self.who.at, self.saddle_at()) < ROPE + 5.0 => Rope::Thrown(0.0),
            Rope::Coiled => Rope::Coiled,
            Rope::Held if !self.stuck.free && hyp(self.who.at, self.stuck.at) < 2.4 => Rope::Tied,
            Rope::Thrown(t) => Rope::Thrown(t),
            Rope::Held | Rope::Tied => Rope::Coiled,
        };
    }

    fn saddle_at(&self) -> [f32; 2] {
        [self.helper.0.at.x, self.helper.0.at.z]
    }

    /// Drops something ahead of the player; a plank is laid down.
    pub fn let_fall(&mut self, what: Thing) {
        let place = |aside: f32, far: f32| {
            let (s, c) = (self.who.facing + aside).sin_cos();
            [self.who.at[0] + c * far, self.who.at[1] + s * far]
        };
        let at = if what == Thing::Plank {
            place(0.0, 1.60)
        } else {
            // a little aside, or whoever threw it stands in the way of the view; and where it is quickest
            let tries = [(0.5, 2.7), (-0.5, 2.7), (0.4, 3.3), (-0.4, 3.3), (0.6, 2.2), (-0.6, 2.2), (0.25, 3.5), (-0.25, 3.5), (0.0, 2.5)].map(|(a, f)| place(a, f));
            tries.into_iter().fold(tries[0], |best, p| if self.soak.quick(p) > self.soak.quick(best) + 0.05 { p } else { best })
        };
        let seed = (self.frame as f32 * 0.377).fract();
        let turn = if what == Thing::Plank { 0.0 } else { seed * 3.0 };
        let mut l = Load::new(what, at, self.who.facing + turn, seed);
        let up = if what == Thing::Plank { 0.5 } else { 2.2 };
        l.air = Some((self.top(at).max(self.stand().y) + up, 0.0));
        let same = self.loads.iter().filter(|l| l.what == what).count();
        if same >= if what == Thing::Plank { 5 } else { 9 } && let Some(k) = self.loads.iter().position(|l| l.what == what) {
            self.loads.remove(k);
        }
        self.loads.push(l);
    }

    /// Goes on for `dt` seconds.
    pub fn step(&mut self, queue: &wgpu::Queue, wish: &Wish, dt: f32) {
        let dt = dt.clamp(1e-4, 0.05);
        self.frame += 1;
        self.time += dt;
        if self.state == State::Going {
            self.seconds += dt;
        }
        self.land.step(&self.desert, queue, dt);
        self.marks.follow(self.who.at, 1.8);
        self.skin.follow(self.marks.corner, &self.soak);
        dust::drift(&mut self.dust, Vec3::X * 2.5, self.time, dt);
        let mut wish = *wish;
        if wish.alone {
            self.by_itself(&mut wish, dt);
        }
        let mut stirs = Vec::new();
        self.pull_rope(dt);
        self.walk(&wish, &mut stirs, dt);
        self.wallow(&mut stirs, dt);
        self.sink(&mut stirs, dt);
        self.spring(&mut stirs, dt);
        // the surface is slow enough for every second picture
        self.later.0 += dt;
        if self.later.0 > 0.024 {
            let (all, kept) = std::mem::take(&mut self.later);
            stirs.extend(kept);
            self.skin.step(&mut self.marks, &stirs, self.time, all);
        } else {
            self.later.1.extend(stirs.iter().filter(|s| s.room != 0.0).map(|s| Stir { stirs: 0.0, press: 0.0, ..*s }));
        }
        // dry sand runs into every hole
        if hyp(self.who.at, self.pit.0) < 9.0 {
            let grade = self.land.grade(self.pit.0);
            self.marks.run_in(self.pit.0, self.pit.1 + 0.8, grade, 2);
        }
        let mut fell = Vec::new();
        let mut grit = std::mem::take(&mut self.grit);
        grit.step(Vec3::X * 2.0, |p| self.top(p).max(self.water(p)), |p, much, wet| fell.push((p, much, wet)), dt);
        self.grit = grit;
        for (p, much, _) in fell {
            self.marks.sprinkle(p, much);
        }
        if self.frame.is_multiple_of(12) {
            self.marks.fade(wind(), dt * 12.0, 240.0);
        }
        self.marks.send(&mut self.desert, queue);
        if let Some((part, a)) = self.skin.picture() {
            fill_part(queue, &self.picture, part, &a);
        }
        self.film(dt);
    }

    /// Bubbles come up in the pool.
    fn spring(&mut self, stirs: &mut Vec<Stir>, dt: f32) {
        self.boil += dt;
        for k in 0..3 {
            let a = k as f32 * 2.1 + 0.4;
            let p = [self.soak.mid[0] + a.cos() * 1.3, self.soak.mid[1] + a.sin() * 1.1];
            if self.marks.holds(p) {
                stirs.push(Stir { at: p, wide: 0.10, room: 0.0, stirs: 0.10 + 0.10 * (self.time * (2.3 + k as f32 * 0.7)).sin().max(0.0), press: 0.0 });
            }
        }
    }

    /// The player on foot, or in it.
    fn walk(&mut self, wish: &Wish, stirs: &mut Vec<Stir>, dt: f32) {
        self.thrash = (self.thrash - dt).max(0.0);
        self.lift *= (-dt * 6.0).exp();
        let (s, c) = self.turn.sin_cos();
        let l = wish.go[0].hypot(wish.go[1]);
        let to = if l > 0.05 { [(c * wish.go[1] - s * wish.go[0]) / l.max(1.0), (s * wish.go[1] + c * wish.go[0]) / l.max(1.0)] } else { [0.0; 2] };
        let was = self.stand();
        match std::mem::replace(&mut self.way, Way::Afoot) {
            Way::Afoot => {
                let v = if wish.run { 3.2 } else { 1.5 };
                let before = self.who.at;
                let went = self.who.walk(&self.land.now, [to[0] * v, to[1] * v], dt);
                self.who.down = 0.0;
                self.who.at = self.beside(self.who.at);
                let plank = self.plank(self.who.at);
                let far = hyp(self.who.at, before);
                self.beat = (self.beat + far / tempest::stride(self.who.speed)).fract();
                if let Some(at) = went.foot.filter(|_| plank.is_none()) {
                    let damp = soft((0.30 - (self.bare(at) - self.water(at))) / 0.25);
                    let (fs, fc) = self.who.facing.sin_cos();
                    let grade = self.land.grade(at);
                    self.marks.stamp(Tread { at, toward: [fc, fs], deep: 0.05 - 0.028 * damp }, grade);
                    if damp > 0.3 {
                        stirs.push(Stir { at, wide: 0.10, room: 0.0, stirs: 0.0, press: 1.0 });
                    }
                }
                if damp_press(self.bare(self.who.at) - self.water(self.who.at)) && plank.is_none() {
                    stirs.push(Stir { at: self.who.at, wide: 0.12, room: 0.0, stirs: 0.0, press: 0.5 });
                }
                if plank.is_none() && self.mire(self.who.at).deep > 0.25 {
                    let mut m = Mired::new(self.who.at, self.who.facing, 0.0, self.legs);
                    m.speed[0] = self.who.speed;
                    if !self.mire(self.who.at).wet {
                        self.plunge_in();
                    }
                    self.way = Way::In(m);
                    self.busy = 0.0;
                }
            }
            Way::In(mut m) => {
                let here = self.mire(m.at);
                let (under, before) = (m.under, m.at);
                let going = l > 0.05;
                let mut pull = if self.rope == Rope::Held { self.rope_pull(m.hands(here.top)) } else { Vec3::ZERO };
                let hauls = self.rope == Rope::Held;
                let mut effort = Effort::default();
                // still on the crust: the steps go on
                let treads = m.down < 0.17 && m.lie.abs() < 0.1 && going;
                if treads {
                    let v = if wish.run { 3.0 } else { 1.4 } * (1.0 - m.down / 0.24);
                    m.facing += turn_to(m.facing, to[1].atan2(to[0])).clamp(-5.0 * dt, 5.0 * dt);
                    self.who.speed += (v - self.who.speed) * (dt * 6.0).min(1.0);
                    let far = self.who.speed * dt;
                    m.at = [m.at[0] + m.facing.cos() * far, m.at[1] + m.facing.sin() * far];
                    m.moves_on(far);
                    // the crust gives a little more under each step, less under a quick one
                    let thin = (here.deep / 2.4).min(1.0);
                    let slow = (1.5 / self.who.speed.max(0.4)).min(2.0);
                    m.down = (m.down + far * (0.085 * thin * slow - 0.07 * (1.0 - thin))).max(0.0);
                    m.speed[0] = 0.0;
                    let round = far / tempest::stride(self.who.speed);
                    let half = (self.beat * 2.0).floor();
                    self.beat = (self.beat + round).fract();
                    if (self.beat * 2.0).floor() != half {
                        let (fs, fc) = m.facing.sin_cos();
                        let side = if half < 1.0 { 0.1 } else { -0.1 };
                        stirs.push(Stir { at: [m.at[0] - fs * side, m.at[1] + fc * side], wide: 0.10, room: 0.0012, stirs: 0.55, press: 1.0 });
                    }
                } else {
                    self.who.speed *= (-dt * 5.0).exp();
                    let floats = m.lie > 0.8;
                    let back = going && to[0] * m.facing.cos() + to[1] * m.facing.sin() < 0.25;
                    if self.thrash > 0.0 {
                        effort = Effort { work: Work::Thrash, lie: 0.0 };
                    } else if hauls {
                        effort = Effort { work: Work::Haul, lie: -1.0 };
                        // they turn towards the rope
                        let r = self.saddle_at();
                        let a = (r[1] - m.at[1]).atan2(r[0] - m.at[0]);
                        m.facing += turn_to(m.facing, a).clamp(-0.8 * dt, 0.8 * dt);
                    } else if floats || (back && here.wet) {
                        effort = Effort { work: if going { Work::Wriggle } else { Work::Rest }, lie: 1.0 };
                        if floats && going {
                            // hands and feet scull it along, head first
                            pull += Vec3::new(to[0], 0.0, to[1]) * 95.0;
                            let a = (-to[1]).atan2(-to[0]);
                            m.facing += turn_to(m.facing, a).clamp(-0.5 * dt, 0.5 * dt);
                        }
                    } else if going {
                        // wading: as far as the legs come free
                        pull += Vec3::new(to[0], 0.0, to[1]) * 240.0;
                        m.facing += turn_to(m.facing, to[1].atan2(to[0])).clamp(-0.7 * dt, 0.7 * dt) * (1.0 - m.grip()).max(0.1);
                    }
                }
                m.step(&|p| self.mire(p), effort, pull, dt);
                let moved = hyp(m.at, before);
                if !treads {
                    m.moves_on(0.25 * moved);
                }
                let work = match m.work { Work::Thrash => 1.0, Work::Wriggle => 0.30, Work::Haul => 0.35, Work::Rest => 0.03 };
                let sinking = (m.speed[1].abs() * 3.0).min(0.6);
                let wide = 0.17 + 0.16 * m.lie.abs();
                let lying = m.lie.abs();
                if here.wet {
                    // along the whole body, once it lies
                    let (fs, fc) = m.facing.sin_cos();
                    let room = m.under - under;
                    for (k, share) in [(-0.55, 0.3 * lying), (0.0, 1.0 - 0.6 * lying), (0.55, 0.3 * lying)] {
                        if share > 0.02 {
                            let k = k * lying;
                            stirs.push(Stir { at: [m.at[0] + fc * k, m.at[1] + fs * k], wide, room: room * share, stirs: (work + sinking) * (0.4 + 0.6 * share), press: 0.0 });
                        }
                    }
                    if m.work == Work::Thrash && self.frame.is_multiple_of(3) {
                        let a = m.beat * TAU;
                        let side = 0.55 * a.sin().signum();
                        let p = [m.at[0] - fs * side + fc * 0.25, m.at[1] + fc * side + fs * 0.25];
                        self.grit.crown(Vec3::new(p[0], here.top, p[1]), 0.07, 1.6 + 0.8 * a.cos().abs(), 1.0, 9);
                    }
                } else {
                    // dry: half of the room is found between the grains
                    let room = (m.under - under) * 0.45;
                    self.shove(m.at, wide, room);
                    if m.speed[1] < -0.5 && self.frame.is_multiple_of(2) {
                        self.grit.crown(Vec3::new(m.at[0], here.top, m.at[1]), wide, 0.8 - m.speed[1] * 0.6, 0.0, 70);
                    }
                }
                if m.lie.abs() < 0.5 {
                    m.at = self.beside(m.at);
                }
                self.who.at = m.at;
                self.who.facing = m.facing;
                self.who.down = m.down;
                // on firm ground again?
                let floor = self.mire(m.at).deep;
                // (they will stand a little ahead of where they lie)
                let ahead = self.mire([m.at[0] + 0.45 * m.facing.cos(), m.at[1] + 0.45 * m.facing.sin()]).deep;
                if floor.max(ahead) < 0.16 && m.lie > 0.75 && m.hips() > -0.30 {
                    self.way = Way::Up { sits: true, t: 0.0, from: m.at };
                } else if floor < 0.16 && m.lie < -0.7 {
                    self.way = Way::Up { sits: false, t: 0.0, from: m.at };
                } else if (floor < 0.10 || self.plank(m.at).is_some()) && m.lie.abs() < 0.3 && m.down < 0.30 {
                    self.who.down = 0.0;
                } else {
                    self.way = Way::In(m);
                }
                if !matches!(self.way, Way::In(_)) {
                    self.who.down = 0.0;
                    if self.rope == Rope::Held && matches!(self.way, Way::Up { .. }) {
                        self.rope = Rope::Coiled;
                    }
                }
            }
            Way::Up { sits, t, from } => {
                let t = t + dt;
                let act = if sits { Act::Sit } else { Act::Rise };
                let u = (t / act_seconds(act)).min(1.0);
                let on = if sits { gone_ahead(u) * self.legs } else { 0.0 };
                self.who.at = [from[0] + self.who.facing.cos() * on, from[1] + self.who.facing.sin() * on];
                self.who.speed = 0.0;
                if u < 1.0 {
                    self.way = Way::Up { sits, t, from };
                }
            }
        }
        let jump = was.y - self.stand().y;
        if jump.abs() > 0.02 {
            self.lift += jump;
        }
        self.lift = self.lift.clamp(-1.2, 1.2);
    }

    /// The nearest place to `p` that no camel, crate or stone has.
    fn beside(&self, p: [f32; 2]) -> [f32; 2] {
        let mut p = p;
        let mut out = |mid: [f32; 2], wide: f32| {
            let d = [p[0] - mid[0], p[1] - mid[1]];
            let r = d[0].hypot(d[1]).max(1e-3);
            if r < wide {
                p = [mid[0] + d[0] / r * wide, mid[1] + d[1] / r * wide];
            }
        };
        let h = &self.helper.0;
        for (at, facing) in [(self.stuck.at, self.stuck.facing), ([h.at.x, h.at.z], FRAC_PI_2 - h.yaw)] {
            for k in [-0.75, -0.25, 0.25, 0.75] {
                out([at[0] + facing.cos() * k, at[1] + facing.sin() * k], 0.62);
            }
        }
        for l in self.loads.iter().filter(|l| l.what != Thing::Plank && l.air.is_none() && l.body.middle() < 2.0 * l.body.half.y - 0.08) {
            out(l.body.at, 0.52);
        }
        p
    }

    /// Dry sand is pushed up round them, or falls in behind.
    fn shove(&mut self, at: [f32; 2], wide: f32, room: f32) {
        let area = PI * ((wide * 2.1).powi(2) - (wide * 1.1).powi(2)) * 0.5;
        self.marks.shape(at, wide * 2.4, |p, now| {
            let d = p.length() / wide;
            now + if room > 0.0 { room / area * soft((d - 0.9) / 0.4) * soft((2.2 - d) / 0.6) } else { room / (PI * wide * wide) * soft((1.3 - d) / 0.5) }
        });
    }

    fn plunge_in(&mut self) {
        let at = self.who.at;
        let y = self.top(at);
        for k in 0..14 {
            let a = k as f32 * 0.449;
            self.dust.push(Dust { at: Vec3::new(at[0] + 0.4 * a.cos(), y + 0.1, at[1] + 0.4 * a.sin()), by: Vec3::new(a.cos() * 1.3, 1.1, a.sin() * 1.3), age: 0.0, last: 1.5, wide: 0.5, seed: (a * 7.0).fract() });
        }
    }

    /// The camel that is stuck fights, sinks, floats and is pulled.
    fn wallow(&mut self, stirs: &mut Vec<Stir>, dt: f32) {
        let k = &mut self.stuck;
        k.t += dt;
        let round = k.t % 9.0;
        k.fights = if k.free { 0.0 } else { soft((round - 6.6) / 0.4) * soft((8.8 - round) / 0.5) };
        let q = (k.at, self.soak.mire(k.at, 0.0));
        let deep = q.1.deep;
        // four legs and, further up, the belly
        let legs = 4.0 * PI * 0.07f32.powi(2) * k.down.clamp(0.0, BELLY);
        let trunk = 0.86 * ((k.down - BELLY) / 0.80).clamp(0.0, 1.0);
        let weight = 470.0 * 9.81;
        let lift = STANDS * 9.81 * (legs + trunk);
        let floor = ((k.down - deep.max(0.0)) * 7.0e4).max(0.0);
        let hold = thick(k.set) * 3.0 * PI * (4.0 * k.down.clamp(0.0, BELLY) + 2.2 * soft((k.down - BELLY) / 0.3)) + 900.0;
        // the rope pulls along the ground and a little up
        let mut along = Vec2::ZERO;
        if self.rope == Rope::Tied {
            let to = Vec2::new(self.helper.0.at.x - k.at[0], self.helper.0.at.z - k.at[1]);
            along = to.normalize_or_zero();
            k.speed[0] = (470.0 * k.speed[0] / dt + self.tension) / (470.0 / dt + hold * 0.55 + 900.0 * k.down * (0.3 + k.speed[0].abs()) + if floor > 0.0 { 700.0 } else { 0.0 });
        } else {
            k.speed[0] *= (-dt * 4.0).exp();
        }
        let up = lift + floor - weight + 0.16 * self.tension * f32::from(u8::from(self.rope == Rope::Tied)) - k.fights * 260.0;
        k.speed[1] = (470.0 * k.speed[1] / dt + up) / (470.0 / dt + hold + 2500.0 + 9000.0 * k.speed[1].abs());
        k.down = (k.down - k.speed[1] * dt).max(0.0);
        k.at = [k.at[0] + along.x * k.speed[0] * dt, k.at[1] + along.y * k.speed[0] * dt];
        // it sets again unless it is worked at; the pull itself works it too
        let works = 0.05 + 1.1 * k.fights * 0.35 + (self.tension / 2600.0) * 0.20 * f32::from(u8::from(self.rope == Rope::Tied));
        k.set = (k.set + dt * ((1.0 - k.set) / 7.0 - k.set * works)).clamp(0.0, 1.0);
        if along != Vec2::ZERO {
            k.facing += turn_to(k.facing, along.y.atan2(along.x)).clamp(-0.5 * dt, 0.5 * dt) * (1.0 - 0.7 * k.set);
        }
        if !k.free {
            let speed = k.speed[0].abs();
            for (ahead, wide) in [(0.62, 0.34), (-0.62, 0.36)] {
                let p = [k.at[0] + k.facing.cos() * ahead, k.at[1] + k.facing.sin() * ahead];
                stirs.push(Stir { at: p, wide, room: k.speed[1].min(0.0) * -0.05 * dt, stirs: 0.9 * k.fights + (speed * 2.0).min(0.6) + 0.012, press: 0.0 });
            }
            if k.fights > 0.4 && self.frame.is_multiple_of(4) {
                let a = self.frame as f32 * 1.7;
                let p = Vec3::new(k.at[0] + 0.55 * a.sin(), self.soak.level + 0.05, k.at[1] + 0.55 * a.cos());
                self.grit.crown(p, 0.12, 1.7, 1.0, 12);
            }
            if k.down < 0.12 && deep < 0.2 {
                k.free = true;
                // from here its own legs carry it
                let y = self.land.height(k.at) + self.soak.fine(k.at) - k.down;
                k.walker.bring(Vec3::new(k.at[0], y, k.at[1]), turn_to(k.walker.yaw, FRAC_PI_2 - k.facing));
                self.state = State::Won;
                self.rope = Rope::Coiled;
            }
        }
        // the body on its legs, deep in it
        let feet = self.stuck.down;
        let (at, facing, fights, free) = (self.stuck.at, self.stuck.facing, self.stuck.fights, self.stuck.free);
        let want = if free {
            let h = self.saddle_at();
            let d = hyp(h, at);
            let a = turn_to(facing, (h[1] - at[1]).atan2(h[0] - at[0]));
            Intent { speed: if d > 5.0 { 1.0 } else { 0.0 }, turn: if d > 5.0 { -a.clamp(-0.6, 0.6) } else { 0.0 }, head: Head::Easy, alarm: 0.2, low: 0.0 }
        } else {
            Intent { speed: 0.55 * fights + self.stuck.speed[0].min(0.8) * 0.8, turn: 0.0, head: if fights > 0.3 { Head::Up } else { Head::Easy }, alarm: 0.3 + 0.7 * fights, low: 0.0 }
        };
        let (land, soak) = (&self.land, &self.soak);
        self.stuck.walker.step(dt, &want, |p: Vec2| land.height([p.x, p.y]) + soak.fine([p.x, p.y]) - feet);
        if free {
            self.stuck.at = [self.stuck.walker.at.x, self.stuck.walker.at.z];
            self.stuck.facing = FRAC_PI_2 - self.stuck.walker.yaw;
        }
        let pitch = if free { 0.0 } else { 0.13 + 0.10 * fights * (self.time * 5.0).sin() };
        self.stuck.pitch += (pitch - self.stuck.pitch) * (dt * 5.0).min(1.0);
    }

    /// Crates, stones and planks.
    fn sink(&mut self, stirs: &mut Vec<Stir>, dt: f32) {
        let mut loads = std::mem::take(&mut self.loads);
        for l in &mut loads {
            let at = l.body.at;
            let m = self.mire(at);
            let wide = 0.5 * (l.body.half.x + l.body.half.z);
            if let Some((y, v)) = l.air {
                let v = v - 9.81 * dt;
                let y = y + v * dt;
                let top = self.top(at).max(self.water(at) - 0.05);
                if y > top {
                    l.air = Some((y, v));
                    continue;
                }
                l.air = None;
                let hard = -v;
                if m.deep < 0.2 {
                    l.body.down = [0.01, 0.0, 0.02, 0.015];
                } else if m.wet {
                    l.body.hits(hard);
                    let flat = if l.what == Thing::Plank { 0.35 } else { 1.0 };
                    self.grit.crown(Vec3::new(at[0], m.top, at[1]), wide, 0.62 * hard * flat, 1.0, (700.0 * flat) as usize);
                    stirs.push(Stir { at, wide, room: 0.006, stirs: 1.0, press: 0.0 });
                } else {
                    l.plunge = Some(Plunge::new(at, wide, l.body.mass(), hard));
                    self.grit.crown(Vec3::new(at[0], m.top, at[1]), wide, 0.75 * hard, 0.0, 900);
                }
                continue;
            }
            if let Some(p) = &mut l.plunge {
                let was = p.deep;
                if let Some(v) = p.step(dt) {
                    self.grit.jet(Vec3::new(at[0], m.top - 0.05, at[1]), v, wide * 0.42, 0.0);
                    // dust goes up with it, the thinner the higher
                    for k in 0..12 {
                        let (a, u) = (k as f32 * 2.4, k as f32 / 12.0);
                        self.dust.push(Dust { at: Vec3::new(at[0], m.top + 0.1 + 0.3 * u, at[1]), by: Vec3::new(a.cos() * 0.25, v * (0.10 + 0.62 * u), a.sin() * 0.25), age: 0.0, last: 1.4 + 0.9 * u, wide: 0.26, seed: (a * 3.0).fract() });
                    }
                }
                let deep = p.deep.min(m.deep);
                // the hole goes down with it, and the flanks run in until only a dish is left
                let tall = 2.0 * l.body.half.y;
                let hole = ((deep - tall).clamp(0.0, 0.55) - (was - tall).clamp(0.0, 0.55)) * 1.0;
                if deep > was {
                    self.shove(at, wide, (deep.min(tall) - was.min(tall)).max(0.0) * 4.0 * l.body.half.x * l.body.half.z * 0.35);
                    self.shove(at, wide, -hole * PI * wide * wide);
                }
                l.body.down = [deep; 4];
                continue;
            }
            let rides = if l.what == Thing::Plank && matches!(self.way, Way::Afoot) {
                let q = l.from(self.who.at);
                let on = q[0].abs() < l.body.half.x + 0.05 && q[1].abs() < l.body.half.z + 0.10;
                (if on { 735.0 } else { 0.0 }, q)
            } else {
                (0.0, [0.0; 2])
            };
            let was = l.body.middle();
            if m.deep > 0.05 {
                l.body.step(m, rides, dt);
            }
            let went = l.body.middle() - was;
            let tall = 2.0 * l.body.half.y;
            if went.abs() > 1e-6 && m.wet && was < tall + 0.3 {
                let room = went * 4.0 * l.body.half.x * l.body.half.z * if was < tall { 1.0 } else { -0.4 };
                stirs.push(Stir { at, wide, room: room * 0.8, stirs: (went / dt * 5.0).abs().min(0.7), press: 0.0 });
            }
        }
        // what is far below is gone
        loads.retain(|l| l.body.middle() < 2.3 + 2.0 * l.body.half.y || l.what != Thing::Stone);
        self.loads = loads;
    }

    /// Force of the rope on whoever holds it at `hand`, N.
    fn rope_pull(&self, hand: Vec3) -> Vec3 {
        (self.saddle() - hand).normalize_or_zero() * self.tension.min(620.0)
    }

    fn saddle(&self) -> Vec3 {
        let (w, p) = &self.helper;
        let (turn, off) = chest(p, &w.pose().joints);
        off + turn * Vec3::new(0.0, 1.95, 0.05)
    }

    /// The rope and the camel at its other end, which walks off until it is taut and then leans in.
    fn pull_rope(&mut self, dt: f32) {
        let from = self.saddle();
        if let Rope::Thrown(t) = self.rope {
            self.rope = if t >= 1.0 { Rope::Held } else { Rope::Thrown((t + dt / 1.15).min(1.0)) };
        }
        let hand = match &self.way {
            Way::In(m) => m.hands(self.mire(m.at).top),
            _ => self.stand() + Quat::from_rotation_y(self.yaw) * Vec3::new(0.22, 1.02, 0.30),
        };
        let end = match self.rope {
            Rope::Coiled => None,
            Rope::Thrown(t) => {
                let e = soft(t);
                Some(from.lerp(hand, e) + Vec3::Y * 2.2 * 4.0 * t * (1.0 - t))
            }
            Rope::Held => Some(hand),
            Rope::Tied => Some(self.stuck_chest()),
        };
        let far = end.map_or(0.0, |e| e.distance(from));
        let works = match self.rope {
            Rope::Held => matches!(self.way, Way::In(_)),
            Rope::Tied => true,
            _ => false,
        };
        let taut = ((far - ROPE) * 5200.0).clamp(0.0, 2600.0);
        self.tension += (if works { taut } else { 0.0 } - self.tension) * (dt * 7.0).min(1.0);
        // out of the hollow, away from the water
        let at = self.saddle_at();
        let out = (at[1] - self.soak.mid[1]).atan2(at[0] - self.soak.mid[0]);
        let (w, _) = &mut self.helper;
        let facing = FRAC_PI_2 - w.yaw;
        let strong = if self.rope == Rope::Held { 640.0 } else { 2700.0 };
        let speed = if works { (0.95 * (1.0 - self.tension / strong)).clamp(0.0, 0.95) } else { 0.0 };
        let turn = if works { -turn_to(facing, out).clamp(-0.5, 0.5) } else { 0.0 };
        let hard = self.tension / 2600.0;
        let (land, soak, marks) = (&self.land, &self.soak, &self.marks);
        w.step(dt, &Intent { speed, turn, head: if hard > 0.3 { Head::Ground } else { Head::Easy }, alarm: 0.25 * hard, low: 0.0 }, |p: Vec2| {
            let p = [p.x, p.y];
            land.height(p) + soak.fine(p) + if marks.holds(p) { marks.height(p).min(0.0) } else { 0.0 }
        });
        // the line itself
        let Some(end) = end else { return };
        let n = self.line.len();
        if self.line.iter().all(|l| l.0 == Vec3::ZERO) || matches!(self.rope, Rope::Thrown(t) if t < 0.04) {
            for (k, l) in self.line.iter_mut().enumerate() {
                l.0 = from.lerp(end, k as f32 / (n - 1) as f32) - Vec3::Y * 0.02 * k as f32;
                l.1 = l.0;
            }
        }
        let long = match self.rope { Rope::Thrown(_) => (far * 1.10).min(ROPE), _ => ROPE.max(far) } / (n - 1) as f32;
        let mut line = std::mem::take(&mut self.line);
        for l in &mut line {
            let v = (l.0 - l.1) * (-dt * 1.2).exp();
            l.1 = l.0;
            l.0 += v - Vec3::Y * 9.81 * dt * dt;
        }
        for _ in 0..22 {
            line[0].0 = from;
            line[n - 1].0 = end;
            for k in 0..n - 1 {
                let d = line[k + 1].0 - line[k].0;
                let far = d.length().max(1e-5);
                let by = d * ((far - long) / far * 0.5);
                line[k].0 += by;
                line[k + 1].0 -= by;
            }
        }
        for l in &mut line {
            let ground = self.top([l.0.x, l.0.z]).max(self.water([l.0.x, l.0.z])) + 0.012;
            if l.0.y < ground {
                l.0.y = ground;
                l.1 = l.1.lerp(l.0, 0.6);
            }
        }
        // under load it is a straight line
        let taut = soft(self.tension / 500.0) * 0.5;
        for (k, l) in line.iter_mut().enumerate() {
            l.0 = l.0.lerp(from.lerp(end, k as f32 / (n - 1) as f32), taut);
        }
        line[0].0 = from;
        line[n - 1].0 = end;
        self.line = line;
    }

    fn stuck_pose(&self) -> Vec<(Quat, Vec3)> {
        let k = &self.stuck;
        let mut pose = k.walker.pose().joints;
        if !k.free {
            // put where the sand has it, and tipped
            let turn = Quat::from_rotation_y(FRAC_PI_2 - k.facing) * Quat::from_rotation_y(-k.walker.yaw);
            let tip = Quat::from_rotation_y(FRAC_PI_2 - k.facing) * Quat::from_rotation_x(k.pitch) * Quat::from_rotation_z(0.10 + 0.05 * (self.time * 0.7).sin()) * Quat::from_rotation_y(k.facing - FRAC_PI_2);
            let base = Vec3::new(k.walker.at.x, 0.0, k.walker.at.z);
            let to = Vec3::new(k.at[0], 0.0, k.at[1]);
            let mid = Vec3::Y * (self.bare(k.at) - 0.2);
            for (q, p) in &mut pose {
                *p = tip * (turn * (*p - base) - mid) + mid + to;
                *q = tip * turn * *q;
            }
        }
        pose
    }

    fn stuck_chest(&self) -> Vec3 {
        let pose = self.stuck_pose();
        let (turn, off) = chest(&self.stuck.plan, &pose);
        off + turn * Vec3::new(0.0, 1.45, 0.75)
    }

    /// Plays by itself: gets stuck, fights, thinks better of it, floats out; then lays planks to the
    /// camel, digs, ties the rope and lets the other one pull.
    fn by_itself(&mut self, wish: &mut Wish, dt: f32) {
        self.auto.1 += dt;
        let t = self.auto.1;
        let toward = |s: &Self, p: [f32; 2]| {
            let a = turn_to(s.turn, (p[1] - s.who.at[1]).atan2(p[0] - s.who.at[0]));
            [a.sin(), a.cos()]
        };
        let next = |s: &mut Self| s.auto = (s.auto.0 + 1, 0.0);
        let inside = matches!(&self.way, Way::In(m) if m.down > 0.25 || m.lie.abs() > 0.4);
        // the camera keeps both in the picture
        let see = (self.stuck.at[1] - self.who.at[1]).atan2(self.stuck.at[0] - self.who.at[0]);
        let see = if inside { self.who.facing + 2.3 } else { see + 0.25 };
        self.choose_view(see, dt);
        match self.auto.0 {
            // straight for the camel
            0 => {
                if self.who.down > 0.20 { next(self) } else { wish.go = toward(self, self.stuck.at) }
            }
            1 if t > 4.0 => next(self),
            2 => {
                if t < 4.5 { self.thrash = self.thrash.max(0.1) } else { next(self) }
            }
            3 => {
                // lie back, then away from the middle to the bank
                let out = [self.who.at[0] * 2.0 - self.soak.mid[0], self.who.at[1] * 2.0 - self.soak.mid[1]];
                if let Way::In(m) = &self.way {
                    let back = [m.at[0] - m.facing.cos(), m.at[1] - m.facing.sin()];
                    wish.go = if m.lie > 0.8 { toward(self, out) } else { toward(self, back) };
                    if t > 55.0 && self.rope == Rope::Coiled {
                        self.call();
                    }
                } else if t > 4.0 && matches!(self.way, Way::Afoot) {
                    next(self);
                }
            }
            4 => {
                // planks, one after the other, until the camel is in reach
                if inside {
                    self.auto = (3, 0.0);
                } else if self.goal().0 < 2.0 {
                    next(self);
                } else {
                    let d = toward(self, self.stuck.at);
                    let (s, c) = self.who.facing.sin_cos();
                    let ahead = |r: f32| [self.who.at[0] + c * r, self.who.at[1] + s * r];
                    let safe = |p: [f32; 2]| self.mire(p).deep < 0.2 || self.plank(p).is_some();
                    let off = turn_to(self.who.facing, (self.stuck.at[1] - self.who.at[1]).atan2(self.stuck.at[0] - self.who.at[0]));
                    if matches!(self.way, Way::In(_)) {
                        // the crust gives: back to the bank
                        wish.go = toward(self, [self.who.at[0] * 2.0 - self.soak.mid[0], self.who.at[1] * 2.0 - self.soak.mid[1]]);
                    } else if off.abs() > 0.12 {
                        // on the spot
                        self.who.facing += off.clamp(-2.2 * dt, 2.2 * dt);
                        self.auto.1 = self.auto.1.min(1.0);
                    } else if safe(ahead(0.38)) {
                        wish.go = [d[0] * 0.55, d[1] * 0.55];
                    } else if t > 1.6 && !self.loads.iter().any(|l| l.air.is_some()) {
                        self.let_fall(Thing::Plank);
                        self.auto.1 = 0.0;
                    }
                }
            }
            5 => {
                if self.rope == Rope::Coiled { self.call() }
                if self.rope == Rope::Held && t > 1.5 { self.call(); next(self) }
            }
            6 => {
                if t > 0.45 && !self.stuck.free { self.kick() }
                if self.stuck.free { next(self) }
            }
            _ => {}
        }
    }

    /// Which moments of the puppet make the body now, and their shares.
    fn moments(&self) -> Option<[(usize, f32); 4]> {
        let first = self.puppet.walk;
        let rounds = first + REST.len();
        let rises = rounds + LOOPS.iter().map(|l| l.1.len() * l.2).sum::<usize>();
        match &self.way {
            Way::Afoot => None,
            Way::Up { sits, t, .. } => {
                let u = (t / act_seconds(if *sits { Act::Sit } else { Act::Rise })).min(1.0) * (RISES - 1) as f32;
                let k = (u as usize).min(RISES - 2);
                let from = rises + if *sits { RISES } else { 0 };
                Some([(from + k, 1.0 - (u - k as f32)), (from + k + 1, u - k as f32), (from, 0.0), (from, 0.0)])
            }
            Way::In(m) => {
                if m.down < 0.17 && m.lie.abs() < 0.1 && self.who.speed > 0.1 {
                    return None;
                }
                let l = m.lie.clamp(-1.0, 1.0);
                let mut all: Vec<(usize, f32)> = Vec::new();
                let u = (l + 1.0) * 2.0;
                let k = (u as usize).min(3);
                let mut busy = 0.0;
                let mut at = rounds;
                for (w, lies, n) in LOOPS {
                    if w == self.round {
                        // how much each level of this round has to say here
                        let weight = |q: f32| match w {
                            Work::Thrash => (1.0 - l.abs() * 2.0).max(0.0),
                            _ => (1.0 - (l - q).abs() * 2.0).max(0.0),
                        };
                        for (j, q) in lies.iter().enumerate() {
                            let share = weight(*q) * self.busy;
                            let v = m.beat * n as f32;
                            let (a, f) = (v as usize % n, v.fract());
                            all.push((at + j * n + a, share * (1.0 - f)));
                            all.push((at + j * n + (a + 1) % n, share * f));
                            busy += share;
                        }
                    }
                    at += lies.len() * n;
                }
                all.push((first + k, (1.0 - busy) * (1.0 - (u - k as f32))));
                all.push((first + k + 1, (1.0 - busy) * (u - k as f32)));
                all.sort_by(|a, b| b.1.total_cmp(&a.1));
                all.truncate(4);
                let sum: f32 = all.iter().map(|a| a.1).sum::<f32>().max(1e-6);
                Some(std::array::from_fn(|i| all.get(i).map_or((first, 0.0), |a| (a.0, a.1 / sum))))
            }
        }
    }

    /// Body, clothes and camera go on.
    fn film(&mut self, dt: f32) {
        let soft_in = 1.0 - (-dt * 8.0).exp();
        self.yaw += turn_to(self.yaw, faces(self.who.facing)) * soft_in;
        self.goes += ((self.who.speed * 2.2).min(1.0) - self.goes) * soft_in;
        let (mut busy, mut down) = (0.0, 0.0);
        let mut lies = 0.0;
        if let Way::In(m) = &self.way {
            down = m.down;
            lies = m.lie.abs();
            if m.work != Work::Rest {
                self.round = m.work;
                busy = 1.0;
            }
        }
        self.busy += (busy - self.busy) * (dt * 3.5).min(1.0);
        let gust = self.gust();
        let (fs, fc) = self.who.facing.sin_cos();
        let of = Vec3::X * 5.0 * gust * (1.0 - 0.7 * lies) - Vec3::new(fc, 0.0, fs) * self.who.speed;
        let of = of / (1.0 + of.length() / 13.0);
        let (s, c) = self.yaw.sin_cos();
        let w = Vec3::new(c * of.x - s * of.z, 0.0, s * of.x + c * of.z);
        self.puppet.down = Vec3::NEG_Y;
        match self.moments() {
            Some(of) => {
                // wet clothes cling
                self.puppet.tidy = 3.0;
                self.puppet.play(of, w * 0.6, down, dt);
            }
            None => {
                self.puppet.tidy = 0.4;
                self.puppet.go_on(self.beat, self.goes, w, down, dt);
            }
        }
        let feet = self.stand();
        let deep = matches!(self.way, Way::In(_));
        self.near += (if deep { 0.72 } else { 1.0 } - self.near) * (1.0 - (-dt * 1.2).exp());
        self.look += (feet - self.look) * (1.0 - (-dt * 6.0).exp());
    }

    /// Whatever may stand between the eye and the player: middle, half its width, height of its top.
    fn stands(&self) -> [(Vec3, f32, f32); 6] {
        let h = &self.helper.0;
        let camel = |at: [f32; 2], facing: f32, k: f32, down: f32| {
            let p = [at[0] + facing.cos() * k, at[1] + facing.sin() * k];
            (Vec3::new(p[0], 0.0, p[1]), 0.62, self.bare(p) + 2.35 - down)
        };
        let (a, b) = (([h.at.x, h.at.z], FRAC_PI_2 - h.yaw), (self.stuck.at, self.stuck.facing));
        std::array::from_fn(|k| {
            let ahead = [-0.75, 0.15, 1.05][k % 3];
            if k < 3 { camel(a.0, a.1, ahead, 0.0) } else { camel(b.0, b.1, ahead, self.stuck.down) }
        })
    }

    /// How far the view from `to` back to `at` is free, 0 to 1.
    fn sees(&self, to: Vec3, at: Vec3) -> f32 {
        let d = at - to;
        let n = 24;
        let stands = self.stands();
        (1..=n).map(|k| k as f32 / n as f32).find(|u| {
            let p = to + d * *u;
            stands.iter().any(|(m, wide, top)| p.y < *top && (p.x - m.x).hypot(p.z - m.z) < *wide + 0.15)
        }).map_or(1.0, |u| (u - 1.5 / n as f32).max(0.3))
    }

    /// Turns the camera to where nothing hides the player, near the way `see`.
    fn choose_view(&mut self, see: f32, dt: f32) {
        let to = self.look + Vec3::Y * 0.9;
        let from = |a: f32| to - Vec3::new(a.cos() * 0.96, -0.27, a.sin() * 0.96) * self.far;
        let cost = |a: f32| turn_to(a, see).abs() * 0.5 + (1.0 - self.sees(to, from(a))) * 4.0 + turn_to(a, self.view).abs() * 0.25;
        let best = (0..24).map(|k| see + k as f32 / 24.0 * TAU).min_by(|a, b| cost(*a).total_cmp(&cost(*b))).unwrap_or(see);
        if cost(best) + 0.2 < cost(self.view) {
            self.view = best;
        }
        self.turn += turn_to(self.turn, self.view) * (1.0 - (-dt * 0.9).exp());
    }

    fn gust(&self) -> f32 {
        1.0 + 0.35 * (self.time * 1.7).sin() + 0.2 * (self.time * 4.1).sin()
    }

    /// Draws a picture into `out`.
    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, out: &wgpu::TextureView, size: (u32, u32)) {
        let mut t = Things::default();
        let (s, c) = self.turn.sin_cos();
        let high = match &self.way {
            Way::In(m) => 0.55 + 0.65 * soft(1.0 - m.down / 1.0),
            Way::Up { .. } => 0.8,
            Way::Afoot => 1.35,
        };
        let to = self.look + Vec3::Y * high;
        let mut at = to - Vec3::new(c * self.tilt.cos(), -self.tilt.sin(), s * self.tilt.cos()) * self.far * self.near + Vec3::new(-s, 0.0, c) * 0.35;
        at = to + (at - to) * self.sees(to, at);
        at.y = at.y.max(self.bare([at.x, at.z]).max(self.water([at.x, at.z])) + 0.35);
        let eye = Eye { at, to: to + Vec3::new(c, 0.0, s) * 1.6, fov: 54.0 };
        self.show_walker(&mut t);
        self.show_camels(&mut t);
        self.show_sticks(&mut t);
        for l in &self.loads {
            let base = self.bare(l.body.at).max(self.water(l.body.at) - 0.02);
            l.show(&mut t, l.air.map_or(base - l.body.middle(), |a| a.0));
        }
        if self.rope != Rope::Coiled {
            let line: Vec<Vec3> = self.line.iter().map(|l| l.0).collect();
            tube(&mut t, &line, Vec3::ZERO, 0.013, false, kind::ROPE);
        }
        self.grit.show(&mut t, at);
        self.desert.set_things(device, &t);
        self.desert.follow_within(self.look + Vec3::Y * 0.5, 8.0);
        self.desert.set_clouds(queue, &dust::puffs(&self.dust, at), None, self.time);
        let time = self.time;
        let mood = Mood { exposure: 0.85, blowing: 0.42 * self.gust(), flap: 0.7, dusty: 0.05, sand: NAMIB, haze: 0.00010, time, sand_gone: time * 8.0, ripples_gone: time * 0.02, ..Default::default() };
        let mut enc = device.create_command_encoder(&Default::default());
        self.desert.draw_with(device, queue, &mut enc, out, size, &eye, &mood, &self.green);
        queue.submit([enc.finish()]);
    }

    fn show_walker(&mut self, t: &mut Things) {
        let colors = [[0.035, 0.07, 0.42], [0.80, 0.30, 0.03]];
        let from = t.vertices.len();
        let turn = Quat::from_rotation_y(self.yaw);
        let feet = match &self.way {
            Way::In(m) => Vec3::new(m.at[0], self.mire(m.at).top - m.down + self.lift, m.at[1]),
            _ => self.stand(),
        };
        tempest::show(t, &self.puppet, colors, turn, Vec3::ZERO, feet);
        let (wet, top) = match &self.way {
            Way::In(m) => (self.mire(m.at).wet, self.mire(m.at).top),
            _ => (true, f32::MIN),
        };
        self.smear(t, from, 0, top, wet);
    }

    /// What was under the surface comes up with mud on it, and keeps it.
    fn smear(&mut self, t: &mut Things, from: usize, who: usize, top: f32, wet: bool) {
        let mud = &mut self.mud[who];
        mud.resize(t.vertices.len() - from, 0.0);
        for (m, v) in mud.iter_mut().zip(&mut t.vertices[from..]) {
            if wet {
                *m = m.max(soft((top + 0.035 - v.pos[1]) / 0.05));
            }
            v.kind[3] = *m;
            *m *= 0.99993;
        }
    }

    fn show_camels(&mut self, t: &mut Things) {
        let pose = self.helper.0.pose().joints;
        let m = &self.stable.mounts[1 % self.stable.mounts.len()];
        m.show(t, &self.helper.1, &pose, 0.27);
        if self.rope == Rope::Coiled {
            // a coil on the saddle
            let (turn, off) = chest(&self.helper.1, &pose);
            let ring: Vec<Vec3> = (0..70).map(|k| { let a = k as f32 * 0.36; off + turn * Vec3::new(0.24 + 0.02 * (a * 0.7).sin(), 1.72 + 0.17 * a.cos(), -0.05 + 0.15 * a.sin()) + turn * Vec3::X * 0.0016 * k as f32 }).collect();
            tube(t, &ring, Vec3::ZERO, 0.012, false, kind::ROPE);
        }
        let from = t.vertices.len();
        let pose = self.stuck_pose();
        let m = &self.stable.mounts[2 % self.stable.mounts.len()];
        m.show(t, &self.stuck.plan, &pose, 0.44);
        let top = if self.stuck.free { f32::MIN } else { self.mire(self.stuck.at).top };
        self.smear(t, from, 2, top, true);
        if self.rope == Rope::Tied {
            // round its chest
            let (turn, off) = chest(&self.stuck.plan, &pose);
            let _ = bone::CHEST;
            let ring: Vec<Vec3> = (0..24).map(|k| { let a = k as f32 / 24.0 * TAU; off + turn * Vec3::new(0.30 * a.cos(), 1.45 + 0.36 * a.sin(), 0.62 + 0.10 * a.sin()) }).collect();
            tube(t, &ring, Vec3::ZERO, 0.014, true, kind::ROPE);
        }
    }
}

/// Is the ground so wet that a foot squeezes it?
fn damp_press(over: f32) -> bool {
    (-0.02..0.16).contains(&over)
}

impl Load {
    fn new(what: Thing, at: [f32; 2], facing: f32, seed: f32) -> Self {
        let (half, heavy) = match what {
            Thing::Crate => (Vec3::new(0.38, 0.24, 0.27), 390.0),
            Thing::Stone => (Vec3::new(0.36, 0.25, 0.27), 2500.0),
            Thing::Plank => (Vec3::new(1.25, 0.022, 0.17), 620.0),
        };
        Self { what, body: Block::new(at, half, heavy, facing), air: None, plunge: None, seed }
    }

    /// Ahead and aside of its middle.
    fn from(&self, p: [f32; 2]) -> [f32; 2] {
        let d = [p[0] - self.body.at[0], p[1] - self.body.at[1]];
        let (s, c) = self.body.facing.sin_cos();
        [d[0] * c + d[1] * s, d[1] * c - d[0] * s]
    }

    /// `low` is the height of its underside.
    fn show(&self, t: &mut Things, low: f32) {
        let h = self.body.half;
        let [a, b] = self.body.lean();
        // ahead is +X here, aside +Z
        let turn = Quat::from_rotation_y(-self.body.facing) * Quat::from_rotation_z(a.atan()) * Quat::from_rotation_x(-b.atan());
        let mid = Vec3::new(self.body.at[0], low + h.y, self.body.at[1]);
        let c = |k: u32| ((self.seed * 97.0 + k as f32 * 0.618).fract() - 0.5) * 2.0;
        match self.what {
            Thing::Stone => slab(t, mid, h, turn, kind::STONE, 0.035, self.seed),
            Thing::Plank => slab(t, mid, h, turn, kind::WOOD, 0.004, self.seed),
            Thing::Crate => {
                // boards on a frame, none quite like the next
                let thick = 0.011;
                for (axis, n) in [(0usize, 4), (1, 4), (2, 4)] {
                    for side in [-1.0, 1.0] {
                        for k in 0..n {
                            let mut p = Vec3::ZERO;
                            let mut q = h;
                            p[axis] = side * (h[axis] - thick);
                            q[axis] = thick;
                            // boards run along the longest edge left
                            let over = if axis == 1 { 2 } else { 1 };
                            let w = h[over] / n as f32;
                            p[over] = -h[over] + w * (2 * k + 1) as f32 + 0.002 * c(k as u32 + axis as u32 * 7);
                            q[over] = w - 0.004 - 0.002 * c(k as u32 * 3 + axis as u32).abs();
                            slab(t, mid + turn * p, q, turn * Quat::from_rotation_y(0.010 * c(k as u32 * 5 + axis as u32)), kind::WOOD, 0.003, self.seed + k as f32 * 0.13 + axis as f32 * 0.31);
                        }
                    }
                }
                for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0f32)] {
                    let p = Vec3::new(x * (h.x + 0.004), 0.0, z * (h.z + 0.004));
                    slab(t, mid + turn * p, Vec3::new(0.026, h.y + 0.006, 0.026), turn, kind::WOOD, 0.004, self.seed + x + z * 0.3);
                }
            }
        }
    }
}

/// A block with worn edges: `worn` metres are off its corners, and its faces are not quite flat.
fn slab(t: &mut Things, mid: Vec3, half: Vec3, turn: Quat, look: f32, worn: f32, seed: f32) {
    let long = half.max_element();
    let worn = worn.min(half.min_element() * 0.6);
    for axis in 0..3usize {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for side in [-1.0f32, 1.0] {
            let n = 7usize;
            let base = t.vertices.len() as u32;
            for j in 0..n {
                for i in 0..n {
                    // two rows at each rim go round the edge
                    let at = |k: usize, h: f32| match k { 0 => (-h, true), 1 => (-h + worn, false), 5 => (h - worn, false), 6 => (h, true), _ => ((k as f32 - 3.0) * (h - worn) * 0.5, false) };
                    let ((a, ea), (b, eb)) = (at(i, half[u]), at(j, half[v]));
                    let mut p = Vec3::ZERO;
                    let mut m = Vec3::ZERO;
                    p[axis] = side * (half[axis] - if ea || eb { worn * 0.65 } else { 0.0 });
                    p[u] = a;
                    p[v] = b;
                    if ea { p[u] = a.signum() * (half[u] - worn * 0.35) }
                    if eb { p[v] = b.signum() * (half[v] - worn * 0.35) }
                    m[axis] = side;
                    if ea { m[u] = a.signum() }
                    if eb { m[v] = b.signum() }
                    let wob = ((p.x * 9.0 + seed * 31.0).sin() * (p.z * 8.0 + seed * 17.0).cos() + (p.y * 11.0 + seed * 7.0).sin()) * worn * 0.22;
                    let p = p * (1.0 + wob / half[axis].max(0.02) * 0.5).clamp(0.9, 1.1);
                    // the grain of wood runs along its longest side
                    let run = if half[u] >= half[v] { [b, a] } else { [a, b] };
                    t.vertices.push(ThingVertex { pos: (mid + turn * p).to_array(), normal: (turn * m.normalize()).to_array(), uv: [run[0] * 6.0 + seed * 9.0 + axis as f32, run[1] / long.max(0.3) + seed * 5.0], color: [0.5; 4].map(|_| 0.0), kind: [look, 0.0, seed, 0.0] });
                }
            }
            for j in 0..n as u32 - 1 {
                for i in 0..n as u32 - 1 {
                    let k = base + j * n as u32 + i;
                    let (p, q, r, s) = (k, k + 1, k + n as u32, k + n as u32 + 1);
                    if side > 0.0 { t.indices.extend([p, q, r, r, q, s]) } else { t.indices.extend([p, r, q, r, s, q]) }
                }
            }
        }
    }
}
