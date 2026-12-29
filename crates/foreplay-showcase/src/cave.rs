//! The island's caves: a limestone cavern that opens in a hillside, and on Trail Island also an
//! old mine that goes through a hill ([`mine`]). CaveForge (`foreplay-caves`) cooks the rock, the
//! dripstone and the pool as one volume against the drawn terrain, the terrain leaves its mouths
//! open ([`IslandCave::hole`]), and the same distance grid gives walking, cameras and baked lamp
//! light.

use crate::layout::Layout;
use crate::mesh::{mat, Mesh, Vertex};
use bevy_math::{Mat3, Vec2, Vec3};
use foreplay_caves::light::{Lamp, Light};
use foreplay_caves::{carve, Cave, CaveKind, CaveSpec, Growth, Hole, Part, Pool, Room, Shaft, Stop, TimberSet};
use foreplay_quarry::grid::Grid;
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) mod file;
pub mod mine;

/// What a cave vertex is (`Vertex::aux`, material [`mat::CAVE`]).
const WALL: f32 = 0.0;
const GROWTH: f32 = 1.0;
const WATER: f32 = 2.0;
const TIMBER: f32 = 3.0;
const IRON: f32 = 4.0;
/// `aux` holds the number of the cave times this, plus what the vertex is.
const KINDS: f32 = 8.0;

/// One of the island's caves: what to cook and where.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    Hall,
    Mine,
}

/// What the cook gets. The first lamps of the cooked cave are these.
struct Plan {
    spec: CaveSpec,
    lamps: Vec<Lamp>,
}

type SkyBalls = Vec<([f32; 4], f32)>;

pub struct IslandCave {
    /// Distance to the rock, positive in the air.
    pub grid: Grid,
    hole: Hole,
    pub lamps: Vec<Lamp>,
    pub spec: CaveSpec,
    pub lo: Vec3,
    pub hi: Vec3,
    /// Timber sets: a body meets their posts.
    pub sets: Vec<TimberSet>,
    /// Balls along the ways (middle, radius) and the sky seen from the middle of each.
    balls: SkyBalls,
    /// Height of the pool over each column of the grid; NaN where there is none.
    pools: Vec<f32>,
    /// What to draw, until the renderer takes it.
    drawn: Mutex<Option<Mesh>>,
}

/// Where the cave opens: a point at the foot of the slope and the way in.
#[derive(Clone, Copy, Debug)]
pub struct Site {
    pub foot: Vec2,
    pub into: Vec2,
}

/// A steep grassy hillside west of the escarpment: level ground before it, a
/// dirt road 30 m away, and 16 m of hill over the big room.
pub const SITE: Site = Site { foot: Vec2::new(-395.0, -29.0), into: Vec2::new(-std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2) };

impl Site {
    /// `s` metres in and `side` metres to the right.
    pub fn at(&self, s: f32, side: f32) -> Vec2 {
        self.foot + self.into * s + Vec2::new(-self.into.y, self.into.x) * side
    }
}

fn hall(lay: &Layout) -> (CaveSpec, Vec<Lamp>) {
    let site = lay.cave;
    let ground = crate::cliff::h_render(lay, site.foot.x, site.foot.y);
    let p = |s: f32, side: f32, y: f32| {
        let q = site.at(s, side);
        Vec3::new(q.x, ground + y, q.y)
    };
    let mut c = CaveSpec::new(CaveKind::Karst, 21);
    // tests in debug builds only need the shape
    c.cell = if cfg!(debug_assertions) { 0.22 } else { 0.11 };
    c.drip = 0.7;
    c.fine = 0.2;
    c.breakdown = 0.5;
    c.rubble = 0.5;
    let out = site.at(-7.0, 0.0);
    let out = Vec3::new(out.x, crate::cliff::h_render(lay, out.x, out.y), out.y);
    c.routes.push(vec![
        Stop::new(out, 2.6, 4.2),
        Stop::new(p(0.0, 0.0, 0.0), 2.6, 4.4),
        Stop::new(p(8.0, 0.8, -0.6), 2.2, 3.8),
        Stop::new(p(15.0, -1.2, -1.6), 1.6, 3.0),
        Stop::new(p(23.0, -4.0, -2.4), 1.9, 3.4),
        Stop::new(p(32.0, -4.6, -2.6), 1.8, 3.4),
        Stop::new(p(41.0, -1.5, -2.2), 1.3, 2.7),
        Stop::new(p(48.0, 2.5, -2.4), 1.4, 2.7),
    ]);
    c.rooms.push(Room {
        at: p(28.0, 0.0, -2.6),
        size: Vec3::new(18.0, 8.6, 18.0),
        pool: Some(Pool { offset: site.at(0.0, 2.4) - site.foot, radius: 5.4, depth: 2.0, terraces: 4 }),
    });
    c.rooms.push(Room { at: p(48.0, 2.5, -2.4), size: Vec3::new(9.0, 4.0, 9.0), pool: None });
    c.shafts.push(Shaft { at: p(30.0, 3.0, 3.6), radius: 1.4 });
    let lamp = |s: f32, side: f32, y: f32, power: f32| Lamp { at: p(s, side, y), power };
    let lamps = vec![
        lamp(12.5, -1.6, 0.6, 5.0),
        lamp(20.5, -5.6, -0.9, 9.0),
        lamp(34.5, -6.6, -1.0, 12.0),
        lamp(33.0, 5.0, -1.0, 10.0),
        lamp(46.0, 0.2, -1.2, 8.0),
    ];
    (c, lamps)
}

impl Which {
    /// The caves of this island, in the order of their numbers.
    pub fn all(lay: &Layout) -> &'static [Self] {
        if lay.mine.is_some() { &[Self::Hall, Self::Mine] } else { &[Self::Hall] }
    }

    fn plan(self, lay: &Layout) -> Plan {
        let (spec, lamps) = match (self, &lay.mine) {
            (Self::Mine, Some(sites)) => mine::spec(lay, sites),
            _ => hall(lay),
        };
        Plan { spec, lamps }
    }

    /// `p` may be in or near this cave. This does not need the cave itself.
    fn around(self, lay: &Layout, p: Vec2) -> bool {
        match (self, &lay.mine) {
            (Self::Hall, _) => p.distance_squared(lay.cave.at(24.0, 0.0)) < 45.0 * 45.0,
            (Self::Mine, Some([a, b])) => {
                let w = p - a.foot;
                let long = a.foot.distance(b.foot);
                (-12.0..long + 12.0).contains(&w.dot(a.into)) && w.perp_dot(a.into).abs() < 34.0
            }
            (Self::Mine, None) => false,
        }
    }
}

/// Keep the latest exact revision of each cave available to a second host.
/// A different map replaces the entry, never the first host's own Arc.
struct Recent {
    key: u64,
    built: OnceLock<Arc<IslandCave>>,
}

impl Recent {
    fn for_key(slot: &Mutex<Option<Arc<Self>>>, key: u64) -> Arc<Self> {
        let mut latest = slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(c) = latest.as_ref().filter(|c| c.key == key) {
            return Arc::clone(c);
        }
        let next = Arc::new(Self { key, built: OnceLock::new() });
        let old = latest.replace(Arc::clone(&next));
        drop(latest);
        drop(old);
        next
    }
}

impl IslandCave {
    /// The first start cooks a cave and keeps it in a file; later starts read the file until the
    /// cook, the settings or the hill change.
    pub fn get(lay: &Layout, which: Which) -> &Arc<Self> {
        static LATEST: [Mutex<Option<Arc<Recent>>>; 2] = [const { Mutex::new(None) }; 2];
        lay.caves[which as usize].get_or_init(|| {
            let plan = which.plan(lay);
            let key = file::key(lay, which, &plan);
            let entry = Recent::for_key(&LATEST[which as usize], key);
            // Only callers asking for this exact recipe wait for the cook.
            entry.built.get_or_init(|| Arc::new(Self::from_plan(lay, which, plan, key))).clone()
        })
    }

    /// Every cave of this island.
    pub fn all(lay: &Layout) -> Vec<Arc<Self>> {
        Which::all(lay).iter().map(|w| Self::get(lay, *w).clone()).collect()
    }

    /// The cave that `p` may be in. Far from all of them none is cooked.
    pub fn around(lay: &Layout, p: Vec3) -> Option<&Arc<Self>> {
        let which = Which::all(lay).iter().find(|w| w.around(lay, Vec2::new(p.x, p.z)))?;
        Some(Self::get(lay, *which))
    }

    pub(crate) fn load_or_cook(lay: &Layout, which: Which) -> Self {
        let plan = which.plan(lay);
        let key = file::key(lay, which, &plan);
        Self::from_plan(lay, which, plan, key)
    }

    fn from_plan(lay: &Layout, which: Which, plan: Plan, key: u64) -> Self {
        let t = std::time::Instant::now();
        // tests cook unless a folder is named
        let named = !cfg!(test) || std::env::var_os("FP_CACHE_DIR").is_some();
        let path = if named { file::path(which, key) } else { None };
        if let Some(path) = &path {
            if let Some(c) = file::load(path, &plan.spec) {
                crate::load_log::note(&format!("[cave] read from {} in {:?}", path.display(), t.elapsed()));
                return c;
            }
            crate::load_log::note(&format!("[cave] cooking a cave ({which:?}); later starts read it from a file"));
        }
        let c = Self::cook(lay, which, plan);
        if let Some(path) = &path {
            if let Err(e) = file::save(path, file::name(which), &c, true) {
                crate::load_log::note(&format!("[cave] not kept in {}: {e}", path.display()));
            }
        }
        c
    }

    fn cook(lay: &Layout, which: Which, plan: Plan) -> Self {
        let t = std::time::Instant::now();
        let Plan { spec, mut lamps } = plan;
        let ground = |x: f32, z: f32| crate::cliff::h_render(lay, x, z);
        let cave = carve(&spec, Some(&ground)).unwrap_or_else(|e| panic!("cave {which:?}: {e}"));
        crate::load_log::note(&format!("[cave] {} growths, {} stones, {:?} in {:?}", cave.formations.len(), cave.stones.len(), cave.walk, t.elapsed()));
        let g = &cave.grid;
        let hi = g.point(g.n[0] - 1, g.n[1] - 1, g.n[2] - 1);
        let mut pools = vec![f32::NAN; g.n[0] * g.n[2]];
        for v in cave.water.vertices.iter().filter(|v| under(&ground, v.pos)) {
            let i = ((Vec3::from(v.pos) - g.origin) / g.h).round();
            pools[i.x as usize + g.n[0] * i.z as usize] = v.pos[1];
        }
        mine::lanterns(&cave.sets, &cave.grid, &mut lamps);
        let (drawn, mut balls) = draw(&cave, &spec, &lamps, which, &ground);
        let mut c = Self { lo: g.origin, hi, hole: cave.hole, sets: cave.sets, grid: cave.grid, lamps, spec, balls: Vec::new(), pools, drawn: Mutex::new(Some(drawn)) };
        balls.retain(|(p, _)| c.inside(Vec3::new(p[0], p[1], p[2])));
        c.balls = balls;
        c
    }

#[cfg(test)]
    pub fn file_round_trip(&self, lay: &Layout, which: Which, path: &std::path::Path) -> Self {
        file::save(path, file::name(which), self, false).expect("saved");
        file::load(path, &which.plan(lay).spec).expect("read back")
    }

    #[cfg(test)]
    pub fn file_is_whole(&self, path: &std::path::Path) -> bool {
        file::load(path, &self.spec).is_some()
    }

    /// Everything to draw, with the lamps' light baked in. It is large, so it is handed over
    /// once; asking again reads or cooks it anew.
    pub fn mesh(&self, lay: &Layout, which: Which) -> Mesh {
        let kept = self.drawn.lock().ok().and_then(|mut d| d.take());
        kept.or_else(|| Self::load_or_cook(lay, which).drawn.into_inner().ok().flatten()).unwrap_or_default()
    }

    /// The lanterns that hang from the timber or stand on the floor.
    pub fn lanterns(&self) -> Mesh {
        let mut m = Mesh::new();
        for l in self.lamps.iter().filter(|_| !self.sets.is_empty()) {
            let hangs = mine::hangs(&self.sets, l.at);
            mine::lantern(&mut m, l.at, if hangs { 0.30 } else { 0.13 });
        }
        m
    }

    /// The terrain is cut away over this place.
    pub fn hole(&self, x: f32, z: f32) -> bool {
        self.hole.at(x, z)
    }

    /// `p` is under the hill, in the cave's air.
    pub fn inside(&self, p: Vec3) -> bool {
        self.near(p) && !self.hole(p.x, p.z) && self.grid.sample(p) > 0.0
    }

    /// Level of the pool at `p`.
    pub fn water(&self, p: Vec3) -> Option<f32> {
        if !self.near(p) {
            return None;
        }
        let g = &self.grid;
        let i = ((p - g.origin) / g.h).round();
        let y = self.pools[(i.x as usize).min(g.n[0] - 1) + g.n[0] * (i.z as usize).min(g.n[2] - 1)];
        (y > self.grid.origin.y).then_some(y)
    }

    /// Metres from `p` to the nearest post or cap.
    fn timber(&self, p: Vec3) -> f32 {
        let line = |[a, b]: [Vec3; 2]| p.distance(a + (b - a) * ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0));
        let near = self.sets.iter().filter(|s| s.cap[0].distance_squared(p) < 25.0);
        near.map(|s| (line(s.posts[0]).min(line(s.posts[1])) - s.post_radius).min(line(s.cap) - s.cap_radius)).fold(f32::MAX, f32::min)
    }

    /// `p` is in rock or timber.
    pub fn solid(&self, p: Vec3) -> bool {
        self.grid.sample(p).min(self.timber(p)) < 0.05
    }

    /// How far a camera of `radius` can go from `o` towards `d` before rock or ground stops it.
    pub fn ray(&self, lay: &Layout, o: Vec3, d: Vec3, max: f32, radius: f32) -> Option<f32> {
        let mut t = 0.0;
        while t < max {
            let p = o + d * t;
            let room = if self.near(p) { self.grid.sample(p).min(self.timber(p)) } else { p.y - lay.h(p.x, p.z) } - radius;
            if room <= 0.0 {
                return Some(t);
            }
            t += room.clamp(0.02, 0.4);
        }
        None
    }

    /// Any of the terrain square of `size` metres at `w` is cut away.
    pub fn cuts(&self, w: Vec2, size: f32) -> bool {
        let n = (size / self.spec.cell).ceil() as i32;
        w.x + size > self.lo.x
            && w.y + size > self.lo.z
            && w.x < self.hi.x
            && w.y < self.hi.z
            && (0..=n).any(|j| (0..=n).any(|i| self.hole(w.x + size * i as f32 / n as f32, w.y + size * j as f32 / n as f32)))
    }

    /// Draw such a square in small triangles, leaving the hole open.
    pub fn trim(&self, lay: &Layout, w: Vec2, size: f32, tv: &mut Vec<[f32; 3]>, ti: &mut Vec<u32>) {
        trim(lay, w, size, self.spec.cell, &|x, z| self.hole(x, z), tv, ti);
    }

    /// Sky and lamp irradiance are independent channels, including after
    /// each bounce. Sample the same field as the walls instead of tracing
    /// another set of rays through the entire cave with the lamps removed.
    fn seen_sky(spec: &CaveSpec, light: &Light<'_>) -> SkyBalls {
        // balls along the routes, each with the sky seen from its middle
        let mut balls: Vec<(Vec3, f32)> = spec.rooms.iter().map(|r| (r.at + Vec3::Y * r.size.y * 0.35, r.size.x * 0.55)).collect();
        for w in spec.routes.iter().flat_map(|r| r.windows(2)) {
            let n = (w[0].at.distance(w[1].at) / 4.0).ceil().max(2.0);
            for k in 0..n as u32 {
                let p = w[0].at.lerp(w[1].at, k as f32 / n) + Vec3::Y * 1.4;
                balls.push((p, w[0].half_width.max(2.0) + 1.0));
            }
        }
        balls.iter().map(|(p, r)| (p.extend(*r).to_array(), light.at(*p, Vec3::Y).sky)).collect()
    }

    /// Shader constants of these caves: the look's settings, the lamps, and how much sky moving
    /// things see in there (`cave_sky`).
    pub fn wgsl(caves: &[Arc<Self>]) -> String {
        let vec4 = |v: [f32; 4]| format!("vec4f({:.3}, {:.3}, {:.3}, {:.3})", v[0], v[1], v[2], v[3]);
        let list = |name: &str, kind: &str, all: Vec<String>| format!("const {name} = array<{kind}, {}>({});\n", all.len(), all.join(", "));
        let each = |f: &dyn Fn(&Self) -> String| caves.iter().map(|c| f(c)).collect::<Vec<_>>();
        // from where to where each cave's entries lie in the common list
        let spans = |len: &dyn Fn(&Self) -> usize| {
            let mut from = 0;
            let span = |c: &Arc<Self>| {
                let to = from + len(c);
                format!("vec2i({}, {to})", std::mem::replace(&mut from, to))
            };
            caves.iter().map(span).collect::<Vec<_>>()
        };
        let lamps = caves.iter().flat_map(|c| &c.lamps);
        let balls = || caves.iter().flat_map(|c| &c.balls);
        [
            format!("const CAVES: i32 = {};\n", caves.len()),
            list("CAVE_KIND", "u32", each(&|c| format!("{}u", c.spec.kind as u32))),
            list("CAVE_ROCK", "u32", each(&|c| format!("{}u", c.spec.rock as u32))),
            list("CAVE_SEED", "u32", each(&|c| format!("{}u", c.spec.seed as u32))),
            list("CAVE_LO", "vec4f", each(&|c| vec4(c.lo.extend(0.0).to_array()))),
            list("CAVE_HI", "vec4f", each(&|c| vec4(c.hi.extend(0.0).to_array()))),
            list("CAVE_LAMPS", "vec2i", spans(&|c| c.lamps.len())),
            list("CAVE_LAMP", "vec4f", lamps.map(|l| vec4(l.at.extend(l.power).to_array())).collect()),
            list("CAVE_BALLS", "vec2i", spans(&|c| c.balls.len())),
            list("CAVE_BALL", "vec4f", balls().map(|b| vec4(b.0)).collect()),
            list("CAVE_BALL_SKY", "f32", balls().map(|b| format!("{:.4}", b.1)).collect()),
            "fn cave_sky(p: vec3f) -> f32 {
    for (var c = 0; c < CAVES; c++) {
        if (any(p < CAVE_LO[c].xyz) || any(p > CAVE_HI[c].xyz)) { continue; }
        var sum = 0.0;
        var all = 0.0;
        for (var i = CAVE_BALLS[c].x; i < CAVE_BALLS[c].y; i++) {
            let b = CAVE_BALL[i];
            let w = max(1.0 - distance(p, b.xyz) / b.w, 0.0);
            sum += w * CAVE_BALL_SKY[i];
            all += w;
        }
        if (all > 0.0) { return mix(1.0, sum / all, clamp(all * 5.0, 0.0, 1.0)); }
    }
    return 1.0;
}
"
            .into(),
        ]
        .concat()
    }

    /// `p` is within the box around the cave.
    pub fn near(&self, p: Vec3) -> bool {
        p.cmpge(self.lo).all() && p.cmple(self.hi).all()
    }

    /// Floor under a body at `p`, how far it is clear of the walls and the
    /// way back in. `None` when `p` is in rock or not in the cave.
    pub fn probe(&self, lay: &Layout, p: Vec3) -> Option<(f32, f32, Vec2)> {
        if !self.near(p) || !(self.hole(p.x, p.z) || p.y < lay.h(p.x, p.z) - 0.6) {
            return None;
        }
        let g = &self.grid;
        // start at knee height, or the first air above the feet
        let mut y = p.y + 0.55;
        let mut tries = 0;
        while g.sample(Vec3::new(p.x, y, p.z)) <= 0.0 {
            y += 0.15;
            tries += 1;
            if tries > 4 {
                return None;
            }
        }
        while y > self.lo.y {
            let d = g.sample(Vec3::new(p.x, y, p.z));
            if d <= 0.0 {
                break;
            }
            y -= d.clamp(0.02, 0.5);
        }
        // walls at chest and head height; the floor itself does not push
        let (mut clear, mut inward) = (f32::MAX, Vec2::ZERO);
        for up in [0.75, 1.25, 1.65] {
            let q = Vec3::new(p.x, p.y.max(y) + up, p.z);
            let d = g.sample(q);
            if d < clear {
                let n = g.gradient(q);
                clear = d;
                inward = Vec2::new(n.x, n.z).normalize_or_zero();
            }
        }
        for [foot, head] in self.sets.iter().flat_map(|s| s.posts.map(|p| (p, s.post_radius))).map(|(p, r)| [p[0].extend(r), p[1].extend(r)]) {
            let t = ((p.y + 1.0 - foot.y) / (head.y - foot.y)).clamp(0.0, 1.0);
            let post = foot.lerp(head, t);
            let d = Vec2::new(p.x - post.x, p.z - post.z);
            let room = d.length() - post.w;
            if room < clear && (foot.y - 0.5..head.y).contains(&p.y) {
                clear = room;
                inward = d.normalize_or_zero();
            }
        }
        Some((y, clear, inward))
    }

    /// The nearest lamps to `eye`, for moving things: place and power.
    pub fn lamp_lights(&self, eye: Vec3) -> Vec<[f32; 4]> {
        let mut near: Vec<&Lamp> = self.lamps.iter().collect();
        near.sort_by(|a, b| a.at.distance_squared(eye).total_cmp(&b.at.distance_squared(eye)));
        near.iter().take(5).map(|l| [l.at.x, l.at.y, l.at.z, l.power * std::f32::consts::PI / 9.0]).collect()
    }
}

/// Under the hill, where a drain or a pool may stand.
fn under(ground: &dyn Fn(f32, f32) -> f32, p: [f32; 3]) -> bool {
    ground(p[0], p[2]) > p[1] + 0.5
}

/// The cave's surfaces as one mesh, lit.
fn draw(cave: &Cave, spec: &CaveSpec, lamps: &[Lamp], which: Which, ground: &dyn Fn(f32, f32) -> f32) -> (Mesh, SkyBalls) {
    let number = which as u32 as f32 * KINDS;
    let t = std::time::Instant::now();
    let light = Light::bake(&cave.grid, lamps, 0.30);
    let mut m = Mesh::new();
    let mut add = |vs: Vec<Vertex>, is: &[u32]| {
        let base = m.vertices.len() as u32;
        m.vertices.extend(vs);
        m.indices.extend(is.iter().map(|i| i + base));
    };
    let turn = |v: &foreplay_caves::Vertex, what: f32| Vertex {
        pos: v.pos,
        normal: v.normal,
        uv: [v.bed, v.fresh],
        color: [v.open, v.calcite, v.wet, v.dirt],
        mat: mat::CAVE,
        aux: number + what,
        ..Vertex::default()
    };
    for t in &cave.tiles {
        let p = &t.levels[0];
        let vs = p.vertices.iter().map(|v| {
            let mut w = turn(v, WALL);
            // where it meets the land it is earth like the land: dirt from 1 to 2 says how much
            let [x, y, z] = v.pos;
            let earth = crate::noise::smoothstep(-0.90, -0.15, y - ground(x, z));
            w.color[3] += (2.0 - w.color[3]) * earth;
            w.color[2] *= 1.0 - earth;
            w
        });
        add(vs.collect(), &p.indices);
    }
    for (p, f) in cave.dripstone.iter().zip(&cave.formations) {
        let p = &p[usize::from(f.length < 0.6 && f.kind != Growth::Stalagmite).min(p.len() - 1)];
        add(p.vertices.iter().map(|v| turn(v, GROWTH)).collect(), &p.indices);
    }
    for s in &cave.stones {
        let r = Mat3::from_rotation_y(s.yaw);
        let rock = &cave.kit[s.kit];
        if s.scale < 0.05 {
            continue; // grit is in the shader
        }
        let last = rock.lods.len() - 1;
        // out before the mouth they are as dusty as the ground they lie on
        let dusty = if under(ground, s.at.to_array()) { 0.0 } else { 1.55 };
        let l = &rock.lods[if s.scale > 0.7 { last.min(2) } else { last }];
        let vs = l.vertices.iter().map(|v| {
            let n = r * Vec3::from(v.normal);
            Vertex {
                pos: (r * Vec3::from(v.pos) * s.scale + s.at).to_array(),
                normal: n.to_array(),
                uv: [v.uv[0], v.uv[1]],
                color: [v.aux * 0.8, 0.0, 0.25, (((n.y - 0.35) / 0.6).clamp(0.0, 1.0) * 0.45).max(dusty)],
                mat: mat::CAVE,
                aux: number + WALL,
                ..Vertex::default()
            }
        });
        add(vs.collect(), &l.indices);
    }
    // timber and rails; the second level still has round logs
    for w in &cave.works {
        let p = &w[1.min(w.len() - 1)];
        let what = if p.part == Part::Iron { IRON } else { TIMBER };
        add(p.vertices.iter().map(|v| turn(v, what)).collect(), &p.indices);
    }
    for l in lamps.iter().filter(|l| !cave.sets.is_empty() && !mine::hangs(&cave.sets, l.at)) {
        let mut p = mine::stand(l.at);
        p.vertices.iter_mut().for_each(|v| v.aux = number + TIMBER);
        add(p.vertices, &p.indices);
    }
    // the pool, with its depth in the first colour channel
    let g = &cave.grid;
    let deep = |p: Vec3| {
        let mut d = 0.0;
        while d < 3.0 && g.sample(p - Vec3::Y * d) > 0.0 {
            d += 0.06;
        }
        d
    };
    let water = cave.water.vertices.iter().map(|v| {
        let mut w = turn(v, WATER);
        w.color[0] = deep(Vec3::from(v.pos) - Vec3::Y * 0.02);
        w
    });
    let inside = |t: &&[u32]| t.iter().all(|i| under(ground, cave.water.vertices[*i as usize].pos));
    let wet: Vec<u32> = cave.water.indices.chunks_exact(3).filter(inside).flatten().copied().collect();
    add(water.collect(), &wet);
    // light every vertex, on all cores
    let per = m.vertices.len().div_ceil(std::thread::available_parallelism().map_or(1, usize::from)).max(1);
    std::thread::scope(|s| {
        for part in m.vertices.chunks_mut(per) {
            let light = &light;
            s.spawn(move || {
                for v in part {
                    let l = light.at(Vec3::from(v.pos), Vec3::from(v.normal));
                    v.wind = l.lamp;
                    v.ao = l.sky;
                }
            });
        }
    });
    crate::load_log::note(&format!(
        "[cave] {} triangles (stones of {:?}), lit in {:?}",
        m.triangle_count(),
        cave.kit[0].lods.iter().map(|l| l.indices.len() / 3).collect::<Vec<_>>(),
        t.elapsed()
    ));
    (m, IslandCave::seen_sky(spec, &light))
}

/// The terrain square of `size` metres at `w` in triangles of `cell` metres, open where `hole` is.
pub fn trim(lay: &Layout, w: Vec2, size: f32, cell: f32, hole: &dyn Fn(f32, f32) -> bool, tv: &mut Vec<[f32; 3]>, ti: &mut Vec<u32>) {
    let n = (size / cell).ceil() as u32;
    let at = |i: u32, j: u32| w + Vec2::new(i as f32, j as f32) * (size / n as f32);
    let base = tv.len() as u32;
    for j in 0..=n {
        for i in 0..=n {
            let q = at(i, j);
            tv.push([q.x, crate::cliff::h_render(lay, q.x, q.y), q.y]);
        }
    }
    for j in 0..n {
        for i in 0..n {
            let open = [(0, 0), (1, 0), (0, 1), (1, 1)].iter().all(|(a, b)| {
                let q = at(i + a, j + b);
                hole(q.x, q.y)
            });
            if open {
                continue;
            }
            let a = base + j * (n + 1) + i;
            let (b, c, d) = (a + 1, a + n + 1, a + n + 2);
            ti.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
}
