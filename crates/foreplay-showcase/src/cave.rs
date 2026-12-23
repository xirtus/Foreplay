//! The island's cave: a limestone cavern that opens in a hillside. CaveForge
//! (`foreplay-caves`) cooks the rock, the dripstone and the pool as one
//! volume against the drawn terrain, the terrain leaves its mouth open
//! ([`IslandCave::hole`]), and the same distance grid gives walking,
//! cameras and baked lamp light.

use crate::layout::Layout;
use crate::mesh::{mat, Mesh, Vertex};
use bevy_math::{Mat3, Vec2, Vec3};
use foreplay_caves::light::{Lamp, Light};
use foreplay_caves::{carve, Cave, Hole, CaveKind, CaveSpec, Growth, Pool, Room, Shaft, Stop};
use foreplay_quarry::grid::Grid;
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) mod file;

/// What a cave vertex is (`Vertex::aux`, material [`mat::CAVE`]).
const WALL: f32 = 0.0;
const GROWTH: f32 = 1.0;
const WATER: f32 = 2.0;

pub struct IslandCave {
    /// Distance to the rock, positive in the air.
    pub grid: Grid,
    hole: Hole,
    pub lamps: Vec<Lamp>,
    pub spec: CaveSpec,
    pub lo: Vec3,
    pub hi: Vec3,
    sky_src: String,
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

fn spec(lay: &Layout) -> (CaveSpec, Vec<Lamp>) {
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
        pool: Some(Pool { offset: site.at(0.0, 2.4) - site.foot, radius: 5.4, depth: 1.8, terraces: 4 }),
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

impl IslandCave {
    /// The one cave of the island. The first start cooks it and keeps it in a file; later starts
    /// read the file until the cook, the settings or the hill change.
    pub fn get(lay: &Layout) -> &'static Arc<Self> {
        static CAVE: OnceLock<Arc<IslandCave>> = OnceLock::new();
        CAVE.get_or_init(|| Arc::new(Self::load_or_cook(lay)))
    }

    pub(crate) fn load_or_cook(lay: &Layout) -> Self {
        let t = std::time::Instant::now();
        let (spec, lamps) = spec(lay);
        // tests always cook
        let path = if cfg!(test) { None } else { file::path(lay, &spec, &lamps) };
        if let Some(path) = &path {
            if let Some(c) = file::load(path, &spec, &lamps) {
                eprintln!("[cave] read from {} in {:?}", path.display(), t.elapsed());
                return c;
            }
            eprintln!("[cave] cooking the island's cave; later starts read it from a file");
        }
        let c = Self::cook(lay, spec, lamps);
        if let Some(path) = &path {
            if let Err(e) = file::save(path, &c) {
                eprintln!("[cave] not kept in {}: {e}", path.display());
            }
        }
        c
    }

    fn cook(lay: &Layout, spec: CaveSpec, lamps: Vec<Lamp>) -> Self {
        let t = std::time::Instant::now();
        let ground = |x: f32, z: f32| crate::cliff::h_render(lay, x, z);
        let cave = carve(&spec, Some(&ground)).expect("the island's cave");
        eprintln!("[cave] {} growths, {} stones, {:?} in {:?}", cave.formations.len(), cave.stones.len(), cave.walk, t.elapsed());
        let g = &cave.grid;
        let hi = g.point(g.n[0] - 1, g.n[1] - 1, g.n[2] - 1);
        let mut pools = vec![f32::NAN; g.n[0] * g.n[2]];
        for v in &cave.water.vertices {
            let i = ((Vec3::from(v.pos) - g.origin) / g.h).round();
            pools[i.x as usize + g.n[0] * i.z as usize] = v.pos[1];
        }
        let drawn = draw(&cave, &lamps);
        let mut c = Self { lo: g.origin, hi, hole: cave.hole, grid: cave.grid, lamps, spec, sky_src: String::new(), pools, drawn: Mutex::new(Some(drawn)) };
        c.sky_src = c.write_sky();
        c
    }

    #[cfg(test)]
    pub fn file_round_trip(&self, lay: &Layout, path: &std::path::Path) -> Self {
        file::save(path, self).expect("saved");
        let (spec, lamps) = spec(lay);
        file::load(path, &spec, &lamps).expect("read back")
    }

    #[cfg(test)]
    pub fn file_is_whole(lay: &Layout, path: &std::path::Path) -> bool {
        let (spec, lamps) = spec(lay);
        file::load(path, &spec, &lamps).is_some()
    }

    /// Everything to draw, with the lamps' light baked in. It is large, so it is handed over
    /// once; asking again reads or cooks it anew.
    pub fn mesh(&self, lay: &Layout) -> Mesh {
        let kept = self.drawn.lock().ok().and_then(|mut d| d.take());
        kept.or_else(|| Self::load_or_cook(lay).drawn.into_inner().ok().flatten()).unwrap_or_default()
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

    /// How far a camera of `radius` can go from `o` towards `d` before rock or ground stops it.
    pub fn ray(&self, lay: &Layout, o: Vec3, d: Vec3, max: f32, radius: f32) -> Option<f32> {
        let mut t = 0.0;
        while t < max {
            let p = o + d * t;
            let room = if self.near(p) { self.grid.sample(p) } else { p.y - lay.h(p.x, p.z) } - radius;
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
        let n = (size / self.spec.cell).ceil() as u32;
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
                if [(0, 0), (1, 0), (0, 1), (1, 1)].iter().all(|(a, b)| {
                    let q = at(i + a, j + b);
                    self.hole(q.x, q.y)
                }) {
                    continue;
                }
                let a = base + j * (n + 1) + i;
                let (b, c, d) = (a + 1, a + n + 1, a + n + 2);
                ti.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
    }

    /// Shader constants: the look's settings, the lamps, and how much sky
    /// moving things see in here (`cave_sky`).
    pub fn sky_wgsl(&self) -> &str {
        &self.sky_src
    }

    fn write_sky(&self) -> String {
        use std::fmt::Write;
        let light = Light::bake(&self.grid, &[], 0.30);
        let mut lamps = String::new();
        for l in &self.lamps {
            let _ = write!(lamps, "vec4f({:.3}, {:.3}, {:.3}, {:.3}), ", l.at.x, l.at.y, l.at.z, l.power);
        }
        // balls along the routes, each with the sky seen from its middle
        let mut balls: Vec<(Vec3, f32)> = self.spec.rooms.iter().map(|r| (r.at + Vec3::Y * r.size.y * 0.35, r.size.x * 0.55)).collect();
        for w in self.spec.routes.iter().flat_map(|r| r.windows(2)) {
            for t in [0.0, 0.5] {
                let p = w[0].at.lerp(w[1].at, t) + Vec3::Y * 1.4;
                balls.push((p, w[0].half_width.max(2.0) + 1.0));
            }
        }
        balls.retain(|b| self.inside(b.0));
        let (mut at, mut sky) = (String::new(), String::new());
        for (p, r) in &balls {
            let _ = write!(at, "vec4f({:.2}, {:.2}, {:.2}, {r:.2}), ", p.x, p.y, p.z);
            let _ = write!(sky, "{:.4}, ", light.at(*p, Vec3::Y).sky);
        }
        let (mid, far) = ((self.lo + self.hi) * 0.5, (self.hi - self.lo).length() * 0.5);
        format!(
            "
const CAVE_KIND: u32 = {}u;
const CAVE_ROCK: u32 = {}u;
const CAVE_SEED: u32 = {}u;
const CAVE_LAMPS: i32 = {};
const CAVE_LAMP = array<vec4f, {}>({lamps});
const CAVE_BALL = array<vec4f, {}>({at});
const CAVE_BALL_SKY = array<f32, {}>({sky});
fn cave_sky(p: vec3f) -> f32 {{
    if (distance(p, vec3f({:.2}, {:.2}, {:.2})) > {far:.2}) {{ return 1.0; }}
    var sum = 0.0;
    var all = 0.0;
    for (var i = 0; i < {}; i++) {{
        let b = CAVE_BALL[i];
        let w = max(1.0 - distance(p, b.xyz) / b.w, 0.0);
        sum += w * CAVE_BALL_SKY[i];
        all += w;
    }}
    if (all <= 0.0) {{ return 1.0; }}
    return mix(1.0, sum / all, clamp(all * 5.0, 0.0, 1.0));
}}
",
            self.spec.kind as u32,
            self.spec.rock as u32,
            self.spec.seed as u32,
            self.lamps.len(),
            self.lamps.len(),
            balls.len(),
            balls.len(),
            mid.x,
            mid.y,
            mid.z,
            balls.len(),
        )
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
        Some((y, clear, inward))
    }

    /// Lamps for moving things: place and power.
    pub fn lamp_lights(&self) -> Vec<[f32; 4]> {
        self.lamps.iter().map(|l| [l.at.x, l.at.y, l.at.z, l.power * std::f32::consts::PI / 9.0]).collect()
    }
}

/// The cave's surfaces as one mesh, lit.
fn draw(cave: &Cave, lamps: &[Lamp]) -> Mesh {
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
        aux: what,
        ..Vertex::default()
    };
    for t in &cave.tiles {
        let p = &t.levels[0];
        add(p.vertices.iter().map(|v| turn(v, WALL)).collect(), &p.indices);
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
        let l = &rock.lods[if s.scale > 0.7 { last.min(2) } else { last }];
        let vs = l.vertices.iter().map(|v| {
            let n = r * Vec3::from(v.normal);
            Vertex {
                pos: (r * Vec3::from(v.pos) * s.scale + s.at).to_array(),
                normal: n.to_array(),
                uv: [v.uv[0], v.uv[1]],
                color: [v.aux * 0.8, 0.0, 0.25, ((n.y - 0.35) / 0.6).clamp(0.0, 1.0) * 0.45],
                mat: mat::CAVE,
                aux: WALL,
                ..Vertex::default()
            }
        });
        add(vs.collect(), &l.indices);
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
    add(water.collect(), &cave.water.indices);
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
    eprintln!(
        "[cave] {} triangles (stones of {:?}), lit in {:?}",
        m.triangle_count(),
        cave.kit[0].lods.iter().map(|l| l.indices.len() / 3).collect::<Vec<_>>(),
        t.elapsed()
    );
    m
}
