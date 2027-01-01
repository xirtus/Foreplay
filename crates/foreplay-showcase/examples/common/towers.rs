//! The rock towers of `ski_stills`: a face of TerrainForge with [`Chasm`] standing in it, and winter on all of it. The
//! snow round them is no sheet, as it lies in roofs, has holes and hangs over edges: it and the rock are one body, kept
//! as distances in small cells, and drawn as its skin.
use crate::photo::{Camera, Scene, Stuff};
use crate::set::Set;
use crate::sheets::smooth;
use crate::{DT, Run, num};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_people::playing::Athlete;
use foreplay_powder::chasm::Chasm;
use foreplay_powder::mountain::{Mountain, Tree, Winter};
use foreplay_powder::spray::Limb;
use foreplay_quarry::grid::{Grid, layers};
use foreplay_quarry::mesh::nets;
use foreplay_snow::cover::{Column, Land};

pub struct Towers {
    pub rock: Chasm,
    near: Mountain,
    /// The same winter if every ledge went on a little way past its edge: snow lies as deep there as anywhere.
    ledge: Mountain,
    /// Metres to the next drop, for each point of the near ground, as far as it matters.
    brink: Vec<f32>,
    /// How wide the ledge is that it belongs to, the same way.
    room: Vec<f32>,
    far: Mountain,
    /// Metres from the rock in every cell of the box round them.
    solid: Grid,
}

/// How far the towers' own ground reaches, X and Z, and over how many metres it becomes the face.
const REACH: [[f32; 2]; 2] = [[-20.0, 20.0], [-18.0, 22.0]];
const BLEND: f32 = 3.0;
/// The box that is drawn as a body.
const LO: Vec3 = Vec3::new(-11.0, -19.0, -10.0);
const HI: Vec3 = Vec3::new(11.0, 5.5, 13.0);

/// So far the sheet of snow round the body reaches into it, metres.
const RIM: f32 = 0.35;

/// A step in the rock from this height on is a drop, and snow is rounded off so near to one, metres.
const DROP: f32 = 1.2;
const EASE: f32 = 1.1;

/// The face falls like this round the towers, as a tangent.
const FALL: f32 = 0.84;

/// The face seen as a whole: a drop between two of its points runs in a line there, not in teeth.
fn whole(far: &Mountain, x: f32, z: f32) -> Column {
    const PART: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    let mut all = Column { bed: 0.0, depth: 0.0, rho: 0.0, loose: 0.0 };
    for (k, w) in (0..25).map(|k| (k, PART[k % 5] * PART[k / 5])) {
        let c = far.column(x + (k % 5) as f32 * far.cell - 2.0 * far.cell, z + (k / 5) as f32 * far.cell - 2.0 * far.cell);
        all = Column { bed: all.bed + c.bed * w, depth: all.depth + c.depth * w, rho: all.rho + c.rho * w, loose: all.loose + c.loose * w };
    }
    all
}

fn plane(far: &Mountain, x: f32, z: f32) -> f32 {
    let w = smooth(9.0, 16.0, x.hypot(0.9 * (z - 2.0)));
    -FALL * z * (1.0 - w) + if w > 0.0 { whole(far, x, z).bed * w } else { 0.0 }
}

impl Towers {
    /// Where the face is most like the hill they stand on.
    pub fn on(mut far: Mountain) -> Self {
        let size = far.n as f32 * far.cell;
        let mut best = (f32::MAX, Vec3::ZERO);
        for i in 0..60 {
            for j in 0..60 {
                let at = far.from + Vec2::new(0.25 + 0.5 * i as f32 / 59.0, 0.25 + 0.45 * j as f32 / 59.0) * size;
                let off: Vec<f32> = (0..121).map(|k| {
                    let (x, z) = ((k % 11 - 5) as f32 * 3.4, (k / 11 - 5) as f32 * 3.4);
                    far.column(at.x + x, at.y + z + 2.0).bed + FALL * (z + 2.0)
                }).collect();
                let mean = off.iter().sum::<f32>() / off.len() as f32;
                let rough = (off.iter().map(|o| (o - mean).powi(2)).sum::<f32>() / off.len() as f32).sqrt();
                if rough < best.0 {
                    best = (rough, Vec3::new(at.x, mean, at.y));
                }
            }
        }
        eprintln!("towers at {:.0} on the face, {:.1} m off a plane", best.1, best.0);
        far.shift(-best.1);
        let rock = Chasm::default();
        let (n, cell) = (321usize, 0.125);
        let from = Vec2::new(REACH[0][0], REACH[1][0]);
        let heights: Vec<f32> = (0..n * n).map(|k| {
            let (x, z) = ((k % n) as f32 * cell + from.x, (k / n) as f32 * cell + from.y);
            rock.high(x, z, plane(&far, x, z))
        }).collect();
        let winter = Winter { depth: num("DEPTH", 2.0), rho: num("RHO", 65.0), evens: num("EVENS", 1.0), holds: Winter::FACE.holds, gaps: 0.0, weak: None, ..Winter::default() };
        let near = Mountain::new(heights.clone(), n, cell, from, winter);
        // A crack that snow hides is no edge.
        let shut = Chasm { split: false, ..rock };
        let heights: Vec<f32> = (0..n * n).map(|k| {
            let (x, z) = ((k % n) as f32 * cell + from.x, (k / n) as f32 * cell + from.y);
            shut.high(x, z, plane(&far, x, z))
        }).collect();
        // What lies past an edge by less than this counts as the ledge it falls from.
        const PAST: i32 = 10;
        let (mut wider, mut brink) = (heights.clone(), vec![EASE; n * n]);
        let ring: Vec<(i32, i32, f32)> = (-PAST..=PAST).flat_map(|b| (-PAST..=PAST).map(move |a| (a, b, ((a * a + b * b) as f32).sqrt() * cell))).filter(|r| r.2 <= PAST as f32 * cell).collect();
        for k in 0..n * n {
            for (a, b, off) in &ring {
                let (i, j) = ((k % n) as i32 + a, (k / n) as i32 + b);
                if i < 0 || j < 0 || i >= n as i32 || j >= n as i32 {
                    continue;
                }
                let there = heights[j as usize * n + i as usize];
                // Land as steep as this whole face is no drop.
                if there - heights[k] > DROP + 1.2 * off {
                    wider[k] = wider[k].max(there);
                } else if heights[k] - there > DROP + 1.2 * off {
                    brink[k] = brink[k].min(*off);
                }
            }
        }
        // On a ledge narrower than a hand is long hardly any snow stays.
        let room: Vec<f32> = (0..n * n).map(|k| ring.iter().filter(|r| r.2 < 0.7).filter_map(|(a, b, _)| {
            let (i, j) = ((k % n) as i32 + a, (k / n) as i32 + b);
            (i >= 0 && j >= 0 && i < n as i32 && j < n as i32 && (heights[j as usize * n + i as usize] - heights[k]).abs() < DROP).then(|| brink[j as usize * n + i as usize])
        }).fold(0.0, f32::max)).collect();
        let ledge = Mountain::new(wider.clone(), n, cell, from, winter);
        let mut solid = Grid::new(LO, HI, if num("QUICK", 0.0) > 0.0 { 0.12 } else { num("CELL", 0.06) });
        let ([nx, ny, _], origin, h) = (solid.n, solid.origin, solid.h);
        if num("BODY", 1.0) > 0.0 {
            layers(&mut solid.v, nx * ny, |k, layer| {
                for x in 0..nx {
                    let (px, pz) = (origin.x + x as f32 * h, origin.z + k as f32 * h);
                    let land = plane(&far, px, pz);
                    for y in 0..ny {
                        layer[x + nx * y] = rock.solid(Vec3::new(px, origin.y + y as f32 * h, pz), land);
                    }
                }
            });
        }
        Self { rock, near, ledge, brink, room, far, solid }
    }

    /// Firs that found a hold on the face, in little groups, and more of them where it runs out below.
    pub fn trees(&self) -> Vec<Tree> {
        let mut all = vec![];
        let edge = self.far.n as f32 * self.far.cell;
        for i in 0..70 {
            for j in 0..70 {
                let dice = |k: f32| crate::noise(Vec3::new(i as f32 * 1.37 + 0.2, j as f32 * 1.91 + 0.4, k));
                let p = self.far.from + Vec2::new((i as f32 + dice(1.0)) / 70.0, (j as f32 + dice(3.0)) / 70.0) * edge;
                let steep = self.far.down(p.x, p.y).length();
                let grows = crate::noise(Vec3::new(p.x / 16.0, 5.0, p.y / 16.0)) + 0.004 * p.y.max(0.0);
                // None on what slides off the towers, and none before the camera that looks up at them from below.
                let clear = p.length() < 24.0 || p.distance(Vec2::new(num("EYE_X", 9.0), num("EYE_Z", 26.0))) < 8.0;
                if clear || steep > 1.35 || grows + 0.3 * (dice(5.0) - 0.5) < 0.62 {
                    continue;
                }
                all.push(Tree { at: Vec3::new(p.x, self.far.column(p.x, p.y).bed, p.y), size: 0.16 + 0.34 * dice(7.0) + 0.15 * smooth(20.0, 120.0, p.y), kind: (dice(9.0) * 997.0) as u32 });
            }
        }
        all
    }

    /// How much of the ground is the towers' own there.
    fn own(x: f32, z: f32) -> f32 {
        let inside = (x - REACH[0][0]).min(REACH[0][1] - x).min(z - REACH[1][0]).min(REACH[1][1] - z) - 0.5;
        smooth(0.0, BLEND, inside)
    }

    /// Whether snow lies over the crack there.
    fn spans(&self, x: f32, z: f32) -> bool {
        let near = |by: f32| self.near.hides(x + by, z) || self.near.hides(x, z + by);
        (x - self.rock.middle(z)).abs() < 1.6 && z > self.rock.step && z < self.rock.cliff && (near(0.0) || near(0.15) || near(-0.15))
    }

    /// How high the snow is drawn right beside the roof of the crack. The rock leans in under it there, and in the snow
    /// that they fall through lies a trench over that, which would show everybody where the crack is. So it is as high as
    /// on the ledge, as long as the roof next to it holds.
    fn level(&self, run: &Run, x: f32, z: f32) -> Option<f32> {
        if z >= self.rock.cliff - 0.8 || (x - self.rock.middle(z)).abs() > 2.0 {
            return None;
        }
        let c = self.near.column(x, z);
        let ledge = self.ledge.column(x, z);
        if ledge.bed - c.bed <= 0.0 || ledge.bed - c.bed > 2.5 {
            return None;
        }
        let roof = (0..40).map(|k| {
            let (turn, off) = (k as f32 * std::f32::consts::TAU / 8.0, 0.16 * (1 + k / 8) as f32);
            (x + off * turn.cos(), z + off * turn.sin())
        }).find(|p| self.near.hides(p.0, p.1))?;
        let holds = |(x, z): (f32, f32)| run.cover.column(&run.slope, x, z).top() > run.slope.column(x, z).top() - 0.08;
        (holds(roof) && holds((x, z))).then(|| ledge.top())
    }

    /// The towers' own ground: as deep in snow up to every edge as pillows are, and round there.
    fn close(&self, x: f32, z: f32) -> Column {
        // What blew into the open gaps has long run out as far as it runs, and lies.
        let c = Column { loose: 0.0, ..self.near.column(x, z) };
        let ledge = self.ledge.column(x, z);
        let q = ((Vec2::new(x, z) - self.near.from) / self.near.cell).round().clamp(Vec2::ZERO, Vec2::splat(self.near.n as f32 - 1.0));
        let k = q.y as usize * self.near.n + q.x as usize;
        let far = 1.0 - (self.brink[k] / EASE).min(1.0);
        let wide = (self.room[k] / EASE).min(1.0);
        let deep = ledge.depth * wide * (0.35 + 0.65 * (1.0 - far * far).sqrt());
        if self.spans(x, z) {
            // The roof of the crack is as high as the snow on both sides. Where it meets the walls there is rock under it.
            let top = ledge.bed + deep;
            let bed = if ledge.bed - c.bed < 1.0 { c.bed } else { c.bed.max(top - deep.max(1.0)) };
            return Column { bed, depth: top - bed, ..c };
        }
        if ledge.bed - c.bed > 0.25 || ledge.depth <= c.depth {
            return c;
        }
        Column { depth: c.depth.max(deep), ..c }
    }

    /// How far inside the box of the body a place is, metres; the slope behind climbs out through its lid.
    fn inside(&self, p: Vec3) -> f32 {
        (p.x - LO.x).min(HI.x - p.x).min(p.z - LO.z).min(HI.z - p.z).min(HI.y - p.y)
    }

    /// Whether the body shows the snow there, and the sheet need not.
    pub fn within(&self, p: Vec3) -> bool {
        self.inside(p) > RIM
    }

    /// The sheet dives under the body along its rim, so that no step shows where one becomes the other.
    pub fn dive(&self, p: Vec3) -> f32 {
        let d = self.inside(p);
        0.025 * smooth(-1.5, 0.0, d) - 0.075 * smooth(0.0, RIM, d)
    }
}

impl Land for Towers {
    fn column(&self, x: f32, z: f32) -> Column {
        let w = Self::own(x, z);
        if w >= 1.0 {
            return self.close(x, z);
        }
        let far = whole(&self.far, x, z);
        if w <= 0.0 {
            return far;
        }
        let near = self.close(x, z);
        let mix = |a: f32, b: f32| a + (b - a) * w;
        Column { bed: mix(far.bed, near.bed), depth: mix(far.depth, near.depth), rho: mix(far.rho, near.rho), loose: mix(far.loose, near.loose) }
    }

    fn hollow(&self, x: f32, z: f32) -> Option<Column> {
        if Self::own(x, z) < 1.0 {
            return None;
        }
        self.near.hollow(x, z).or_else(|| {
            let c = self.near.column(x, z);
            (self.spans(x, z) && self.ledge.column(x, z).bed - c.bed >= 1.0).then_some(Column { depth: c.depth.min(0.3), ..c })
        })
    }
}

/// Every value becomes the mean of its neighbours along one way.
fn spread(g: &mut Grid) {
    let [nx, ny, nz] = g.n;
    let of = |a: f32, b: f32, c: f32| 0.25 * a + 0.5 * b + 0.25 * c;
    layers(&mut g.v, nx * ny, |_, l| {
        for y in 0..ny {
            let row = &mut l[y * nx..(y + 1) * nx];
            let mut last = row[0];
            for x in 1..nx - 1 {
                let was = row[x];
                row[x] = of(last, was, row[x + 1]);
                last = was;
            }
        }
        let mut last = l[..nx].to_vec();
        for y in 1..ny - 1 {
            for x in 0..nx {
                let was = l[y * nx + x];
                l[y * nx + x] = of(last[x], was, l[(y + 1) * nx + x]);
                last[x] = was;
            }
        }
    });
    let mut last = g.v[..nx * ny].to_vec();
    for z in 1..nz - 1 {
        let (a, b) = g.v.split_at_mut((z + 1) * nx * ny);
        for ((v, l), next) in a[z * nx * ny..].iter_mut().zip(&mut last).zip(&b[..nx * ny]) {
            let was = *v;
            *v = of(*l, was, *next);
            *l = was;
        }
    }
}

/// Snow and rock as they are now. Snow gives way round `limbs` in it, and round the lens at `eye`.
pub fn body(s: &mut Set, run: &Run, t: &Towers, limbs: &[Limb], eye: Vec3) {
    let mut g = t.solid.clone();
    let ([nx, ny, nz], origin, h) = (g.n, g.origin, g.h);
    const EDGE: f32 = 0.12;
    let mut full = Vec::with_capacity(nx * nz);
    let columns: Vec<(Column, Option<Column>)> = (0..nx * nz).map(|k| {
        let (x, z) = (origin.x + (k % nx) as f32 * h, origin.z + (k / nx) as f32 * h);
        let c = run.cover.column(&run.slope, x, z);
        let level = t.level(run, x, z).filter(|top| *top > c.top());
        full.push(level.is_some());
        (level.map_or(c, |top| Column { depth: top - c.bed, ..c }), run.cover.hollow(&run.slope, x, z))
    }).collect();
    // Snow that ends at a drop grows out over it, as a pillow. Up to a third of a metre; the skiers do not feel it.
    // A column that stands in the middle of a wall is only the ground's grid: nothing lies there, unless it is
    // where snow hides the crack.
    let lies: Vec<bool> = (0..nx * nz).map(|k| {
        let (i, j, r) = (k % nx, k / nx, (0.13 / h).ceil() as usize);
        let at = |i: usize, j: usize| columns[j.min(nz - 1) * nx + i.min(nx - 1)].0;
        let own = at(i, j);
        [(i + r, j), (i.saturating_sub(r), j), (i, j + r), (i, j.saturating_sub(r))].iter().filter(|q| {
            let there = at(q.0, q.1);
            (there.bed - own.bed).abs() < 0.45 || full[k] && (there.top() - own.top()).abs() < 0.2
        }).count() >= 3
    }).collect();
    let tops: Vec<(f32, f32)> = columns.iter().zip(&lies).map(|((c, _), lies)| (c.top(), if *lies { c.depth } else { 0.0 })).collect();
    let shut = |k: usize| t.near.hides(origin.x + (k % nx) as f32 * h, origin.z + (k / nx) as f32 * h);
    let reach = (0.34 / h).ceil() as i32;
    let mut pillows: Vec<Vec<(f32, f32)>> = vec![vec![]; nx * nz];
    layers(&mut pillows, nx, |k, row| {
        for (x, own) in row.iter_mut().enumerate() {
            let here = tops[k * nx + x].0;
            if shut(k * nx + x) {
                continue;
            }
            let mut best = (0.0, 0.0, f32::MIN);
            for (a, b) in (-reach..=reach).flat_map(|b| (-reach..=reach).map(move |a| (a, b))) {
                let (i, j) = (x as i32 + a, k as i32 + b);
                if i < 0 || j < 0 || i >= nx as i32 || j >= nz as i32 {
                    continue;
                }
                let (top, deep) = tops[j as usize * nx + i as usize];
                let (deep, off) = (deep.min(1.3), ((a * a + b * b) as f32).sqrt() * h);
                let out = 0.30 * deep;
                if deep < 0.35 || shut(j as usize * nx + i as usize) || top - here < 0.7 * deep || off >= out {
                    continue;
                }
                let high = 0.5 * deep * (1.0 - (off / out).powi(2)).sqrt();
                if high > best.1 && top > best.2 - 0.3 {
                    best = (top - 0.5 * deep, high, top);
                }
            }
            if best.1 > 0.0 {
                own.push((best.0, best.1));
            }
        }
    });
    layers(&mut g.v, nx * ny, |k, l| {
        for x in 0..nx {
            let (c, low) = &columns[k * nx + x];
            let pillow = pillows[k * nx + x].first();
            for y in 0..ny {
                let up = origin.y + y as f32 * h;
                let there = lies[k * nx + x];
                let lies = |c: &Column| if there && c.depth > 0.02 { (up - c.top()).max(c.bed - 0.3 - up) } else { 1.0 };
                // A roof ends where its underside is.
                let snow = low.as_ref().map_or_else(|| lies(c), |low| (up - c.top()).max(c.bed - up).min(lies(low)));
                let snow = pillow.map_or(snow, |(mid, high)| snow.min((up - mid).abs() - high));
                let v = &mut l[x + nx * y];
                *v = v.min(snow).clamp(-EDGE, EDGE);
            }
        }
    });
    // Snow has no steps as wide as a cell, and leans on the rock beside it.
    for _ in 0..2 {
        spread(&mut g);
    }
    let round: Vec<(Vec3, Vec3, f32)> = limbs.iter().map(|l| (l.ends[0], l.ends[1], l.thick + 0.06)).chain([(eye, eye, 0.30)]).collect();
    let (lo, hi) = round.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), r| (a.min(r.0.min(r.1) - r.2 - EDGE), b.max(r.0.max(r.1) + r.2 + EDGE)));
    layers(&mut g.v, nx * ny, |k, l| {
        let z = origin.z + k as f32 * h;
        let rock = &t.solid.v[k * nx * ny..(k + 1) * nx * ny];
        for (i, v) in l.iter_mut().enumerate() {
            let p = Vec3::new(origin.x + (i % nx) as f32 * h, origin.y + (i / nx) as f32 * h, z);
            *v += 0.012;
            if p.cmpge(lo).all() && p.cmple(hi).all() {
                for (a, b, r) in &round {
                    let (way, off) = (*b - *a, p - *a);
                    let along = (off.dot(way) / way.length_squared().max(1e-6)).clamp(0.0, 1.0);
                    *v = v.max(r - (off - way * along).length());
                }
            }
            *v = v.min(rock[i]);
        }
    });
    let skin = nets(&g);
    let tris = skin.i.as_chunks::<3>().0;
    let n = foreplay_drape::trim::normals(&skin.p, tris);
    let c: Vec<Vec3> = skin.p.iter().zip(&n).map(|(p, n)| {
        let q = ((*p - origin) / h).round();
        let k = (q.z as usize).min(nz - 1) * nx + (q.x as usize).min(nx - 1);
        let (c, low) = &columns[k];
        let of = low.as_ref().filter(|low| p.y < 0.5 * (low.top() + c.bed)).unwrap_or(c);
        // How far the rock is under the snow there. On ledges in the crack lies what has blown in.
        let deep = t.solid.sample(*p).max(0.0);
        let dust = 0.10 * smooth(0.55, 0.85, n.y) * smooth(0.25, 0.6, crate::noise(*p * 1.7));
        Vec3::new(if of.depth > 0.05 { of.rho } else { 90.0 } / 1000.0, of.loose, deep.max(dust))
    }).collect();
    s.scene.add(&skin.p, &n, &c, tris.iter().copied(), |_| Stuff::Snow { groomed: 0.0 });
    eprintln!("towers: {} triangles", tris.len());
}

/// A camera for each frame, and which way is up in it.
pub type Film = Vec<(Camera, Vec3)>;

fn calm<T: Copy>(all: &[T], k: usize, wide: f32, mut add: impl FnMut(T, f32)) {
    let wide = wide / DT;
    for (j, x) in all.iter().enumerate().skip(k.saturating_sub((3.0 * wide) as usize)).take((6.0 * wide) as usize + 1) {
        add(*x, (-0.5 * ((j as f32 - k as f32) / wide).powi(2)).exp());
    }
}

/// Where daylight comes in at the bottom of the crack, near `head`: a place for the camera as near to it as an arm is
/// long, the way from there to the light, and what share of the ways out before it is open.
fn daylight(run: &Run, t: &Towers, head: Vec3) -> (Vec3, Vec3, f32) {
    let way = Vec3::new(0.0, 0.1, 1.0).normalize();
    // The snow and rock that will be in the picture, with air round the head.
    let mut s = Set { scene: Scene::default() };
    body(&mut s, run, t, &run.rider.limbs(), head);
    s.scene.ready();
    // Ways spread evenly over the cap of 42 degrees round the one out of the crack.
    const MANY: usize = 400;
    let ways: Vec<Vec3> = (0..MANY).map(|k| {
        let (z, a) = (1.0 - (1.0 - 42f32.to_radians().cos()) * (k as f32 + 0.5) / MANY as f32, k as f32 * 2.399_963);
        Quat::from_rotation_arc(Vec3::Z, way) * Vec3::new((1.0 - z * z).sqrt() * a.cos(), (1.0 - z * z).sqrt() * a.sin(), z)
    }).collect();
    let mut best = (head + Vec3::new(0.0, 0.25, -0.35), way, 0.0);
    let mut most = f32::MIN;
    for k in 0..7 * 7 * 7 {
        let off = Vec3::new((k % 7) as f32 - 3.0, (k / 7 % 7) as f32 - 1.0, (k / 49) as f32 - 4.0) * 0.14;
        let eye = head + off;
        let far = off.length();
        // It gets there through the air, and has some round it.
        if far > 0.62 || far > 0.01 && s.scene.far(head, off / far) < far + 0.10 {
            continue;
        }
        let open: Vec<Vec3> = ways.iter().filter(|w| s.scene.far(eye, **w) > 15.0).copied().collect();
        let share = open.len() as f32 / MANY as f32;
        let score = share - 0.04 * off.length();
        if score > most {
            most = score;
            best = (eye, open.iter().sum::<Vec3>().normalize_or(way), share);
        }
    }
    best
}

/// `VIEW=eyes`: as they see it themselves, from a camera on the helmet. `VIEW=out`: from the air in front of the towers.
/// `VIEW=deep`: from the bottom of the crack, looking up. It is skied once beforehand with `scout`.
pub fn film(view: &str, scout: &mut Run, me: &mut Athlete, head: Vec3, t: f32, frames: usize, gap: f32) -> Film {
    let (mut eyes, mut heads, mut hips, mut looks, mut rests) = (vec![], vec![], vec![], vec![], 0.0f32);
    for i in 0..=((t + frames as f32 * gap) / DT).round() as usize + 30 {
        scout.step(i as f32 * DT);
        me.pose_on_snow(&scout.rider.now);
        let (at, turn) = me.skull();
        eyes.push(at + turn * (head + Vec3::new(0.0, 0.07, 0.15)));
        heads.push(turn);
        // Out of the powder and in the crack there is one light, and the eye goes to it.
        rests = if rests > 0.0 || at.y < -5.0 { (rests + DT / 0.9).min(1.0) } else { rests };
        let part = smooth(0.0, 1.0, rests);
        looks.push(part);
        hips.push(scout.rider.skier.at);
    }
    // From there on they look for the daylight. It comes in at the open end of the crack, a slit between the two walls.
    let last = eyes[eyes.len() - 1];
    let (to, way) = if let (crate::Place::Towers(t), "eyes") = (&scout.slope, view) {
        let (eye, way, share) = daylight(scout, t, last);
        eprintln!("daylight at {eye:.2}, {:.2} from the head, towards {way:.2}, {:.0} percent open", eye.distance(last), share * 100.0);
        (eye - last, way)
    } else {
        (Vec3::ZERO, Vec3::new(0.0, 0.1, 1.0).normalize())
    };
    let turns: Vec<Quat> = heads.iter().zip(&looks).map(|(turn, part)| {
        let up = Vec3::Y.reject_from_normalized(way).normalize();
        let light = Quat::from_mat3(&bevy_math::Mat3::from_cols(up.cross(way), up, way));
        turn.slerp(if turn.dot(light) < 0.0 { -light } else { light }, *part)
    }).collect();
    (0..frames).map(|k| {
        let k = ((t + k as f32 * gap) / DT).round() as usize;
        let mean = |all: &[Vec3], wide: f32| {
            let mut sum = (Vec3::ZERO, 0.0);
            calm(all, k, wide, |p, w| sum = (sum.0 + p * w, sum.1 + w));
            sum.0 / sum.1
        };
        let at = mean(&hips, 0.35);
        match view {
            "eyes" => {
                let own = turns[k];
                let mut sum = bevy_math::Vec4::ZERO;
                calm(&turns, k, 0.09, |q: Quat, w| sum += bevy_math::Vec4::from(if q.dot(own) < 0.0 { -q } else { q }) * w);
                let turn = Quat::from_vec4(sum.normalize());
                let eye = mean(&eyes, 0.04);
                // The camera sits on the back of the helmet: their own arm and pole are in the picture.
                let eye = eye + looks[k] * to;
                // It looks a little down, at the tips of the skis, until it looks for the light.
                let way = turn * Vec3::new(0.0, -num("PITCH", 0.62) * (1.0 - looks[k]), 1.0).normalize();
                (Camera { eye, target: eye + way * 2.5, fov: num("WIDE", 92.0).to_radians(), lens: 0.0005 }, turn * Vec3::Y)
            }
            _ => {
                let eye = Vec3::new(num("EYE_X", 9.0), num("EYE_Y", 1.0), num("EYE_Z", 26.0));
                // It goes down with them only part of the way: the towers stay in the picture.
                let target = Vec3::new(0.0, -4.5, 3.0).lerp(at, 0.35);
                (Camera { eye, target, fov: num("WIDE", 36.0).to_radians(), lens: 0.004 }, Vec3::Y)
            }
        }
    }).collect()
}
