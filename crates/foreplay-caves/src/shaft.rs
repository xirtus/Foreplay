// SPDX-License-Identifier: MPL-2.0
//! Stalactites, stalagmites and columns the way drips build them. One growth is a bundle: a main
//! shaft that changed its pace a few times, younger runs that cling to it and let go, and folds
//! where films ran down side by side. The bundle melts together in a small volume of its own and
//! is meshed from that, so runs join with real creases and tips hang free.

use bevy_math::{Vec2, Vec3};
use foreplay_quarry::grid::Grid;
use foreplay_quarry::mesh::nets;
use foreplay_quarry::noise::{Rng, noise, smooth};

use crate::space::join;
use crate::{Growth, Part, Piece, Vertex};

/// One growth to be made. `at` is where it hangs from, or stands on.
#[derive(Clone, Copy, Debug)]
pub struct Job {
    pub kind: Growth,
    pub at: Vec3,
    pub len: f32,
    pub radius: f32,
    pub seed: u64,
}

/// A line of dripping. It leaves from `from` metres along the growth and is `len` long.
struct Shaft {
    from: f32,
    len: f32,
    r: f32,
    tip: f32,
    /// Exponent of the taper: under 1 is a carrot, over 1 a needle.
    taper: f32,
    /// Side of the main shaft it clings to; zero for the main shaft.
    side: Vec2,
    /// It clings to the main shaft down to here, then hangs straight.
    free: f32,
    /// Runs against the main shaft: the upper half of a column.
    back: bool,
    /// Where the drip slowed down and the shaft goes on thinner: place, and how much is left.
    steps: [(f32, f32); 2],
}

struct LayerShaft {
    c: Vec2,
    r: f32,
    past: f32,
    w: f32,
    neck_ds: f32,
}

struct Bundle {
    kind: Growth,
    len: f32,
    r: f32,
    lean: Vec2,
    off: Vec3,
    /// Reciprocal of one ledge's length.
    inv_stage: f32,
    ledge: f32,
    fold: f32,
    corn: f32,
    fold_k: f32,
    shafts: Vec<Shaft>,
}

impl Shaft {
    /// Radius `t` of the way along, before folds and ledges.
    fn radius(&self, kind: Growth, t: f32) -> f32 {
        let mut k = 1.0;
        for (at, left) in self.steps {
            k *= 1.0 - (1.0 - left) * smooth(at - 0.035, at + 0.035, t);
        }
        let t = t.clamp(0.0, 1.0);
        let r = match kind {
            Growth::Stalagmite | Growth::Column if !self.back => {
                // the drop splashes: a blunt round head
                let head = ((t - 0.86) / 0.14).max(0.0);
                (1.0 - self.taper * 0.55 * t) * (1.0 - head * head).max(0.0).sqrt()
            }
            _ => libm::powf(1.0 - t, self.taper),
        };
        self.tip + self.r * r * k
    }
}

impl Bundle {
    fn new(j: &Job) -> Self {
        let mut r = Rng::new(j.seed);
        let up = j.kind != Growth::Stalactite;
        let slim = j.len / j.radius;
        let step = |r: &mut Rng, a: f32, b: f32| {
            if r.f() < 0.6 {
                (r.range(a, b), r.range(0.50, 0.88))
            } else {
                (9.0, 1.0)
            }
        };
        let main = Shaft {
            from: -j.radius.min(0.10),
            len: j.len,
            r: j.radius,
            tip: 0.0045,
            taper: if up {
                r.range(0.35, 0.95)
            } else {
                r.range(0.55, 1.15)
            },
            side: Vec2::ZERO,
            free: j.len,
            back: false,
            steps: [step(&mut r, 0.12, 0.45), step(&mut r, 0.45, 0.80)],
        };
        let lean = Vec2::new(r.s(), r.s()) * 0.05 * j.len;
        let off = r.offset();
        let stage = r.range(0.05, 0.13) * if up { 1.3 } else { 1.0 };
        let mut b = Self {
            kind: j.kind,
            len: j.len,
            r: j.radius,
            lean,
            off,
            inv_stage: 1.0 / stage,
            ledge: r.range(0.03, 0.10) * if up { 1.7 } else { 1.0 },
            fold: r.range(0.16, 0.36),
            corn: if r.f() < 0.35 { 0.10 } else { 0.0 },
            fold_k: 1.15 / j.radius.clamp(0.02, 0.16),
            shafts: vec![main],
        };
        let around = |r: &mut Rng| {
            let a = r.range(0.0, std::f32::consts::TAU);
            Vec2::new(libm::cosf(a), libm::sinf(a))
        };
        // runs that start at the foot and cling on
        let runs = 2 + (r.f() * 4.0 * smooth(0.02, 0.09, j.radius)) as usize;
        for _ in 0..runs {
            let len = j.len * r.range(0.22, 0.85);
            let s = Shaft {
                from: -0.04,
                len,
                r: j.radius * r.range(0.28, 0.62),
                tip: 0.004,
                taper: r.range(0.45, 1.0),
                side: around(&mut r) * r.range(0.75, 1.10),
                free: len * r.range(0.35, 0.9),
                back: j.kind == Growth::Column && r.f() < 0.5,
                steps: [step(&mut r, 0.3, 0.8), (9.0, 1.0)],
            };
            b.shafts.push(s);
        }
        // drips that let go of a shoulder part of the way down
        if !up && slim > 3.0 {
            let shoulders: Vec<f32> = b.shafts[0].steps.iter().map(|s| s.0).collect();
            let count = (r.f() * r.f() * 9.0 * smooth(0.025, 0.08, j.radius)) as usize;
            for k in 0..count {
                let at = match shoulders.get(k % 3) {
                    Some(s) if *s < 1.0 => s + 0.03 * r.s(),
                    _ => r.range(0.06, 0.75),
                };
                let from = at * j.len;
                let room = j.len * 1.05 - from;
                b.shafts.push(Shaft {
                    from,
                    len: (room * r.range(0.15, 0.75)).max(j.radius * 0.5),
                    r: (b.shafts[0].radius(j.kind, at) * r.range(0.16, 0.40)).max(0.006),
                    tip: 0.0035,
                    taper: r.range(0.6, 1.2),
                    side: around(&mut r) * r.range(0.70, 0.95),
                    free: from,
                    back: false,
                    steps: [(9.0, 1.0); 2],
                });
            }
        }
        b
    }

    /// Middle of the main shaft `s` metres along.
    fn middle(&self, s: f32) -> Vec2 {
        let t = (s / self.len).clamp(0.0, 1.0);
        let w = Vec2::new(
            noise(self.off + Vec3::Y * s * 2.1),
            noise(self.off - Vec3::Y * s * 2.1),
        );
        let loose = if self.kind == Growth::Column {
            4.0 * t * (1.0 - t)
        } else {
            t
        };
        self.lean * loose * t + w * (0.45 * self.r * smooth(0.0, 0.25, t) * (0.3 + loose))
    }

    /// Radius of the main shaft where the column or cone has its waist and flares.
    fn trunk(&self, s: f32) -> f32 {
        let t = s / self.len;
        let foot = 0.55 * self.r * libm::expf(-s.max(0.0) / (0.55 * self.r));
        match self.kind {
            Growth::Column => {
                let x = (2.0 * t - 1.0).clamp(-1.0, 1.0);
                let far = 0.55 * self.r * libm::expf(-(self.len - s).max(0.0) / (0.55 * self.r));
                self.r * (0.62 + 0.38 * x * x) + foot + far
            }
            k => self.shafts[0].radius(k, t) + foot,
        }
    }

    /// Precomputed per-`y` slice data written into a caller-owned buffer: `middle()`, `trunk()`,
    /// `radius()`, `powf()`, `expf()`, and `noise()` depend only on `s`, not `(x, z)`.
    fn layer_shafts_into(
        &self,
        s: f32,
        out: &mut Vec<LayerShaft>,
    ) -> Option<(Vec2, Vec2)> {
        let neck = 0.86 * self.len;
        let mut head = None;
        out.clear();
        let mut thick = self.r;
        for (k, sh) in self.shafts.iter().enumerate() {
            let along = if sh.back { self.len - s } else { s };
            let (from, end) = if k == 0 {
                (
                    sh.from,
                    self.len
                        + if self.kind == Growth::Column {
                            0.06
                        } else {
                            0.0
                        },
                )
            } else {
                (sh.from, sh.from + sh.len)
            };
            let u = along.clamp(from, end);
            let hug = u.min(sh.free.max(from));
            let hug = if sh.back { self.len - hug } else { hug };
            let c = if k == 0 {
                self.middle(u)
            } else {
                self.middle(hug) + sh.side * self.trunk(hug)
            };
            let r = if k == 0 {
                self.trunk(u)
            } else {
                let t = ((u - from) / sh.len).clamp(0.0, 1.0);
                // a run swells out of the shaft it leaves
                sh.radius(self.kind, t) * smooth(-0.25, 0.10, t)
            };
            let past = (along - u).abs();
            if k == 0 {
                thick = r;
                if self.kind == Growth::Stalagmite && s > neck {
                    let size = Vec2::new(self.trunk(neck), self.len - neck);
                    head = Some((size, size * size));
                }
            }
            out.push(LayerShaft {
                c,
                r,
                past,
                w: (0.7 * r.min(thick)).max(0.004),
                neck_ds: s - neck,
            });
        }
        head
    }

    /// Distance to the calcite (positive outside) using precomputed per-`y` shaft data.
    #[inline]
    fn at_layer(
        &self,
        q: Vec2,
        s: f32,
        layer: &[LayerShaft],
        head: Option<(Vec2, Vec2)>,
        band: f32,
        detail: bool,
    ) -> (f32, f32) {
        let mut d = f32::INFINITY;
        let mut crease = 0.0f32;
        for (k, sh) in layer.iter().enumerate() {
            let dist = q.distance(sh.c);
            let out = dist - sh.r;
            let e = if k == 0 {
                if let Some((size, size2)) = head {
                    let at = Vec2::new(dist, sh.neck_ds);
                    let k0 = (at / size).length();
                    let k1 = (at / size2).length().max(1.0e-6);
                    k0 * (k0 - 1.0) / k1
                } else if sh.past > 0.0 {
                    Vec2::new(out.max(0.0), sh.past).length() + out.min(0.0) * 0.2
                } else {
                    out
                }
            } else if sh.past > 0.0 {
                Vec2::new(out.max(0.0), sh.past).length() + out.min(0.0) * 0.2
            } else {
                out
            };
            if k == 0 {
                d = e;
            } else {
                let w = sh.w;
                let j = -join(-d, -e, w);
                crease = crease.max((d.min(e) - j) / (w * 0.25));
                d = j;
            }
        }
        if d.abs() > band {
            return (d, crease);
        }
        if !detail && crease * 0.8 >= 1.0 {
            return (d, crease * 0.8);
        }
        let thick = layer[0].r;
        let p = Vec3::new(q.x, s, q.y) + self.off;
        let r = thick.clamp(0.004, 0.30);
        // films side by side leave folds; they wander, meet and part
        let k = self.fold_k;
        let fold = noise(Vec3::new(p.x * k, p.y * 1.6, p.z * k))
            + 0.55 * noise(Vec3::new(p.x * k * 2.3, p.y * 3.1, p.z * k * 2.3));
        // wet years build a ledge, dry years a neck, never quite level or all the way round
        let y = s * self.inv_stage + 1.1 * noise(p * 3.0) + 0.5 * noise(p * 9.0);
        let f = y - y.floor();
        let ledge = (smooth(0.0, 0.75, f) * smooth(1.0, 0.80, f) - 0.45)
            * (0.55 + 0.75 * noise(p * 5.0 + Vec3::splat(31.0)));
        let low = 0.75 * smooth(0.10, -0.75, fold + 0.25 * ledge);
        if !detail {
            return (d, (crease * 0.8).max(low));
        }
        let lump = noise(p * Vec3::new(0.8 * k, 0.45 * k, 0.8 * k)) + 0.45 * noise(p * 23.0);
        let bump = r * (self.fold * fold + self.ledge * ledge + 0.13 * lump);
        let corn = if self.corn > 0.0 {
            let on = smooth(0.0, 0.4, noise(p * 6.0 + Vec3::splat(77.0)));
            0.006 * on * (noise(p * 85.0) + 0.3).max(0.0)
        } else {
            0.0
        };
        // on a thick trunk the films are far narrower than the trunk
        let flute = 0.016
            * smooth(0.10, 0.26, self.r)
            * noise(Vec3::new(p.x * 13.0, p.y * 1.3, p.z * 13.0));
        (d - bump - flute - corn, (crease * 0.8).max(low))
    }

    /// Distance to the calcite (positive outside) at `q` beside and `s` along the growth, and how
    /// deep in a crease the point lies, 0..1, reusing `layer_buf`.
    #[inline]
    fn at_crease_into(&self, q: Vec2, s: f32, layer_buf: &mut Vec<LayerShaft>) -> f32 {
        let head = self.layer_shafts_into(s, layer_buf);
        self.at_layer(q, s, layer_buf, head, f32::INFINITY, false).1
    }

    fn mesh(&self, at: Vec3, h: f32) -> Piece {
        let sign = if self.kind == Growth::Stalactite {
            -1.0
        } else {
            1.0
        };
        let (mut lo, mut hi) = (Vec2::INFINITY, Vec2::NEG_INFINITY);
        for k in 0..=24 {
            let s = self.len * k as f32 / 24.0;
            let (c, r) = (self.middle(s), self.trunk(s));
            let mut wide = r;
            for sh in &self.shafts[1..] {
                wide = wide.max(sh.side.length() * r + sh.r);
            }
            lo = lo.min(c - wide * 1.25);
            hi = hi.max(c + wide * 1.25);
        }
        let m = h * 3.0;
        let mut g = Grid::new(
            Vec3::new(lo.x - m, -self.r.min(0.10) - m, lo.y - m),
            Vec3::new(hi.x + m, self.len * 1.08 + 0.02 + m, hi.y + m),
            h,
        );
        let band = 0.55 * self.r + 2.0 * h;
        // look only where the bundle can be at this height; hoist shaft math once per y-layer
        let [nx, ny, nz] = g.n;
        let origin_x = g.origin.x;
        let origin_z = g.origin.z;
        let margin = 0.5 * self.r + 3.0 * h;
        let mut layer_buf = Vec::with_capacity(self.shafts.len());
        for y in 0..ny {
            let s = g.origin.y + y as f32 * h;
            let (mut lo, mut hi) = (Vec2::splat(9e9), Vec2::splat(-9e9));
            let head = self.layer_shafts_into(s, &mut layer_buf);
            for (k, sh) in self.shafts.iter().enumerate() {
                if k == 0 {
                    let c = layer_buf[0].c;
                    let r = self.trunk(s.clamp(0.0, self.len));
                    lo = lo.min(c - r);
                    hi = hi.max(c + r);
                } else {
                    let along = if sh.back { self.len - s } else { s };
                    if along < sh.from - sh.r || along > sh.from + sh.len + 0.02 {
                        continue;
                    }
                    let c = layer_buf[k].c;
                    let r = sh.r + sh.tip;
                    lo = lo.min(c - r);
                    hi = hi.max(c + r);
                }
            }
            let y_off = y * nx;
            let x_lo = (((lo.x - margin - origin_x) / h).floor() as isize).clamp(0, nx as isize) as usize;
            let x_hi = (((hi.x + margin - origin_x) / h).ceil() as isize + 1).clamp(0, nx as isize) as usize;
            for z in 0..nz {
                let pz = origin_z + z as f32 * h;
                let far_z = (lo.y - pz).max(pz - hi.y);
                let row_off = y_off + z * nx * ny;
                if far_z > margin {
                    for x in 0..nx {
                        let px = origin_x + x as f32 * h;
                        let far_x = (lo.x - px).max(px - hi.x);
                        g.v[row_off + x] = far_x.max(far_z);
                    }
                    continue;
                }
                for x in 0..x_lo {
                    let px = origin_x + x as f32 * h;
                    g.v[row_off + x] = (lo.x - px).max(px - hi.x).max(far_z);
                }
                for x in x_lo..x_hi {
                    let px = origin_x + x as f32 * h;
                    let far = (lo.x - px).max(px - hi.x).max(far_z);
                    g.v[row_off + x] = if far > margin {
                        far
                    } else {
                        self.at_layer(Vec2::new(px, pz), s, &layer_buf, head, band, true)
                            .0
                    };
                }
                for x in x_hi..nx {
                    let px = origin_x + x as f32 * h;
                    g.v[row_off + x] = (lo.x - px).max(px - hi.x).max(far_z);
                }
            }
        }
        g.close();
        g.keep_largest();
        let skin = nets(&g);
        let normals = skin.normals();
        let world = |p: Vec3| Vec3::new(p.x, p.y * sign, p.z);
        let vertices = skin
            .p
            .iter()
            .zip(normals)
            .map(|(p, n)| {
                let crease = self.at_crease_into(Vec2::new(p.x, p.z), p.y, &mut layer_buf);
                let t = (p.y / self.len).clamp(0.0, 1.0);
                let film = noise(Vec3::new(p.x * 14.0, p.y * 0.9, p.z * 14.0) + self.off);
                Vertex {
                    pos: (at + world(*p)).to_array(),
                    normal: world(n).to_array(),
                    bed: (1.0 - crease).clamp(0.0, 1.0),
                    fresh: t,
                    open: 1.0,
                    calcite: 1.0,
                    wet: (0.30 + 0.45 * t + 0.55 * film).clamp(0.0, 1.0),
                    dirt: 0.0,
                }
            })
            .collect();
        let mut indices = skin.i;
        if sign < 0.0 {
            for t in indices.chunks_exact_mut(3) {
                t.swap(1, 2);
            }
        }
        Piece {
            part: Part::Dripstone,
            vertices,
            indices,
        }
    }
}

/// The growth at three levels of detail, finest first.
pub fn levels(j: &Job, fine: f32) -> Vec<Piece> {
    let b = Bundle::new(j);
    // a budget of triangles: small ones get few, a giant gets many
    let skin = 7.0 * j.radius * j.len;
    let count =
        1300.0 + 12000.0 * smooth(0.25, 1.6, j.len) + (2600.0 * (skin - 1.5).max(0.0)).min(70000.0);
    let h = (2.0 * skin / (count * fine)).sqrt().clamp(
        j.radius / 9.0,
        j.radius / if fine < 0.5 { 2.6 } else { 2.9 },
    );
    // people walk past stalagmites at arm's length: keep their heads round
    let h = if j.kind == Growth::Stalagmite && j.len < 1.6 {
        h.min(0.015)
    } else {
        h
    };
    let h = h.max(0.0045);
    [1.0, 2.1, 4.2]
        .iter()
        .map(|k| b.mesh(j.at, h * k))
        .filter(|p| !p.indices.is_empty())
        .collect()
}

/// Make all of them, on all cores, in order.
pub fn all(jobs: &[Job], make: impl Fn(&Job) -> Vec<Piece> + Sync) -> Vec<Vec<Piece>> {
    let mut out: Vec<Vec<Piece>> = vec![Vec::new(); jobs.len()];
    let next = std::sync::atomic::AtomicUsize::new(0);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
    // LPT order: start largest stalactites/columns first to avoid tail stragglers.
    let mut order: Vec<usize> = (0..jobs.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        let va = jobs[a].radius * jobs[a].radius * jobs[a].len;
        let vb = jobs[b].radius * jobs[b].radius * jobs[b].len;
        vb.total_cmp(&va)
    });
    let done: Vec<Vec<(usize, Vec<Piece>)>> = std::thread::scope(|s| {
        let work: Vec<_> = (0..cores)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let pos = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&i) = order.get(pos) else { break };
                        mine.push((i, make(&jobs[i])));
                    }
                    mine
                })
            })
            .collect();
        work.into_iter()
            .map(|w| w.join().expect("a growth"))
            .collect()
    });
    for (i, p) in done.into_iter().flatten() {
        out[i] = p;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_preserves_lean_off_stage_rng_order() {
        let j = Job {
            kind: Growth::Stalactite,
            at: Vec3::ZERO,
            len: 1.4,
            radius: 0.08,
            seed: 42,
        };
        let b = Bundle::new(&j);

        let mut r = Rng::new(j.seed);
        let step = |r: &mut Rng, a: f32, hi: f32| {
            if r.f() < 0.6 { (r.range(a, hi), r.range(0.50, 0.88)) } else { (9.0, 1.0) }
        };
        let _taper = r.range(0.55, 1.15);
        let _ = [step(&mut r, 0.12, 0.45), step(&mut r, 0.45, 0.80)];
        let expected_lean = Vec2::new(r.s(), r.s()) * 0.05 * j.len;
        let expected_off = r.offset();
        let expected_stage = r.range(0.05, 0.13);
        let expected_ledge = r.range(0.03, 0.10);

        assert_eq!(b.lean, expected_lean);
        assert_eq!(b.off, expected_off);
        assert_eq!(b.inv_stage, 1.0 / expected_stage);
        assert_eq!(b.ledge, expected_ledge);
    }
}
