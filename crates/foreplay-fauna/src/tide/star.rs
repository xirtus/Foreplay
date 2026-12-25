//! Stars: the ochre star of the mussel beds in its two colours, the webbed
//! bat star, and the sunflower star, the largest and fastest of them.

use super::{Frame, Heap, Kind, cloud, grain, web};
use crate::coat::smooth;
use crate::garibaldi::hash;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// Its measures.
struct Star {
    arms: usize,
    /// From the middle to the tip, and half the width of an arm at its root
    /// and near its tip.
    long: f32,
    root: f32,
    tip: f32,
    /// How high it is in the middle and near the tips.
    high: [f32; 2],
    /// How long an arm keeps its width: above 1 it narrows late.
    late: f32,
    /// How the back of an arm is rounded: 0.5 is a half circle.
    full: f32,
    hide: fn(Vec3, f32) -> (f32, Vec3),
    rough: f32,
    clear: f32,
}

const fn kind(
    name: &'static str,
    arms: usize,
    reach: f32,
    high: f32,
    pace: f32,
    grow: fn(&mut Heap),
) -> Kind {
    Kind {
        name,
        frame: Frame::Arms(arms, reach),
        reach,
        high,
        pace,
        sway: 0.0,
        grow,
    }
}

pub static OCHRE: Kind = kind("ochrestar", 5, 118.0, 27.0, 0.0012, |h| {
    ochre(h, vec3(0.62, 0.190, 0.028), 1.0)
});
pub static PURPLE: Kind = kind("purplestar", 5, 118.0, 27.0, 0.0012, |h| {
    ochre(h, vec3(0.135, 0.034, 0.120), 9.0)
});
pub static BAT: Kind = kind("batstar", 5, 78.0, 19.0, 0.0010, bat);
pub static SUNFLOWER: Kind = kind("sunflowerstar", 20, 240.0, 34.0, 0.014, sunflower);

impl Star {
    /// Half the width of an arm.
    fn wide(&self, l: f32) -> f32 {
        let t = (l / self.long).clamp(0.0, 1.0);
        let end = 1.0 - self.tip / self.long;
        let round = ((t - end) / (1.0 - end)).max(0.0);
        (self.root + (self.tip - self.root) * (t / end).min(1.0).powf(self.late))
            * (1.0 - round * round).max(0.0).sqrt()
    }

    /// Which arm a place is on, and where on it: along and across.
    fn on(&self, p: Vec2, arm: f32) -> Vec2 {
        let a = arm / self.arms as f32 * TAU;
        let (s, c) = a.sin_cos();
        vec2(p.x * s + p.y * c, p.x * c - p.y * s)
    }

    fn high_at(&self, p: Vec2) -> f32 {
        let a = p.x.atan2(p.y) / TAU * self.arms as f32;
        let hump = |arm: f32| {
            let q = self.on(p, arm);
            if q.x <= 0.0 {
                return self.high[0];
            }
            let w = self.wide(q.x).max(0.01);
            let t = (q.x / self.long).min(1.0);
            let h = self.high[0] + (self.high[1] - self.high[0]) * t.powf(0.8);
            // The tip is rounded off from above as well.
            let cap = 1.5 * self.high[1].max(self.tip);
            let r = ((q.x - self.long + cap) / cap).clamp(0.0, 1.0);
            h * (1.0 - (q.y / w).powi(2)).max(0.0).powf(self.full) * (1.0 - r * r).powf(self.full)
        };
        // Two arms run into each other softly.
        let (x, y) = (hump(a.floor()), hump(a.floor() + 1.0));
        let k = 0.22 * self.high[0];
        let d = (0.5 + 0.5 * (x - y) / k).clamp(0.0, 1.0);
        y + (x - y) * d + k * d * (1.0 - d) * (x.min(y) / self.high[0]).min(1.0)
    }

    /// The outline of one arm from cleft to cleft, evenly laid.
    fn rim(&self) -> Vec<Vec2> {
        let half = PI / self.arms as f32;
        let edge = |a: f32| {
            let (mut low, mut high) = (0.0f32, self.long);
            for _ in 0..30 {
                let r = 0.5 * (low + high);
                if (r * a.sin()).abs() < self.wide(r * a.cos()) {
                    low = r;
                } else {
                    high = r;
                }
            }
            vec2(a.sin(), a.cos()) * low
        };
        let fine: Vec<Vec2> = (0..=4000)
            .map(|i| {
                let t = i as f32 / 2000.0 - 1.0;
                // Most of them near the tip, where the edge runs along the ray.
                edge(half * t.abs().powf(2.5).copysign(t))
            })
            .collect();
        let mut long = vec![0.0f32];
        for w in fine.windows(2) {
            long.push(long[long.len() - 1] + w[0].distance(w[1]));
        }
        let all = long[long.len() - 1];
        let mut k = 0;
        (0..=512)
            .map(|i| {
                let want = all * i as f32 / 512.0;
                while k + 2 < long.len() && long[k + 1] < want {
                    k += 1;
                }
                let f = (want - long[k]) / (long[k + 1] - long[k]).max(1e-6);
                fine[k].lerp(fine[k + 1], f.clamp(0.0, 1.0))
            })
            .collect()
    }

    fn grow(&self, h: &mut Heap) -> Vec<Vec2> {
        let rim = self.rim();
        let n = self.arms as f32;
        let edge = |u: f32| {
            let x = u * n + 0.5;
            let (arm, t) = (x.floor(), x.fract() * 512.0);
            let (i, f) = (t as usize, t.fract());
            let p = rim[i].lerp(rim[(i + 1).min(512)], f);
            let (s, c) = (arm / n * TAU).sin_cos();
            vec2(p.x * c + p.y * s, p.y * c - p.x * s)
        };
        let round = if self.arms > 9 { 26.0 } else { 62.0 } * n;
        h.hide(
            [round, 74.0],
            [self.rough, self.clear],
            |u, v| {
                // Rows crowd to the edge, where it falls off.
                let v = 1.0 - v;
                let s = 1.0 - (1.0 - v) * (1.0 - v);
                let e = edge(u);
                let q = e * s;
                let y = self.high_at(q);
                let p = vec3(q.x, y, q.y);
                let (lift, colour) = (self.hide)(p, smooth(0.99, 0.90, s));
                (p + Vec3::Y * lift, colour)
            },
            |_| Vec3::Y,
        );
        // Its underside, with the groove of its feet along each arm.
        h.hide(
            [round * 0.5, 12.0],
            [0.5, 0.0],
            |u, v| {
                let q = edge(u) * v;
                let a = (q.x.atan2(q.y) / TAU * n).round();
                let across = self.on(q, a).y.abs();
                let y = 2.0 * smooth(0.22 * self.root, 0.0, across);
                (vec3(q.x, y, q.y), vec3(0.40, 0.27, 0.15))
            },
            |_| Vec3::NEG_Y,
        );
        rim
    }

    /// Short stubs all over its back where `on` says so.
    fn knobs(
        &self,
        h: &mut Heap,
        gap: f32,
        size: [f32; 2],
        colour: Vec3,
        on: impl Fn(Vec3, f32) -> bool,
    ) {
        let gap = if h.fine < 0.4 { gap * 1.8 } else { gap };
        let n = (self.long / gap) as i32 + 1;
        for i in -n..=n {
            for j in -n..=n {
                let c = vec2(i as f32, j as f32);
                let own = hash(c * 1.37 + 5.0);
                let q = (c + 0.72 * (vec2(hash(c + 9.0), hash(c + 31.0)) - 0.5)) * gap;
                let y = self.high_at(q);
                let p = vec3(q.x, y, q.y);
                if y < 0.10 * self.high[0] || q.length() > self.long || !on(p, own) {
                    continue;
                }
                let e = 0.6;
                let n = vec3(
                    self.high_at(q - Vec2::X * e) - self.high_at(q + Vec2::X * e),
                    2.0 * e,
                    self.high_at(q - Vec2::Y * e) - self.high_at(q + Vec2::Y * e),
                )
                .normalize();
                let thick = size[0] * (0.70 + 0.6 * own) * (gap / 2.4).clamp(1.0, 1.5);
                let long = size[1] * (0.75 + 0.5 * hash(c + 3.0));
                let from = p + Vec3::Y * (self.hide)(p, 1.0).0 - n * 0.4;
                h.limb(
                    &[from, from + n * 0.5 * long, from + n * long],
                    [6.0, 4.0],
                    [0.45, 0.0],
                    |t, _| {
                        thick
                            * (0.80 + 0.45 * smooth(0.2, 0.75, t))
                            * (1.0 - t.powi(5)).max(0.0).sqrt()
                    },
                    |t, _| colour * (0.72 + 0.35 * t) * (0.85 + 0.3 * own),
                );
            }
        }
    }

    /// Feet that show under its edge, each with a sucker.
    fn feet(&self, h: &mut Heap, rim: &[Vec2], every: usize, long: f32) {
        if h.fine < 0.8 {
            return;
        }
        for arm in 0..self.arms {
            let (s, c) = (arm as f32 / self.arms as f32 * TAU).sin_cos();
            for i in (every..512 - every).step_by(every) {
                let k = vec2(i as f32, arm as f32);
                let own = hash(k + 2.0);
                let e = rim[i];
                // Only out on the arms.
                if e.length() < 0.48 * self.long || own < 0.93 {
                    continue;
                }
                let e = vec2(e.x * c + e.y * s, e.y * c - e.x * s);
                let run = rim[i + 1] - rim[i - 1];
                let run = vec2(run.x * c + run.y * s, run.y * c - run.x * s).normalize_or_zero();
                let out = vec3(-run.y, 0.0, run.x);
                let out = if out.dot(vec3(e.x, 0.0, e.y)) < 0.0 {
                    -out
                } else {
                    out
                };
                let root = vec3(e.x, 1.6, e.y) - out * 5.0;
                let to = root
                    + out * (4.0 + long * (own - 0.5))
                    + vec3(run.x, 0.0, run.y) * 4.0 * (hash(k) - 0.5);
                h.limb(
                    &[root, root.lerp(to, 0.6) + Vec3::Y * 1.4, to.with_y(0.5)],
                    [6.0, 7.0],
                    [0.22, 0.45],
                    |t, _| {
                        (0.55 - 0.15 * t + 0.35 * smooth(0.88, 0.94, t))
                            * (1.0 - t.powi(40)).max(0.0).sqrt()
                    },
                    |t, _| vec3(0.62, 0.48, 0.30).lerp(vec3(0.72, 0.62, 0.46), t),
                );
            }
        }
    }
}

fn ochre(h: &mut Heap, tint: Vec3, _seed: f32) {
    fn plain(p: Vec3, _: f32) -> (f32, Vec3) {
        let cord = web(p, 6.8, 0.34).0;
        (
            1.3 * cord + 0.35 * cloud(p * 0.5) + 0.8 * cloud(p * 0.06),
            Vec3::splat(cord),
        )
    }
    let orange = tint.x > 0.4;
    let star = Star {
        arms: 5,
        long: 118.0,
        root: 37.0,
        tip: 13.0,
        late: 0.85,
        high: [26.0, 13.0],
        full: 0.46,
        hide: if orange {
            |p, edge| {
                let (lift, k) = plain(p, edge);
                let own = 1.0 + 0.22 * cloud(p * 0.045) + 0.16 * cloud(p * 0.6);
                let c = vec3(0.50, 0.075, 0.006).lerp(vec3(0.66, 0.140, 0.022), k.x);
                (lift, c * own)
            }
        } else {
            |p, edge| {
                let (lift, k) = plain(p, edge);
                let own = 1.0 + 0.30 * cloud(p * 0.045) + 0.18 * cloud(p * 0.6);
                let c = vec3(0.060, 0.012, 0.036).lerp(vec3(0.185, 0.062, 0.105), k.x);
                (lift, c * own)
            }
        },
        rough: 0.42,
        clear: 0.03,
    };
    let rim = star.grow(h);
    let white = if orange {
        vec3(0.70, 0.56, 0.50)
    } else {
        vec3(0.74, 0.66, 0.68)
    };
    star.knobs(h, 1.45, [0.50, 1.0], white, |p, own| {
        own < 0.85 && web(p, 6.8, 0.34).0 > 0.55
    });
    star.feet(h, &rim, 6, 9.0);
}

fn bat(h: &mut Heap) {
    let star = Star {
        arms: 5,
        long: 78.0,
        root: 41.0,
        tip: 7.0,
        late: 0.90,
        high: [18.0, 6.5],
        full: 0.62,
        hide: |p, edge| {
            // Plates like shingles, each with its own colour and a crown of
            // grains.
            let (gap, own) = web(p, 1.75, 0.34);
            let tile = 1.0 - gap;
            let (e, _) = grain(vec3(p.x, 0.0, p.z) * 1.5);
            let crumb = smooth(0.50, 0.22, e);
            let far = vec2(p.x, p.z).length() / 78.0;
            let blot = cloud(p * 0.070 + 4.0) + 0.5 * cloud(p * 0.20) + 0.9 * (own - 0.5);
            // Towards the tips and the edge it is pale, in the middle blotched
            // with orange and near black.
            let c = vec3(0.44, 0.36, 0.38);
            let c = c.lerp(
                vec3(0.66, 0.125, 0.012),
                smooth(0.02, 0.16, blot - 0.30 * far + 0.10),
            );
            let c = c.lerp(
                vec3(0.085, 0.045, 0.045),
                smooth(0.10, 0.24, -blot - 0.55 * far + 0.10),
            );
            let c = (c * 0.30).lerp(c, tile) * (0.80 + 0.40 * crumb);
            let c = c.lerp(vec3(0.66, 0.30, 0.10), 0.7 * (1.0 - edge));
            (0.42 * tile + 0.22 * crumb, c)
        },
        rough: 0.46,
        clear: 0.02,
    };
    let rim = star.grow(h);
    star.feet(h, &rim, 7, 6.0);
}

fn sunflower(h: &mut Heap) {
    let star = Star {
        arms: 20,
        long: 240.0,
        root: 26.0,
        tip: 9.5,
        late: 2.2,
        high: [33.0, 11.0],
        full: 0.48,
        hide: |p, _| {
            // Soft, with tufts of gills like fur between the spines.
            let (d, own) = grain(vec3(p.x, 0.0, p.z) * 0.17);
            let tuft = smooth(0.46, 0.18, d);
            let fur = cloud(p * 0.95);
            let c = vec3(0.070, 0.022, 0.085).lerp(vec3(0.205, 0.085, 0.245), tuft);
            let far = vec2(p.x, p.z).length() / 240.0;
            let c = c.lerp(
                vec3(0.200, 0.022, 0.060).lerp(vec3(0.33, 0.075, 0.110), tuft),
                0.75 * smooth(0.48, 0.16, far + 0.25 * (own - 0.5)),
            );
            (1.9 * tuft + 0.8 * fur * tuft, c * (1.0 + 0.30 * fur))
        },
        rough: 0.55,
        clear: 0.05,
    };
    let rim = star.grow(h);
    star.knobs(h, 5.6, [0.95, 2.4], vec3(0.80, 0.74, 0.80), |_, own| {
        own < 0.52
    });
    // A ruff of finer ones, the gills themselves.
    if h.fine >= 0.8 {
        star.knobs(h, 2.6, [0.55, 2.4], vec3(0.27, 0.125, 0.30), |p, own| {
            own < 0.8 && grain(vec3(p.x, 0.0, p.z) * 0.17).0 < 0.40
        });
    }
    star.feet(h, &rim, 16, 14.0);
}
