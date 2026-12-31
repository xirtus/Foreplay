//! What flying birds share: an arm on paper, the feathers that are laid on it,
//! the body a game gets of them, and the flight itself.

use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::gait::{Effort, Pose};
use crate::lids::Eyeball;
use crate::plumage::Feather3;
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::{AnimalEye, EyeRecipe};
use foreplay_motion::animal::air::{self, Way};
use foreplay_motion::animal::wind::{self, Buffet, Wind};
use std::f32::consts::{PI, TAU};

pub const TRUNK: u8 = 0;
pub const SKULL: u8 = 1;
pub const RUDDER: u8 = 2;
/// Upper arm, forearm, hand and fingertips, of the left and then the right.
const ARMS: [u8; 2] = [3, 7];

/// Up to four bones and how much each has to say.
pub type Held = ([u8; 4], [f32; 4]);

fn lone(b: u8) -> Held {
    ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// Where all bones of a bird turn: trunk, head, tail and both arms.
#[must_use]
pub fn hinges(arm: &'static Arm, [trunk, head, tail]: [Vec3; 3]) -> Vec<Vec3> {
    let mut all = vec![trunk, head, tail];
    for side in [1.0f32, -1.0] {
        all.extend(Wing { arm, side }.hinges());
    }
    all
}

/// Height of a line at `x`.
#[must_use]
pub fn level(line: &[[f32; 2]], x: f32) -> f32 {
    let k = line
        .windows(2)
        .position(|w| x < w[1][0])
        .unwrap_or(line.len() - 2);
    let [a, b] = [line[k], line[k + 1]];
    let t = ((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    a[1] + (b[1] - a[1]) * t
}

/// The arm of a bird on paper, in millimetres: `x` runs out from the shoulder,
/// `y` back from it.
#[derive(Debug)]
pub struct Arm {
    /// The left shoulder.
    pub shoulder: Vec3,
    /// Front edge, and half the height of the flesh.
    pub front: &'static [[f32; 2]],
    pub thick: &'static [[f32; 2]],
    /// How far back the flesh reaches.
    pub chord: f32,
    pub elbow: f32,
    pub wrist: f32,
    pub tips: f32,
    /// How large the arch of the wing is against a condor's.
    pub size: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Wing {
    pub arm: &'static Arm,
    /// 1 on the left and -1 on the right.
    pub side: f32,
}

impl Wing {
    /// The sheet through the middle of the wing, `y` back from the shoulder.
    #[must_use]
    pub fn mid(&self, x: f32, y: f32) -> Vec3 {
        let size = self.arm.size;
        let (a, b) = (x / size, y / size);
        let hollow = 26.0 * smooth(-60.0, 130.0, b) - 0.000_16 * b * b;
        let rise = 0.05 * a + 0.000_13 * (a - 420.0).max(0.0).powi(2)
            - 16.0 * smooth(300.0, 720.0, a) * smooth(1100.0, 760.0, a);
        // The rear edge gives way where the load is.
        let give = 0.055 * (b - 150.0).max(0.0) * smooth(80.0, 700.0, a);
        let s = self.arm.shoulder;
        vec3(
            self.side * (s.x + x),
            s.y + (hollow + rise + give) * size,
            s.z - y,
        )
    }

    /// The skin: `s` from the front edge round to the back, above when more
    /// than nothing and below when less.
    #[must_use]
    pub fn skin(&self, x: f32, s: f32) -> Vec3 {
        let y = s.abs();
        let t = (y / self.arm.chord).min(1.0);
        let fat = level(self.arm.thick, x) * 2.6 * t.sqrt() * (1.0 - t);
        let fat = fat.max((y * 0.1).min(1.0));
        self.mid(x, level(self.arm.front, x) + y) + Vec3::Y * fat * s.signum()
    }

    #[must_use]
    pub fn out(&self, x: f32, s: f32) -> Vec3 {
        let s = if s.abs() < 3.0 { 3.0 * s.signum() } else { s };
        let (e, d) = (6.0, 1.5);
        let n = (self.skin(x + e, s) - self.skin(x - e, s))
            .cross(self.skin(x, s + d) - self.skin(x, s - d))
            .normalize_or(Vec3::Y);
        if n.y * s.signum() < 0.0 { -n } else { n }
    }

    /// Where every bone of it turns: shoulder, elbow, wrist and fingertips.
    fn hinges(&self) -> [Vec3; 4] {
        let arm = self.arm;
        [(-10.0, 60.0), (0.0, 70.0), (0.0, 50.0), (0.0, 110.0)]
            .into_iter()
            .zip([0.0, arm.elbow, arm.wrist, arm.tips])
            .map(|((x, y), at)| {
                let x = at + x * arm.size;
                self.mid(x, level(arm.front, x) + y * arm.size)
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or([Vec3::ZERO; 4])
    }

    /// The bones a place of the wing hangs on, `x` out from the shoulder.
    #[must_use]
    pub fn held(&self, x: f32) -> Held {
        let first = ARMS[usize::from(self.side < 0.0)];
        let Arm {
            elbow, wrist, size, ..
        } = *self.arm;
        let body = smooth(45.0 * size, -35.0 * size, x);
        // Feathers fan out over a bent wrist, from the elbow to the middle of
        // the hand: the wing bends as one curve.
        let (inner, outer) = (0.85 * (wrist - elbow), 0.6 * (self.arm.tips - wrist));
        let hand = smooth(wrist - inner, wrist + outer, x);
        let near = 0.45 * (wrist - elbow);
        let arm = smooth(elbow + near, elbow - near, x) * (1.0 - body) * (1.0 - hand);
        let fore = (1.0 - body - hand - arm).max(0.0);
        (
            [TRUNK, first, first + 1, first + 2],
            [body, arm, fore, hand],
        )
    }

    /// The same for a place `v` along a quill of the hand: its free half
    /// gives way to the air.
    #[must_use]
    pub fn quill(&self, x: f32, v: f32) -> Held {
        let (mut bones, mut weights) = self.held(x);
        if weights[0] <= 0.0 {
            let tip = smooth(0.25, 0.80, v) * weights[3];
            (bones[0], weights[0]) = (ARMS[usize::from(self.side < 0.0)] + 3, tip);
            weights[3] -= tip;
        }
        (bones, weights)
    }
}

/// A feather of the wing.
#[derive(Clone, Debug)]
pub struct Laid {
    pub feather: Feather3,
    /// Out from the shoulder, and round the skin or back from the front edge.
    pub root: Vec2,
    /// Whether it is a stiff one that stands out of the flesh.
    pub quill: bool,
    /// Its way, 0 straight out and a quarter turn straight back, and how that
    /// turns towards the tip.
    pub way: f32,
    pub curve: f32,
    /// Height at root and tip, and how much its front edge lies lower.
    pub high: [f32; 2],
    pub tilt: f32,
    /// How much the air bends its tip up, and how much narrower it is there.
    pub flex: f32,
    pub notch: f32,
}

impl Laid {
    /// Places and, on the feather, how far across and along they are.
    #[must_use]
    pub fn grid(&self, w: &Wing, across: usize, rows: usize) -> Vec<(Vec3, Vec2)> {
        let f = &self.feather.vane;
        let face = self.root.y.signum();
        let mut grid = Vec::with_capacity((rows + 1) * (across + 1));
        let mut p = self.root;
        let step = f.long / rows as f32;
        for j in 0..=rows {
            let v = j as f32 / rows as f32;
            let a = self.way + self.curve * v;
            let (to, lead) = (vec2(a.cos(), a.sin()), vec2(a.sin(), -a.cos()));
            for i in 0..=across {
                let u = i as f32 / across as f32 * 2.0 - 1.0;
                let half = f.half[usize::from(u > 0.0)] * (0.35 + 0.65 * smooth(-0.1, 0.3, v));
                // The inner vane reaches far under the next feather, so that
                // no light falls through as they fan out over a bent wrist.
                let half = if self.quill && u < 0.0 {
                    let free = if self.notch > 0.0 { 0.45 } else { 0.95 };
                    half * (1.0 + 0.6 * smooth(free, free - 0.25, v))
                } else {
                    half
                };
                let slim =
                    1.0 - self.notch * smooth(0.36, 0.52, v) * if u > 0.0 { 0.6 } else { 1.0 };
                let q = p + lead * (u * half * slim);
                let h = self.high[0]
                    + (self.high[1] - self.high[0]) * v
                    + self.tilt * u * smooth(0.0, 0.25, v)
                    + self.feather.dome * (1.0 - u * u) * half * slim
                    + self.flex * v * v;
                let at = if self.quill {
                    w.mid(q.x, q.y) + Vec3::Y * h
                } else {
                    // Walk the skin; `s` runs back on either face.
                    let s = face * (self.root.y.abs() + (q.y - self.root.y)).max(1.0);
                    w.skin(q.x, s) + w.out(q.x, s) * h
                };
                grid.push((at, vec2(u * half, v * f.long)));
            }
            p += to * step;
        }
        grid
    }
}

/// A body for a game in the making, still in millimetres.
#[derive(Debug, Default)]
pub struct Clay {
    pub body: Body,
}

/// The columns of a sheet of hide, 0 at the belly to 1 at the back, bent so that
/// many of them run along the lips: a mouth is then one clean cut.
pub(crate) struct Seam {
    columns: Vec<f32>,
    /// Which of them lies on the lips.
    home: f32,
    /// How far below the lips they are bent.
    band: f32,
}

impl Seam {
    /// So many columns below the lips and above them, and `more` at them.
    pub(crate) fn new([below, above]: [f32; 2], more: f32, home: f32) -> Self {
        const FINE: usize = 6000;
        let sum = |a: f32| {
            below * (a / home).min(1.0)
                + above * ((a - home) / (1.0 - home)).max(0.0)
                + more * smooth(home - 0.012, home + 0.012, a)
        };
        let mut columns = vec![0.0];
        for i in 1..=FINE {
            let a = i as f32 / FINE as f32;
            if sum(a) >= columns.len() as f32 {
                columns.push(a);
            }
        }
        *columns.last_mut().expect("it has columns") = 1.0;
        Self {
            columns,
            home,
            band: 0.35_f32.min(home),
        }
    }

    pub(crate) fn across(&self) -> usize {
        self.columns.len() - 1
    }

    /// Where column `i` runs when the lips are at `line`; `on` is 0 where there
    /// is no mouth.
    pub(crate) fn at(&self, i: usize, line: f32, on: f32) -> f32 {
        let (a, home) = (self.columns[i], self.home);
        let line = home + (line - home) * on;
        if a < home {
            // The columns far below, along the throat, stay as they are.
            a + (line - home) * smooth(home - self.band, home, a)
        } else {
            1.0 - (1.0 - a) * (1.0 - line) / (1.0 - home)
        }
    }

    /// Where a height lies on a hull that rises from belly to back.
    pub(crate) fn find(height: f32, hull: impl Fn(f32) -> f32) -> f32 {
        let (mut low, mut high) = (0.10f32, 0.90f32);
        for _ in 0..14 {
            let mid = 0.5 * (low + high);
            if hull(mid) < height {
                low = mid;
            } else {
                high = mid;
            }
        }
        0.5 * (low + high)
    }
}

/// Moves the corners of a sheet onto the borders of its pattern, so that these
/// do not run in steps from corner to corner. `at` holds the places of the
/// corners on the hide, `across` + 1 to a row; its edges stay where they are.
/// Gives the colour of each corner: on a border, that between its two sides.
pub(crate) fn settle(across: usize, at: &mut [Vec2], colour: impl Fn(Vec2) -> Vec3) -> Vec<Vec3> {
    let light = |q: Vec2| colour(q).element_sum().max(0.0).sqrt();
    let old = at.to_vec();
    let hue: Vec<Vec3> = old.iter().map(|q| colour(*q)).collect();
    let mut all = hue.clone();
    let tone: Vec<f32> = hue
        .iter()
        .map(|c| c.element_sum().max(0.0).sqrt())
        .collect();
    let row = across + 1;
    for k in row..old.len().saturating_sub(row) {
        if k % row == 0 || k % row == across {
            continue;
        }
        let mut best = (0.5, k);
        for n in [k - 1, k + 1, k - row, k + row] {
            if (tone[n] - tone[k]).abs() < 0.25 {
                continue;
            }
            let half = 0.5 * (tone[n] + tone[k]);
            let (mut low, mut high) = (0.0, 1.0);
            for _ in 0..6 {
                let t = 0.5 * (low + high);
                if (light(old[k].lerp(old[n], t)) < half) == (tone[k] < half) {
                    low = t;
                } else {
                    high = t;
                }
            }
            if high < best.0 {
                best = (high, n);
            }
        }
        if best.1 != k {
            at[k] = old[k].lerp(old[best.1], best.0);
            all[k] = 0.5 * (hue[k] + hue[best.1]);
        }
    }
    all
}

impl Clay {
    /// An eye on one bone. `gaze` is as long as the ball `at` is thick, `nose`
    /// is roughly where the nose is, and `open` is how much of the ball is
    /// clear, across. It goes into [`Body::eyes`], and a plain ball stands in
    /// for whoever draws no eyes.
    pub fn eye(&mut self, who: AnimalEye, bone: u8, at: Vec3, [gaze, nose]: [Vec3; 2], open: f32) {
        let ball = gaze.length();
        let gaze = gaze / ball;
        let own = EyeRecipe::animal(who, 3).anatomy;
        // Its own ball may be another size; the rims of both lie in one place.
        let size = open * ball / own.limbus_radius;
        let at = at + gaze * (ball * (1.0 - open * open).max(0.0).sqrt() - own.limbus_z() * size);
        let radius = size * own.globe_radius;
        let up = (Vec3::Y - gaze * gaze.y).normalize();
        let fore = (nose - gaze * nose.dot(gaze)).normalize();
        let high = gaze.cross(fore) * gaze.cross(fore).dot(up).signum();
        let rim = (own.limbus_radius / own.globe_radius).min(1.0);
        let grid: Vec<(Vec3, Vec3)> = (0..25 * 17)
            .map(|k| {
                let turn = (k % 25) as f32 / 24.0 * TAU;
                let (out, deep) = ((k / 25) as f32 / 16.0 * 1.55).sin_cos();
                let d = gaze * deep + (fore * turn.cos() + high * turn.sin()) * out;
                (at + d * radius, who.glance(out / rim, turn))
            })
            .collect();
        let first = self.body.indices.len();
        let away = |k: usize| (grid[k].0 - at).normalize_or(gaze);
        self.sheet(24, 16, &grid, away, [0.05, 0.0], |_| lone(bone));
        self.body.eyes.push(Eyeball {
            who,
            bone: usize::from(bone),
            at,
            gaze,
            up,
            radius,
            indices: first..self.body.indices.len(),
        });
    }

    /// A sheet of `across` by `rows` faces; its normals look towards `out`.
    pub fn sheet(
        &mut self,
        across: usize,
        rows: usize,
        grid: &[(Vec3, Vec3)],
        out: impl Fn(usize) -> Vec3,
        [rough, hair]: [f32; 2],
        held: impl Fn(usize) -> Held,
    ) {
        let first = self.body.vertices.len() as u32;
        let at = |i: usize, j: usize| j * (across + 1) + i;
        for j in 0..=rows {
            for i in 0..=across {
                let k = at(i, j);
                let dx = grid[at((i + 1).min(across), j)].0 - grid[at(i.saturating_sub(1), j)].0;
                let dy = grid[at(i, (j + 1).min(rows))].0 - grid[at(i, j.saturating_sub(1))].0;
                let hint = out(k);
                let n = dy.cross(dx).normalize_or(hint);
                let (bones, weights) = held(k);
                self.body.vertices.push(Vertex {
                    pos: grid[k].0,
                    normal: if n.dot(hint) < 0.0 { -n } else { n },
                    colour: grid[k].1,
                    rough,
                    hair,
                    grain: dy.normalize_or(Vec3::NEG_Z),
                    loose: 0.0,
                    bones,
                    weights,
                });
            }
        }
        for j in 0..rows {
            for i in 0..across {
                let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1)];
                // Cut along a border of the pattern, not across it.
                let step = |p: usize, q: usize| grid[p].1.distance_squared(grid[q].1);
                let faces = if step(a, d) + 0.01 < step(b, c) {
                    [a, b, d, a, d, c]
                } else {
                    [a, b, c, b, d, c]
                };
                self.body.indices.extend(faces.map(|k| first + k as u32));
            }
        }
    }

    /// One feather from its grid of three by `rows`, cut to its outline, `lift`
    /// towards `out`. `dye` is its colour by the way to its tip.
    pub fn feather(
        &mut self,
        f: &Feather3,
        [rough, lift]: [f32; 2],
        dye: impl Fn(f32) -> Vec3,
        grid: &[(Vec3, Vec2)],
        out: Vec3,
        held: impl Fn(f32) -> Held,
    ) {
        let rows = grid.len() / 3 - 1;
        let cut: Vec<(Vec3, Vec3)> = grid
            .chunks_exact(3)
            .enumerate()
            .flat_map(|(j, row)| {
                let v = j as f32 / rows as f32;
                // The last row still has some width, so that tips are round.
                let v = v.min(1.0 - 0.10 * f.vane.tip);
                [0usize, 1, 2].map(|i| {
                    let (p, uv) = row[i];
                    let side = usize::from(uv.x > 0.0);
                    let wide = if i == 1 {
                        0.0
                    } else {
                        (f.vane.width(v, side) / uv.x.abs().max(0.1)).min(1.0)
                    };
                    let shade = if i == 1 { 1.12 } else { 0.90 };
                    let colour = dye(v) * shade * (0.80 + 0.35 * v);
                    (row[1].0.lerp(p, wide) + out * lift, colour)
                })
            })
            .collect();
        let mut cut = cut;
        // A loose one ends round, not cut off.
        if f.vane.loose > 0.3 && rows > 0 {
            for i in [0, 2] {
                let k = rows * 3 + i;
                cut[k].0 = cut[k].0.lerp(cut[k - 3].0, 0.55);
            }
        }
        self.sheet(
            2,
            rows,
            &cut,
            |_| out,
            [rough, -1.0],
            |k| held((k / 3) as f32 / rows as f32),
        );
    }

    pub fn tube(&mut self, way: &[Vec3], size: impl Fn(f32) -> f32, colour: Vec3) {
        let rows = way.len() - 1;
        let mut grid = Vec::new();
        for (j, &p) in way.iter().enumerate() {
            let run = way[(j + 1).min(rows)] - way[j.saturating_sub(1)];
            let x = run.cross(Vec3::Y).normalize_or(Vec3::X);
            let y = x.cross(run).normalize_or(Vec3::Y);
            for i in 0..=8 {
                let (s, c) = (i as f32 / 8.0 * TAU).sin_cos();
                grid.push((p + (x * c + y * s) * size(j as f32 / rows as f32), colour));
            }
        }
        let hints: Vec<Vec3> = grid
            .iter()
            .enumerate()
            .map(|(k, g)| (g.0 - way[k / 9]).normalize_or(Vec3::Y))
            .collect();
        self.sheet(
            8,
            rows,
            &grid,
            |k| hints[k],
            [0.6, 0.0],
            |_| ([TRUNK, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
        );
    }
}

impl Clay {
    /// Takes the seam out of the last sheet, whose first and last column lie on
    /// each other.
    pub(crate) fn close(&mut self, across: usize, rows: usize) {
        let first = self.body.vertices.len() - (across + 1) * (rows + 1);
        for j in 0..=rows {
            let a = first + j * (across + 1);
            let [p, q] = [a, a + across].map(|k| self.body.vertices[k].normal);
            let n = (p + q).normalize_or(p);
            for k in [a, a + across] {
                self.body.vertices[k].normal = n;
            }
        }
    }

    /// A lump of flesh made by [`crate::shape::nets`]: `at` gives place, way
    /// out and colour of each corner.
    pub(crate) fn lump(
        &mut self,
        skin: &crate::shape::Skin,
        rough: f32,
        (bones, weights): Held,
        at: impl Fn(usize) -> (Vec3, Vec3, Vec3),
    ) {
        let first = self.body.vertices.len() as u32;
        self.body.vertices.extend((0..skin.p.len()).map(|k| {
            let (pos, normal, colour) = at(k);
            Vertex {
                pos,
                normal,
                colour,
                rough,
                hair: 0.0,
                grain: Vec3::NEG_Y,
                loose: 0.0,
                bones,
                weights,
            }
        }));
        let all = skin.tris.iter().flatten().map(|&k| first + k as u32);
        self.body.indices.extend(all);
    }

    /// How many corners it has so far.
    #[must_use]
    pub fn count(&self) -> usize {
        self.body.vertices.len()
    }

    /// All from `start` on is the lower half of a bill, which hinges there.
    pub(crate) fn bill(&mut self, start: usize, hinge: Vec3) {
        let all = (start as u32..self.count() as u32).map(|k| (k, 1.0)).collect();
        self.body.bill = Some((all, hinge));
    }

    /// Parts a head that is one skin along its mouth, so that the lower half of
    /// its bill can open. `above` tells how far a place lies over the line of
    /// the mouth, `reach` how far one there goes with the jaw, 0 behind the
    /// corner of the mouth to 1. Only what hangs on `skull` alone is parted.
    pub(crate) fn part(&mut self, skull: u8, hinge: Vec3, above: impl Fn(Vec3) -> f32, reach: impl Fn(Vec3) -> f32) {
        const ROWS: usize = 14;
        let body = &mut self.body;
        let height: Vec<f32> = body.vertices.iter().map(|v| above(v.pos)).collect();
        let mut below: Vec<bool> = height.iter().map(|&h| h < 0.0).collect();
        let far: Vec<f32> = body
            .vertices
            .iter()
            .map(|v| if v.bones[0] == skull && v.weights[0] > 0.99 { reach(v.pos) } else { 0.0 })
            .collect();
        // Faces across the line are cut at it, and get corners for either side.
        let mut cuts = std::collections::HashMap::new();
        let mut rim = Vec::new();
        let mut faces = Vec::with_capacity(body.indices.len());
        // The eyes keep their place in the list.
        let kept = body.eyes.iter().map(|e| e.indices.end).max().unwrap_or(0);
        let mut more = Vec::new();
        for (f, t) in body.indices.chunks_exact(3).enumerate() {
            let t = [t[0], t[1], t[2]];
            let eye = body.eyes.iter().any(|e| e.indices.contains(&(3 * f)));
            let over = t.map(|k| !below[k as usize]);
            let lone = (0..3).find(|&k| over[k] != over[(k + 1) % 3] && over[k] != over[(k + 2) % 3]);
            let Some(k) = lone.filter(|_| !eye && t.iter().any(|&k| far[k as usize] > 0.0)) else {
                faces.extend(t);
                continue;
            };
            let [a, b, c] = [t[k], t[(k + 1) % 3], t[(k + 2) % 3]];
            let mut cut = |a: u32, b: u32| {
                *cuts.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    let (a, b) = (a.min(b), a.max(b));
                    let on = height[a as usize] / (height[a as usize] - height[b as usize]);
                    let (p, q) = (body.vertices[a as usize].clone(), &body.vertices[b as usize]);
                    let mut new = p;
                    new.pos = new.pos.lerp(q.pos, on);
                    new.normal = new.normal.lerp(q.normal, on).normalize_or(q.normal);
                    new.colour = new.colour.lerp(q.colour, on);
                    let at = body.vertices.len() as u32;
                    rim.push(new.pos);
                    body.vertices.extend([new.clone(), new]);
                    below.extend([false, true]);
                    at
                })
            };
            let (p, q) = (cut(a, b), cut(a, c));
            let (own, other) = if over[k] { (0, 1) } else { (1, 0) };
            faces.extend([a, p + own, q + own]);
            more.extend([p + other, b, c, p + other, c, q + other]);
        }
        debug_assert!(faces.len() >= kept);
        faces.extend(more);
        body.indices = faces;
        let mut all: Vec<(u32, f32)> = Vec::new();
        for (k, v) in body.vertices.iter().enumerate() {
            let own = far.get(k).copied().unwrap_or_else(|| reach(v.pos));
            if below[k] && own > 0.0 {
                all.push((k as u32, own));
            }
        }
        // Roof and floor of the mouth, from rim to rim.
        rim.retain(|&p| reach(p) > 0.0);
        let (low, high) = rim.iter().fold((f32::MAX, f32::MIN), |(l, h), p| (l.min(p.z), h.max(p.z)));
        let mut rows = [Vec3::ZERO; ROWS];
        for p in rim {
            let j = ((p.z - low) / (high - low) * (ROWS as f32 - 0.01)) as usize;
            if p.x.abs() > rows[j].x {
                rows[j] = p.with_x(p.x.abs());
            }
        }
        let mut rows: Vec<Vec3> = rows.into_iter().filter(|p| p.x > 0.0).collect();
        // An even line, not one that jumps from corner to corner.
        for _ in 0..3 {
            for j in 1..rows.len().saturating_sub(1) {
                rows[j] = 0.5 * rows[j] + 0.25 * (rows[j - 1] + rows[j + 1]);
            }
        }
        let half: Vec<_> = rows
            .iter()
            .flat_map(|&p| [-1.0, 1.0].map(|s| (vec3(s * 0.95 * p.x, p.y, p.z), Vec3::ZERO)))
            .collect();
        for upper in [true, false] {
            let first = self.count();
            // A little towards the other half, clear of the walls of the rim.
            let inside = |&(p, n): &(Vec3, Vec3)| (p + Vec3::Y * p.x.abs() * if upper { -0.10 } else { 0.10 }, n);
            let half: Vec<_> = half.iter().map(inside).collect();
            self.palate(1, half.len() / 2, &half, upper, 0.0);
            for k in first..self.count() {
                self.body.vertices[k].bones[0] = skull;
                if !upper {
                    all.push((k as u32, reach(self.body.vertices[k].pos)));
                }
            }
        }
        self.body.bill = Some((all, hinge));
    }

    /// The inner face of half a bill that is a sheet from rim to rim, `across`
    /// by `rows` faces: roof or floor of the mouth, hollowed by `vault` of its breadth.
    pub(crate) fn palate(&mut self, across: usize, rows: usize, half: &[(Vec3, Vec3)], upper: bool, vault: f32) {
        let up = if upper { 1.0 } else { -1.0 };
        let grid: Vec<_> = (0..5 * rows)
            .map(|k| {
                let (u, j) = ((k % 5) as f32 / 4.0, k / 5);
                let [l, r] = [0, across].map(|i| half[j * (across + 1) + i].0);
                let vault = Vec3::Y * up * vault * l.distance(r) * (u * std::f32::consts::PI).sin();
                let deep = 0.45 + 0.55 * smooth(0.0, 0.5, j as f32 / rows as f32);
                (l.lerp(r, u) + vault, vec3(0.42, 0.115, 0.085) * deep)
            })
            .collect();
        self.sheet(4, rows - 1, &grid, |_| Vec3::Y * -up, [0.22, 0.0], |_| lone(SKULL));
    }

    /// Hangs all corners from `start` on, by where they are, on other bones.
    pub fn hold(&mut self, start: usize, held: impl Fn(Vec3) -> Held) {
        for v in &mut self.body.vertices[start..] {
            (v.bones, v.weights) = held(v.pos);
        }
    }

    /// In metres, with its bones.
    #[must_use]
    pub fn done(self, bones: &[Vec3]) -> Body {
        let mut body = self.body;
        for v in &mut body.vertices {
            v.pos *= 0.001;
        }
        for e in &mut body.eyes {
            e.at *= 0.001;
            e.radius *= 0.001;
        }
        if let Some((_, hinge)) = &mut body.bill {
            *hinge *= 0.001;
        }
        body.rest = bones.iter().map(|&p| p * 0.001).collect();
        body
    }
}
/// How a kind of bird flies.
#[derive(Clone, Copy, Debug)]
pub struct Manner {
    /// Metres a second.
    pub speed: f32,
    /// How it beats its wings, by Instinct, and from tip to tip of them in
    /// metres.
    pub way: &'static Way,
    pub span: f32,
    /// How far the tips of its open wings are above and behind the wrists, as
    /// shares of half the span: so its body is made, a test checks it.
    pub tip: [f32; 2],
    /// It beats all the time but for a short glide.
    pub busy: bool,
    /// Seconds from one burst of beats to the next with a glide between, for
    /// one that goes up and down in waves; else 0.
    pub waves: f32,
    /// How far down it looks, and how much it turns its head to look about.
    pub bow: f32,
    pub gaze: f32,
}

/// One that circles on rising air, and beats its wings a few times when it
/// must, or beats them all the way and rests for a moment now and then.
#[derive(Clone, Debug)]
pub struct Flight {
    pub manner: Manner,
    pub at: Vec3,
    /// Which way it flies: 0 is along +z, and it grows to its left.
    pub yaw: f32,
    /// Metres a second through the air.
    pub speed: f32,
    /// How far it leans to its left.
    pub bank: f32,
    /// How full its beats are, 0 on still wings.
    pub beat: f32,
    /// How hard it works, 0 on its way and 1 as it takes off, climbs or comes
    /// in: it beats faster and wider then.
    pub strain: f32,
    /// Where in a beat it is: 0 at the top, and about half way at the bottom.
    pub phase: f32,
    /// How far its nose points up.
    pub pitch: f32,
    /// How far it has come down to sit: 0 in the air; towards 1 it rears up,
    /// and lays its wings back at its sides.
    pub settle: f32,
    /// How far it has drawn its wings in to fall on a fish: half way they are
    /// bent, at 1 they lie back along its sides.
    pub tuck: f32,
    /// The air it flies in: calm, unless somebody lets it blow.
    pub wind: Wind,
    /// What the gusts do to it.
    pub buffet: Buffet,
    time: f32,
    /// How hard its beats are, and that the last one is over.
    work: f32,
    ends: bool,
    /// How hard it would work, which it takes up softly.
    strains: f32,
    /// How many beats it has done.
    count: u32,
    own: f32,
    /// Damped turn curvature rate (rad/s) for smooth banking anticipation.
    turn_rate: f32,
    /// Smoothed deceleration factor (0..1) for tail braking pitch coupling.
    decel: f32,
    pub rest: Vec<Vec3>,
}

impl Flight {
    #[must_use]
    pub fn new(manner: Manner, bones: &[Vec3], at: Vec3, yaw: f32, time: f32) -> Self {
        Self {
            manner,
            at,
            yaw,
            speed: manner.speed,
            bank: 0.0,
            beat: 0.0,
            strain: 0.0,
            strains: 0.0,
            // No two of a flock beat together.
            phase: (0.37 * time).rem_euclid(1.0),
            pitch: 0.0,
            settle: 0.0,
            tuck: 0.0,
            wind: wind::CALM,
            buffet: Buffet::default(),
            time,
            work: 0.0,
            ends: true,
            count: 0,
            own: time,
            turn_rate: 0.0,
            decel: 0.0,
            rest: bones.iter().map(|&p| p * 0.001).collect(),
        }
    }

    /// On by `dt` seconds, round `centre` at a distance of `round` metres.
    pub fn step(&mut self, dt: f32, centre: Vec3, round: f32) {
        self.time += dt;
        let off = (self.at - centre).with_y(0.0);
        let far = off.length().max(0.1);
        // Along the circle, and back to it when it has drifted off.
        let out = off / far;
        let round_ = vec3(out.z, 0.0, -out.x);
        let want = (round_ - out * ((far - round) / round).clamp(-1.2, 1.2)).normalize();
        let ahead = want.x.atan2(want.z);
        let miss = (ahead - self.yaw + PI).rem_euclid(TAU) - PI;
        // Still air drags it down; it beats until it is up again.
        let low = centre.y - self.at.y;
        let tired = (self.time * 0.31).sin() + (self.time * 0.127).sin() > 1.55;
        let waves = self.manner.waves;
        let glides = waves > 0.0 && (self.time / waves).fract() > 0.58;
        let work = if (low > 2.5 || tired != self.manner.busy) && !glides {
            1.0
        } else {
            0.0
        };
        self.works(dt, work, 1.6 * self.manner.way.beats[0]);
        let turning = (self.speed / round * smooth(1.5, 0.3, (far - round).abs() / round)
            + 0.6 * miss)
            .clamp(-0.75, 0.75);
        self.turn_rate += (turning - self.turn_rate) * (1.0 - (-4.0 * dt).exp());
        self.decel *= (-4.0 * dt).exp();
        let lean = (self.speed * self.turn_rate / 9.81).atan();
        self.bank += (lean - self.bank) * (1.0 - (-1.2 * dt).exp());
        // It turns as much as it leans.
        self.yaw += 9.81 * self.bank.tan() / self.speed * dt;
        let climb = 0.35 * low.clamp(-3.0, 3.0) * (0.4 + self.beat)
            + 0.25 * (self.time * 0.6).sin()
            + if waves > 0.0 {
                2.2 * (self.beat - 0.55)
            } else {
                0.0
            };
        self.at += (vec3(self.yaw.sin(), 0.0, self.yaw.cos()) * self.speed + Vec3::Y * climb) * dt;
        self.beats(dt, climb / 3.0);
    }

    /// On by `dt` seconds to `at`, on a way that somebody else has laid. `work`
    /// is how hard it beats, `settle` how far it has come down to sit. It looks
    /// along its way and leans into its turns.
    pub fn carry(&mut self, dt: f32, at: Vec3, work: f32, settle: f32) {
        self.time += dt;
        let way = (at - self.at) / dt.max(1e-4);
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        // What carries it is its way through the air, not over the ground: in a
        // wind from the side its nose points into that.
        let air = way - self.wind.mean(at.y) * (1.0 - settle).max(0.0);
        let prev_speed = self.speed;
        self.speed = air.length();
        let raw_decel = ((prev_speed - self.speed) / dt.max(1e-4) / 6.0).clamp(0.0, 1.0);
        self.decel += (raw_decel - self.decel) * soft(4.5);
        if air.with_y(0.0).length() > 0.05 {
            let miss = (air.x.atan2(air.z) - self.yaw + PI).rem_euclid(TAU) - PI;
            // Smooth damped turn curvature instead of raw turn / dt spikes.
            let raw_rate = (miss * 6.0).clamp(-4.0, 4.0);
            self.turn_rate += (raw_rate - self.turn_rate) * soft(5.5);
            // one that falls nearly straight down does not flip round when its way does
            let turn = (miss * soft(12.0)).clamp(-4.0 * dt, 4.0 * dt);
            self.yaw += turn;
            let lean = (self.speed * self.turn_rate / 9.81).atan();
            self.bank += (lean.clamp(-0.9, 0.9) * (1.0 - settle) - self.bank) * soft(5.0);
        } else {
            self.turn_rate *= 1.0 - soft(5.5);
        }
        let up = way.y.atan2(air.with_y(0.0).length().max(1.0));
        // One that falls looks where it falls.
        let nose = 0.7 * up.clamp(-0.8, 0.8) * (1.0 - self.tuck) + up * self.tuck;
        self.pitch += (nose - self.pitch) * soft(6.0);
        self.at = at;
        self.settle = settle;
        self.works(dt, work, (4.0 * self.manner.way.beats[0]).min(14.0));
        // Slow flight is hard work, and so is the way up.
        let slow = smooth(0.75, 0.35, self.speed / self.manner.speed);
        self.beats(dt, slow.max(way.y / 2.5).max(1.6 * settle));
    }

    /// Beats so hard, or stops: from a glide down at once, and back into one on
    /// the way up.
    fn works(&mut self, dt: f32, work: f32, quick: f32) {
        let way = self.manner.way;
        if work < 0.05 {
            let step = dt * way.rate(self.strain);
            let free = self.settle.max(self.tuck) > 0.02;
            self.ends |= free || way.ends(self.phase, step);
        } else {
            if self.beat < 0.03 {
                self.phase = way.starts();
            }
            self.ends = false;
            self.work = work;
        }
        let to = if self.ends { 0.0 } else { self.work };
        self.beat += (to - self.beat) * (1.0 - (-quick * dt).exp());
    }

    /// The gusts at both wings.
    fn blown(&mut self, dt: f32) {
        if self.wind.calm() {
            return;
        }
        let ahead = vec3(self.yaw.sin(), 0.0, self.yaw.cos());
        let left = vec3(ahead.z, 0.0, -ahead.x) * (0.25 * self.manner.span);
        let air = [1.0, -1.0].map(|side| {
            let gust = self.wind.gust(self.at + left * side);
            // Wings that lie at its sides catch none.
            let open = (1.0 - self.settle.max(self.tuck)).max(0.0);
            [-gust.dot(ahead) * open, gust.y * open]
        });
        self.buffet.step(dt, self.manner.span, self.speed, air);
    }

    /// How much this beat differs from the common one: how long it is and how
    /// wide.
    fn differs(&self) -> [f32; 2] {
        let to = smooth(0.0, 0.35, self.phase);
        [0.0, 0.41].map(|k| {
            let [was, is] = [0, 1].map(|n| wind::draw(self.count + n, self.own + k));
            1.0 + self.manner.way.vary * (was + (is - was) * to)
        })
    }

    /// On in its beat by `dt` seconds, when it has to work so hard.
    fn beats(&mut self, dt: f32, strain: f32) {
        self.blown(dt);
        // What the air does not carry, it has to.
        let strain = strain - self.buffet.load().min(0.0);
        let soft = 1.0 - (-5.0 * dt).exp();
        self.strains += (strain.clamp(0.0, 1.0) - self.strains) * soft;
        self.strain += (self.strains - self.strain) * soft;
        let rate = self.manner.way.rate(self.strain) * smooth(0.02, 0.2, self.beat);
        let next = self.phase + dt * rate * self.differs()[0];
        self.count = self.count.wrapping_add(next as u32);
        self.phase = next.fract();
    }

    /// Upper arm, forearm and hand of its left wing as its body is made: from
    /// joint to joint, and from the wrist to the very tip.
    fn made(&self) -> [Vec3; 3] {
        let at = |k: usize| self.rest[usize::from(ARMS[0]) + k];
        let half = 0.5 * self.manner.span;
        let [up, back] = self.manner.tip;
        let tip = vec3(half - at(2).x, up * half, -back * half);
        [at(1) - at(0), at(2) - at(1), tip]
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let t = self.time;
        let open = 1.0 - self.settle.max(self.tuck).clamp(0.0, 1.0);
        let float = self.manner.way.floats(t, self.own);
        let rolls = self.buffet.roll() + open * float.roll;
        let lean = self.bank + rolls;
        let rears = 0.95 * smooth(0.0, 0.7, self.settle);
        let calm = 1.0 - self.beat;
        let sway = |speed: f32, k: f32| (t * speed + k).sin();
        // Landing braking wing-cup flare across settle in 0.25..0.85 before
        // tucking cleanly at > 0.85.
        let flare = smooth(0.25, 0.52, self.settle) * smooth(0.96, 0.78, self.settle);
        // Drawn in, it does not beat.
        let laid = smooth(0.76, 1.0, self.settle);
        // Bent like a W first, then straight back.
        let bent = smooth(0.0, 0.55, self.tuck) * smooth(1.0, 0.60, self.tuck);
        let gone = smooth(0.60, 1.0, self.tuck);
        let full = self.beat * (1.0 - laid) * (1.0 - bent.max(gone));
        let way = self.manner.way;
        let made = self.made();
        let bones = made.map(Vec3::length);
        let limb = way.limb(
            air::Wing { bones },
            self.phase,
            full * self.differs()[1],
            self.strain,
        );
        let trunk = Quat::from_rotation_y(self.yaw)
            * Quat::from_rotation_x(-0.05 - open * float.nod - self.pitch - rears - limb.nod)
            * Quat::from_rotation_z(-lean);
        let mut joints = vec![(trunk, self.at); self.rest.len()];
        let hang = |joints: &mut [(Quat, Vec3)], bone: usize, on: usize, turn: Quat| {
            let (up, start) = joints[on];
            joints[bone] = (
                (up * turn).normalize(),
                start + up * (self.rest[bone] - self.rest[on]),
            );
        };
        // Its head stays level, and looks over the ground on the inside.
        let look = 0.35 * sway(0.43, 1.0) + 0.25 * (4.0 * self.bank).tanh();
        hang(
            &mut joints,
            usize::from(SKULL),
            0,
            Quat::from_rotation_z(self.bank * 0.85 + rolls)
                * Quat::from_rotation_y(look * self.manner.gaze)
                * Quat::from_rotation_x(
                    self.manner.bow
                        + 0.15 * calm * sway(0.31, 2.0)
                        + 0.7 * self.pitch * (1.0 - self.tuck)
                        + limb.nod
                        + open * float.nod
                        + rears,
                ),
        );
        // The tail steers and fans down as a brake during landing flare / decel.
        let tail_brake = -0.42 * flare - 0.26 * self.decel * (1.0 - self.tuck);
        hang(
            &mut joints,
            usize::from(RUDDER),
            0,
            Quat::from_rotation_z(0.25 * sway(0.9, 0.5) - 0.3 * self.bank - 0.8 * rolls)
                * Quat::from_rotation_x(0.06 * sway(1.3, 0.0) + tail_brake),
        );
        // How much of its hand lies beyond where the fingers bend.
        let free = 1.0 - (self.rest[6].x - self.rest[5].x) / made[2].x;
        for (s, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let k = usize::from(ARMS[s]);
            // It never lies still on the air; a beat hides some of that.
            let some = open * (1.0 - 0.5 * full);
            let [arm, hand] = [float.arms[s], float.hands[s]].map(|a| a * some);
            let lift = self.buffet.lifts()[s];
            // Gliding, it bends its wings more the harder it blows.
            let bend = (1.0 - full)
                * (way.tucks.to_radians() * self.wind.mean(self.at.y).length()
                    + open * float.draws);
            // How much further up and back than Instinct has each joint: the
            // wing gives in the wind, and is drawn in to fall or to sit.
            let more = [
                (
                    arm + lift + 0.26 * flare,
                    0.61 * bend + 1.2 * laid + 0.25 * bent + 1.25 * gone - 0.22 * flare,
                ),
                (0.0, -bend - 0.55 * bent),
                (hand + 0.18 * flare, 2.26 * bend + 1.25 * bent + 0.2 * gone),
            ];
            // Which way each part of the wing points, and the bone in it.
            let (mut points, mut was) = (Quat::IDENTITY, Quat::IDENTITY);
            for (j, (up, back)) in more.into_iter().enumerate() {
                let own = 1.0 - bent.max(gone).max(laid);
                let mut joint = Quat::IDENTITY.slerp(limb.joints[j], own);
                if side < 0.0 {
                    joint = air::mirrored(joint);
                }
                points *= Quat::from_rotation_z(up * (1.0 - laid) * side)
                    * joint
                    * Quat::from_rotation_y(back * side);
                if j == 0 {
                    points *= Quat::from_rotation_x(self.buffet.nose());
                }
                let mut bone = points;
                if j == 2 {
                    // A film shows where the very tip is, bent as it was.
                    bone *= Quat::from_rotation_z(-free * limb.tip * side);
                }
                // Bodies are made with their wings a bit arched and drawn in.
                // A still wing keeps that; a film counts from a straight one.
                let own = (made[j] * vec3(side, 1.0, 1.0)).normalize_or(Vec3::X * side);
                let straight = Quat::from_rotation_arc(own, Vec3::X * side);
                bone *= Quat::IDENTITY.slerp(straight, full.min(1.0));
                hang(
                    &mut joints,
                    k + j,
                    if j == 0 { 0 } else { k + j - 1 },
                    was.inverse() * bone,
                );
                was = bone;
            }
            // A sheet of skin holds the front edge straight from the shoulder
            // to the wrist, and the feathers behind it slide over each other
            // as the elbow bends: what shows follows that line, until the wing
            // is folded so far that the elbow stands out.
            let [arm, fore] = [k, k + 1].map(|j| (joints[j].0, self.rest[j + 1] - self.rest[j]));
            let [a, b] = [arm.0 * arm.1, fore.0 * fore.1];
            let wrist = joints[k].1 + a + b;
            let taut = 0.9 * smooth(1.9, 1.1, a.angle_between(b));
            let line = (a + b).normalize_or(a);
            for (j, turn, bone) in [(k, arm.0, a), (k + 1, fore.0, b)] {
                let onto = Quat::from_rotation_arc(bone.normalize_or(line), line);
                joints[j].0 = (Quat::IDENTITY.slerp(onto, taut) * turn).normalize();
            }
            joints[k + 1].1 = wrist - joints[k + 1].0 * fore.1;
            // Fingers bend up while they carry.
            let tip = 0.10 * (1.0 - full) + hand + limb.tip;
            hang(&mut joints, k + 3, k + 2, Quat::from_rotation_z(tip * side));
        }
        // The trunk goes up as the wings come down; the neck takes most of it
        // away from the head.
        for (k, (_, at)) in joints.iter_mut().enumerate() {
            let part = if k == usize::from(SKULL) {
                way.head
            } else {
                1.0
            };
            at.y +=
                part * (limb.rise + open * float.heave * self.manner.span) + self.buffet.heave();
        }
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{condor, cormorant, crow, flamingo, frigatebird, griffon, gull, macaw, owl, pelican, tern};
    use crate::{crane, eagle, fowl, hawk, seabird::Kind, toucan, vulture};

    /// Every bird that flies this way, and its body.
    fn all() -> Vec<(&'static str, Flight, Body)> {
        let sea = |name, k: &'static Kind| (name, k.flight(Vec3::ZERO, 0.0, 0.0), k.grow());
        let of = |f: fn(Vec3, f32, f32) -> Flight| f(Vec3::ZERO, 0.0, 0.0);
        vec![
            sea("gull", &gull::WESTERN),
            sea("pelican", &pelican::CALIFORNIAN),
            sea("cormorant", &cormorant::DOUBLE_CRESTED),
            sea("goldfinch", &crate::goldfinch::MALE),
            sea("tern", &tern::ELEGANT),
            sea("eagle", &eagle::GOLDEN),
            sea("hawk", &hawk::RED_TAILED),
            sea("crane", &crane::SANDHILL),
            sea("duck", &crate::duck::MALLARD),
            sea("goose", &crate::goose::GREYLAG),
            sea("turkey", &crate::turkey::GOBBLER),
            sea("roadrunner", &crate::roadrunner::ROADRUNNER),
            sea("vulture", &vulture::TURKEY),
            sea("white-backed vulture", &griffon::WHITE_BACKED),
            sea("frigatebird", &frigatebird::MAGNIFICENT),
            sea("rooster", &fowl::COCK),
            sea("hen", &crate::hen::HEN),
            ("condor", of(condor::flight), condor::grow()),
            ("crow", of(crow::flight), crow::grow()),
            ("owl", of(owl::flight), owl::grow()),
            ("flamingo", of(flamingo::flight), flamingo::grow()),
            ("macaw", of(macaw::flight), macaw::grow()),
            ("toucan", of(toucan::flight), toucan::grow()),
        ]
    }

    /// The tips of the wings it really has go as far as Instinct says.
    #[test]
    fn the_tips_of_every_bird_go_as_far_as_measured() {
        // All that is wrong at once, for the sake of whoever has to mend it.
        let mut bad = Vec::new();
        let mut check = |good: bool, what: String| {
            if !good {
                bad.push(what);
            }
        };
        for (name, mut fly, body) in all() {
            let far = |v: &&Vertex| ordered(v.pos.x);
            let tip = body.vertices.iter().max_by_key(far).expect("a body").pos.x;
            let span = fly.manner.span;
            check(
                (2.0 * tip / span - 1.0).abs() < 0.03,
                format!("{name}: {tip} of {span}"),
            );
            let far = body.vertices.iter().max_by_key(far).expect("a body").pos;
            let off = far - fly.rest[usize::from(ARMS[0]) + 2] - fly.made()[2];
            check(off.length() < 0.02 * span, format!("{name}: {off}"));
            fly.beat = 1.0;
            let (mut low, mut high) = (f32::MAX, f32::MIN);
            for i in 0..200 {
                fly.phase = i as f32 / 200.0;
                let pose = fly.pose();
                let (trunk, at) = pose.joints[0];
                let last = body.posed(&pose);
                let k = body
                    .vertices
                    .iter()
                    .position(|v| v.pos.x == tip)
                    .unwrap_or(0);
                let shoulder = pose.joints[usize::from(ARMS[0])].1;
                let d = trunk.inverse() * (last[k].0 - shoulder);
                let up = d.y.atan2(d.with_y(0.0).length()).to_degrees();
                (low, high) = (low.min(up), high.max(up));
                assert!(at.is_finite());
            }
            let wants = fly.manner.way.stroke(0.0);
            println!("{name}: {low:.0} to {high:.0}, wants {wants}");
            check(
                ((high - low) / wants - 1.0).abs() < 0.15,
                format!("{name}: {low} to {high}, not {wants}"),
            );
            // As far up as down as in the films, but for a few degrees.
            check(
                (0.5 * (high + low)).abs() < 8.0,
                format!("{name}: {low} to {high}"),
            );
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }

    /// A gliding pelican holds its arms up and its hands down as filmed, on
    /// average over a minute.
    #[test]
    fn a_pelican_glides_on_the_wings_of_the_film() {
        let k = &pelican::CALIFORNIAN;
        let mut fly = k.flight(Vec3::ZERO, 0.0, 0.0);
        let body = k.grow();
        let far = |i: &usize| ordered(body.vertices[*i].pos.x);
        let last = (0..body.vertices.len()).max_by_key(far).expect("a body");
        let deg = |v: Vec3| v.y.atan2(v.with_y(0.0).length()).to_degrees();
        let mut mean = [0.0f32; 2];
        for i in 0..60 {
            fly.time = i as f32;
            let pose = fly.pose();
            let level = pose.joints[0].0.inverse();
            let tip = body.posed(&pose)[last].0;
            let [shoulder, wrist] = [0, 2].map(|j| pose.joints[usize::from(ARMS[0]) + j].1);
            mean[0] += deg(level * (wrist - shoulder)) / 60.0;
            mean[1] += deg(level * (tip - wrist)) / 60.0;
        }
        println!("arms {:.1}, hands {:.1}", mean[0], mean[1]);
        assert!((5.0..8.0).contains(&mean[0]) && (-7.0..-2.0).contains(&mean[1]));
    }

    fn ordered(x: f32) -> i32 {
        (x * 1e5) as i32
    }

    /// From beats to a glide, up, down and round, no bone is thrown.
    #[test]
    fn nothing_jerks() {
        for (name, mut fly, blows) in all()
            .into_iter()
            .flat_map(|(name, fly, _)| [0.0, 9.0].map(|w| (name, fly.clone(), w)))
        {
            fly.wind.blows = vec3(0.8, 0.0, -0.6) * blows;
            fly.wind.ground = -8.0;
            let dt = 1.0 / 60.0;
            let speed = fly.manner.speed;
            let (mut at, mut was): (Vec3, Vec<Vec<Vec3>>) = (Vec3::ZERO, Vec::new());
            for i in 0..1200 {
                let t = i as f32 * dt;
                let slow = 1.0 - 0.6 * smooth(12.0, 15.0, t);
                let climb = 2.0 * (0.7 * t).sin();
                let yaw = 0.8 * (0.5 * t).sin();
                at += (vec3(yaw.sin(), 0.0, yaw.cos()) * speed * slow + Vec3::Y * climb) * dt;
                let work = f32::from((t / 3.0).fract() < 0.6);
                fly.wind.time = t;
                fly.carry(dt, at, work, smooth(17.0, 19.0, t));
                let pose = fly.pose();
                // Each bone's start against the trunk's, its own wing long.
                was.push(
                    (0..11)
                        .map(|k| (pose.joints[k].1 - fly.at) / fly.manner.span)
                        .collect(),
                );
            }
            // What the hardest beat asks of a wrist, and half as much again.
            let round = fly.manner.way.beats[1] * TAU;
            let mut worst = (0.0f32, 0, 0);
            for (i, w) in was.windows(3).enumerate().skip(60) {
                for k in 0..11 {
                    let a = (w[2][k] - 2.0 * w[1][k] + w[0][k]).length() / (dt * dt);
                    if a > worst.0 {
                        worst = (a, i, k);
                    }
                }
            }
            println!(
                "{name} in {blows} m/s: {:.2} at {} of {}",
                worst.0 / round / round,
                worst.1,
                worst.2
            );
            assert!(worst.0 < 0.8 * round * round, "{name}");
        }
    }

    #[test]
    fn landing_flare_cups_wings_and_brakes_tail_before_tuck() {
        let k = &gull::WESTERN;
        let mut fly = k.flight(Vec3::ZERO, 0.0, 0.0);
        fly.beat = 0.0;
        let tail_y = |f: &Flight| (f.pose().joints[usize::from(RUDDER)].0 * Vec3::NEG_Z).y;
        let arm_y = |f: &Flight| {
            let p = f.pose();
            (p.joints[usize::from(ARMS[0]) + 1].1 - p.joints[usize::from(ARMS[0])].1).y
        };
        fly.settle = 0.0;
        let cruise_tail = tail_y(&fly);
        let cruise_arm = arm_y(&fly);
        fly.settle = 0.55;
        let flare_tail = tail_y(&fly);
        let flare_arm = arm_y(&fly);
        assert!(
            flare_tail < cruise_tail - 0.10,
            "tail brake did not drop: flare={flare_tail} cruise={cruise_tail}"
        );
        assert!(
            flare_arm > cruise_arm,
            "wing did not cup up during flare: flare={flare_arm} cruise={cruise_arm}"
        );
        // Braking decel couples onto rudder even while flying.
        fly.settle = 0.0;
        fly.decel = 0.8;
        let decel_tail = tail_y(&fly);
        assert!(
            decel_tail < cruise_tail - 0.08,
            "decel tail brake missing: decel={decel_tail} cruise={cruise_tail}"
        );
    }

    /// With the wind from its left it points its nose there, and gusts move
    /// its wings more than its trunk.
    #[test]
    fn birds_take_the_wind() {
        for (name, mut fly, _) in all() {
            let dt = 1.0 / 60.0;
            let speed = fly.manner.speed;
            fly.wind.blows = Vec3::NEG_X * 0.4 * speed;
            fly.wind.ground = -15.0;
            let (mut heaves, mut leans, mut lifts) = (0.0f32, 0.0f32, 0.0f32);
            for i in 0..3600 {
                let t = i as f32 * dt;
                fly.wind.time = t;
                fly.carry(dt, Vec3::Z * speed * t, 0.8, 0.0);
                if i > 120 {
                    let b = &fly.buffet;
                    heaves = heaves.max(b.heave().abs());
                    leans = leans.max(b.roll().abs());
                    lifts = lifts.max(b.lifts()[0].abs());
                }
            }
            let [heave, lean, lift] = [heaves, leans.to_degrees(), lifts.to_degrees()];
            println!(
                "{name}: nose {:.0}, lifts {lift:.0}, leans {lean:.0}, heaves {heave:.2} m",
                fly.yaw.to_degrees()
            );
            assert!(fly.yaw > 0.3 && fly.yaw < 0.7, "{name}: {}", fly.yaw);
            assert!(fly.bank.abs() < 0.02, "{name}: {}", fly.bank);
            assert!((2.0..25.0).contains(&lift), "{name}: {lift}");
            assert!((0.5..25.0).contains(&lean), "{name}: {lean}");
            assert!((0.02..0.8).contains(&heave), "{name}: {heave}");
        }
    }
}
