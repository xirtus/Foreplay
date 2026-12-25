//! What flying birds share: an arm on paper, the feathers that are laid on it,
//! the body a game gets of them, and the flight itself.

use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::gait::{Effort, Pose};
use crate::lids::Eyeball;
use crate::plumage::Feather3;
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::{AnimalEye, EyeRecipe};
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
        let hand = smooth(wrist - 55.0 * size, wrist + 45.0 * size, x);
        let arm = smooth(elbow + 70.0 * size, elbow - 70.0 * size, x) * (1.0 - body);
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
        if f.vane.loose > 0.6 && rows > 0 {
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

    /// How many corners it has so far.
    #[must_use]
    pub fn count(&self) -> usize {
        self.body.vertices.len()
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
        body.rest = bones.iter().map(|&p| p * 0.001).collect();
        body
    }
}
/// How a kind of bird flies.
#[derive(Clone, Copy, Debug)]
pub struct Manner {
    /// Metres a second, and beats a second.
    pub speed: f32,
    pub rate: f32,
    /// It beats all the time but for a short glide.
    pub busy: bool,
    /// Seconds from one burst of beats to the next with a glide between, for
    /// one that goes up and down in waves; else 0.
    pub waves: f32,
    /// How far up and down its arms go, and how far it folds them on the way
    /// up.
    pub sweep: f32,
    pub fold: f32,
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
    /// How hard it beats, 0 on still wings.
    pub beat: f32,
    /// Where in a beat it is: 0 at the top, 0.45 at the bottom.
    pub phase: f32,
    /// How far its nose points up.
    pub pitch: f32,
    /// How far it has come down to sit: 0 in the air; towards 1 it rears up,
    /// and lays its wings back at its sides.
    pub settle: f32,
    /// How far it has drawn its wings in to fall on a fish: half way they are
    /// bent, at 1 they lie back along its sides.
    pub tuck: f32,
    time: f32,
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
            phase: 0.0,
            pitch: 0.0,
            settle: 0.0,
            tuck: 0.0,
            time,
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
        let quick = 0.86 * self.manner.rate;
        self.beat += (work - self.beat) * (1.0 - (-quick * dt).exp());
        let turning = (self.speed / round * smooth(1.5, 0.3, (far - round).abs() / round)
            + 0.6 * miss)
            .clamp(-0.75, 0.75);
        let lean = (self.speed * turning / 9.81).atan();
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
        self.phase = (self.phase + dt * self.manner.rate * smooth(0.02, 0.2, self.beat)).fract();
    }

    /// On by `dt` seconds to `at`, on a way that somebody else has laid. `work`
    /// is how hard it beats, `settle` how far it has come down to sit. It looks
    /// along its way and leans into its turns.
    pub fn carry(&mut self, dt: f32, at: Vec3, work: f32, settle: f32) {
        self.time += dt;
        let way = (at - self.at) / dt.max(1e-4);
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        self.speed = way.length();
        if way.with_y(0.0).length() > 0.05 {
            let miss = (way.x.atan2(way.z) - self.yaw + PI).rem_euclid(TAU) - PI;
            // one that falls nearly straight down does not flip round when its way does
            let turn = (miss * soft(12.0)).clamp(-4.0 * dt, 4.0 * dt);
            self.yaw += turn;
            let lean = (self.speed * turn / dt.max(1e-4) / 9.81).atan();
            self.bank += (lean.clamp(-0.9, 0.9) * (1.0 - settle) - self.bank) * soft(5.0);
        }
        let up = way.y.atan2(way.with_y(0.0).length().max(1.0));
        // One that falls looks where it falls.
        let nose = 0.7 * up.clamp(-0.8, 0.8) * (1.0 - self.tuck) + up * self.tuck;
        self.pitch += (nose - self.pitch) * soft(6.0);
        self.at = at;
        self.settle = settle;
        self.beat += (work - self.beat) * soft(8.0);
        let beats = smooth(0.02, 0.2, self.beat);
        self.phase = (self.phase + dt * self.manner.rate * beats).fract();
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let t = self.time;
        let rears = 0.95 * smooth(0.0, 0.7, self.settle);
        let calm = 1.0 - self.beat;
        let sway = |speed: f32, k: f32| (t * speed + k).sin();
        let trunk = Quat::from_rotation_y(self.yaw)
            * Quat::from_rotation_x(-0.05 + 0.02 * sway(0.7, 0.0) - self.pitch - rears)
            * Quat::from_rotation_z(-self.bank);
        let mut joints = vec![(trunk, self.at); self.rest.len()];
        let mut hang = |bone: usize, on: usize, turn: Quat| {
            let (up, start) = joints[on];
            joints[bone] = (
                (up * turn).normalize(),
                start + up * (self.rest[bone] - self.rest[on]),
            );
        };
        // Its head stays level, and looks over the ground on the inside.
        let look = 0.35 * sway(0.43, 1.0) + 0.25 * (4.0 * self.bank).tanh();
        hang(
            usize::from(SKULL),
            0,
            Quat::from_rotation_z(self.bank * 0.85)
                * Quat::from_rotation_y(look * self.manner.gaze)
                * Quat::from_rotation_x(
                    self.manner.bow
                        + 0.15 * calm * sway(0.31, 2.0)
                        + 0.7 * self.pitch * (1.0 - self.tuck)
                        + rears,
                ),
        );
        // The tail steers.
        hang(
            usize::from(RUDDER),
            0,
            Quat::from_rotation_z(0.25 * sway(0.9, 0.5) - 0.3 * self.bank)
                * Quat::from_rotation_x(0.06 * sway(1.3, 0.0)),
        );
        // Down is quicker than up; the hand comes after the arm.
        let stroke = |late: f32| {
            let p = (self.phase - late).rem_euclid(1.0);
            let p = if p < 0.45 {
                p / 0.45 * 0.5
            } else {
                0.5 + (p - 0.45) / 0.55 * 0.5
            };
            (p * TAU).cos()
        };
        let Manner { sweep, fold, .. } = self.manner;
        // On the way up the wing is drawn in: elbow ahead, wrist back.
        let laid = smooth(0.6, 1.0, self.settle);
        let shut =
            fold * self.beat * smooth(0.40, 0.65, self.phase) * smooth(1.0, 0.80, self.phase);
        // Bent like a W first, then straight back.
        let bent = smooth(0.0, 0.55, self.tuck) * smooth(1.0, 0.60, self.tuck);
        let gone = smooth(0.60, 1.0, self.tuck);
        for (s, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let k = usize::from(ARMS[s]);
            let lift = |a: f32| Quat::from_rotation_z(a * side);
            let flutter = 0.012 * sway(3.1, side) + 0.008 * sway(7.3, side * 2.0);
            let arm = 0.02 + flutter + self.beat * (0.08 + sweep * stroke(0.0));
            let fore = -0.02 + flutter + self.beat * (0.38 * sweep * stroke(0.09) - 0.06);
            let hand = 0.03 * calm + self.beat * (0.81 * sweep * stroke(0.17) - 0.05);
            let twist = Quat::from_rotation_x(0.16 * self.beat * stroke(0.25));
            // Fingers bend up while they carry.
            let tip = 0.10 + 0.04 * sway(5.7, side) + self.beat * 0.28 * stroke(0.22);
            let back = Quat::from_rotation_y(
                (0.35 * shut + 1.2 * laid + 0.25 * bent + 1.25 * gone) * side,
            );
            hang(k, 0, lift(arm * (1.0 - laid)) * back);
            hang(
                k + 1,
                k,
                lift(fore) * Quat::from_rotation_y((-0.6 * shut - 0.55 * bent) * side),
            );
            hang(
                k + 2,
                k + 1,
                lift(hand)
                    * twist
                    * Quat::from_rotation_y((1.4 * shut + 1.25 * bent + 0.2 * gone) * side),
            );
            hang(k + 3, k + 2, lift(tip));
        }
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}
