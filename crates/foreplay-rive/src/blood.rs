use crate::fast::{Csr, FastU64Set};
use crate::sheet::{Break, Sheet};
use bevy_math::Vec3;

/// Blood on a layer, or on anything else made of faces: it goes with the face it is on.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    pub sheet: usize,
    pub face: u32,
    /// Where on the face, as shares of its corners.
    pub on: Vec3,
    /// Metres round it, and how thick it is there.
    pub wide: f32,
    pub thick: f32,
}

/// Blood that has left the body.
#[derive(Clone, Copy, Debug)]
pub struct Drop {
    pub at: Vec3,
    pub speed: Vec3,
    /// Cubic metres.
    pub much: f32,
    /// It lies on the ground.
    pub fell: bool,
}

#[derive(Clone, Copy, Debug)]
struct Well {
    sheet: usize,
    point: u32,
    /// Cubic metres in a second.
    flows: f32,
    ready: f32,
}

#[derive(Clone, Copy, Debug)]
struct Run {
    sheet: usize,
    face: u32,
    on: Vec3,
    much: f32,
    /// Since it last left a mark, metres.
    went: f32,
}

/// Blood: it wells out of what broke, gathers, runs down in threads and drips off.
#[derive(Clone, Debug, Default)]
pub struct Blood {
    /// How hard it still presses: 1 while the heart beats, about 0.1 soon after death.
    pub press: f32,
    pub marks: Vec<Mark>,
    pub drops: Vec<Drop>,
    wells: Vec<Well>,
    runs: Vec<Run>,
    luck: u32,
    /// The faces that are wet.
    wet: FastU64Set,
    /// All that came out, in cubic metres.
    pub lost: f32,
}

/// Cubic metres in a second out of a torn point of flesh of about a third of a square
/// centimetre, with the heart beating. A guess.
const FLOWS: f32 = 0.25e-6;
/// A run starts once this much has gathered: a drop of 40 microlitres.
const GATHERS: f32 = 0.04e-6;
/// How much it leaves behind on each square metre: a film of 50 micrometres.
const LEAVES: f32 = 50.0e-6;

impl Blood {
    pub fn new(press: f32) -> Self {
        Self {
            press,
            luck: 1,
            ..Self::default()
        }
    }

    fn luck(&mut self) -> f32 {
        self.luck = self
            .luck
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        (self.luck >> 8) as f32 / 16_777_216.0
    }

    /// These broke: they bleed. A web that peels bleeds little.
    pub fn from(&mut self, news: &[Break]) {
        for b in news {
            let much = if b.web { 0.03 } else { 1.0 } * (0.3 + 1.4 * self.luck());
            let ready = GATHERS * self.luck();
            self.wells.push(Well {
                sheet: b.sheet,
                point: b.point,
                flows: FLOWS * much,
                ready,
            });
        }
    }

    /// Let time pass. `ground` is how high the ground is under a place.
    pub fn step(&mut self, time: f32, sheets: &[&Sheet], down: Vec3, ground: &dyn Fn(Vec3) -> f32) {
        if self.wells.is_empty()
            && self.runs.is_empty()
            && self.drops.iter().all(|d| d.fell)
        {
            return;
        }
        let mut need = vec![false; sheets.len()];
        for w in &self.wells {
            if let Some(f) = need.get_mut(w.sheet) {
                *f = true;
            }
        }
        for r in &self.runs {
            if let Some(f) = need.get_mut(r.sheet) {
                *f = true;
            }
        }
        let rounds: Vec<Option<Around>> = sheets
            .iter()
            .zip(&need)
            .map(|(s, &n)| n.then(|| Around::new(s)))
            .collect();
        // It clots, and what is left in the small vessels runs out.
        let less = (-time / 25.0).exp();
        let mut wells = std::mem::take(&mut self.wells);
        for w in &mut wells {
            let much = w.flows * self.press * time;
            w.flows *= less;
            w.ready += much;
            self.lost += much;
            if w.ready > GATHERS && !sheets[w.sheet].fast[w.point as usize] {
                if let Some(round) = &rounds[w.sheet] {
                    if let Some((face, on)) = round.first(w.point as usize) {
                        self.runs.push(Run {
                            sheet: w.sheet,
                            face,
                            on,
                            much: w.ready,
                            went: 1.0,
                        });
                        w.ready = 0.0;
                    }
                }
            }
        }
        self.wells = wells;
        let mut runs = std::mem::take(&mut self.runs);
        runs.retain_mut(|r| {
            let round = rounds[r.sheet].as_ref().expect("sheet marked needed");
            self.goes(r, time, sheets[r.sheet], round, down)
        });
        self.runs = runs;
        for d in self.drops.iter_mut().filter(|d| !d.fell) {
            d.speed += down * 9.81 * time;
            d.at += d.speed * time;
            let y = ground(d.at);
            if d.at.y < y {
                d.at.y = y;
                d.fell = true;
            }
        }
    }

    /// Whether it still runs after this.
    fn goes(&mut self, r: &mut Run, time: f32, s: &Sheet, round: &Around, down: Vec3) -> bool {
        let mut left = time;
        for _ in 0..64 {
            let t = s.faces[r.face as usize];
            let p = t.map(|i| s.at[i as usize]);
            let n = (p[1] - p[0]).cross(p[2] - p[0]);
            let area = n.length().max(1e-12);
            let n = n / area;
            let mut way = down - n * down.dot(n);
            let steep = way.length();
            // A thread of blood 4 mm wide: thicker ones run faster, as any film does.
            let high = (r.much / (0.004 * 0.012)).min(0.0012);
            let fast = (1060.0 * 9.81 * steep * high * high / (3.0 * 0.004)).min(0.35);
            if fast < 0.002 {
                self.stays(r, s, 1.6);
                return true;
            }
            way = way.normalize();
            // Hairs and pores turn it aside, always the same way at the same place: threads
            // run together.
            let here = p[0] * r.on.x + p[1] * r.on.y + p[2] * r.on.z;
            let sway = ((here.y * 190.0).sin()
                + (here.x * 130.0 + here.z * 150.0).sin()
                + (here.y * 61.0 + here.x * 47.0 - here.z * 83.0).sin())
                * 0.30;
            way = (way + n.cross(way) * sway).normalize();
            // How the shares change on the way, and when the first is used up.
            let grow = [0, 1, 2].map(|k| {
                let e = p[(k + 2) % 3] - p[(k + 1) % 3];
                n.cross(e).dot(way) / area
            });
            let (mut far, mut side) = (fast * left, None);
            for k in 0..3 {
                if grow[k] < -1e-9 {
                    let at = -r.on[k] / grow[k];
                    if at < far {
                        (far, side) = (at.max(0.0), Some(k));
                    }
                }
            }
            r.on += Vec3::from(grow) * far;
            r.on = r.on.max(Vec3::ZERO);
            r.on /= r.on.element_sum();
            left -= far / fast;
            r.went += far;
            // Where others ran before it leaves little.
            let known = !self.wet.insert(((r.sheet as u64) << 32) | u64::from(r.face));
            r.much -= far * 0.004 * LEAVES * if known { 0.12 } else { 1.0 };
            if r.went > 0.0018 {
                r.went = 0.0;
                self.stays(r, s, 1.0);
            }
            if r.much < 0.1 * GATHERS {
                return false;
            }
            let Some(k) = side else { return true };
            let (a, b) = (t[(k + 1) % 3], t[(k + 2) % 3]);
            match round.across(r.face, a, b, s) {
                Some(f) => {
                    let own = s.faces[f as usize];
                    let share = |w: u32| {
                        if w == a {
                            r.on[(k + 1) % 3]
                        } else if w == b {
                            r.on[(k + 2) % 3]
                        } else {
                            0.0
                        }
                    };
                    r.on = Vec3::from(own.map(share));
                    r.face = f;
                }
                None => {
                    // Over the edge.
                    let here = p[0] * r.on.x + p[1] * r.on.y + p[2] * r.on.z;
                    self.stays(r, s, 1.3);
                    self.drops.push(Drop {
                        at: here + down * 0.002,
                        speed: way * fast,
                        much: r.much,
                        fell: false,
                    });
                    return false;
                }
            }
            if left <= 1e-6 {
                return true;
            }
        }
        true
    }

    fn stays(&mut self, r: &Run, s: &Sheet, wide: f32) {
        let wide = (0.0016 + 0.0014 * (r.much / GATHERS).min(4.0).sqrt())
            * wide
            * (0.8 + 0.4 * self.luck());
        let here = |f: u32, on: Vec3| {
            let t = s.faces[f as usize].map(|i| s.at[i as usize]);
            t[0] * on.x + t[1] * on.y + t[2] * on.z
        };
        let p = here(r.face, r.on);
        // One that stands still does not make a thousand marks.
        if let Some(m) = self
            .marks
            .iter_mut()
            .rev()
            .take(400)
            .find(|m| m.sheet == r.sheet && here(m.face, m.on).distance(p) < 0.0008)
        {
            m.thick = (m.thick + 0.2 * LEAVES).min(0.0012);
            m.wide = m.wide.max(wide).min(0.006);
            return;
        }
        self.marks.push(Mark {
            sheet: r.sheet,
            face: r.face,
            on: r.on,
            wide,
            thick: LEAVES * (1.0 + 3.0 * (r.much / GATHERS).min(4.0)),
        });
    }
}

/// The faces round every point, and where on them it is, packed in flat CSR.
struct Around {
    csr: Csr,
    on: Vec<Vec3>,
}

impl Around {
    fn new(s: &Sheet) -> Self {
        let n = s.at.len();
        let mut deg = vec![0u32; n + 1];
        for t in &s.faces {
            for &i in t {
                deg[i as usize + 1] += 1;
            }
        }
        for i in 0..n {
            deg[i + 1] += deg[i];
        }
        let total = deg[n] as usize;
        let mut cur = deg[..n].to_vec();
        let mut list = vec![0u32; total];
        let mut on = vec![Vec3::ZERO; total];
        for (f, t) in s.faces.iter().enumerate() {
            for (k, basis) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
                let p = cur[t[k] as usize] as usize;
                cur[t[k] as usize] += 1;
                list[p] = f as u32;
                on[p] = basis;
            }
        }
        Self {
            csr: Csr { start: deg, list },
            on,
        }
    }

    #[inline]
    fn first(&self, v: usize) -> Option<(u32, Vec3)> {
        let s = self.csr.start[v] as usize;
        let e = self.csr.start[v + 1] as usize;
        (s < e).then(|| (self.csr.list[s], self.on[s]))
    }

    #[inline]
    fn across(&self, f: u32, a: u32, b: u32, s: &Sheet) -> Option<u32> {
        self.csr.row(a as usize).iter().copied().find(|&g| {
            if g == f {
                return false;
            }
            let t = s.faces[g as usize];
            t[0] == b || t[1] == b || t[2] == b
        })
    }
}
