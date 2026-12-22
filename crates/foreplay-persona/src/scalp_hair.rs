//! Scalp hair: strand grooms grown on the head, and their shading.
//!
//! Roots are scattered over the scalp of the learned head (by area, inside
//! a hairline measured on the MHR mean head, in centimetres), so they follow
//! any face. Strands grow from a few hundred guide hairs that bend under
//! gravity and a comb direction and slide over the head and shoulders;
//! every strand copies its nearest guide, pulled into clumps toward the tip,
//! with its own frizz, length and colour. Shading is a light Marschner model
//! (a white surface highlight, a tinted secondary one, light through the
//! hair from behind) with deep-opacity self-shadowing.
//!
//! All of it is our own: no grooms, textures or data from other tools.

use bevy_math::{Mat3, Vec3};

use crate::face_space::HairStrand;

/// Ready hair styles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HairStyle {
    /// No scalp hair.
    None,
    /// Clipped very short all over.
    Buzz,
    /// A short men's cut: longer on top, swept back, short sides.
    Short,
    /// Chin-length blunt bob.
    Bob,
    /// Straight, past the shoulders.
    Long,
    /// Long with soft waves.
    LongWavy,
    /// Tight natural coils, rounded and full.
    Coily,
}

impl HairStyle {
    /// Parses a style name (`none`, `buzz`, `short`, `bob`, `long`, `wavy`, `coily`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "none" => Self::None,
            "buzz" => Self::Buzz,
            "short" => Self::Short,
            "bob" => Self::Bob,
            "long" => Self::Long,
            "wavy" => Self::LongWavy,
            "coily" => Self::Coily,
            _ => return None,
        })
    }
}

/// Brow colour for a head of hair: natural colours a little darker; dyed
/// (vivid) hair keeps dark natural brows.
#[must_use]
pub fn brow_colour(hair: Vec3) -> Vec3 {
    let (hi, lo) = (hair.max_element(), hair.min_element());
    let dyed = ((hi - lo) / hi.max(1e-4) - 0.7).clamp(0.0, 0.2) / 0.2 * (hi / 0.2).min(1.0);
    // Red hair is as saturated as a dye but natural.
    let red = hair.x > 2.0 * hair.y && hair.y > 1.5 * hair.z && hi < 0.5;
    let dyed = if red { 0.0 } else { dyed };
    (hair * 0.6).lerp(Vec3::new(0.02, 0.014, 0.01), dyed)
}

/// Everything that makes one groom.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HairParams {
    /// The cut.
    pub style: HairStyle,
    /// Hair colour (linear albedo of a single fibre, e.g. 0.03, 0.018, 0.011 dark brown).
    pub colour: Vec3,
    /// 0 .. 1 share of white hairs.
    pub grey: f32,
    /// Part position: -1 far left .. 0 centre .. 1 far right.
    pub part: f32,
    /// Number of strands (real heads have ~100k; 30-60k reads as full).
    pub strands: usize,
    /// Dark natural roots under dyed hair, 0 .. 1.
    pub dark_roots: f32,
    /// Seed for roots, clumps and frizz.
    pub seed: u32,
}

impl Default for HairParams {
    fn default() -> Self {
        Self {
            style: HairStyle::Long,
            colour: Vec3::new(0.03, 0.018, 0.011),
            grey: 0.0,
            part: 0.25,
            strands: 40_000,
            dark_roots: 0.0,
            seed: 5,
        }
    }
}

/// One grown strand, with its own colour.
#[derive(Debug, Clone, PartialEq)]
pub struct GrownStrand {
    /// The fibre (root to tip, metres).
    pub strand: HairStrand,
    /// Linear fibre colour.
    pub colour: Vec3,
    /// Dark natural roots, 0 .. 1.
    pub dark_roots: f32,
}

impl GrownStrand {
    /// Fibre colour `at` metres from the scalp: dark near the root when dyed hair has grown out.
    #[must_use]
    pub fn colour_at(&self, at: f32) -> Vec3 {
        let root = self.dark_roots * (1.0 - ((at - 0.004) / 0.022).clamp(0.0, 1.0));
        self.colour.lerp(Vec3::new(0.02, 0.014, 0.011), root)
    }
}

/// Scalp weight (0 bare skin .. 1 full hair) at a mean-mesh point (cm).
#[must_use]
pub fn scalp_weight(p: Vec3) -> f32 {
    let ax = p.x.abs();
    // Real hairlines wander a few millimetres and recede a little at the temples.
    let wander = 0.12 * (p.x * 1.3 + 0.7).sin() + 0.05 * (p.x * 4.3 + 2.0).sin();
    // Front (face side) hairline: forehead, temples, then sideburns in front of the ear.
    let front_y = 167.5 + wander - 1.4 * smooth01((ax - 2.5) / 3.5);
    let sideburn = smooth01((ax - 5.2) / 1.7) * smooth01((8.6 - p.z) / 2.4);
    let front_y = front_y - 5.6 * sideburn;
    // Back: the nape, higher toward the sides and behind the ears.
    let back_y = 154.8 + 3.6 * smooth01((ax - 3.0) / 3.2);
    let face_side = smooth01((p.z - 1.5) / 3.5);
    let y_line = back_y + (front_y - back_y) * face_side;
    let mut w = smooth01((p.y - y_line) / 1.3);
    // Never on the ears.
    let ear = smooth01((ax - 8.1) / 0.3)
        * smooth01((p.y - 156.3) / 0.5)
        * smooth01((166.8 - p.y) / 0.5)
        * smooth01((p.z + 0.2) / 0.6)
        * smooth01((6.2 - p.z) / 0.6);
    w *= 1.0 - ear;
    // Never on the face itself.
    if p.y < 166.0 && p.z > 7.5 {
        w *= smooth01((p.y - 160.0) / 2.0) * smooth01((ax - 5.5) / 1.0);
    }
    w.clamp(0.0, 1.0)
}

/// How much a mean-mesh point (cm) belongs to an ear flap rather than the skull.
fn ear_flap(rest_cm: &[Vec3]) -> impl Fn(Vec3) -> f32 {
    // The ear flap stands off the skull: per 5 mm (y, z) cell around the
    // ear, the skull is the innermost surface; anything well outside is ear.
    let in_box =
        |p: Vec3| p.x.abs() > 5.5 && p.y > 155.5 && p.y < 168.0 && p.z > -1.5 && p.z < 7.0;
    let cell = |p: Vec3| {
        (((p.y - 155.5) / 0.5) as usize).min(25) * 18 + (((p.z + 1.5) / 0.5) as usize).min(17)
    };
    let mut skull = [[f32::MAX; 2]; 26 * 18];
    for p in rest_cm {
        if in_box(*p) {
            let s = usize::from(p.x > 0.0);
            let c = cell(*p);
            skull[c][s] = skull[c][s].min(p.x.abs());
        }
    }
    move |p: Vec3| -> f32 {
        if !in_box(p) {
            return 0.0;
        }
        let sk = skull[cell(p)][usize::from(p.x > 0.0)];
        smooth01((p.x.abs() - sk - 0.35) / 0.3)
    }
}

#[derive(Debug, Clone, Copy)]
struct Root {
    tri: u32,
    b: [f32; 3],
}

/// Hair roots on one head mesh (they follow any identity or expression).
#[derive(Debug, Clone)]
pub struct ScalpHair {
    roots: Vec<Root>,
    faces: Vec<[u32; 3]>,
    head_n: usize,
    rest_cm: Vec<Vec3>,
}

impl ScalpHair {
    /// Scatters `count` roots over the scalp. `rest_cm` is the mean head in
    /// centimetres; `faces` index it (faces touching vertices past `rest_cm`
    /// are ignored).
    #[must_use]
    pub fn new(rest_cm: &[Vec3], faces: &[[u32; 3]], count: usize, seed: u32) -> Self {
        let n = rest_cm.len();
        let ear_at = ear_flap(rest_cm);
        let mut tris = Vec::new();
        let mut cdf = Vec::new();
        let mut acc = 0.0_f32;
        for (ti, f) in faces.iter().enumerate() {
            if f.iter().any(|&i| i as usize >= n) {
                continue;
            }
            let [a, b, c] = f.map(|i| rest_cm[i as usize]);
            let w =
                scalp_weight((a + b + c) / 3.0) * (1.0 - ear_at(a).max(ear_at(b)).max(ear_at(c)));
            if w <= 0.01 {
                continue;
            }
            acc += 0.5 * (b - a).cross(c - a).length() * w;
            tris.push(ti as u32);
            cdf.push(acc);
        }
        let mut roots = Vec::with_capacity(count);
        if acc > 0.0 {
            for k in 0..count as u32 {
                let r = rand01(seed, k * 3) * acc;
                let i = cdf.partition_point(|&c| c < r).min(tris.len() - 1);
                let (mut u, mut v) = (rand01(seed, k * 3 + 1), rand01(seed, k * 3 + 2));
                if u + v > 1.0 {
                    u = 1.0 - u;
                    v = 1.0 - v;
                }
                // Thin the hairline out softly (single hairs at the edge).
                let f = faces[tris[i] as usize];
                let p = rest_cm[f[0] as usize] * (1.0 - u - v)
                    + rest_cm[f[1] as usize] * u
                    + rest_cm[f[2] as usize] * v;
                if rand01(seed ^ 0x51, k) > scalp_weight(p).powf(0.6) {
                    continue;
                }
                roots.push(Root {
                    tri: tris[i],
                    b: [1.0 - u - v, u, v],
                });
            }
        }
        Self {
            roots,
            faces: faces.to_vec(),
            head_n: n,
            rest_cm: rest_cm.to_vec(),
        }
    }

    /// Per head vertex, 0 bare skin .. 1 under full hair: tint the skin under
    /// the hair with this. Ears stay bare.
    #[must_use]
    pub fn cover(&self) -> Vec<f32> {
        let ear = ear_flap(&self.rest_cm);
        self.rest_cm
            .iter()
            .map(|&p| scalp_weight(p).powi(2) * (1.0 - ear(p)))
            .collect()
    }

    /// Number of roots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.roots.len()
    }

    /// True with no roots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }

    /// Grows the groom on evaluated head positions/normals (metres, feet on
    /// y = 0; the first `rest_cm.len()` entries are the head). `height_m` is
    /// the body height (sets lengths and the shoulder line).
    #[must_use]
    pub fn grow(
        &self,
        pos: &[Vec3],
        nrm: &[Vec3],
        params: &HairParams,
        height_m: f32,
    ) -> Vec<GrownStrand> {
        if params.style == HairStyle::None || self.roots.is_empty() {
            return Vec::new();
        }
        let col = Collider::fit(&self.rest_cm, pos, self.head_n, height_m);
        let style = StyleSpec::of(params.style, height_m);
        let mut rng_i = 0u32;
        let mut rnd = |s: u32| {
            rng_i = rng_i.wrapping_add(1);
            rand01(params.seed ^ s, rng_i)
        };
        let n_strands = params.strands.min(self.roots.len());
        let root_at = |r: &Root| -> (Vec3, Vec3, Vec3) {
            let f = self.faces[r.tri as usize];
            let p = pos[f[0] as usize] * r.b[0]
                + pos[f[1] as usize] * r.b[1]
                + pos[f[2] as usize] * r.b[2];
            let n = (nrm[f[0] as usize] * r.b[0]
                + nrm[f[1] as usize] * r.b[1]
                + nrm[f[2] as usize] * r.b[2])
                .normalize_or(Vec3::Y);
            let rc = self.rest_cm[f[0] as usize] * r.b[0]
                + self.rest_cm[f[1] as usize] * r.b[1]
                + self.rest_cm[f[2] as usize] * r.b[2];
            (p, n, rc)
        };
        // Guides: every k-th root.
        let n_guides = (n_strands / style.per_clump).clamp(32, 3000);
        let step_g = (n_strands / n_guides).max(1);
        let mut guides: Vec<(Vec3, Vec<Vec3>)> = Vec::with_capacity(n_guides);
        for gi in (0..n_strands).step_by(step_g) {
            let (p, n, rc) = root_at(&self.roots[gi]);
            let pts = grow_guide(p, n, rc, &col, &style, params, height_m, gi as u32);
            guides.push((p, pts));
        }
        // Nearest guide by a coarse grid over root positions.
        let cell = 0.012_f32;
        let key = |p: Vec3| {
            (
                (p.x / cell).floor() as i32,
                (p.y / cell).floor() as i32,
                (p.z / cell).floor() as i32,
            )
        };
        let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<usize>> =
            std::collections::HashMap::new();
        for (i, g) in guides.iter().enumerate() {
            grid.entry(key(g.0)).or_default().push(i);
        }
        let nearest = |p: Vec3| -> usize {
            let k = key(p);
            let mut best = (f32::MAX, 0usize);
            for r in 1..=3 {
                for dx in -r..=r {
                    for dy in -r..=r {
                        for dz in -r..=r {
                            for &i in grid
                                .get(&(k.0 + dx, k.1 + dy, k.2 + dz))
                                .into_iter()
                                .flatten()
                            {
                                let d = (guides[i].0 - p).length_squared();
                                if d < best.0 {
                                    best = (d, i);
                                }
                            }
                        }
                    }
                }
                if best.0 < f32::MAX {
                    break;
                }
            }
            best.1
        };
        let mut out = Vec::with_capacity(n_strands);
        for si in 0..n_strands {
            let (p, n, _) = root_at(&self.roots[si]);
            let (gp, gpts) = &guides[nearest(p)];
            let off = p - *gp;
            let m = gpts.len();
            let len_f = 1.0 - style.length_jitter * rnd(11);
            let keep = ((m as f32 - 1.0) * len_f).max(1.0);
            let clump = style.clump * (0.75 + 0.5 * rnd(12));
            let phase = rnd(13) * 6.283;
            let frizz_dir =
                Vec3::new(rnd(14) - 0.5, rnd(15) - 0.5, rnd(16) - 0.5).normalize_or(Vec3::X);
            let frizz_dir2 = n.cross(frizz_dir).normalize_or(Vec3::Z);
            let mut pts = Vec::with_capacity(m);
            for (j, g) in gpts.iter().enumerate() {
                let fj = j as f32;
                if fj > keep + 1.0 {
                    break;
                }
                let t = fj / (m - 1).max(1) as f32;
                let pull = 1.0 - clump * smooth01(t * 1.6);
                let fr = style.frizz * t * (phase + t * 23.0).sin();
                let fr2 = style.frizz * t * (phase * 1.7 + t * 31.0).cos();
                let mut q = *g + off * pull + frizz_dir * fr + frizz_dir2 * fr2;
                if j == 0 {
                    q = p;
                }
                pts.push(col.push_out(q, 0.0012));
            }
            // Fractional tip.
            if pts.len() > 2 {
                let fl = keep - (pts.len() - 2) as f32;
                let k = pts.len() - 1;
                if fl < 1.0 {
                    pts[k] = pts[k - 1].lerp(pts[k], fl.max(0.05));
                }
            }
            if let Some(cut) = style.cut_y {
                trim_below(&mut pts, cut + 0.012 * (rnd(17) - 0.5));
            }
            if pts.len() < 2 {
                continue;
            }
            let shade = 0.82 + 0.36 * rnd(18);
            let colour = if rnd(19) < params.grey {
                Vec3::new(0.55, 0.53, 0.5) * (0.8 + 0.3 * rnd(20))
            } else {
                params.colour * shade
            };
            out.push(GrownStrand {
                strand: HairStrand {
                    points: pts,
                    root_width: style.width,
                    tip_width: style.width * 0.3,
                },
                colour,
                dark_roots: params.dark_roots * (0.7 + 0.3 * rnd(21)),
            });
        }
        out
    }
}

#[derive(Debug, Clone, Copy)]
struct StyleSpec {
    length: f32,
    /// Extra length factor on top of the head (short cuts).
    top_extra: f32,
    gravity: f32,
    lift: f32,
    stiffness: f32,
    volume: f32,
    wave_amp: f32,
    wave_len: f32,
    clump: f32,
    per_clump: usize,
    frizz: f32,
    length_jitter: f32,
    cut_y: Option<f32>,
    width: f32,
    swept_back: f32,
    helix: f32,
}

impl StyleSpec {
    fn of(s: HairStyle, h: f32) -> Self {
        let k = h / 1.726;
        let base = Self {
            length: 0.45 * k,
            top_extra: 0.0,
            gravity: 1.0,
            lift: 0.6,
            stiffness: 0.4,
            volume: 0.02,
            wave_amp: 0.0,
            wave_len: 0.06,
            clump: 0.4,
            per_clump: 20,
            frizz: 0.0012,
            length_jitter: 0.12,
            cut_y: None,
            width: 0.00007,
            swept_back: 0.35,
            helix: 0.0,
        };
        match s {
            HairStyle::None | HairStyle::Long => Self {
                cut_y: Some(0.70 * h),
                ..base
            },
            HairStyle::LongWavy => Self {
                cut_y: Some(0.70 * h),
                wave_amp: 0.012 * k,
                wave_len: 0.11 * k,
                clump: 0.6,
                per_clump: 40,
                frizz: 0.0005,
                volume: 0.016,
                ..base
            },
            HairStyle::Bob => Self {
                length: 0.26 * k,
                cut_y: Some(0.874 * h),
                length_jitter: 0.03,
                clump: 0.5,
                ..base
            },
            HairStyle::Short => Self {
                length: 0.032 * k,
                top_extra: 1.3,
                gravity: 0.08,
                lift: 0.7,
                stiffness: 0.5,
                volume: 0.004,
                clump: 0.45,
                per_clump: 16,
                frizz: 0.0006,
                length_jitter: 0.25,
                width: 0.000075,
                swept_back: 0.9,
                ..base
            },
            HairStyle::Buzz => Self {
                length: 0.007 * k,
                gravity: 0.0,
                lift: 0.5,
                stiffness: 0.9,
                volume: 0.0005,
                clump: 0.1,
                per_clump: 8,
                frizz: 0.0002,
                length_jitter: 0.3,
                swept_back: 0.8,
                ..base
            },
            HairStyle::Coily => Self {
                length: 0.09 * k,
                gravity: 0.03,
                lift: 3.0,
                stiffness: 0.5,
                volume: 0.05,
                wave_amp: 0.004,
                wave_len: 0.006,
                clump: 0.3,
                per_clump: 6,
                frizz: 0.0025,
                length_jitter: 0.2,
                width: 0.00008,
                swept_back: 0.1,
                helix: 1.0,
                ..base
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn grow_guide(
    root: Vec3,
    n: Vec3,
    rc: Vec3,
    col: &Collider,
    st: &StyleSpec,
    hp: &HairParams,
    h: f32,
    id: u32,
) -> Vec<Vec3> {
    let k = h / 1.726;
    // Short cuts: longer on top and at the front, short at the sides and nape.
    let top = smooth01((rc.y - 166.0) / 4.0) * smooth01((6.5 - rc.x.abs()) / 2.0);
    let len = st.length * (1.0 + st.top_extra * top) * (0.92 + 0.16 * rand01(hp.seed ^ 77, id));
    let segs = ((len / (0.009 * k)).ceil() as usize).clamp(5, 48);
    let step = len / segs as f32;
    // Comb direction: away from the part, back from the forehead.
    let part_x = col.centre.x + hp.part * 0.035 * k;
    let side = if (root.x - part_x).abs() < 0.002 {
        if rand01(hp.seed ^ 9, id) < 0.5 {
            -1.0
        } else {
            1.0
        }
    } else {
        (root.x - part_x).signum()
    };
    let front = smooth01((rc.z - 4.0) / 6.0);
    // Hair falls to either side of a part gradually, not in two walls. Cropped
    // and coily cuts have no combed part at all.
    let parted = if st.gravity > 0.5 { 1.0 } else { 0.35 };
    let away = 0.25 + 0.75 * smooth01((root.x - part_x).abs() / (0.03 * k));
    let mut comb = Vec3::new(
        side * parted * away * (1.0 - 0.5 * st.swept_back),
        0.0,
        -(0.3 + st.swept_back * (0.4 + front)),
    );
    comb.y += 0.25 * front * st.swept_back;
    // Low on the sides and nape the hair lies down and back; long hair is
    // tucked back from the temples rather than hanging over the cheeks.
    let low = smooth01((165.5 - rc.y) / 3.0);
    comb = comb
        .normalize_or(-Vec3::Z)
        .lerp(Vec3::new(0.0, -1.0, -0.35).normalize(), 0.8 * low);
    if st.gravity > 0.5 {
        let tuck = smooth01((rc.z - 0.5) / 3.0) * smooth01((rc.x.abs() - 3.5) / 2.0);
        comb.z -= 1.2 * tuck;
    }
    comb -= n * comb.dot(n);
    let comb = comb.normalize_or(-Vec3::Z);
    let mut dir = (n * st.lift + comb).normalize();
    let layer = rand01(hp.seed ^ 31, id);
    let offset = 0.0015 + st.volume * layer;
    let mut p = root;
    let mut pts = Vec::with_capacity(segs + 1);
    pts.push(p);
    // Wave frame.
    let wv = n.cross(comb).normalize_or(Vec3::X);
    // Neighbouring locks wave together (phase from the root position).
    let phase = rc.y * 0.9 + rc.x.abs() * 0.5 + rc.z * 0.3 + rand01(hp.seed ^ 41, id) * 1.2;
    let mut travelled = 0.0;
    let mut prev_wave = Vec3::ZERO;
    for i in 0..segs {
        let t = (i + 1) as f32 / segs as f32;
        // Surface normal under the hair (ellipsoid gradient), so the comb lies along it.
        let sn = col.normal(p);
        let mut cm = comb - sn * comb.dot(sn);
        if cm.length_squared() < 1e-6 {
            cm = -Vec3::Y - sn * (-sn.y);
        }
        let cm = cm.normalize_or(-Vec3::Y);
        let lift = n * (st.lift * (-t * 7.0).exp());
        let g = -Vec3::Y * (st.gravity * smooth01(t * 2.5 + 0.2));
        let desired =
            (lift + cm * (1.0 - 0.8 * st.gravity * smooth01(t * 2.0)) + g).normalize_or(dir);
        dir = dir.lerp(desired, 1.0 - st.stiffness * 0.6).normalize();
        let mut q = p + dir * step;
        travelled += step;
        let mut wave = Vec3::ZERO;
        if st.wave_amp > 0.0 {
            let a = st.wave_amp * smooth01(t * 3.0);
            let ph = travelled / st.wave_len * 6.283 + phase;
            let side2 = dir.cross(sn).normalize_or(wv);
            wave = side2 * (a * ph.sin())
                + sn.cross(side2).normalize_or(wv) * (a * 0.35 * ph.cos()) * st.helix;
        }
        let dw = wave - prev_wave;
        q += dw;
        prev_wave = wave;
        q = col.push_out(q, offset * (0.4 + 0.6 * smooth01(t * 4.0)));
        dir = (q - p - dw).normalize_or(dir);
        p = q;
        pts.push(p);
    }
    pts
}

fn trim_below(pts: &mut Vec<Vec3>, cut: f32) {
    if let Some(i) = pts.iter().position(|p| p.y < cut) {
        if i == 0 {
            pts.clear();
            return;
        }
        let (a, b) = (pts[i - 1], pts[i]);
        let t = ((a.y - cut) / (a.y - b.y).max(1e-6)).clamp(0.0, 1.0);
        pts.truncate(i);
        pts.push(a.lerp(b, t));
    }
}

/// Head ellipsoid + neck/shoulder volume the hair slides over.
#[derive(Debug, Clone, Copy)]
struct Collider {
    centre: Vec3,
    radii: Vec3,
    shoulder_y: f32,
    torso: Vec3,
    torso_r: Vec3,
}

impl Collider {
    fn fit(rest_cm: &[Vec3], pos: &[Vec3], head_n: usize, h: f32) -> Self {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        let mut eye_y = (0.0, 0.0);
        for i in 0..head_n.min(pos.len()) {
            let r = rest_cm[i];
            if r.y > 157.0
                && r.z < 9.5
                && !(r.x.abs() > 6.2 && r.y < 166.0 && r.z > -1.5 && r.z < 5.5)
            {
                lo = lo.min(pos[i]);
                hi = hi.max(pos[i]);
            }
            if (r.y - 163.0).abs() < 0.4 {
                eye_y.0 += pos[i].y;
                eye_y.1 += 1.0;
            }
        }
        let cy = if eye_y.1 > 0.0 {
            eye_y.0 / eye_y.1
        } else {
            0.945 * h
        };
        let centre = Vec3::new(0.5 * (lo.x + hi.x), cy, 0.5 * (lo.z + hi.z));
        let radii = Vec3::new(
            0.5 * (hi.x - lo.x) * 0.98,
            (hi.y - cy) * 0.99,
            0.5 * (hi.z - lo.z) * 0.97,
        );
        let shoulder_y = 0.83 * h;
        Self {
            centre,
            radii,
            shoulder_y,
            torso: Vec3::new(centre.x, shoulder_y - 0.2 * h, centre.z - 0.01),
            torso_r: Vec3::new(0.115 * h, 0.21 * h, 0.072 * h),
        }
    }

    fn normal(&self, p: Vec3) -> Vec3 {
        if p.y < self.shoulder_y + 0.03 {
            let q = (p - self.torso) / (self.torso_r * self.torso_r);
            return q.normalize_or(Vec3::Y);
        }
        if p.y < self.centre.y - 0.4 * self.radii.y {
            return Vec3::new(p.x - self.centre.x, 0.0, p.z - self.centre.z).normalize_or(Vec3::Z);
        }
        ((p - self.centre) / (self.radii * self.radii)).normalize_or(Vec3::Y)
    }

    fn push_out(&self, p: Vec3, offset: f32) -> Vec3 {
        let mut p = push_ellipsoid(p, self.centre, self.radii + Vec3::splat(offset));
        // Neck: a cylinder below the head down to the shoulders.
        if p.y < self.centre.y - 0.4 * self.radii.y && p.y > self.shoulder_y - 0.02 {
            let r = 0.06 * self.radii.x / 0.075 + offset;
            let d = Vec3::new(p.x - self.centre.x, 0.0, p.z - (self.centre.z - 0.01));
            let l = d.length();
            if l < r && l > 1e-5 {
                p += d / l * (r - l);
            }
        }
        // Shoulders and upper back.
        if p.y < self.shoulder_y + 0.03 {
            p = push_ellipsoid(p, self.torso, self.torso_r + Vec3::splat(offset));
        }
        p
    }
}

fn push_ellipsoid(p: Vec3, c: Vec3, r: Vec3) -> Vec3 {
    let q = (p - c) / r;
    let l = q.length();
    if l >= 1.0 || l < 1e-6 {
        return p;
    }
    // Scale out along the ellipsoid's radial direction (good near the surface).
    c + (q / l) * r
}

/// Deep-opacity shadow map for hair: how much hair lies between a point and
/// a light (or the sky), from the first hair the light meets.
#[derive(Debug, Clone)]
pub struct HairOpacityMap {
    basis: Mat3,
    origin: Vec3,
    scale: f32,
    n: usize,
    first: Vec<f32>,
    last: Vec<f32>,
    alpha: Vec<f32>,
    /// Opacity added per hair crossing a texel.
    pub density: f32,
}

impl HairOpacityMap {
    /// Builds a map looking from `toward_light` over a square of half-size
    /// `half` around `centre`. `density` is the opacity one hair adds to a
    /// texel (about hair width / texel size).
    #[must_use]
    pub fn build(
        strands: &[GrownStrand],
        toward_light: Vec3,
        centre: Vec3,
        half: f32,
        res: usize,
        density: f32,
    ) -> Self {
        let d = -toward_light.normalize_or(Vec3::Y);
        let up = if d.y.abs() > 0.95 { Vec3::Z } else { Vec3::Y };
        let r = up.cross(d).normalize();
        let u = d.cross(r);
        let nn = res * res;
        let mut m = Self {
            basis: Mat3::from_cols(r, u, d),
            origin: centre,
            scale: res as f32 / (2.0 * half),
            n: res,
            first: vec![f32::INFINITY; nn],
            last: vec![f32::NEG_INFINITY; nn],
            alpha: vec![0.0; nn],
            density,
        };
        let mut count = vec![0.0_f32; nn];
        for s in strands {
            for w in s.strand.points.windows(2) {
                let (a, b) = (m.to_map(w[0]), m.to_map(w[1]));
                let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
                let k = (len.ceil() as usize).clamp(1, 64);
                for j in 0..k {
                    let f = (j as f32 + 0.5) / k as f32;
                    let (x, y, z) = (
                        a.0 + (b.0 - a.0) * f,
                        a.1 + (b.1 - a.1) * f,
                        a.2 + (b.2 - a.2) * f,
                    );
                    if x >= 0.0 && y >= 0.0 && (x as usize) < res && (y as usize) < res {
                        let i = y as usize * res + x as usize;
                        m.first[i] = m.first[i].min(z);
                        m.last[i] = m.last[i].max(z);
                        count[i] += (len / k as f32).min(1.0);
                    }
                }
            }
        }
        // Blur counts (5x5 box) and spread depths (3x3 min/max) so the shadow is soft.
        let rr = 2usize;
        for y in 0..res {
            for x in 0..res {
                let (mut c, mut tot) = (0.0, 0.0);
                for yy in y.saturating_sub(rr)..=(y + rr).min(res - 1) {
                    for xx in x.saturating_sub(rr)..=(x + rr).min(res - 1) {
                        c += count[yy * res + xx];
                        tot += 1.0;
                    }
                }
                m.alpha[y * res + x] = 1.0 - (-(c / tot) * density).exp();
            }
        }
        let (f0, l0) = (m.first.clone(), m.last.clone());
        for y in 1..res - 1 {
            for x in 1..res - 1 {
                let (mut f, mut l) = (f32::INFINITY, f32::NEG_INFINITY);
                for dy in 0..3 {
                    for dx in 0..3 {
                        let i = (y + dy - 1) * res + x + dx - 1;
                        f = f.min(f0[i]);
                        l = l.max(l0[i]);
                    }
                }
                m.first[y * res + x] = f;
                m.last[y * res + x] = l;
            }
        }
        m
    }

    fn to_map(&self, p: Vec3) -> (f32, f32, f32) {
        let v = self.basis.transpose() * (p - self.origin);
        (
            v.x * self.scale + self.n as f32 * 0.5,
            v.y * self.scale + self.n as f32 * 0.5,
            v.z,
        )
    }

    /// Light reaching `p` through the hair, 0 .. 1 (bilinear).
    #[must_use]
    pub fn transmittance(&self, p: Vec3) -> f32 {
        let (x, y, z) = self.to_map(p);
        let (x, y) = (x - 0.5, y - 0.5);
        if x < 0.0 || y < 0.0 || x as usize + 1 >= self.n || y as usize + 1 >= self.n {
            return 1.0;
        }
        let (xi, yi) = (x as usize, y as usize);
        let (fx, fy) = (x - xi as f32, y - yi as f32);
        let mut acc = 0.0;
        for (dx, dy, w) in [
            (0, 0, (1.0 - fx) * (1.0 - fy)),
            (1, 0, fx * (1.0 - fy)),
            (0, 1, (1.0 - fx) * fy),
            (1, 1, fx * fy),
        ] {
            let i = (yi + dy) * self.n + xi + dx;
            let a = self.alpha[i];
            let t = if a <= 0.0 || !self.first[i].is_finite() {
                1.0
            } else {
                let thick = (self.last[i] - self.first[i]).max(0.004);
                let inside = ((z - self.first[i]) / thick).clamp(0.0, 1.0);
                1.0 - a * inside
            };
            acc += t * w;
        }
        acc
    }
}

/// Shades one hair point: tangent `t` (root to tip), view `v`, light `l`
/// (unit, toward the light) of colour `lc` reaching it with `lit`, fibre
/// colour `c`. A light Marschner model: R (white, shifted toward the root),
/// TRT (tinted, shifted toward the tip), TT (light through the hair from behind)
/// and a multiple-scattering diffuse.
#[must_use]
pub fn shade_hair(t: Vec3, v: Vec3, l: Vec3, lc: Vec3, lit: f32, c: Vec3) -> Vec3 {
    let si = t.dot(l).clamp(-1.0, 1.0);
    let so = t.dot(v).clamp(-1.0, 1.0);
    let th = 0.5 * (si.asin() + so.asin());
    let lobe = |alpha: f32, beta: f32| {
        (-((th - alpha) * (th - alpha)) / (2.0 * beta * beta)).exp() / (beta * 2.5066)
    };
    // Azimuth between light and view around the fibre.
    let lp = (l - t * si).normalize_or(Vec3::Y);
    let vp = (v - t * so).normalize_or(Vec3::Y);
    let cos_phi = lp.dot(vp).clamp(-1.0, 1.0);
    let cos_half = (0.5 * (1.0 + cos_phi)).max(0.0).sqrt();
    let cos_d = (1.0 - si * si).max(0.0).sqrt();
    // Absorption colour for paths through the fibre.
    let sigma = Vec3::new(
        -c.x.max(1e-3).ln(),
        -c.y.max(1e-3).ln(),
        -c.z.max(1e-3).ln(),
    ) * 0.5;
    let tt_col = Vec3::new(
        (-sigma.x * 2.0).exp(),
        (-sigma.y * 2.0).exp(),
        (-sigma.z * 2.0).exp(),
    );
    let trt_col = Vec3::new(
        (-sigma.x * 3.0).exp(),
        (-sigma.y * 3.0).exp(),
        (-sigma.z * 3.0).exp(),
    );
    let r = 0.014 * lobe(-0.06, 0.1) * cos_half;
    let trt = trt_col * (1.4 * lobe(0.09, 0.16) * (0.4 + 0.6 * cos_half));
    let tt = tt_col * (0.5 * lobe(0.03, 0.12) * (-(cos_phi + 1.0).powi(2) / 0.25).exp());
    let diffuse = c.powf(0.85) * (0.32 * cos_d);
    (Vec3::splat(r) + trt + tt + diffuse) * lc * lit * cos_d.max(0.25)
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

fn rand01(seed: u32, i: u32) -> f32 {
    (hash(seed ^ hash(i.wrapping_mul(0x9e37_79b9))) >> 8) as f32 / (1u32 << 24) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalp_is_on_the_head_not_the_face() {
        assert!(scalp_weight(Vec3::new(0.0, 172.0, 2.0)) > 0.9);
        assert!(scalp_weight(Vec3::new(0.0, 160.0, -5.0)) > 0.9);
        assert!(scalp_weight(Vec3::new(0.0, 165.0, 13.2)) < 0.01);
        assert!(scalp_weight(Vec3::new(3.3, 162.2, 12.0)) < 0.01);
        assert!(scalp_weight(Vec3::new(0.0, 152.0, -4.0)) < 0.01);
    }

    #[test]
    fn hair_is_lit_from_behind_and_front() {
        let t = Vec3::Y;
        let c = Vec3::new(0.3, 0.2, 0.1);
        let front = shade_hair(
            t,
            Vec3::Z,
            Vec3::new(0.0, 0.2, 1.0).normalize(),
            Vec3::ONE,
            1.0,
            c,
        );
        let back = shade_hair(t, Vec3::Z, Vec3::new(0.0, 0.0, -1.0), Vec3::ONE, 1.0, c);
        assert!(front.x > 0.0 && back.x > 0.0);
        assert!(front.x > front.z, "hair keeps its colour");
    }

    #[test]
    fn trim_cuts_at_height() {
        let mut p = vec![
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
        ];
        trim_below(&mut p, 0.25);
        assert_eq!(p.len(), 3);
        assert!((p[2].y - 0.25).abs() < 1e-6);
    }
}
