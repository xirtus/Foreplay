// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Landmark measurements of a face, the same landmarks as
//! `scripts/people/measure_reference_faces.py` takes on the local reference
//! characters.
//!
//! The face's midsagittal profile is read by casting rays from the front onto
//! the skin: the frontmost surface at x = 0 for every 0.25 mm of height. From
//! that profile come ten landmarks (nasion to menton), and from them heights,
//! angles and projections. The code mirrors the Python exactly, so a
//! `ScanFeature` slider or a recipe change can be compared with the measured
//! targets in `docs/people/reference-face-measurements.md`.
//!
//! Coordinates are the skin's own: +Y up, +Z forward, +X to the character's
//! left, metres. [`FaceMeasure::of_person`] uses the neutral rest skin of the
//! finished person (`Person::body.rest_positions`), so an expression does not
//! move the landmarks.
//!
//! Not measured here: eyeball position and the palpebral fissure. A `Person`
//! carries no eyeball mesh (Persona's `people_face` adds them for rendering),
//! so those targets need the reference script's eye meshes. See the gaps in
//! `docs/people/reference-face-measurements.md`.

use crate::person::Person;

/// Number of midsagittal landmarks.
pub const LANDMARK_COUNT: usize = 10;

/// The ten midsagittal landmarks (see [`FaceLandmark::ALL`] for top-to-bottom order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum FaceLandmark {
    /// Deepest point of the nasal root.
    Nasion,
    /// Most anterior point of the brow, between the eyebrows.
    Glabella,
    /// Nose tip.
    Pronasale,
    /// Where the columella meets the upper lip.
    Subnasale,
    /// Most anterior point of the upper lip.
    LabraleSuperius,
    /// Contact line of the lips.
    Stomion,
    /// Most anterior point of the lower lip.
    LabraleInferius,
    /// Mentolabial groove below the lower lip.
    Sublabiale,
    /// Most anterior point of the chin.
    Pogonion,
    /// Lowest point of the chin (steepest turn of the chin profile).
    Menton,
}

impl FaceLandmark {
    /// Every landmark, top to bottom (glabella is above nasion).
    pub const ALL: [FaceLandmark; LANDMARK_COUNT] = [
        FaceLandmark::Glabella,
        FaceLandmark::Nasion,
        FaceLandmark::Pronasale,
        FaceLandmark::Subnasale,
        FaceLandmark::LabraleSuperius,
        FaceLandmark::Stomion,
        FaceLandmark::LabraleInferius,
        FaceLandmark::Sublabiale,
        FaceLandmark::Pogonion,
        FaceLandmark::Menton,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            FaceLandmark::Nasion => "nasion",
            FaceLandmark::Glabella => "glabella",
            FaceLandmark::Pronasale => "pronasale",
            FaceLandmark::Subnasale => "subnasale",
            FaceLandmark::LabraleSuperius => "labrale_superius",
            FaceLandmark::Stomion => "stomion",
            FaceLandmark::LabraleInferius => "labrale_inferius",
            FaceLandmark::Sublabiale => "sublabiale",
            FaceLandmark::Pogonion => "pogonion",
            FaceLandmark::Menton => "menton",
        }
    }
}

/// Midsagittal landmarks and three widths of one neutral face, in metres.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceMeasure {
    /// Position of each [`FaceLandmark`], indexed by its enum value.
    pub points: [[f32; 3]; LANDMARK_COUNT],
    /// Widest frontal face across the cheekbone band (behind-the-ear
    /// surface and ears excluded by `z > nasion.z - 40 mm`).
    pub face_width_m: f32,
    /// Widest frontal jaw in the band from menton to stomion.
    pub jaw_width_m: f32,
    /// Half-prominence width of the nose at subnasale + 1 mm.
    pub alar_base_width_m: f32,
    /// The widest half-prominence width across the nose base, sampled at
    /// subnasale + 1, 3, 5, 7 and 9 mm. This is the alar-wing span the
    /// `ScanFeature::NoseWidth` slider measures (its vertex sits about
    /// 6 mm above subnasale).
    pub nose_width_m: f32,
    /// Half-prominence width of the nasal dorsum half way from nasion to
    /// the tip.
    pub nasal_bridge_width_m: f32,
    /// Anterior projection of the nasal dorsum at its half way point, over
    /// the nasion's z.
    pub nasal_bridge_projection_m: f32,
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

/// Frontmost z of the surface on the vertical line x = x0 for each height y.
/// Returns `f32::NEG_INFINITY` where the line misses every triangle.
fn front_z(vertices: &[[f32; 3]], triangles: &[[u32; 3]], x0: f32, ys: &[f32]) -> Vec<f32> {
    let mut out = vec![f32::NEG_INFINITY; ys.len()];
    if ys.is_empty() || triangles.is_empty() {
        return out;
    }
    // Do the plane algebra in f64. In f32 the barycentric coefficients of a
    // narrow triangle cancel: a nose-bridge triangle then vanishes for a
    // one-sample band, which is enough to move a landmark a centimetre.
    let step = ys[1] as f64 - ys[0] as f64;
    let base = ys[0] as f64;
    for t in triangles {
        let a = vertices[t[0] as usize].map(f64::from);
        let b = vertices[t[1] as usize].map(f64::from);
        let c = vertices[t[2] as usize].map(f64::from);
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let det = e1[0] * e2[1] - e1[1] * e2[0];
        if det.abs() < 1e-20 {
            continue;
        }
        // u(y) = u0 + u1*y, v(y) = v0 + v1*y, for the line x = x0.
        let dx = x0 as f64 - a[0];
        let u0 = (dx * e2[1] + a[1] * e2[0]) / det;
        let u1 = -e2[0] / det;
        let v0 = (-e1[0] * a[1] - e1[1] * dx) / det;
        let v1 = e1[0] / det;
        // Feasible y interval from u >= 0, v >= 0, u + v <= 1.
        let mut lo = f64::NEG_INFINITY;
        let mut hi = f64::INFINITY;
        let mut ok = true;
        for (c0, c1) in [(u0, u1), (v0, v1), (1.0 - u0 - v0, -(u1 + v1))] {
            if c1.abs() < 1e-14 {
                if c0 < 0.0 {
                    ok = false;
                    break;
                }
            } else if c1 > 0.0 {
                lo = lo.max(-c0 / c1);
            } else {
                hi = hi.min(-c0 / c1);
            }
        }
        if !ok || lo > hi {
            continue;
        }
        let first = (((lo - base) / step).ceil().max(0.0)) as usize;
        let last = (((hi - base) / step).floor().min((ys.len() - 1) as f64)).max(-1.0);
        if last < first as f64 {
            continue;
        }
        for i in first..=last as usize {
            let y = ys[i] as f64;
            let z = a[2] + (u0 + u1 * y) * e1[2] + (v0 + v1 * y) * e2[2];
            let z = z as f32;
            if z > out[i] {
                out[i] = z;
            }
        }
    }
    out
}

/// 5-tap moving mean with the ends repeated (same as the Python script).
fn smooth(z: &[f32]) -> Vec<f32> {
    let n = z.len();
    let mut out = vec![0.0f32; n];
    for (i, o) in out.iter_mut().enumerate() {
        let mut sum = 0.0;
        for k in -2i32..=2 {
            let j = (i as i32 + k).clamp(0, n as i32 - 1) as usize;
            sum += z[j];
        }
        *o = sum / 5.0;
    }
    out
}

/// Indices of local maxima and minima over a +-`win` sample window.
fn extrema(z: &[f32], win: usize) -> (Vec<usize>, Vec<usize>) {
    let mut mx = Vec::new();
    let mut mn = Vec::new();
    if z.len() <= 2 * win {
        return (mx, mn);
    }
    for i in win..z.len() - win {
        let mut hi = f32::NEG_INFINITY;
        let mut lo = f32::INFINITY;
        for &v in &z[i - win..=i + win] {
            hi = hi.max(v);
            lo = lo.min(v);
        }
        if z[i] >= hi - 1e-9 {
            mx.push(i);
        }
        if z[i] <= lo + 1e-9 {
            mn.push(i);
        }
    }
    (mx, mn)
}

fn angle_deg(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let u = sub(a, b);
    let v = sub(c, b);
    let cos = (dot(u, v) / (norm(u) * norm(v)).max(1e-12)).clamp(-1.0, 1.0);
    cos.acos().to_degrees()
}

/// The smoothed midsagittal profile: (up, front) samples every 0.25 mm, the
/// same sampling the landmarks are picked from.
#[must_use]
pub fn midsagittal_profile(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<(f32, f32)> {
    let top = vertices.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
    let dy = 0.00025f32;
    let ymin = top - 0.30;
    let samples = (((top - 0.003) - ymin) / dy) as usize;
    let ys: Vec<f32> = (0..samples).map(|i| ymin + i as f32 * dy).collect();
    let raw = front_z(vertices, triangles, 0.0, &ys);
    let z = smooth(&raw);
    ys.iter().copied().zip(z).collect()
}

impl FaceMeasure {
    /// Measures a neutral skin mesh: `vertices` in metres with +Y up and +Z
    /// forward, `triangles` indexing them. Returns `None` when the
    /// midsagittal profile does not show the expected face landmarks (for
    /// example a headless body or a mesh facing another way).
    ///
    /// This is the same measurement as the Python script on the references,
    /// lowered to this person's fitted skin. Positions are in the mesh's own
    /// frame.
    #[must_use]
    pub fn measure(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Option<FaceMeasure> {
        if vertices.len() < 100 || triangles.len() < 100 {
            return None;
        }
        let top = vertices.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
        let dy = 0.00025f32;
        let ymin = top - 0.30;
        let samples = (((top - 0.003) - ymin) / dy) as usize;
        let ys: Vec<f32> = (0..samples).map(|i| ymin + i as f32 * dy).collect();
        let raw = front_z(vertices, triangles, 0.0, &ys);
        if raw.iter().any(|z| !z.is_finite()) {
            return None;
        }
        let z = smooth(&raw);
        let tip = z
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)?;
        let win = (0.0012 / dy).round() as usize;
        let (mxs, mns) = extrema(&z, win);
        let mut seq: Vec<usize> = Vec::new();
        let mut last = tip;
        let mut cand: Vec<(usize, bool)> = mxs
            .iter()
            .map(|&i| (i, false))
            .chain(mns.iter().map(|&i| (i, true)))
            .collect();
        cand.sort_by(|a, b| b.0.cmp(&a.0));
        for (i, is_min) in cand {
            if i >= last || (last - i) as f32 * dy < 0.0008 {
                continue;
            }
            if (seq.len() % 2 == 0) != is_min {
                continue;
            }
            if (z[i] - z[last]).abs() < 0.00005 {
                continue;
            }
            seq.push(i);
            last = i;
            if seq.len() == 6 {
                break;
            }
        }
        if seq.len() != 6 {
            return None;
        }
        let nasion = *mns.iter().find(|&&i| i > tip)?;
        let glabella = *mxs
            .iter()
            .find(|&&i| i > nasion && (i - nasion) as f32 * dy > 0.0012)?;
        let pogonion = seq[5];
        let start = pogonion.saturating_sub((0.06 / dy) as usize).max(1);
        let mut menton = start;
        let mut best = f32::NEG_INFINITY;
        for i in start..=pogonion.min(z.len() - 2) {
            let g = (z[i + 1] - z[i - 1]) / (2.0 * dy);
            if g > best {
                best = g;
                menton = i;
            }
        }
        let idx = [
            nasion, glabella, tip, seq[0], seq[1], seq[2], seq[3], seq[4], pogonion, menton,
        ];
        let mut points = [[0.0f32; 3]; LANDMARK_COUNT];
        for (k, &i) in idx.iter().enumerate() {
            points[k] = [0.0, ys[i], z[i]];
        }
        let p = |l: FaceLandmark| points[l as usize];
        let nasion_p = p(FaceLandmark::Nasion);
        let glabella_p = p(FaceLandmark::Glabella);
        let sn = p(FaceLandmark::Subnasale);
        let menton_p = p(FaceLandmark::Menton);
        let stomion = p(FaceLandmark::Stomion);
        let front = nasion_p[2] - 0.040;

        let (mut fmin, mut fmax) = (f32::INFINITY, f32::MIN);
        let (mut jmin, mut jmax) = (f32::INFINITY, f32::MIN);
        for v in vertices {
            if v[1] > sn[1] && v[1] < glabella_p[1] && v[2] > front {
                fmin = fmin.min(v[0]);
                fmax = fmax.max(v[0]);
            }
            if v[1] > menton_p[1] && v[1] < stomion[1] && v[2] > front {
                jmin = jmin.min(v[0]);
                jmax = jmax.max(v[0]);
            }
        }
        if !(fmax > fmin) || !(jmax > jmin) {
            return None;
        }
        let face_width_m = fmax - fmin;
        let jaw_width_m = jmax - jmin;

        // Horizontal cross-sections of the nose at subnasale + 1 mm and at
        // half the dorsum; three heights, frontmost point per column.
        let section = |y0: f32| -> Vec<f32> {
            let xs: Vec<f32> = (0..=64).map(|i| -0.032 + i as f32 * 0.001).collect();
            let mut col = vec![f32::NEG_INFINITY; xs.len()];
            for (i, &x) in xs.iter().enumerate() {
                let zz = front_z(vertices, triangles, x, &[y0 - 0.0005, y0, y0 + 0.0005]);
                col[i] = zz.into_iter().fold(f32::NEG_INFINITY, f32::max);
            }
            col
        };
        let half_width = |col: &[f32], base_abs: f32| -> f32 {
            let at = |x: f32| -> f32 {
                let fi = (x + 0.032) / 0.001;
                let i = fi.floor() as usize;
                let f = fi - i as f32;
                col[i.min(63)] + (col[(i + 1).min(64)] - col[i.min(63)]) * f
            };
            let base = (at(-base_abs) + at(base_abs)) / 2.0;
            let zc = col[32];
            let half = (zc + base) / 2.0;
            let mut il = 32;
            while il > 0 && col[il] > half {
                il -= 1;
            }
            let mut ir = 32;
            while ir < 64 && col[ir] > half {
                ir += 1;
            }
            (ir as f32 - il as f32) * 0.001
        };
        let alar = section(sn[1] + 0.001);
        let alar_base_width_m = half_width(&alar, 0.030);
        let wing_width = |col: &[f32]| -> f32 {
            let at = |x: f32| -> f32 {
                let fi = (x + 0.032) / 0.001;
                let i = fi.floor() as usize;
                let f = fi - i as f32;
                col[i.min(63)] + (col[(i + 1).min(64)] - col[i.min(63)]) * f
            };
            let thr = (at(-0.030) + at(0.030)) / 2.0 + 0.005;
            let mut il = 32;
            while il > 0 && col[il] > thr {
                il -= 1;
            }
            let mut ir = 32;
            while ir < 64 && col[ir] > thr {
                ir += 1;
            }
            (ir as f32 - il as f32) * 0.001
        };
        let mut nose_width_m = 0.0f32;
        for d in [0.001f32, 0.003, 0.005, 0.007, 0.009] {
            let col = section(sn[1] + d);
            nose_width_m = nose_width_m.max(wing_width(&col));
        }
        let ymid = 0.5 * (nasion_p[1] + p(FaceLandmark::Pronasale)[1]);
        let bridge = section(ymid);
        let nasal_bridge_width_m = half_width(&bridge, 0.020);
        let nasal_bridge_projection_m = bridge[32] - nasion_p[2];

        Some(FaceMeasure {
            points,
            face_width_m,
            jaw_width_m,
            alar_base_width_m,
            nose_width_m,
            nasal_bridge_width_m,
            nasal_bridge_projection_m,
        })
    }

    /// Measures the neutral rest skin of a finished person. The expression
    /// (`rest_skin`) and sampled face shape are not included.
    #[must_use]
    pub fn of_person(person: &Person) -> Option<FaceMeasure> {
        Self::measure(&person.body.rest_positions, person.triangles())
    }

    #[must_use]
    pub fn point(&self, l: FaceLandmark) -> [f32; 3] {
        self.points[l as usize]
    }

    /// Nasion to menton, mm.
    #[must_use]
    pub fn facial_height_mm(&self) -> f32 {
        (self.point(FaceLandmark::Nasion)[1] - self.point(FaceLandmark::Menton)[1]) * 1000.0
    }
    /// Nasion to subnasale, mm.
    #[must_use]
    pub fn upper_face_height_mm(&self) -> f32 {
        (self.point(FaceLandmark::Nasion)[1] - self.point(FaceLandmark::Subnasale)[1]) * 1000.0
    }
    /// Subnasale to menton, mm.
    #[must_use]
    pub fn lower_face_height_mm(&self) -> f32 {
        (self.point(FaceLandmark::Subnasale)[1] - self.point(FaceLandmark::Menton)[1]) * 1000.0
    }
    /// Glabella to subnasale, mm (the middle third).
    #[must_use]
    pub fn middle_third_mm(&self) -> f32 {
        (self.point(FaceLandmark::Glabella)[1] - self.point(FaceLandmark::Subnasale)[1]) * 1000.0
    }
    #[must_use]
    pub fn upper_face_to_lower_ratio(&self) -> f32 {
        self.upper_face_height_mm() / self.lower_face_height_mm().max(1e-6)
    }
    /// Nasion to subnasale straight-line distance, mm.
    #[must_use]
    pub fn nasal_length_mm(&self) -> f32 {
        norm(sub(
            self.point(FaceLandmark::Subnasale),
            self.point(FaceLandmark::Nasion),
        )) * 1000.0
    }
    /// Nose tip ahead of subnasale, mm.
    #[must_use]
    pub fn nose_tip_projection_mm(&self) -> f32 {
        (self.point(FaceLandmark::Pronasale)[2] - self.point(FaceLandmark::Subnasale)[2]) * 1000.0
    }
    /// Glabella ahead of nasion, mm.
    #[must_use]
    pub fn brow_ridge_mm(&self) -> f32 {
        (self.point(FaceLandmark::Glabella)[2] - self.point(FaceLandmark::Nasion)[2]) * 1000.0
    }
    /// Pogonion ahead of nasion's z, mm.
    #[must_use]
    pub fn chin_projection_mm(&self) -> f32 {
        (self.point(FaceLandmark::Pogonion)[2] - self.point(FaceLandmark::Nasion)[2]) * 1000.0
    }
    /// Glabella–nasion–pronasale angle, degrees.
    #[must_use]
    pub fn nasofrontal_angle_deg(&self) -> f32 {
        angle_deg(
            self.point(FaceLandmark::Glabella),
            self.point(FaceLandmark::Nasion),
            self.point(FaceLandmark::Pronasale),
        )
    }
    /// Pronasale–subnasale–labrale superius angle, degrees.
    #[must_use]
    pub fn nasolabial_angle_deg(&self) -> f32 {
        angle_deg(
            self.point(FaceLandmark::Pronasale),
            self.point(FaceLandmark::Subnasale),
            self.point(FaceLandmark::LabraleSuperius),
        )
    }
    /// Glabella–subnasale–pogonion angle, degrees.
    #[must_use]
    pub fn facial_convexity_deg(&self) -> f32 {
        angle_deg(
            self.point(FaceLandmark::Glabella),
            self.point(FaceLandmark::Subnasale),
            self.point(FaceLandmark::Pogonion),
        )
    }
    /// Labrale inferius–sublabiale–pogonion angle, degrees.
    #[must_use]
    pub fn mentolabial_angle_deg(&self) -> f32 {
        angle_deg(
            self.point(FaceLandmark::LabraleInferius),
            self.point(FaceLandmark::Sublabiale),
            self.point(FaceLandmark::Pogonion),
        )
    }
}
