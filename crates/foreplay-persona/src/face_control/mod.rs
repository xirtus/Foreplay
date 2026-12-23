// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Every part of the face, by name: bones, brows, eyes, nose, cheeks, lips,
//! jaw, ears and neck. [`FaceControls`] goes on top of any finished face (a
//! named preset, a scan or a random person), so the face underneath stays as
//! it was made and all controls at 0 change nothing.
//!
//! Three ways in, which add up:
//! * placement controls of this module, such as `eye_apart` or `jaw_side`;
//! * every [`SCULPT_CONTROLS`] slider, such as `nose_hump`;
//! * points to drag ([`FaceControls::drag`]) and to hold still
//!   ([`FaceControls::pin`]).
//!
//! The left and right side can differ in all of them.
//!
//! ```
//! use foreplay_persona::face_control::{FaceControls, Side};
//! let mut face = FaceControls::default();
//! face.set("eye_apart", 0.4);
//! face.set_side("brow_up", Side::Left, 0.6);
//! face.drag("nose_tip", Side::Both, [0.0, 0.2, 0.1]);
//! face.pin("lip_top", Side::Both);
//! assert_eq!(FaceControls::parse(&face.to_string()).unwrap(), face);
//! ```

use std::collections::BTreeMap;

use bevy_math::Vec3;
use foreplay_people::Person;
use foreplay_people::basis::Basis;

use crate::face_sculpt::{FaceSculpt, MEAN_HEIGHT_CM, SCULPT_CONTROLS};
use crate::face_space::{BrowShape, EyeGlobe, EyeOpening, FaceParams};

mod eyes;
mod table;

use table::{Act, HANDLES, Kind, LookPart, Patch, ROWS};

/// Furthest a control goes either way.
pub const LIMIT: f32 = 1.5;
/// How far around a dragged point the skin follows, cm.
const REACH: f32 = 2.6;

/// Where a control belongs, for menus.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Group {
    Bones,
    Brows,
    Eyes,
    Nose,
    Cheeks,
    Lips,
    Jaw,
    Ears,
    Neck,
}

impl Group {
    /// Every group, top of the face first.
    pub const ALL: [Group; 9] = [
        Group::Bones,
        Group::Brows,
        Group::Eyes,
        Group::Nose,
        Group::Cheeks,
        Group::Lips,
        Group::Jaw,
        Group::Ears,
        Group::Neck,
    ];

    /// Group of a [`SCULPT_CONTROLS`] slider.
    fn of_sculpt(name: &str) -> Group {
        let starts = |list: &[&str]| list.iter().any(|p| name.starts_with(p));
        if starts(&["nose", "nostril", "columella"]) {
            Group::Nose
        } else if starts(&["eye", "lid", "socket_hollow", "socket_inner"]) {
            Group::Eyes
        } else if starts(&["ear"]) {
            Group::Ears
        } else if starts(&["brow_height"]) {
            Group::Brows
        } else if starts(&["cheek_", "smile_fold"]) {
            Group::Cheeks
        } else if starts(&["lip", "upper_lip", "lower_lip", "mouth", "philtrum", "cupid"]) {
            Group::Lips
        } else if starts(&["jaw", "chin", "jowl"]) {
            Group::Jaw
        } else if starts(&["neck", "throat"]) {
            Group::Neck
        } else {
            Group::Bones
        }
    }
}

/// Side of the face, the person's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Side {
    #[default]
    Both,
    Left,
    Right,
}

impl Side {
    fn slots(self) -> std::ops::Range<usize> {
        match self {
            Side::Both => 0..2,
            Side::Left => 0..1,
            Side::Right => 1..2,
        }
    }
}

/// One control, for menus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlInfo {
    pub name: &'static str,
    pub group: Group,
    /// What -1 and 1 look like (empty for the sculpt sliders).
    pub ends: [&'static str; 2],
}

/// Every control: this module's placement controls, then the sculpt sliders.
pub fn controls() -> impl Iterator<Item = ControlInfo> {
    let own = ROWS.iter().map(|r| ControlInfo {
        name: r.name,
        group: r.group,
        ends: [r.low, r.high],
    });
    own.chain(SCULPT_CONTROLS.iter().map(|&name| ControlInfo {
        name,
        group: Group::of_sculpt(name),
        ends: ["", ""],
    }))
}

/// Names of the points that can be dragged and pinned.
pub fn handles() -> impl Iterator<Item = &'static str> {
    HANDLES.iter().map(|h| h.0)
}

/// True for a point on the midline of the face, which has no twin.
#[must_use]
pub fn on_midline(name: &str) -> bool {
    HANDLES.iter().any(|h| h.0 == name && h.1.x == 0.0)
}

/// Position of a handle on a face, given the mean head (cm) and the face's
/// own vertices in the same order; `Side::Right` is the twin at -x.
#[must_use]
pub fn handle_position(name: &str, side: Side, mean_cm: &[Vec3], positions: &[Vec3]) -> Option<Vec3> {
    let mut at = HANDLES.iter().find(|h| h.0 == name)?.1;
    if side == Side::Right {
        at.x = -at.x;
    }
    let near = |p: &Vec3| (*p - at).length_squared();
    let i = (0..mean_cm.len().min(positions.len()))
        .min_by(|&a, &b| near(&mean_cm[a]).total_cmp(&near(&mean_cm[b])))?;
    Some(positions[i])
}

/// The face editor sliders of the Humanoit character editor and ours.
const HUMANOIT: [(&str, &str); 5] = [
    ("cheekVolume", "cheek_fullness"),
    ("chinLength", "chin_length"),
    ("eyeSpace", "eye_apart"),
    ("jawWidth", "jaw_width"),
    ("noseWidth", "nose_width"),
];

/// A mesh with a face on it, for [`FaceControls::offsets`].
#[derive(Debug, Clone, Copy)]
pub struct FaceMesh<'a> {
    /// The mean head in centimetres, feet on y = 0.
    pub mean_cm: &'a [Vec3],
    /// This face, same vertex order.
    pub positions: &'a [Vec3],
    pub triangles: &'a [[u32; 3]],
    /// The eye openings ([`crate::FaceRig::eyes`]).
    pub eyes: &'a [EyeOpening; 2],
    /// Length of one mean-head centimetre in `positions`' unit.
    pub scale: f32,
}

/// Changes to one face. See the [module](self).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FaceControls {
    /// `[left, right]`, without zeros.
    values: BTreeMap<&'static str, [f32; 2]>,
    /// Point, right side?, move in centimetres. Zero moves are pins.
    points: BTreeMap<(&'static str, bool), Vec3>,
}

fn known(name: &str) -> Option<&'static str> {
    let own = ROWS.iter().map(|r| r.name);
    own.chain(SCULPT_CONTROLS).find(|n| *n == name)
}

impl FaceControls {
    /// Sets a control on both sides (kept within ±[`LIMIT`]); false for an
    /// unknown name.
    pub fn set(&mut self, name: &str, value: f32) -> bool {
        self.set_side(name, Side::Both, value)
    }

    /// Sets a control on one side.
    pub fn set_side(&mut self, name: &str, side: Side, value: f32) -> bool {
        let Some(name) = known(name) else {
            return false;
        };
        let v = self.values.entry(name).or_default();
        v[side.slots()].fill(if value.is_finite() { value.clamp(-LIMIT, LIMIT) } else { 0.0 });
        if *v == [0.0; 2] {
            self.values.remove(name);
        }
        true
    }

    /// Adds to a control on both sides.
    pub fn add(&mut self, name: &str, by: f32) -> bool {
        let [l, r] = self.get(name);
        self.set_side(name, Side::Left, l + by) && self.set_side(name, Side::Right, r + by)
    }

    /// A control's `[left, right]` value; 0 if not set or unknown.
    #[must_use]
    pub fn get(&self, name: &str) -> [f32; 2] {
        self.values.get(name).copied().unwrap_or_default()
    }

    /// A slider of the Humanoit character editor (`jawWidth`, -100 .. 100).
    pub fn set_humanoit(&mut self, name: &str, percent: f32) -> bool {
        let ours = HUMANOIT.iter().find(|h| h.0 == name);
        ours.is_some_and(|h| self.set(h.1, percent * 0.01))
    }

    /// Moves a point by `[toward the person's outside, up, forward]`
    /// centimetres; skin within reach follows. Repeated drags add up. Points on the
    /// midline move toward the person's left for a positive first number.
    /// False for an unknown point.
    pub fn drag(&mut self, point: &str, side: Side, by: [f32; 3]) -> bool {
        let Some(&(name, at)) = HANDLES.iter().find(|h| h.0 == point) else {
            return false;
        };
        if !by.iter().all(|b| b.is_finite()) {
            return false;
        }
        for slot in side.slots() {
            // Midline points exist once.
            let right = slot == 1 && at.x > 0.0;
            if slot == 1 && at.x == 0.0 && side == Side::Both {
                continue;
            }
            let d = self.points.entry((name, right)).or_default();
            *d = (*d + Vec3::from(by)).clamp_length_max(REACH * 0.6);
        }
        true
    }

    /// Holds a point where it is while its neighbours move. A point that was
    /// dragged stays where it was dragged to.
    pub fn pin(&mut self, point: &str, side: Side) -> bool {
        self.drag(point, side, [0.0; 3])
    }

    /// Lets go of a point: its drag and its pin are gone.
    pub fn release(&mut self, point: &str, side: Side) {
        self.points.retain(|(name, right), _| {
            *name != point || !side.slots().contains(&usize::from(*right))
        });
    }

    /// Every dragged or pinned point with its side and its move
    /// ([`FaceControls::drag`]); a pin has not moved. Points on the midline are
    /// given as [`Side::Left`].
    pub fn points(&self) -> impl Iterator<Item = (&'static str, Side, [f32; 3])> + '_ {
        self.points.iter().map(|(&(name, right), d)| {
            (name, if right { Side::Right } else { Side::Left }, d.to_array())
        })
    }

    /// True when nothing is changed.
    #[must_use]
    pub fn is_neutral(&self) -> bool {
        self.values.is_empty() && self.points.values().all(|d| *d == Vec3::ZERO)
    }

    /// Adds `amount` of other changes to these. Its pins hold here too.
    pub fn add_from(&mut self, other: &FaceControls, amount: f32) {
        for (name, [l, r]) in &other.values {
            let [a, b] = self.get(name);
            self.set_side(name, Side::Left, a + amount * l);
            self.set_side(name, Side::Right, b + amount * r);
        }
        for (key, d) in &other.points {
            *self.points.entry(*key).or_default() += *d * amount;
        }
    }

    /// The same face seen in a mirror: left and right swapped.
    #[must_use]
    pub fn mirrored(&self) -> Self {
        let sideways = |name: &str| {
            ROWS.iter().any(|r| r.name == name && matches!(r.kind, Kind::Same(_)))
        };
        let values = self.values.iter().map(|(&n, &[l, r])| {
            (n, if sideways(n) { [-r, -l] } else { [r, l] })
        });
        let points = self.points.iter().map(|(&(n, right), &d)| {
            if on_midline(n) {
                ((n, right), Vec3::new(-d.x, d.y, d.z))
            } else {
                ((n, !right), d)
            }
        });
        Self { values: values.collect(), points: points.collect() }
    }

    /// Reads what [`std::fmt::Display`] writes: `jaw_width=0.5`, one side as
    /// `brow_up:l=1`, a dragged point as `@nose_tip=0/0.2/0.1`, a pin as
    /// `@chin=pin`, with commas between.
    ///
    /// # Errors
    /// Names the first part that is not understood.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut out = Self::default();
        for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let bad = || format!("face control \"{part}\"");
            let (name, value) = part.split_once('=').ok_or_else(bad)?;
            let (name, side) = match name.trim().split_once(':') {
                None => (name.trim(), Side::Both),
                Some((n, "l")) => (n, Side::Left),
                Some((n, "r")) => (n, Side::Right),
                Some(_) => return Err(bad()),
            };
            let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite());
            let done = match name.strip_prefix('@') {
                Some(point) if value.trim() == "pin" => out.pin(point, side),
                Some(point) => {
                    let by: Option<Vec<f32>> = value.split('/').map(number).collect();
                    let by: [f32; 3] = by.and_then(|b| b.try_into().ok()).ok_or_else(bad)?;
                    out.drag(point, side, by)
                }
                None => out.set_side(name, side, number(value).ok_or_else(bad)?),
            };
            if !done {
                return Err(bad());
            }
        }
        Ok(out)
    }

    /// The move of every vertex of `mesh`, in its unit.
    #[must_use]
    pub fn offsets(&self, mesh: &FaceMesh<'_>) -> Vec<Vec3> {
        let mut out = vec![Vec3::ZERO; mesh.positions.len()];
        if self.is_neutral() {
            return out;
        }
        let sculpt = self.sculpts();
        let mut patches: Vec<(&Patch, bool, [f32; 2])> = Vec::new();
        let mut slides: Vec<(&Patch, [f32; 2])> = Vec::new();
        let mut midface = [0.0; 2];
        for r in &ROWS {
            let v = self.get(r.name);
            if v == [0.0; 2] {
                continue;
            }
            match r.kind {
                Kind::Pair(list) | Kind::OneWay(list) | Kind::Same(list) => {
                    let mirrored = !matches!(r.kind, Kind::Same(_));
                    let v = if matches!(r.kind, Kind::OneWay(_)) { v.map(|v| v.max(0.0)) } else { v };
                    for p in list {
                        if matches!(p.act, Act::Slide(..) | Act::SlideTurn(_) | Act::SlideStretch(_)) {
                            slides.push((p, v));
                        } else {
                            patches.push((p, mirrored, v));
                        }
                    }
                }
                Kind::Midface => midface = v,
                Kind::Eye(_) | Kind::Look(_) => {}
            }
        }
        let points = self.solved_points();
        let mut slid: Vec<(usize, Vec3)> = Vec::new();
        for (i, &m) in mesh.mean_cm.iter().enumerate().take(out.len()) {
            if m.y < 138.0 {
                continue;
            }
            let left = smooth01((m.x + 0.8) / 1.6);
            let at = |v: [f32; 2]| v[1] + (v[0] - v[1]) * left;
            let q = Vec3::new(m.x.abs(), m.y, m.z);
            let s = if m.x < 0.0 { -1.0 } else { 1.0 };
            let mut d = Vec3::ZERO;
            if let Some([l, r]) = &sculpt {
                d += if left >= 1.0 || l == r {
                    l.displacement_cm(m)
                } else if left <= 0.0 {
                    r.displacement_cm(m)
                } else {
                    r.displacement_cm(m).lerp(l.displacement_cm(m), left)
                };
            }
            for (p, mirrored, v) in &patches {
                let v = at(*v);
                if *mirrored {
                    let e = patch_move(p, q, v);
                    d += Vec3::new(e.x * s, e.y, e.z);
                } else {
                    d += patch_move(p, m, v);
                }
            }
            if midface != [0.0; 2] {
                // From the nose root to the upper teeth; the jaw below rides along.
                let w = smooth01((162.6 - m.y) / 6.0)
                    * smooth01((m.y - 141.0) / 8.0)
                    * smooth01((m.z + 3.0) / 8.0);
                d.y -= 0.7 * w * at(midface);
            }
            for (c, a) in &points {
                d += *a * reach(m, *c);
            }
            out[i] += d * mesh.scale;
            let mut flat = Vec3::ZERO;
            for (p, v) in &slides {
                flat += patch_move(p, q, at(*v));
            }
            if flat != Vec3::ZERO {
                slid.push((i, Vec3::new(flat.x * s, flat.y, 0.0) * mesh.scale));
            }
        }
        slide_over(mesh, &slid, &mut out);
        eyes::add_moves(self, mesh, &mut out);
        out
    }

    /// The two sides' sculpt sliders, if any are set.
    fn sculpts(&self) -> Option<[FaceSculpt; 2]> {
        let mut out = [FaceSculpt::default(); 2];
        let mut any = false;
        for (name, v) in &self.values {
            // `set` answers false for the placement controls.
            any |= out[0].set(name, v[0]) & out[1].set(name, v[1]);
        }
        any.then_some(out)
    }

    /// Kernel centres and strengths (cm) that give every dragged point its
    /// move and every pinned one none.
    fn solved_points(&self) -> Vec<(Vec3, Vec3)> {
        if self.points.values().all(|d| *d == Vec3::ZERO) {
            return Vec::new();
        }
        let mut rows: Vec<(Vec3, Vec3)> = Vec::new();
        for (&(name, right), &d) in &self.points {
            if let Some(&(_, at)) = HANDLES.iter().find(|h| h.0 == name) {
                let s = Vec3::new(if right { -1.0 } else { 1.0 }, 1.0, 1.0);
                rows.push((at * s, d * s));
            }
        }
        let n = rows.len();
        let mut a: Vec<Vec<f32>> = (0..n)
            .map(|i| (0..n).map(|j| reach(rows[i].0, rows[j].0) + if i == j { 1e-4 } else { 0.0 }).collect())
            .collect();
        let mut b: Vec<Vec3> = rows.iter().map(|r| r.1).collect();
        for i in 0..n {
            let best = (i..n).max_by(|&p, &q| a[p][i].abs().total_cmp(&a[q][i].abs())).unwrap_or(i);
            a.swap(i, best);
            b.swap(i, best);
            let pivot = a[i].clone();
            for j in i + 1..n {
                let f = a[j][i] / pivot[i];
                for (x, p) in a[j].iter_mut().zip(&pivot) {
                    *x -= f * p;
                }
                b[j] = b[j] - b[i] * f;
            }
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                b[i] = b[i] - b[j] * a[i][j];
            }
            b[i] /= a[i][i];
        }
        rows.iter().zip(b).map(|(r, b)| (r.0, b)).collect()
    }

    /// Puts the settings that are not shapes (brow hair) into `params`.
    pub fn apply_params(&self, params: &mut FaceParams) {
        let look = |part: LookPart| {
            let row = ROWS.iter().find(|r| r.kind == Kind::Look(part));
            row.map_or([0.0; 2], |r| self.get(r.name))
        };
        let [thick, dense, drop] =
            [LookPart::BrowThick, LookPart::BrowDense, LookPart::BrowTailDrop].map(look);
        if [thick, dense, drop].iter().all(|v| *v == [0.0; 2]) {
            return;
        }
        let left = params.brow_shape.unwrap_or(BrowShape {
            height: 1.3,
            arch: 0.2,
            drop: 0.2,
            thickness: 0.7,
            density: 0.8,
        });
        let right = params.brow_shape_right.unwrap_or(left);
        let shaped = |b: BrowShape, k: usize| BrowShape {
            thickness: (b.thickness * (1.0 + 0.45 * thick[k])).max(0.2),
            density: (b.density * (1.0 + 0.45 * dense[k])).clamp(0.1, 1.4),
            drop: b.drop + 0.3 * drop[k],
            ..b
        };
        params.brow_shape = Some(shaped(left, 0));
        params.brow_shape_right = Some(shaped(right, 1));
    }

    /// Sizes the iris and pupil of both eyes.
    pub fn apply_eyes(&self, eyes: &mut [EyeGlobe; 2]) {
        for (k, eye) in eyes.iter_mut().enumerate() {
            eye.iris_radius *= 1.0 + 0.14 * self.get("iris_size")[k];
            eye.pupil_radius *= 1.0 + 0.45 * self.get("pupil_size")[k];
        }
    }

    /// Changes a game person's face. Use it once, when the rest of the
    /// person is made.
    ///
    /// # Errors
    /// If the face rig cannot be built.
    pub fn apply(&self, person: &mut Person) -> Result<(), crate::FaceRigError> {
        if self.is_neutral() {
            return Ok(());
        }
        let rig = crate::people_bridge::face_rig()?;
        let mean: Vec<Vec3> = Basis::builtin().base.iter().map(|&p| Vec3::from(p) * 100.0).collect();
        let now: Vec<Vec3> = person.body.rest_positions.iter().map(|&p| Vec3::from(p)).collect();
        let moves = self.offsets(&FaceMesh {
            mean_cm: &mean,
            positions: &now,
            triangles: person.triangles(),
            eyes: &rig.eyes,
            scale: person.rest_height() / MEAN_HEIGHT_CM,
        });
        let moves: Vec<[f32; 3]> = moves.iter().map(|d| d.to_array()).collect();
        person.add_rest_offsets(&moves);
        Ok(())
    }
}

impl std::fmt::Display for FaceControls {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut gap = "";
        for (name, [l, r]) in &self.values {
            if l == r {
                write!(f, "{gap}{name}={l}")?;
            } else {
                write!(f, "{gap}{name}:l={l},{name}:r={r}")?;
            }
            gap = ",";
        }
        for ((name, right), d) in &self.points {
            write!(f, "{gap}@{name}:{}=", if *right { "r" } else { "l" })?;
            if *d == Vec3::ZERO {
                write!(f, "pin")?;
            } else {
                write!(f, "{}/{}/{}", d.x, d.y, d.z)?;
            }
            gap = ",";
        }
        Ok(())
    }
}

fn reach(p: Vec3, c: Vec3) -> f32 {
    let t = (1.0 - (p - c).length_squared() / (REACH * REACH)).max(0.0);
    t * t * t
}

/// Move of a point `q` (cm) under a patch at strength `v`.
fn patch_move(p: &Patch, q: Vec3, v: f32) -> Vec3 {
    let r = ((q - p.centre) / p.radii).length();
    if r >= 1.0 || v == 0.0 {
        return Vec3::ZERO;
    }
    let w = soft01((1.0 - r) / (1.0 - p.core));
    let from = q - p.centre;
    let turned = |a: f32| {
        let (s, c) = (a * v).sin_cos();
        Vec3::new(from.x * c - from.y * s, from.x * s + from.y * c, from.z) - from
    };
    w * match p.act {
        Act::Shift(d) => d * v,
        Act::Turn(a) | Act::SlideTurn(a) => turned(a),
        Act::Nod(a) => {
            let (s, c) = (a * v).sin_cos();
            Vec3::new(from.x, from.y * c - from.z * s, from.y * s + from.z * c) - from
        }
        Act::Grow(g) => from * g * v,
        Act::Slide(x, y) => Vec3::new(x, y, 0.0) * v,
        Act::SlideStretch(g) => Vec3::new((q.x - (p.centre.x - 0.55 * p.radii.x)).max(0.0) * g * v, 0.0, 0.0),
    }
}

/// Moves skin along the face's own surface: sideways and up as asked, and in
/// depth so that it lies on the bone it slides to.
fn slide_over(mesh: &FaceMesh<'_>, slid: &[(usize, Vec3)], out: &mut [Vec3]) {
    if slid.is_empty() {
        return;
    }
    let cell = 0.4 * mesh.scale;
    let key = |x: f32, y: f32| ((x / cell).floor() as i32, (y / cell).floor() as i32);
    let mut grid: std::collections::HashMap<(i32, i32), Vec<[Vec3; 3]>> = std::collections::HashMap::new();
    for t in mesh.triangles {
        let m = mesh.mean_cm[t[0] as usize];
        if !(161.0..=170.0).contains(&m.y) || m.z < 3.0 {
            continue;
        }
        let p = t.map(|i| mesh.positions[i as usize]);
        if (p[1] - p[0]).cross(p[2] - p[0]).z <= 0.0 {
            continue;
        }
        let (lo, hi) = (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2]));
        let (a, b) = (key(lo.x, lo.y), key(hi.x, hi.y));
        for x in a.0..=b.0 {
            for y in a.1..=b.1 {
                grid.entry((x, y)).or_default().push(p);
            }
        }
    }
    let height = |x: f32, y: f32, z: f32| -> Option<f32> {
        let mut best: Option<f32> = None;
        for [a, b, c] in grid.get(&key(x, y))? {
            let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
            if area.abs() < 1e-14 {
                continue;
            }
            let u = ((b.x - x) * (c.y - y) - (b.y - y) * (c.x - x)) / area;
            let v = ((c.x - x) * (a.y - y) - (c.y - y) * (a.x - x)) / area;
            if u < -1e-4 || v < -1e-4 || u + v > 1.0001 {
                continue;
            }
            let h = u * a.z + v * b.z + (1.0 - u - v) * c.z;
            if best.is_none_or(|b| (h - z).abs() < (b - z).abs()) {
                best = Some(h);
            }
        }
        best
    };
    for &(i, mut d) in slid {
        let p = mesh.positions[i];
        // Skin that slides towards the ear goes back more than it goes out:
        // the side step shrinks as the skull turns away from the front.
        let m = mesh.mean_cm[i];
        let facing = Vec3::new(m.x / 57.8, 0.0, m.z / 169.0).normalize_or_zero().z;
        d.x *= smooth01(facing / 0.75);
        out[i] += d;
        // Steep places at the temple change depth no more than this.
        if let Some(z) = height(p.x + d.x, p.y + d.y, p.z) {
            let most = 4.0 * d.length();
            out[i].z += (z - p.z).clamp(-most, most);
        }
    }
}

/// Like [`smooth01`] with no jump in curvature either, so that light shows no
/// ring where a control ends.
fn soft01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests;
