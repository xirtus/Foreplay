// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Unreal's animation assets (`.uasset`) as an editor project keeps them,
//! from version 4 to 5: the raw keys, not what a packaged game ships.
//!
//! The file names its joints but not what hangs from what; a person's joints
//! have the same names in every Unreal skeleton, so [`parent`] knows that.
//! For any other creature its skeleton says it (`..._Skeleton.uasset`), which
//! packs keep in the folder of the moves or in one beside it.

use crate::read::{FPS, Take, stem};
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::skeleton::Globals;
use std::collections::HashMap;
use std::path::Path;

type Res<T> = Result<T, String>;

#[derive(Clone)]
struct Bytes<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.b.len()).ok_or("is cut short")?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u8(&mut self) -> Res<u8> {
        Ok(self.take(1)?[0])
    }
    fn i32(&mut self) -> Res<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Res<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Res<f32> {
        Ok(f32::from_bits(self.i32()? as u32))
    }
    fn count(&mut self) -> Res<usize> {
        usize::try_from(self.i32()?).ok().filter(|n| *n <= self.b.len()).ok_or("is damaged".into())
    }
    fn text(&mut self) -> Res<String> {
        let n = self.i32()?;
        let t = if n < 0 {
            let raw = self.take(n.unsigned_abs() as usize * 2)?;
            String::from_utf16_lossy(&raw.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect::<Vec<_>>())
        } else {
            String::from_utf8_lossy(self.take(n as usize)?).into_owned()
        };
        Ok(t.trim_end_matches('\0').into())
    }
}

struct Export {
    class: String,
    at: usize,
}

struct Package<'a> {
    b: &'a [u8],
    /// Unreal 4's count of file versions.
    four: i32,
    /// Unreal 5's count of file versions; 0 for version 4.
    five: i32,
    names: Vec<String>,
    exports: Vec<Export>,
}

/// One property of an object: its name and value, unread.
struct Tag {
    name: String,
    /// A struct's name, or what a list holds.
    of: String,
    size: usize,
    which: usize,
}

impl<'a> Package<'a> {
    fn open(b: &'a [u8]) -> Res<Self> {
        let mut r = Bytes { b, at: 0 };
        if r.i32()? as u32 != 0x9E2A_83C1 {
            return Err("is no Unreal asset".into());
        }
        let form = r.i32()?;
        if !(-9..=-6).contains(&form) {
            return Err("is from an Unreal version that is not known here".into());
        }
        r.i32()?;
        let four = r.i32()?;
        let five = if form <= -8 { r.i32()? } else { 0 };
        r.i32()?;
        if four == 0 {
            return Err("was packaged for a game; the editor's own file is needed".into());
        }
        if five >= 1016 {
            r.take(20)?;
            r.i32()?;
        }
        let n = r.count()?;
        r.take(n * 20)?;
        if five < 1016 {
            r.i32()?;
        }
        r.text()?;
        let bare = r.i32()? < 0;
        let (names, names_at) = (r.count()?, r.count()?);
        if five >= 1008 {
            r.take(8)?;
        }
        if !bare && four >= 516 {
            r.text()?;
        }
        if four >= 459 {
            r.take(8)?;
        }
        let (exports, exports_at, imports, imports_at) = (r.count()?, r.count()?, r.count()?, r.count()?);

        let mut r = Bytes { b, at: names_at };
        let names = (0..names).map(|_| { let t = r.text()?; if four >= 504 { r.take(4)?; } Ok(t) }).collect::<Res<Vec<_>>>()?;
        let name = |r: &mut Bytes| -> Res<String> {
            let (i, _) = (r.count()?, r.i32()?);
            names.get(i).cloned().ok_or("names something it does not list".into())
        };
        let mut r = Bytes { b, at: imports_at };
        let mut known = vec![];
        for _ in 0..imports {
            name(&mut r)?;
            name(&mut r)?;
            r.i32()?;
            known.push(name(&mut r)?);
            if !bare && four >= 520 {
                r.take(8)?;
            }
            if five >= 1003 {
                r.i32()?;
            }
        }
        let mut r = Bytes { b, at: exports_at };
        let mut out = vec![];
        for _ in 0..exports {
            let class = r.i32()?;
            r.i32()?;
            if four >= 508 {
                r.i32()?;
            }
            r.take(4 + 8 + 4)?;
            let at = if four >= 511 {
                r.i64()?;
                usize::try_from(r.i64()?).unwrap_or(usize::MAX)
            } else {
                r.i32()?;
                r.count()?
            };
            r.take(12)?;
            if five < 1005 {
                r.take(16)?;
            }
            if five >= 1006 {
                r.i32()?;
            }
            r.i32()?;
            if four >= 365 {
                r.i32()?;
            }
            if four >= 485 {
                r.i32()?;
            }
            if five >= 1003 {
                r.i32()?;
            }
            if four >= 507 {
                r.take(20)?;
            }
            if five >= 1010 {
                r.take(16)?;
            }
            let class = if class < 0 { known.get(class.unsigned_abs() as usize - 1).cloned().unwrap_or_default() } else { String::new() };
            out.push(Export { class, at });
        }
        Ok(Self { b, four, five, names, exports: out })
    }

    fn name(&self, r: &mut Bytes) -> Res<String> {
        let (i, n) = (r.count()?, r.i32()?);
        let t = self.names.get(i).ok_or("names something it does not list")?;
        Ok(if n > 0 { format!("{t}_{}", n - 1) } else { t.clone() })
    }

    /// The first word of a type and of what is inside it.
    fn kind(&self, r: &mut Bytes, deep: usize) -> Res<(String, String)> {
        if deep > 8 {
            return Err("is damaged".into());
        }
        let own = self.name(r)?;
        let mut of = String::new();
        for i in 0..r.count()? {
            let inner = self.kind(r, deep + 1)?;
            if i == 0 {
                of = inner.0;
            }
        }
        Ok((own, of))
    }

    /// The next property; `None` after the last.
    fn tag(&self, r: &mut Bytes) -> Res<Option<Tag>> {
        let name = self.name(r)?;
        if name == "None" {
            return Ok(None);
        }
        if self.five >= 1012 {
            let (_, of) = self.kind(r, 0)?;
            let size = r.count()?;
            let flags = r.u8()?;
            let which = if flags & 1 != 0 { r.count()? } else { 0 };
            if flags & 2 != 0 {
                r.take(16)?;
            }
            if flags & 4 != 0 && r.u8()? & 2 != 0 {
                r.take(2)?;
            }
            return Ok(Some(Tag { name, of, size, which }));
        }
        let kind = self.name(r)?;
        let (size, which) = (r.count()?, r.count()?);
        let mut of = String::new();
        match kind.as_str() {
            "StructProperty" => {
                of = self.name(r)?;
                r.take(16)?;
            }
            "BoolProperty" => {
                r.u8()?;
            }
            "ByteProperty" | "EnumProperty" | "ArrayProperty" | "SetProperty" | "OptionalProperty" => of = self.name(r)?,
            "MapProperty" if self.four >= 500 => {
                of = self.name(r)?;
                self.name(r)?;
            }
            _ => {}
        }
        // From 4.12 on a property may carry a mark of its own.
        if self.four >= 503 && r.u8()? != 0 {
            r.take(16)?;
        }
        if self.five >= 1011 && r.u8()? & 2 != 0 {
            r.take(2)?;
        }
        Ok(Some(Tag { name, of, size, which }))
    }

    /// Goes through the properties from `r` on, each with its own bytes.
    fn each(&self, r: &mut Bytes<'a>, mut f: impl FnMut(&Tag, Bytes<'a>) -> Res<()>) -> Res<()> {
        while let Some(t) = self.tag(r)? {
            let at = r.at;
            r.take(t.size)?;
            f(&t, Bytes { b: &self.b[..r.at], at })?;
        }
        Ok(())
    }

    fn object(&self, class: &str) -> Option<Bytes<'a>> {
        let e = self.exports.iter().find(|e| e.class == class)?;
        // Later files say first how the object was written.
        Some(Bytes { b: self.b, at: e.at + usize::from(self.five >= 1011) })
    }
}

/// Values over time, in seconds.
#[derive(Clone, Default)]
struct Curve {
    times: Vec<f32>,
    values: Vec<f32>,
    still: f32,
}

impl Curve {
    fn at(&self, t: f32) -> f32 {
        let k = self.times.partition_point(|x| *x <= t);
        if self.times.is_empty() {
            self.still
        } else if k == 0 {
            self.values[0]
        } else if k == self.times.len() {
            self.values[k - 1]
        } else {
            let f = (t - self.times[k - 1]) / (self.times[k] - self.times[k - 1]).max(1e-6);
            self.values[k - 1] + (self.values[k] - self.values[k - 1]) * f
        }
    }
}

/// How a joint moves in its parent, in Unreal's axes: X ahead, Y right, Z up,
/// a left-handed world.
enum Motion {
    /// Place, then roll, pitch and yaw in degrees.
    Curves([Curve; 3], [Curve; 3]),
    /// Evenly spaced over the whole move.
    Keys(Vec<Vec3>, Vec<Quat>),
}

impl Motion {
    fn at(&self, t: f32, long: f32) -> (Vec3, Quat) {
        match self {
            Self::Curves(p, q) => {
                // Turns go the short way between two frames.
                let v = |t: f32| turn(q[0].at(t), q[1].at(t), q[2].at(t));
                let place = Vec3::new(p[0].at(t), p[1].at(t), p[2].at(t));
                let Some(times) = q.iter().map(|c| &c.times).max_by_key(|t| t.len()).filter(|t| t.len() > 1) else { return (place, v(t)) };
                let k = times.partition_point(|x| *x <= t).clamp(1, times.len() - 1);
                let (a, b) = (times[k - 1], times[k]);
                (place, v(a).slerp(v(b), ((t - a) / (b - a).max(1e-6)).clamp(0.0, 1.0)))
            }
            Self::Keys(p, q) => {
                let on = |n: usize| {
                    let u = (t / long.max(1e-6)).clamp(0.0, 1.0) * (n.max(1) - 1) as f32;
                    let i = (u as usize).min(n.saturating_sub(1));
                    (i, (i + 1).min(n.saturating_sub(1)), u - i as f32)
                };
                let ((a, b, f), (c, d, h)) = (on(p.len()), on(q.len()));
                (p[a].lerp(p[b], f), q[c].slerp(q[d], h))
            }
        }
    }
}

/// Unreal's roll, pitch and yaw in degrees as a turn, still in its axes.
fn turn(roll: f32, pitch: f32, yaw: f32) -> Quat {
    let [(sr, cr), (sp, cp), (sy, cy)] = [roll, pitch, yaw].map(|d| (d.to_radians() * 0.5).sin_cos());
    Quat::from_xyzw(cr * sp * sy - sr * cp * cy, -cr * sp * cy - sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)
}

/// From Unreal's axes to ours: Y and Z change places, which also turns its
/// left-handed world into a right-handed one.
fn ours(p: Vec3, q: Quat) -> (Vec3, Quat) {
    (Vec3::new(p.x, p.z, p.y), Quat::from_xyzw(-q.x, -q.z, -q.y, q.w).normalize())
}

/// What a person's joint hangs from, nearest first; the first one the file
/// has is taken. `None` for joints that carry nothing we need.
fn parent(name: &str) -> Option<Vec<String>> {
    let (part, side) = match name.strip_suffix("_l").map(|p| (p, "_l")).or(name.strip_suffix("_r").map(|p| (p, "_r"))) {
        Some((p, s)) => (p, s),
        None => (name, ""),
    };
    let s = |v: &[&str]| Some(v.iter().map(|n| (*n).to_string()).collect::<Vec<_>>());
    let same = |n: &str| Some(vec![format!("{n}{side}")]);
    match part {
        "root" => s(&[]),
        "pelvis" => s(&["root"]),
        "spine_01" => s(&["pelvis"]),
        "spine_02" => s(&["spine_01"]),
        "spine_03" => s(&["spine_02"]),
        "spine_04" => s(&["spine_03"]),
        "spine_05" => s(&["spine_04"]),
        "neck_01" | "clavicle" => s(&["spine_05", "spine_04", "spine_03"]),
        "neck_02" => s(&["neck_01"]),
        "head" => s(&["neck_02", "neck_01"]),
        "upperarm" => same("clavicle"),
        "lowerarm" => same("upperarm"),
        "hand" => same("lowerarm"),
        "middle_metacarpal" => same("hand"),
        "middle_01" => Some(vec![format!("middle_metacarpal{side}"), format!("hand{side}")]),
        "thigh" => s(&["pelvis"]),
        "calf" => same("thigh"),
        "foot" => Some(vec![format!("calf{side}"), format!("leg_stretch{side}")]),
        "ball" => same("foot"),
        _ => horse(part, side),
    }
}

/// What a horse's joint hangs on, by the names Auto-Rig Pro gives them. Its
/// front legs are copies ("dupli") of hind ones, hung on the chest.
fn horse(part: &str, side: &str) -> Option<Vec<String>> {
    let s = |n: &str| Some(vec![n.to_string()]);
    let (leg, front) = part.strip_suffix("_dupli_001").map_or((part, ""), |l| (l, "_dupli_001"));
    match leg {
        "root_x" => s("root"),
        "spine_01_x" | "c_tail_00_x" => s("root_x"),
        "spine_02_x" => s("spine_01_x"),
        "spine_03_x" => s("spine_02_x"),
        "c_subneck_1_x" => s("spine_03_x"),
        "c_subneck_2_x" => s("c_subneck_1_x"),
        "c_subneck_3_x" => s("c_subneck_2_x"),
        "neck_x" => s("c_subneck_3_x"),
        "head_x" => s("neck_x"),
        "c_tail_02_x" => s("c_tail_01_x"),
        "c_tail_01_x" => s("c_tail_00_x"),
        "c_thigh_b" => s(if front.is_empty() { "root_x" } else { "spine_03_x" }),
        "thigh_stretch" => s(&format!("c_thigh_b{front}{side}")),
        "leg_stretch" => s(&format!("thigh_stretch{front}{side}")),
        "foot" if !front.is_empty() => s(&format!("leg_stretch{front}{side}")),
        "toes_01" => s(&format!("foot{front}{side}")),
        _ => None,
    }
}

/// Keys written in one block: the size of one, how many, then the numbers.
/// `n` numbers each, small or large ones.
fn block(r: &mut Bytes, n: usize) -> Res<Vec<Vec<f32>>> {
    let (size, count) = (r.count()?, r.count()?);
    if count > 0 && size != 4 * n && size != 8 * n {
        return Err("has keys of an unknown size".into());
    }
    let raw = r.take(size * count)?;
    Ok(if size == 8 * n {
        raw.as_chunks::<8>().0.chunks_exact(n).map(|c| c.iter().map(|x| f64::from_le_bytes(*x) as f32).collect()).collect()
    } else {
        raw.as_chunks::<4>().0.chunks_exact(n).map(|c| c.iter().map(|x| f32::from_le_bytes(*x)).collect()).collect()
    })
}

fn keys(r: &mut Bytes) -> Res<Option<Motion>> {
    let p = block(r, 3)?.iter().map(|v| Vec3::new(v[0], v[1], v[2])).collect::<Vec<_>>();
    let q = block(r, 4)?.iter().map(|v| Quat::from_xyzw(v[0], v[1], v[2], v[3]).normalize()).collect::<Vec<_>>();
    block(r, 3)?;
    Ok((!p.is_empty() && !q.is_empty()).then_some(Motion::Keys(p, q)))
}

/// The same keys as properties with names.
fn named<'a>(p: &Package<'a>, r: &mut Bytes<'a>) -> Res<Option<Motion>> {
    let (mut pos, mut rot) = (vec![], vec![]);
    p.each(r, |t, mut r| {
        let n = match t.name.as_str() {
            "PosKeys" => 3,
            "RotKeys" => 4,
            _ => return Ok(()),
        };
        let count = r.count()?;
        if count == 0 {
            return Ok(());
        }
        let small = p.tag(&mut r)?.is_none_or(|t| t.size as usize == 4 * n * count);
        for _ in 0..count {
            let mut v = [0.0f32; 4];
            for v in &mut v[..n] {
                *v = if small { r.f32()? } else { f64::from_bits(r.i64()? as u64) as f32 };
            }
            if n == 3 { pos.push(Vec3::new(v[0], v[1], v[2])) } else { rot.push(Quat::from_array(v).normalize()) }
        }
        Ok(())
    })?;
    Ok((!pos.is_empty() && !rot.is_empty()).then_some(Motion::Keys(pos, rot)))
}

type Joints = HashMap<String, Motion>;

/// From 5.1 on: curves of a control rig, one set per joint.
fn rig<'a>(p: &Package<'a>, mut r: Bytes<'a>) -> Res<(Joints, f32)> {
    let (mut out, mut end) = (Joints::new(), 0.0f32);
    p.each(&mut r, |t, mut r| {
        if t.name != "TransformParameterNamesAndCurves" {
            return Ok(());
        }
        let n = r.count()?;
        if p.five < 1012 && n > 0 {
            p.tag(&mut r)?;
        }
        for _ in 0..n {
            let mut name = String::new();
            let mut sets: [[Curve; 3]; 2] = Default::default();
            p.each(&mut r, |t, mut r| {
                match t.name.as_str() {
                    "ParameterName" => name = p.name(&mut r)?,
                    "Translation" | "Rotation" if t.which < 3 => {
                        let c = channel(&mut r)?;
                        end = end.max(c.times.last().copied().unwrap_or(0.0));
                        sets[usize::from(t.name == "Rotation")][t.which] = c;
                    }
                    _ => {}
                }
                Ok(())
            })?;
            let [place, turn] = sets;
            out.insert(name.trim_end_matches("_CONTROL").to_lowercase(), Motion::Curves(place, turn));
        }
        Ok(())
    })?;
    Ok((out, end))
}

fn channel(r: &mut Bytes) -> Res<Curve> {
    r.take(2)?;
    r.i32()?;
    let ticks = (0..r.count()?).map(|_| r.i32()).collect::<Res<Vec<_>>>()?;
    let size = r.count()?;
    let n = r.count()?;
    if n != ticks.len() || (n > 0 && size < 4) {
        return Err("has curves of an unknown form".into());
    }
    let values = (0..n).map(|_| Ok(Bytes { b: r.take(size)?, at: 0 }.f32()?)).collect::<Res<Vec<_>>>()?;
    let still = r.f32()?;
    r.i32()?;
    let (up, down) = (r.i32()?.max(1) as f32, r.i32()?.max(1) as f32);
    Ok(Curve { times: ticks.iter().map(|t| *t as f32 * down / up).collect(), values, still })
}

/// Unreal 5.0: a list of joints with their keys.
fn model<'a>(p: &Package<'a>, mut r: Bytes<'a>) -> Res<(Joints, f32)> {
    let (mut out, mut long) = (Joints::new(), 0.0);
    p.each(&mut r, |t, mut r| {
        match t.name.as_str() {
            "PlayLength" => long = r.f32()?,
            "BoneAnimationTracks" => {
                let n = r.count()?;
                if p.five < 1012 && n > 0 {
                    p.tag(&mut r)?;
                }
                for _ in 0..n {
                    let (mut name, mut motion) = (String::new(), None);
                    p.each(&mut r, |t, mut r| {
                        match t.name.as_str() {
                            "Name" => name = p.name(&mut r)?,
                            // Early files name each list; later ones pack them.
                            "InternalTrackData" if ![12, 24].contains(&r.clone().i32()?) => motion = named(p, &mut r)?,
                            "InternalTrackData" => motion = keys(&mut r)?,
                            _ => {}
                        }
                        Ok(())
                    })?;
                    if let Some(m) = motion {
                        out.insert(name.to_lowercase(), m);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    })?;
    Ok((out, long))
}

/// Up to Unreal 4: keys behind the sequence's properties, names among them.
fn raw<'a>(p: &Package<'a>, mut r: Bytes<'a>) -> Res<(Joints, f32)> {
    let (mut names, mut long) = (vec![], 0.0);
    p.each(&mut r, |t, mut r| {
        match t.name.as_str() {
            "SequenceLength" => long = r.f32()?,
            "AnimationTrackNames" => names = (0..r.count()?).map(|_| p.name(&mut r)).collect::<Res<_>>()?,
            _ => {}
        }
        Ok(())
    })?;
    // Up to two marks of 16 bytes come first, the object's and its skeleton's;
    // the keys begin where there is one set for each name.
    r.i32()?;
    let begin = (0..3).find_map(|marks| {
        let mut r = r.clone();
        r.take(16 * marks).ok()?;
        let stripped = r.u8().ok()? & 1 != 0;
        r.u8().ok()?;
        (!stripped && r.count().ok()? == names.len()).then_some(r)
    });
    let mut r = begin.ok_or("keeps no keys for the editor")?;
    let mut out = Joints::new();
    for name in names {
        if let Some(m) = keys(&mut r)? {
            out.insert(name.to_lowercase(), m);
        }
    }
    Ok((out, long))
}

/// A skeleton's joints, parents first: name, parent, and how it stands.
type Bones = Vec<(String, Option<usize>, Vec3, Quat)>;

fn bones(p: &Package) -> Option<Bones> {
    let mut r = p.object("Skeleton")?;
    p.each(&mut r, |_, _| Ok(())).ok()?;
    let start = r.at;
    // A mark or two may stand between the properties and the joints, and the
    // editor adds a second name to each: what reads as a tree is right.
    (0..=5).flat_map(|k| [(k * 4, true), (k * 4, false)]).find_map(|(skip, second)| {
        let mut r = Bytes { b: p.b, at: start + skip };
        let n = r.count().ok().filter(|n| (3..5000).contains(n))?;
        let mut tree = vec![];
        for i in 0..n {
            let name = p.name(&mut r).ok()?.to_lowercase();
            let up = r.i32().ok()?;
            if (up < 0) != (i == 0) || up >= i as i32 {
                return None;
            }
            if second {
                r.text().ok()?;
            }
            tree.push((name, usize::try_from(up).ok()));
        }
        if r.count().ok()? != n {
            return None;
        }
        let wide = p.five >= 1004;
        let mut number = || -> Res<f32> { Ok(if wide { f64::from_bits(r.i64()? as u64) as f32 } else { r.f32()? }) };
        tree.into_iter()
            .map(|(name, up)| {
                let mut v = [0.0; 10];
                for v in &mut v {
                    *v = number().ok()?;
                }
                let q = Quat::from_xyzw(v[0], v[1], v[2], v[3]);
                let at = Vec3::new(v[4], v[5], v[6]);
                ((q.length() - 1.0).abs() < 0.01 && at.is_finite()).then_some((name, up, at, q))
            })
            .collect()
    })
}

/// The skeleton near a move that knows most of its joints.
fn near(path: &Path, joints: &Joints) -> Option<Bones> {
    let here = path.parent()?;
    let beside = here.parent()?;
    let folders = std::iter::once(here.to_path_buf()).chain(std::fs::read_dir(beside).ok()?.flatten().map(|e| e.path()).filter(|p| p.is_dir()));
    let mut found: Vec<Bones> = vec![];
    for f in folders.flat_map(|d| std::fs::read_dir(d).into_iter().flatten().flatten()).map(|e| e.path()) {
        let name = stem(&f).to_lowercase();
        if name.contains("skeleton") && f.extension().is_some_and(|x| x == "uasset") {
            let Ok(bytes) = std::fs::read(&f) else { continue };
            found.extend(Package::open(&bytes).ok().and_then(|p| bones(&p)));
        }
    }
    let knows = |b: &Bones| b.iter().filter(|b| joints.contains_key(&b.0)).count();
    found.into_iter().max_by_key(knows).filter(|b| 2 * knows(b) > joints.len())
}

pub fn read(path: &Path) -> Res<Vec<Take>> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let p = Package::open(&bytes)?;
    let Some(sequence) = p.object("AnimSequence") else { return Ok(vec![]) };
    // A move on top of another one is no pose by itself.
    let mut on_top = false;
    p.each(&mut sequence.clone(), |t, mut r| {
        if t.name == "AdditiveAnimType" && t.of != "None" {
            on_top = if t.size == 8 { !p.name(&mut r)?.ends_with("AAT_None") } else { r.u8()? != 0 };
        }
        Ok(())
    })?;
    if on_top {
        return Err("only adds to another move".into());
    }
    let (joints, long) = if let Some(r) = p.object("MovieSceneControlRigParameterSection") {
        rig(&p, r)?
    } else if let Some(r) = p.object("AnimDataModel") {
        model(&p, r)?
    } else {
        raw(&p, sequence)?
    };
    // Parents before children.
    let mut names: Vec<String> = vec![];
    let mut parents = vec![];
    let mut left: Vec<&String> = joints.keys().filter(|n| parent(n).is_some()).collect();
    left.sort();
    while !left.is_empty() {
        let before = left.len();
        left.retain(|n| {
            let up = parent(n).unwrap_or_default().into_iter().find(|u| joints.contains_key(u));
            let at = up.as_ref().map(|u| names.iter().position(|x| x == u));
            if at == Some(None) {
                return true;
            }
            names.push((*n).clone());
            parents.push(at.flatten());
            false
        });
        if left.len() == before {
            return Err("its joints go round in a circle".into());
        }
    }
    let mut still = HashMap::new();
    if names.len() < 15 {
        let tree = near(path, &joints).ok_or("is no person, and its skeleton is not beside it")?;
        names = tree.iter().map(|b| b.0.clone()).collect();
        parents = tree.iter().map(|b| b.1).collect();
        still = tree.into_iter().map(|b| (b.0, (b.2, b.3))).collect();
    }
    if !(0.1..=600.0).contains(&long) {
        return Ok(vec![]);
    }
    let n = (long * FPS).round() as usize + 1;
    let mut frames = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / FPS;
        let mut world: Vec<(Mat4, Quat)> = Vec::with_capacity(names.len());
        for (j, up) in names.iter().zip(&parents) {
            let (at, q) = joints.get(j).map_or_else(|| still[j], |m| m.at(t, long));
            let (at, q) = ours(at, q);
            let m = Mat4::from_rotation_translation(q, at);
            world.push(up.map_or((m, q), |u: usize| (world[u].0 * m, (world[u].1 * q).normalize())));
        }
        frames.push(Globals { pos: world.iter().map(|w| w.0.w_axis.truncate()).collect(), rot: world.iter().map(|w| w.1).collect() });
    }
    if frames.iter().any(|f| f.pos.iter().any(|p| !p.is_finite())) {
        return Err("has places that are not numbers".into());
    }
    Ok(vec![Take { file: path.into(), name: stem(path), joints: names, parents, frames, rest: None, skin_joints: None }])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turns_keep_their_meaning_in_our_axes() {
        // Unreal: yaw 90 takes ahead (X) to the right (Y); a positive pitch
        // lifts the nose; a positive roll drops the right side.
        for (angles, from, to) in [([0.0, 0.0, 90.0], Vec3::X, Vec3::Y), ([0.0, 90.0, 0.0], Vec3::X, Vec3::Z), ([90.0, 0.0, 0.0], Vec3::Y, Vec3::NEG_Z)] {
            let q = turn(angles[0], angles[1], angles[2]);
            let (a, q) = ours(from, q);
            let (b, _) = ours(to, Quat::IDENTITY);
            assert!((q * a).distance(b) < 1e-5, "{angles:?}: {}", q * a);
        }
    }

    #[test]
    fn an_arm_hangs_from_the_highest_spine_joint() {
        assert_eq!(parent("clavicle_l").unwrap()[0], "spine_05");
        assert_eq!(parent("hand_r").unwrap(), ["lowerarm_r"]);
        assert!(parent("tail_01").is_none());
    }

    #[test]
    fn damaged_files_are_refused() {
        assert!(Package::open(&[0; 64]).is_err());
        let mut b = 0x9E2A_83C1u32.to_le_bytes().to_vec();
        b.extend((-8i32).to_le_bytes());
        b.extend([0xFF; 200]);
        assert!(Package::open(&b).is_err());
    }
}
