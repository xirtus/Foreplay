// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! FBX, as plain or binary file, version 7 and up: its joints, their moves
//! and the pose its skin was bound in. Meshes are not looked at.

use crate::read::{FPS, Take, stem};
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_motion::skeleton::Globals;
use std::collections::HashMap;
use std::path::Path;

/// FBX counts time in these.
const TICKS: f64 = 46_186_158_000.0;

#[derive(Clone, Debug)]
enum Value {
    Number(f64),
    Whole(i64),
    Text(String),
    Numbers(Vec<f64>),
    Wholes(Vec<i64>),
}

impl Value {
    fn number(&self) -> Option<f64> {
        match self {
            Self::Number(x) => Some(*x),
            Self::Whole(x) => Some(*x as f64),
            _ => None,
        }
    }

    fn whole(&self) -> Option<i64> {
        match self {
            Self::Whole(x) => Some(*x),
            Self::Number(x) => Some(*x as i64),
            _ => None,
        }
    }

    fn text(&self) -> &str {
        if let Self::Text(s) = self { s } else { "" }
    }

    fn numbers(&self) -> Vec<f64> {
        match self {
            Self::Numbers(v) => v.clone(),
            Self::Wholes(v) => v.iter().map(|x| *x as f64).collect(),
            v => v.number().into_iter().collect(),
        }
    }

    fn wholes(&self) -> Vec<i64> {
        match self {
            Self::Wholes(v) => v.clone(),
            Self::Numbers(v) => v.iter().map(|x| *x as i64).collect(),
            v => v.whole().into_iter().collect(),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Node {
    name: String,
    values: Vec<Value>,
    kids: Vec<Node>,
}

impl Node {
    fn kid(&self, name: &str) -> Option<&Node> {
        self.kids.iter().find(|k| k.name == name)
    }

    fn value(&self, i: usize) -> Option<&Value> {
        self.values.get(i)
    }

    fn text(&self, i: usize) -> &str {
        self.value(i).map_or("", Value::text)
    }

    /// An array child, however the file writes it.
    fn list(&self, name: &str) -> Option<&Value> {
        let k = self.kid(name)?;
        k.kid("a").unwrap_or(k).value(0)
    }

    /// The numbers of one entry of `Properties70`.
    fn property(&self, name: &str) -> Option<Vec<f64>> {
        let p = self.kid("Properties70")?.kids.iter().find(|p| p.text(0) == name)?;
        Some(p.values.iter().skip(4).filter_map(Value::number).collect())
    }

    fn triple(&self, name: &str, or: Vec3) -> Vec3 {
        match self.property(name).as_deref() {
            Some([x, y, z, ..]) => Vec3::new(*x as f32, *y as f32, *z as f32),
            _ => or,
        }
    }
}

// ---- the binary form --------------------------------------------------

struct Bytes<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.b.len()).ok_or("is cut short")?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn value(&mut self) -> Result<Value, String> {
        let kind = self.take(1)?[0];
        Ok(match kind {
            b'Y' => Value::Whole(i16::from_le_bytes(self.take(2)?.try_into().unwrap()).into()),
            b'C' | b'B' => Value::Whole(self.take(1)?[0].into()),
            b'I' => Value::Whole((self.u32()? as i32).into()),
            b'L' => Value::Whole(self.u64()? as i64),
            b'F' => Value::Number(f32::from_bits(self.u32()?).into()),
            b'D' => Value::Number(f64::from_bits(self.u64()?)),
            b'S' | b'R' => {
                let n = self.u32()? as usize;
                Value::Text(String::from_utf8_lossy(self.take(n)?).into_owned())
            }
            b'f' | b'd' | b'l' | b'i' | b'b' | b'c' => {
                let (n, packed, size) = (self.u32()? as usize, self.u32()?, self.u32()? as usize);
                let width = match kind { b'd' | b'l' => 8, b'f' | b'i' => 4, _ => 1 };
                let need = n.checked_mul(width).filter(|b| *b < 1 << 30).ok_or("has a list that is too long")?;
                let raw = self.take(if packed == 1 { size } else { need })?;
                let open;
                let raw = if packed == 1 {
                    open = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(raw, need).map_err(|_| "has a damaged list")?;
                    &open[..]
                } else {
                    raw
                };
                if raw.len() != need {
                    return Err("has a damaged list".into());
                }
                let four = raw.as_chunks::<4>().0.iter();
                let eight = raw.as_chunks::<8>().0.iter();
                match kind {
                    b'f' => Value::Numbers(four.map(|c| f32::from_le_bytes(*c).into()).collect()),
                    b'd' => Value::Numbers(eight.map(|c| f64::from_le_bytes(*c)).collect()),
                    b'l' => Value::Wholes(eight.map(|c| i64::from_le_bytes(*c)).collect()),
                    b'i' => Value::Wholes(four.map(|c| i32::from_le_bytes(*c).into()).collect()),
                    _ => Value::Wholes(raw.iter().map(|c| (*c).into()).collect()),
                }
            }
            _ => return Err(format!("has a value of an unknown kind ({kind})")),
        })
    }

    /// `None` at the end of a list of nodes.
    fn node(&mut self, wide: bool, deep: usize) -> Result<Option<Node>, String> {
        let mut size = || if wide { self.u64().map(|x| x as usize) } else { self.u32().map(|x| x as usize) };
        let (end, count, _) = (size()?, size()?, size()?);
        let n = self.take(1)?[0] as usize;
        if end == 0 {
            return Ok(None);
        }
        if deep > 32 || end > self.b.len() || end < self.at {
            return Err("is damaged".into());
        }
        let name = String::from_utf8_lossy(self.take(n)?).into_owned();
        // Meshes and pictures are of no use here.
        if ["Geometry", "Video", "Texture", "Material"].contains(&name.as_str()) {
            self.at = end;
            return Ok(Some(Node::default()));
        }
        let values = (0..count).map(|_| self.value()).collect::<Result<_, _>>()?;
        let mut kids = vec![];
        while self.at < end {
            match self.node(wide, deep + 1)? {
                Some(k) => kids.push(k),
                None => break,
            }
        }
        self.at = end;
        Ok(Some(Node { name, values, kids }))
    }
}

fn binary(b: &[u8]) -> Result<Node, String> {
    let mut r = Bytes { b, at: 23 };
    let version = r.u32()?;
    let mut top = Node::default();
    while r.at < b.len() {
        match r.node(version >= 7500, 0)? {
            Some(k) => top.kids.push(k),
            None => break,
        }
    }
    Ok(top)
}

// ---- the plain form ---------------------------------------------------

/// `Name: value, value {` with more of the same inside, one thing per line,
/// except that a list runs on over many.
fn plain(text: &str) -> Result<Node, String> {
    let mut stack = vec![Node::default()];
    let mut open = false;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with(';') {
            continue;
        }
        if line == "}" {
            if stack.len() < 2 {
                return Err("closes more than it opens".into());
            }
            let n = stack.pop().unwrap_or_default();
            stack.last_mut().unwrap().kids.push(n);
            open = false;
            continue;
        }
        // The rest of a list.
        let runs_on = open && !line.contains(':');
        let (name, rest) = if runs_on { ("", line) } else { line.split_once(':').ok_or("has a line without a name")? };
        let (rest, opens) = match rest.trim().strip_suffix('{') {
            Some(r) => (r.trim(), true),
            None => (rest.trim(), false),
        };
        let values = values(rest);
        if runs_on {
            let last = stack.last_mut().and_then(|n| n.kids.last_mut()).ok_or("has loose numbers")?;
            append(last, &values);
            continue;
        }
        let mut n = Node { name: name.trim().into(), values, kids: vec![] };
        if opens {
            open = false;
            stack.push(n);
        } else {
            open = true;
            if n.name == "a" {
                let v = std::mem::take(&mut n.values);
                append(&mut n, &v);
            }
            stack.last_mut().unwrap().kids.push(n);
        }
        if stack.len() > 32 {
            return Err("is nested too deep".into());
        }
    }
    if stack.len() != 1 {
        return Err("is cut short".into());
    }
    Ok(stack.pop().unwrap_or_default())
}

/// Gathers a list's numbers into one value.
fn append(n: &mut Node, more: &[Value]) {
    if n.values.first().is_none_or(|v| !matches!(v, Value::Numbers(_) | Value::Wholes(_))) {
        let whole = n.values.iter().chain(more).all(|v| matches!(v, Value::Whole(_)));
        let was = std::mem::take(&mut n.values);
        n.values.push(if whole { Value::Wholes(vec![]) } else { Value::Numbers(vec![]) });
        append(n, &was);
    }
    if more.iter().any(|v| matches!(v, Value::Number(_)))
        && let Some(Value::Wholes(w)) = n.values.first()
    {
        n.values[0] = Value::Numbers(w.iter().map(|x| *x as f64).collect());
    }
    match n.values.first_mut() {
        Some(Value::Numbers(v)) => v.extend(more.iter().filter_map(Value::number)),
        Some(Value::Wholes(v)) => v.extend(more.iter().filter_map(Value::whole)),
        _ => {}
    }
}

fn values(s: &str) -> Vec<Value> {
    let mut out = vec![];
    let mut rest = s;
    while !rest.is_empty() {
        rest = rest.trim_start_matches([',', ' ', '\t']);
        if let Some(r) = rest.strip_prefix('"') {
            let (t, r) = r.split_once('"').unwrap_or((r, ""));
            out.push(Value::Text(t.into()));
            rest = r;
        } else {
            let (t, r) = rest.split_once(',').unwrap_or((rest, ""));
            let t = t.trim();
            if let Ok(x) = t.parse::<i64>() {
                out.push(Value::Whole(x));
            } else if let Ok(x) = t.parse::<f64>() {
                out.push(Value::Number(x));
            } else if !t.is_empty() && !t.starts_with('*') {
                out.push(Value::Text(t.into()));
            }
            rest = r;
        }
    }
    out
}

// ---- joints and moves -------------------------------------------------

struct Joint {
    place: Vec3,
    turn: Vec3,
    size: Vec3,
    before: Quat,
    after: Quat,
    pivot: Vec3,
    shift: Vec3,
    order: i64,
}

/// Turns in degrees about X, Y and Z, in the order the file names.
fn euler(v: Vec3, order: i64) -> Quat {
    let (x, y, z) = (Quat::from_rotation_x(v.x.to_radians()), Quat::from_rotation_y(v.y.to_radians()), Quat::from_rotation_z(v.z.to_radians()));
    match order {
        1 => y * z * x,
        2 => x * z * y,
        3 => z * x * y,
        4 => y * x * z,
        5 => x * y * z,
        _ => z * y * x,
    }
}

impl Joint {
    fn of(n: &Node) -> Self {
        // Turns before and after only count when the file switches them on;
        // it says so whenever it has any, or leaves the switch out.
        let live = n.property("RotationActive").is_none_or(|v| v.first().is_none_or(|x| *x != 0.0));
        let extra = |name: &str| if live { euler(n.triple(name, Vec3::ZERO), 0) } else { Quat::IDENTITY };
        Self {
            place: n.triple("Lcl Translation", Vec3::ZERO),
            turn: n.triple("Lcl Rotation", Vec3::ZERO),
            size: n.triple("Lcl Scaling", Vec3::ONE),
            before: extra("PreRotation"),
            after: extra("PostRotation").inverse(),
            pivot: n.triple("RotationPivot", Vec3::ZERO),
            shift: n.triple("RotationOffset", Vec3::ZERO),
            order: if live { n.property("RotationOrder").and_then(|v| v.first().copied()).unwrap_or(0.0) as i64 } else { 0 },
        }
    }

    fn local(&self, place: Vec3, turn: Quat, size: Vec3) -> (Mat4, Quat) {
        let q = (self.before * turn * self.after).normalize();
        let at = place + self.shift + self.pivot - q * self.pivot;
        (Mat4::from_scale_rotation_translation(size, q, at), q)
    }
}

/// One number over time.
struct Curve {
    times: Vec<f32>,
    values: Vec<f32>,
}

impl Curve {
    fn at(&self, t: f32) -> f32 {
        let k = self.times.partition_point(|x| *x <= t);
        if k == 0 {
            self.values[0]
        } else if k >= self.times.len() {
            self.values[self.values.len() - 1]
        } else {
            let f = (t - self.times[k - 1]) / (self.times[k] - self.times[k - 1]).max(1e-6);
            self.values[k - 1] + (self.values[k] - self.values[k - 1]) * f
        }
    }
}

/// A joint's place, turn or size over time.
struct Track {
    joint: usize,
    what: char,
    still: Vec3,
    curves: [Option<Curve>; 3],
}

impl Track {
    fn at(&self, t: f32) -> Vec3 {
        let c = |i: usize| self.curves[i].as_ref().map_or(self.still[i], |c| c.at(t));
        Vec3::new(c(0), c(1), c(2))
    }

    /// Turns go from key to key the short way: the numbers may leap from 180
    /// to -180 between two of them.
    fn turn(&self, t: f32, order: i64) -> Quat {
        let Some(times) = self.curves.iter().flatten().map(|c| &c.times).max_by_key(|t| t.len()) else { return euler(self.still, order) };
        let k = times.partition_point(|x| *x <= t);
        if k == 0 || k >= times.len() {
            return euler(self.at(t), order);
        }
        let (a, b) = (times[k - 1], times[k]);
        if b - a > 0.12 {
            // Few keys: a person set them, and meant the numbers.
            return euler(self.at(t), order);
        }
        euler(self.at(a), order).slerp(euler(self.at(b), order), (t - a) / (b - a).max(1e-6))
    }
}

pub fn read(path: &Path) -> Result<Vec<Take>, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    takes(path, &bytes)
}

fn takes(path: &Path, bytes: &[u8]) -> Result<Vec<Take>, String> {
    let top = if bytes.starts_with(b"Kaydara FBX Binary") { binary(bytes)? } else { plain(&String::from_utf8_lossy(bytes))? };
    let objects = top.kid("Objects").ok_or("is no FBX of version 7 or later")?;
    let mut models = vec![];
    let mut index = HashMap::new();
    let mut nodes: HashMap<i64, &Node> = HashMap::new();
    for o in &objects.kids {
        let Some(id) = o.value(0).and_then(Value::whole) else { continue };
        if o.name == "Model" {
            index.insert(id, models.len());
            models.push(o);
        } else {
            nodes.insert(id, o);
        }
    }
    let links: Vec<(i64, i64, &str)> = top.kid("Connections").map_or(vec![], |c| {
        c.kids.iter().filter_map(|l| Some((l.value(1)?.whole()?, l.value(2)?.whole()?, l.text(3)))).collect()
    });
    let mut parents = vec![None; models.len()];
    for (a, b, _) in &links {
        if let (Some(a), Some(b)) = (index.get(a), index.get(b)) {
            parents[*a] = Some(*b);
        }
    }
    // Parents first.
    let mut order: Vec<usize> = (0..models.len()).filter(|i| parents[*i].is_none()).collect();
    let mut k = 0;
    while k < order.len() {
        let p = order[k];
        order.extend((0..models.len()).filter(|i| parents[*i] == Some(p)));
        k += 1;
    }
    if order.len() != models.len() {
        return Err("its joints go round in a circle".into());
    }
    // "Model::Name" in plain files, "Name\0\1Model" in binary ones.
    let name = |s: &str| s.split('\0').next().unwrap_or(s).trim_start_matches("Model::").trim_start_matches("AnimStack::").to_string();
    let names: Vec<String> = models.iter().map(|m| name(m.text(1))).collect();
    let joints: Vec<Joint> = models.iter().map(|m| Joint::of(m)).collect();
    let upright = top.kid("GlobalSettings").and_then(|g| g.property("UpAxis")).and_then(|v| v.first().copied());
    let up = if upright == Some(2.0) { Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2) } else { Quat::IDENTITY };
    let world = |local: &dyn Fn(usize) -> (Mat4, Quat)| {
        let mut w = vec![(Mat4::IDENTITY, Quat::IDENTITY); models.len()];
        for &j in &order {
            let (m, q) = local(j);
            w[j] = match parents[j] {
                Some(p) => (w[p].0 * m, (w[p].1 * q).normalize()),
                None => (Mat4::from_quat(up) * m, up * q),
            };
        }
        w
    };

    let mut rest: Vec<Option<(Vec3, Quat)>> = vec![None; models.len()];
    for p in nodes.values().filter(|n| n.name == "Pose") {
        for k in p.kids.iter().filter(|k| k.name == "PoseNode") {
            let j = k.list("Node").and_then(Value::whole).or_else(|| k.list("Node")?.wholes().first().copied()).and_then(|id| index.get(&id));
            let m: Vec<f32> = k.list("Matrix").map_or(vec![], Value::numbers).iter().map(|x| *x as f32).collect();
            if let (Some(j), Ok(m)) = (j, <[f32; 16]>::try_from(m)) {
                let (_, q, p) = Mat4::from_cols_array(&m).to_scale_rotation_translation();
                if p.is_finite() && q.is_finite() {
                    rest[*j] = Some((p, q));
                }
            }
        }
    }
    let bound = rest.iter().flatten().count();
    if bound < 15 {
        // Without a skin, the joints as they stand when nothing moves them.
        rest = world(&|j| joints[j].local(joints[j].place, euler(joints[j].turn, joints[j].order), joints[j].size)).iter().map(|w| Some((w.0.w_axis.truncate(), w.1))).collect();
    }

    let mut out = vec![];
    let stacks: Vec<(&i64, &&Node)> = nodes.iter().filter(|(_, n)| n.name == "AnimationStack").collect();
    for (stack, node) in &stacks {
        // Layers on top only correct the first; the fullest one is the move.
        let layers = links.iter().filter(|(a, b, _)| b == *stack && nodes.get(a).is_some_and(|n| n.name == "AnimationLayer")).map(|l| l.0);
        let on = |l: i64| links.iter().filter(move |(_, b, _)| *b == l).map(|x| x.0);
        let Some(layer) = layers.max_by_key(|l| on(*l).count()) else { continue };
        let of: std::collections::HashSet<i64> = on(layer).collect();
        let mut tracks: Vec<Track> = vec![];
        let mut at: HashMap<i64, usize> = HashMap::new();
        for (a, b, how) in &links {
            let (Some(j), Some(n), true) = (index.get(b), nodes.get(a), of.contains(a)) else { continue };
            let what = match *how { "Lcl Translation" => 'T', "Lcl Rotation" => 'R', "Lcl Scaling" => 'S', _ => continue };
            let own = match what { 'T' => joints[*j].place, 'R' => joints[*j].turn, _ => joints[*j].size };
            let mut still = own;
            for (i, d) in ["d|X", "d|Y", "d|Z"].iter().enumerate() {
                if let Some(x) = n.property(d).and_then(|v| v.first().copied()) {
                    still[i] = x as f32;
                }
            }
            at.insert(*a, tracks.len());
            tracks.push(Track { joint: *j, what, still, curves: [None, None, None] });
        }
        let (mut from, mut to) = (f32::INFINITY, f32::NEG_INFINITY);
        for (a, b, how) in &links {
            let (Some(t), Some(c)) = (at.get(b), nodes.get(a)) else { continue };
            let Some(axis) = ["d|X", "d|Y", "d|Z"].iter().position(|d| d == how) else { continue };
            let times: Vec<f32> = c.list("KeyTime").map_or(vec![], Value::wholes).iter().map(|t| (*t as f64 / TICKS) as f32).collect();
            let values: Vec<f32> = c.list("KeyValueFloat").map_or(vec![], Value::numbers).iter().map(|x| *x as f32).collect();
            if times.is_empty() || times.len() != values.len() {
                continue;
            }
            if times.len() > 1 {
                (from, to) = (from.min(times[0]), to.max(times[times.len() - 1]));
            }
            tracks[*t].curves[axis] = Some(Curve { times, values });
        }
        let turning = tracks.iter().filter(|t| t.what == 'R' && t.curves.iter().flatten().any(|c| c.times.len() > 1)).count();
        let long = to - from;
        if turning < 10 || !(0.1..=600.0).contains(&long) {
            continue;
        }
        let n = (long * FPS).round() as usize + 1;
        let mut frames = Vec::with_capacity(n);
        for i in 0..n {
            let t = from + i as f32 / FPS;
            let mut now: Vec<(Vec3, Quat, Vec3)> = joints.iter().map(|j| (j.place, euler(j.turn, j.order), j.size)).collect();
            for k in &tracks {
                match k.what {
                    'T' => now[k.joint].0 = k.at(t),
                    'R' => now[k.joint].1 = k.turn(t, joints[k.joint].order),
                    _ => now[k.joint].2 = k.at(t),
                }
            }
            let w = world(&|j| joints[j].local(now[j].0, now[j].1, now[j].2));
            frames.push(Globals { pos: w.iter().map(|w| w.0.w_axis.truncate()).collect(), rot: w.iter().map(|w| w.1).collect() });
        }
        if frames.iter().any(|f| f.pos.iter().any(|p| !p.is_finite())) {
            return Err("has places that are not numbers".into());
        }
        let own = name(node.text(1));
        let told = stacks.len() > 1 && !own.is_empty() && !["take 001", "mixamo.com"].contains(&own.to_lowercase().as_str());
        out.push(Take { file: path.into(), name: if told { own } else { stem(path) }, joints: names.clone(), parents: parents.clone(), frames, rest: Some(rest.clone()), skin_joints: None });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;

    /// A chain of twelve joints in a file where Z is up; the first one turns
    /// a quarter to the left in one second.
    fn chain() -> String {
        let (mut o, mut c) = (String::new(), String::new());
        for i in 0..12 {
            let place = if i == 0 { "0,0,100" } else { "10,0,0" };
            let end = if i == 0 { 90 } else { 0 };
            write!(o, "Model: {i}, \"Model::J{i}\", \"LimbNode\" {{\nProperties70:  {{\nP: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",{place}\n}}\n}}\n\
                AnimationCurveNode: {}, \"AnimCurveNode::R\", \"\" {{\n}}\n\
                AnimationCurve: {}, \"AnimCurve::\", \"\" {{\nKeyTime: *2 {{\na: 0,46186158000\n}}\nKeyValueFloat: *2 {{\na: 0,{end}\n}}\n}}\n", 100 + i, 200 + i).unwrap();
            write!(c, "C: \"OO\",{i},{}\nC: \"OO\",{},51\nC: \"OP\",{},{i}, \"Lcl Rotation\"\nC: \"OP\",{},{}, \"d|Z\"\n", if i == 0 { 99 } else { i - 1 }, 100 + i, 100 + i, 200 + i, 100 + i).unwrap();
        }
        format!("; FBX 7.3.0 project file\nGlobalSettings:  {{\nProperties70:  {{\nP: \"UpAxis\", \"int\", \"Integer\", \"\",2\n}}\n}}\nObjects:  {{\n{o}\
            AnimationStack: 50, \"AnimStack::Turn\", \"\" {{\n}}\nAnimationLayer: 51, \"AnimLayer::Base\", \"\" {{\n}}\n}}\n\
            Connections:  {{\n{c}C: \"OO\",51,50\n}}\n")
    }

    #[test]
    fn a_plain_file_moves_and_stands_upright() {
        let t = takes(Path::new("turn.fbx"), chain().as_bytes()).unwrap();
        assert_eq!((t.len(), t[0].name.as_str(), t[0].joints.len()), (1, "turn", 12));
        assert_eq!(t[0].frames.len(), FPS as usize + 1);
        let (first, last) = (&t[0].frames[0], &t[0].frames[FPS as usize]);
        assert!(first.pos[1].distance(Vec3::new(10.0, 100.0, 0.0)) < 1e-3, "{}", first.pos[1]);
        assert!(last.pos[1].distance(Vec3::new(0.0, 100.0, -10.0)) < 1e-2, "{}", last.pos[1]);
    }

    #[test]
    fn damaged_files_are_refused() {
        let mut b = b"Kaydara FBX Binary  \0\x1a\0".to_vec();
        b.extend(7400u32.to_le_bytes());
        b.extend([0xFF; 40]);
        assert!(takes(Path::new("x.fbx"), &b).is_err());
        assert!(takes(Path::new("x.fbx"), b"; FBX 7.3.0\nObjects").is_err());
    }
}
