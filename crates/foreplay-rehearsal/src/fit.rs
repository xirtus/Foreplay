// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Puts a move from any human skeleton onto ours.
//!
//! Bones are told apart by name, so any of the usual naming habits works.
//! What a bone's own axes mean is read from the rest pose the file carries,
//! or from another file with the same habit when it carries none.

use crate::read::{FPS, Take};
use bevy_math::{Mat3, Quat, Vec3, Vec4};
use foreplay_motion::rig_instinct::{RigChannel, RigClass, RigSchema};
use foreplay_motion::skeleton::{Clip, Globals, Skeleton};
use std::collections::{HashMap, HashSet};

/// Minimum local rotation variation (degrees) across frames/clips for an extra
/// or universal bone to be treated as animated.
pub const AUX_ROT_VAR_DEG: f32 = 0.5;
/// Minimum local position variation (metres) for a bone channel to predict
/// local translation in addition to rotation.
pub const AUX_POS_VAR_M: f32 = 0.001;
/// Upper bound on auto-discovered end-effector tips for universal rigs.
pub const MAX_AUTO_TIPS: usize = 24;

/// Which joints of a file play which part. Lists run from the hips outwards.
#[derive(Clone, Debug, Default)]
pub struct Parts {
    pub hips: usize,
    pub spine: Vec<usize>,
    pub neck: Vec<usize>,
    pub head: usize,
    pub sides: [Side; 2],
}

/// Left or right limbs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Side {
    pub shoulder: Option<usize>,
    pub arm: usize,
    pub fore: usize,
    /// Forearm roll joint between `fore` and `hand` (e.g. CMU `lwrist`/`rwrist`).
    pub fore_twist: Option<usize>,
    pub hand: usize,
    /// Base of the middle finger.
    pub finger: Option<usize>,
    pub leg: usize,
    pub shin: usize,
    pub foot: usize,
    pub toe: Option<usize>,
}

const GLUED: [&str; 9] = ["shoulder", "arm_stretch", "forearm_stretch", "hand", "c_middle1", "thigh_stretch", "leg_stretch", "foot", "toes_01"];
const CMU_SIDED: [&str; 12] = ["clavicle", "humerus", "radius", "wrist", "hand", "fingers", "thumb", "hipjoint", "femur", "tibia", "foot", "toes"];

/// Side (0 left, 1 right) and the name without it, letters and digits only.
fn split(name: &str) -> (Option<usize>, String) {
    let n = name.rsplit([':', '|']).next().unwrap_or(name).to_lowercase();
    // Some loaders drop the punctuation: "mixamorigLeftArm", "handl", "neckx".
    let n = match n.strip_prefix("mixamorig") {
        Some(r) => r.trim_start_matches(|c: char| c.is_ascii_digit()).to_string(),
        None => n,
    };
    let n = n.trim_start_matches("bip01 ").trim_start_matches("bip001 ").to_string();
    let (side, rest) = if let Some(r) = n.strip_prefix("left") {
        (Some(0), r.to_string())
    } else if let Some(r) = n.strip_prefix("right") {
        (Some(1), r.to_string())
    } else if let Some(r) = ["_l", ".l", " l", "-l"].iter().find_map(|s| n.strip_suffix(s)) {
        (Some(0), r.to_string())
    } else if let Some(r) = ["_r", ".r", " r", "-r"].iter().find_map(|s| n.strip_suffix(s)) {
        (Some(1), r.to_string())
    } else if let Some(r) = ["l_", "l "].iter().find_map(|s| n.strip_prefix(s)) {
        (Some(0), r.to_string())
    } else if let Some(r) = ["r_", "r "].iter().find_map(|s| n.strip_prefix(s)) {
        (Some(1), r.to_string())
    } else if let Some((k, r)) = [(0, 'l'), (1, 'r')].iter().find_map(|(k, c)| n.strip_suffix(*c).filter(|r| GLUED.contains(r)).map(|r| (*k, r))) {
        (Some(k), r.to_string())
    } else if let Some((k, r)) = [(0, 'l'), (1, 'r')].iter().find_map(|(k, c)| n.strip_prefix(*c).filter(|r| CMU_SIDED.contains(r)).map(|r| (*k, r))) {
        (Some(k), r.to_string())
    } else if ["spine_01x", "spine_02x", "spine_03x", "neckx", "headx"].contains(&n.as_str()) {
        (None, n[..n.len() - 1].to_string())
    } else {
        (None, n.trim_end_matches(".x").to_string())
    };
    (side, rest.chars().filter(|c| c.is_ascii_alphanumeric()).collect())
}

impl Parts {
    /// `Err` says which part is missing.
    pub fn of(joints: &[String], parents: &[Option<usize>]) -> Result<Parts, String> {
        let mut by: HashMap<(Option<usize>, String), usize> = HashMap::new();
        for (i, n) in joints.iter().enumerate() {
            by.entry(split(n)).or_insert(i);
        }
        let get = |side: Option<usize>, names: &[&str]| names.iter().find_map(|n| by.get(&(side, (*n).to_string())).copied());
        let list = |names: &[&str]| -> Vec<usize> {
            let mut v: Vec<usize> = names.iter().filter_map(|n| get(None, &[n])).collect();
            v.dedup();
            v
        };
        let need = |x: Option<usize>, what: &str| x.ok_or_else(|| format!("no {what} found"));
        let mut p = Parts {
            hips: get(None, &["hips", "pelvis", "hip"]).unwrap_or(usize::MAX),
            spine: list(&["lowerback", "upperback", "spine", "spine0", "spine01", "spine1", "spine02", "spine2", "spine03", "spine3", "spine04", "spine4", "spine05", "chest", "chest2", "chest3", "chest4", "upperchest", "thorax"]),
            neck: list(&["lowerneck", "upperneck", "neck", "neck01", "neck1", "neck02", "neck2"]),
            head: 0,
            sides: Default::default(),
        };
        if p.spine.is_empty() || p.neck.is_empty() {
            return Err("no spine or neck found".into());
        }
        // Some packs leave the head out; it then follows the neck.
        p.head = get(None, &["head"]).unwrap_or(p.neck[p.neck.len() - 1]);
        for (k, s) in p.sides.iter_mut().enumerate() {
            let g = |names: &[&str]| get(Some(k), names);
            // "LeftLeg" is the shin next to an "UpLeg" and the thigh next to a "Shin".
            let thigh = g(&["upleg", "thigh", "thighstretch", "upperleg", "hip", "femur"]);
            let (leg, shin) = match thigh {
                Some(t) => (Some(t), g(&["leg", "calf", "legstretch", "lowerleg", "shin", "knee", "tibia"])),
                None => (g(&["leg"]), g(&["shin", "knee", "calf", "tibia"])),
            };
            // "LeftShoulder" is the upper arm next to a "LeftCollar" (e.g. 100STYLE / Xsens).
            let (shoulder, arm) = match g(&["arm", "upperarm", "armstretch", "uparm", "humerus"]) {
                Some(a) => (g(&["shoulder", "clavicle", "collar"]), Some(a)),
                None => match g(&["collar", "clavicle"]) {
                    Some(c) => (Some(c), g(&["shoulder"])),
                    None => (g(&["shoulder"]), None),
                },
            };
            let hand = need(g(&["hand", "wrist"]), "hand")?;
            let fore_twist = g(&["wrist"]).filter(|&w| w != hand && parents.get(hand).copied().flatten() == Some(w));
            *s = Side {
                shoulder,
                arm: need(arm, "upper arm")?,
                fore: need(g(&["forearm", "lowerarm", "forearmstretch", "elbow", "radius"]), "forearm")?,
                fore_twist,
                hand,
                finger: g(&["handmiddle1", "middle01", "cmiddle1", "middle1", "fingers"]),
                leg: need(leg, "thigh")?,
                shin: need(shin, "shin")?,
                foot: need(g(&["foot", "ankle"]), "foot")?,
                toe: g(&["toebase", "ball", "toes01", "toe", "toe0", "toes"]),
            };
        }
        if p.hips == usize::MAX {
            // Under another name, they are what both thighs hang from.
            let up = |j: usize| std::iter::successors(parents[j], |x| parents[*x]);
            let right: Vec<usize> = up(p.sides[1].leg).collect();
            p.hips = need(up(p.sides[0].leg).find(|j| right.contains(j)), "hips")?;
        }
        Ok(p)
    }
}

/// What a skeleton's bone axes mean: file axes to ours, one per part.
#[derive(Clone, Debug)]
pub struct Habit {
    hips: Quat,
    spine: Quat,
    neck: Quat,
    head: Quat,
    sides: [[Quat; 8]; 2],
}

const SHOULDER: usize = 0;
const ARM: usize = 1;
const FORE: usize = 2;
const HAND: usize = 3;
const LEG: usize = 4;
const SHIN: usize = 5;
const FOOT: usize = 6;
const TOE: usize = 7;

fn frame(left: Vec3, up: Vec3) -> Quat {
    let x = left.normalize_or_zero();
    let z = x.cross(up).normalize_or_zero();
    Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z)).normalize()
}

impl Habit {
    /// Read from a rest pose in which the person stands up straight.
    pub fn of(p: &Parts, rest: &[Option<(Vec3, Quat)>]) -> Option<Habit> {
        let at = |j: usize| rest.get(j).copied().flatten();
        let pos = |j: usize| at(j).map(|x| x.0);
        let (l, r) = (p.sides[0], p.sides[1]);
        let feet = (pos(l.foot)? + pos(r.foot)?) * 0.5;
        let up = pos(p.head)? - feet;
        let still = frame(pos(l.leg)? - pos(r.leg)?, up);
        if !still.is_finite() || up.length() < 1e-6 {
            return None;
        }
        // A rest pose stands: legs down, arms not above the head.
        let down = |a: usize, b: usize| Some((pos(b)? - pos(a)?).normalize().dot(up.normalize()));
        if down(l.leg, l.foot)? > -0.85 || down(r.leg, r.foot)? > -0.85 || down(l.arm, l.hand)? > 0.5 {
            return None;
        }
        // Our bone, turned the shortest way onto theirs.
        let onto = |have: Quat, ours: Vec3, theirs: Vec3| Quat::from_rotation_arc((have * ours).normalize(), theirs.normalize_or(have * ours)) * have;
        let free = |j: usize, want: Quat| at(j).map(|x| (x.1.inverse() * want).normalize());
        let mut sides = [[Quat::IDENTITY; 8]; 2];
        for (k, s) in [l, r].iter().enumerate() {
            let out = if k == 0 { Vec3::X } else { Vec3::NEG_X };
            let arm = onto(still, out, pos(s.fore)? - pos(s.arm)?);
            let fore = onto(arm, out, pos(s.hand)? - pos(s.fore)?);
            let hand = match s.finger.and_then(pos) {
                Some(f) => onto(fore, out, f - pos(s.hand)?),
                None => fore,
            };
            let leg = onto(still, Vec3::NEG_Y, pos(s.shin)? - pos(s.leg)?);
            let shin = onto(leg, Vec3::NEG_Y, pos(s.foot)? - pos(s.shin)?);
            // Feet are flat in both; only how far they point outwards differs.
            let foot = match s.toe.and_then(pos) {
                Some(t) => {
                    let d = still.inverse() * (t - pos(s.foot)?);
                    still * Quat::from_rotation_y(d.x.atan2(d.z))
                }
                None => still,
            };
            sides[k] = [
                match s.shoulder { Some(j) => free(j, still)?, None => Quat::IDENTITY },
                free(s.arm, arm)?,
                free(s.fore, fore)?,
                free(s.hand, hand)?,
                free(s.leg, leg)?,
                free(s.shin, shin)?,
                free(s.foot, foot)?,
                match s.toe { Some(j) => free(j, foot).unwrap_or(Quat::IDENTITY), None => Quat::IDENTITY },
            ];
        }
        Some(Habit { hips: free(p.hips, still)?, spine: free(*p.spine.last()?, still)?, neck: free(*p.neck.last()?, still)?, head: free(p.head, still)?, sides })
    }
}

impl Habit {
    /// Worked out from the moves themselves, for files without a rest pose:
    /// joints that sit on one bone give its turn, elbows and knees show which
    /// way they fold.
    pub fn guess(p: &Parts, takes: &[&Take]) -> Option<Habit> {
        #[derive(Clone, Copy, Default)]
        struct Mean(Vec4, f32);
        impl Mean {
            fn add(&mut self, have: Quat, want: Quat, w: f32) {
                let q = Vec4::from(have.inverse() * want);
                if q.is_finite() && w > 0.0 {
                    self.0 += q * w * if q.dot(self.0) < 0.0 { -1.0 } else { 1.0 };
                    self.1 += w;
                }
            }
            fn get(self) -> Option<Quat> {
                (self.1 > 0.0 && self.0.length() > 0.5 * self.1).then(|| Quat::from_vec4(self.0).normalize())
            }
        }
        let onto = |have: Quat, ours: Vec3, theirs: Vec3| Quat::from_rotation_arc((have * ours).normalize(), theirs.normalize_or(have * ours)) * have;
        // Our axes when the bone points along `d` and folds towards `to`.
        let bone = |ours: Vec3, fold: Vec3, d: Vec3, to: Vec3| {
            let to = (to - d * to.dot(d)).normalize();
            let a = Mat3::from_cols(ours, fold, ours.cross(fold));
            Quat::from_mat3(&(Mat3::from_cols(d, to, d.cross(to)) * a.transpose())).normalize()
        };
        let (mut hips, mut spine, mut neck, mut head) = (Mean::default(), Mean::default(), Mean::default(), Mean::default());
        let mut sides = [[Mean::default(); 8]; 2];
        for f in takes.iter().flat_map(|t| t.frames.iter().step_by(3)) {
            let at = |j: usize| f.pos[j];
            let (l, r) = (p.sides[0], p.sides[1]);
            let low = frame(at(l.leg) - at(r.leg), at(p.spine[0]) - (at(l.leg) + at(r.leg)) * 0.5);
            let wide = match (l.shoulder, r.shoulder) { (Some(a), Some(b)) if at(a).distance(at(b)) > 1e-4 => at(a) - at(b), _ => at(l.arm) - at(r.arm) };
            let last = *p.spine.last()?;
            let top = frame(wide, at(p.neck[0]) - at(last));
            hips.add(f.rot[p.hips], low, 1.0);
            spine.add(f.rot[last], top, 1.0);
            neck.add(f.rot[*p.neck.last()?], top, 1.0);
            head.add(f.rot[p.head], top, 1.0);
            for (k, s) in [l, r].iter().enumerate() {
                let out = if k == 0 { Vec3::X } else { Vec3::NEG_X };
                if let Some(j) = s.shoulder { sides[k][SHOULDER].add(f.rot[j], top, 1.0) }
                for (up, low, end, first, ours, fold) in [(s.arm, s.fore, s.hand, ARM, out, Vec3::Z), (s.leg, s.shin, s.foot, LEG, Vec3::NEG_Y, Vec3::NEG_Z)] {
                    let (a, b) = ((at(low) - at(up)).normalize_or_zero(), (at(end) - at(low)).normalize_or_zero());
                    let bent = a.cross(b).length();
                    if bent < 0.17 { continue }
                    sides[k][first].add(f.rot[up], bone(ours, fold, a, b), bent);
                    // The lower bone comes from the upper one by folding.
                    let below = Quat::from_rotation_arc(a, b) * bone(ours, fold, a, b);
                    sides[k][first + 1].add(f.rot[low], below, bent);
                    if first == ARM {
                        let d = s.finger.map_or(b, |x| at(x) - at(s.hand));
                        sides[k][HAND].add(f.rot[s.hand], onto(below, out, d), bent);
                    } else {
                        let d = s.toe.map_or(below * Vec3::Z, |x| at(x) - at(s.foot));
                        // A toe joint sits lower than the ankle on a flat foot.
                        let flat = onto(below, Vec3::new(0.0, -0.5, 0.86), d);
                        sides[k][FOOT].add(f.rot[s.foot], flat, bent);
                        if let Some(t) = s.toe { sides[k][TOE].add(f.rot[t], flat, bent) }
                    }
                }
            }
        }
        let mut out = [[Quat::IDENTITY; 8]; 2];
        for k in 0..2 {
            for q in 0..8 {
                out[k][q] = match (sides[k][q].get(), q) { (Some(x), _) => x, (None, SHOULDER | TOE) => Quat::IDENTITY, _ => return None };
            }
        }
        Some(Habit { hips: hips.get()?, spine: spine.get()?, neck: neck.get()?, head: head.get()?, sides: out })
    }
}

/// How the joints are named and which way their bones run, so that files made
/// by the same tool share a habit. Two rigs may use one set of names with
/// other axes.
pub fn family(take: &Take, p: &Parts) -> String {
    let n = |j: usize| take.joints[j].rsplit(':').next().unwrap_or("").to_lowercase();
    let s = &p.sides;
    let ways = if let Some(f) = take.frames.first() {
        let along = |a: usize, b: usize| {
            let (Some(&ra), Some(&pa), Some(&pb)) = (f.rot.get(a), f.pos.get(a), f.pos.get(b)) else {
                return String::new();
            };
            let d = ra.inverse() * (pb - pa);
            let k = d.abs().max_position();
            format!("{}{}", if d[k] < 0.0 { '-' } else { '+' }, ["x", "y", "z"][k])
        };
        [along(s[0].arm, s[0].fore), along(s[1].arm, s[1].fore), along(s[0].leg, s[0].shin), along(s[1].leg, s[1].shin), along(p.hips, p.neck[0])].concat()
    } else {
        String::new()
    };
    // Unreal's own files turn the other way round than what it exports.
    let from = if take.file.extension().is_some_and(|x| x.eq_ignore_ascii_case("uasset")) { "unreal " } else { "" };
    format!("{from}{} {} {} {} {ways}", n(p.hips), n(s[0].arm), n(s[0].leg), n(s[0].shin))
}

/// One move on our skeleton.
#[derive(Clone, Debug)]
pub struct Fitted {
    pub clip: Clip,
    /// Metres, on average, between where joints were in the file (at our size)
    /// and where they are now. Bones of other lengths make this a few cm.
    pub off: f32,
    /// Scale factor applied from source units to Foreplay metres.
    pub scale: f32,
}

/// Put `take` on `sk` (made by `foreplay_motion::own::skeleton`).
pub fn fit(take: &Take, p: &Parts, h: &Habit, sk: &Skeleton) -> Option<Fitted> {
    if take.frames.is_empty() {
        return None;
    }
    let j = |n: &str| sk.names.iter().position(|x| x == n).unwrap();
    let ids: [[usize; 8]; 2] = ["Left", "Right"].map(|s| ["Shoulder", "Arm", "ForeArm", "Hand", "Leg", "Shin", "Foot", "ToeBase"].map(|n| j(&format!("{s}{n}"))));
    let (hips, s1, s2, chest, n1, n2, head) = (j("Hips"), j("Spine1"), j("Spine2"), j("Chest"), j("Neck1"), j("Neck2"), j("Head"));
    let leg = |f: &Globals| (0..2).map(|k| { let s = &p.sides[k]; f.pos[s.leg].distance(f.pos[s.shin]) + f.pos[s.shin].distance(f.pos[s.foot]) }).sum::<f32>() * 0.5;
    let theirs = take.frames.iter().map(leg).sum::<f32>() / take.frames.len() as f32;
    if !theirs.is_finite() || theirs < 1e-5 {
        return None;
    }
    let scale = (sk.offsets[ids[0][SHIN]].length() + sk.offsets[ids[0][FOOT]].length()) / theirs;
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let mut clip = Clip { fps: FPS, root: vec![], rot: vec![] };
    let mut g = Globals::default();
    let (mut off, mut count) = (0.0, 0);
    for f in &take.frames {
        let mut world = vec![None; sk.len()];
        world[hips] = Some(f.rot[p.hips] * h.hips);
        // Every spine joint of theirs carries the same habit as the last one
        // up to a fixed bend, so the turn is shared out along ours.
        let (low, top) = (world[hips].unwrap(), f.rot[*p.spine.last().unwrap()] * h.spine);
        world[s1] = Some(low.slerp(top, 0.33));
        world[s2] = Some(low.slerp(top, 0.67));
        world[chest] = Some(top);
        let (neck, face) = (f.rot[*p.neck.last().unwrap()] * h.neck, f.rot[p.head] * h.head);
        world[n1] = Some(top.slerp(neck, 0.7));
        world[n2] = Some(neck.slerp(face, 0.5));
        world[head] = Some(face);
        for k in 0..2 {
            let s = &p.sides[k];
            let from = [s.shoulder, Some(s.arm), Some(s.fore), Some(s.hand), Some(s.leg), Some(s.shin), Some(s.foot), s.toe];
            for (q, src) in from.iter().enumerate() {
                world[ids[k][q]] = src.map(|x| f.rot[x] * h.sides[k][q]);
            }
        }
        // Files differ in where along a limb it twists. Ours turns the upper
        // bone so that elbows and knees only fold.
        for k in 0..2 {
            let out = if k == 0 { Vec3::X } else { Vec3::NEG_X };
            hinge(&mut world, ids[k][ARM], ids[k][FORE], out, Vec3::Z);
            // A collar bone swings; it does not roll.
            if let (Some(c), Some(q)) = (world[chest], world[ids[k][SHOULDER]]) {
                let d = c.inverse() * q;
                let roll = Quat::from_xyzw(d.x, 0.0, 0.0, d.w);
                if roll.length_squared() > 0.05 { world[ids[k][SHOULDER]] = Some(q * roll.normalize().inverse()) }
            }
            // Nor does a wrist twist: that is the forearm's work.
            // When a dedicated forearm-roll bone sits between forearm and hand
            // (e.g. CMU `lwrist`/`rwrist`), take only its roll so wrist flexion
            // is not cross-rotated into radial/ulnar deviation.
            if let (Some(fw), Some(w)) = (world[ids[k][FORE]], world[ids[k][HAND]]) {
                let src = p.sides[k].fore_twist.map_or(w, |tw| f.rot[tw] * h.sides[k][HAND]);
                let d = fw.inverse() * src;
                let twist = Quat::from_xyzw(d.x, 0.0, 0.0, d.w);
                if twist.length_squared() > 0.05 { world[ids[k][FORE]] = Some(fw * twist.normalize()) }
            }
            hinge(&mut world, ids[k][LEG], ids[k][SHIN], Vec3::NEG_Y, Vec3::NEG_Z);
        }
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        let mut full = vec![Quat::IDENTITY; sk.len()];
        for i in 0..sk.len() {
            let up = sk.parents[i].map_or(Quat::IDENTITY, |x| full[x]);
            full[i] = world[i].unwrap_or(up).normalize();
            rot[i] = (up.inverse() * full[i]).normalize();
        }
        let between = (f.pos[p.sides[0].leg] + f.pos[p.sides[1].leg]) * 0.5 * scale;
        let root = between + full[hips] * Vec3::new(0.0, 0.05, 0.0);
        sk.fk(root, &rot, &mut g);
        for k in 0..2 {
            let s = &p.sides[k];
            for (q, src) in [(ARM, s.arm), (FORE, s.fore), (HAND, s.hand), (SHIN, s.shin), (FOOT, s.foot)] {
                off += g.pos[ids[k][q]].distance(f.pos[src] * scale);
                count += 1;
            }
        }
        clip.root.push(root);
        clip.rot.push(rot);
    }
    let clip = settle(clip);
    if count == 0 {
        return None;
    }
    let off = off / count as f32;
    let ok = off.is_finite()
        && scale.is_finite()
        && clip.root.iter().all(|r| r.is_finite())
        && clip.rot.iter().all(|r| r.iter().all(|q| q.is_finite()));
    ok.then_some(Fitted { clip, off, scale })
}

/// Parent-relative local trajectory for one non-core (auxiliary) bone in a clip.
#[derive(Clone, Debug)]
pub struct AuxChannelClip {
    pub name: String,
    pub parent: String,
    pub rest_local_pos: Vec3,
    pub rest_local_rot: Quat,
    pub local_pos: Vec<Vec3>,
    pub local_rot: Vec<Quat>,
}

fn safe_norm(q: Quat) -> Quat {
    if q.length_squared() > 1e-12 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

/// Parent-relative `(local_pos, local_rot)` of joint `j` in `frame`, scaled by `scale`.
#[must_use]
pub fn local_transform(
    frame: &Globals,
    parents: &[Option<usize>],
    j: usize,
    scale: f32,
) -> (Vec3, Quat) {
    match parents.get(j).copied().flatten() {
        Some(p) => {
            let pr_inv = frame.rot[p].inverse();
            let pos = (pr_inv * (frame.pos[j] - frame.pos[p])) * scale;
            let rot = safe_norm(pr_inv * frame.rot[j]);
            (pos, rot)
        }
        None => (frame.pos[j] * scale, safe_norm(frame.rot[j])),
    }
}

/// Rest parent-relative `(local_pos, local_rot)` for joint `j`, falling back
/// to frame 0 when the source file carries no complete skin rest entry.
#[must_use]
pub fn rest_local_transform(take: &Take, j: usize, scale: f32) -> (Vec3, Quat) {
    if let Some(rest) = &take.rest {
        if let Some(Some((jp, jr))) = rest.get(j) {
            if let Some(p) = take.parents.get(j).copied().flatten() {
                if let Some(Some((pp, pr))) = rest.get(p) {
                    let pr_inv = pr.inverse();
                    let pos = (pr_inv * (*jp - *pp)) * scale;
                    let rot = safe_norm(pr_inv * *jr);
                    if pos.is_finite() && rot.is_finite() {
                        return (pos, rot);
                    }
                }
            } else {
                let pos = *jp * scale;
                let rot = safe_norm(*jr);
                if pos.is_finite() && rot.is_finite() {
                    return (pos, rot);
                }
            }
        }
    }
    if let Some(f0) = take.frames.first() {
        local_transform(f0, &take.parents, j, scale)
    } else {
        (Vec3::ZERO, Quat::IDENTITY)
    }
}

/// Returns the set of core humanoid joint indices mapped by `p`.
#[must_use]
pub fn core_indices(p: &Parts) -> HashSet<usize> {
    let mut core = HashSet::new();
    core.insert(p.hips);
    core.extend(&p.spine);
    core.extend(&p.neck);
    core.insert(p.head);
    for s in &p.sides {
        if let Some(j) = s.shoulder {
            core.insert(j);
        }
        core.insert(s.arm);
        core.insert(s.fore);
        core.insert(s.hand);
        core.insert(s.leg);
        core.insert(s.shin);
        core.insert(s.foot);
        if let Some(j) = s.toe {
            core.insert(j);
        }
    }
    core
}

fn is_descendant_of_any(j: usize, targets: &HashSet<usize>, parents: &[Option<usize>]) -> bool {
    let mut cur = parents.get(j).copied().flatten();
    let mut steps = 0;
    while let Some(p) = cur {
        if targets.contains(&p) {
            return true;
        }
        steps += 1;
        if steps > parents.len() {
            return false;
        }
        cur = parents.get(p).copied().flatten();
    }
    false
}

/// Extracts parent-relative trajectories for every non-core bone descending from
/// a mapped humanoid bone (never dropping anatomy, pelvic, chest, finger, jaw,
/// eye, tail, wing, or wiggle bones), plus any bones explicitly listed in `force_bones`.
///
/// Filtering by motion variance happens across the full clip set in `pack.rs`
/// so bones that differ across clips (even if steady inside one clip) are kept.
#[must_use]
pub fn extract_aux_tracks(
    take: &Take,
    p: &Parts,
    scale: f32,
    force_bones: &[String],
) -> Vec<AuxChannelClip> {
    let core = core_indices(p);
    let skin_set: Option<HashSet<usize>> = take
        .skin_joints
        .as_ref()
        .map(|v| v.iter().copied().collect());
    let forced_lc: HashSet<String> = force_bones
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let mut out = Vec::new();
    for j in 0..take.joints.len() {
        let name = take.joints[j].trim();
        if name.is_empty() {
            continue;
        }
        let is_forced = forced_lc.contains(&name.to_ascii_lowercase());
        if core.contains(&j) && !is_forced {
            continue;
        }
        if !is_forced {
            if let Some(ref skin) = skin_set {
                if !skin.contains(&j) {
                    continue;
                }
            }
            if !is_descendant_of_any(j, &core, &take.parents) {
                continue;
            }
        }
        let Some(parent_idx) = take.parents.get(j).copied().flatten() else {
            if !is_forced {
                continue;
            }
            continue;
        };
        let parent_name = take.joints[parent_idx].trim().to_string();
        let (rest_local_pos, rest_local_rot) = rest_local_transform(take, j, scale);
        let mut local_pos = Vec::with_capacity(take.frames.len());
        let mut local_rot = Vec::with_capacity(take.frames.len());
        let mut valid = true;
        for f in &take.frames {
            let (lp, lr) = local_transform(f, &take.parents, j, scale);
            if !lp.is_finite() || !lr.is_finite() {
                valid = false;
                break;
            }
            local_pos.push(lp);
            local_rot.push(lr);
        }
        if !valid || local_rot.is_empty() {
            continue;
        }
        out.push(AuxChannelClip {
            name: name.to_string(),
            parent: parent_name,
            rest_local_pos,
            rest_local_rot,
            local_pos,
            local_rot,
        });
    }
    out
}

/// Auto-discovered universal skeleton schema plus index mapping into the source take.
#[derive(Clone, Debug)]
pub struct UniversalSpec {
    pub schema: RigSchema,
    pub root_idx: usize,
    pub tip_indices: Vec<usize>,
    pub channel_indices: Vec<usize>,
}

fn collect_subtree(root: usize, allowed: &HashSet<usize>, parents: &[Option<usize>]) -> Vec<usize> {
    let mut children: HashMap<usize, Vec<usize>> = HashMap::new();
    for &j in allowed {
        if let Some(p) = parents.get(j).copied().flatten() {
            if allowed.contains(&p) {
                children.entry(p).or_default().push(j);
            }
        }
    }
    let mut order = Vec::new();
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        order.push(node);
        if let Some(cs) = children.get(&node) {
            for &c in cs.iter().rev() {
                stack.push(c);
            }
        }
    }
    order
}

/// Classifies a non-humanoid skeleton into its strict OSC/MIDI [`RigClass`] bus.
#[must_use]
pub fn classify_universal_rig_class(
    first: &Take,
    root_idx: usize,
    tip_indices: &[usize],
) -> RigClass {
    let lc: Vec<String> = first.joints.iter().map(|j| j.to_ascii_lowercase()).collect();
    let has = |tokens: &[&str]| lc.iter().any(|n| tokens.iter().any(|t| n.contains(t)));
    let leg_tips = tip_indices
        .iter()
        .filter(|&&i| {
            let n = &lc[i];
            n.contains("leg")
                || n.contains("hoof")
                || n.contains("paw")
                || n.contains("foot")
                || n.contains("claw")
                || n.contains("tars")
        })
        .count();

    if has(&["spider", "arach", "thorax", "abdomen", "chelic", "pedipalp"])
        || leg_tips >= 7
        || tip_indices.len() >= 8
    {
        return RigClass::Arachnid;
    }
    if has(&["wing"]) && (has(&["bird", "avian", "beak", "feather"]) || tip_indices.len() <= 6) {
        return RigClass::Avian;
    }
    if has(&[
        "hoof", "paw", "horse", "quad", "dog", "cat", "wolf", "deer", "bear", "muzzle", "snout",
        "equine", "canine", "feline",
    ]) || leg_tips == 4
        || ((4..=6).contains(&tip_indices.len()) && has(&["pelvis", "spine", "neck", "tail"]))
    {
        return RigClass::Quadruped;
    }
    RigClass::Custom(first.joints[root_idx].trim().to_string())
}

/// Discovers `(root, leaf end-effector tips, animated channels, rest scale)`
/// directly from any articulated skeleton (horse, quadruped, 8-legged spider,
/// dragon, winged creature, etc.).
pub fn discover_universal_schema(
    takes: &[&Take],
    tips_override: &[String],
) -> Result<UniversalSpec, String> {
    let first = takes.first().ok_or("no takes provided for universal rig discovery")?;
    let n = first.joints.len();
    if n < 2 {
        return Err("skeleton has fewer than 2 joints".into());
    }
    let allowed: HashSet<usize> = match &first.skin_joints {
        Some(list) if list.len() >= 2 => list.iter().copied().filter(|&i| i < n).collect(),
        _ => (0..n).collect(),
    };

    // Find roots within allowed set and pick the one owning the largest subtree.
    let mut roots: Vec<usize> = allowed
        .iter()
        .copied()
        .filter(|&j| match first.parents.get(j).copied().flatten() {
            None => true,
            Some(p) => !allowed.contains(&p),
        })
        .collect();
    roots.sort_unstable();
    let mut root_idx = roots
        .into_iter()
        .max_by_key(|&r| collect_subtree(r, &allowed, &first.parents).len())
        .ok_or("no root joint found in skeleton")?;

    // Build children map within allowed.
    let mut children: HashMap<usize, Vec<usize>> = HashMap::new();
    for &j in &allowed {
        if let Some(p) = first.parents.get(j).copied().flatten() {
            if allowed.contains(&p) {
                children.entry(p).or_default().push(j);
            }
        }
    }

    // If there is no skin_joints metadata and the root is a single-child static
    // wrapper (e.g. "Armature"), step down to the real articulated root.
    if first.skin_joints.is_none() {
        while let Some(cs) = children.get(&root_idx) {
            if cs.len() != 1 {
                break;
            }
            let (r_pos0, r_rot0) = rest_local_transform(first, root_idx, 1.0);
            let mut max_rot = 0.0f32;
            let mut max_pos = 0.0f32;
            for t in takes {
                for f in &t.frames {
                    let (lp, lr) = local_transform(f, &t.parents, root_idx, 1.0);
                    max_rot = max_rot.max(lr.angle_between(r_rot0).to_degrees());
                    max_pos = max_pos.max(lp.distance(r_pos0));
                }
            }
            if max_rot >= AUX_ROT_VAR_DEG || max_pos >= AUX_POS_VAR_M {
                break;
            }
            root_idx = cs[0];
        }
    }

    let subtree = collect_subtree(root_idx, &allowed, &first.parents);
    let descendants: Vec<usize> = subtree.into_iter().filter(|&j| j != root_idx).collect();
    if descendants.is_empty() {
        return Err("root joint has no articulated descendants".into());
    }

    // Measure motion variance per descendant across all takes.
    let mut rot_var = vec![0.0f32; n];
    let mut pos_var = vec![0.0f32; n];
    let rest_locals: Vec<(Vec3, Quat)> = (0..n)
        .map(|j| rest_local_transform(first, j, 1.0))
        .collect();
    for t in takes {
        if t.joints.len() != n {
            continue;
        }
        for &j in &descendants {
            let (r0_p, r0_q) = rest_locals[j];
            for f in &t.frames {
                let (lp, lr) = local_transform(f, &t.parents, j, 1.0);
                if lp.is_finite() && lr.is_finite() {
                    rot_var[j] = rot_var[j].max(lr.angle_between(r0_q).to_degrees());
                    pos_var[j] = pos_var[j].max(lp.distance(r0_p));
                }
            }
        }
    }

    // Keep animated descendants; fall back to all descendants if static.
    let mut channel_indices: Vec<usize> = descendants
        .iter()
        .copied()
        .filter(|&j| rot_var[j] >= AUX_ROT_VAR_DEG || pos_var[j] >= AUX_POS_VAR_M)
        .collect();
    if channel_indices.is_empty() {
        channel_indices = descendants.clone();
    }

    // Discover leaf end-effector tips.
    let tip_indices: Vec<usize> = if !tips_override.is_empty() {
        let mut chosen = Vec::new();
        for name in tips_override {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                continue;
            }
            let found = first
                .joints
                .iter()
                .position(|j| j.trim() == trimmed)
                .or_else(|| {
                    first
                        .joints
                        .iter()
                        .position(|j| j.trim().eq_ignore_ascii_case(trimmed))
                });
            if let Some(idx) = found {
                if idx != root_idx && !chosen.contains(&idx) {
                    chosen.push(idx);
                }
            }
        }
        if chosen.is_empty() {
            return Err(format!(
                "none of the --tips override bones matched skeleton joints (root '{}')",
                first.joints[root_idx]
            ));
        }
        chosen
    } else {
        let mut leaves: Vec<usize> = descendants
            .iter()
            .copied()
            .filter(|&j| children.get(&j).is_none_or(|cs| cs.is_empty()))
            .collect();
        if leaves.is_empty() {
            leaves = descendants.clone();
        }
        // Compute motion magnitude of each leaf in the root's local frame.
        let mut leaf_motion: Vec<(usize, f32, f32)> = leaves
            .iter()
            .map(|&j| {
                let mut sum = Vec3::ZERO;
                let mut count = 0usize;
                let mut dist_sum = 0.0f32;
                for t in takes {
                    if t.joints.len() != n {
                        continue;
                    }
                    for f in &t.frames {
                        let rel = f.rot[root_idx].inverse() * (f.pos[j] - f.pos[root_idx]);
                        if rel.is_finite() {
                            sum += rel;
                            dist_sum += rel.length();
                            count += 1;
                        }
                    }
                }
                if count == 0 {
                    return (j, 0.0, 0.0);
                }
                let mean = sum / count as f32;
                let mean_dist = dist_sum / count as f32;
                let mut max_dev = 0.0f32;
                for t in takes {
                    if t.joints.len() != n {
                        continue;
                    }
                    for f in &t.frames {
                        let rel = f.rot[root_idx].inverse() * (f.pos[j] - f.pos[root_idx]);
                        if rel.is_finite() {
                            max_dev = max_dev.max(rel.distance(mean));
                        }
                    }
                }
                (j, max_dev, mean_dist)
            })
            .collect();
        let mut dists: Vec<f32> = leaf_motion.iter().map(|x| x.2).filter(|d| *d > 1e-4).collect();
        dists.sort_by(f32::total_cmp);
        let est_scale = dists.get(dists.len() / 2).copied().unwrap_or(1.0).max(0.01);
        let moving: Vec<(usize, f32, f32)> = leaf_motion
            .iter()
            .copied()
            .filter(|x| x.1 >= 0.005 * est_scale)
            .collect();
        if !moving.is_empty() {
            leaf_motion = moving;
        }
        if leaf_motion.len() > MAX_AUTO_TIPS {
            leaf_motion.sort_by(|a, b| b.1.total_cmp(&a.1));
            leaf_motion.truncate(MAX_AUTO_TIPS);
        }
        let mut chosen: Vec<usize> = leaf_motion.into_iter().map(|x| x.0).collect();
        chosen.sort_by(|&a, &b| {
            first.joints[a]
                .to_ascii_lowercase()
                .cmp(&first.joints[b].to_ascii_lowercase())
                .then(a.cmp(&b))
        });
        chosen
    };

    // Characteristic scale = mean distance from root to tips at frame 0 (or rest).
    let scale_m = if let Some(f0) = first.frames.first() {
        let sum: f32 = tip_indices
            .iter()
            .map(|&t| f0.pos[t].distance(f0.pos[root_idx]))
            .sum();
        (sum / tip_indices.len().max(1) as f32).max(0.01)
    } else {
        1.0
    };

    let rig_class = classify_universal_rig_class(first, root_idx, &tip_indices);
    let channels: Vec<RigChannel> = channel_indices
        .iter()
        .map(|&j| {
            let parent = first
                .parents
                .get(j)
                .copied()
                .flatten()
                .map(|p| first.joints[p].trim().to_string())
                .unwrap_or_default();
            let (rp, rq) = rest_locals[j];
            RigChannel::new(
                &rig_class,
                first.joints[j].trim().to_string(),
                parent,
                pos_var[j] >= AUX_POS_VAR_M,
                rp.to_array(),
                rq.to_array(),
            )
        })
        .collect();

    let schema = RigSchema::new(
        rig_class,
        first.joints[root_idx].trim().to_string(),
        scale_m,
        tip_indices
            .iter()
            .map(|&t| first.joints[t].trim().to_string())
            .collect(),
        channels,
    );
    if !schema.is_valid() {
        return Err("auto-discovered universal rig schema is invalid".into());
    }
    Ok(UniversalSpec {
        schema,
        root_idx,
        tip_indices,
        channel_indices,
    })
}

/// Twist the upper bone about itself so that the lower one folds towards
/// `fold`, as far as it is bent enough to tell; both point where they did.
fn hinge(world: &mut [Option<Quat>], upper: usize, lower: usize, bone: Vec3, fold: Vec3) {
    let (Some(u), Some(l)) = (world[upper], world[lower]) else { return };
    let d = u.inverse() * (l * bone);
    let side = bone.cross(fold);
    let (a, b) = (d.dot(fold), d.dot(side));
    let bent = a.hypot(b);
    let sure = ((bent - 0.12) / 0.25).clamp(0.0, 1.0);
    let sure = sure * sure * (3.0 - 2.0 * sure);
    // About `bone`, fold goes to side.
    let u2 = u * Quat::from_axis_angle(bone, b.atan2(a) * sure);
    // The lower bone keeps its own turn; only what its twist is read against
    // has changed.
    world[upper] = Some(u2);
}

/// Starts over the origin with the floor at zero.
fn settle(mut clip: Clip) -> Clip {
    let Some(&s) = clip.root.first() else {
        return clip;
    };
    for p in &mut clip.root {
        *p -= Vec3::new(s.x, 0.0, s.z);
    }
    clip
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::own;

    /// Our own walk and run dressed up as a game engine's skeleton: other
    /// names, other bone axes, twice the size, Y up, no rest pose.
    fn disguised(clip: &Clip) -> (Take, Vec<Quat>) {
        let sk = own::skeleton();
        let name = |n: &str| {
            let (s, p) = n.strip_prefix("Left").map(|p| ("_l", p)).or(n.strip_prefix("Right").map(|p| ("_r", p))).unwrap_or(("", n));
            let p = match p { "Hips" => "pelvis", "Spine1" => "spine_01", "Spine2" => "spine_02", "Chest" => "spine_03", "Neck1" => "neck_01", "Neck2" => "neck_02", "Head" => "head", "Shoulder" => "clavicle", "Arm" => "upperarm", "ForeArm" => "lowerarm", "Hand" => "hand", "Leg" => "thigh", "Shin" => "calf", "Foot" => "foot", "ToeBase" => "ball", _ => "end" };
            format!("{p}{s}")
        };
        let axes: Vec<Quat> = (0..sk.len()).map(|j| Quat::from_euler(bevy_math::EulerRot::XYZ, j as f32, 0.7 * j as f32, 1.3)).collect();
        let frames = (0..clip.len()).map(|i| {
            let mut g = Globals::default();
            sk.fk(clip.root[i], &clip.rot[i], &mut g);
            g.pos.iter_mut().for_each(|p| *p *= 2.0);
            g.rot.iter_mut().zip(&axes).for_each(|(r, a)| *r *= *a);
            g
        }).collect();
        (Take { file: "x".into(), name: "walk".into(), joints: sk.names.iter().map(|n| name(n)).collect(), parents: sk.parents.clone(), frames, rest: None, skin_joints: None }, axes)
    }

    fn worst(a: &Clip, b: &Clip) -> f32 {
        let sk = own::skeleton();
        let (mut g, mut h, mut far) = (Globals::default(), Globals::default(), 0.0f32);
        for i in 0..a.len() {
            sk.fk(Vec3::ZERO, &a.rot[i], &mut g);
            sk.fk(Vec3::ZERO, &b.rot[i], &mut h);
            for n in ["Head", "LeftForeArm", "RightHand", "LeftShin", "RightFoot"] {
                let j = sk.find(&[n]).unwrap();
                far = far.max(g.pos[j].distance(h.pos[j]));
            }
        }
        far
    }

    #[test]
    fn a_move_comes_back_from_a_strange_skeleton() {
        let sk = own::skeleton();
        let run = own::run(&own::Style::default(), 3.5);
        let (mut take, axes) = disguised(&run);
        let p = Parts::of(&take.joints, &take.parents).unwrap();
        // With a rest pose it is nearly exact; the neck is shared out anew.
        let mut g = Globals::default();
        sk.fk(Vec3::ZERO, &vec![Quat::IDENTITY; sk.len()], &mut g);
        take.rest = Some(g.pos.iter().zip(&axes).map(|(p, a)| Some((*p, *a))).collect());
        let h = Habit::of(&p, take.rest.as_ref().unwrap()).unwrap();
        let f = fit(&take, &p, &h, &sk).unwrap();
        assert!(worst(&f.clip, &run) < 0.03, "{}", worst(&f.clip, &run));
        // Without one it still finds which way elbows and knees fold.
        let h = Habit::guess(&p, &[&take]).unwrap();
        let f = fit(&take, &p, &h, &sk).unwrap();
        assert!(worst(&f.clip, &run) < 0.10, "{}", worst(&f.clip, &run));
        assert!(f.off < 0.04, "{}", f.off);
    }

    #[test]
    fn names_from_many_tools_are_understood() {
        for (n, side, part) in [("mixamorig:LeftArm", Some(0), "arm"), ("mixamorigRightHand", Some(1), "hand"), ("upperarm_l", Some(0), "upperarm"), ("thigh_stretch.r", Some(1), "thighstretch"), ("handl", Some(0), "hand"), ("spine_01x", None, "spine01"), ("neck.x", None, "neck"), ("pelvis", None, "pelvis"), ("lhumerus", Some(0), "humerus"), ("rfemur", Some(1), "femur"), ("ltibia", Some(0), "tibia"), ("rclavicle", Some(1), "clavicle"), ("ltoes", Some(0), "toes")] {
            assert_eq!(split(n), (side, part.to_string()), "{n}");
        }
        let cmu_joints: Vec<String> = [
            "root", "lhipjoint", "lfemur", "ltibia", "lfoot", "ltoes",
            "rhipjoint", "rfemur", "rtibia", "rfoot", "rtoes",
            "lowerback", "upperback", "thorax", "lowerneck", "upperneck", "head",
            "lclavicle", "lhumerus", "lradius", "lwrist", "lhand", "lfingers",
            "rclavicle", "rhumerus", "rradius", "rwrist", "rhand", "rfingers",
        ].into_iter().map(String::from).collect();
        let cmu_parents = vec![
            None, Some(0), Some(1), Some(2), Some(3), Some(4),
            Some(0), Some(6), Some(7), Some(8), Some(9),
            Some(0), Some(11), Some(12), Some(13), Some(14), Some(15),
            Some(13), Some(17), Some(18), Some(19), Some(20), Some(21),
            Some(13), Some(23), Some(24), Some(25), Some(26), Some(27),
        ];
        let p = Parts::of(&cmu_joints, &cmu_parents).unwrap();
        assert_eq!(p.hips, 0);
        assert_eq!(p.spine, vec![11, 12, 13]);
        assert_eq!(p.neck, vec![14, 15]);
        assert_eq!(p.head, 16);
        assert_eq!(p.sides[0].leg, 2);
        assert_eq!(p.sides[0].shin, 3);
        assert_eq!(p.sides[0].arm, 18);
        assert_eq!(p.sides[0].fore, 19);
        assert_eq!(p.sides[0].fore_twist, Some(20));
        assert_eq!(p.sides[0].hand, 21);
        assert_eq!(p.sides[1].fore_twist, Some(26));
        assert_eq!(p.sides[1].hand, 27);
        // 100STYLE / Xsens: Collar -> Shoulder (upper arm) -> Elbow -> Wrist, Chest..Chest4, Hip -> Knee -> Ankle -> Toe.
        let s100_joints: Vec<String> = [
            "Hips", "Chest", "Chest2", "Chest3", "Chest4", "Neck", "Head", "Head_end",
            "RightCollar", "RightShoulder", "RightElbow", "RightWrist", "RightWrist_end",
            "LeftCollar", "LeftShoulder", "LeftElbow", "LeftWrist", "LeftWrist_end",
            "RightHip", "RightKnee", "RightAnkle", "RightToe", "RightToe_end",
            "LeftHip", "LeftKnee", "LeftAnkle", "LeftToe", "LeftToe_end",
        ].into_iter().map(String::from).collect();
        let s100_parents = vec![
            None, Some(0), Some(1), Some(2), Some(3), Some(4), Some(5), Some(6),
            Some(4), Some(8), Some(9), Some(10), Some(11),
            Some(4), Some(13), Some(14), Some(15), Some(16),
            Some(0), Some(18), Some(19), Some(20), Some(21),
            Some(0), Some(23), Some(24), Some(25), Some(26),
        ];
        let p100 = Parts::of(&s100_joints, &s100_parents).unwrap();
        assert_eq!(p100.hips, 0);
        assert_eq!(p100.spine, vec![1, 2, 3, 4]);
        assert_eq!(p100.neck, vec![5]);
        assert_eq!(p100.head, 6);
        assert_eq!(p100.sides[0].shoulder, Some(13));
        assert_eq!(p100.sides[0].arm, 14);
        assert_eq!(p100.sides[0].fore, 15);
        assert_eq!(p100.sides[0].fore_twist, None);
        assert_eq!(p100.sides[0].hand, 16);
        assert_eq!(p100.sides[0].leg, 23);
        assert_eq!(p100.sides[0].shin, 24);
        assert_eq!(p100.sides[0].foot, 25);
        assert_eq!(p100.sides[0].toe, Some(26));
        assert!(Parts::of(&["tail".into()], &[None]).is_err());
    }

    #[test]
    fn forearm_roll_joint_keeps_wrist_flexion_unrotated() {
        let sk = own::skeleton();
        let mut rest_g = Globals::default();
        sk.fk(Vec3::ZERO, &vec![Quat::IDENTITY; sk.len()], &mut rest_g);
        let hand_idx = sk.names.iter().position(|n| n == "LeftHand").unwrap();
        let fore_idx = sk.names.iter().position(|n| n == "LeftForeArm").unwrap();

        let mut joints = sk.names.clone();
        let mut parents = sk.parents.clone();
        let mut pos = rest_g.pos.clone();
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        let lw_idx = joints.len();
        joints.push("lwrist".into());
        parents.push(Some(fore_idx));
        parents[hand_idx] = Some(lw_idx);
        pos.push((rest_g.pos[fore_idx] + rest_g.pos[hand_idx]) * 0.5);
        rot.push(Quat::IDENTITY);

        let rest: Vec<Option<(Vec3, Quat)>> = pos.iter().zip(&rot).map(|(&p, &r)| Some((p, r))).collect();
        // Pure forearm roll on `lwrist` (60 deg) + wrist flexion (50 deg Z) with
        // residual hand twist (30 deg X): without `fore_twist`, left-twist
        // extraction rotates the flexion into radial/ulnar deviation.
        let lw_roll = Quat::from_rotation_x(60f32.to_radians());
        let lh_local = Quat::from_rotation_z(50f32.to_radians()) * Quat::from_rotation_x(30f32.to_radians());
        rot[lw_idx] = lw_roll;
        rot[hand_idx] = lw_roll * lh_local;

        let take = Take {
            file: "cmu_wrist.glb".into(),
            name: "wrist_flex".into(),
            joints,
            parents,
            frames: vec![Globals { pos, rot }],
            rest: Some(rest),
            skin_joints: None,
        };
        let p = Parts::of(&take.joints, &take.parents).unwrap();
        assert_eq!(p.sides[0].fore_twist, Some(lw_idx));
        let h = Habit::of(&p, take.rest.as_ref().unwrap()).unwrap();
        let fitted = fit(&take, &p, &h, &sk).unwrap();
        let [fold, lean, twist] = foreplay_motion::comfort::human("LeftHand")
            .unwrap()
            .read(fitted.clip.rot[0][hand_idx]);
        assert!((fold.abs() - 50f32.to_radians()).abs() < 0.04, "fold={fold}");
        assert!(lean.abs() < 0.04, "lean={lean}");
        assert!((twist - 30f32.to_radians()).abs() < 0.04, "twist={twist}");
        let fore_roll = 2.0 * fitted.clip.rot[0][fore_idx].x.atan2(fitted.clip.rot[0][fore_idx].w);
        assert!((fore_roll - 60f32.to_radians()).abs() < 0.04, "fore_roll={fore_roll}");
    }

    #[test]
    fn empty_and_degenerate_takes_never_panic_or_produce_nan() {
        let sk = own::skeleton();
        let mut rest_g = Globals::default();
        sk.fk(Vec3::ZERO, &vec![Quat::IDENTITY; sk.len()], &mut rest_g);
        let rest: Vec<Option<(Vec3, Quat)>> = rest_g
            .pos
            .iter()
            .zip(&rest_g.rot)
            .map(|(&p, &r)| Some((p, r)))
            .collect();

        // Empty frames: family() must not OOB panic; fit() must return None (not Some(NaN)).
        let empty_take = Take {
            file: "empty.glb".into(),
            name: "empty".into(),
            joints: sk.names.clone(),
            parents: sk.parents.clone(),
            frames: vec![],
            rest: Some(rest.clone()),
            skin_joints: None,
        };
        let p = Parts::of(&empty_take.joints, &empty_take.parents).unwrap();
        let h = Habit::of(&p, empty_take.rest.as_ref().unwrap()).unwrap();
        let fam = family(&empty_take, &p);
        assert!(fam.contains("hips"), "family={fam}");
        assert!(fit(&empty_take, &p, &h, &sk).is_none());

        // Degenerate NaN positions: fit() must return None, never Some(Fitted { off: NaN, scale: NaN }).
        let mut nan_g = rest_g.clone();
        nan_g.pos[p.sides[0].leg] = Vec3::splat(f32::NAN);
        let nan_take = Take {
            file: "nan.glb".into(),
            name: "nan".into(),
            joints: sk.names.clone(),
            parents: sk.parents.clone(),
            frames: vec![nan_g],
            rest: Some(rest),
            skin_joints: None,
        };
        assert!(fit(&nan_take, &p, &h, &sk).is_none());

        // settle() on empty clip must not panic.
        let empty_clip = settle(Clip {
            fps: 30.0,
            root: vec![],
            rot: vec![],
        });
        assert!(empty_clip.is_empty());
    }
}
