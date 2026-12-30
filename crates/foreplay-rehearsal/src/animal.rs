//! Four-legged animals: finds their legs in a skeleton and measures how they
//! go, in the terms our own animals move by (`foreplay-fauna`'s `Gait`): when
//! each hoof lands, how long it stands, how the back, neck and head ride.

use crate::fit::{UniversalSpec, discover_universal_schema};
use crate::pack::{DiscoveredClip, FitStatus, ScanResult};
use crate::read::{FPS, Take};
use crate::rights::Right;
use bevy_math::{Quat, Vec3};
use foreplay_motion::rig_instinct::{RigClass, RigSchema};
use foreplay_motion::skeleton::Globals;
use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};

/// The joints that matter. Legs come left front, right front, left hind,
/// right hind; each from shoulder or hip down to the hoof.
#[derive(Clone, Debug)]
pub struct Beast {
    pub pelvis: usize,
    pub chest: usize,
    /// From the withers to the head.
    pub neck: Vec<usize>,
    pub head: usize,
    pub legs: [[usize; 5]; 4],
    /// Where the height of the hips is measured.
    pub hips: [usize; 2],
}

impl Beast {
    /// `None` when it is no animal whose joints we know.
    pub fn of(t: &Take) -> Option<Self> {
        Self::auto_rig(t).or_else(|| Self::biped(t))
    }

    fn auto_rig(t: &Take) -> Option<Self> {
        let at = |n: &str| t.joints.iter().position(|j| j.eq_ignore_ascii_case(n));
        // Auto-Rig Pro: front legs are copies of the hind ones.
        let leg = |front: &str, side: &str| -> Option<[usize; 5]> {
            let j = |n: &str| at(&format!("{n}{front}{side}"));
            Some([j("c_thigh_b")?, j("thigh_stretch")?, j("leg_stretch")?, j("foot")?, j("toes_01")?])
        };
        let f = "_dupli_001";
        let neck = ["c_subneck_1_x", "c_subneck_2_x", "c_subneck_3_x", "neck_x"].iter().filter_map(|n| at(n)).collect();
        let legs = [leg(f, "_l")?, leg(f, "_r")?, leg("", "_l")?, leg("", "_r")?];
        Some(Self { pelvis: at("root_x")?, chest: at("spine_03_x")?, neck, head: at("head_x")?, legs, hips: [legs[2][1], legs[3][1]] })
    }

    /// 3ds Max's Biped on four feet: "wolf_-l-upperarm", "Bip01 L UpperArm".
    fn biped(t: &Take) -> Option<Self> {
        let plain: Vec<String> = t.joints.iter().map(|j| j.to_lowercase().replace([' ', '_'], "-")).collect();
        let at = |n: &str| plain.iter().position(|j| j.strip_suffix(n).is_some_and(|before| before.ends_with('-')));
        let leg = |s: &str, names: [&[&str]; 5]| -> Option<[usize; 5]> {
            let mut out = [0; 5];
            for (o, any) in out.iter_mut().zip(names) {
                *o = any.iter().find_map(|n| at(&format!("{s}-{n}")))?;
            }
            Some(out)
        };
        // An elephant has no toes to move, and no link above its foot.
        let front = |s| leg(s, [&["clavicle"], &["upperarm"], &["forearm"], &["hand"], &["finger0", "hand"]]);
        let hind = |s| leg(s, [&["thigh"], &["calf"], &["horselink", "foot"], &["foot"], &["toe0", "foot"]]);
        let legs = [front("l")?, front("r")?, hind("l")?, hind("r")?];
        // On two feet it is a person.
        let first = t.frames.first()?;
        let low = |j: usize| first.pos[j].y;
        let (hand, foot, hip) = (low(legs[0][3]), low(legs[2][3]), low(legs[2][0]));
        if (hand - foot).abs() > 0.3 * (hip - foot).abs() {
            return None;
        }
        let neck = ["neck", "neck1", "neck2", "neck3"].iter().filter_map(|n| at(n)).collect();
        let chest = ["spine2", "spine1", "spine"].iter().find_map(|n| at(n))?;
        Some(Self { pelvis: at("pelvis")?, chest, neck, head: at("head")?, legs, hips: [legs[2][0], legs[3][0]] })
    }
}

/// One wave of a loop: `size`, times a stride `beats`, highest `when` (0..1).
#[derive(Clone, Copy, Debug, Default)]
pub struct Wave {
    pub size: f32,
    pub when: f32,
}

/// What a loop is made of, up to three beats a stride.
fn waves(v: &[f32]) -> [Wave; 3] {
    if v.is_empty() {
        return [Wave::default(); 3];
    }
    std::array::from_fn(|k| {
        let (mut a, mut b) = (0.0, 0.0);
        for (i, x) in v.iter().enumerate() {
            let w = TAU * (k + 1) as f32 * i as f32 / v.len() as f32;
            a += x * w.cos();
            b += x * w.sin();
        }
        let n = 2.0 / v.len() as f32;
        Wave { size: a.hypot(b) * n, when: (b.atan2(a) / TAU).rem_euclid(1.0) / (k + 1) as f32 }
    })
}

/// How an animal goes, sizes in hip heights, times in strides, angles in
/// radians. Time 0 is when the left hind foot lands.
#[derive(Clone, Debug)]
pub struct Way {
    pub seconds: f32,
    pub hip: f32,
    /// Hip heights a second.
    pub speed: f32,
    pub lands: [f32; 4],
    pub duty: [f32; 4],
    pub lift: [f32; 4],
    pub bob: [Wave; 3],
    pub pitch: [Wave; 3],
    pub arch: [Wave; 3],
    pub neck: [Wave; 3],
    pub head: [Wave; 3],
    /// How far each bone of the left front and the left hind leg leans from
    /// straight down, its lower end ahead, in radians: as the foot lands and
    /// in the middle of its stance. Papers that film limbs give these.
    pub bones: [[[f32; 2]; 4]; 2],
}

/// Measures one stride that loops. `None` if a foot never leaves the ground.
pub fn way(t: &Take, b: &Beast) -> Option<Way> {
    let n = t.frames.len().checked_sub(1).filter(|&n| n >= 1)?;
    let g = &t.frames;
    let mean = |f: &dyn Fn(usize) -> Vec3| (0..n).map(f).sum::<Vec3>() / n as f32;
    let ahead = mean(&|i| g[i].pos[b.chest] - g[i].pos[b.pelvis]);
    let ahead = Vec3::new(ahead.x, 0.0, ahead.z).try_normalize()?;
    let up = Vec3::Y;
    let floor = b.legs.iter().map(|l| (0..n).map(|i| g[i].pos[l[4]].y).fold(f32::MAX, f32::min)).sum::<f32>() / 4.0;
    let hip = mean(&|i| (g[i].pos[b.hips[0]] + g[i].pos[b.hips[1]]) * 0.5).y - floor;
    if !hip.is_finite() || hip <= 1e-6 {
        return None;
    }
    let body = |i: usize| (g[i].pos[b.pelvis] + g[i].pos[b.chest]) * 0.5;
    // Where the feet go, seen from a body that keeps its pace.
    let home = mean(&body);
    let drift = (body(n) - body(0)).dot(ahead) / n as f32;
    let foot = |l: usize, i: usize| {
        let p = g[i % n].pos[b.legs[l][4]];
        ((p - home).dot(ahead) - drift * (i % n) as f32, p.y - floor)
    };
    let mut down = [const { Vec::new() }; 4];
    let mut lift = [0.0; 4];
    let mut speed = vec![];
    for l in 0..4 {
        let low = (0..n).map(|i| foot(l, i).1).fold(f32::MAX, f32::min);
        let high = (0..n).map(|i| foot(l, i).1).fold(0.0, f32::max);
        lift[l] = (high - low) / hip;
        if lift[l] < 0.03 {
            return None;
        }
        // On the ground it goes back under the body and stays low.
        let back: Vec<f32> = (0..n).map(|i| foot(l, i).0 - foot(l, i + 1).0).collect();
        down[l] = (0..n).map(|i| foot(l, i).1 - low < 0.22 * (high - low) && back[i].max(back[(i + n - 1) % n]) > 0.0).collect();
        speed.extend((0..n).filter(|i| down[l][*i] && down[l][(*i + 1) % n]).map(|i| back[i]));
    }
    speed.sort_by(f32::total_cmp);
    let speed = speed.get(speed.len() / 2)? * FPS / hip;
    // The longest stretch on the ground is the stance.
    let stance = |d: &Vec<bool>| {
        (0..n).filter(|i| d[*i] && !d[(*i + n - 1) % n]).map(|i| (i, (0..n).take_while(|k| d[(i + k) % n]).count())).max_by_key(|x| x.1)
    };
    let stand: Vec<(usize, usize)> = down.iter().map(stance).collect::<Option<_>>()?;
    let zero = stand[2].0;
    let loops = |f: &dyn Fn(usize) -> f32| waves(&(0..n).map(|i| f((i + zero) % n)).collect::<Vec<_>>());
    let steep = |a: usize, c: usize| move |i: usize| {
        let d: Vec3 = g[i].pos[c] - g[i].pos[a];
        d.dot(up).atan2(d.dot(ahead))
    };
    // How a joint nods, in its own turn.
    let nod = |j: usize| {
        let first: Quat = g[0].rot[j];
        move |i: usize| {
            let v = (g[i].rot[j] * first.inverse()) * ahead;
            v.dot(up).atan2(v.dot(ahead))
        }
    };
    let rump = nod(b.pelvis);
    let ribs = nod(b.chest);
    Some(Way {
        seconds: n as f32 / FPS,
        hip,
        speed,
        lands: std::array::from_fn(|l| (stand[l].0 + n - zero) as f32 / n as f32 % 1.0),
        duty: std::array::from_fn(|l| stand[l].1 as f32 / n as f32),
        lift,
        bob: loops(&|i| body(i).y / hip),
        pitch: loops(&steep(b.pelvis, b.chest)),
        arch: loops(&|i| ribs(i) - rump(i)),
        neck: loops(&steep(*b.neck.first()?, b.head)),
        head: loops(&nod(b.head)),
        bones: [0, 2].map(|l| {
            std::array::from_fn(|k| {
                [0, stand[l].1 / 2].map(|later| {
                    let p = &g[(stand[l].0 + later) % n].pos;
                    let d = p[b.legs[l][k + 1]] - p[b.legs[l][k]];
                    d.dot(ahead).atan2(-d.y)
                })
            })
        }),
    })
}

/// How the upper bone of a leg goes with the hoof: its lean from where it
/// stands is `half` of the lean of the whole leg, shoulder or hip to fetlock,
/// and `up` times how much shorter the leg is than standing.
#[derive(Clone, Copy, Debug, Default)]
pub struct Share {
    pub half: f32,
    pub up: f32,
    /// What the rule leaves over, and how much there was, in radians.
    pub left: f32,
    pub all: f32,
}

/// Learns the share of the front and of the hind legs from any moves, against
/// one frame of the animal standing.
pub fn share(stand: (&Take, &Beast), moves: &[(Take, Beast)]) -> [Share; 2] {
    // Upper bone's lean, the leg's lean and its length.
    let see = |t: &Take, b: &Beast, i: usize, l: usize, ahead: Vec3| {
        let p = |k: usize| t.frames[i].pos[b.legs[l][k]];
        let lean = |d: Vec3| d.dot(ahead).atan2(-d.y);
        (lean(p(1) - p(0)), lean(p(3) - p(0)), p(3).distance(p(0)))
    };
    let ahead = |t: &Take, b: &Beast| {
        let d: Vec3 = t.frames.iter().map(|g| g.pos[b.chest] - g.pos[b.pelvis]).sum();
        Vec3::new(d.x, 0.0, d.z).normalize_or(Vec3::Z)
    };
    let still = std::array::from_fn::<_, 4, _>(|l| see(stand.0, stand.1, 0, l, ahead(stand.0, stand.1)));
    let wrap = |x: f32| (x + TAU / 2.0).rem_euclid(TAU) - TAU / 2.0;
    [0, 2].map(|first| {
        let mut rows = vec![];
        for (t, b) in moves {
            let a = ahead(t, b);
            for (i, l) in (0..t.frames.len()).flat_map(|i| [(i, first), (i, first + 1)]) {
                let (up, lean, long) = see(t, b, i, l, a);
                rows.push((wrap(up - still[l].0), wrap(lean - still[l].1), 1.0 - long / still[l].2));
            }
        }
        // Least squares for two numbers.
        let sum = |f: &dyn Fn(&(f32, f32, f32)) -> f32| rows.iter().map(f).sum::<f32>();
        let (xx, xy, yy) = (sum(&|r| r.1 * r.1), sum(&|r| r.1 * r.2), sum(&|r| r.2 * r.2));
        let (xz, yz) = (sum(&|r| r.1 * r.0), sum(&|r| r.2 * r.0));
        let det = xx * yy - xy * xy;
        if det.abs() < 1e-9 {
            return Share::default();
        }
        let (half, up) = ((xz * yy - yz * xy) / det, (yz * xx - xz * xy) / det);
        let n = rows.len() as f32;
        let left = (sum(&|r| (half * r.1 + up * r.2 - r.0).powi(2)) / n).sqrt();
        Share { half, up, left, all: (sum(&|r| r.0 * r.0) / n).sqrt() }
    })
}

/// Reads every animal move under a folder and says how the animals go.
/// Excludes `Right::Study` files from `share()` fitting while still reporting them.
pub fn study(folder: &Path, rights: &crate::rights::Rights) -> Result<(), String> {
    let mut files = vec![];
    let mut todo = vec![folder.to_path_buf()];
    while let Some(dir) = todo.pop() {
        for f in std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten() {
            let p = f.path();
            if p.is_dir() { todo.push(p) } else { files.push(p) }
        }
    }
    files.sort();
    let mut stand = None;
    let mut moves = vec![];
    let mut study_only = 0usize;
    for f in &files {
        let rel = f.strip_prefix(folder).unwrap_or(f).to_string_lossy();
        for t in crate::read::read(f).unwrap_or_default() {
            let Some(b) = Beast::of(&t) else { continue };
            let right = rights.of(&rel, &t.joints);
            let name = f.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            if let Some(w) = way(&t, &b).filter(|w| w.speed > 0.3) {
                println!("{name}: {:.2} s a stride, {:.1} hips/s, hip at {:.2} m", w.seconds, w.speed, w.hip);
                println!("  feet land {:.2?}, stand {:.2?}, lift {:.2?}", w.lands, w.duty, w.lift);
                for (what, v) in [("body", w.bob), ("pitch", w.pitch), ("back", w.arch), ("neck", w.neck), ("head", w.head)] {
                    println!("  {what:5} {}", v.map(|w| format!("{:.3} at {:.2}", w.size, w.when)).join(", "));
                }
                for (what, v) in ["front", "hind"].iter().zip(w.bones) {
                    println!("  {what} bones lean as it lands and stands: {}", v.map(|[a, b]| format!("{:.0} {:.0}", a.to_degrees(), b.to_degrees())).join(", "));
                }
                // A leap throws the whole body; the share is for going along.
                // Never fit share() on Right::Study (NC/gated) takes.
                if right == crate::rights::Right::Study {
                    study_only += 1;
                } else if w.pitch[0].size < 0.07 {
                    moves.push((t, b));
                }
            } else if stand.is_none() && right != crate::rights::Right::Study && name.to_lowercase().contains("idle") {
                stand = Some((t, b));
            }
        }
    }
    println!("{} moves along the ground, of {} files ({} study-only excluded from fit)", moves.len(), files.len(), study_only);
    let Some((t, b)) = &stand else { return Err("no idle to measure from".into()) };
    for (legs, s) in ["front", "hind"].iter().zip(share((t, b), &moves)) {
        println!("{legs} legs: upper bone takes {:.2} of the lean and {:.2} of the shortening, {:.3} rad left of {:.3}", s.half, s.up, s.left, s.all);
    }
    Ok(())
}

// ============================================================================
// Procedural `foreplay-fauna` -> `foreplay-rehearsal` Take / RigSchema Bridge
// ============================================================================

/// Procedural fauna locomotion species supported by the `FPACK02` bridge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FaunaSpeciesKind {
    /// Four-legged mammal (canine, equine, feline, cervine).
    Quadruped,
    /// Winged bipedal bird (raptor, seabird, songbird).
    Avian,
    /// Eight-legged arachnid (spider, scorpion).
    Arachnid,
}

impl FaunaSpeciesKind {
    /// Canonical isolated [`RigClass`] for this species.
    #[must_use]
    pub const fn expected_rig_class(self) -> RigClass {
        match self {
            Self::Quadruped => RigClass::Quadruped,
            Self::Avian => RigClass::Avian,
            Self::Arachnid => RigClass::Arachnid,
        }
    }
}

/// Pure-data (`MPL-2.0`) bone/joint descriptor matching `foreplay-fauna`'s
/// procedural skeleton layout so creatures convert directly into rehearsal
/// [`Take`]s and `FPACK02` [`RigSchema`]s without any GPL dependency.
#[derive(Clone, Debug, PartialEq)]
pub struct FaunaJointDesc {
    pub name: String,
    pub parent: Option<usize>,
    /// Rest local offset from parent joint in metres (`+Y` up, `+Z` forward).
    pub rest_local_pos: Vec3,
    /// Rest local orientation relative to parent joint.
    pub rest_local_rot: Quat,
}

impl FaunaJointDesc {
    #[must_use]
    pub fn new(name: impl Into<String>, parent: Option<usize>, rest_local_pos: Vec3) -> Self {
        Self {
            name: name.into(),
            parent,
            rest_local_pos,
            rest_local_rot: Quat::IDENTITY,
        }
    }
}

/// Complete procedural creature skeleton descriptor able to synthesize
/// multi-frame training [`Take`]s and discover isolated [`RigSchema`]s for
/// `foreplay-rehearsal`'s `FPACK02` multi-species pipeline.
#[derive(Clone, Debug, PartialEq)]
pub struct FaunaSkeletonDesc {
    pub label: String,
    pub species: FaunaSpeciesKind,
    pub joints: Vec<FaunaJointDesc>,
}

impl FaunaSkeletonDesc {
    /// Builds a procedural quadruped skeleton (`canine`/`equine`) scaled by
    /// `hip_height` (metres) with pelvis, spine, chest, neck, head/muzzle,
    /// tail, and four 3-segment legs (`fl`/`fr`/`hl`/`hr` -> `hoof`).
    #[must_use]
    pub fn quadruped(label: impl Into<String>, hip_height: f32) -> Self {
        let h = if hip_height.is_finite() && hip_height > 0.1 {
            hip_height
        } else {
            0.85
        };
        let mut joints = Vec::with_capacity(20);
        let mut push = |name: &str, parent: Option<usize>, pos: Vec3| -> usize {
            let idx = joints.len();
            joints.push(FaunaJointDesc::new(name, parent, pos));
            idx
        };

        let pelvis = push("pelvis", None, Vec3::new(0.0, h, -0.35 * h));
        let spine = push("spine", Some(pelvis), Vec3::new(0.0, 0.04 * h, 0.35 * h));
        let chest = push("chest", Some(spine), Vec3::new(0.0, 0.04 * h, 0.38 * h));
        let neck = push("neck", Some(chest), Vec3::new(0.0, 0.20 * h, 0.20 * h));
        let head = push("head", Some(neck), Vec3::new(0.0, 0.16 * h, 0.18 * h));
        let _muzzle = push("muzzle", Some(head), Vec3::new(0.0, -0.04 * h, 0.22 * h));

        let tail_01 = push("tail_01", Some(pelvis), Vec3::new(0.0, -0.04 * h, -0.22 * h));
        let _tail_tip = push("tail_tip", Some(tail_01), Vec3::new(0.0, -0.10 * h, -0.26 * h));

        for (prefix, parent, side_x) in [
            ("fl", chest, 0.18 * h),
            ("fr", chest, -0.18 * h),
            ("hl", pelvis, 0.18 * h),
            ("hr", pelvis, -0.18 * h),
        ] {
            let upper = push(
                &format!("{prefix}_upper"),
                Some(parent),
                Vec3::new(side_x, -0.32 * h, 0.04 * h),
            );
            let lower = push(
                &format!("{prefix}_lower"),
                Some(upper),
                Vec3::new(0.0, -0.36 * h, -0.04 * h),
            );
            let _hoof = push(
                &format!("{prefix}_hoof"),
                Some(lower),
                Vec3::new(0.0, -0.32 * h, 0.05 * h),
            );
        }

        Self {
            label: label.into(),
            species: FaunaSpeciesKind::Quadruped,
            joints,
        }
    }

    /// Builds a procedural avian skeleton (`bird`/`raptor`) scaled by
    /// `wingspan` (metres) with pelvis, chest, neck, head/beak, tail feather,
    /// paired 3-segment wings, and paired 3-segment legs.
    #[must_use]
    pub fn avian(label: impl Into<String>, wingspan: f32) -> Self {
        let s = if wingspan.is_finite() && wingspan > 0.15 {
            wingspan
        } else {
            1.4
        };
        let mut joints = Vec::with_capacity(18);
        let mut push = |name: &str, parent: Option<usize>, pos: Vec3| -> usize {
            let idx = joints.len();
            joints.push(FaunaJointDesc::new(name, parent, pos));
            idx
        };

        let pelvis = push("avian_pelvis", None, Vec3::new(0.0, 0.45 * s, 0.0));
        let chest = push("avian_chest", Some(pelvis), Vec3::new(0.0, 0.05 * s, 0.16 * s));
        let neck = push("avian_neck", Some(chest), Vec3::new(0.0, 0.09 * s, 0.12 * s));
        let head = push("avian_head", Some(neck), Vec3::new(0.0, 0.06 * s, 0.09 * s));
        let _beak = push("beak", Some(head), Vec3::new(0.0, -0.01 * s, 0.09 * s));
        let _tail = push(
            "tail_feather",
            Some(pelvis),
            Vec3::new(0.0, -0.02 * s, -0.24 * s),
        );

        for (side, sign) in [("l", 1.0f32), ("r", -1.0f32)] {
            let arm = push(
                &format!("wing_arm_{side}"),
                Some(chest),
                Vec3::new(sign * 0.16 * s, 0.03 * s, 0.02 * s),
            );
            let forearm = push(
                &format!("wing_forearm_{side}"),
                Some(arm),
                Vec3::new(sign * 0.18 * s, 0.0, -0.04 * s),
            );
            let _tip = push(
                &format!("wing_tip_{side}"),
                Some(forearm),
                Vec3::new(sign * 0.16 * s, 0.0, -0.06 * s),
            );

            let thigh = push(
                &format!("avian_thigh_{side}"),
                Some(pelvis),
                Vec3::new(sign * 0.06 * s, -0.10 * s, -0.02 * s),
            );
            let shin = push(
                &format!("avian_shin_{side}"),
                Some(thigh),
                Vec3::new(0.0, -0.14 * s, 0.03 * s),
            );
            let _claw = push(
                &format!("avian_claw_{side}"),
                Some(shin),
                Vec3::new(0.0, -0.10 * s, 0.05 * s),
            );
        }

        Self {
            label: label.into(),
            species: FaunaSpeciesKind::Avian,
            joints,
        }
    }

    /// Builds a procedural 8-legged arachnid skeleton (`spider`/`scorpion`)
    /// scaled by `leg_span` (metres) with cephalothorax, abdomen, paired
    /// pedipalps, and 8 articulated 3-segment legs (`leg_l1..4`, `leg_r1..4`).
    #[must_use]
    pub fn arachnid(label: impl Into<String>, leg_span: f32) -> Self {
        let s = if leg_span.is_finite() && leg_span > 0.05 {
            leg_span
        } else {
            0.60
        };
        let mut joints = Vec::with_capacity(28);
        let mut push = |name: &str, parent: Option<usize>, pos: Vec3| -> usize {
            let idx = joints.len();
            joints.push(FaunaJointDesc::new(name, parent, pos));
            idx
        };

        let thorax = push("spider_thorax", None, Vec3::new(0.0, 0.22 * s, 0.0));
        let _abdomen = push(
            "abdomen",
            Some(thorax),
            Vec3::new(0.0, 0.03 * s, -0.28 * s),
        );
        let _palp_l = push(
            "pedipalp_l",
            Some(thorax),
            Vec3::new(0.07 * s, -0.02 * s, 0.16 * s),
        );
        let _palp_r = push(
            "pedipalp_r",
            Some(thorax),
            Vec3::new(-0.07 * s, -0.02 * s, 0.16 * s),
        );

        let z_offsets = [0.12 * s, 0.04 * s, -0.04 * s, -0.12 * s];
        for (side, sign) in [("l", 1.0f32), ("r", -1.0f32)] {
            for (idx, &z_off) in z_offsets.iter().enumerate() {
                let leg_num = idx + 1;
                let z_fan = (1.5 - idx as f32) * 0.08 * s;
                let femur = push(
                    &format!("leg_{side}{leg_num}_femur"),
                    Some(thorax),
                    Vec3::new(sign * 0.14 * s, 0.10 * s, z_off + 0.5 * z_fan),
                );
                let tibia = push(
                    &format!("leg_{side}{leg_num}_tibia"),
                    Some(femur),
                    Vec3::new(sign * 0.18 * s, -0.12 * s, 0.5 * z_fan),
                );
                let _tarsus = push(
                    &format!("leg_{side}{leg_num}_tarsus"),
                    Some(tibia),
                    Vec3::new(sign * 0.14 * s, -0.20 * s, 0.3 * z_fan),
                );
            }
        }

        Self {
            label: label.into(),
            species: FaunaSpeciesKind::Arachnid,
            joints,
        }
    }

    /// Evaluates forward kinematics for this descriptor from root world offset
    /// and per-joint local delta rotations.
    #[must_use]
    pub fn fk(&self, root_offset: Vec3, local_rots: &[Quat]) -> Globals {
        let n = self.joints.len();
        let mut pos = vec![Vec3::ZERO; n];
        let mut rot = vec![Quat::IDENTITY; n];
        let mut resolved = vec![false; n];

        // Resolve parent-before-child even if descriptors are not strictly sorted.
        for _ in 0..n {
            let mut progress = false;
            for j in 0..n {
                if resolved[j] {
                    continue;
                }
                let desc = &self.joints[j];
                let delta = local_rots
                    .get(j)
                    .copied()
                    .filter(|q| q.is_finite())
                    .unwrap_or(Quat::IDENTITY);
                let local_q = (desc.rest_local_rot * delta).normalize();
                match desc.parent {
                    None => {
                        pos[j] = desc.rest_local_pos + root_offset;
                        rot[j] = local_q;
                        resolved[j] = true;
                        progress = true;
                    }
                    Some(p) if p < n && resolved[p] => {
                        pos[j] = pos[p] + rot[p] * desc.rest_local_pos;
                        rot[j] = (rot[p] * local_q).normalize();
                        resolved[j] = true;
                        progress = true;
                    }
                    _ => {}
                }
            }
            if !progress {
                break;
            }
        }
        Globals { pos, rot }
    }

    /// Computes rest-pose `(world_pos, world_rot)` tuples for every joint.
    #[must_use]
    pub fn rest_pose(&self) -> Vec<Option<(Vec3, Quat)>> {
        let g = self.fk(Vec3::ZERO, &[]);
        g.pos
            .into_iter()
            .zip(g.rot)
            .map(|(p, r)| Some((p, r)))
            .collect()
    }

    /// Synthesizes a smooth, finite multi-frame locomotion [`Take`] matching
    /// this creature's species gait (diagonal trot for quadrupeds, flapping
    /// flight for avians, alternating tetrapod wave for arachnids).
    pub fn synthesize_take(
        &self,
        name: impl Into<String>,
        frame_count: usize,
        seed: u64,
        stride_freq_hz: f32,
        amplitude_rad: f32,
    ) -> Result<Take, String> {
        if self.joints.len() < 2 {
            return Err("fauna skeleton must have at least 2 joints".into());
        }
        if frame_count < 2 {
            return Err("fauna take must have at least 2 frames".into());
        }
        let freq = if stride_freq_hz.is_finite() && stride_freq_hz > 0.05 {
            stride_freq_hz
        } else {
            1.6
        };
        let amp = if amplitude_rad.is_finite() && amplitude_rad > 0.01 {
            amplitude_rad.clamp(0.05, 1.1)
        } else {
            0.42
        };
        let phase_seed = ((seed % 360) as f32).to_radians();
        let n = self.joints.len();
        let mut frames = Vec::with_capacity(frame_count);
        let mut local_rots = vec![Quat::IDENTITY; n];

        for fi in 0..frame_count {
            let t = fi as f32 / FPS;
            let phase = TAU * freq * t + phase_seed;
            let root_offset = match self.species {
                FaunaSpeciesKind::Quadruped => Vec3::new(
                    0.02 * (phase).sin(),
                    0.04 * (2.0 * phase).sin(),
                    0.03 * t * freq,
                ),
                FaunaSpeciesKind::Avian => Vec3::new(
                    0.03 * (0.5 * phase).sin(),
                    0.08 * (phase).sin(),
                    0.06 * t * freq,
                ),
                FaunaSpeciesKind::Arachnid => Vec3::new(
                    0.015 * (phase).cos(),
                    0.015 * (2.0 * phase).sin(),
                    0.02 * t * freq,
                ),
            };

            for (j, desc) in self.joints.iter().enumerate() {
                let nm = desc.name.to_ascii_lowercase();
                local_rots[j] = match self.species {
                    FaunaSpeciesKind::Quadruped => {
                        if nm.starts_with("fl_") || nm.starts_with("hr_") {
                            let s = phase.sin();
                            let k = if nm.contains("lower") || nm.contains("hoof") {
                                0.75 * phase.cos()
                            } else {
                                s
                            };
                            Quat::from_rotation_x(amp * k)
                        } else if nm.starts_with("fr_") || nm.starts_with("hl_") {
                            let p2 = phase + std::f32::consts::PI;
                            let k = if nm.contains("lower") || nm.contains("hoof") {
                                0.75 * p2.cos()
                            } else {
                                p2.sin()
                            };
                            Quat::from_rotation_x(amp * k)
                        } else if nm.contains("tail") {
                            Quat::from_euler(
                                bevy_math::EulerRot::YXZ,
                                0.55 * amp * phase.sin(),
                                0.25 * amp * (2.0 * phase).cos(),
                                0.0,
                            )
                        } else if nm.contains("spine")
                            || nm.contains("chest")
                            || nm.contains("neck")
                            || nm.contains("head")
                            || nm.contains("muzzle")
                        {
                            Quat::from_euler(
                                bevy_math::EulerRot::YXZ,
                                0.22 * amp * phase.cos(),
                                0.30 * amp * (2.0 * phase).sin(),
                                0.0,
                            )
                        } else {
                            Quat::from_rotation_x(0.18 * amp * (2.0 * phase).sin())
                        }
                    }
                    FaunaSpeciesKind::Avian => {
                        if nm.contains("wing_arm") {
                            let sign = if nm.ends_with("_l") { 1.0 } else { -1.0 };
                            Quat::from_euler(
                                bevy_math::EulerRot::ZXY,
                                sign * 1.15 * amp * phase.sin(),
                                0.25 * amp * phase.cos(),
                                0.0,
                            )
                        } else if nm.contains("wing_forearm") || nm.contains("wing_tip") {
                            let sign = if nm.ends_with("_l") { 1.0 } else { -1.0 };
                            Quat::from_rotation_z(sign * 0.90 * amp * (phase - 0.55).sin())
                        } else if nm.contains("thigh") || nm.contains("shin") || nm.contains("claw")
                        {
                            let side_off = if nm.ends_with("_l") { 0.0 } else { 0.7 };
                            Quat::from_rotation_x(0.50 * amp * (phase + side_off).sin())
                        } else {
                            Quat::from_euler(
                                bevy_math::EulerRot::XYZ,
                                0.28 * amp * phase.cos(),
                                0.20 * amp * (0.5 * phase).sin(),
                                0.0,
                            )
                        }
                    }
                    FaunaSpeciesKind::Arachnid => {
                        if nm.starts_with("leg_") {
                            // Alternating tetrapod wave gait across legs 1..4 on L/R.
                            let is_left = nm.starts_with("leg_l");
                            let idx_char = nm.as_bytes().get(5).copied().unwrap_or(b'1');
                            let leg_idx = idx_char.saturating_sub(b'1') as usize;
                            let alt = if (leg_idx % 2 == 0) == is_left {
                                0.0
                            } else {
                                std::f32::consts::PI
                            };
                            let p = phase + alt + leg_idx as f32 * 0.25;
                            let sign = if is_left { 1.0 } else { -1.0 };
                            if nm.contains("femur") {
                                Quat::from_euler(
                                    bevy_math::EulerRot::YZX,
                                    0.55 * amp * p.sin(),
                                    sign * 0.45 * amp * p.cos(),
                                    0.0,
                                )
                            } else {
                                Quat::from_rotation_z(sign * 0.70 * amp * (p + 0.4).sin())
                            }
                        } else {
                            Quat::from_euler(
                                bevy_math::EulerRot::YXZ,
                                0.25 * amp * phase.sin(),
                                0.20 * amp * (2.0 * phase).cos(),
                                0.0,
                            )
                        }
                    }
                };
            }
            frames.push(self.fk(root_offset, &local_rots));
        }

        let name_str = name.into();
        let joints: Vec<String> = self.joints.iter().map(|j| j.name.clone()).collect();
        let parents: Vec<Option<usize>> = self.joints.iter().map(|j| j.parent).collect();
        let skin_joints: Vec<usize> = (0..n).collect();
        Ok(Take {
            file: PathBuf::from(format!("fauna/{}/{name_str}.glb", self.label)),
            name: name_str,
            joints,
            parents,
            frames,
            rest: Some(self.rest_pose()),
            skin_joints: Some(skin_joints),
        })
    }

    /// Synthesizes `clip_count` distinct gait variation takes ready for
    /// multi-species `FPACK02` training + holdout evaluation.
    pub fn synthesize_training_takes(
        &self,
        clip_count: usize,
        frames_per_clip: usize,
        base_seed: u64,
    ) -> Result<Vec<Take>, String> {
        let mut takes = Vec::with_capacity(clip_count);
        for i in 0..clip_count {
            let freq = 1.2 + 0.35 * (i as f32);
            let amp = 0.32 + 0.09 * ((i % 4) as f32);
            let take = self.synthesize_take(
                format!("{}_gait_{:02}", self.label, i + 1),
                frames_per_clip,
                base_seed.wrapping_add((i as u64 + 1).wrapping_mul(37)),
                freq,
                amp,
            )?;
            takes.push(take);
        }
        Ok(takes)
    }

    /// Discovers a [`UniversalSpec`] for this creature's takes and asserts that
    /// auto-classification routes it to its exact isolated [`RigClass`].
    pub fn to_universal_spec(&self, takes: &[&Take]) -> Result<UniversalSpec, String> {
        let spec = discover_universal_schema(takes, &[])?;
        let expected = self.species.expected_rig_class();
        if spec.schema.rig_class != expected {
            return Err(format!(
                "fauna '{}' classified as {:?}, expected {:?}",
                self.label, spec.schema.rig_class, expected
            ));
        }
        Ok(spec)
    }

    /// Convenience bridge returning the validated [`RigSchema`] directly.
    pub fn to_rig_schema(&self, takes: &[&Take]) -> Result<RigSchema, String> {
        self.to_universal_spec(takes).map(|s| s.schema)
    }
}

/// Packages one or more procedural [`FaunaSkeletonDesc`] species and their
/// synthesized [`Take`] sets into a multi-bus [`ScanResult`] ready to pass
/// directly into [`crate::pack::train_and_export`] (`FPACK02`).
pub fn build_multi_species_scan(
    species_takes: &[(&FaunaSkeletonDesc, Vec<Take>)],
) -> Result<ScanResult, String> {
    if species_takes.is_empty() {
        return Err("need at least one fauna species for multi-species scan".into());
    }
    let mut universal_specs = Vec::with_capacity(species_takes.len());
    let mut clips = Vec::new();
    for (desc, takes) in species_takes {
        if takes.is_empty() {
            return Err(format!("fauna species '{}' has no takes", desc.label));
        }
        let refs: Vec<&Take> = takes.iter().collect();
        let spec = desc.to_universal_spec(&refs)?;
        let gid = universal_specs.len();
        let fam = spec.schema.namespace.clone();
        for take in takes {
            clips.push(DiscoveredClip {
                folder_index: gid,
                rel_path: format!("fauna/{}/{}.glb", desc.label, take.name),
                full_path: take.file.clone(),
                group: format!("fauna/{}", desc.label),
                source_label: format!("fauna/{}", desc.label),
                name: take.name.clone(),
                joint_count: take.joints.len(),
                duration_s: take.frames.len() as f32 / FPS,
                frame_count: take.frames.len(),
                right: Right::Open,
                fit_status: FitStatus::Ready,
                fit_off_cm: 0.0,
                skeleton_family: fam.clone(),
                default_selected: true,
                row: None,
                aux_tracks: Vec::new(),
                universal_take: Some(take.clone()),
                universal_group: Some(gid),
                is_universal: true,
            });
        }
        universal_specs.push(spec);
    }

    let families = universal_specs.len();
    let rig_mode = if families > 1 {
        "multi-bus".to_string()
    } else {
        "universal".to_string()
    };
    let universal_spec = universal_specs.first().cloned();
    Ok(ScanResult {
        folders: vec![PathBuf::from("procedural-fauna")],
        clips,
        skipped_files: BTreeMap::new(),
        families,
        rig_mode,
        aux_channel_names: Vec::new(),
        universal_specs,
        universal_spec,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::{PackConfig, RigMode, train_and_export};
    use foreplay_motion::pack::{InstinctPack, PackLicense};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn waves_come_back() {
        let v: Vec<f32> = (0..30).map(|i| 0.3 * (TAU * 2.0 * (i as f32 / 30.0 - 0.1)).cos() + 1.0).collect();
        let w = waves(&v);
        assert!((w[1].size - 0.3).abs() < 1e-4 && (w[1].when - 0.1).abs() < 1e-4 && w[0].size < 1e-4);
    }

    #[test]
    fn empty_waves_and_empty_take_never_panic_or_nan() {
        let w = waves(&[]);
        assert!(w.iter().all(|x| x.size == 0.0 && x.when == 0.0));
        let empty = Take {
            file: "empty".into(),
            name: "empty".into(),
            joints: vec!["pelvis".into(), "spine".into(), "head".into()],
            parents: vec![None, Some(0), Some(1)],
            frames: vec![],
            rest: None,
            skin_joints: None,
        };
        assert!(Beast::of(&empty).is_none());
        let dummy = Beast {
            pelvis: 0,
            chest: 1,
            neck: vec![],
            head: 2,
            legs: [[0; 5]; 4],
            hips: [0, 0],
        };
        assert!(way(&empty, &dummy).is_none());
    }

    #[test]
    fn procedural_fauna_quadruped_avian_arachnid_round_trip_to_rig_schema_and_fpack02() {
        let quad = FaunaSkeletonDesc::quadruped("wolf_canine", 0.78);
        let avian = FaunaSkeletonDesc::avian("golden_eagle", 1.85);
        let arach = FaunaSkeletonDesc::arachnid("orb_spider", 0.45);

        let quad_takes = quad.synthesize_training_takes(3, 24, 101).expect("quad takes");
        let avian_takes = avian.synthesize_training_takes(3, 24, 202).expect("avian takes");
        let arach_takes = arach.synthesize_training_takes(3, 24, 303).expect("arach takes");

        // All synthesized frames must be strictly finite.
        for takes in [&quad_takes, &avian_takes, &arach_takes] {
            for t in takes {
                assert_eq!(t.frames.len(), 24);
                for g in &t.frames {
                    assert!(g.pos.iter().all(|p| p.is_finite()));
                    assert!(g.rot.iter().all(|r| r.is_finite()));
                }
            }
        }

        // Validate RigSchema discovery for every species.
        let q_refs: Vec<&Take> = quad_takes.iter().collect();
        let a_refs: Vec<&Take> = avian_takes.iter().collect();
        let s_refs: Vec<&Take> = arach_takes.iter().collect();
        let q_schema = quad.to_rig_schema(&q_refs).expect("quad schema");
        let a_schema = avian.to_rig_schema(&a_refs).expect("avian schema");
        let s_schema = arach.to_rig_schema(&s_refs).expect("arach schema");

        assert_eq!(q_schema.rig_class, RigClass::Quadruped);
        assert_eq!(q_schema.namespace, "/rig/quadruped");
        assert!(!q_schema.tips.is_empty() && !q_schema.channels.is_empty());

        assert_eq!(a_schema.rig_class, RigClass::Avian);
        assert_eq!(a_schema.namespace, "/rig/avian");
        assert!(!a_schema.tips.is_empty() && !a_schema.channels.is_empty());

        assert_eq!(s_schema.rig_class, RigClass::Arachnid);
        assert_eq!(s_schema.namespace, "/rig/arachnid");
        assert!(!s_schema.tips.is_empty() && !s_schema.channels.is_empty());

        // Round-trip directly into a multi-species FPACK02 bundle.
        let scan = build_multi_species_scan(&[
            (&quad, quad_takes),
            (&avian, avian_takes),
            (&arach, arach_takes),
        ])
        .expect("build multi-species scan");
        assert_eq!(scan.universal_specs.len(), 3);
        assert_eq!(scan.clips.len(), 9);

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let out_dir = std::env::temp_dir().join(format!(
            "fp_rehearsal_fauna_bridge_{}_{stamp}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&out_dir);
        let cfg = PackConfig {
            name: "Procedural Fauna Bridge Pack".into(),
            author: "FaunaBridge".into(),
            license: PackLicense::Open,
            out_dir: out_dir.clone(),
            minutes: 0.01,
            size: 24,
            rig_mode: RigMode::Auto,
            created_utc: Some("2026-01-01T00:00:00Z".into()),
            seed: Some(0xFA0A_2026),
            ..PackConfig::default()
        };
        let selected = vec![true; scan.clips.len()];
        let exported =
            train_and_export(&scan, &selected, &cfg, None, |_| {}).expect("export FPACK02");
        let bytes = std::fs::read(&exported.pack_path).expect("read .fipack");
        assert!(bytes.starts_with(b"FPACK02"), "expected FPACK02 container");

        let reloaded = InstinctPack::from_bytes(&bytes).expect("reload FPACK02");
        assert_eq!(reloaded.buses().len(), 3);
        assert_eq!(
            reloaded.bus("/rig/quadruped").expect("quad bus").rig_class(),
            &RigClass::Quadruped
        );
        assert_eq!(
            reloaded.bus("/rig/avian").expect("avian bus").rig_class(),
            &RigClass::Avian
        );
        assert_eq!(
            reloaded.bus("/rig/arachnid").expect("arach bus").rig_class(),
            &RigClass::Arachnid
        );
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}
