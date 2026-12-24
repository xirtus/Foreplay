// SPDX-License-Identifier: MPL-2.0
//! Doors, hoods, boot lids, tailgates and canopies that open on command.
//!
//! Which panels open, and which way, is read off the names of the parts; a car that does it
//! differently has a line in [`odd`]. Everything that hangs on nothing but the panel (glass,
//! casing, handle, mirror) goes with it. Opening one undoes its latch and leaves the hinge, so a
//! car that is hit with a door open is hit with a door open.

use super::{GIVE, Pattern, Wreck};
use bevy_math::{Quat, Vec3};

/// Joints this near the axis, in metres, are the hinge; the others are the latch.
const HINGE: f32 = 0.22;

/// Something that opens.
#[derive(Clone, Debug)]
pub struct Door {
    /// The panel it is named after.
    pub name: String,
    /// Everything that moves with it; the panel itself first.
    pub bodies: Vec<u32>,
    pub pivot: Vec3,
    /// Way of the hinge, times the angle it opens by, radians.
    pub swing: Vec3,
    /// Metres it slides, first clear of the body and then along it.
    pub clear: Vec3,
    pub along: Vec3,
}

/// How a panel opens.
#[derive(Clone, Copy, Debug)]
enum Way {
    /// A door hung at its front edge.
    Front,
    /// A door hung at its rear edge.
    Rear,
    /// Hung at the top of its front edge: boot lids, hatches.
    Lid,
    /// Hung low at its front edge: the whole nose tips forward.
    Nose,
    /// Hung at its rear edge: most hoods.
    Hood,
    /// Hung at the bottom, falls to the rear.
    Drop,
    /// Hung in the roof, rises sideways.
    Wing,
    /// Hung at its front corner, rises like a blade.
    Blade,
    /// The one door in the back, hung at its left edge (1) or its right (-1).
    Back(f32),
    /// One of a pair in the tail, hung at its outer edge.
    Tail,
    Slide { clear: Vec3, along: Vec3 },
    /// A seat back on its hinge, leaning to the rear until it lies flat.
    Recline,
    /// A seat that swings up against the wall beside it, the bottom of its cushion showing.
    Aside,
    /// A leg that folds up under its seat, its foot to the front (1) or to the rear (-1).
    Tuck(f32),
}

/// Panels that open, by the names every car uses. A second name is a frame that is part of it.
const USUAL: [(&[&str], Way, f32); 9] = [
    (&["front door ~"], Way::Front, 1.15),
    (&["door ~"], Way::Front, 1.15),
    (&["rear door ~"], Way::Front, 1.15),
    (&["hood", "hood frame"], Way::Hood, 0.95),
    (&["bonnet"], Way::Nose, 1.0),
    (&["front lid", "front lid frame"], Way::Nose, 0.95),
    (&["boot lid", "boot lid frame"], Way::Lid, 1.1),
    (&["engine lid", "engine lid frame"], Way::Lid, 0.95),
    (&["tailgate"], Way::Lid, 1.35),
];

/// Cars that do it their own way.
/// The second drawing of a car ("poplin-v2") does it like the first unless it has a line of its own.
fn odd(car: &str) -> &'static [(&'static [&'static str], Way, f32)] {
    match (its_own(car), car.strip_suffix("-v2")) {
        ([], Some(first)) => its_own(first),
        (own, _) => own,
    }
}

fn its_own(car: &str) -> &'static [(&'static [&'static str], Way, f32)] {
    match car {
        "brocade" => const { &[(&["rear door ~"], Way::Rear, 1.15), (&["hood", "hood frame"], Way::Nose, 0.8)] },
        "corduroy" => const { &[(&["tailgate"], Way::Drop, 1.5)] },
        "canvas" => const { &[(&["rear door ~"], Way::Rear, 1.35), (&["drop gate", "drop gate frame"], Way::Drop, 1.5)] },
        // The backs lie down first; then the front chairs slide until they meet the rear ones and
        // make a bed, or the rear ones go up against the walls.
        "canvas-v2" => const {
            &[
                (&["rear door ~"], Way::Rear, 1.35),
                (&["drop gate", "drop gate frame"], Way::Drop, 1.5),
                (&["front seat back ~"], Way::Recline, 1.16),
                (&["rear seat back ~"], Way::Recline, 1.16),
                (&["front seat cushion ~"], Way::Slide { clear: Vec3::ZERO, along: Vec3::new(0.0, 0.0, 0.22) }, 0.0),
                (&["rear seat front leg ~"], Way::Tuck(-1.0), 1.45),
                (&["rear seat back leg ~"], Way::Tuck(1.0), 1.45),
                (&["rear seat cushion ~", "rear seat front leg ~", "rear seat back leg ~"], Way::Aside, 1.48),
            ]
        }
        "calico" => const { &[(&["side door front"], Way::Front, 1.5), (&["side door rear"], Way::Rear, 1.5)] },
        "twill" => const { &[(&["sliding door"], Way::Slide { clear: Vec3::new(-0.09, 0.0, 0.0), along: Vec3::new(0.0, 0.0, -1.05) }, 0.0)] },
        "challis" | "pashmina" => const {
            &[
                (&["sliding door left"], Way::Slide { clear: Vec3::new(0.09, 0.0, 0.0), along: Vec3::new(0.0, 0.0, -1.05) }, 0.0),
                (&["sliding door right"], Way::Slide { clear: Vec3::new(-0.09, 0.0, 0.0), along: Vec3::new(0.0, 0.0, -1.05) }, 0.0),
            ]
        }
        "damask" | "damask-v2" | "damask-time" => const { &[(&["door ~"], Way::Wing, 1.35)] },
        "chiffon" => const { &[(&["door ~"], Way::Blade, 1.05)] },
        "lame" => const { &[(&["canopy frame"], Way::Hood, 0.95)] },
        "tulle" => const { &[(&["canopy", "canopy front bow", "canopy arch", "canopy rail left", "canopy rail right"], Way::Slide { clear: Vec3::new(0.0, 0.16, 0.10), along: Vec3::new(0.0, 0.10, 1.05) }, 0.0)] },
        "organdy" => const { &[(&["door ~"], Way::Wing, 1.25)] },
        "worsted" => const { &[(&["luggage flap 1 ~"], Way::Wing, 1.35), (&["luggage flap 2 ~"], Way::Wing, 1.35)] },
        "nankeen" => const { &[(&["hood"], Way::Nose, 0.8), (&["entry door front leaf"], Way::Front, 1.45), (&["entry door rear leaf"], Way::Rear, 1.45), (&["emergency door"], Way::Tail, 1.7)] },
        "hopsack" => const { &[(&["locker door 1 ~"], Way::Front, 1.5), (&["locker door 2 ~"], Way::Front, 1.5)] },
        "buckram" => const { &[(&["locker door 1 ~"], Way::Front, 1.6), (&["locker door 2 ~"], Way::Front, 1.6), (&["locker door 3 ~"], Way::Front, 1.6)] },
        "gauze" => {
            const {
                &[
                    (&["side entry door"], Way::Front, 1.45),
                    (&["tail door ~"], Way::Tail, 1.95),
                    (&["locker door 1"], Way::Front, 1.7),
                    (&["locker door 2"], Way::Front, 1.7),
                    (&["locker door 3"], Way::Front, 1.7),
                    (&["locker door 4"], Way::Front, 1.7),
                    (&["locker door 5"], Way::Front, 1.7),
                    (&["locker door 6"], Way::Front, 1.7),
                ]
            }
        }
        "charmeuse" | "charmeuse-v2" => const { &[(&["front door ~"], Way::Blade, 1.05)] },
        "madras" | "batik" => const { &[(&["tailgate"], Way::Drop, 1.5)] },
        "moleskin" | "cretonne" => const { &[(&["hatch", "hatch frame"], Way::Lid, 1.35), (&["tailgate", "tailgate frame"], Way::Drop, 1.5)] },
        "melton" => const { &[(&["hood", "hood frame", "grille shell", "grille crown", "grille back"], Way::Hood, 0.80)] },
        "sharkskin" => const { &[(&["hood", "hood frame"], Way::Nose, 0.95), (&["boot lid", "boot lid frame"], Way::Hood, 1.0)] },
        "jacquard" => const { &[(&["hood", "hood frame"], Way::Nose, 0.95)] },
        "tartan" => const { &[(&["hood", "hood frame"], Way::Nose, 0.95)] },
        "chintz" => const { &[(&["hood", "hood frame"], Way::Hood, 0.95)] },
        "velour" => const { &[(&["hood", "hood frame"], Way::Nose, 0.95)] },
        "houndstooth" => const { &[(&["hood", "hood frame"], Way::Nose, 0.95)] },
        "loden" | "burlap" => const { &[(&["tailgate"], Way::Back(-1.0), 1.5)] },
        "ripstop" => const { &[(&["spare carrier"], Way::Back(-1.0), 1.7), (&["cargo door left"], Way::Tail, 1.6), (&["cargo door right"], Way::Tail, 1.6)] },
        _ => &[],
    }
}

/// Bodies the core still reaches when `out` are gone.
fn reached(p: &Pattern, out: &[u32]) -> Vec<bool> {
    let mut on = vec![false; p.bodies.len()];
    on[p.core_body as usize] = true;
    loop {
        let mut more = false;
        for j in &p.joints {
            let (a, b) = (j.a as usize, j.b as usize);
            if on[a] != on[b] && !out.contains(&j.a) && !out.contains(&j.b) {
                (on[a], on[b]) = (true, true);
                more = true;
            }
        }
        if !more {
            return on;
        }
    }
}

/// Everything that opens on a car.
pub(super) fn find(p: &Pattern) -> Vec<Door> {
    let odd = odd(p.name);
    let usual = USUAL.iter().filter(|u| !odd.iter().any(|o| o.0[0] == u.0[0]));
    let before = reached(p, &[]);
    let mut out: Vec<Door> = vec![];
    for (names, way, angle) in odd.iter().chain(usual) {
        for side in [" left", " right"] {
            let full = names.iter().map(|n| n.replace(" ~", side));
            let own: Vec<u32> = full.clone().filter_map(|n| p.body(&[&n])).collect();
            let Some(name) = full.clone().next().filter(|n| p.body(&[n]).is_some() && !out.iter().any(|d| d.name == *n)) else { continue };
            if own.contains(&p.core_body) {
                continue;
            }
            let after = reached(p, &own);
            let mut bodies = own.clone();
            bodies.extend((0..p.bodies.len() as u32).filter(|&k| before[k as usize] && !after[k as usize] && !own.contains(&k)));
            let panel = p.parts.iter().find(|x| x.name == name).expect("it has a body");
            let skin = &p.skin.points[panel.points.start as usize..panel.points.end as usize];
            let (lo, hi) = skin.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), x| (l.min(*x), h.max(*x)));
            let mid = 0.5 * (lo + hi);
            let s = mid.x.signum();
            // how far out the skin is along an upright edge
            let wide = |z: f32| s * (skin.iter().filter(|x| (x.z - z).abs() < 0.08).map(|x| s * x.x).fold(0.0, f32::max) - 0.03);
            let (pivot, axis) = match way {
                Way::Front => (Vec3::new(wide(hi.z), mid.y, hi.z - 0.02), Vec3::NEG_Y * s),
                Way::Rear => (Vec3::new(wide(lo.z), mid.y, lo.z + 0.02), Vec3::Y * s),
                Way::Lid => (Vec3::new(0.0, hi.y, hi.z), Vec3::X),
                Way::Nose => (Vec3::new(0.0, lo.y, hi.z - 0.03), Vec3::X),
                Way::Hood => (Vec3::new(0.0, hi.y, lo.z), Vec3::NEG_X),
                Way::Drop => (Vec3::new(0.0, lo.y, mid.z), Vec3::NEG_X),
                Way::Wing => (Vec3::new(if s > 0.0 { lo.x } else { hi.x }, hi.y, mid.z), Vec3::Z * s),
                Way::Tail => (Vec3::new(if s > 0.0 { hi.x } else { lo.x }, mid.y, lo.z), Vec3::NEG_Y * s),
                // leans outward a little, clear of the screen
                Way::Blade => (Vec3::new(wide(hi.z), lo.y + 0.35 * (hi.y - lo.y), hi.z - 0.05), Vec3::new(1.0, -0.22 * s, 0.0).normalize()),
                Way::Back(s) => (Vec3::new(if *s > 0.0 { hi.x } else { lo.x }, mid.y, lo.z + 0.03), Vec3::NEG_Y * *s),
                Way::Slide { .. } => (mid, Vec3::ZERO),
                Way::Recline => (Vec3::new(0.0, lo.y + 0.050, hi.z - 0.045), Vec3::NEG_X),
                Way::Tuck(s) => (Vec3::new(0.0, hi.y - 0.012, if *s > 0.0 { hi.z } else { lo.z }), Vec3::NEG_X * *s),
                Way::Aside => (Vec3::new(if s > 0.0 { hi.x } else { lo.x }, hi.y - 0.02, mid.z), Vec3::NEG_Z * s),
            };
            let (clear, along) = if let Way::Slide { clear, along } = way { (*clear, *along) } else { (Vec3::ZERO, Vec3::ZERO) };
            out.push(Door { name, bodies, pivot, swing: axis * *angle, clear, along });
        }
    }
    out
}

impl Door {
    /// Where it is when open this far, 0 to 1: a turn, then a move.
    #[must_use]
    pub fn pose(&self, open: f32) -> (Quat, Vec3) {
        let q = Quat::from_scaled_axis(self.swing * open);
        let slid = self.clear * (open * 5.0).min(1.0) + self.along * ((open - 0.1) / 0.9).max(0.0);
        (q, self.pivot - q * self.pivot + slid)
    }

    /// Metres from the hinge; a door that slides is held by all it has.
    fn off_hinge(&self, x: Vec3) -> f32 {
        let axis = self.swing.normalize_or_zero();
        if axis == Vec3::ZERO { 0.0 } else { (x - self.pivot).reject_from_normalized(axis).length() }
    }
}

/// How one car's doors stand.
#[derive(Clone, Debug)]
pub(super) struct Ajar {
    pub open: Vec<f32>,
    /// Latches that are undone, not broken: door, joint, and the lengths its struts had.
    pub undone: Vec<(u32, u32, Vec<f32>)>,
}

impl Ajar {
    pub fn new(p: &Pattern) -> Self {
        Self { open: vec![0.0; p.doors.len()], undone: vec![] }
    }

    /// Is this joint a latch that has only been undone?
    pub fn undone(&self, joint: usize) -> bool {
        self.undone.iter().any(|u| u.1 as usize == joint)
    }
}

impl Wreck {
    /// How far a door stands open, 0 to 1.
    #[must_use]
    pub fn open(&self, door: usize) -> f32 {
        self.ajar.open[door]
    }

    /// Does this body belong to a door that is not shut?
    pub(super) fn is_ajar(&self, body: u32) -> bool {
        self.pattern.doors.iter().zip(&self.ajar.open).any(|(d, o)| *o > 0.0 && d.bodies.contains(&body))
    }

    /// Can this door still be moved: is it there, and does its hinge hold?
    #[must_use]
    pub fn swings(&self, door: usize) -> bool {
        let k = self.pattern.doors[door].bodies[0] as usize;
        !self.gone[k] && !self.taken[k] && !self.loose[k]
    }

    /// Move a door, bent as it may be. Only while the car stands where it was drawn, between
    /// crashes. False when there is no door left to move.
    pub fn swing(&mut self, door: usize, to: f32) -> bool {
        if !self.swings(door) {
            return false;
        }
        let p = std::sync::Arc::clone(&self.pattern);
        let (d, from, to) = (&p.doors[door], self.ajar.open[door], to.clamp(0.0, 1.0));
        if from == to {
            return true;
        }
        let has = |k: u32| d.bodies.contains(&k);
        let ours: Vec<usize> = p.joints.iter().enumerate().filter(|(_, j)| has(j.a) != has(j.b)).map(|x| x.0).collect();
        if from == 0.0 {
            // undo what is not the hinge
            let far = |j: usize| {
                let r = p.joints[j].from as usize..p.joints[j].to as usize;
                let n = r.len() as f32;
                r.map(|k| d.off_hinge(0.5 * (p.nodes[p.struts[k].a as usize] + p.nodes[p.struts[k].b as usize]))).sum::<f32>() / n
            };
            let near = ours.iter().map(|j| far(*j)).fold(f32::MAX, f32::min);
            for &j in ours.iter().filter(|j| far(**j) > near.max(HINGE)) {
                let r = p.joints[j].from as usize..p.joints[j].to as usize;
                let long = &mut self.long[r];
                if long[0] >= 0.0 {
                    self.ajar.undone.push((door as u32, j as u32, long.to_vec()));
                    long.fill(-1.0);
                }
            }
        }
        let ((q0, m0), (q1, m1)) = (d.pose(from), d.pose(to));
        let q = q1 * q0.inverse();
        for &b in &d.bodies {
            for i in p.bodies[b as usize].from as usize..p.bodies[b as usize].to as usize {
                if !self.taken[b as usize] {
                    self.at[i] = q * (self.at[i] - m0) + m1;
                }
            }
            self.turned[b as usize] = (q * self.turned[b as usize]).normalize();
        }
        self.ajar.open[door] = to;
        // the hinge is at ease at every angle
        let ranges: Vec<_> = ours.iter().map(|&j| p.joints[j].from as usize..p.joints[j].to as usize).collect();
        for r in ranges {
            for k in r {
                if self.long[k] < 0.0 {
                    continue;
                }
                let s = &p.struts[k];
                let rest = if to == 0.0 { s.long } else { self.at[s.a as usize].distance(self.at[s.b as usize]) };
                self.long[k] = (self.long[k] + rest - self.rest[k]).max(0.0);
                self.rest[k] = rest;
            }
        }
        for (near, &(a, b, _)) in self.near.iter_mut().zip(&p.apart) {
            if has(p.body_of[a as usize]) != has(p.body_of[b as usize]) {
                *near = near.min(0.9 * self.at[a as usize].distance(self.at[b as usize]));
            }
        }
        if to == 0.0 {
            // a latch catches if it still meets its striker
            let (own, others) = std::mem::take(&mut self.ajar.undone).into_iter().partition(|u| u.0 as usize == door);
            self.ajar.undone = others;
            let own: Vec<(u32, u32, Vec<f32>)> = own;
            for (_, j, long) in own {
                let r = p.joints[j as usize].from as usize..p.joints[j as usize].to as usize;
                let meets = r.clone().zip(&long).all(|(k, l)| (self.at[p.struts[k].a as usize].distance(self.at[p.struts[k].b as usize]) - l).abs() < GIVE);
                if meets {
                    self.long[r].copy_from_slice(&long);
                }
            }
        }
        true
    }
}
