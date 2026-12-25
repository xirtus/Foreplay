//! The scan in a body that is no person: an ape or a monkey, whose bones,
//! muscles and organs are the same ones in other proportions.

use super::{BodyScan, Girth, Heard, InnerBody, PAST, ROWS, Segment, TURNS, Tissue, outline, parallel, segments};
use bevy_math::Vec3;
use std::collections::HashMap;

/// The body the scan is carried into.
pub struct Beast<'a> {
    /// Its joints in metres, named as [`BodyScan::joint_names`] tells.
    pub joints: HashMap<String, Vec3>,
    /// Across each elbow, left and right, towards its inner side.
    pub elbows: [Vec3; 2],
    /// Distance to the skin of the limb that a segment lies in, by the
    /// segment's name, in metres, less than nought inside.
    pub skin: &'a (dyn Fn(&str, Vec3) -> f32 + Sync),
    /// Distance to all of its skin.
    pub whole: &'a (dyn Fn(Vec3) -> f32 + Sync),
    /// How much longer its hip bones are than a person's, against the height
    /// of the trunk; the loins are shorter for it.
    pub hips: f32,
}

/// Radius of the skin round a segment, as `outline` has it for triangles.
fn marched(s: &Segment, twist: bool, skin: impl Fn(Vec3) -> f32) -> Vec<f32> {
    let mut r = vec![0.0; TURNS * ROWS];
    for (i, r) in r.iter_mut().enumerate() {
        let t = ((i / TURNS) as f32 + 0.5) / ROWS as f32 * (1.0 + 2.0 * PAST) - PAST;
        let o = s.a + (s.b - s.a) * t;
        let f = s.frame_at(if twist { t } else { 0.0 });
        let (sn, cs) = ((i % TURNS) as f32 / TURNS as f32 * std::f32::consts::TAU).sin_cos();
        let d = f.x_axis * cs + f.z_axis * sn;
        let mut x = 0.0;
        for _ in 0..40 {
            let far = -skin(o + d * x);
            if far < 2e-4 {
                break;
            }
            x += far.max(5e-4);
        }
        *r = x;
    }
    r
}

/// Long hip bones and short loins, as heights of the scan.
fn hipped(p: Vec3, hip: f32, more: f32) -> Vec3 {
    let (crest, waist) = (hip + 0.165, hip + 0.34);
    let long = 0.165 * more;
    let y = if p.y < hip || p.y > waist {
        p.y
    } else if p.y < crest {
        hip + (p.y - hip) / 0.165 * long
    } else {
        hip + long + (p.y - crest) / (waist - crest) * (waist - hip - long)
    };
    Vec3::new(p.x, y, p.z)
}

impl BodyScan {
    /// The names of the joints a [`Beast`] has to have, all but the crown.
    pub fn joint_names(&self) -> impl Iterator<Item = &str> {
        self.joints.keys().map(String::as_str)
    }

    /// Carries the scan into a beast. Its head stays a person's: a beast has
    /// its own skull. Nothing if a joint is missing.
    #[must_use]
    pub fn carried(&self, beast: &Beast) -> Option<InnerBody> {
        let own = |s: &str| Some(*self.joints.get(&format!("{s}_epicondyle_in"))? - *self.joints.get(&format!("{s}_epicondyle_out"))?);
        let from = segments(&self.joints, [own("l")?, own("r")?])?;
        let to = segments(&beast.joints, beast.elbows)?;
        let Heard { names, seg_of, trees, mut weights, guide } = self.listen()?;
        let girdle = names.len() - 4;
        // What lies on the chest does not swing with the arm: an arm that points
        // forward would carry the muscle of the breast across the body.
        for (part, held) in self.parts.iter().zip(&mut weights) {
            // Its lower end goes with the thigh, or it stands off a bent hip.
            if part.name.contains("tensor fasciae") {
                let (low, high) = part.positions.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.y), b.max(p.y)));
                for (p, w) in part.positions.iter().zip(held.iter_mut()) {
                    let own = if p.x > 0.0 { "l_thigh" } else { "r_thigh" };
                    let t = (1.25 * (high - p.y) / (high - low).max(1e-4)).clamp(0.0, 1.0);
                    let t = t * t * (3.0 - 2.0 * t);
                    *w = [(0, 1.0 - t), (names.iter().position(|n| n == own).unwrap_or(0) as u8, t), (0, 0.0), (0, 0.0)];
                }
            }
            for (&p, w) in part.positions.iter().zip(held.iter_mut()).filter(|_| !matches!(part.tissue, Tissue::Guide)) {
                for x in w.iter_mut().filter(|x| x.1 > 0.0) {
                    let n = &names[x.0 as usize];
                    let s = &from[x.0 as usize];
                    let t = ((p - s.a).dot(s.b - s.a) / s.a.distance_squared(s.b)).clamp(0.0, 1.0);
                    if n.ends_with("_arm") && p.x.abs() < s.a.x.abs() && p.distance(s.a.lerp(s.b, t)) > 0.055 {
                        x.0 = (girdle..names.len()).find(|&g| names[g][..1] == n[..1]).unwrap_or(0) as u8;
                    }
                }
            }
        }
        let twist = |s: usize| !names[s].ends_with("ulna");
        let skin_of: Vec<usize> = weights[guide].iter().map(|w| w[0].0 as usize).map(|s| if s >= girdle { 0 } else { s }).collect();
        let ids: Vec<usize> = (0..names.len()).collect();
        let g = &self.parts[guide];
        let mut girth: Vec<Girth> = parallel(&ids, |&s| {
            if names[s].ends_with("ulna") || s >= girdle {
                return Girth::default();
            }
            let tris: Vec<[Vec3; 3]> = g.triangles.iter().filter(|t| t.iter().any(|&i| skin_of[i as usize] == s)).map(|t| t.map(|i| g.positions[i as usize])).collect();
            let ours = outline(&from[s], &tris, true);
            let them = marched(&to[s], true, |p| (beast.skin)(&names[s], p));
            Girth::within(&ours, &them, 0.0, [0.15, 3.0])
        });
        for s in 0..names.len() {
            if names[s].ends_with("ulna") {
                girth[s] = Girth::even(girth[s + 1].mean());
            } else if s >= girdle {
                girth[s] = girth[0].clone();
            }
        }
        // Bones widen with the limb, but less than its flesh.
        let frame: Vec<Girth> = (0..names.len())
            .map(|s| {
                if s < 3 || s >= girdle {
                    return girth[s].boned([0.15, 3.0]);
                }
                let long = to[s].a.distance(to[s].b) / from[s].a.distance(from[s].b).max(1e-4);
                Girth::even((long * girth[s].mean()).sqrt())
            })
            .collect();
        let hip = 0.5 * (self.joints.get("l_hip")?.y + self.joints.get("r_hip")?.y);
        let place = |s: usize, p: Vec3, g: &[Girth]| {
            let p = if s == 0 { hipped(p, hip, beast.hips) } else { p };
            to[s].world(g[s].apply(from[s].local(p, twist(s))), twist(s))
        };
        // The shoulder girdle reaches from the breastbone to the arm.
        let girdles: Vec<(Vec3, Vec3, Vec3)> = (girdle..names.len())
            .map(|s| {
                let n = &names[s][..1];
                let [inner, outer] = ["clavicle", "shoulder"].map(|j| self.joints.get(&format!("{n}_{j}")).copied().unwrap_or_default());
                (inner, outer, beast.joints.get(&format!("{n}_shoulder")).copied().unwrap_or_default())
            })
            .collect();
        let carry = |p: Vec3, w: &[(u8, f32); 4], g: &[Girth]| -> Vec3 {
            w.iter()
                .filter(|x| x.1 > 0.0)
                .map(|&(s, w)| {
                    let s = s as usize;
                    let mut q = place(s, p, g);
                    if s >= girdle {
                        let (inner, outer, goal) = girdles[s - girdle];
                        let along = ((p.x - inner.x) / (outer.x - inner.x)).clamp(0.0, 1.0);
                        q += (goal - place(s, outer, g)) * if s >= girdle + 2 { 1.0 } else { along };
                    }
                    q * w
                })
                .sum()
        };
        let crust = super::Tree::new(g.positions.iter().copied());
        let all: Vec<usize> = (0..self.parts.len()).collect();
        // What pokes out is set back under the skin.
        let under = |mut p: Vec3| {
            for _ in 0..4 {
                let far = (beast.whole)(p) + 0.0025;
                if far < 0.0 {
                    break;
                }
                let e = 0.002;
                let slope = Vec3::new(
                    (beast.whole)(p + Vec3::X * e) - (beast.whole)(p - Vec3::X * e),
                    (beast.whole)(p + Vec3::Y * e) - (beast.whole)(p - Vec3::Y * e),
                    (beast.whole)(p + Vec3::Z * e) - (beast.whole)(p - Vec3::Z * e),
                );
                p -= slope.normalize_or(Vec3::ZERO) * far;
            }
            p
        };
        let positions = parallel(&all, |&i| {
            let p = &self.parts[i];
            let hard = seg_of[i].is_some();
            let deep = !matches!(p.tissue, Tissue::Muscle | Tissue::Fascia) || ["intercostal", "diaphragm", "transversus thoracis"].iter().any(|n| p.name.contains(n));
            p.positions
                .iter()
                .zip(&weights[i])
                .map(|(&q, w)| {
                    let inner = carry(q, w, &frame);
                    if i == guide {
                        return inner;
                    }
                    if hard || deep {
                        return if w[0].0 == 2 { inner } else { under(inner) };
                    }
                    let outer = carry(q, w, &girth);
                    let bone = w.iter().filter(|x| x.1 > 0.01).filter_map(|x| trees[x.0 as usize].nearest(q, 0.3, |_| true)).map(|x| x.0).fold(0.09, f32::min).sqrt();
                    let skin = crust.nearest(q, 0.3, |_| true).map_or(0.3, |x| x.0.sqrt());
                    let f = bone / (bone + skin).max(1e-6);
                    under(inner.lerp(outer, f * f * (3.0 - 2.0 * f)))
                })
                .collect()
        });
        Some(InnerBody { positions, fat: 0.0, follows: weights })
    }

    /// Whether most of a part hangs on the head.
    #[must_use]
    pub fn in_head(&self, fit: &InnerBody, part: usize) -> bool {
        let w = &fit.follows[part];
        let on = w.iter().filter(|w| w[0].0 == 2).count();
        2 * on > w.len()
    }
}
