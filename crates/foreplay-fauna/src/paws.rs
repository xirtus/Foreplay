//! What animals with paws share: a sheet of measurements that becomes a
//! [`Plan`], and toes, claws and whiskers.

use crate::coat::{Skin, smooth};
use crate::flesh::{Body, FOLD, Vertex, field, lie};
use crate::muscle::surface;
use crate::plan::{Flesh, Gait, Limb, Plan, bone, dice, mirror};
use crate::wild_coat::Wild;
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

/// One paw, in metres as the animal is drawn.
#[derive(Clone, Copy, Debug)]
pub struct Paw {
    /// Toes that touch the ground.
    pub toes: u8,
    pub wide: f32,
    /// Radius of a toe.
    pub toe: f32,
    /// Length of a claw that shows; 0 where it is drawn in, as in a cat.
    pub claw: f32,
}

/// Which bone a piece of flesh lies on. All but `Mid` are drawn on the left
/// and mirrored.
#[derive(Clone, Copy, Debug)]
pub(crate) enum On {
    Mid(usize),
    Side(usize),
    /// Shoulder blade, upper arm, forearm, palm.
    Fore(usize),
    /// Thigh, shin, sole: 1 to 3.
    Hind(usize),
}

/// Bone, from, to, the radius at both ends, width over depth, softness.
pub(crate) type Row = (On, [f32; 3], [f32; 3], f32, f32, f32, f32);

/// A head, drawn on its skull and in the skull's own millimetres: out from the
/// middle, ahead of the front teeth and up from the line of the teeth.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Skull {
    pub rows: &'static [Row],
    /// The animal's lengths in one millimetre of skull.
    pub big: f32,
    /// The tip of the nose on the skull, ahead and up, and where the animal
    /// carries it, up and ahead.
    pub tip: [f32; 2],
    pub nose: [f32; 2],
    /// How far the teeth lean down to the front, in radians.
    pub lean: f32,
}

impl Skull {
    /// From a place on the skull to where the head is carried.
    pub fn at(&self, [out, ahead, up]: [f32; 3]) -> [f32; 3] {
        let (z, y) = (
            self.big * (ahead - self.tip[0]),
            self.big * (up - self.tip[1]),
        );
        let (s, c) = self.lean.sin_cos();
        [
            self.big * out,
            self.nose[0] + c * y - s * z,
            self.nose[1] + c * z + s * y,
        ]
    }

    /// From the head as it is carried back to the skull.
    pub fn mm(&self, q: Vec3) -> Vec3 {
        let (y, z) = (q.y - self.nose[0], q.z - self.nose[1]);
        let (s, c) = self.lean.sin_cos();
        vec3(q.x, c * y + s * z, c * z - s * y) / self.big + vec3(0.0, self.tip[1], self.tip[0])
    }

    pub fn head(&self) -> Vec<Row> {
        self.place(self.rows)
    }

    /// Rows drawn on the skull, where the head is carried.
    pub fn place(&self, rows: &[Row]) -> Vec<Row> {
        let k = self.big;
        let set = |&(on, a, b, ra, rb, wide, soft): &Row| {
            (on, self.at(a), self.at(b), ra * k, rb * k, wide, soft * k)
        };
        rows.iter().map(set).collect()
    }
}

/// An animal with paws, measured.
pub(crate) struct Sheet {
    pub name: &'static str,
    pub coat: Wild,
    pub sight: AnimalEye,
    /// Loin, back, neck, nape, poll, nose.
    pub spine: [[f32; 3]; 6],
    pub rump: [f32; 3],
    pub ear: [[f32; 3]; 2],
    /// Width of the ear in ear lengths, and how far round its root closes.
    pub ear_cup: [f32; 2],
    pub tail: [[f32; 3]; 2],
    /// Top of the shoulder blade, then shoulder, elbow, wrist, knuckles, toes.
    pub fore: [[f32; 3]; 6],
    /// Hip, stifle, ankle, knuckles, toes.
    pub hind: [[f32; 3]; 5],
    /// Whether it stands on the whole sole of its hind foot.
    pub sole: bool,
    pub paws: [Paw; 2],
    pub flesh: &'static [Row],
    /// More of it, where the head is drawn on a skull.
    pub head: Vec<Row>,
    /// A head solved as one skin, and what is cut into it in place of the
    /// nostrils and lips below.
    pub mask: Option<Flesh>,
    pub cuts: Vec<Row>,
    pub mouth: [f32; 3],
    /// The left nostril and its radius.
    pub nostril: ([f32; 3], f32),
    /// Inside the head, behind the front of the lips and beside their corner,
    /// and how deep the line between them is.
    pub lips: ([[f32; 3]; 2], f32),
    pub eye: [f32; 3],
    pub eye_radius: f32,
    pub gaze: [f32; 3],
    /// Kilograms, at the size it is drawn.
    pub mass: f32,
    pub lean: f32,
    pub ribs: u8,
    /// Where the whiskers grow on the left, and how long the longest are.
    pub whiskers: ([f32; 3], f32),
    pub easy: [f32; 3],
    pub graze: [f32; 3],
    pub bow: f32,
    pub flag: f32,
    pub gaits: Vec<Gait>,
    /// Real size over the size it is drawn at.
    pub size: f32,
    /// What a dog of its breed wears.
    pub dog: Option<crate::dog::Look>,
}

impl Sheet {
    /// The same animal with a trunk `k` as long, on legs as long as before.
    /// Neck and head come back with the breast; the skull has its new place.
    pub(crate) fn shorter(self, k: f32) -> Self {
        self.shorter_behind(0.345, k)
    }

    /// The same behind a place of one's own. Behind the shoulder blades it
    /// leaves the front legs their full length, which a galloping mouse needs
    /// to reach the ground.
    #[must_use]
    pub(crate) fn shorter_behind(mut self, breast: f32, k: f32) -> Self {
        let back = |z: f32| k * z.min(breast) + (z - breast).max(0.0);
        let points = self.spine.iter_mut().chain([&mut self.rump]);
        let points = points.chain(&mut self.tail).chain(&mut self.fore).chain(&mut self.hind);
        for p in points {
            p[2] = back(p[2]);
        }
        let trunk = self.flesh.iter().map(|&(on, mut a, mut b, ra, rb, wide, soft)| {
            a[2] = back(a[2]);
            b[2] = back(b[2]);
            (on, a, b, ra, rb, wide, soft)
        });
        self.head = trunk.chain(self.head).collect();
        self.flesh = &[];
        self
    }
}

impl Plan {
    pub(crate) fn pawed(seed: u64, s: Sheet) -> Self {
        let v = Vec3::from_array;
        let [top, a, b, c, d, e] = s.fore.map(v);
        let (bones, mut legs) = Self::frame(
            s.spine.map(v),
            v(s.rump),
            s.ear.map(v),
            s.tail.map(v),
            &Limb {
                blade: Some(top),
                joints: [a, b, c, d, e],
            },
            &Limb {
                blade: None,
                joints: s.hind.map(v),
            },
        );
        legs[2].sole = s.sole;
        legs[3].sole = s.sole;
        let mut flesh: Vec<Flesh> = s.mask.into_iter().collect();
        // Rows softer than 0 belong to the one before them, on either side.
        let rows: Vec<Row> = s.flesh.iter().chain(&s.head).copied().collect();
        for part in rows.chunk_by(|_, next| next.6 < 0.0) {
            for side in 0..if matches!(part[0].0, On::Mid(_)) { 1 } else { 2 } {
                for &(on, a, b, ra, rb, wide, soft) in part {
                    let limb = |first: usize, k: usize| {
                        let l = &legs[first + side];
                        [l.blade.unwrap_or(l.upper), l.upper, l.lower, l.cannon][k]
                    };
                    let bone = match on {
                        On::Mid(id) | On::Side(id) => id,
                        On::Fore(k) => limb(0, k),
                        On::Hind(k) => limb(2, k),
                    };
                    let at = |p| if side == 0 { v(p) } else { mirror(v(p)) };
                    flesh.push(Flesh {
                        bone,
                        a: at(a),
                        b: at(b),
                        ra,
                        rb,
                        wide,
                        soft,
                        flush: false,
                    });
                }
            }
        }
        // The ball sits in the skin, a little over half of it inside.
        let skull: Vec<Flesh> = flesh
            .iter()
            .filter(|f| f.bone == bone::HEAD)
            .copied()
            .collect();
        let gaze = v(s.gaze).normalize();
        // A wolf's lies deeper, under its brow.
        let deep = match s.sight {
            AnimalEye::Wolf if s.dog.is_some() => 0.59,
            AnimalEye::Wolf => 0.66,
            // A hare's bulge, to see all round.
            AnimalEye::Hare | AnimalEye::Squirrel => 0.50,
            // A mouse's stands out like a bead.
            AnimalEye::Mouse => 0.30,
            _ => 0.55,
        };
        // Measured on photographs with the rest of a face, it stays there.
        let eye = if s.mask.is_some() {
            v(s.eye)
        } else {
            surface(&skull, v(s.eye), gaze) - gaze * deep * s.eye_radius
        };
        let mut hollows = Vec::new();
        let mut carve = |a: Vec3, b: Vec3, r: f32, soft: f32| {
            hollows.push(Flesh {
                bone: bone::HEAD,
                a,
                b,
                ra: r,
                rb: r * 0.8,
                wide: 1.0,
                soft,
                flush: false,
            });
        };
        let (hole, r) = (v(s.nostril.0), s.nostril.1);
        for hole in [hole, mirror(hole)] {
            // Round in front, with a slit that runs out to the side.
            let slit = if s.name == "male grey wolf" {
                vec3(hole.x.signum() * 0.85, -0.50, -0.7) * r
            } else if s.sight == AnimalEye::Hyena {
                // It curls up round the wing of the nose.
                vec3(hole.x.signum() * 1.15, 1.10, 0.05) * r
            } else {
                vec3(hole.x.signum() * 1.9, -0.1, -1.3) * r
            };
            carve(hole + Vec3::Z * r, hole - Vec3::Z * r, r, 0.4 * r);
            // A bear's runs out as wide as it begins.
            let open = match s.sight {
                AnimalEye::Bear => 0.85,
                AnimalEye::Hyena => 0.78,
                _ => 0.55,
            };
            carve(hole, hole + slit, open * r, 0.4 * r);
            if s.sight == AnimalEye::Hyena {
                let end = vec3(hole.x.signum() * 1.95, 2.30, -1.40) * r;
                carve(hole + slit, hole + end, 0.50 * r, 0.3 * r);
            }
        }
        // The cleft from the nose down to the lip.
        let from = vec3(0.0, hole.y - r, hole.z - 4.0 * r);
        let cleft: Vec<Vec3> = (0..=if s.name == "red fox" { 4 } else if s.dog.is_some() { 5 } else { 6 })
            .map(|i| {
                let a = 0.10 + 0.17 * i as f32;
                surface(&skull, from, vec3(0.0, -a.sin(), a.cos()))
            })
            .collect();
        for w in cleft.windows(2) {
            // On a fox it is a mere crease in the white.
            let fine = match s.name {
                "red fox" => 0.09,
                "spotted hyena" => 0.25,
                _ => 0.26,
            };
            carve(w[0], w[1], fine * r, 0.3 * r);
        }
        let ([front, corner], deep) = (s.lips.0.map(v), s.lips.1);
        let ahead = if s.dog.is_some() { Vec3::Z } else { (front - corner).normalize() };
        let lip: Vec<Vec3> = (-14..=14)
            .map(|i| {
                let a = i as f32 / 14.0;
                let mut from = front.lerp(corner, a.abs().powf(1.6));
                let mut down = 0.0;
                // The upper lip hangs over the lower one on either side.
                let hang = match s.sight {
                    AnimalEye::Wolf if s.dog.is_some() => 0.0,
                    AnimalEye::Wolf => 0.0045,
                    _ => 0.0,
                };
                let back = a.abs().powf(1.6);
                from.y -= hang * (back * std::f32::consts::PI).sin();
                // Under the nose of a dog it stands like an A, then it
                // follows the lower edge of the flews.
                if let Some(look) = &s.dog {
                    let deep = look.flews * smooth(0.04, 0.42, a.abs());
                    from.y = front.y + (corner.y - front.y) * back.max(deep);
                    from.x = a.signum() * 21.0 * look.skull.big * smooth(0.04, 0.42, a.abs());
                    down = 0.8 * smooth(0.10, 0.45, a.abs());
                }
                let round = (a * 5.0).clamp(-1.5, 1.5);
                surface(&skull, from, Vec3::X * round.sin() + ahead * round.cos() - Vec3::Y * down)
            })
            .collect();
        for (i, w) in lip.windows(2).enumerate() {
            let out = ((i as f32 - 13.5) / 14.0).abs();
            // A dog's runs out to a point at its corner.
            let thin = if s.sight == AnimalEye::Wolf || matches!(s.name, "coyote" | "red fox" | "cartoon fox" | "spotted hyena") {
                let (from, to, less) = if s.dog.is_some() { (0.15, 0.50, 0.94) } else { (0.70, 1.0, 0.72) };
                1.0 - less * smooth(from, to, out)
            } else {
                1.0
            };
            let fine = if s.dog.is_some() { 0.55 } else { 1.0 };
            // Under hanging lips its corner does not show.
            if out > 0.18 && s.dog.is_some_and(|look| look.folds.is_some()) {
                continue;
            }
            carve(w[0], w[1], deep * thin * fine, deep);
        }
        if !s.cuts.is_empty() {
            hollows.clear();
        }
        for &(on, a, b, ra, rb, wide, soft) in &s.cuts {
            for side in 0..if matches!(on, On::Mid(_)) { 1 } else { 2 } {
                let at = |p| if side == 0 { v(p) } else { mirror(v(p)) };
                hollows.push(Flesh {
                    bone: bone::HEAD,
                    a: at(a),
                    b: at(b),
                    ra,
                    rb,
                    wide,
                    soft,
                    flush: false,
                });
            }
        }
        // The creases of a wrinkled face, seen from inside the skull.
        if let Some(look) = &s.dog {
            let set = |p: Vec3| v(look.skull.at([p.x, p.z, p.y]));
            let inside = look.inside();
            let big = look.skull.big;
            for (deep, line) in look.creases() {
                let end = line.len() - 1;
                let bed: Vec<(Vec3, Vec3, f32)> = (0..=end * 6)
                    .map(|i| {
                        // Bent smoothly through its points, and running out
                        // to nothing.
                        let (k, t) = ((i / 6).min(end - 1), i as f32 / 6.0);
                        let t = t - k as f32;
                        let [a, b, c, d] =
                            [k.max(1) - 1, k, k + 1, (k + 2).min(end)].map(|k| line[k]);
                        let p = b
                            + ((c - a) + ((a * 2.0 - b * 5.0 + c * 4.0 - d) + (b * 3.0 - a - c * 3.0 + d) * t) * t)
                                * (0.5 * t);
                        let left = (end * 6 - i) as f32 / 6.0;
                        let from = if line[0].x == 0.0 { 1.0 } else { smooth(-0.3, 1.0, i as f32 / 6.0) };
                        let deep = deep * big * smooth(-0.3, 1.6, left) * from;
                        let out = (set(p) - set(inside)).normalize();
                        // Met from outside, as the throat within is hollow.
                        let mut on = set(p) + out * 0.05;
                        for _ in 0..80 {
                            let d = field(&skull, on);
                            if d < 0.0005 {
                                break;
                            }
                            on -= out * (0.7 * d).max(0.0005);
                        }
                        (on, out, deep)
                    })
                    .collect();
                // A furrow with rounded edges, and the slit at its bottom.
                for (up, r, soft) in [(0.30, 0.75, 0.45), (-0.42, 0.40, 0.25)] {
                    if up < 0.0 && deep < 5.0 {
                        continue;
                    }
                    for w in bed.windows(2) {
                        let [(a, ra), (b, rb)] =
                            [w[0], w[1]].map(|(on, out, deep)| (on + out * up * deep, r * deep));
                        let sides = if a.x + b.x == 0.0 { 1 } else { 2 };
                        for (a, b) in [(a, b), (mirror(a), mirror(b))].into_iter().take(sides) {
                            hollows.push(Flesh {
                                bone: bone::HEAD,
                                a,
                                b,
                                ra,
                                rb,
                                wide: FOLD,
                                soft: soft * ra.min(rb) / r,
                                flush: false,
                            });
                        }
                    }
                }
            }
        }
        let mut plan = Self {
            name: s.name,
            seed,
            bones,
            flesh,
            hollows,
            legs,
            mass: s.mass,
            hip: s.hind[0][1],
            mouth: v(s.mouth),
            eyes: [eye, mirror(eye)],
            eye_radius: s.eye_radius,
            sight: s.sight,
            gaze: v(s.gaze),
            lean: s.lean,
            ribs: s.ribs,
            antlers: Vec::new(),
            locks: Vec::new(),
            ear: s.ear_cup,
            easy: s.easy,
            // A wolf on the watch holds its head well above its back.
            high: match s.sight {
                AnimalEye::Wolf => [-0.25, -0.05, 0.54],
                AnimalEye::Mouse => [-0.06, -0.05, 0.06],
                // Nose a little down, so that the eyes look over it.
                _ => [-0.16, -0.05, 0.36],
            },
            graze: s.graze,
            bow: s.bow,
            flag: s.flag,
            gaits: s.gaits,
            skin: Skin {
                dog: s.dog,
                ..Skin::wild(seed, s.coat)
            },
            paws: Some(s.paws),
            whiskers: (v(s.whiskers.0), s.whiskers.1),
        };
        plan.pads();
        plan.sockets();
        plan.flush();
        plan.run_on();
        plan.scale(s.size * (0.95 + 0.10 * dice(seed, 3)));
        plan
    }

    /// The toes of one leg: knuckle, middle joint, tip and radius of each.
    pub(crate) fn toes(&self, leg: usize) -> Vec<([Vec3; 3], f32)> {
        let Some(paws) = self.paws else {
            return Vec::new();
        };
        let paw = paws[usize::from(leg >= 2)];
        let b = self.bones[self.legs[leg].foot];
        if self.velvet() {
            return self.digits(leg);
        }
        let n = f32::from(paw.toes);
        (0..paw.toes)
            .map(|i| {
                // -1 the inner toe, 1 the outer one; the middle ones reach
                // furthest.
                let u = 2.0 * f32::from(i) / (n - 1.0) - 1.0;
                let half = paw.wide * 0.5 - paw.toe;
                let out = Vec3::X * u * half * b.head.x.signum();
                let back = Vec3::NEG_Z * u * u * paw.toe * if n > 4.0 { 1.5 } else { 1.9 };
                let r = paw.toe * (1.0 - 0.10 * u.abs());
                let tip = vec3(b.tail.x, r * 0.92, b.tail.z - r) + out + back;
                let knuckle = b.head + out * 0.72 + back * 0.6;
                let mid = knuckle.lerp(tip, 0.55) + Vec3::Y * r * 0.55;
                ([knuckle, mid, tip], r)
            })
            .collect()
    }

    /// Whether it walks on the round, soft paws of a cat.
    pub(crate) fn velvet(&self) -> bool {
        self.paws.is_some() && matches!(self.skin.wild, Some(Wild::Cat(_)))
    }

    /// One real millimetre of a lynx's paw on this cat's.
    fn paw_mm(&self, leg: usize) -> f32 {
        let hind = usize::from(leg >= 2);
        self.paws.map_or(0.001, |p| p[hind].wide / [66.9, 61.6][hind])
    }

    /// The four toes of a cat: where the long bones of the foot end, the joint
    /// that stands up, and the last joint over the pad. The bones are as long
    /// as those of an Iberian lynx (Digital atlas of the skeleton of *Lynx
    /// pardinus*), first the inner toe; on other cats they grow with the
    /// breadth of the paw. The claw lies folded back beside the last joint.
    /// How far the toes spread is read off photographs of paws from the front.
    fn digits(&self, leg: usize) -> Vec<([Vec3; 3], f32)> {
        const FIRST: [[f32; 4]; 2] = [[22.2, 26.4, 24.9, 20.1], [22.8, 27.6, 26.1, 20.8]];
        const SECOND: [[f32; 4]; 2] = [[15.7, 20.0, 19.8, 14.9], [15.9, 19.8, 19.1, 14.6]];
        /// How far the long bones before them end behind the longest.
        const SHORT: [[f32; 4]; 2] = [[7.0, 0.0, 2.0, 9.0], [5.8, 0.0, 1.6, 7.6]];
        let (b, mm, k) = (self.bones[self.legs[leg].foot], self.paw_mm(leg), usize::from(leg >= 2));
        let side = b.head.x.signum();
        // A lynx spreads its toes on the snow; the others carry them closed.
        let spread = if matches!(self.skin.wild, Some(Wild::Cat(crate::cat_coat::Cat::Lynx))) { 0.34 } else { 0.20 };
        (0..4)
            .map(|i| {
                let out = [-1.0, -0.34, 0.34, 1.0][i];
                let r = [8.9, 9.4, 9.3, 8.7][i] * mm;
                let knuckle = b.head + vec3(side * out * 11.5 * mm, 0.0, -SHORT[k][i] * mm);
                let (first, long) = (FIRST[k][i] * mm, SECOND[k][i] * mm);
                // The first bone lies so that the pad under the last joint
                // comes down to the ground; under the weight the toes lie flat.
                let dip = ((0.93 * r + 0.50 * long - knuckle.y) / first).clamp(-0.92, 0.30);
                let level = (1.0 - dip * dip).sqrt();
                let mid = knuckle + vec3(side * out * spread * level, dip, 0.94 * level) * first;
                let way = vec3(side * out * spread, 0.0, 0.94);
                let drop = (mid.y - 0.93 * r).clamp(0.3 * long, 0.92 * long);
                ([knuckle, mid, mid - Vec3::Y * drop + way.normalize() * (long * long - drop * drop).sqrt()], r)
            })
            .collect()
    }

    /// Flesh of a cat's paw: every toe round and apart from the next, skin
    /// between their roots, and the broad pad under the knuckles.
    fn velvet_paw(&mut self, leg: usize) {
        let (foot, mm) = (self.legs[leg].foot, self.paw_mm(leg));
        let b = self.bones[foot];
        let mut put = |a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32, soft: f32| {
            self.flesh.push(Flesh { bone: foot, a, b, ra: ra * mm, rb: rb * mm, wide, soft: soft * mm, flush: false });
        };
        let knuckle = b.head;
        // From the long bones over the knuckles, with the skin between the toes.
        put(knuckle - vec3(0.0, 2.0, 6.0) * mm, knuckle + vec3(0.0, -6.5, 22.0) * mm, 12.0, 8.2, 1.95, 7.0);
        // The four long bones fan out towards the toes, so that the leg widens
        // into the paw.
        let cannon = self.legs[leg].cannon;
        let top = self.bones[cannon].head;
        let from = top.lerp(knuckle, if leg < 2 { 0.20 } else { 0.52 });
        for (a, b, ra, rb, wide) in [
            (from, from.lerp(knuckle, 0.55), 8.5, 10.5, 1.55),
            (from.lerp(knuckle, 0.55), knuckle, 10.5, 12.5, 1.95),
        ] {
            self.flesh.push(Flesh { bone: cannon, a, b, ra: ra * mm, rb: rb * mm, wide, soft: 9.0 * mm, flush: false });
        }
        let mut put = |a: Vec3, b: Vec3, ra: f32, rb: f32, wide: f32, soft: f32| {
            self.flesh.push(Flesh { bone: foot, a, b, ra: ra * mm, rb: rb * mm, wide, soft: soft * mm, flush: false });
        };
        // The pad in three lobes.
        for x in [-9.0, 0.0, 9.0f32] {
            let at = vec3(knuckle.x + x * mm, 8.5 * mm, knuckle.z + (1.0 - 0.45 * x.abs()) * mm);
            put(at, at + vec3(0.0, 0.0, 8.0) * mm, 8.5, 7.5, 1.0, 4.0);
            // It hangs on the knuckles.
            put(at, knuckle + vec3(0.8 * x, -4.0, -1.0) * mm, 8.5, 9.0, 1.0, 5.0);
        }
        for ([a, b, c], r) in self.digits(leg) {
            let r = r / mm;
            let mut put = |a: Vec3, b: Vec3, ra: f32, rb: f32, soft: f32| {
                self.flesh.push(Flesh { bone: foot, a, b, ra: ra * mm, rb: rb * mm, wide: 1.0, soft: soft * mm, flush: false });
            };
            put(a, b, 0.78 * r, 0.88 * r, 4.0);
            put(b, c, 0.88 * r, 0.93 * r, 2.5);
            // The pad, and the end of the toe over the drawn-in claw.
            put(c - Vec3::Z * 1.5 * mm, c + vec3(0.0, 2.0, 3.0) * mm, 0.93 * r, 0.80 * r, 2.5);
        }
    }

    /// What a place on the sole of a cat is: 1 on a bare pad, 0 in the fur
    /// between them.
    pub(crate) fn sole_of(&self, bone: usize, at: Vec3, normal: Vec3) -> Option<f32> {
        let leg = self.legs.iter().position(|l| l.foot == bone)?;
        let mm = self.paw_mm(leg);
        if !self.velvet() || at.y > 12.0 * mm {
            return None;
        }
        let round = |c: Vec3, x: f32, z: f32| vec3((at.x - c.x) / x, 0.0, (at.z - c.z) / z).length() / mm;
        let knuckle = self.bones[bone].head;
        let toes = self.digits(leg).iter().map(|t| round(t.0[2], 6.2, 7.6)).fold(9.0, f32::min);
        let near = toes.min(round(knuckle + Vec3::Z * 3.0 * mm, 15.5, 9.5));
        Some(smooth(1.12, 0.92, near) * smooth(-0.35, -0.60, normal.y))
    }

    /// Toes and pads.
    fn pads(&mut self) {
        let Some(paws) = self.paws else { return };
        if self.velvet() {
            (0..4).for_each(|leg| self.velvet_paw(leg));
            return;
        }
        for leg in 0..4 {
            let (l, paw) = (self.legs[leg], paws[usize::from(leg >= 2)]);
            for ([a, b, c], r) in self.toes(leg) {
                for (p, q, ra, rb) in [(a, b, r * 0.95, r), (b, c, r, r * 0.92)] {
                    self.flesh.push(Flesh {
                        bone: l.foot,
                        a: p,
                        b: q,
                        ra,
                        rb,
                        wide: 1.0,
                        soft: r * if paw.claw > 0.0 { 0.35 } else { 0.8 },
                        flush: false,
                    });
                }
            }
            // Where the claws are drawn in, fur and flesh close over the toes:
            // one wedge with shallow furrows in it.
            if paw.claw <= 0.0 {
                let (b, r) = (self.bones[l.foot], paw.toe);
                self.flesh.push(Flesh {
                    bone: l.foot,
                    a: b.head + Vec3::Y * r * 0.2,
                    b: vec3(b.tail.x, r * 1.12, b.tail.z - r * 1.9),
                    ra: r * 1.45,
                    rb: r * 1.02,
                    wide: 0.40 * paw.wide / r,
                    soft: r * 0.9,
                    flush: false,
                });
            }
            // The palm, then the sole behind it where the animal stands on it.
            let k = self.bones[l.foot].head;
            let r = paw.toe * 1.15;
            let at = vec3(k.x, r, k.z);
            let ball = Flesh {
                bone: l.foot,
                a: at,
                b: at + Vec3::Z * r * 0.3,
                ra: r,
                rb: r,
                wide: (paw.wide * 0.46 / r).max(1.0),
                soft: r * 0.6,
                flush: false,
            };
            self.flesh.push(ball);
            if l.sole {
                let heel = self.bones[l.cannon].head;
                let h = paw.wide * 0.30;
                self.flesh.push(Flesh {
                    bone: l.cannon,
                    a: vec3(heel.x, h, heel.z - h * 0.5),
                    b: vec3(k.x, r * 1.1, k.z),
                    ra: h,
                    rb: r * 1.1,
                    wide: 1.15,
                    soft: r,
                    flush: false,
                });
            }
        }
    }

    /// Claws and whiskers: hard, thin things with an edge of their own.
    pub(crate) fn trim(&self, body: &mut Body, fine: f32) {
        for leg in 0..4 {
            let Some(paws) = self.paws else { break };
            let long = paws[usize::from(leg >= 2)].claw;
            if long <= 0.0 {
                continue;
            }
            for ([_, mid, tip], r) in self.toes(leg) {
                let ahead = ((tip - mid) * vec3(1.0, 0.0, 1.0)).normalize_or(Vec3::Z);
                let root = tip + Vec3::Y * r * 0.42 + ahead * r * 0.45;
                let low = root.y - 0.1 * r;
                // A quarter of an arc that ends just over the ground.
                let at = move |t: f32| {
                    root + ahead * long * (1.35 * t).sin() * 0.95
                        - Vec3::Y * low.min(long * 0.8) * t.powf(1.8)
                };
                let first = body.vertices.len();
                Self::spike(body, self.legs[leg].foot, (0.30 * r).max(0.10 * long), fine, 0.40, at, |t| {
                    self.skin.claw().lerp(self.skin.claw() * 2.6, t * t)
                });
                let goes = self.claw_goes(leg, tip);
                for v in &mut body.vertices[first..] {
                    (v.bones, v.weights) = goes;
                }
            }
        }
        let (root, long) = self.whiskers;
        if long <= 0.0 {
            return;
        }
        if self.sight == AnimalEye::Lynx {
            // A brush of long black hair on the tip of each ear.
            let ink = vec3(0.016, 0.013, 0.012);
            for i in 0..90u64 {
                let own = |k: u64| dice(self.seed + 43, i * 4 + k) - 0.5;
                let id = if i % 2 == 0 { bone::EAR_L } else { bone::EAR_R };
                let ear = self.bones[id];
                let up = (ear.tail - ear.head).normalize();
                let tall = ear.head.distance(ear.tail);
                let stray = vec3(own(0), own(1), own(2));
                let from = ear.tail + (stray * 0.10 - up * (0.06 + 0.10 * own(3))) * tall;
                let far = tall * (0.46 + 0.44 * own(3));
                let at = move |t: f32| {
                    // They run together to one thin point that leans out and back.
                    from + (up * t - stray * (0.16 * t - 0.12 * t * t) + vec3(0.10 * ear.tail.x.signum(), 0.0, -0.16) * t * t) * far
                };
                Self::spike(body, id, 0.0042 * tall, fine * 0.3, 0.6, at, |_| ink);
            }
        }
        let small = matches!(self.name, "coyote" | "red fox" | "cartoon fox");
        // Those of a dog are fine, and few are seen.
        let (count, thin) = match self.sight {
            // Black and long on a fox and a coyote.
            _ if self.name == "red fox" => (32, 0.0019),
            _ if small => (36, 0.0026),
            AnimalEye::Wolf => (24, 0.0016),
            AnimalEye::Raccoon => (30, 0.0020),
            AnimalEye::Hare => (36, 0.0008),
            AnimalEye::Squirrel => (36, 0.0012),
            AnimalEye::Mouse => (54, 0.0007),
            AnimalEye::Bear => (12, 0.0030),
            AnimalEye::Hyena => (30, 0.0010),
            AnimalEye::Lynx => (26, 0.001_1 / self.skin.size),
            _ if self.masked().is_some() => (44, 0.001_5 / self.skin.size),
            _ if matches!(self.skin.wild, Some(Wild::Cat(_))) => (30, 0.0015),
            _ => (36, 0.0045),
        };
        for i in 0..count {
            let own = |k: u64| dice(self.seed + 41, i * 4 + k);
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            let (row, col) = ((i / 2 % 3) as f32 - 1.0, (i / 6) as f32 / 5.0);
            // Three rows on each side, the longest at the back.
            // A dog's stand far apart, along the whole lip.
            let wide = if small {
                1.1
            } else if self.sight == AnimalEye::Wolf {
                2.2
            } else {
                1.0
            };
            let high = if self.sight == AnimalEye::Mouse { 0.065 } else { 0.05 };
            let from = root + vec3(0.0, row * high, -col * 0.13) * long * wide;
            let from = vec3(0.0, from.y, from.z);
            let from = if self.masked().is_some() {
                self.dot(s, (i / 2 % 4) as f32 - 1.0, (i / 8) as f32 / 4.0)
            } else {
                surface(&self.on(bone::HEAD), from, Vec3::X * s)
            };
            let far = long * (0.45 + 0.55 * col) * (0.8 + 0.3 * own(0));
            let way = vec3(
                s * (0.9 + 0.2 * own(1)),
                row * 0.22 + 0.15 * own(2) - 0.1,
                0.30 - 0.75 * col,
            )
            .normalize();
            // A lion's are swept back.
            let way = if self.masked().is_some() {
                vec3(s * 0.85, 0.42 * own(2) - 0.18 - 0.05 * row, -0.55 * col - 0.5 * own(1)).normalize()
            } else {
                way
            };
            // A cat's droop, each in its own way.
            let (way, far, sag) = if self.sight.is_cat() {
                (
                    (way - Vec3::Y * (0.10 + 0.30 * own(3))).normalize(),
                    far * (0.55 + 0.5 * own(3)),
                    if self.masked().is_some() { 0.16 } else { 0.30 },
                )
            } else if self.name == "red fox" {
                // Long and nearly straight, swept back along the cheek.
                let back = 0.10 - 0.95 * col - 0.35 * own(2);
                (
                    vec3(s * (0.75 + 0.25 * own(1)), 0.10 * row + 0.16 * own(3) - 0.04, back).normalize(),
                    far * (0.75 + 0.55 * own(3)),
                    0.20,
                )
            } else if self.sight == AnimalEye::Mouse {
                // The upper rows stand up, the lowest hangs.
                ((way + Vec3::Y * (row * 0.42 + 0.25 * own(3) - 0.10)).normalize(), far * (0.6 + 0.5 * own(3)), 0.12)
            } else {
                (way, far, 0.16)
            };
            let at = move |t: f32| from + (way * t + vec3(0.0, -sag, -0.14) * t * t) * far;
            // Those above are black on a mouse, those below white.
            let tint = if self.sight == AnimalEye::Mouse && row >= 0.0 && (row > 0.0 || own(3) < 0.5) {
                vec3(0.030, 0.024, 0.021)
            } else {
                self.skin.whisker()
            };
            Self::spike(body, bone::HEAD, thin * long, fine * 0.4, 0.5, at, |_| tint);
        }
    }

    /// A round tube that runs out to a point, fixed to one bone.
    fn spike(
        body: &mut Body,
        bone: usize,
        radius: f32,
        fine: f32,
        rough: f32,
        at: impl Fn(f32) -> Vec3,
        colour: impl Fn(f32) -> Vec3,
    ) {
        let (round, along) = ((10.0 * fine) as usize + 4, (10.0 * fine) as usize + 4);
        Self::sheet(body, round, along, false, |u, t| {
            let way = (at(t + 0.01) - at(t - 0.01)).normalize_or(Vec3::Z);
            let side = lie(Vec3::X, way);
            let (y, x) = (u * std::f32::consts::TAU).sin_cos();
            let n = side * x + way.cross(side) * y;
            Vertex {
                pos: at(t) + n * radius * (1.0 - 0.94 * t * t),
                normal: n,
                colour: colour(t),
                rough,
                hair: 0.0,
                grain: way,
                loose: 0.0,
                bones: [bone as u8, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            }
        });
    }
}
