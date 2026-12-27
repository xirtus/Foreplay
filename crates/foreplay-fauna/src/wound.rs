//! A bite, claw or blade at any place of any four-legged animal, standing, running or dragged:
//! skin that is sheared and peels, fat and flesh that tear along their fibres down to the bone,
//! and blood.
//!
//! All of it is worked out on the body at rest and drawn where the body is, so a wound goes with
//! an animal that moves. What the teeth hold, what weighs on it and the ground are turned back to
//! the body at rest.

use crate::coat::{noise, smooth};
use crate::flesh::{Body, each};
use crate::gait::Pose;
use crate::plan::Plan;
use crate::unlace::Under;
use bevy_math::{Affine3A, Quat, Vec2, Vec3, Vec3A, vec2, vec3};
use foreplay_rive::{Bit, Blood, Drop, Grain, Hold, Meat, Raw, Rive, Sheet, Stuff, Voxels};
use std::cell::RefCell;
use std::collections::HashMap;
use std::f32::consts::PI;

/// How finely a wound is made, as parts of its half width.
#[derive(Clone, Copy, Debug)]
pub struct Detail {
    pub skin: f32,
    pub flesh: f32,
    /// Of the surface of torn flesh.
    pub fine: f32,
    /// Of the skin, in a second.
    pub steps: f32,
    /// About how many points of flesh at most.
    pub most: usize,
}

impl Detail {
    /// About 700 points of skin and up to 800 of flesh.
    pub const GAME: Self = Self { skin: 1.0 / 12.0, flesh: 1.0 / 7.0, fine: 1.0 / 18.0, steps: 2000.0, most: 800 };
    pub const FILM: Self = Self { skin: 1.0 / 30.0, flesh: 1.0 / 14.0, fine: 1.0 / 45.0, steps: 6000.0, most: 20_000 };
}

/// What a face of a wound is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tissue {
    /// The outside of the hide, with its coat.
    Skin,
    /// Its white under side, and the edge where it was cut.
    Lining,
    /// Fat and red meat: the colour says which.
    Flesh,
    Bone,
    /// What closes off chest and belly from inside.
    Gut,
}

#[derive(Clone, Copy, Debug)]
pub struct Corner {
    pub pos: Vec3,
    pub normal: Vec3,
    /// Linear, with the blood on it.
    pub colour: Vec3,
    /// The same of skin without that blood.
    pub bare: Vec3,
    /// Where on the animal at rest it belongs, for its coat.
    pub rest: Vec3,
    /// On skin, where on the patch it is, from -1 to 1 both ways, as [`Wound::stain`] is laid.
    /// In flesh, metres across its fibres.
    pub on: Vec2,
    /// Metres of blood on it.
    pub wet: f32,
}

#[derive(Clone, Debug)]
pub struct Layer {
    pub tissue: Tissue,
    pub points: Vec<Corner>,
    pub faces: Vec<u32>,
}

/// Four bones and how much each holds a place.
type Held = ([u8; 4], [f32; 4]);

/// What a mouth has hold of: points, and where they are from the teeth, as the head is turned.
#[derive(Clone, Debug, Default)]
struct Grip {
    skin: Vec<(u32, Vec3)>,
    flesh: Vec<(u32, Vec3)>,
    /// Where on the patch it bit, and where the teeth were then, seen from the body at rest.
    on: Vec2,
    from: Vec3,
    /// How far it has let the cheek teeth in: 0 not yet, 1 most of the way round, 2 through.
    cuts: u8,
}

/// Mass removed by one bite (kg), conserving swallowed flesh/skin and dropped crumbs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WoundBite {
    pub skin_swallowed_kg: f32,
    pub skin_dropped_kg: f32,
    pub flesh_swallowed_kg: f32,
    pub flesh_dropped_kg: f32,
    pub pieces: u32,
    pub remaining_flesh_kg: f32,
}

impl WoundBite {
    /// Total skin and flesh mass swallowed in this bite (kg).
    pub fn total_swallowed_kg(&self) -> f32 {
        self.skin_swallowed_kg + self.flesh_swallowed_kg
    }

    /// Total skin and flesh crumb mass dropped in this bite (kg).
    pub fn total_dropped_kg(&self) -> f32 {
        self.skin_dropped_kg + self.flesh_dropped_kg
    }
}

pub struct Wound {
    under: Under,
    rest: Vec<Vec3>,
    /// Its middle, the way out, and the way the fibres run there, at rest.
    frame: [Vec3; 3],
    pub wide: f32,
    barrel: f32,
    /// Between the fangs of who bites, metres.
    pub jaw: f32,
    detail: Detail,
    rive: Rive,
    pub blood: Blood,
    meat: Meat,
    voxels: Voxels,
    /// The bones, and what closes the belly, under it.
    /// Where, facing, whether it is bone, its colour and how wet.
    floor: Vec<(Vec3, Vec3, bool, Vec3, f32)>,
    floor_faces: Vec<u32>,
    /// The drawn skin round it, and where on it each point of the patch is: a face, and the shares
    /// of its corners.
    part: Body,
    lies: Vec<([u32; 3], Vec3)>,
    /// Which vertices of the whole body the patch covers.
    covered: Vec<u32>,
    skin_on: Vec<Held>,
    flesh_on: Vec<Held>,
    /// The place of the patch over each place of the flesh.
    over: Vec<u32>,
    /// From rest to the world now, for each place of the skin and of the flesh.
    skin_way: Vec<Affine3A>,
    flesh_way: Vec<Affine3A>,
    /// Which place of the patch is its middle.
    first: usize,
    floor_on: Vec<Held>,
    colours: Vec<Vec3>,
    /// The surface of the flesh as it was last looked for, and what it was made from.
    shape: RefCell<Option<(Raw, [usize; 3], u32)>>,
    looks: RefCell<HashMap<[i32; 3], (Vec3, f32, Vec2, f32)>>,
    grip: Option<Grip>,
    /// The bones now.
    bones: Vec<Affine3A>,
    /// Blood that fell, in the world.
    pub drops: Vec<Drop>,
    /// Seconds since the last bite let go of loose pieces.
    idle: f32,
    /// Detached flesh/skin mass cleared during idle cleanup, waiting to be reported.
    dropped_idle: WoundBite,
}

fn bones_of(rest: &[Vec3], pose: &Pose) -> Vec<Affine3A> {
    pose.joints
        .iter()
        .zip(rest)
        .map(|(&(turn, start), &head)| Affine3A::from_rotation_translation(turn, start - turn * head))
        .collect()
}

/// The way of a place that hangs on these bones.
fn blend(bones: &[Affine3A], on: &Held) -> Affine3A {
    let mut all = Affine3A::ZERO;
    for (&b, &w) in on.0.iter().zip(&on.1) {
        if w > 0.0 {
            let m = &bones[b as usize];
            all.matrix3 += m.matrix3 * w;
            all.translation += m.translation * w;
        }
    }
    all
}

/// Whether a place at rest lies under the patch: its points, `side` metres apart, inside `wide`.
fn covers(whole: &[(Vec3, Vec2)], p: Vec3, side: f32, wide: f32) -> bool {
    let near = whole.iter().map(|w| (w.0.distance_squared(p), w.1)).min_by(|a, b| a.0.total_cmp(&b.0));
    near.is_some_and(|(far, on)| far < side * side && on.length() < wide)
}

/// The place of a skin nearest to `p`: which corners, their shares, and how far it is.
fn nearest(body: &Body, p: Vec3) -> Option<([u32; 3], Vec3, f32)> {
    let mut best: Option<([u32; 3], Vec3, f32)> = None;
    for t in body.indices.chunks(3) {
        let c = [t[0], t[1], t[2]];
        let q = c.map(|i| body.vertices[i as usize].pos);
        let (ab, ac, ap) = (q[1] - q[0], q[2] - q[0], p - q[0]);
        let n = ab.cross(ac);
        let all = n.length_squared();
        if all < 1e-16 {
            continue;
        }
        // Outside it, the shares are pressed back into the face: near enough.
        let v = ap.cross(ac).dot(n) / all;
        let w = ab.cross(ap).dot(n) / all;
        let on = vec3(1.0 - v - w, v, w).max(Vec3::ZERO);
        let on = on / on.element_sum();
        let far = (q[0] * on.x + q[1] * on.y + q[2] * on.z).distance(p);
        if best.is_none_or(|b| far < b.2) {
            best = Some((c, on, far));
        }
    }
    best
}

/// How much of its blood a place `far` from the middle of the patch keeps, 1 at the rim: the rest
/// of the animal takes none, so it runs out in the coat before that, further here and less far there.
fn soaks(rest: Vec3, far: f32) -> f32 {
    let p = rest * 95.0;
    let ragged = 0.5 + 0.25 * ((p.x + 1.7 * p.z).sin() * (1.3 * p.y).cos() + (2.3 * p.z - p.y).sin());
    smooth(0.97 - 0.24 * ragged, 0.80 - 0.24 * ragged, far)
}

fn bloody(colour: Vec3, thick: f32) -> Vec3 {
    let through = (vec3(-26.0e3, -100.0e3, -95.0e3) * thick).exp();
    (colour * through + vec3(0.036, 0.0022, 0.0020) * (1.0 - through)).max(Vec3::ZERO)
}

impl Wound {
    /// Whole flesh round the place of the skin nearest to `teeth`, ready to be bitten. `under` is
    /// [`Plan::under`] of the same animal: make it once for each kind and keep it. `jaw` is the way
    /// between the fangs of who bites, in metres: about 0.045 for a puma, 0.06 for a lioness.
    /// `body` is the animal as it is drawn, from [`Plan::grow`], whose skin the patch takes the place of.
    /// The patch reaches at most `wide` metres from its middle, less on a thin leg or neck.
    #[allow(clippy::too_many_arguments)]
    pub fn at(plan: &Plan, under: &Under, body: &Body, pose: &Pose, teeth: Vec3, jaw: f32, wide: f32, detail: Detail) -> Self {
        let rest: Vec<Vec3> = plan.bones.iter().map(|b| b.head).collect();
        let bones = bones_of(&rest, pose);
        // Where that is at rest: ask each bone, and believe the one that fits best.
        let to = |p: Vec3| blend(&bones, &plan.hung_on(p)).transform_point3(p);
        let fits = each(bones.len(), |b| {
            let back = bones[b].inverse();
            let mut p = back.transform_point3(teeth);
            for _ in 0..6 {
                p += back.transform_vector3(teeth - to(p)) * 0.8;
            }
            // A place far out in the air fits any bone.
            (p, to(p).distance(teeth) + under.deep(p).min(0.0).abs())
        });
        let mut middle = fits.iter().min_by(|a, b| a.1.total_cmp(&b.1)).map_or(teeth, |f| f.0);
        let out = |p: Vec3| {
            let e = 0.004;
            let d = |a: Vec3| under.deep(p - a * e) - under.deep(p + a * e);
            vec3(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)).normalize_or(Vec3::Y)
        };
        for _ in 0..24 {
            middle += out(middle) * under.deep(middle) * 0.7;
        }
        let up = out(middle);
        // How thick the body is there.
        let mut thick = 0.01;
        while thick < 2.0 * wide && under.deep(middle - up * thick) > 0.0 {
            thick += 0.01;
        }
        let wide = wide.min(0.75 * thick).max(1.2 * jaw);
        let barrel = (0.5 * thick).clamp(0.4 * wide, 2.0 * wide);
        let under = under.near(middle, 1.7 * wide);
        let along = under.fibre(middle - up * (0.25 * wide)).along;
        let along = (along - up * along.dot(up)).try_normalize().unwrap_or(up.any_orthonormal_vector());
        let side = up.cross(along);
        let frame = [middle, up, along];

        let part = body.part(|p| p.distance(middle) < 1.5 * wide);
        // The skin, unrolled from the body as from a barrel.
        let skin = 0.9 * under.skin();
        let surface = |p: Vec3| {
            let on = vec2((p - middle).dot(along), (p - middle).dot(side));
            let round = on.y / barrel;
            let way = up * round.cos() + side * round.sin();
            let axis = middle - up * barrel + along * on.x;
            // From outside inwards.
            let mut far = barrel + 0.6 * wide;
            for _ in 0..40 {
                let deep = under.deep(axis + way * far) + skin;
                if deep.abs() < 2e-4 {
                    break;
                }
                far += deep * 0.8;
                if far < -0.2 * barrel {
                    return None;
                }
            }
            let p = axis + way * far;
            let e = 0.003;
            let d = |a: Vec3| under.deep(p - a * e) - under.deep(p + a * e);
            let n = vec3(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)).normalize_or(way);
            if n.dot(way) < 0.1 || (under.deep(p) + skin).abs() > 0.003 {
                return None;
            }
            // On the skin as it is drawn.
            let (t, on, far) = nearest(&part, p)?;
            (far < 0.2 * wide).then(|| (t.iter().zip(on.to_array()).map(|(&i, w)| part.vertices[i as usize].pos * w).sum::<Vec3>(), n))
        };
        // A guess: skin as thick for its size as a zebra's. Peeling takes less where it is thin.
        let hide = Stuff { thick: skin.max(0.0008), peel: Stuff::HIDE.peel * (skin / 0.003).clamp(0.3, 1.5), ..Stuff::HIDE };
        let sheet = Sheet::patch(hide, frame, 1.12 * wide, detail.skin * wide, surface);
        let lies = each(sheet.rest.len(), |i| nearest(&part, sheet.rest[i].0).map_or(([0; 3], Vec3::X), |n| (n.0, n.1)));
        let skin_on = each(sheet.rest.len(), |i| plan.hung_on(sheet.rest[i].0));
        let mix = |(t, on): &([u32; 3], Vec3)| t.iter().zip(on.to_array()).map(|(&k, w)| part.vertices[k as usize].colour * w).sum::<Vec3>();
        let colours: Vec<Vec3> = lies.iter().map(mix).collect();
        let first = (0..sheet.rest.len()).min_by(|&a, &b| sheet.rest[a].2.length_squared().total_cmp(&sheet.rest[b].2.length_squared())).unwrap_or(0);
        let side_of = detail.skin * wide;
        let whole: Vec<(Vec3, Vec2)> = sheet.rest.iter().map(|r| (r.0, r.2)).collect();
        let covered = each(body.vertices.len(), |i| {
            let p = body.vertices[i].pos;
            p.distance(middle) < 1.3 * wide && covers(&whole, p, side_of, wide)
        });
        let covered = (0..covered.len() as u32).filter(|&i| covered[i as usize]).collect();
        let mut rive = Rive::new(vec![sheet]).at_steps(detail.steps);
        rive.yields = 0.10 * jaw;
        rive.rooted = true;

        // The flesh, down to bone or to the hollow of the belly.
        let floor = |p: Vec3| under.bone(p).min(-under.hollow(p));
        // A thin wall takes smaller pieces: two at least one behind the other.
        let mut deep = 0.0;
        while deep < wide && floor(middle - up * deep) > 0.0 {
            deep += 0.002;
        }
        let cell = (detail.flesh * wide).min((0.5 * deep).max(0.6 * detail.flesh * wide));
        let half = Vec3::splat(1.05 * wide);
        let deepest = 1.0 * wide;
        let fill = |cell: f32| Meat::fill(Grain::MUSCLE, (middle - half - up * (0.3 * wide), middle + half - up * (0.3 * wide)), cell, |p| {
            let q = p - middle;
            let down = -q.dot(up);
            let far = ((q + up * down).length() / wide).hypot((down / deepest).max(0.0));
            if far > 1.0 || under.deep(p) < 0.0 {
                return None;
            }
            let bone = floor(p);
            if bone < 0.0 {
                return None;
            }
            let f = under.fibre(p);
            Some(Bit { at: p, fibre: f.along, muscle: f.which as u32, bone, fast: far > 1.0 - 1.2 * detail.flesh })
        });
        let mut meat = fill(cell);
        // A game has only so much time for it: rather bigger pieces.
        if meat.at.len() > detail.most {
            meat = fill(cell * (meat.at.len() as f32 / detail.most as f32).cbrt());
        }
        let flesh_on = each(meat.rest.len(), |i| plan.hung_on(meat.rest[i].at));
        let over = each(meat.rest.len(), |i| {
            let p = meat.rest[i].at;
            (0..whole.len()).min_by(|&a, &b| whole[a].0.distance_squared(p).total_cmp(&whole[b].0.distance_squared(p))).unwrap_or(0) as u32
        });
        let fine = detail.fine * wide;
        let voxels = meat.voxels(fine, &|p| under.deep(p), &|p| floor(p) + 0.3 * fine);
        let (points, floor_faces) = crate::unlace::shapes::net(
            (middle - half * 1.1 - up * (0.3 * wide), middle + half * 1.1 - up * (0.3 * wide)),
            fine,
            |_, _| (0.0, ()),
            |(), p| floor(p).max(-under.deep(p)).max(p.distance(middle) - 1.4 * wide),
        );
        let floor = each(points.len(), |i| {
            let p = points[i];
            let e = 0.002;
            let d = |a: Vec3| floor(p + a * e) - floor(p - a * e);
            let n = vec3(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)).normalize_or(up);
            let bone = under.bone(p) < 0.3 * fine;
            // Shreds of flesh stay on the bone, and all of it is wet with blood.
            let c = |k: f32, s: u64| noise(p * k * (1.24 / plan.hip).min(3.0), s);
            let raw = 0.3 + 0.7 * smooth(-0.35, 0.45, c(22.0, 311) + 0.7 * c(75.0, 312) + 0.5 * c(210.0, 313));
            let colour = if bone { vec3(0.44, 0.27, 0.21).lerp(vec3(0.21, 0.030, 0.023), 0.75 * raw) } else { vec3(0.36, 0.15, 0.125).lerp(vec3(0.27, 0.05, 0.045), raw) };
            let film = 0.7e-5 + 2.0e-5 * smooth(-0.15, 0.8, c(14.0, 314) + 0.55 * c(47.0, 315) + 0.25 * c(150.0, 316));
            (p, n, bone, bloody(colour, film), film)
        });
        let floor_on = each(floor.len(), |i| plan.hung_on(floor[i].0));
        let mut new = Self {
            under,
            rest,
            frame,
            wide,
            barrel,
            jaw,
            detail,
            rive,
            blood: Blood::new(1.0),
            meat,
            voxels,
            floor,
            floor_faces,
            part,
            lies,
            covered,
            skin_on,
            flesh_on,
            over,
            skin_way: Vec::new(),
            flesh_way: Vec::new(),
            first,
            floor_on,
            colours,
            shape: RefCell::default(),
            looks: RefCell::default(),
            grip: None,
            bones,
            drops: Vec::new(),
            idle: 0.0,
            dropped_idle: WoundBite::default(),
        };
        new.goes(pose);
        new
    }

    /// Takes it along to where the animal is now.
    fn goes(&mut self, pose: &Pose) {
        self.bones = bones_of(&self.rest, pose);
        let skin = self.part.posed(pose);
        let rest = &self.rive.sheets[0].rest;
        // The bones turn it; where it is, the drawn skin says, which muscles push about.
        let mut off = Vec::with_capacity(rest.len());
        self.skin_way = (0..rest.len())
            .map(|i| {
                let mut m = blend(&self.bones, &self.skin_on[i]);
                let (t, on) = &self.lies[i];
                let now: Vec3 = t.iter().zip(on.to_array()).map(|(&k, w)| skin[k as usize].0 * w).sum();
                let by = now - m.transform_point3(rest[i].0);
                off.push(by);
                m.translation += Vec3A::from(by);
                m
            })
            .collect();
        self.flesh_way = self
            .flesh_on
            .iter()
            .zip(&self.over)
            .map(|(on, &i)| {
                let mut m = blend(&self.bones, on);
                m.translation += Vec3A::from(off[i as usize]);
                m
            })
            .collect();
    }

    /// Whether the hide at this place of the animal at rest is drawn by the wound: leave it out of
    /// the whole animal.
    pub fn covers(&self, rest: Vec3) -> bool {
        let whole: Vec<(Vec3, Vec2)> = self.rive.sheets[0].rest.iter().map(|r| (r.0, r.2)).collect();
        covers(&whole, rest, self.detail.skin * self.wide, self.wide)
    }

    /// The same for the vertices of the body it was made from. The patch goes on a little beyond them.
    pub fn covered(&self) -> &[u32] {
        &self.covered
    }

    /// Which way the fibres run on the animal at rest.
    pub fn fibres(&self) -> Vec3 {
        self.frame[2]
    }

    /// The middle of the patch on the animal at rest.
    pub fn middle(&self) -> Vec3 {
        self.frame[0]
    }

    /// Points of skin and of flesh.
    pub fn count(&self) -> [usize; 2] {
        [self.rive.sheets[0].at.len(), self.meat.at.len()]
    }

    fn place(&self) -> Affine3A {
        self.skin_way[self.first]
    }

    /// On the patch, metres from its middle, along the fibres and across.
    fn on(&self, p: Vec3) -> Vec2 {
        let [middle, up, along] = self.frame;
        let v = p - middle;
        let (across, out) = (v.dot(up.cross(along)), v.dot(up) + self.barrel);
        vec2(v.dot(along), self.barrel * across.atan2(out))
    }

    fn eaten(&self, i: usize) -> bool {
        let s = &self.rive.sheets[0];
        s.fast[i] && !s.tied[i]
    }

    /// Fangs go in and stay in: four holes that bleed, as when a hunter holds its prey by the throat.
    pub fn holds(&mut self, teeth: Vec3, turn: Quat) {
        self.lets_go();
        let c = self.on(self.place().inverse().transform_point3(teeth));
        let (w, r) = (0.5 * self.jaw, (0.10 * self.jaw).max(0.6 * self.detail.skin * self.wide));
        for at in [vec2(-w, 0.85 * w), vec2(w, 0.85 * w), vec2(-0.85 * w, -0.85 * w), vec2(0.85 * w, -0.85 * w)] {
            self.rive.sever(0, |p| (p - c - at).length() < r);
        }
        let news = self.rive.broke();
        self.blood.from(&news);
        self.grip = Some(self.gripped(teeth, turn, false));
    }

    /// The jaws close at this place of the world: on skin, and where that is gone already, on flesh.
    /// Then pull with [`Wound::step`]. Whether they got hold of anything.
    pub fn bites(&mut self, teeth: Vec3, turn: Quat) -> bool {
        self.lets_go();
        let grip = self.gripped(teeth, turn, true);
        let some = !grip.skin.is_empty() || !grip.flesh.is_empty();
        self.grip = Some(grip);
        some
    }

    fn gripped(&mut self, teeth: Vec3, turn: Quat, deep: bool) -> Grip {
        let back = self.place().inverse();
        let here = back.transform_point3(teeth);
        let s = &self.rive.sheets[0];
        let reach = 0.55 * self.jaw;
        // Not a shred that hangs on somewhere: then rather what lies under it.
        let hide = |i: usize| s.whole(i as u32).iter().filter(|o| **o).count() > 12;
        let mut shred = vec![false; s.at.len()];
        for i in (0..s.at.len()).filter(|&i| s.at[i].distance(here) < 1.5 * self.jaw) {
            shred[i] = !hide(i);
        }
        // Rather a little aside than where the patch ends, for there nothing gives way.
        let aside = |i: usize, end: f32| s.at[i].distance(here) + 1.2 * (0.8 * self.jaw - end).max(0.0);
        let ends: Vec<Vec2> = (0..s.at.len()).filter(|&i| s.fast[i]).map(|i| s.rest[s.root[i] as usize].2).filter(|p| p.distance(self.on(here)) < 3.0 * self.jaw).collect();
        let end = |i: usize| ends.iter().map(|e| e.distance(s.rest[s.root[i] as usize].2)).fold(self.wide, f32::min);
        let near = (0..s.at.len())
            .filter(|&i| !self.eaten(i) && !shred[i] && s.at[i].distance(here) < 3.0 * self.jaw)
            .map(|i| (i, aside(i, end(i))))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|n| n.0);
        let lies = near.map_or(here, |i| s.at[i]);
        let whole = near.is_some_and(|i| self.on(s.at[i]).distance(self.on(here)) < 0.45 * self.jaw && s.at[i].distance(here) < 1.5 * self.jaw);
        let off = |to: Vec3, p: Vec3| turn.inverse() * (to - p);
        let mut grip = Grip { on: self.on(here), from: here, ..Grip::default() };
        if whole {
            grip.on = near.map_or(grip.on, |i| s.rest[s.root[i] as usize].2);
            let own = s.grip(lies, self.frame[1], reach.max(1.5 * self.detail.skin * self.wide));
            grip.skin = own
                .into_iter()
                .filter(|&i| !s.fast[i as usize])
                .map(|i| {
                    let m = self.skin_way[s.root[i as usize] as usize];
                    // Drawn in between the teeth.
                    (i, off(m.transform_point3(s.at[i as usize]), m.transform_point3(lies)))
                })
                .collect();
        } else if deep {
            let m = &self.meat;
            let ends: Vec<Vec3> = m.rest.iter().filter(|b| b.fast).map(|b| b.at).collect();
            let aside = |i: usize| m.at[i].distance(here) + (0.8 * self.jaw - ends.iter().map(|e| e.distance(m.rest[i].at)).fold(self.wide, f32::min)).max(0.0);
            let first = (0..m.at.len())
                .filter(|&i| !m.gone[i] && !m.rest[i].fast && m.at[i].distance(here) < 1.5 * self.jaw)
                .map(|i| (i, aside(i)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|n| n.0);
            let Some(first) = first else {
                return grip;
            };
            let at = m.at[first];
            grip.flesh = m
                .grip(at, reach.max(1.4 * m.cell))
                .into_iter()
                .filter(|&i| !m.rest[i as usize].fast)
                .map(|i| {
                    let way = self.flesh_way[i as usize];
                    (i, off(way.transform_point3(self.meat.at[i as usize]), way.transform_point3(at)))
                })
                .collect();
            // The cheek teeth go through beside the hold and under it.
            let [_, up, along] = self.frame;
            let side = up.cross(along);
            let j = self.jaw;
            self.meat.shear(at + side * (0.5 * j), side + up * 0.25, along, [1.0 * j, 0.85 * j]);
            self.meat.shear(at - up * (0.6 * j), up, along, [0.9 * j, 0.75 * j]);
        }
        grip
    }

    /// The jaws open. What is loose falls; what was drawn far out of the wound comes off too.
    pub fn lets_go(&mut self) {
        if self.grip.as_ref().is_some_and(|g| !g.flesh.is_empty()) {
            self.meat.sheds(1.2 * self.jaw);
        }
        self.grip = None;
    }

    /// Whether what the teeth hold has come off the body.
    pub fn loose(&self) -> bool {
        let Some(g) = &self.grip else { return false };
        let s = &self.rive.sheets[0];
        let skin = g.skin.first().map(|&(i, _)| s.whole(i).iter().zip(&s.fast).all(|(o, f)| !(*o && *f)) && !self.tied(i));
        let flesh = g.flesh.first().map(|&(i, _)| self.meat.loose(i));
        match (skin, flesh) {
            (None, None) => false,
            (a, b) => a.unwrap_or(true) && b.unwrap_or(true),
        }
    }

    fn tied(&self, i: u32) -> bool {
        let s = &self.rive.sheets[0];
        s.whole(i).iter().zip(&s.tied).any(|(o, t)| *o && *t)
    }

    #[doc(hidden)]
    pub fn told(&self) -> String {
        let s = &self.rive.sheets[0];
        let Some(g) = &self.grip else { return "no grip".into() };
        let part = |i: u32| {
            let o = s.whole(i);
            let n = |f: &dyn Fn(usize) -> bool| (0..o.len()).filter(|&k| o[k] && f(k)).count();
            (n(&|_| true), n(&|k| s.fast[k]), n(&|k| s.tied[k]), s.at[i as usize].distance(s.rest[s.root[i as usize] as usize].0))
        };
        format!("cuts {} skin {} {:?} flesh {} {:?} wide {:.3} barrel {:.3}", g.cuts, g.skin.len(), g.skin.first().map(|x| part(x.0)), g.flesh.len(), g.flesh.first().map(|x| (self.meat.whole(x.0).iter().filter(|o| **o).count(), self.meat.loose(x.0))), self.wide, self.barrel)
    }

    /// Remaining uneaten flesh mass in kilograms.
    pub fn flesh_remaining_kg(&self) -> f32 {
        self.meat.remaining_kg()
    }

    /// Drains any detached flesh/skin mass cleared automatically during idle `step()` cleanup.
    pub fn take_dropped(&mut self) -> WoundBite {
        let mut out = std::mem::take(&mut self.dropped_idle);
        out.remaining_flesh_kg = self.meat.remaining_kg();
        out
    }

    /// Swallows what came off in the teeth and clears small detached crumbs, returning exact
    /// conserved masses in kilograms (including any prior uncollected idle drops).
    pub fn eats_conserved(&mut self) -> WoundBite {
        if !self.loose() {
            return WoundBite {
                remaining_flesh_kg: self.meat.remaining_kg(),
                ..WoundBite::default()
            };
        }
        let idle = std::mem::take(&mut self.dropped_idle);
        let g = self.grip.take().unwrap_or_default();
        let skin_swallowed_kg = g
            .skin
            .first()
            .map_or(0.0, |&(i, _)| self.rive.eat_kg(0, i));
        let flesh_swallowed_kg = g
            .flesh
            .first()
            .map_or(0.0, |&(i, _)| self.meat.eat_kg(i));
        // No shreds in the air.
        let (skin_dropped_kg, skin_pieces) = self.rive.crumbs_kg(12);
        self.meat.sheds(1.2 * self.jaw);
        let (flesh_dropped_kg, flesh_pieces) = self.meat.crumbs_kg(4, &[]);
        WoundBite {
            skin_swallowed_kg,
            skin_dropped_kg: skin_dropped_kg + idle.skin_dropped_kg,
            flesh_swallowed_kg,
            flesh_dropped_kg: flesh_dropped_kg + idle.flesh_dropped_kg,
            pieces: u32::from(skin_swallowed_kg > 0.0)
                + u32::from(flesh_swallowed_kg > 0.0)
                + skin_pieces
                + flesh_pieces
                + idle.pieces,
            remaining_flesh_kg: self.meat.remaining_kg(),
        }
    }

    /// Swallows what came off in the teeth: how many grams.
    pub fn eats(&mut self) -> f32 {
        self.eats_conserved().total_swallowed_kg() * 1000.0
    }

    /// Lets time pass. `pose` is the animal's own, now; `teeth` where the teeth that hold it are and
    /// how that head is turned; `ground` how high the ground is under a place.
    pub fn step(&mut self, time: f32, pose: &Pose, teeth: Option<(Vec3, Quat)>, ground: &(dyn Fn(Vec3) -> f32 + Sync)) {
        if !time.is_finite() || time < 0.0 {
            return;
        }
        self.goes(pose);
        let place = self.place();
        let back = place.inverse();
        let down = back.transform_vector3(Vec3::NEG_Y).normalize_or(Vec3::NEG_Y);
        let mut grip = self.grip.take();
        let (mut skin_holds, mut flesh_holds) = (Vec::new(), Vec::new());
        if let (Some(g), Some((teeth, turn))) = (&mut grip, teeth) {
            let far = back.transform_point3(teeth).distance(g.from);
            // Strained enough, it is sheared: first most of the way round, then the rest.
            if !g.skin.is_empty() && g.cuts == 0 && far > 0.45 * self.jaw {
                g.cuts = 1;
                self.around(g.on, back.transform_point3(teeth) - g.from);
            }
            if g.cuts == 1 && far > 2.2 * self.jaw {
                g.cuts = 2;
                let (on, jaw) = (g.on, self.jaw);
                // Beside the end of the patch, where a fold hides the skin, a rim stays on.
                let s = &self.rive.sheets[0];
                let ends: Vec<Vec2> = (0..s.at.len()).filter(|&i| s.fast[i]).map(|i| s.rest[s.root[i] as usize].2).filter(|p| p.distance(on) < 2.0 * jaw).collect();
                let rim = 1.5 * self.detail.skin * self.wide;
                self.rive.sever(0, |p| egg(p - on, jaw) < 1.0 && ends.iter().all(|e| e.distance(p) > rim));
            }
            if !g.flesh.is_empty() && g.cuts == 0 && far > 2.4 * self.jaw {
                g.cuts = 2;
                self.meat.snap(back.transform_point3(teeth), 1.7 * self.jaw);
            }
            let s = &self.rive.sheets[0];
            for &(i, off) in &g.skin {
                let m = self.skin_way[s.root[i as usize] as usize];
                skin_holds.push(Hold { sheet: 0, point: i, to: m.inverse().transform_point3(teeth + turn * off) });
            }
            for &(i, off) in &g.flesh {
                let m = self.flesh_way[i as usize];
                flesh_holds.push((i, m.inverse().transform_point3(teeth + turn * off)));
            }
        }
        self.grip = grip;
        // What hangs down lies on the body and on the ground, and goes into neither.
        let [middle, up, along] = self.frame;
        let axis = middle - up * self.barrel;
        let (barrel, wide) = (self.barrel, self.wide);
        let free = |home: Vec3, p: Vec3| {
            let mut best = (1.0, up);
            if p.distance(home) > 0.25 * wide {
                let v = p - axis;
                let v = v - along * v.dot(along);
                let room = v.length() - barrel;
                if room < 0.0 {
                    best = (room.max(-0.01), v.normalize_or(up));
                }
            }
            let at = place.transform_point3(p);
            // Where the body itself is pressed into soft ground, that does not push its skin off. Two
            // centimetres are for how skin sags: with less, the drag of a kill wore it through.
            let high = at.y - ground(at).min(place.transform_point3(home).y - 0.02) - 0.004;
            if high < best.0 {
                best = (high, -down);
            }
            best
        };
        let homes: Vec<Vec3> = self.rive.sheets[0].rest.iter().map(|r| r.0).collect();
        let deep: Vec<Vec3> = self.meat.rest.iter().map(|b| b.at).collect();
        // Skin and flesh do not touch each other's places: side by side.
        let (rive, meat) = (&mut self.rive, &mut self.meat);
        std::thread::scope(|side| {
            side.spawn(|| meat.step(time, down * 9.81, &flesh_holds, &|_, i, p| free(deep[i as usize], p)));
            rive.step(time, down * 9.81, &skin_holds, &|_, root, p| free(homes[root as usize], p));
        });
        let news = self.rive.broke();
        self.blood.from(&news);
        // Torn flesh bleeds over the nearest edge of the skin.
        let broke = self.meat.broke();
        if !broke.is_empty() {
            let s = &self.rive.sheets[0];
            let mut edge: Vec<u32> = s.open().into_iter().flatten().filter(|&i| !s.fast[i as usize]).collect();
            edge.dedup();
            let low = |i: u32| s.at[i as usize].dot(down);
            let wells: Vec<_> = broke
                .iter()
                .step_by(8)
                .filter_map(|p| edge.iter().copied().max_by(|&a, &b| (low(a) - s.at[a as usize].distance(*p)).total_cmp(&(low(b) - s.at[b as usize].distance(*p)))))
                .map(|point| foreplay_rive::Break { sheet: 0, point, web: false })
                .collect();
            self.blood.from(&wells);
        }
        self.blood.step(time, &[&self.rive.sheets[0]], down, &|_| f32::MIN);
        for mut d in std::mem::take(&mut self.blood.drops) {
            d.at = place.transform_point3(d.at);
            d.speed = place.transform_vector3(d.speed);
            self.drops.push(d);
        }
        for d in self.drops.iter_mut().filter(|d| !d.fell) {
            d.speed.y -= 9.81 * time;
            d.at += d.speed * time;
            let y = ground(d.at);
            if d.at.y < y {
                (d.at.y, d.fell) = (y, true);
            }
        }
        // Shreds that nobody holds are soon gone; keep their mass so conservation holds.
        self.idle += time;
        if self.idle > 1.0 && self.grip.is_none() {
            self.idle = 0.0;
            let (flesh_kg, flesh_n) = self.meat.crumbs_kg(usize::MAX, &[]);
            let (skin_kg, skin_n) = self.rive.crumbs_kg(usize::MAX);
            self.dropped_idle.flesh_dropped_kg += flesh_kg;
            self.dropped_idle.skin_dropped_kg += skin_kg;
            self.dropped_idle.pieces += flesh_n + skin_n;
        }
    }

    /// Most of the way round a bite of skin; it stays on where it is pulled towards.
    fn around(&mut self, on: Vec2, pull: Vec3) {
        let [_, up, along] = self.frame;
        let way = vec2(pull.dot(along), pull.dot(up.cross(along))).try_normalize().unwrap_or(Vec2::Y);
        let turn = way.y.atan2(way.x);
        let n = 14;
        let at = |k: usize| {
            let a = turn + 0.22 * PI + 1.56 * PI * k as f32 / n as f32;
            let v = vec2(a.cos(), a.sin());
            // Out to where the egg ends that way.
            on + v / egg(v, self.jaw)
        };
        let line: Vec<Vec2> = (0..=n).map(at).collect();
        for w in line.windows(2) {
            self.rive.shear_on(0, w[0], w[1]);
        }
    }

    /// The blood on the skin as a picture of the patch, `n` by `n`, in metres thick: finer than the
    /// corners are. [`Corner::on`] says where it goes.
    pub fn stain(&self, n: usize) -> Vec<f32> {
        let s = &self.rive.sheets[0];
        let half = 1.12 * self.wide;
        let k = n as f32 / (2.0 * half);
        let mut thick = vec![0.0f32; n * n];
        for m in &self.blood.marks {
            let t = s.faces[m.face as usize].map(|i| s.rest[s.root[i as usize] as usize].2);
            let c = (t[0] * m.on.x + t[1] * m.on.y + t[2] * m.on.z + Vec2::splat(half)) * k;
            let r = (m.wide * k).max(1.0);
            for y in (c.y - r).max(0.0) as usize..=((c.y + r) as usize).min(n - 1) {
                for x in (c.x - r).max(0.0) as usize..=((c.x + r) as usize).min(n - 1) {
                    let d = vec2(x as f32 + 0.5, y as f32 + 0.5).distance(c) / r;
                    let v = &mut thick[y * n + x];
                    *v = v.max(m.thick * smooth(1.0, 0.15, d));
                }
            }
        }
        thick
    }

    /// The skin where the animal is now, for a renderer of its own, and the frame of the patch there:
    /// its middle, the way out and along it, and how round the body is.
    pub fn laid(&self) -> (Rive, [Vec3; 3], f32) {
        let mut rive = self.rive.clone();
        let s = &mut rive.sheets[0];
        let ways = &self.skin_way;
        for (p, &r) in s.at.iter_mut().zip(&s.root) {
            *p = ways[r as usize].transform_point3(*p);
        }
        // What is eaten is one point, or its pieces would come apart again on their ways.
        let none = ways[self.first].transform_point3(self.frame[0]);
        (0..s.at.len()).filter(|&i| self.eaten(i)).for_each(|i| s.at[i] = none);
        for (r, m) in s.rest.iter_mut().zip(ways) {
            (r.0, r.1) = (m.transform_point3(r.0), m.transform_vector3(r.1).normalize_or(Vec3::Y));
        }
        let m = self.place();
        let [a, b, c] = self.frame;
        (rive, [m.transform_point3(a), m.transform_vector3(b).normalize(), m.transform_vector3(c).normalize()], self.barrel)
    }

    /// All of it in the world now, by tissue.
    pub fn layers(&self) -> Vec<Layer> {
        let mut all = self.skins();
        let any = self.open();
        if any {
            all.push(self.flesh());
            all.extend(self.floors());
        }
        all
    }

    /// Whether one can see in.
    pub fn open(&self) -> bool {
        let s = &self.rive.sheets[0];
        !s.open().is_empty()
    }

    fn skins(&self) -> Vec<Layer> {
        let s = &self.rive.sheets[0];
        let normals = s.normals();
        let ways = &self.skin_way;
        const N: usize = 256;
        let stain = self.stain(N);
        let half = 1.12 * self.wide;
        let corner = |i: usize, deep: f32| {
            let r = s.root[i] as usize;
            let on = s.rest[r].2 / half;
            let q = ((on * 0.5 + 0.5) * N as f32).clamp(Vec2::ZERO, Vec2::splat(N as f32 - 1.0));
            let wet = stain[q.y as usize * N + q.x as usize] * soaks(s.rest[r].0, s.rest[r].2.length() / self.wide);
            let n = ways[r].transform_vector3(normals[i]).normalize_or(Vec3::Y);
            Corner { pos: ways[r].transform_point3(s.at[i] - normals[i] * deep), normal: n, colour: self.colours[r], bare: self.colours[r], rest: s.rest[r].0, on, wet }
        };
        let gone = |t: &[u32; 3]| t.iter().any(|&i| self.eaten(i as usize)) && s.rest[s.root[t[0] as usize] as usize].2.length() < self.wide;
        let whole = |t: &[u32; 3]| holds(t.map(|i| s.rest[s.root[i as usize] as usize].0), t.map(|i| s.at[i as usize]), 0.5 * self.jaw);
        let shown: Vec<[u32; 3]> = s.faces.iter().filter(|t| !gone(t) && whole(t)).copied().collect();
        let thick = s.stuff.thick;
        let outer: Vec<Corner> = (0..s.at.len())
            .map(|i| {
                let c = corner(i, 0.0);
                Corner { colour: bloody(c.colour, c.wet), ..c }
            })
            .collect();
        let white = vec3(0.50, 0.26, 0.22);
        let mut inner: Vec<Corner> = (0..s.at.len())
            .map(|i| {
                let c = corner(i, thick);
                Corner { colour: bloody(white, 0.6 * c.wet), bare: white, normal: -c.normal, ..c }
            })
            .collect();
        let mut under: Vec<u32> = Vec::new();
        for t in &shown {
            if t.iter().any(|&i| !s.fast[i as usize] && !s.tied[i as usize]) || self.near_edge(t) {
                under.extend([t[0], t[2], t[1]]);
            }
        }
        // The cut through it.
        for [a, b] in s.open() {
            if self.eaten(a as usize) || self.eaten(b as usize) || !whole(&[a, b, b]) {
                continue;
            }
            let first = inner.len() as u32;
            let (p, q) = (corner(a as usize, 0.0), corner(b as usize, 0.0));
            let (r, u) = (corner(a as usize, thick), corner(b as usize, thick));
            let n = (q.pos - p.pos).cross(p.normal).normalize_or(p.normal);
            let red = bloody(vec3(0.30, 0.09, 0.075), 1.0e-5);
            inner.extend([p, q, r, u].map(|c| Corner { normal: n, colour: red, bare: red, ..c }));
            under.extend([0, 2, 1, 1, 2, 3].map(|k| first + k));
        }
        vec![
            Layer { tissue: Tissue::Skin, points: outer, faces: shown.into_iter().flatten().collect() },
            Layer { tissue: Tissue::Lining, points: inner, faces: under },
        ]
    }

    fn near_edge(&self, t: &[u32; 3]) -> bool {
        let s = &self.rive.sheets[0];
        t.iter().any(|&i| s.at[i as usize].distance(s.rest[s.root[i as usize] as usize].0) > 0.004)
    }

    fn flesh(&self) -> Layer {
        // What tore is looked for when something did, and now and then for what only slid apart.
        let mut last = self.shape.borrow_mut();
        let shape = self.meat.shape();
        match &mut *last {
            Some((raw, was, times)) if *was == shape && *times < 6 => {
                self.meat.moves(raw);
                *times += 1;
            }
            _ => *last = Some((self.meat.raw_from(&self.voxels), shape, 0)),
        }
        let Some((raw, ..)) = &*last else { unreachable!("made just now") };
        let ([middle, up, _], deep) = (self.frame, 0.6 * self.wide);
        let ways = &self.flesh_way;
        let k = 1.0 / (0.5 * self.detail.fine * self.wide);
        // Only what can be seen: torn, moved, or under a hole.
        let key = |p: Vec3| (p * k).floor().as_ivec3().to_array();
        let mut looks = self.looks.borrow_mut();
        let miss: Vec<usize> = (0..raw.rest.len()).filter(|&i| !looks.contains_key(&key(raw.rest[i]))).collect();
        let under = &self.under;
        let new = each(miss.len(), |j| {
            let i = miss[j];
            let (p, torn) = (raw.rest[i], raw.torn[i].min(1.0));
            let (colour, grain, on) = under.look(p, 1.0 - torn);
            // Fresh meat is wet all over; blood stands in its hollows, and the muzzle smears it.
            let n = |k: f32, s: u64| noise(p * k, s);
            let pool = n(14.0, 301) + 0.55 * n(47.0, 302) + 0.25 * n(150.0, 303);
            let low = (middle - p).dot(up) / deep;
            let film = 0.10e-5
                + 1.5e-5 * smooth(-0.05, 0.9, pool + 0.2 * torn)
                + 5.0e-5 * smooth(0.55, 1.25, low + 0.30 * pool)
                + 3.0e-5 * (1.0 - torn) * smooth(-0.15, 0.65, n(19.0, 304) + 0.6 * n(63.0, 305) + 0.3 * n(190.0, 306));
            (bloody(colour, film), grain, on, film)
        });
        for (i, l) in miss.into_iter().zip(new) {
            looks.insert(key(raw.rest[i]), l);
        }
        // What lies under whole skin is not to be seen, and must not come through it.
        let s = &self.rive.sheets[0];
        let mut open = vec![false; s.rest.len()];
        let lifted = |i: usize| !s.tied[i] && s.at[i].distance(s.rest[s.root[i] as usize].0) > 0.1 * self.jaw;
        for i in (0..s.at.len()).filter(|&i| self.eaten(i) || lifted(i)) {
            open[s.root[i] as usize] = true;
        }
        for _ in 0..2 {
            let was = open.clone();
            for t in &s.faces {
                let t = t.map(|i| s.root[i as usize] as usize);
                if t.iter().any(|&r| was[r]) {
                    t.iter().for_each(|&r| open[r] = true);
                }
            }
        }
        let seen = |t: &[u32; 3]| t.iter().any(|&i| (raw.torn[i as usize] > 0.4 && raw.rest[i as usize].distance(middle) < 0.8 * self.wide) || raw.at[i as usize].distance(raw.rest[i as usize]) > 0.15 * self.jaw || open[self.over[raw.of[i as usize] as usize] as usize]);
        // Nor what was pushed out against it from inside.
        let whole: Vec<(Vec3, Vec3, bool)> = (0..s.rest.len()).map(|r| {
            let m = &self.skin_way[r];
            (m.transform_point3(s.rest[r].0), m.transform_vector3(s.rest[r].1), !open[r])
        }).collect();
        // Where the fangs pressed the skin in, the flesh did not give way with it.
        let normals = s.normals();
        let dents: Vec<(Vec3, Vec3)> = (0..s.at.len()).filter(|&i| {
            let (p, n, _) = s.rest[s.root[i] as usize];
            !self.eaten(i) && (s.at[i] - p).dot(n) < -0.03 * self.jaw
        }).map(|i| {
            let m = &self.skin_way[s.root[i] as usize];
            (m.transform_point3(s.at[i]), m.transform_vector3(normals[i]).normalize_or(Vec3::Y))
        }).collect();
        // Skin that is still where it grew hides what is under it, also right beside a hole: where a
        // neck bends, flesh and skin do not go quite the same way.
        let skin: Vec<(Vec3, Vec3)> = (0..s.at.len()).filter(|&i| !self.eaten(i) && !lifted(i)).map(|i| {
            let m = &self.skin_way[s.root[i] as usize];
            (m.transform_point3(s.at[i]), m.transform_vector3(normals[i]).normalize_or(Vec3::Y))
        }).collect();
        let cell = 0.8 * self.detail.skin * self.wide;
        let (jaw, moved) = (self.jaw, &*raw);
        let buried: Vec<bool> = each(moved.at.len(), |i| {
            let p = ways[moved.of[i] as usize].transform_point3(moved.at[i]);
            let near = whole.iter().min_by(|a, b| a.0.distance_squared(p).total_cmp(&b.0.distance_squared(p)));
            near.is_some_and(|(q, n, closed)| *closed && (-0.04 * jaw..0.3 * jaw).contains(&(p - *q).dot(*n)))
                || dents.iter().any(|(q, n)| {
                    let (far, over) = (p.distance(*q), (p - *q).dot(*n));
                    far < 0.35 * jaw && over > (0.02 * jaw).max(0.6 * far)
                })
                || skin.iter().min_by(|a, b| a.0.distance_squared(p).total_cmp(&b.0.distance_squared(p))).is_some_and(|(q, n)| {
                    let still = moved.at[i].distance(moved.rest[i]) < 0.15 * jaw;
                    p.distance(*q) < if still { jaw } else { cell } && (p - *q).dot(*n) > -0.02 * jaw
                })
        });
        let seen = |t: &[u32; 3]| seen(t) && !t.iter().any(|&i| buried[i as usize]);
        let points = (0..raw.at.len())
            .map(|i| {
                let (rest, torn) = (raw.rest[i], raw.torn[i].min(1.0));
                let (colour, grain, on, wet) = looks[&key(rest)];
                let way = &ways[raw.of[i] as usize];
                let n = way.transform_vector3(raw.normal[i]).normalize_or(Vec3::Y);
                Corner {
                    pos: way.transform_point3(raw.at[i]) + n * 0.0014 * grain * torn,
                    normal: n,
                    colour,
                    bare: colour,
                    rest,
                    on,
                    wet,
                }
            })
            .collect();
        Layer { tissue: Tissue::Flesh, points, faces: raw.faces.iter().filter(|t| seen(t) && holds([raw.rest[t[0] as usize], raw.rest[t[1] as usize], raw.rest[t[2] as usize]], [raw.at[t[0] as usize], raw.at[t[1] as usize], raw.at[t[2] as usize]], 0.5 * self.jaw)).flatten().copied().collect() }
    }

    fn floors(&self) -> [Layer; 2] {
        let points: Vec<Corner> = self
            .floor
            .iter()
            .zip(&self.floor_on)
            .map(|(&(p, n, _, colour, wet), on)| {
                let way = blend(&self.bones, on);
                Corner { pos: way.transform_point3(p), normal: way.transform_vector3(n).normalize_or(Vec3::Y), colour, bare: colour, rest: p, on: Vec2::ZERO, wet }
            })
            .collect();
        let of = |want: bool| {
            let faces = self.floor_faces.chunks(3).filter(|t| self.floor[t[0] as usize].2 == want).flatten().copied().collect();
            Layer { tissue: if want { Tissue::Bone } else { Tissue::Gut }, points: points.clone(), faces }
        };
        [of(true), of(false)]
    }
}

/// Whether a face can still be whole: nothing in a body stretches to four times its length.
fn holds(was: [Vec3; 3], is: [Vec3; 3], least: f32) -> bool {
    (0..3).all(|k| {
        let j = (k + 1) % 3;
        let now = is[k].distance(is[j]);
        now < least || now < 4.0 * was[k].distance(was[j])
    })
}

/// 1 at the edge of a bite of skin, less inside: longer along the fibres than across.
fn egg(v: Vec2, jaw: f32) -> f32 {
    let a = v.y.atan2(v.x);
    let ragged = 1.0 + 0.10 * (3.0 * a + 1.0).sin() + 0.07 * (7.0 * a).sin();
    (v / vec2(1.25 * jaw, 0.95 * jaw)).length() / ragged
}
