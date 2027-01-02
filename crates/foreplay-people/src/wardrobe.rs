// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tailored clothes on a person: measured, cut, sewn and worn, with real folds
//! that never pass through each other (`foreplay-drape`). For a crowd, or
//! clothes that must cost next to nothing, take [`crate::LooseGarment`].

use crate::person::{Person, PersonError};
use bevy_math::{Vec2, Vec3};
use foreplay_anatomy::pose::{PoseSpec, affine_point, bone_index};
use foreplay_drape::{Body, Cloth, Design, Fabric, Measures, Sewn, Style, Top, dress, shirt, trousers};
use std::collections::HashSet;

/// What to cut.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cut {
    Shirt,
    Trousers,
    Dress,
    /// From a [`Design`], by [`Dressed::wear`].
    Made(Top),
}

/// One garment being worn.
#[derive(Clone, Debug)]
pub struct Worn {
    pub cut: Cut,
    /// Its pattern: where each corner lies on the flat cloth, hems and seams.
    pub sewn: Sewn,
    /// Its first point and first triangle in [`Dressed::cloth`].
    pub point: usize,
    pub triangle: usize,
    fabric: Fabric,
    /// Where an open front is buttoned, on the pattern: half the gap, and the heights.
    button: Option<(f32, [f32; 2])>,
    /// Its ends are held to the body: see [`Dressed::strap`].
    strapped: bool,
    /// Only at the wrists.
    cuffs: bool,
    /// A shirt cut to fit, and the height of the waistband it is tucked into.
    fitted: bool,
    tucked: Option<f32>,
}

/// A person's clothes.
#[derive(Clone, Debug)]
pub struct Dressed {
    pub cloth: Cloth,
    pub worn: Vec<Worn>,
    body: Body,
    /// Skin that gives way where arm and flank or both thighs press on each other: all but head and hands.
    soft: Vec<bool>,
    /// Which triangles of the skin are arm, from just under the shoulder down to the fingers.
    arms: Vec<bool>,
    /// Wears a top cut close, with set-in sleeves: only there two layers of cloth have to fit in.
    snug: bool,
    measures: Measures,
    /// How much of a shoe is round each point of the skin, metres.
    shoes: Vec<f32>,
    /// No waistband goes higher than this, metres: men wear theirs under the navel.
    highest: Option<f32>,
}

/// The top of the highest trousers of a man, as a share of his height: a few centimetres under the
/// navel, which is at 0.60 in the 2012 survey of the US Army. By Andreas's eye.
const WAISTBAND: f32 = 0.573;

fn points(skin: &[[f32; 3]]) -> Vec<Vec3> {
    skin.iter().map(|p| Vec3::from(*p)).collect()
}

/// So much room two sleeves or a sleeve and a shirt have between arm and flank, metres.
const ROOM: f32 = 0.008;

/// How far apart a sleeve of sports wear is sewn to its lining, metres.
const STITCH: f32 = 0.05;

/// How far the arms hang down while one is dressed, degrees; the slope of a sleeve.
const ARMS: f32 = 32.0;

fn dressing() -> PoseSpec {
    let mut p = PoseSpec::rest();
    p.rotate_sym("humerus", [0.0, 0.0, 1.0], -ARMS);
    p
}

/// Takes a person's measures, standing with the arms out and a little down.
///
/// # Errors
/// As [`Person::pose`].
pub fn measure(person: &Person) -> Result<Measures, PersonError> {
    let mats = person.bone_matrices(&dressing())?;
    let joint = |name| {
        bone_index(&person.anatomy, name).map_or(Vec3::ZERO, |i| {
            let h = person.anatomy.bones()[i].head;
            let p = affine_point(&mats[i], [h[0], h[1], h[2]]);
            Vec3::new(p[0].abs(), p[1], p[2])
        })
    };
    Ok(Measures::new(points(&person.skin(&mats)), ["humerus.L", "ulna.L", "femur.L", "tibia.L", "talus.L"].map(joint)).with_faces(person.triangles()))
}

impl Dressed {
    /// Nothing on yet, arms out and a little down.
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn new(person: &Person) -> Result<Self, PersonError> {
        let skin = points(&person.pose(&dressing())?);
        let tall = skin.iter().map(|p| p.y).fold(0.0, f32::max);
        let measures = measure(person)?;
        let [shoulder, elbow, ..] = measures.joints;
        let down = elbow - shoulder;
        let soft = skin.iter().map(|p| p.y < shoulder.y + 0.05 && (p.abs().with_y(p.y).with_z(p.z) - elbow).dot(down) < 0.75 * down.length_squared()).collect();
        // The flank lies just as far along the arm's way, but lower and further in.
        let arm = |p: Vec3| (p.with_x(p.x.abs()) - shoulder).dot(down) > 0.2 * down.length_squared() && p.y > elbow.y - 2.0 * (shoulder.y - elbow.y) - 0.1 && p.x.abs() > shoulder.x + 0.15 * down.x;
        let arms = person.triangles().iter().map(|t| t.iter().all(|i| arm(skin[*i as usize]))).collect();
        Ok(Self {
            soft,
            arms,
            snug: false,
            highest: (person.recipe.sex > 0.5).then_some(tall * WAISTBAND),
            cloth: Cloth::new(),
            worn: Vec::new(),
            body: Body { from: skin.clone(), to: skin, tris: person.triangles().to_vec() },
            measures,
            shoes: Vec::new(),
        })
    }

    /// Leaves room for shoes that reach `high` metres over the floor, so that trousers fall over
    /// them. Say so before the first garment.
    pub fn leave_room_for_shoes(&mut self, high: f32) {
        let floor = self.body.to.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        self.shoes = self.body.to.iter().map(|p| 0.012 * ((floor + high - p.y) / 0.02).clamp(0.0, 1.0)).collect();
        let skin = std::mem::take(&mut self.body.to);
        self.body.to = self.with_shoes(skin);
        self.body.from.clone_from(&self.body.to);
    }

    /// Hooks the hems of both trouser legs of garment `n` to the boots, as snow
    /// trousers are, so that they do not ride up when a knee goes high. Do this
    /// while the wearer still stands.
    pub fn hook_legs(&mut self, n: usize) {
        let w = &self.worn[n];
        let mut leg: Vec<usize> = (0..w.sewn.at.len()).collect();
        let at = &self.cloth.at[w.point..w.point + leg.len()];
        let least = at.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        // The two legs by what hangs together, for one hem may hang over the middle.
        let low = |i: u32| at[i as usize].y < least + 0.12;
        loop {
            let mut same = true;
            for t in &w.sewn.tris {
                let ids = t.iter().filter(|i| low(**i));
                let first = ids.clone().map(|i| leg[*i as usize]).min().unwrap_or(0);
                for i in ids {
                    same &= leg[*i as usize] == first;
                    leg[*i as usize] = first;
                }
            }
            if same {
                break;
            }
        }
        let mut legs: std::collections::BTreeMap<usize, Vec<u32>> = Default::default();
        (0..leg.len() as u32).filter(|i| low(*i)).for_each(|i| legs.entry(leg[i as usize]).or_default().push(i));
        let point = w.point as u32;
        let hems: Vec<(f32, Vec<u32>)> = legs
            .into_values()
            .map(|all| {
                let side = all.iter().map(|i| at[*i as usize].x).sum::<f32>().signum();
                let low = all.iter().map(|i| at[*i as usize].y).fold(f32::MAX, f32::min);
                (side, all.into_iter().filter(|i| at[*i as usize].y < low + 0.025).map(|i| i + point).collect())
            })
            .collect();
        for (side, hem) in hems {
            self.cloth.hook(hem.into_iter(), &self.body, |p| p.x * side > 0.0);
        }
    }

    fn with_shoes(&self, mut skin: Vec<Vec3>) -> Vec<Vec3> {
        if self.snug && self.soft.len() == skin.len() {
            foreplay_drape::make_room(&mut skin, &self.body.tris, ROOM, &self.soft);
        }
        if !self.shoes.is_empty() {
            let out = foreplay_drape::trim::normals(&skin, &self.body.tris);
            skin.iter_mut().zip(&out).zip(&self.shoes).for_each(|((p, n), s)| *p += *n * *s);
        }
        skin
    }

    /// Cuts a garment and hangs it round the body, puffed up; it has not fallen
    /// yet. For clothes whose resting places are kept and set afterwards.
    pub fn put_on_loose(&mut self, cut: Cut, style: &Style, fabric: &Fabric) {
        let sewn = match cut {
            Cut::Shirt => shirt(&self.measures, style),
            Cut::Trousers => trousers(&self.measures, style),
            Cut::Dress | Cut::Made(_) => dress(&self.measures, style),
        };
        self.add(cut, sewn, fabric);
    }

    /// The design as this person is given it: no waistband of a man's goes too high.
    #[must_use]
    pub fn as_worn(&self, design: &Design) -> Design {
        let mut design = *design;
        if let (Some(high), Top::Waist { rise }) = (self.highest, design.top) {
            design.top = Top::Waist { rise: rise.min(high - self.measures.waist + 0.03) };
        }
        design
    }

    /// As [`Self::put_on_loose`], for a [`Design`].
    pub fn wear_loose(&mut self, design: &Design, fabric: &Fabric) {
        self.snug |= design.block.is_some();
        let design = self.as_worn(design);
        let mut sewn = design.cut(&self.measures);
        if !self.worn.is_empty() && !matches!(design.top, Top::Waist { .. }) {
            // held over the shoulders of what is worn already, then let down
            let chest = self.measures.joints[0].y - 0.10;
            sewn.at.iter_mut().for_each(|p| p.y += 0.018 * ((p.y - chest) / 0.08).clamp(0.0, 1.0));
        }
        self.add(Cut::Made(design.top), sewn, fabric);
        if let Some(w) = self.worn.last_mut() {
            w.fitted = design.block.is_some();
        }
        // a narrow gap is there to be closed
        if design.open > 0.0 && design.open < 0.05 && let Some(w) = self.worn.last_mut() {
            w.button = Some((design.open * 0.5, [self.measures.waist + 0.005, self.measures.waist - 0.055]));
        }
    }

    /// As [`Self::put_on`], for a [`Design`].
    pub fn wear(&mut self, design: &Design, fabric: &Fabric) {
        self.wear_seen(design, fabric, &mut |_| true);
    }

    /// As [`Self::wear`]; `see` looks on after each step and may call it off with `false`. What
    /// was called off (`false` comes back) is no good any more: go on from a copy made before.
    pub fn wear_seen(&mut self, design: &Design, fabric: &Fabric, see: &mut dyn FnMut(&Self) -> bool) -> bool {
        // A shirt is tucked into what closes at the waist, and lies flat while a coat goes on.
        let waist = self.measures.waist;
        let tuck = matches!(design.top, Top::Waist { .. });
        let need = if tuck { self.cloth.at.iter().any(|p| p.y < waist - 0.03) } else { !self.worn.is_empty() };
        let mut gathered = Vec::new();
        if need {
            // little by little, so that it lies down without a fold
            for k in 1..=5 {
                self.cloth.undo(&gathered);
                let less = k as f32 / 5.0;
                gathered = Vec::new();
                for w in &self.worn {
                    // Socks or trousers under short pants are close already: gathered, a leg would go through them.
                    let legs = matches!(w.cut, Cut::Trousers | Cut::Made(Top::Waist { .. }));
                    gathered.extend(self.cloth.gather(w.triangle..w.triangle + w.sewn.tris.len(), |p| {
                        if tuck && legs { Vec2::new(1.0 - 0.06 * less, 1.0) } else if tuck { Vec2::new(1.0 - 0.42 * less * ((waist + 0.05 - p.y) / 0.05).clamp(0.0, 1.0), 1.0) } else { Vec2::splat(1.0 - 0.17 * less) }
                    }));
                }
                for _ in 0..4 {
                    self.cloth.step(&self.body, 1.0 / 60.0);
                    if !see(self) {
                        return false;
                    }
                }
            }
        }
        self.wear_loose(design, fabric);
        if !self.settle(tuck && design.trousers.is_none(), see) {
            return false;
        }
        if need {
            self.cloth.undo(&gathered);
            if tuck && let Some(w) = self.worn.last() {
                let band = self.cloth.at[w.point..w.point + w.sewn.at.len()].iter().map(|p| p.y).fold(f32::MIN, f32::max);
                let last = self.worn.len() - 1;
                self.worn[..last].iter_mut().filter(|w| w.tucked.is_none() && !matches!(w.cut, Cut::Trousers | Cut::Made(Top::Waist { .. }))).for_each(|w| w.tucked = Some(band));
                self.tug();
            }
            for _ in 0..10 {
                self.close();
                self.cloth.step(&self.body, 1.0 / 60.0);
                if !see(self) {
                    return false;
                }
            }
        }
        true
    }

    /// Whoever tucks in a shirt lays it flat in there, and pulls it down. The wide tail of a loose
    /// one stays gathered below the waistband, where it would push its way out through tight
    /// trousers; what shows of it hangs as it was cut. Of a fitted one a little of the length goes
    /// under the belt, more behind, where the back is hollow, or it lies in folds over it.
    fn tug(&mut self) {
        let middle = self.measures.joints[2].z;
        for w in &self.worn {
            let Some(band) = w.tucked else { continue };
            self.cloth.gather(w.triangle..w.triangle + w.sewn.tris.len(), |p| {
                if !w.fitted {
                    return Vec2::new(1.0 - 0.42 * ((band - 0.015 - p.y) / 0.03).clamp(0.0, 1.0), 1.0);
                }
                let near = (1.0 - (p.y - band - 0.04).abs() / 0.09).clamp(0.0, 1.0);
                let behind = ((middle - p.z) / 0.05).clamp(0.0, 1.0);
                Vec2::new(1.0, 1.0 - (0.03 + 0.20 * behind) * (near * 2.0).min(1.0))
            });
        }
    }

    #[must_use]
    pub fn measures(&self) -> &Measures {
        &self.measures
    }

    /// The skin the clothes last lay on.
    #[must_use]
    pub fn skin(&self) -> &[Vec3] {
        &self.body.to
    }

    /// Skin well inside the clothes while the arms are out, per point: where arm and flank
    /// press together afterwards, it must not be drawn through them. Skin whose nearest cloth
    /// is a hem, such as a hand by its cuff, is not.
    #[must_use]
    pub fn hidden_skin(&self) -> Vec<bool> {
        const NEAR: f32 = 0.09;
        let cell = |p: Vec3| (p / NEAR).floor().as_ivec3().to_array();
        let mut cloth: std::collections::HashMap<[i32; 3], Vec<(Vec3, f32)>> = std::collections::HashMap::new();
        for w in &self.worn {
            for (p, e) in self.cloth.at[w.point..].iter().zip(&w.sewn.edge) {
                cloth.entry(cell(*p)).or_default().push((*p, e[0]));
            }
        }
        let hidden = |p: &Vec3| {
            let c = cell(*p);
            let around = (0..27).filter_map(|k| cloth.get(&[c[0] + k % 3 - 1, c[1] + k / 3 % 3 - 1, c[2] + k / 9 - 1])).flatten();
            let near = around.map(|(q, e)| (q.distance(*p), *e)).min_by(|a, b| a.0.total_cmp(&b.0));
            near.is_some_and(|(far, e)| far < NEAR && e > 0.05)
        };
        self.body.to.iter().map(hidden).collect()
    }

    #[must_use]
    pub fn body_tris(&self) -> &[[u32; 3]] {
        &self.body.tris
    }

    fn add(&mut self, cut: Cut, sewn: Sewn, fabric: &Fabric) {
        let triangle = self.cloth.tris.len();
        let point = self.cloth.wear(&sewn, fabric);
        self.worn.push(Worn { cut, sewn, point, triangle, fabric: *fabric, button: None, strapped: false, cuffs: false, fitted: false, tucked: None });
    }

    /// Puts on one more garment over the others and lets it settle. Do this
    /// before the first [`Self::step`], inner garments first.
    pub fn put_on(&mut self, cut: Cut, style: &Style, fabric: &Fabric) {
        self.put_on_loose(cut, style, fabric);
        self.settle(false, &mut |_| true);
    }

    /// `loose` is what closes at the waist without being cut to it.
    fn settle(&mut self, loose: bool, see: &mut dyn FnMut(&Self) -> bool) -> bool {
        /// So far a loose waistband may settle before it is held where it is, metres.
        const SLIDES: f32 = 0.04;
        // Cloth taken off a hanger does not whip about.
        let drag = std::mem::replace(&mut self.cloth.drag, 9.0);
        // a bib would fall over and a tube slide down before anything held it
        if matches!(self.worn.last().map(|w| w.cut), Some(Cut::Made(Top::Bib { .. } | Top::Tube { .. }))) {
            self.hold(self.worn.len() - 1);
        }
        let band: Vec<usize> = self.worn.last().filter(|_| loose).map_or(Vec::new(), |w| {
            let top = w.sewn.at.iter().map(|p| p.y).fold(f32::MIN, f32::max);
            (0..w.sewn.at.len()).filter(|i| w.sewn.at[*i].y > top - 0.025).map(|i| i + w.point).collect()
        });
        let high = |d: &Self| band.iter().map(|i| d.cloth.at[*i].y).sum::<f32>() / band.len().max(1) as f32;
        let (from, mut held) = (high(self), false);
        for k in 0..24 {
            if !held && (k == 12 || high(self) < from - SLIDES) {
                held = true;
                self.hold(self.worn.len() - 1);
            }
            self.close();
            self.cloth.step(&self.body, 1.0 / 60.0);
            if !see(self) {
                return false;
            }
        }
        self.cloth.drag = drag;
        true
    }

    /// The same clothes on another body of the same mesh, at once: each point goes where the
    /// skin next to it went. For showing until they are cut and hung anew.
    pub fn moved_onto(&mut self, skin: &[[f32; 3]]) {
        let new = self.with_shoes(points(skin));
        if new.len() != self.body.to.len() {
            return;
        }
        const WIDE: f32 = 0.05;
        let cell = |p: Vec3| (p / WIDE).floor().as_ivec3();
        let mut near: std::collections::HashMap<_, Vec<usize>> = std::collections::HashMap::new();
        for (i, p) in self.body.to.iter().enumerate() {
            near.entry(cell(*p)).or_default().push(i);
        }
        let old = &self.body.to;
        for p in &mut self.cloth.at {
            let home = cell(*p);
            for wide in 1..8 {
                let (mut sum, mut by) = (0.0, Vec3::ZERO);
                for k in 0..(2 * wide + 1_i32).pow(3) {
                    let n = 2 * wide + 1;
                    let c = home + bevy_math::IVec3::new(k % n, k / n % n, k / n / n) - wide;
                    for i in near.get(&c).into_iter().flatten() {
                        let w = 1.0 / (old[*i].distance_squared(*p) + 1e-6).powi(2);
                        sum += w;
                        by += (new[*i] - old[*i]) * w;
                    }
                }
                if sum > 0.0 {
                    *p += by / sum;
                    break;
                }
            }
        }
        self.body.from.clone_from(&new);
        self.body.to = new;
    }

    /// Clothes for the snow stay where they are: a jacket is snapped to the trousers inside, strapped at the
    /// wrists and closed round the neck, trousers hold on to the boots.
    pub fn strap(&mut self, which: usize) {
        self.worn[which].strapped = true;
        self.hold(which);
    }

    /// Which points of a top are forearm, as it was cut: what may vanish in a glove.
    pub fn forearms(&self, which: usize) -> Vec<bool> {
        let w = &self.worn[which];
        let elbow = self.measures.joints[1];
        let mut low = vec![false; w.sewn.at.len()];
        for (t, q) in w.sewn.tris.iter().zip(&w.sewn.flat) {
            for (i, p) in t.iter().zip(q) {
                low[*i as usize] |= p.x.abs() > elbow.x + 0.04;
            }
        }
        low
    }

    /// Only the cuffs are strapped, and the hem hangs free: for somebody on foot, who bends right over.
    pub fn strap_cuffs(&mut self, which: usize) {
        self.worn[which].cuffs = true;
        self.strap(which);
    }

    /// Whether this closes at the waist over a shirt that is tucked in.
    fn over(&self, which: usize) -> bool {
        let waist = |w: &Worn| matches!(w.cut, Cut::Trousers | Cut::Made(Top::Waist { .. }));
        waist(&self.worn[which]) && self.worn[..which].iter().any(|w| !waist(w) && self.cloth.at[w.point..w.point + w.sewn.at.len()].iter().any(|p| p.y < self.measures.waist - 0.03))
    }

    /// The waistband of what was put on last closes a little more over the shirt in it.
    fn close(&mut self) {
        let last = self.worn.len() - 1;
        if self.over(last) {
            let w = &self.worn[last];
            self.cloth.tighten(w.point as u32..(w.point + w.sewn.at.len()) as u32, 0.0015, 0.004);
        }
    }

    /// Trousers hang on their waistband, dungarees on their straps.
    fn hold(&mut self, which: usize) {
        let w = &self.worn[which];
        if let Some((gap, heights)) = w.button {
            for y in heights {
                let near = |x: f32| w.sewn.tris.iter().zip(&w.sewn.flat).zip(&w.sewn.back).filter(|(_, b)| !**b).flat_map(|((t, q), _)| (0..3).map(|k| (t[k], q[k]))).min_by(|a, b| a.1.distance(Vec2::new(x, y)).total_cmp(&b.1.distance(Vec2::new(x, y)))).map(|p| p.0 + w.point as u32);
                if let (Some(a), Some(b)) = (near(-gap), near(gap)) {
                    self.cloth.button(a, b, 0.004);
                }
            }
        }
        let top = w.sewn.flat.iter().flatten().map(|p| p.y).fold(f32::MIN, f32::max);
        let waist = self.measures.waist;
        let grips = |p: Vec2, open: f32| match w.cut {
            Cut::Trousers | Cut::Made(Top::Waist { .. }) => p.y > top - 0.025,
            // silicone along the edge
            Cut::Made(Top::Tube { .. }) => open < 0.016 && p.y > waist,
            // along the top of the bib, which the straps hold up
            Cut::Made(Top::Bib { wide, high, back }) => (p.y > waist + high - 0.03 && p.x.abs() < wide + 0.01) || (p.y > waist + back - 0.02 && p.y < waist + back + 0.004 && p.x.abs() < wide * 0.42),
            _ => false,
        };
        let mut band: Vec<u32> = w.sewn.tris.iter().zip(&w.sewn.flat).flat_map(|(t, q)| (0..3).filter(|k| grips(q[*k], w.sewn.edge[t[*k] as usize][0])).map(|k| t[k] + w.point as u32)).collect();
        if !band.is_empty() {
            band.sort_unstable();
            band.dedup();
            if self.over(which) {
                self.cloth.strap(band.into_iter(), &self.body);
            } else {
                self.cloth.hold(band.into_iter(), &self.body);
            }
        }
        if w.strapped {
            let legs = matches!(w.cut, Cut::Trousers | Cut::Made(Top::Waist { .. } | Top::Bib { .. }));
            let low = w.sewn.flat.iter().flatten().map(|p| p.y).fold(f32::MAX, f32::min);
            let [shoulder, elbow, ..] = self.measures.joints;
            // The hem is snapped down in front and behind, and may rise at the sides when an arm goes up.
            let hem = |p: Vec2| !w.cuffs && (p.x.abs() < 0.10 || p.x.abs() > elbow.x);
            let ends = |p: Vec2, open: f32| open < 0.02 && if legs { p.y < low + 0.06 } else { p.y >= waist || hem(p) };
            // Sleeves for sport are shaped at the elbow: behind it the cloth stays with the joint, however sharply it folds.
            let bends = |p: Vec2, back: bool| !legs && back && Vec2::new(p.x.abs(), p.y).distance(Vec2::new(elbow.x.abs(), elbow.y)) < 0.045;
            let mut band: Vec<u32> = w.sewn.tris.iter().zip(&w.sewn.flat).zip(&w.sewn.back).flat_map(|((t, q), b)| (0..3).filter(|k| ends(q[*k], w.sewn.edge[t[*k] as usize][0]) || bends(q[*k], *b)).map(|k| t[k] + w.point as u32)).collect();
            band.sort_unstable();
            band.dedup();
            // The lining of a sleeve goes along with the arm: one stitch every few centimetres, between which the
            // shell folds as it likes. Without it a sleeve that is pulled tight by arms over the head slips off
            // sideways, straight through the arm.
            let down = (elbow - shoulder).truncate();
            let sleeve = |p: Vec2| {
                let p = Vec2::new(p.x.abs(), p.y) - shoulder.truncate();
                let along = p.dot(down) / down.length_squared();
                !legs && !w.cuffs && along > 0.1 && (p - down * along).length() < 0.13
            };
            let (mut cells, mut of_sleeve, mut stitches) = (HashSet::new(), HashSet::new(), vec![]);
            for ((t, q), back) in w.sewn.tris.iter().zip(&w.sewn.flat).zip(&w.sewn.back) {
                for k in (0..3).filter(|k| sleeve(q[*k])) {
                    let i = t[k] + w.point as u32;
                    of_sleeve.insert(i);
                    let cell = (q[k] / STITCH).floor().as_ivec2();
                    if cells.insert((cell, *back)) {
                        stitches.push(i);
                    }
                }
            }
            stitches.extend(band.extract_if(.., |i| of_sleeve.contains(i)));
            stitches.sort_unstable();
            stitches.dedup();
            self.cloth.strap(band.into_iter(), &self.body);
            if stitches.is_empty() {
                return;
            }
            // To the arm only, or a sleeve that lies along the flank would be sewn to that. It is asked about all
            // triangles in their order.
            let t = std::cell::Cell::new(0);
            self.cloth.hook(stitches.into_iter(), &self.body, |_| self.arms[t.replace(t.get() + 1)]);
            self.cloth.tighten(w.point as u32..(w.point + w.sewn.at.len()) as u32, 1.0, 0.05);
        }
    }

    /// Cuts every triangle in four where the clothes are now, for finer folds.
    /// Let them settle again for a moment afterwards. Big folds form quickly in
    /// coarse cloth; this way they are not lost.
    pub fn finer(&mut self) {
        let old = std::mem::replace(&mut self.cloth, Cloth::new());
        self.cloth.rate = old.rate;
        self.cloth.drag = old.drag;
        self.cloth.gravity = old.gravity;
        let mut all = std::collections::HashMap::new();
        for w in &mut self.worn {
            let n = w.sewn.at.len();
            w.sewn.at.copy_from_slice(&old.at[w.point..w.point + n]);
            let (sewn, halves) = w.sewn.finer();
            let from = w.point as u32;
            w.triangle = self.cloth.tris.len();
            w.point = self.cloth.wear(&sewn, &w.fabric);
            let to = w.point as u32;
            // old numbers changed as well, when it is not the first garment
            all.extend(halves.into_iter().map(|([a, b], m)| ([a + from, b + from], (to, from, m + to))));
            w.sewn = sewn;
        }
        self.cloth.creased_as(&old, &all);
        self.tug();
        self.body.from.clone_from(&self.body.to);
        (0..self.worn.len()).for_each(|i| self.hold(i));
    }

    /// Clothes that were washed and worn before: creases `high` metres, in
    /// cloth that keeps creases. Comes after [`Self::finer`].
    pub fn crumple(&mut self, high: f32, seed: u32) {
        for (i, w) in self.worn.iter().enumerate() {
            self.cloth.crumple(&w.sewn, w.point, high * w.fabric.crease[1], seed + 10 * i as u32);
        }
    }

    /// The way from how one stands while being dressed (0) to `pose` (1).
    #[must_use]
    pub fn towards(pose: &PoseSpec, s: f32) -> PoseSpec {
        let mut p = pose.scaled(s);
        p.rotate_sym("humerus", [0.0, 0.0, 1.0], -ARMS * (1.0 - s));
        p
    }

    /// Puts the clothes where the quick ones made from them ([`crate::Ready`]) are, to draw them.
    pub fn show(&mut self, skin: &[[f32; 3]], quick: &crate::Ready) {
        self.body.to = self.with_shoes(points(skin));
        self.body.from.clone_from(&self.body.to);
        for (w, c) in self.worn.iter().zip(&quick.cloths) {
            let n = w.sewn.at.len();
            self.cloth.at[w.point..w.point + n].copy_from_slice(&c.mesh().0[..n]);
        }
    }

    /// Follows the posed skin of [`Person::pose`] for `dt` seconds.
    pub fn step(&mut self, skin: &[[f32; 3]], dt: f32) {
        self.body.from = { let new = self.with_shoes(points(skin)); std::mem::replace(&mut self.body.to, new) };
        self.cloth.step(&self.body, dt);
    }
}

/// Validates and loads optional `NEDO0001` cloth-optimizer weights from `bytes`.
///
/// Returns `Ok(None)` when no weights buffer is provided. Otherwise decodes and validates
/// the header, payload size, and finite parameter invariant via `savile::nedo::NedoNet`
/// (`savile` is aliased as `foreplay-drape` in this workspace).
///
/// # Errors
/// Returns the codec validation error if `bytes` is malformed or contains `NaN`/`Inf`.
pub fn load_nedo_weights(bytes: Option<&[u8]>) -> Result<Option<foreplay_drape::nedo::NedoNet>, &'static str> {
    bytes.map(foreplay_drape::nedo::NedoNet::from_bytes).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Motion, PersonRecipe};

    #[test]
    fn loads_nedo_weights_and_rejects_malformed_bytes() {
        use foreplay_drape::nedo::{
            NEDO_HEADER_BYTES, NEDO_PARAM_COUNT, NEDO_WEIGHTS_BYTES, NedoNet,
        };

        assert!(load_nedo_weights(None).unwrap().is_none());

        let net = NedoNet::new_deterministic(7);
        let bytes = net.to_bytes();
        assert_eq!(bytes.len(), NEDO_WEIGHTS_BYTES);
        let loaded = load_nedo_weights(Some(&bytes)).unwrap().expect("weights present");
        assert_eq!(loaded.param_count(), NEDO_PARAM_COUNT);
        assert_eq!(loaded.as_flat_weights(), net.as_flat_weights());

        assert!(load_nedo_weights(Some(&bytes[..NEDO_HEADER_BYTES - 1])).is_err());

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(load_nedo_weights(Some(&bad_magic)).is_err());

        let mut bad_ver = bytes.clone();
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(load_nedo_weights(Some(&bad_ver)).is_err());

        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(load_nedo_weights(Some(&trailing)).is_err());

        let mut nan_weight = bytes;
        nan_weight[NEDO_HEADER_BYTES..NEDO_HEADER_BYTES + 4]
            .copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(load_nedo_weights(Some(&nan_weight)).is_err());
    }

    /// All the way down onto the heels and there for a moment: the knee does not come through. In
    /// cloth as coarse as this a kneecap still looks out between its threads.
    #[test]
    fn a_leg_stays_in_its_trousers_in_a_full_squat() {
        let p = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).unwrap();
        let mut d = Dressed::new(&p).unwrap();
        d.put_on(Cut::Trousers, &Style { ease: 0.16, length: 1.0, sleeve: 0.0, flare: 0.04, edge: 0.03 }, &Fabric::TWILL);
        let knee = d.measures.joints[3].y;
        let leg: Vec<usize> = p.rest_skin().iter().enumerate().filter(|(_, q)| (knee - 0.25..knee + 0.25).contains(&q[1]) && q[0].abs() < 0.30).map(|(i, _)| i).collect();
        let bare = |d: &Dressed| {
            let out = foreplay_drape::trim::normals(&d.body.to, &d.body.tris);
            let cloth = &d.cloth.at;
            let n = leg.iter().filter(|i| {
                let q = d.body.to[**i];
                let near = cloth.iter().min_by(|a, b| a.distance_squared(q).total_cmp(&b.distance_squared(q))).unwrap();
                (*near - q).dot(out[**i]) < -0.006
            }).count();
            n as f32 / leg.len() as f32
        };
        let before = bare(&d);
        for k in 0..80 {
            let k = (k as f32 / 60.0).min(1.0);
            let k = k * k * (3.0 - 2.0 * k);
            let mut pose = dressing();
            pose.rotate_sym("femur", [1.0, 0.0, 0.0], -115.0 * k);
            pose.rotate_sym("tibia", [1.0, 0.0, 0.0], 152.0 * k);
            d.step(&p.pose(&pose).unwrap(), 1.0 / 60.0);
        }
        let after = bare(&d);
        println!("bare: {before:.4} standing, {after:.4} squatting, stretch {:?}, {} crossings", d.cloth.stretch(), d.cloth.crossings());
        assert!(before < 0.005 && after < 0.10, "{after} of the leg is out of the trousers");
    }

    /// Both cuts of shirt in tight trousers, down to where the arms hang: nothing comes through
    /// the waistband, and the hem stays under it all round.
    #[test]
    fn a_shirt_stays_in_its_trousers() {
        let person = Person::new(&PersonRecipe { sex: 1.0, ..PersonRecipe::default() }).unwrap();
        for shirt in ["fitted dress shirt", "dress shirt"] {
            let mut d = Dressed::new(&person).unwrap();
            for name in [shirt, "fitted dress pants"] {
                let g = crate::closet::garment(name).unwrap();
                d.wear(&Design { edge: 0.030, ..g.design }, &g.fabric);
            }
            let band = d.worn[0].tucked.unwrap();
            assert!(d.worn[1].tucked.is_none());
            let pose = Motion::Idle.pose(&person.anatomy, 0.0);
            for k in 0..50 {
                d.step(&person.pose(&Dressed::towards(&pose, (k + 1) as f32 / 50.0)).unwrap(), 1.0 / 60.0);
            }
            // no thread of the shirt goes through the trousers, a hand's breadth down from the belt
            let at = |t: &[u32; 3]| t.map(|i| d.cloth.at[i as usize]);
            let near = |t: &&[u32; 3]| at(t).iter().all(|p| (0.0..0.12).contains(&(band - p.y)));
            let (top, legs) = d.cloth.tris.split_at(d.worn[1].triangle);
            let legs: Vec<[Vec3; 3]> = legs.iter().filter(near).map(at).collect();
            let through = |p: Vec3, q: Vec3| legs.iter().any(|[a, b, c]| {
                let n = (b - a).cross(c - a);
                let (s, t) = (n.dot(p - a), n.dot(q - a));
                let x = p + (q - p) * (s / (s - t));
                s * t < 0.0 && [(a, b), (b, c), (c, a)].iter().all(|(u, v)| n.dot((*v - *u).cross(x - *u)) > 0.0)
            });
            let out = top.iter().filter(near).map(at).filter(|t| through(t[0], t[1]) || through(t[1], t[2])).count();
            assert!(legs.len() > 100 && out < 4, "{shirt}: {out} triangles come through");
            let w = &d.worn[0].sewn;
            let low = w.flat.iter().flatten().map(|q| q.y).fold(f32::MAX, f32::min);
            let hem = w.tris.iter().zip(&w.flat).flat_map(|(t, q)| (0..3).filter(|k| q[*k].y < low + 0.02).map(|k| t[k] as usize));
            let out = hem.map(|i| d.cloth.at[i].y - band).fold(f32::MIN, f32::max);
            assert!(out < -0.03, "{shirt}: the hem is {out} m from the waistband");
        }
    }

    #[test]
    fn clothes_follow_the_arms_down_without_a_crossing() {
        let p = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).unwrap();
        let mut d = Dressed::new(&p).unwrap();
        d.put_on(Cut::Trousers, &Style { ease: 0.16, length: 1.0, sleeve: 0.0, flare: 0.04, edge: 0.04 }, &Fabric::TWILL);
        d.put_on(Cut::Shirt, &Style { ease: 0.16, length: 0.5, sleeve: 0.4, flare: 0.0, edge: 0.04 }, &Fabric::JERSEY);
        let pose = Motion::Idle.pose(&p.anatomy, 0.0);
        for k in 0..30 {
            d.step(&p.pose(&Dressed::towards(&pose, (k + 1) as f32 / 30.0)).unwrap(), 1.0 / 60.0);
        }
        let [mean, most] = d.cloth.stretch();
        assert_eq!(d.cloth.crossings(), 0);
        assert!(mean < 0.03 && most < 0.8, "stretched {mean} {most}");
    }
}
