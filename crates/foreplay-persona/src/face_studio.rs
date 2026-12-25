// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Editing a face on screen, without the screen: what is being edited
//! ([`FaceDraft`]), its undo steps ([`History`]), and a [`FaceStudio`] that
//! draws it and says where its points are, so that any window can offer them to
//! the mouse. [`StudioWorker`] does the drawing on a thread of its own.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

use bevy_math::Vec3;
use foreplay_people::{FaceMuscles, MicroPulse};
use foreplay_people::basis::head_size_offset;

use crate::hair_edit::{Dye, HairEdit, Touch, Work};
use crate::aging::{AGE_CONTROLS, AGE_PRESETS, AgeControls, age_head, creases_of};
use crate::face_anthropometry::{FluctuatingAsymmetry, NaturalHairTone};
use crate::face_build::{FaceBuild, FaceShift};
use crate::face_cast::{CastMember, cast_member, default_cast_member};
use crate::face_control::{FaceControls, FaceMesh, Side, handle_position, handles, on_midline};
use crate::face_sculpt::MEAN_HEIGHT_CM;
use crate::face_space::{FaceParams, FaceRig, FaceRigError, vertex_normals};
use crate::face_tissue::FaceTissue;
use crate::face_tissue_dynamics::{BiophysicalChromophores, StrainSample, SurfaceStrainSolver};
use crate::lid_shape::EyeShape;
use crate::mouth::MouthRig;
use crate::people_bridge::{
    HeadActor, HeadCarry, cc0_head_offsets, scan_face_offsets, shape_space,
};
use crate::person_draft::FaceMix;
use crate::person_looks::{Looks, TeethLook};
use crate::portrait::{Scene, Shadows, Shot, Stage, View};
use crate::scalp_hair::{GrownStrand, HairLoss, HairOpacityMap, HairStyle};
use crate::{PersonaBodyPreset, PersonaShapeSpace, preset_coefficients};

/// A face as it is being edited: someone from the cast, and every change.
#[derive(Debug, Clone, PartialEq)]
pub struct FaceDraft {
    /// Whose face it starts from ([`cast_member`]).
    pub cast: &'static str,
    pub controls: FaceControls,
    pub build: FaceBuild,
    /// Others mixed into the face.
    pub mix: FaceMix,
    /// Teeth, eyes, skin and hair.
    pub looks: Looks,
    /// How they aged, one of [`AGE_PRESETS`] by name.
    pub aged: Option<&'static str>,
    /// What about their ageing was set by hand. The years are in `build`.
    pub aging: AgeControls,
}

/// What a draft comes to, on top of its cast member.
#[derive(Debug, Clone)]
pub struct Resolved {
    /// The change of the head by build and mix.
    pub shift: FaceShift,
    pub params: FaceParams,
}

impl Default for FaceDraft {
    /// Always starts from the newest face set ([`default_cast_member`]).
    fn default() -> Self {
        let who = default_cast_member();
        Self {
            cast: who.name,
            controls: FaceControls::default(),
            build: own_build(who),
            mix: FaceMix::default(),
            looks: Looks::default(),
            aged: None,
            aging: AgeControls::default(),
        }
    }
}

impl FaceDraft {
    /// A cast member's own face, unchanged; `None` for an unknown name.
    #[must_use]
    pub fn of(cast: &str) -> Option<Self> {
        let who = cast_member(cast)?;
        Some(Self {
            cast: who.name,
            controls: FaceControls::default(),
            build: own_build(who),
            mix: FaceMix::default(),
            looks: Looks::default(),
            aged: None,
            aging: AgeControls::default(),
        })
    }

    /// Whose face it starts from.
    #[must_use]
    pub fn member(&self) -> &'static CastMember {
        cast_member(self.cast).unwrap_or_else(default_cast_member)
    }

    /// The build their own face has.
    #[must_use]
    pub fn own_build(&self) -> FaceBuild {
        own_build(self.member())
    }

    /// Everything the draft changes about its person but the face's own
    /// controls.
    #[must_use]
    pub fn resolve(&self) -> Resolved {
        let mut made = self.without_looks();
        self.looks.apply(&mut made.params);
        if made.params.aging.is_some() {
            made.params.aging = Some(self.age_controls(&made.params));
        }
        made
    }

    /// [`FaceDraft::resolve`] before [`FaceDraft::looks`]: what a look dial
    /// shows until somebody turns it.
    #[must_use]
    pub fn without_looks(&self) -> Resolved {
        let who = self.member();
        let mut params = who.params();
        let own = own_build(who);
        // People with `aging` carry their years there, not in their build.
        let ages = params.aging.is_some();
        let mut shift = own.shift_to(&FaceBuild {
            age_years: if ages { own.age_years } else { self.build.age_years },
            ..self.build
        });
        for (s, m) in shift.scan.iter_mut().zip(self.mix.scan_change(who)) {
            *s += m;
        }
        shift.controls.add_from(&self.mix.control_change(who), 1.0);
        self.mix.apply_params(&mut params);
        let mut controls = shift.controls.clone();
        controls.add_from(&self.controls, 1.0);
        controls.apply_params(&mut params);
        FaceShift {
            controls: FaceControls::default(),
            ..shift.clone()
        }
        .apply_params(&mut params);
        if ages {
            params.age_years = self.build.age_years;
        }
        Resolved { shift, params }
    }

    /// Their way of ageing at the age they have now: the preset, and over it
    /// what was set by hand.
    fn age_controls(&self, params: &FaceParams) -> AgeControls {
        let natural = AgeControls::default().for_face(params);
        let mut out = self.aged.and_then(|n| AgeControls::preset(n, &natural)).unwrap_or_default();
        for c in &AGE_CONTROLS {
            if let Some(v) = self.aging.get(c.name).filter(|_| c.name != "age") {
                out.set(c.name, v);
            }
        }
        out
    }

    /// True for the cast member's own face.
    #[must_use]
    pub fn is_untouched(&self) -> bool {
        self.controls.is_neutral()
            && self.mix.is_none()
            && self.looks.is_none()
            && self.aged.is_none()
            && self.aging.is_natural()
            && own_build(self.member()) == self.build
    }

    /// Reads what [`std::fmt::Display`] writes: `cast=`, `build=` and
    /// `controls=` lines. Unknown lines are left out.
    ///
    /// # Errors
    /// Says what is not understood.
    pub fn parse(text: &str) -> Result<Self, String> {
        let line = |key: &str| {
            text.lines()
                .find_map(|l| l.trim().strip_prefix(key)?.trim_start().strip_prefix('='))
        };
        let cast = line("cast").ok_or("no cast= line")?.trim();
        let mut draft = Self::of(cast).ok_or_else(|| format!("no one is called \"{cast}\""))?;
        for part in line("build")
            .unwrap_or("")
            .split(',')
            .filter(|p| !p.trim().is_empty())
        {
            let bad = || format!("build \"{part}\"");
            let (name, value) = part.split_once('=').ok_or_else(bad)?;
            let value: f32 = value.trim().parse().map_err(|_| bad())?;
            let slot = match name.trim() {
                "estrogen" => &mut draft.build.estrogen,
                "testosterone" => &mut draft.build.testosterone,
                "age" => &mut draft.build.age_years,
                "body_fat" => &mut draft.build.body_fat,
                "muscle" => &mut draft.build.muscle,
                _ => return Err(bad()),
            };
            *slot = Some(value).filter(|v| v.is_finite()).ok_or_else(bad)?;
        }
        draft.build.age_years = draft.build.age_years.clamp(18.0, 95.0);
        draft.controls = FaceControls::parse(line("controls").unwrap_or(""))?;
        draft.mix = FaceMix::parse(line("mix").unwrap_or(""), line("parts").unwrap_or(""))?;
        draft.looks = Looks::parse(line("looks").unwrap_or(""))?;
        draft.aging = AgeControls::parse(line("aging").unwrap_or(""))?;
        if let Some(name) = line("aged").map(str::trim) {
            let known = AGE_PRESETS.iter().find(|p| p.0 == name);
            draft.aged = Some(known.ok_or_else(|| format!("no way to age called \"{name}\""))?.0);
        }
        Ok(draft)
    }
}

impl std::fmt::Display for FaceDraft {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let b = &self.build;
        writeln!(f, "cast={}", self.cast)?;
        writeln!(
            f,
            "build=estrogen={},testosterone={},age={},body_fat={},muscle={}",
            b.estrogen, b.testosterone, b.age_years, b.body_fat, b.muscle
        )?;
        writeln!(f, "controls={}", self.controls)?;
        let [mix, parts] = self.mix.lines();
        for (name, text) in [
            ("mix", mix),
            ("parts", parts),
            ("looks", self.looks.to_string()),
            ("aged", self.aged.unwrap_or_default().to_owned()),
            ("aging", self.aging.to_string()),
        ] {
            if !text.is_empty() {
                writeln!(f, "{name}={text}")?;
            }
        }
        Ok(())
    }
}

fn own_build(who: &CastMember) -> FaceBuild {
    let params = who.params();
    let mut build = FaceBuild::typical(params.sex_spectrum);
    build.age_years = params.age_years;
    build
}

/// Steps back and forward through a draft's changes.
#[derive(Debug, Clone)]
pub struct History<T = FaceDraft> {
    past: Vec<T>,
    future: Vec<T>,
}

impl<T> Default for History<T> {
    fn default() -> Self {
        Self {
            past: Vec::new(),
            future: Vec::new(),
        }
    }
}

impl<T: PartialEq> History<T> {
    /// Remembers `before` as one step, if the draft has changed since.
    pub fn record(&mut self, before: T, now: &T) {
        const MOST: usize = 200;
        if before == *now {
            return;
        }
        self.past.push(before);
        if self.past.len() > MOST {
            self.past.remove(0);
        }
        self.future.clear();
    }

    /// One step back; false if there is none.
    pub fn undo(&mut self, draft: &mut T) -> bool {
        step(&mut self.past, &mut self.future, draft)
    }

    /// One step forward again.
    pub fn redo(&mut self, draft: &mut T) -> bool {
        step(&mut self.future, &mut self.past, draft)
    }

    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.past.is_empty()
    }

    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.future.is_empty()
    }
}

fn step<T>(from: &mut Vec<T>, to: &mut Vec<T>, draft: &mut T) -> bool {
    let Some(next) = from.pop() else {
        return false;
    };
    to.push(std::mem::replace(draft, next));
    true
}

/// How the face is looked at.
#[derive(Debug, Clone, PartialEq)]
pub struct Look {
    pub width: usize,
    pub height: usize,
    /// The head's turn and nod, degrees.
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    /// Where the camera looks, right and up from the middle of the head (metres).
    pub aim: [f32; 2],
    pub muscles: FaceMuscles,
    /// Seconds into their own resting face, under `muscles`
    /// ([`foreplay_people::RestingFace`]); `None` leaves the plain shape.
    pub alive: Option<f32>,
    /// Optional zero-allocation micro-expression pulse layered inside
    /// [`foreplay_people::RestingFace`] (single unified blink & micro-life owner).
    pub pulse: Option<MicroPulse>,
    pub hair: bool,
    /// Optional physically calibrated natural multi-melanin hair tone override
    /// (replaces neon cast hair colours when set).
    pub hair_tone: Option<NaturalHairTone>,
    /// Optional biological fluctuating asymmetry (`0.5–1.3 mm` natural
    /// left/right offset) applied smoothly over the settled head.
    pub fluctuating_asymmetry: Option<FluctuatingAsymmetry>,
    /// Switchable Cauchy-Green 2D surface-strain wrinkle modulation and
    /// biophysical dermal flush (off by default for backwards compatibility).
    pub tissue_dynamics: bool,
    /// Finished light and shade, or quick for a face on the move.
    pub fine: bool,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            width: 560,
            height: 680,
            yaw: 0.0,
            pitch: 0.0,
            zoom: 1.0,
            aim: [0.0; 2],
            muscles: FaceMuscles::default(),
            alive: Some(0.0),
            pulse: None,
            hair: true,
            hair_tone: None,
            fluctuating_asymmetry: None,
            tissue_dynamics: false,
            fine: false,
        }
    }
}

/// A point of the face in the picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointMark {
    pub name: &'static str,
    /// [`Side::Left`] or [`Side::Right`]; points on the midline are left ones.
    pub side: Side,
    /// Pixels from the picture's top left.
    pub at: [f32; 2],
    /// Turned towards the camera.
    pub facing: bool,
    /// Head centimetres per pixel at this depth.
    cm: f32,
}

/// A drawn face.
#[derive(Debug, Clone)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    /// 8-bit RGB.
    pub rgb: Vec<u8>,
    pub points: Vec<PointMark>,
    /// Finished light and shade.
    pub fine: bool,
    /// How long it took to draw.
    pub took: std::time::Duration,
    pub(crate) stage: Stage,
    hair: Arc<HairMap>,
}

/// Where the hair of a picture is: every so many hairs, with their roots.
#[derive(Debug, Default)]
struct HairMap {
    hairs: Vec<PlacedHair>,
    /// What is nearest to the camera: metres, per block of the picture.
    front: Vec<f32>,
    /// The same for skin alone.
    skin: Vec<f32>,
    across: usize,
    block: f32,
    /// Metres per centimetre of the mean head.
    scale: f32,
}

#[derive(Debug)]
struct PlacedHair {
    /// On the mean head, cm.
    root: Vec3,
    /// Pixels, metres from the camera, and mean-head cm along the hair and
    /// straight from the root.
    points: Vec<[f32; 5]>,
}

/// What a tool does to the hair under it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HairTool {
    /// Cuts the hair off right there.
    Scissors,
    /// Grows it by this many times.
    Grow(f32),
    /// Combs it along the move of the mouse.
    Comb,
    /// Linear colour, and how strong.
    Dye([f32; 3], f32),
}

/// A brush reaches this far into the hair, metres.
const LAYER: f32 = 0.025;
/// Scissors go through all of it, up to the skin.
const THROUGH: f32 = 1.0;

impl HairMap {
    fn new(hair: &[GrownStrand], skin: &[Vec3], stage: &Stage, [w, h]: [usize; 2], scale: f32) -> Self {
        const HAIRS: usize = 6000;
        let block = (h as f32 / 90.0).max(2.0);
        let across = (w as f32 / block).ceil() as usize;
        let down = (h as f32 / block).ceil() as usize;
        let mut map = Self { hairs: Vec::new(), front: vec![f32::MAX; across * down], skin: Vec::new(), across, block, scale };
        let project = |p: Vec3| stage.camera.project(p, w, h);
        for (x, y, z) in skin.iter().filter_map(|p| project(*p)) {
            if let Some(i) = map.block_at([x, y]) {
                map.front[i] = map.front[i].min(z);
            }
        }
        map.skin = map.front.clone();
        for g in hair.iter().step_by(hair.len().div_ceil(HAIRS).max(1)) {
            let mut points = Vec::new();
            let mut gone = 0.0;
            let mut last = g.strand.points[0];
            for &p in &g.strand.points {
                gone += p.distance(last) / scale;
                last = p;
                let Some((x, y, z)) = project(p) else { break };
                if let Some(i) = map.block_at([x, y]) {
                    map.front[i] = map.front[i].min(z);
                }
                points.push([x, y, z, gone, p.distance(g.strand.points[0]) / scale]);
            }
            map.hairs.push(PlacedHair { root: g.root, points });
        }
        map
    }

    fn block_at(&self, at: [f32; 2]) -> Option<usize> {
        let [x, y] = at.map(|v| (v / self.block).floor());
        let i = (y.max(0.0) as usize) * self.across + x.max(0.0) as usize;
        (x >= 0.0 && y >= 0.0 && (x as usize) < self.across && i < self.front.len()).then_some(i)
    }

    /// The hairs that pass within `reach` pixels of `at` and lie at most `deep`
    /// metres behind what can be seen: their roots, and how far they are from it
    /// there (cm), along the hair and straight.
    fn under(&self, at: [f32; 2], reach: f32, deep: f32) -> Vec<(Vec3, [f32; 2])> {
        let hit = |hair: &PlacedHair| {
            hair.points.windows(2).find_map(|s| {
                // The spot of this piece of hair that is nearest to the brush.
                let d = [s[1][0] - s[0][0], s[1][1] - s[0][1]];
                let to = [at[0] - s[0][0], at[1] - s[0][1]];
                let t = ((d[0] * to[0] + d[1] * to[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-6)).clamp(0.0, 1.0);
                if (to[0] - d[0] * t).hypot(to[1] - d[1] * t) > reach {
                    return None;
                }
                let mid = |k: usize| s[0][k] + (s[1][k] - s[0][k]) * t;
                let far = self.block_at([mid(0), mid(1)]).map_or(f32::MAX, |i| (self.front[i] + deep).min(self.skin[i] + 0.01));
                (mid(2) < far).then(|| (hair.root, [mid(3), mid(4)]))
            })
        };
        self.hairs.iter().filter_map(hit).collect()
    }
}

impl Picture {
    /// Whether there is hair within `reach` pixels of `at`.
    #[must_use]
    pub fn hair_at(&self, at: [f32; 2], reach: f32) -> bool {
        !self.hair.under(at, reach, LAYER).is_empty()
    }

    /// What a tool with a brush of `reach` pixels does to the hair at `at`, when the
    /// mouse goes `by` pixels there. Give each touch to [`crate::hair_edit::touch`].
    #[must_use]
    pub fn brush(&self, at: [f32; 2], reach: f32, by: [f32; 2], tool: HairTool) -> Vec<Touch> {
        /// The ends of long hair say little about how it leaves the head.
        const COMBED: f32 = 14.0;
        let under = self.hair.under(at, reach, if tool == HairTool::Scissors { THROUGH } else { LAYER });
        let Some(first) = self.hair.hairs.first().map(|_| &self.stage) else { return Vec::new() };
        let basis = first.camera.basis;
        let way = first.turn.transpose() * (basis.x_axis * by[0] - basis.y_axis * by[1]);
        let way = way.normalize_or_zero();
        if tool == HairTool::Comb && way == Vec3::ZERO {
            return Vec::new();
        }
        // The brush in centimetres, where the hair is.
        let far = self.hair.block_at(at).map_or(0.8, |i| self.hair.front[i]).min(3.0);
        let wide = reach * far / (first.camera.focal * self.height as f32) / self.hair.scale;
        let group = match tool {
            HairTool::Scissors => 1.5,
            HairTool::Dye(..) => wide.clamp(0.5, 1.2),
            _ => wide.clamp(0.7, 2.0),
        };
        // Hairs that come together here may grow in many places: a touch for each.
        let mut spots: Vec<(Vec3, Vec3, f32, f32)> = Vec::new();
        for (root, [gone, straight]) in under {
            let gone = if matches!(tool, HairTool::Dye(..)) { straight } else { gone };
            if tool == HairTool::Comb && gone > COMBED {
                continue;
            }
            match spots.iter_mut().find(|s| s.0.distance(root) < group) {
                Some(s) => {
                    s.1 += root;
                    s.2 += gone;
                    s.3 += 1.0;
                }
                None => spots.push((root, root, gone, 1.0)),
            }
        }
        let touch = |(_, roots, gone, n): (Vec3, Vec3, f32, f32)| Touch {
            at: roots / n,
            reach: group * if matches!(tool, HairTool::Dye(..)) { 1.5 } else { 2.0 },
            work: match tool {
                HairTool::Scissors => Work::Cut((gone / n).max(0.3)),
                HairTool::Grow(by) => Work::Length(by),
                HairTool::Comb => Work::Comb(way),
                HairTool::Dye(c, how) => {
                    let mid = gone / n;
                    // Near the skin the root is dyed too.
                    let from = if mid - wide < 1.5 { 0.0 } else { mid - wide };
                    Work::Dye(Dye { colour: Vec3::from(c), how, from, to: mid + wide })
                }
            },
        };
        spots.into_iter().map(touch).collect()
    }

    /// The face move, as [`FaceControls::drag`] takes it, for a mouse move of
    /// `by` pixels on a point. With `depth`, up and down move it out of the face
    /// and into it.
    #[must_use]
    pub fn drag(&self, point: &PointMark, by: [f32; 2], depth: bool) -> [f32; 3] {
        let basis = self.stage.camera.basis;
        let across = basis.x_axis * by[0] * point.cm;
        let along = if depth {
            Vec3::ZERO
        } else {
            basis.y_axis * -by[1] * point.cm
        };
        let mut d = self.stage.turn.transpose() * (across + along);
        if depth {
            d.z -= by[1] * point.cm;
        }
        if point.side == Side::Right {
            d.x = -d.x;
        }
        d.to_array()
    }

    /// The nearest point to a pixel that can be seen, within `reach` pixels.
    #[must_use]
    pub fn point_at(&self, at: [f32; 2], reach: f32) -> Option<&PointMark> {
        let far = |p: &PointMark| (p.at[0] - at[0]).hypot(p.at[1] - at[1]);
        let near = self.points.iter().filter(|p| p.facing && far(p) <= reach);
        near.min_by(|a, b| far(a).total_cmp(&far(b)))
    }
}

/// Everything about a cast member that no change touches.
struct Sitter {
    who: &'static CastMember,
    eyes: EyeShape,
    rig: FaceRig,
    height: f32,
    head: Vec<Vec3>,
}

/// The edited head at rest, and its muscles once they are needed.
struct Calm {
    draft: FaceDraft,
    controls: FaceControls,
    params: FaceParams,
    head: Vec<Vec3>,
    actor: Option<HeadActor<'static>>,
    /// Seated mouth rig for this settled head, reused across animated frames.
    seated_mouth: Option<MouthRig>,
    /// Visible skin triangles for the rest (`FaceMuscles::default()`) head.
    /// Posed expressions still evaluate `visible_faces(&head)` because parted
    /// lips open the welded lip seam to reveal teeth and tongue.
    calm_visible_tris: Option<Vec<[u32; 3]>>,
    /// Cached Cauchy-Green 2D surface-strain solver over the facial ROI.
    strain_solver: Option<SurfaceStrainSolver>,
    /// Reusable strain scratch buffer (zero per-frame heap allocation).
    strain_scratch: Vec<StrainSample>,
}

/// Hair grown for a picture, and what it was grown for.
struct KeptHair {
    key: HairKey,
    hair: Vec<GrownStrand>,
    cover: Vec<f32>,
    light: [Option<HairOpacityMap>; 2],
}

#[derive(PartialEq)]
struct HairKey {
    who: &'static str,
    style: HairStyle,
    colour: Vec3,
    age: f32,
    grey: f32,
    roots: f32,
    dye: f32,
    loss: HairLoss,
    edit: HairEdit,
    turn: [f32; 2],
}

/// Draws drafts.
pub struct FaceStudio {
    space: &'static PersonaShapeSpace,
    mean_cm: Vec<Vec3>,
    carry: HeadCarry,
    mouth: MouthRig,
    /// The teeth `mouth` was made with.
    teeth: TeethLook,
    sitter: Option<Sitter>,
    calm: Option<Calm>,
    /// The last expression drawn on this sitter and how far it moved the head.
    worn: Option<(FaceMuscles, Vec<Vec3>)>,
    /// The quick hair of the last picture, for while something else moves.
    hair: Option<KeptHair>,
    /// Gives up a finished picture that is no longer wanted.
    stop: Arc<AtomicBool>,
}

impl std::fmt::Debug for FaceStudio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FaceStudio")
            .field("vertices", &self.mean_cm.len())
            .finish_non_exhaustive()
    }
}

impl FaceStudio {
    /// `space` is the head to draw on, finest for the best picture; without one
    /// the game mesh is used. It is kept for as long as the program runs.
    #[must_use]
    pub fn new(space: Option<PersonaShapeSpace>) -> Self {
        let space: &'static PersonaShapeSpace = match space {
            Some(s) => Box::leak(Box::new(s)),
            None => shape_space(),
        };
        let mean_cm: Vec<Vec3> = space.mean.iter().map(|p| *p * 100.0).collect();
        Self {
            space,
            carry: HeadCarry::new(&space.mean, &space.faces),
            mouth: MouthRig::new(&mean_cm),
            teeth: TeethLook::default(),
            mean_cm,
            sitter: None,
            calm: None,
            worn: None,
            hair: None,
            stop: Arc::default(),
        }
    }

    /// Draws a draft.
    ///
    /// # Errors
    /// If the face rig cannot be built on this head.
    pub fn draw(&mut self, draft: &FaceDraft, look: &Look) -> Result<Picture, FaceRigError> {
        let began = std::time::Instant::now();
        self.sit(draft)?;
        self.settle(draft);
        let (Some(sitter), Some(calm)) = (&self.sitter, &mut self.calm) else {
            return Err(FaceRigError::NoEyes);
        };
        let m = &match look.alive {
            Some(t) => sitter
                .who
                .resting_face()
                .under_with_pulse(&look.muscles, t, look.pulse),
            None => look.muscles,
        };
        let mut params = calm.params.clone();
        if let Some(tone) = look.hair_tone {
            params.hair_colour = tone.linear_vec3();
        }
        let is_neutral = *m == FaceMuscles::default();
        let mut head = if is_neutral {
            calm.head.clone()
        } else {
            let tissue = FaceTissue::of(u64::from(params.seed), draft.build);
            let own = tissue.act(m);
            let both = |v: [f32; 2]| 0.5 * (v[0] + v[1]).min(2.0);
            // The wrinkles follow the muscles.
            params.smile = both(own.zygomaticus_major);
            params.brow_raise = both(own.frontalis_inner);
            params.frown = both(own.corrugator);
            params.squint = both(own.orbicularis_oculi);
            match &self.worn {
                // While a face is being shaped, the same expression sits on it
                // as it did a moment ago; the finished picture works it out.
                Some((worn, moved)) if worn == m && !look.fine && calm.actor.is_none() => {
                    calm.head.iter().zip(moved).map(|(p, d)| *p + *d).collect()
                }
                _ => {
                    let actor = calm.actor.get_or_insert_with(|| HeadActor::new(self.space, tissue, &calm.head, sitter.height));
                    let head = actor.pose(m);
                    self.worn = Some((*m, head.iter().zip(&calm.head).map(|(p, q)| *p - *q).collect()));
                    head
                }
            }
        };
        if look.tissue_dynamics && !is_neutral {
            let solver = calm.strain_solver.get_or_insert_with(|| {
                let roi: Vec<u32> = self
                    .mean_cm
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.y >= 150.0 && p.y <= 171.0 && p.z >= 4.0)
                    .map(|(i, _)| i as u32)
                    .collect();
                SurfaceStrainSolver::build_from_faces(&calm.head, &self.space.faces, &roi)
            });
            if calm.strain_scratch.len() != solver.roi_vertex_count() {
                calm.strain_scratch
                    .resize(solver.roi_vertex_count(), StrainSample::default());
            }
            solver.solve_into(&head, &mut calm.strain_scratch);
            let scale_m = sitter.height / MEAN_HEIGHT_CM;
            let eye_y = 162.1 * scale_m;
            let brow_y = 164.5 * scale_m;
            let mouth_y = 155.7 * scale_m;
            let w = solver.summarize_wrinkle_regions(
                &calm.strain_scratch,
                &calm.head,
                eye_y,
                brow_y,
                mouth_y,
            );
            params.smile = (params.smile * 0.65 + w.smile_fold * 0.55).clamp(0.0, 1.4);
            params.brow_raise = (params.brow_raise * 0.65 + w.brow_raise * 0.65).clamp(0.0, 1.4);
            params.frown = (params.frown * 0.65 + w.frown * 0.65).clamp(0.0, 1.4);
            params.squint = (params.squint * 0.65 + w.squint * 0.65).clamp(0.0, 1.4);
            let effort = (0.35 * (m.zygomaticus_major[0] + m.zygomaticus_major[1])
                + 0.30 * (m.corrugator[0] + m.corrugator[1])
                + 0.35 * m.jaw_open)
                .clamp(0.0, 1.0);
            let chroma = BiophysicalChromophores::from_persona_melanin(params.melanin, params.flush)
                .modulate_from_vitals(0.18 * effort, 0.985, 0.0);
            chroma.apply_to_face_params(&mut params);
        }
        if let Some(fa) = look.fluctuating_asymmetry {
            // `head` is in metres; pass dimensionless head height ratio relative to MHR mean.
            let ratio = sitter.height / (MEAN_HEIGHT_CM * 0.01);
            fa.apply_in_place(&mut head, &self.mean_cm, ratio);
            params.uneven = params.uneven.max(0.85);
        }
        let mouth_rig = if is_neutral {
            &self.mouth
        } else {
            calm.seated_mouth
                .get_or_insert_with(|| self.mouth.clone().seated(&self.mean_cm, &calm.head))
        };
        // `visible_faces` inspects lip-seam stretch to open parted lips for
        // teeth and tongue, so only neutral frames reuse cached rest triangles.
        let tris = if is_neutral {
            calm.calm_visible_tris
                .get_or_insert_with(|| sitter.rig.visible_faces(&calm.head))
                .clone()
        } else {
            sitter.rig.visible_faces(&head)
        };
        let nrm = vertex_normals(&head, &tris);
        let marks = place_points(&self.mean_cm, &head, &nrm);
        let mut scene = Scene {
            ao: vec![1.0; head.len()],
            rest_cm: self.mean_cm.clone(),
            face_n: head.len(),
            mouth: mouth_rig.pose_tongue(&self.mean_cm, &head, m),
            pos: head,
            nrm,
            regions: Some(sitter.rig.regions.clone()),
            creases: creases_of(&params, m),
            params,
            top: Some(Vec3::from(sitter.who.top)),
            ambient: 1.0,
            tris,
            stop: look.fine.then(|| Arc::clone(&self.stop)),
            look: [0, 1].map(|k| [m.look_side[k], m.look_up[k]]),
            ..Scene::default()
        };
        let shot = Shot {
            view: View::Long,
            width: look.width.max(16),
            height: look.height.max(16),
            yaw: look.yaw,
            pitch: look.pitch,
            zoom: look.zoom,
            aim: look.aim,
            low_key: true,
            strands: match (look.hair, look.fine) {
                (false, _) => 0,
                (true, false) => 9_000,
                (true, true) => 36_000,
            },
            hair_width: if look.fine { 1.4 } else { 2.8 },
            samples: if look.fine { 2 } else { 1 },
            shadows: if look.fine {
                Shadows::Quick
            } else {
                Shadows::Draft
            },
            ao_rays: if look.fine { 32 } else { 0 },
            ..Shot::default()
        };
        // Growing hair takes longer than the rest of a quick picture, and hardly
        // moves while a nose does.
        let key = HairKey {
            who: sitter.who.name,
            style: scene.params.hair,
            colour: scene.params.hair_colour,
            age: scene.params.age_years,
            grey: scene.grey(),
            roots: scene.params.dark_roots,
            dye: scene.params.hair_dye,
            loss: scene.params.hair_loss(),
            edit: scene.params.hair_edit.clone(),
            turn: [look.yaw, look.pitch],
        };
        if let Some(kept) = self
            .hair
            .take_if(|k| !look.fine && look.hair && k.key == key)
        {
            (scene.hair, scene.hair_cover) = (kept.hair, kept.cover);
            [scene.hair_key, scene.hair_sky] = kept.light;
            scene.hair_kept = true;
        }
        let (rgb, stage) =
            scene.draw_staged(Some(&sitter.rig), &calm.controls, sitter.height, &shot);
        let scale = sitter.height / MEAN_HEIGHT_CM;
        let hair = Arc::new(HairMap::new(&scene.hair, &scene.pos, &stage, [shot.width, shot.height], scale));
        if !look.fine && look.hair {
            self.hair = Some(KeptHair {
                key,
                hair: scene.hair,
                cover: scene.hair_cover,
                light: [scene.hair_key, scene.hair_sky],
            });
        }
        let points = marks.into_iter().filter_map(|(name, side, at, normal)| {
            let placed = stage.place(at);
            let (x, y, z) = stage.camera.project(placed, shot.width, shot.height)?;
            let to_eye = (stage.camera.eye - placed).normalize_or(Vec3::Z);
            Some(PointMark {
                name,
                side,
                at: [x, y],
                facing: (stage.turn * normal).dot(to_eye) > 0.12,
                cm: z / (stage.camera.focal * shot.height as f32) / scale,
            })
        });
        Ok(Picture {
            width: shot.width,
            height: shot.height,
            points: points.collect(),
            rgb,
            fine: look.fine,
            took: began.elapsed(),
            stage,
            hair,
        })
    }

    fn sit(&mut self, draft: &FaceDraft) -> Result<(), FaceRigError> {
        if self.sitter.as_ref().is_some_and(|s| {
            s.who.name == draft.cast && s.eyes == draft.looks.eye_shape.unwrap_or(s.who.groom.eyes)
        }) {
            return Ok(());
        }
        let Some(who) = cast_member(draft.cast) else {
            return Ok(());
        };
        let space = self.space;
        let mut params = who.params();
        params.eye_shape = draft.looks.eye_shape.unwrap_or(params.eye_shape);
        let eyes = params.eye_shape;
        let face = who.face();
        let sex = params.sex_spectrum;
        let preset = if sex < 0.5 {
            PersonaBodyPreset::FemaleAthleticToned
        } else {
            PersonaBodyPreset::MaleAthleticMuscular
        };
        let height = preset.measurements().height_cm * 0.01;
        let share = if face.scan.is_some() {
            1.0
        } else {
            face.sculpted_head
        };
        if face.scan.is_some() {
            // The scanned face stands alone: no other head shape on top.
            params.head = Default::default();
        }
        let rig = FaceRig::new(space, params.seed)?;
        let mut head = rig.evaluate(space, &preset_coefficients(preset), &params, height);
        let shape = match &face.scan {
            Some(s) => scan_face_offsets(&space.mean, &space.faces, &s[..]),
            None => cc0_head_offsets(&space.mean, &space.faces, sex),
        };
        let k = height * 100.0 / MEAN_HEIGHT_CM;
        for ((p, o), m) in head.iter_mut().zip(shape).zip(&space.mean) {
            *p += (o * share + Vec3::from(head_size_offset(m.to_array(), sex))) * k;
        }
        self.sitter = Some(Sitter {
            who,
            eyes,
            rig,
            height,
            head,
        });
        self.calm = None;
        self.worn = None;
        Ok(())
    }

    /// Puts every change on the sitter's head.
    fn settle(&mut self, draft: &FaceDraft) {
        let Some(sitter) = &self.sitter else {
            return;
        };
        if self.calm.as_ref().is_some_and(|c| c.draft == *draft) {
            return;
        }
        let Resolved { shift, mut params } = draft.resolve();
        let mut controls = shift.controls.clone();
        controls.add_from(&draft.controls, 1.0);
        let teeth = params.teeth_now().shape_only();
        if teeth != self.teeth {
            self.mouth = MouthRig::with_teeth(&self.mean_cm, &teeth);
            self.teeth = teeth;
        }
        let mut head = sitter.head.clone();
        let k = sitter.height * 100.0 / MEAN_HEIGHT_CM;
        if !shift.is_none() {
            for (p, d) in head.iter_mut().zip(self.carry.apply(&shift.head_offsets())) {
                *p += d * k;
            }
        }
        let mut shape = controls.clone();
        shape.add_from(&sitter.who.sides(), 1.0);
        let moves = shape.offsets(&FaceMesh {
            mean_cm: &self.mean_cm,
            positions: &head,
            triangles: &self.space.faces,
            eyes: &sitter.rig.eyes,
            scale: sitter.height / MEAN_HEIGHT_CM,
        });
        for (p, d) in head.iter_mut().zip(moves) {
            *p += d;
        }
        if params.aging.is_some() {
            let scale = sitter.height / MEAN_HEIGHT_CM;
            age_head(&mut head, &self.mean_cm, &self.space.faces, &sitter.rig.eyes, scale, &mut params);
        }
        self.calm = Some(Calm {
            draft: draft.clone(),
            controls,
            params,
            head,
            actor: None,
            seated_mouth: None,
            calm_visible_tris: None,
            strain_solver: None,
            strain_scratch: Vec::new(),
        });
    }

    /// Returns `(settled_head_m, mean_head_cm, height_m)` for `draft`, enabling
    /// direct clinical craniofacial anthropometry and harmony measurement.
    ///
    /// # Errors
    /// If the face rig cannot be built on this head.
    pub fn settled_head(&mut self, draft: &FaceDraft) -> Result<(&[Vec3], &[Vec3], f32), FaceRigError> {
        self.sit(draft)?;
        self.settle(draft);
        let (Some(sitter), Some(calm)) = (&self.sitter, &self.calm) else {
            return Err(FaceRigError::NoEyes);
        };
        Ok((&calm.head, &self.mean_cm, sitter.height))
    }

    /// Evaluates `muscles` on `draft`'s real 3D mesh via [`HeadActor`] and
    /// measures the central inter-labial vertical gap in millimetres (distance
    /// between the central upper lip inner border and lower lip inner border
    /// relative to the closed neutral seam).
    ///
    /// # Errors
    /// If the face rig cannot be built on this head.
    pub fn measure_posed_lip_gap_mm(
        &mut self,
        draft: &FaceDraft,
        muscles: &FaceMuscles,
    ) -> Result<f32, FaceRigError> {
        self.sit(draft)?;
        self.settle(draft);
        let (Some(sitter), Some(calm)) = (&self.sitter, &mut self.calm) else {
            return Err(FaceRigError::NoEyes);
        };
        let posed = if *muscles == FaceMuscles::default() {
            calm.head.clone()
        } else {
            let tissue = FaceTissue::of(u64::from(calm.params.seed), draft.build);
            let actor = calm
                .actor
                .get_or_insert_with(|| HeadActor::new(self.space, tissue, &calm.head, sitter.height));
            actor.pose(muscles)
        };
        // Find central upper-lip and lower-lip vertices flanking stomion
        // (`|x| <= 1.2 cm`, `z >= 12.8 cm`) on the canonical MHR mean head.
        let mut upper_sum = 0.0_f32;
        let mut upper_n = 0_u32;
        let mut lower_sum = 0.0_f32;
        let mut lower_n = 0_u32;
        let mut rest_upper_sum = 0.0_f32;
        let mut rest_lower_sum = 0.0_f32;
        for (i, m) in self.mean_cm.iter().enumerate() {
            if m.x.abs() <= 1.2 && m.z >= 12.8 {
                if (155.85..=156.55).contains(&m.y) {
                    upper_sum += posed[i].y;
                    rest_upper_sum += calm.head[i].y;
                    upper_n += 1;
                } else if (154.95..=155.65).contains(&m.y) {
                    lower_sum += posed[i].y;
                    rest_lower_sum += calm.head[i].y;
                    lower_n += 1;
                }
            }
        }
        if upper_n == 0 || lower_n == 0 {
            return Ok(0.0);
        }
        let posed_span_m = (upper_sum / upper_n as f32) - (lower_sum / lower_n as f32);
        let rest_span_m = (rest_upper_sum / upper_n as f32) - (rest_lower_sum / lower_n as f32);
        // Convert metre opening beyond the closed resting vermilion contact into mm.
        Ok(((posed_span_m - rest_span_m) * 1000.0).max(0.0))
    }
}

/// Every point with its place and the way its skin faces.
fn place_points(
    mean: &[Vec3],
    head: &[Vec3],
    nrm: &[Vec3],
) -> Vec<(&'static str, Side, Vec3, Vec3)> {
    let mut out = Vec::new();
    for name in handles() {
        for side in [Side::Left, Side::Right] {
            if side == Side::Right && on_midline(name) {
                continue;
            }
            let at = |v: &[Vec3]| handle_position(name, side, mean, v);
            if let (Some(p), Some(n)) = (at(head), at(nrm)) {
                out.push((name, side, p, n));
            }
        }
    }
    out
}

/// A [`FaceStudio`] on its own thread. It draws the newest thing it was asked
/// for and leaves out what became old while it was busy.
#[derive(Debug)]
pub struct StudioWorker {
    ask: Sender<(FaceDraft, Look)>,
    drawn: Receiver<Result<Picture, String>>,
    stop: Arc<AtomicBool>,
}

impl StudioWorker {
    /// `space` is loaded on the thread, `drawn` is called after each picture
    /// (to wake the window).
    pub fn start(
        space: impl FnOnce() -> Option<PersonaShapeSpace> + Send + 'static,
        drawn: impl Fn() + Send + 'static,
    ) -> Self {
        let (ask, asked) = channel::<(FaceDraft, Look)>();
        let (send, receive) = channel();
        let stop = Arc::<AtomicBool>::default();
        let stopping = Arc::clone(&stop);
        std::thread::spawn(move || {
            let mut studio = FaceStudio::new(space());
            studio.stop = stopping;
            while let Ok(mut job) = asked.recv() {
                studio.stop.store(false, Ordering::Relaxed);
                while let Ok(newer) = asked.try_recv() {
                    job = newer;
                }
                let picture = studio.draw(&job.0, &job.1).map_err(|e| e.to_string());
                if job.1.fine && studio.stop.load(Ordering::Relaxed) {
                    // Half a picture; a newer one is asked for.
                    continue;
                }
                if send.send(picture).is_err() {
                    return;
                }
                drawn();
            }
        });
        Self {
            ask,
            drawn: receive,
            stop,
        }
    }

    /// Asks for a picture. A finished one that is still being drawn is given up;
    /// quick ones are not, so that a moving face keeps moving.
    pub fn ask(&self, draft: &FaceDraft, look: &Look) {
        self.stop.store(true, Ordering::Relaxed);
        // Fails only when the thread is gone, and `newest` then stays empty.
        let _ = self.ask.send((draft.clone(), look.clone()));
    }

    /// The newest picture since the last call.
    #[must_use]
    pub fn newest(&self) -> Option<Result<Picture, String>> {
        self.drawn.try_iter().last()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look() -> Look {
        Look {
            width: 96,
            height: 120,
            hair: false,
            ..Look::default()
        }
    }

    #[test]
    fn a_draft_survives_saving() {
        let mut d = FaceDraft::of("elowen").unwrap();
        assert!(d.is_untouched());
        d.controls.set_side("brow_up", Side::Left, 0.4);
        d.controls.drag("nose_tip", Side::Both, [0.0, 0.2, 0.1]);
        d.controls.pin("chin", Side::Both);
        d.build.testosterone = 0.6;
        assert!(!d.is_untouched());
        assert_eq!(FaceDraft::parse(&d.to_string()), Ok(d));
        assert!(FaceDraft::parse("cast=nobody at all").is_err());
        assert!(FaceDraft::parse("cast=Elowen\nbuild=age=x").is_err());
        let young = FaceDraft::parse("cast=Elowen\nbuild=age=12").unwrap();
        assert_eq!(young.build.age_years, 18.0);
    }

    #[test]
    fn undo_goes_back_and_forward() {
        let first = FaceDraft::of("Elowen").unwrap();
        let (mut now, mut h) = (first.clone(), History::default());
        h.record(first.clone(), &now);
        assert!(!h.can_undo());
        now.controls.set("jaw_width", 0.5);
        h.record(first.clone(), &now);
        let changed = now.clone();
        assert!(h.undo(&mut now) && now == first && h.redo(&mut now) && now == changed);
        assert!(h.undo(&mut now));
        now.controls.set("jaw_width", -0.5);
        h.record(first, &now);
        assert!(!h.can_redo());
    }

    #[test]
    fn a_dragged_point_follows_the_mouse() {
        let mut studio = FaceStudio::new(None);
        for (yaw, name, side) in [
            (0.0, "mouth_corner", Side::Left),
            (0.0, "mouth_corner", Side::Right),
            (30.0, "chin", Side::Left),
        ] {
            let mut d = FaceDraft::of("Elowen").unwrap();
            let look = Look { yaw, ..look() };
            let before = studio.draw(&d, &look).unwrap();
            let find = |p: &Picture| {
                *p.points
                    .iter()
                    .find(|p| p.name == name && p.side == side)
                    .unwrap()
            };
            let from = find(&before);
            assert!(from.facing);
            assert_eq!(before.point_at(from.at, 1.0).map(|p| p.name), Some(name));
            let by = [2.0, -1.5];
            d.controls.drag(name, side, before.drag(&from, by, false));
            let to = find(&studio.draw(&d, &look).unwrap());
            for k in 0..2 {
                let moved = to.at[k] - from.at[k];
                assert!(
                    (moved - by[k]).abs() < 0.6,
                    "{name} {side:?} {yaw}: {moved} for {}",
                    by[k]
                );
            }
        }
    }

    #[test]
    fn a_smile_moves_the_corners_only_while_it_lasts() {
        let mut studio = FaceStudio::new(None);
        let d = FaceDraft::of("Elowen").unwrap();
        let corner = |p: &Picture| {
            p.points
                .iter()
                .find(|p| p.name == "mouth_corner" && p.side == Side::Left)
                .unwrap()
                .at
        };
        let calm = studio.draw(&d, &look()).unwrap();
        let muscles = foreplay_people::Expression::Smile.muscles();
        let smile = studio.draw(&d, &Look { muscles, ..look() }).unwrap();
        assert!(corner(&smile)[0] > corner(&calm)[0]);
        assert_eq!(studio.draw(&d, &look()).unwrap().rgb, calm.rgb);
    }

    #[test]
    fn the_worker_draws_the_newest() {
        let w = StudioWorker::start(|| None, || {});
        let mut d = FaceDraft::of("Elowen").unwrap();
        for i in 0..4 {
            d.controls.set("jaw_width", i as f32 * 0.1);
            w.ask(&d, &look());
        }
        let first = w.drawn.recv().unwrap().unwrap();
        assert_eq!(first.rgb.len(), 96 * 120 * 3);
    }

    #[test]
    fn default_draft_opens_on_the_newest_cast() {
        let (set_name, members) = crate::face_cast::latest_cast_set();
        assert_eq!(set_name, "genny");
        let draft = FaceDraft::default();
        assert!(
            members.iter().any(|m| m.name == draft.cast),
            "FaceDraft::default() cast `{}` must belong to latest_cast `{set_name}`",
            draft.cast
        );
        assert!(
            crate::face_cast::latest_cast()
                .iter()
                .any(|m| m.name == draft.cast)
        );
    }

    #[test]
    fn cached_seated_mouth_matches_fresh_seating_across_animated_draws() {
        let mut studio = FaceStudio::new(None);
        let mut draft = FaceDraft::default();
        let smile = foreplay_people::Expression::Smile.muscles();
        let mut speaking = smile;
        speaking.jaw_open = 0.55;

        let pic1 = studio
            .draw(&draft, &Look { muscles: smile, ..look() })
            .unwrap();
        let cached = studio
            .calm
            .as_ref()
            .and_then(|c| c.seated_mouth.clone())
            .expect("seated_mouth must be cached after animated draw");
        let calm_head = studio.calm.as_ref().unwrap().head.clone();
        let fresh = studio.mouth.clone().seated(&studio.mean_cm, &calm_head);
        assert_eq!(
            cached.pose_tongue(&studio.mean_cm, &calm_head, &smile).positions,
            fresh.pose_tongue(&studio.mean_cm, &calm_head, &smile).positions
        );

        let _pic_open = studio
            .draw(&draft, &Look { muscles: speaking, ..look() })
            .unwrap();
        assert_eq!(
            studio.calm.as_ref().and_then(|c| c.seated_mouth.as_ref()),
            Some(&cached),
            "seated_mouth must stay cached across animated frames on the same draft"
        );
        assert_eq!(
            cached.pose_tongue(&studio.mean_cm, &calm_head, &speaking).positions,
            fresh.pose_tongue(&studio.mean_cm, &calm_head, &speaking).positions
        );

        let pic2 = studio
            .draw(&draft, &Look { muscles: smile, ..look() })
            .unwrap();
        assert_eq!(pic1.rgb, pic2.rgb);

        // Editing the draft invalidates `Calm` and re-seats on the next animated draw.
        assert!(draft.controls.set("jaw_width", 0.35));
        let _neutral = studio
            .draw(&draft, &Look { alive: None, ..look() })
            .unwrap();
        assert!(studio.calm.as_ref().unwrap().seated_mouth.is_none());
        assert!(studio.calm.as_ref().unwrap().calm_visible_tris.is_some());

        let _pic3 = studio
            .draw(&draft, &Look { muscles: speaking, ..look() })
            .unwrap();
        let reseated = studio
            .calm
            .as_ref()
            .and_then(|c| c.seated_mouth.as_ref())
            .expect("seated_mouth must re-populate after draft edit");
        let new_calm_head = &studio.calm.as_ref().unwrap().head;
        let expected = studio.mouth.clone().seated(&studio.mean_cm, new_calm_head);
        assert_eq!(
            reseated
                .pose_tongue(&studio.mean_cm, new_calm_head, &speaking)
                .positions,
            expected
                .pose_tongue(&studio.mean_cm, new_calm_head, &speaking)
                .positions
        );
    }
}
