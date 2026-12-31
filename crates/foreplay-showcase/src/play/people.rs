//! Genny people (`foreplay-people`, faces from `foreplay-persona`) drawn in
//! the island: skin and clothes posed every frame, and a head with real eyes,
//! lashes, brows and hair strands that rides on the skull.

use super::flesh::GameFlesh;
use super::marks::Mark;
use super::slings::Sling;
use super::skin::{GameSkin, SkinCoat, Wrinkled, ROSY};
use super::DynDraw;
use crate::mesh::{mat, Mesh, Vertex};
use crate::workers;
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_anatomy::pose::{affine_mul, Affine};
use foreplay_people::attire::{Attire, CLOTH, Draw, PRINTED, SHINY};
use foreplay_people::{Cheeks, FaceMuscles, LooseGarment, MotionLibrary, Outfit, Person, Piece, PoseSpec, Side, Style};
use foreplay_people::face::FACE_SHAPES;
use foreplay_eris::inner::Feels;
use foreplay_eris::living::wounds::Site;
use foreplay_motion::feeling::{Heart, Manner};
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::face_instinct_bridge::{face_muscles_to_instinct, instinct_to_face_muscles};
use foreplay_persona::aging::CreaseTable;
use foreplay_persona::face_space::FaceParams;
use foreplay_persona::finished::{Finished, HairFall, LiveFace, Shape};
use foreplay_persona::people_bridge::people_params;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

/// Only the two recurring presets share immutable clips. Custom styles
/// are never retained, and each actor still owns its matcher and driver.
pub(super) fn shared_motion(style: &Style) -> MotionLibrary {
    static WALK: OnceLock<MotionLibrary> = OnceLock::new();
    static CONFIDENT: OnceLock<MotionLibrary> = OnceLock::new();
    let key = style_bits(*style);
    let slot = if key == style_bits(Style::default()) {
        &WALK
    } else if key == style_bits(Style::confident()) {
        &CONFIDENT
    } else {
        return MotionLibrary::own(style);
    };
    slot.get_or_init(|| MotionLibrary::own(style)).clone()
}

// Include every field, even if the preset gains another parameter later.
fn style_bits(style: Style) -> [u32; 11] {
    let Style { walk_speed, stride_s, bounce, sway, hip_drop, hip_turn, arm_swing, elbow, lean, head_down, foot_out } = style;
    [walk_speed, stride_s, bounce, sway, hip_drop, hip_turn, arm_swing, elbow, lean, head_down, foot_out].map(f32::to_bits)
}

/// Who the player is, by name in Persona's cast (newest set, `GENNY`).
pub const PLAYER: &str = "Mateo";

/// The people in town, by name (`GENNY` cast); walkers beyond these are random people.
pub const TOWN: [&str; 16] = [
    "Selene", "Thalia", "Imani", "Leander", "Vesna", "Kenji", "Tunde", "Signe", "Marisol", "Nikolai", "Hyejin", "Kwaku", "Colette", "Farhad",
    "Malia", "Anton",
];

/// Who plays the townsfolk with a story, in the order of `rpg::content::roster`.
pub const STORY: [&str; 14] = [
    "Nazanin", "Kamal", "Klara", "Reza", "Navid", "Casimir", "Roya", "Altan", "Sorcha", "Yusuf", "Jelani", "Zofia", "Andre", "Makena",
];

/// Hair strands on the player's head. Each is drawn wider than a real hair, so
/// that a few thousand cover the scalp.
pub const HAIR: usize = foreplay_persona::finished::FULL_HAIR;
/// Fewer and wider, for people seen from further away.
pub const FAR_HAIR: usize = 1_800;

/// One person, ready to draw.
pub struct GamePerson {
    pub person: Person,
    hair: Tresses,
    /// The same hair with as many strands as it takes close by, and whether that is the one now
    /// in [`Self::hair`]: see [`Self::seen_from`].
    fuller: Option<Box<Tresses>>,
    full: bool,
    /// So close that the drops of blood on them are seen one by one.
    near: bool,
    /// Eyes, lashes and brows as they are now.
    face: Arc<Mesh>,
    parts: LiveFace,
    /// The living skin; without one it lies still.
    pub skin: Option<GameSkin>,
    /// Working muscles and soft flesh; without them the body only follows its bones.
    pub flesh: Option<GameFlesh>,
    /// Their wrinkles, once they have a place for them ([`Self::wrinkle`]).
    pub wrinkles: Option<Wrinkled>,
    creases: Option<Arc<CreaseTable>>,
    coat: SkinCoat,
    marks: Vec<Mark>,
    /// An arm in a sling.
    pub(super) sling: Option<Sling>,
    /// Skin triangles, without the ones that close the eyes.
    indices: Vec<u32>,
    /// Those of the left and of the right foot that a shoe hides.
    shod: [Vec<u32>; 2],
    /// How many of `indices` are there without a foot of `shod`.
    bare: usize,
    /// The foot in plaster, `true` for the left: no shoe goes on it.
    cast_on: Option<bool>,
    /// The skull's joint at rest.
    skull: Vec3,
    /// Between the eyes at rest.
    eyes: Vec3,
    /// Loose clothes over the bare base body, with their colours; empty for
    /// people whose clothes are painted on.
    clothes: Vec<(LooseGarment, Vec3)>,
    /// Real sewn clothes over bare skin, and the game time they were last moved at.
    attire: Option<(Attire, Option<f32>)>,
    /// How far off they are looked at from, metres: their clothes need fewer triangles from afar.
    pub from: f32,
    coarse: Vec<CoarseCloth>,
    /// They wear something for a while (skates): new clothes for them have to wait.
    pub keeps_on: bool,
    /// What they feel now, for [`Self::live`] to show: `foreplay_eris`'s
    /// `Cast::feels` or `World::feels`. Calm until told.
    pub feels: Feels,
    /// The face and turn of the head that go with what they say now.
    pub says: Option<foreplay_motion::feeling::Felt>,
    heart: Heart,
    lived: Option<f32>,
    /// How the feeling holds the head, against the neck.
    pub nod: Quat,
    /// Their cheeks, and when they last moved.
    cheeks: Option<Cheeks>,
    swung: Option<f32>,
    smile: f32,
    /// [`Person::rest_skin`] from [`Self::live`], and the face it is for, until [`Self::lay`].
    now: Option<([f32; FACE_SHAPES], Vec<[f32; 3]>)>,
    /// Somebody else is about to move this body ([`Self::changes_hands`]): keep how it lies.
    pub remembers: bool,
    /// How it lay last, in the world.
    last: Option<Laid>,
    /// It is on its way from there, since then.
    comes_from: Option<(Laid, Option<f32>)>,
}

/// From one way of moving a body to another, seconds.
const HANDS_OVER: f32 = 0.35;

/// A head of hair.
#[derive(Debug)]
pub struct Tresses {
    /// As it hangs now, seen from the skull.
    mesh: Arc<Mesh>,
    /// Its points with the head upright.
    combed: Vec<Vec3>,
    fall: HairFall,
}

fn shape_mesh(s: &Shape, eyes: usize) -> Mesh {
    Mesh {
        vertices: (0..s.positions.len())
            .map(|i| match s.along.get(i) {
                Some(a) => Vertex { uv: [a.x, a.y], aux: a.z, ..vertex(s.positions[i], s.normals[i], s.colours[i], mat::HAIR) },
                None => vertex(s.positions[i], s.normals[i], s.colours[i], if i < eyes { mat::GLOSS_PAINT } else { mat::FABRIC }),
            })
            .collect(),
        indices: s.triangles.clone(),
    }
}

impl Tresses {
    fn new(hair: &Shape, fall: HairFall) -> Self {
        let mesh = shape_mesh(hair, 0);
        Self { combed: mesh.vertices.iter().map(|v| v.pos.into()).collect(), fall, mesh: Arc::new(mesh) }
    }
}

/// From this near few wide strands look like few wide strands, metres.
const CLOSE_UP: f32 = 7.0;

/// A body as a pose has it.
#[derive(Clone, Debug, Default)]
pub struct Laid {
    /// [`Person::bone_matrices`].
    pub mats: Vec<Affine>,
    /// [`Person::skin`].
    pub skin: Vec<[f32; 3]>,
    /// The skull's joint, and its turn from rest.
    pub skull: Vec3,
    pub turn: Quat,
}

impl Laid {
    /// The same, placed by `by` (which only turns and shifts).
    #[must_use]
    pub fn moved(&self, by: Mat4) -> Self {
        let rows = by.transpose();
        let row = [rows.x_axis, rows.y_axis, rows.z_axis].map(|r| r.to_array());
        Self {
            mats: self.mats.iter().map(|m| affine_mul(&row, m)).collect(),
            skin: self.skin.iter().map(|p| by.transform_point3(Vec3::from(*p)).to_array()).collect(),
            skull: by.transform_point3(self.skull),
            turn: by.to_scale_rotation_translation().1 * self.turn,
        }
    }

    /// Part of the way to it from `from`, 0..1.
    pub fn come_from(&mut self, from: &Self, share: f32) {
        for (m, f) in self.mats.iter_mut().flatten().flatten().zip(from.mats.iter().flatten().flatten()) {
            *m = f + (*m - f) * share;
        }
        for (p, f) in self.skin.iter_mut().zip(&from.skin) {
            *p = Vec3::from(*f).lerp(Vec3::from(*p), share).to_array();
        }
        self.skull = from.skull.lerp(self.skull, share);
        self.turn = from.turn.slerp(self.turn, share);
    }
}

/// What it takes to cut clothes for somebody on another thread ([`GamePerson::fitting`]).
#[derive(Clone, Debug)]
pub struct Fitting {
    /// With bare skin.
    pub person: Person,
    looks: FaceParams,
    eyes: Vec3,
}

impl Fitting {
    /// The same cut and colour, at another strand count, without remaking the person.
    pub(super) fn tresses(&self, strands: usize) -> Option<Tresses> {
        let (hair, fall) = Finished::hair_only(&self.person, &self.looks, strands, self.eyes)?;
        Some(Tresses::new(&hair, fall))
    }

    /// The person in `attire`, for [`GamePerson::change_into`].
    pub fn put_on(&self, attire: Attire) -> Option<Clothed> {
        // Skin that is never seen would only poke through.
        let mut under = vec![false; self.person.body.rest_positions.len()];
        attire.hidden().iter().for_each(|i| under[*i as usize] = true);
        // Bare toes and arms are other skin than the painted body's.
        let bare = Finished::skin_only(&self.person, &self.looks)?;
        let source = bare.source;
        let (hides, shows): (Vec<_>, Vec<_>) = bare.triangles.chunks_exact(3).partition(|t| t.iter().all(|i| under[source[*i as usize] as usize]));
        // As high as a shoe goes.
        let rest = &self.person.body.rest_positions;
        let sole = rest.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let foot = |left: bool| hides.iter().filter(|t| t.iter().all(|i| { let p = rest[source[*i as usize] as usize]; p[1] < sole + 0.15 && (p[0] > 0.0) == left })).flat_map(|t| t.iter().copied()).collect();
        let shod = [foot(true), foot(false)];
        let indices = shows.concat();
        Some(Clothed { attire, coat: SkinCoat::new(&self.person, &bare.colours, self.looks.melanin), shod, indices, outfit: self.person.outfit })
    }
}

/// A piece of clothing for looking at from afar: a few of its own points, and triangles between them.
struct CoarseCloth {
    points: Vec<u32>,
    /// Which of those stands for each point of the whole piece.
    name: Vec<u32>,
}

impl CoarseCloth {
    /// From this far off (m) it is worn, and what lies this close together (m) is one point: half
    /// a dot of a full HD screen.
    const FROM: f32 = 34.0;
    const CELL: f32 = 0.018;

    fn of(d: &Draw) -> Self {
        // One point stands for all in its cell that look the same way: the two sides of a cloth stay apart.
        let mut cells: HashMap<([i32; 3], [bool; 3], u8), u32> = HashMap::new();
        let mut points = Vec::new();
        let name = (0..d.at.len()).map(|i| {
            let cell = (d.at[i] / Self::CELL).floor().as_ivec3().to_array();
            *cells.entry((cell, d.normals[i].to_array().map(|x| x > 0.0), d.shiny[i])).or_insert_with(|| {
                points.push(i as u32);
                points.len() as u32 - 1
            })
        }).collect();
        Self { points, name }
    }

    /// Its triangles in this pose: which of them lie hidden changes as somebody moves.
    fn indices(&self, d: &Draw) -> Vec<u32> {
        let thin = d.tris.iter().map(|t| t.map(|i| self.name[i as usize]));
        thin.filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]).flatten().collect()
    }
}

/// Clothes that hang on somebody.
pub struct Clothed {
    attire: Attire,
    coat: SkinCoat,
    shod: [Vec<u32>; 2],
    indices: Vec<u32>,
    outfit: Outfit,
}

/// The eyes compensate for the final head movement. Persona turns the
/// eyeballs through 33 and 24 degrees at full activation, respectively.
pub fn snow_face(now: &foreplay_motion::wade::Wading) -> foreplay_people::FaceMuscles {
    let effort = now.exertion;
    let strain = (0.5 * now.brace + 0.5 * effort).clamp(0.0, 1.0);
    foreplay_people::FaceMuscles {
        blink: [now.flinch; 2],
        jaw_open: effort * (0.13 + 0.07 * now.breath),
        nostril_flare: [effort * (0.09 + 0.06 * now.breath); 2],
        corrugator: [0.20 * strain; 2],
        orbicularis_oculi: [0.12 * strain; 2],
        lip_tighten: [0.12 * now.brace; 2],
        look_side: [now.eye_turn[0].to_degrees() / 33.0; 2],
        look_up: [now.eye_turn[1].to_degrees() / 24.0; 2],
        ..Default::default()
    }
}

impl GamePerson {
    /// Someone from the cast, by name, with so many hair strands.
    pub fn named(name: &str, strands: usize) -> Option<Self> {
        Self::named_in(name, strands, |_| {})
    }

    /// [`Self::named`] after `change` to their outfit.
    pub fn named_in(name: &str, strands: usize, change: impl FnOnce(&mut Outfit)) -> Option<Self> {
        let (person, looks) = Self::cast(name, change)?;
        Self::dressed(person, &looks, strands)
    }

    /// [`Self::named_in`], at another age.
    pub fn named_at(name: &str, years: f32, strands: usize, change: impl FnOnce(&mut Outfit)) -> Option<Self> {
        let (young, _) = Self::cast(name, change)?;
        let (mut person, looks) = foreplay_persona::aging::person_at(cast_member(name)?, years).ok()?;
        person.set_outfit(Outfit { hair_color: person.outfit.hair_color, ..young.outfit });
        Self::dressed(person, &looks, strands)
    }

    /// [`Self::named`] in a shirt, trousers and shoes that hang and swing,
    /// over plain skin.
    pub fn named_in_clothes(name: &str, strands: usize) -> Option<Self> {
        let (mut person, looks) = Self::cast(name, |_| {})?;
        let o = person.outfit;
        let clothes: Vec<_> = LooseGarment::outfit(&person)
            .into_iter()
            .map(|g| {
                let dye = match g.piece {
                    Piece::Shirt => o.top,
                    Piece::Trousers => o.bottom,
                    // Light shoes under trousers of the same colour.
                    Piece::Shoes if Vec3::from(o.shoes).distance(o.bottom.into()) < 0.3 => [0.80, 0.82, 0.86],
                    Piece::Shoes => o.shoes,
                };
                (g, Vec3::from(dye))
            })
            .collect();
        person.set_outfit(o.base_body());
        let mut one = Self::dressed(person, &looks, strands)?;
        // Skin that is never seen would only poke through.
        let under: HashSet<u32> = clothes.iter().flat_map(|(g, _)| g.covers()).collect();
        let source = one.person.mesh(&one.person.pose(&PoseSpec::rest()).ok()?).source;
        one.indices = one.indices.chunks_exact(3).filter(|t| !t.iter().all(|i| under.contains(&source[*i as usize]))).flatten().copied().collect();
        one.bare = one.indices.len();
        one.clothes = clothes;
        Some(one)
    }

    fn cast(name: &str, change: impl FnOnce(&mut Outfit)) -> Option<(Person, FaceParams)> {
        let c = cast_member(name)?;
        let mut person = cast_person(c).ok()?;
        // Everyone their own trousers and shoes, in bright colours.
        let seed = name.bytes().fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(b.into()));
        let bright = |c: [f32; 3]| c.iter().copied().fold(0.0, f32::max) - c.iter().copied().fold(1.0, f32::min) > 0.4;
        let own = (0..32).map(|k| Outfit::random(seed + k, person.recipe.sex)).find(|o| bright(o.bottom) && bright(o.shoes) && o.bottom != person.outfit.top)?;
        let mut outfit = Outfit { bottom: own.bottom, shoes: own.shoes, sleeves: own.sleeves, legs: own.legs, ..person.outfit };
        change(&mut outfit);
        person.set_outfit(outfit);
        Some((person, c.params()))
    }

    /// Any other person.
    pub fn new(person: Person, strands: usize) -> Option<Self> {
        let looks = people_params(&person);
        Self::dressed(person, &looks, strands)
    }

    /// Puts eyes, brows and hair on `person` (tens of milliseconds: use a
    /// worker thread).
    fn dressed(person: Person, looks: &FaceParams, strands: usize) -> Option<Self> {
        let skull = (0..person.anatomy.bones().len()).find(|i| person.anatomy.bone_name(*i) == Some("skull"))?;
        let h = person.anatomy.bones()[skull].head;
        let done = Finished::new(&person, looks, strands)?;
        let front = shape_mesh(&done.face, done.eye_points);
        let coat = SkinCoat::new(&person, &done.colours, looks.melanin);
        let eyes = (done.globes[0].centre + done.globes[1].centre) * 0.5;
        let parts = done.live_face(&person, looks);
        let hair = Tresses::new(&done.hair, done.fall);
        let heart = Heart::new(person.recipe.seed).with(Manner::own(person.recipe.seed));
        let cheeks = Cheeks::new(&person);
        Some(Self { remembers: false, last: None, comes_from: None, now: None, attire: None, from: 0.0, coarse: Vec::new(), keeps_on: false, cheeks, swung: None, smile: 0.0, clothes: Vec::new(), feels: Feels::CALM, says: None, heart, lived: None, nod: Quat::IDENTITY, skin: None, flesh: None, wrinkles: None, creases: done.creases.map(Arc::new), coat, marks: Vec::new(), sling: None, hair, fuller: None, full: false, near: true, face: Arc::new(front), parts, bare: done.triangles.len(), shod: Default::default(), cast_on: None, indices: done.triangles, skull: Vec3::new(h[0], h[1], h[2]), eyes, person })
    }

    /// Shows this person's wrinkles, in place `who` of the renderer
    /// (1 to [`crate::render::WRINKLED`]; no two people in a picture share one).
    pub fn wrinkle(&mut self, who: usize) {
        self.wrinkles = self.creases.clone().map(|table| Wrinkled { who, table, face: Default::default() });
        self.coat.wrinkle(if self.wrinkles.is_some() { who } else { 0 });
    }

    /// The face at game time `t`, before [`Person::pose`]: `meant` on top of
    /// their own resting face, which blinks, looks around and breathes, and
    /// what they feel over both.
    pub fn live(&mut self, meant: &FaceMuscles, t: f32) {
        let dt = self.lived.map_or(0.0, |l| t - l);
        self.lived = Some(t);
        let (meant, turned) = self.says.map_or_else(|| (face_muscles_to_instinct(meant), [0.0; 3]), |s| (s.face, s.head));
        let felt = self.heart.step(&self.feels.all(), &meant, dt);
        let [down, left, lean] = [0, 1, 2].map(|k| (felt.head[k] + turned[k]).to_radians());
        self.nod = Quat::from_rotation_y(left) * Quat::from_rotation_x(down) * Quat::from_rotation_z(-lean);
        let m = self.person.live_face(&instinct_to_face_muscles(&felt.face), t);
        self.sync_expression(&m);
    }

    /// Evaluate one explicit expression for a bind-pose capture. This
    /// keeps the lids, brows and iris colours in sync without advancing
    /// the independent blink, breathing and emotion clocks in [`Self::live`].
    pub fn pose_expression(&mut self, m: &FaceMuscles) {
        self.person.set_face(m);
        self.sync_expression(m);
    }

    fn sync_expression(&mut self, m: &FaceMuscles) {
        self.smile = (m.zygomaticus_major[0] + m.zygomaticus_major[1]) * 0.5;
        if let Some(w) = &mut self.wrinkles {
            w.face = CreaseTable::face(m);
        }
        let now = self.person.rest_skin();
        let point = self.parts.with(&now, m);
        workers::fill(&mut Arc::make_mut(&mut self.face).vertices, |i, v| {
            let (at, c) = point(i);
            (v.pos, v.color) = (at.into(), [c.x, c.y, c.z, 1.0]);
        });
        drop(point);
        self.now = Some((*self.person.face_weights(), now));
    }

    /// They have just stumbled or the like: see [`Heart::caught`].
    pub fn caught(&mut self, strength: f32, toward: [f32; 2]) {
        self.heart.caught(strength, toward);
    }

    /// Lets muscles work and flesh swing at game time `t` on a body from
    /// [`Self::lay`] that `model` places.
    pub fn flesh_out(&mut self, laid: &mut Laid, model: Mat4, t: f32) {
        let Some(f) = &mut self.flesh else { return };
        f.lay(laid, model, self.skin.as_ref().map(GameSkin::vitals), t);
    }

    /// Lets the cheeks come after the head at game time `t`, on a `skin` from
    /// [`Person::pose`] with the skull as in [`Self::draws`].
    pub fn swing_cheeks(&mut self, skin: &mut [[f32; 3]], skull: Vec3, turn: Quat, model: Mat4, t: f32) {
        let Some(c) = &mut self.cheeks else { return };
        let dt = self.swung.map_or(0.0, |l| t - l);
        self.swung = Some(t);
        let (_, way, _) = model.to_scale_rotation_translation();
        c.step(model.transform_point3(skull), way * turn, self.smile, dt);
        c.lay(skin, turn);
    }

    /// Draws the person with `skin` from [`Person::pose`], the skull's joint at
    /// `skull` turned by `turn` from rest; everything placed by `model`.
    pub fn draws(&self, skin: &[[f32; 3]], skull: Vec3, turn: Quat, model: Mat4) -> [DynDraw; 3] {
        let at = workers::run(|| self.person.surface(skin));
        let (vertices, indices) = self.coat.dress((&at.0, &at.1), &self.indices, self.skin.as_ref(), self.near);
        let head = Mat4::from_rotation_translation(turn, skull) * Mat4::from_translation(-self.skull);
        let head = |m: &Arc<Mesh>| DynDraw { skin: None, mesh: m.clone(), model: model * head };
        [DynDraw { skin: None, mesh: Arc::new(Mesh { vertices, indices }), model }, head(&self.face), head(&self.hair.mesh)]
    }

    /// The skin that [`Self::draws`] shows, by its points before any of it folds.
    pub fn skin_triangles(&self) -> &[u32] {
        &self.indices
    }

    /// For [`super::wardrobe::clothes`].
    pub fn fitting(&self) -> Fitting {
        let mut person = self.person.clone();
        person.set_outfit(person.outfit.base_body());
        Fitting { person, looks: self.parts.looks.clone(), eyes: self.eyes }
    }

    /// Real clothes instead of the ones painted on, or of others: those come back.
    pub fn change_into(&mut self, c: Clothed) -> Option<Clothed> {
        let outfit = self.person.outfit;
        self.person.set_outfit(c.outfit);
        self.coarse.clear();
        let attire = self.attire.replace((c.attire, None));
        let mut coat = std::mem::replace(&mut self.coat, c.coat);
        coat.marked(&[], &[]);
        self.indices.truncate(self.bare);
        self.bare = c.indices.len();
        let indices = std::mem::replace(&mut self.indices, c.indices);
        let shod = std::mem::replace(&mut self.shod, c.shod);
        self.shows_foot();
        self.coat.marked(&self.marks, &self.indices);
        self.coat.wrinkle(self.wrinkles.as_ref().map_or(0, |w| w.who));
        attire.map(|(attire, _)| Clothed { attire, coat, shod, indices, outfit })
    }

    /// Is this person in real clothes by now?
    pub fn is_clothed(&self) -> bool {
        self.attire.is_some()
    }

    /// The real clothes, once they hang.
    pub fn attire(&self) -> Option<&Attire> {
        self.attire.as_ref().map(|a| &a.0)
    }

    /// The body in a pose, with the skull there.
    pub fn lay(&mut self, pose: &PoseSpec, skull: Vec3, turn: Quat) -> Option<Laid> {
        let mats = self.person.bone_matrices(pose).ok()?;
        let rest = self.now.take().filter(|(face, _)| face == self.person.face_weights()).map_or_else(|| self.person.rest_skin(), |(_, skin)| skin);
        Some(Laid { skin: self.person.body.skin_from(rest, &mats), mats, skull, turn })
    }

    /// [`Self::draws`] with their clothes, which follow the body from the last call. `t`: game
    /// time.
    pub fn wears(&mut self, mut laid: Laid, t: f32, model: Mat4) -> Vec<DynDraw> {
        if let Some((from, since)) = &mut self.comes_from {
            let share = ((t - *since.get_or_insert(t)) / HANDS_OVER).clamp(0.0, 1.0);
            if share < 1.0 {
                laid.come_from(&from.moved(model.inverse()), share * share * (3.0 - 2.0 * share));
            } else {
                self.comes_from = None;
            }
        }
        if self.remembers {
            self.last = Some(laid.moved(model));
        }
        if let Some((attire, last)) = &mut self.attire {
            let dt = last.map_or(0.0, |l| t - l);
            *last = Some(t);
            // Not seen for a while: at rest.
            attire.step(&laid.mats, &mut laid.skin, if dt > 0.25 { 0.0 } else { dt });
        }
        let sling = self.sling.as_mut().map(|s| {
            let worn: Vec<_> = self.attire.iter().flat_map(|(a, _)| a.draws()).map(|d| (d.at, d.normals)).collect();
            s.draw(&laid, &worn, model)
        });
        let mut coarse = std::mem::take(&mut self.coarse);
        let clothes = || {
            let Some((attire, _)) = &self.attire else { return Vec::new() };
            let draws = attire.draws();
            let afar = self.from > CoarseCloth::FROM && !*super::drive::parts::WHOLE;
            if afar && coarse.len() != draws.len() {
                coarse = draws.iter().map(CoarseCloth::of).collect();
            }
            let one = |k: usize| {
                let d = &draws[k];
                let stuff = super::cloth::number(d.cloth) as f32;
                let point = |i: usize| match d.shiny[i] {
                    look @ (CLOTH | PRINTED) => {
                        let [r, g, b] = d.colours[i];
                        let drawn = if look == PRINTED { d.drawn as f32 } else { 0.0 };
                        Vertex { uv: d.flat[i], aux: stuff, color: [r, g, b, drawn], ..vertex(d.at[i], d.normals[i], Vec3::ONE, mat::CLOTH) }
                    }
                    look => vertex(d.at[i], d.normals[i], d.colours[i].into(), if look == SHINY { mat::GLOSS_PAINT } else { mat::FABRIC }),
                };
                let mesh = match coarse.get(k).filter(|c| afar && c.name.len() == d.at.len()) {
                    Some(c) => Mesh { vertices: workers::list(c.points.len(), |i| point(c.points[i] as usize)), indices: c.indices(d) },
                    None => Mesh { vertices: workers::list(d.at.len(), point), indices: d.tris.as_flattened().to_vec() },
                };
                DynDraw { skin: None, mesh: Arc::new(mesh), model }
            };
            workers::each(&(0..draws.len()).collect::<Vec<_>>(), |k| one(*k))
        };
        let (mut out, body) = workers::both(clothes, || self.draws(&laid.skin, laid.skull, laid.turn, model));
        let [skin, face, mut hair] = body;
        let near = self.from <= CoarseCloth::FROM || *super::drive::parts::WHOLE;
        if near && !out.is_empty() {
            let from = hair.model.inverse() * model;
            let cloth: Vec<_> = out.iter().flat_map(|d| &d.mesh.vertices).map(|v| (from.transform_point3(v.pos.into()), from.transform_vector3(v.normal.into()))).collect();
            let mut at: Vec<Vec3> = hair.mesh.vertices.iter().map(|v| v.pos.into()).collect();
            if self.hair.fall.tuck(&mut at, &cloth) {
                let mut mesh = Mesh::clone(&hair.mesh);
                mesh.vertices.iter_mut().zip(at).for_each(|(v, p)| v.pos = p.to_array());
                hair.mesh = Arc::new(mesh);
            }
        }
        self.coarse = coarse;
        out.extend([skin, face, hair]);
        out.extend(sling);
        out
    }

    /// From now on something else moves this body. It comes over from how it lay last, if it
    /// was told to [remember](Self::remembers) that.
    pub fn changes_hands(&mut self) {
        self.comes_from = self.last.take().map(|l| (l, None));
    }

    /// The blood leaves their skin, 0 to 1: they are hurt or ill.
    pub fn pales(&mut self, much: f32) {
        self.coat.blood = ROSY + (-0.6 - ROSY) * much.clamp(0.0, 1.0);
    }

    /// What injuries leave on their skin now.
    pub fn marked(&mut self, marks: &[Mark]) {
        let marks = super::marks::fit_for(self.age(), marks);
        if self.marks != marks {
            self.marks = marks;
            self.cast_on = self.marks.iter().find(|m| m.kind == super::marks::Kind::Plaster && m.site == Site::Foot).map(|m| m.left);
            self.shows_foot();
            self.coat.marked(&self.marks, &self.indices);
        }
    }

    /// A foot in plaster is seen instead of the shoe.
    fn shows_foot(&mut self) {
        let all: usize = self.shod.iter().map(Vec::len).sum();
        if let Some((attire, _)) = &mut self.attire {
            attire.shoe_off(&self.person, self.cast_on.map(|left| if left { Side::Left } else { Side::Right }));
            self.indices.truncate(self.bare);
            if let (Some(left), true) = (self.cast_on, all > 0) {
                self.indices.extend(&self.shod[usize::from(!left)]);
            }
            self.coarse.clear();
        }
    }

    /// Waits for what [`Self::marked`] cuts on a thread of its own: for stills.
    pub fn waits_for_wounds(&self) {
        self.coat.wait();
    }

    /// Lets the hair hang down from a skull turned by `turn` from rest, for
    /// the next [`Self::draws`].
    pub fn let_hair_fall(&mut self, turn: Quat) {
        let Tresses { mesh, combed, fall } = &mut self.hair;
        let fallen = fall.hang(combed, turn);
        for (v, p) in Arc::make_mut(mesh).vertices.iter_mut().zip(fallen.as_ref().unwrap_or(combed)) {
            v.pos = p.to_array();
        }
    }

    /// Their hair with every strand, for who comes close ([`Self::seen_from`]).
    pub fn grows(&mut self, fuller: Tresses) {
        let old = std::mem::replace(&mut self.full, false);
        if old && let Some(f) = &mut self.fuller {
            std::mem::swap(&mut self.hair, f);
        }
        self.fuller = Some(Box::new(fuller));
    }

    /// The hair of a person made with more strands.
    pub fn tresses(self) -> Tresses {
        self.hair
    }

    /// Somebody looks at them from `d` metres away. Not back and forth at the edge.
    pub fn seen_from(&mut self, d: f32) {
        let full = d < if self.full { CLOSE_UP + 1.0 } else { CLOSE_UP };
        self.near = d < if self.near { 6.0 } else { 5.0 };
        if full != self.full && let Some(f) = &mut self.fuller {
            std::mem::swap(&mut self.hair, f);
            self.full = full;
        }
    }

    /// The loose clothes `dt` seconds later on a body with `skin`, as in
    /// [`Self::draws`].
    pub fn clothes(&mut self, skin: &[[f32; 3]], dt: f32, model: Mat4) -> Vec<DynDraw> {
        self.clothes
            .iter_mut()
            .map(|(g, dye)| {
                g.step(skin, dt.min(0.05));
                let (at, normals) = g.mesh();
                let vertices = at.iter().zip(&normals).map(|(p, n)| vertex(*p, *n, *dye, mat::FABRIC)).collect();
                DynDraw { skin: None, mesh: Arc::new(Mesh { vertices, indices: g.triangles.iter().flatten().copied().collect() }), model }
            })
            .collect()
    }

    /// Their age in years.
    pub fn age(&self) -> f32 {
        self.parts.looks.age_years
    }

    /// Between the eyes, for a skull as in [`Self::draws`].
    pub fn eyes(&self, skull: Vec3, turn: Quat) -> Vec3 {
        skull + turn * (self.eyes - self.skull)
    }
}

fn vertex(pos: Vec3, normal: Vec3, c: Vec3, mat: u32) -> Vertex {
    Vertex { pos: pos.into(), normal: normal.into(), uv: [0.0; 2], color: [c.x, c.y, c.z, 1.0], mat, aux: 0.0, wind: 0.0, ao: 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Clothes;

    #[test]
    fn motion_databases_are_shared_only_for_exact_presets() {
        let walk = shared_motion(&Style::default()).database();
        let confident = shared_motion(&Style::confident()).database();
        assert!(Arc::ptr_eq(&walk, &shared_motion(&Style::default()).database()));
        assert!(Arc::ptr_eq(&confident, &shared_motion(&Style::confident()).database()));
        assert!(!Arc::ptr_eq(&walk, &confident));
        let mut custom = Style::confident();
        custom.foot_out = f32::from_bits(custom.foot_out.to_bits() + 1);
        let changed = shared_motion(&custom).database();
        assert!(!Arc::ptr_eq(&confident, &changed));
        assert!(!Arc::ptr_eq(&walk, &changed));
    }

    #[test]
    fn streamed_hair_and_bare_skin_match_full_builds() {
        for (name, set) in [("Selene", Clothes::Colorful), ("Kenji", Clothes::Dark)] {
            let make = |strands| GamePerson::named_in(name, strands, |o| {
                crate::play::wardrobe::painted_in(set, name, o);
                o.hair_color = [0.22, 0.08, 0.03];
            }).unwrap();
            let fit = make(FAR_HAIR).fitting();
            let hair = fit.tresses(HAIR).unwrap();
            let expected = make(HAIR).tresses();
            assert!(!hair.combed.is_empty());
            assert!(bytemuck::cast_slice::<Vertex, u8>(&hair.mesh.vertices) == bytemuck::cast_slice::<Vertex, u8>(&expected.mesh.vertices));
            assert!(hair.mesh.indices == expected.mesh.indices);
            assert!(hair.combed == expected.combed);
            let turn = Quat::from_rotation_x(0.7);
            assert!(hair.fall.hang(&hair.combed, turn) == expected.fall.hang(&expected.combed, turn));

            let bare = Finished::skin_only(&fit.person, &fit.looks).unwrap();
            let full = Finished::new(&fit.person, &fit.looks, 1).unwrap();
            let source = fit.person.mesh(&fit.person.pose(&PoseSpec::rest()).unwrap()).source;
            assert!(bare.source == source && bare.triangles == full.triangles);
            assert!(bytemuck::cast_slice::<[f32; 3], u8>(&bare.colours) == bytemuck::cast_slice::<[f32; 3], u8>(&full.colours));
        }
    }
}
