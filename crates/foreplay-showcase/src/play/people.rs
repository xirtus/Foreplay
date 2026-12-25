//! Genny people (`foreplay-people`, faces from `foreplay-persona`) drawn in
//! the island: skin and clothes posed every frame, and a head with real eyes,
//! lashes, brows and hair strands that rides on the skull.

use super::skin::{GameSkin, SkinCoat, Wrinkled};
use super::DynDraw;
use crate::mesh::{mat, Mesh, Vertex};
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_people::{FaceMuscles, LooseGarment, Outfit, Person, Piece, PoseSpec};
use foreplay_eris::inner::Feels;
use foreplay_motion::feeling::Heart;
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::face_instinct_bridge::{face_muscles_to_instinct, instinct_to_face_muscles};
use foreplay_persona::face_space::{EyeGlobe, FaceParams};
use foreplay_persona::aging::CreaseTable;
use foreplay_persona::finished::{eye_colour, Finished, HairFall, Shape};
use foreplay_persona::people_bridge::people_params;
use std::collections::HashSet;
use std::sync::Arc;

/// Who the player is, by name in Persona's cast (newest set, `GENNY`).
pub const PLAYER: &str = "Mateo";

/// The people in town, by name (`GENNY` cast); walkers beyond these are random people.
pub const TOWN: [&str; 8] = ["Selene", "Thalia", "Imani", "Leander", "Vesna", "Kenji", "Tunde", "Signe"];

/// Hair strands on the player's head. Each is drawn wider than a real hair, so
/// that a few thousand cover the scalp.
pub const HAIR: usize = foreplay_persona::finished::FULL_HAIR;
/// Fewer and wider, for people seen from further away.
pub const FAR_HAIR: usize = 1_800;

/// One person, ready to draw.
pub struct GamePerson {
    pub person: Person,
    /// Hair as it hangs now, seen from the skull.
    hair: Arc<Mesh>,
    /// Its points with the head upright.
    combed: Vec<Vec3>,
    fall: HairFall,
    /// Eyes, lashes and brows as they are now.
    face: Arc<Mesh>,
    parts: FaceParts,
    /// The living skin; without one it lies still.
    pub skin: Option<GameSkin>,
    /// Their wrinkles, once they have a place for them ([`Self::wrinkle`]).
    pub wrinkles: Option<Wrinkled>,
    creases: Option<Arc<CreaseTable>>,
    coat: SkinCoat,
    /// Skin triangles, without the ones that close the eyes.
    indices: Vec<u32>,
    /// The skull's joint at rest.
    skull: Vec3,
    /// Between the eyes at rest.
    eyes: Vec3,
    /// Loose clothes over the bare base body, with their colours; empty for
    /// people whose clothes are painted on.
    clothes: Vec<(LooseGarment, Vec3)>,
    /// What they feel now, for [`Self::live`] to show: `foreplay_eris`'s
    /// `Cast::feels` or `World::feels`. Calm until told.
    pub feels: Feels,
    heart: Heart,
    lived: Option<f32>,
    /// How the feeling holds the head, against the neck.
    pub nod: Quat,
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
        let shape = |s: &Shape, eyes: usize| Mesh {
            vertices: (0..s.positions.len())
                .map(|i| match s.along.get(i) {
                    Some(a) => Vertex { uv: [a.x, a.y], aux: a.z, ..vertex(s.positions[i], s.normals[i], s.colours[i], mat::HAIR) },
                    None => vertex(s.positions[i], s.normals[i], s.colours[i], if i < eyes { mat::GLOSS_PAINT } else { mat::FABRIC }),
                })
                .collect(),
            indices: s.triangles.clone(),
        };
        let (front, hair) = (shape(&done.face, done.eye_points), shape(&done.hair, 0));
        let coat = SkinCoat::new(&person, &done.colours, looks.melanin);
        let eyes = (done.globes[0].centre + done.globes[1].centre) * 0.5;
        let parts = FaceParts { still: front.clone(), roots: done.roots, skin: person.rest_skin(), globes: done.globes, looks: looks.clone() };
        let heart = Heart::new(person.recipe.seed);
        Some(Self { clothes: Vec::new(), feels: Feels::CALM, heart, lived: None, nod: Quat::IDENTITY, skin: None, wrinkles: None, creases: done.creases.map(Arc::new), coat, combed: hair.vertices.iter().map(|v| v.pos.into()).collect(), fall: done.fall, hair: Arc::new(hair), face: Arc::new(front), parts, indices: done.triangles, skull: Vec3::new(h[0], h[1], h[2]), eyes, person })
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
        let felt = self.heart.step(&self.feels.all(), &face_muscles_to_instinct(meant), dt);
        let [down, left, lean] = felt.head.map(f32::to_radians);
        self.nod = Quat::from_rotation_y(left) * Quat::from_rotation_x(down) * Quat::from_rotation_z(-lean);
        let m = self.person.live_face(&instinct_to_face_muscles(&felt.face), t);
        if let Some(w) = &mut self.wrinkles {
            w.face = CreaseTable::face(&m);
        }
        let now = self.person.rest_skin();
        let (parts, face) = (&self.parts, Arc::make_mut(&mut self.face));
        let mut at = 0;
        for (k, g) in parts.globes.iter().enumerate() {
            // As the portrait renderer turns them.
            let turn = Quat::from_rotation_y((m.look_side[k] * 33.0).to_radians()) * Quat::from_rotation_x((-m.look_up[k] * 24.0).to_radians());
            let g = EyeGlobe { gaze: turn * g.gaze, ..g.clone() };
            for v in &mut face.vertices[at..at + g.positions.len()] {
                let c = eye_colour(v.normal.into(), &g, &parts.looks);
                v.color = [c.x, c.y, c.z, 1.0];
            }
            at += g.positions.len();
        }
        for ((v, still), &root) in face.vertices[at..].iter_mut().zip(&parts.still.vertices[at..]).zip(&parts.roots) {
            let (a, b) = (parts.skin[root as usize], now[root as usize]);
            v.pos = [0, 1, 2].map(|k| still.pos[k] + b[k] - a[k]);
        }
    }

    /// Draws the person with `skin` from [`Person::pose`], the skull's joint at
    /// `skull` turned by `turn` from rest; everything placed by `model`.
    pub fn draws(&self, skin: &[[f32; 3]], skull: Vec3, turn: Quat, model: Mat4) -> [DynDraw; 3] {
        let m = self.person.mesh(skin);
        let (vertices, indices) = self.coat.dress(&m, &self.indices, self.skin.as_ref());
        let head = Mat4::from_rotation_translation(turn, skull) * Mat4::from_translation(-self.skull);
        let head = |m: &Arc<Mesh>| DynDraw { skin: None, mesh: m.clone(), model: model * head };
        [DynDraw { skin: None, mesh: Arc::new(Mesh { vertices, indices }), model }, head(&self.face), head(&self.hair)]
    }

    /// Lets the hair hang down from a skull turned by `turn` from rest, for
    /// the next [`Self::draws`].
    pub fn let_hair_fall(&mut self, turn: Quat) {
        let fallen = self.fall.hang(&self.combed, turn);
        let hair = Arc::make_mut(&mut self.hair);
        for (v, p) in hair.vertices.iter_mut().zip(fallen.as_ref().unwrap_or(&self.combed)) {
            v.pos = p.to_array();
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

/// What [`GamePerson::live`] moves.
struct FaceParts {
    /// Both eyes, then lashes and brows, on the face at rest.
    still: Mesh,
    /// The skin vertex each vertex of lashes and brows moves with.
    roots: Vec<u32>,
    /// The skin they were made on.
    skin: Vec<[f32; 3]>,
    globes: [EyeGlobe; 2],
    looks: FaceParams,
}

fn vertex(pos: Vec3, normal: Vec3, c: Vec3, mat: u32) -> Vertex {
    Vertex { pos: pos.into(), normal: normal.into(), uv: [0.0; 2], color: [c.x, c.y, c.z, 1.0], mat, aux: 0.0, wind: 0.0, ao: 1.0 }
}
