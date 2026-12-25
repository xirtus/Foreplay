// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The surfer: a finished person from Persona's cast on Genny's body, moved by
//! the skate rider's springs (Instinct's skeleton) standing low and wide, in
//! loose board shorts, on a board shaped here.

use crate::look::{Corner, Hung, Place, packed};
use crate::sight::{Ball, Sight};
use crate::ride::{Controls, REST, Ride, State};
use crate::wave::ease;
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_motion::skeleton::Globals;
use foreplay_motion::surf;
use foreplay_motion::swim::{self, Moment, Stroke, Swimmer};
use foreplay_people::{Legs, LooseGarment, Outfit, Person, Piece, PoseSpec};
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::face_space::{FaceParams, vertex_normals};
use foreplay_persona::skin_shading::grown_eye;
use std::sync::Arc;
use foreplay_persona::skin_near::skin_near;
use foreplay_persona::people_bridge::{face_rig, people_face, people_hair};
use foreplay_persona::scalp_hair::brow_colour;
use foreplay_physics::skate_v2::{FootStance, SkateGrab, SkateInput, SkateRigV2, SkateState};
use foreplay_skate::rider::Sea;
use foreplay_skate::{Rider, SkaterBody};
use std::collections::HashSet;

const SKIN: f32 = 0.0;
const GLASS: f32 = 1.0;
const HAIR: f32 = 2.0;
/// A lock of hair: this, one of eight, and 0.9 at its end.
pub(crate) const LOCK: f32 = 70.0;
const CLOTH: f32 = 3.0;

/// All the hair of a head, two corners side by side at every step of a hair.
#[derive(Clone, Default)]
pub(crate) struct Part {
    /// Hairs stand away from here.
    centre: Vec3,
    at: Vec<Vec3>,
    normal: Vec<Vec3>,
    colour: Vec<Vec3>,
    lie: Vec<Vec3>,
    kind: Vec<f32>,
    pub tris: Vec<[u32; 3]>,
}

impl Part {
    /// It at rest, from the `skull` it grows on, hung on one bone.
    pub fn hung(&self, skull: Vec3, bone: u8) -> Vec<Hung> {
        (0..self.at.len())
            .map(|i| {
                let mut grain = packed(self.lie[i]);
                grain[3] = if i % 2 == 0 { -127 } else { 127 };
                Hung { skin: Corner { at: (self.at[i] - skull).to_array(), normal: self.normal[i].to_array(), colour: self.colour[i].to_array(), kind: self.kind[i] }, bones: [bone, 0, 0, 0], weights: [1.0, 0.0, 0.0, 0.0], grain }
            })
            .collect()
    }
}

/// Somebody of Persona's cast, finished: skin, eyes, lashes, brows, hair.
pub(crate) struct Finished {
    pub person: Person,
    /// The body at rest, in the order of the person's own vertices.
    pub skin: Vec<[f32; 3]>,
    pub skull: Vec3,
    /// One for each corner of the person's mesh.
    pub skin_colour: Vec<Vec3>,
    /// Where each of them lies on the body at rest.
    pub places: Arc<[Place]>,
    /// Triangles of that mesh, without those the face closes.
    pub tris: Vec<[u32; 3]>,
    /// All the hair, at rest.
    pub hair: Part,
    pub sight: Arc<Sight>,
}

/// The person, their shorts and their board.
#[allow(missing_debug_implementations)]
pub struct Surfer {
    person: Person,
    body: SkaterBody,
    rig: SkateRigV2,
    rider: Rider,
    shorts: Vec<LooseGarment>,
    shorts_colour: Vec<Vec3>,
    skin_colour: Vec<Vec3>,
    pub places: Arc<[Place]>,
    skin_tris: Vec<[u32; 3]>,
    hair: Part,
    /// The eyes; [`Self::gaze`] moves them.
    pub sight: Arc<Sight>,
    skull: Vec3,
    board: (Vec<Corner>, Vec<u32>),
    index: Vec<u32>,
    swimmer: Swimmer,
    swim: Option<Swim>,
    /// Getting up: the body as it lay on the board, seen from the board, and as it is now.
    rising: Option<(Globals, Globals, f32)>,
    /// The turn the hands ask for, and where the eyes are.
    asks: f32,
    looks: Vec3,
}

/// The body off its board: Instinct's strokes, led into from the way it fell.
struct Swim {
    age: f32,
    stroke: Stroke,
    /// Seconds in this stroke, and where it is in its loop.
    since: f32,
    phase: f32,
    /// Turns of the joints as they are, the first in the world.
    rot: Vec<Quat>,
    /// Hips from the place of the ride.
    root: Vec3,
    /// Way the swimmer heads, and how far up.
    head: f32,
    climb: f32,
    ask: Moment,
    joints: Globals,
    board: (Vec3, Quat),
    /// Lying on the board or climbing on it, and where the ride was a step ago.
    lies: bool,
    last: Vec3,
}

/// Which foot is in front. Goofy riders face this wave, regular ones have it behind them.
const GOOFY: bool = true;

/// Joints seen from a place and turn, or back in the world.
fn seen(g: &Globals, (at, turn): (Vec3, Quat), back: bool) -> Globals {
    let inv = turn.inverse();
    Globals {
        pos: g.pos.iter().map(|p| if back { at + turn * *p } else { inv * (*p - at) }).collect(),
        rot: g.rot.iter().map(|r| (if back { turn * *r } else { inv * *r }).normalize()).collect(),
    }
}

impl Finished {
    /// `name` is somebody of the cast; `strands` how many hairs.
    pub fn new(name: &str, strands: usize, dress: impl FnOnce(Outfit) -> Outfit) -> Option<Self> {
        let c = cast_member(name)?;
        let mut person = cast_person(c).ok()?;
        person.set_outfit(dress(person.outfit));
        let looks: FaceParams = c.params();
        let skin = person.pose(&PoseSpec::rest()).ok()?;
        let skull = (0..person.anatomy.bones().len())
            .find(|i| person.anatomy.bone_name(*i) == Some("skull"))?;
        let h = person.anatomy.bones()[skull].head;
        let face = people_face(&person, &skin, [0.0, person.height_m * 0.93, 6.0]).ok()?;
        let rest = person.mesh(&skin);
        let bits = |p: &[f32; 3]| p.map(f32::to_bits);
        let (skin_colour, places) = skin_near(&person, &looks, &rest)?;
        let skin_colour = skin_colour.into_iter().map(Vec3::from).collect();
        let places = places.iter().map(|p| { let [lips, nose, cheeks, lids] = p.zones; Place { at: p.at, lids, lips, nose, cheeks, face: 1.0 + p.face } }).collect();
        let place = |t: [usize; 3]| t.map(|i| bits(&skin[i]));
        let shown: HashSet<_> = face
            .skin_triangles
            .iter()
            .map(|t| place(t.map(|i| i as usize)))
            .collect();
        let closed: HashSet<_> = person
            .triangles()
            .iter()
            .map(|t| place(t.map(|i| i as usize)))
            .filter(|t| !shown.contains(t))
            .collect();
        let tris: Vec<[u32; 3]> = rest
            .indices
            .chunks_exact(3)
            .filter(|t| !closed.contains(&[0, 1, 2].map(|k| bits(&rest.positions[t[k] as usize]))))
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let skull = Vec3::new(h[0], h[1], h[2]);
        let centre = (face.eyes[0].centre + face.eyes[1].centre) * 0.5 - Vec3::Z * 0.06;
        let mut hair = Part { centre, ..Default::default() };
        for l in &face.hairs[..face.lash_count] {
            ribbon(
                &mut hair,
                &l.points,
                l.root_width * 2.3,
                l.tip_width,
                Vec3::new(0.012, 0.009, 0.007),
                None,
            );
        }
        let pos: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
        let normals = vertex_normals(&pos, person.triangles());
        for l in face_rig().ok()?.brows(&pos, &normals, &looks, &face.eyes) {
            ribbon(
                &mut hair,
                &l.points,
                l.root_width * 1.5,
                l.tip_width,
                brow_colour(looks.hair_colour),
                None,
            );
        }
        let wide = (6_000.0 / strands.max(1) as f32).sqrt();
        for (n, s) in people_hair(&person, &skin, strands).iter().enumerate() {
            ribbon(
                &mut hair,
                &s.strand.points,
                0.0040 * wide,
                0.0024 * wide,
                s.colour,
                Some(n),
            );
        }
        let balls = face.eyes.each_ref().map(|g| Ball { at: g.centre - skull, gaze: g.gaze.normalize_or(Vec3::Z), radius: g.radius, seen: g.positions.iter().map(|p| *p - skull).collect(), tris: g.indices.clone() });
        let sight = Arc::new(Sight { eye: Arc::unwrap_or_clone(grown_eye(&face.eyes[0], looks.iris, looks.seed)), balls });
        Some(Self { person, skin, skull, skin_colour, places, tris, hair, sight })
    }
}

impl Surfer {
    /// `name` is somebody of Persona's cast; `strands` how many hairs.
    #[must_use]
    pub fn new(name: &str, strands: usize) -> Option<Self> {
        let Finished { person, skin, skull, skin_colour, places, tris, hair, sight } = Finished::new(name, strands, |o| Outfit { legs: Legs::Shorts, barefoot: true, ..o })?;
        let rest = person.mesh(&skin);
        let bits = |p: &[f32; 3]| p.map(f32::to_bits);
        // chest bare, shorts loose, feet bare
        let shorts: Vec<LooseGarment> = LooseGarment::outfit(&person).into_iter().filter(|g| g.piece == Piece::Trousers).collect();
        let covered: HashSet<_> = shorts.iter().flat_map(LooseGarment::covers).map(|i| bits(&skin[i as usize])).collect();
        let skin_tris = tris.into_iter().filter(|t| !t.iter().all(|k| covered.contains(&bits(&rest.positions[*k as usize])))).collect();
        let tall = person.height_m / 1.75;
        let shorts_colour = shorts
            .iter()
            .flat_map(|g| g.rest.iter())
            .map(|p| {
                // hot orange, a lime wave round the hem
                let wave = 0.60 + 0.025 * (p.x * 38.0 + p.z * 30.0).sin();
                if p.y / tall < wave { Vec3::new(0.42, 0.95, 0.05) } else if p.y / tall < wave + 0.022 { Vec3::splat(0.85) } else { Vec3::new(1.0, 0.13, 0.035) }
            })
            .collect();
        let body = SkaterBody::new(&person)?;
        let mut rig = SkateRigV2::new(Vec3::ZERO, if GOOFY { FootStance::Goofy } else { FootStance::Regular });
        rig.forward = Vec3::X;
        let mut rider = Rider::new(&rig, body.scale, GOOFY);
        rider.surf = 1.0;
        let mut swimmer = Swimmer::default();
        swimmer.sk = swimmer.sk.scaled(body.scale);
        Some(Self {
            body,
            rig,
            rider,
            shorts,
            shorts_colour,
            skin_colour,
            places,
            skin_tris,
            hair,
            sight,
            skull,
            person,
            board: shape(),
            index: Vec::new(),
            swimmer,
            swim: None,
            rising: None,
            asks: 0.0,
            looks: Vec3::X * 9.0,
        })
    }

    /// The board on the water: where it is and how it is turned, `lift` being how far its nose
    /// stands up and the rail over by `lean`.
    fn board_on(r: &Ride, lean: f32, lift: f32) -> (Vec3, Quat, Vec3) {
        // on a steep wall the board runs on its rail and the body stands up over it
        let steep = ease(0.10, 0.75, 1.0 - r.up.y) * r.rise;
        let up = r.up.lerp(Vec3::Y, 0.62 * steep).normalize_or(r.up);
        let nose = (r.nose - up * r.nose.dot(up)).normalize_or(r.nose);
        // over on the rail: the side that lies up the face
        let tilt = Quat::from_axis_angle(nose, lean * r.spot.up.dot(nose.cross(up)).signum()) * up;
        let deck = tilt.normalize_or(up);
        let ahead = (nose - deck * nose.dot(deck)).normalize_or(nose);
        // planing, the nose stands a little out of the water
        let pitch = Quat::from_axis_angle(ahead.cross(deck), lift);
        let (ahead, deck) = (pitch * ahead, pitch * deck);
        (r.at + deck * 0.065, Quat::from_mat3(&Mat3::from_cols(deck.cross(ahead), deck, ahead)), up)
    }

    /// Follows the ride by `dt`. Call it as often as the ride is stepped, or half as often.
    pub fn follow(&mut self, r: &Ride, c: &Controls, dt: f32) {
        self.look_ahead(r, c, dt);
        if !r.dry() {
            return self.off(r, dt);
        }
        let lift = if r.state == State::Water { 0.055 + 0.10 * c.stall } else { 0.0 };
        let (at, turn, up) = Self::board_on(r, r.lean, lift);
        let fresh = self.swim.take();
        let g = &mut self.rig;
        (g.board.position, g.board.orientation) = (at, turn);
        (g.up, g.forward) = (turn * Vec3::Y, turn * Vec3::Z);
        g.rider_pos = at + g.up * 0.9;
        g.rider_vel = r.vel;
        g.rider_yaw = g.forward.x.atan2(g.forward.z);
        g.surface_normal = up;
        g.crouch_depth = r.crouch;
        g.air_time_s = if r.state == State::Air { r.held } else { 0.0 };
        g.state = match r.state {
            State::Air if r.held > 0.06 => SkateState::Airborne,
            _ => SkateState::Rolling,
        };
        let sign = if GOOFY { -1.0 } else { 1.0 };
        let toes = g.up.cross(g.forward) * -sign;
        let wall = r.spot.up.dot(toes).signum();
        let tube = ease(0.05, 0.7, r.tube);
        let holds = r.state == State::Air && r.grabbed || wall < 0.0 && r.tube > 0.8 && r.crouch > 0.7;
        g.grab = (holds || g.grab_reach > 0.02).then_some(SkateGrab::Indy);
        g.grab_reach = (g.grab_reach + if holds { dt * 4.0 } else { -dt * 4.0 }).clamp(0.0, 1.0);
        g.since_landing_s = if r.state == State::Water && r.rise >= 1.0 { r.held } else { 9.0 };
        g.landing_speed = 3.0;
        // the hand behind draws a line in the wall of the tube, or in the water a hard turn leans on
        let ask = self.asks * wall;
        let flat = (toes - r.up * toes.dot(r.up)).normalize_or(toes);
        let mut water = [None; 2];
        if r.state == State::Water && r.rise >= 1.0 {
            // (only a wall that the arm gets to)
            if tube > 0.3 && r.wall.distance(r.at + Vec3::Y * 0.9) < 1.1 {
                water[usize::from(wall > 0.0)] = Some(r.wall);
            } else if ask > 0.55 && r.lean.abs() > 0.30 {
                water[1] = Some(r.at + flat * 0.66 - r.nose * 0.12 + r.up * 0.05);
            }
        }
        // still low from getting up
        let low = if r.rise < 1.0 { 0.9 } else { r.crouch };
        let meet = 1.0 - ((r.at - r.spot.at).dot(r.spot.normal) / 1.3).clamp(0.0, 1.0);
        let sea = Sea { turn: ask, wall, low, tube, stall: c.stall, air: (r.state == State::Air).then_some((r.held, meet)), eyes: r.at + self.looks, water };
        if let Some(s) = fresh {
            // up from lying on it
            self.rising = Some((seen(&s.joints, s.board, false), s.joints, 0.0));
            self.rider = Rider::new(&self.rig, self.body.scale, GOOFY);
            self.rider.surf = 1.0;
        }
        self.rider.sea = Some(sea);
        let input = SkateInput { left_stick: bevy_math::Vec2::new(ask, 0.0), ..Default::default() };
        self.rider.follow(&self.rig, &input, dt);
        if r.rise >= 1.0 {
            self.rising = None;
        } else if let Some((from, now, at)) = &mut self.rising {
            let b = self.rider.board();
            let to = seen(&self.rider.pose(), (b.0, b.1), false);
            *now = seen(&surf::pop_up(&self.swimmer.sk, self.body.scale, GOOFY, r.rise, from, &to), (b.0, b.1), true);
            *at = r.rise;
        }
    }

    /// Where the eyes go before anything else does: down the line, up to the lip or back down
    /// from it, to the way out of the tube, to the water to land on.
    fn look_ahead(&mut self, r: &Ride, c: &Controls, dt: f32) {
        self.asks += (c.steer.clamp(-1.0, 1.0) - self.asks) * (dt / 0.05).min(1.0);
        let to = match r.state {
            State::Air => r.vel.with_y(0.0) * 0.7 - Vec3::Y * 1.6 + Vec3::X * 2.0,
            State::Water if r.tube > 0.3 => Vec3::new(9.0, 0.9, 0.6),
            State::Water => Vec3::X * 4.5 + r.nose * 3.0 + r.spot.up * 3.4 * self.asks + Vec3::Y * 0.7,
            State::Paddle => r.nose * 6.0 + Vec3::X * 2.0 * r.on + Vec3::Y * 0.6,
            _ => (r.loose - r.at).with_y(0.0) + r.nose * 1.5 + Vec3::Y * 0.2,
        };
        self.looks = self.looks.lerp(to, 1.0 - (-dt / 0.10).exp());
    }

    /// What the eyes are on, seen from the ride.
    #[must_use]
    pub fn looks(&self) -> Vec3 {
        self.looks
    }

    /// The body's joints now.
    #[must_use]
    pub fn joints(&self) -> Globals {
        match (&self.swim, &self.rising) {
            (Some(s), _) => s.joints.clone(),
            (_, Some((_, now, _))) => now.clone(),
            _ => self.rider.pose(),
        }
    }

    /// Where the board is drawn.
    #[must_use]
    pub fn board_at(&self) -> (Vec3, Quat) {
        self.swim.as_ref().map_or_else(|| { let b = self.rider.board(); (b.0, b.1) }, |s| s.board)
    }

    fn posed(&mut self) -> (PoseSpec, Vec3, Quat) {
        match (&self.swim, &self.rising) {
            (Some(s), _) => self.body.pose_of(&s.joints, 0.18),
            // flat hands press, loose ones do not
            (_, Some((_, now, at))) => self.body.pose_of(now, 0.18 + 0.12 * at - 0.14 * surf::planted(*at)),
            _ => self.body.pose(&self.rider),
        }
    }

    /// Off the board or lying on it: tumbled by the wave, up through the water, breath, a crawl
    /// to the board, onto it and paddling.
    fn off(&mut self, r: &Ride, dt: f32) {
        let joints = self.joints();
        let board = self.board_at();
        self.rising = None;
        let (sk, size) = (&self.swimmer.sk, self.body.scale);
        let lies = r.state == State::Paddle;
        let mut first = self.swim.is_none();
        let s = self.swim.get_or_insert_with(|| {
            let rot = (0..sk.len()).map(|j| sk.parents[j].map_or(joints.rot[j], |p| joints.rot[p].inverse() * joints.rot[j])).collect();
            let root = joints.pos[0] - r.at;
            Swim { age: 0.0, stroke: Stroke::Under, since: 0.0, phase: 0.62, rot, root, head: r.nose.x.atan2(r.nose.z), climb: 0.0, ask: Moment::default(), joints, board, lies, last: r.at }
        });
        // put somewhere else, to another wave or from the water to the board: that takes the body
        // along, and what it had left of its way it still has
        let moved = r.at - s.last;
        if lies && !s.lies {
            s.root -= moved;
        } else if moved.length() > 0.5 {
            s.board.0 += moved;
            first = lies;
        }
        (s.last, s.age) = (r.at, s.age + dt);
        let far = (r.loose - r.at).with_y(0.0).length();
        let held = r.state == State::Down && r.vel.x > 1.2;
        let climbs = lies && r.on < 1.0;
        let stroke = match r.state {
            State::Paddle if climbs => Stroke::Flutter,
            State::Paddle => Stroke::Paddle,
            State::Swim if r.held > REST && far > 1.1 => Stroke::Crawl,
            State::Swim => Stroke::Tread,
            _ if held => Stroke::Curl,
            _ => Stroke::Under,
        };
        if stroke != s.stroke || lies != s.lies {
            // the first stroke starts where the climb ended
            if stroke == Stroke::Paddle {
                s.phase = 0.0;
            }
            (s.stroke, s.since, s.lies) = (stroke, 0.0, lies);
        }
        s.since += dt;
        // hard strokes when the wave is there
        let haste = if stroke == Stroke::Paddle { 1.0 + 0.45 * ease(0.004, 0.05, 1.0 - r.up.y) } else { 1.0 };
        s.phase += dt / swim::seconds(stroke) * haste;
        let climb = if stroke == Stroke::Under { 1.05 } else { 0.0 };
        s.climb += (climb - s.climb) * (dt * 3.0).min(1.0);
        let head = r.nose.x.atan2(r.nose.z);
        s.head += foreplay_motion::skeleton::wrap_pi(head - s.head) * (dt * 4.0).min(1.0);

        if lies {
            // the drawn board first, then the body on it; the tail goes under who climbs on
            let dips = 0.16 * ease(0.0, 0.25, r.on) * (1.0 - ease(0.45, 1.0, r.on));
            let (at, turn, _) = Self::board_on(r, 0.0, 0.07 + dips);
            let k = if r.on < 1.0 && !first { 1.0 - (-dt * (5.0 + 40.0 * r.on)).exp() } else { 1.0 };
            s.board = (s.board.0.lerp(at, k), s.board.1.slerp(turn, k).normalize());
        }
        let (way, root) = if lies {
            if climbs {
                surf::climb_on(&self.swimmer, size, r.on, s.phase, &mut s.ask);
            } else {
                self.swimmer.at(stroke, s.phase, 0.0, &mut s.ask);
                s.ask.root = (s.ask.root + Vec3::Z * surf::LIES) * size;
            }
            (s.board.1, s.board.0 - r.at + s.board.1 * s.ask.root)
        } else {
            self.swimmer.at(stroke, s.phase, s.climb, &mut s.ask);
            let way = Quat::from_rotation_y(s.head);
            (way, way * s.ask.root * size)
        };
        if first && lies {
            // the game or another wave starts on the board: nothing to come from
            (s.root, s.rot) = (root, s.ask.rot.clone());
            s.rot[0] = way * s.ask.rot[0];
        }
        // head over heels while the wave has them, less and less
        let roll = Quat::from_axis_angle(Vec3::new(0.35, 0.25, 0.9).normalize(), if held { 6.5 * dt } else { 0.0 });
        let near = 1.0 - (-dt * (4.0 + 22.0 * s.since)).exp();
        let firm = if lies { 4.0 + 45.0 * s.since * s.since.min(1.0) + if climbs { 0.0 } else { 40.0 } } else { 4.5 };
        for (j, (now, ask)) in s.rot.iter_mut().zip(&s.ask.rot).enumerate() {
            *now = if j > 0 {
                now.slerp(*ask, near)
            } else if held {
                roll * *now
            } else {
                now.slerp(way * *ask, 1.0 - (-dt * firm).exp())
            }
            .normalize();
        }
        s.root = s.root.lerp(root, 1.0 - (-dt * (firm + 0.5)).exp());
        sk.fk(r.at + s.root, &s.rot, &mut s.joints);
        if !lies {
            // the board pops up and bobs, deck to the sky, and comes round to whoever takes hold of it
            let near = ease(2.4, 1.3, far) * f32::from(u8::from(r.state == State::Swim && r.held > REST));
            let turn = Quat::from_rotation_y(0.7 + s.age * 0.35).slerp(Quat::from_rotation_y(s.head), near);
            let flat = turn * Quat::from_rotation_x(0.10 * (s.age * 2.3).sin()) * Quat::from_rotation_z(0.13 * (s.age * 1.7).sin());
            s.board.0 = s.board.0.lerp(r.loose + Vec3::Y * 0.02, (dt * (2.0 + 6.0 * s.age)).min(1.0));
            s.board.1 = s.board.1.slerp(flat, (dt * 2.2).min(1.0)).normalize();
        }
    }

    /// Everything as it is now. The clothes are moved on by `dt`.
    pub fn draw(&mut self, dt: f32) -> (Vec<Corner>, &[u32]) {
        let (bat, bturn) = self.board_at();
        let (spec, ..) = self.posed();
        let skin = self.person.pose(&spec).expect("a pose of known bones");
        for c in &mut self.shorts {
            c.step(&skin, dt);
        }
        let m = self.person.mesh(&skin);
        let first = self.index.is_empty();
        let mut out: Vec<Corner> = Vec::with_capacity(m.positions.len() * 2);
        let mut add = |out: &mut Vec<Corner>, corners: &mut dyn Iterator<Item = Corner>, tris: &mut dyn Iterator<Item = u32>| {
            let base = out.len() as u32;
            out.extend(corners);
            if first {
                self.index.extend(tris.map(|i| i + base));
            }
        };
        add(
            &mut out,
            &mut m.positions.iter().zip(&m.normals).zip(&self.skin_colour).map(|((p, n), c)| Corner { at: *p, normal: *n, colour: c.to_array(), kind: SKIN }),
            &mut self.skin_tris.iter().flatten().copied(),
        );
        let mut from = 0;
        for g in &self.shorts {
            let (p, n) = g.mesh();
            let c = &self.shorts_colour[from..from + p.len().min(self.shorts_colour.len() - from)];
            from += c.len();
            add(&mut out, &mut p.iter().zip(&n).zip(c).map(|((p, n), c)| Corner { at: p.to_array(), normal: n.to_array(), colour: c.to_array(), kind: CLOTH }), &mut g.triangles.iter().flatten().copied());
        }
        add(
            &mut out,
            &mut self.board.0.iter().map(|c| Corner { at: (bat + bturn * Vec3::from(c.at)).to_array(), normal: (bturn * Vec3::from(c.normal)).to_array(), ..*c }),
            &mut self.board.1.iter().copied(),
        );
        (out, &self.index)
    }

    /// Eyeballs, lashes, brows and hair at rest, for `Look::add_animal`; the surfer's eyes are number `n` of
    /// the picture. [`Self::gaze`] has their bones.
    #[must_use]
    pub fn head(&self, n: usize) -> (Vec<Hung>, Vec<u32>) {
        let (mut hung, mut tris) = self.sight.corners(n);
        let first = hung.len() as u32;
        hung.extend(self.hair.hung(self.skull, 2));
        tris.extend(self.hair.tris.iter().flatten().map(|i| i + first));
        (hung, tris)
    }

    /// The bones of the eyeballs ([`Sight::corners`]) when they look at `to`.
    pub fn gaze(&mut self, to: Vec3, time: f32) -> [crate::look::Bone; 3] {
        let (_, at, turn) = self.posed();
        self.sight.bones(at, turn, to, time)
    }

    /// The middles of both eyeballs.
    pub fn eyeballs(&mut self) -> [Vec3; 2] {
        let (_, at, turn) = self.posed();
        self.sight.balls.each_ref().map(|b| at + turn * b.at)
    }

    /// Where the head is and the way the face looks.
    pub fn eyes(&mut self) -> (Vec3, Vec3) {
        let (_, at, turn) = self.posed();
        (at + turn * Vec3::new(0.0, 0.10, 0.12), turn * Vec3::Z)
    }
}

/// A shortboard, 1.88 m by 49 cm: pulled-in nose, squash tail, rocker, soft
/// rails, three fins. Its deck lies at `y = 0` under the feet and its nose is at `+z`.
fn shape() -> (Vec<Corner>, Vec<u32>) {
    const ALONG: usize = 48;
    const ROUND: usize = 28;
    let half_length = 0.94;
    let wide = |t: f32| {
        // t: 0 tail, 1 nose
        let nose = (1.0 - ((t - 0.46) / 0.54).max(0.0).powf(2.35)).max(0.0).powf(0.72);
        let tail = 1.0 - 0.42 * ((0.46 - t) / 0.46).max(0.0).powf(2.4);
        0.245 * nose * tail * (1.0 - 0.75 * (1.0 - t / 0.022).max(0.0).powi(2))
    };
    let rocker = |t: f32| 0.105 * ((t - 0.42) / 0.58).max(0.0).powf(2.5) + 0.050 * ((0.42 - t) / 0.42).max(0.0).powf(2.2);
    let thick = |t: f32| 0.060 * (1.0 - ((t - 0.48).abs() / 0.53).powf(2.6)).max(0.04);
    let mut c: Vec<Corner> = Vec::new();
    let mut idx = Vec::new();
    for i in 0..=ALONG {
        let t = i as f32 / ALONG as f32;
        let t = t * t * (3.0 - 2.0 * t) * 0.35 + t * 0.65;
        let z = -half_length + 2.0 * half_length * t;
        for j in 0..ROUND {
            let a = j as f32 / ROUND as f32 * std::f32::consts::TAU;
            let (s, k) = a.sin_cos();
            // flat in the middle, round at the rails, the rail set low
            let x = wide(t) * k.signum() * k.abs().powf(0.62);
            let h = thick(t);
            let y = if s >= 0.0 { h * 0.62 * s.powf(0.8) } else { -h * 0.38 * (-s).powf(0.45) };
            let y = y + rocker(t) - 0.62 * 0.060;
            // white glass, a hot pink nose and tail, a thin lime line down the deck
            let swoop = (t - 0.74) + 0.55 * x + 0.03 * (x * 26.0).sin();
            let colour = if s > 0.0 && x.abs() < 0.0045 {
                Vec3::new(0.10, 0.09, 0.08)
            } else if swoop > 0.0 && swoop < 0.022 || t < 0.20 - 0.9 * x.abs() && t > 0.175 - 0.9 * x.abs() {
                Vec3::new(0.50, 0.98, 0.05)
            } else if swoop > 0.0 || t < 0.175 - 0.9 * x.abs() {
                Vec3::new(1.0, 0.045, 0.23)
            } else {
                Vec3::new(0.90, 0.90, 0.87)
            };
            c.push(Corner { at: [x, y, z], normal: [0.0; 3], colour: colour.to_array(), kind: GLASS });
        }
    }
    for i in 0..ALONG {
        for j in 0..ROUND {
            let (a, b) = (i * ROUND + j, i * ROUND + (j + 1) % ROUND);
            idx.extend([a, b, a + ROUND, b, b + ROUND, a + ROUND].map(|v| v as u32));
        }
    }
    // fins: raked back, foiled
    for (x, z, size, toe) in [(0.0f32, -0.80f32, 1.0f32, 0.0f32), (0.145, -0.55, 0.94, 0.05), (-0.145, -0.55, 0.94, -0.05)] {
        let base = c.len();
        let (rows, cols) = (8usize, 10usize);
        for side in [-1.0f32, 1.0] {
            for r in 0..=rows {
                let v = r as f32 / rows as f32;
                let chord = 0.112 * size * (1.0 - v.powf(1.9) * 0.80);
                let back = -0.075 * size * v.powf(1.5);
                for k in 0..=cols {
                    let u = k as f32 / cols as f32;
                    let foil = 0.0050 * (1.0 - v * 0.7) * 2.6 * (u.sqrt() - u).max(0.0);
                    let zz = z + back + chord * (0.5 - u);
                    c.push(Corner { at: [x + side * foil + toe * zz * 0.0 + v * x * 0.10, -0.045 - 0.112 * size * v, zz], normal: [side, 0.0, 0.2], colour: [0.05, 0.75, 0.95], kind: GLASS });
                }
            }
        }
        let w = cols + 1;
        for s in 0..2 {
            for r in 0..rows {
                for k in 0..cols {
                    let a = base + s * (rows + 1) * w + r * w + k;
                    idx.extend([a, a + 1, a + w, a + 1, a + w + 1, a + w].map(|v| v as u32));
                }
            }
        }
    }
    let body = (ALONG + 1) * ROUND;
    let at: Vec<Vec3> = c.iter().map(|c| Vec3::from(c.at)).collect();
    let mut n = vec![Vec3::ZERO; body];
    for t in idx.chunks_exact(3).filter(|t| t.iter().all(|i| (*i as usize) < body)) {
        let [a, b, d] = [t[0], t[1], t[2]].map(|i| at[i as usize]);
        let f = (b - a).cross(d - a);
        for i in t {
            n[*i as usize] += f;
        }
    }
    for (c, n) in c.iter_mut().zip(n) {
        let out = Vec3::new(c.at[0], c.at[1] - rocker((c.at[2] + half_length) / (2.0 * half_length)) + 0.02, 0.0);
        c.normal = if n.dot(out) < 0.0 { -n } else { n }.normalize_or(Vec3::Y).to_array();
    }
    (c, idx)
}

/// One hair as a ribbon, or with `lock` a bundle of hairs that end one by one.
fn ribbon(m: &mut Part, points: &[Vec3], root: f32, tip: f32, colour: Vec3, lock: Option<usize>) {
    let first = m.at.len() as u32;
    let last = points.len().saturating_sub(1).max(1);
    for (i, &p) in points.iter().enumerate() {
        let t = i as f32 / last as f32;
        let along = (points[(i + 1).min(last)] - points[i.saturating_sub(1)]).normalize_or(Vec3::NEG_Y);
        let out = (p - m.centre).normalize_or(Vec3::Y);
        let side = along.cross(out).normalize_or(Vec3::X) * 0.5 * (root + (tip - root) * t) * if lock.is_some() { 0.35 + 0.65 * ease(0.0, 0.22, t) } else { 1.0 };
        for s in [-1.0, 1.0] {
            m.at.push(p + side * s);
            m.normal.push(out);
            m.colour.push(colour);
            m.lie.push(along);
            m.kind.push(lock.map_or(HAIR, |n| LOCK + (n * 5 % 8) as f32 + 0.9 * t.min(0.99)));
        }
        if i > 0 {
            let a = first + 2 * i as u32 - 2;
            m.tris.extend([[a, a + 1, a + 2], [a + 2, a + 1, a + 3]]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ride::{Pilot, STEP};
    use crate::wave::Wave;

    /// The whole of it, with nothing to see: paddle, pop up, ride, fall, swim, climb on, again.
    /// Nothing about the body may pop, and on the board the feet are on the board.
    #[test]
    fn the_surfer_moves_without_a_jerk() {
        let mut s = Surfer::new("Luca", 60).expect("Luca");
        let w = Wave::default();
        let dt = 2.0 * STEP;
        let names = s.swimmer.sk.names.clone();
        for (start, play, falls) in [(10.0, 0.0f32, 24.0), (15.0, 1.0, 26.0), (19.0, 1.4, 30.0)] {
            let (mut t, mut r) = (start, Ride::paddle(&w, start));
            let pilot = Pilot { play: play.min(1.0), fly: play > 1.0 };
            let mut said = Vec::new();
            let (mut p1, mut p2): (Option<Vec<Vec3>>, Option<Vec<Vec3>>) = (None, None);
            // the hardest pulls, a tenth of a second counted once
            let mut pulls: std::collections::BTreeMap<i32, (f32, String)> = Default::default();
            let mut slip = (0.0f32, 0.0f32);
            let mut waves = 0;
            let mut touches = 0;
            let (mut was, mut shift) = (r.state, Vec3::ZERO);
            while t < start + 44.0 {
                let mut c = pilot.steer(&r, &w, t);
                let from = r.at;
                for _ in 0..2 {
                    c = pilot.steer(&r, &w, t);
                    r.step(&w, t, &c, |e| said.push((t, e)));
                    t += STEP;
                }
                if t >= start + falls && t < start + falls + dt && r.dry() {
                    r.fall(&mut |e| said.push((t, e)));
                }
                s.follow(&r, &c, dt);
                touches += usize::from(s.rider.sea.is_some_and(|s| s.water.iter().any(Option::is_some)));
                let g = s.joints();
                // against the ride, which has its own bumps and goes from the body to the board at once
                if (was, r.state) == (State::Swim, State::Paddle) {
                    shift += r.at - from;
                }
                was = r.state;
                let now: Vec<Vec3> = g.pos.iter().map(|p| *p - r.at + shift).collect();
                assert!(now.iter().all(|p| p.is_finite()));
                if r.waves != waves {
                    (waves, p1, p2) = (r.waves, None, None);
                }
                if let (Some(a), Some(b)) = (&p1, &p2) {
                    for k in 0..names.len() {
                        let pull = (now[k] - 2.0 * a[k] + b[k]).length() / (dt * dt);
                        let e = pulls.entry(((t - start) * 10.0) as i32).or_default();
                        if pull > e.0 {
                            *e = (pull, format!("{} {:?} {:.2} rise {:.2} on {:.2}", names[k], r.state, r.held, r.rise, r.on));
                        }
                    }
                }
                let _ = s.posed();
                assert!(s.body.ankles().iter().all(|a| a.is_human()), "{t:.2} {:?} {:?}", r.state, s.body.ankles());
                if r.state == State::Water && r.rise >= 1.0 {
                    let off = s.rider.reach_error();
                    if off > slip.0 {
                        slip = (off, t - start);
                    }
                }
                (p2, p1) = (p1, Some(now));
            }
            let worst = pulls.iter().max_by(|a, b| a.1.0.total_cmp(&b.1.0)).expect("it moved");
            assert!(worst.1.0 < 1300.0, "{start}: {:.0} m/s2 {} s: {}", worst.1.0, *worst.0 as f32 * 0.1, worst.1.1);
            assert!(slip.0 < 0.02, "a foot leaves the board by {slip:?}");
            assert!(touches > 200, "a hand in the wall for {touches} steps");
            assert!(r.waves > 0, "came back for another wave: {said:?}");
        }
    }
}
