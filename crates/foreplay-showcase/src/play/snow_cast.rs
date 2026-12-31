//! Signe, Kenji, Imani and Mateo in snow clothes, for the clearing of [`foreplay_snow::play`].
//! `foreplay_motion::snowball` moves them, and this gives them their bodies, faces, hair and
//! sewn clothes.
use super::DynDraw;
use super::gloves::Gloves;
use super::people::{GamePerson, HAIR, snow_face};
use super::wardrobe::hung;
use crate::mesh::{Vertex, mat};
use bevy_math::{Mat4, Vec3};
use foreplay_motion::cab::Driving;
use foreplay_motion::duo::Build;
use foreplay_motion::snowball::Playing;
use foreplay_people::playing::Athlete;
use foreplay_snow::play::folk::{Cast, Made, Surface, YOU};

/// Who, in what, the colour of their gloves, and how many hairs: tight curls take ten times the
/// points, and are drawn wider.
const WHO: [(&str, &str, [f32; 3], usize); 4] = [
    ("Signe", "snow pants (colour=0.181 0.014 0.831), ski jacket (colour=1.0 0.262 0.004), combat boots", [0.013, 0.610, 0.658], HAIR),
    ("Kenji", "snow pants (colour=0.905 0.004 0.254), ski jacket (colour=0.013 0.610 0.658), combat boots", [0.956, 0.791, 0.013], HAIR),
    ("Imani", "snow pants (colour=0.956 0.791 0.013), ski jacket (colour=0.905 0.004 0.254), combat boots", [0.007, 0.102, 0.956], 2_400),
    ("Mateo", "snow pants (colour=0.007 0.102 0.956), ski jacket (colour=0.305 0.831 0.007), combat boots", [1.0, 0.262, 0.004], HAIR),
];

/// Folds of the trousers stand so far out of the jacket over them for a moment when somebody bends fast, metres.
const UNDER: f32 = 0.06;
/// So far the shaft of a boot stands out of the trouser leg over it when the ankle bends sharply, metres.
const SHAFT: f32 = 0.06;

/// How much of a boot at `p` is shaft, 0 to 1: from the ankle up, along the shin.
fn shaft(p: Vec3, knee: Vec3, ankle: Vec3) -> f32 {
    let (up, d) = ((knee - ankle).normalize_or_zero(), p - ankle);
    let high = d.dot(up);
    if d.distance(up * high) > 0.16 { 0.0 } else { (high / 0.03).clamp(0.0, 1.0) }
}

struct Friend {
    one: GamePerson,
    me: Athlete,
    gloves: Gloves,
    dye: Vec3,
    /// Seconds they have been here, for the cloth.
    t: f32,
}

impl Friend {
    fn new(k: usize) -> Option<Self> {
        let (name, wear, dye, hairs) = WHO[k];
        let mut one = GamePerson::named_in(name, hairs, |o| *o = o.base_body())?;
        let clothes = hung(wear, &format!("{name}-snow"), &one.fitting(), &|| true)?;
        one.change_into(clothes);
        Some(Self { me: Athlete::new(&one.person)?, gloves: Gloves::new(&one.person), dye: dye.into(), one, t: 0.0 })
    }

    fn draw(&mut self, now: &Playing, dt: f32) -> Option<Vec<Surface>> {
        self.t += dt;
        self.one.live(&snow_face(&now.wading), self.t);
        let (body, fingers) = (&now.wading.body, now.wading.fingers);
        let pose = self.me.pose_round(&self.one.person, body, fingers, now.rolls, dt);
        let (at, turn) = self.me.skull();
        self.one.let_hair_fall(turn);
        let mut laid = self.one.lay(&pose, at, turn)?;
        snow_flesh(&mut self.one, &mut laid, &now.wading, self.t);
        let mut out = vec![self.gloved(&laid.skin)];
        out.extend(self.one.wears(laid, self.t, Mat4::IDENTITY).iter().map(surface));
        // The trousers, which come first, under the jacket: from the thighs up.
        let at = |name| self.me.build().sk.find(&[name]).and_then(|j| body.pos.get(j)).copied();
        let hips = at("Hips");
        if let (Some(trousers), Some(hips)) = (out.get_mut(1), hips) {
            trousers.gives_way(|p| UNDER * ((0.55 - p.distance(hips)) / 0.15).clamp(0.0, 1.0));
        }
        // What comes after the jacket is boots and hair; the boots under the trousers.
        let shins: Vec<_> = [("LeftShin", "LeftFoot"), ("RightShin", "RightFoot")].into_iter().filter_map(|(k, a)| Some((at(k)?, at(a)?))).collect();
        for s in out.iter_mut().skip(3) {
            s.gives_way(|p| SHAFT * shins.iter().map(|&(k, a)| shaft(p, k, a)).fold(0.0, f32::max));
        }
        Some(out)
    }

    /// At the controls of the snowcat: skin, hair and cloth are worked out in the machine's axes, so
    /// that nothing is left behind when it drives off.
    fn drive(&mut self, now: &Driving, dt: f32) -> Option<Vec<Surface>> {
        self.t += dt;
        self.one.live(&Default::default(), self.t);
        let pose = self.me.pose_at_controls(now);
        let (at, turn) = self.me.skull();
        self.one.let_hair_fall(turn);
        let laid = self.one.lay(&pose, at, turn)?;
        let to = Mat4::from_rotation_translation(now.turn, now.at);
        let mut out = vec![self.gloved(&laid.skin).moved(now.at, now.turn)];
        out.extend(self.one.wears(laid, self.t, to).iter().map(surface));
        Some(out)
    }

    fn gloved(&self, skin: &[[f32; 3]]) -> Surface {
        let tris = self.one.person.triangles();
        let (at, n) = self.gloves.on(skin, tris);
        let mut s = Surface::new(at.len(), self.gloves.tris(tris).flatten().collect());
        at.into_iter().zip(n).for_each(|(p, n)| s.point(p, n, self.dye, Made::Cloth));
        s
    }
}

/// Apply the snow walker's support, hand load and active muscle groups to
/// the existing Genny flesh solver, before gloves or cloth sample the skin.
/// The snow pose already uses world coordinates.
pub fn snow_flesh(
    one: &mut GamePerson,
    laid: &mut super::people::Laid,
    now: &foreplay_motion::wade::Wading,
    t: f32,
) {
    debug_assert_eq!(foreplay_motion::wade::FLEX_GROUPS, foreplay_people::MUSCLE_GROUPS);
    let f = one.flesh.get_or_insert_with(|| super::flesh::GameFlesh::new(&one.person));
    f.drive.flex = now.flex;
    let mut feet = now.treads.map(|t| if t.swings { 0.0 } else { t.load });
    let total = feet[0] + feet[1];
    if total > 0.0 {
        feet = feet.map(|share| share / total);
    }
    f.drive.load = Some(foreplay_people::Load {
        hands: now.load_kg,
        feet: Some(feet),
        brace: 0.5 * now.grip,
    });
    one.flesh_out(laid, Mat4::IDENTITY, t);
}

/// The four of them; Mateo is the one who walks.
pub struct Friends(Vec<Friend>);

impl Friends {
    /// Takes some seconds, and longer the first time, when their clothes are hung.
    #[must_use]
    pub fn new() -> Option<Self> {
        (0..WHO.len()).map(Friend::new).collect::<Option<_>>().map(Self)
    }
}

impl Cast for Friends {
    fn build(&self, who: usize) -> Option<(Build, &'static str)> {
        Some((self.0.get(who)?.me.build().clone(), WHO[who].0))
    }
    fn draw(&mut self, now: &[(usize, &Playing)], dt: f32) -> Vec<Vec<Surface>> {
        std::thread::scope(|s| {
            let all: Vec<_> = self.0.iter_mut().enumerate().filter_map(|(k, f)| now.iter().find(|n| n.0 == k).map(|n| (f, n.1))).map(|(f, now)| s.spawn(move || f.draw(now, dt).unwrap_or_default())).collect();
            all.into_iter().map(|w| w.join().unwrap_or_default()).collect()
        })
    }
    fn drive(&mut self, now: &Driving, dt: f32) -> Vec<Surface> {
        self.0.get_mut(YOU).and_then(|f| f.drive(now, dt)).unwrap_or_default()
    }
}

fn surface(d: &DynDraw) -> Surface {
    let mut s = Surface::new(d.mesh.vertices.len(), d.mesh.indices.clone());
    for v in &d.mesh.vertices {
        let (colour, made) = looks(v);
        s.point(d.model.transform_point3(v.pos.into()), d.model.transform_vector3(v.normal.into()), colour, made);
    }
    s
}

/// Colour and matter of a point of a person, as `play::skin` packs them.
fn looks(v: &Vertex) -> (Vec3, Made) {
    let own = Vec3::new(v.color[0], v.color[1], v.color[2]);
    match v.mat {
        mat::GLOSS_PAINT => (own, Made::Shiny),
        mat::FABRIC | mat::CLOTH => (own, Made::Cloth),
        mat::PERSON_SKIN => {
            let part = |w: f32, at: u32| ((w as u32 >> at) & 255) as f32 / 255.0;
            (Vec3::new(part(v.aux, 0), part(v.aux, 8), part(v.aux, 16)).powf(2.0), Made::Skin)
        }
        _ => (own, Made::Hair),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_shaft_of_a_boot_goes_under_the_trousers() {
        let (knee, ankle) = (Vec3::new(0.0, 0.52, 0.1), Vec3::new(0.0, 0.1, 0.0));
        let up = (knee - ankle).normalize();
        assert_eq!(shaft(ankle + up * 0.1 - Vec3::Z * 0.05, knee, ankle), 1.0, "the back of the shaft");
        assert_eq!(shaft(Vec3::new(0.0, 0.04, 0.16), knee, ankle), 0.0, "the toe");
        assert_eq!(shaft(Vec3::new(0.0, 0.0, -0.05), knee, ankle), 0.0, "the heel");
        assert_eq!(shaft(ankle + up * 0.1 + Vec3::X * 0.3, knee, ankle), 0.0, "something beside the leg");
    }
}
