//! Gloves on anybody: their own hands, padded, and thin where the sleeve lies over them.
use bevy_math::Vec3;
use foreplay_people::Person;

pub struct Gloves {
    hands: Vec<bool>,
    padded: Vec<f32>,
    /// How far out the wrists are at rest.
    pub wrist: f32,
}

impl Gloves {
    #[must_use]
    pub fn new(one: &Person) -> Self {
        let a = &one.anatomy;
        let body = &one.body;
        let hand = |i: u32| {
            let n = a.bone_name(i as usize).unwrap_or("");
            ["finger", "metacarpal", "carpal", "hand"].iter().any(|k| n.starts_with(k))
        };
        // At rest the arms point sideways.
        let wrist = body.rest_positions.iter().zip(&body.bones).filter(|(_, b)| hand(b[0])).map(|(p, _)| p[0].abs()).fold(f32::INFINITY, f32::min);
        let hands = body.rest_positions.iter().map(|p| p[0].abs() > wrist - 0.040).collect();
        let padded = body.rest_positions.iter().map(|p| 0.0042 - 0.0032 * ((wrist - p[0].abs()) / 0.02).clamp(0.0, 1.0)).collect();
        Self { hands, padded, wrist }
    }

    /// Points and normals on a body with this skin and these triangles; draw [`Self::tris`] of them.
    #[must_use]
    pub fn on(&self, skin: &[[f32; 3]], tris: &[[u32; 3]]) -> (Vec<Vec3>, Vec<Vec3>) {
        let at: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
        let out = foreplay_drape::trim::normals(&at, tris);
        let glove: Vec<Vec3> = at.iter().zip(&out).zip(&self.padded).map(|((p, n), by)| *p + *n * *by).collect();
        let n = foreplay_drape::trim::normals(&glove, tris);
        (glove, n)
    }

    /// Those of the body's triangles that are glove.
    pub fn tris<'a>(&'a self, of: &'a [[u32; 3]]) -> impl Iterator<Item = [u32; 3]> + 'a {
        of.iter().copied().filter(|t| t.iter().all(|i| self.hands[*i as usize]))
    }
}
