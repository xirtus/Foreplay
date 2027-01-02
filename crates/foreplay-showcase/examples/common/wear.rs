//! Sewn clothes from the closet for people in photographs: hung on them
//! standing, then worn all the way through what they do, so that every fold
//! is where that movement leaves it.
use bevy_math::{Quat, Vec3};
use foreplay_anatomy::pose::{affine_point, bone_index};
use foreplay_drape::trim::{self, Piece, normals};
use foreplay_people::closet::{Footwear, Garment, footwear, garment};
use foreplay_people::ready::Rider;
use foreplay_people::{Dressed, Person, PoseSpec};

pub struct Clothes {
    dressed: Dressed,
    set: Vec<Garment>,
    shoes: Option<&'static Footwear>,
    /// As they stand while they are dressed.
    before: PoseSpec,
    /// The skin of the last step.
    last: Vec<[f32; 3]>,
    /// Whether [`Self::finer`] has already subdivided the garments.
    fine: bool,
}

/// Points, triangles, a colour, how rough and how glossy.
pub struct Cloth {
    pub at: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
    pub colour: Vec3,
    pub rough: f32,
    pub coat: f32,
}

impl Clothes {
    /// `names` are garments of the closet, inner first, each with a dye of
    /// its own or the closet's; `edge` is how coarse the cloth is cut.
    pub fn new(person: &Person, names: &[(&str, Option<[f32; 3]>)], shoes: &str, first: &PoseSpec, edge: f32) -> Self {
        let set: Vec<Garment> = names
            .iter()
            .map(|(n, dye)| {
                let mut g = *garment(n).unwrap_or_else(|| panic!("nothing called {n}"));
                g.design.edge = edge;
                dye.map_or(g, |c| g.dyed(c))
            })
            .collect();
        let shoes = footwear(shoes);
        let mut dressed = Dressed::new(person).expect("measures");
        if let Some(f) = shoes {
            dressed.leave_room_for_shoes(f.shoe.collar[0]);
        }
        for g in &set {
            dressed.wear(&g.design, &g.fabric);
        }
        // Snow trousers have a hook that goes into the laces.
        if shoes.is_some() {
            (0..set.len()).filter(|i| set[*i].name == "snow pants").for_each(|i| dressed.hook_legs(i));
        }
        // Trousers are closed round the boots while the legs are still apart, or one leg is tied to the other.
        if let Some(i) = set.iter().position(|g| g.name == "ski pants") {
            let still = person.pose(&Dressed::towards(first, 0.0)).expect("pose");
            for _ in 0..60 {
                dressed.step(&still, 1.0 / 60.0);
            }
            dressed.strap(i);
            // The sleeves are sewn to their lining while the arms are straight, or the folds of a bent elbow would stay.
            if let Some(i) = set.iter().position(|g| g.name == "ski jacket") {
                dressed.strap(i);
            }
        }
        // Slowly, or a sharp elbow goes through its sleeve.
        const SLOW: usize = 260;
        for k in 1..=SLOW {
            let s = k as f32 / SLOW as f32;
            let pose = Dressed::towards(first, s * s * (3.0 - 2.0 * s));
            dressed.step(&person.pose(&pose).expect("pose"), 1.0 / 60.0);
        }
        for (i, g) in set.iter().enumerate() {
            // A cuff with elastic grips the ankle, also when the wearer is upside down.
            if g.name == "sweatpants" {
                dressed.strap(i);
            }
            if g.name == "ski jacket" && !set.iter().any(|g| g.name == "ski pants") {
                if set.iter().any(|g| g.name == "snow pants") { dressed.strap_cuffs(i) } else { dressed.strap(i) }
            }
        }
        Self { dressed, set, shoes, before: Dressed::towards(first, 0.0), last: Vec::new(), fine: false }
    }

    pub fn step(&mut self, skin: &[[f32; 3]], dt: f32) {
        // A knee or an elbow that folds quickly comes through in one stride: in
        // short ones it takes the cloth along.
        if self.last.len() == skin.len() {
            let far = self.last.iter().zip(skin).map(|(a, b)| Vec3::from(*a).distance_squared((*b).into())).fold(0.0, f32::max).sqrt();
            let n = (far / 0.015).ceil().clamp(3.0, 7.0) as usize;
            for k in 1..=n {
                let u = k as f32 / n as f32;
                let between: Vec<[f32; 3]> = self.last.iter().zip(skin).map(|(a, b)| Vec3::from(*a).lerp((*b).into(), u).to_array()).collect();
                self.dressed.step(&between, dt / n as f32);
            }
        } else {
            self.dressed.step(skin, dt);
        }
        self.last = skin.to_vec();
    }

    /// What pulls at the cloth in place of plain gravity, taken over by a share each step.
    #[allow(dead_code)]
    pub fn pull(&mut self, to: Vec3, share: f32) {
        let g = &mut self.dressed.cloth.gravity;
        *g += (to - *g) * share;
    }

    /// The place the cloth is worked out in has turned by `by` in a step of `dt` seconds. Cloth in there feels
    /// the pull from another side, is flung outwards, and drifts aside when it moves.
    #[allow(dead_code)]
    pub fn turned(&mut self, by: Quat, dt: f32) {
        let cloth = &mut self.dressed.cloth;
        cloth.gravity = by.inverse() * cloth.gravity;
        let spin = by.to_scaled_axis() / dt;
        for (p, speed) in cloth.at.iter().zip(&mut cloth.speed) {
            *speed -= (spin.cross(spin.cross(*p)) + 2.0 * spin.cross(*speed)).clamp_length_max(60.0) * dt;
        }
    }

    /// Moves every point of the cloth to where `to` says; one that is moved
    /// loses its speed in that way.
    #[allow(dead_code)]
    pub fn shove(&mut self, to: impl Fn(usize, Vec3) -> Vec3) {
        let cloth = &mut self.dressed.cloth;
        for (i, (p, speed)) in cloth.at.iter_mut().zip(&mut cloth.speed).enumerate() {
            let by = to(i, *p) - *p;
            if let Some(way) = by.try_normalize() {
                *p += by;
                *speed -= way * speed.dot(way).min(0.0);
            }
        }
    }

    /// Where the cloth is.
    #[allow(dead_code)]
    pub fn points(&self) -> &[Vec3] {
        &self.dressed.cloth.at
    }

    /// Whether [`Self::finer`] has already subdivided the garments.
    #[allow(dead_code)]
    pub fn is_fine(&self) -> bool {
        self.fine
    }

    /// Which points of this garment are forearm.
    #[allow(dead_code)]
    pub fn forearms(&self, name: &str) -> Vec<bool> {
        self.set.iter().position(|g| g.name == name).map_or(vec![], |i| self.dressed.forearms(i))
    }

    /// Smaller folds, once they are where they are. Idempotent across frames.
    #[allow(dead_code)]
    pub fn finer(&mut self, skin: &[[f32; 3]]) {
        if self.fine {
            return;
        }
        self.fine = true;
        self.dressed.finer();
        for _ in 0..12 {
            self.dressed.step(skin, 1.0 / 60.0);
        }
    }

    /// Keeps where every thread is, for the next picture of the same moment.
    #[allow(dead_code)]
    pub fn keep(&self, file: &str) {
        let raw: Vec<u8> = self.dressed.cloth.at.iter().flat_map(|p| p.to_array()).flat_map(f32::to_le_bytes).collect();
        std::fs::write(file, raw).expect("cloth");
    }

    /// Back to what [`Self::keep`] wrote; `false` when that is not there.
    #[allow(dead_code)]
    pub fn again(&mut self, file: &str) -> bool {
        let Ok(raw) = std::fs::read(file) else {
            return false;
        };
        if !self.fine {
            self.dressed.finer();
            self.fine = true;
        }
        assert_eq!(raw.len(), self.dressed.cloth.at.len() * 12, "{file} is of other clothes");
        for (p, b) in self.dressed.cloth.at.iter_mut().zip(raw.chunks_exact(12)) {
            *p = Vec3::from_array([0, 4, 8].map(|k| f32::from_le_bytes(b[k..k + 4].try_into().unwrap())));
        }
        true
    }

    /// Everything to draw on somebody in `pose`; `skin` goes out of the way
    /// under it.
    pub fn draw(&self, person: &Person, pose: &PoseSpec, skin: &mut [[f32; 3]]) -> Vec<Cloth> {
        let d = &self.dressed;
        let mut at: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
        let out = normals(&at, person.triangles());
        d.cloth.tuck(&mut at, &out, 0.006);
        skin.iter_mut().zip(&at).for_each(|(s, p)| *s = p.to_array());

        use rayon::prelude::*;
        let mut all: Vec<Cloth> = d
            .worn
            .par_iter()
            .zip(&self.set)
            .enumerate()
            .flat_map_iter(|(i, (w, g))| {
                // Nearly all that shows of denim is its dyed warp.
                let pale = if g.cloth.contains("denim") { 0.10 } else { 0.5 };
                let dye = Vec3::from(g.dye[0]).lerp(Vec3::from(g.dye[1]), pale);
                let satin = matches!(g.cloth, "silk satin" | "hide");
                let (rough, coat) = if satin { (0.45, 1.0) } else { (0.9, 0.25) };
                let base = Cloth { at: d.cloth.at[w.point..w.point + w.sewn.at.len()].to_vec(), tris: w.sewn.tris.clone(), colour: dye, rough, coat };
                let trims = g.finish(d, i).into_iter().map(move |p| {
                    let (colour, rough, coat) = match p.stuff {
                        trim::Stuff::Metal | trim::Stuff::Zip => (Vec3::splat(0.45), 0.35, 1.5),
                        trim::Stuff::Button => (dye * 0.5 + 0.03, 0.3, 1.2),
                        trim::Stuff::Leather => (Vec3::new(0.05, 0.026, 0.014), 0.4, 1.0),
                        _ => (dye, 0.9, 0.25),
                    };
                    Cloth { at: p.at, tris: p.tris, colour, rough, coat }
                });
                std::iter::once(base).chain(trims)
            })
            .collect();
        let Some(f) = self.shoes else {
            return all;
        };
        // Made for feet that stand still and point ahead; they walk along from there.
        let first = person.bone_matrices(&self.before).expect("pose");
        let stood: Vec<Vec3> = person.skin(&first).iter().map(|p| Vec3::from(*p)).collect();
        let ankles = ["talus.L", "talus.R"].map(|n| {
            let i = bone_index(&person.anatomy, n).expect("ankle");
            let h = person.anatomy.bones()[i].head;
            Vec3::from(affine_point(&first[i], [h[0], h[1], h[2]]))
        });
        let mats = person.bone_matrices(pose).expect("pose");
        for mut s in f.pair(&stood, person.triangles(), ankles) {
            let mut put = |p: &mut Piece, c: [f32; 3], rough: f32| {
                p.at = Rider::new(person, &self.before, &p.at).expect("shoe").on(&mats);
                all.push(Cloth { at: p.at.clone(), tris: p.tris.clone(), colour: c.into(), rough, coat: 0.6 });
            };
            put(&mut s.upper, f.body, 0.6);
            put(&mut s.sole, f.sole, 0.7);
            s.tongue.iter_mut().for_each(|p| put(p, f.body, 0.8));
            s.laces.iter_mut().for_each(|p| put(p, f.lace, 0.9));
            s.eyelets.iter_mut().for_each(|p| put(p, [0.5, 0.48, 0.45], 0.4));
        }
        all
    }
}
