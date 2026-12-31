// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Everything somebody has on, worn in a game: what is sewn ([`Ready`]), what
//! sits on the skin ([`Fitted`]) and the shoes, with their colours.
//!
//! [`Attire::new`] hangs an [`Outfit`] on a person, which takes seconds: do it
//! on a worker thread and keep [`Attire::to_bytes`]. After that
//! [`Attire::step`] and [`Attire::draws`] once a frame.

use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hasher};

use bevy_math::{Vec2, Vec3};
use foreplay_anatomy::pose::{Affine, PoseSpec, Side, affine_point, bone_index};
use foreplay_drape::Lower;
use foreplay_drape::trim::{Piece, Stuff, normals};

use crate::closet::{Garment, Print, Trim, under_hems};
use crate::fitted::Fitted;
use crate::hanger::{Hanger, finish};
use crate::motion::Motion;
use crate::person::{Person, PersonError};
use crate::ready::{Kept, Ready, Rider};
use crate::share::{both, each};
use crate::tailored::{Finished, Outfit};
use crate::wardrobe::Dressed;
use crate::wash::{Wash, rubbed};

/// Another number whenever clothes made by older code should be made again.
// 18 uses the hanger's adaptive settling. A full 30-frame settle can
// leave different folds even with the same pattern, body and edge length.
const MADE: u32 = 20;

/// How far skin gives way `hem` metres in from the edge of a cloth: a little at once, so that the
/// edge is not lost in it, and most where a bent knee stretches the cloth.
fn gives_way(hem: f32) -> f32 {
    0.003 + 0.006 * (hem / 0.035).min(1.0) + 0.007 * ((hem - 0.06) / 0.08).clamp(0.0, 1.0)
}
/// The same under a neckband, and next to it.
const RIB_GIVES: f32 = 0.006;
const MARK: &[u8; 8] = b"fpattire";

/// Threads, laid out by [`Draw::flat`].
pub const CLOTH: u8 = 0;
/// Leather, metal and buttons.
pub const SHINY: u8 = 1;
/// Matte, and with no threads to be seen: stitches, laces, soles.
pub const PLAIN: u8 = 2;
/// [`CLOTH`] in the colour of its ground, with the drawing of [`Draw::drawn`] still to come on it.
pub const PRINTED: u8 = 3;

/// One piece as it is worn now.
#[derive(Clone, Debug)]
pub struct Draw<'a> {
    pub at: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Linear, per point.
    pub colours: &'a [[f32; 3]],
    /// Per point: [`CLOTH`], [`SHINY`], [`PLAIN`] or [`PRINTED`].
    pub shiny: &'a [u8],
    /// Per point: where it lies on the flat piece it was cut from, metres, across the threads
    /// of the warp and along them. Means something for [`CLOTH`] and [`PRINTED`] only.
    pub flat: &'a [[f32; 2]],
    /// What the cloth is, as [`Garment::cloth`] says it.
    pub cloth: &'a str,
    /// What is printed on it, as [`Print::packed`] makes it.
    pub drawn: u32,
    /// Seen from both sides.
    pub tris: Cow<'a, [[u32; 3]]>,
}

impl Draw<'_> {
    /// Without the triangles that are `gone`.
    fn leave_out(&mut self, gone: &[bool]) {
        if gone.contains(&true) {
            self.tris = self.tris.iter().zip(gone).filter(|x| !x.1).map(|x| *x.0).collect();
        }
    }
}

/// The looks of a piece, point by point.
#[derive(Clone, Debug, Default, PartialEq)]
struct Dyed {
    colours: Vec<[f32; 3]>,
    shiny: Vec<u8>,
    tris: Vec<[u32; 3]>,
    flat: Vec<[f32; 2]>,
    /// Points that are drawn once more, for on a seam two pieces meet, each with its own threads:
    /// they come after all others.
    twins: Vec<u32>,
    cloth: String,
    drawn: u32,
}

#[derive(Clone, Debug)]
struct Close {
    fitted: Fitted,
    dyed: Dyed,
    /// How far each point gives way under sewn cloth, as the skin does, metres.
    gives: Vec<f32>,
}

/// An outfit on one person.
#[derive(Clone, Debug)]
pub struct Attire {
    ready: Ready,
    sewn: Vec<Dyed>,
    shoes: Vec<(Rider, Dyed)>,
    close: Vec<Close>,
    /// Points of the skin that need not be drawn.
    hidden: Vec<u32>,
    /// Points of the skin that give way under cloth, and how far, metres.
    gives: Vec<(u32, f32)>,
    /// The triangles around them.
    edges: Vec<[u32; 3]>,
    /// The skin as the clothes have it now.
    skin: Vec<Vec3>,
    mats: Vec<Affine>,
    /// Triangles of the shoes that they do not have on now.
    off: Vec<Vec<bool>>,
}

fn points(p: &[[f32; 3]]) -> Vec<Vec3> {
    p.iter().map(|p| Vec3::from(*p)).collect()
}

fn shines(cloth: &str) -> bool {
    cloth == "hide"
}

impl Dyed {
    fn new(colours: Vec<[f32; 3]>, cloth: &str, tris: Vec<[u32; 3]>) -> Self {
        let look = if shines(cloth) { SHINY } else { CLOTH };
        Self { shiny: vec![look; colours.len()], flat: vec![[0.0; 2]; colours.len()], colours, tris, twins: Vec::new(), cloth: cloth.into(), drawn: 0 }
    }

    /// Leaves the print to whoever draws it: a drawing is finer than the points are apart. Only
    /// for what is cloth from top to bottom, before anything is added.
    fn leave_print(&mut self, print: &Print, ground: Vec3) {
        self.drawn = print.packed();
        if self.drawn != 0 && self.shiny.iter().all(|s| *s == CLOTH) {
            self.shiny.fill(PRINTED);
            self.colours.fill(ground.to_array());
        }
    }

    fn add(&mut self, count: usize, colour: Vec3, tris: &[[u32; 3]], look: u8) {
        let from = self.colours.len() as u32;
        self.colours.extend(std::iter::repeat_n(colour.to_array(), count));
        self.shiny.extend(std::iter::repeat_n(look, count));
        self.flat.extend(std::iter::repeat_n([0.0; 2], count));
        self.tris.extend(tris.iter().map(|t| t.map(|i| i + from)));
    }

    /// Lays the first triangles out on the flat piece as `corners` has them. A point that lies
    /// in two places gets a twin; nothing can be added after that.
    fn lay(&mut self, corners: &[[Vec2; 3]]) {
        let mut laid = vec![false; self.colours.len()];
        let mut twins = HashMap::new();
        for (t, q) in self.tris.iter_mut().zip(corners) {
            for (i, p) in t.iter_mut().zip(q) {
                let k = *i as usize;
                if !std::mem::replace(&mut laid[k], true) {
                    self.flat[k] = p.to_array();
                } else if Vec2::from(self.flat[k]).distance_squared(*p) > 1e-6 {
                    *i = *twins.entry((*i, (*p * 1000.0).round().as_ivec2())).or_insert_with(|| {
                        self.twins.push(k as u32);
                        self.colours.push(self.colours[k]);
                        self.shiny.push(self.shiny[k]);
                        self.flat.push(p.to_array());
                        self.colours.len() as u32 - 1
                    });
                }
            }
        }
    }

    fn draw(&self, mut at: Vec<Vec3>, mut normals: Vec<Vec3>) -> Draw<'_> {
        for of in [&mut at, &mut normals] {
            of.reserve(self.twins.len());
            self.twins.iter().for_each(|i| of.push(of[*i as usize]));
        }
        Draw { at, normals, colours: &self.colours, shiny: &self.shiny, flat: &self.flat, cloth: &self.cloth, drawn: self.drawn, tris: Cow::Borrowed(&self.tris) }
    }

    /// As many points, and every number points at one.
    fn whole(&self, points: usize) -> bool {
        let all = points + self.twins.len();
        [self.colours.len(), self.shiny.len(), self.flat.len()] == [all; 3] && self.tris.iter().flatten().all(|i| (*i as usize) < all) && self.twins.iter().all(|i| (*i as usize) < points)
    }
}

/// Fewer points for a piece of shoe that was made to be looked at closely: one for each cell of
/// `size` metres and each way it faces, so inside and outside stay apart. The points kept, and
/// the triangles between them.
fn thin(p: &Piece, size: f32) -> (Vec<u32>, Vec<[u32; 3]>) {
    let faces = normals(&p.at, &p.tris);
    let mut kept: Vec<u32> = Vec::new();
    let mut cells = std::collections::HashMap::new();
    let mut into = vec![u32::MAX; p.at.len()];
    for i in p.tris.iter().flatten().copied() {
        let k = i as usize;
        if into[k] == u32::MAX {
            let cell = (p.at[k] / size).floor().as_ivec3();
            let n = faces[k];
            let most = n.abs().max_element();
            let way = n.to_array().map(|v| if v.abs() >= most { v.signum() as i8 } else { 0 });
            into[k] = *cells.entry((cell, way)).or_insert_with(|| {
                kept.push(i);
                kept.len() as u32 - 1
            });
        }
    }
    let tris = p.tris.iter().map(|t| t.map(|i| into[i as usize])).filter(|[a, b, c]| a != b && b != c && a != c).collect();
    (kept, tris)
}

/// Seen from a few steps away: mostly warp, as in denim.
fn ground(g: &Garment) -> Vec3 {
    Vec3::from(g.dye[0]).lerp(g.dye[1].into(), if g.cloth == "denim" { 0.08 } else { 0.5 })
}

/// The dye of each point of a garment, with its print.
fn dyes(g: &Garment, d: &Dressed, which: usize, edge: f32) -> Vec<[f32; 3]> {
    g.dyes(&d.worn[which].sewn, ground(g), edge).into_iter().map(|c| c.to_array()).collect()
}

fn trim_dye(stuff: Stuff, dye: Vec3) -> (Vec3, u8) {
    match stuff {
        Stuff::Metal | Stuff::Zip => (Vec3::splat(0.40), SHINY),
        Stuff::Button => (dye * 0.5 + 0.03, SHINY),
        Stuff::Leather => (Vec3::new(0.035, 0.018, 0.010), SHINY),
        Stuff::Cloth | Stuff::Reverse | Stuff::Rib => (dye * 0.92, CLOTH),
        Stuff::Strap | Stuff::Silk | Stuff::Webbing | Stuff::Numeral => (dye * 0.92, PLAIN),
    }
}

/// The thread of hems and seams: gold on denim, otherwise a little darker than the cloth, or
/// lighter where that is nearly black.
fn thread_dye(dye: Vec3, denim: bool) -> Vec3 {
    if denim {
        Vec3::new(0.40, 0.22, 0.085)
    } else if dye.max_element() < 0.05 {
        dye * 1.6 + 0.022
    } else {
        dye * 0.62
    }
}

impl Attire {
    /// Hangs `outfit` on `person`. `edge` is how coarse the cloth is cut, metres: 0.03 is
    /// quick, 0.02 has more folds; `finer` halves it once it hangs. `wanted` is asked all the
    /// time, and when it says `false` nothing comes back.
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn new(person: &Person, outfit: &Outfit, edge: f32, finer: bool, wanted: &dyn Fn() -> bool) -> Result<Option<Self>, PersonError> {
        let layers = outfit.layers(person.recipe.sex > 0.5);
        let sewn: Vec<Garment> = layers.iter().filter_map(|l| if let Finished::Sewn(g) = l { Some(*g) } else { None }).collect();
        let mut stands = Motion::Idle.pose(&person.anatomy, 0.0);
        // A hand that comes down would catch in pants as wide as those of hockey.
        if sewn.iter().any(|g| matches!(g.design.lower, Lower::Legs { ease, .. } if ease > 0.2)) {
            stands = Dressed::towards(&stands, 0.5);
        }
        let shoes = layers.iter().find_map(|l| if let Finished::Shoes(s) = l { Some(*s) } else { None });
        let high = shoes.map_or(0.0, |s| s.shoe.collar[0]);
        let Some(mut d) = Hanger::default().hang(person, &stands, &sewn, high, edge, &mut |_| wanted())? else { return Ok(None) };
        if finer {
            let Some(f) = finish(d, person, &stands, &mut || wanted())? else { return Ok(None) };
            d = f;
        }

        let mut ready = Ready::new(person, &stands, &d)?;
        let mut dyed = Vec::new();
        let mut ribs: Vec<Vec3> = Vec::new();
        for (i, g) in sewn.iter().enumerate() {
            let own = ground(g);
            let (trims, lines) = (g.finish(&d, i), g.stitching(&d, i));
            let sheet = &d.worn[i].sewn;
            let mut c = Dyed::new(dyes(g, &d, i, edge), g.cloth, ready.cloths[i].parts[0].tris.clone());
            let mut corners = if sheet.flat.len() == c.tris.len() { sheet.flat.clone() } else { Vec::new() };
            if !corners.is_empty() {
                c.leave_print(&g.print, own);
            }
            if let Some(wash) = Wash::new(&d, i, g) {
                for ((t, q), back) in sheet.tris.iter().zip(&sheet.flat).zip(&sheet.back) {
                    t.iter().zip(q).for_each(|(k, p)| c.colours[*k as usize] = rubbed(own, wash.worn(*p, *back).0).to_array());
                }
            }
            let (denim, belt) = (g.cloth.contains("denim"), g.trims.iter().find_map(|t| if let Trim::Belt(c) = t { Some(Vec3::from(*c)) } else { None }));
            let thread = thread_dye(own, denim);
            ribs.extend(trims.iter().filter(|t| matches!(t.stuff, Stuff::Rib)).flat_map(|t| &t.at));
            for t in &trims {
                let (colour, shiny) = match t.stuff {
                    Stuff::Numeral => (g.colour2().into(), PLAIN),
                    Stuff::Leather => (belt.unwrap_or(trim_dye(t.stuff, own).0), SHINY),
                    _ => trim_dye(t.stuff, own),
                };
                let from = c.colours.len();
                c.add(t.at.len(), colour, &t.tris, shiny);
                if !corners.is_empty() {
                    corners.extend(t.flat.iter().copied().chain(std::iter::repeat([Vec2::ZERO; 3])).take(t.tris.len()));
                }
                // what is sewn on in the same cloth shows by the stitching round it
                if matches!(t.stuff, Stuff::Cloth | Stuff::Reverse) {
                    t.edge.iter().zip(&mut c.colours[from..]).filter(|(e, _)| **e < 0.001).for_each(|(_, c)| *c = thread.to_array());
                }
            }
            lines.iter().for_each(|(l, _)| c.add(l.at.len(), thread, &l.tris, PLAIN));
            c.lay(&corners);
            ready.sew_on(i, &trims);
            ready.sew_to(i, &lines);
            dyed.push(c);
        }
        ready.lay_layers(0.010);

        // Shoes are made for feet that stand still and point ahead.
        let first = Dressed::towards(&stands, 0.0);
        let mats = person.bone_matrices(&first)?;
        let stood = points(&person.skin(&mats));
        let ankles = ["talus.L", "talus.R"].map(|n| {
            let i = bone_index(&person.anatomy, n).unwrap_or(0);
            let h = person.anatomy.bones()[i].head;
            Vec3::from(affine_point(&mats[i], [h[0], h[1], h[2]]))
        });
        let now = person.bone_matrices(&stands)?;
        let mut shod = Vec::new();
        for (f, mut s) in shoes.iter().flat_map(|f| f.pair(&stood, person.triangles(), ankles).into_iter().map(move |s| (f, s))) {
            // Where trousers hang over them, they are not drawn.
            let ride = |p: &mut Piece| -> Result<Rider, PersonError> {
                let r = Rider::new(person, &first, &p.at)?;
                p.at = r.on(&now);
                Ok(r)
            };
            let mut riders = vec![ride(&mut s.upper)?, ride(&mut s.sole)?];
            for p in s.tongue.iter_mut().chain(&mut s.laces).chain(&mut s.eyelets) {
                riders.push(ride(p)?);
            }
            under_hems(&d, &mut s);
            let shiny = matches!(f.matter[0], crate::closet::Matter::Calf | crate::closet::Matter::Patent | crate::closet::Matter::Grain);
            let mut c = Dyed::default();
            let mut all = Rider::default();
            let parts = [(&s.upper, f.body, shiny), (&s.sole, f.sole, false)]
                .into_iter()
                .chain(s.tongue.iter().map(|p| (p, f.body, false)))
                .chain(s.laces.iter().map(|p| (p, f.lace, false)))
                .chain(s.eyelets.iter().map(|p| (p, [0.40, 0.38, 0.35], true)));
            for ((p, colour, shiny), r) in parts.zip(&riders) {
                // A lace is thin already.
                let (seen, tris) = thin(p, if p.at.len() > 1000 { 0.006 } else { 0.0015 });
                c.add(seen.len(), colour.into(), &tris, if shiny { SHINY } else { PLAIN });
                all.append(r, &seen);
            }
            shod.push((all, c));
        }

        let skin = person.skin(&now);
        let hides = ready.covers(person, &skin);
        // a neckband presses on the skin next to the cloth it is sewn to
        let ribbed = |i: u32| ribs.iter().any(|r| r.distance_squared(Vec3::from(skin[i as usize])) < 0.016 * 0.016);
        let gives: Vec<(u32, f32)> = ready.lies_under(person, &skin, 0.055, 0.008).iter().zip(0..).filter_map(|(h, i)| {
            let by = if *h > 0.0 { gives_way(*h) } else { 0.0 };
            let by = if by < RIB_GIVES && ribbed(i) { RIB_GIVES } else { by };
            (by > 0.0).then_some((i, by))
        }).collect();
        let mut hidden: Vec<u32> = (0..hides.len() as u32).filter(|i| hides[*i as usize]).collect();
        // Inside a shoe there is no foot to be seen; above it the ankle is bare.
        if shoes.is_some() {
            let floor = stood.iter().map(|p| p.y).fold(f32::MAX, f32::min);
            hidden.extend((0..stood.len() as u32).filter(|i| !hides[*i as usize] && stood[*i as usize].y - floor < high - 0.025));
        }
        let close = Self::cut(person, &layers, &hidden, &gives)?;
        let (gives, edges) = Self::seen(person, &hidden, gives);
        Ok(Some(Self { ready, sewn: dyed, shoes: shod, close, hidden, gives, edges, skin: Vec::new(), mats: Vec::new(), off: Vec::new() }))
    }

    /// Of the skin that gives way, what is still drawn, and the triangles around it.
    fn seen(person: &Person, hidden: &[u32], mut gives: Vec<(u32, f32)>) -> (Vec<(u32, f32)>, Vec<[u32; 3]>) {
        let mut hides = vec![false; person.body.rest_positions.len()];
        hidden.iter().for_each(|i| hides[*i as usize] = true);
        let mut drawn = vec![false; hides.len()];
        person.triangles().iter().filter(|t| !t.iter().all(|i| hides[*i as usize])).flatten().for_each(|i| drawn[*i as usize] = true);
        gives.retain(|(i, _)| drawn[*i as usize]);
        let mut around = vec![false; hides.len()];
        gives.iter().for_each(|(i, _)| around[*i as usize] = true);
        (gives, person.triangles().iter().copied().filter(|t| t.iter().any(|i| around[*i as usize])).collect())
    }

    /// What sits on the skin, where nothing covers it.
    fn cut(person: &Person, layers: &[Finished], hidden: &[u32], gives: &[(u32, f32)]) -> Result<Vec<Close>, PersonError> {
        let mut hides = vec![false; person.body.rest_positions.len()];
        let mut by = vec![0.0; hides.len()];
        gives.iter().for_each(|(i, g)| by[*i as usize] = *g);
        hidden.iter().for_each(|i| hides[*i as usize] = true);
        let mut out = Vec::new();
        for l in layers {
            let Finished::Close(c, fit) = l else { continue };
            let fitted = Fitted::cut(person, fit)?;
            let seen: Vec<[u32; 3]> = fitted.tris.iter().copied().filter(|t| !t.iter().all(|i| fitted.lies_on(*i, &hides))).collect();
            // A hand's breadth of shorts that peeps out somewhere is left away with the rest.
            if seen.len() * 20 < fitted.tris.len() {
                continue;
            }
            let ground = Vec3::from(c.dye);
            let mut dyed = Dyed::new(vec![c.dye; fitted.points()], c.cloth, seen);
            for (t, q) in fitted.tris.iter().zip(&fitted.flat) {
                for (i, p) in t.iter().zip(q) {
                    dyed.colours[*i as usize] = c.print.dye(*p, ground, 0.01).to_array();
                }
            }
            dyed.leave_print(&c.print, ground);
            let corners: Vec<[Vec2; 3]> = fitted.tris.iter().zip(&fitted.flat).filter(|(t, _)| !t.iter().all(|i| fitted.lies_on(*i, &hides))).map(|x| *x.1).collect();
            dyed.lay(&corners);
            out.push(Close { gives: fitted.share(&by), fitted, dyed });
        }
        Ok(out)
    }

    /// Follows the body for `dt` seconds: the matrices of [`Person::bone_matrices`] and the skin
    /// that [`Person::skin`] makes of them. The skin gives way where cloth lies on it. After a
    /// jump, or with `dt` 0, the clothes hang at rest; the same body again with `dt` 0 changes
    /// nothing.
    pub fn step(&mut self, mats: &[Affine], skin: &mut [[f32; 3]], dt: f32) {
        self.mats.clear();
        self.mats.extend_from_slice(mats);
        self.skin.clear();
        self.skin.extend(skin.iter().map(|p| Vec3::from(*p)));
        let (ready, seen, edges, gives, close) = (&mut self.ready, &self.skin, &self.edges, &self.gives, &self.close);
        let ((), under) = both(|| ready.step(mats, skin, dt), || {
            let mut under = seen.clone();
            let n = normals(seen, edges);
            gives.iter().for_each(|(i, by)| under[*i as usize] -= n[*i as usize] * *by);
            close.iter().for_each(|c| c.fitted.tuck(&mut under, 0.0045));
            under
        });
        skin.iter_mut().zip(under).for_each(|(s, p)| *s = p.to_array());
    }

    /// Everything to draw after [`Self::step`].
    #[must_use]
    pub fn draws(&self) -> Vec<Draw<'_>> {
        let (sewn, shoes) = (self.ready.cloths.len().min(self.sewn.len()), self.shoes.len());
        let all: Vec<usize> = (0..sewn + shoes + self.close.len()).collect();
        each(&all, |&k| {
            if k < sewn {
                let (at, normals, gone) = self.ready.drawn(k);
                let mut d = self.sewn[k].draw(at, normals);
                d.leave_out(&gone);
                return d;
            }
            if let Some((r, dyed)) = self.shoes.get(k - sewn) {
                let at = r.on(&self.mats);
                let n = normals(&at, &dyed.tris);
                let mut gone = self.ready.pierced(&at, &dyed.tris);
                if let Some(off) = self.off.get(k - sewn) {
                    gone.resize(dyed.tris.len(), false);
                    gone.iter_mut().zip(off).for_each(|(g, o)| *g |= o);
                }
                let mut d = dyed.draw(at, n);
                d.leave_out(&gone);
                return d;
            }
            let i = k - sewn - shoes;
            let c = &self.close[i];
            let over: Vec<&Fitted> = self.close[i + 1..].iter().map(|c| &c.fitted).collect();
            let mut at = c.fitted.beneath(&over, &self.skin);
            let n = normals(&at, &c.fitted.tris);
            at.iter_mut().zip(&n).zip(&c.gives).for_each(|((p, n), by)| *p -= *n * *by);
            c.dyed.draw(at, n)
        })
    }

    /// Without the shoe of that foot, for whoever has it in plaster; or with both again.
    pub fn shoe_off(&mut self, person: &Person, foot: Option<Side>) {
        let Some(side) = foot else { return self.off.clear() };
        let end = match side {
            Side::Left => ".L",
            Side::Right => ".R",
        };
        let there: Vec<bool> = (0..person.anatomy.bones().len()).map(|i| person.anatomy.bone_name(i).is_some_and(|n| n.ends_with(end))).collect();
        self.off = self.shoes.iter().map(|(r, dyed)| dyed.tris.iter().map(|t| r.mostly_on(t[0] as usize).is_some_and(|b| there.get(b).copied().unwrap_or(false))).collect()).collect();
    }

    /// Skin points well under the clothes: triangles between only these need not be drawn, and
    /// would only look through.
    #[must_use]
    pub fn hidden(&self) -> &[u32] {
        &self.hidden
    }

    /// Points of the skin well under sewn clothes, for [`Self::bare`].
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn well_under(&self, person: &Person) -> Result<Vec<u32>, PersonError> {
        let skin = person.skin(&person.bone_matrices(&Self::stands(person))?);
        Ok(self.ready.covers(person, &skin).iter().zip(0..).filter(|(c, _)| **c).map(|(_, i)| i).collect())
    }

    /// How many of these points of the skin look out of the clothes now, and the furthest that
    /// one is outside, metres. Slow: for tests.
    #[must_use]
    pub fn bare(&self, of: &[u32]) -> (usize, f32) {
        let far = self.ready.bare(of);
        (far.iter().filter(|d| **d > 0.015).count(), far.into_iter().fold(0.0, f32::max))
    }

    /// Names what [`Self::new`] would make: the same person in the same outfit has the same key.
    #[must_use]
    pub fn key(person: &Person, outfit: &Outfit, edge: f32, finer: bool) -> u64 {
        Self::recipe_key(MADE, person, outfit, edge, finer)
    }

    fn recipe_key(revision: u32, person: &Person, outfit: &Outfit, edge: f32, finer: bool) -> u64 {
        let mut h = DefaultHasher::new();
        h.write_u32(revision);
        h.write(outfit.to_string().as_bytes());
        h.write_u32(edge.to_bits());
        h.write_u8(finer.into());
        // Rounded: another processor may calculate a hair's breadth differently.
        for v in person.rest_skin().iter().step_by(7).flatten() {
            h.write_i32((v * 2000.0).round() as i32);
        }
        h.finish()
    }

    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = MARK.to_vec();
        let ready = self.ready.to_bytes();
        (ready.len() as u32).put(&mut b);
        b.extend(ready);
        self.sewn.put(&mut b);
        self.shoes.put(&mut b);
        self.hidden.put(&mut b);
        self.gives.put(&mut b);
        b
    }

    /// The other way, for the same person and outfit; `None` when the file is something else or
    /// cut short.
    #[must_use]
    pub fn from_bytes(b: &[u8], person: &Person, outfit: &Outfit) -> Option<Self> {
        let mut b = b.strip_prefix(MARK)?;
        let long = u32::get(&mut b)? as usize;
        let ready = Ready::from_bytes(b.get(..long)?)?;
        b = &b[long..];
        let (sewn, shoes, hidden) = (Vec::<Dyed>::get(&mut b)?, Vec::<(Rider, Dyed)>::get(&mut b)?, Vec::<u32>::get(&mut b)?);
        let gives = Vec::<(u32, f32)>::get(&mut b)?;
        let bones = person.anatomy.bones().len();
        // Expressions displace points, never add them. Validate every index
        // against the original count without cloning the full skin per point.
        let points = person.body.rest_positions.len();
        let whole = sewn.len() == ready.cloths.len()
            && sewn.iter().zip(&ready.cloths).all(|(d, c)| d.whole(c.rest.len()))
            && shoes.iter().all(|(r, d)| r.whole(bones) && d.whole(r.points()))
            && ready.cloths.iter().all(|c| c.rides_on(bones))
            && hidden.iter().chain(gives.iter().map(|(i, _)| i)).all(|i| (*i as usize) < points);
        if !whole {
            return None;
        }
        let close = Self::cut(person, &outfit.layers(person.recipe.sex > 0.5), &hidden, &gives).ok()?;
        let (gives, edges) = Self::seen(person, &hidden, gives);
        Some(Self { ready, sewn, shoes, close, hidden, gives, edges, skin: Vec::new(), mats: Vec::new(), off: Vec::new() })
    }

    /// How they stand when their clothes are hung.
    #[must_use]
    pub fn stands(person: &Person) -> PoseSpec {
        Motion::Idle.pose(&person.anatomy, 0.0)
    }
}

impl Kept for Dyed {
    fn put(&self, to: &mut Vec<u8>) {
        self.colours.put(to);
        self.shiny.put(to);
        self.tris.put(to);
        self.flat.put(to);
        self.twins.put(to);
        self.cloth.as_bytes().to_vec().put(to);
        self.drawn.put(to);
    }
    fn get(from: &mut &[u8]) -> Option<Self> {
        Some(Self { colours: Kept::get(from)?, shiny: Kept::get(from)?, tris: Kept::get(from)?, flat: Kept::get(from)?, twins: Kept::get(from)?, cloth: String::from_utf8(Kept::get(from)?).ok()?, drawn: Kept::get(from)? })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PersonRecipe;
    use std::time::Instant;

    #[test]
    fn adaptive_settling_invalidates_fixed_duration_outfits() {
        let person = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).unwrap();
        let outfit = Outfit::parse("jeans, black t-shirt, court sneakers").unwrap();
        let old = Attire::recipe_key(17, &person, &outfit, 0.028, false);
        let current = Attire::key(&person, &outfit, 0.028, false);
        assert_ne!(current, old);
        assert_eq!(current, Attire::key(&person, &outfit, 0.028, false));
    }

    /// Dressed once, kept in a file, worn walking and sitting: the cloth stays on the body, the
    /// file gives the same clothes, and somebody else's or half a file gives none.
    #[test]
    fn an_outfit_is_worn_and_kept() {
        for (recipe, wear) in [(PersonRecipe::man(1, 1.79, 77.0), "jeans, black t-shirt, court sneakers"), (PersonRecipe::woman(2, 1.68, 60.0), "sun dress, ballet flats")] {
            let p = Person::new(&recipe).unwrap();
            let outfit = Outfit::parse(wear).unwrap();
            let t = Instant::now();
            let mut a = Attire::new(&p, &outfit, 0.035, false, &|| true).unwrap().unwrap();
            let hung = t.elapsed();
            let b = a.to_bytes();
            let t = Instant::now();
            let mut again = Attire::from_bytes(&b, &p, &outfit).expect("kept");
            println!("{wear}: hung in {hung:?}, read in {:?}, {} kB, {} skin points hidden", t.elapsed(), b.len() / 1000, a.hidden.len());
            assert!(Attire::from_bytes(&b[..b.len() / 2], &p, &outfit).is_none());
            assert!(a.hidden.len() > p.rest_skin().len() / 8, "{}", a.hidden.len());
            let valid = a.hidden[0];
            a.hidden[0] = p.body.rest_positions.len() as u32;
            assert!(Attire::from_bytes(&a.to_bytes(), &p, &outfit).is_none());
            a.hidden[0] = valid;
            let sits = { let mut s = Motion::Idle.pose(&p.anatomy, 0.0); for (n, by) in [("femur", -83.0), ("tibia", 83.0)] { s.rotate_sym(n, [1.0, 0.0, 0.0], by); } s };
            let (mut spent, mut most) = (0.0, 0usize);
            for k in 0..120 {
                let pose = if k < 60 { Motion::Walk.pose(&p.anatomy, k as f32 / 60.0) } else { sits.clone() };
                let mats = p.bone_matrices(&pose).unwrap();
                let mut skin = p.skin(&mats);
                let mut same = skin.clone();
                let t = Instant::now();
                a.step(&mats, &mut skin, 1.0 / 60.0);
                let d = a.draws();
                spent += t.elapsed().as_secs_f32();
                again.step(&mats, &mut same, 1.0 / 60.0);
                let body = points(&skin);
                most = d.iter().map(|d| d.at.len()).sum();
                for (d, e) in d.iter().zip(again.draws()) {
                    assert_eq!((&d.at, d.colours, &d.tris), (&e.at, e.colours, &e.tris));
                    assert_eq!((d.at.len(), d.normals.len()), (d.colours.len(), d.at.len()));
                    for q in d.at.iter().step_by(97) {
                        let far = body.iter().map(|b| b.distance(*q)).fold(f32::MAX, f32::min);
                        assert!(far < 0.35, "{wear}, step {k}: {far} m from the skin");
                    }
                }
            }
            println!("  {:.2} ms a frame, {most} points; {:?}", spent / 120.0 * 1000.0, a.draws().iter().map(|d| (d.at.len(), d.tris.len())).collect::<Vec<_>>());
        }
    }

    /// Off at 7 m/s: a foot goes 15 cm between two pictures, and trousers, sleeves and a wide
    /// shirt still stay on what they cover.
    #[test]
    fn clothes_stay_on_at_a_run() {
        let moves = crate::mover::MotionLibrary::own(&foreplay_motion::own::Style::confident());
        for (recipe, wear) in [
            (PersonRecipe::man(1, 1.79, 77.0), "cords (legs=0.4), hawaiian shirt, court sneakers"),
            (PersonRecipe::woman(2, 1.68, 60.0), "capris, boxy t-shirt, court sneakers"),
        ] {
            let p = Person::new(&recipe).unwrap();
            let mut a = Attire::new(&p, &Outfit::parse(wear).unwrap(), 0.03, false, &|| true).unwrap().unwrap();
            let under = a.well_under(&p).unwrap();
            let mut m = crate::mover::Mover::new(&moves, &p, [0.0; 3], 0.0).unwrap();
            let (mut z, mut v, mut most) = (0.0f32, 0.0f32, (0, 0.0f32));
            for k in 0..130 {
                v = if k < 20 { 0.0 } else { (v + 14.0 / 60.0).min(7.0) };
                z += v / 60.0;
                m.follow([0.0, 0.0, z], 0.0, [0.0, 0.0, v], 1.0 / 60.0);
                let mut pose = m.pose(0.0);
                pose.root_translation[2] -= z;
                let mats = p.bone_matrices(&pose).unwrap();
                a.step(&mats, &mut p.skin(&mats), 1.0 / 60.0);
                if k % 3 == 0 {
                    let (count, far) = a.bare(&under);
                    most = (most.0.max(count), most.1.max(far));
                }
            }
            let share = most.0 as f32 / under.len() as f32;
            println!("{wear}: at most {:.1} % bare, {:.0} mm out", share * 100.0, most.1 * 1000.0);
            assert!(share < 0.03, "{wear}: {:.1} % of the covered skin is bare", share * 100.0);
        }
    }

    /// How much longer the edges of cloth `which` get on the way from standing into `into`, the longest last.
    fn pulls(clothes: &str, which: usize, into: impl Fn(&mut PoseSpec, f32)) -> Vec<f32> {
        let p = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).unwrap();
        let mut a = Attire::new(&p, &Outfit::parse(clothes).unwrap(), 0.03, false, &|| true).unwrap().unwrap();
        let stands = Attire::stands(&p);
        let edges = |a: &Attire| -> Vec<f32> {
            let d = &a.draws()[which];
            d.tris.iter().flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]].map(|e| d.at[e[0] as usize].distance(d.at[e[1] as usize]))).collect()
        };
        let mut before = Vec::new();
        for i in 0..90 {
            let k = (i as f32 / 45.0).min(1.0);
            let mut pose = stands.clone();
            into(&mut pose, k * k * (3.0 - 2.0 * k));
            let mats = p.bone_matrices(&pose).unwrap();
            a.step(&mats, &mut p.skin(&mats), 1.0 / 60.0);
            if i == 0 {
                before = edges(&a);
            }
        }
        let mut longer: Vec<f32> = edges(&a).iter().zip(&before).map(|(now, was)| now - was).collect();
        longer.sort_by(f32::total_cmp);
        longer
    }

    /// Both arms reach forward: the way that takes comes out of all the cloth round the armpits, not out of one row of it,
    /// which would open a slit in the side.
    #[test]
    fn a_jacket_does_not_tear_open_under_a_raised_arm() {
        let longer = pulls("ski pants, ski jacket", 1, |pose, k| {
            pose.rotate_sym("humerus", [1.0, 0.0, 0.0], -110.0 * k);
        });
        let (most, many) = (longer[longer.len() - 1], longer[longer.len() - longer.len() / 1000]);
        println!("longest pull {:.0} mm, one edge in a thousand {:.0} mm", most * 1000.0, many * 1000.0);
        assert!(most < 0.16 && many < 0.08, "the jacket is pulled {:.0} mm longer, one edge in a thousand {:.0} mm", most * 1000.0, many * 1000.0);
    }

    /// The same between the legs, in the wide, low stance of a fighter.
    #[test]
    fn trousers_do_not_tear_open_in_a_fighting_stance() {
        let longer = pulls("cords, t-shirt, runners", 0, |pose, k| {
            pose.rotate("femur.L", [1.0, 0.0, 0.0], -60.0 * k);
            pose.rotate("femur.R", [1.0, 0.0, 0.0], -20.0 * k);
            pose.rotate("femur.L", [0.0, 0.0, 1.0], 40.0 * k);
            pose.rotate("femur.R", [0.0, 0.0, 1.0], -40.0 * k);
            pose.rotate_sym("tibia", [1.0, 0.0, 0.0], 70.0 * k);
        });
        let (most, many) = (longer[longer.len() - 1], longer[longer.len() - longer.len() / 1000]);
        println!("longest pull {:.0} mm, one edge in a thousand {:.0} mm", most * 1000.0, many * 1000.0);
        assert!(most < 0.16 && many < 0.10, "the trousers are pulled {:.0} mm longer, one edge in a thousand {:.0} mm", most * 1000.0, many * 1000.0);
    }

    /// Deep down over the snow and up again: the front of a jacket stays over the trousers in the
    /// fold of the hips, and holds still while its wearer does.
    #[test]
    fn a_jacket_stays_over_the_trousers_in_a_bend() {
        let p = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).unwrap();
        let mut a = Attire::new(&p, &Outfit::parse("ski pants, ski jacket").unwrap(), 0.03, false, &|| true).unwrap().unwrap();
        let stands = Attire::stands(&p);
        let (mut sum, mut elsewhere, mut looks) = (0, 0, 0);
        let mut held: Vec<Vec<Vec3>> = Vec::new();
        for i in 0..110 {
            let k = (i as f32 / 30.0).min(1.0);
            let k = k * k * (3.0 - 2.0 * k);
            let mut pose = stands.clone();
            pose.rotate_sym("femur", [1.0, 0.0, 0.0], -100.0 * k);
            pose.rotate_sym("tibia", [1.0, 0.0, 0.0], 70.0 * k);
            for b in ["lumbar_3", "lumbar_1", "thoracic_9", "thoracic_4"] {
                pose.rotate(b, [1.0, 0.0, 0.0], 11.0 * k);
            }
            let mats = p.bone_matrices(&pose).unwrap();
            a.step(&mats, &mut p.skin(&mats), 1.0 / 60.0);
            if i == 20 {
                // A film draws one moment twice: the clothes must not be hung anew for that.
                let was: Vec<Vec<Vec3>> = a.draws().into_iter().map(|d| d.at).collect();
                a.step(&mats, &mut p.skin(&mats), 0.0);
                assert!(a.draws().iter().zip(&was).all(|(d, w)| d.at == *w));
                // Nor when a finger has bent in between.
                pose.rotate_sym("finger_proximal_2", [0.0, 0.0, 1.0], -25.0);
                let bent = p.bone_matrices(&pose).unwrap();
                assert!(bent != mats);
                a.step(&bent, &mut p.skin(&bent), 0.0);
                assert!(a.draws().iter().zip(&was).all(|(d, w)| d.at == *w));
            }
            let d = a.draws();
            if i >= 60 {
                held.push(d[1].at.to_vec());
            }
            if i % 10 != 0 {
                continue;
            }
            // Trousers that a look from outside meets before the jacket over them.
            let pants: Vec<[Vec3; 3]> = d[0].tris.iter().map(|t| t.map(|i| d[0].at[i as usize])).collect();
            for (x, out) in d[1].at.iter().zip(&d[1].normals).step_by(3).filter(|(x, _)| x.x.abs() < 0.23 && x.y < 1.15) {
                let hit = usize::from(pants.iter().any(|q| {
                    let (u, v) = (q[1] - q[0], q[2] - q[0]);
                    let c = out.cross(v);
                    let det = u.dot(c);
                    let o = *x - q[0];
                    let (s, t) = (o.dot(c) / det, out.dot(o.cross(u)) / det);
                    // from inside, so only where the trousers face outward too
                    u.cross(v).dot(*out) > 0.0 && s >= 0.0 && t >= 0.0 && s + t <= 1.0 && (0.002..0.05).contains(&(v.dot(o.cross(u)) / det))
                }));
                sum += hit;
                // In the lap the thighs press hardest on the front of the jacket.
                if x.z < 0.07 {
                    elsewhere += hit;
                }
                looks += 1;
            }
        }
        let shake: f32 = held.windows(3).flat_map(|w| (0..w[0].len()).map(|i| (w[0][i] + w[2][i] - w[1][i] * 2.0).length())).sum::<f32>() / ((held.len() - 2) * held[0].len()) as f32;
        let share = sum as f32 / looks as f32;
        println!("{:.2} % of {looks} under the trousers, {elsewhere} looks besides the lap, trembles by {:.2} mm", share * 100.0, shake * 1000.0);
        assert!(share < 0.01, "{:.2} % of the jacket is under the trousers", share * 100.0);
        let share = elsewhere as f32 / looks as f32;
        assert!(share < 0.003, "{:.2} % of the jacket is under the trousers besides the lap", share * 100.0);
        assert!(shake < 0.0003, "trembles by {:.2} mm", shake * 1000.0);
    }

    /// The shaft and laces of a boot do not come through the trousers over them, and the rest of the boot stays.
    #[test]
    fn boots_do_not_come_through_the_trousers() {
        let p = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).unwrap();
        for worn in ["snow pants, combat boots", "slim jeans, combat boots"] {
            let mut a = Attire::new(&p, &Outfit::parse(worn).unwrap(), 0.03, false, &|| true).unwrap().unwrap();
            let (mut most, mut looks) = (0, 0);
            for i in 0..90 {
                let mut pose = Motion::Walk.pose(&p.anatomy, i as f32 / 60.0);
                pose.rotate_sym("femur", [1.0, 0.0, 0.0], -50.0);
                pose.rotate_sym("tibia", [1.0, 0.0, 0.0], 60.0);
                pose.rotate_sym("talus", [1.0, 0.0, 0.0], 15.0);
                let mats = p.bone_matrices(&pose).unwrap();
                a.step(&mats, &mut p.skin(&mats), 1.0 / 60.0);
                let d = a.draws();
                for (shoe, (_, dyed)) in d[1..].iter().zip(&a.shoes) {
                    let left = dyed.tris.len() - shoe.tris.len();
                    looks += usize::from(left > 0);
                    most = most.max(left * 100 / dyed.tris.len());
                    assert!(a.ready.pierced(&shoe.at, &shoe.tris).iter().all(|g| !g), "{worn}: it still comes through");
                }
            }
            println!("{worn}: at {looks} looks some was left out, at most {most} %");
            assert!(most < 12, "{worn}: {most} % of a boot is gone");
        }
    }

    /// A person whose clothes are worked out on several threads looks the same as on one, to the last bit.
    #[cfg(feature = "parallel")]
    #[test]
    fn clothes_are_the_same_on_several_threads() {
        let p = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).unwrap();
        let mut one = Attire::new(&p, &Outfit::parse("jeans, black t-shirt, denim jacket, court sneakers").unwrap(), 0.03, false, &|| true).unwrap().unwrap();
        let mut many = one.clone();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let mut spent = [[0.0f32; 3]; 2];
        for k in 0..60 {
            let mats = p.bone_matrices(&Motion::Walk.pose(&p.anatomy, k as f32 / 60.0)).unwrap();
            let skin = p.skin(&mats);
            let look = |a: &mut Attire| {
                let (mut skin, t) = (skin.clone(), Instant::now());
                a.step(&mats, &mut skin, 1.0 / 60.0);
                let step = t.elapsed();
                let drawn: Vec<_> = a.draws().into_iter().map(|d| (d.at, d.normals, d.tris.into_owned())).collect();
                let draws = t.elapsed() - step;
                let surface = p.surface(&skin);
                (drawn, surface, [step, draws, t.elapsed() - step - draws].map(|t| t.as_secs_f32() * 1000.0 / 60.0))
            };
            let (a, b) = (look(&mut one), pool.install(|| look(&mut many)));
            assert!(a.0 == b.0 && a.1 == b.1, "step {k}");
            for (s, t) in spent.iter_mut().zip([a.2, b.2]) {
                s.iter_mut().zip(t).for_each(|(s, t)| *s += t);
            }
        }
        println!("clothes, their shapes, skin: {:.2?} ms on one thread, {:.2?} on four", spent[0], spent[1]);
    }

    /// A wide cuff goes with the leg inside it, however near the other one comes.
    #[test]
    fn a_wide_cuff_does_not_catch_on_the_other_leg() {
        let p = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).unwrap();
        let mut a = Attire::new(&p, &Outfit::parse("ski pants").unwrap(), 0.03, false, &|| true).unwrap().unwrap();
        let mut most = 0.0f32;
        for i in 0..120 {
            let mut pose = Motion::Walk.pose(&p.anatomy, i as f32 / 60.0);
            pose.rotate_sym("femur", [1.0, 0.0, 0.0], -40.0);
            pose.rotate_sym("tibia", [1.0, 0.0, 0.0], 40.0);
            let mats = p.bone_matrices(&pose).unwrap();
            a.step(&mats, &mut p.skin(&mats), 1.0 / 60.0);
            let d = &a.draws()[0];
            if i > 15 {
                let low = d.tris.iter().filter(|t| t.iter().all(|k| d.at[*k as usize].y < 0.45));
                most = low.flat_map(|t| (0..3).map(|k| d.at[t[k] as usize].distance(d.at[t[(k + 1) % 3] as usize]))).fold(most, f32::max);
            }
        }
        println!("longest thread {:.0} mm", most * 1000.0);
        assert!(most < 0.09, "a cuff is drawn out {:.0} mm", most * 1000.0);
    }
}
