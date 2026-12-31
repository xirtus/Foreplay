// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! An outfit as somebody has it: pieces of the closet in their own colour,
//! cloth, print and cut.
//!
//! [`Outfit`] is what a tool edits and a saved person carries. Every number of
//! a cut is a [`CutDial`]; [`Own::dials`] says which ones a piece has.
//! [`Outfit::layers`] gives the finished pieces to sew ([`crate::Dressed`]), to
//! cut from the skin ([`crate::fitted::Fitted`]) or to put on the feet, with a
//! plain layer wherever something would show.
//!
//! ```
//! use foreplay_people::tailored::Outfit;
//! let mut o = Outfit::named("everyday").unwrap();
//! let shirt = o.get_mut("t-shirt").unwrap();
//! shirt.dye[0] = Some([0.01, 0.10, 0.96]);
//! shirt.set("sleeves", 0.3);
//! assert_eq!(Outfit::parse(&o.to_string()), Ok(o));
//! ```

use std::collections::BTreeMap;

use foreplay_drape::{Arms, Block, Fabric, Lower, Top, Trousers};

use crate::choices::{Piece, Slot, Wearing, clash, piece};
use crate::closet::{Close, Footwear, Garment, OUTFITS, Print, footwear};
use crate::fitted::{Fit, fit};

/// A cloth to cut from: how it looks and how it hangs.
#[derive(Clone, Copy, Debug)]
pub struct ClothKind {
    pub name: &'static str,
    /// A cloth of `matsynth::cloth::CLOTHS`, `hide` or `lycra`.
    pub cloth: &'static str,
    pub fabric: Fabric,
    /// Thin and close enough to sit on the skin.
    pub close: bool,
}

const fn kind(name: &'static str, cloth: &'static str, fabric: Fabric, close: bool) -> ClothKind {
    ClothKind {
        name,
        cloth,
        fabric,
        close,
    }
}

/// Cloths for any piece. None has holes to see through.
pub const CLOTH_KINDS: [ClothKind; 22] = [
    kind("cotton jersey", "jersey", Fabric::JERSEY, true),
    kind("rib knit", "rib knit", Fabric::JERSEY, true),
    kind("sweatshirt fleece", "jersey", Fabric::FLEECE, false),
    kind("poplin", "poplin", Fabric::POPLIN, true),
    kind("linen", "linen", Fabric::LINEN, false),
    kind("hemp", "hemp", Fabric::LINEN, false),
    kind("twill", "canvas", Fabric::TWILL, false),
    kind("denim", "denim", Fabric::DENIM, false),
    kind("corduroy", "corduroy", Fabric::CORDUROY, false),
    kind("suit wool", "wool twill", Fabric::SUITING, false),
    kind("soft wool", "wool twill", Fabric::WOOL, false),
    kind("rayon", "rayon", Fabric::RAYON, false),
    kind("silk", "silk", Fabric::SATIN, false),
    kind("satin", "silk satin", Fabric::SATIN, true),
    kind("recycled silk", "recycled silk", Fabric::RAYON, false),
    kind("velvet", "velvet", Fabric::VELVET, true),
    kind("velour", "velour", Fabric::FLEECE, true),
    kind("wool knit", "wool knit", Fabric::KNIT, false),
    kind("cable knit", "cable knit", Fabric::KNIT, false),
    kind("leather", "hide", Fabric::LEATHER, true),
    kind("swim and sport", "lycra", Fabric::STRETCH, true),
    kind("silver net", "assuit club", Fabric::ASSUIT, false),
];

#[must_use]
pub fn cloth_kind(name: &str) -> Option<&'static ClothKind> {
    CLOTH_KINDS.iter().find(|c| c.name == name)
}

/// Drawings over the threads, by name.
pub const PRINTS: [&str; 7] = [
    "plain",
    "pinstripe",
    "stripes",
    "wide stripes",
    "small check",
    "big check",
    "hibiscus",
];

/// The print, with its colour, and that of the leaves for flowers.
fn print(name: &str, second: [f32; 3]) -> Option<Print> {
    Some(match name {
        "plain" => Print::Plain,
        "pinstripe" => Print::Stripes(0.0016, second, 9.0),
        "stripes" => Print::Stripes(0.011, second, 2.2),
        "wide stripes" => Print::Stripes(0.034, second, 2.0),
        "small check" => Print::Check(0.012, second),
        "big check" => Print::Check(0.044, second),
        "hibiscus" => Print::Aloha([[0.0; 3], second, [0.05, 0.22, 0.13]]),
        _ => return None,
    })
}

/// One number of a cut. 0 is as the closet has it, -1 and 1 are the ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutDial {
    pub name: &'static str,
    pub title: &'static str,
    pub ends: [&'static str; 2],
}

const fn cut(name: &'static str, title: &'static str, ends: [&'static str; 2]) -> CutDial {
    CutDial { name, title, ends }
}

/// Every number a cut can have.
pub const CUT_DIALS: [CutDial; 19] = [
    cut("room", "Room", ["tight", "loose"]),
    cut("chest", "Chest", ["tight", "loose"]),
    cut("shape", "Waist", ["straight", "shaped"]),
    cut("hips", "Hips", ["tight", "loose"]),
    cut("seat", "Seat", ["tight", "loose"]),
    cut("length", "Length", ["short", "long"]),
    cut("sleeves", "Sleeves", ["short", "long"]),
    cut("sleeve_room", "Sleeve width", ["slim", "wide"]),
    cut("wrist", "Sleeve end", ["slim", "wide"]),
    cut("neck", "Neckline", ["high", "low"]),
    cut("neck_width", "Neck width", ["narrow", "wide"]),
    cut("back", "Back", ["high", "low"]),
    cut("straps", "Straps", ["thin", "broad"]),
    cut("rise", "Waistband", ["low", "high"]),
    cut("legs", "Legs", ["slim", "wide"]),
    cut("knee", "Knee", ["slim", "wide"]),
    cut("swing", "Swing", ["straight", "full"]),
    cut("open", "Front", ["closed", "open"]),
    cut("sole", "Sole", ["thin", "chunky"]),
];

#[must_use]
pub fn cut_dial(name: &str) -> Option<&'static CutDial> {
    CUT_DIALS.iter().find(|d| d.name == name)
}

/// From `now` towards the ends of what is allowed; never past `now` if that
/// is outside already.
fn turn(now: &mut f32, low: f32, high: f32, by: f32) {
    let to = if by < 0.0 {
        low.min(*now)
    } else {
        high.max(*now)
    };
    *now += (to - *now) * by.abs().min(1.0);
}

/// Turns a measure of a top cut from real pieces; false if it has no such one. Cloth that `gives`
/// may be cut a good deal smaller than the body, other cloth hardly.
fn top_dial(b: &mut Block, name: &str, v: f32, gives: bool) -> bool {
    let low = if gives { -0.13 } else { -0.005 };
    match name {
        "room" => {
            turn(&mut b.chest, low, 0.16, v);
            turn(&mut b.waist, low, 0.20, v);
            turn(&mut b.hips, low, 0.16, v);
        }
        "chest" => turn(&mut b.chest, low, 0.16, v),
        "shape" => turn(&mut b.waist, low, 0.22, -v),
        "hips" => turn(&mut b.hips, low, 0.18, v),
        "sleeve_room" => turn(&mut b.arm, if gives { -0.10 } else { 0.03 }, 0.35, v),
        "wrist" => turn(&mut b.wrist, if gives { -0.10 } else { 0.03 }, 0.45, v),
        _ => return false,
    }
    true
}

/// As [`top_dial`], for trousers.
fn trouser_dial(t: &mut Trousers, name: &str, v: f32, gives: bool) -> bool {
    let low = if gives { -0.10 } else { -0.015 };
    match name {
        "room" => {
            turn(&mut t.seat, low, 0.12, v);
            turn(&mut t.thigh, low, 0.22, v);
        }
        "shape" => turn(&mut t.waist, low.max(-0.06), 0.08, -v),
        "seat" => turn(&mut t.seat, low, 0.14, v),
        "legs" => {
            turn(&mut t.thigh, low, 0.28, v);
            turn(&mut t.knee, low, 0.42, v);
            turn(&mut t.calf, low, 0.42, v);
        }
        "knee" => turn(&mut t.knee, low, 0.40, v),
        "swing" if v < 0.0 && t.flare <= Trousers::FOLLOWS => turn(&mut t.calf, low, 0.0, v),
        "swing" => {
            // what followed the leg now hangs straight from the knee
            t.flare = t.flare.max(-0.09);
            if t.flare <= -0.089 { t.flare = 0.0; }
            turn(&mut t.flare, -0.09, 0.30, v);
        }
        _ => return false,
    }
    true
}

/// One piece as somebody has it.
#[derive(Clone, Debug, PartialEq)]
pub struct Own {
    name: &'static str,
    /// The colour, and the second one: of the print, the band or the sole.
    pub dye: [Option<[f32; 3]>; 2],
    /// One of [`CLOTH_KINDS`].
    pub cloth: Option<&'static str>,
    /// One of [`PRINTS`].
    pub print: Option<&'static str>,
    /// On the back of something sewn, up to 99.
    pub number: Option<u8>,
    cut: BTreeMap<&'static str, f32>,
}

/// A piece with everything done to it, ready to be made.
#[derive(Clone, Debug)]
pub enum Finished {
    Sewn(Garment),
    Close(Close, Fit),
    Shoes(Footwear),
}

impl Finished {
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Sewn(g) => g.name,
            Self::Close(c, _) => c.name,
            Self::Shoes(s) => s.name,
        }
    }

    fn covers(&self) -> [bool; 2] {
        match self {
            Self::Sewn(g) => g.covers(),
            Self::Close(c, _) => piece(c.name).map_or([false; 2], |p| p.covers()),
            Self::Shoes(_) => [false; 2],
        }
    }

    fn plain(name: &str) -> Option<Self> {
        Some(Own::new(name)?.finished())
    }
}

impl Own {
    /// As the closet has it.
    #[must_use]
    pub fn new(name: &str) -> Option<Self> {
        Some(Self {
            name: piece(name)?.name(),
            dye: [None; 2],
            cloth: None,
            print: None,
            number: None,
            cut: BTreeMap::new(),
        })
    }

    #[must_use]
    pub fn name(&self) -> &'static str {
        self.name
    }

    #[must_use]
    pub fn piece(&self) -> Piece {
        piece(self.name).unwrap_or(Piece::Shoes(&crate::closet::SHOES[0]))
    }

    #[must_use]
    pub fn slot(&self) -> Slot {
        self.piece().slot()
    }

    /// A dial of the cut, -1 to 1.
    #[must_use]
    pub fn get(&self, dial: &str) -> f32 {
        self.cut.get(dial).copied().unwrap_or(0.0)
    }

    /// False if this piece has no such dial.
    pub fn set(&mut self, dial: &str, v: f32) -> bool {
        let Some(d) = self.dials().find(|d| d.name == dial && v.is_finite()) else {
            return false;
        };
        if v == 0.0 {
            self.cut.remove(d.name);
        } else {
            self.cut.insert(d.name, v.clamp(-1.0, 1.0));
        }
        true
    }

    /// The dials this piece has.
    pub fn dials(&self) -> impl Iterator<Item = &'static CutDial> + use<> {
        let piece = self.piece();
        CUT_DIALS.iter().filter(move |d| match piece {
            Piece::Sewn(g) => {
                let g = &g.design;
                let neck = matches!(g.top, Top::Neck { .. });
                match d.name {
                    "room" | "shape" | "length" => true,
                    // cut from real pieces, which have a measure for each place
                    "chest" | "hips" | "wrist" => g.block.is_some(),
                    "seat" | "knee" => g.trousers.is_some(),
                    "sleeves" | "sleeve_room" => matches!(g.arms, Arms::Sleeve { .. }),
                    "neck" | "neck_width" | "back" => neck,
                    "straps" => neck && matches!(g.arms, Arms::Strap(_)),
                    "rise" => matches!(g.top, Top::Waist { .. }),
                    "legs" => matches!(g.lower, Lower::Legs { .. }),
                    "swing" => g.block.is_none(),
                    "open" => g.open > 0.0,
                    _ => false,
                }
            }
            Piece::Close(c) => fit(c.fit).is_some_and(|f| match d.name {
                "neck" | "back" => f.bodice.is_some_and(|b| b.cups.is_none()),
                "straps" => f.bodice.is_some_and(|b| b.strap > 0.0),
                "sleeves" => f
                    .bodice
                    .is_some_and(|b| b.cups.is_none() && b.strap >= 0.03),
                "length" => {
                    f.bottom.is_some_and(|b| b.leg > 0.0)
                        || f.bodice.is_some_and(|b| b.under > 0.0 && b.cups.is_none())
                }
                "rise" => f.bodice.is_none() && f.bottom.is_some(),
                _ => false,
            }),
            Piece::Shoes(_) => d.name == "sole",
        })
    }

    /// Exactly as the closet has it.
    #[must_use]
    pub fn is_plain(&self) -> bool {
        self.dye == [None; 2] && self.cloth.is_none() && self.print.is_none() && self.number.is_none() && self.cut.is_empty()
    }

    /// The colours it has now: its own or the closet's.
    #[must_use]
    pub fn colours(&self) -> [[f32; 3]; 2] {
        let was = match self.piece() {
            Piece::Sewn(g) => [g.dye[0], second(g.print).unwrap_or(g.dye[1])],
            Piece::Close(c) => [c.dye, c.band.or(second(c.print)).unwrap_or(c.dye)],
            Piece::Shoes(s) => [s.body, s.sole],
        };
        [0, 1].map(|k| self.dye[k].unwrap_or(was[k]))
    }

    /// With everything done to it.
    #[must_use]
    pub fn finished(&self) -> Finished {
        match self.piece() {
            Piece::Sewn(g) => Finished::Sewn(self.sewn(g)),
            Piece::Close(c) => self.close(c),
            Piece::Shoes(s) => Finished::Shoes(self.shoes(s)),
        }
    }

    fn printed(&self, was: Print) -> Print {
        let colour = self.dye[1].or(second(was)).unwrap_or([0.70, 0.69, 0.66]);
        match (self.print, self.dye[1]) {
            (Some(p), _) => print(p, colour).unwrap_or(was),
            (None, Some(c)) => match was {
                Print::Plain => was,
                Print::Aloha([g, _, l]) => Print::Aloha([g, c, l]),
                Print::Stripes(w, _, k) => Print::Stripes(w, c, k),
                Print::Check(w, _) => Print::Check(w, c),
                Print::Rings(a, w, _) => Print::Rings(a, w, c),
            },
            (None, None) => was,
        }
    }

    fn sewn(&self, from: &Garment) -> Garment {
        let mut g = *from;
        if let Some(k) = self.cloth.and_then(cloth_kind) {
            g.cloth = k.cloth;
            g.fabric = k.fabric;
            g.dye[1] = if k.cloth == "denim" {
                [0.58, 0.57, 0.53]
            } else {
                g.dye[0]
            };
        }
        if let Some(c) = self.dye[0] {
            g = g.dyed(c);
        }
        g.print = self.printed(g.print);
        g.number = self.number;
        let d = &mut g.design;
        let loosest = d.ease + 0.22;
        let whole = from.slot() == Slot::Whole;
        let stretch = d.ease.min(0.0) - if g.fabric.pull[0] < 200.0 { 0.05 } else { 0.0 };
        let gives = g.fabric.pull[0] < 200.0 || g.fabric == Fabric::STRETCH_DENIM;
        for (name, v) in &self.cut {
            let v = *v;
            if d.block.as_mut().is_some_and(|b| top_dial(b, name, v, gives)) || d.trousers.as_mut().is_some_and(|t| trouser_dial(t, name, v, gives)) {
                continue;
            }
            match *name {
                "room" => turn(&mut d.ease, stretch, loosest, v),
                "shape" => turn(&mut d.fit, 0.0, 1.0, v),
                "length" => match &mut d.lower {
                    // a top stays a top, a skirt is never less than one
                    Lower::Hem { to, .. } => {
                        match (whole || matches!(d.top, Top::Waist { .. }), *to < 0.2) {
                            (true, _) => turn(to, 1.18, 2.92, v),
                            (false, true) => turn(to, -0.14, 0.75, v),
                            (false, false) => turn(to, 0.04, 0.98, v),
                        }
                    }
                    Lower::Legs { to, .. } => turn(to, 1.14, 3.0, v),
                },
                "sleeves" => {
                    if let Arms::Sleeve { long, .. } = &mut d.arms {
                        turn(long, 0.14, 1.02, v);
                    }
                }
                "sleeve_room" => {
                    if let Arms::Sleeve { wide, .. } = &mut d.arms {
                        turn(wide, 0.015, 0.26, v);
                    }
                }
                "neck" => {
                    if let Top::Neck { front, .. } = &mut d.top {
                        turn(front, 0.055, 0.170, v);
                    }
                }
                "neck_width" => {
                    if let Top::Neck { wide, .. } = &mut d.top {
                        turn(wide, 0.076, 0.140, v);
                    }
                }
                "back" => {
                    if let Top::Neck { back, .. } = &mut d.top {
                        turn(back, 0.012, 0.150, v);
                    }
                }
                "straps" => {
                    if let Arms::Strap(w) = &mut d.arms {
                        turn(w, 0.010, 0.060, v);
                    }
                }
                "rise" => {
                    if let Top::Waist { rise } = &mut d.top {
                        turn(rise, -0.045, 0.060, v);
                    }
                }
                "legs" => {
                    if let Lower::Legs { close, ease, .. } = &mut d.lower {
                        turn(ease, 0.030, 0.28, v);
                        if v > 0.0 {
                            *close *= 1.0 - v;
                        } else {
                            turn(close, 0.0, 0.90, -v);
                        }
                    }
                }
                "swing" => match &mut d.lower {
                    Lower::Hem { flare, .. } => turn(flare, 0.0, 1.15, v),
                    Lower::Legs { flare, .. } => turn(flare, 0.0, 0.22, v),
                },
                "open" => turn(&mut d.open, 0.012, 0.13, v),
                _ => {}
            }
        }
        // Laid flat, a wide neck needs a shoulder to hang on.
        if let (Top::Neck { wide, .. }, Arms::Strap(s)) = (&mut d.top, d.arms) {
            *wide = wide.min((0.150 - s).max(0.076));
        }
        g
    }

    fn close(&self, from: &Close) -> Finished {
        let mut c = *from;
        if let Some(k) = self.cloth.and_then(cloth_kind) {
            c.cloth = k.cloth;
        }
        if let Some(d) = self.dye[0] {
            c.dye = d;
        }
        c.print = self.printed(c.print);
        if let (Some(b), Some(_)) = (self.dye[1], c.band) {
            c.band = Some(b);
        }
        let mut f = fit(c.fit).unwrap_or(crate::fitted::FITS[0].1);
        for (name, v) in &self.cut {
            let v = *v;
            if let Some(b) = &mut f.bodice {
                match *name {
                    "neck" => turn(&mut b.front, 0.045, 0.118, v),
                    "back" => turn(&mut b.back, 0.030, 0.21, v),
                    "straps" => turn(&mut b.strap, 0.010, 0.060, v),
                    "sleeves" => turn(&mut b.sleeve, 0.0, 0.95, v),
                    "length" if f.bottom.is_none() => turn(&mut b.under, 0.070, 0.34, v),
                    _ => {}
                }
            }
            if let Some(b) = &mut f.bottom {
                match *name {
                    "rise" => turn(&mut b.rise, -0.095, 0.030, v),
                    "length" => turn(&mut b.leg, 0.12, 0.96, v),
                    _ => {}
                }
            }
        }
        Finished::Close(c, f)
    }

    fn shoes(&self, from: &Footwear) -> Footwear {
        use foreplay_drape::shoe::Sole;
        let mut s = *from;
        if let Some(c) = self.dye[0] {
            // Panels keep how much lighter or darker they are.
            let light = |c: [f32; 3]| c.iter().sum::<f32>().max(0.02);
            let k = (light(s.overlay) / light(s.body)).clamp(0.4, 1.8);
            s.body = c;
            s.overlay = c.map(|v| (v * k).min(0.85));
        }
        if let Some(c) = self.dye[1] {
            s.sole = c;
        }
        let v = self.get("sole");
        if v != 0.0 {
            match &mut s.shoe.sole {
                Sole::Cup { heel, fore, .. } | Sole::Foam { heel, fore, .. } => {
                    turn(heel, 0.014, 0.044, v);
                    turn(fore, 0.009, 0.032, v);
                }
                Sole::Taped { thick } => turn(thick, 0.008, 0.030, v),
                Sole::Welted { thick, .. } => turn(thick, 0.0028, 0.020, v),
            }
        }
        s
    }
}

fn second(p: Print) -> Option<[f32; 3]> {
    match p {
        Print::Plain => None,
        Print::Aloha([_, c, _]) | Print::Stripes(_, c, _) | Print::Check(_, c) | Print::Rings(_, _, c) => Some(c),
    }
}

/// What somebody has on, in the order it goes on. Empty is plain sportswear.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outfit {
    pieces: Vec<Own>,
}

impl Outfit {
    /// Pieces in the order they go on. Unknown ones are left out.
    #[must_use]
    pub fn of(names: &[&str]) -> Self {
        Self {
            pieces: names.iter().filter_map(|n| Own::new(n)).collect(),
        }
    }

    /// One of [`OUTFITS`], with its shoes.
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        let o = OUTFITS.iter().find(|o| o.0 == name)?;
        let shoes = footwear(o.2).map(|s| s.name);
        Some(Self::of(
            &o.1.iter().copied().chain(shoes).collect::<Vec<_>>(),
        ))
    }

    #[must_use]
    pub fn wearing(w: &Wearing) -> Self {
        Self::of(w.names())
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    #[must_use]
    pub fn pieces(&self) -> &[Own] {
        &self.pieces
    }

    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.pieces.iter().any(|p| p.name == name)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut Own> {
        self.pieces.iter_mut().find(|p| p.name == name)
    }

    /// Only the pieces whose name fits.
    #[must_use]
    pub fn only(&self, fits: impl Fn(&str) -> bool) -> Self {
        Self {
            pieces: self
                .pieces
                .iter()
                .filter(|p| fits(p.name))
                .cloned()
                .collect(),
        }
    }

    /// Puts it on in place of what is worn there.
    pub fn put_on(&mut self, own: Own) {
        let s = own.slot();
        let at = self.pieces.iter().position(|p| p.slot() == s);
        let at = at.unwrap_or_else(|| {
            let after = self.pieces.iter().position(|p| p.slot() > s);
            after.unwrap_or(self.pieces.len())
        });
        // Those that go lie before it or after it.
        let before = self.pieces[..at]
            .iter()
            .filter(|p| !clash(p.slot(), s))
            .count();
        self.pieces.retain(|p| !clash(p.slot(), s));
        self.pieces.insert(before, own);
    }

    pub fn take_off(&mut self, name: &str) {
        self.pieces.retain(|p| p.name != name);
    }

    /// A shirt tucked into what is worn below, or over it. `None` if there are not both.
    #[must_use]
    pub fn tucked(&self) -> Option<bool> {
        let at = |s| self.pieces.iter().position(|p| p.slot() == s);
        Some(at(Slot::Top)? < at(Slot::Bottom)?)
    }

    pub fn tuck(&mut self, on: bool) {
        if self.tucked() == Some(!on) {
            let at = |s| self.pieces.iter().position(|p| p.slot() == s);
            if let (Some(a), Some(b)) = (at(Slot::Top), at(Slot::Bottom)) {
                self.pieces.swap(a, b);
            }
        }
    }

    /// Everything to make, inner first, with a plain layer wherever something
    /// would show. A man may go without a top.
    #[must_use]
    pub fn layers(&self, man: bool) -> Vec<Finished> {
        if self.pieces.is_empty() {
            let names: &[&str] = if man {
                &["cycling shorts"]
            } else {
                &["sports top", "cycling shorts"]
            };
            return names.iter().filter_map(|n| charcoal(n)).collect();
        }
        let mut all: Vec<Finished> = self.pieces.iter().map(Own::finished).collect();
        // What sits on the skin goes first.
        all.sort_by_key(|p| !matches!(p, Finished::Close(..)));
        for (k, plain) in [(1, "cycling shorts"), (0, "sports top")] {
            if !all.iter().any(|p| p.covers()[k]) && !(man && k == 0) {
                let at = all
                    .iter()
                    .position(|p| !matches!(p, Finished::Close(..)))
                    .unwrap_or(all.len());
                all.splice(at..at, charcoal(plain));
            }
        }
        all
    }

    /// Reads what [`std::fmt::Display`] writes. Pieces the closet no longer
    /// has are left out.
    ///
    /// # Errors
    /// Says what is not understood.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut out = Self::default();
        for t in text.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            let bad = || format!("clothes \"{t}\"");
            let (name, how) = match t.split_once('(') {
                Some((n, h)) => (n.trim(), h.strip_suffix(')').ok_or_else(bad)?),
                None => (t, ""),
            };
            let Some(mut own) = Own::new(name) else {
                continue;
            };
            for part in how.split(';').map(str::trim).filter(|p| !p.is_empty()) {
                let (key, v) = part.split_once('=').ok_or_else(bad)?;
                let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite());
                match key {
                    "colour" | "second" => {
                        let c: Vec<f32> = v.split_whitespace().filter_map(number).collect();
                        let c: [f32; 3] = c.try_into().map_err(|_| bad())?;
                        own.dye[usize::from(key == "second")] = Some(c.map(|v| v.clamp(0.0, 1.0)));
                    }
                    "number" => own.number = Some(v.trim().parse().ok().filter(|n| *n < 100).ok_or_else(bad)?),
                    "cloth" => own.cloth = Some(cloth_kind(v).ok_or_else(bad)?.name),
                    "print" => {
                        own.print = Some(PRINTS.iter().find(|p| **p == v).ok_or_else(bad)?);
                    }
                    _ => {
                        // a dial the piece had in an older version is let go
                        if !own.set(key, number(v).ok_or_else(bad)?) && cut_dial(key).is_none() {
                            return Err(bad());
                        }
                    }
                }
            }
            if out.pieces.iter().all(|p| !clash(p.slot(), own.slot())) {
                out.pieces.push(own);
            }
        }
        Ok(out)
    }
}

/// Plain things for under other things.
fn charcoal(name: &str) -> Option<Finished> {
    let mut p = Finished::plain(name)?;
    if let Finished::Close(c, _) = &mut p {
        c.dye = [0.028, 0.030, 0.036];
        c.band = c.band.map(|_| [0.016, 0.017, 0.020]);
    }
    Some(p)
}

impl std::fmt::Display for Outfit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, p) in self.pieces.iter().enumerate() {
            let mut how: Vec<String> = Vec::new();
            for (key, c) in ["colour", "second"].iter().zip(p.dye) {
                how.extend(c.map(|[r, g, b]| format!("{key}={r} {g} {b}")));
            }
            how.extend(p.cloth.map(|c| format!("cloth={c}")));
            how.extend(p.print.map(|c| format!("print={c}")));
            how.extend(p.number.map(|n| format!("number={n}")));
            how.extend(p.cut.iter().map(|(n, v)| format!("{n}={v}")));
            let sep = if i > 0 { ", " } else { "" };
            if how.is_empty() {
                write!(f, "{sep}{}", p.name)?;
            } else {
                write!(f, "{sep}{} ({})", p.name, how.join("; "))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::closet::{CLOSE, CLOSET, SHOES};

    fn all() -> impl Iterator<Item = Own> {
        let names = CLOSET
            .iter()
            .map(|g| g.name)
            .chain(CLOSE.iter().map(|g| g.name));
        names
            .chain(SHOES.iter().map(|g| g.name))
            .filter_map(Own::new)
    }

    #[test]
    fn a_new_piece_takes_the_place_of_the_old() {
        let mut o = Outfit::named("everyday").unwrap();
        assert_eq!(o.tucked(), Some(false));
        o.tuck(true);
        assert_eq!(o.tucked(), Some(true));
        o.put_on(Own::new("blouse").unwrap());
        assert_eq!(o.tucked(), Some(true));
        assert!(!o.has("t-shirt") && o.has("jeans"));
        o.put_on(Own::new("leather jacket").unwrap());
        o.put_on(Own::new("slip dress").unwrap());
        assert_eq!(o.to_string(), "slip dress, leather jacket, court sneakers");
        o.put_on(Own::new("jeans").unwrap());
        assert!(!o.has("slip dress"));
    }

    #[test]
    fn nobody_is_ever_left_uncovered() {
        for own in all() {
            let mut o = Outfit::default();
            o.put_on(own.clone());
            if own.dials().any(|d| d.name == "open") {
                o.get_mut(own.name()).unwrap().set("open", 1.0);
            }
            for man in [false, true] {
                let l = o.layers(man);
                assert!(l.iter().any(|p| p.covers()[1]), "{}", own.name());
                assert!(man || l.iter().any(|p| p.covers()[0]), "{}", own.name());
            }
        }
        assert_eq!(Outfit::default().layers(false).len(), 2);
    }

    #[test]
    fn every_dial_of_every_piece_changes_it_and_is_saved() {
        for own in all() {
            let was = format!("{:?}", own.finished());
            assert!(own.dials().next().is_some(), "{}", own.name());
            for d in own.dials() {
                let mut moved = 0;
                for v in [-1.0, 1.0] {
                    let mut o = own.clone();
                    assert!(o.set(d.name, v));
                    moved += i32::from(format!("{:?}", o.finished()) != was);
                    let o = Outfit { pieces: vec![o] };
                    assert_eq!(Outfit::parse(&o.to_string()), Ok(o));
                }
                assert!(moved > 0, "{} {}", own.name(), d.name);
            }
        }
    }

    #[test]
    fn a_team_has_its_kit() {
        let text = "hockey socks (second=0.9 0.7 0.015), hockey pants, hockey jersey (colour=0.95 0.24 0.004; second=0.9 0.7 0.015; number=17), hockey skates";
        let o = Outfit::parse(text).unwrap();
        assert_eq!((o.pieces.len(), o.to_string().as_str()), (4, text));
        let Finished::Sewn(g) = o.pieces[2].finished() else { panic!("sewn") };
        assert_eq!((g.number, g.colour2()), (Some(17), [0.9, 0.7, 0.015]));
        assert!(Outfit::parse("hockey jersey (number=100)").is_err());
    }

    #[test]
    fn colour_cloth_and_print_are_kept() {
        let mut o = Outfit::named("office").unwrap();
        let p = o.get_mut("dress shirt").unwrap();
        p.dye = [Some([0.1, 0.2, 0.3]), Some([0.7, 0.1, 0.1])];
        p.cloth = Some("linen");
        p.print = Some("stripes");
        let Finished::Sewn(g) = p.finished() else {
            panic!("sewn");
        };
        assert_eq!((g.cloth, g.dye[0]), ("linen", [0.1, 0.2, 0.3]));
        assert!(matches!(g.print, Print::Stripes(..)));
        assert_eq!(Outfit::parse(&o.to_string()), Ok(o));
        assert_eq!(
            Outfit::parse("a hat nobody sews, jeans")
                .unwrap()
                .pieces
                .len(),
            1
        );
        assert!(Outfit::parse("jeans (no such dial=1)").is_err());
    }
}
