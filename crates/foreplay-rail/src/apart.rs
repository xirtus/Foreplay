// SPDX-License-Identifier: MPL-2.0
//! Engine, tender and carriages taken apart piece by piece, with the same parts book and the same job as the cars
//! (`foreplay_crumple::strip`).
//!
//! `Apart::new` turns the placements of a [`Model`] into whole pieces: rivets, nuts, lines and
//! letters go with what they are on. Every piece sits on the neighbour it touches most among those
//! that come off after it. [`Apart::drawn`] lays the pieces out as in an exploded drawing, all at
//! once or in the order they come off.

use crate::look::{Kind, Finish};
use crate::model::{Model, Placed};
use bevy_math::{Affine3A, IVec3, Vec3};
use foreplay_crumple::kit::{Finish as Metal, Piece};
use foreplay_crumple::rig::{Fix, Role};
use foreplay_crumple::shape::{Mesh, ease};
use foreplay_crumple::strip::Strip;
use std::collections::HashMap;

/// Too small or too thin to be pieces of their own; also flames and water.
const TRIM: &[&str] = &[
    "ball row", "button", "nail", "fringe", "fringe braid", "coat hook", "cock", "rivet", "line", "bolt", "nut", "letters", "bead", "marks", "screw", "oil cup", "flame", "fire", "water", "edge", "beam line",
];
/// Hollow, though drawn solid.
const HOLLOW: &[&str] = &["boiler", "smokebox", "dome", "chimney", "tank", "sandbox", "saddle", "ashpan", "pump", "chest", "cylinder", "firebox", "case", "cylinders", "floor", "box", "stand", "stretcher", "vent", "deck", "bolster"];

/// Pieces that belong to another than the one they touch most.
const BELONG: &[(&str, &str)] = &[
    ("smokebox", "boiler tubes"), ("backhead", "firebox"), ("ashpan", "firebox"), ("firebox", "main frame left"), ("blast pipe", "inner cylinders"),
    ("boiler tubes", "firebox"), ("tube plate", "boiler tubes"), ("regulator valve", "main steam pipe"), ("cab front", "cab floor frame"), ("cab floor frame", "main frame left"), ("running plate left", "main frame left"),
    ("running plate right", "main frame right"), ("boiler", "firebox"), ("inner cylinders", "main frame left"),
];

/// In a tender or a carriage: small parts, the part they are counted with, and what the whole is
/// called.
const FOLD: &[(&[&str], &[&str], &str)] = &[
    (&["coal"], &["coal mound"], "coal heap"),
    (&["chest hasp"], &["tool chest"], "tool chest"),
    (&["chair back", "chair back rail", "chair crest", "chair finial", "chair leg", "chair leg block", "chair post", "chair shell", "chair side rail", "chair stretcher"], &["chair seat"], "dining chair"),
    (&["armchair arm", "armchair back", "armchair braid", "armchair leg", "armchair seat", "armchair shell", "arm rosette"], &["armchair base"], "armchair"),
    (&["sofa back", "sofa bead", "sofa seat", "sofa top rail", "loose cushion", "bolster roll"], &["sofa base"], "sofa"),
    (&["sheet", "turned sheet", "pillow", "bed cover"], &["mattress"], "bedding"),
    (&["berth bead", "berth edge", "berth strap"], &["berth"], "berth"),
    (&["table foot", "table gallery", "table marble", "coaster"], &["table column"], "side table"),
    (&["table leg"], &["table top"], "table"),
    (&["window table edge", "table strut"], &["window table"], "window table"),
    (&["plate", "plate rim", "fork", "knife", "knife blade", "spoon", "spoon bowl", "napkin", "glass", "wine", "cruet", "menu", "menu line"], &["tablecloth"], "tablecloth"),
    (&["bottle cap", "bottle label"], &["bottle"], "bottle"),
    (&["rose", "leaf"], &["vase"], "vase"),
    (&["silk shade", "shade braid", "shade fringe"], &["lamp column"], "table lamp"),
    (&["sconce arm", "sconce curl"], &["sconce plate"], "sconce"),
    (&["lamp arm", "lamp drop", "ceiling rose"], &["lamp stem"], "chandelier"),
    (&["lamp cup", "lamp flame", "tulip glass"], &["lamp stem", "sconce plate"], ""),
    (&["coffee", "cup", "cup ear"], &["saucer"], "coffee service"),
    (&["piano candle arm", "piano cheek", "piano fall", "piano key", "piano key bed", "piano leg", "piano lid", "piano low panel", "piano panel", "piano pedal", "piano sharp", "music desk", "sheet music", "candle", "candle flame", "candle pan"], &["piano case"], "piano"),
    (&["stool column", "stool foot"], &["stool seat"], "stool"),
    (&["bookcase cornice", "bookcase cupboard", "bookcase shelf", "bookcase side", "book", "book tooling"], &["bookcase back"], "bookcase"),
    (&["wash bowl", "wash door", "wash knob", "wash marble", "wash splash", "tap"], &["wash cabinet"], "washstand"),
    (&["mirror crest", "mirror frame"], &["mirror"], "mirror"),
    (&["towel"], &["towel rail"], "towel rail"),
    (&["commode lid"], &["commode"], "commode"),
    (&["rack bracket", "rack rail", "rack rosette"], &["rack net"], "luggage net"),
    (&["valise buckle", "valise corner", "valise handle", "valise strap"], &["valise"], "valise"),
    (&["dresser top", "cupboard knob", "cupboard panel"], &["dresser"], "dresser"),
    (&["range door", "range fire", "range flue", "range handle", "range rail", "range top"], &["range"], "range"),
    (&["copper pan", "copper pot"], &["pan rail"], "pan rail"),
    (&["curtain braid", "tie-back", "tassel"], &["curtain"], "curtain"),
    (&["pelmet bead", "valance", "valance braid", "valance fringe"], &["pelmet"], "pelmet"),
    (&["carpet fringe"], &["carpet"], "carpet"),
    (&["panel bead", "panel field", "panel moulding", "panel bar", "panel carving", "panel corner", "panel silk"], &["panel back"], "panel"),
    (&["cornice bead", "frieze", "frieze rail"], &["cornice"], "cornice"),
    (&["skirting bead"], &["skirting"], "skirting"),
    (&["chair rail bead"], &["chair rail"], "chair rail"),
    (&["cove roses", "cove vine"], &["cove"], "cove"),
    (&["deck roses"], &["ceiling panel"], "ceiling panel"),
    (&["rail bracket"], &["corridor rail"], "corridor rail"),
    (&["door crest", "tympanum"], &["door head"], "door head"),
    (&["sash bar", "sash lift", "ventilator glass", "window glass"], &["sash"], "sash"),
    (&["window sill"], &["window moulding"], "window moulding"),
    (&["door board", "door frame", "door glass", "door kick plate", "door hinge"], &["door leaf"], "vestibule door"),
    (&["door bead", "door carving", "door field", "door light", "door moulding", "door panel"], &["room door"], "room door"),
    (&["door plate", "door handle"], &["door leaf", "room door"], ""),
    (&["end panel frame", "end lamp iron", "end door head"], &["end wall"], "end wall"),
    (&["match board"], &["side backing"], "side backing"),
    (&["wreath leaf"], &["wreath plate"], "wreath plate"),
    (&["side panel frame", "side pilaster"], &["side panel"], "side panel"),
    (&["grab foot"], &["grab iron"], "grab iron"),
    (&["roof post"], &["roof rail"], "roof rail"),
    (&["walkway bearer"], &["walkway"], "walkway"),
    (&["battery latch"], &["battery box"], "battery box"),
    (&["wheel wood"], &["wheel"], "wheel"),
];

/// What parts of a tender or carriage sit on, by their names without side and number; the nearest
/// of that name is taken.
const SITS: &[(&[&str], &[&str])] = &[
    (&["roof"], &["end wall"]),
    (&["ceiling panel"], &["roof"]),
    (&["ceiling rib", "ceiling step", "cove", "chandelier"], &["ceiling panel"]),
    (&["lobby ceiling", "gutter", "roof cornice"], &["roof"]),
    (&["sash", "window moulding", "window casing", "pelmet", "curtain rod", "lace curtain"], &["window lining"]),
    (&["curtain"], &["pelmet"]),
    (&["window lining", "window shelf"], &["side panel"]),
    (&["side panel", "head rail", "waist rail", "waist bead", "side foot", "title plate", "wreath plate", "door post"], &["side backing"]),
    (&["side backing"], &["sole bar"]),
    (&["letter board"], &["head rail"]),
    (&["panel"], &["side backing", "side panel", "partition", "corridor wall", "end wall"]),
    (&["cornice", "chair rail", "skirting"], &["panel", "partition"]),
    (&["vestibule door"], &["door post"]),
    (&["room door", "door casing", "door head"], &["partition", "corridor wall", "end wall"]),
    (&["end wall"], &["under floor"]),
    (&["end ladder", "bellows"], &["end wall"]),
    (&["dining chair", "armchair", "sofa", "stool", "table", "side table", "window table", "piano", "bookcase", "berth"], &["carpet", "floor board"]),
    (&["tablecloth"], &["table"]),
    (&["table lamp", "bottle"], &["tablecloth", "table", "side table"]),
    (&["tank side", "tank back", "tank front", "hopper wall"], &["tender deck"]),
    (&["coal heap"], &["hopper wall"]),
    (&["fire iron"], &["tank wing top"]),
    (&["draw hook"], &["hook plate"]),
    (&["lamp case"], &["lamp foot"]),
    (&["lamp mirror", "lamp glass"], &["lamp case"]),
    (&["gas tank", "bogie bolster", "bogie frame"], &["body bolster", "tender bolster"]),
    (&["carpet"], &["floor board"]),
    (&["partition", "corridor wall", "dresser", "range", "washstand", "commode"], &["floor board", "lobby floor", "tiles"]),
    (&["floor board", "lobby floor", "van floor", "tiles"], &["under floor"]),
    (&["bogie frame"], &["bogie frame", "bogie bolster"]),
    (&["bogie brake beam"], &["bogie frame"]),
];
/// Pieces the drawing lays out from another place than what they sit on.
const FROM: &[(&str, &[&str])] = &[("roof", &["under floor"])];

/// Which way out in the drawing.
#[derive(Clone, Copy)]
enum Out {
    /// Away from the middle of the engine, or towards it.
    Side,
    In,
    /// Towards the nearer end of the vehicle.
    End,
    To(Vec3),
}

/// Pieces that go a way of their own, and how much further than clear.
const WAYS: &[(&[&str], Out, f32)] = &[
    (&["boiler"], Out::To(Vec3::Y), 0.1),
    (&["firebox"], Out::To(Vec3::Y), 0.7),
    (&["blast pipe", "regulator valve", "main steam pipe"], Out::To(Vec3::Y), 0.0),
    (&["tube plate", "piston ring"], Out::To(Vec3::Z), 0.0),
    (&["piston"], Out::To(Vec3::Z), 0.8),
    (&["piston valve"], Out::To(Vec3::Z), 0.4),
    (&["fire grate"], Out::To(Vec3::NEG_Y), 0.0),
    (&["boiler band"], Out::To(Vec3::Y), 0.0),
    (&["smokebox"], Out::To(Vec3::Z), 0.5),
    (&["backhead"], Out::To(Vec3::NEG_Z), 0.7),
    (&["cab floor frame"], Out::To(Vec3::NEG_Z), 1.5),
    (&["cab roof"], Out::To(Vec3::Y), 0.3),
    (&["cab front"], Out::To(Vec3::Z), 0.2),
    (&["cab side"], Out::Side, 0.3),
    (&["cab lining"], Out::In, 0.0),
    (&["ashpan", "axlebox", "spring plank", "cab ceiling", "roof rib", "cab lamp"], Out::To(Vec3::NEG_Y), 0.0),
    (&["driver axle", "trailer axle"], Out::To(Vec3::NEG_Y), 0.5),
    (&["bogie axle"], Out::To(Vec3::NEG_Y), 0.1),
    (&["bogie frame right"], Out::To(Vec3::NEG_Y), 1.0),
    (&["saddle", "chimney", "dome", "splasher"], Out::To(Vec3::Y), 0.0),
    (&["running plate"], Out::Side, 0.5),
    (&["wheel", "tyre", "rod", "crank pin", "crank boss", "bush", "main frame", "bogie frame", "valance"], Out::Side, 0.0),
];

/// The same for tenders and carriages.
const STOCK_WAYS: &[(&[&str], Out, f32)] = &[
    (&["roof"], Out::To(Vec3::Y), 5.6),
    (&["ceiling panel", "lobby ceiling"], Out::To(Vec3::NEG_Y), 0.7),
    (&["ceiling rib", "ceiling step", "cove", "chandelier"], Out::To(Vec3::NEG_Y), 0.0),
    // the floor goes up with the rooms on it, over the sides
    (&["floor board", "lobby floor", "van floor", "tiles"], Out::To(Vec3::Y), 1.7),
    (&["bogie frame"], Out::To(Vec3::NEG_Y), 1.2),
    (&["bogie bolster"], Out::To(Vec3::NEG_Y), 0.4),
    (&["side backing"], Out::Side, 1.6),
    (&["side panel"], Out::To(Vec3::Y), 0.0),
    (&["letter board", "head rail", "waist rail", "waist bead"], Out::To(Vec3::Y), 0.0),
    (&["window moulding", "title plate", "wreath plate", "grab iron", "step board", "step iron", "side foot"], Out::Side, 0.0),
    (&["window lining", "sash", "panel", "chair rail", "skirting", "cornice", "window casing", "window shelf", "sconce", "pelmet", "curtain", "lace curtain", "curtain rod", "luggage net", "mirror"], Out::In, 0.0),
    (&["buffer base", "buffer case", "buffer head", "hook plate", "draw hook", "screw coupling", "hose", "bellows", "bellows frame", "gangway plate", "buffer beam", "tank back", "end ladder", "tender ladder"], Out::End, 0.0),
    (&["end wall"], Out::End, 0.9),
    (&["vestibule door", "door post", "seam strip"], Out::Side, 0.0),
    (&["tank side"], Out::Side, 0.6),
    (&["hopper wall"], Out::To(Vec3::Y), 0.3),
    (&["coal heap", "tank top", "tank wing top", "hopper back", "tank coping"], Out::To(Vec3::Y), 0.4),
    (&["dining chair", "armchair", "sofa", "table", "side table", "window table", "tablecloth", "table lamp", "piano", "bookcase", "stool", "washstand", "commode", "bedding", "berth", "partition", "corridor wall", "carpet", "dresser", "range"], Out::To(Vec3::Y), 0.0),
    (&["battery box", "gas tank", "tank strap", "brake cylinder", "brake pull rod", "train pipe", "truss rod", "truss post", "turnbuckle", "brake beam", "brake rod", "brake block"], Out::To(Vec3::NEG_Y), 0.0),
];

/// Edge of the boxes that show what touches what.
const TOUCH: f32 = 0.03;

/// The pieces of one vehicle.
#[derive(Clone, Debug)]
pub struct Apart {
    /// Named as in the parts book, left and right told apart.
    pub pieces: Vec<Piece>,
    pub fixes: Vec<Fix>,
    /// Which piece each placement of the model belongs to.
    pub of: Vec<u32>,
    /// What each piece sits on.
    pub host: Vec<Option<u32>>,
    /// What the drawing lays each piece out from: its host, but for a few.
    pub from: Vec<Option<u32>>,
    /// How far each piece moves from its host in the exploded drawing.
    pub away: Vec<Vec3>,
    /// Every placement as it stood, bones applied.
    stood: Vec<Placed>,
}

fn trim(name: &str) -> bool {
    let name = name.trim_end_matches(" left").trim_end_matches(" right");
    TRIM.iter().any(|t| name == *t || name.ends_with(&format!(" {t}")))
}

/// The name without its side and numbers.
fn bare(name: &str) -> String {
    name.split(' ').filter(|w| !matches!(*w, "left" | "right") && w.parse::<u32>().is_err()).collect::<Vec<_>>().join(" ")
}

const fn metal(k: Kind) -> (Metal, f32) {
    match k {
        Kind::Copper => (Metal::Copper, 8900.0),
        Kind::Brass | Kind::Gilt | Kind::Nickel => (Metal::Chrome, 8500.0),
        Kind::Enamel | Kind::Grimy => (Metal::Paint, 7800.0),
        Kind::Iron | Kind::Rusty => (Metal::Iron, 7400.0),
        Kind::Wood | Kind::Boards | Kind::Burr | Kind::Marquetry | Kind::Sleeper => (Metal::Wood, 700.0),
        Kind::Glass | Kind::Crystal | Kind::Etched | Kind::Mirror | Kind::Glow => (Metal::Glass, 2500.0),
        Kind::Leather | Kind::GiltLeather | Kind::Canvas => (Metal::Leather, 900.0),
        Kind::Velvet | Kind::Genoa | Kind::Damask | Kind::Carpet | Kind::Persian(_) | Kind::Turkey(_) | Kind::Linen | Kind::Lace | Kind::Cord => (Metal::Leather, 150.0),
        Kind::Fresco | Kind::Mural(_) | Kind::Paper => (Metal::Wood, 600.0),
        Kind::China | Kind::Marble | Kind::Stone | Kind::Masonry => (Metal::Iron, 2600.0),
        Kind::Coal | Kind::Earth => (Metal::Iron, 1300.0),
        _ => (Metal::Steel, 7850.0),
    }
}

/// Kilograms of a shape: solid where it is closed and not known to be hollow, else plate.
fn weight(name: &str, m: &Mesh, f: &Finish) -> f32 {
    let (mut vol, mut area) = (0.0, 0.0);
    for t in &m.tris {
        let p = t.map(|i| m.points[i as usize]);
        vol += p[0].dot(p[1].cross(p[2])) / 6.0;
        area += (p[1] - p[0]).cross(p[2] - p[0]).length() * 0.5;
    }
    let hollow = bare(name).split(' ').any(|w| HOLLOW.contains(&w));
    let steel = if hollow || vol <= 0.0 || vol > area * 0.12 { area * 0.007 } else { vol };
    // the plate, stays and water under the cladding are not drawn
    steel * metal(f.kind).1 + if name == "boiler" { 3_000.0 } else { 0.0 }
}

/// Boxes a mesh passes through.
fn boxes(m: &Mesh) -> Vec<IVec3> {
    let mut out = vec![];
    for t in &m.tris {
        let c = t.map(|i| m.points[i as usize]);
        let long = c[0].distance(c[1]).max(c[1].distance(c[2])).max(c[2].distance(c[0]));
        let n = (long / (0.7 * TOUCH)).ceil().clamp(1.0, 600.0) as u32;
        for i in 0..=n {
            for j in 0..=n - i {
                let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
                out.push(((c[0] + (c[1] - c[0]) * u + (c[2] - c[0]) * v) / TOUCH).floor().as_ivec3());
            }
        }
        if out.len() > 200_000 {
            out.sort_unstable_by_key(|b| b.to_array());
            out.dedup();
        }
    }
    out.sort_unstable_by_key(|b| b.to_array());
    out.dedup();
    out
}

fn size(m: &Mesh) -> (Vec3, Vec3) {
    m.points.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)))
}

impl Apart {
    /// The pieces of `model` with its bones as in `pose`. `book` is the name the parts book knows
    /// the vehicle by.
    #[must_use]
    pub fn new(book: &str, model: &Model, pose: &[Affine3A]) -> Self {
        let stock = book == "damask";
        let small = |i: usize| -> Option<&'static [&'static str]> {
            let name = bare(&model.shapes[model.placed[i].shape as usize].name);
            FOLD.iter().filter(|_| stock).find(|f| f.0.contains(&name.as_str())).map(|f| f.1)
        };
        let stood: Vec<Placed> = model.placed.iter().map(|p| Placed { at: pose.get(p.bone as usize).copied().unwrap_or(Affine3A::IDENTITY) * p.at, bone: 0, ..*p }).collect();
        let meshes: Vec<Mesh> = stood.iter().map(|p| model.shapes[p.shape as usize].mesh.clone().map(|q| p.at.transform_point3(q))).collect();
        let cells: Vec<Vec<IVec3>> = meshes.iter().map(boxes).collect();
        let whole: Vec<usize> = (0..stood.len()).filter(|&i| small(i).is_none() && !trim(&model.shapes[stood[i].shape as usize].name)).collect();
        let mut of = vec![u32::MAX; stood.len()];
        whole.iter().enumerate().for_each(|(k, &i)| of[i] = k as u32);
        let middle: Vec<Vec3> = meshes.iter().map(|m| { let (a, b) = size(m); (a + b) * 0.5 }).collect();
        let called = |i: usize| {
            let own = &model.shapes[model.placed[i].shape as usize].name;
            FOLD.iter().filter(|f| stock && !f.2.is_empty()).find(|f| f.1.contains(&bare(own).as_str())).map_or_else(|| own.clone(), |f| format!("{}{}", f.2, if own.ends_with(" left") { " left" } else if own.ends_with(" right") { " right" } else { "" }))
        };
        let names = names(model, &whole, &middle, &called);
        // small parts go to the nearest part they are counted with, on the same bone
        let bounds: Vec<(Vec3, Vec3)> = meshes.iter().map(size).collect();
        let mut heads: HashMap<(u16, String), Vec<u32>> = HashMap::new();
        for (k, &i) in whole.iter().enumerate() {
            heads.entry((model.placed[i].bone, bare(&model.shapes[model.placed[i].shape as usize].name))).or_default().push(k as u32);
        }
        for i in 0..stood.len() {
            let Some(with) = small(i) else { continue };
            let p = middle[i];
            let d = |k: u32| { let (a, b) = bounds[whole[k as usize]]; p.distance_squared(p.clamp(a, b)) + 1e-3 * p.distance_squared(middle[whole[k as usize]]) };
            let near = with.iter().filter_map(|w| heads.get(&(model.placed[i].bone, (*w).to_string()))).flatten().copied().min_by(|a, b| d(*a).total_cmp(&d(*b)));
            of[i] = near.unwrap_or(u32::MAX);
        }
        // every box a piece fills, its small parts included
        let cells_of = |of: &[u32]| {
            let mut all: Vec<Vec<IVec3>> = vec![vec![]; whole.len()];
            for (i, c) in cells.iter().enumerate().filter(|(i, _)| of[*i] != u32::MAX) {
                all[of[i] as usize].extend(c);
            }
            for c in &mut all {
                c.sort_unstable_by_key(|b| b.to_array());
                c.dedup();
            }
            all
        };
        let filled = if stock { cells_of(&of) } else { whole.iter().map(|&i| cells[i].clone()).collect() };

        // which whole pieces are in each box
        let mut full: HashMap<IVec3, Vec<u32>> = HashMap::new();
        for k in 0..whole.len() {
            filled[k].iter().for_each(|b| full.entry(*b).or_default().push(k as u32));
        }
        let touches = |cells: &[IVec3], own: u32, reach: i32| {
            let mut n: HashMap<u32, u32> = HashMap::new();
            for b in cells {
                for d in (-reach..=reach).flat_map(|x| (-reach..=reach).flat_map(move |y| (-reach..=reach).map(move |z| IVec3::new(x, y, z)))) {
                    for &k in full.get(&(*b + d)).into_iter().flatten().filter(|k| **k != own) {
                        *n.entry(k).or_default() += if d == IVec3::ZERO { 4 } else { 1 };
                    }
                }
            }
            let mut n: Vec<(u32, u32)> = n.into_iter().collect();
            n.sort_unstable_by_key(|(k, c)| (std::cmp::Reverse(*c), *k));
            n
        };
        let nearest = |p: Vec3, ok: &dyn Fn(u32) -> bool| {
            (0..whole.len() as u32).filter(|k| ok(*k)).min_by(|a, b| {
                let d = |k: u32| meshes[whole[k as usize]].points.iter().step_by(3).map(|q| q.distance_squared(p)).fold(f32::MAX, f32::min);
                d(*a).total_cmp(&d(*b))
            })
        };
        // the trim goes with what it is on, on the same bone
        for i in 0..stood.len() {
            if of[i] == u32::MAX {
                let bone = model.placed[i].bone;
                let same = |k: u32| model.placed[whole[k as usize]].bone == bone;
                of[i] = touches(&cells[i], u32::MAX, 1).into_iter().map(|t| t.0).find(|k| same(*k)).or_else(|| nearest(middle[i], &same)).unwrap_or(0);
            }
        }

        let turn: Vec<f32> = names.iter().map(|n| Strip::known(book, n).map_or(5.0, |k| k.1)).collect();
        let kg: Vec<f32> = {
            let mut kg = vec![0.0; whole.len()];
            for (i, p) in stood.iter().enumerate() {
                let s = &model.shapes[p.shape as usize];
                kg[of[i] as usize] += weight(&s.name, &s.mesh, &s.finish) * p.at.matrix3.determinant().abs();
            }
            kg
        };
        let after = |a: usize, b: usize| (turn[b], b) > (turn[a], a);
        let plain: Vec<String> = names.iter().map(|n| bare(n)).collect();
        // the nearest piece of these names which comes off later
        let beside = |on: &[&str], k: usize| {
            let p = middle[whole[k]];
            let d = |j: usize| { let (a, b) = bounds[whole[j]]; p.distance_squared(p.clamp(a, b)) };
            (0..whole.len()).filter(|&j| on.contains(&plain[j].as_str()) && after(k, j)).min_by(|&a, &b| d(a).total_cmp(&d(b))).map(|j| j as u32)
        };
        let mut fixes = vec![];
        let mut host = vec![None; whole.len()];
        for (k, &i) in whole.iter().enumerate() {
            let on: Vec<(u32, u32)> = touches(&filled[k], k as u32, 1).into_iter().filter(|t| after(k, t.0 as usize)).collect();
            // what turns keeps together, and what stands still never hangs on what turns
            let bone = |k: u32| model.placed[whole[k as usize]].bone;
            let own = bone(k as u32);
            let on: Vec<(u32, u32)> = on.into_iter().filter(|t| own != 0 || bone(t.0) == 0).collect();
            let mates = (0..whole.len()).any(|j| after(k, j) && bone(j as u32) == own);
            let mate = |j: u32| after(k, j as usize) && if mates { bone(j) == own } else { bone(j) == 0 };
            let set = BELONG.iter().find(|b| b.0 == names[k]).and_then(|b| names.iter().position(|n| n == b.1)).filter(|&j| after(k, j)).map(|j| j as u32);
            let set = set.or_else(|| SITS.iter().filter(|_| stock).find(|b| b.0.contains(&plain[k].as_str())).and_then(|b| beside(b.1, k)));
            host[k] = set.or_else(|| on.iter().find(|t| mates && bone(t.0) == own).or_else(|| on.first().filter(|_| !mates)).map(|t| t.0)).or_else(|| nearest(middle[i], &mate));
            // what it holds on to besides
            for (j, c) in on.iter().filter(|t| Some(t.0) != host[k]).take(3) {
                if *c * 4 < on[0].1 {
                    break;
                }
                let j = *j as usize;
                let at = near(&meshes[i], &meshes[whole[j]]);
                fixes.push(Fix::Pin { a: names[k].clone(), b: names[j].clone(), at, strength: 9_000.0, bridge: 0.1 });
            }
        }
        let mut pieces: Vec<Piece> = whole
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let f = &model.shapes[stood[i].shape as usize].finish;
                let role = host[k].map_or_else(|| Role::Lump("frames".into(), true), |h| Role::Rides(names[h as usize].clone()));
                Piece { name: names[k].clone(), mesh: Mesh::default(), finish: metal(f.kind).0, sheet: 0.0, mass: kg[k], stage: 5, role, cage: None }
            })
            .collect();
        for (i, m) in meshes.iter().enumerate() {
            pieces[of[i] as usize].mesh.add(m);
        }
        let from: Vec<Option<u32>> = (0..whole.len()).map(|k| FROM.iter().filter(|_| stock).find(|f| f.0 == plain[k]).and_then(|f| beside(f.1, k)).or(host[k])).collect();
        let (lo, hi) = bounds.iter().fold((f32::MAX, f32::MIN), |(a, b), s| (a.min(s.0.z), b.max(s.1.z)));
        let along = (lo + hi) * 0.5;
        let away = (0..whole.len()).map(|k| from[k].map_or(Vec3::ZERO, |h| clear(stock, along, &names[k], &size(&pieces[k].mesh), &size(&pieces[h as usize].mesh)))).collect();
        Self { pieces, fixes, of, host, from, away, stood }
    }

    /// Where each piece stands when it and those it sits on have gone this far of their way.
    #[must_use]
    pub fn places(&self, gone: impl Fn(usize) -> f32) -> Vec<Vec3> {
        (0..self.pieces.len())
            .map(|k| {
                let (mut p, mut at) = (Vec3::ZERO, Some(k as u32));
                while let Some(j) = at {
                    p += self.away[j as usize] * gone(j as usize);
                    at = self.from[j as usize];
                }
                p
            })
            .collect()
    }

    /// How far each piece has gone when `t` of the whole job is done, taken off in `order`; each
    /// is on its way for `slow` of the job.
    #[must_use]
    pub fn at_time(&self, order: &[u32], t: f32, slow: f32) -> Vec<f32> {
        let mut out = vec![0.0; self.pieces.len()];
        for (n, &k) in order.iter().enumerate() {
            let from = n as f32 / order.len().max(1) as f32 * (1.0 - slow);
            out[k as usize] = ease(from, from + slow, t);
        }
        out
    }

    /// The model with every piece moved.
    #[must_use]
    pub fn drawn(&self, model: &Model, moved: &[Vec3]) -> Model {
        let mut m = Model { shapes: model.shapes.clone(), ..Model::default() };
        m.placed = self.stood.iter().zip(&self.of).map(|(p, k)| Placed { at: Affine3A::from_translation(moved[*k as usize]) * p.at, ..*p }).collect();
        m
    }
}

/// Where two meshes come closest, about.
fn near(a: &Mesh, b: &Mesh) -> Vec3 {
    let (lo, hi) = size(b);
    let step = (a.points.len() / 400).max(1);
    *a.points.iter().step_by(step).min_by(|p, q| p.distance_squared(p.clamp(lo, hi)).total_cmp(&q.distance_squared(q.clamp(lo, hi)))).unwrap_or(&Vec3::ZERO)
}

/// Names no two pieces share: the bone where it tells more, the side, then a number from the front.
fn names(model: &Model, whole: &[usize], middle: &[Vec3], called: &dyn Fn(usize) -> String) -> Vec<String> {
    let first: Vec<(String, i8)> = whole
        .iter()
        .map(|&i| {
            let p = model.placed[i];
            let (own, bone) = (&called(i), &model.bones[p.bone as usize]);
            let side = i8::from(own.ends_with(" left")) - i8::from(own.ends_with(" right"));
            let (own, on) = (bare(own), bare(bone));
            (if p.bone == 0 || own.starts_with(&on) || own.ends_with(&format!(" {on}")) { own } else if on.ends_with(&own) { on } else { format!("{on} {own}") }, side)
        })
        .collect();
    let mut groups: HashMap<&str, Vec<usize>> = HashMap::new();
    first.iter().enumerate().for_each(|(k, f)| groups.entry(&f.0).or_default().push(k));
    let mut out = vec![String::new(); whole.len()];
    for (name, mut all) in groups {
        let x = |k: usize| middle[whole[k]].x;
        let paired = all.iter().all(|&k| first[k].1 != 0) || (all.len() > 1 && all.iter().all(|&k| x(k).abs() > 0.05) && 2 * all.iter().filter(|&&k| x(k) > 0.0).count() == all.len());
        all.sort_by(|&a, &b| { let (a, b) = (middle[whole[a]], middle[whole[b]]); b.z.total_cmp(&a.z).then(b.y.total_cmp(&a.y)).then(b.x.total_cmp(&a.x)) });
        let sides: Vec<(&str, Vec<usize>)> = if paired {
            let left = |k: usize| if first[k].1 == 0 { x(k) > 0.0 } else { first[k].1 > 0 };
            let (l, r) = all.into_iter().partition(|&k| left(k));
            vec![(" left", l), (" right", r)]
        } else {
            vec![("", all)]
        };
        for (side, all) in sides {
            for (n, &k) in all.iter().enumerate() {
                out[k] = if all.len() == 1 { format!("{name}{side}") } else { format!("{name} {}{side}", n + 1) };
            }
        }
    }
    out
}

/// The way out of its host's box, the shortest that suits it.
fn clear(stock: bool, middle: f32, name: &str, own: &(Vec3, Vec3), on: &(Vec3, Vec3)) -> Vec3 {
    let (c, h) = ((own.0 + own.1) * 0.5, (own.1 - own.0) * 0.5);
    let (oc, oh) = ((on.0 + on.1) * 0.5, (on.1 - on.0) * 0.5);
    let d = c - oc;
    let plain = bare(name);
    let side = Vec3::X * if c.x < 0.0 { -1.0 } else { 1.0 };
    let set = STOCK_WAYS.iter().filter(|_| stock).chain(WAYS).find(|w| w.0.iter().any(|w| name == *w || plain == *w || plain.ends_with(&format!(" {w}"))));
    let (axis, more) = match set.map(|w| (w.1, w.2)) {
        Some((Out::To(a), more)) => (a, more),
        Some((Out::End, more)) => (Vec3::Z * if c.z < middle { -1.0 } else { 1.0 }, more),
        Some((Out::Side, more)) if c.x.abs() > 0.05 => (side, more),
        Some((Out::In, more)) => (-side, more),
        // through the nearest face, and never under the rails
        _ => {
            let want = |a: Vec3| (oh + h).dot(a.abs()) - d.dot(a);
            ([side, Vec3::Y, Vec3::Z * if d.z < 0.0 { -1.0 } else { 1.0 }].into_iter().min_by(|a, b| want(*a).total_cmp(&want(*b))).unwrap_or(Vec3::Y), 0.0)
        }
    };
    let gap = more + 0.10 + 0.35 * h.dot(axis.abs()).min(0.8) + 0.10 * h.max_element().min(1.5);
    axis * ((oh + h).dot(axis.abs()) - d.dot(axis) + gap).clamp(gap, 7.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::EngineSpec;
    use foreplay_crumple::strip::{Job, Place, Stuck};

    #[test]
    fn the_engine_comes_apart_and_goes_back_together() {
        let e = EngineSpec::moire();
        let m = e.opened();
        let a = Apart::new("moire", &m, &e.pose(0.0, 0.0));
        let unknown: Vec<&str> = a.pieces.iter().filter(|p| Strip::known("moire", &p.name).is_none()).map(|p| p.name.as_str()).collect();
        assert!(unknown.is_empty(), "not in the parts book: {unknown:?}");
        assert_eq!(a.host.iter().filter(|h| h.is_none()).count(), 1, "all hangs on one frame");
        let tons = a.pieces.iter().map(|p| p.mass).sum::<f32>() / 1000.0;
        assert!((35.0..80.0).contains(&tons), "{tons} t");

        let s = Strip::new("moire", &a.pieces, &a.fixes);
        let part = |n: &str| s.find(n).unwrap_or_else(|| panic!("no {n}"));
        let turn = |n: &str| s.order.iter().position(|&i| i == part(n)).expect("in the order");
        for (first, then) in [
            ("main rod left", "coupling rod left"),
            ("coupling rod left", "driver crank pin 1 left"),
            ("cab roof", "cab side left"),
            ("chimney", "boiler"),
            ("smokebox door", "smokebox"),
            ("boiler", "main frame left"),
            ("driver tyre 1 left", "driver wheel 1 left"),
        ] {
            assert!(turn(first) < turn(then), "{first} comes off after {then}");
        }
        let names = |l: &[u32]| l.iter().map(|&k| s.cards[k as usize].name.as_str()).collect::<Vec<_>>().join(", ");
        let mut job = Job::new(&s);
        for &i in &s.order {
            if let Err(Stuck::First(l)) = job.take(i) {
                panic!("{} will not come off before {}", s.cards[i as usize].name, names(&l));
            }
        }
        assert!(job.place.iter().all(|p| *p == Place::Off));
        for &i in s.order.iter().rev() {
            if let Err(Stuck::First(l)) = job.refit(i) {
                panic!("{} will not go back on before {}", s.cards[i as usize].name, names(&l));
            }
        }
        assert!(job.place.iter().all(|p| *p == Place::Car));
        // put back, nothing has moved
        assert!(a.places(|_| 0.0).iter().all(|p| *p == Vec3::ZERO));
    }

    #[test]
    fn tender_and_van_come_apart_and_go_back_together() {
        for (m, pose, tons) in [(crate::tender::build("DAMASK"), crate::tender::pose(0.0, [0.0; 2]), 14.0..34.0), (crate::rooms::van("1"), crate::carriage::pose(0.0, [0.0; 2]), 18.0..50.0)] {
            // half a minute optimised, many without
            if cfg!(debug_assertions) && tons.start > 14.0 {
                continue;
            }
            let a = Apart::new("damask", &m, &pose);
            let unknown: Vec<&str> = a.pieces.iter().filter(|p| Strip::known("damask", &p.name).is_none()).map(|p| p.name.as_str()).collect();
            assert!(unknown.is_empty(), "not in the parts book: {unknown:?}");
            assert_eq!(a.host.iter().filter(|h| h.is_none()).count(), 1, "all hangs on one frame");
            let t = a.pieces.iter().map(|p| p.mass).sum::<f32>() / 1000.0;
            assert!(tons.contains(&t), "{t} t");
            let s = Strip::new("damask", &a.pieces, &a.fixes);
            let mut job = Job::new(&s);
            assert!(s.order.iter().all(|&i| job.take(i).is_ok()), "all comes off in order");
            assert!(s.order.iter().rev().all(|&i| job.refit(i).is_ok()), "and goes back on");
        }
    }
}
