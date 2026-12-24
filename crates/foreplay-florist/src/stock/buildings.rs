// SPDX-License-Identifier: MPL-2.0
//! Whole houses from Homestead, and Polymour's town houses and landmarks.

use super::{Stock, card, chance, levels, mix, painted, shade, thin};
use bevy_math::{Mat3, Vec3};
use foreplay_bouquet::{Ask, Draw, Family, Grown, Habits, Lod, OnLine, Part, Seat, Setting, Shelf, Skin, Turn, grain};
use foreplay_homestead::dress::{DressOptions, dress};
use foreplay_homestead::look::Look;
use foreplay_homestead::plan::{HouseBrief, HouseForm, house};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::landmark_set::landmarks;
use foreplay_polyamour::sf_victorian::{RowHouseSpec, RowStyle, row_house};
use std::collections::BTreeMap;

pub fn put(shelf: &mut Shelf) {
    shelf.add(home("family", "Family house", "colonial two storey suburb", HouseForm::Colonial));
    shelf.add(home("ranch", "Long low house", "ranch bungalow suburb", HouseForm::Ranch));
    shelf.add(home("victorian", "House with a tower", "victorian queen anne old porch", HouseForm::Victorian));
    shelf.add(home("shop", "Brick shop", "store main street town", HouseForm::Shop));
    shelf.add(row());
    for l in landmarks() {
        shelf.add(Stock {
            card: card(format!("landmark.{}", l.id), l.name, Family::Buildings, format!("landmark famous {} {}", l.place, l.style)),
            settings: vec![
                Setting::dial("size", "Size", "1 is its real size", [0.02, 3.0], 1.0, "×").front(),
                Setting::colour("wall", "Wall colour", "any colour for the walls"),
                Setting::colour("roof", "Roof colour", "any colour for the roof"),
                Setting::switch("rooms", "Rooms inside", "build what is inside too; large ones take a while", false),
            ],
            habits: Box::new(|s, of| Habits {
                draws: &[Draw::Spot, Draw::Line, Draw::Area],
                spacing: 90.0 * s.number(of, "size"),
                ..built()
            }),
            grow: Box::new(move |ask, of| {
                let m = if ask.settings.on(of, "rooms") && !ask.draft { l.build() } else { l.build_far() }?;
                let place = l.place;
                from_model(&m, ask.settings.number(of, "size"), &|stuff, tint| stone(stuff, tint, place))
            }),
        });
    }
}

fn built() -> Habits {
    Habits {
        draws: &[Draw::Line, Draw::Spot, Draw::Area],
        on_line: OnLine::Row,
        slope: [0.0, 24.0],
        size: [1.0, 1.0],
        turn: Turn::ToWay,
        clump: 0.0,
        variants: 1,
        rank: 800,
        levels: true,
        ..Habits::default()
    }
}

const WIDTHS: &str = "how wide the house is";

fn home(id: &str, name: &str, words: &str, form: HouseForm) -> Stock {
    let usual = HouseBrief::new(form);
    let (w, d) = (usual.width as f32, usual.depth as f32);
    let shop = form == HouseForm::Shop;
    let mut settings = vec![
        Setting::colour("wall", "Wall colour", "any colour for the walls"),
        Setting::colour("roof", "Roof colour", "any colour for the roof"),
        Setting::dial("width", "Width", WIDTHS, [(w * 0.75).round(), (w * 1.35).round()], w, "m").front(),
        Setting::dial("depth", "Depth", "how far back the house goes", [(d * 0.8).round(), (d * 1.35).round()], d, "m").front(),
        Setting::colour("trim", "Window colour", "any colour for frames, doors and rails"),
        Setting::dial("age", "Age", "from new to weathered", [0.0, 1.0], 0.35, ""),
    ];
    if !shop && !form.is_old() {
        settings.push(Setting::count("garage", "Garage", "how many cars fit", [0, 3], 2).front());
    }
    settings.push(Setting::switch("furniture", "Furniture", "furnish the rooms", false));
    Stock {
        card: card(format!("house.{id}"), name, Family::Buildings, format!("home house {words}")),
        settings,
        habits: Box::new(move |s, of| Habits {
            spacing: s.number(of, "width") + if shop { 0.0 } else { 9.0 + if form.is_old() { 0.0 } else { 3.2 * s.number(of, "garage") } },
            variants: 4,
            ..built()
        }),
        grow: Box::new(move |ask, of| {
            let n = |k| ask.settings.number(of, k);
            let brief = HouseBrief {
                width: n("width").into(),
                depth: n("depth").into(),
                garage: if shop || form.is_old() { 0 } else { n("garage") as u32 },
                mirror: ask.seed & 1 == 1 && !shop,
                furnished: ask.settings.on(of, "furniture") && !ask.draft,
                seed: ask.seed >> 1,
                ..HouseBrief::new(form)
            };
            let b = house(&brief);
            let m = dress(&b, &DressOptions { structure: false, furniture: brief.furnished, yard: false, plants: false, grass: 0.0, age: n("age") });
            let (lo, hi, _) = b.extent();
            let mid = Vec3::new((lo[0] + hi[0]) as f32 * 0.5, (lo[1] + hi[1]) as f32 * 0.5, 0.0);
            let mut heaps: BTreeMap<(u32, &str), Lod> = BTreeMap::new();
            let mut known = vec![(u32::MAX, 0); m.positions.len()];
            for (t, &p) in m.triangles.iter().zip(&m.piece_of) {
                let piece = &m.pieces[p as usize];
                let Some((grain, dye, colour)) = finish(piece.look, piece.color.to_array(), piece.seed) else { continue };
                let l = heaps.entry((grain, dye)).or_default();
                for &i in t {
                    let k = &mut known[i as usize];
                    if k.0 != p {
                        *k = (p, l.vertices.len() as u32);
                        // Z up to Y up; its front looked to -Y and now looks to +Z
                        let up = |v: Vec3| Vec3::new(v.x, v.z, -v.y);
                        let q = up(m.positions[i as usize] - mid);
                        l.vertices.push(painted(q, up(m.normals[i as usize]), colour));
                    }
                    l.indices.push(k.1);
                }
            }
            let parts = heaps
                .into_iter()
                .map(|((g, dye), l)| {
                    // a brick front has millions of rounded corners; close up two centimetres are enough
                    let l = if l.indices.len() > 1_200_000 { thin(&l, 0.02, true) } else { l };
                    Part::once(levels(l, 0.035, 6, true), paint(g, dye))
                })
                .collect();
            Ok(outlined(parts, 1.0))
        }),
    }
}

fn paint(g: u32, dye: &str) -> Skin {
    let dye = match dye {
        "wall" => "wall",
        "roof" => "roof",
        "trim" => "trim",
        _ => "",
    };
    let rough = match g {
        grain::GLASS => 0.08,
        grain::METAL => 0.4,
        grain::TILE => 0.8,
        _ => 0.85,
    };
    Skin { rough, ..Skin::new(Skin::PAINT, g).dyed(dye) }
}

/// Grain, dye and colour of the finishes of a house. None for what nobody can see.
fn finish(look: Look, c: [f32; 3], seed: u32) -> Option<(u32, &'static str, [f32; 3])> {
    let vary = |c: [f32; 3], by: f32| shade(c, 1.0 - by + 2.0 * by * chance(seed, 1));
    let or = |d: [f32; 3]| if c.iter().sum::<f32>() > 0.02 { c } else { d };
    Some(match look {
        Look::Insulation | Look::Osb | Look::Ground | Look::Soil | Look::Lawn => return None,
        Look::Glass | Look::Mirror | Look::Screen => (grain::GLASS, "", [0.05, 0.06, 0.07]),
        Look::Brick => (grain::STONE, "wall", vary(or([0.30, 0.105, 0.065]), 0.25)),
        Look::Siding => (grain::PLASTER, "wall", vary(or([0.55, 0.54, 0.50]), 0.05)),
        Look::Shingle | Look::Slate => (grain::TILE, "roof", vary(or([0.10, 0.095, 0.09]), 0.22)),
        Look::Paint | Look::Plastic | Look::Porcelain => (grain::PLAIN, "trim", or([0.7, 0.69, 0.65])),
        Look::Wood | Look::Varnish | Look::Floorboard => (grain::WOOD, "", vary(or([0.25, 0.15, 0.08]), 0.12)),
        Look::Steel | Look::Chrome => (grain::METAL, "", or([0.45, 0.45, 0.46])),
        Look::Brass => (grain::METAL, "", [0.45, 0.30, 0.11]),
        Look::BlackMetal => (grain::METAL, "", [0.02, 0.02, 0.022]),
        Look::Concrete => (grain::STONE, "", or([0.42, 0.40, 0.37])),
        Look::Stone | Look::Tile => (grain::STONE, "", vary(or([0.36, 0.34, 0.30]), 0.15)),
        Look::Asphalt => (grain::ASPHALT, "", [0.055, 0.055, 0.058]),
        Look::Leaf => (grain::LEAF, "", vary(or([0.045, 0.095, 0.022]), 0.3)),
        Look::Carpet | Look::Fabric | Look::Leather => (grain::CLOTH, "", or([0.3, 0.27, 0.22])),
        _ => (grain::PLAIN, "", or([0.5, 0.48, 0.44])),
    })
}

const STYLES: &[(&str, &str)] = &[("queen_anne", "Gable"), ("tower", "Corner tower"), ("italianate", "Flat top"), ("stick", "Square bays")];

/// Painted ladies: rows along a street.
fn row() -> Stock {
    Stock {
        card: card("house.row", "Painted town house", Family::Buildings, "home row victorian san francisco street city"),
        settings: vec![
            Setting::choice("style", "Style", "the shape of the front", STYLES, "queen_anne").front(),
            Setting::colour("wall", "Wall colour", "any colour for the walls"),
            Setting::colour("trim", "Trim colour", "any colour for the ornaments"),
            Setting::colour("roof", "Roof colour", "any colour for the roof"),
            Setting::count("storeys", "Floors", "how many floors", [2, 3], 2).front(),
            Setting::switch("garage", "Garage", "a garage under the house", false),
            Setting::switch("shop", "Shop", "a shop on the ground floor", false),
        ],
        habits: Box::new(|_, _| Habits { spacing: 7.7, variants: 6, ..built() }),
        grow: Box::new(|ask: &Ask<'_>, of| {
            let style = match ask.settings.choice(of, "style").as_str() {
                "tower" => RowStyle::QueenAnneTower,
                "italianate" => RowStyle::Italianate,
                "stick" => RowStyle::Stick,
                _ => RowStyle::QueenAnne,
            };
            let mut spec = if ask.settings.on(of, "shop") { RowHouseSpec::over_shop(style, ask.seed % 9973) } else { RowHouseSpec::new(style, ask.seed % 9973) };
            spec.storeys = ask.settings.number(of, "storeys") as u32;
            spec.garage = ask.settings.on(of, "garage") && !spec.shop;
            spec.mirror = ask.seed >> 7 & 1 == 1;
            let mut m = row_house(&spec).map_err(|e| e.to_string())?;
            m.never_flat("row", 1890);
            let k = (ask.seed % LADY.len() as u64) as usize;
            from_model(&m, 1.0, &|stuff, tint| lady(stuff, tint, k))
        }),
    }
}

/// Body, accent and shingles of each scheme.
const LADY: [[[f32; 3]; 3]; 8] = [
    [[0.70, 0.68, 0.62], [0.10, 0.12, 0.10], [0.60, 0.58, 0.52]],
    [[0.36, 0.48, 0.30], [0.08, 0.16, 0.08], [0.62, 0.55, 0.30]],
    [[0.24, 0.40, 0.62], [0.04, 0.07, 0.17], [0.56, 0.60, 0.70]],
    [[0.82, 0.47, 0.55], [0.30, 0.06, 0.12], [0.62, 0.26, 0.36]],
    [[0.80, 0.68, 0.34], [0.30, 0.13, 0.05], [0.42, 0.56, 0.38]],
    [[0.45, 0.33, 0.58], [0.14, 0.06, 0.20], [0.62, 0.50, 0.70]],
    [[0.26, 0.50, 0.52], [0.04, 0.14, 0.15], [0.70, 0.52, 0.30]],
    [[0.62, 0.30, 0.24], [0.08, 0.12, 0.10], [0.80, 0.66, 0.40]],
];

type Finish = (u32, &'static str, [f32; 3]);

fn lady(stuff: Stuff, tint: f32, k: usize) -> Finish {
    let [body, accent, shingle] = LADY[k];
    match stuff {
        Stuff::PaintedWood => match (tint + 0.1).floor() as i32 % 8 {
            0 => (grain::PLASTER, "wall", body),
            1 => (grain::PLAIN, "trim", [0.84, 0.80, 0.68]),
            2 => (grain::PLAIN, "trim", accent),
            3 => (grain::TILE, "wall", shingle),
            4 => (grain::PLAIN, "trim", shade(accent, 0.8)),
            5 => (grain::PLASTER, "wall", mix(body, [0.55, 0.52, 0.46], 0.5)),
            6 => (grain::PLAIN, "", [0.13; 3]),
            _ => (grain::PLASTER, "wall", shade(body, 0.78)),
        },
        Stuff::Timber => (grain::TILE, "roof", [0.12, 0.112, 0.105]),
        s => stone(s, tint, ""),
    }
}

/// The natural colours of what landmarks are built of.
fn stone(stuff: Stuff, tint: f32, place: &str) -> Finish {
    let south = ["Fes", "Marrakech", "Morocco", "Istanbul", "Isfahan"].iter().any(|p| place.contains(p));
    let w = "wall";
    match stuff {
        Stuff::Marble => (grain::STONE, w, [0.68, 0.66, 0.62]),
        Stuff::Limestone => (grain::STONE, w, [0.50, 0.44, 0.34]),
        Stuff::Travertine => (grain::STONE, w, [0.54, 0.46, 0.34]),
        Stuff::Sandstone => (grain::STONE, w, [0.48, 0.33, 0.19]),
        Stuff::Granite => (grain::STONE, w, [0.33, 0.32, 0.31]),
        Stuff::Concrete => (grain::STONE, w, [0.42, 0.40, 0.37]),
        Stuff::Brick => (grain::STONE, w, [0.31, 0.12, 0.075]),
        Stuff::Mortar => (grain::STONE, "", [0.40, 0.37, 0.32]),
        Stuff::Stucco | Stuff::Plaster if south => (grain::PLASTER, w, match (tint + 0.5) as i32 { 1 => [0.70, 0.60, 0.45], 2 => [0.62, 0.35, 0.25], _ => [0.72, 0.69, 0.62] }),
        Stuff::Stucco | Stuff::Plaster => (grain::PLASTER, w, [0.64, 0.58, 0.47]),
        Stuff::Adobe | Stuff::Earth => (grain::EARTH, w, [0.44, 0.26, 0.16]),
        Stuff::Terracotta if south => (grain::TILE, "roof", [0.07, 0.26, 0.13]),
        Stuff::Terracotta => (grain::TILE, "roof", [0.42, 0.17, 0.09]),
        Stuff::Slate => (grain::TILE, "roof", [0.11, 0.12, 0.14]),
        Stuff::Lead | Stuff::Zinc => (grain::METAL, "roof", [0.27, 0.29, 0.31]),
        Stuff::Verdigris => (grain::METAL, "roof", [0.20, 0.40, 0.32]),
        Stuff::Thatch => (grain::THATCH, "roof", [0.36, 0.27, 0.14]),
        Stuff::GlazedTile => (grain::PLAIN, "roof", [[0.035, 0.24, 0.30], [0.05, 0.13, 0.36], [0.06, 0.33, 0.36], [0.05, 0.26, 0.13]][(tint.abs() * 3.0) as usize % 4]),
        Stuff::Timber => (grain::WOOD, "", [0.22, 0.13, 0.07]),
        Stuff::Bark => (grain::BARK, "", [0.16, 0.11, 0.075]),
        Stuff::PaintedWood => (grain::PLAIN, "", [0.60, 0.58, 0.53]),
        Stuff::Glass | Stuff::Water => (grain::GLASS, "", [0.05, 0.065, 0.075]),
        Stuff::StainedGlass => (grain::GLASS, "", [[0.30, 0.03, 0.04], [0.04, 0.08, 0.34], [0.36, 0.22, 0.03]][(tint.abs() * 3.0) as usize % 3]),
        Stuff::CastIron | Stuff::WroughtIron => (grain::METAL, "", [0.045, 0.042, 0.04]),
        Stuff::PaintedSteel if place.contains("San Francisco") => (grain::METAL, w, [0.52, 0.10, 0.035]),
        Stuff::PaintedSteel => (grain::METAL, w, [0.155, 0.105, 0.070]),
        Stuff::Steel | Stuff::Stainless | Stuff::Aluminium | Stuff::Titanium => (grain::METAL, w, [0.50, 0.51, 0.52]),
        Stuff::Bronze => (grain::METAL, "", [0.24, 0.15, 0.07]),
        Stuff::Gilt => (grain::METAL, "roof", [0.80, 0.52, 0.14]),
        Stuff::Paving => (grain::STONE, "", [0.36, 0.34, 0.31]),
        Stuff::Dark => (grain::PLAIN, "", [0.012; 3]),
        Stuff::Cloth => (grain::CLOTH, w, [[0.42, 0.10, 0.06], [0.55, 0.47, 0.33], [0.08, 0.075, 0.07]][(tint.abs() + 0.5) as usize % 3]),
        Stuff::Rope => (grain::CLOTH, "", [0.38, 0.29, 0.17]),
        Stuff::Leaf => (grain::LEAF, "", mix([0.05, 0.11, 0.02], [0.16, 0.16, 0.03], tint.clamp(0.0, 1.0))),
    }
}

fn from_model(m: &BuildingModel, size: f32, finish: &dyn Fn(Stuff, f32) -> Finish) -> Result<Grown, String> {
    let (lo, hi) = m.bounds().ok_or("There is nothing in it")?;
    // its middle over its foot, its floor on the ground
    let mid = Vec3::new((lo.x + hi.x) as f32 * 0.5, 0.0, (lo.z + hi.z) as f32 * 0.5);
    let mut uses: BTreeMap<(u32, i32), Vec<Seat>> = BTreeMap::new();
    for p in &m.pieces {
        let mut s = p.m;
        for (r, c) in s.iter_mut().zip(mid.to_array()) {
            r[3] -= c;
            r.iter_mut().for_each(|x| *x *= size);
        }
        uses.entry((p.shape, (p.tint * 16.0).round() as i32)).or_default().push(Seat { m: s, seed: p.seed, tint: (chance(p.seed, 2) - 0.5) * 0.16 });
    }
    let mut parts = Vec::new();
    // what is used once goes together by finish, so there is less to draw
    let mut heaps: BTreeMap<(u32, &str), Vec<Lod>> = BTreeMap::new();
    for ((shape, tint), seats) in uses {
        let s = &m.shapes[shape as usize];
        let (g, dye, colour) = finish(s.stuff, tint as f32 / 16.0);
        let corners = |l: &foreplay_polyamour::building_pieces::PieceLod| Lod {
            // worn edges are lighter
            vertices: l.mesh.vertices.iter().map(|v| painted(v.pos.into(), v.normal.into(), shade(colour, 1.0 + 0.22 * v.edge.clamp(0.0, 1.0)))).collect(),
            indices: l.mesh.indices.clone(),
        };
        if seats.len() * s.lods.first().map_or(0, |l| l.mesh.indices.len()) > 60_000 || seats.len() > 6 {
            parts.push(Part { lods: s.lods.iter().map(corners).collect(), skin: paint(g, dye), two_sided: false, seats });
            continue;
        }
        let heap = heaps.entry((g, dye)).or_insert_with(|| vec![Lod::default(); 3]);
        for (k, l) in heap.iter_mut().enumerate() {
            let Some(from) = s.lods.get(k).or(s.lods.last()) else { continue };
            let from = corners(from);
            for seat in &seats {
                let turn = Mat3::from_cols_array_2d(&[0, 1, 2].map(|c| [0, 1, 2].map(|r| seat.m[r][c])));
                let by = Vec3::from_array(seat.m.map(|r| r[3]));
                let normal = turn.inverse().transpose();
                let first = l.vertices.len() as u32;
                l.vertices.extend(from.vertices.iter().map(|v| {
                    let c = shade([v.uv[0], v.uv[1], v.aux], 1.0 + seat.tint);
                    painted(turn * Vec3::from(v.pos) + by, (normal * Vec3::from(v.normal)).normalize_or(Vec3::Y), c)
                }));
                l.indices.extend(from.indices.iter().map(|i| i + first));
            }
        }
    }
    for ((g, dye), mut lods) in heaps {
        lods.dedup_by(|a, b| a.indices.len() == b.indices.len());
        // and one more, for when it is far away
        if let Some(last) = lods.last() {
            let far = super::thin(last, 0.25 * size, true);
            if far.indices.len() * 2 < last.indices.len() {
                lods.push(far);
            }
        }
        parts.push(Part::once(lods, paint(g, dye)));
    }
    Ok(outlined(parts, size))
}

/// Measures the ground a building covers from everything in its lowest metres.
fn outlined(parts: Vec<Part>, size: f32) -> Grown {
    let low = (2.5 * size).max(0.4);
    let mut at = Vec::new();
    for p in &parts {
        let Some(l) = p.lods.last() else { continue };
        for s in &p.seats {
            for v in &l.vertices {
                let q = Vec3::from(v.pos).extend(1.0);
                let q = Vec3::from_array(s.m.map(|r| q.dot(r.into())));
                if q.y < low {
                    at.push(q);
                }
            }
        }
    }
    let half = at.iter().map(|p| p.x.abs().max(p.z.abs())).fold(0.5, f32::max);
    let cell = (half / 24.0).max(0.25);
    let n = (2.0 * half / cell) as usize + 5;
    let from = -((n - 1) as f32) * cell * 0.5;
    let far = 1.0e6f32;
    let mut v = vec![far; n * n];
    for p in &at {
        let c = |x: f32| (((x - from) / cell).round() as usize).min(n - 1);
        v[c(p.z) * n + c(p.x)] = 0.0;
    }
    // fill between the outer walls, seen along both axes
    let covered = v.clone();
    let on = |x: usize, z: usize| covered[z * n + x] == 0.0;
    let rows: Vec<Option<(usize, usize)>> = (0..n).map(|z| Some(((0..n).find(|x| on(*x, z))?, (0..n).rfind(|x| on(*x, z))?))).collect();
    let cols: Vec<Option<(usize, usize)>> = (0..n).map(|x| Some(((0..n).find(|z| on(x, *z))?, (0..n).rfind(|z| on(x, *z))?))).collect();
    let mut inside = vec![false; n * n];
    for z in 0..n {
        for x in 0..n {
            let a = rows[z].is_some_and(|(a, b)| (a..=b).contains(&x));
            let b = cols[x].is_some_and(|(a, b)| (a..=b).contains(&z));
            inside[z * n + x] = a && b;
        }
    }
    let to = |want: bool| {
        let mut d: Vec<f32> = inside.iter().map(|i| if *i == want { 0.0 } else { far }).collect();
        // the grid is small: sweep until nothing changes
        for _ in 0..3 {
            for i in 0..n * n {
                for i in [i, n * n - 1 - i] {
                    let (x, z) = (i % n, i / n);
                    for (dx, dz) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                        let (a, b) = (x as i32 + dx, z as i32 + dz);
                        if a >= 0 && b >= 0 && (a as usize) < n && (b as usize) < n {
                            let w = cell * ((dx * dx + dz * dz) as f32).sqrt();
                            d[i] = d[i].min(d[b as usize * n + a as usize] + w);
                        }
                    }
                }
            }
        }
        d
    };
    let v = to(true).iter().zip(to(false)).map(|(o, i)| o - i.min(far * 0.5)).collect();
    let foot = at.iter().map(|p| p.x.hypot(p.z)).fold(0.5, f32::max);
    let mut g = Grown::of(parts, foot);
    g.foot_grid = Some(std::sync::Arc::new(foreplay_bouquet::FootGrid { width: n, depth: n, origin_xz: [from; 2], cell, v }));
    g
}
