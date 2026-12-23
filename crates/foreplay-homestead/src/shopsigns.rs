// SPDX-License-Identifier: MPL-2.0
//! What a sign painter of the 1890s left on a shop: the board over the front, gilding on the
//! window glass, a sign that hangs over the pavement and faded lettering on the brick side. Every
//! shop had its own man, so lettering, colours and layout differ from door to door.

use crate::craft::{curve, sweep};
use crate::dress::HALF;
use crate::look::Look;
use crate::mainstreet::{Trade, family, sides, trade};
use crate::masonry::PROUD;
use crate::mesh::{HouseMesh, Mural, P, Pen};
use bevy_math::{DVec2, Quat, Vec3};
use foreplay_hometown::model::*;
use foreplay_hometown::parts::Owner;
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::signwriting::{self, Brush, Lettering};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

type C = [f32; 3];
const GILT: C = [0.80, 0.56, 0.22];
const BLACK: C = [0.018, 0.016, 0.015];
const CREAM: C = [0.70, 0.62, 0.44];

/// One painter's way with a board.
struct Style {
    main: Lettering,
    small: Lettering,
    ground: C,
    face: (Look, C),
    outline: Option<C>,
    shade: Option<C>,
    /// Letters sawn from wood and screwed on.
    carved: bool,
    frame: (Look, C),
}

fn style(b: &Building) -> Style {
    let paint = |c: C| (Look::Paint, c);
    let gold = (Look::Brass, GILT);
    let s = |main, small, ground, face, outline, shade, carved, frame| Style {
        main,
        small,
        ground,
        face,
        outline,
        shade,
        carved,
        frame,
    };
    match b.seed % 7 {
        0 => s(
            Lettering::Tuscan,
            Lettering::Script,
            [0.150, 0.026, 0.020],
            gold,
            Some(BLACK),
            Some([0.055, 0.010, 0.010]),
            false,
            gold,
        ),
        1 => s(
            Lettering::Roman,
            Lettering::Script,
            BLACK,
            gold,
            None,
            Some([0.330, 0.045, 0.030]),
            false,
            gold,
        ),
        2 => s(
            Lettering::Egyptian,
            Lettering::Condensed,
            [0.030, 0.062, 0.120],
            paint(CREAM),
            None,
            None,
            true,
            paint([0.52, 0.45, 0.30]),
        ),
        3 => s(
            Lettering::FatFace,
            Lettering::Script,
            [0.66, 0.58, 0.41],
            paint([0.255, 0.030, 0.026]),
            None,
            Some(BLACK),
            false,
            paint([0.200, 0.030, 0.026]),
        ),
        4 => s(
            Lettering::Condensed,
            Lettering::Roman,
            [0.520, 0.300, 0.060],
            paint(BLACK),
            Some([0.66, 0.56, 0.36]),
            Some([0.260, 0.055, 0.025]),
            false,
            paint(BLACK),
        ),
        5 => s(
            Lettering::Fancy,
            Lettering::Roman,
            [0.034, 0.090, 0.058],
            paint(CREAM),
            Some([0.400, 0.075, 0.035]),
            Some(BLACK),
            false,
            gold,
        ),
        _ => s(
            Lettering::Latin,
            Lettering::Script,
            [0.300, 0.370, 0.360],
            paint([0.030, 0.045, 0.115]),
            Some(CREAM),
            None,
            false,
            paint([0.030, 0.045, 0.115]),
        ),
    }
}

/// Puts a flat mesh that faces +Z on a wall that faces -Y: its X stays, its Y goes up.
fn put(p: &mut Pen, m: &PieceMesh, look: (Look, C), at: P, y: f32) {
    if m.indices.is_empty() {
        return;
    }
    let piece = p.begin(look.0, look.1);
    let first = p.mesh.positions.len() as u32;
    for v in &m.vertices {
        let [a, h, d] = v.pos;
        let q = Vec3::new(at[0] + a, y - d, at[1] + h);
        let n = Vec3::new(v.normal[0], -v.normal[2], v.normal[1]);
        p.vertex(q, n, q);
    }
    for t in m.indices.chunks_exact(3) {
        p.tri_of_solid(piece, [first + t[0], first + t[1], first + t[2]]);
    }
}

fn luck(p: &Pen) -> u64 {
    (p.chance(777) * 1e6) as u64
}

/// Colours of the three coats.
#[derive(Clone, Copy)]
struct Coats {
    face: (Look, C),
    outline: C,
    shade: C,
}

/// Letters a line with its feet at `at`, centred there, on a face at `y`. Returns its width.
fn line(p: &mut Pen, text: &str, b: &Brush, at: P, y: f32, coats: Coats) -> f32 {
    let l = signwriting::write(text, b);
    for m in &l.shade {
        put(p, m, (Look::Paint, coats.shade), at, y);
    }
    for m in &l.outline {
        put(p, m, (Look::Paint, coats.outline), at, y);
    }
    for m in &l.face {
        put(p, m, coats.face, at, y);
    }
    l.width as f32
}

/// Raised letters `tall` high round `mid`, at most `room` wide, standing from `y[1]` out to `y[0]`.
pub(crate) fn raised(
    p: &mut Pen,
    text: &str,
    lettering: Lettering,
    mid: P,
    tall: f32,
    room: f32,
    y: [f32; 2],
    look: (Look, C),
) {
    let b = Brush {
        hand: 0.6,
        thick: f64::from((y[1] - y[0]).max(0.001)),
        ..Brush::new(lettering, f64::from(tall), f64::from(room), luck(p))
    };
    let coats = Coats {
        face: look,
        outline: BLACK,
        shade: BLACK,
    };
    line(p, text, &b, [mid[0], mid[1] - tall / 2.0], y[1], coats);
}

fn owner_name(b: &Building) -> String {
    let n = title(family(b));
    match b.seed % 5 {
        0 => format!("{n} Bros."),
        1 => format!("{n} & Sons"),
        2 => format!("J. W. {n}"),
        3 => format!("{n} & Co."),
        _ => format!("Mrs. {n}"),
    }
}

fn title(s: &str) -> String {
    let mut c = s.chars();
    c.next()
        .map(|f| f.to_string() + &c.as_str().to_lowercase())
        .unwrap_or_default()
}

/// The board over the front between `x`, inside the zone `z`, on the face of the shopfront.
pub(crate) fn board(b: &Building, p: &mut Pen, x: P, z: P, face: f32) {
    let Some(what) = trade(b) else { return };
    let st = style(b);
    let mid = (z[0] + z[1]) / 2.0 + 0.045;
    let (lo, hi) = (mid - 0.225, mid + 0.225);
    // two or three planks, not quite one tone
    let n = 2 + (b.seed % 2) as usize;
    for k in 0..n {
        let (a, c) = (
            lo + (hi - lo) * k as f32 / n as f32,
            lo + (hi - lo) * (k + 1) as f32 / n as f32,
        );
        let t = 0.94 + 0.12 * p.chance(k as u32 + 70);
        p.block(
            Look::Paint,
            st.ground.map(|v| v * t),
            [
                x[0],
                face + 0.030 + 0.0012 * p.chance(k as u32 + 80),
                a + 0.0004,
            ],
            [x[1], face + 0.054, c - 0.0004],
            0.0012,
        );
    }
    let rail = 0.030;
    for (u, v) in [
        (x, [lo, lo + rail]),
        (x, [hi - rail, hi]),
        ([x[0], x[0] + rail], [lo + rail, hi - rail]),
        ([x[1] - rail, x[1]], [lo + rail, hi - rail]),
    ] {
        p.block(
            st.frame.0,
            st.frame.1,
            [u[0], face + 0.010, v[0]],
            [u[1], face + 0.031, v[1]],
            0.007,
        );
    }
    let y = face + 0.030;
    let seed = b.seed * 977;
    let long = x[1] - x[0] - 0.16;
    let (cx, foot) = ((x[0] + x[1]) / 2.0, mid - 0.115);
    let coats = Coats {
        face: st.face,
        outline: st.outline.unwrap_or(BLACK),
        shade: st.shade.unwrap_or(BLACK),
    };
    let big = |room: f32, k: u64| Brush {
        hand: 1.1,
        thick: if st.carved { 0.020 } else { 0.0015 },
        outline: if st.outline.is_some() { 0.0075 } else { 0.0 },
        shade: if st.shade.is_some() {
            DVec2::new(if b.seed % 2 == 0 { -0.017 } else { 0.017 }, -0.017)
        } else {
            DVec2::ZERO
        },
        ..Brush::new(st.main, 0.235, f64::from(room), seed + k)
    };
    // small lettering is one plain coat
    let small = |tall: f64, room: f32, k: u64| Brush {
        hand: 1.2,
        thick: 0.0012,
        ..Brush::new(st.small, tall, f64::from(room), seed + k)
    };
    let name = owner_name(b);
    let ends = |p: &mut Pen, left: [&str; 2], main: &str, right: [&str; 2]| {
        let side = long * 0.20;
        let w = line(
            p,
            main,
            &big(long - 2.0 * side - 0.16, 1),
            [cx, foot],
            y,
            coats,
        );
        for (k, (t, s)) in [(left, -1.0f32), (right, 1.0)].into_iter().enumerate() {
            // midway between the big word and the frame
            let room = (long - w) / 2.0 - 0.14;
            let c = cx + s * (w / 2.0 + (long - w) / 4.0);
            let two = !t[1].is_empty();
            for (i, word) in t.iter().enumerate().filter(|t| !t.1.is_empty()) {
                let (tall, up) = if two {
                    (0.098, [0.045, -0.105][i])
                } else {
                    (0.135, -0.055)
                };
                let b = small(tall, room.max(0.3), 20 + (k * 2 + i) as u64);
                line(p, word, &b, [c, mid + up], y, coats);
            }
        }
    };
    let since = format!("{}", 1868 + b.seed * 7 % 24);
    match (b.seed / 2) % 3 {
        0 => ends(
            p,
            [&name, ""],
            big_word(what),
            [small_words(what)[0], small_words(what)[1]],
        ),
        1 => {
            let w = line(p, &name, &big(long * 0.56, 1), [cx, foot], y, coats);
            let gap = (long - w) / 2.0;
            for (s, words) in [(-1.0f32, first_words(what)), (1.0, small_words(what))] {
                let c = cx + s * (w / 2.0 + gap / 2.0);
                for (i, t) in words.into_iter().enumerate() {
                    let b = small(
                        0.098,
                        (gap - 0.16).max(0.3),
                        30 + i as u64 + u64::from(s > 0.0) * 4,
                    );
                    line(p, t, &b, [c, mid + [0.045, -0.105][i]], y, coats);
                }
            }
        }
        _ => {
            let text = format!("{name}, {}", title_words(big_word(what)));
            let w = line(p, &text, &big(long * 0.80, 1), [cx, foot], y, coats);
            let gap = (long - w) / 2.0;
            if gap > 0.30 {
                for s in [-1.0f32, 1.0] {
                    let t = if s < 0.0 { "Est." } else { since.as_str() };
                    let b = small(0.105, gap - 0.10, 40 + u64::from(s > 0.0));
                    line(
                        p,
                        t,
                        &b,
                        [cx + s * (w / 2.0 + gap / 2.0), mid - 0.030],
                        y,
                        coats,
                    );
                }
            }
        }
    }
}

fn big_word(t: Trade) -> &'static str {
    match t {
        Trade::Hardware => "HARDWARE",
        Trade::Drugs => "DRUGS",
        Trade::Groceries => "GROCERIES",
        Trade::DryGoods => "DRY GOODS",
        Trade::Books => "BOOKS",
    }
}

fn title_words(s: &str) -> String {
    s.split(' ').map(title).collect::<Vec<_>>().join(" ")
}

fn first_words(t: Trade) -> [&'static str; 2] {
    match t {
        Trade::Hardware => ["Hardware", "& Tools"],
        Trade::Drugs => ["Drugs &", "Medicines"],
        Trade::Groceries => ["Fancy", "Groceries"],
        Trade::DryGoods => ["Dry Goods", "& Linens"],
        Trade::Books => ["Books &", "Periodicals"],
    }
}

fn small_words(t: Trade) -> [&'static str; 2] {
    match t {
        Trade::Hardware => ["Stoves, Nails", "& Tinware"],
        Trade::Drugs => ["Soda Water", "& Perfumes"],
        Trade::Groceries => ["Coffee, Tea", "& Spices"],
        Trade::DryGoods => ["Ribbons", "& Notions"],
        Trade::Books => ["Stationery", "& Fine Pens"],
    }
}

/// Gold leaf on the inside of the plate glass between `x` and `z`; the sash lies round y = 0.
pub(crate) fn on_glass(p: &mut Pen, what: Trade, x: P, z: P) {
    // the left and the right window say different things
    let right = p.at(Vec3::X * (x[0] + x[1]) / 2.0).x > 3.6;
    let (top, low) = match (what, right) {
        (Trade::Hardware, false) => ("Cutlery", "Saws & Files Sharpened"),
        (Trade::Hardware, true) => ("Stoves", "Paints, Oils & Glass"),
        (Trade::Drugs, false) => ("Prescriptions", "Compounded Day or Night"),
        (Trade::Drugs, true) => ("Ice Cream Soda", "Toilet Articles"),
        (Trade::Groceries, false) => ("Fresh Eggs", "Butter & Cheese"),
        (Trade::Groceries, true) => ("Fine Teas", "Roasted Coffee"),
        (Trade::DryGoods, false) => ("Silks", "Ribbons & Laces"),
        (Trade::DryGoods, true) => ("Millinery", "Gloves & Hosiery"),
        (Trade::Books, false) => ("School Books", "Slates & Maps"),
        (Trade::Books, true) => ("Fine Papers", "Ink, Pens & Albums"),
    };
    let all = Lettering::ALL;
    let k = p.chance(400);
    let (a, c) = (
        all[(k * 7.99) as usize],
        [Lettering::Script, Lettering::Roman][usize::from(k > 0.5)],
    );
    let wide = x[1] - x[0];
    let cx = (x[0] + x[1]) / 2.0;
    let seed = luck(p);
    let coats = Coats {
        face: (Look::Brass, GILT),
        outline: BLACK,
        shade: BLACK,
    };
    let b = Brush {
        rise: f64::from(wide) * 0.10,
        thick: 0.0004,
        outline: 0.0045,
        hand: 0.8,
        ..Brush::new(a, 0.135, f64::from(wide) * 0.78, seed)
    };
    let w = line(p, top, &b, [cx, z[1] - 0.44], -0.0041, coats);
    let b = Brush {
        thick: 0.0004,
        hand: 0.8,
        ..Brush::new(c, 0.068, f64::from(wide) * 0.66, seed + 1)
    };
    line(p, low, &b, [cx, z[1] - 0.575], -0.0041, coats);
    let long = (w * 0.62).min(wide * 0.5);
    let r = signwriting::rule(f64::from(long), 0.012, 0.0004);
    put(p, &r, coats.face, [cx, z[1] - 0.63], -0.0041);
}

/// A painted board on an iron arm, square to the street, over the heads of the people.
pub(crate) fn hanging(b: &Building, m: &mut HouseMesh) {
    let Some(what) = trade(b) else { return };
    if b.seed % 4 == 2 || b.storeys.len() < 2 {
        return;
    }
    let st = style(b);
    let (x0, x1, y0) = sides(b);
    let up = b.storeys[1].elevation as f32;
    let own = Owner {
        storey: 1,
        wall: b.storeys[1]
            .walls
            .iter()
            .find(|w| {
                w.is_exterior()
                    && (w.a[1] as f32 - y0).abs() < 1e-3
                    && (w.b[1] as f32 - y0).abs() < 1e-3
            })
            .map_or(Id::NONE, |w| w.id),
        ..Owner::default()
    };
    let right = b.seed % 2 == 0;
    let x = if right { x1 - 0.34 } else { x0 + 0.34 };
    let wall = y0 - HALF - PROUD;
    // X runs out from the wall, the two faces look up and down the street
    let mut p = Pen::new(
        m,
        Vec3::new(x, wall, up + 0.78),
        -FRAC_PI_2,
        own,
        b.seed as u32 ^ 0x51,
    );
    let iron = [0.020, 0.021, 0.022];
    p.block(
        Look::BlackMetal,
        iron,
        [-0.02, -0.045, -0.20],
        [0.010, 0.045, 0.20],
        0.004,
    );
    let arm = [Vec3::new(0.0, 0.0, 0.10), Vec3::new(1.12, 0.0, 0.10)];
    sweep(
        &mut p,
        Look::BlackMetal,
        iron,
        &arm,
        Vec3::Z,
        2.0,
        10,
        |_| [0.013, 0.013],
    );
    // a scroll carries it
    let curl: Vec<Vec3> = curve(
        &[
            Vec3::new(0.004, 0.0, -0.16),
            Vec3::new(0.16, 0.0, -0.13),
            Vec3::new(0.34, 0.0, 0.00),
            Vec3::new(0.50, 0.0, 0.085),
        ],
        8,
    );
    sweep(
        &mut p,
        Look::BlackMetal,
        iron,
        &curl,
        Vec3::Y,
        2.0,
        8,
        |t| [0.011 - 0.004 * t, 0.011 - 0.004 * t],
    );
    let (c, half, tall) = (0.62, 0.42, 0.29);
    let z = -0.30;
    for u in [c - 0.28, c + 0.28] {
        let hook = [Vec3::new(u, 0.0, 0.10), Vec3::new(u, 0.0, z + tall * 0.80)];
        sweep(
            &mut p,
            Look::BlackMetal,
            iron,
            &hook,
            Vec3::X,
            2.0,
            8,
            |_| [0.006, 0.006],
        );
    }
    let shape = |grow: f32| -> Vec<P> {
        let (h, t) = (half + grow, tall + grow);
        (0..64)
            .map(|k| {
                let a = k as f32 / 64.0 * TAU;
                match b.seed % 3 {
                    0 => [c + h * a.cos(), z + t * a.sin()],
                    // a square board with round corners, and one with hollow corners
                    n => {
                        let e = if n == 1 { 0.22 } else { 0.5 };
                        let (s, q) = (a.cos(), a.sin());
                        let r = if n == 1 {
                            1.0
                        } else {
                            1.0 - 0.10 * (2.0 * a).sin().abs().powi(6)
                        };
                        [
                            c + h * r * s.signum() * s.abs().powf(e),
                            z + t * r * q.signum() * q.abs().powf(e),
                        ]
                    }
                }
            })
            .collect()
    };
    crate::dress::plate(&mut p, st.frame.0, st.frame.1, &shape(0.022), -0.016, 0.016);
    crate::dress::plate(
        &mut p,
        Look::Paint,
        st.ground,
        &shape(-0.004),
        -0.019,
        0.019,
    );
    let coats = Coats {
        face: st.face,
        outline: st.outline.unwrap_or(BLACK),
        shade: st.shade.unwrap_or(BLACK),
    };
    for side in 0..2 {
        let turn = Quat::from_rotation_z(PI * side as f32);
        let mut q = p.within(Vec3::new(c, 0.0, z), turn);
        let words = first_words(what);
        let b = |l: Lettering, tall: f64, room: f64, k: u64| Brush {
            hand: 1.3,
            thick: 0.0014,
            outline: if st.outline.is_some() { 0.004 } else { 0.0 },
            ..Brush::new(l, tall, room, b.seed * 31 + k + side as u64 * 8)
        };
        line(
            &mut q,
            words[0],
            &b(st.main, 0.150, 0.66, 1),
            [0.0, 0.025],
            -0.019,
            coats,
        );
        line(
            &mut q,
            words[1],
            &b(st.small, 0.105, 0.60, 2),
            [0.0, -0.135],
            -0.019,
            coats,
        );
    }
}

/// Faded lettering straight on the brick of the side walls, high up where people coming along the
/// street can read it.
pub(crate) fn on_wall(b: &Building, m: &mut HouseMesh) {
    let Some(what) = trade(b) else { return };
    let (x0, x1, y0) = sides(b);
    let depth = b.extent().1[1] as f32 - y0;
    let up = b.storeys.get(1).map_or(0.0, |s| s.elevation as f32);
    let name = owner_name(b);
    let words = [first_words(what), small_words(what)];
    for (k, (x, along)) in [
        (x0 - HALF - PROUD, Vec3::NEG_Y),
        (x1 + HALF + PROUD, Vec3::Y),
    ]
    .into_iter()
    .enumerate()
    {
        let mid = Vec3::new(x, y0 + depth * 0.40, up);
        let mut paint =
            |text: &str, l: Lettering, tall: f64, room: f32, at: f32, rise: f64, color: C| {
                let b = Brush {
                    rise,
                    hand: 1.4,
                    ..Brush::new(l, tall, f64::from(room), b.seed * 13 + k as u64)
                };
                let loops: Vec<Vec<P>> = signwriting::write(text, &b)
                    .loops
                    .iter()
                    .map(|l| l.iter().map(|q| [q.x as f32, q.y as f32]).collect())
                    .collect();
                m.murals
                    .push(Mural::new(mid + Vec3::Z * at, along, loops, color, 0.42));
            };
        let room = depth * 0.60;
        paint(
            &name,
            Lettering::Condensed,
            0.86,
            room,
            1.85,
            0.35,
            [0.62, 0.58, 0.47],
        );
        let second = format!("{} {}", words[k % 2][0], words[k % 2][1]);
        paint(
            &second,
            Lettering::Egyptian,
            0.50,
            room * 0.94,
            0.98,
            0.0,
            [0.58, 0.50, 0.33],
        );
        paint(
            "Lowest Prices in Town",
            Lettering::Script,
            0.36,
            room * 0.60,
            0.34,
            0.0,
            [0.62, 0.58, 0.47],
        );
    }
}
