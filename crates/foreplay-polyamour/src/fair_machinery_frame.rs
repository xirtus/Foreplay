// SPDX-License-Identifier: MPL-2.0
//! The inside of Machinery Hall, 1893: three train sheds side by side, a gallery round them and
//! travelling cranes (`foreplay-polyamour::fair_machinery_frame`).
//!
//! Licensed under `MPL-2.0`.
//!
//! PUBLISHED: three spans with arched trusses 50 ft apart and 100 ft high, built one by one so
//! that they could be sold as train sheds; a gallery 50 ft wide; cranes of 75 ft span on plate
//! girders carried by steel columns about 20 ft high; skylights; round glazed ends (H. H. Bancroft,
//! "The Book of the Fair", ch. 12; J. McGovern, Rand McNally guides). ESTIMATES: curve and depth of
//! the trusses, sizes of posts, purlins and crane girders, height of the gallery (that of the
//! loggia outside). MISSING: the crossing 130 ft wide with its three low domes, the lines of
//! shafting, the machines, the stairs.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_trim::{join, soft_box};
use crate::fair_court_halls::MachinerySpec;
use crate::fair_court_kit::{FT, STAFF, moved};
use crate::fair_frame::{BOARDS, Cover, House, Rings, UNDER, Works, inner_chord, panel};
use crate::iron_glass::{Rolled, bar, railing, v2, v3};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI};

/// Roof of one span in this many straight fields.
const FIELDS: usize = 10;

/// Builds everything behind the fronts of Machinery Hall.
pub(crate) fn machines(m: &mut BuildingModel, s: &MachinerySpec) {
    let f = s.cornice / 62.5;
    let (hx, hz) = (s.length * 0.5, s.width * 0.5);
    let (back, g) = (3.0 * f, 46.0 * f);
    let (d1, d2) = (back + 4.3, g);
    let span = 2.0 * (hz - g) / 3.0;
    let r = span * 0.5;
    let x0 = hx - g;
    let y0 = s.cornice - 0.4;
    let rise = s.roof - y0;
    let gallery = 22.5 * f;

    let n = (2.0 * x0 / (50.0 * FT)).round().max(2.0) as i32;
    let bay = 2.0 * x0 / f64::from(n);
    let long: Vec<f64> = (0..=n).map(|i| -x0 + bay * f64::from(i)).collect();
    let thirds: Vec<f64> = (0..=6)
        .map(|i| -1.5 * span + span * 0.5 * f64::from(i))
        .collect();
    let at = [long.clone(), thirds];
    let mut h = House {
        w: Works::new(m),
        r: Rings { half: v2(hx, hz) },
        at: &at,
    };

    // ---- floor: boards on planking and trestles ----
    let size = v2(
        2.0 * hx / (2.0 * hx / 7.6).round(),
        2.0 * hz / (2.0 * hz / 7.6).round(),
    );
    let count = (v2(2.0 * hx, 2.0 * hz) / size).round();
    h.w.m.tint = BOARDS;
    for i in 0..count.x as i32 {
        for j in 0..count.y as i32 {
            let c = (v2(f64::from(i), f64::from(j)) + 0.5) * size - v2(hx, hz);
            h.w.slab(v3(c.x, 0.26, c.y), 0.0, size, 0.3, Stuff::Timber);
        }
    }
    h.w.m.tint = 0.0;

    // ---- gallery and its roof ----
    let deck = [v2(back + 2.2, s.cornice - 0.75), v2(g + 0.1, y0)];
    let on = |d: f64| {
        v2(
            d,
            deck[0].y + (deck[1].y - deck[0].y) * (d - deck[0].x) / (deck[1].x - deck[0].x) - UNDER,
        )
    };
    h.posts(d1, 0.0, on(d1).y, 0.36);
    h.posts(d2, 0.0, on(d2).y, 0.42);
    let y = gallery - 0.10;
    for d in [d1, (d1 + d2) * 0.5, d2] {
        h.row(d, y, 0.7, 0.22);
        h.row(d, on(d).y, 0.7, 0.22);
    }
    h.across(v2(d1, y), v2(d2, y), 0.9, 0.26);
    h.across(on(d1), on(d2), 1.0, 0.26);
    h.w.m.tint = BOARDS;
    let wide = (d2 - d1) * 0.5;
    for k in 0..4 {
        let half = h.r.side(k).2;
        let yaw = FRAC_PI_2 * k as f64;
        let n = (2.0 * (half - d2) / 7.6).round().max(1.0);
        let l = 2.0 * (half - d2) / n;
        for j in 0..2 {
            let d = d1 + wide * (f64::from(j) + 0.5);
            for i in 0..n as usize {
                h.w.slab(
                    h.r.at(k, -(half - d2) + l * (i as f64 + 0.5), d, gallery),
                    yaw,
                    v2(l, wide),
                    0.10,
                    Stuff::Timber,
                );
            }
            for i in 0..2 {
                let u = half - d1 - wide * (f64::from(i) + 0.5);
                h.w.slab(
                    h.r.at(k, u, d, gallery),
                    yaw,
                    DVec2::splat(wide),
                    0.10,
                    Stuff::Timber,
                );
            }
        }
    }
    h.w.m.tint = 0.0;
    h.cover(deck[0], deck[1], Cover::Tin);

    // ---- the three sheds ----
    // half of a span as (from its foot inward, up)
    let skin: Vec<DVec2> = (0..=FIELDS / 2)
        .map(|i| {
            let a = PI * i as f64 / FIELDS as f64;
            v2(r * (1.0 - a.cos()), y0 + rise * a.sin().powf(0.85))
        })
        .collect();
    let last = skin.len() - 1;
    let leg = 5;
    let mut outer: Vec<DVec2> = (0..leg)
        .map(|i| v2(0.45, 0.25 + (y0 - 0.25) * i as f64 / leg as f64))
        .collect();
    outer.push(v2(0.45, y0));
    for i in 1..=last {
        let t = (skin[(i + 1).min(last)] - skin[i - 1]).normalize();
        let n = if i == last {
            v2(0.0, -1.0)
        } else {
            v2(t.y, -t.x)
        };
        outer.push(skin[i] + n * UNDER);
    }
    let inner = inner_chord(&outer, 5.0 * f, [v2(0.0, 0.72), v2(0.16, 0.975)]);
    let ends = |x: f64| x.clamp(-x0 + 0.45, x0 - 0.45);
    for k in 0..4 {
        for &x in &long {
            h.w.slab(
                v3(ends(x), 0.36, (f64::from(k) - 1.5) * span),
                0.0,
                v2(1.3, 3.4),
                0.36,
                Stuff::Granite,
            );
        }
    }
    for k in 0..3 {
        let zc = (f64::from(k) - 1.0) * span;
        for e in [-1.0, 1.0] {
            for &x in &long {
                h.w.rib(
                    v3(ends(x), 0.0, zc + e * r),
                    DVec3::Z * -e,
                    [&outer, &inner],
                    0.42,
                    r,
                );
            }
            // purlins on the arches, one between, and the gutter over the feet
            let mut lines: Vec<(DVec2, f64)> = outer[leg..].iter().map(|p| (*p, 0.75)).collect();
            lines.extend(
                outer[leg..]
                    .windows(2)
                    .map(|w| (w[0].lerp(w[1], 0.5), 0.45)),
            );
            for (p, deep) in lines {
                if p.x > r - 0.01 && e > 0.0 {
                    continue;
                }
                let z = zc + e * (r - p.x);
                for w in long.windows(2) {
                    h.w.girder(v3(ends(w[0]), p.y, z), v3(ends(w[1]), p.y, z), deep, 0.2);
                }
            }
        }
        crane(&mut h.w, s, zc, &long, 0.31 + 0.19 * f64::from(k));
    }

    // ---- roof ----
    let m = &mut *h.w.m;
    m.bears = false;
    for k in 0..3 {
        let zc = (f64::from(k) - 1.0) * span;
        for e in [-1.0, 1.0] {
            for (i, w) in skin.windows(2).enumerate() {
                let what = if i == 3 { Cover::Glass } else { Cover::Tin };
                let n = (2.0 * x0 / if what == Cover::Glass { 2.6 } else { 5.2 }).round() as i32;
                for j in 0..n {
                    let x = |j: i32| e * (-x0 + 2.0 * x0 * f64::from(j) / f64::from(n));
                    let edge = |p: DVec2| {
                        [
                            v3(x(j), p.y, zc + e * (r - p.x)),
                            v3(x(j + 1), p.y, zc + e * (r - p.x)),
                        ]
                    };
                    panel(m, edge(w[0]), edge(w[1]), what);
                }
            }
        }
        // round glazed ends: posts and rails with panes between
        let top = |z: f64| {
            let c = (z.abs() / r).clamp(0.0, 1.0);
            y0 + rise * (1.0 - c * c).max(0.0).sqrt().powf(0.85) - 0.12
        };
        for e in [-1.0, 1.0] {
            let x = e * (x0 - 0.08);
            let bays = 12;
            let z = |i: i32| -r + span * f64::from(i) / f64::from(bays);
            for i in 1..bays {
                let w = if i % 3 == 0 { 0.26 } else { 0.07 };
                m.once(
                    soft_box(
                        v3(x - 0.10, y0, zc + z(i) - w),
                        v3(x + 0.10, top(z(i)), zc + z(i) + w),
                        0.0,
                    ),
                    Stuff::PaintedWood,
                );
            }
            for i in 0..bays {
                let (a, b) = (z(i), z(i + 1));
                // rails where the bay is that high, and one pane under the curve
                for j in 0..5 {
                    let y = y0 + 0.07 + rise * f64::from(j) / 5.0;
                    if y + 0.1 < top(a).min(top(b)) || j == 0 {
                        m.once(
                            soft_box(
                                v3(x - 0.08, y - 0.07, zc + a),
                                v3(x + 0.08, y + 0.07, zc + b),
                                0.0,
                            ),
                            Stuff::PaintedWood,
                        );
                    }
                }
                let mut p = vec![v2(a, y0), v2(b, y0)];
                p.extend((0..=3).map(|k| {
                    let t = b + (a - b) * f64::from(k) / 3.0;
                    v2(t, top(t).max(y0 + 0.02))
                }));
                let turn = bevy_math::DMat3::from_rotation_y(-FRAC_PI_2);
                m.once(
                    moved(
                        crate::building_trim::plate(&p, -0.004, 0.004, 0.0),
                        turn,
                        v3(x, 0.0, zc),
                    ),
                    Stuff::Glass,
                );
            }
            // moulded edge of the roof, a length for every field
            for i in 0..FIELDS {
                let q = |i: usize| {
                    let a = PI * i as f64 / FIELDS as f64;
                    v3(
                        x + e * 0.25,
                        y0 + rise * a.sin().max(0.0).powf(0.85) - 0.1,
                        zc - r * a.cos(),
                    )
                };
                m.once(
                    crate::building_trim::tube(&[q(i), q(i + 1)], 0.45, 8),
                    STAFF,
                );
            }
        }
    }
    for k in 0..4 {
        let rings = Rings { half: v2(hx, hz) };
        let half = rings.side(k).2 - d2 + 0.3;
        railing(
            m,
            rings.at(k, -half, d2 - 0.3, gallery),
            rings.at(k, half, d2 - 0.3, gallery),
            1.1,
        );
    }
    let ring = |d: f64| {
        vec![
            v2(-hx + d, -hz + d),
            v2(hx - d, -hz + d),
            v2(hx - d, hz - d),
            v2(-hx + d, hz - d),
        ]
    };
    let mut hole = ring(d2);
    hole.reverse();
    m.storeys = vec![
        Storey {
            outline: ring(d1),
            holes: vec![],
            elevation: 0.0,
            height: gallery,
        },
        Storey {
            outline: ring(d1),
            holes: vec![hole],
            elevation: gallery,
            height: s.roof - gallery,
        },
    ];
}

/// The runway of a span, and its crane standing at the part `t` of the way.
fn crane(w: &mut Works, s: &MachinerySpec, zc: f64, long: &[f64], t: f64) {
    let f = s.cornice / 62.5;
    let half = 37.5 * f;
    let top = 22.0 * f;
    let deep = 3.2 * f;
    let mut at: Vec<f64> = long
        .windows(2)
        .flat_map(|w| [w[0], (w[0] + w[1]) * 0.5])
        .collect();
    at.push(long[long.len() - 1]);
    // the runway ends one post short of the gallery
    let at = &at[1..at.len() - 1];
    for e in [-1.0, 1.0] {
        let z = zc + e * half;
        for &x in at {
            w.post(v3(x, 0.0, z), top - deep, 0.42);
        }
        for p in at.windows(2) {
            let mut b = bar(
                Rolled::Joist(0.36, deep, 0.022),
                v3(p[0], top - deep * 0.5, z),
                v3(p[1], top - deep * 0.5, z),
                DVec3::Y,
            );
            join(
                &mut b,
                &soft_box(
                    v3(p[0], top - 0.002, z - 0.03),
                    v3(p[1], top + 0.09, z + 0.03),
                    0.004,
                ),
            );
            w.m.once(b, Stuff::Steel);
        }
    }
    let x = at[0] + (at[at.len() - 1] - at[0]) * t;
    let rail = top + 0.09;
    for e in [-1.0, 1.0] {
        // truck with its two wheels, then a girder of the bridge
        let z = zc + e * half;
        w.m.once(
            soft_box(
                v3(x - 2.0, rail + 0.10, z - 0.20),
                v3(x + 2.0, rail + 0.62, z + 0.20),
                0.02,
            ),
            Stuff::Steel,
        );
        for q in [-1.5, 1.5] {
            w.m.once(
                soft_box(
                    v3(x + q - 0.22, rail, z - 0.06),
                    v3(x + q + 0.22, rail + 0.44, z + 0.06),
                    0.12,
                ),
                Stuff::Steel,
            );
        }
        let y = rail + 0.62 + 4.2 * f;
        w.girder(
            v3(x + e * 1.1, y, zc - half - 0.2),
            v3(x + e * 1.1, y, zc + half + 0.2),
            4.2 * f,
            0.36,
        );
    }
    // trolley with the hoist, and the block on its chain
    let y = rail + 0.62 + 4.2 * f;
    let z = zc + half * (t - 0.5);
    w.m.once(
        soft_box(
            v3(x - 1.4, y, z - 1.0),
            v3(x + 1.4, y + 0.22, z + 1.0),
            0.02,
        ),
        Stuff::Steel,
    );
    w.m.once(
        soft_box(
            v3(x - 0.8, y + 0.22, z - 0.45),
            v3(x + 0.8, y + 1.05, z + 0.45),
            0.10,
        ),
        Stuff::Steel,
    );
    w.m.bears = false;
    let low = y - 9.0 * f;
    w.m.once(
        soft_box(
            v3(x - 0.05, low, z - 0.05),
            v3(x + 0.05, y + 0.01, z + 0.05),
            0.01,
        ),
        Stuff::Steel,
    );
    w.m.once(
        soft_box(
            v3(x - 0.28, low - 0.6, z - 0.16),
            v3(x + 0.28, low + 0.01, z + 0.16),
            0.08,
        ),
        Stuff::Steel,
    );
    w.m.bears = true;
}
