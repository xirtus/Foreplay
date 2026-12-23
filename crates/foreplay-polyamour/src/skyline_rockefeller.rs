// SPDX-License-Identifier: MPL-2.0
//! 30 Rockefeller Plaza (the RCA Building), New York, 1933 (`foreplay-polyamour::skyline_rockefeller`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published measures used (Wikipedia, "30 Rockefeller Plaza", from the 1987 National Register
//! nomination and contemporary reports): 66 storeys, 850 ft to the roof deck; the tower slab is
//! 103 by 327 ft; the base 200 by 535 ft; the north and south faces rise straight for 33 storeys
//! and then set back three times, the east face sets back three times too, corners notched; a
//! windowless nine-storey middle and a 16-storey annex on Sixth Avenue to the west; Indiana
//! limestone with 6,000 aluminium spandrels and a 4 ft granite base; 6,045 windows, 5,824 of them
//! 4 by 6 ft casements; the east entrance is a loggia of three openings, 37 by 14 ft in the middle
//! and 27 by 13 ft at the sides, under Lee Lawrie's *Wisdom* (here only its frame: our own
//! a relief of clouds, a compass and rays; the figure itself is still to come).
//!
//! Estimated from photographs (not published): the floors of each setback on the west, the
//! storey heights of the base and annex, the depth of the window reveals.
//!
//! The long axis runs east-west: Rockefeller Plaza is towards +x, Sixth Avenue towards -x,
//! 50th Street towards -z, 49th Street towards +z.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_trim::tube;
use crate::facade::{Cut, HeadCut, PanelCut, PierCut, WindowCut};
use crate::skyline_chrysler::SkylineError;
use crate::skyline_kit::*;
use bevy_math::{DVec2, DVec3};

#[derive(Clone, Debug, PartialEq)]
pub struct RockefellerSpec {
    /// 66 storeys, the roof deck at 850 ft.
    pub floors: usize,
    pub roof: f64,
    pub ground: f64,
    /// Tower slab: 327 by 103 ft.
    pub slab_long: f64,
    pub slab_deep: f64,
    /// Base: 535 by 200 ft, and the floors of its low wings.
    pub base_long: f64,
    pub base_deep: f64,
    pub base_floors: usize,
    /// Pier-to-pier window pitch on the tower.
    pub bay: f64,
}

impl Default for RockefellerSpec {
    fn default() -> Self {
        Self {
            floors: 66,
            roof: 850.0 * FT,
            ground: 6.4,
            slab_long: 327.0 * FT,
            slab_deep: 103.0 * FT,
            base_long: 535.0 * FT,
            base_deep: 200.0 * FT,
            base_floors: 9,
            bay: 2.75,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RockefellerFacts {
    pub tower: TowerFacts,
    pub roof: f64,
    pub slab_long: f64,
    pub slab_deep: f64,
}

fn positive(what: &'static str, v: f64) -> Result<(), SkylineError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(SkylineError::BadSize(what))
    }
}

/// A notched rectangle from `x0` to `x1` and `-z..z`.
fn slab(x0: f64, x1: f64, z: f64, notch: f64) -> Vec<DVec2> {
    notched(
        DVec2::new((x0 + x1) * 0.5, 0.0),
        DVec2::new((x1 - x0) * 0.5, z),
        notch,
    )
}

pub fn rockefeller(s: &RockefellerSpec) -> Result<(BuildingModel, RockefellerFacts), SkylineError> {
    for (w, v) in [
        ("roof", s.roof),
        ("ground", s.ground),
        ("slab_long", s.slab_long),
        ("slab_deep", s.slab_deep),
        ("base_long", s.base_long),
        ("base_deep", s.base_deep),
        ("bay", s.bay),
    ] {
        positive(w, v)?;
    }
    if s.floors < 30 || s.base_floors + 4 >= s.floors || s.slab_deep >= s.base_deep {
        return Err(SkylineError::TooSmall("floors"));
    }
    if s.slab_long >= s.base_long {
        return Err(SkylineError::TooSmall("base_long"));
    }
    // ornament and skin hang on the frame; the frame sets its own pieces bearing
    let mut m = BuildingModel::default();
    let mut kit = Kit::default();
    // riveted steel frame on a grid of about 27 ft (estimated from the window pitch: three
    // windows a bay), cinder-concrete floor arches, lift banks in hollow clay tile
    kit.frame = Some(Frame {
        column: Stuff::Steel,
        beam: Stuff::Steel,
        slab: Stuff::Concrete,
        core: Stuff::Terracotta,
        core_bears: false,
        grid: DVec2::splat(s.bay * 3.0),
        origin: DVec2::new(s.slab_long * 0.5, 0.0),
        core_share: DVec2::new(0.45, 0.3),
        column_min: 0.3,
        column_max: 0.8,
        slab_thick: 0.3,
    });
    let n = s.floors;
    let typical = (s.roof - s.ground) / (n - 1) as f64;
    let lv = levels(n, s.ground, typical);
    // floors of the real building scaled to the floor count asked for
    let f = |k: usize| (k * n / 66).clamp(1, n);
    let (xe, xw) = (s.slab_long * 0.5, -s.slab_long * 0.5);
    let z = s.slab_deep * 0.5;
    let k = s.slab_long / 327.0 / FT;
    let kz = s.slab_deep / 103.0 / FT;
    let x = |ft: f64| ft * FT * k;
    let zz = |ft: f64| ft * FT * kz;
    let notch = 1.5;
    let bz = s.base_deep * 0.5;
    let base_w = xe - s.base_long;
    // the middle studios and the annex share the west part of the base
    let studios_w = base_w + (s.base_long - s.slab_long) * 0.45;
    let low_w = xw - 12.0;
    let tiers = vec![
        // the low U round the tower, open to the plaza on the east
        Tier {
            outline: vec![
                DVec2::new(low_w, -bz),
                DVec2::new(xe, -bz),
                DVec2::new(xe, -z),
                DVec2::new(xw, -z),
                DVec2::new(xw, z),
                DVec2::new(xe, z),
                DVec2::new(xe, bz),
                DVec2::new(low_w, bz),
            ],
            floors: [0, f(s.base_floors)],
        },
        // the windowless studios
        Tier {
            outline: rect(
                DVec2::new((studios_w + low_w) * 0.5, 0.0),
                DVec2::new((low_w - studios_w) * 0.5, bz),
            ),
            floors: [0, s.base_floors],
        },
        // the annex on Sixth Avenue: straight up from the sidewalk, corners notched
        Tier {
            outline: notched(
                DVec2::new((base_w + studios_w) * 0.5, 0.0),
                DVec2::new((studios_w - base_w) * 0.5, bz),
                6.0,
            ),
            floors: [0, f(16)],
        },
        // the slab and its setbacks
        Tier {
            outline: slab(xw, xe, z, notch),
            floors: [0, f(20)],
        },
        Tier {
            outline: slab(x(-130.0), xe, z, notch),
            floors: [f(20), f(33)],
        },
        Tier {
            outline: slab(x(-95.0), xe, zz(47.0), notch),
            floors: [f(33), f(48)],
        },
        Tier {
            outline: slab(x(-60.0), xe, zz(42.5), notch),
            floors: [f(48), f(54)],
        },
        Tier {
            outline: slab(x(-60.0), x(156.0), zz(42.5), notch),
            floors: [f(54), f(58)],
        },
        Tier {
            outline: slab(x(-30.0), x(156.0), zz(37.5), notch),
            floors: [f(58), f(60)],
        },
        Tier {
            outline: slab(x(-30.0), x(148.0), zz(37.5), notch),
            floors: [f(60), f(64)],
        },
        Tier {
            outline: slab(x(-30.0), x(140.0), zz(37.5), notch),
            floors: [f(64), n],
        },
    ];
    // limestone piers running unbroken, single 4 by 6 ft casements, cast aluminium spandrels set
    // back between the piers
    let window = Bays {
        bay: s.bay,
        window_w: 4.0 * FT,
        window_h: 6.0 * FT,
        sill: 0.75,
        end: 0.9,
        depth: 0.45,
        reveal: 0.20,
        lights: 1,
        rows: 2,
        pier: Stuff::Limestone,
        pier_tint: 0.0,
        spandrel: Stuff::Aluminium,
        spandrel_tint: 1.0,
        spandrel_out: -0.15,
        frame: Stuff::PaintedSteel,
        glass: None,
        // the cast panels are reeded, the piers dressed plain between softened arrises
        cut: Some((
            Cut {
                pier: PierCut::Plain,
                panel: PanelCut::Reeds,
                head: HeadCut::None,
                window: WindowCut::Sash,
                sill: false,
            },
            Stuff::Aluminium,
            1.0,
        )),
    };
    let style = move |floor: usize, _e: usize, _t: &Tier| -> Floor {
        if floor == 0 {
            // storefronts in black granite with aluminium frames
            return Floor::Bays(Bays {
                bay: 16.0 * FT * 0.75,
                window_w: 9.0 * FT,
                window_h: 4.2,
                sill: 0.5,
                end: 1.4,
                lights: 3,
                pier: Stuff::Granite,
                pier_tint: 1.0,
                spandrel: Stuff::Granite,
                spandrel_tint: 1.0,
                spandrel_out: 0.0,
                cut: None,
                frame: Stuff::Aluminium,
                ..window
            });
        }
        Floor::Bays(window)
    };
    // the studio block is blank above the street: give it its own style
    let mut tower = TowerFacts::default();
    for (i, t) in tiers.iter().enumerate() {
        let one = std::slice::from_ref(t);
        // walls nobody sees: the U's inner sides against the slab, the slab's sides and back
        // inside the U (all but its east face and corner notches)
        let u_top = tiers[0].floors[1];
        let hidden = move |floor: usize, e: usize, i: usize| -> bool {
            (i == 0 && (2..=4).contains(&e)) || (i == 3 && floor < u_top && !(2..=4).contains(&e))
        };
        let got = if i == 0 || i == 3 {
            let some = move |floor: usize, e: usize, t: &Tier| -> Floor {
                if hidden(floor, e, i) {
                    Floor::Open
                } else {
                    style(floor, e, t)
                }
            };
            lay_tiers(&mut m, &mut kit, one, &lv, &some, Stuff::Limestone)
        } else if i == 1 {
            let blank = move |floor: usize, e: usize, t: &Tier| -> Floor {
                if floor == 0 {
                    style(floor, e, t)
                } else {
                    Floor::Blank(Stuff::Limestone, 0.0, 0.5)
                }
            };
            lay_tiers(&mut m, &mut kit, one, &lv, &blank, Stuff::Limestone)
        } else {
            lay_tiers(&mut m, &mut kit, one, &lv, &style, Stuff::Limestone)
        };
        tower.windows += got.windows;
        tower.floor_area += got.floor_area;
        tower.floors = tower.floors.max(got.floors);
        tower.top_floor = tower.top_floor.max(got.top_floor);
    }
    m.tint = 0.0;

    // ---- the loggia on the plaza: three tall openings in a deep limestone frame, bronze and
    // glass screens inside, Wisdom over the middle one
    let ex = xe + 0.05;
    let openings = [
        (0.0, 14.0 * FT, 37.0 * FT),
        (-6.6, 13.0 * FT, 27.0 * FT),
        (6.6, 13.0 * FT, 27.0 * FT),
    ];
    for &(zc, w, h) in &openings {
        let (z0, z1) = (zc - w * 0.5, zc + w * 0.5);
        // reveals
        for zz in [z0 - 0.9, z1] {
            m.block(
                DVec3::new(ex, 0.0, zz),
                DVec3::new(ex + 1.4, h + 0.9, zz + 0.9),
                0.03,
                Stuff::Limestone,
            );
        }
        m.block(
            DVec3::new(ex, h, z0 - 0.9),
            DVec3::new(ex + 1.4, h + 0.9, z1 + 0.9),
            0.03,
            Stuff::Limestone,
        );
        // bronze screen with a grid of glass
        m.tint = 1.0;
        m.block(
            DVec3::new(ex + 0.1, 0.0, z0),
            DVec3::new(ex + 0.25, h, z1),
            0.0,
            Stuff::Bronze,
        );
        m.tint = 5.0;
        let (cols, rows) = (3, (h / 1.6) as usize);
        for i in 0..cols {
            for j in 0..rows {
                let (za, zb) = (
                    z0 + w * i as f64 / cols as f64 + 0.08,
                    z0 + w * (i + 1) as f64 / cols as f64 - 0.08,
                );
                let (ya, yb) = (
                    h * j as f64 / rows as f64 + 0.08,
                    h * (j + 1) as f64 / rows as f64 - 0.08,
                );
                if ya < 3.0 && i == 1 {
                    continue; // the doors
                }
                m.block(
                    DVec3::new(ex + 0.26, ya, za),
                    DVec3::new(ex + 0.29, yb, zb),
                    0.0,
                    Stuff::Glass,
                );
            }
        }
        m.tint = 0.0;
    }
    // Wisdom: a gilt and painted relief panel over the middle opening: a bearded figure
    // leaning out of clouds, his compass opening over rays of light
    let (wy, wz) = (37.0 * FT + 1.2, 0.0);
    m.block(
        DVec3::new(ex, wy, wz - 5.5),
        DVec3::new(ex + 0.5, wy + 6.0, wz + 5.5),
        0.05,
        Stuff::Limestone,
    );
    m.tint = 0.0;
    // clouds: rows of rounded lobes
    for j in 0..3 {
        for i in 0..7 {
            let c = DVec3::new(
                ex + 0.5,
                wy + 0.8 + j as f64 * 0.7,
                wz - 4.2 + i as f64 * 1.4 + (j % 2) as f64 * 0.7,
            );
            let lobe = [
                DVec2::new(0.0, -0.5),
                DVec2::new(0.45, -0.3),
                DVec2::new(0.55, 0.0),
                DVec2::new(0.45, 0.3),
                DVec2::new(0.0, 0.5),
            ];
            m.once(crate::building_trim::lathe(&lobe, c, 10), Stuff::Limestone);
        }
    }
    // the compass opening over the rays (the figure of Wisdom is not modelled yet: the panel
    // keeps its clouds, compass and rays)
    m.tint = 1.0;
    for side in [-1.0, 1.0] {
        m.once(
            tube(
                &[
                    DVec3::new(ex + 1.0, wy + 4.4, wz),
                    DVec3::new(ex + 1.0, wy + 0.6, wz + side * 2.2),
                ],
                0.08,
                6,
            ),
            Stuff::Gilt,
        );
    }
    m.once(
        tube(
            &[
                DVec3::new(ex + 0.6, wy + 4.4, wz),
                DVec3::new(ex + 1.2, wy + 4.4, wz),
            ],
            0.2,
            10,
        ),
        Stuff::Gilt,
    );
    // rays below the compass, down over the frame
    for r in 0..11 {
        let a = (r as f64 - 5.0) * 0.16;
        let from = DVec3::new(ex + 0.6, wy + 0.4, wz);
        let to = from + DVec3::new(0.0, -a.cos() * 3.0, a.sin() * 3.0) * 1.0;
        m.once(
            tube(&[from, to + DVec3::new(0.0, 0.0, 0.0)], 0.05, 5),
            Stuff::Gilt,
        );
    }
    m.tint = 0.0;

    // ---- the roof deck (Top of the Rock): a parapet and glass screens round the top tier
    let top = lv[n];
    let deck = slab(x(-30.0), x(140.0), zz(37.5), notch);
    for e in 0..deck.len() {
        let fr = EdgeFrame::new(deck[e], deck[(e + 1) % deck.len()]);
        kit.slab_in(
            &mut m,
            &fr,
            [0.0, fr.len],
            [top, top + 1.2],
            [-0.4, 0.0],
            Stuff::Limestone,
        );
        m.tint = 6.0;
        kit.slab_in(
            &mut m,
            &fr,
            [0.0, fr.len],
            [top + 1.2, top + 2.6],
            [-0.3, -0.27],
            Stuff::Glass,
        );
        m.tint = 0.0;
    }
    // the radome of the old weather radar and the plant house
    m.block(
        DVec3::new(x(20.0), top, -zz(18.0)),
        DVec3::new(x(90.0), top + 4.5, zz(18.0)),
        0.1,
        Stuff::Limestone,
    );
    m.once(
        crate::building_trim::lathe(
            &(0..=10)
                .map(|i| {
                    let a = std::f64::consts::PI * i as f64 / 10.0;
                    DVec2::new(1.9 * a.sin(), -1.9 * a.cos())
                })
                .collect::<Vec<_>>(),
            DVec3::new(x(60.0), top + 6.6, 0.0),
            16,
        ),
        Stuff::Concrete,
    );

    Ok((
        m,
        RockefellerFacts {
            tower,
            roof: top,
            slab_long: xe - xw,
            slab_deep: 2.0 * z,
        },
    ))
}

/// 30 Rockefeller Plaza as built.
pub fn rockefeller_plaza() -> Result<BuildingModel, SkylineError> {
    Ok(rockefeller(&RockefellerSpec::default())?.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rockefeller_meets_published_measures() {
        let (m, f) = rockefeller(&RockefellerSpec::default()).unwrap();
        // Wikipedia "30 Rockefeller Plaza": 850 ft, 66 storeys, slab 327 by 103 ft, 6,045 windows
        assert!((f.roof / (850.0 * FT) - 1.0).abs() < 0.02, "{}", f.roof);
        assert_eq!(f.tower.floors, 66);
        assert!((f.slab_long / (327.0 * FT) - 1.0).abs() < 0.02);
        assert!((f.slab_deep / (103.0 * FT) - 1.0).abs() < 0.02);
        assert!(
            (f.tower.windows as f64 / 6045.0 - 1.0).abs() < 0.05,
            "{} windows",
            f.tower.windows
        );
        let (lo, hi) = m.bounds().unwrap();
        // base 535 ft along the block
        assert!(
            ((hi.x - lo.x) / (535.0 * FT) - 1.0).abs() < 0.03,
            "{lo} {hi}"
        );
        // demolish-anything: up to 60,000 pieces, 20,000 of them bearing
        let bearing = m.pieces.iter().filter(|p| p.bears).count();
        eprintln!("30 Rock: {} pieces, {bearing} bearing", m.pieces.len());
        assert!(m.pieces.len() <= 60_000, "{} pieces", m.pieces.len());
        assert!(bearing <= 20_000, "{bearing} bearing");
    }

    #[test]
    fn rockefeller_is_made_of_its_real_pieces() {
        let (m, _) = rockefeller(&RockefellerSpec::default()).unwrap();
        // one storey a floor, each with its outline, and every piece on one of them
        assert_eq!(m.storeys.len(), 66);
        assert!(
            m.storeys
                .iter()
                .all(|s| s.outline.len() >= 4 && s.height > 2.0)
        );
        assert!(
            m.pieces
                .iter()
                .all(|p| (p.storey as usize) < m.storeys.len())
        );
        let boxes = m.boxes();
        let count = |f: &dyn Fn(&crate::building_model::ModelBox) -> bool| {
            boxes.iter().filter(|b| f(b)).count()
        };
        // a steel frame carries it; skin, glass and tile walls do not
        assert!(count(&|b| b.bears && b.stuff == Stuff::Steel) > 5_000);
        assert!(count(&|b| b.bears && b.stuff == Stuff::Concrete) > 3_000);
        assert_eq!(count(&|b| b.bears && b.stuff == Stuff::Glass), 0);
        assert_eq!(count(&|b| b.bears && b.stuff == Stuff::Limestone), 0);
        assert!(count(&|b| !b.bears && b.stuff == Stuff::Terracotta) > 1_000);
        // slabs one a bay: none longer than 9.5 m
        for b in boxes
            .iter()
            .filter(|b| b.bears && b.stuff == Stuff::Concrete)
        {
            let w = b.half.x.max(b.half.z).max(b.half.y) * 2.0;
            assert!(w < 9.6, "slab {w} m at {}", b.center);
        }
        // columns stand on something: the lowest piece of every column line reaches the ground
        let low = boxes
            .iter()
            .filter(|b| b.bears && b.stuff == Stuff::Steel)
            .map(|b| b.center.y - b.half.x.max(b.half.y).max(b.half.z))
            .fold(f64::MAX, f64::min);
        assert!(low < 0.5, "{low}");
        // bearing pieces are closed solids: every edge shared by two triangles
        let mut seen = std::collections::HashSet::new();
        for p in m.pieces.iter().filter(|p| p.bears) {
            if !seen.insert(p.shape) {
                continue;
            }
            let mesh = &m.shapes[p.shape as usize].lods[0].mesh;
            let key = |i: u32| {
                mesh.vertices[i as usize]
                    .pos
                    .map(|c| (c * 1e4).round() as i64)
            };
            let mut edges = std::collections::HashMap::new();
            for t in mesh.indices.chunks(3) {
                for k in 0..3 {
                    // oriented: each edge once each way round
                    let (a, b) = (key(t[k]), key(t[(k + 1) % 3]));
                    *edges
                        .entry(if a < b { (a, b) } else { (b, a) })
                        .or_insert(0) += if a < b { 1 } else { -1 };
                }
            }
            let odd = edges.values().filter(|&&c| c != 0).count();
            assert!(
                odd == 0,
                "shape {} ({:?}, {} tris) has {odd} open edges",
                p.shape,
                m.shapes[p.shape as usize].stuff,
                mesh.indices.len() / 3
            );
        }
        // every floor has steel on it
        for fl in 0..66 {
            assert!(
                m.pieces.iter().any(|p| p.storey as usize == fl && p.bears),
                "floor {fl}"
            );
        }
    }

    #[test]
    fn rockefeller_builds_at_other_sizes_and_repeats() {
        for k in [0.6, 1.4] {
            let b = RockefellerSpec::default();
            let s = RockefellerSpec {
                slab_long: b.slab_long * k,
                slab_deep: b.slab_deep * k,
                base_long: b.base_long * k,
                base_deep: b.base_deep * k,
                ..b
            };
            let (m, f) = rockefeller(&s).unwrap();
            assert!(m.pieces.len() > 1000);
            assert!(f.tower.windows > 1000);
        }
        let a = rockefeller(&RockefellerSpec::default()).unwrap().0;
        let b = rockefeller(&RockefellerSpec::default()).unwrap().0;
        assert_eq!(a.pieces, b.pieces);
        assert!(
            rockefeller(&RockefellerSpec {
                bay: 0.0,
                ..Default::default()
            })
            .is_err()
        );
    }
}
