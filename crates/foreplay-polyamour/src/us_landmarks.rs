// SPDX-License-Identifier: MPL-2.0
//! The Washington and New York sets: the landmarks of the National Mall and of New York
//! harbour, each built from published measurements.

use crate::dc_lincoln_memorial::{LincolnSpec, lincoln_memorial};
use crate::dc_capitol::{CapitolSpec, capitol};
use crate::dc_jefferson_memorial::{JeffersonSpec, jefferson_memorial};
use crate::dc_supreme_court::{CourtSpec, supreme_court};
use crate::dc_washington_monument::{MonumentSpec, washington_monument};
use crate::landmark_set::{Landmark, built};
use crate::nyc_brooklyn_bridge::{BrooklynSpec, brooklyn_bridge};
use crate::nyc_city_hall::{CityHallSpec, city_hall};
use crate::nyc_federal_hall::{FederalHallSpec, federal_hall};
use crate::nyc_grand_central::{GrandCentralSpec, grand_central};
use crate::nyc_library::{LibrarySpec, public_library};
use crate::nyc_statue_of_liberty::{LibertySpec, statue_of_liberty};

/// Washington, D.C. (the White House is in the Classical set).
pub const WASHINGTON: &[Landmark] = &[
    Landmark {
        id: "washington_monument",
        name: "Washington Monument",
        place: "Washington",
        year: 1884,
        style: "Egyptian Revival obelisk",
        build: || built(washington_monument(&MonumentSpec::default())),
    },
    Landmark {
        id: "lincoln_memorial",
        name: "Lincoln Memorial",
        place: "Washington",
        year: 1922,
        style: "Greek Revival",
        build: || built(lincoln_memorial(&LincolnSpec::default())),
    },
    Landmark {
        id: "supreme_court",
        name: "Supreme Court Building",
        place: "Washington",
        year: 1935,
        style: "Neoclassical",
        build: || built(supreme_court(&CourtSpec::default())),
    },
    Landmark {
        id: "jefferson_memorial",
        name: "Thomas Jefferson Memorial",
        place: "Washington",
        year: 1943,
        style: "Neoclassical",
        build: || built(jefferson_memorial(&JeffersonSpec::default())),
    },
    Landmark {
        id: "capitol",
        name: "United States Capitol",
        place: "Washington",
        year: 1868,
        style: "Neoclassical",
        build: || built(capitol(&CapitolSpec::default())),
    },
];

/// New York.
pub const NEW_YORK: &[Landmark] = &[
    Landmark {
        id: "statue_of_liberty",
        name: "Statue of Liberty",
        place: "New York",
        year: 1886,
        style: "Neoclassical colossus",
        build: || statue_of_liberty(&LibertySpec::default()),
    },
    Landmark {
        id: "brooklyn_bridge",
        name: "Brooklyn Bridge",
        place: "New York",
        year: 1883,
        style: "Gothic Revival suspension bridge",
        build: || built(brooklyn_bridge(&BrooklynSpec::default()).map(|r| r.0)),
    },
    Landmark {
        id: "federal_hall",
        name: "Federal Hall",
        place: "New York",
        year: 1842,
        style: "Greek Revival",
        build: || built(federal_hall(&FederalHallSpec::default())),
    },
    Landmark {
        id: "new_york_city_hall",
        name: "New York City Hall",
        place: "New York",
        year: 1812,
        style: "French Renaissance and Federal",
        build: || city_hall(&CityHallSpec::default()),
    },
    Landmark {
        id: "new_york_public_library",
        name: "New York Public Library",
        place: "New York",
        year: 1911,
        style: "Beaux-Arts",
        build: || public_library(&LibrarySpec::default()),
    },
    Landmark {
        id: "grand_central_terminal",
        name: "Grand Central Terminal",
        place: "New York",
        year: 1913,
        style: "Beaux-Arts",
        build: || grand_central(&GrandCentralSpec::default()),
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_model::Stuff;
    use crate::building_model::BuildingModel;
    use crate::nyc_liberty_figure::FigureSpec;
    use bevy_math::DVec3;

    const FT: f64 = 0.3048;
    const IN: f64 = 0.0254;

    fn size(m: &BuildingModel) -> DVec3 {
        let (lo, hi) = m.bounds().expect("empty model");
        hi - lo
    }

    fn near(what: &str, got: f64, want: f64) {
        let e = (got - want).abs() / want;
        assert!(e < 0.02, "{what}: built {got:.3} m, published {want:.3} m ({:.1}% off)", e * 100.0);
    }

    fn top(m: &BuildingModel) -> f64 {
        m.bounds().unwrap().1.y
    }

    /// NPS: 555 ft 5 1/8 in tall, 55 ft 1 1/2 in square at the base.
    #[test]
    fn washington_monument_matches_nps() {
        let m = washington_monument(&MonumentSpec::default()).unwrap();
        near("height", top(&m), 555.0 * FT + 5.125 * IN);
        // the foundation under the ground is wider; measure the shaft a metre up
        let mut w: f64 = 0.0;
        for b in m.boxes().iter().filter(|b| (b.center.y - 1.5).abs() < 0.5) {
            let ext = b.axes[0].x.abs() * b.half.x + b.axes[1].x.abs() * b.half.y + b.axes[2].x.abs() * b.half.z;
            w = w.max(b.center.x.abs() + ext);
        }
        near("base", 2.0 * w, 55.0 * FT + 1.5 * IN);
        assert!(m.pieces.len() <= 40_000);
    }

    /// NPS: 189.7 by 118.5 ft, 99 ft tall, 36 columns 44 ft high; terrace 257 by 187 ft.
    #[test]
    fn lincoln_memorial_matches_nps() {
        let m = lincoln_memorial(&LincolnSpec::default()).unwrap();
        near("height", top(&m), 99.0 * FT);
        let s = size(&m);
        near("terrace", s.x.max(s.z), 257.0 * FT);
        assert!(m.pieces.len() <= 40_000);
    }

    /// NPS: ground to torch 305 ft 1 in; pedestal 89 ft; statue heel to torch 151 ft 1 in.
    #[test]
    fn statue_of_liberty_matches_nps() {
        let m = statue_of_liberty(&LibertySpec::default()).unwrap();
        near("ground to torch", top(&m), 305.0 * FT + IN);
        assert!(m.pieces.len() <= 40_000);
    }

    /// AOC / Wikipedia: about 92 ft high, the west front 304 ft wide.
    #[test]
    fn supreme_court_matches_published() {
        let m = supreme_court(&CourtSpec::default()).unwrap();
        near("height", top(&m), 92.0 * FT);
        let mut w: f64 = 0.0;
        for b in m.boxes().iter().filter(|b| (b.center.y - 3.0).abs() < 0.4) {
            let ext = b.axes[0].x.abs() * b.half.x + b.axes[1].x.abs() * b.half.y + b.axes[2].x.abs() * b.half.z;
            w = w.max(b.center.x.abs() + ext);
        }
        near("width", 2.0 * w, 304.0 * FT);
        assert!(m.pieces.len() <= 40_000, "{} pieces", m.pieces.len());
    }

    /// Wikipedia / NPS: about 165 ft across; 129 ft high (commonly quoted).
    #[test]
    fn jefferson_memorial_matches_published() {
        let s = JeffersonSpec::default();
        let m = jefferson_memorial(&s).unwrap();
        near("height", top(&m), 129.0 * FT);
        let step = s.floor - 0.21 * (s.diameter / (165.0 * FT));
        let mut w: f64 = 0.0;
        for b in m.boxes().iter().filter(|b| (b.center.y - step).abs() < 0.05) {
            let ext = b.axes[0].x.abs() * b.half.x + b.axes[1].x.abs() * b.half.y + b.axes[2].x.abs() * b.half.z;
            w = w.max(b.center.x.abs() + ext);
        }
        near("diameter", 2.0 * w, 165.0 * FT);
        assert!(m.pieces.len() <= 40_000, "{} pieces", m.pieces.len());
    }

    /// Architect of the Capitol: 751 ft 4 in long; 288 ft from the East Front Plaza to the top of
    /// Freedom; the dome 135 ft across outside.
    #[test]
    fn capitol_matches_aoc() {
        let s = CapitolSpec::default();
        let m = capitol(&s).unwrap();
        near("height", top(&m), 288.0 * FT);
        let (lo, hi) = m.bounds().unwrap();
        near("length", hi.x - lo.x, 751.33 * FT);
        // the peristyle's pedestal ring, just over its foot
        let mut r: f64 = 0.0;
        for b in m.boxes().iter().filter(|b| b.stuff == Stuff::CastIron && b.center.y > 24.3 && b.center.y < 25.7) {
            let ext = b.axes[0].abs() * b.half.x + b.axes[1].abs() * b.half.y + b.axes[2].abs() * b.half.z;
            r = r.max((b.center.x.abs() + ext.x).max(b.center.z.abs() + ext.z));
        }
        near("dome", 2.0 * r, 135.0 * FT);
        assert!(m.pieces.len() <= 40_000, "{} pieces", m.pieces.len());
    }

    #[test]
    fn sizes_forty_percent_off_still_build() {
        for k in [0.6, 1.4] {
            let d = MonumentSpec::default();
            let mo = MonumentSpec {
                base: d.base * k,
                top: d.top * k,
                shaft: d.shaft * k,
                pyramidion: d.pyramidion * k,
                wall_foot: d.wall_foot * k,
                hollow_foot: d.hollow_foot * k,
                hollow_upper: d.hollow_upper * k,
                first_stage: d.first_stage * k,
                ..d
            };
            washington_monument(&mo).unwrap_or_else(|e| panic!("monument x{k}: {e}"));

            let d = LincolnSpec::default();
            let li = LincolnSpec {
                length: d.length * k,
                width: d.width * k,
                height: d.height * k,
                column_height: d.column_height * k,
                diameter: d.diameter * k,
                terrace: d.terrace * k,
                terrace_height: d.terrace_height * k,
                inner_height: d.inner_height * k,
                inner_diameter: d.inner_diameter * k,
                // a hair under, so float rounding stays inside the cella
                chamber: d.chamber * k * 0.999,
                ..d
            };
            lincoln_memorial(&li).unwrap_or_else(|e| panic!("lincoln x{k}: {e}"));

            let d = LibertySpec::default();
            let lb = LibertySpec {
                figure: FigureSpec { height: d.figure.height * k, ..d.figure },
                statue: d.statue * k,
                pedestal: d.pedestal * k,
                pedestal_foot: d.pedestal_foot * k,
                pedestal_top: d.pedestal_top * k,
                foundation: d.foundation * k,
                tablet: d.tablet * k,
                star: (d.star.0, d.star.1 * k, d.star.2 * k),
                ..d
            };
            statue_of_liberty(&lb).unwrap_or_else(|e| panic!("liberty x{k}: {e}"));

            let d = CourtSpec::default();
            let sc = CourtSpec {
                length: d.length * k,
                width: d.width * k,
                height: d.height * k,
                temple: d.temple * k,
                column_height: d.column_height * k,
                diameter: d.diameter * k,
                podium: d.podium * k,
                wing_height: d.wing_height * k,
                ..d
            };
            supreme_court(&sc).unwrap_or_else(|e| panic!("court x{k}: {e}"));

            let d = JeffersonSpec::default();
            let jf = JeffersonSpec {
                diameter: d.diameter * k,
                height: d.height * k,
                column: d.column * k,
                column_height: d.column_height * k,
                bay: d.bay * k,
                chamber: d.chamber * k,
                floor: d.floor * k,
                ..d
            };
            jefferson_memorial(&jf).unwrap_or_else(|e| panic!("jefferson x{k}: {e}"));

            let c = CapitolSpec::default();
            let cs = CapitolSpec {
                length: c.length * k,
                height: c.height * k,
                dome_diameter: c.dome_diameter * k,
                basement: c.basement * k,
                column_height: c.column_height * k,
                diameter: c.diameter * k,
                ..c
            };
            capitol(&cs).unwrap_or_else(|e| panic!("capitol x{k}: {e}"));
        }
    }

    #[test]
    fn same_input_same_output() {
        for l in WASHINGTON.iter().chain(NEW_YORK) {
            let a = (l.build)().unwrap();
            let b = (l.build)().unwrap();
            assert_eq!(a.pieces.len(), b.pieces.len(), "{}", l.id);
            assert_eq!(a.bounds(), b.bounds(), "{}", l.id);
            assert_eq!(a.triangles(0), b.triangles(0), "{}", l.id);
        }
    }
}

#[cfg(test)]
mod solids_probe {
    use crate::building_pieces::PieceMesh;
    use std::collections::{BTreeMap, HashMap};

    pub fn open_edges(m: &PieceMesh) -> usize {
        let key = |i: u32| {
            let p = m.vertices[i as usize].pos;
            [(p[0] * 1e4).round() as i64, (p[1] * 1e4).round() as i64, (p[2] * 1e4).round() as i64]
        };
        let mut e: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
        for t in m.indices.chunks_exact(3) {
            for k in 0..3 {
                let (a, b) = (key(t[k]), key(t[(k + 1) % 3]));
                if a == b {
                    continue;
                }
                *e.entry(if a < b { (a, b) } else { (b, a) }).or_default() += 1;
            }
        }
        e.values().filter(|&&c| c != 2).count()
    }

    #[test]
    #[ignore]
    fn which_pieces_are_open() {
        for l in super::WASHINGTON.iter().chain(super::NEW_YORK.iter()).filter(|l| std::env::var("SHOW").map_or(true, |v| v == l.id)) {
            let m = (l.build)().unwrap();
            let shut: Vec<usize> = m.shapes.iter().map(|s| if crate::us_stone::is_closed(&s.lods[0].mesh) { 0 } else { open_edges(&s.lods[0].mesh).max(1) }).collect();
            let mut by: BTreeMap<String, (usize, usize)> = BTreeMap::new();
            for p in &m.pieces {
                let s = &m.shapes[p.shape as usize];
                let e = by.entry(format!("{:?}", s.stuff)).or_default();
                e.0 += 1;
                if shut[p.shape as usize] > 0 {
                    e.1 += 1;
                }
            }
            println!("{} {} pieces: {:?}", l.id, m.pieces.len(), by.iter().filter(|(_, v)| v.1 > 0).collect::<Vec<_>>());
            if std::env::var("SHOW").map_or(false, |v| v == l.id) {
                println!("  storeys {} contacts {}", m.storeys.len(), m.contacts.len());
                for b in m.boxes().iter().filter(|b| b.half.max_element() > 4.5) {
                    println!("  big {:?} bears {} half {:.1?} at {:.1?}", b.stuff, b.bears, b.half, b.center);
                }
                let mut seen = std::collections::HashSet::new();
                for p in &m.pieces {
                    let s = &m.shapes[p.shape as usize];
                    if shut[p.shape as usize] > 0 && seen.insert(p.shape) {
                        println!("  open {:?} verts {} open {} size {:.2?} at {:.1?}", s.stuff, s.lods[0].mesh.vertices.len(), shut[p.shape as usize], s.hi - s.lo, [p.m[0][3], p.m[1][3], p.m[2][3]]);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod hold_probe {
    use crate::demolish::{Held, Structure, gap};
    #[test]
    #[ignore = "probe"]
    fn why_not_held() {
        for l in super::WASHINGTON.iter().chain(super::NEW_YORK.iter()).filter(|l| std::env::var("SHOW").map_or(false, |v| v == l.id)) {
            let m = (l.build)().unwrap();
            let s = Structure::of(&m);
            println!("{} ground {:.2}", l.id, s.ground);
            let held: Vec<usize> = (0..s.boxes.len()).filter(|&i| !matches!(s.held[i], Held::Not)).collect();
            let mut by: std::collections::BTreeMap<String, usize> = Default::default();
            let mut shown = 0;
            let step: usize = std::env::var("STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
            for (i, b) in s.boxes.iter().enumerate().filter(|(i, b)| b.bears && s.held[*i] == Held::Not) {
                *by.entry(format!("{:?} y{:.0}", b.stuff, (b.center.y / 10.0).floor() * 10.0)).or_default() += 1;
                if shown % step == 0 {
                    let near = held.iter().map(|&j| (gap(b, &s.boxes[j]), j)).fold((f64::MAX, 0), |a, c| if c.0 < a.0 { c } else { a });
                    let nb = &s.boxes[near.1];
                    println!("  free {i} {:?} c {:.2?} h {:.2?} | nearest held {} {:?} gap {:.3} c {:.2?} h {:.2?}", b.stuff, b.center, b.half, near.1, nb.stuff, near.0, nb.center, nb.half);
                }
                shown += 1;
            }
            println!("  {by:?}");
            let hung: Vec<usize> = (0..s.boxes.len()).filter(|&i| !s.boxes[i].bears && s.held[i] == Held::Not).collect();
            for &i in hung.iter().step_by((hung.len() / 6).max(1)) {
                let b = &s.boxes[i];
                println!("  hung-free {i} {:?} c {:.2?} h {:.2?}", b.stuff, b.center, b.half);
            }
        }
    }
}

#[cfg(test)]
mod lump_probe {
    #[test]
    #[ignore = "probe"]
    fn lumps() {
        for l in super::WASHINGTON.iter().chain(super::NEW_YORK.iter()).filter(|l| std::env::var("SHOW").map_or(false, |v| v == l.id)) {
            let m = (l.build)().unwrap();
            for (i, b) in m.boxes().iter().enumerate() {
                let mut h = b.half.to_array();
                h.sort_by(f64::total_cmp);
                if b.bears && h[1] > 7.0 {
                    println!("  lump {i} {:?} c {:.2?} h {:.2?}", b.stuff, b.center, b.half);
                }
            }
        }
    }
}
