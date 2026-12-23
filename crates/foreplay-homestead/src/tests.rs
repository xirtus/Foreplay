// SPDX-License-Identifier: MPL-2.0
use crate::plan::{HouseBrief, HouseForm, house};
use bevy_math::Vec3;
use foreplay_hometown::layout::unreachable;
use foreplay_hometown::model::*;

fn briefs() -> Vec<HouseBrief> {
    let mut v = Vec::new();
    for form in [
        HouseForm::Colonial,
        HouseForm::Ranch,
        HouseForm::Victorian,
        HouseForm::Shop,
    ] {
        for (k, scale) in [0.85, 1.0, 1.1, 1.3].into_iter().enumerate() {
            let b = HouseBrief::new(form);
            v.push(HouseBrief {
                width: b.width * scale,
                depth: b.depth * scale,
                garage: k as u32,
                mirror: k % 2 == 1,
                seed: k as u64 + 1,
                ..b
            });
        }
    }
    v
}

#[test]
fn every_house_is_sound_and_every_room_has_a_door() {
    for brief in briefs() {
        let b = house(&brief);
        assert_eq!(b.problems(), Vec::<String>::new(), "{brief:?}");
        for (s, st) in b.storeys.iter().enumerate() {
            let lost: Vec<_> = unreachable(st)
                .iter()
                .map(|id| b.room(*id).map(|r| r.1.kind))
                .collect();
            assert!(
                lost.is_empty(),
                "{brief:?} storey {s}: no way into {lost:?}"
            );
            let rooms: f64 = st.rooms.iter().map(Room::area).sum();
            let floor: f64 = st.outlines.iter().map(|o| signed_area(o)).sum();
            assert!(
                (rooms - floor).abs() < 1e-6,
                "{brief:?} storey {s}: rooms {rooms} floor {floor}"
            );
            for w in &st.walls {
                for p in w.openings.windows(2) {
                    assert!(
                        p[0].along + p[0].width / 2.0 + 0.1 < p[1].along - p[1].width / 2.0,
                        "{brief:?} storey {s}: openings overlap {p:?}"
                    );
                }
            }
            for r in &st.rooms {
                let lit = st.walls.iter().any(|w| {
                    w.sides.contains(&r.id)
                        && w.openings.iter().any(|o| {
                            o.style.is_window() || o.style == OpeningStyle::SlidingGlassDoor
                        })
                });
                let needs = matches!(
                    r.kind,
                    RoomKind::Living
                        | RoomKind::Bedroom
                        | RoomKind::Kitchen
                        | RoomKind::Dining
                        | RoomKind::Office
                );
                assert!(lit || !needs, "{brief:?}: {:?} has no window", r.kind);
            }
        }
    }
}

#[test]
fn rooms_are_furnished_for_their_use() {
    use ItemKind as I;
    use RoomKind as K;
    for brief in briefs() {
        for r in house(&brief).storeys.iter().flat_map(|s| &s.rooms) {
            let has = |k: I| r.items.iter().any(|i| i.kind == k);
            let ok = match r.kind {
                K::Bathroom => has(I::Toilet) && has(I::Basin),
                K::Kitchen => {
                    has(I::Fridge) && has(I::BaseCabinet) && has(I::Stove) && has(I::Sink)
                }
                K::Bedroom => has(I::Bed),
                K::Living => has(I::Sofa) && (has(I::Television) || has(I::Fireplace)),
                K::Dining => has(I::DiningTable),
                _ => true,
            };
            assert!(
                ok,
                "{brief:?} {:?} {:?}: {:?}",
                r.kind,
                r.bounds(),
                r.items.iter().map(|i| i.kind).collect::<Vec<_>>()
            );
        }
    }
}

/// Whole dressed houses: every board, brick, leg and pane is a closed solid that can be sawn or
/// broken, and nothing is thrown to infinity.
#[test]
fn every_piece_of_a_dressed_house_is_closed() {
    use crate::dress::{DressOptions, dress};
    for brief in [
        HouseBrief {
            seed: 1,
            ..HouseBrief::new(HouseForm::Colonial)
        },
        HouseBrief {
            seed: 2,
            ..HouseBrief::new(HouseForm::Ranch)
        },
        HouseBrief::new(HouseForm::Victorian),
        // one of each trade
        HouseBrief::new(HouseForm::Shop),
        HouseBrief {
            seed: 2,
            ..HouseBrief::new(HouseForm::Shop)
        },
        HouseBrief {
            seed: 3,
            ..HouseBrief::new(HouseForm::Shop)
        },
        HouseBrief {
            seed: 4,
            ..HouseBrief::new(HouseForm::Shop)
        },
        HouseBrief {
            seed: 5,
            ..HouseBrief::new(HouseForm::Shop)
        },
    ] {
        let m = dress(
            &house(&brief),
            &DressOptions {
                plants: false,
                ..DressOptions::default()
            },
        );
        for (t, &p) in m.triangles.iter().zip(&m.piece_of) {
            assert!(
                t.iter()
                    .all(|&i| m.positions[i as usize].is_finite()
                        && m.normals[i as usize].is_finite()),
                "{:?}",
                m.pieces[p as usize]
            );
        }
        let bad = m.open_pieces();
        let mut looks: Vec<String> = bad
            .iter()
            .map(|&p| {
                let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
                for (t, _) in m
                    .triangles
                    .iter()
                    .zip(&m.piece_of)
                    .filter(|(_, q)| **q == p)
                {
                    for i in t {
                        lo = lo.min(m.positions[*i as usize]);
                        hi = hi.max(m.positions[*i as usize]);
                    }
                }
                format!(
                    "{:?} {:?} from {lo} to {hi}",
                    m.pieces[p as usize].look, m.pieces[p as usize].owner
                )
            })
            .collect();
        looks.sort();
        looks.dedup();
        assert!(
            bad.is_empty(),
            "{:?}: {} of {} pieces are open: {:#?}",
            brief.form,
            bad.len(),
            m.pieces.len(),
            &looks[..looks.len().min(12)]
        );
    }
}

/// The finishes as parts: each box holds the piece it moves, and all of it hangs on the house.
#[test]
fn the_finishes_hang_on_the_house() {
    use crate::breakable::breakable;
    use crate::dress::DressOptions;
    use foreplay_hometown::frame::Detail;
    use foreplay_hometown::parts::GROUND;
    for (seed, form) in [
        (1, HouseForm::Colonial),
        (2, HouseForm::Ranch),
        (1, HouseForm::Victorian),
        (1, HouseForm::Shop),
    ] {
        let b = house(&HouseBrief {
            seed,
            ..HouseBrief::new(form)
        });
        let h = breakable(&b, Detail::for_building(&b), &DressOptions::default());
        let m = &h.skin.mesh;
        let mut part = vec![usize::MAX; m.pieces.len()];
        for (k, &p) in h.skin.piece.iter().enumerate() {
            part[p as usize] = k;
        }
        for (t, &p) in m.triangles.iter().zip(&m.piece_of) {
            let Some(q) = h.skin.parts.get(part[p as usize]) else {
                continue;
            };
            for i in t {
                let at = q.rotation.inverse() * (m.positions[*i as usize] - q.center);
                assert!(
                    (at.abs() - q.half).max_element() < 2e-3,
                    "{:?} sticks out of its box: {at} of {}",
                    m.pieces[p as usize],
                    q.half
                );
            }
        }
        let mut kinds = std::collections::BTreeMap::<String, usize>::new();
        for &p in &h.skin.piece {
            *kinds
                .entry(format!("{:?}", m.pieces[p as usize].look))
                .or_default() += 1;
        }
        let adrift: Vec<_> = h
            .frame
            .joints
            .iter()
            .filter(|j| j.a as usize >= h.first && j.b == GROUND && j.at.z > 0.4)
            .map(|j| {
                let k = j.a as usize - h.first;
                (m.pieces[h.skin.piece[k] as usize].look, j.at)
            })
            .collect();
        println!(
            "{form:?}: {} parts, {} finishes {kinds:?}, {} adrift {:?}",
            h.first,
            h.skin.parts.len(),
            adrift.len(),
            &adrift[..adrift.len().min(12)]
        );
        assert!(adrift.is_empty(), "{adrift:?}");
    }
}
