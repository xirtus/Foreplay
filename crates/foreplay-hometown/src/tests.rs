// SPDX-License-Identifier: MPL-2.0
use crate::layout::{Brief, plan, unreachable};
use crate::model::*;

fn all() -> impl Iterator<Item = Brief> {
    Usage::ALL.into_iter().flat_map(|u| (1..4).map(move |seed| Brief { seed, ..Brief::new(u) }))
}

#[test]
fn every_usage_plans_soundly() {
    for brief in all() {
        let b = plan(&brief);
        assert_eq!(b.problems(), Vec::<String>::new(), "{:?}", brief.usage);
        for (s, st) in b.storeys.iter().enumerate() {
            let rooms: f64 = st.rooms.iter().map(Room::area).sum();
            assert!((rooms - brief.width * brief.depth).abs() < 1e-6, "{:?} {s}: rooms leave gaps", brief.usage);
            let lost = unreachable(st);
            assert!(lost.is_empty(), "{:?} storey {s}: {} rooms without a door", brief.usage, lost.len());
        }
        eprintln!("{:?}: {} rooms, {} items", brief.usage, b.storeys.iter().map(|s| s.rooms.len()).sum::<usize>(), b.item_count());
    }
}

#[test]
fn odd_sizes_still_plan() {
    for u in Usage::ALL {
        for (w, d, rooms) in [(8.0, 8.0, None), (14.0, 9.0, Some(1)), (50.0, 24.0, Some(14)), (12.5, 30.0, Some(6))] {
            let b = plan(&Brief { width: w, depth: d, rooms, storeys: 3, ..Brief::new(u) });
            assert_eq!(b.problems(), Vec::<String>::new(), "{u:?} {w}x{d}");
            for st in &b.storeys {
                assert!(unreachable(st).is_empty(), "{u:?} {w}x{d} {rooms:?}");
            }
        }
    }
}

#[test]
fn same_brief_same_building() {
    let brief = Brief::new(Usage::Office);
    assert_eq!(plan(&brief), plan(&brief));
}

#[test]
fn every_room_that_should_have_things_has_them() {
    use ItemKind as I;
    use RoomKind as K;
    for brief in all() {
        let b = plan(&brief);
        for r in b.storeys.iter().flat_map(|s| &s.rooms) {
            let has = |k: I| r.items.iter().any(|i| i.kind == k);
            let ok = match r.kind {
                K::Bathroom | K::Toilets => has(I::Toilet) && has(I::Basin),
                K::Kitchen => has(I::Fridge) && has(I::BaseCabinet),
                K::Bedroom | K::HotelRoom => has(I::Bed),
                K::Office | K::OpenOffice => has(I::Desk) && (has(I::Monitor) || has(I::Laptop)),
                K::Living => has(I::Sofa) && has(I::Television),
                K::Meeting => has(I::MeetingTable) && has(I::Chair),
                K::Classroom => has(I::Desk) && has(I::Whiteboard),
                _ => true,
            };
            assert!(ok, "{:?} {:?} {:?} {:?}", brief.usage, r.kind, r.outline, r.items.iter().map(|i| i.kind).collect::<Vec<_>>());
        }
    }
}

#[test]
fn frames_have_everything_and_nothing_is_loose() {
    use crate::frame::{Detail, build};
    use crate::parts::{GROUND, PartKind as P};
    for u in Usage::ALL {
        let b = plan(&Brief::new(u));
        let t = std::time::Instant::now();
        let f = build(&b, Detail::for_building(&b));
        let ms = t.elapsed().as_millis();
        // everything hangs together with the ground
        let mut up: Vec<u32> = (0..f.parts.len() as u32).collect();
        fn root(up: &mut [u32], mut i: u32) -> u32 {
            while up[i as usize] != i {
                up[i as usize] = up[up[i as usize] as usize];
                i = up[i as usize];
            }
            i
        }
        let mut grounded = Vec::new();
        for j in &f.joints {
            if j.b == GROUND {
                grounded.push(j.a);
            } else {
                let (a, b) = (root(&mut up, j.a), root(&mut up, j.b));
                up[a as usize] = b;
            }
        }
        let g: std::collections::HashSet<u32> = grounded.iter().map(|&i| root(&mut up, i)).collect();
        let mut loose = std::collections::BTreeMap::new();
        for i in 0..f.parts.len() as u32 {
            if !g.contains(&root(&mut up, i)) {
                *loose.entry(name(&b, &f.parts[i as usize])).or_insert(0) += 1;
            }
        }
        assert!(loose.is_empty(), "{u:?} has loose parts: {loose:?}");
        let mut n = std::collections::BTreeMap::new();
        for p in &f.parts {
            *n.entry(format!("{:?}", p.kind)).or_insert(0) += 1;
        }
        eprintln!("{u:?}: {} parts {} joints {:.0} t, {ms} ms, loose {loose:?}\n   {n:?}", f.parts.len(), f.joints.len(), f.mass() / 1000.0);
        for k in [P::Drywall, P::Glass, P::Item, P::FloorFinish, P::Ceiling, P::Wire] {
            assert!(f.parts.iter().any(|p| p.kind == k), "{u:?} has no {k:?}");
        }
    }
}

fn name(b: &Building, p: &crate::parts::Part) -> String {
    let item = b.storeys.iter().flat_map(|s| &s.rooms).flat_map(|r| r.items.iter().map(move |i| (r.kind, i))).find(|(_, i)| i.id == p.owner.item);
    match item {
        Some((r, i)) => format!("{:?} in {r:?}", i.kind),
        None => format!("{:?} {:?}", p.kind, p.material),
    }
}

mod edits {
    use super::*;
    use crate::edit::{Edit, Project, Target, pick};
    use crate::frame::{Detail, build};
    use bevy_math::Vec3;

    fn find(p: &Project, s: usize, k: RoomKind) -> Id {
        p.building.storeys[s].rooms.iter().find(|r| r.kind == k).unwrap_or_else(|| panic!("no {k:?}")).id
    }

    #[test]
    fn a_click_goes_from_the_thing_to_the_building() {
        let p = Project::new(Brief::new(Usage::House));
        let f = build(&p.building, Detail::for_building(&p.building));
        let room = p.building.room(find(&p, 0, RoomKind::Living)).expect("room").1;
        let sofa = room.items.iter().find(|i| i.kind == ItemKind::Sofa).expect("sofa");
        let at = Vec3::new(sofa.position[0] as f32, sofa.position[1] as f32, p.building.storeys[0].elevation as f32);
        let from = at + Vec3::Z * 1.8;
        let hit = pick(&f.parts, from, Vec3::NEG_Z, |_| false).expect("a hit");
        let ladder = Target::ladder(&p.building, &f.parts, &hit, Vec3::NEG_Z);
        assert!(matches!(ladder[0], Target::Item(_)), "{ladder:?}");
        assert_eq!(ladder[1..], [Target::Room(room.id), Target::Storey(0), Target::Building]);
        // from the street, the wall means the room behind it
        let hit = pick(&f.parts, Vec3::new(1.0, -20.0, 2.6), Vec3::Y, |_| false).expect("the front");
        let ladder = Target::ladder(&p.building, &f.parts, &hit, Vec3::Y);
        assert!(matches!(ladder[0], Target::Room(_)), "{ladder:?}");
        for t in ladder {
            assert!(f.parts.iter().any(|q| t.holds(&p.building, q)), "{t:?} holds nothing");
            assert!(!p.title(t).is_empty());
        }
    }

    #[test]
    fn rooms_can_be_emptied_changed_divided_and_joined() {
        let mut p = Project::new(Brief::new(Usage::House));
        let start = p.building.clone();
        let living = find(&p, 0, RoomKind::Living);
        p.apply(&Edit::Empty(Target::Room(living))).expect("empty");
        assert!(p.building.room(living).expect("room").1.items.iter().all(|i| i.kind == ItemKind::CeilingLight));
        p.apply(&Edit::RoomKind(living, RoomKind::Office)).expect("an office");
        assert!(p.building.room(living).expect("room").1.items.iter().any(|i| i.kind == ItemKind::Desk));
        let n = p.building.storeys[0].rooms.len();
        p.apply(&Edit::Split { room: living, across: false, at: 0.5 }).expect("divide");
        assert_eq!(p.building.storeys[0].rooms.len(), n + 1);
        let new = p.building.storeys[0].rooms.last().expect("new").id;
        p.apply(&Edit::Merge(living, new)).expect("join");
        assert_eq!(p.building.storeys[0].rooms.len(), n);
        assert_eq!(p.building.room(living).expect("room").1.outline.len(), 4);
        // the rest of the house was left alone
        assert_eq!(p.building.storeys[1], start.storeys[1]);
        for _ in 0..4 {
            assert!(p.undo());
        }
        assert_eq!(p.building, start);
        assert!(p.redo() && !p.building.room(living).expect("room").1.items.iter().any(|i| i.kind == ItemKind::Sofa));
        let stair = find(&p, 0, RoomKind::StairHall);
        assert!(p.apply(&Edit::RoomKind(stair, RoomKind::Bedroom)).is_err());
    }

    #[test]
    fn edited_rooms_live_through_more_floors() {
        let mut p = Project::new(Brief::new(Usage::Office));
        let open = find(&p, 1, RoomKind::OpenOffice);
        p.apply(&Edit::RoomKind(open, RoomKind::Classroom)).expect("classroom");
        p.apply(&Edit::Storeys(9)).expect("more floors");
        assert_eq!(p.building.storeys.len(), 9);
        assert_eq!(p.building.room(open).expect("room").1.kind, RoomKind::Classroom);
        p.apply(&Edit::StoreyHeight(4.4)).expect("taller");
        assert_eq!(p.building.room(open).expect("room").1.kind, RoomKind::Classroom);
        p.apply(&Edit::Usage(Usage::Hotel)).expect("a hotel");
        assert_eq!(p.building.usage, Usage::Hotel);
    }

    /// Every control on every selection either works or says why not, and what comes out stands.
    #[test]
    fn every_control_leaves_a_sound_building() {
        use crate::edit::ControlKind;
        for u in [Usage::House, Usage::Office] {
            let p = Project::new(Brief { storeys: 2, ..Brief::new(u) });
            let st = &p.building.storeys[0];
            let mut all = vec![Target::Building, Target::Storey(0)];
            all.extend(st.rooms.iter().map(|r| Target::Room(r.id)));
            all.extend(st.walls.iter().map(|w| Target::Wall(w.id)));
            all.extend(st.rooms.iter().filter_map(|r| r.items.first()).map(|i| Target::Item(i.id)));
            let (mut done, mut refused) = (0, std::collections::BTreeMap::new());
            for t in all {
                for c in p.controls(t) {
                    let values = match &c.kind {
                        ControlKind::Slider { value, min, max, step, .. } => vec![(value + 3.0 * step).min(*max), (value + min) * 0.5],
                        ControlKind::Choice { options, .. } => (0..options.len()).map(|n| n as f64).collect(),
                        ControlKind::Button => vec![0.0],
                    };
                    for v in values {
                        let e = p.turn(t, &c.name, v).unwrap_or_else(|| panic!("{t:?} {} does nothing", c.name));
                        let mut q = p.clone();
                        match q.apply(&e) {
                            Ok(()) => {
                                done += 1;
                                assert!(q.building.problems().is_empty(), "{e:?}");
                            }
                            Err(why) => *refused.entry(why).or_insert(0) += 1,
                        }
                    }
                }
            }
            eprintln!("{u:?}: {done} edits done, refused {refused:?}");
            assert!(done > 60);
        }
    }
}

#[cfg(feature = "collapse")]
mod falls {
    use super::*;
    use crate::frame::{Detail, build};
    use crate::wreck::{Limb, Wreck};
    use bevy_math::Vec3;

    fn wreck(u: Usage) -> Wreck {
        let b = plan(&Brief::new(u));
        Wreck::new(build(&b, Detail::for_building(&b)), crate::ground::Ground::around(&b), 1.0 / 60.0)
    }

    #[test]
    fn left_alone_they_stand() {
        for u in Usage::ALL {
            let t = std::time::Instant::now();
            let mut w = wreck(u);
            let made = t.elapsed().as_millis();
            let all = w.parts.len();
            let t = std::time::Instant::now();
            for _ in 0..60 {
                w.step(Vec3::ZERO);
            }
            eprintln!("{u:?}: made in {made} ms, {} reinforced, {} of {all} stand, 60 steps {} ms", w.reinforced, w.tally.standing_parts, t.elapsed().as_millis());
            assert_eq!(w.tally.standing_parts, all, "{u:?} lost parts by itself");
        }
    }

    #[test]
    fn a_giant_arm_goes_through_a_house() {
        let mut w = wreck(Usage::House);
        let at = |t: f32| (Vec3::new(-6.0 + 9.0 * t, 4.0, 3.5), Vec3::new(-6.0 + 9.0 * t, -6.0, 9.5));
        let (a, b) = at(0.0);
        w.add_limb(Limb { a, b, radius: 1.1 });
        let all = w.parts.len();
        let mut worst = (0.0f32, 0.0f32);
        for i in 1..=150 {
            let (a, b) = at((i as f32 / 60.0).min(1.6));
            w.move_limb(0, a, b);
            w.step(Vec3::ZERO);
            worst = (worst.0.max(w.tally.structure_ms), worst.1.max(w.tally.pieces_ms));
            if i % 15 == 0 {
                eprintln!("{i}: {:?} worst {worst:?}", w.tally);
            }
        }
        assert!(w.tally.standing_parts < all * 9 / 10, "nothing fell");
        // what crumbled is no longer there; everything else must still be on the ground
        let lost: Vec<_> = w.parts.iter().zip(&w.gone).filter(|(_, gone)| !**gone).map(|(p, _)| p).filter(|p| !(p.center.is_finite() && p.center.z > -3.0 && p.center.length() < 200.0)).map(|p| (p.kind, p.center, p.half)).collect();
        assert!(lost.is_empty(), "{} lost: {:?}", lost.len(), &lost[..lost.len().min(6)]);
    }

    #[test]
    fn a_house_burns_from_the_living_room() {
        use crate::fire::Fire;
        use crate::model::RoomKind;
        let b = plan(&Brief::new(Usage::House));
        let mut w = Wreck::new(build(&b, Detail::for_building(&b)), crate::ground::Ground::around(&b), 1.0 / 60.0);
        let mut f = Fire::new(&w);
        // an hour of fire in a minute
        f.haste = 60.0;
        let room = b.storeys[0].rooms.iter().find(|r| r.kind == RoomKind::Living).expect("a living room");
        let seat = room.items.iter().find(|i| i.kind == crate::model::ItemKind::Sofa).expect("a sofa");
        let sofa = w.parts.iter().find(|p| p.owner.item == seat.id).expect("its parts").center;
        f.light(&w, sofa, 0.35);
        let (lo, hi) = room.bounds();
        let (lo, hi) = (Vec3::new(lo[0] as f32, lo[1] as f32, 0.0), Vec3::new(hi[0] as f32, hi[1] as f32, 2.4));
        let mut slow = 0.0f32;
        let mut hottest = 0.0f32;
        for i in 1..=3600 {
            if f.step(&mut w, 1.0 / 60.0) {
                slow = slow.max(f.ms);
            }
            w.step(Vec3::ZERO);
            let c = w.take_changed();
            f.moved(&w, &c);
            hottest = hottest.max(f.room(lo, hi));
            if i % 600 == 0 {
                let gone = w.gone.iter().filter(|g| **g).count();
                eprintln!("{:>3} s: room {:>4.0} C, {} flames, {gone} gone, {} stand, fire {:.1} ms, {:?}", i / 60, f.room(lo, hi), f.flames.len(), w.tally.standing_parts, f.ms, (w.tally.structure_ms, w.tally.pieces_ms));
            }
        }
        assert!(hottest > 500.0, "the room only got to {hottest} C");
        assert!(w.tally.standing_parts < w.parts.len() * 8 / 10, "nothing burnt down");
    }
}

#[cfg(all(feature = "collapse", feature = "render"))]
mod gas {
    use super::*;
    use crate::frame::{self, Detail};
    use crate::fire::Fire;
    use crate::ground::Ground;
    use crate::render::{Painter, gas::Gas};
    use crate::wreck::Wreck;
    use bevy_math::Vec3;

    /// A fire in one room fills it with smoke; the rooms behind closed walls stay clear.
    #[test]
    fn walls_hold_smoke_back() {
        let b = plan(&Brief::new(Usage::House));
        let f = frame::build(&b, Detail::for_building(&b));
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            println!("no graphics adapter, nothing tested");
            return;
        };
        let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: Painter::limits(f.parts.len()).using_resolution(adapter.limits()), ..Default::default() })).expect("device");
        let mut w = Wreck::new(f, Ground::around(&b), 1.0 / 60.0);
        let mut fire = Fire::new(&w);
        let seat = b.storeys[0].rooms.iter().flat_map(|r| &r.items).find(|i| i.kind == ItemKind::Sofa).expect("a sofa").id;
        let at = w.parts.iter().find(|p| p.owner.item == seat).expect("its parts").center;
        fire.light(&w, at, 0.35);
        let mut gas = Gas::new(&dev, &w, 0.3);
        for _ in 0..90 {
            fire.step(&mut w, 1.0 / 60.0);
            gas.feed(&fire, &w, &[]);
            gas.step(&dev, &queue, 1.0 / 60.0);
        }
        let q = gas.read(&dev, &queue);
        assert!(q.iter().flatten().all(|v| v.is_finite()));
        let soot = |lo: Vec3, hi: Vec3| -> f32 { q.iter().enumerate().filter(|(k, _)| { let p = gas.place(*k); p.cmpgt(lo).all() && p.cmplt(hi).all() }).map(|(_, v)| v[1]).sum() };
        let (lo, hi, top) = b.extent();
        let (lo, hi) = (Vec3::new(lo[0] as f32, lo[1] as f32, 0.0), Vec3::new(hi[0] as f32, hi[1] as f32, top as f32));
        let half = b.storeys[1].elevation as f32;
        let (below, above) = (soot(lo, Vec3::new(hi.x, hi.y, half - 0.35)), soot(Vec3::new(lo.x, lo.y, half + 0.3), hi));
        assert!(below > 1.0, "smoke downstairs {below}");
        assert!(above < below * 0.25, "smoke upstairs {above} of {below}");
    }
}

#[cfg(feature = "studio")]
mod studio {
    use super::*;
    use crate::edit::Target;
    use crate::render::Painter;
    use crate::studio::{Cut, Studio};
    use egui::{Event, Modifiers, PointerButton, Pos2, Rect, pos2, vec2};

    const SIZE: (u32, u32) = (900, 1000);

    /// Clicks go through the real interface: a room is found under the pointer, emptied and
    /// brought back, and an earthquake leaves nothing behind once the building is put back.
    #[test]
    fn a_click_reaches_the_room_behind_it() {
        clicks(Usage::House, pos2(290.0, 470.0));
    }

    #[test]
    fn a_click_reaches_the_room_behind_the_bricks() {
        // the living room, in front of the stairs
        clicks(Usage::Townhouse, pos2(230.0, 620.0));
    }

    fn clicks(usage: Usage, room: Pos2) {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            println!("no graphics adapter, nothing tested");
            return;
        };
        let required_limits = Painter::limits(60_000).using_resolution(adapter.limits());
        let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits, ..Default::default() })).expect("device");
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let out = dev
            .create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: SIZE.0, height: SIZE.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let mut s = Studio::new(&dev, Brief::new(usage)).expect("studio");
        s.seen = Some(Vec::new());
        let planned = s.project.brief;
        let mut time = 0.0;
        let mut frame = |s: &mut Studio, events: Vec<Event>| {
            time += 0.2;
            let screen_rect = Some(Rect::from_min_size(Pos2::ZERO, vec2(SIZE.0 as f32, SIZE.1 as f32)));
            let input = egui::RawInput { screen_rect, time: Some(time), events, focused: true, ..Default::default() };
            s.frame(&dev, &queue, input, SIZE, 1.0 / 60.0, &out, format);
        };
        let mut click = |s: &mut Studio, at: Pos2| {
            let button = |pressed| Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE };
            frame(s, vec![Event::PointerMoved(at)]);
            frame(s, vec![button(true)]);
            frame(s, vec![button(false)]);
            frame(s, Vec::new());
        };
        let on = |s: &Studio, words: &str| {
            let seen = s.seen.as_ref().expect("a list");
            seen.iter().find(|w| w.0 == words).unwrap_or_else(|| panic!("no {words:?} on screen")).1
        };
        let middle = pos2(290.0, 470.0);
        click(&mut s, middle);
        let at = on(&s, "G");
        click(&mut s, at);
        assert_eq!(s.cut, Cut::Above(0));
        click(&mut s, room);
        let at = on(&s, "Room");
        click(&mut s, at);
        let Some(Target::Room(id)) = s.chosen else { panic!("{:?} instead of a room", s.chosen) };
        let things = |s: &Studio| s.project.building.room(id).expect("the room").1.items.len();
        let before = things(&s);
        let at = on(&s, "Empty");
        click(&mut s, at);
        // the ceiling lights stay
        assert!(s.project.building.room(id).expect("the room").1.items.iter().all(|i| i.kind == ItemKind::CeilingLight));
        let at = on(&s, "Undo");
        click(&mut s, at);
        assert_eq!(things(&s), before);
        assert!(before > 2);
        let at = on(&s, "Earthquake");
        click(&mut s, at);
        assert!(s.disaster.as_ref().is_some_and(|d| d.time > 0.0), "no earthquake: {:?}", s.message);
        let at = on(&s, "Put it back");
        click(&mut s, at);
        assert!(s.disaster.is_none());
        assert_eq!(s.message, "");
        // with nothing selected the building's own controls are up, and leave it alone
        frame(&mut s, Vec::new());
        assert_eq!(s.project.brief, planned);
    }
}

/// The brickwork of a town house belongs to its walls, whatever its width, and survives edits.
#[cfg(feature = "brickwork")]
#[test]
fn a_town_house_is_laid_brick_by_brick() {
    use crate::edit::{Edit, Project, Target};
    use crate::parts::{GROUND, PartKind};
    use crate::render::brickwork::{build, recipe::Scene};
    for (width, windows) in [(5.0, 2), (7.1, 3), (11.8, 5)] {
        let mut p = Project::new(Brief { width, ..Brief::new(Usage::Townhouse) });
        assert_eq!(p.brief.storeys, 3);
        assert!(p.apply(&Edit::Storeys(4)).is_err(), "it is always three floors");
        p.apply(&Edit::Empty(Target::Storey(1))).unwrap();
        let b = &p.building;
        assert_eq!(b.problems(), Vec::<String>::new());
        let front: usize = b.storeys[1].walls.iter().filter(|w| w.a[1].max(w.b[1]) < 0.01).map(|w| w.openings.len()).sum();
        assert_eq!(front, windows, "{width} m wide");
        let t = build(b, &mut Scene::default()).unwrap();
        let bricks = t.frame.parts[t.inner..].iter().filter(|p| p.material == crate::assembly::Material::Brick).count();
        assert!(bricks > 8000, "{bricks} bricks");
        assert!(t.frame.parts[t.inner..].iter().all(|p| p.kind == PartKind::Facing && p.own as usize <= t.shapes.len()));
        let adrift = t.frame.joints.iter().filter(|j| j.b == GROUND && j.a as usize >= t.inner && j.at.z > 0.6).count();
        assert_eq!(adrift, 0, "{width} m: pieces hang on nothing");
        let of_wall = t.frame.parts[t.inner..].iter().filter(|p| b.wall(p.owner.wall).is_some()).count();
        assert!(of_wall * 10 > bricks * 8, "{of_wall} of {bricks} bricks know their wall");
    }
}

/// Bricks leave a panel that lands, and the house stands until it is hit.
#[cfg(all(feature = "brickwork", feature = "collapse"))]
#[test]
fn bricks_drop_off_what_falls() {
    use crate::render::brickwork::{build, recipe::Scene};
    use crate::wreck::{Limb, Wreck};
    use bevy_math::Vec3;
    let b = plan(&Brief { width: 5.0, ..Brief::new(Usage::Townhouse) });
    let t = build(&b, &mut Scene::default()).unwrap();
    let mut w = Wreck::new(t.frame, crate::ground::Ground::around(&b), 1.0 / 120.0);
    for _ in 0..20 {
        w.step(Vec3::ZERO);
    }
    assert!(w.tally.loose_bodies < 5, "{} pieces fell off by themselves", w.tally.loose_bodies);
    let arm = w.add_limb(Limb { a: Vec3::new(1.5, -3.0, 5.0), b: Vec3::new(2.5, -3.0, 5.0), radius: 0.8 });
    for k in 0..60 {
        let y = -3.0 + 0.08 * k as f32;
        w.move_limb(arm, Vec3::new(1.5, y, 5.0), Vec3::new(2.5, y, 5.0));
        w.step(Vec3::ZERO);
    }
    let loose = (t.inner..w.parts.len()).filter(|&i| !w.gone[i] && !w.stands(i as u32)).count();
    assert!(loose > 200, "{loose} bricks came off");
    assert_eq!(w.shared_parts(), 0, "a part moves with one piece only");
}
