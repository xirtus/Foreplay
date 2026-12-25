// SPDX-License-Identifier: GPL-3.0-only
//! Everything on the real panel, clicked the way a person would.

mod hand;

use foreplay_face_studio::knobs::{Area, Knob, Page};
use hand::Hand;

fn open(h: &mut Hand, p: Page) {
    h.press(&format!("area {:?}", p.area()));
    if p.area().pages().count() > 1 {
        h.press(&format!("page {}", p.title()));
    }
    assert_eq!(h.panel.page(), p);
}

/// Turns every dial of some pages with the mouse, and undoes it.
fn turn_all(pages: &[Page]) {
    let mut h = Hand::new([1440.0, 900.0]);
    for p in pages {
        open(&mut h, *p);
        let (front, more) = p.knobs();
        if !more.is_empty() {
            h.press("more");
        }
        for k in front.iter().chain(&more) {
            let was = h.panel.draft().clone();
            h.turn(&format!("dial {}", k.name()), 0.35, 0.8);
            if matches!(k, Knob::Pull(_)) {
                assert_eq!(
                    *h.panel.draft(),
                    was,
                    "an expression is not part of the person"
                );
                continue;
            }
            assert_ne!(*h.panel.draft(), was, "{} did nothing", k.name());
            h.press("Undo");
            assert_eq!(
                *h.panel.draft(),
                was,
                "{} was not one step to undo",
                k.name()
            );
        }
    }
}

#[test]
fn every_dial_of_the_face_turns() {
    turn_all(
        &Page::ALL
            .into_iter()
            .filter(|p| matches!(p.area(), Area::Face))
            .collect::<Vec<_>>(),
    );
}

#[test]
fn every_dial_of_eyes_mouth_skin_and_hair_turns() {
    turn_all(
        &Page::ALL
            .into_iter()
            .filter(|p| matches!(p.area(), Area::Eyes | Area::Mouth | Area::Skin | Area::Hair))
            .collect::<Vec<_>>(),
    );
}

#[test]
fn every_dial_of_the_body_age_and_muscles_turns() {
    turn_all(
        &Page::ALL
            .into_iter()
            .filter(|p| matches!(p.area(), Area::Body | Area::Age | Area::Feelings))
            .collect::<Vec<_>>(),
    );
}

#[test]
fn pictures_pick_mix_and_keep() {
    let mut h = Hand::new([1440.0, 900.0]);
    h.press("person Noor");
    assert_eq!(h.panel.draft().face.cast, "Noor");
    open(&mut h, Page::Nose);
    h.press("take Selene");
    assert_eq!(h.panel.draft().face.mix.parts.len(), 1);
    h.turn("dial how much", 0.9, 0.4);
    assert!((h.panel.draft().face.mix.parts[0].2 - 0.4).abs() < 0.03);
    h.press("keep Face");
    open(&mut h, Page::Pick);
    h.press("person Thalia");
    assert_eq!(h.panel.draft().face.cast, "Thalia");
    assert_eq!(
        h.panel
            .draft()
            .face
            .mix
            .parts
            .iter()
            .filter(|p| p.1 == "Selene")
            .count(),
        1
    );
    open(&mut h, Page::Mix);
    h.press("person Imani");
    h.press("person Hana");
    assert_eq!(h.panel.draft().face.mix.people.len(), 2);
    let pad = h.reach("mix pad");
    let c = pad.center();
    h.drag(c, c + egui::vec2(0.0, -pad.width() * 0.3));
    let people = &h.panel.draft().face.mix.people;
    assert!(people[0].1 > 0.7 && people[0].1 > people[1].1, "{people:?}");
    open(&mut h, Page::Surprise);
    let was = h.panel.draft().clone();
    h.press("like 4");
    assert_ne!(*h.panel.draft(), was);
    h.press("Undo");
    assert_eq!(*h.panel.draft(), was);
    h.press("Start over");
    assert!(h.panel.draft().face.mix.people.is_empty());
}

#[test]
fn it_opens_on_the_regular_people_and_characters_are_a_click_away() {
    let mut h = Hand::new([1440.0, 900.0]);
    assert_eq!(h.panel.draft().face.cast, "Selene");
    assert!(!h.names().iter().any(|n| n == "person Barnaby"));
    h.press("set characters");
    h.press("person Barnaby");
    assert_eq!(h.panel.draft().face.cast, "Barnaby");
}

#[test]
fn colours_cuts_builds_and_presets_go_on() {
    let mut h = Hand::new([1440.0, 900.0]);
    open(&mut h, Page::EyeColour);
    h.press("eye 2 Sea green");
    h.press("both eyes");
    h.press("eye 1 Amber");
    let eyes = h.panel.draft().face.looks.eyes.map(|e| e.map(|e| e.name));
    assert_eq!(eyes, [Some("Sea green"), Some("Amber")]);
    open(&mut h, Page::Teeth);
    h.press("teeth Gap");
    assert_eq!(h.panel.draft().face.looks.dial("tooth_gap"), Some(0.7));
    open(&mut h, Page::Hair);
    h.press("hair pixie");
    h.press("hair colour Copper");
    assert!(
        h.panel.draft().face.looks.hair.is_some()
            && h.panel.draft().face.looks.hair_colour.is_some()
    );
    open(&mut h, Page::Build);
    let name = h
        .names()
        .into_iter()
        .find(|n| n.starts_with("build ") && *n != "build own" && *n != "build toward")
        .unwrap();
    h.press(&name);
    assert!(h.panel.draft().body.build.is_some());
    open(&mut h, Page::Age);
    h.press("age 70");
    h.press("aged outdoor worker");
    assert_eq!(h.panel.draft().face.aged, Some("outdoor worker"));
    open(&mut h, Page::MakeUp);
    h.press("make-up Red lips");
    assert_eq!(h.panel.draft().face.looks.dial("lip_colour"), Some(1.0));
}

#[test]
fn the_search_finds_any_dial() {
    let mut h = Hand::new([1440.0, 900.0]);
    h.write("search", "canine");
    h.turn("dial canine_length", 0.5, 0.9);
    assert!(h.panel.draft().face.looks.dial("canine_length").is_some());
    h.write("search", "waist");
    h.turn("dial body waist", 0.5, 0.2);
    assert!(h.panel.draft().body.get("waist")[0] < -1.0);
}

#[test]
fn it_fits_a_small_window() {
    let mut h = Hand::new([900.0, 600.0]);
    for a in Area::ALL {
        h.press(&format!("area {a:?}"));
        assert_eq!(h.panel.page().area(), a);
    }
}
