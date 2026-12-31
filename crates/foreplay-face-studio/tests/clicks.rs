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
    h.press("page Hair colour");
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
fn clothes_go_on_are_dyed_cut_and_taken_off() {
    let mut h = Hand::new([1440.0, 900.0]);
    open(&mut h, Page::Outfits);
    h.press("occasion Work");
    h.press("outfit office");
    let names = |h: &Hand| -> Vec<&str> {
        h.panel
            .draft()
            .wear
            .pieces()
            .iter()
            .map(|p| p.name())
            .collect()
    };
    assert_eq!(names(&h), ["dress shirt", "dress pants", "brown derbies"]);
    h.press("dress taste");
    assert!(!h.panel.draft().wear.is_empty());
    h.press("dress surprise");
    let was = h.panel.draft().clone();
    h.press("dress surprise");
    assert_ne!(*h.panel.draft(), was);
    h.press("Undo");
    assert_eq!(*h.panel.draft(), was);
    h.press("dress plain");
    assert!(h.panel.draft().wear.is_empty());
    open(&mut h, Page::Pieces);
    h.press("rack Bottoms");
    h.press("piece jeans");
    h.press("rack Tops");
    h.press("piece t-shirt");
    h.press("tucked in");
    assert_eq!(h.panel.draft().wear.tucked(), Some(true));
    h.press("rack Shoes");
    h.press("piece canvas high tops");
    assert_eq!(names(&h).len(), 3);
    h.press("piece canvas high tops");
    assert_eq!(names(&h).len(), 2);
    h.press("worn t-shirt");
    assert_eq!(h.panel.page(), Page::Tailor);
    h.press("dye 18");
    h.press("cloth linen");
    h.press("print wide stripes");
    h.press("second dye 3");
    let p = h
        .panel
        .draft()
        .wear
        .pieces()
        .iter()
        .find(|p| p.name() == "t-shirt");
    let p = p.unwrap().clone();
    assert!(p.dye[0].is_some() && p.dye[1].is_some());
    assert_eq!((p.cloth, p.print), (Some("linen"), Some("wide stripes")));
    for own in ["dye own", "cloth own", "print own"] {
        h.press(own);
    }
    h.press("piece plain");
    assert!(h.panel.draft().wear.pieces().iter().all(|p| p.is_plain()));
    h.press("piece off");
    assert_eq!(names(&h), ["jeans"]);
    // Kept when somebody else is picked.
    h.press("keep Clothes");
    open(&mut h, Page::Pick);
    h.press("person Noor");
    assert_eq!(names(&h), ["jeans"]);
}

#[test]
fn every_dial_of_a_cut_turns() {
    let mut h = Hand::new([1440.0, 900.0]);
    // One for each kind of cut; that every piece has working dials is tested
    // in foreplay_people::tailored.
    for (rack, n) in [
        ("Tops", "dress shirt"),
        ("Tops", "camisole"),
        ("Bottoms", "jeans"),
        ("Dresses", "sun dress"),
        ("Jackets", "denim jacket"),
        ("Swimwear", "red one-piece"),
        ("Sport and basics", "black leggings"),
        ("Shoes", "runners"),
    ] {
        h.press("Start over");
        open(&mut h, Page::Pieces);
        h.press(&format!("rack {rack}"));
        h.press(&format!("piece {n}"));
        open(&mut h, Page::Tailor);
        let own = h.panel.draft().wear.pieces()[0].clone();
        for d in own.dials() {
            let was = h.panel.draft().clone();
            h.turn(&format!("cut {n} {}", d.name), 0.5, 0.8);
            assert_ne!(*h.panel.draft(), was, "{n} {}", d.name);
            h.press("Undo");
            assert_eq!(*h.panel.draft(), was, "{n} {}", d.name);
        }
    }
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
    h.write("search", "jeans");
    h.press("piece jeans");
    h.turn("cut jeans legs", 0.5, 0.9);
    assert!(h.panel.draft().wear.pieces()[0].get("legs") > 0.5);
}

#[test]
fn it_fits_a_small_window() {
    let mut h = Hand::new([900.0, 600.0]);
    for a in Area::ALL {
        h.press(&format!("area {a:?}"));
        assert_eq!(h.panel.page().area(), a);
    }
}

/// Waits for the finished picture and drags across the stage, in shares of it.
fn stroke(h: &mut Hand, from: [f32; 2], to: [f32; 2]) {
    let began = std::time::Instant::now();
    while h.panel.finished().is_none() {
        assert!(began.elapsed().as_secs() < 300, "never finished");
        h.frame(Vec::new());
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let r = h.reach("stage");
    let at = |[x, y]: [f32; 2]| r.min + egui::vec2(x, y) * r.size();
    h.drag(at(from), at(to));
}

#[test]
fn hair_is_cut_and_dyed_with_the_mouse() {
    use foreplay_persona::hair_edit::Work;
    let mut h = Hand::new([1000.0, 640.0]);
    h.press("person Selene");
    open(&mut h, Page::HairHand);
    let count = |h: &Hand, f: fn(&Work) -> bool| {
        let all = &h.panel.draft().face.looks.touches;
        all.iter().filter(|t| f(&t.work)).count()
    };
    // Through the long hair on one side, onto the neck.
    stroke(&mut h, [0.25, 0.70], [0.45, 0.70]);
    let cut = count(&h, |w| matches!(w, Work::Cut(_)));
    assert!(cut > 5, "{cut} places cut");
    let both = &h.panel.draft().face.looks.touches;
    assert!(both.iter().any(|t| t.at.x > 3.0) && both.iter().any(|t| t.at.x < -3.0));
    h.press("tool Dye");
    h.press("pot Turquoise");
    stroke(&mut h, [0.27, 0.40], [0.27, 0.55]);
    let dyed = count(
        &h,
        |w| matches!(w, Work::Dye(d) if d.colour.z > 0.5 && d.colour.x < 0.02),
    );
    assert!(dyed > 2, "{dyed} places dyed");
    // Saved and opened again it is the same head of hair.
    let text = h.panel.draft().to_string();
    let back = foreplay_persona::person_draft::PersonDraft::parse(&text).expect("reads back");
    assert_eq!(back.face.looks.touches.len(), cut + dyed);
    assert_eq!(back.to_string(), text);
    // A stroke is one step to undo.
    h.press("Undo");
    assert_eq!(h.panel.draft().face.looks.touches.len(), cut);
    h.press("Redo");
    // Beside the hair the head turns and nothing is cut.
    h.press("tool Scissors");
    stroke(&mut h, [0.08, 0.80], [0.06, 0.80]);
    assert_eq!(h.panel.draft().face.looks.touches.len(), cut + dyed);
    h.press("hand all back");
    assert!(h.panel.draft().face.looks.touches.is_empty());
}

#[test]
fn an_edge_on_the_cutting_table_is_dragged() {
    let mut h = Hand::new([1440.0, 900.0]);
    open(&mut h, Page::Pieces);
    h.press("rack Tops");
    h.press("piece fitted t-shirt");
    open(&mut h, Page::Pattern);
    let laid = |h: &mut Hand, id: &str| {
        let t = std::time::Instant::now();
        while h.find(id).is_none() {
            assert!(t.elapsed().as_secs() < 300, "no {id}");
            std::thread::sleep(std::time::Duration::from_millis(50));
            h.frame(Vec::new());
        }
    };
    laid(&mut h, "table 0 shape");
    let was = h.panel.draft().clone();
    let at = h.find("table 0 shape").unwrap().center();
    h.drag(at, at + egui::vec2(12.0, 0.0));
    let waist = |h: &Hand| {
        let all = h.panel.draft().wear.pieces();
        all.iter().find(|p| p.name() == "fitted t-shirt").unwrap().get("shape")
    };
    assert_ne!(waist(&h), 0.0);
    // One drag is one step back.
    h.press("Undo");
    assert_eq!(*h.panel.draft(), was);
    h.press("table Sew");
    assert!(h.find("seam 1").is_some());
    h.press("table Cut");
    // Another pattern takes its place, in the same cloth.
    h.press("pattern dress shirt");
    let all = h.panel.draft().wear.pieces();
    assert!(all.iter().any(|p| p.name() == "dress shirt"));
    assert!(all.iter().all(|p| p.name() != "fitted t-shirt"));
}
