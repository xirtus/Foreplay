// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Headless CPU portrait of a Persona face: learned head shape, real eyes,
//! lashes, brows and procedural skin detail, lit by Persona's shared skin
//! shader ([`foreplay_persona::skin_shading`]). Needs no GPU.
//!
//! `cargo run --release -p foreplay-persona --example persona_face_portrait -- \
//!     OUT.ppm --pssp mhr_lod0_face.pssp [--face N] [--yaw DEG] [--size W H] \
//!     [--close | --long | --macro | --body] [--age Y] [--smile S] [--head i=v,...] [--sculpt name=v,...] \
//!     [--detail makehuman_detail.psdm --lod1 mhr_lod1_body20.pssp]`
//!
//! `--detail` puts the face on the detail mesh's body (real toes and
//! fingers) via [`foreplay_persona::face_space::attach_head`].
//! `--scan SEED|FILE` shapes a lod0 face from Google GNM's head scans
//! ([`foreplay_people::ScanFaces`]) instead of `--cast`'s or `--face`'s own;
//! `--scan-cast NAME` draws one of [`foreplay_people::SCAN_CAST`],
//! `--scan-expr Happy=0.8` adds a scanned expression, `--tone 0..1` sets the
//! skin of a `--person`.
//! `--mix "Freya nose=Paloma eyes=Yuna*0.6"` mixes them into someone new
//! ([`foreplay_people::face_mix::mix_people`]).
//! `--control TEXT` changes any part of the face, for example
//! `brow_up=0.5,eye_apart:l=0.3,@nose_tip=0/0.2/0` ([`FaceControls::parse`]).
//! `--sides SEED[,AMOUNT]` makes the two sides differ as in real people
//! ([`natural_sides`]).
//! `--before LOD1.pssp` renders the same framing the way Persona drew faces
//! before the faces work (lod1 mesh, flat albedo, no eyes or detail).

use std::io::Write as _;

use bevy_math::Vec3;
use foreplay_people::basis::head_size_offset;
use foreplay_people::{Expression, FaceMuscles, Motion, Person, PersonRecipe, ScanExpression};
use foreplay_persona::aging::{AgeControls, age_head, creases_of};
use foreplay_persona::detail_mesh::PersonaDetailMesh;
use foreplay_persona::face_build::{FaceBuild, FaceShift};
use foreplay_persona::face_cast::{CastMember, cast_member, default_cast_member};
use foreplay_persona::face_control::{FaceControls, FaceMesh};
use foreplay_persona::face_sides::natural_sides;
use foreplay_persona::film::{Studio, print};
use foreplay_persona::face_space::{
    FaceRig, attach_head, face_preset, neck_cut_height, vertex_normals,
};
use foreplay_persona::face_tissue::FaceTissue;
use foreplay_persona::mouth::{MouthMesh, MouthRig};
use foreplay_persona::people_bridge::{
    FACE_LOOKS, HeadActor, HeadCarry, look_sculpt, people_params, persona_person,
    scan_person_params, shape_space,
};
use foreplay_persona::portrait::{Scene, Shot, View};
use foreplay_persona::scalp_hair::HairStyle;
use foreplay_persona::{PersonaBodyPreset, PersonaShapeSpace, preset_coefficients};

fn read_pssp(path: &str) -> PersonaShapeSpace {
    PersonaShapeSpace::from_bytes(&std::fs::read(path).expect("read pssp")).expect("pssp")
}

/// A scanned face: a seed, or a file with its numbers.
fn scan_numbers(s: &str, sex: f32) -> Vec<f32> {
    // `cast:NAME`, someone from the house cast.
    if let Some(c) = s.strip_prefix("cast:").and_then(cast_member) {
        return c.face().scan.expect("a scanned cast member").to_vec();
    }
    if let Ok(seed) = s.parse() {
        return foreplay_people::ScanFaces::builtin().random(seed, sex, 0.85);
    }
    let text = std::fs::read_to_string(s).expect("scan face file");
    let numbers = text.split_whitespace().map(|x| x.parse().expect("a number"));
    numbers.collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args[1].clone();
    let mut space: Option<PersonaShapeSpace> = None;
    let mut before: Option<PersonaShapeSpace> = None;
    let mut lod1: Option<PersonaShapeSpace> = None;
    let mut detail: Option<PersonaDetailMesh> = None;
    let mut face = 0usize;
    let mut explicit_face = false;
    // Someone from the house cast, by name.
    let mut cast: Option<&CastMember> = None;
    let mut recipe: Option<PersonRecipe> = None;
    let mut scan: Option<String> = None;
    let mut tone: Option<f32> = None;
    // Someone from the named scanned people.
    let mut named: Option<&foreplay_people::ScanPerson> = None;
    let mut mixed: Option<foreplay_people::face_fit::Likeness> = None;
    let mut scan_expression: Option<(ScanExpression, f32)> = None;
    let mut expression = Expression::Neutral;
    let mut controls = FaceControls::default();
    let mut uneven = None;
    // Rays per pixel of a photograph ([`foreplay_persona::film`]).
    let mut film: Option<u32> = None;
    let mut window = [0.0, 0.0, 1.0, 1.0];
    let mut build: Vec<(String, f32)> = Vec::new();
    let mut act: Option<FaceMuscles> = None;
    let mut aging: Option<AgeControls> = None;
    let mut age_preset: Option<String> = None;
    // Seconds into the resting face; `--rest off` shows the plain shape.
    let mut rest = Some(0.0_f32);
    let mut tissue: Option<String> = None;
    let mut yaw = 0.0_f32;
    let mut pitch = 0.0_f32;
    let mut camera_rise: Option<f32> = None;
    let mut zoom = 1.0_f32;
    let (mut w, mut h) = (900usize, 1100usize);
    let mut view = View::Portrait;
    let mut over: Vec<(String, String)> = Vec::new();
    let mut hair_override: Option<HairStyle> = None;
    let mut n_strands = 100_000usize;
    let mut i = 2;
    while i < args.len() {
        let a = args[i].as_str();
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match a {
            "--pssp" => space = Some(read_pssp(&v)),
            "--before" => before = Some(read_pssp(&v)),
            "--lod1" => lod1 = Some(read_pssp(&v)),
            "--detail" => {
                detail = Some(
                    PersonaDetailMesh::from_bytes(&std::fs::read(&v).expect("read psdm"))
                        .expect("psdm"),
                )
            }
            "--person" => {
                let mut r = PersonRecipe::random(v.parse().unwrap_or(1));
                r.variety = 0.4;
                recipe = Some(r);
            }
            "--scan" => {
                scan = Some(v.clone());
            }
            "--scan-cast" => {
                named = Some(foreplay_people::scan_person(&v).expect("scan cast name"));
            }
            "--mix" => {
                let all: Vec<_> = foreplay_people::SCAN_CAST.iter().map(|p| (p.name, p.likeness().expect("person"))).collect();
                let find = |n: &str| all.iter().find(|p| p.0 == n).map(|p| &p.1);
                mixed = Some(foreplay_people::face_mix::mix_people(&v, find).expect("a line like the one above"));
                named = v.split_whitespace().next().and_then(foreplay_people::scan_person);
            }
            "--tone" => tone = v.parse().ok(),
            "--cast" => {
                cast = Some(cast_member(&v).expect("cast name"));
            }
            "--expr" => {
                expression = Expression::ALL
                    .into_iter()
                    .find(|e| format!("{e:?}").eq_ignore_ascii_case(&v))
                    .expect("expression name");
            }
            "--scan-expr" => {
                let (name, amount) = v.split_once('=').unwrap_or((v.as_str(), "1"));
                let e = ScanExpression::ALL
                    .into_iter()
                    .find(|e| format!("{e:?}").eq_ignore_ascii_case(name))
                    .expect("scanned expression name");
                scan_expression = Some((e, amount.parse().expect("amount")));
            }
            // An expression by the person's own muscles, `Smile=0.8`: see
            // `face_tissue`. `--tissue SEED` picks whose, `average` nobody's.
            "--act" => {
                let (name, amount) = v.split_once('=').unwrap_or((&v, "1"));
                let e = Expression::ALL.into_iter().find(|e| e.name().replace('_', "").eq_ignore_ascii_case(name));
                let full = e.expect("expression name").muscles();
                act = Some(FaceMuscles::default().lerp(&full, amount.parse().expect("amount")));
            }
            "--rest" => rest = v.parse().ok(),
            "--tissue" => tissue = Some(v.clone()),
            // Another build for the same face: see `face_build`.
            "--build" => {
                for part in v.split(',') {
                    let (name, value) = part.split_once('=').expect("name=value");
                    build.push((name.to_string(), value.parse().expect("number")));
                }
            }
            // How the years show: `age=70,smiles=1`, see `aging`. A preset by
            // name with `--age-preset "a life of laughter"`.
            "--aging" => aging = Some(AgeControls::parse(&v).expect("age controls")),
            "--age-preset" => age_preset = Some(v.clone()),
            // Any face control, dragged point or pin: see `face_control`.
            "--sides" => {
                let (seed, amount) = v.split_once(',').unwrap_or((&v, "1"));
                let amount = amount.parse().expect("amount");
                let own = natural_sides(seed.parse().expect("seed"), amount);
                uneven = Some(amount);
                controls.add_from(&own, 1.0);
            }
            "--window" => {
                let v: Vec<f32> = v.split(',').map(|v| v.parse().expect("left,top,right,bottom")).collect();
                window = v.try_into().expect("four numbers");
            }
            "--film" => film = Some(v.parse().expect("rays per pixel")),
            "--control" => {
                let more = FaceControls::parse(&v).expect("face controls");
                controls.add_from(&more, 1.0);
            }
            "--face" => {
                face = v.parse().unwrap_or(0);
                explicit_face = true;
            }
            "--pitch" => pitch = v.parse().unwrap_or(0.0),
            "--zoom" => zoom = v.parse().unwrap_or(1.0),
            "--rise" => camera_rise = v.parse().ok(),
            "--yaw" => yaw = v.parse().unwrap_or(0.0),
            "--size" => {
                w = v.parse().unwrap_or(900);
                h = args.get(i + 2).and_then(|x| x.parse().ok()).unwrap_or(1100);
                i += 1;
            }
            "--hair" => {
                hair_override = HairStyle::parse(&v);
                if hair_override.is_none() {
                    eprintln!("unknown hair style {v}");
                }
            }
            "--strands" => n_strands = v.parse().unwrap_or(n_strands),
            "--close" | "--macro" | "--body" | "--eye" | "--long" => {
                view = match a {
                    "--close" => View::Close,
                    "--macro" => View::Macro,
                    "--eye" => View::Eye,
                    "--long" => View::Long,
                    _ => View::Body,
                };
                i += 1;
                continue;
            }
            _ => over.push((a.trim_start_matches("--").to_string(), v)),
        }
        i += 2;
    }
    // Default to the newest face set whenever no explicit cast/preset/person/scan was asked for.
    if cast.is_none()
        && !explicit_face
        && recipe.is_none()
        && scan.is_none()
        && named.is_none()
        && mixed.is_none()
    {
        cast = Some(default_cast_member());
    }
    let mut params = face_preset(face);
    let mut cast_scan = false;
    if let Some(c) = cast {
        params = c.params();
        if scan.is_none() && c.face().scan.is_some() {
            scan = Some(format!("cast:{}", c.name));
            cast_scan = true;
        }
    }
    // A generated game person (seed) instead of a hand-made face preset.
    let mut person: Option<Person> = recipe.map(|mut r| {
        let seed = scan.as_ref().and_then(|s| s.parse().ok());
        if let Some(seed) = seed {
            r = PersonRecipe::random_scanned(seed);
            r.variety = 0.4;
        }
        r.skin_tone = tone.unwrap_or(r.skin_tone);
        let made = match &scan {
            Some(_) if seed.is_some() => Person::new(&r),
            Some(s) => {
                r.scan_face = 1.0;
                Person::with_scan_face(&r, &scan_numbers(s, r.sex))
            }
            None => persona_person(&r),
        };
        made.expect("person")
    });
    if let Some(p) = named {
        person = Some(match &mixed {
            Some(m) => m.person(p.seed).expect("person"),
            None => p.person().expect("person"),
        });
    }
    if let Some(p) = &person {
        params = people_params(p);
        space = Some(shape_space().clone());
    }
    if let (Some(who), Some(p)) = (named, &person) {
        params = scan_person_params(who, p);
    }
    if let Some(hs) = hair_override {
        params.hair = hs;
    }
    let mut top = person
        .as_ref()
        .map(|p| Vec3::from(p.outfit.top))
        .or(cast.map(|c| Vec3::from(c.top)));
    let mut low_key = false;
    let mut flat = false;
    let mut obj: Option<String> = None;
    let mut cc0 = cast.map_or(0.0, |c| c.face().sculpted_head);
    for (k, v) in &over {
        match k.as_str() {
            "look" => {
                let l = FACE_LOOKS.iter().find(|l| l.name == v).expect("look name");
                params.sculpt = look_sculpt(l, 1.0);
                cc0 = l.sculpted_head;
            }
            "obj" => obj = Some(v.clone()),
            "light" => {
                low_key = v == "low";
                flat = v == "none";
            }
            "cc0" => cc0 = v.parse().unwrap_or(0.0),
            "top_rgb" => {
                let c: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                if let [r, g, b] = c[..] {
                    top = Some(Vec3::new(r, g, b));
                }
            }
            "hair_rgb" => {
                let c: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                if let [r, g, b] = c[..] {
                    params.hair_colour = Vec3::new(r, g, b);
                }
            }
            "iris" => {
                params.iris = match v.as_str() {
                    "blue" => foreplay_persona::IrisColour::Blue,
                    "green" => foreplay_persona::IrisColour::Green,
                    "hazel" => foreplay_persona::IrisColour::Hazel,
                    _ => foreplay_persona::IrisColour::Brown,
                }
            }
            "eyes" => {
                params.eye_shape = foreplay_persona::lid_shape::EyeShape::parse(v).expect("almond, level or round");
            }
            "age" => params.age_years = v.parse().unwrap_or(params.age_years),
            "smile" => params.smile = v.parse().unwrap_or(params.smile),
            "lids" => params.lid_rest = v.parse().unwrap_or(params.lid_rest),
            "melanin" => params.melanin = v.parse().unwrap_or(params.melanin),
            "sex" => params.sex_spectrum = v.parse().unwrap_or(params.sex_spectrum),
            "brow_raise" => params.brow_raise = v.parse().unwrap_or(0.0),
            "frown" => params.frown = v.parse().unwrap_or(0.0),
            "squint" => params.squint = v.parse().unwrap_or(0.0),
            "freckles" => params.freckles = v.parse().unwrap_or(0.0),
            "brows" => params.brow_fullness = v.parse().unwrap_or(0.0),
            "brow_shape" => {
                let c: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                if let [height, arch, drop, thickness, density] = c[..] {
                    params.brow_shape = Some(foreplay_persona::face_space::BrowShape {
                        height,
                        arch,
                        drop,
                        thickness,
                        density,
                    });
                }
            }
            "lashes" => params.lash_fullness = v.parse().unwrap_or(0.0),
            "flush" => params.flush = v.parse().unwrap_or(0.0),
            "lip_colour" => params.lip_colour = v.parse().unwrap_or(0.0),
            // A style by name, `--makeup "Classic red"`; `--worn 0..1` how long ago.
            "makeup" => params.makeup = foreplay_persona::makeup::Style::named(v).expect("makeup style").on(params.melanin),
            "worn" => params.makeup.worn = v.parse().unwrap_or(0.0),
            "strength" => params.makeup.strength = v.parse().unwrap_or(1.0),
            "eye_shade" => params.eye_shade = v.parse().unwrap_or(0.0),
            "bare" => params.bare = v.parse().unwrap_or(0.0),
            "dark_roots" => params.dark_roots = v.parse().unwrap_or(0.0),
            "stubble" => params.stubble = v.parse().unwrap_or(0.0),
            "jaw" => params.jaw_open = v.parse().unwrap_or(0.0),
            "lips_part" => params.lips_part = v.parse().unwrap_or(0.0),
            "sculpt" => {
                for kv in v.split(',') {
                    if let Some((a, b)) = kv.split_once('=')
                        && let Ok(b) = b.parse::<f32>()
                        && !params.sculpt.set(a, b)
                    {
                        eprintln!(
                            "unknown sculpt control {a}; known: {}",
                            foreplay_persona::SCULPT_CONTROLS.join(", ")
                        );
                    }
                }
            }
            "head" => {
                for kv in v.split(',') {
                    if let Some((a, b)) = kv.split_once('=')
                        && let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<f32>())
                        && a < params.head.len()
                    {
                        params.head[a] = b;
                    }
                }
            }
            _ => {}
        }
    }
    if scan.is_some() || named.is_some() {
        // The scanned face stands alone: no other head shape on top.
        cc0 = 1.0;
        params.head = Default::default();
        if !cast_scan && !over.iter().any(|(k, _)| k == "sculpt") {
            params.sculpt = Default::default();
        }
    }
    // People who age by `aging` leave the years out of their build.
    let mut years: Option<f32> = None;
    if params.aging.is_some() || aging.is_some() || age_preset.is_some() {
        years = build.iter().rev().find(|b| b.0 == "age").map(|b| b.1);
        build.retain(|b| b.0 != "age");
        if let Some(own) = aging {
            params.aging = Some(own);
        }
        params.age_years = years.unwrap_or(params.age_years);
        let own = params.aging.get_or_insert_default();
        params.age_years = own.get("age").unwrap_or(params.age_years);
        if let Some(name) = &age_preset {
            let natural = AgeControls::default().for_face(&params);
            params.aging = Some(AgeControls::preset(name, &natural).expect("age preset"));
        }
        years = Some(params.age_years);
    }
    let (built, shift) = {
        let mut from = FaceBuild::typical(params.sex_spectrum);
        from.age_years = params.age_years;
        let mut to = from;
        for (name, v) in &build {
            match name.as_str() {
                "estrogen" => to.estrogen = *v,
                "testosterone" => to.testosterone = *v,
                "age" => to.age_years = *v,
                "body_fat" => to.body_fat = *v,
                "muscle" => to.muscle = *v,
                _ => panic!("no such build value: {name}"),
            }
        }
        let shift = from.shift_to(&to);
        to.age_years = years.unwrap_or(to.age_years);
        (to, shift)
    };
    // The bones stay those of the face as it was made.
    let born = params.sex_spectrum;
    let mut settings = shift.controls.clone();
    settings.add_from(&controls, 1.0);
    let controls = settings;
    controls.apply_params(&mut params);
    params.uneven = uneven.unwrap_or(params.uneven);
    FaceShift { controls: FaceControls::default(), ..shift.clone() }.apply_params(&mut params);
    let preset = if born < 0.5 {
        PersonaBodyPreset::FemaleAthleticToned
    } else {
        PersonaBodyPreset::MaleAthleticMuscular
    };
    let body = preset_coefficients(preset);
    let height = person
        .as_ref()
        .map_or(preset.measurements().height_cm * 0.01, |p| p.height_m);

    let sp = space.as_ref().expect("--pssp FILE (lod0, version 3)");
    let mut scene;
    let tris: Vec<[u32; 3]>;
    let rig;
    let mut gaze = FaceMuscles::default();
    if let (Some(t), Some(c), true) = (rest, cast, person.is_none()) {
        act = Some(c.resting_face().under(&act.unwrap_or_default(), t));
    }
    if let Some(bsp) = &before {
        let pos = bsp.evaluate(&body, height);
        tris = bsp.faces.clone();
        let nrm = vertex_normals(&pos, &tris);
        scene = Scene {
            ao: vec![1.0; pos.len()],
            rest_cm: Vec::new(),
            face_n: 0,
            pos,
            nrm,
            regions: None,
            params: params.clone(),
            before: true,
            top,
            mouth: MouthMesh::default(),
            ambient: 1.0,
            ..Scene::default()
        };
        rig = None;
    } else {
        let r = FaceRig::new(sp, params.seed).expect("face rig");
        let mut head = r.evaluate(sp, &body, &params, height);
        if let Some(p) = &mut person {
            match rest {
                Some(t) => gaze = p.live_face(&expression.muscles(), t),
                None => p.set_face(&expression.muscles()),
            }
            if let Some((e, amount)) = scan_expression {
                p.set_scan_expression(e, amount);
            }
            let skin = p.animate(Motion::Idle, 0.0).expect("pose");
            head = skin.into_iter().map(Vec3::from).collect();
        } else {
            let k = height * 100.0 / foreplay_persona::face_sculpt::MEAN_HEIGHT_CM;
            let off = match &scan {
                Some(s) => foreplay_persona::people_bridge::scan_face_offsets(
                    &sp.mean,
                    &sp.faces,
                    &scan_numbers(s, born),
                ),
                None => foreplay_persona::people_bridge::cc0_head_offsets(
                    &sp.mean,
                    &sp.faces,
                    born,
                ),
            };
            for ((p, o), m) in head.iter_mut().zip(off).zip(&sp.mean) {
                let size = head_size_offset(m.to_array(), born);
                *p += (o * cc0 + Vec3::from(size)) * k;
            }
            if let Some((e, amount)) = scan_expression {
                let moved = foreplay_persona::people_bridge::scan_expression_offsets(
                    &sp.mean, &sp.faces, e,
                );
                for (p, o) in head.iter_mut().zip(moved) {
                    *p += o * amount * k;
                }
            }
        }
        let face_n = head.len();
        let mean_cm: Vec<Vec3> = sp.mean.iter().map(|p| *p * 100.0).collect();
        if !shift.is_none() {
            let moved = HeadCarry::new(&sp.mean, &sp.faces).apply(&shift.head_offsets());
            for (p, d) in head.iter_mut().zip(moved) {
                *p += d * height * 100.0 / foreplay_persona::face_sculpt::MEAN_HEIGHT_CM;
            }
        }
        let mut shape = controls.clone();
        if let (Some(c), true) = (cast, person.is_none()) {
            shape.add_from(&c.sides(), 1.0);
        }
        let moves = shape.offsets(&FaceMesh {
            mean_cm: &mean_cm,
            positions: &head,
            triangles: &sp.faces,
            eyes: &r.eyes,
            scale: height / foreplay_persona::face_sculpt::MEAN_HEIGHT_CM,
        });
        for (p, d) in head.iter_mut().zip(moves) {
            *p += d;
        }
        let scale = height / foreplay_persona::face_sculpt::MEAN_HEIGHT_CM;
        age_head(&mut head, &mean_cm, &sp.faces, &r.eyes, scale, &mut params);
        let mut mouth = MouthRig::with_teeth(&mean_cm, &params.teeth_now());
        let mut working = FaceMuscles::default();
        if let Some(m) = &act {
            mouth = mouth.seated(&mean_cm, &head);
            let own = match tissue.as_deref() {
                Some("average") => FaceTissue { build: built, ..FaceTissue::AVERAGE },
                Some(seed) => FaceTissue::of(seed.parse().expect("seed"), built),
                None => FaceTissue::of(u64::from(params.seed), built),
            };
            working = own.act(m);
            head = HeadActor::new(sp, own.clone(), &head, height).pose(m);
            let m = own.act(m);
            let both = |v: [f32; 2]| 0.5 * (v[0] + v[1]).min(2.0);
            // The wrinkles follow the muscles.
            params.smile = both(m.zygomaticus_major);
            params.brow_raise = both(m.frontalis_inner);
            params.frown = both(m.corrugator);
            params.squint = both(m.orbicularis_oculi);
        }
        let mouth = mouth.pose_tongue(&mean_cm, &head, &act.unwrap_or_default());
        if let Some(m) = act {
            gaze = m;
        }
        let faces = r.visible_faces(&head);
        let (pos, t) = match (&detail, &lod1) {
            (Some(d), Some(l1)) => {
                let b = d.transfer(l1, &l1.evaluate(&body, height));
                let (p, f, _) =
                    attach_head(&head, &faces, &b, &d.faces, neck_cut_height(height), 0.012);
                (p, f)
            }
            _ => (head, faces),
        };
        tris = t;
        let nrm = vertex_normals(&pos, &tris);
        scene = Scene {
            ao: vec![1.0; pos.len()],
            rest_cm: sp.mean.iter().map(|p| *p * 100.0).collect(),
            face_n,
            pos,
            nrm,
            regions: Some(r.regions.clone()),
            params: params.clone(),
            creases: creases_of(&params, &working),
            top,
            mouth,
            ambient: 1.0,
            look: [0, 1].map(|k| [gaze.look_side[k], gaze.look_up[k]]),
            ..Scene::default()
        };
        rig = Some(r);
    }
    if let Some(path) = &obj {
        let mut out = String::new();
        for p in &scene.pos {
            out += &format!("v {:.6} {:.6} {:.6}\n", p.x, p.y, p.z);
        }
        for t in &tris {
            out += &format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1);
        }
        std::fs::write(path, out).expect("write the obj");
    }
    scene.tris = tris;
    let shot = Shot {
        view,
        width: w,
        height: h,
        yaw,
        pitch,
        zoom,
        rise: camera_rise,
        low_key,
        flat,
        strands: n_strands,
        ..Shot::default()
    };
    let bytes = match film {
        Some(samples) => {
            let studio = Studio { samples, window, ..Studio::portrait() };
            print(&scene.photograph(rig.as_ref(), &controls, height, &shot, &studio), studio.exposure)
        }
        None => scene.draw(rig.as_ref(), &controls, height, &shot),
    };
    let mut fo = std::io::BufWriter::new(std::fs::File::create(&out).expect("create output"));
    write!(fo, "P6\n{w} {h}\n255\n").expect("write");
    fo.write_all(&bytes).expect("write");
    println!("wrote {out}");
}
