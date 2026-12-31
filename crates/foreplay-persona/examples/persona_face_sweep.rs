// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Plays face curves on a cast member, one picture per frame, to check every
//! muscle ([`foreplay_persona::face_curves`]).
//!
//! `cargo run --release -p foreplay-persona --example persona_face_sweep -- \
//!     OUT_FOLDER --pssp mhr_lod0_face.pssp [--cast Elowen] [--clip clip.json] \
//!     [--dna face.dna] [--from N] [--to N] [--step N] [--size W H] [--clay] [--quick]`
//!
//! Without `--clip` it goes through the 52 face shapes phones record. A clip
//! is `{"frames": [{"name": "Smile", "curves": {"mouthCornerPullL": 1.0}}]}`,
//! or `{"sequence": {"0": {"CTRL_L_brow_down.ty": 0.2}}}`, which needs
//! `--dna`, the rig those controls belong to. With `--dna` that rig's own head
//! is drawn beside ours in plain clay, as something to compare with. Clips and
//! rigs are the reader's own files; none come with this repository.
//!
//! `--idle SECONDS` puts the clip on their own resting face, with so many
//! seconds from one frame to the next; `--idle 0.033 --frames 300` alone is ten
//! seconds of someone doing nothing.
//!
//! `--say "Maybe tomorrow" --seconds 1.2` lets them say it, 24 frames a second,
//! `--hear voice.wav` (16 bit) moves their face to a recorded voice, and
//! `--mouth mouth.csv` to the mouth of a voice that Vox sang, `--sounds sounds.csv`
//! to a singing voice whose sounds and their times are known (`sound,start_s,end_s`),
//! eyes, brows and head with it; add
//! `--idle 0.041667` to keep the rest of the face alive. `--feel happy` (calm,
//! happy, sad, angry, afraid, disgusted, surprised) says it with that feeling,
//! `--strength 0..1` how much (0.5). `--feels FILE` has seven numbers a line, one
//! line a frame (happy sad angry afraid disgusted surprised pain), and the face follows them;
//! Three more on a line are a slip then: how bad, and where what did it is, degrees
//! down and to their left.
//! `--manner` warm, deadpan, lively, stern or brave is how they show it.

use std::collections::BTreeMap;
use std::io::Write as _;

use bevy_math::Vec3;
use foreplay_motion::face_instinct::FaceMuscleState;
use foreplay_motion::feeling::{Feeling, Heart, Manner, Mood};
use foreplay_motion::performer::perform;
use foreplay_motion::speech::{Mouth, Talk, spell, timed};
use foreplay_people::FaceMuscles;
use foreplay_people::basis::head_size_offset;
use foreplay_persona::aging::{age_head, creases_of};
use foreplay_persona::dna_v28::DnaV28Document;
use foreplay_persona::dna_v28_runtime::DnaV28Character;
use foreplay_persona::dna_v28_skin::to_preview_meters;
use foreplay_persona::face_build::FaceBuild;
use foreplay_persona::face_cast::{cast_member, default_cast_member};
use foreplay_persona::face_control::{FaceControls, FaceMesh};
use foreplay_persona::face_curves::{PHONE_SHAPES, muscles};
use foreplay_persona::face_instinct_bridge::instinct_to_face_muscles;
use foreplay_persona::face_space::{FaceRig, vertex_normals};
use foreplay_persona::face_tissue::FaceTissue;
use foreplay_persona::mouth::MouthRig;
use foreplay_persona::people_bridge::{HeadActor, cc0_head_offsets, scan_face_offsets};
use foreplay_persona::portrait::{Camera, Sample, Scene, Shadows, Shot, View, raster_gbuf};
use foreplay_persona::{PersonaBodyPreset, PersonaShapeSpace, preset_coefficients};

type Curves = BTreeMap<String, f32>;

/// The rig's own head, for comparison.
struct Other {
    rig: DnaV28Character,
    centre: Vec3,
    triangles: Vec<(u16, Vec<[u32; 3]>)>,
}

impl Other {
    fn open(path: &str) -> Self {
        let document = DnaV28Document::parse(&std::fs::read(path).expect("read dna")).expect("dna");
        let rig = DnaV28Character::from_document(document);
        let doc = rig.document();
        let still = rig.skin_neutral(0).expect("the neutral head");
        let geometry = doc.geometry.as_ref().expect("geometry");
        let shown = |name: &str| {
            ["head_", "teeth", "eyeLeft", "eyeRight"].iter().any(|s| name.starts_with(s))
        };
        let mut triangles = Vec::new();
        let mut face = (Vec3::MAX, Vec3::MIN);
        for m in &still.meshes {
            if !shown(&doc.definition.mesh_names[m.mesh_index as usize]) {
                continue;
            }
            let mesh = &geometry.meshes[m.mesh_index as usize];
            let mut out = Vec::new();
            for f in mesh.faces.iter().map(|f| &f.layout_indices) {
                let at = |k: usize| mesh.vertex_layouts[f[k] as usize].position_index;
                for k in 2..f.len() {
                    out.push([at(0), at(k - 1), at(k)]);
                }
            }
            triangles.push((m.mesh_index, out));
            if doc.definition.mesh_names[m.mesh_index as usize].starts_with("eye") {
                for p in to_preview_meters(doc, &m.positions) {
                    face = (face.0.min(Vec3::from(p)), face.1.max(Vec3::from(p)));
                }
            }
        }
        Self { centre: 0.5 * (face.0 + face.1) * Vec3::new(-1.0, 1.0, 1.0), triangles, rig }
    }

    /// Curves of the rig's sliders as values of its shapes.
    fn shapes(&self, sliders: &Curves) -> Curves {
        let doc = self.rig.document();
        let t = &doc.behavior.as_ref().expect("behaviour").controls.conditionals;
        let mut out = Curves::new();
        for r in 0..t.input_indices.len() {
            let input = &doc.definition.gui_control_names[t.input_indices[r] as usize];
            let v = sliders.get(input).copied().unwrap_or(0.0);
            let (from, to) = (t.from_values[r], t.to_values[r]);
            if v > from && v <= to || (v == from && from == 0.0) {
                let name = &doc.definition.raw_control_names[t.output_indices[r] as usize];
                *out.entry(plain(name)).or_default() += t.slope_values[r] * v + t.cut_values[r];
            }
        }
        out
    }

    fn clay(&self, curves: &Curves, w: usize, h: usize) -> Vec<u8> {
        let doc = self.rig.document();
        let raw: Vec<f32> = doc
            .definition
            .raw_control_names
            .iter()
            .map(|n| {
                let rest = f32::from(u8::from(n.ends_with(".w") || n.ends_with(".qw")));
                curves.get(&plain(n)).copied().unwrap_or(rest)
            })
            .collect();
        let posed = self.rig.skin(&raw, 0).expect("the posed head");
        let parts: Vec<(Vec<Vec3>, &[[u32; 3]], Vec3)> = self
            .triangles
            .iter()
            .map(|(k, t)| {
                let m = posed.meshes.iter().find(|m| m.mesh_index == *k).expect("mesh");
                // These heads come out with their left at -X; ours is at +X.
                let flip = Vec3::new(-1.0, 1.0, 1.0);
                let p = to_preview_meters(doc, &m.positions);
                let p = p.into_iter().map(|p| Vec3::from(p) * flip).collect();
                let name = &doc.definition.mesh_names[*k as usize];
                let colour = if name.starts_with("head") {
                    Vec3::new(0.62, 0.6, 0.58)
                } else {
                    Vec3::splat(0.85)
                };
                (p, &t[..], colour)
            })
            .collect();
        clay(&parts, self.centre, w, h)
    }
}

/// Plain grey picture of meshes, 0.3 m high about a point.
fn clay(parts: &[(Vec<Vec3>, &[[u32; 3]], Vec3)], eyes: Vec3, w: usize, h: usize) -> Vec<u8> {
    let target = eyes + Vec3::new(0.0, -0.022, -0.05);
    let cam = Camera::look(target + Vec3::new(0.0, 0.0, 1.0), target, 3.3);
    let mut g = vec![Sample { depth: f32::INFINITY, ..Sample::default() }; w * h * 4];
    for (k, (p, t, _)) in parts.iter().enumerate() {
        raster_gbuf(&mut g, w * 2, h * 2, &cam, p, t, k as u8 + 1);
    }
    let normals: Vec<Vec<Vec3>> = parts.iter().map(|(p, t, _)| vertex_normals(p, t)).collect();
    let (key, fill) = (Vec3::new(-0.6, 0.6, 0.6).normalize(), Vec3::new(0.8, 0.0, 0.5).normalize());
    let lit: Vec<Vec3> = g
        .iter()
        .map(|s| {
            if s.kind == 0 {
                return Vec3::splat(0.012);
            }
            let (_, t, colour) = &parts[s.kind as usize - 1];
            let t = t[s.tri as usize];
            let n: Vec3 = (0..3).map(|k| normals[s.kind as usize - 1][t[k] as usize] * s.b[k]).sum();
            let n = n.normalize_or(Vec3::Z);
            *colour * (0.12 + 0.75 * n.dot(key).max(0.0) + 0.16 * n.dot(fill).max(0.0))
        })
        .collect();
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let at = |dx, dy| lit[(y * 2 + dy) * w * 2 + x * 2 + dx];
            let c = (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) * 0.25;
            out.extend(c.to_array().map(|v| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8));
        }
    }
    out
}

fn plain(name: &str) -> String {
    name.trim_start_matches("CTRL_expressions").trim_start_matches(['.', '_']).to_string()
}

fn curves(v: &serde_json::Value) -> Curves {
    let map = v.as_object().expect("curves");
    map.iter().map(|(k, v)| (plain(k), v.as_f64().unwrap_or(0.0) as f32)).collect()
}

/// First channel and rate of a 16 bit wav file.
fn wav(path: &str) -> (Vec<f32>, u32) {
    let b = std::fs::read(path).expect("read the wav");
    let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().expect("wav"));
    let (mut at, mut channels, mut rate) = (12, 1, 0);
    while at + 8 <= b.len() {
        let (from, size) = (at + 8, u32_at(at + 4) as usize);
        match &b[at..at + 4] {
            b"fmt " => {
                assert_eq!(b[from + 14], 16, "a 16 bit wav, please");
                (channels, rate) = (usize::from(b[from + 2]), u32_at(from + 4));
            }
            b"data" => {
                let data = &b[from..(from + size).min(b.len())];
                let one = |c: &[u8]| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0;
                return (data.chunks_exact(2 * channels).map(one).collect(), rate);
            }
            _ => {}
        }
        at = from + size + size % 2;
    }
    panic!("no sound in {path}");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let number = |name: &str, or: usize| value(name).map_or(or, |v| v.parse().expect(name));
    let has = |name: &str| args.iter().any(|a| a == name);
    let out = &args[0];
    std::fs::create_dir_all(out).expect("the folder");
    let other = value("--dna").map(|p| Other::open(p));
    // Turn, nod (degrees) of the head, per frame of a clip.
    let mut turns: Vec<[f32; 2]> = Vec::new();
    let mut talk = Vec::new();
    if let Some(text) = value("--say") {
        let seconds = value("--seconds").map_or(2.0, |v| v.parse().expect("--seconds"));
        talk = Talk::builtin().say(&spell(text, seconds), seconds, 24.0);
    } else if let Some(path) = value("--hear") {
        let (voice, rate) = wav(path);
        talk = Talk::builtin().hear(&voice, rate, 24.0);
    } else if let Some(path) = value("--sounds") {
        let text = std::fs::read_to_string(path).expect("read --sounds");
        let sounds = timed(&text).expect("lines of sound,start_s,end_s");
        let seconds = sounds.last().map_or(0.0, |s| s.end);
        talk = Talk::builtin().sing(&sounds, seconds, 24.0);
        let person = value("--cast").and_then(|n| cast_member(n)).unwrap_or_else(default_cast_member).params().seed;
        let felt = perform(&talk, &sounds, 24.0, u64::from(person));
        turns = felt.iter().map(|f| [f.head[1], f.head[0]]).collect();
        talk = felt.iter().map(|f| f.face).collect();
    } else if let Some(path) = value("--mouth") {
        let text = std::fs::read_to_string(path).expect("read --mouth");
        talk = Mouth::faces(&Mouth::read(&text).expect("a file that vox-sing wrote"), 24.0);
    }
    if let Some(name) = value("--feel") {
        let feeling = Feeling::ALL.into_iter().find(|f| f.name() == name).expect("--feel NAME");
        let strength = value("--strength").map_or(0.5, |v| v.parse().expect("--strength"));
        let person = value("--cast").and_then(|n| cast_member(n)).unwrap_or_else(default_cast_member).params().seed;
        let felt = Mood { feeling, strength, person: u64::from(person) }.colour(&talk, 24.0);
        turns = felt.iter().map(|f| [f.head[1], f.head[0]]).collect();
        talk = felt.iter().map(|f| f.face).collect();
    }
    if let Some(path) = value("--feels") {
        // A line a frame: happy sad angry afraid disgusted surprised pain, 0 to 1.
        let person = value("--cast").and_then(|n| cast_member(n)).unwrap_or_else(default_cast_member).params().seed;
        let manner = match value("--manner").map_or("", |m| m) {
            "" => Manner::PLAIN,
            "warm" => Manner::WARM,
            "deadpan" => Manner::DEADPAN,
            "lively" => Manner::LIVELY,
            "stern" => Manner::STERN,
            "brave" => Manner::BRAVE,
            other => panic!("no manner {other}"),
        };
        let mut heart = Heart::new(u64::from(person)).with(manner);
        let silent = FaceMuscleState::neutral();
        let text = std::fs::read_to_string(path).expect("read --feels");
        let felt: Vec<_> = text
            .lines()
            .enumerate()
            .map(|(i, line)| {
                let mut n: Vec<f32> = line.split_whitespace().map(|x| x.parse().expect("a number")).collect();
                if let [_, _, _, _, _, _, _, slip, down, left] = n[..] {
                    heart.caught(slip, [down, left]);
                }
                n.resize(7, 0.0);
                heart.step(&n.try_into().expect("seven or ten numbers"), talk.get(i).unwrap_or(&silent), 1.0 / 24.0)
            })
            .collect();
        turns = felt.iter().map(|f| [f.head[1], f.head[0]]).collect();
        talk = felt.iter().map(|f| f.face).collect();
    }
    let spoken: Vec<FaceMuscles> = talk.iter().map(instinct_to_face_muscles).collect();
    let frames: Vec<(String, Curves)> = match value("--clip") {
        None if !spoken.is_empty() => vec![(String::new(), Curves::new()); spoken.len()],
        None if value("--frames").is_some() => vec![(String::new(), Curves::new()); number("--frames", 1)],
        None => std::iter::once("neutral")
            .chain(PHONE_SHAPES)
            .map(|n| (n.to_string(), Curves::from([(n.to_string(), 1.0)])))
            .collect(),
        Some(path) => {
            let text = std::fs::read_to_string(path).expect("read the clip");
            let clip: serde_json::Value = serde_json::from_str(&text).expect("json");
            if let Some(all) = clip["sequence"].as_object() {
                let rig = other.as_ref().expect("--dna for this kind of clip");
                (0..all.len())
                    .map(|i| (String::new(), rig.shapes(&curves(&all[&i.to_string()]))))
                    .collect()
            } else {
                let all = clip["frames"].as_array().expect("frames");
                turns = all.iter().map(|f| [0, 1].map(|k| f["turn"][k].as_f64().unwrap_or(0.0) as f32)).collect();
                let name = |f: &serde_json::Value| f["name"].as_str().unwrap_or("").to_string();
                all.iter().map(|f| (name(f), curves(&f["curves"]))).collect()
            }
        }
    };

    let space = PersonaShapeSpace::from_bytes(
        &std::fs::read(value("--pssp").expect("--pssp FILE")).expect("read pssp"),
    )
    .expect("pssp");
    let who = value("--cast")
        .map(|name| cast_member(&name).expect("cast name"))
        .unwrap_or_else(default_cast_member);
    let mut params = who.params();
    let face = who.face();
    let sex = params.sex_spectrum;
    let preset = if sex < 0.5 {
        PersonaBodyPreset::FemaleAthleticToned
    } else {
        PersonaBodyPreset::MaleAthleticMuscular
    };
    let height = preset.measurements().height_cm * 0.01;
    let k = height * 100.0 / foreplay_persona::face_sculpt::MEAN_HEIGHT_CM;
    let rig = FaceRig::new(&space, params.seed).expect("face rig");
    let share = if face.scan.is_some() { 1.0 } else { face.sculpted_head };
    if face.scan.is_some() {
        params.head = Default::default();
    }
    let mut head = rig.evaluate(&space, &preset_coefficients(preset), &params, height);
    let shape = match &face.scan {
        Some(s) => scan_face_offsets(&space.mean, &space.faces, &s[..]),
        None => cc0_head_offsets(&space.mean, &space.faces, sex),
    };
    for ((p, o), m) in head.iter_mut().zip(shape).zip(&space.mean) {
        *p += (o * share + Vec3::from(head_size_offset(m.to_array(), sex))) * k;
    }
    let mean_cm: Vec<Vec3> = space.mean.iter().map(|p| *p * 100.0).collect();
    let moves = who.sides().offsets(&FaceMesh {
        mean_cm: &mean_cm,
        positions: &head,
        triangles: &space.faces,
        eyes: &rig.eyes,
        scale: height / foreplay_persona::face_sculpt::MEAN_HEIGHT_CM,
    });
    for (p, d) in head.iter_mut().zip(moves) {
        *p += d;
    }
    age_head(&mut head, &mean_cm, &space.faces, &rig.eyes, height / foreplay_persona::face_sculpt::MEAN_HEIGHT_CM, &mut params);
    let mut build = FaceBuild::typical(sex);
    build.age_years = params.age_years;
    let actor = HeadActor::new(&space, FaceTissue::of(u64::from(params.seed), build), &head, height);
    let mouth = MouthRig::new(&mean_cm).seated(&mean_cm, &head);
    let eyes_at = {
        let e = rig.eyes(&head, Vec3::new(0.0, 1.6, 2.0));
        0.5 * (e[0].centre + e[1].centre)
    };

    let (w, h) = value("--size").map_or((480, 560), |w| {
        let at = args.iter().position(|a| a == "--size").expect("size") + 2;
        (w.parse().expect("width"), args[at].parse().expect("height"))
    });
    let shot = Shot {
        view: View::Long,
        width: w,
        height: h,
        low_key: !has("--studio"),
        shadows: if has("--quick") { Shadows::Quick } else { Shadows::Fine },
        ao_rays: if has("--quick") { 24 } else { 48 },
        strands: number("--strands", 40_000),
        zoom: value("--zoom").map_or(1.02, |v| v.parse().expect("--zoom")),
        ..Shot::default()
    };
    let rest = who.resting_face();
    // Seconds between frames of a face at rest.
    let idle = value("--idle").map(|v| v.parse::<f32>().expect("--idle SECONDS"));
    let last = number("--to", frames.len() - 1).min(frames.len() - 1);
    for i in (number("--from", 0)..=last).step_by(number("--step", 1)) {
        let (name, c) = &frames[i];
        let turn = turns.get(i).copied().unwrap_or_default();
        let mut m = spoken.get(i).copied().unwrap_or_else(|| muscles(|n| c.get(n).copied().unwrap_or(0.0)));
        if let Some(step) = idle {
            m = rest.under(&m, i as f32 * step);
        }
        let head = actor.pose(&m);
        let mouth = mouth.pose_tongue(&mean_cm, &head, &m);
        let tris = rig.visible_faces(&head);
        let ours = if has("--clay") {
            let teeth = mouth.indices.clone();
            let eyes = rig.eyes(&head, Vec3::new(0.0, 1.6, 2.0));
            let ball = |k: usize| -> Vec<[u32; 3]> {
                eyes[k].indices.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect()
            };
            let (l, r) = (ball(0), ball(1));
            let white = Vec3::splat(0.85);
            clay(
                &[
                    (head, &tris, Vec3::new(0.62, 0.6, 0.58)),
                    (mouth.positions, &teeth, white),
                    (eyes[0].positions.clone(), &l, white),
                    (eyes[1].positions.clone(), &r, white),
                ],
                eyes_at,
                w,
                h,
            )
        } else {
            let acted = actor.tissue().act(&m);
            let both = |v: [f32; 2]| 0.5 * (v[0] + v[1]).min(2.0);
            let mut params = params.clone();
            // The wrinkles follow the muscles.
            params.smile = both(acted.zygomaticus_major);
            params.brow_raise = both(acted.frontalis_inner);
            params.frown = both(acted.corrugator);
            params.squint = both(acted.orbicularis_oculi);
            let nrm = vertex_normals(&head, &tris);
            let mut scene = Scene {
                ao: vec![1.0; head.len()],
                rest_cm: mean_cm.clone(),
                face_n: head.len(),
                pos: head,
                nrm,
                regions: Some(rig.regions.clone()),
                creases: creases_of(&params, &acted),
                params,
                top: Some(Vec3::from(who.top)),
                mouth,
                ambient: 1.0,
                tris,
                look: [0, 1].map(|k| [m.look_side[k], m.look_up[k]]),
                ..Scene::default()
            };
            scene.draw(Some(&rig), &FaceControls::default(), height, &Shot { yaw: turn[0], pitch: turn[1], ..shot })
        };
        let save = |tag: &str, bytes: &[u8]| {
            let path = format!("{out}/{i:04}{tag}.ppm");
            let mut f = std::fs::File::create(&path).expect("create a picture");
            write!(f, "P6\n{w} {h}\n255\n").expect("write");
            f.write_all(bytes).expect("write");
        };
        save("", &ours);
        if let Some(o) = &other {
            save("-rig", &o.clay(c, w, h));
        }
        println!("{i} {name} look {:.1} {:.1} head {:.1} {:.1} blink {:.2}", m.look_side[0] * 33.0, m.look_up[0] * 24.0, turn[0], turn[1], m.blink[0]);
    }
}
