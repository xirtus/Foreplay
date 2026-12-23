// SPDX-License-Identifier: MPL-2.0
//! The walker of the live games, dressed, in every moment that a game needs.

use bevy_math::Vec3;
use foreplay_motion::body::{BodyDriver, BodyPose, GENNY};
use foreplay_motion::buried::{Act, Digger};
use foreplay_motion::mired::Work;
use foreplay_motion::skeleton::Globals;
use foreplay_people::Motion;
use foreplay_people::motion::curl_fingers;
use foreplay_people::mover::{body_bones, pose_spec};
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::robe::puppet::{Posed, Puppet};
use foreplay_persona::robe::{Dress, under_robe};
use foreplay_sand::dunes::live::mire::{LOOPS, REST, RISES};
use foreplay_sand::dunes::live::{BRACES, CLIMBS, FALLS, RUNS, SWEEPS, WORKS};

pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// The walker, with the acts of the storm or those of the quicksand; and how long the legs are
/// against those of the bones that move them.
pub fn puppet(quicksand: bool) -> Res<(Puppet, f32)> {
    let person = cast_person(cast_member("Nova").ok_or("no such person")?)?;
    let mut last = None;
    let mut posed = |motion: Motion, beat: f32| -> Res<Posed> {
        let mut pose = motion.pose(&person.anatomy, beat);
        pose.rotate("cervical_5", [1.0, 0.0, 0.0], 10.0);
        let mut skin = person.pose(&pose)?;
        let low = skin.iter().map(|v| v[1]).fold(f32::MAX, f32::min);
        skin.iter_mut().for_each(|v| v[1] -= low);
        let mesh = person.mesh(&skin);
        let all = |a: &[[f32; 3]]| a.iter().map(|&p| Vec3::from(p)).collect();
        let p = Posed { points: all(&mesh.positions), normals: all(&mesh.normals), shape: None };
        last = Some(mesh);
        Ok(p)
    };
    let steps = if quicksand { 10 } else { 14 };
    let walk = (0..steps).map(|k| posed(Motion::Walk, Motion::Walk.period() * k as f32 / steps as f32)).collect::<Res<Vec<_>>>()?;
    let still = posed(Motion::Idle, 0.0)?;
    // going down in the storm, the work under the sand, and the climb out, on the same bones
    let mut dig = Digger::default();
    let bones = body_bones(&person);
    let legs = BodyDriver::new(&dig.sk, &GENNY, bones.clone()).ok_or("bones are missing")?.leg_ratio;
    // a body that long in the leg, so that knees and hands come where they belong
    dig = Digger::sized(legs);
    let driver = BodyDriver::new(&dig.sk, &GENNY, bones).ok_or("bones are missing")?;
    let mut acted = |of: &dyn Fn(&Digger, &mut Globals), fist: f32| -> Res<Posed> {
        let (mut g, mut pose) = (Globals::default(), BodyPose::default());
        of(&dig, &mut g);
        driver.copy(&g, 1.0, &mut pose);
        let mut spec = pose_spec(&driver, &pose, 0.0);
        curl_fingers(&mut spec, fist);
        let skin = person.pose(&spec)?;
        let mesh = person.mesh(&skin);
        let all = |a: &[[f32; 3]]| a.iter().map(|&p| Vec3::from(p)).collect();
        Ok(Posed { points: all(&mesh.positions), normals: all(&mesh.normals), shape: None })
    };
    let mut acts = Vec::new();
    if quicksand {
        // lying and working in quicksand, in the order that `live::mire` reads them
        for l in REST {
            acts.push(acted(&|d, g| d.mired(l, Work::Rest, 0.0, g), 0.15)?);
        }
        for (w, lies, n) in LOOPS {
            for &l in lies {
                for k in 0..n {
                    acts.push(acted(&|d, g| d.mired(l, w, k as f32 / n as f32, g), if w == Work::Haul { 0.85 } else { 0.2 })?);
                }
            }
        }
        for a in [Act::Rise, Act::Sit] {
            for k in 0..RISES {
                acts.push(acted(&|d, g| d.at(a, k as f32 / (RISES - 1) as f32, g), 0.2)?);
            }
        }
    } else {
        for k in 0..FALLS {
            acts.push(acted(&|d, g| d.at(Act::Fall, k as f32 / (FALLS - 1) as f32, g), 0.25)?);
        }
        for up in [0.0, 0.5, 1.0] {
            for k in 0..WORKS {
                acts.push(acted(&|d, g| d.between(up, k as f32 / WORKS as f32, g), 0.3)?);
            }
        }
        for k in 0..CLIMBS {
            acts.push(acted(&|d, g| d.at(Act::Climb, k as f32 / (CLIMBS - 1) as f32, g), 0.2)?);
        }
        for k in 0..BRACES {
            acts.push(acted(&|d, g| d.at(Act::Brace, k as f32 / BRACES as f32, g), 0.3)?);
        }
        for k in 0..SWEEPS {
            acts.push(acted(&|d, g| d.at(Act::Swept, k as f32 / SWEEPS as f32, g), 0.15)?);
        }
        for k in 0..RUNS {
            acts.push(posed(Motion::Run, Motion::Run.period() * k as f32 / RUNS as f32)?);
        }
    }
    // arms, found where they reach out sideways: linen sleeves, and bare hands
    let wide = posed(Motion::TPose, 0.0)?;
    let mesh = last.ok_or("no mesh")?;
    let tall = still.points.iter().map(|p| p.y).fold(0.0, f32::max);
    let seen: Vec<_> = still.points.iter().zip(&still.normals).zip(&mesh.colors).map(|((p, n), c)| under_robe(*p, *n, [c[0], c[1], c[2]], tall)).collect();
    let seen: Vec<_> = seen.into_iter().enumerate().map(|(i, s)| {
        let (out, up) = (wide.points[i].x.abs() / tall, wide.points[i].y / tall);
        if up < 0.68 || out < 0.115 {
            return s;
        }
        let (p, n, c) = (still.points[i], still.normals[i], mesh.colors[i]);
        Some(if out > 0.395 { (p, [c[0], c[1], c[2]]) } else { (p + n * (0.010 + 0.05 * (out - 0.26).max(0.0)), [0.46, 0.40, 0.31]) })
    }).collect();
    // the trousers hang a little loose in every step
    let loose = |a: &Posed| Posed { points: a.points.iter().zip(&a.normals).zip(still.points.iter().zip(&seen)).map(|((p, n), (q, s))| *p + *n * s.map_or(0.0, |s| s.0.distance(*q))).collect(), normals: a.normals.clone(), shape: None };
    let triangles: Vec<[u32; 3]> = mesh.indices.chunks_exact(3).filter(|f| f.iter().all(|&i| seen[i as usize].is_some())).map(|f| [f[0], f[1], f[2]]).collect();
    let colors: Vec<[f32; 3]> = seen.iter().map(|s| s.map_or([0.0; 3], |s| s.1)).collect();
    let (walk, acts, still) = (walk.iter().map(loose).collect::<Vec<_>>(), acts.iter().map(loose).collect::<Vec<_>>(), loose(&still));
    Ok((Puppet::new(&walk, &acts, &still, &triangles, &colors, &Dress { fine: 0.42, ..Default::default() }), legs))
}

