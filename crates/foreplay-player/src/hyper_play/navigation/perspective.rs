// SPDX-License-Identifier: MPL-2.0
//! LI_FirstPerson. Use the mounted input actions, then the placed camera switch.
use super::*;
use crate::hyper::session::{CAMERA, CROUCH, REAR, SHOULDER};

pub fn first_person_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1683 {
        return Err("Start at LI_FirstPerson".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    workshop::wait(c, r, 75)?;
    let console = c.play.perspective.center.ok_or("Camera switch missing")?;
    let zoom = 2.5;
    let offset = |c: &Campaign| {
        let (eye, _) = c.camera(zoom);
        let right = c.player.forward().cross(Vec3::Y).normalize_or_zero();
        (eye - c.player.position).dot(right)
    };
    if c.player.first_person || offset(c) <= 0. {
        return Err("No right shoulder".into());
    }
    inspect(c, "right-shoulder");
    workshop::wait(c, r, 120)?;
    press(c, r, SHOULDER, 0)?;
    if offset(c) >= 0. {
        return Err("No left shoulder".into());
    }
    inspect(c, "left-shoulder");
    workshop::wait(c, r, 120)?;
    for i in 0..180 {
        tick(
            c,
            r,
            Command {
                buttons: REAR,
                ..Default::default()
            },
        )?;
        if i == 60 {
            let (eye, look) = c.camera(zoom);
            if (look - eye).normalize().dot(c.player.forward()) > -0.6 {
                return Err("Rear view".into());
            }
            inspect(c, "look-back");
        }
    }
    press(c, r, SHOULDER, 0)?;
    if c.rear || offset(c) <= 0. {
        return Err("Shoulder not restored".into());
    }
    walk(c, r, console.with_y(c.player.position.y), None)?;
    if !c.play.at_camera_switch() {
        return Err(format!(
            "Switch {console:?}, feet {:?}: {}",
            c.player.position,
            c.play.action()
        ));
    }
    inspect(c, "console");
    workshop::wait(c, r, 130)?;
    press(c, r, INTERACT, 0)?;
    if !c.player.first_person {
        return Err("Placed switch failed".into());
    }
    let (eye, _) = c.camera(zoom);
    if ((eye - c.player.position).y - 1.66).abs() > 0.01 {
        return Err("Standing lens".into());
    }
    inspect(c, "eye-level");
    workshop::wait(c, r, 135)?;
    let standing = c.player.pitch;
    for (pitch, stop) in [(-1.425, "body-view"), (standing, "body-return")] {
        let delta = (pitch - c.player.pitch) / 72.;
        for _ in 0..72 {
            tick(
                c,
                r,
                Command {
                    look: [0., delta],
                    ..Default::default()
                },
            )?;
        }
        if !c.player.first_person || (c.player.pitch - pitch).abs() > 0.001 {
            return Err("First person look pitch".into());
        }
        inspect(c, stop);
        workshop::wait(c, r, 110)?;
    }
    for i in 0..175 {
        tick(
            c,
            r,
            Command {
                buttons: CROUCH,
                ..Default::default()
            },
        )?;
        if i == 45 {
            let (low, _) = c.camera(zoom);
            if eye.y - low.y < 0.35 {
                return Err("Crouch camera".into());
            }
            inspect(c, "low-view");
        }
    }
    press(c, r, CAMERA, 0)?;
    if c.player.first_person {
        return Err("Camera key failed".into());
    }
    inspect(c, "third-person");
    workshop::wait(c, r, 120)?;
    let p = c.player.position;
    let lens = c.tuning.max_zoom;
    for _ in 0..125 {
        tick(
            c,
            r,
            Command {
                look: [0.055, 0.],
                ..Default::default()
            },
        )?;
        let (eye, _) = c.camera(lens);
        if eye.distance(p + Vec3::Y * 1.48) < lens - 0.3 && !c.floor.obstructed(eye) {
            inspect(c, "clearance");
            workshop::wait(c, r, 165)?;
            return Ok(tape);
        }
    }
    Err(format!("No camera obstruction at {p:?}, zoom {lens}"))
}
#[test]
#[ignore = "requires local Hyper mount"]
fn first_person_tour_restores_views() -> Result<(), String> {
    verify_stops(
        "1683",
        &[
            "left-shoulder",
            "look-back",
            "console",
            "eye-level",
            "body-view",
            "body-return",
            "low-view",
            "clearance",
        ],
        |c, i| first_person_tour(c, i),
    )
}
