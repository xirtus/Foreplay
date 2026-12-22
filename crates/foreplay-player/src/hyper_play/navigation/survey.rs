// SPDX-License-Identifier: MPL-2.0
//! LI_Ping uses an ordinary first-person look stream. Marker gestures stay
//! in the presentation channel, just like opening the atlas during a walk.
use super::*;
use crate::hyper::session::CAMERA;

fn aim(c: &mut Campaign, emit: &mut dyn FnMut(Command), mobile: bool) -> Result<(), String> {
    let target = if mobile {
        c.ping_focus()
    } else {
        c.ping_wall()
    }
    .ok_or("Missing survey landmark")?;
    let (eye, _) = c.camera(2.);
    let dir = (target - eye)
        .try_normalize()
        .ok_or("Invalid survey location")?;
    let yaw = dir.x.atan2(-dir.z) - c.player.yaw;
    let pitch = dir.y.asin() - c.player.pitch;
    tick(
        c,
        emit,
        Command {
            look: [
                yaw.sin().atan2(yaw.cos()).clamp(-0.04, 0.04),
                pitch.clamp(-0.03, 0.03),
            ],
            ..Default::default()
        },
    )
}
pub fn survey_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5650 {
        return Err("Start at LI_Ping".into());
    }
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    inspect(c, "survey-point");
    if !c.player.first_person {
        press(c, emit, CAMERA, 0)?;
    }
    for (end, mobile, label) in [
        (110, true, "hold"),
        (161, true, "radial"),
        (260, true, "tracking"),
        (535, true, "following"),
        (860, true, "faded"),
        (1020, false, "mark-wall"),
        (1230, false, "wall-mark"),
        (1620, false, "cleared"),
    ] {
        while c.tick < end {
            aim(c, emit, mobile)?
        }
        if matches!(label, "tracking" | "mark-wall") {
            let (eye, look) = c.camera(2.);
            if c.ping_trace(eye, look).is_none_or(|(_, hit)| mobile != hit) {
                return Err(format!(
                    "Survey miss at {end} from {eye:?} towards {look:?}, moving {:?}",
                    c.ping_focus()
                ));
            }
        }
        inspect(c, label);
    }
    press(c, emit, CAMERA, 0)?;
    Ok(tape)
}
#[test]
#[ignore = "requires mounted Hyper"]
fn survey_camera_trace_continues_across_load() -> Result<(), String> {
    verify_stops(
        "5650",
        &["hold", "tracking", "following", "mark-wall", "cleared"],
        |c, i| survey_tour(c, i),
    )
}
