// SPDX-License-Identifier: MPL-2.0
//! Traverse an original Wayfarer gate with ordinary input, then reuse its actor budget.
use super::*;
use workshop::wait;

pub fn gates_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5561 || !c.play.wayfarer_enabled() {
        return Err("Start Wayfarer in LI_Pooling".into());
    }
    let [a, b] = c
        .gates()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "Missing tide gates")?;
    let mut tape = Vec::new();
    let r = &mut |cmd| tape.push(cmd);
    let centre = a.frame.transform_point3(Vec3::ZERO);
    let north = a.frame.transform_vector3(Vec3::NEG_Z);
    let start = centre - north * 1.95;
    let check = |g: &Campaign| g.gates().next().ok_or("Lost gate");
    inspect(c, "gates-start");
    precise_approach(c, r, start, centre)?;
    if c.gate_prompt().is_none() {
        return Err("No focused gate".into());
    }
    inspect(c, "gate-static");
    for _ in 0..100 {
        tick(
            c,
            r,
            Command {
                movement: [0., 0., 1.],
                ..Default::default()
            },
        )?;
    }
    let gap = (centre - c.player.position).dot(north);
    if !(0.3..0.8).contains(&gap) || check(c)? != a {
        return Err(format!("Closed leaf missed player by {gap}"));
    }
    precise_approach(c, r, start, centre)?;
    press(c, r, INTERACT, 0)?;
    wait(c, r, 71)?;
    if !(1.1..1.3).contains(&check(c)?.lift) {
        return Err("Gate did not rise".into());
    }
    inspect(c, "gate-lift");
    wait(c, r, 78)?;
    inspect(c, "gate-clear");
    precise_approach(c, r, centre, centre + north)?;
    wait(c, r, 320)?;
    if check(c)?.lift < 2.39 {
        return Err("Gate failed to hold for occupant".into());
    }
    inspect(c, "gate-pass");
    precise_approach(c, r, centre + north * 2.1, centre)?;
    wait(c, r, 440)?;
    if check(c)? != a {
        return Err("Static instance did not return".into());
    }
    inspect(c, "gate-reset");
    let second = b.frame.transform_point3(Vec3::ZERO);
    precise_approach(c, r, second + north * 2., second)?;
    press(c, r, INTERACT, 0)?;
    wait(c, r, 119)?;
    if !c.gates().nth(1).is_some_and(|v| v.promoted && v.lift > 2.) || check(c)? != a {
        return Err("Actor slot was not recycled".into());
    }
    inspect(c, "gate-second");
    wait(c, r, 480)?;
    if !c.gates().eq([a, b]) {
        return Err("Release mismatch".into());
    }
    inspect(c, "gates-end");
    Ok(tape)
}
#[test]
#[ignore = "requires local Wayfarer and LI_Pooling"]
fn gates_mounted_release_and_resume() -> Result<(), String> {
    verify_stops(
        "wayfarer-5561",
        &[
            "gate-static",
            "gate-lift",
            "gate-clear",
            "gate-pass",
            "gate-reset",
            "gate-second",
            "gates-end",
        ],
        |c, show| gates_tour(c, show),
    )
}
