// SPDX-License-Identifier: MPL-2.0
//! LI_Pooling. A second entry stops a timer. Walking away alone lets the
//! actor continue requesting leases at the original cadence.
use super::*;

pub fn pooling_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5561 {
        return Err("Start at LI_Pooling".into());
    }
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    let start = c.player.position;
    let pads = c.pool_display().ok_or("Missing object pool")?.origins;
    let centre = (pads[0] + pads[1] + pads[2]) / 3.;
    for (i, stop) in [(1, "pool-shimmer"), (0, "pool-clock"), (2, "pool-overflow")] {
        precise_approach(c, emit, pads[i], centre)?;
        workshop::wait(c, emit, 120)?;
        if !c.pool_display().unwrap().started[i] {
            return Err(format!(
                "Missing pool timer {i} at {:?}, pads {pads:?}",
                c.player.position
            ));
        }
        walk(c, emit, centre, None)?;
        let d = pads[i] - c.player.position;
        let yaw = d.x.atan2(-d.z) - c.player.yaw;
        tick(
            c,
            emit,
            Command {
                look: [yaw.sin().atan2(yaw.cos()), 0.],
                ..Default::default()
            },
        )?;
        workshop::wait(c, emit, 135)?;
        inspect(c, stop);
    }
    let full = c.pool_display().unwrap();
    if full.capacity != [120, 100] || full.live != [120, 20] {
        return Err(format!("Pooling load {full:?}"));
    }
    for i in [2, 0, 1] {
        precise_approach(c, emit, pads[i], centre)?;
        walk(c, emit, centre, None)?;
        if c.pool_display().unwrap().started[i] {
            return Err(format!("Pool timer {i} still active"));
        }
        if i == 2 {
            inspect(c, "pool-release");
        }
    }
    let stopped = c.pool_display().unwrap();
    if stopped.started != [false; 3] {
        return Err("An emitter was left active".into());
    }
    inspect(c, "pool-rest");
    walk(c, emit, start, None)?;
    workshop::wait(c, emit, 600)?;
    let empty = c.pool_display().unwrap();
    if empty.requests != stopped.requests || empty.live != [0; 2] || empty.capacity != full.capacity
    {
        return Err("Leaked or continually allocating pooled actors".into());
    }
    inspect(c, "pool-idle");
    Ok(tape)
}

#[test]
#[ignore = "requires mounted Hyper"]
fn mounted_li_pooling_overflow_and_release() -> Result<(), String> {
    verify_stops(
        "5561",
        &[
            "pool-shimmer",
            "pool-clock",
            "pool-overflow",
            "pool-release",
            "pool-rest",
            "pool-idle",
        ],
        |c, i| pooling_tour(c, i),
    )
}
