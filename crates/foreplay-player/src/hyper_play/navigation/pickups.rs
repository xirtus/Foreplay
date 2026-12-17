// SPDX-License-Identifier: MPL-2.0
//! LI_PickupRespawn, three placed pickup settings on one continuous walk.
use super::*;

pub fn pickup_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 1871 {
        return Err("Start at LI_PickupRespawn".into());
    }
    let mut tape = vec![];
    let emit = &mut |cmd| tape.push(cmd);
    let mut nodes = vec![];
    for (e, name) in [(26, "single"), (27, "fixed"), (28, "radius")] {
        let i = approach(c, emit, e)?;
        let node = c.play.objects[i].node;
        press(c, emit, INTERACT, 0)?;
        if !c.play.taken(node) || c.play.pickup_seconds(node) != (e != 26).then_some(10.) {
            return Err(format!("Initial {name} failed"));
        }
        inspect(c, name);
        nodes.push(node);
    }
    for _ in 0..1199 {
        tick(c, emit, Command::default())?;
    }
    if !c.play.taken(nodes[2]) || c.play.taken(nodes[1]) {
        return Err("Cooldown duration".into());
    }
    tick(c, emit, Command::default())?;
    let delta = c.play.pickup_offset(nodes[2]);
    if c.play.taken(nodes[2])
        || c.play.pickup_offset(nodes[1]) != Vec3::ZERO
        || !(1.0..=10.).contains(&delta.length())
    {
        return Err(format!("Invalid radius {delta:?}"));
    }
    inspect(c, "return");
    for (e, name) in [(28, "relocated"), (27, "restocked")] {
        let i = approach(c, emit, e)?;
        let Kind::Pickup(id, ..) = &c.play.objects[i].kind else {
            return Err("Expected pickup".into());
        };
        let key = id.clone();
        let before = c.play.hero.bag.count(&key);
        press(c, emit, INTERACT, 0)?;
        if c.play.hero.bag.count(&key) != before + 1 || !c.play.taken(nodes[0]) {
            return Err("Incorrect payout".into());
        }
        inspect(c, name);
    }
    Ok(tape)
}

#[test]
#[ignore = "requires private Hyper mount"]
fn pickup_respawn_controls_and_resume() -> Result<(), String> {
    verify_stops("1871", &["radius", "return"], |c, inspect| {
        pickup_tour(c, inspect)
    })
}
