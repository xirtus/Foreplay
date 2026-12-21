// SPDX-License-Identifier: MPL-2.0
//! Local mount acceptance route. Replays use only Campaign controls after
//! opening the authored arrival. No positions, balances or quest flags are set.
use super::{Kind, Menu, Task};
use crate::hyper::session::{BACK, Campaign, Command, INTERACT, QUESTS};
use bevy_math::Vec3;
use foreplay_platform::save_slot::SaveSlot;
use std::path::Path;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap},
};

const GRID: f32 = 0.25;
// Walkable grid on the actual collision index. Sample neighbouring heights
// at the body radius so a diagonal shortcut cannot skip two stair treads.
fn route(
    c: &Campaign,
    target: Vec3,
    clearance: f32,
    owner: Option<foreplay_ir::NodeId>,
    stalled: &[Vec3],
) -> Result<Vec<Vec3>, String> {
    route_within(c, target, clearance, owner, stalled, None)
}

// Training a ledge approach needs a tighter stop than a pickup prompt.
pub(crate) fn route_within(
    c: &Campaign,
    target: Vec3,
    clearance: f32,
    owner: Option<foreplay_ir::NodeId>,
    stalled: &[Vec3],
    precision: Option<f32>,
) -> Result<Vec<Vec3>, String> {
    let start = c.player.position;
    let mut pending = BinaryHeap::new();
    let mut nodes = BTreeMap::new();
    nodes.insert((0, 0), (0, start, (0, 0)));
    pending.push(Reverse((0, 0, (0, 0))));
    while let Some(Reverse((_, cost, here))) = pending.pop() {
        let (known, point, _) = nodes[&here];
        if cost > known {
            continue;
        }
        // At dense consoles, reaching the radius of the requested control is
        // insufficient. Require an unambiguous nearest actor after braking.
        // Elevated triggers and contacts behind a low plinth may never be
        // closer than 2.18 m. Retain braking margin within the 3 m use sphere.
        let reach = if (point.y - target.y).abs() > 1.45 {
            2.82
        } else {
            2.18
        };
        if point.distance(target) < precision.unwrap_or(reach)
            && owner.is_none_or(|node| {
                c.play.objects.iter().all(|o| {
                    // The mine display places stacks just 55 cm apart.
                    // Reduce the margin only between adjacent pickup stacks.
                    let gap = o.pos.distance(target);
                    let margin = if gap < 1. && matches!(o.kind, Kind::Pickup(..)) {
                        gap * 0.1
                    } else {
                        0.4
                    };
                    o.node == node
                        || c.play.taken(o.node)
                        || point.distance(o.pos) > point.distance(target) + margin
                })
            })
        {
            let mut path = vec![];
            let mut p = here;
            while p != (0, 0) {
                path.push(nodes[&p].1);
                p = nodes[&p].2;
            }
            path.reverse();
            return Ok(path);
        }
        if nodes.len() > 70000 {
            break;
        }
        for dx in -1..=1 {
            for dz in -1..=1 {
                let next = (here.0 + dx, here.1 + dz);
                let next_cost = cost + if dx == 0 || dz == 0 { 10 } else { 14 };
                if nodes.get(&next).is_some_and(|(n, _, _)| *n <= next_cost) {
                    continue;
                }
                let mut pt = start + Vec3::new(next.0 as f32 * GRID, 0., next.1 as f32 * GRID);
                pt.y = c.floor.floor(pt.x, pt.z, point.y + 0.43);
                if (pt.y - point.y).abs() > 0.21
                    || [(1., 0.), (-1., 0.), (0., 1.), (0., -1.)]
                        .into_iter()
                        .any(|(dx, dz)| {
                            (c.floor
                                .floor(pt.x + dx * 0.32, pt.z + dz * 0.32, pt.y + 0.43)
                                - pt.y)
                                .abs()
                                > 0.215
                        })
                    || c.floor.blocked(pt, clearance)
                    || c.floor.blocked(pt.lerp(point, 0.5), 0.36)
                {
                    continue;
                }
                // Shortcuts over small plinths or obliquely across multiple
                // risers are cheaper on a point grid than for the controller.
                // Prefer a level approach with room for the full capsule.
                let mut rough = 0.0f32;
                for (u, v) in [
                    (1., 0.),
                    (0., 1.),
                    (-1., 0.),
                    (0., -1.),
                    (0.707, 0.707),
                    (0.707, -0.707),
                    (-0.707, 0.707),
                    (-0.707, -0.707),
                ] {
                    let h = c.floor.floor(pt.x + u * 0.33, pt.z + v * 0.33, pt.y + 0.43);
                    rough = rough.max((h - pt.y).abs());
                }
                let bump = (pt.y - point.y).abs();
                let edge = (rough.min(0.25) * 85.).round() as i32;
                let step = (bump * 42.).round() as i32;
                let recovery = stalled
                    .iter()
                    .map(|p| ((0.95 - p.distance(pt)).max(0.) * 180.) as i32)
                    .sum::<i32>();
                let next_cost = next_cost + edge + step + recovery;
                if nodes.get(&next).is_some_and(|(n, _, _)| *n <= next_cost) {
                    continue;
                }
                let heuristic = (pt.distance(target) / GRID * 10.) as i32;
                nodes.insert(next, (next_cost, pt, here));
                pending.push(Reverse((next_cost + heuristic, next_cost, next)));
            }
        }
    }
    Err(format!(
        "no path to {target:?} from {start:?}, cells {}",
        nodes.len()
    ))
}

fn tick(c: &mut Campaign, record: &mut dyn FnMut(Command), cmd: Command) -> Result<(), String> {
    if cmd.arrival.is_some() {
        return Err("arrival during walking replay".into());
    }
    let before = c.player.position;
    record(cmd);
    c.step(cmd)
        .map_err(|e| format!("tick {} at {before:?} {e}", c.tick))?;
    let after = c.player.position;
    if before.distance(after) > 0.5 || c.floor.blocked(after, 0.33) {
        return Err(format!("invalid step {before:?} -> {after:?}"));
    }
    Ok(())
}

/// Enter small overlap sensors and brake on the target using only player controls.
fn precise_approach(
    c: &mut Campaign,
    emit: &mut dyn FnMut(Command),
    goal: Vec3,
    face: Vec3,
) -> Result<(), String> {
    let plan = |c: &Campaign, avoid: &[Vec3]| {
        route_within(c, goal, 0.39, None, avoid, Some(0.42))
            .or_else(|_| route_within(c, goal, 0.34, None, avoid, Some(0.49)))
    };
    let mut path = plan(c, &[])?;
    let mut i = 0;
    let mut stuck = 0;
    let mut avoid = Vec::new();
    for _ in 0..3600 {
        let pos = c.player.position;
        let gap = (pos - goal).with_y(0.).length();
        if gap < 0.045 {
            break;
        }
        while i < path.len() && (path[i] - pos).with_y(0.).length() < 0.19 {
            i += 1
        }
        let d = (path.get(i).copied().unwrap_or(goal) - pos)
            .with_y(0.)
            .normalize_or_zero();
        let f = c.player.forward().with_y(0.).normalize_or_zero();
        let speed = (gap * 0.5).clamp(0.085, 0.46);
        let turn = d.x.atan2(-d.z) - c.player.yaw;
        tick(
            c,
            emit,
            Command {
                movement: [speed * d.dot(f.cross(Vec3::Y)), 0., speed * d.dot(f)],
                look: [turn.sin().atan2(turn.cos()).clamp(-0.035, 0.035), 0.],
                ..Default::default()
            },
        )?;
        stuck = if c.player.position.distance(pos) < 0.00015 {
            stuck + 1
        } else {
            0
        };
        if stuck >= 14 {
            if gap < 0.09 {
                break;
            }
            if avoid.len() >= 3 {
                return Err(format!("Gallery stalled at {pos:?} toward {goal:?}"));
            }
            avoid.push(pos + d * 0.28);
            path = plan(c, &avoid)?;
            i = 0;
            stuck = 0;
        }
    }
    for _ in 0..104 {
        let v = face - c.player.position;
        let turn = v.x.atan2(-v.z) - c.player.yaw;
        tick(
            c,
            emit,
            Command {
                look: [turn.sin().atan2(turn.cos()).clamp(-0.038, 0.038), 0.],
                ..Default::default()
            },
        )?;
    }
    if c.player.position.distance(goal) > 0.20 {
        return Err(format!(
            "Gallery approach missed {:?} to {goal:?}",
            c.player.position
        ));
    }
    Ok(())
}
fn walk(
    c: &mut Campaign,
    record: &mut dyn FnMut(Command),
    target: Vec3,
    owner: Option<foreplay_ir::NodeId>,
) -> Result<(), String> {
    let plan = |c: &Campaign, avoid: &[Vec3]| {
        route(c, target, 0.54, owner, avoid).or_else(|_| route(c, target, 0.39, owner, avoid))
    };
    let mut avoid = vec![];
    let mut path = plan(c, &avoid)?;
    let mut i = 0;
    let mut stalls = 0;
    for _ in 0..(path.len() * 18 + 900).clamp(3600, 12000) {
        let pos = c.player.position;
        if i >= path.len() {
            break;
        }
        while i < path.len() && (pos - path[i]).with_y(0.).length() < 0.23 {
            i += 1;
        }
        if i >= path.len() {
            break;
        }
        let delta = (path[i] - pos).with_y(0.);
        let lead = (path[(i + 2).min(path.len() - 1)] - pos).with_y(0.);
        let f = c.player.forward().with_y(0.).normalize();
        let wish = (delta * 0.7 + lead * 0.3).normalize_or_zero() * 0.52;
        let input = Command {
            movement: [wish.dot(f.cross(Vec3::Y)), 0., wish.dot(f)],
            ..Default::default()
        };
        tick(c, record, input)?;
        if pos.distance(c.player.position) < 0.0001 {
            stalls += 1;
        } else {
            stalls = 0;
        }
        if stalls > 12 && avoid.len() < 4 {
            // Replan from the actual position after the ordinary controller
            // rejects a step. Preserve the failed inputs in the replay.
            avoid.push(pos + delta.normalize_or_zero() * 0.40);
            path = plan(c, &avoid)?;
            i = 0;
            stalls = 0;
        } else if stalls > 12 {
            return Err(format!(
                "blocked at {pos:?} toward {:?} leg {i}/{}",
                path[i],
                path.len()
            ));
        }
    }
    for _ in 0..25 {
        tick(c, record, Command::default())?;
    }
    let delta = target - c.player.position;
    let heading = delta.x.atan2(-delta.z);
    let turn = heading - c.player.yaw;
    tick(
        c,
        record,
        Command {
            look: [turn.sin().atan2(turn.cos()), 0.],
            ..Default::default()
        },
    )?;
    if delta.length() >= 3. {
        return Err(format!(
            "stalled at {:?} toward {target:?} leg {i}/{}",
            c.player.position,
            path.len()
        ));
    }
    Ok(())
}
fn press(
    c: &mut Campaign,
    record: &mut dyn FnMut(Command),
    buttons: u32,
    slot: u8,
) -> Result<(), String> {
    tick(
        c,
        record,
        Command {
            buttons,
            slot,
            ..Default::default()
        },
    )
}

/// Run on a freshly opened showcase campaign at the mounted core sublevel.
/// The callback observes immutable checkpoints, including the pre-use camera.
pub fn walk_delivery(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<(), String> {
    drive(c, &mut |_| {}, |c, label| {
        inspect(c, label);
        Ok(())
    })
}

/// Publish immutable per-stop command journals to a new directory. The
/// campaign itself uses a single rolling slot to preserve revision checks.
/// Replay that slot before the next input. Refuse stale state or fallback.
pub fn walk_delivery_checkpoints(
    c: &mut Campaign,
    dir: &Path,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<(), String> {
    if c.tick != 0 {
        return Err("checkpoint route requires a new campaign".into());
    }
    std::fs::create_dir(dir).map_err(|e| format!("new route directory required: {e}"))?;
    let rolling = SaveSlot::in_directory(dir, "rolling").map_err(|e| e.to_string())?;
    drive(c, &mut |_| {}, |c, label| {
        let expected = (c.tick, c.digest());
        let rev = c.save(&rolling)?;
        let generations = rolling.candidates().map_err(|e| e.to_string())?;
        let newest = generations
            .first()
            .filter(|g| g.revision == rev)
            .ok_or("snapshot revision changed")?;
        let archived = SaveSlot::in_directory(dir, label).map_err(|e| e.to_string())?;
        archived
            .publish(0, &newest.payload)
            .map_err(|e| e.to_string())?;
        let (restored, backup) = c.load(&rolling)?;
        if backup || (restored.tick, restored.digest()) != expected {
            return Err(format!("replay diverged at {label}"));
        }
        *c = restored;
        inspect(c, label);
        Ok(())
    })
}

/// Produce a validated, one-command-per-tick tape on a scratch campaign.
/// Start playback on a second, unmodified instance at the same arrival.
pub fn delivery_commands(c: &mut Campaign) -> Result<Vec<Command>, String> {
    delivery_tour(c, |_, _| {})
}

/// Record the control tape while observing every labelled stop.
pub fn delivery_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    let mut commands = Vec::new();
    drive(c, &mut |cmd| commands.push(cmd), |c, label| {
        inspect(c, label);
        Ok(())
    })?;
    Ok(commands)
}

fn drive(
    c: &mut Campaign,
    record: &mut dyn FnMut(Command),
    mut inspect: impl FnMut(&mut Campaign, &str) -> Result<(), String>,
) -> Result<(), String> {
    if c.tick != 0 || !c.play.hero.bag.slots.is_empty() {
        return Err("open a fresh campaign".into());
    }
    let k = i64::from(c.arrival().level);
    let scene = &c.world.scene;
    let mut clerk = None;
    let mut recipient = None;
    let mut workbench = None;
    let mut timber = None;
    let mut chest = None;
    let (quest, q) = c
        .play
        .play
        .quests
        .iter()
        .find(|(_, q)| {
            q.stages
                .iter()
                .any(|s| s.objectives.iter().any(|o| o.kind == Task::Deliver))
        })
        .ok_or("delivery quest missing")?;
    let quest = quest.clone();
    let material = q
        .stages
        .iter()
        .flat_map(|s| &s.objectives)
        .find(|o| o.kind == Task::Collect)
        .ok_or("missing material")?;
    let product = q
        .stages
        .iter()
        .flat_map(|s| &s.objectives)
        .find(|o| o.kind == Task::Craft)
        .ok_or("missing craft target")?;
    let recipe = c
        .play
        .book
        .recipes
        .iter()
        .find(|(_, r)| {
            r.output
                .id
                .as_ref()
                .is_some_and(|id| c.play.bindings.tags[id].contains(&product.target))
        })
        .ok_or("delivery recipe absent")?;
    let (recipe_key, output, count, wait) = (
        recipe.0.clone(),
        recipe.1.output.id.clone().ok_or("output absent")?,
        recipe.1.output.quantity,
        (recipe.1.seconds * 120.).ceil() as u32,
    );
    let next = c
        .play
        .play
        .quests
        .iter()
        .find(|(_, q)| q.required == [quest.clone()])
        .map(|(id, _)| id.clone())
        .ok_or("follow-up quest missing")?;
    for (i, o) in c.play.objects.iter().enumerate() {
        if scene.nodes[&o.node].properties.get("package_id") != Some(&foreplay_ir::IrValue::I64(k))
        {
            continue;
        }
        match &o.kind {
            Kind::Objective => {
                for route in &c.play.routes[&i] {
                    if route.quest == quest {
                        if route.kind == "deliver" {
                            recipient = Some(o.pos);
                        }
                        if route.stage == 0 {
                            clerk = Some(o.pos);
                        }
                    }
                }
            }
            Kind::Bench(t) if recipe.1.stations.contains(t) => workbench = Some(o.pos),
            Kind::Pickup(id, n)
                if *n >= material.amount && c.play.bindings.tags[id].contains(&material.target) =>
            {
                timber = Some(o.pos)
            }
            Kind::Chest
                if c.play
                    .routes
                    .get(&i)
                    .is_some_and(|v| v.iter().any(|r| r.quest == next)) =>
            {
                chest = Some(o.pos)
            }
            _ => {}
        }
    }
    let clerk = clerk.ok_or("arrival has no matching objective")?;
    let recipient = recipient.ok_or("missing recipient")?;
    let workbench = workbench.ok_or("missing workbench")?;
    let timber = timber.ok_or("missing pickup")?;
    let chest = chest.ok_or("missing quest chest")?;
    inspect(c, "start")?;
    press(c, record, QUESTS, 0)?;
    select(c, record, &quest)?;
    press(c, record, BACK, 0)?;
    for (target, label) in [
        (clerk, "talk"),
        (timber, "collect"),
        (workbench, "station"),
        (recipient, "deliver"),
        (clerk, "report"),
        (clerk, "accept"),
        (recipient, "signal"),
        (chest, "shipment"),
    ] {
        walk(c, record, target, None)?;
        inspect(c, label)?;
        press(c, record, INTERACT, 0)?;
        if label == "station" {
            if !matches!(c.play.menu, Menu::Craft(Some(_))) {
                return Err("bench did not open".into());
            }
            select(c, record, &recipe_key)?;
            for _ in 0..wait {
                tick(c, record, Command::default())?;
            }
            if c.play.hero.bag.count(&output) != count {
                return Err("station did not produce requested stack".into());
            }
            inspect(c, "crafted")?;
            press(c, record, BACK, 0)?;
        }
        if label == "deliver" && c.play.hero.bag.count(&output) != 0 {
            return Err("delivery did not transfer stack".into());
        }
    }
    if !c.play.hero.completed(&quest) || !c.play.hero.completed(&next) {
        return Err("missing quest completion".into());
    }
    inspect(c, "end")?;
    Ok(())
}

fn select(c: &mut Campaign, record: &mut dyn FnMut(Command), id: &str) -> Result<(), String> {
    let slot = c
        .play
        .choices()
        .iter()
        .position(|k| k == id)
        .ok_or("menu entry unavailable")?;
    if slot >= 9 {
        return Err("expected entry on first page".into());
    }
    press(c, record, 0, slot as u8 + 1)
}

/// Drive from the authored LI_Interaction start. A paired switch inverts a
/// three-lamp group, then a separate button opens its linked door.
pub fn fixture_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    use foreplay_ir::IrValue;
    let fixture = |c: &Campaign, e: i64| {
        c.play
            .fixtures()
            .find(|f| {
                let fields = &c.world.scene.nodes[&f.node].properties;
                fields.get("package_id") == Some(&IrValue::I64(i64::from(c.arrival().level)))
                    && fields.get("export_id") == Some(&IrValue::I64(e))
            })
            .ok_or_else(|| format!("Missing fixture {e} in arrival"))
    };
    let mut tape = Vec::new();
    let mut record = |cmd| tape.push(cmd);
    let button = fixture(c, 60)?;
    let remote = fixture(c, 55)?;
    walk(c, &mut record, button.pos, Some(button.node))?;
    for (n, label) in ["before", "inverted", "restored"].iter().enumerate() {
        if n > 0 {
            press(c, &mut record, INTERACT, 0)?;
            for _ in 0..30 {
                tick(c, &mut record, Command::default())?;
            }
        }
        let group = [
            fixture(c, 104)?.active,
            fixture(c, 105)?.active,
            fixture(c, 106)?.active,
        ];
        if group != [n != 1, n == 1, n == 1] {
            return Err(format!(
                "wrong light group {label} {group:?} at {:?}, {}",
                c.player.position,
                c.play.action()
            ));
        }
        inspect(c, label);
    }
    walk(c, &mut record, remote.pos, Some(remote.node))?;
    inspect(c, "gate");
    press(c, &mut record, INTERACT, 0)?;
    for _ in 0..120 {
        tick(c, &mut record, Command::default())?;
    }
    let gate = fixture(c, 66)?;
    if !gate.active || gate.phase != 1. {
        return Err(format!("gate did not open: {}", c.play.action()));
    }
    inspect(c, "open");
    Ok(tape)
}

fn approach(
    c: &mut Campaign,
    record: &mut dyn FnMut(Command),
    export: i64,
) -> Result<usize, String> {
    use foreplay_ir::IrValue;
    let owner = IrValue::I64(i64::from(c.arrival().level));
    let i = c
        .play
        .objects
        .iter()
        .position(|o| {
            let props = &c.world.scene.nodes[&o.node].properties;
            props.get("package_id") == Some(&owner)
                && props.get("export_id") == Some(&IrValue::I64(export))
        })
        .ok_or_else(|| format!("Missing arrival object {export}"))?;
    let obj = &c.play.objects[i];
    walk(c, record, obj.pos, Some(obj.node))?;
    if c.play.near != Some(i) {
        return Err(format!("Wrong interaction at {export}"));
    }
    Ok(i)
}

/// Real LI_Levels pickups, one earned point, four one-shot practice grants.
pub fn progression_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    use crate::hyper::session::{ALTERNATE, PROFILE};
    let mut tape = vec![];
    let mut record = |cmd| tape.push(cmd);
    approach(c, &mut record, 64)?;
    inspect(c, "experience");
    press(c, &mut record, INTERACT, 0)?;
    if c.play.player_level_clock() {
        for _ in 0..240 {
            if c.play.character_level() >= 2 {
                break;
            }
            tick(c, &mut record, Command::default())?;
        }
    }
    if c.play.character_level() != 2 || c.play.available_points()[0] != 1 {
        return Err("Missing character advancement".into());
    }
    let (_, before) = c.play.attribute_values("Health").ok_or("Missing health")?;
    press(c, &mut record, PROFILE, 0)?;
    inspect(c, "earned");
    select(c, &mut record, "Health")?;
    let (_, after) = c.play.attribute_values("Health").ok_or("Missing health")?;
    if after <= before || c.play.available_points()[0] != 0 {
        return Err("Unapplied point".into());
    }
    inspect(c, "spent");
    press(c, &mut record, BACK, 0)?;
    for id in [48, 47, 46, 45] {
        let i = approach(c, &mut record, id)?;
        if id == 48 {
            inspect(c, "practice");
        }
        press(c, &mut record, INTERACT, 0)?;
        if !c.play.practice_completed(c.play.objects[i].node) {
            return Err("Practice target not credited".into());
        }
    }
    if c.play.player_level_clock() {
        for _ in 0..240 {
            if c.play.hero.levels.values().filter(|&&v| v >= 2).count() >= 2 {
                break;
            }
            tick(c, &mut record, Command::default())?;
        }
    }
    press(c, &mut record, PROFILE, 0)?;
    press(c, &mut record, ALTERNATE, 0)?;
    if c.play.hero.xp.values().sum::<f64>() != 160.
        || c.play.hero.levels.values().filter(|&&v| v >= 2).count() != 2
    {
        return Err("Missing practice skill progress".into());
    }
    inspect(c, "skills");
    press(c, &mut record, BACK, 0)?;
    Ok(tape)
}

/// Equip one coordinated five-part set from the authored display in LI_Equipment.
pub fn wardrobe_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    use crate::hyper::session::INVENTORY;
    let mut tape = vec![];
    let mut record = |cmd| tape.push(cmd);
    for (n, (e, label)) in [
        (374, "body"),
        (373, "legs"),
        (377, "hands"),
        (391, "head"),
        (376, "feet"),
    ]
    .into_iter()
    .enumerate()
    {
        let i = approach(c, &mut record, e)?;
        let Kind::Pickup(id, _) = c.play.objects[i].kind.clone() else {
            return Err("Expected wearable pickup".into());
        };
        if !c.play.wearables.contains_key(&id) {
            return Err("Missing wardrobe binding".into());
        }
        if n == 0 {
            inspect(c, "display");
        }
        press(c, &mut record, INTERACT, 0)?;
        press(c, &mut record, INVENTORY, 0)?;
        select(c, &mut record, &id)?;
        if c.play.hero.equipped().len() != n + 1
            || !c.play.hero.equipped().values().any(|k| *k == id)
        {
            return Err(format!("Equipment unavailable for {label}"));
        }
        press(c, &mut record, BACK, 0)?;
        inspect(c, label);
    }
    inspect(c, "outfit");
    Ok(tape)
}

mod quests;
pub use quests::{expedition_tour, key_tour, quest_tour};

mod bays;
pub use bays::{larder_tour, salvage_tour, yard_tour};
mod workshop;
pub use workshop::{barter_tour, scholar_tour, storage_tour, workshop_tour};

mod conversation;
pub use conversation::voice_tour;
mod stations;
pub use stations::{counters_tour, doe_tour, memory_tour, readout_tour};
mod appearance;
mod exhibits;
mod manager;
pub use exhibits::{clock_tour, network_tour};
mod replication;
pub use replication::replication_tour;
mod transfer;
pub use transfer::{color_leg, transfer_leg};
mod village;
pub use village::village_tour;
mod loading;
pub use loading::loading_tour;
mod boards;
mod social;
pub use boards::{bubbles_tour, relay_tour, world_tour};
pub use social::{affiliation_tour, residents_tour};
mod escort;
pub use escort::escort_tour;
mod focus;
mod palette;
pub use focus::{chime_tour, focus_tour, guard_tour};
pub use palette::palette_tour;
mod precache;
pub use precache::precache_tour;
mod footsteps;
mod perspective;
pub use footsteps::footsteps_tour;
pub use perspective::first_person_tour;
mod survey;
pub use survey::survey_tour;
mod outline;
pub use outline::outline_tour;
mod pooling;
pub use pooling::pooling_tour;
mod distance;
pub use distance::distance_tour;
mod guides;
pub use guides::guide_tour;
mod gates;
pub use gates::gates_tour;
mod starwheel;
pub use starwheel::starwheel_tour;
mod cinema;
mod queue;
pub use queue::queue_tour;
mod production;
pub use production::production_tour;
mod infirmary;
pub use appearance::appearance_tour;
pub use cinema::cinema_tour;
pub use infirmary::infirmary_tour;
pub use manager::roster_tour;

mod field;
mod homestead;
pub use homestead::homestead_tour;
mod pack;
pub use field::{field_tour, outfitter_tour};
pub use pack::pack_tour;
mod loadout;
pub use loadout::loadout_tour;

mod library;
pub use library::{input_hint_tour, landmark_tour, library_tour, marker_tour, prompt_tour};

mod respawn;
pub use respawn::respawn_tour;

mod pickups;
pub use pickups::pickup_tour;
mod shortcuts;
pub use shortcuts::shortcuts_tour;

mod builder;
pub use builder::{builder_tour, foundry_tour, pantry_tour};

/// Generate a walk once, then verify all designated cuts by continuing
/// from the disk checkpoint and replaying the exact controller stream.
#[cfg(test)]
fn verify_stops(
    arrival: &str,
    stops: &[&str],
    run: impl FnOnce(&mut Campaign, &mut dyn FnMut(&Campaign, &str)) -> Result<Vec<Command>, String>,
) -> Result<(), String> {
    use crate::hyper::Project;
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let open = || {
        if let Some(key) = arrival.strip_prefix("wayfarer-") {
            let mut game = Campaign::open(&dir, &p, p.showcase, Some(key))?;
            game.enable_wayfarer(&p)?;
            return Ok(game);
        }
        match arrival.strip_prefix("map-") {
            Some(name) => Campaign::open(&dir, &p, p.resolve(name)?, None),
            None => Campaign::open(&dir, &p, p.showcase, Some(arrival)),
        }
    };
    let mut c = open()?;
    let mut checkpoints = BTreeMap::new();
    let tape = run(&mut c, &mut |c, label| {
        println!("{} {label}", c.tick);
        if stops.get(checkpoints.len()) == Some(&label) {
            checkpoints.insert(c.tick, c.digest());
        }
    })?;
    assert_eq!(checkpoints.len(), stops.len());
    let mut replay = open()?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let slot = SaveSlot::in_directory(
        std::env::temp_dir().join(format!("foreplay-walk-{arrival}-{nonce}")),
        "walk",
    )
    .map_err(|e| e.to_string())?;
    for cmd in tape {
        assert!(cmd.arrival.is_none());
        replay.step(cmd)?;
        if let Some(hash) = checkpoints.remove(&replay.tick) {
            assert_eq!(replay.digest(), hash);
            replay.save(&slot)?;
            let (loaded, backup) = replay.load(&slot)?;
            assert!(!backup);
            assert_eq!(hash, loaded.digest());
            assert_eq!(loaded.camera(2.5), replay.camera(2.5));
            assert_eq!(loaded.play.cinematic(), replay.play.cinematic());
            assert_eq!(loaded.replica(), replay.replica());
            assert_eq!(loaded.focus_view(), replay.focus_view());
            assert_eq!(loaded.leader_hint(), replay.leader_hint());
            assert_eq!(loaded.play.narrative_line(), replay.play.narrative_line());
            assert!(
                loaded
                    .play
                    .information_prompts()
                    .eq(replay.play.information_prompts())
            );
            assert!(
                loaded
                    .play
                    .information_beacons(loaded.player.position)
                    .eq(replay.play.information_beacons(replay.player.position))
            );
            social::verify_social(arrival, &loaded, &replay)?;
            assert_eq!(loaded.cube_label(), replay.cube_label());
            assert_eq!(loaded.session_label(), replay.session_label());
            assert_eq!(loaded.instance_label(), replay.instance_label());
            assert!(loaded.village_parts().eq(replay.village_parts()));
            assert_eq!(loaded.play.loading_request(), replay.play.loading_request());
            assert!(loaded.outline_controls().eq(replay.outline_controls()));
            assert!(loaded.symbol_motion().eq(replay.symbol_motion()));
            assert_eq!(
                loaded.play.footing(loaded.player.position),
                replay.play.footing(replay.player.position)
            );
            replay = loaded;
        }
    }
    assert!(checkpoints.is_empty());
    assert_eq!(c.digest(), replay.digest());
    assert_eq!(c.play.build_draws(), replay.play.build_draws());
    println!("{} ticks / {:016x}", c.tick, c.digest());
    Ok(())
}

/// Use the alternate action at placed clothing pads and exchange body and head layers.
pub fn fitting_tour(
    c: &mut Campaign,
    mut inspect: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    use crate::hyper::session::{ALTERNATE, INVENTORY};
    if c.tick != 0 || c.arrival().level != 1635 || !c.play.hero.bag.slots.is_empty() {
        return Err("Start at LI_Equipment".into());
    }
    let mut tape = vec![];
    let r = &mut |cmd| tape.push(cmd);
    for (e, label) in [
        (374, "coat"),
        (391, "hood"),
        (364, "replace"),
        (389, "match"),
        (302, "pack"),
    ] {
        let i = approach(c, r, e)?;
        let Kind::Pickup(id, 1) = c.play.objects[i].kind.clone() else {
            return Err("Missing clothes".into());
        };
        let group = c.play.slot_group(&id).ok_or("Wearable group")?;
        let prev = c
            .play
            .hero
            .equipped()
            .values()
            .find(|k| c.play.slot_group(k) == Some(group))
            .cloned();
        if !c.play.fitting(i) {
            return Err(format!("No wearable offer at {e}"));
        }
        press(c, r, ALTERNATE, 0)?;
        if !c.play.taken(c.play.objects[i].node)
            || !c.play.hero.equipped().values().any(|k| k == &id)
            || prev.is_some_and(|k| c.play.hero.bag.count(&k) != 1)
        {
            return Err(format!("Outfit change failed {}", c.play.status()));
        }
        inspect(c, label);
        workshop::wait(c, r, 150)?;
    }
    press(c, r, INVENTORY, 0)?;
    inspect(c, "kit");
    workshop::wait(c, r, 170)?;
    Ok(tape)
}
#[test]
#[ignore = "requires mounted Hyper"]
fn fitting_changes_slots_in_place() -> Result<(), String> {
    verify_stops("1635", &["hood", "replace", "pack"], |c, i| {
        fitting_tour(c, i)
    })
}

mod gather;
pub use gather::gathering_tour;

#[cfg(test)]
pub(crate) fn walk_to_food(c: &mut Campaign) -> Result<(), String> {
    let i = approach(c, &mut |_| {}, 133)?;
    press(c, &mut |_| {}, INTERACT, 0)?;
    if !c.play.taken(c.play.objects[i].node) {
        return Err("Food not collected".into());
    }
    Ok(())
}

pub use crate::hyper::session::sliding_tour;
#[test]
#[ignore = "requires local Hyper movement and level data"]
fn sliding_tour_restores() -> Result<(), String> {
    verify_stops(
        "5434",
        &[
            "approach", "sprint", "boost", "slide", "crouch", "recover", "finish",
        ],
        |c, inspect| sliding_tour(c, inspect),
    )
}

pub use crate::hyper::session::catch_tour;
#[test]
#[ignore = "requires the local Hyper locomotion course"]
fn catch_tour_restores() -> Result<(), String> {
    verify_stops(
        "5434",
        &["edge", "released", "miss", "hold", "grip", "pull", "top"],
        |c, inspect| catch_tour(c, inspect),
    )
}

pub use crate::hyper::session::roll_tour;
#[test]
#[ignore = "requires the local Hyper roll bank"]
fn roll_tour_restores() -> Result<(), String> {
    verify_stops(
        "5434",
        &["lane", "first", "launch", "roll", "land", "side", "done"],
        |c, inspect| roll_tour(c, inspect),
    )
}
