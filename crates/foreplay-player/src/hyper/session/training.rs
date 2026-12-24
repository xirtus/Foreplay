// SPDX-License-Identifier: MPL-2.0
//! LI_Locomotion acceptance route. Use the same public movement, camera
//! and action commands as the desktop player, including stopping distance.
use super::*;
use crate::hyper_play::navigation::route_within;

struct Trail<'a> {
    game: &'a mut Campaign,
    tape: Vec<Command>,
}
impl Trail<'_> {
    fn send(&mut self, cmd: Command) -> Result<(), String> {
        let before = self.game.player.position;
        self.game.step(cmd)?;
        let after = self.game.player.position;
        if before.distance(after) > 0.35 || self.game.floor.blocked(after, RADIUS) {
            return Err(format!("Unsupported training move {before:?} to {after:?}"));
        }
        self.tape.push(cmd);
        Ok(())
    }
    fn wait(&mut self, n: u32) -> Result<(), String> {
        for _ in 0..n {
            self.send(Command::default())?
        }
        Ok(())
    }
    fn steer(&mut self, dir: Vec3, power: f32) -> Result<(), String> {
        let f = self.game.player.forward().with_y(0.).normalize_or_zero();
        let angle = dir.x.atan2(-dir.z) - self.game.player.yaw;
        self.send(Command {
            look: [angle.sin().atan2(angle.cos()).clamp(-0.035, 0.035), 0.],
            movement: [dir.dot(f.cross(Vec3::Y)) * power, 0., dir.dot(f) * power],
            ..Default::default()
        })
    }
    fn walk(&mut self, goal: Vec3) -> Result<(), String> {
        let path = route_within(self.game, goal, 0.47, None, &[], Some(0.24))
            .or_else(|_| route_within(self.game, goal, 0.365, None, &[], Some(0.24)))?;
        let mut i = 0;
        for _ in 0..path.len() * 28 + 540 {
            let pos = self.game.player.position;
            if pos.distance(goal) < 0.09 {
                self.wait(30)?;
                return Ok(());
            }
            while i < path.len() && path[i].distance(pos) < 0.21 {
                i += 1
            }
            let target = path.get(i).copied().unwrap_or(goal);
            let d = (target - pos).with_y(0.).normalize_or_zero();
            self.steer(d, ((goal - pos).length() * 0.58).clamp(0.12, 0.44))?;
        }
        Err(format!(
            "Course blocked at {:?}, heading for {goal:?}",
            self.game.player.position
        ))
    }
    fn face(&mut self, dir: Vec3) -> Result<(), String> {
        for _ in 0..95 {
            self.steer(dir, 0.)?
        }
        Ok(())
    }
    fn block(&self, id: i64) -> Result<bevy_math::Mat4, String> {
        self.game
            .placements
            .iter()
            .find(|p| {
                let n = &self.game.world.scene.nodes[&p.owner];
                n.properties.get("package_id") == Some(&IrValue::I64(5434))
                    && n.properties.get("export_id") == Some(&IrValue::I64(id))
            })
            .map(|p| p.matrix)
            .ok_or_else(|| format!("Missing locomotion block {id}"))
    }
}

/// Plan the original mounted locomotion yard. Start with station "5434".
/// Stage labels mark completed simulation ticks. Insert no extra input.
pub fn training_tour(
    c: &mut Campaign,
    mut mark: impl FnMut(&Campaign, &str),
) -> Result<Vec<Command>, String> {
    if c.tick != 0 || c.arrival().level != 5434 {
        return Err("Start training at the locomotion yard".into());
    }
    let mut trail = Trail {
        game: c,
        tape: Vec::new(),
    };
    trail.wait(60)?;
    mark(trail.game, "yard");
    for (id, title, ticks, rise) in [(245, "climb", 240, 2.5), (217, "mantle", 144, 1.)] {
        if id == 217 {
            let hurdle = trail.block(237)?;
            let dir = -hurdle.x_axis.truncate().normalize();
            let edge = hurdle.transform_point3(Vec3::new(100., 50., 0.));
            trail.walk(edge - dir * 0.70)?;
            trail.face(dir)?;
            trail.send(Command {
                movement: [0., 0., 1.],
                buttons: VAULT,
                ..Default::default()
            })?;
            trail.wait(35)?;
            if trail.game.player.vault_progress() != Some(0.5)
                || trail.game.player.ascent().is_some()
            {
                return Err("Missed low vault".into());
            }
            mark(trail.game, "vault");
            trail.wait(70)?;
        }
        let pose = trail.block(id)?;
        let p = pose.transform_point3(Vec3::new(50., 0., 0.));
        let dir = pose.y_axis.truncate().normalize();
        trail.walk(p - dir * 0.78)?;
        trail.face(dir)?;
        let y = trail.game.player.position.y;
        trail.send(Command {
            movement: [0., 0., 1.],
            buttons: VAULT,
            ..Default::default()
        })?;
        if !trail
            .game
            .player
            .ascent()
            .is_some_and(|(v, _)| (v - rise).abs() < 0.10)
        {
            return Err(format!(
                "Missed {title} from {:?}",
                trail.game.player.position
            ));
        }
        trail.wait(ticks / 2 - 1)?;
        mark(trail.game, title);
        trail.wait(ticks / 2 + 30)?;
        if (trail.game.player.position.y - y - rise).abs() > 0.10 {
            return Err(format!("Incomplete {title}"));
        }
        for _ in 0..116 {
            trail.steer(dir, 0.7)?
        }
        trail.wait(112)?;
        mark(trail.game, if id == 245 { "drop" } else { "landing" });
    }
    let [a, b] = trail.game.zipline().ok_or("Missing cable")?;
    trail.walk(a.lerp(b, 0.10).with_y(a.y))?;
    trail.face((b - a).with_y(0.).normalize())?;
    mark(trail.game, "cable");
    trail.send(Command {
        buttons: INTERACT,
        ..Default::default()
    })?;
    trail.wait(134)?;
    if !trail.game.riding() {
        return Err(format!("No cable at {:?}", trail.game.player.position));
    }
    mark(trail.game, "ride");
    trail.wait(185)?;
    if trail.game.riding() || trail.game.player.position.distance(b) > 2. {
        return Err("Cable did not land".into());
    }
    mark(trail.game, "summit");
    trail.wait(120)?;
    Ok(trail.tape)
}

#[path = "sliding/tour.rs"]
mod slide_tour;
pub use slide_tour::sliding_tour;

#[path = "catch/tour.rs"]
mod airborne;
pub use airborne::catch_tour;

#[path = "roll/tour.rs"]
mod roll_course;
pub use roll_course::roll_tour;

#[path = "steed/tour.rs"]
mod hart;
pub use hart::trail_tour;
