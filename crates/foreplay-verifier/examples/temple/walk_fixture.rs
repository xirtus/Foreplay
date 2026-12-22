// SPDX-License-Identifier: GPL-3.0-only
//! Assemble the same collision boxes and button sequence for native and GPU
//! lockstep and reconcile with the live floating-point player.
use super::{HydratedGameSession, Result, SCENE, walk};
use bevy_math::{Vec2, Vec3};
use foreplay_ir::IrValue;

pub const SHADER: &str = include_str!("walk.wgsl");

fn mm(v: f32) -> i32 {
    (v * 1000.0).round() as i32
}

pub fn generate() -> Result<([i32; 2048], [i32; 8000])> {
    let mut session = HydratedGameSession::from_fscn_str(SCENE).map_err(|e| format!("{e}"))?;
    let hero = session.temple_walk.as_ref().ok_or("missing walk")?;
    let speed = match session.scene.nodes[&hero.hero]
        .properties
        .get("walk_speed_mps")
    {
        Some(IrValue::F64(v)) => *v as f32,
        Some(IrValue::I64(v)) => *v as f32,
        _ => return Err("missing Temple speed".into()),
    };
    let mut input = [0i32; 2048];
    input[..3].copy_from_slice(&hero.position.to_array().map(mm));
    input[3..7].copy_from_slice(&[mm(speed / 120.0), 850, 400, 1000]);
    for body in &session.physics_world.static_aabbs {
        if body.collision_layer & 1 == 0 {
            continue;
        }
        let index = input[7] as usize;
        if index >= walk::BOX_LIMIT {
            return Err("too many Temple colliders".into());
        }
        let timber = session.scene.nodes.values().any(|node| {
            node.groups.iter().any(|g| g == "timber")
                && matches!(node.properties.get("position"),Some(IrValue::Vec3(pos))
                if Vec3::from_array(*pos).abs_diff_eq((body.min+body.max)*0.5,0.0001))
        });
        let offset = 8 + index * 7;
        input[offset..offset + 3].copy_from_slice(&body.min.to_array().map(mm));
        input[offset + 3..offset + 6].copy_from_slice(&body.max.to_array().map(mm));
        input[offset + 6] = i32::from(timber);
        input[7] += 1;
    }
    // Walk to the pier edge and hold, return to the center, cross onto
    // stone, then walk into the first pillar and keep pushing against it.
    let keys = &mut input[walk::KEYS..];
    keys[..90].fill(4);
    keys[90..170].fill(2);
    keys[170..770].fill(1);
    keys[770..].fill(4);
    let mut output = [0i32; 8000];
    walk::replay(&input, &mut output);
    for (i, chunk) in output.chunks_exact(8).enumerate() {
        let stick = match input[walk::KEYS + i] {
            1 => Vec2::NEG_Y,
            2 => Vec2::NEG_X,
            3 => Vec2::Y,
            4 => Vec2::X,
            _ => Vec2::ZERO,
        };
        session.temple_walk.as_mut().unwrap().set_input(Some(stick));
        session.step_120hz();
        let hero = session.temple_walk.as_ref().unwrap();
        let position = hero.position.to_array().map(mm);
        if position != chunk[..3] {
            return Err(format!(
                "player position mismatch on tick {}: {position:?} vs {:?}",
                i + 1,
                &chunk[..3]
            )
            .into());
        }
    }
    let hero = session.temple_walk.as_ref().unwrap();
    let last = &output[output.len() - 8..];
    if last[4..].iter().any(|&v| v <= 0)
        || hero.wood_steps != last[4] as u64
        || hero.stone_steps != last[5] as u64
    {
        return Err(format!(
            "incomplete walk or footstep disagreement: {last:?}, wood={}, stone={}",
            hero.wood_steps, hero.stone_steps
        )
        .into());
    }
    Ok((input, output))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn route_uses_support_and_obstacle_checks() {
        let (input, expected) = generate().unwrap();
        assert_eq!(input[3], 25);
        assert_eq!(expected[7999], 10);
        assert!(expected[7998] > 0);
        let module = wgpu::naga::front::wgsl::parse_str(SHADER).unwrap();
        use wgpu::naga::valid::*;
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap();
    }
}
