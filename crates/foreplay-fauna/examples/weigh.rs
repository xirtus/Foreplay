//! What an animal weighs without its coat: the volume inside its skin, a litre
//! to the kilogram. `weigh [NAME]`. A body that is too heavy was fitted to the
//! outline of its fur.
use bevy_math::vec3;
use foreplay_fauna::Plan;

fn main() {
    let only = std::env::args().nth(1);
    let all = [
        Plan::deer(4),
        Plan::horse(4),
        Plan::lynx(4),
        Plan::lioness(4),
        Plan::lion(4),
        Plan::tiger(4),
        Plan::leopard(4),
        Plan::puma(4),
        Plan::bobcat(4),
        Plan::bear(4),
        Plan::raccoon(4),
        Plan::mouse(4),
    ];
    for plan in all {
        if only
            .as_ref()
            .is_some_and(|o| !plan.name.contains(o.as_str()))
        {
            continue;
        }
        let ends = || plan.bones.iter().flat_map(|b| [b.head, b.tail]);
        let low = ends().reduce(|a, b| a.min(b)).unwrap_or_default();
        let high = ends().reduce(|a, b| a.max(b)).unwrap_or_default();
        let room = (high - low).max_element() * 0.35;
        let (low, high) = (low - room, high + room);
        let cell = (high - low).max_element() / 120.0;
        let n = ((high - low) / cell).ceil().as_uvec3();
        // Along the animal: kilograms in every slice.
        let mut along = vec![0.0f32; 12];
        for z in 0..n.z {
            let mut inside = 0u32;
            for y in 0..n.y {
                for x in 0..n.x {
                    let p = low + (vec3(x as f32, y as f32, z as f32) + 0.5) * cell;
                    inside += u32::from(plan.outside(p) < 0.0);
                }
            }
            along[(z * 12 / n.z) as usize] += inside as f32 * cell.powi(3) * 1000.0;
        }
        let kg: f32 = along.iter().sum();
        println!(
            "{}: {kg:.4} kg inside the skin, {:.4} in its plan, hip at {:.3} m",
            plan.name, plan.mass, plan.hip
        );
        println!("  from tail to nose: {along:.4?}");
    }
}
