/// Relax the lateral contact force over rolling distance. The current contact
/// limit and slip direction constrain the result immediately.
pub(super) fn relax_force(
    previous_n: f32,
    target_n: f32,
    limit_n: f32,
    distance_m: f32,
    length_m: f32,
) -> f32 {
    let blend = -(-distance_m / length_m).exp_m1();
    let force = previous_n + (target_n - previous_n) * blend;
    if force * target_n > 0.0 {
        force.clamp(-limit_n, limit_n)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::relax_force;

    #[test]
    fn reaches_one_time_constant_over_one_relaxation_length() {
        let one = relax_force(0.0, 900.0, 1000.0, 0.4, 0.4);
        let split = (0..8).fold(0.0, |previous, _| {
            relax_force(previous, 900.0, 1000.0, 0.05, 0.4)
        });
        assert!((one - 900.0 * (1.0 - (-1.0_f32).exp())).abs() < 0.001);
        assert!((split - one).abs() < 0.001);
    }

    #[test]
    fn immediately_respects_a_wet_contact_and_never_pushes_against_the_new_goal() {
        assert_eq!(relax_force(800.0, 180.0, 200.0, 0.05, 0.4), 200.0);
        assert_eq!(relax_force(180.0, -180.0, 200.0, 0.05, 0.4), 0.0);
        assert_eq!(relax_force(180.0, 0.0, 200.0, 0.05, 0.4), 0.0);
    }
}
