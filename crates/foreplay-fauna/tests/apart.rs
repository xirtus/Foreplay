//! Two animals that fight are two bodies: whole hunts, from the leap to the meal, measured on
//! their skins.

#[path = "../examples/grapple.rs"]
#[allow(dead_code)]
mod grapple;

/// Seconds that trunk, forelegs and hind legs of the hunter may be more than 5 cm in the
/// other one. Paws dig in, and a leg brushes past; skins this coarse are off by a centimetre.
fn stays_out(cat: &str, prey: &str, most: [f32; 3], steep: f32) {
    std::thread::scope(|s| {
        for side in [1.0, -1.0] {
            s.spawn(move || {
                let set = |name: &str| match name {
                    "SIDE" => Some(side),
                    "STEEP" => Some(steep),
                    "DRAGS" => Some(12.0),
                    _ => None,
                };
                let parts = grapple::hunt([cat, prey], 0.05, None, set);
                assert!(parts.last().is_some_and(|p| p.0 == "meal"), "{cat} and {prey}: no meal");
                for (piece, most) in [0, 2, 3].into_iter().zip(most) {
                    let long: f32 = parts.iter().map(|p| p.1[piece].3).sum();
                    let deep = parts.iter().map(|p| p.1[piece].0).fold(0.0, f32::max);
                    println!("{cat} and {prey}, {side}: {} {long:.1} s, {deep:.3}", grapple::PIECES[piece]);
                    assert!(long <= most, "{cat} from {side}: its {} is in the {prey} for {long} s, {deep} m deep", grapple::PIECES[piece]);
                }
            });
        }
    });
}

#[test]
fn a_puma_is_not_in_its_deer() {
    stays_out("puma", "deer", [0.5, 1.6, 1.4], 0.0);
}

#[test]
fn a_puma_is_not_in_its_deer_on_a_slope() {
    stays_out("puma", "deer", [0.5, 1.6, 1.4], 0.25);
}

#[test]
fn a_bobcat_is_not_in_its_hare() {
    stays_out("bobcat", "hare", [0.0, 0.0, 0.0], 0.0);
}
