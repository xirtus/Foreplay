//! Closed-loop inverse-square acoustic perception tests and micro-bench.

use bevy_math::Vec3;
use foreplay_eris::acoustic::{
    ALERT_AUDIBILITY_THRESHOLD, CONVERSATION_DB_SPL, DEFAULT_AMBIENT_DB, FULL_AUDIBILITY_SNR_DB,
    MAX_HEARING_RANGE_M, SHOUT_DB_SPL, SUNG_DB_SPL, WALL_OCCLUSION_DB, WHISPER_DB_SPL, audibility,
    db_at_distance, hearing_range_m,
};
use foreplay_eris::cast::{Cast, Character, Deed, Ground, Open, Role};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

const MOUTH_Y: f32 = 1.5;

struct WallAtZ {
    z: f32,
}

impl Ground for WallAtZ {
    fn sees(&self, from: Vec3, to: Vec3) -> bool {
        !((from.z < self.z && to.z > self.z) || (from.z > self.z && to.z < self.z))
    }
}

/// Vertical wall spanning `y <= top_y` along the plane `z = self.z`, recording
/// the exact ray endpoint `to` passed by `hear_acoustic`.
struct WallAtZHeight {
    z: f32,
    top_y: f32,
    last_to: Cell<Option<Vec3>>,
}

impl WallAtZHeight {
    fn new(z: f32, top_y: f32) -> Self {
        Self {
            z,
            top_y,
            last_to: Cell::new(None),
        }
    }
}

impl Ground for WallAtZHeight {
    fn sees(&self, from: Vec3, to: Vec3) -> bool {
        self.last_to.set(Some(to));
        let dz = to.z - from.z;
        if dz.abs() <= f32::EPSILON {
            return true;
        }
        let t = (self.z - from.z) / dz;
        if !(0.0..=1.0).contains(&t) {
            return true;
        }
        let y_at_wall = from.y + t * (to.y - from.y);
        y_at_wall > self.top_y
    }
}

#[test]
fn inverse_square_and_occlusion_physics() {
    // At 1 m, SNR is source - ambient.
    let snr_1m = db_at_distance(CONVERSATION_DB_SPL, 1.0, false, DEFAULT_AMBIENT_DB);
    assert!((snr_1m - (CONVERSATION_DB_SPL - DEFAULT_AMBIENT_DB)).abs() < 1e-4);

    // Doubling distance drops SPL by ~6.0206 dB.
    let snr_10m = db_at_distance(SHOUT_DB_SPL, 10.0, false, DEFAULT_AMBIENT_DB);
    let snr_20m = db_at_distance(SHOUT_DB_SPL, 20.0, false, DEFAULT_AMBIENT_DB);
    assert!(((snr_10m - snr_20m) - 20.0 * 2.0_f32.log10()).abs() < 1e-4);

    // Wall occlusion drops SNR by exactly WALL_OCCLUSION_DB.
    let snr_occ = db_at_distance(SHOUT_DB_SPL, 10.0, true, DEFAULT_AMBIENT_DB);
    assert!(((snr_10m - snr_occ) - WALL_OCCLUSION_DB).abs() < 1e-4);

    // Distance < 1 m clamps to 1 m reference distance (no amplification).
    assert_eq!(
        db_at_distance(SUNG_DB_SPL, 0.25, false, DEFAULT_AMBIENT_DB),
        db_at_distance(SUNG_DB_SPL, 1.0, false, DEFAULT_AMBIENT_DB)
    );

    // Audibility smoothstep endpoints and midpoint.
    assert_eq!(audibility(DEFAULT_AMBIENT_DB, 1.0, false, DEFAULT_AMBIENT_DB), 0.0);
    assert_eq!(
        audibility(
            DEFAULT_AMBIENT_DB + FULL_AUDIBILITY_SNR_DB,
            1.0,
            false,
            DEFAULT_AMBIENT_DB
        ),
        1.0
    );
    let mid = audibility(
        DEFAULT_AMBIENT_DB + FULL_AUDIBILITY_SNR_DB * 0.5,
        1.0,
        false,
        DEFAULT_AMBIENT_DB,
    );
    assert!((mid - 0.5).abs() < 1e-5, "smoothstep midpoint was {mid}");

    // hearing_range_m is exact 0 dB crossing and clamped to [0, 250].
    let r = hearing_range_m(CONVERSATION_DB_SPL, false, DEFAULT_AMBIENT_DB);
    let snr_at_r = db_at_distance(CONVERSATION_DB_SPL, r, false, DEFAULT_AMBIENT_DB);
    assert!(snr_at_r.abs() < 1e-4, "expected 0 dB at range {r}, got {snr_at_r}");
    assert_eq!(hearing_range_m(WHISPER_DB_SPL, true, DEFAULT_AMBIENT_DB), 0.0);
    assert_eq!(hearing_range_m(200.0, false, 0.0), MAX_HEARING_RANGE_M);

    // NaN and non-finite inputs never leak.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(audibility(bad, 5.0, false, DEFAULT_AMBIENT_DB), 0.0);
        assert_eq!(audibility(SHOUT_DB_SPL, bad, false, DEFAULT_AMBIENT_DB), 0.0);
        assert_eq!(audibility(SHOUT_DB_SPL, 5.0, false, bad), 0.0);
        assert_eq!(hearing_range_m(bad, false, DEFAULT_AMBIENT_DB), 0.0);
        assert_eq!(hearing_range_m(SHOUT_DB_SPL, false, bad), 0.0);
    }
}

#[test]
fn whisper_is_inaudible_behind_wall_or_at_12m() {
    let mut cast = Cast::new();
    let guard = cast.add(Character::new(Role::Fighter, 1, Vec3::ZERO).facing(Vec3::X));
    let speaker = cast.add(Character::new(Role::Player, 2, Vec3::new(0.0, 0.0, 2.0)));

    // Behind a wall at 2 m (mouth height 1.5 m).
    let wall = WallAtZ { z: 1.0 };
    let heard_wall = cast.hear_acoustic(
        Some(speaker),
        Vec3::new(0.0, MOUTH_Y, 2.0),
        WHISPER_DB_SPL,
        DEFAULT_AMBIENT_DB,
        &wall,
    );
    assert!(heard_wall.is_empty(), "whisper behind wall should be inaudible: {heard_wall:?}");
    assert!(cast.get(guard).heard().is_none());

    // Open air at 12 m (mouth height 1.5 m).
    let far = Vec3::new(0.0, MOUTH_Y, 12.0);
    let heard_far = cast.hear_acoustic(
        Some(speaker),
        far,
        WHISPER_DB_SPL,
        DEFAULT_AMBIENT_DB,
        &Open,
    );
    assert!(heard_far.is_empty(), "whisper at 12 m should be inaudible: {heard_far:?}");
    assert!(cast.get(guard).heard().is_none());
    assert_eq!(audibility(WHISPER_DB_SPL, 12.0, false, DEFAULT_AMBIENT_DB), 0.0);
    assert_eq!(audibility(WHISPER_DB_SPL, 2.0, true, DEFAULT_AMBIENT_DB), 0.0);
}

#[test]
fn occlusion_ray_uses_exact_source_height_no_double_offset() {
    let mut cast = Cast::new();
    let guard = cast.add(Character::new(Role::Fighter, 1, Vec3::ZERO).facing(Vec3::X));
    let speaker = cast.add(Character::new(Role::Player, 2, Vec3::new(0.0, 0.0, 2.0)));

    // Wall at z = 1.0 m rising to 2.0 m. Guard eye is at y = 1.6 m.
    // A mouth-height shout at y = 1.5 m crosses z = 1.0 m at y = 1.55 m (blocked).
    // If hear_acoustic erroneously added +1.5 m (y = 3.0 m), it would cross at
    // y = 2.3 m and shoot cleanly over the 2.0 m wall.
    let wall = WallAtZHeight::new(1.0, 2.0);
    let mouth_pos = Vec3::new(0.0, MOUTH_Y, 2.0);
    let heard_blocked = cast.hear_acoustic(
        Some(speaker),
        mouth_pos,
        SHOUT_DB_SPL,
        DEFAULT_AMBIENT_DB,
        &wall,
    );
    assert_eq!(wall.last_to.get(), Some(mouth_pos), "ground.sees must receive pos verbatim");
    assert_eq!(heard_blocked.len(), 1);
    assert_eq!(heard_blocked[0].listener, guard);
    assert!(heard_blocked[0].occluded, "2 m wall must occlude mouth-height source at 1.5 m");

    // Source genuinely above the wall at y = 2.8 m crosses z = 1.0 m at y = 2.2 m (clear).
    let high_pos = Vec3::new(0.0, 2.8, 2.0);
    let heard_clear = cast.hear_acoustic(
        Some(speaker),
        high_pos,
        SHOUT_DB_SPL,
        DEFAULT_AMBIENT_DB,
        &wall,
    );
    assert_eq!(wall.last_to.get(), Some(high_pos), "ground.sees must receive high pos verbatim");
    assert_eq!(heard_clear.len(), 1);
    assert!(!heard_clear[0].occluded, "source above 2 m wall must not be occluded");

    // Same mouth-height source with no wall proves occlusion loss matches WALL_OCCLUSION_DB.
    let heard_open = cast.hear_acoustic(
        Some(speaker),
        mouth_pos,
        SHOUT_DB_SPL,
        DEFAULT_AMBIENT_DB,
        &Open,
    );
    assert_eq!(heard_open.len(), 1);
    assert!(!heard_open[0].occluded);
    assert!(
        ((heard_open[0].snr_db - heard_blocked[0].snr_db) - WALL_OCCLUSION_DB).abs() < 1e-4,
        "expected occlusion drop of {WALL_OCCLUSION_DB} dB, got {} -> {}",
        heard_open[0].snr_db,
        heard_blocked[0].snr_db
    );
}

#[test]
fn shout_at_25m_alerts_guard_and_turns_toward_source() {
    let mut cast = Cast::new();
    let guard = cast.add(Character::new(Role::Fighter, 1, Vec3::ZERO).facing(Vec3::X));
    let shouter = cast.add(Character::new(Role::Player, 2, Vec3::new(0.0, 0.0, 25.0)));
    let pos = Vec3::new(0.0, MOUTH_Y, 25.0);

    let heard = cast.hear_acoustic(Some(shouter), pos, SHOUT_DB_SPL, DEFAULT_AMBIENT_DB, &Open);
    assert_eq!(heard.len(), 1, "shouter must skip self, guard must hear");
    assert_eq!(heard[0].listener, guard);
    assert!(!heard[0].occluded);
    assert!(
        heard[0].audibility >= ALERT_AUDIBILITY_THRESHOLD,
        "expected audibility >= {ALERT_AUDIBILITY_THRESHOLD}, got {}",
        heard[0].audibility
    );

    // Guard notices immediately and turns toward the shout.
    let g = cast.get(guard);
    assert_eq!(g.heard().map(|h| h.0), Some(pos));
    assert!(
        g.face.dot(Vec3::Z) > 0.99,
        "expected guard to face +Z toward shout, got {:?}",
        g.face
    );

    // Stepping wakes the guard's brain into LookInto toward pos.
    cast.step(0.1, &Open);
    let order = cast.order(guard);
    assert_eq!(order.deed, Deed::LookInto);
    assert_eq!(order.face, Some(pos));
    assert_eq!(order.go, Some(pos));
}

#[test]
fn crowd_ambient_masks_conversation_but_shout_breaks_through() {
    const CROWD_10K_DB: f32 = 68.0;

    let mut cast = Cast::new();
    let guard = cast.add(Character::new(Role::Fighter, 1, Vec3::ZERO).facing(Vec3::X));
    let speaker = cast.add(Character::new(Role::Player, 2, Vec3::new(0.0, 0.0, 4.0)));
    let pos_4m = Vec3::new(0.0, MOUTH_Y, 4.0);

    // Normal conversation at 4 m is completely masked by a 68 dB crowd.
    let conv_heard = cast.hear_acoustic(
        Some(speaker),
        pos_4m,
        CONVERSATION_DB_SPL,
        CROWD_10K_DB,
        &Open,
    );
    assert!(conv_heard.is_empty(), "conversation should be masked: {conv_heard:?}");
    assert!(cast.get(guard).heard().is_none());

    // An 88 dB shout at 4 m breaks through the crowd mask (> 0.0 audibility).
    let shout_4m = cast.hear_acoustic(Some(speaker), pos_4m, SHOUT_DB_SPL, CROWD_10K_DB, &Open);
    assert_eq!(shout_4m.len(), 1);
    assert_eq!(shout_4m[0].listener, guard);
    assert!(shout_4m[0].snr_db > 0.0, "shout SNR at 4 m was {}", shout_4m[0].snr_db);
    assert!(shout_4m[0].audibility > 0.0);

    // At 3 m (mouth height 1.5 m), the shout crosses ALERT_AUDIBILITY_THRESHOLD (0.35) and alerts the guard.
    let pos_3m = Vec3::new(0.0, MOUTH_Y, 3.0);
    let shout_3m = cast.hear_acoustic(Some(speaker), pos_3m, SHOUT_DB_SPL, CROWD_10K_DB, &Open);
    assert_eq!(shout_3m.len(), 1);
    assert!(
        shout_3m[0].audibility >= ALERT_AUDIBILITY_THRESHOLD,
        "shout at 3 m should alert guard, got {}",
        shout_3m[0].audibility
    );
    assert_eq!(cast.get(guard).heard().map(|h| h.0), Some(pos_3m));
}

#[test]
fn non_finite_and_dead_listeners_are_ignored() {
    let mut cast = Cast::new();
    let dead = cast.add(Character::new(Role::Fighter, 1, Vec3::new(0.0, 0.0, 2.0)));
    cast.get_mut(dead).health = 0.0;
    let live = cast.add(Character::new(Role::Fighter, 1, Vec3::new(0.0, 0.0, 3.0)));

    assert!(cast.hear_acoustic(None, Vec3::new(f32::NAN, 0.0, 0.0), SHOUT_DB_SPL, DEFAULT_AMBIENT_DB, &Open).is_empty());
    assert!(cast.hear_acoustic(None, Vec3::ZERO, f32::INFINITY, DEFAULT_AMBIENT_DB, &Open).is_empty());
    assert!(cast.hear_acoustic(None, Vec3::ZERO, SHOUT_DB_SPL, f32::NAN, &Open).is_empty());

    let heard = cast.hear_acoustic(None, Vec3::ZERO, SHOUT_DB_SPL, DEFAULT_AMBIENT_DB, &Open);
    assert_eq!(heard.len(), 1);
    assert_eq!(heard[0].listener, live);
}

#[test]
fn bench_audibility_10k() {
    const N: usize = 10_000;
    const ROUNDS: usize = 200;
    let start = Instant::now();
    let mut acc = 0.0_f32;
    for r in 0..ROUNDS {
        let amb = DEFAULT_AMBIENT_DB + (r % 5) as f32;
        for i in 0..N {
            let d = 1.0 + (i % 120) as f32 * 0.5;
            let occ = (i & 1) != 0;
            let src = if (i & 2) == 0 {
                SHOUT_DB_SPL
            } else {
                CONVERSATION_DB_SPL
            };
            acc += audibility(black_box(src), black_box(d), black_box(occ), black_box(amb));
        }
    }
    let elapsed = start.elapsed();
    let total_calls = (N * ROUNDS) as f64;
    let ns_per_call = elapsed.as_nanos() as f64 / total_calls;
    let evals_per_ms = total_calls / (elapsed.as_secs_f64() * 1_000.0);
    println!(
        "acoustic::audibility bench: {:.2} ns/call | {:.0} evals/ms | total {:.2} ms (acc={acc:.1})",
        ns_per_call,
        evals_per_ms,
        elapsed.as_secs_f64() * 1_000.0
    );
    assert!(acc.is_finite() && acc > 0.0);
}
