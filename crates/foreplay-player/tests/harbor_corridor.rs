// SPDX-License-Identifier: MPL-2.0
use foreplay_ir::IrScene;
use foreplay_player::hydration::{HydratedGameSession, HydrationError};

const SCENE: &str = include_str!("../../../templates/lantern-crossing/harbor_corridor.fscn");

#[test]
fn harbor_corridor_replays_from_ir_and_text() {
    let mut a = HydratedGameSession::from_fscn_str(SCENE).unwrap();
    let mut b =
        HydratedGameSession::try_from_ir_scene(IrScene::from_fscn_str(SCENE).unwrap()).unwrap();
    assert!(a.crossing.is_none());
    for name in ["HarborCorridor", "ZoneGraphTopology"] {
        assert!(
            a.telemetry_receipt()
                .active_subsystems
                .iter()
                .any(|n| n == name)
        );
    }
    for ticks in [1450, 950, 1200, 3000] {
        let receipt = a.run_headless_ticks(ticks);
        for _ in 0..ticks {
            b.step_120hz();
        }
        assert_eq!(receipt, b.telemetry_receipt());
        assert_eq!(a.corridor, b.corridor);
        let h = a.corridor.as_ref().unwrap();
        h.validate_state().unwrap();
        match receipt.frame_count {
            1450 => {
                assert!(h.blocked_ticks() > 0);
                assert_eq!(h.connector().occupancy, 2);
            }
            2400 => {
                assert!(h.crossing_occupied());
                assert!(h.clearance_holds() > 0);
            }
            3600 => assert_eq!(h.connector().reserved, 1),
            6600 => {
                assert_eq!(h.cleared(), 5);
                assert_eq!(h.vehicles().count(), 0);
            }
            _ => unreachable!(),
        }
        println!(
            "{} ticks session {:016x} corridor {:016x}",
            receipt.frame_count,
            receipt.state_hash_u64,
            h.state_hash()
        );
    }
    let mut changed = a.clone();
    changed.corridor.as_mut().unwrap().step();
    assert_ne!(
        a.telemetry_receipt().state_hash_u64,
        changed.telemetry_receipt().state_hash_u64
    );
}

#[test]
fn harbor_corridor_rejects_a_disconnected_route() {
    let blocked = SCENE.replace("closed = false", "closed = true");
    assert!(matches!(
        HydratedGameSession::from_fscn_str(&blocked),
        Err(HydrationError::Corridor(_))
    ));
    let ir = IrScene::from_fscn_str(&blocked).unwrap();
    assert!(matches!(
        HydratedGameSession::try_from_ir_scene(ir),
        Err(HydrationError::Corridor(_))
    ));
}
