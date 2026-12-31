use bevy_math::{Vec2, Vec3};
use foreplay_audio::CrowdMoodHistogram;
use foreplay_eris::society::{HostIncident, RoadGraph};
use foreplay_gameplay::{Surface, WaterSample, WorldQuery};
use foreplay_showcase::layout::{Layout, Road, RoadKind};
use foreplay_showcase::play::audio::GameAudio;
use foreplay_showcase::play::drive::Garage;
use foreplay_showcase::play::society_live::{
    IslandSocietyBridge, NetworkRoadGraph, minimal_layout,
};
use foreplay_showcase::play::traffic::Traffic;

struct FlatWorld;

impl WorldQuery for FlatWorld {
    fn height(&self, _x: f32, _z: f32) -> f32 {
        2.0
    }

    fn blocked(&self, _p: Vec3, _r: f32) -> bool {
        false
    }

    fn push_out(&self, _p: Vec3, _r: f32) -> Vec2 {
        Vec2::ZERO
    }

    fn surface(&self, _x: f32, _z: f32) -> Surface {
        Surface::Asphalt
    }

    fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<WaterSample> {
        None
    }
}

fn synthetic_cross_layout() -> Layout {
    let ew_pts: Vec<Vec3> = (0..=10)
        .map(|i| Vec3::new(-150.0 + i as f32 * 30.0, 2.0, 0.0))
        .collect();
    let ns_pts: Vec<Vec3> = (0..=10)
        .map(|i| Vec3::new(0.0, 2.0, -150.0 + i as f32 * 30.0))
        .collect();
    let harbor_pts: Vec<Vec3> = (0..=6)
        .map(|i| Vec3::new(260.0 + i as f32 * 20.0, 2.0, 240.0))
        .collect();

    let mut lay = minimal_layout(vec![
        Road {
            pts: ew_pts,
            width: 8.0,
            kind: RoadKind::Asphalt,
            closed: false,
        },
        Road {
            pts: ns_pts,
            width: 6.0,
            kind: RoadKind::Lane,
            closed: false,
        },
        Road {
            pts: harbor_pts,
            width: 6.0,
            kind: RoadKind::Asphalt,
            closed: false,
        },
    ]);
    lay.town.plaza = Vec3::new(0.0, 2.0, 0.0);
    lay.harbor.plaza = Vec3::new(320.0, 2.0, 240.0);
    lay
}

fn assert_finite_non_neg_zero(v: f32, label: &str) {
    assert!(v.is_finite(), "{label} must be finite, got {v}");
    assert!(
        !(v == 0.0 && v.is_sign_negative()),
        "{label} must not be negative zero"
    );
}

#[test]
fn builds_graph_and_bridge_from_minimal_layout() {
    let lay = synthetic_cross_layout();
    let traffic = Traffic::new(&lay);
    let graph = NetworkRoadGraph::from_layout(&lay, &traffic.net);

    assert_eq!(graph.edge_count(), 3);
    assert_eq!(graph.lane_count(), 3);
    assert!(!graph.is_empty());
    assert_eq!(graph.town_count(), 2);

    for lane in 0..traffic.net.lanes.len() {
        let edge = graph.edge_for_lane(lane).expect("lane mapped to edge");
        assert_eq!(graph.lane_for_edge(edge), Some(lane));
        assert!(graph.edge_length_m(edge).is_finite() && graph.edge_length_m(edge) > 0.0);
        assert!(graph.edge_speed_mps(edge).is_finite() && graph.edge_speed_mps(edge) > 0.0);
        assert!(graph.edge_capacity(edge) >= 1);
    }

    let e0 = graph.edge_for_lane(0).unwrap();
    let e1 = graph.edge_for_lane(1).unwrap();
    let e2 = graph.edge_for_lane(2).unwrap();
    assert!(graph.edge_neighbors(e0).contains(&e1));
    assert!(graph.edge_neighbors(e1).contains(&e0));
    assert_eq!(graph.edge_town(e0), 0);
    assert_eq!(graph.edge_town(e2), 1);

    let bridge = IslandSocietyBridge::new(&lay, &traffic, 7);
    let snap = bridge.snapshot(&traffic);
    assert_eq!(snap.edge_count, 3);
    assert_eq!(snap.ledger_delta_cents, 0);
    assert_eq!(snap.mean_speed_scale, 1.0);
    assert_eq!(snap.mean_congestion, 0.0);
}

#[test]
fn steps_produce_bounded_finite_snapshots_and_speed_scales() {
    let lay = synthetic_cross_layout();
    let mut traffic = Traffic::new(&lay);
    let mut garage = Garage::new();
    traffic.spawn(&mut garage, &FlatWorld, Vec3::new(0.0, 2.0, -500.0));

    let mut bridge = IslandSocietyBridge::new(&lay, &traffic, 123);

    bridge.sync_traffic(&mut traffic);
    for _ in 0..240 {
        bridge.sync_traffic(&mut traffic);
        bridge.step(1.0 / 120.0);
    }
    bridge.step(3_600.0);
    bridge.sync_traffic(&mut traffic);

    let snap = bridge.snapshot(&traffic);
    assert_eq!(snap.hour, 9);
    assert_eq!(snap.ledger_delta_cents, 0);
    assert_finite_non_neg_zero(snap.mean_congestion, "mean_congestion");
    assert_finite_non_neg_zero(snap.max_congestion, "max_congestion");
    assert_finite_non_neg_zero(snap.mean_speed_scale, "mean_speed_scale");
    assert_finite_non_neg_zero(snap.ambient_db_spl, "ambient_db_spl");
    assert!((0.0..=1.0).contains(&snap.mean_congestion));
    assert!((0.0..=2.0).contains(&snap.mean_speed_scale));

    let mut occupied = [false; 3];
    for lane in traffic.active_driver_lanes() {
        if let Some(slot) = occupied.get_mut(lane) {
            *slot = true;
        }
    }
    for lane in 0..traffic.net.lanes.len() {
        let s = traffic.lane_speed_scale(lane);
        assert!(s.is_finite() && (0.0..=2.0).contains(&s), "lane {lane} scale {s}");
        if !occupied[lane] {
            assert_eq!(s, 1.0, "uncongested empty lane {lane} must stay at 1.0");
        }
    }
}

#[test]
fn incident_reduces_lane_speed_scale_and_clears_after_dispatch() {
    let lay = synthetic_cross_layout();
    let mut traffic = Traffic::new(&lay);
    let mut bridge = IslandSocietyBridge::new(&lay, &traffic, 99);

    bridge.sync_traffic(&mut traffic);
    assert_eq!(traffic.lane_speed_scale(0), 1.0);

    let incident = bridge.report_incident(HostIncident::RoadBlock {
        edge: 0,
        severity_u8: 3,
    });
    assert!(incident.is_some());

    bridge.sync_traffic(&mut traffic);
    let slowed = traffic.lane_speed_scale(0);
    assert!(slowed < 1.0 && slowed >= 0.15, "expected slowdown on edge 0, got {slowed}");
    let during = bridge.snapshot(&traffic);
    assert!(during.blocked_vehicles > 0);
    assert!(during.active_dispatches > 0);
    assert!(during.active_memes > 0);

    bridge.step(240.0);
    bridge.sync_traffic(&mut traffic);
    assert_eq!(traffic.lane_speed_scale(0), 1.0);
    let after = bridge.snapshot(&traffic);
    assert_eq!(after.blocked_vehicles, 0);
    assert!(after.resolved_dispatches >= 1);
}

#[test]
fn identical_seeds_are_deterministic() {
    let lay = synthetic_cross_layout();
    let mut t1 = Traffic::new(&lay);
    let mut t2 = Traffic::new(&lay);

    let mut b1 = IslandSocietyBridge::new(&lay, &t1, 4242);
    let mut b2 = IslandSocietyBridge::new(&lay, &t2, 4242);
    let other_seed = IslandSocietyBridge::new(&lay, &t1, 4243);
    assert_ne!(b1.snapshot(&t1).checksum, other_seed.snapshot(&t1).checksum);

    for tick in 0..10 {
        if tick == 3 {
            let inc = HostIncident::Crash {
                edge: 0,
                driver: 1,
                severity_u8: 2,
            };
            b1.report_incident(inc);
            b2.report_incident(inc);
        }
        b1.sync_traffic(&mut t1);
        b2.sync_traffic(&mut t2);
        b1.step(1.5);
        b2.step(1.5);
    }

    assert_eq!(b1.snapshot(&t1), b2.snapshot(&t2));
    for lane in 0..t1.net.lanes.len() {
        assert_eq!(t1.lane_speed_scale(lane), t2.lane_speed_scale(lane));
    }
}

#[test]
fn acoustic_histogram_and_headless_audio_handoff() {
    let lay = synthetic_cross_layout();
    let mut traffic = Traffic::new(&lay);
    let mut bridge = IslandSocietyBridge::new(&lay, &traffic, 5);
    let mut audio = GameAudio::new();

    bridge.report_incident(HostIncident::Fire {
        edge: 0,
        severity_u8: 2,
    });
    bridge.sync_traffic(&mut traffic);

    let hist = bridge.push_acoustics(&mut audio);
    assert!(!bridge.acoustic_ring().is_empty());
    assert_finite_non_neg_zero(hist.happy, "happy");
    assert_finite_non_neg_zero(hist.angry, "angry");
    assert_finite_non_neg_zero(hist.panic, "panic");
    assert_finite_non_neg_zero(hist.mourn, "mourn");
    assert_finite_non_neg_zero(hist.density, "density");
    assert_finite_non_neg_zero(hist.distance_m, "distance_m");
    assert!((0.0..=1.0).contains(&hist.happy));
    assert!((0.0..=1.0).contains(&hist.angry));
    assert!((0.0..=1.0).contains(&hist.panic));
    assert!((0.0..=1.0).contains(&hist.mourn));
    assert!((0.0..=1.0).contains(&hist.density));
    assert!((0.0..=2_000.0).contains(&hist.distance_m));

    // Direct call with non-finite fields must be sanitized safely in headless mode.
    audio.apply_society_acoustics(CrowdMoodHistogram {
        total_people: 500,
        happy: f32::NAN,
        angry: f32::INFINITY,
        panic: -5.0,
        mourn: 2.0,
        density: 0.8,
        distance_m: f32::NAN,
    });
    let mut frames = [[0.0_f32; 2]; 256];
    audio.mix.render(&mut frames);
    for [l, r] in frames {
        assert!(l.is_finite() && r.is_finite());
    }
}

#[test]
fn empty_roads_and_degenerate_inputs_are_safe() {
    let lay = minimal_layout(vec![Road {
        pts: vec![Vec3::ZERO],
        width: 4.0,
        kind: RoadKind::Asphalt,
        closed: false,
    }]);
    let mut traffic = Traffic::new(&lay);
    let mut bridge = IslandSocietyBridge::new(&lay, &traffic, 0);
    let mut audio = GameAudio::new();

    assert!(bridge.graph().is_empty());
    bridge.set_listener_distance_m(f32::NAN);
    assert_eq!(bridge.listener_distance_m(), 2_000.0);
    bridge.set_population_estimate(0);

    bridge.step(f32::NAN);
    bridge.step(f32::INFINITY);
    bridge.step(f32::MAX);
    bridge.step(-10.0);
    bridge.step(0.0);
    bridge.sync_traffic(&mut traffic);
    let _ = bridge.push_acoustics(&mut audio);

    let snap = bridge.snapshot(&traffic);
    assert_eq!(snap.edge_count, 0);
    assert_eq!(snap.mean_congestion, 0.0);
    assert_eq!(snap.max_congestion, 0.0);
    assert_eq!(snap.mean_speed_scale, 1.0);
    assert_eq!(snap.ledger_delta_cents, 0);
    assert_finite_non_neg_zero(snap.ambient_db_spl, "ambient_db_spl");
    assert_eq!(snap.histogram.total_people, 0);
}
