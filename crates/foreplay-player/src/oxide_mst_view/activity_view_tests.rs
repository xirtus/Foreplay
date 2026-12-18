// SPDX-License-Identifier: MPL-2.0

use super::*;
use oxide_mst::PersistentActorId;

fn scene_view() -> OxideSim {
    let mut sim = OxideSim::new(true, true, true).expect("headless view");
    sim.nodes.push(InteractNode {
        pos: Vec3::Z * 24.0,
        kind: InteractNodeKind::Station,
        label: "Workbench".into(),
        remaining_hits: 1,
    });
    sim
}

fn structure(
    id: u32,
    category: combat_ui::BuildCategory,
    pos: Vec3,
    node: usize,
) -> PlacedStructure {
    PlacedStructure {
        id: PersistentActorId(id),
        category,
        pos,
        yaw: 0.0,
        scene_node: Some(node),
    }
}

#[test]
fn oxide_mst_build_view_tombstones_keep_sparse_station_ids_on_late_join() {
    use combat_ui::BuildCategory;

    let first_fire = structure(1, BuildCategory::Campfire, Vec3::NEG_Z, 3);
    let bench = structure(2, BuildCategory::Workbench, Vec3::NEG_Z * 5.0, 8);
    let new_fire = structure(3, BuildCategory::Campfire, Vec3::X, 11);
    let authored_emitter = first_fire.pos + Vec3::Y * 0.32;
    let mut current = scene_view();
    current.fire_emitters.push(authored_emitter);
    current.show_committed_structure(first_fire);
    current.show_committed_structure(bench);
    assert_eq!(current.nearby_crafting_station("Campfire"), Some(3));
    assert_eq!(current.fire_emitters.len(), 2);

    current.remove_committed_structure(first_fire);
    assert_eq!(current.fire_emitters, vec![authored_emitter]);
    assert_eq!(current.nearby_crafting_station("Campfire"), None);
    current.nodes[3].remaining_hits = 1; // Periodic snapshots refresh the hit count.
    assert!(current.nearest_interactable().is_none());
    assert_eq!(current.nodes[8].label, "Workbench");
    current.show_committed_structure(new_fire);
    assert_eq!(current.nearby_crafting_station("Campfire"), Some(11));

    let mut late = scene_view();
    late.fire_emitters.push(authored_emitter);
    for piece in current.placed_structures.iter().copied() {
        late.show_committed_structure(piece);
    }
    assert_eq!(late.placed_structures, vec![bench, new_fire]);
    assert_eq!(late.fire_emitters, current.fire_emitters);
    assert_eq!(late.nodes.len(), 12);
    assert_eq!(late.nodes[0].label, "Workbench");
    assert_eq!(late.nodes[8].label, "Workbench");
    assert_eq!(late.nodes[11].label, "Campfire");
    for gap in [1, 2, 3, 4, 5, 6, 7, 9, 10] {
        assert!(!systems::SurvivalHost::supports_node(&late.nodes[gap]));
    }
    assert_eq!(late.nearest_interactable().map(|(id, _)| id), Some(11));
}
