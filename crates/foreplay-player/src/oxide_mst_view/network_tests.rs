// SPDX-License-Identifier: MPL-2.0

use super::*;
use std::time::Duration;

const STEP: f32 = 1.0 / 60.0;

fn mirror_count(sim: &OxideSim) -> usize {
    match &sim.survival {
        SurvivalPeer::Remote(client) => client.mirrored_player_count(),
        SurvivalPeer::Local { .. } => 0,
    }
}

pub(super) fn face_point(sim: &mut OxideSim, point: Vec3, distance: f32, pitch: f32) {
    let offset = point - sim.player_pos;
    sim.cam_yaw = (-offset.x).atan2(-offset.z);
    sim.cam_pitch = pitch;
    sim.cam_arm_dist = distance;
}

pub(super) fn move_to(sim: &mut OxideSim, collider: &OxideCollisionWorld, target: Vec3) {
    sim.player_pos = target.with_y(
        collider
            .ground_height_at(target.x, target.z, target.y + 1.0, target.y - 2.0)
            .unwrap_or(target.y),
    );
    sim.player_vel = Vec3::ZERO;
    sim.grounded = true;
    sim.swimming = false;
}

fn step_clients(
    host: &mut network::Host,
    first: &mut OxideSim,
    second: &mut OxideSim,
    first_input: &mut InputState,
    collider: &OxideCollisionWorld,
) {
    step_both(
        host,
        first,
        second,
        first_input,
        &mut InputState::default(),
        collider,
    );
}

pub(super) fn step_both(
    host: &mut network::Host,
    first: &mut OxideSim,
    second: &mut OxideSim,
    first_input: &mut InputState,
    second_input: &mut InputState,
    collider: &OxideCollisionWorld,
) {
    first.step(STEP, first_input, collider);
    second.step(STEP, second_input, collider);
    host.pump(STEP).expect("host poll");
    // UDP snapshots are paced by wall time. Accelerate only the fixed simulation tick.
    std::thread::sleep(Duration::from_millis(5));
}

pub(super) fn captures(
    view: &mut OxideMstView,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &wgpu::Texture,
    name: &str,
) {
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let collider = &view.colliders[&MstMapId::MstProIsland];
    view.renderer.render_frame(
        device,
        queue,
        &target.create_view(&wgpu::TextureViewDescriptor::default()),
        &mut view.archive,
        &mut view.sim,
        collider,
        1.0,
        false,
        &mut view.ui_events,
    );
    assert_eq!(
        view.renderer.remote_travelers.len(),
        1,
        "{name} has a remote traveler"
    );
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    if let Some(error) = pollster::block_on(guard.pop()) {
        panic!("{name} failed GPU validation: {error}");
    }
    let lit = super::tests::readback_and_optionally_save(
        device,
        queue,
        target,
        target.width(),
        target.height(),
        name,
    );
    assert!(lit > 500, "{name} is not blank");
}

pub(super) struct LanFixture {
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pub(super) view: OxideMstView,
    pub(super) host: network::Host,
    pub(super) second: OxideSim,
    pub(super) target: wgpu::Texture,
}

fn hosted_has_giant(sim: &OxideSim) -> bool {
    let SurvivalPeer::Remote(client) = &sim.survival else {
        return false;
    };
    client.combat_snapshot().is_some()
        && sim
            .creatures
            .iter()
            .any(|creature| creature.archetype == CreatureArchetype::Khaimera)
}

pub(super) fn connected_lan_fixture_with_save(save_path: Option<PathBuf>) -> LanFixture {
    assert!(
        find_oxide_mst_archive_dir().is_some(),
        "this scene test requires the local MST mount"
    );
    let instance = wgpu::Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("GPU adapter for the two-client scene");
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("GPU device");
    let (width, height) = if std::env::var_os("OXIDE_MST_CAPTURE_DIR").is_some() {
        (1280, 720)
    } else {
        (480, 270)
    };
    let format = wgpu::TextureFormat::Bgra8UnormSrgb;
    let mut view = OxideMstView::new(&device, &queue, format, width, height, true, true)
        .expect("open playable Oxide island");
    let host_collision = Arc::clone(&view.colliders[&MstMapId::MstProIsland]);
    let mut host = network::Host::bind_saved(
        "127.0.0.1:0".parse().unwrap(),
        &view.sim.nodes,
        host_collision,
        save_path,
    )
    .expect("start MST LAN host");
    let address = host.address().unwrap();
    view.connect_lan(address, "Ranger".to_owned(), None)
        .expect("connect first LAN traveler");
    let mut second = OxideSim::new(true, true, true).unwrap();
    let map = &view.archive.maps[MstMapId::MstProIsland.json_key()];
    let collider = &view.colliders[&MstMapId::MstProIsland];
    second.setup_for_map(MstMapId::MstProIsland, map, collider);
    second.connect_survival(network::Client::connect(address, "Forester".to_owned()).unwrap());
    second.settings.traveler = TravelerLook::Casual;
    let mut input = InputState::default();
    for _ in 0..200 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
        if view.sim.remote_players().len() == 1
            && second.remote_players().len() == 1
            && mirror_count(&view.sim) == 2
            && mirror_count(&second) == 2
            && [&view.sim, &second].into_iter().all(hosted_has_giant)
        {
            break;
        }
    }
    assert_eq!(
        view.sim.remote_players().len(),
        1,
        "first client received second peer"
    );
    assert_eq!(
        second.remote_players().len(),
        1,
        "second client received first peer"
    );
    assert_ne!(
        view.sim.remote_players()[0].id,
        second.remote_players()[0].id
    );
    assert_eq!((mirror_count(&view.sim), mirror_count(&second)), (2, 2));
    assert!(
        hosted_has_giant(&view.sim) && hosted_has_giant(&second),
        "both clients received the host's initial giant snapshot"
    );
    eprintln!(
        "Oxide UDP host {address}: two connected clients, each with two players in its MstClient mirror"
    );

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Oxide LAN capture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    LanFixture {
        device,
        queue,
        view,
        host,
        second,
        target,
    }
}

#[test]
fn oxide_mst_lan_two_clients_craft_build_fish_jump_and_capture() {
    let (directory, save) = lan_checkpoint_dir("route");
    let LanFixture {
        device,
        queue,
        mut view,
        mut host,
        mut second,
        target,
    } = connected_lan_fixture_with_save(Some(save.clone()));
    exercise_cavern_traversal(&mut host, &mut view, &mut second, &device, &queue, &target);
    let collider = &view.colliders[&MstMapId::MstProIsland];
    let mut input = InputState::default();
    let station = view
        .sim
        .nodes
        .iter()
        .find(|node| node.kind == InteractNodeKind::Station && scene_art::at_timber_camp(node.pos))
        .expect("authored cabin workbench")
        .pos;
    let planks = |sim: &OxideSim| sim.item_count("Wooden_Plank");
    let (before_first, before_second) = (planks(&view.sim), planks(&second));
    view.sim.player_pos = station + Vec3::new(0.8, 0.05, 0.0);
    step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    assert!(
        view.sim.craft_recipe(2),
        "first client requests planks at the workbench"
    );
    for _ in 0..525 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
        if planks(&view.sim) >= before_first + 4 {
            break;
        }
        host.pump(0.05).expect("advance fixed crafting ticks");
    }
    assert_eq!(
        planks(&view.sim),
        before_first + 4,
        "only the requester receives host-crafted planks"
    );
    assert_eq!(planks(&second), before_second);
    eprintln!(
        "Oxide workbench crafted four planks on the host and replicated only to the requester"
    );
    let mut repacked = view.sim.jigsaw.clone();
    let plank = repacked
        .items
        .iter()
        .find(|item| item.row_name == "Wooden_Plank")
        .unwrap()
        .clone();
    let (x, y) = (0..repacked.rows)
        .flat_map(|y| (0..repacked.cols).map(move |x| (x, y)))
        .find(|&(x, y)| {
            (x, y) != (plank.x, plank.y) && {
                let mut candidate = view.sim.jigsaw.clone();
                candidate
                    .move_or_swap(plank.uid, x, y, plank.rotated)
                    .is_ok()
            }
        })
        .expect("there is room to rearrange the planks");
    repacked
        .move_or_swap(plank.uid, x, y, plank.rotated)
        .unwrap();
    let layout = repacked
        .items
        .iter()
        .map(|item| activity::BagCell(item.uid, item.x, item.y, item.rotated))
        .collect();
    view.sim.arrange_backpack(layout);
    for _ in 0..24 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    }
    assert!(
        view.sim
            .last_bag
            .as_ref()
            .unwrap()
            .placements
            .iter()
            .any(|item| item.instance.uid == plank.uid && (item.x, item.y) == (x, y))
    );

    let (chest_index, chest_position) = view
        .sim
        .nodes
        .iter()
        .enumerate()
        .find_map(|(index, node)| {
            (node.kind == InteractNodeKind::Chest
                && systems::SurvivalHost::supports_node(node)
                && scene_art::at_timber_camp(node.pos))
            .then_some((index, node.pos))
        })
        .expect("shared cabin supply chest");
    let (plot_index, plot_position) = view
        .sim
        .nodes
        .iter()
        .enumerate()
        .find_map(|(index, node)| {
            (node.kind == InteractNodeKind::Farm
                && systems::SurvivalHost::supports_node(node)
                && scene_art::at_timber_camp(node.pos))
            .then_some((index, node.pos))
        })
        .expect("authoritative camp farm plot");
    let seeds = |sim: &OxideSim| sim.item_count("Potato_Seed");
    let start_seeds = (seeds(&view.sim), seeds(&second));
    view.sim.player_pos = chest_position + Vec3::X * 0.8;
    second.player_pos = chest_position - Vec3::X * 0.8;
    step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    view.sim.perform_interact(chest_index);
    for _ in 0..30 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
        if seeds(&view.sim) == start_seeds.0 + 4 {
            break;
        }
    }
    assert_eq!(seeds(&view.sim), start_seeds.0 + 4);
    second.perform_interact(chest_index);
    for _ in 0..18 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    }
    assert_eq!(
        seeds(&second),
        start_seeds.1,
        "one shared chest cannot duplicate seed stacks"
    );
    view.sim.player_pos = plot_position + Vec3::X * 0.8;
    second.player_pos = plot_position - Vec3::X * 0.8;
    step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    view.sim.perform_interact(plot_index);
    second.perform_interact(plot_index);
    view.sim.handle_farm_action(combat_ui::FarmUiAction::Plant {
        plot_id: view.sim.farm_plot.plot_id,
        slot_idx: 0,
    });
    for _ in 0..30 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
        if seeds(&view.sim) == start_seeds.0 + 3 {
            break;
        }
    }
    assert_eq!(
        seeds(&view.sim),
        start_seeds.0 + 3,
        "planting consumes one seed in Oxide"
    );
    for _ in 0..12 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    }
    assert_eq!(
        view.sim.farm_plot.slots[0].crop_name.as_deref(),
        Some("Potato")
    );
    assert_eq!(
        second.farm_plot.slots[0].crop_name.as_deref(),
        Some("Potato")
    );
    view.sim.farm_open = false;
    view.sim.active_farm_node = None;
    second.farm_open = false;
    second.active_farm_node = None;
    move_to(&mut view.sim, collider, station + Vec3::new(0.8, 0.05, 0.0));
    step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    assert!(view.sim.craft_recipe(2));
    for _ in 0..525 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
        if planks(&view.sim) == before_first + 8 {
            break;
        }
        host.pump(0.05).expect("advance fixed crafting ticks");
    }
    assert_eq!(planks(&view.sim), before_first + 8);

    let building_aim = Vec3::new(16.5, 12.0, 126.9);
    move_to(&mut view.sim, collider, building_aim - Vec3::X * 3.2);
    move_to(&mut second, collider, building_aim + Vec3::X * 3.2);
    face_point(&mut view.sim, building_aim, 5.6, -0.18);
    face_point(&mut second, building_aim, 5.6, -0.18);
    step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    second.place_build_structure(combat_ui::BuildCategory::Foundation, collider);
    for _ in 0..18 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    }
    assert!(
        second.placed_structures.is_empty(),
        "a request without planks cannot place a foundation"
    );
    view.sim
        .place_build_structure(combat_ui::BuildCategory::Foundation, collider);
    for _ in 0..42 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
        if second.placed_structures.len() == 1 && planks(&view.sim) == before_first + 3 {
            break;
        }
    }
    assert_eq!(view.sim.placed_structures.len(), 1, "{:?}", view.sim.toast);
    assert_eq!(view.sim.placed_structures, second.placed_structures);
    assert_eq!(planks(&view.sim), before_first + 3);
    assert_eq!(planks(&second), before_second);
    let foundation = view.sim.placed_structures[0];
    view.sim
        .place_build_structure(combat_ui::BuildCategory::Wall, collider);
    for _ in 0..42 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
        if second.placed_structures.len() == 2 && planks(&view.sim) == before_first {
            break;
        }
    }
    assert_eq!(view.sim.placed_structures.len(), 2, "{:?}", view.sim.toast);
    assert_eq!(view.sim.placed_structures, second.placed_structures);
    assert_eq!(planks(&view.sim), before_first);
    assert_eq!(planks(&second), before_second);
    let wall = view.sim.placed_structures[1];
    assert!((1.3..1.7).contains(&wall.pos.with_y(0.0).distance(foundation.pos.with_y(0.0))));
    let mut on_platform = foundation.pos + Vec3::Y * 1.2;
    assert!(
        collider
            .collide_with_builds(
                &view.sim.placed_structures,
                &mut on_platform,
                foundation.pos.y + 1.2
            )
            .is_some_and(|y| y > foundation.pos.y + 0.65)
    );
    eprintln!(
        "Both clients share foundation {:?} and snapped wall {:?}; only Ranger paid",
        foundation.id, wall.id
    );

    for (sim, offset) in [
        (&mut view.sim, Vec3::new(-2.9, 0.2, 1.4)),
        (&mut second, Vec3::new(2.8, 0.2, 1.1)),
    ] {
        move_to(sim, collider, foundation.pos + offset);
        face_point(sim, foundation.pos, 5.2, -0.26);
        sim.player_yaw = sim.cam_yaw;
        sim.toast = None;
    }
    for _ in 0..24 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    }
    let focus = foundation.pos + Vec3::new(0.0, 1.25, -0.8);
    view.sim.capture_camera = Some((foundation.pos + Vec3::new(-4.5, 3.0, 3.9), focus, 64.0));
    second.capture_camera = Some((foundation.pos + Vec3::new(4.1, 2.75, 3.7), focus, 65.0));
    captures(
        &mut view,
        &device,
        &queue,
        &target,
        "oxide_lan_ranger_build.png",
    );
    assert!(
        view.renderer
            .placed_batches
            .iter()
            .any(|(mesh, _)| *mesh == scene_art::replacement_id(foundation.mesh_id()))
    );
    std::mem::swap(&mut view.sim, &mut second);
    captures(
        &mut view,
        &device,
        &queue,
        &target,
        "oxide_lan_forester_build.png",
    );
    std::mem::swap(&mut view.sim, &mut second);
    view.sim.capture_camera = None;
    second.capture_camera = None;
    exercise_waterfall(&mut host, &mut view, &mut second, &device, &queue, &target);
    let collider = &view.colliders[&MstMapId::MstProIsland];
    let (fishing_node, pier) = view
        .sim
        .nodes
        .iter()
        .enumerate()
        .find(|(_, node)| {
            node.kind == InteractNodeKind::FishingSpot
                && node.pos.distance(ISLAND_POIS[2].pos) < 8.0
        })
        .map(|(idx, node)| (idx, node.pos))
        .expect("Tidewater fishing spot");
    move_to(&mut view.sim, collider, pier + Vec3::new(0.5, 0.2, 0.8));
    move_to(&mut second, collider, pier + Vec3::new(1.7, 0.2, 1.6));
    view.sim.player_yaw = 0.0;
    view.sim.cam_yaw = 0.0;
    let fish_before = (
        view.sim.item_count("Raw_Fish"),
        second.item_count("Raw_Fish"),
    );
    for _ in 0..12 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    }
    view.sim.perform_interact(fishing_node);
    for _ in 0..17 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    }
    assert_eq!(
        view.sim.fishing.phase,
        combat_ui::FishingPhase::Charging,
        "{:?}",
        view.sim.toast
    );
    view.sim
        .handle_fishing_action(combat_ui::FishingAction::CastReleased, Some(collider));
    let mut saw_shared_bobber = false;
    let mut reeled = false;
    for _ in 0..2000 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
        if let Some(active) = view.sim.angling.first() {
            saw_shared_bobber |= active.bobber.is_some()
                && second
                    .angling
                    .iter()
                    .any(|other| other.player == active.player && other.bobber == active.bobber);
            if let oxide_mst::fishing::CastState::HookedMinigame(minigame) = &active.state {
                let reel = minigame.fish_center_px() > minigame.catch_area_center_px();
                view.sim
                    .handle_fishing_action(combat_ui::FishingAction::Reeling(reel), Some(collider));
                reeled |= reel;
            }
        }
        if view
            .sim
            .shared_catches
            .first()
            .is_some_and(|catch| catch.stored)
            && view.sim.shared_catches == second.shared_catches
        {
            break;
        }
        assert_ne!(
            view.sim.fishing.phase,
            combat_ui::FishingPhase::Escaped,
            "the shared test angler lost the fish"
        );
    }
    assert!(saw_shared_bobber && reeled, "{:?}", view.sim.toast);
    assert_eq!(view.sim.shared_catches.len(), 1, "{:?}", view.sim.toast);
    assert_eq!(view.sim.shared_catches, second.shared_catches);
    let catch = &view.sim.shared_catches[0];
    assert!(catch.stored);
    assert_eq!(view.sim.item_count("Raw_Fish"), fish_before.0 + 1);
    assert_eq!(second.item_count("Raw_Fish"), fish_before.1);
    eprintln!(
        "Both clients see catch {} ({} {:?}) by {}; only the angler received Raw Fish",
        catch.sequence, catch.name, catch.fish.quality, catch.angler_name
    );
    view.sim.close_fishing();
    view.sim.cam_yaw = -0.32;
    view.sim.cam_pitch = -0.23;
    view.sim.cam_arm_dist = 4.5;
    face_point(&mut second, view.sim.player_pos - Vec3::Z * 1.3, 4.2, -0.21);
    second.player_yaw = second.cam_yaw;
    for _ in 0..18 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    }
    assert!(second.grounded && !second.swimming && second.player_pos.y > 2.5);
    let focus = view.sim.player_pos + Vec3::Y * 1.05;
    view.sim.capture_camera = Some((focus + Vec3::new(3.3, 1.05, -2.0), focus, 58.0));
    second.capture_camera = Some((focus + Vec3::new(2.9, 1.40, 2.8), focus, 62.0));
    captures(
        &mut view,
        &device,
        &queue,
        &target,
        "oxide_lan_ranger_catch.png",
    );
    std::mem::swap(&mut view.sim, &mut second);
    captures(
        &mut view,
        &device,
        &queue,
        &target,
        "oxide_lan_forester_catch.png",
    );
    std::mem::swap(&mut view.sim, &mut second);
    view.sim.capture_camera = None;
    second.capture_camera = None;
    let collider = &view.colliders[&MstMapId::MstProIsland];
    let campfire = view
        .sim
        .nodes
        .iter()
        .find(|node| node.kind == InteractNodeKind::Campfire)
        .expect("authored cooking fire")
        .pos;
    move_to(&mut view.sim, collider, campfire + Vec3::X * 0.9);
    step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
    assert!(view.sim.can_craft(5));
    assert!(view.sim.craft_recipe(5));
    for _ in 0..180 {
        step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
        if view.sim.item_count("Cooked_Fish") == 1 {
            break;
        }
        host.pump(0.05).expect("advance fixed cooking ticks");
    }
    assert_eq!(
        view.sim.item_count("Cooked_Fish"),
        1,
        "{:?}",
        view.sim.toast
    );
    assert_eq!(view.sim.item_count("Raw_Fish"), fish_before.0);
    assert_eq!(second.item_count("Cooked_Fish"), 0);

    {
        let collider = &view.colliders[&MstMapId::MstProIsland];
        let first_pos = Vec3::new(11.2, 12.3, 120.0);
        view.sim.player_pos = first_pos.with_y(
            collider
                .ground_height_at(first_pos.x, first_pos.z, 14.0, 8.0)
                .unwrap_or(first_pos.y),
        );
        let companion = first_pos + Vec3::new(0.8, 0.0, 2.7);
        second.player_pos = companion.with_y(
            collider
                .ground_height_at(companion.x, companion.z, 14.0, 8.0)
                .unwrap_or(companion.y),
        );
        view.sim.cam_yaw = -1.6;
        view.sim.cam_pitch = -0.26;
        view.sim.cam_arm_dist = 7.2;
        view.sim.player_yaw = -1.6;
        for _ in 0..24 {
            step_clients(&mut host, &mut view.sim, &mut second, &mut input, collider);
        }
    }
    captures(
        &mut view,
        &device,
        &queue,
        &target,
        "oxide_lan_ranger_cabin.png",
    );
    fight_shared_giant(&mut host, &mut view, &mut second, &device, &queue, &target);
    restart_and_verify(host, &mut view, &mut second, &device, &queue, &target, save);
    std::fs::remove_dir_all(directory).unwrap();
}

fn exercise_cavern_traversal(
    host: &mut network::Host,
    view: &mut OxideMstView,
    second: &mut OxideSim,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &wgpu::Texture,
) {
    let mut input = InputState::default();
    {
        let collider = &view.colliders[&MstMapId::MstProIsland];
        for sim in [&mut view.sim, &mut *second] {
            sim.poi_idx = ISLAND_POIS.len() - 1;
            sim.warp_next_poi(collider);
        }
        second.player_pos += Vec3::new(-2.2, 0.0, 1.9);
        second.cam_yaw = -1.15;
        for _ in 0..24 {
            step_clients(host, &mut view.sim, second, &mut input, collider);
        }
        let start = view.sim.player_pos;
        input.w = true;
        for _ in 0..10 {
            step_clients(host, &mut view.sim, second, &mut input, collider);
        }
        assert!(
            view.sim.player_pos.distance(start) > 0.30,
            "W produces an actual walk"
        );
        input.shift = true;
        for _ in 0..10 {
            step_clients(host, &mut view.sim, second, &mut input, collider);
        }
        assert!(
            view.sim.player_vel.with_y(0.0).length() > 5.5,
            "Shift produces an actual sprint"
        );
        input.w = false;
        input.shift = false;
        let ground = view.sim.player_pos.y;
        input.space_held = true;
        input.space_just = true;
        for _ in 0..23 {
            step_clients(host, &mut view.sim, second, &mut input, collider);
        }
        input.space_held = false;
        let remote = second.remote_players()[0].pose;
        assert!(
            view.sim.player_pos.y > ground + 0.55,
            "Space drives the real cavern jump from {ground:.2} to {:.2}, {:?}",
            view.sim.player_pos.y,
            view.sim.avatar_mode(),
        );
        assert!(
            !remote.grounded && remote.position[1] > ground + 0.30,
            "other client sees the jump"
        );
        eprintln!(
            "Oxide jump rose {:.2} m; second client received airborne pose",
            view.sim.player_pos.y - ground
        );
    }
    captures(
        view,
        device,
        queue,
        target,
        "oxide_lan_ranger_cave_jump.png",
    );
    std::mem::swap(&mut view.sim, second);
    captures(
        view,
        device,
        queue,
        target,
        "oxide_lan_forester_cave_jump.png",
    );
    std::mem::swap(&mut view.sim, second);
    {
        let collider = &view.colliders[&MstMapId::MstProIsland];
        for _ in 0..55 {
            step_clients(host, &mut view.sim, second, &mut input, collider);
        }
        assert!(view.sim.grounded && second.remote_players()[0].pose.grounded);
    }
    captures(
        view,
        device,
        queue,
        target,
        "oxide_lan_ranger_cave_landed.png",
    );
}

fn lan_checkpoint_dir(scenario: &str) -> (PathBuf, PathBuf) {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let directory = std::env::temp_dir().join(format!(
        "oxide-lan-{scenario}-{}-{stamp}",
        std::process::id()
    ));
    std::fs::create_dir(&directory).unwrap();
    let save = directory.join("island.json");
    (directory, save)
}

fn exercise_waterfall(
    host: &mut network::Host,
    view: &mut OxideMstView,
    second: &mut OxideSim,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &wgpu::Texture,
) {
    use foreplay_gameplay::AvatarMode;

    let collider = Arc::clone(&view.colliders[&MstMapId::MstProIsland]);
    let mut input = InputState::default();
    let mut observer = InputState::default();
    move_to(&mut view.sim, &collider, water::FALL_LOOKOUT);
    move_to(second, &collider, water::FALL_POOL + Vec3::Z * 2.0);
    let east = -std::f32::consts::FRAC_PI_2;
    view.sim.player_yaw = east;
    view.sim.cam_yaw = east;
    view.sim.cam_pitch = 0.0;
    for _ in 0..12 {
        step_both(
            host,
            &mut view.sim,
            second,
            &mut input,
            &mut observer,
            &collider,
        );
    }
    let launch = view.sim.player_pos;
    input.jetpack_just = true;
    input.space_held = true;
    for _ in 0..240 {
        step_both(
            host,
            &mut view.sim,
            second,
            &mut input,
            &mut observer,
            &collider,
        );
        if view.sim.player_pos.y >= launch.y + 9.0 {
            break;
        }
    }
    assert_eq!(view.sim.avatar_mode(), AvatarMode::Jetpack);
    assert!(
        view.sim.player_pos.y >= launch.y + 9.0,
        "jetpack clears the falls"
    );
    input.space_held = false;
    input.jetpack_just = true;
    step_both(
        host,
        &mut view.sim,
        second,
        &mut input,
        &mut observer,
        &collider,
    );
    assert_eq!(view.sim.avatar_mode(), AvatarMode::Air);
    input.wingsuit_just = true;
    for _ in 0..24 {
        step_both(
            host,
            &mut view.sim,
            second,
            &mut input,
            &mut observer,
            &collider,
        );
        if second.remote_players()[0].pose.wingsuit {
            break;
        }
    }
    assert_eq!(view.sim.avatar_mode(), AvatarMode::Wingsuit);
    assert!(
        second.remote_players()[0].pose.wingsuit,
        "observer receives deployment"
    );
    let rider = view.sim.player_pos;
    view.sim.capture_camera = Some((
        rider + Vec3::new(-5.8, 3.0, 2.2),
        rider + Vec3::new(5.0, -2.0, -0.6),
        65.0,
    ));
    captures(
        view,
        device,
        queue,
        target,
        "oxide_lan_ranger_waterfall_glide.png",
    );
    second.capture_camera = Some((water::FALL_CAPTURE.0, rider + Vec3::Y * 0.4, 66.0));
    std::mem::swap(&mut view.sim, second);
    captures(
        view,
        device,
        queue,
        target,
        "oxide_lan_forester_waterfall_glide.png",
    );
    std::mem::swap(&mut view.sim, second);
    view.sim.capture_camera = None;
    second.capture_camera = None;

    for _ in 0..540 {
        step_both(
            host,
            &mut view.sim,
            second,
            &mut input,
            &mut observer,
            &collider,
        );
        if view.sim.swimming && second.remote_players()[0].pose.swimming {
            break;
        }
        // If the suit lands on the shallow shelf, continue into the basin
        // with the normal movement keys.
        input.w = view.sim.grounded;
    }
    assert!(
        view.sim.swimming && second.remote_players()[0].pose.swimming,
        "both clients see the swim after the glide: {:?}, {:?}",
        view.sim.avatar_mode(),
        view.sim.player_pos,
    );
    view.sim.cam_yaw = std::f32::consts::FRAC_PI_2;
    input.w = true;
    for _ in 0..720 {
        step_both(
            host,
            &mut view.sim,
            second,
            &mut input,
            &mut observer,
            &collider,
        );
        if view.sim.grounded && !view.sim.swimming && !second.remote_players()[0].pose.swimming {
            break;
        }
    }
    assert!(
        view.sim.grounded && !view.sim.swimming,
        "avatar returns to shore"
    );
    assert!(
        !second.remote_players()[0].pose.swimming,
        "observer sees the exit"
    );
    eprintln!(
        "Oxide coast: normal input climbed, deployed a wingsuit, entered the swim state, and returned to shore on both clients"
    );
}

#[test]
fn oxide_mst_lan_two_clients_fight_giant() {
    let (directory, save) = lan_checkpoint_dir("giant");
    let LanFixture {
        device,
        queue,
        mut view,
        mut host,
        mut second,
        target,
    } = connected_lan_fixture_with_save(Some(save.clone()));
    fight_shared_giant(&mut host, &mut view, &mut second, &device, &queue, &target);

    restart_and_verify(host, &mut view, &mut second, &device, &queue, &target, save);
    std::fs::remove_dir_all(directory).unwrap();
}

fn restart_and_verify(
    host: network::Host,
    view: &mut OxideMstView,
    second: &mut OxideSim,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &wgpu::Texture,
    save: PathBuf,
) {
    let buildings = view.sim.placed_structures.clone();
    let cooked_fish = view.sim.item_count("Cooked_Fish");
    let played = |sim: &OxideSim| {
        let SurvivalPeer::Remote(client) = &sim.survival else {
            panic!("hosted traveler")
        };
        (client.self_id().unwrap(), client.profile(), sim.player_pos)
    };
    let ranger = played(&view.sim);
    let forester = played(&second);
    let ammo = view.sim.item_count("9mm_ammo");
    let magazine = combat_snapshot(&view.sim).weapon.unwrap().magazine;
    let giant_id = giant(&view.sim).id;
    let loot = view.sim.item_count("Raw_Meat");
    let address = host.address().unwrap();
    let collider = Arc::clone(&view.colliders[&MstMapId::MstProIsland]);
    assert!(
        network::Host::bind_saved(
            "127.0.0.1:0".parse().unwrap(),
            &view.sim.nodes,
            Arc::clone(&collider),
            Some(save.clone())
        )
        .is_err(),
        "a second host cannot overwrite a live checkpoint"
    );
    host.checkpoint().unwrap();
    drop(host);
    let mut host =
        network::Host::bind_saved(address, &view.sim.nodes, Arc::clone(&collider), Some(save))
            .expect("restart host from its checkpoint");
    view.sim.connect_survival(
        network::Client::connect_as(address, "Ranger".into(), Some(ranger.1)).unwrap(),
    );
    second.connect_survival(
        network::Client::connect_as(address, "Forester".into(), Some(forester.1)).unwrap(),
    );
    view.sim.player_pos = ISLAND_POIS[1].pos;
    second.player_pos = ISLAND_POIS[1].pos;
    for _ in 0..200 {
        step_clients(
            &mut host,
            &mut view.sim,
            second,
            &mut InputState::default(),
            &collider,
        );
        if hosted_has_giant(&view.sim)
            && hosted_has_giant(&second)
            && view.sim.placed_structures == buildings
            && second.placed_structures == buildings
            && combat_snapshot(&view.sim).weapon.is_some()
            && view
                .sim
                .remote_players()
                .iter()
                .any(|player| player.id == forester.0 && player.hunting_blade)
        {
            break;
        }
    }
    assert_eq!(view.sim.local_player_id(), Some(ranger.0));
    assert_eq!(second.local_player_id(), Some(forester.0));
    assert!(view.sim.player_pos.distance(ranger.2) < 1.0);
    assert!(second.player_pos.distance(forester.2) < 1.0);
    assert_eq!(view.sim.item_count("9mm_ammo"), ammo);
    assert_eq!(
        combat_snapshot(&view.sim).weapon.unwrap().magazine,
        magazine
    );
    assert_eq!(view.sim.item_count("Raw_Meat"), loot);
    assert_eq!(view.sim.item_count("Cooked_Fish"), cooked_fish);
    assert_eq!(view.sim.placed_structures, buildings);
    assert_eq!(second.placed_structures, buildings);
    assert_eq!(second.item_count(systems::HUNTING_BLADE_ROW), 1);
    assert_eq!(
        (giant(&view.sim).id, giant(&second).id),
        (giant_id, giant_id)
    );
    assert_eq!((giant(&view.sim).hp, giant(&second).hp), (0.0, 0.0));
    eprintln!(
        "Both travelers resumed their IDs and positions after a host restart; Ranger kept {magazine} loaded and {ammo} in the bag, Forester kept the blade, giant {giant_id} stayed down"
    );
    let focus = giant(&view.sim)
        .pos
        .lerp((view.sim.player_pos + second.player_pos) * 0.5, 0.7)
        + Vec3::Y * 0.9;
    view.sim.capture_camera = Some((focus + Vec3::new(8.7, 2.8, -2.1), focus, 59.0));
    second.capture_camera = Some((focus + Vec3::new(-4.6, 2.1, 4.1), focus, 58.0));
    captures(
        view,
        device,
        queue,
        target,
        "oxide_lan_ranger_reconnected.png",
    );
    std::mem::swap(&mut view.sim, second);
    captures(
        view,
        device,
        queue,
        target,
        "oxide_lan_forester_reconnected.png",
    );
    drop(host);
}

fn giant(sim: &OxideSim) -> &CreatureActor {
    sim.creatures
        .iter()
        .find(|enemy| enemy.archetype == CreatureArchetype::Khaimera)
        .expect("replicated giant")
}

fn combat_snapshot(sim: &OxideSim) -> &lan_combat::CombatSnapshot {
    match &sim.survival {
        SurvivalPeer::Remote(client) => client.combat_snapshot().expect("combat snapshot"),
        SurvivalPeer::Local { .. } => panic!("expected a hosted traveler"),
    }
}

fn make_room_for_giant_reward(sim: &mut OxideSim) {
    let registry = systems::catalog();
    let backpack = sim.last_bag.as_ref().expect("hosted backpack");
    for held in &backpack.placements {
        let mut other = backpack.clone();
        other
            .placements
            .retain(|p| p.instance.uid != held.instance.uid);
        for rotated in [false, true] {
            for y in 0..backpack.height {
                for x in 0..backpack.width {
                    let mut proposed = other.clone();
                    if proposed
                        .place_at(x, y, rotated, held.instance.clone(), registry)
                        .is_ok()
                        && systems::SurvivalHost::pack_combat_reward(
                            &proposed,
                            CreatureArchetype::Khaimera,
                            registry,
                        )
                        .is_some()
                    {
                        let layout = proposed
                            .placements
                            .iter()
                            .map(|item| {
                                activity::BagCell(item.instance.uid, item.x, item.y, item.rotated)
                            })
                            .collect();
                        sim.arrange_backpack(layout);
                        return;
                    }
                }
            }
        }
    }
    panic!("no legal inventory move leaves room for the earned loot");
}

fn fight_shared_giant(
    host: &mut network::Host,
    view: &mut OxideMstView,
    second: &mut OxideSim,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    target: &wgpu::Texture,
) {
    use lan_combat::CombatEffectKind;
    let collider = Arc::clone(&view.colliders[&MstMapId::MstProIsland]);
    let ranger = view.sim.local_player_id().unwrap();
    let forester = second.local_player_id().unwrap();
    let giant_id = giant(&view.sim).id;
    assert_eq!(second.item_count(systems::HUNTING_BLADE_ROW), 1);
    let starting_ammo = view.sim.item_count("9mm_ammo");
    assert!(starting_ammo > 0);
    assert_eq!(giant_id, giant(second).id);
    assert_eq!(giant(&view.sim).hp, giant(&view.sim).max_hp);

    move_to(&mut view.sim, &collider, Vec3::new(11.4, 6.5, -34.1));
    move_to(second, &collider, Vec3::new(8.1, 7.3, -30.7));
    view.select_hotbar(HotbarTool::ALL.len() + weapons::OxideWeaponKind::Pistol.index());
    view.keyboard(KeyCode::KeyV, true, false);
    assert!(
        view.sim.first_person,
        "V enters first person with the same equipment"
    );
    let map = &view.archive.maps[MstMapId::MstProIsland.json_key()];
    let (eye, _, _) = view.sim.camera_pose(map, &collider);
    assert!((eye.y - view.sim.player_pos.y - PLAYER_EYE_HEIGHT_M).abs() < 1e-4);
    second.hotbar_idx = HotbarTool::HuntingBlade as usize;
    let reserves = (
        view.sim.item_count("Raw_Meat"),
        second.item_count("Raw_Meat"),
    );
    let mut input = InputState::default();
    let mut other_input = InputState::default();
    let mut credited = HashSet::new();
    let mut observed_windup = false;
    let mut first_impact = None;
    let mut shared_midfight = false;
    for frame in 0..320 {
        let enemy = giant(&view.sim);
        let center = enemy.pos;
        let health = enemy.hp;
        for sim in [&mut view.sim, &mut *second] {
            let direction = (center + Vec3::Y * 1.20 - sim.muzzle_origin()).normalize_or(Vec3::Z);
            sim.cam_yaw = (-direction.x).atan2(-direction.z);
            sim.cam_pitch = direction.y.asin();
        }
        // These are normal player input edges. Both peers receive the host's
        // resulting hit stream, including the attacker and victim IDs.
        input.swing_just = frame >= 12 && frame % 28 == 12 && !credited.contains(&ranger);
        other_input.swing_just = frame >= 12 && frame % 27 == 12 && !credited.contains(&forester);
        step_both(
            host,
            &mut view.sim,
            second,
            &mut input,
            &mut other_input,
            &collider,
        );
        for event in &combat_snapshot(&view.sim).effects {
            if event.creature != Some(giant_id) {
                continue;
            }
            match event.kind {
                CombatEffectKind::Hit { damage, .. } if damage > 0.0 => {
                    if let Some(id) = event.player {
                        credited.insert(id);
                    }
                    if event.player == Some(ranger) && first_impact.is_none() {
                        first_impact = Some(health);
                    }
                }
                CombatEffectKind::CreatureWindup => observed_windup = true,
                _ => {}
            }
        }
        shared_midfight = credited.contains(&ranger)
            && credited.contains(&forester)
            && giant(&view.sim).hp == giant(second).hp
            && giant(&view.sim).hp > 0.0
            && observed_windup;
        if shared_midfight {
            break;
        }
    }
    assert!(
        shared_midfight,
        "both attackers should damage the same live giant: {:?}, first impact {first_impact:?}, HP {} vs {}, windup {observed_windup}",
        credited,
        giant(&view.sim).hp,
        giant(second).hp
    );
    assert_eq!(
        combat_snapshot(&view.sim).weapon.unwrap().magazine,
        weapons::OxideWeaponKind::Pistol.spec().mag_capacity - 1
    );
    assert_eq!(
        second
            .remote_players()
            .iter()
            .find(|p| p.id == ranger)
            .and_then(|p| p.weapon),
        Some(weapons::OxideWeaponKind::Pistol)
    );
    assert!(
        view.sim
            .remote_players()
            .iter()
            .any(|p| p.id == forester && p.hunting_blade)
    );
    eprintln!(
        "Ranger and Forester both hit giant {giant_id}, with shared HP {:.0}/{:.0}",
        giant(&view.sim).hp,
        giant(&view.sim).max_hp
    );

    for _ in 0..8 {
        step_both(
            host,
            &mut view.sim,
            second,
            &mut input,
            &mut other_input,
            &collider,
        );
    }
    assert_eq!(giant(&view.sim).hp, giant(second).hp);

    // Separate views of the same hosted state. Keep the entire encounter in view.
    view.keyboard(KeyCode::KeyV, true, false);
    assert!(
        !view.sim.first_person,
        "V returns to third person without changing the shared fight"
    );
    let center = giant(&view.sim).pos;
    let focus = center.lerp((view.sim.player_pos + second.player_pos) * 0.5, 0.70) + Vec3::Y * 0.95;
    view.sim.capture_camera = Some((focus + Vec3::new(8.7, 2.8, -2.1), focus, 59.0));
    second.capture_camera = Some((focus + Vec3::new(-4.6, 2.1, 4.1), focus, 58.0));
    captures(
        view,
        device,
        queue,
        target,
        "oxide_lan_ranger_giant_fight.png",
    );
    assert!(
        view.renderer
            .skinned_gpu
            .contains_key(&SkinnedAssetKey::Island(CreatureArchetype::Khaimera)),
        "the Hawaiian shirt giant replacement must be mounted"
    );
    std::mem::swap(&mut view.sim, second);
    captures(
        view,
        device,
        queue,
        target,
        "oxide_lan_forester_giant_fight.png",
    );
    let facing = Quat::from_rotation_y(view.sim.player_yaw);
    let forester_focus = view.sim.player_pos + Vec3::Y * 1.10;
    view.sim.capture_camera = Some((
        forester_focus + facing * Vec3::new(1.70, 0.35, -2.25),
        forester_focus,
        48.0,
    ));
    captures(
        view,
        device,
        queue,
        target,
        "oxide_lan_forester_hunting_blade.png",
    );
    view.sim.capture_camera = Some((focus + Vec3::new(-4.6, 2.1, 4.1), focus, 58.0));
    std::mem::swap(&mut view.sim, second);

    assert_eq!(view.sim.item_count("9mm_ammo"), starting_ammo);
    let capacity = weapons::OxideWeaponKind::Pistol.spec().mag_capacity;
    input.reload_just = true;
    for _ in 0..160 {
        step_both(
            host,
            &mut view.sim,
            second,
            &mut input,
            &mut other_input,
            &collider,
        );
        if combat_snapshot(&view.sim)
            .weapon
            .is_some_and(|value| value.magazine == capacity)
            && view.sim.item_count("9mm_ammo") == starting_ammo - 1
        {
            break;
        }
    }
    assert_eq!(
        combat_snapshot(&view.sim).weapon.unwrap().magazine,
        capacity
    );
    assert_eq!(view.sim.item_count("9mm_ammo"), starting_ammo - 1);
    eprintln!(
        "Ranger reloaded one round from the bag ({starting_ammo} to {})",
        starting_ammo - 1
    );

    let mut death = None;
    for frame in 0..360 {
        let center = giant(&view.sim).pos;
        let aim = (center + Vec3::Y * 1.12 - view.sim.muzzle_origin()).normalize_or(Vec3::Z);
        view.sim.cam_yaw = (-aim.x).atan2(-aim.z);
        view.sim.cam_pitch = aim.y.asin();
        input.swing_just = frame % 23 == 0 && death.is_none();
        other_input.guard_held = true;
        step_both(
            host,
            &mut view.sim,
            second,
            &mut input,
            &mut other_input,
            &collider,
        );
        death = death.or_else(|| {
            combat_snapshot(&view.sim)
                .effects
                .iter()
                .find(|event| {
                    event.creature == Some(giant_id)
                        && matches!(event.kind, CombatEffectKind::CreatureDown)
                })
                .map(|event| (event.sequence, event.player))
        });
        if let Some((sequence, _)) = death
            && giant(&view.sim).hp == 0.0
            && giant(second).hp == 0.0
            && combat_snapshot(second)
                .effects
                .iter()
                .any(|event| event.sequence == sequence)
        {
            break;
        }
    }
    let (death_sequence, kill_credit) = death.expect("host commits giant death");
    assert_eq!(kill_credit, Some(ranger));
    assert_eq!((giant(&view.sim).hp, giant(second).hp), (0.0, 0.0));
    for _ in 0..18 {
        if view.sim.item_count("Raw_Meat") == reserves.0 + 3 {
            break;
        }
        step_both(
            host,
            &mut view.sim,
            second,
            &mut input,
            &mut other_input,
            &collider,
        );
    }
    if view.sim.item_count("Raw_Meat") == reserves.0 {
        make_room_for_giant_reward(&mut view.sim);
        for _ in 0..32 {
            step_both(
                host,
                &mut view.sim,
                second,
                &mut input,
                &mut other_input,
                &collider,
            );
            if view.sim.item_count("Raw_Meat") == reserves.0 + 3 {
                break;
            }
        }
        eprintln!("Ranger rearranged the hosted backpack to collect the queued giant loot");
    }
    assert_eq!(view.sim.item_count("Raw_Meat"), reserves.0 + 3);
    assert_eq!(second.item_count("Raw_Meat"), reserves.1);
    eprintln!(
        "Both clients received giant {giant_id} defeat {death_sequence}; only Ranger received the kill loot"
    );
    for _ in 0..83 {
        step_both(
            host,
            &mut view.sim,
            second,
            &mut input,
            &mut other_input,
            &collider,
        );
    }
    assert!(giant(&view.sim).death_time >= 1.26 && giant(second).death_time >= 1.26);
    assert_eq!(
        view.sim.item_count("Raw_Meat"),
        reserves.0 + 3,
        "reward cannot repeat"
    );
    captures(
        view,
        device,
        queue,
        target,
        "oxide_lan_ranger_giant_defeated.png",
    );
    std::mem::swap(&mut view.sim, second);
    captures(
        view,
        device,
        queue,
        target,
        "oxide_lan_forester_giant_defeated.png",
    );
    std::mem::swap(&mut view.sim, second);
    view.sim.capture_camera = None;
    second.capture_camera = None;
}
