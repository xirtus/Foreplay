// SPDX-License-Identifier: GPL-3.0-only

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use bevy_math::{Vec2, Vec3};
use foreplay_core::console_symbolic_math::ChebyshevKanMaterial;
use foreplay_ir::NodeId;
use foreplay_physics::{
    Collider3D, PhysicsBody3D, PhysicsWorldState, SpringJoint3D,
    conservative::{ConservativeIsland3D, SymplecticMethod},
};
use foreplay_render::console_magic::tmem::{TerrainBasis, TerrainParams};

std::thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

struct CountingAllocator;

impl CountingAllocator {
    fn count() {
        let _ = ALLOCATIONS.try_with(|slot| {
            if let Some(count) = slot.get() {
                slot.set(Some(count.saturating_add(1)));
            }
        });
    }
}

// SAFETY: All allocation operations forward their original pointers and layouts
// to System. The thread-local counter is const-initialized and cannot allocate.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::count();
        // SAFETY: GlobalAlloc's caller provides a valid layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: This allocator uses System with the original layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::count();
        // SAFETY: The pointer, layout, and size satisfy GlobalAlloc's contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn coastal_temple_ticks_and_frame_controls_do_not_allocate() {
    let mut game = foreplay_player::HydratedGameSession::from_fscn_str(include_str!(
        "../../../templates/coastal-temple-island/coastal_temple_island.fscn"
    ))
    .unwrap();
    for tick in 0..600 {
        if tick == 60 {
            ALLOCATIONS.set(Some(0));
        }
        game.step_120hz();
        black_box(game.temple_frame(640, 360, 0.2).unwrap());
    }
    let count = ALLOCATIONS.replace(None);
    assert_eq!(
        count,
        Some(0),
        "Temple ticks 60..600 including the material change"
    );
    let walk = game.temple_walk.as_ref().unwrap();
    assert!(walk.wood_steps > 0 && walk.stone_steps > 0);
}

#[test]
fn tmem_cpu_material_terrain_and_spring_steps_do_not_allocate() {
    let mut world = PhysicsWorldState::new();
    world.gravity = Vec3::ZERO;
    for i in 1..=2 {
        world.add_body(PhysicsBody3D::new(
            NodeId::new(i, 1).unwrap(),
            Vec3::X * (1.5 * i as f32),
            Collider3D::Sphere { radius: 0.1 },
        ));
    }
    world.add_spring_joint(SpringJoint3D {
        body_a: world.bodies[0].id,
        body_b: world.bodies[1].id,
        rest_length: 1.0,
        stiffness: 5.0,
        damping: 0.0,
    });
    let mut island = ConservativeIsland3D::from_world(&world).unwrap();
    let kan =
        ChebyshevKanMaterial::from_layers(&[[[0.03; 5]; 6]; 8], &[[[0.015; 5]; 8]; 13]).unwrap();
    let terrain = TerrainBasis::pack(&[127; 1024], &[83; 1024]);
    let params = TerrainParams {
        scale0: 1.25,
        modulation: 0.75,
        center: 0.4,
        bias: 0.3,
    };

    ALLOCATIONS.set(Some(0));
    black_box(Box::new(black_box(1_u8)));
    assert_eq!(ALLOCATIONS.replace(None), Some(1), "allocator probe");
    for tick in 0..600 {
        if tick == 60 {
            ALLOCATIONS.set(Some(0));
        }
        let u = black_box(tick as f32 * 0.027);
        let v = u * 0.13 - 0.5;
        black_box(kan.sample(u, v, 0.3, 0.2).surface_normal(0.2));
        black_box(terrain.mask(Vec2::new(u, v), params));
        island.step(1.0 / 30.0, SymplecticMethod::Yoshida4).unwrap();
        island.write_motion(&mut world.bodies).unwrap();
    }
    let count = ALLOCATIONS.replace(None);
    assert_eq!(
        count,
        Some(0),
        "steady-state allocations during ticks 60..600"
    );
    assert!(island.energy().is_finite());
}
