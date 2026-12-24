// SPDX-License-Identifier: MPL-2.0
//! Compare co-sampled, allocation-free evaluators on one original two-second loop.
//! The allocator is confined to this integration-test binary.
use bevy_math::{Quat, Vec3};
use foreplay_core::{
    locomotion_crafter::{HumanoidPoseTrs, JointTrs},
    sparse_motion::{Contact, Key, Rate, SparseClip, Track},
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    hint::black_box,
    time::Instant,
};

thread_local! {static ALLOCS: Cell<u64> = const {Cell::new(0)};}
struct Counter;
// SAFETY: Forward every layout and pointer unchanged to System. Counting uses
// constant-initialized, destructor-free thread-local memory only.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.with(|c| c.set(c.get().wrapping_add(1)));
        // SAFETY: GlobalAlloc requires a valid nonempty layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        // SAFETY: The pointer and original layout were supplied via this allocator.
        unsafe { System.dealloc(p, layout) }
    }
}
#[global_allocator]
static COUNT: Counter = Counter;

const JOINTS: usize = 96;
const FRAMES: usize = 61;

fn pose(j: usize, tick: usize) -> JointTrs {
    let wave = (tick as f32 * (std::f32::consts::TAU / 60.) + j as f32 * 0.37).sin();
    let mut local = JointTrs::from_translation(Vec3::Y * 0.08);
    if j < 18 {
        local.rotation = Quat::from_rotation_x(0.45 * wave);
    }
    if j < 3 {
        local.translation.x = 0.07 * wave;
    }
    if j == 0 {
        local.scale = Vec3::splat(1. + 0.015 * wave);
    }
    local
}

fn fixtures() -> (SparseClip, Vec<JointTrs>) {
    let rate = Rate::new(30, 1).unwrap();
    let rest = HumanoidPoseTrs::new(vec![JointTrs::from_translation(Vec3::Y * 0.08); JOINTS]);
    let mut tracks = vec![];
    for j in 0..18 {
        tracks.push(Track::Rotation(
            j,
            rate,
            (0..FRAMES)
                .map(|t| Key::linear(t as u32, pose(j, t).rotation))
                .collect(),
        ));
    }
    for j in 0..3 {
        tracks.push(Track::Translation(
            j,
            rate,
            (0..FRAMES)
                .map(|t| Key::linear(t as u32, pose(j, t).translation))
                .collect(),
        ));
    }
    tracks.push(Track::Scale(
        0,
        rate,
        (0..FRAMES)
            .map(|t| Key::linear(t as u32, pose(0, t).scale))
            .collect(),
    ));
    let clip = SparseClip::new(
        &rest,
        2.,
        true,
        tracks,
        vec![
            Contact { time_s: 0.5, id: 0 },
            Contact { time_s: 1.5, id: 1 },
        ],
    )
    .unwrap();
    let dense = (0..JOINTS * FRAMES)
        .map(|i| pose(i % JOINTS, i / JOINTS))
        .collect();
    (clip, dense)
}

fn expanded(frames: &[JointTrs], seconds: f64, out: &mut HumanoidPoseTrs) {
    let pos = seconds.rem_euclid(2.) * 30.;
    let index = (pos as usize).min(FRAMES - 2);
    let t = (pos - index as f64) as f32;
    let lo = &frames[index * JOINTS..];
    for ((joint, a), b) in out.joints.iter_mut().zip(lo).zip(&lo[JOINTS..]) {
        joint.translation = a.translation.lerp(b.translation, t);
        joint.rotation = a.rotation.slerp(b.rotation, t);
        joint.scale = a.scale.lerp(b.scale, t);
    }
}

fn time(mut run: impl FnMut(f64)) -> u128 {
    const SAMPLES: usize = 4096;
    let mut ns = [0; 5];
    for slot in &mut ns {
        let start = Instant::now();
        for tick in 0..SAMPLES {
            run(black_box(tick as f64 / 120.));
        }
        *slot = start.elapsed().as_nanos() / SAMPLES as u128;
    }
    ns.sort_unstable();
    ns[2]
}

#[test]
fn equivalent_poses_no_hot_allocations_and_storage_comparison() {
    let (clip, dense) = fixtures();
    let mut a = HumanoidPoseTrs::new(vec![JointTrs::IDENTITY; JOINTS]);
    let mut b = a.clone();
    let mut hits = 0;
    let initial = ALLOCS.with(Cell::get);
    for tick in -240..2160 {
        let sec = tick as f64 / 120.;
        clip.sample_into(sec, &mut a).unwrap();
        expanded(&dense, sec, &mut b);
        clip.contacts((tick - 1) as f64 / 120., sec, |_| hits += 1)
            .unwrap();
        for (actual, reference) in a.joints.iter().zip(&b.joints) {
            assert!(actual.translation.distance(reference.translation) < 1e-5);
            assert!(actual.scale.distance(reference.scale) < 1e-5);
            assert!(actual.rotation.dot(reference.rotation).abs() > 0.99999);
        }
    }
    let allocations = ALLOCS.with(Cell::get) - initial;
    assert_eq!(hits, 20);
    assert_eq!(allocations, 0);
    let small = clip.heap_bytes();
    let large = std::mem::size_of_val(dense.as_slice());
    assert!(small * 4 < large);
    let sparse_ns = time(|s| {
        clip.sample_into(s, &mut a).unwrap();
        black_box(&a.joints[..]);
    });
    let dense_ns = time(|s| {
        expanded(&dense, s, &mut b);
        black_box(&b.joints[..]);
    });
    println!(
        "96 joints, 61 frames, 22 animated TRS channels, 2400 verified samples, {allocations} allocations. Owned bytes sparse {small}, expanded {large}. Median ns/sample (5 x 4096, pose only) sparse {sparse_ns}, expanded {dense_ns}."
    );
}
