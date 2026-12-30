// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Our evaluator against the vertices Google's own NumPy code produced for
//! random models in the GNM file layout
//! (`scripts/people/gnm_reference_fixture.py`).

use foreplay_gnm::{Array, Decoder, GnmModel, GnmScratch, Npz, Pose};

fn floats<'a>(z: &'a Npz, k: &str) -> &'a [f32] {
    match &z.arrays[k] {
        Array::F32 { data, .. } => data,
        other => panic!("{k}: {other:?}"),
    }
}

fn check(model: &[u8], expected: &[u8]) {
    let gnm = GnmModel::from_bytes(model).unwrap();
    let z = Npz::from_bytes(expected, |_| true).unwrap();
    let pose = Pose {
        rotations: floats(&z, "rotations").as_chunks::<3>().0.to_vec(),
        translation: floats(&z, "translation").try_into().unwrap(),
    };
    let identity = floats(&z, "identity");
    let expression = floats(&z, "expression");
    let ours = gnm.evaluate(identity, expression, &pose);
    let theirs = floats(&z, "vertices").as_chunks::<3>().0;
    assert_eq!(ours.len(), theirs.len());
    let worst = ours
        .iter()
        .flatten()
        .zip(theirs.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(worst < 5e-6, "largest difference {worst}");

    // Verify zero-alloc `evaluate_into` and `BakedIdentity` + `evaluate_baked_into` match bit-exact.
    let mut scratch = GnmScratch::for_model(&gnm);
    gnm.evaluate_into(identity, expression, &pose, &mut scratch);
    assert_eq!(scratch.vertices, ours, "evaluate_into differs from evaluate");
    let baked = gnm.bake_identity(identity);
    gnm.evaluate_baked_into(&baked, expression, &pose, &mut scratch)
        .unwrap();
    assert_eq!(
        scratch.vertices, ours,
        "evaluate_baked_into differs from evaluate"
    );
    assert_eq!(gnm.evaluate_baked(&baked, expression, &pose).unwrap(), ours);
}

#[test]
fn head_with_correctives_matches_google() {
    check(
        include_bytes!("data/synthetic_head.npz"),
        include_bytes!("data/expected_head.npz"),
    );
}

#[test]
fn body_with_twist_rig_matches_google() {
    check(
        include_bytes!("data/synthetic_body.npz"),
        include_bytes!("data/expected_body.npz"),
    );
}

#[test]
fn mismatched_baked_identity_returns_length_error() {
    let head = GnmModel::from_bytes(include_bytes!("data/synthetic_head.npz")).unwrap();
    let body = GnmModel::from_bytes(include_bytes!("data/synthetic_body.npz")).unwrap();
    let head_baked = head.bake_identity(&[]);
    let mut scratch = GnmScratch::for_model(&body);
    assert!(
        body.evaluate_baked_into(&head_baked, &[], &Pose::default(), &mut scratch)
            .is_err()
    );
}

#[test]
fn damaged_files_are_errors() {
    let good = include_bytes!("data/synthetic_head.npz");
    assert!(GnmModel::from_bytes(&good[..good.len() / 2]).is_err());
    assert!(GnmModel::from_bytes(b"").is_err());
}

#[test]
fn decoder_matches_google() {
    let d = Decoder::from_bytes(include_bytes!("data/synthetic_decoder.npz")).unwrap();
    let z = Npz::from_bytes(include_bytes!("data/expected_decoder.npz"), |_| true).unwrap();
    let ours = d
        .decode(floats(&z, "latent"), floats(&z, "condition"))
        .unwrap();
    let theirs = floats(&z, "output");
    assert_eq!(ours.len(), theirs.len());
    for (a, b) in ours.iter().zip(theirs) {
        assert!((a - b).abs() < 1e-5, "{a} {b}");
    }
    assert!(d.decode(&[0.0; 3], &[0.0; 3]).is_err());
}
