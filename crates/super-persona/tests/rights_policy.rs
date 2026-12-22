// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Rights-policy evidence for G0: an unknown licence cannot be exported in a
//! redistributable pack.

use super_persona::{
    RedistributionClass, RightsLedger, RightsPolicy, RightsPolicyError, RightsRecord,
};

fn policy() -> RightsPolicy {
    RightsPolicy::new(["MPL-2.0", "LicenseRef-Foreplay-Original"])
}

fn redistributable(asset_id: &str, license_id: &str) -> RightsRecord {
    RightsRecord::new(asset_id, license_id, RedistributionClass::Redistributable)
}

#[test]
fn unknown_license_is_refused_by_the_redistributable_export_gate() {
    let policy = policy();
    let mut ledger = RightsLedger::new();
    ledger.insert(redistributable(
        "assets/hero.glb",
        "LicenseRef-Foreplay-Original",
    ));
    let cleared = ledger
        .gate_redistributable_export(&policy)
        .expect("known redistributable licence must pass");
    assert_eq!(cleared.asset_ids, vec!["assets/hero.glb"]);

    // An unrecognised licence id is not exportable even if its record claims
    // the redistributable class.
    ledger.insert(redistributable(
        "assets/mystery.png",
        "LicenseRef-Nobody-Knows-1.0",
    ));
    let error = ledger
        .gate_redistributable_export(&policy)
        .expect_err("unknown licence must refuse the whole redistributable export");
    match error {
        RightsPolicyError::UnknownLicense {
            asset_id,
            license_id,
        } => {
            assert_eq!(asset_id, "assets/mystery.png");
            assert_eq!(license_id.as_deref(), Some("LicenseRef-Nobody-Knows-1.0"));
        }
        other => panic!("expected UnknownLicense, got {other:?}"),
    }
}

#[test]
fn missing_empty_and_narrow_licences_are_refused() {
    let policy = policy();

    let missing = ledger_with(RightsRecord {
        asset_id: "assets/missing.png".into(),
        license_id: None,
        redistribution: RedistributionClass::Redistributable,
        notice_id: None,
        consent_id: None,
    });
    assert!(matches!(
        missing.gate_redistributable_export(&policy),
        Err(RightsPolicyError::UnknownLicense { .. })
    ));

    let empty = ledger_with(RightsRecord::new(
        "assets/empty.png",
        "   ",
        RedistributionClass::Redistributable,
    ));
    assert!(matches!(
        empty.gate_redistributable_export(&policy),
        Err(RightsPolicyError::UnknownLicense { .. })
    ));

    let local_only = ledger_with(RightsRecord::new(
        "assets/reference.png",
        "MPL-2.0",
        RedistributionClass::UserProjectOnly,
    ));
    match local_only.gate_redistributable_export(&policy) {
        Err(RightsPolicyError::NotRedistributable {
            asset_id,
            redistribution,
        }) => {
            assert_eq!(asset_id, "assets/reference.png");
            assert_eq!(redistribution, RedistributionClass::UserProjectOnly);
        }
        other => panic!("expected NotRedistributable, got {other:?}"),
    }

    // A record with no explicit redistribution class defaults to Unknown and
    // therefore is refused too.
    let mut defaulted: serde_json::Value = serde_json::to_value(RightsRecord::new(
        "assets/x.png",
        "MPL-2.0",
        RedistributionClass::Redistributable,
    ))
    .unwrap();
    defaulted.as_object_mut().unwrap().remove("redistribution");
    let defaulted_record: RightsRecord = serde_json::from_value(defaulted).unwrap();
    assert_eq!(
        defaulted_record.redistribution,
        RedistributionClass::Unknown
    );
}

fn ledger_with(record: RightsRecord) -> RightsLedger {
    let mut ledger = RightsLedger::new();
    ledger.insert(record);
    ledger
}

#[test]
fn ledger_and_policy_roundtrip_and_asset_order_is_deterministic() {
    let mut ledger = RightsLedger::new();
    ledger.insert(redistributable("assets/z.glb", "MPL-2.0"));
    ledger.insert(redistributable("assets/a.glb", "MPL-2.0"));
    let policy = policy();
    let cleared = ledger.gate_redistributable_export(&policy).unwrap();
    assert_eq!(cleared.asset_ids, vec!["assets/a.glb", "assets/z.glb"]);

    let json = serde_json::to_string(&ledger).unwrap();
    let reparsed: RightsLedger = serde_json::from_str(&json).unwrap();
    assert_eq!(reparsed, ledger);
    assert_eq!(reparsed.gate_redistributable_export(&policy), Ok(cleared));

    let policy_json = serde_json::to_string(&policy).unwrap();
    let reparsed_policy: RightsPolicy = serde_json::from_str(&policy_json).unwrap();
    assert_eq!(reparsed_policy, policy);
    assert!(reparsed_policy.knows_license("MPL-2.0"));
    assert!(!reparsed_policy.knows_license("LicenseRef-Nobody-Knows-1.0"));
}
