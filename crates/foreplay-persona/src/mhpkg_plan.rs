// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Class-backed `.mhpkg` reference-character asset plans.
//!
//! [`MhpkgCharacterPlan::from_inspection`] consumes the per-UAsset records of
//! an [`MhpkgInspection`] (never raw archive paths) and resolves them into
//! import units:
//!
//! - the root `MetaHumanCharacter` package(s);
//! - the `DNA`-class face and body assets, with the validated DNA stream
//!   offset/length from [`MhpkgInspection::dna_streams`];
//! - one groom bundle per top-level `Fab/` directory that contains a
//!   `GroomAsset`: groom asset, binding, skeleton, skeletal mesh, physics,
//!   material and texture packages;
//! - one outfit bundle per top-level `Fab/` directory that contains a
//!   `ChaosOutfitAsset` or `ChaosClothAsset`: outfit, cloth, Dataflow, mesh,
//!   skeleton, physics, material and texture packages;
//! - a summary and class counts for every top-level Fab group;
//! - a `Texture2D` role classification and role counts.
//!
//! # Determinism and heuristic scope
//!
//! Bundle membership uses the predictable Fab directory root
//! (`<package>/Fab/<item>/...`). Whether a group becomes a groom or outfit
//! bundle is class-backed: it must contain `GroomAsset`, or
//! `ChaosOutfitAsset`/`ChaosClothAsset`. Every field inside a bundle is
//! filled by matching [`MhpkgUAssetRecord::package_class`], every asset list
//! is sorted by path, and the plan is derived only from the inspection.
//! Directory grouping is still a heuristic (an item can reference packages
//! from elsewhere), so the plan and bundle `warnings` retain the association
//! caveats and every detected anomaly.
//!
//! # Texture roles
//!
//! `Texture2D` roles are a filename/path heuristic because the UAsset header
//! does not carry skin/groom/outfit semantics:
//!
//! 1. `/Placeholders/` or a `T_Flat_*` filename -> [`MhpkgTextureRole::Placeholder`];
//! 2. root `Tex/`, `/Lookdev_UHM/`, `/Body/Baked/`,
//!    `/Common/Optional/BodyTextures/`, `/MetaHumans/Common/Textures/`, or a
//!    `T_Body_*`/`T_Skin*`/`_skinMicro*` filename -> [`MhpkgTextureRole::Skin`];
//! 3. a texture in a class-backed groom Fab group -> [`MhpkgTextureRole::Groom`];
//! 4. a texture in a class-backed outfit Fab group -> [`MhpkgTextureRole::Outfit`];
//! 5. otherwise [`MhpkgTextureRole::Unknown`].
//!
//! The winning rule is retained as `reason` on every [`MhpkgTexturePlan`].
//!
//! # Identity resolution is not the bundle heuristic
//!
//! [`MhpkgCharacterPlan::resolve_identity`] is a separate, typed layer over
//! [`MhpkgLookSpec::internal_collection`]. The Fab-directory bundle grouping
//! above never chooses an outfit or groom: identity comes from the live
//! `default_instance.slot_selections` (and, separately, the editor-log
//! `log_derived_missing_item_selections`). A live selection is `resolved`
//! only when its chosen item path *and* the linked collection item's
//! principal asset both match records already retained by this plan. Log
//! missing entries are kept in their own list with
//! [`MhpkgIdentitySource::EditorLogMissingSelection`] and are never reported
//! as resolved. Look object paths are normalized by stripping the
//! `.ObjectName` and subobject (`:...`) suffixes before matching.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::mhpkg::{MhpkgInspection, MhpkgUAssetRecord};
use crate::mhpkg_look::{
    CollectionItem, DirectObjectReferences, InternalCollectionSpec, MhpkgLookSpec, SlotSelection,
};

const META_HUMAN_CHARACTER_CLASS: &str = "MetaHumanCharacter";
const DNA_CLASS: &str = "DNA";
const GROOM_ASSET_CLASS: &str = "GroomAsset";
const GROOM_BINDING_CLASS: &str = "GroomBindingAsset";
const CHAOS_OUTFIT_CLASS: &str = "ChaosOutfitAsset";
const CHAOS_CLOTH_CLASS: &str = "ChaosClothAsset";

/// Role of a `DNA`-class UAsset in the character.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MhpkgDnaRole {
    Face,
    Body,
    Unknown,
}

impl MhpkgDnaRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Face => "face",
            Self::Body => "body",
            Self::Unknown => "unknown",
        }
    }
}

/// Coarse intended use of a `Texture2D` package.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MhpkgTextureRole {
    Skin,
    Groom,
    Outfit,
    Placeholder,
    Unknown,
}

impl MhpkgTextureRole {
    /// Every role in deterministic count order.
    pub const ALL: [Self; 5] = [
        Self::Skin,
        Self::Groom,
        Self::Outfit,
        Self::Placeholder,
        Self::Unknown,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Skin => "skin",
            Self::Groom => "groom",
            Self::Outfit => "outfit",
            Self::Placeholder => "placeholder",
            Self::Unknown => "unknown",
        }
    }
}

/// Class-backed kind of one top-level Fab directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MhpkgFabGroupKind {
    Groom,
    Outfit,
    GroomAndOutfit,
    Other,
}

impl MhpkgFabGroupKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Groom => "groom",
            Self::Outfit => "outfit",
            Self::GroomAndOutfit => "groom_and_outfit",
            Self::Other => "other",
        }
    }
}

/// Validated DNA stream slice as reported by `MhpkgInspection::dna_streams`.
/// `offset` is relative to the start of the containing UAsset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgDnaStreamPlan {
    pub offset: usize,
    pub byte_len: usize,
    pub version: [u16; 2],
    pub layer_count: usize,
}

/// One `DNA`-class UAsset and its resolved character role.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgDnaAssetPlan {
    pub role: MhpkgDnaRole,
    pub asset: MhpkgUAssetRecord,
    /// First validated DNA stream for `asset`, by ascending offset.
    pub stream: Option<MhpkgDnaStreamPlan>,
}

/// One groom import unit: every UAsset under a Fab directory that contains a
/// `GroomAsset`. The expected groom chain is `GroomAsset` ->
/// `GroomBindingAsset` -> `Skeleton`/`SkeletalMesh`, with the group physics,
/// material and texture packages attached.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgGroomBundle {
    /// Directory component directly after `Fab/`.
    pub fab_group: String,
    /// Full directory prefix shared by every member, including the group name.
    pub fab_group_path: String,
    pub groom_assets: Vec<MhpkgUAssetRecord>,
    pub groom_binding_assets: Vec<MhpkgUAssetRecord>,
    pub skeletons: Vec<MhpkgUAssetRecord>,
    pub skeletal_meshes: Vec<MhpkgUAssetRecord>,
    pub physics_assets: Vec<MhpkgUAssetRecord>,
    pub materials: Vec<MhpkgUAssetRecord>,
    pub material_instances: Vec<MhpkgUAssetRecord>,
    pub material_functions: Vec<MhpkgUAssetRecord>,
    pub textures: Vec<MhpkgUAssetRecord>,
    pub static_meshes: Vec<MhpkgUAssetRecord>,
    pub dataflows: Vec<MhpkgUAssetRecord>,
    pub other_assets: Vec<MhpkgUAssetRecord>,
    pub warnings: Vec<String>,
}

/// One outfit import unit: every UAsset under a Fab directory that contains a
/// `ChaosOutfitAsset` or `ChaosClothAsset`. Outfit, cloth and Dataflow
/// packages travel with the related mesh, skeleton, physics, material and
/// texture packages.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgOutfitBundle {
    /// Directory component directly after `Fab/`.
    pub fab_group: String,
    /// Full directory prefix shared by every member, including the group name.
    pub fab_group_path: String,
    pub chaos_outfit_assets: Vec<MhpkgUAssetRecord>,
    pub chaos_cloth_assets: Vec<MhpkgUAssetRecord>,
    pub dataflows: Vec<MhpkgUAssetRecord>,
    pub skeletal_meshes: Vec<MhpkgUAssetRecord>,
    pub static_meshes: Vec<MhpkgUAssetRecord>,
    pub skeletons: Vec<MhpkgUAssetRecord>,
    pub physics_assets: Vec<MhpkgUAssetRecord>,
    pub materials: Vec<MhpkgUAssetRecord>,
    pub material_instances: Vec<MhpkgUAssetRecord>,
    pub material_functions: Vec<MhpkgUAssetRecord>,
    pub textures: Vec<MhpkgUAssetRecord>,
    pub texture_arrays: Vec<MhpkgUAssetRecord>,
    pub other_assets: Vec<MhpkgUAssetRecord>,
    pub warnings: Vec<String>,
}

/// Summary of one top-level Fab directory (`<package>/Fab/<name>/...`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgFabGroup {
    /// Directory component directly after `Fab/`.
    pub name: String,
    /// Full directory prefix of the group.
    pub path: String,
    pub kind: MhpkgFabGroupKind,
    pub asset_count: usize,
    pub total_bytes: u64,
    pub class_counts: BTreeMap<String, usize>,
}

/// Classified `Texture2D` package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgTexturePlan {
    pub asset: MhpkgUAssetRecord,
    pub role: MhpkgTextureRole,
    /// Fab group name when the texture lives inside a top-level Fab directory.
    pub fab_group: Option<String>,
    /// The path/group rule that produced `role`.
    pub reason: String,
}

/// Counts by [`MhpkgTextureRole`]; `total` is the number of classified
/// `Texture2D` packages.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgTextureRoleCounts {
    pub skin: usize,
    pub groom: usize,
    pub outfit: usize,
    pub placeholder: usize,
    pub unknown: usize,
    pub total: usize,
}

impl MhpkgTextureRoleCounts {
    #[must_use]
    pub fn get(&self, role: MhpkgTextureRole) -> usize {
        match role {
            MhpkgTextureRole::Skin => self.skin,
            MhpkgTextureRole::Groom => self.groom,
            MhpkgTextureRole::Outfit => self.outfit,
            MhpkgTextureRole::Placeholder => self.placeholder,
            MhpkgTextureRole::Unknown => self.unknown,
        }
    }

    fn record(&mut self, role: MhpkgTextureRole) {
        self.total += 1;
        match role {
            MhpkgTextureRole::Skin => self.skin += 1,
            MhpkgTextureRole::Groom => self.groom += 1,
            MhpkgTextureRole::Outfit => self.outfit += 1,
            MhpkgTextureRole::Placeholder => self.placeholder += 1,
            MhpkgTextureRole::Unknown => self.unknown += 1,
        }
    }
}

/// Where one identity reference was observed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MhpkgIdentitySource {
    /// A live `DefaultInstanceReport::slot_selections` reflection entry.
    LiveSlotSelection,
    /// A missing selection recovered only from the optional editor log.
    /// This is not a live slot selection and is never reported as resolved.
    EditorLogMissingSelection,
}

/// Semantic category of a selected identity asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MhpkgIdentityCategory {
    Character,
    Outfit,
    Groom,
    Other,
}

/// One plan record matched from a look object path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgIdentityAssetMatch {
    /// Plan/inspection-relative UAsset path, e.g.
    /// `MC_Tina/Fab/Top_-_101/vivi_tt101.uasset`.
    pub path: String,
    /// Normalized UE package path with the `.ObjectName`/subobject suffix
    /// stripped, e.g. `/Game/Fab/Top_-_101/vivi_tt101`.
    pub package_path: String,
    pub package_class: String,
    pub bytes: u64,
}

/// Plan groom/outfit bundle containing a selected identity asset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgIdentityBundle {
    pub kind: MhpkgFabGroupKind,
    pub fab_group: String,
    pub fab_group_path: String,
}

/// One slot entry: either a live default-instance selection or a log-derived
/// missing selection. `source` is authoritative; a log-derived entry is never
/// a live selection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgIdentitySelection {
    pub source: MhpkgIdentitySource,
    /// Slot name. For log-derived entries this is inferred from the asset path
    /// only when exactly one collection slot name appears there.
    pub slot_name: Option<String>,
    /// True when `slot_name` was inferred from a log entry's path rather than
    /// read from `slot_selections`.
    pub slot_name_inferred: bool,
    /// The resolved display name / item name for the selection.
    pub item_name: Option<String>,
    pub variation: Option<String>,
    /// Index into `InternalCollectionSpec::items` for a linked live selection.
    pub collection_item_index: Option<u32>,
    /// Raw chosen look object path (`selected_item.reference_path` for a live
    /// selection, `asset_path` for a log-derived missing selection). For an
    /// outfit/groom slot this is usually a `MetaHumanWardrobeItem` path.
    pub look_object_path: Option<String>,
    /// `look_object_path` with `.ObjectName` and subobject suffixes removed.
    pub package_path: Option<String>,
    /// Plan asset matching `look_object_path`.
    pub asset: Option<MhpkgIdentityAssetMatch>,
    /// Raw `CollectionItem.principal_asset.path` from the linked collection
    /// item (live selections only).
    pub principal_look_object_path: Option<String>,
    /// `principal_look_object_path` with object/subobject suffixes removed.
    pub principal_package_path: Option<String>,
    /// Plan asset for the principal asset, e.g. an outfit `ChaosOutfitAsset`,
    /// a groom `GroomBindingAsset`, or the `MetaHumanCharacter` root.
    pub principal_asset: Option<MhpkgIdentityAssetMatch>,
    /// Category inferred from the principal asset class, with a slot-name
    /// fallback for unresolved entries.
    pub category: MhpkgIdentityCategory,
    /// The class-backed groom/outfit bundle containing the matched asset.
    pub bundle: Option<MhpkgIdentityBundle>,
    /// True only for a live selection whose selected item and linked principal
    /// asset both match plan records and whose collection item is not
    /// `unresolved`. Log-derived entries are always false.
    pub resolved: bool,
    pub warnings: Vec<String>,
}

/// One collection item explicitly marked `unresolved` by the live collection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgIdentityUnresolvedItem {
    pub index: u32,
    pub slot_name: String,
    pub display_name: String,
    pub variation: String,
}

/// Identity resolved from `MhpkgLookSpec::internal_collection`, never from the
/// Fab-directory bundle heuristic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MhpkgIdentityResolution {
    /// Live post-load slot selections, in `get_slot_selections()` order.
    pub live_selections: Vec<MhpkgIdentitySelection>,
    /// Missing selections recovered only from the editor log. These entries
    /// always carry `MhpkgIdentitySource::EditorLogMissingSelection` and
    /// `resolved == false`.
    pub log_derived_missing: Vec<MhpkgIdentitySelection>,
    /// Slots listed as unselected by the live default instance.
    pub unselected_slot_names: Vec<String>,
    /// Authored collection slot names in `get_slot_names()` order.
    pub slot_names: Vec<String>,
    pub collection_object_path: String,
    pub default_instance_object_path: String,
    pub collection_item_count: usize,
    pub resolved_collection_item_count: usize,
    /// Collection items whose principal reference is unresolved (9 on MC Tina).
    pub unresolved_collection_items: Vec<MhpkgIdentityUnresolvedItem>,
    /// Direct head/body/face lookups copied from the look spec. These paths are
    /// all `None` on the UE 5.9 probe; the lookup errors are retained.
    pub direct_object_references: Option<DirectObjectReferences>,
    /// Cross-cutting warnings (direct lookup errors, collection inconsistencies).
    pub warnings: Vec<String>,
}

impl MhpkgIdentityResolution {
    #[must_use]
    pub fn live_selection_count(&self) -> usize {
        self.live_selections.len()
    }

    #[must_use]
    pub fn resolved_live_selection_count(&self) -> usize {
        self.live_selections
            .iter()
            .filter(|selection| selection.resolved)
            .count()
    }

    #[must_use]
    pub fn log_derived_missing_count(&self) -> usize {
        self.log_derived_missing.len()
    }

    /// All live selections and log-derived entries that did not resolve.
    pub fn unresolved(&self) -> impl Iterator<Item = &MhpkgIdentitySelection> + '_ {
        self.live_selections
            .iter()
            .filter(|selection| !selection.resolved)
            .chain(
                self.log_derived_missing
                    .iter()
                    .filter(|selection| !selection.resolved),
            )
    }

    /// Resolved live selections whose identity category is an outfit.
    pub fn resolved_outfits(&self) -> impl Iterator<Item = &MhpkgIdentitySelection> + '_ {
        self.live_selections.iter().filter(|selection| {
            selection.resolved && selection.category == MhpkgIdentityCategory::Outfit
        })
    }

    /// Resolved live selections whose identity category is a groom.
    pub fn resolved_grooms(&self) -> impl Iterator<Item = &MhpkgIdentitySelection> + '_ {
        self.live_selections.iter().filter(|selection| {
            selection.resolved && selection.category == MhpkgIdentityCategory::Groom
        })
    }

    /// The resolved live character selection, if its path matched the plan.
    #[must_use]
    pub fn resolved_character(&self) -> Option<&MhpkgIdentitySelection> {
        self.live_selections.iter().find(|selection| {
            selection.resolved && selection.category == MhpkgIdentityCategory::Character
        })
    }
}

/// Errors produced when a look spec has no identity block to resolve.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MhpkgIdentityError {
    #[error("MhpkgLookSpec has no internal_collection identity block")]
    MissingInternalCollection,
    #[error("MhpkgLookSpec internal_collection has no default_instance block")]
    MissingDefaultInstance,
}

/// Resolution of an `.mhpkg` inspection into deterministic, class-backed
/// import units. All asset vectors are sorted by path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MhpkgCharacterPlan {
    pub package_name: String,
    pub object_path: String,
    pub uasset_count: usize,
    /// Number of distinct root-export package classes.
    pub class_count: usize,
    pub class_counts: BTreeMap<String, usize>,
    pub root_packages: Vec<MhpkgUAssetRecord>,
    pub dna_assets: Vec<MhpkgDnaAssetPlan>,
    pub face_dna: Option<MhpkgDnaAssetPlan>,
    pub body_dna: Option<MhpkgDnaAssetPlan>,
    pub grooms: Vec<MhpkgGroomBundle>,
    pub outfits: Vec<MhpkgOutfitBundle>,
    pub fab_groups: Vec<MhpkgFabGroup>,
    /// UAssets outside every top-level Fab group (the root package, shared
    /// `Tex/` overrides, ...).
    pub assets_outside_fab_groups: usize,
    pub textures: Vec<MhpkgTexturePlan>,
    pub texture_role_counts: MhpkgTextureRoleCounts,
    pub warnings: Vec<String>,
}

impl MhpkgCharacterPlan {
    /// Builds the plan from the per-UAsset class records of an inspection.
    #[must_use]
    pub fn from_inspection(inspection: &MhpkgInspection) -> Self {
        let mut warnings = Vec::new();
        let mut assets = inspection.uassets.clone();
        assets.sort_by(|left, right| left.path.cmp(&right.path));

        let mut class_counts: BTreeMap<String, usize> = BTreeMap::new();
        for asset in &assets {
            *class_counts.entry(asset.package_class.clone()).or_insert(0) += 1;
        }
        if class_counts != inspection.class_counts {
            warnings.push(format!(
                "inspection.class_counts does not match the {} per-UAsset records; the plan uses the per-UAsset records",
                assets.len()
            ));
        }
        if inspection.uasset_entry_count != assets.len() {
            warnings.push(format!(
                "inspection.uasset_entry_count is {} but {} per-UAsset records are present; the plan uses the records",
                inspection.uasset_entry_count,
                assets.len()
            ));
        }
        warnings.push(
            "groom/outfit bundle membership is inferred from the top-level Fab directory root; root-export classes identify each asset role, so the directory association remains a heuristic to verify during import"
                .to_string(),
        );

        let root_packages: Vec<MhpkgUAssetRecord> = assets
            .iter()
            .filter(|asset| asset.package_class == META_HUMAN_CHARACTER_CLASS)
            .cloned()
            .collect();
        if root_packages.is_empty() {
            warnings
                .push("no root character-class package is present in the inspection".to_string());
        } else if root_packages.len() > 1 {
            warnings.push(format!(
                "{} root character-class packages are present; all are kept in root_packages",
                root_packages.len()
            ));
        }

        let dna_assets = build_dna_assets(&assets, inspection, &mut warnings);
        let face_dna = dna_assets
            .iter()
            .find(|dna| dna.role == MhpkgDnaRole::Face)
            .cloned();
        let body_dna = dna_assets
            .iter()
            .find(|dna| dna.role == MhpkgDnaRole::Body)
            .cloned();
        let face_count = dna_assets
            .iter()
            .filter(|dna| dna.role == MhpkgDnaRole::Face)
            .count();
        let body_count = dna_assets
            .iter()
            .filter(|dna| dna.role == MhpkgDnaRole::Body)
            .count();
        if face_count == 0 {
            warnings.push("no face DNA asset (class DNA) was resolved".to_string());
        } else if face_count > 1 {
            warnings.push(format!(
                "{face_count} DNA-class assets resolve to the face role; face_dna keeps the first by path"
            ));
        }
        if body_count == 0 {
            warnings.push("no body DNA asset (class DNA) was resolved".to_string());
        } else if body_count > 1 {
            warnings.push(format!(
                "{body_count} DNA-class assets resolve to the body role; body_dna keeps the first by path"
            ));
        }

        let mut groups: BTreeMap<String, (String, Vec<MhpkgUAssetRecord>)> = BTreeMap::new();
        let mut assets_outside_fab_groups = 0_usize;
        for asset in &assets {
            match fab_group_of(&asset.path) {
                Some((name, prefix)) => {
                    groups
                        .entry(prefix)
                        .or_insert_with(|| (name, Vec::new()))
                        .1
                        .push(asset.clone());
                }
                None => assets_outside_fab_groups += 1,
            }
        }

        let mut fab_groups = Vec::with_capacity(groups.len());
        let mut grooms = Vec::new();
        let mut outfits = Vec::new();
        for (prefix, (name, group_assets)) in &groups {
            let mut group_class_counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut total_bytes = 0_u64;
            for asset in group_assets {
                total_bytes = total_bytes.saturating_add(asset.bytes);
                *group_class_counts
                    .entry(asset.package_class.clone())
                    .or_insert(0) += 1;
            }
            let kind = fab_group_kind(group_assets);
            fab_groups.push(MhpkgFabGroup {
                name: name.clone(),
                path: prefix.clone(),
                kind,
                asset_count: group_assets.len(),
                total_bytes,
                class_counts: group_class_counts,
            });
            match kind {
                MhpkgFabGroupKind::Groom => {
                    grooms.push(build_groom_bundle(name, prefix, group_assets));
                }
                MhpkgFabGroupKind::Outfit => {
                    outfits.push(build_outfit_bundle(name, prefix, group_assets));
                }
                MhpkgFabGroupKind::GroomAndOutfit => {
                    warnings.push(format!(
                        "top-level Fab group '{name}' contains both groom and outfit defining classes; both a groom bundle and an outfit bundle were emitted"
                    ));
                    grooms.push(build_groom_bundle(name, prefix, group_assets));
                    outfits.push(build_outfit_bundle(name, prefix, group_assets));
                }
                MhpkgFabGroupKind::Other => warnings.push(format!(
                    "top-level Fab group '{name}' has {} assets but no GroomAsset, ChaosOutfitAsset or ChaosClothAsset; no bundle was emitted",
                    group_assets.len()
                )),
            }
        }

        let group_kinds: BTreeMap<String, MhpkgFabGroupKind> = fab_groups
            .iter()
            .map(|group| (group.path.clone(), group.kind))
            .collect();
        let mut textures = Vec::new();
        let mut texture_role_counts = MhpkgTextureRoleCounts::default();
        for asset in &assets {
            if asset.package_class != "Texture2D" {
                continue;
            }
            let (role, reason) = classify_texture2d(&asset.path, &group_kinds);
            texture_role_counts.record(role);
            textures.push(MhpkgTexturePlan {
                asset: asset.clone(),
                role,
                fab_group: fab_group_of(&asset.path).map(|(name, _)| name),
                reason,
            });
        }

        Self {
            package_name: inspection.name.clone(),
            object_path: inspection.object_path.clone(),
            uasset_count: assets.len(),
            class_count: class_counts.len(),
            class_counts,
            root_packages,
            dna_assets,
            face_dna,
            body_dna,
            grooms,
            outfits,
            fab_groups,
            assets_outside_fab_groups,
            textures,
            texture_role_counts,
            warnings,
        }
    }

    #[must_use]
    pub fn groom_bundle_count(&self) -> usize {
        self.grooms.len()
    }

    #[must_use]
    pub fn outfit_bundle_count(&self) -> usize {
        self.outfits.len()
    }

    #[must_use]
    pub fn dna_asset_count(&self) -> usize {
        self.dna_assets.len()
    }

    #[must_use]
    pub fn fab_group_count(&self) -> usize {
        self.fab_groups.len()
    }

    #[must_use]
    pub fn texture_role_count(&self, role: MhpkgTextureRole) -> usize {
        self.texture_role_counts.get(role)
    }

    /// Resolves the live collection identity against this plan.
    ///
    /// This is intentionally separate from the Fab-directory bundle heuristic:
    /// `look.internal_collection.default_instance.slot_selections` is the
    /// authority for selected slots. A live selection is marked `resolved`
    /// only when its chosen item path and the linked collection item's
    /// principal asset both match plan records and the collection item is not
    /// flagged `unresolved`. Editor-log missing selections are returned in
    /// [`MhpkgIdentityResolution::log_derived_missing`] with
    /// [`MhpkgIdentitySource::EditorLogMissingSelection`] and are never
    /// reported as resolved.
    ///
    /// The optional `direct_object_references` head/body/face lookups are
    /// copied into the result and their lookup errors are surfaced as a
    /// warning; the current UE 5.9 probe has no readable direct paths.
    pub fn resolve_identity(
        &self,
        look: &MhpkgLookSpec,
    ) -> Result<MhpkgIdentityResolution, MhpkgIdentityError> {
        let collection = look
            .internal_collection
            .as_ref()
            .ok_or(MhpkgIdentityError::MissingInternalCollection)?;
        let instance = collection
            .default_instance
            .as_ref()
            .ok_or(MhpkgIdentityError::MissingDefaultInstance)?;
        let mut warnings = Vec::new();

        let look_object = normalized_look_package_path(&look.asset.object_path);
        let plan_object = normalized_look_package_path(&self.object_path);
        if let (Some(look_object), Some(plan_object)) =
            (look_object.as_deref(), plan_object.as_deref())
            && look_object != plan_object
        {
            warnings.push(format!(
                "look asset package '{look_object}' differs from plan object path '{plan_object}'; path matching was still attempted"
            ));
        }
        if let Some(direct) = &look.direct_object_references {
            let readable_count = usize::from(direct.head.is_some())
                + usize::from(direct.body.is_some())
                + usize::from(direct.face.is_some());
            if readable_count == 0 {
                warnings.push(format!(
                    "direct head/body/face object references are unavailable ({} lookup error(s) retained); identity uses internal_collection only",
                    direct.lookup_errors.len()
                ));
            }
        }

        let live_selections = instance
            .slot_selections
            .iter()
            .map(|selection| resolve_live_selection(self, collection, selection))
            .collect();
        let log_derived_missing = collection
            .log_derived_missing_item_selections
            .iter()
            .map(|missing| resolve_log_derived_missing(self, collection, missing))
            .collect();
        let unresolved_collection_items: Vec<MhpkgIdentityUnresolvedItem> = collection
            .items
            .iter()
            .filter(|item| item.unresolved)
            .map(|item| MhpkgIdentityUnresolvedItem {
                index: item.index,
                slot_name: item.slot_name.clone(),
                display_name: item.display_name.clone(),
                variation: item.variation.clone(),
            })
            .collect();
        let resolved_collection_item_count = collection
            .items
            .iter()
            .filter(|item| !item.unresolved)
            .count();
        if !unresolved_collection_items.is_empty() {
            warnings.push(format!(
                "collection items: {resolved_collection_item_count} resolved, {} unresolved; unresolved items are listed but never promoted to selected identities",
                unresolved_collection_items.len()
            ));
        }

        Ok(MhpkgIdentityResolution {
            live_selections,
            log_derived_missing,
            unselected_slot_names: instance.unselected_slot_names.clone(),
            slot_names: collection.slot_names.clone(),
            collection_object_path: collection.object_path.clone(),
            default_instance_object_path: instance.object_path.clone(),
            collection_item_count: collection.items.len(),
            resolved_collection_item_count,
            unresolved_collection_items,
            direct_object_references: look.direct_object_references.clone(),
            warnings,
        })
    }
}

impl From<&MhpkgInspection> for MhpkgCharacterPlan {
    fn from(inspection: &MhpkgInspection) -> Self {
        Self::from_inspection(inspection)
    }
}

impl MhpkgCharacterPlan {
    /// Every distinct record retained by the plan's root, DNA, bundle and
    /// texture buckets. Matching never changes the heuristic bundle contents.
    fn identity_assets(&self) -> Vec<&MhpkgUAssetRecord> {
        let mut assets: Vec<&MhpkgUAssetRecord> = Vec::new();
        for asset in &self.root_packages {
            push_identity_asset(&mut assets, asset);
        }
        for dna in &self.dna_assets {
            push_identity_asset(&mut assets, &dna.asset);
        }
        for bundle in &self.grooms {
            for assets_in_bucket in [
                &bundle.groom_assets,
                &bundle.groom_binding_assets,
                &bundle.skeletons,
                &bundle.skeletal_meshes,
                &bundle.physics_assets,
                &bundle.materials,
                &bundle.material_instances,
                &bundle.material_functions,
                &bundle.textures,
                &bundle.static_meshes,
                &bundle.dataflows,
                &bundle.other_assets,
            ] {
                for asset in assets_in_bucket {
                    push_identity_asset(&mut assets, asset);
                }
            }
        }
        for bundle in &self.outfits {
            for assets_in_bucket in [
                &bundle.chaos_outfit_assets,
                &bundle.chaos_cloth_assets,
                &bundle.dataflows,
                &bundle.skeletal_meshes,
                &bundle.static_meshes,
                &bundle.skeletons,
                &bundle.physics_assets,
                &bundle.materials,
                &bundle.material_instances,
                &bundle.material_functions,
                &bundle.textures,
                &bundle.texture_arrays,
                &bundle.other_assets,
            ] {
                for asset in assets_in_bucket {
                    push_identity_asset(&mut assets, asset);
                }
            }
        }
        for texture in &self.textures {
            push_identity_asset(&mut assets, &texture.asset);
        }
        assets
    }

    /// Resolves one look object path to a unique plan asset (or an
    /// ambiguity error) using the normalized identity matching rules.
    pub fn match_identity_asset(
        &self,
        look_path: &str,
    ) -> Result<Option<MhpkgIdentityAssetMatch>, String> {
        let Some(package_path) = normalized_look_package_path(look_path) else {
            return Ok(None);
        };
        let look_relative = package_path
            .strip_prefix("/Game/")
            .unwrap_or_else(|| package_path.trim_start_matches('/'));
        let package_prefix = format!("{}/", self.package_name);
        let mut matches: Vec<&MhpkgUAssetRecord> = Vec::new();
        for asset in self.identity_assets() {
            let plan_stem = asset
                .path
                .strip_suffix(".uasset")
                .unwrap_or(asset.path.as_str());
            let without_package = plan_stem.strip_prefix(&package_prefix).unwrap_or(plan_stem);
            let is_match = look_relative == plan_stem
                || look_relative.ends_with(&format!("/{plan_stem}"))
                || look_relative == without_package
                || look_relative.ends_with(&format!("/{without_package}"))
                || plan_stem.ends_with(&format!("/{look_relative}"))
                || without_package.ends_with(&format!("/{look_relative}"));
            if is_match && !matches.iter().any(|existing| existing.path == asset.path) {
                matches.push(asset);
            }
        }
        match matches.as_slice() {
            [] => Ok(None),
            [asset] => Ok(Some(MhpkgIdentityAssetMatch {
                path: asset.path.clone(),
                package_path,
                package_class: asset.package_class.clone(),
                bytes: asset.bytes,
            })),
            _ => {
                let paths = matches
                    .iter()
                    .map(|asset| asset.path.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                Err(format!(
                    "look object path '{look_path}' matches {} plan assets ({paths}); refusing to choose one",
                    matches.len()
                ))
            }
        }
    }

    fn identity_bundle_for(&self, asset_path: &str) -> Option<MhpkgIdentityBundle> {
        let mut bundles = Vec::new();
        for bundle in &self.outfits {
            if asset_path.starts_with(&format!("{}/", bundle.fab_group_path)) {
                bundles.push(MhpkgIdentityBundle {
                    kind: MhpkgFabGroupKind::Outfit,
                    fab_group: bundle.fab_group.clone(),
                    fab_group_path: bundle.fab_group_path.clone(),
                });
            }
        }
        for bundle in &self.grooms {
            if asset_path.starts_with(&format!("{}/", bundle.fab_group_path)) {
                bundles.push(MhpkgIdentityBundle {
                    kind: MhpkgFabGroupKind::Groom,
                    fab_group: bundle.fab_group.clone(),
                    fab_group_path: bundle.fab_group_path.clone(),
                });
            }
        }
        // A mixed groom/outfit group would produce two matches; leave that
        // association ambiguous instead of choosing via a heuristic.
        if bundles.len() == 1 {
            bundles.pop()
        } else {
            None
        }
    }
}

fn push_identity_asset<'a>(out: &mut Vec<&'a MhpkgUAssetRecord>, asset: &'a MhpkgUAssetRecord) {
    if !out.iter().any(|existing| existing.path == asset.path) {
        out.push(asset);
    }
}

/// Strips `.ObjectName` and subobject (`:...`) suffixes from a look object path.
fn normalized_look_package_path(path: &str) -> Option<String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return None;
    }
    let package_object = trimmed.split(':').next().unwrap_or(trimmed);
    let last_segment_start = package_object.rfind('/').map_or(0, |index| index + 1);
    let last_segment = &package_object[last_segment_start..];
    let end = match last_segment.rfind('.') {
        Some(offset) => last_segment_start + offset,
        None => package_object.len(),
    };
    let package = package_object[..end].trim_end_matches('/');
    if package.is_empty() {
        None
    } else {
        Some(package.to_string())
    }
}

fn resolve_live_selection(
    plan: &MhpkgCharacterPlan,
    collection: &InternalCollectionSpec,
    selection: &SlotSelection,
) -> MhpkgIdentitySelection {
    let mut warnings = Vec::new();
    let selected_raw = selection.selected_item.reference_path.clone();
    let selected_package = selected_raw
        .as_deref()
        .and_then(normalized_look_package_path);
    let mut selected_asset = None;
    if selection.selected_item.is_null {
        warnings.push(format!(
            "slot '{}' live selection has a null selected_item",
            selection.slot_name
        ));
    } else if let Some(raw) = selected_raw.as_deref() {
        match plan.match_identity_asset(raw) {
            Ok(Some(asset)) => selected_asset = Some(asset),
            Ok(None) => warnings.push(format!(
                "slot '{}' selected item path '{raw}' did not match a plan asset",
                selection.slot_name
            )),
            Err(message) => warnings.push(message),
        }
    } else {
        warnings.push(format!(
            "slot '{}' live selection has no selected_item reference_path",
            selection.slot_name
        ));
    }

    let mut link_error = false;
    let linked_item = match find_collection_item_for_selection(
        collection,
        selection,
        selected_package.as_deref(),
    ) {
        Ok(item) => item,
        Err(message) => {
            warnings.push(message);
            link_error = true;
            None
        }
    };
    if linked_item.is_none() && !link_error {
        warnings.push(format!(
            "no collection item matches the live '{}' selection (display name {:?})",
            selection.slot_name, selection.resolved_display_name
        ));
    }

    let mut collection_item_index = None;
    let mut principal_raw = None;
    let mut principal_package = None;
    let mut principal_asset = None;
    if let Some(item) = linked_item {
        collection_item_index = Some(item.index);
        if item.unresolved {
            warnings.push(format!(
                "collection item {} '{}' is marked unresolved",
                item.index, item.display_name
            ));
        }
        if let Some(principal) = item.principal_asset.as_ref() {
            if principal.is_null {
                warnings.push(format!(
                    "collection item {} principal asset is_null=true",
                    item.index
                ));
            } else if let Some(raw) = principal.path.as_deref() {
                principal_raw = Some(raw.to_string());
                principal_package = normalized_look_package_path(raw);
                match plan.match_identity_asset(raw) {
                    Ok(Some(asset)) => principal_asset = Some(asset),
                    Ok(None) => warnings.push(format!(
                        "collection item {} principal asset path '{raw}' did not match a plan asset",
                        item.index
                    )),
                    Err(message) => warnings.push(message),
                }
            } else {
                warnings.push(format!(
                    "collection item {} principal asset has no path",
                    item.index
                ));
            }
        } else if !item.unresolved {
            warnings.push(format!(
                "collection item {} has no principal_asset",
                item.index
            ));
        }
    }

    let category = classify_identity_category(
        Some(selection.slot_name.as_str()),
        principal_asset.as_ref(),
        selected_asset.as_ref(),
    );
    let bundle = principal_asset
        .as_ref()
        .and_then(|asset| plan.identity_bundle_for(&asset.path))
        .or_else(|| {
            selected_asset
                .as_ref()
                .and_then(|asset| plan.identity_bundle_for(&asset.path))
        });
    let resolved = linked_item.is_some_and(|item| !item.unresolved)
        && selected_asset.is_some()
        && principal_asset.is_some();
    MhpkgIdentitySelection {
        source: MhpkgIdentitySource::LiveSlotSelection,
        slot_name: Some(selection.slot_name.clone()),
        slot_name_inferred: false,
        item_name: selection
            .resolved_display_name
            .clone()
            .or_else(|| selection.selected_item.reference_asset_name.clone()),
        variation: Some(selection.selected_item.variation.clone()),
        collection_item_index,
        look_object_path: selected_raw,
        package_path: selected_package,
        asset: selected_asset,
        principal_look_object_path: principal_raw,
        principal_package_path: principal_package,
        principal_asset,
        category,
        bundle,
        resolved,
        warnings,
    }
}

fn resolve_log_derived_missing(
    plan: &MhpkgCharacterPlan,
    collection: &InternalCollectionSpec,
    missing: &crate::mhpkg_look::LogDerivedMissingItemSelection,
) -> MhpkgIdentitySelection {
    let mut warnings = vec![
        "log-derived missing selection (source=editor_log); not a live default-instance slot selection"
            .to_string(),
    ];
    let look_object_path = missing.asset_path.clone();
    let package_path = normalized_look_package_path(&look_object_path);
    let mut asset = None;
    match plan.match_identity_asset(&look_object_path) {
        Ok(Some(matched)) => {
            warnings.push(
                "the log-derived missing path happens to match a plan asset, but it remains a missing selection and is not resolved"
                    .to_string(),
            );
            asset = Some(matched);
        }
        Ok(None) => {}
        Err(message) => warnings.push(message),
    }
    let slot_name = infer_log_slot_name(&collection.slot_names, &look_object_path);
    if slot_name.is_none() {
        warnings.push(
            "could not infer a unique slot for this log-derived missing entry from its asset path"
                .to_string(),
        );
    }
    let category = classify_identity_category(slot_name.as_deref(), None, asset.as_ref());
    MhpkgIdentitySelection {
        source: MhpkgIdentitySource::EditorLogMissingSelection,
        slot_name_inferred: slot_name.is_some(),
        slot_name,
        item_name: Some(missing.item_name.clone()),
        variation: Some(missing.variation.clone()),
        collection_item_index: None,
        look_object_path: Some(look_object_path),
        package_path,
        asset,
        principal_look_object_path: None,
        principal_package_path: None,
        principal_asset: None,
        category,
        bundle: None,
        resolved: false,
        warnings,
    }
}

fn find_collection_item_for_selection<'a>(
    collection: &'a InternalCollectionSpec,
    selection: &SlotSelection,
    selected_package_path: Option<&str>,
) -> Result<Option<&'a CollectionItem>, String> {
    let slot_name = selection
        .resolved_slot_name
        .as_deref()
        .unwrap_or(selection.slot_name.as_str());
    let display_name = selection.resolved_display_name.as_deref();
    let mut direct: Vec<&'a CollectionItem> = Vec::new();
    if let Some(selected_package_path) = selected_package_path {
        for item in &collection.items {
            let wardrobe_package = item
                .wardrobe_item
                .as_deref()
                .and_then(normalized_look_package_path);
            let principal_package = item
                .principal_asset
                .as_ref()
                .and_then(|asset| asset.path.as_deref())
                .and_then(normalized_look_package_path);
            let matches = wardrobe_package.as_deref() == Some(selected_package_path)
                || principal_package.as_deref() == Some(selected_package_path);
            if matches && !direct.iter().any(|seen| seen.index == item.index) {
                direct.push(item);
            }
        }
    }
    if direct.len() > 1 {
        direct.retain(|item| item.slot_name == slot_name);
        if let Some(display_name) = display_name {
            direct.retain(|item| item.display_name == display_name);
        }
    }
    if direct.len() == 1 {
        return Ok(Some(direct[0]));
    }
    if direct.len() > 1 {
        return Err(format!(
            "live selection for slot '{slot_name}' matches {} collection items by object path; refusing to choose one",
            direct.len()
        ));
    }
    if let Some(display_name) = display_name {
        let by_display: Vec<&'a CollectionItem> = collection
            .items
            .iter()
            .filter(|item| item.slot_name == slot_name && item.display_name == display_name)
            .collect();
        if by_display.len() == 1 {
            return Ok(Some(by_display[0]));
        }
        if by_display.len() > 1 {
            return Err(format!(
                "live selection for slot '{slot_name}' display name '{display_name}' matches {} collection items; refusing to choose one",
                by_display.len()
            ));
        }
    }
    Ok(None)
}

fn infer_log_slot_name(slot_names: &[String], asset_path: &str) -> Option<String> {
    let components: Vec<&str> = asset_path
        .split('/')
        .filter(|component| !component.is_empty())
        .collect();
    let mut matches: Vec<&String> = slot_names
        .iter()
        .filter(|slot| {
            components.iter().any(|component| {
                component.eq_ignore_ascii_case(slot.as_str())
                    || component
                        .replace('_', " ")
                        .eq_ignore_ascii_case(slot.as_str())
            })
        })
        .collect();
    matches.sort();
    matches.dedup();
    if matches.len() == 1 {
        Some(matches[0].clone())
    } else {
        None
    }
}

fn classify_identity_category(
    slot_name: Option<&str>,
    principal_asset: Option<&MhpkgIdentityAssetMatch>,
    selected_asset: Option<&MhpkgIdentityAssetMatch>,
) -> MhpkgIdentityCategory {
    for asset in [principal_asset, selected_asset].into_iter().flatten() {
        match asset.package_class.as_str() {
            META_HUMAN_CHARACTER_CLASS => return MhpkgIdentityCategory::Character,
            CHAOS_OUTFIT_CLASS | CHAOS_CLOTH_CLASS => return MhpkgIdentityCategory::Outfit,
            GROOM_ASSET_CLASS | GROOM_BINDING_CLASS => return MhpkgIdentityCategory::Groom,
            _ => {}
        }
    }
    match slot_name {
        Some("Character") => MhpkgIdentityCategory::Character,
        Some("Outfits" | "Top Garment" | "Bottom Garment") => MhpkgIdentityCategory::Outfit,
        Some("Hair" | "Beard" | "Mustache" | "Eyebrows" | "Eyelashes" | "Peachfuzz") => {
            MhpkgIdentityCategory::Groom
        }
        _ => MhpkgIdentityCategory::Other,
    }
}

fn build_dna_assets(
    assets: &[MhpkgUAssetRecord],
    inspection: &MhpkgInspection,
    warnings: &mut Vec<String>,
) -> Vec<MhpkgDnaAssetPlan> {
    let mut dna_assets = Vec::new();
    for asset in assets
        .iter()
        .filter(|asset| asset.package_class == DNA_CLASS)
    {
        let mut streams: Vec<_> = inspection
            .dna_streams
            .iter()
            .filter(|stream| stream.asset_path == asset.path)
            .collect();
        streams.sort_by_key(|stream| stream.offset);
        if streams.is_empty() {
            warnings.push(format!(
                "DNA asset '{}' has no validated DNA stream in inspection.dna_streams",
                asset.path
            ));
        } else if streams.len() > 1 {
            warnings.push(format!(
                "DNA asset '{}' has {} validated DNA streams; the plan records the first by offset",
                asset.path,
                streams.len()
            ));
        }
        let stream = streams.first().map(|stream| MhpkgDnaStreamPlan {
            offset: stream.offset,
            byte_len: stream.byte_len,
            version: stream.version,
            layer_count: stream.layers.len(),
        });
        let role = dna_role_for_path(&asset.path);
        if role == MhpkgDnaRole::Unknown {
            warnings.push(format!(
                "DNA asset '{}' could not be assigned a unique face or body role from its filename or path",
                asset.path
            ));
        }
        dna_assets.push(MhpkgDnaAssetPlan {
            role,
            asset: asset.clone(),
            stream,
        });
    }
    for stream in &inspection.dna_streams {
        if !assets
            .iter()
            .any(|asset| asset.package_class == DNA_CLASS && asset.path == stream.asset_path)
        {
            warnings.push(format!(
                "inspection.dna_streams references '{}' which is not a DNA-class UAsset record",
                stream.asset_path
            ));
        }
    }
    dna_assets
}

/// Filename markers win over directory markers; an ambiguous or absent marker
/// returns `Unknown` instead of guessing.
fn dna_role_for_path(path: &str) -> MhpkgDnaRole {
    let lower = path.to_ascii_lowercase();
    let file = lower.rsplit('/').next().unwrap_or(lower.as_str());
    let stem = file.strip_suffix(".uasset").unwrap_or(file);
    let filename_face = stem.contains("face");
    let filename_body = stem.contains("body");
    match (filename_face, filename_body) {
        (true, false) => return MhpkgDnaRole::Face,
        (false, true) => return MhpkgDnaRole::Body,
        (true, true) => return MhpkgDnaRole::Unknown,
        (false, false) => {}
    }
    let path_face = lower
        .split('/')
        .any(|part| part == "face" || part == "faces");
    let path_body = lower
        .split('/')
        .any(|part| part == "body" || part == "bodies");
    match (path_face, path_body) {
        (true, false) => MhpkgDnaRole::Face,
        (false, true) => MhpkgDnaRole::Body,
        _ => MhpkgDnaRole::Unknown,
    }
}

/// Returns `(group_name, group_prefix)` for `<...>/Fab/<name>/...`.
fn fab_group_of(path: &str) -> Option<(String, String)> {
    let mut components = path.split('/');
    let mut prefix_parts: Vec<&str> = Vec::new();
    while let Some(part) = components.next() {
        prefix_parts.push(part);
        if part == "Fab" {
            let name = components.next()?;
            if name.is_empty() {
                return None;
            }
            prefix_parts.push(name);
            return Some((name.to_string(), prefix_parts.join("/")));
        }
    }
    None
}

fn fab_group_kind(assets: &[MhpkgUAssetRecord]) -> MhpkgFabGroupKind {
    let has_groom = assets
        .iter()
        .any(|asset| asset.package_class == GROOM_ASSET_CLASS);
    let has_outfit = assets.iter().any(|asset| {
        asset.package_class == CHAOS_OUTFIT_CLASS || asset.package_class == CHAOS_CLOTH_CLASS
    });
    match (has_groom, has_outfit) {
        (true, true) => MhpkgFabGroupKind::GroomAndOutfit,
        (true, false) => MhpkgFabGroupKind::Groom,
        (false, true) => MhpkgFabGroupKind::Outfit,
        (false, false) => MhpkgFabGroupKind::Other,
    }
}

fn build_groom_bundle(
    fab_group: &str,
    fab_group_path: &str,
    assets: &[MhpkgUAssetRecord],
) -> MhpkgGroomBundle {
    let mut bundle = MhpkgGroomBundle {
        fab_group: fab_group.to_string(),
        fab_group_path: fab_group_path.to_string(),
        groom_assets: Vec::new(),
        groom_binding_assets: Vec::new(),
        skeletons: Vec::new(),
        skeletal_meshes: Vec::new(),
        physics_assets: Vec::new(),
        materials: Vec::new(),
        material_instances: Vec::new(),
        material_functions: Vec::new(),
        textures: Vec::new(),
        static_meshes: Vec::new(),
        dataflows: Vec::new(),
        other_assets: Vec::new(),
        warnings: Vec::new(),
    };
    for asset in assets {
        match asset.package_class.as_str() {
            GROOM_ASSET_CLASS => bundle.groom_assets.push(asset.clone()),
            GROOM_BINDING_CLASS => bundle.groom_binding_assets.push(asset.clone()),
            "Skeleton" => bundle.skeletons.push(asset.clone()),
            "SkeletalMesh" => bundle.skeletal_meshes.push(asset.clone()),
            "PhysicsAsset" => bundle.physics_assets.push(asset.clone()),
            "Material" => bundle.materials.push(asset.clone()),
            "MaterialInstanceConstant" => bundle.material_instances.push(asset.clone()),
            "MaterialFunction" => bundle.material_functions.push(asset.clone()),
            "Texture2D" => bundle.textures.push(asset.clone()),
            "StaticMesh" => bundle.static_meshes.push(asset.clone()),
            "Dataflow" => bundle.dataflows.push(asset.clone()),
            _ => bundle.other_assets.push(asset.clone()),
        }
    }
    bundle.warnings = groom_bundle_warnings(&bundle);
    bundle
}

fn build_outfit_bundle(
    fab_group: &str,
    fab_group_path: &str,
    assets: &[MhpkgUAssetRecord],
) -> MhpkgOutfitBundle {
    let mut bundle = MhpkgOutfitBundle {
        fab_group: fab_group.to_string(),
        fab_group_path: fab_group_path.to_string(),
        chaos_outfit_assets: Vec::new(),
        chaos_cloth_assets: Vec::new(),
        dataflows: Vec::new(),
        skeletal_meshes: Vec::new(),
        static_meshes: Vec::new(),
        skeletons: Vec::new(),
        physics_assets: Vec::new(),
        materials: Vec::new(),
        material_instances: Vec::new(),
        material_functions: Vec::new(),
        textures: Vec::new(),
        texture_arrays: Vec::new(),
        other_assets: Vec::new(),
        warnings: Vec::new(),
    };
    for asset in assets {
        match asset.package_class.as_str() {
            CHAOS_OUTFIT_CLASS => bundle.chaos_outfit_assets.push(asset.clone()),
            CHAOS_CLOTH_CLASS => bundle.chaos_cloth_assets.push(asset.clone()),
            "Dataflow" => bundle.dataflows.push(asset.clone()),
            "SkeletalMesh" => bundle.skeletal_meshes.push(asset.clone()),
            "StaticMesh" => bundle.static_meshes.push(asset.clone()),
            "Skeleton" => bundle.skeletons.push(asset.clone()),
            "PhysicsAsset" => bundle.physics_assets.push(asset.clone()),
            "Material" => bundle.materials.push(asset.clone()),
            "MaterialInstanceConstant" => bundle.material_instances.push(asset.clone()),
            "MaterialFunction" => bundle.material_functions.push(asset.clone()),
            "Texture2D" => bundle.textures.push(asset.clone()),
            "Texture2DArray" => bundle.texture_arrays.push(asset.clone()),
            _ => bundle.other_assets.push(asset.clone()),
        }
    }
    bundle.warnings = outfit_bundle_warnings(&bundle);
    bundle
}

fn groom_bundle_warnings(bundle: &MhpkgGroomBundle) -> Vec<String> {
    let mut warnings = Vec::new();
    let group = &bundle.fab_group;
    if bundle.groom_assets.len() != 1 {
        warnings.push(format!(
            "groom group '{group}' has {} GroomAsset packages; all are kept in one bundle and GroomAsset-to-binding pairing is unresolved",
            bundle.groom_assets.len()
        ));
    }
    if bundle.groom_binding_assets.len() != bundle.groom_assets.len() {
        warnings.push(format!(
            "groom group '{group}' has {} GroomAsset and {} GroomBindingAsset packages; binding pairing is unresolved",
            bundle.groom_assets.len(),
            bundle.groom_binding_assets.len()
        ));
    }
    if bundle.skeletons.is_empty() {
        warnings.push(format!("groom group '{group}' has no Skeleton package"));
    }
    if bundle.skeletal_meshes.is_empty() {
        warnings.push(format!("groom group '{group}' has no SkeletalMesh package"));
    }
    if bundle.physics_assets.is_empty() {
        warnings.push(format!("groom group '{group}' has no PhysicsAsset package"));
    }
    if bundle.textures.is_empty() {
        warnings.push(format!("groom group '{group}' has no Texture2D package"));
    }
    let dna_count = bundle
        .other_assets
        .iter()
        .filter(|asset| asset.package_class == DNA_CLASS)
        .count();
    if dna_count > 0 {
        warnings.push(format!(
            "groom group '{group}' also contains {dna_count} DNA package(s); character DNA is resolved separately and those assets remain in other_assets"
        ));
    }
    warnings
}

fn outfit_bundle_warnings(bundle: &MhpkgOutfitBundle) -> Vec<String> {
    let mut warnings = Vec::new();
    let group = &bundle.fab_group;
    if bundle.chaos_outfit_assets.len() != 1 {
        warnings.push(format!(
            "outfit group '{group}' has {} ChaosOutfitAsset packages; all are kept in one bundle",
            bundle.chaos_outfit_assets.len()
        ));
    }
    if bundle.chaos_cloth_assets.len() != 1 {
        warnings.push(format!(
            "outfit group '{group}' has {} ChaosClothAsset packages; all are kept in one bundle",
            bundle.chaos_cloth_assets.len()
        ));
    }
    if bundle.chaos_outfit_assets.len() != bundle.chaos_cloth_assets.len() {
        warnings.push(format!(
            "outfit group '{group}' has {} ChaosOutfitAsset and {} ChaosClothAsset packages; outfit-to-cloth pairing is unresolved",
            bundle.chaos_outfit_assets.len(),
            bundle.chaos_cloth_assets.len()
        ));
    }
    if bundle.dataflows.is_empty() {
        warnings.push(format!("outfit group '{group}' has no Dataflow package"));
    }
    if bundle.skeletal_meshes.is_empty() {
        warnings.push(format!(
            "outfit group '{group}' has no SkeletalMesh package"
        ));
    }
    if bundle.textures.is_empty() {
        warnings.push(format!("outfit group '{group}' has no Texture2D package"));
    }
    let dna_count = bundle
        .other_assets
        .iter()
        .filter(|asset| asset.package_class == DNA_CLASS)
        .count();
    if dna_count > 0 {
        warnings.push(format!(
            "outfit group '{group}' also contains {dna_count} DNA package(s); character DNA is resolved separately and those assets remain in other_assets"
        ));
    }
    warnings
}

fn classify_texture2d(
    path: &str,
    group_kinds: &BTreeMap<String, MhpkgFabGroupKind>,
) -> (MhpkgTextureRole, String) {
    let lower = path.to_ascii_lowercase();
    let file = lower.rsplit('/').next().unwrap_or(lower.as_str());
    let stem = file.strip_suffix(".uasset").unwrap_or(file);

    if lower.contains("/placeholders/") || stem.starts_with("t_flat_") {
        return (
            MhpkgTextureRole::Placeholder,
            "path contains '/Placeholders/' or filename starts with 'T_Flat_'".to_string(),
        );
    }
    if lower.starts_with("tex/") {
        return (
            MhpkgTextureRole::Skin,
            "asset is under the root 'Tex/' character texture directory".to_string(),
        );
    }
    if lower.contains("/lookdev_uhm/") {
        return (
            MhpkgTextureRole::Skin,
            "asset is under the Lookdev_UHM skin/lookdev texture tree".to_string(),
        );
    }
    if lower.contains("/body/baked/") {
        return (
            MhpkgTextureRole::Skin,
            "asset is under the Body/Baked skin texture tree".to_string(),
        );
    }
    if lower.contains("/common/optional/bodytextures/") {
        return (
            MhpkgTextureRole::Skin,
            "asset is under Common/Optional/BodyTextures".to_string(),
        );
    }
    if lower.contains("/metahumans/common/textures/") {
        return (
            MhpkgTextureRole::Skin,
            "asset is under the MetaHumans/Common/Textures character base texture tree".to_string(),
        );
    }
    if stem.starts_with("t_body_") || stem.starts_with("t_skin") || stem.contains("_skinmicro") {
        return (
            MhpkgTextureRole::Skin,
            "filename has a body/skin texture prefix".to_string(),
        );
    }
    if let Some((_, prefix)) = fab_group_of(path)
        && let Some(kind) = group_kinds.get(&prefix)
    {
        match kind {
            MhpkgFabGroupKind::Groom => {
                return (
                    MhpkgTextureRole::Groom,
                    "asset is in a class-backed groom Fab group".to_string(),
                );
            }
            MhpkgFabGroupKind::Outfit => {
                return (
                    MhpkgTextureRole::Outfit,
                    "asset is in a class-backed outfit Fab group".to_string(),
                );
            }
            MhpkgFabGroupKind::GroomAndOutfit => {
                return (
                    MhpkgTextureRole::Groom,
                    "asset is in a mixed groom/outfit Fab group; groom wins this fallback"
                        .to_string(),
                );
            }
            MhpkgFabGroupKind::Other => {}
        }
    }
    (
        MhpkgTextureRole::Unknown,
        "no skin/groom/outfit/placeholder path pattern or class-backed Fab group matched"
            .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mhpkg_look::LogDerivedMissingItemSelection;
    use std::collections::BTreeMap;

    const FACE_DNA: &str = "Pkg/Fab/OutfitA/MetaHumans/Common/Face/SKM_Face_DNA.uasset";
    const BODY_DNA: &str = "Pkg/Fab/OutfitA/MetaHumans/Body/SKM_Body_DNA.uasset";

    fn synthetic_inspection() -> MhpkgInspection {
        let assets: [(&str, &str); 25] = [
            ("Pkg.uasset", "MetaHumanCharacter"),
            ("Tex/head/Head.uasset", "Texture2D"),
            ("Pkg/Fab/GroomA/Hair.uasset", "GroomAsset"),
            ("Pkg/Fab/GroomA/GB_Hair.uasset", "GroomBindingAsset"),
            ("Pkg/Fab/GroomA/SK_Hair.uasset", "Skeleton"),
            ("Pkg/Fab/GroomA/SKM_Hair.uasset", "SkeletalMesh"),
            ("Pkg/Fab/GroomA/PA_Hair.uasset", "PhysicsAsset"),
            ("Pkg/Fab/GroomA/M_Hair.uasset", "Material"),
            ("Pkg/Fab/GroomA/T_Hair_Baked.uasset", "Texture2D"),
            ("Pkg/Fab/GroomA/SM_Card.uasset", "StaticMesh"),
            ("Pkg/Fab/GroomA/WI_Hair.uasset", "MetaHumanWardrobeItem"),
            ("Pkg/Fab/OutfitA/OA_Outfit.uasset", "ChaosOutfitAsset"),
            ("Pkg/Fab/OutfitA/CA_Outfit.uasset", "ChaosClothAsset"),
            ("Pkg/Fab/OutfitA/DF_Outfit.uasset", "Dataflow"),
            ("Pkg/Fab/OutfitA/SKM_Outfit.uasset", "SkeletalMesh"),
            ("Pkg/Fab/OutfitA/SK_Outfit.uasset", "Skeleton"),
            ("Pkg/Fab/OutfitA/PA_Outfit.uasset", "PhysicsAsset"),
            ("Pkg/Fab/OutfitA/T_Outfit_BaseColor.uasset", "Texture2D"),
            ("Pkg/Fab/OutfitA/T_Flat_Black.uasset", "Texture2D"),
            (FACE_DNA, "DNA"),
            (BODY_DNA, "DNA"),
            (
                "Pkg/Fab/OutfitA/MetaHumans/Common/Lookdev_UHM/Skin/Textures/T_Pores_N.uasset",
                "Texture2D",
            ),
            (
                "Pkg/Fab/OutfitA/MetaHumans/Alina/Body/Baked/T_Body_BC.uasset",
                "Texture2D",
            ),
            ("Pkg/Fab/Other/Thing.uasset", "StaticMesh"),
            ("Pkg/Fab/Other/Mystery.uasset", "Texture2D"),
        ];
        let streams = [(FACE_DNA, 100_usize, 50_usize), (BODY_DNA, 200, 60)];
        synthetic_from(&assets, &streams)
    }

    fn synthetic_from(
        assets: &[(&str, &str)],
        streams: &[(&str, usize, usize)],
    ) -> MhpkgInspection {
        let uassets: Vec<serde_json::Value> = assets
            .iter()
            .map(|(path, class)| {
                serde_json::json!({
                    "path": path,
                    "package_class": class,
                    "bytes": 10,
                    "header_bytes": 0
                })
            })
            .collect();
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for (_, class) in assets {
            *counts.entry(*class).or_insert(0) += 1;
        }
        let class_counts = serde_json::Map::from_iter(
            counts
                .iter()
                .map(|(class, count)| ((*class).to_string(), serde_json::json!(count))),
        );
        let dna_streams: Vec<serde_json::Value> = streams
            .iter()
            .map(|(asset_path, offset, byte_len)| {
                serde_json::json!({
                    "asset_path": asset_path,
                    "offset": offset,
                    "byte_len": byte_len,
                    "version": [2, 8],
                    "layers": [
                        {"tag": "desc", "version": [1, 1], "bytes": {"start": 0, "end": 4}}
                    ]
                })
            })
            .collect();
        let total_bytes = assets.len() as u64 * 10;
        serde_json::from_value(serde_json::json!({
            "name": "Synthetic",
            "asset_type": "Character",
            "object_path": "/Game/Synthetic/Synthetic.Synthetic",
            "engine_version": "5.8",
            "archive_entry_count": assets.len() + 2,
            "uasset_entry_count": assets.len(),
            "file_list_entry_count": 0,
            "archive_total_bytes": total_bytes + 100,
            "uasset_total_bytes": total_bytes,
            "manifest_total_size": total_bytes,
            "manifest_total_matches_uasset_sum": true,
            "file_list_matches_archive_uassets": true,
            "class_counts": class_counts,
            "uassets": uassets,
            "dna_streams": dna_streams,
            "manifest": {
                "name": "Synthetic",
                "assetType": "Character",
                "assetData": {"objectPath": "/Game/Synthetic/Synthetic.Synthetic"},
                "totalSize": total_bytes
            },
            "file_list": {"files": []}
        }))
        .expect("synthetic inspection JSON should deserialize")
    }

    fn synthetic_identity_collection() -> InternalCollectionSpec {
        serde_json::from_value(serde_json::json!({
            "name": "InternalCollection",
            "class": "MetaHumanCollection",
            "class_path": "/Script/MetaHumanCharacterPalette.MetaHumanCollection",
            "object_path": "/Game/Synthetic/Synthetic.Synthetic:InternalCollection",
            "is_built": false,
            "quality": "Production",
            "slot_names": ["Outfits", "Peachfuzz", "Eyebrows", "Eyelashes"],
            "items": [
                {
                    "index": 0,
                    "slot_name": "Outfits",
                    "variation": "None",
                    "display_name": "OA_Outfit",
                    "wardrobe_item": "/Game/Fab/OutfitA/OA_Outfit.OA_Outfit",
                    "principal_asset": {
                        "is_null": false,
                        "asset_name": "OA_Outfit",
                        "path": "/Game/Fab/OutfitA/OA_Outfit.OA_Outfit"
                    },
                    "unresolved": false
                },
                {
                    "index": 1,
                    "slot_name": "Peachfuzz",
                    "variation": "None",
                    "display_name": "GB_Hair",
                    "wardrobe_item": "/Game/Fab/GroomA/GB_Hair.GB_Hair",
                    "principal_asset": {
                        "is_null": false,
                        "asset_name": "GB_Hair",
                        "path": "/Game/Fab/GroomA/GB_Hair.GB_Hair"
                    },
                    "unresolved": false
                },
                {
                    "index": 2,
                    "slot_name": "Outfits",
                    "variation": "None",
                    "display_name": "Missing Outfit",
                    "wardrobe_item": null,
                    "principal_asset": null,
                    "unresolved": true
                }
            ],
            "log_derived_missing_item_selections": [
                {
                    "source": "editor_log",
                    "item_name": "WI_Eyebrows_M_Shaded",
                    "asset_path": "/MetaHumanCharacter/Optional/Grooms/Bindings/Eyebrows/WI_Eyebrows_M_Shaded.WI_Eyebrows_M_Shaded",
                    "variation": "None",
                    "instance_path": "/Game/Synthetic/Synthetic.Synthetic:InternalCollection.DefaultInstance",
                    "collection_path": "/Game/Synthetic/Synthetic.Synthetic:InternalCollection",
                    "message": "Removing slot selection with missing item from Instance ..."
                }
            ]
        }))
        .expect("synthetic identity collection should deserialize")
    }

    fn synthetic_slot_selection(
        slot_name: &str,
        reference_path: &str,
        display_name: &str,
    ) -> SlotSelection {
        serde_json::from_value(serde_json::json!({
            "slot_name": slot_name,
            "selected_item": {
                "variation": "None",
                "references_external_wardrobe_item": false,
                "is_null": false,
                "reference_path": reference_path,
                "reference_asset_name": null
            },
            "resolved_slot_name": slot_name,
            "resolved_display_name": display_name
        }))
        .expect("synthetic slot selection should deserialize")
    }

    #[test]
    fn look_object_paths_strip_object_and_subobject_suffixes() {
        assert_eq!(
            normalized_look_package_path("/Game/Fab/Top_-_101/vivi_tt101.vivi_tt101").as_deref(),
            Some("/Game/Fab/Top_-_101/vivi_tt101")
        );
        assert_eq!(
            normalized_look_package_path(
                "/Game/Tina/MC_Tina.MC_Tina:InternalCollection.MetaHumanWardrobeItem_934"
            )
            .as_deref(),
            Some("/Game/Tina/MC_Tina")
        );
        assert_eq!(
            normalized_look_package_path(
                "/MetaHumanCharacter/Optional/Grooms/Bindings/Eyebrows/WI_Eyebrows_M_Shaded.WI_Eyebrows_M_Shaded"
            )
            .as_deref(),
            Some("/MetaHumanCharacter/Optional/Grooms/Bindings/Eyebrows/WI_Eyebrows_M_Shaded")
        );
        assert_eq!(
            normalized_look_package_path("/Game/Fab/Top_-_101/WI_vivi_tt101").as_deref(),
            Some("/Game/Fab/Top_-_101/WI_vivi_tt101")
        );
        assert!(normalized_look_package_path("").is_none());
    }

    #[test]
    fn synthetic_identity_resolution_distinguishes_resolved_and_missing() {
        let plan = MhpkgCharacterPlan::from_inspection(&synthetic_inspection());
        let collection = synthetic_identity_collection();

        let outfit = resolve_live_selection(
            &plan,
            &collection,
            &synthetic_slot_selection(
                "Outfits",
                "/Game/Fab/OutfitA/OA_Outfit.OA_Outfit",
                "OA_Outfit",
            ),
        );
        assert!(outfit.resolved);
        assert_eq!(outfit.source, MhpkgIdentitySource::LiveSlotSelection);
        assert_eq!(outfit.collection_item_index, Some(0));
        assert_eq!(outfit.category, MhpkgIdentityCategory::Outfit);
        assert_eq!(
            outfit.package_path.as_deref(),
            Some("/Game/Fab/OutfitA/OA_Outfit")
        );
        assert_eq!(
            outfit.asset.as_ref().map(|asset| asset.path.as_str()),
            Some("Pkg/Fab/OutfitA/OA_Outfit.uasset")
        );
        assert_eq!(
            outfit
                .asset
                .as_ref()
                .map(|asset| asset.package_class.as_str()),
            Some("ChaosOutfitAsset")
        );
        assert_eq!(
            outfit
                .principal_asset
                .as_ref()
                .map(|asset| asset.path.as_str()),
            Some("Pkg/Fab/OutfitA/OA_Outfit.uasset")
        );
        let bundle = outfit.bundle.as_ref().expect("outfit bundle");
        assert_eq!(bundle.kind, MhpkgFabGroupKind::Outfit);
        assert_eq!(bundle.fab_group, "OutfitA");
        assert!(outfit.warnings.is_empty());

        let groom = resolve_live_selection(
            &plan,
            &collection,
            &synthetic_slot_selection("Peachfuzz", "/Game/Fab/GroomA/GB_Hair.GB_Hair", "GB_Hair"),
        );
        assert!(groom.resolved);
        assert_eq!(groom.collection_item_index, Some(1));
        assert_eq!(groom.category, MhpkgIdentityCategory::Groom);
        assert_eq!(
            groom
                .principal_asset
                .as_ref()
                .map(|asset| asset.package_class.as_str()),
            Some("GroomBindingAsset")
        );
        assert_eq!(
            groom
                .bundle
                .as_ref()
                .map(|bundle| bundle.fab_group.as_str()),
            Some("GroomA")
        );
        assert_eq!(
            groom.bundle.as_ref().map(|bundle| bundle.kind),
            Some(MhpkgFabGroupKind::Groom)
        );

        let unresolved = resolve_live_selection(
            &plan,
            &collection,
            &synthetic_slot_selection(
                "Outfits",
                "/Game/Fab/OutfitA/Missing_Outfit.Missing_Outfit",
                "Missing Outfit",
            ),
        );
        assert!(!unresolved.resolved);
        assert!(unresolved.asset.is_none());
        assert!(unresolved.principal_asset.is_none());
        assert_eq!(unresolved.collection_item_index, Some(2));
        assert_eq!(unresolved.category, MhpkgIdentityCategory::Outfit);
        assert!(unresolved.warnings.iter().any(|warning| {
            warning.contains("did not match a plan asset") || warning.contains("unresolved")
        }));

        let missing_entry: LogDerivedMissingItemSelection = serde_json::from_value(
            serde_json::json!({
                "source": "editor_log",
                "item_name": "WI_Eyebrows_M_Shaded",
                "asset_path": "/MetaHumanCharacter/Optional/Grooms/Bindings/Eyebrows/WI_Eyebrows_M_Shaded.WI_Eyebrows_M_Shaded",
                "variation": "None",
                "instance_path": "/Game/Synthetic/Synthetic.Synthetic:InternalCollection.DefaultInstance",
                "collection_path": "/Game/Synthetic/Synthetic.Synthetic:InternalCollection",
                "message": "Removing slot selection with missing item from Instance ..."
            }),
        )
        .expect("synthetic log-derived missing selection should deserialize");
        let log_missing = resolve_log_derived_missing(&plan, &collection, &missing_entry);
        assert_eq!(
            log_missing.source,
            MhpkgIdentitySource::EditorLogMissingSelection
        );
        assert!(!log_missing.resolved);
        assert!(log_missing.asset.is_none());
        assert!(log_missing.principal_asset.is_none());
        assert_eq!(log_missing.slot_name.as_deref(), Some("Eyebrows"));
        assert!(log_missing.slot_name_inferred);
        assert_eq!(
            log_missing.item_name.as_deref(),
            Some("WI_Eyebrows_M_Shaded")
        );
        assert_eq!(
            log_missing.package_path.as_deref(),
            Some("/MetaHumanCharacter/Optional/Grooms/Bindings/Eyebrows/WI_Eyebrows_M_Shaded")
        );
        assert!(
            log_missing
                .warnings
                .iter()
                .any(|warning| warning.contains("log-derived"))
        );
    }

    #[test]
    fn synthetic_plan_groups_class_backed_bundles_deterministically() {
        let plan = MhpkgCharacterPlan::from_inspection(&synthetic_inspection());

        assert_eq!(plan.uasset_count, 25);
        assert_eq!(plan.class_count, plan.class_counts.len());
        assert_eq!(plan.root_packages.len(), 1);
        assert_eq!(plan.root_packages[0].package_class, "MetaHumanCharacter");
        assert_eq!(plan.assets_outside_fab_groups, 2);

        assert_eq!(plan.grooms.len(), 1);
        assert_eq!(plan.outfits.len(), 1);
        assert_eq!(plan.dna_assets.len(), 2);
        assert_eq!(
            plan.face_dna.as_ref().map(|dna| dna.asset.path.as_str()),
            Some(FACE_DNA)
        );
        assert_eq!(
            plan.body_dna.as_ref().map(|dna| dna.asset.path.as_str()),
            Some(BODY_DNA)
        );
        let face_stream = plan
            .face_dna
            .as_ref()
            .and_then(|dna| dna.stream.as_ref())
            .expect("face stream");
        assert_eq!((face_stream.offset, face_stream.byte_len), (100, 50));
        let body_stream = plan
            .body_dna
            .as_ref()
            .and_then(|dna| dna.stream.as_ref())
            .expect("body stream");
        assert_eq!((body_stream.offset, body_stream.byte_len), (200, 60));

        let groups: Vec<(&str, MhpkgFabGroupKind, usize)> = plan
            .fab_groups
            .iter()
            .map(|group| (group.name.as_str(), group.kind, group.asset_count))
            .collect();
        assert_eq!(
            groups,
            vec![
                ("GroomA", MhpkgFabGroupKind::Groom, 9),
                ("Other", MhpkgFabGroupKind::Other, 2),
                ("OutfitA", MhpkgFabGroupKind::Outfit, 12),
            ]
        );

        let groom = &plan.grooms[0];
        assert_eq!(groom.groom_assets.len(), 1);
        assert_eq!(groom.groom_assets[0].package_class, "GroomAsset");
        assert_eq!(groom.groom_binding_assets.len(), 1);
        assert_eq!(groom.skeletons.len(), 1);
        assert_eq!(groom.skeletal_meshes.len(), 1);
        assert_eq!(groom.physics_assets.len(), 1);
        assert_eq!(groom.materials.len(), 1);
        assert_eq!(groom.textures.len(), 1);
        assert_eq!(groom.static_meshes.len(), 1);
        assert_eq!(groom.other_assets.len(), 1);
        assert!(groom.warnings.is_empty());

        let outfit = &plan.outfits[0];
        assert_eq!(outfit.chaos_outfit_assets.len(), 1);
        assert_eq!(outfit.chaos_cloth_assets.len(), 1);
        assert_eq!(outfit.dataflows.len(), 1);
        assert_eq!(outfit.skeletal_meshes.len(), 1);
        assert_eq!(outfit.skeletons.len(), 1);
        assert_eq!(outfit.physics_assets.len(), 1);
        assert_eq!(outfit.textures.len(), 4);
        assert_eq!(outfit.other_assets.len(), 2);
        assert!(
            outfit
                .warnings
                .iter()
                .any(|warning| warning.contains("2 DNA package(s)"))
        );
        assert!(
            plan.warnings
                .iter()
                .any(|warning| warning.contains("heuristic"))
        );
        assert!(
            plan.warnings
                .iter()
                .any(|warning| warning.contains("top-level Fab group 'Other'"))
        );

        let round_trip: MhpkgCharacterPlan =
            serde_json::from_str(&serde_json::to_string(&plan).expect("serialize plan"))
                .expect("deserialize plan");
        assert_eq!(round_trip, plan);
    }

    #[test]
    fn synthetic_texture_roles_use_path_patterns_and_group_kind() {
        let plan = MhpkgCharacterPlan::from_inspection(&synthetic_inspection());
        assert_eq!(plan.textures.len(), 7);
        assert_eq!(plan.texture_role_counts.total, 7);
        assert_eq!(plan.texture_role_counts.skin, 3);
        assert_eq!(plan.texture_role_counts.groom, 1);
        assert_eq!(plan.texture_role_counts.outfit, 1);
        assert_eq!(plan.texture_role_counts.placeholder, 1);
        assert_eq!(plan.texture_role_counts.unknown, 1);
        assert_eq!(
            plan.texture_role_count(MhpkgTextureRole::Skin),
            plan.texture_role_counts.skin
        );

        let role_of = |needle: &str| -> MhpkgTextureRole {
            plan.textures
                .iter()
                .find(|texture| texture.asset.path.contains(needle))
                .unwrap_or_else(|| panic!("missing texture {needle}"))
                .role
        };
        assert_eq!(role_of("Tex/head/Head"), MhpkgTextureRole::Skin);
        assert_eq!(role_of("Lookdev_UHM/Skin"), MhpkgTextureRole::Skin);
        assert_eq!(role_of("Body/Baked/T_Body_BC"), MhpkgTextureRole::Skin);
        assert_eq!(role_of("T_Hair_Baked"), MhpkgTextureRole::Groom);
        assert_eq!(role_of("T_Outfit_BaseColor"), MhpkgTextureRole::Outfit);
        assert_eq!(role_of("T_Flat_Black"), MhpkgTextureRole::Placeholder);
        assert_eq!(role_of("Other/Mystery"), MhpkgTextureRole::Unknown);
        assert!(
            plan.textures
                .iter()
                .find(|texture| texture.asset.path.contains("T_Flat_Black"))
                .expect("placeholder texture")
                .reason
                .contains("Placeholders")
        );
    }

    #[test]
    fn dna_role_prefers_filename_then_directory_and_reports_unknown() {
        let assets = [
            ("DNA_Face_Shared.uasset", "DNA"),
            ("Layers/Body/DNA_Shared.uasset", "DNA"),
            ("Layers/Misc/DNA_Shared.uasset", "DNA"),
        ];
        let streams = [
            ("DNA_Face_Shared.uasset", 10, 5),
            ("Layers/Body/DNA_Shared.uasset", 20, 6),
            ("Layers/Misc/DNA_Shared.uasset", 30, 7),
        ];
        let plan = MhpkgCharacterPlan::from_inspection(&synthetic_from(&assets, &streams));

        let roles: Vec<MhpkgDnaRole> = plan.dna_assets.iter().map(|dna| dna.role).collect();
        assert_eq!(
            roles,
            vec![
                MhpkgDnaRole::Face,
                MhpkgDnaRole::Body,
                MhpkgDnaRole::Unknown
            ]
        );
        assert_eq!(
            plan.face_dna
                .as_ref()
                .and_then(|dna| dna.stream.as_ref())
                .map(|stream| (stream.offset, stream.byte_len)),
            Some((10, 5))
        );
        assert_eq!(
            plan.body_dna
                .as_ref()
                .and_then(|dna| dna.stream.as_ref())
                .map(|stream| (stream.offset, stream.byte_len)),
            Some((20, 6))
        );
        assert!(plan.warnings.iter().any(|warning| {
            warning.contains("Misc")
                && warning.contains("could not be assigned a unique face or body role")
        }));
    }

    #[test]
    fn mc_tina_real_inspection_plan_if_present() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-inspection.json");
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                eprintln!(
                    "skipping real mhpkg_plan inspection test: {} is absent",
                    path.display()
                );
                return;
            }
            Err(error) => panic!("failed to read {}: {error}", path.display()),
        };
        let inspection: MhpkgInspection =
            serde_json::from_str(&text).expect("real inspection JSON should deserialize");
        let plan = MhpkgCharacterPlan::from_inspection(&inspection);

        assert_eq!(plan.uasset_count, 280);
        assert_eq!(plan.class_count, 22);
        assert_eq!(plan.class_counts.len(), 22);
        assert_eq!(plan.grooms.len(), 3);
        assert_eq!(plan.outfits.len(), 3);
        assert_eq!(plan.dna_assets.len(), 2);
        assert_eq!(
            plan.face_dna.as_ref().map(|dna| dna.role),
            Some(MhpkgDnaRole::Face)
        );
        assert_eq!(
            plan.body_dna.as_ref().map(|dna| dna.role),
            Some(MhpkgDnaRole::Body)
        );
        assert_eq!(plan.root_packages.len(), 1);
        assert_eq!(plan.root_packages[0].package_class, "MetaHumanCharacter");
        assert_eq!(plan.fab_groups.len(), 6);
        assert_eq!(plan.assets_outside_fab_groups, 5);

        let groups: BTreeMap<&str, (MhpkgFabGroupKind, usize)> = plan
            .fab_groups
            .iter()
            .map(|group| (group.name.as_str(), (group.kind, group.asset_count)))
            .collect();
        assert_eq!(
            groups["MetaHuman_Casual_Shorts_01"],
            (MhpkgFabGroupKind::Outfit, 110)
        );
        assert_eq!(
            groups["MetaHuman_Long_High_Ponytail_Groom"],
            (MhpkgFabGroupKind::Groom, 44)
        );
        assert_eq!(
            groups["MetaHuman_Updo_Dutch_Braid_Groom_00"],
            (MhpkgFabGroupKind::Groom, 43)
        );
        assert_eq!(
            groups["MetaOutfits_-_Casual_Wear_-_Male_Outfit"],
            (MhpkgFabGroupKind::Outfit, 30)
        );
        assert_eq!(
            groups["Ponytail_MessyWavy_Hair_-_MetaHuman_Groom_HairCard_00"],
            (MhpkgFabGroupKind::Groom, 23)
        );
        assert_eq!(groups["Top_-_101"], (MhpkgFabGroupKind::Outfit, 25));
        assert_eq!(
            plan.fab_groups
                .iter()
                .map(|group| group.asset_count)
                .sum::<usize>()
                + plan.assets_outside_fab_groups,
            plan.uasset_count
        );

        let face_stream = plan
            .face_dna
            .as_ref()
            .and_then(|dna| dna.stream.as_ref())
            .expect("face DNA stream");
        assert_eq!(face_stream.offset, 2_136);
        assert_eq!(face_stream.byte_len, 11_046_526);
        assert_eq!(face_stream.version, [2, 8]);
        assert_eq!(face_stream.layer_count, 11);
        let body_stream = plan
            .body_dna
            .as_ref()
            .and_then(|dna| dna.stream.as_ref())
            .expect("body DNA stream");
        assert_eq!(body_stream.offset, 2_238);
        assert_eq!(body_stream.byte_len, 4_563_067);
        assert_eq!(body_stream.version, [2, 8]);
        assert_eq!(body_stream.layer_count, 11);

        for groom in &plan.grooms {
            assert_eq!(groom.groom_assets.len(), 1, "{}", groom.fab_group);
            assert_eq!(groom.groom_binding_assets.len(), 1, "{}", groom.fab_group);
            assert_eq!(groom.skeletons.len(), 1, "{}", groom.fab_group);
            assert_eq!(groom.skeletal_meshes.len(), 1, "{}", groom.fab_group);
            assert_eq!(groom.physics_assets.len(), 1, "{}", groom.fab_group);
            assert!(
                groom
                    .groom_assets
                    .iter()
                    .all(|asset| asset.package_class == "GroomAsset")
            );
            assert!(
                groom
                    .groom_binding_assets
                    .iter()
                    .all(|asset| asset.package_class == "GroomBindingAsset")
            );
        }
        for outfit in &plan.outfits {
            assert_eq!(outfit.chaos_outfit_assets.len(), 1, "{}", outfit.fab_group);
            assert_eq!(outfit.chaos_cloth_assets.len(), 1, "{}", outfit.fab_group);
            // The shorts outfit group also owns the face/body outfit meshes,
            // so the related mesh count is not expected to be one.
            assert!(!outfit.skeletal_meshes.is_empty(), "{}", outfit.fab_group);
            assert!(
                outfit
                    .skeletal_meshes
                    .iter()
                    .all(|asset| asset.package_class == "SkeletalMesh")
            );
            assert!(
                outfit
                    .chaos_outfit_assets
                    .iter()
                    .all(|asset| asset.package_class == "ChaosOutfitAsset")
            );
            assert!(
                outfit
                    .chaos_cloth_assets
                    .iter()
                    .all(|asset| asset.package_class == "ChaosClothAsset")
            );
        }
        assert_eq!(
            plan.grooms
                .iter()
                .map(|bundle| bundle.textures.len())
                .sum::<usize>(),
            22
        );

        assert_eq!(plan.textures.len(), 97);
        assert_eq!(plan.texture_role_counts.total, 97);
        assert_eq!(plan.texture_role_counts.skin, 33);
        assert_eq!(plan.texture_role_counts.groom, 22);
        assert_eq!(plan.texture_role_counts.outfit, 32);
        assert_eq!(plan.texture_role_counts.placeholder, 10);
        assert_eq!(plan.texture_role_counts.unknown, 0);
        assert_eq!(
            plan.texture_role_counts.skin
                + plan.texture_role_counts.groom
                + plan.texture_role_counts.outfit
                + plan.texture_role_counts.placeholder
                + plan.texture_role_counts.unknown,
            plan.texture_role_counts.total
        );
        assert!(
            plan.textures
                .iter()
                .all(|texture| texture.asset.package_class == "Texture2D")
        );
        assert!(
            plan.textures
                .iter()
                .filter(|texture| texture.role == MhpkgTextureRole::Placeholder)
                .count()
                == 10
        );
        assert!(
            plan.warnings
                .iter()
                .any(|warning| warning.contains("heuristic"))
        );
    }

    #[test]
    fn mc_tina_identity_resolution_matches_real_look_if_present() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let inspection_path = root.join("port_mounts/persona-mc-tina-inspection.json");
        let look_path = root.join("port_mounts/persona-mc-tina-look.json");
        let (Ok(inspection_text), Ok(look_text)) = (
            std::fs::read_to_string(&inspection_path),
            std::fs::read_to_string(&look_path),
        ) else {
            eprintln!(
                "skipping real mhpkg identity test: {} or {} is absent",
                inspection_path.display(),
                look_path.display()
            );
            return;
        };
        let inspection: MhpkgInspection =
            serde_json::from_str(&inspection_text).expect("real inspection JSON");
        let look =
            crate::mhpkg_look::MhpkgLookSpec::from_json_str(&look_text).expect("real look JSON");
        let plan = MhpkgCharacterPlan::from_inspection(&inspection);
        let resolution = plan
            .resolve_identity(&look)
            .expect("real look internal_collection resolves");

        assert_eq!(resolution.live_selections.len(), 4);
        assert_eq!(resolution.log_derived_missing.len(), 2);
        assert_eq!(resolution.resolved_live_selection_count(), 4);
        assert_eq!(resolution.unresolved().count(), 2);
        assert_eq!(resolution.unselected_slot_names.len(), 8);
        assert_eq!(resolution.slot_names.len(), 11);
        assert_eq!(resolution.collection_item_count, 16);
        assert_eq!(resolution.resolved_collection_item_count, 7);
        assert_eq!(resolution.unresolved_collection_items.len(), 9);
        assert_eq!(
            resolution.collection_object_path,
            "/Game/Tina/MC_Tina.MC_Tina:InternalCollection"
        );
        assert_eq!(
            resolution.default_instance_object_path,
            "/Game/Tina/MC_Tina.MC_Tina:InternalCollection.DefaultInstance"
        );

        let slots: Vec<&str> = resolution
            .live_selections
            .iter()
            .filter_map(|selection| selection.slot_name.as_deref())
            .collect();
        assert_eq!(slots, ["Outfits", "Peachfuzz", "Outfits", "Character"]);
        let names: Vec<Option<&str>> = resolution
            .live_selections
            .iter()
            .map(|selection| selection.item_name.as_deref())
            .collect();
        assert_eq!(
            names,
            [
                Some("vivi_tt101"),
                Some("GB_Hair_F_Ponytail_MessyWavy_01"),
                Some("OA_ARCJ_SHORTS"),
                Some("MC_Tina"),
            ]
        );
        assert!(resolution.live_selections.iter().all(|selection| {
            selection.source == MhpkgIdentitySource::LiveSlotSelection
                && selection.resolved
                && !selection.slot_name_inferred
                && selection.warnings.is_empty()
        }));

        let vivi = &resolution.live_selections[0];
        assert_eq!(vivi.collection_item_index, Some(10));
        assert_eq!(vivi.category, MhpkgIdentityCategory::Outfit);
        assert_eq!(
            vivi.package_path.as_deref(),
            Some("/Game/Fab/Top_-_101/WI_vivi_tt101")
        );
        let vivi_item = vivi.asset.as_ref().expect("vivi wardrobe item match");
        assert_eq!(vivi_item.path, "MC_Tina/Fab/Top_-_101/WI_vivi_tt101.uasset");
        assert_eq!(vivi_item.package_class, "MetaHumanWardrobeItem");
        assert_eq!(
            vivi.principal_package_path.as_deref(),
            Some("/Game/Fab/Top_-_101/vivi_tt101")
        );
        let vivi_principal = vivi.principal_asset.as_ref().expect("vivi outfit match");
        assert_eq!(
            vivi_principal.path,
            "MC_Tina/Fab/Top_-_101/vivi_tt101.uasset"
        );
        assert_eq!(vivi_principal.package_class, "ChaosOutfitAsset");
        let vivi_bundle = vivi.bundle.as_ref().expect("vivi outfit bundle");
        assert_eq!(vivi_bundle.kind, MhpkgFabGroupKind::Outfit);
        assert_eq!(vivi_bundle.fab_group, "Top_-_101");

        let groom = &resolution.live_selections[1];
        assert_eq!(groom.collection_item_index, Some(15));
        assert_eq!(groom.category, MhpkgIdentityCategory::Groom);
        assert_eq!(
            groom.package_path.as_deref(),
            Some(
                "/Game/Fab/Ponytail_MessyWavy_Hair_-_MetaHuman_Groom_HairCard_00/WI_Hair_F_Ponytail_MessyWavy_01"
            )
        );
        assert_eq!(
            groom.asset.as_ref().map(|asset| asset.path.as_str()),
            Some(
                "MC_Tina/Fab/Ponytail_MessyWavy_Hair_-_MetaHuman_Groom_HairCard_00/WI_Hair_F_Ponytail_MessyWavy_01.uasset"
            )
        );
        assert_eq!(
            groom
                .asset
                .as_ref()
                .map(|asset| asset.package_class.as_str()),
            Some("MetaHumanWardrobeItem")
        );
        let groom_principal = groom.principal_asset.as_ref().expect("groom binding match");
        assert_eq!(
            groom_principal.path,
            "MC_Tina/Fab/Ponytail_MessyWavy_Hair_-_MetaHuman_Groom_HairCard_00/GB_Hair_F_Ponytail_MessyWavy_01.uasset"
        );
        assert_eq!(groom_principal.package_class, "GroomBindingAsset");
        assert_eq!(
            groom.principal_package_path.as_deref(),
            Some(
                "/Game/Fab/Ponytail_MessyWavy_Hair_-_MetaHuman_Groom_HairCard_00/GB_Hair_F_Ponytail_MessyWavy_01"
            )
        );
        let groom_bundle = groom.bundle.as_ref().expect("groom bundle");
        assert_eq!(groom_bundle.kind, MhpkgFabGroupKind::Groom);
        assert_eq!(
            groom_bundle.fab_group,
            "Ponytail_MessyWavy_Hair_-_MetaHuman_Groom_HairCard_00"
        );

        let shorts = &resolution.live_selections[2];
        assert_eq!(shorts.collection_item_index, Some(11));
        assert_eq!(shorts.category, MhpkgIdentityCategory::Outfit);
        assert_eq!(
            shorts
                .principal_asset
                .as_ref()
                .map(|asset| asset.path.as_str()),
            Some("MC_Tina/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS.uasset")
        );
        assert_eq!(
            shorts
                .principal_asset
                .as_ref()
                .map(|asset| asset.package_class.as_str()),
            Some("ChaosOutfitAsset")
        );
        assert_eq!(
            shorts
                .bundle
                .as_ref()
                .map(|bundle| bundle.fab_group.as_str()),
            Some("MetaHuman_Casual_Shorts_01")
        );

        let character = &resolution.live_selections[3];
        assert_eq!(character.collection_item_index, Some(0));
        assert_eq!(character.category, MhpkgIdentityCategory::Character);
        assert_eq!(
            character.package_path.as_deref(),
            Some("/Game/Tina/MC_Tina")
        );
        assert_eq!(
            character.asset.as_ref().map(|asset| asset.path.as_str()),
            Some("MC_Tina.uasset")
        );
        assert_eq!(
            character
                .asset
                .as_ref()
                .map(|asset| asset.package_class.as_str()),
            Some("MetaHumanCharacter")
        );
        assert_eq!(
            character
                .principal_asset
                .as_ref()
                .map(|asset| asset.path.as_str()),
            Some("MC_Tina.uasset")
        );
        assert!(character.bundle.is_none());
        assert_eq!(
            resolution
                .resolved_character()
                .and_then(|selection| selection.asset.as_ref())
                .map(|asset| asset.path.as_str()),
            Some("MC_Tina.uasset")
        );

        let outfits: Vec<&MhpkgIdentitySelection> = resolution.resolved_outfits().collect();
        assert_eq!(outfits.len(), 2);
        assert_eq!(
            outfits
                .iter()
                .map(|selection| selection.item_name.as_deref())
                .collect::<Vec<_>>(),
            [Some("vivi_tt101"), Some("OA_ARCJ_SHORTS")]
        );
        let grooms: Vec<&MhpkgIdentitySelection> = resolution.resolved_grooms().collect();
        assert_eq!(grooms.len(), 1);
        assert_eq!(
            grooms[0].item_name.as_deref(),
            Some("GB_Hair_F_Ponytail_MessyWavy_01")
        );

        for (index, (item_name, slot_name)) in [
            ("WI_Eyebrows_M_Shaded", "Eyebrows"),
            ("WI_Eyelashes_L_Curl", "Eyelashes"),
        ]
        .into_iter()
        .enumerate()
        {
            let missing = &resolution.log_derived_missing[index];
            assert_eq!(
                missing.source,
                MhpkgIdentitySource::EditorLogMissingSelection
            );
            assert!(!missing.resolved);
            assert!(missing.slot_name_inferred);
            assert_eq!(missing.slot_name.as_deref(), Some(slot_name));
            assert_eq!(missing.item_name.as_deref(), Some(item_name));
            assert!(missing.asset.is_none());
            assert!(missing.principal_asset.is_none());
            assert!(
                missing
                    .warnings
                    .iter()
                    .any(|warning| warning.contains("log-derived"))
            );
        }
        assert_eq!(
            resolution.log_derived_missing[0]
                .look_object_path
                .as_deref(),
            Some(
                "/MetaHumanCharacter/Optional/Grooms/Bindings/Eyebrows/WI_Eyebrows_M_Shaded.WI_Eyebrows_M_Shaded"
            )
        );
        assert_eq!(
            resolution.log_derived_missing[0].package_path.as_deref(),
            Some("/MetaHumanCharacter/Optional/Grooms/Bindings/Eyebrows/WI_Eyebrows_M_Shaded")
        );
        assert_eq!(
            resolution.log_derived_missing[1]
                .look_object_path
                .as_deref(),
            Some(
                "/MetaHumanCharacter/Optional/Grooms/Bindings/Eyelashes/WI_Eyelashes_L_Curl.WI_Eyelashes_L_Curl"
            )
        );
        assert!(
            resolution
                .log_derived_missing
                .iter()
                .all(|selection| selection.source
                    == MhpkgIdentitySource::EditorLogMissingSelection
                    && !selection.resolved)
        );

        let direct = resolution
            .direct_object_references
            .as_ref()
            .expect("direct object references are copied");
        assert!(direct.head.is_none());
        assert!(direct.body.is_none());
        assert!(direct.face.is_none());
        assert_eq!(direct.lookup_errors.len(), 3);
        assert!(
            resolution
                .warnings
                .iter()
                .any(|warning| warning.contains("direct head/body/face object references"))
        );
    }
}
