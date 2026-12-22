// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::sync::Mutex;

use bevy_math::{Mat4, Vec3};
use foreplay_persona::HairVolumeVoxelGrid;
use foreplay_persona::PersonaLodTier;
use foreplay_persona::authored_groom::{
    AUTHORED_GROOM_ALL_CURVES, AuthoredGroom, AuthoredGroomLook,
};
use foreplay_persona::contact_correction::ContactCorrectionReceipt;
use foreplay_render::{HardwareDrawItem3D, unified_pipeline::UnifiedAuthoredGroomDraw};

use super::glb::Scalp;

/// Round 9/10 Player capture budget (8000 of 68,005). Only used when
/// `FOREPLAY_PLAYER_AUTHORED_GROOM_LEGACY` is set; the default is the shared
/// `AUTHORED_GROOM_ALL_CURVES` budget.
const PLAYER_LEGACY_GROOM_CURVES: usize = 8_000;

/// True when `FOREPLAY_PLAYER_AUTHORED_GROOM_LEGACY` asks for the old Player
/// capture: 8,000 curves and the Round 9/10 look (`AuthoredGroomLook::LEGACY`).
fn player_env_flag(name: &str) -> bool {
    std::env::var_os(name)
        .is_some_and(|value| !matches!(value.to_str(), Some("0") | Some("false") | Some("")))
}

fn player_authored_groom_legacy() -> bool {
    player_env_flag("FOREPLAY_PLAYER_AUTHORED_GROOM_LEGACY")
}

fn player_authored_groom_round12() -> bool {
    player_env_flag("FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND12")
}

fn player_authored_groom_round14() -> bool {
    player_env_flag("FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND14")
}

/// Round-19 opt-in H06: `FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW=1` builds
/// the 32³ volume and enables the calibrated MessyWavy fill (3.0, chroma 1.0).
/// `FOREPLAY_PERSONA_HAIR_LOOK="specular_scale=0.6,roughness_longitudinal=0.3"`
/// overrides look fields for look-development captures.
fn look_with_env_overrides(mut look: AuthoredGroomLook) -> AuthoredGroomLook {
    let Ok(spec) = std::env::var("FOREPLAY_PERSONA_HAIR_LOOK") else {
        return look;
    };
    for pair in spec.split(',') {
        let Some((key, value)) = pair.split_once('=') else {
            continue;
        };
        let Ok(value) = value.trim().parse::<f32>() else {
            continue;
        };
        match key.trim() {
            "melanin" => look.melanin = value,
            "pheomelanin_redness" => look.pheomelanin_redness = value,
            "roughness_longitudinal" => look.roughness_longitudinal = value,
            "roughness_azimuthal" => look.roughness_azimuthal = value,
            "cuticle_tilt_rad" => look.cuticle_tilt_rad = value,
            "ior" => look.ior = value,
            "backlit" => look.backlit = value,
            "specular_scale" => look.specular_scale = value,
            "dual_scatter_scale" => look.dual_scatter_scale = value,
            other => eprintln!("FOREPLAY_PERSONA_HAIR_LOOK: unknown field {other}"),
        }
    }
    look
}

/// Hair self-shadowing is on by default (without it the groom reads as a
/// flat film); `FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW=0` turns it off.
fn player_authored_groom_self_shadow() -> bool {
    std::env::var("FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW")
        .map_or(true, |value| !matches!(value.as_str(), "0" | "false"))
}

/// Shared authored-groom defaults for the Player: every curve and
/// `AuthoredGroomLook::THICK` (`FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND15=1`
/// gives the Round-15 look back). `round14 = true` reproduces the
/// Round-14 default look; `round12 = true` the Round-12 default;
/// `legacy = true` the old Player capture (8,000 curves +
/// `AuthoredGroomLook::PLAYER_LEGACY`).
fn player_groom_defaults(
    legacy: bool,
    round12: bool,
    round14: bool,
    curve_count: usize,
) -> (usize, AuthoredGroomLook) {
    if legacy {
        (
            PLAYER_LEGACY_GROOM_CURVES.min(curve_count),
            AuthoredGroomLook::PLAYER_LEGACY,
        )
    } else if round12 {
        (
            curve_count.min(AUTHORED_GROOM_ALL_CURVES),
            AuthoredGroomLook::ROUND12,
        )
    } else if round14 {
        (
            curve_count.min(AUTHORED_GROOM_ALL_CURVES),
            AuthoredGroomLook::ROUND14,
        )
    } else {
        (
            curve_count.min(AUTHORED_GROOM_ALL_CURVES),
            if player_env_flag("FOREPLAY_PLAYER_AUTHORED_GROOM_ROUND15") {
                AuthoredGroomLook::ROUND15
            } else {
                AuthoredGroomLook::THICK
            },
        )
    }
}

#[derive(Debug)]
pub(super) struct PortableGroom {
    source: AuthoredGroom,
    pub(super) scalp: Scalp,
    /// Strand indices (full-curve order) on the groom's edge, for hairline fuzz.
    hairline_edges: Vec<(usize, Vec3)>,
    /// Brows and lashes grown on the head (the source has none).
    face_hair: super::face_hair::FaceHair,
    cached: Mutex<Option<PreparedGroom>>,
    /// Effective authored-groom curve budget for the current LOD tier
    /// (68,005 for Tina at HeroLod0 by default; 8,000 under the legacy env
    /// flag).
    strand_budget: usize,
    /// HeroLod0 base budget selected by the existing Player defaults/env
    /// flags. Lower LOD tiers reduce this, never raise it.
    full_strand_budget: usize,
    /// Current LOD tier (drives the budget below).
    lod_tier: PersonaLodTier,
    /// Per-tier curve budgets `[Hero, Near, Crowd, Impostor]`. Defaults to
    /// `[full, full/2, full/4, full/16]`; the G7-2 capture harness can set the
    /// predeclared conservative ladder through `set_lod_budget_ladder`.
    lod_budgets: [usize; 4],
    /// Persisted G5-4 contact-correction receipt (from the document's
    /// GroomReceipt) applied to the sampled strands before the world transform.
    contact_correction: Option<ContactCorrectionReceipt>,
    /// Rest-pose hair-on-head contact offsets for every source curve. When
    /// present it replaces the receipt's sampled hair/root offsets.
    hair_contact: super::hair_contact::HairContact,
    /// Extra full-length strands at the hairline, parting and front.
    hair_fill: super::hair_fill::HairFill,
    /// Rest-pose roots of every curve and extra strand, for the scalp paint.
    rest_roots: Vec<Vec3>,
    /// (hair point offsets, root offsets) applied by the last prepared draw.
    contact_correction_applied: Mutex<Option<(usize, usize)>>,
    /// Budget of the last emitted contact-correction log line.
    contact_correction_logged_budget: Mutex<Option<usize>>,
    /// Shared authored-groom look fed into the unified hero-strand pass.
    look: AuthoredGroomLook,
    /// Round-19 opt-in H06: build/upload the 32³ self-shadow voxel grid.
    self_shadow: bool,
}

#[derive(Debug)]
struct PreparedGroom {
    scalp: Vec<Vec3>,
    transform: Mat4,
    draw: UnifiedAuthoredGroomDraw,
}

impl PortableGroom {
    pub(super) fn new(
        source: AuthoredGroom,
        scalp: Scalp,
        head: &HardwareDrawItem3D,
        eye_edges: &[&HardwareDrawItem3D],
    ) -> Result<Self, String> {
        let positions = source_positions(head, scalp);
        let eye_edge: Vec<Vec3> = eye_edges
            .iter()
            .flat_map(|item| source_positions(item, scalp))
            .collect();
        let faces: Vec<[u32; 3]> = head
            .indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let face_hair = super::face_hair::FaceHair::new(&positions, &faces, &eye_edge);
        let mut rest = source
            .strands_at_pose(&positions, AUTHORED_GROOM_ALL_CURVES)
            .map_err(|error| error.to_string())?;
        let skin = super::hair_contact::enabled()
            .then(|| super::hair_contact::Skin::new(&positions, &faces))
            .flatten();
        let hair_contact = skin.as_ref().map_or_else(Default::default, |skin| {
            super::hair_contact::HairContact::solve(&rest, skin)
        });
        hair_contact.apply(&mut rest, source.curve_count());
        let hair_fill = if super::hair_fill::enabled() {
            super::hair_fill::HairFill::new(&rest, |strand| {
                if let Some(skin) = &skin {
                    super::hair_contact::settle(skin, strand);
                }
            })
        } else {
            Default::default()
        };
        let copies = hair_fill.grow(&rest, source.curve_count());
        rest.extend(copies);
        let rest_roots: Vec<Vec3> = rest.iter().map(|strand| strand.root_pos).collect();
        let hairline_edges = super::hairline_fuzz::edge_strands(&rest_roots);
        let (strand_budget, look) = player_groom_defaults(
            player_authored_groom_legacy(),
            player_authored_groom_round12(),
            player_authored_groom_round14(),
            source.curve_count(),
        );
        let lod_budgets = [
            strand_budget,
            strand_budget / 2,
            strand_budget / 4,
            strand_budget / 16,
        ];
        Ok(Self {
            source,
            scalp,
            hairline_edges,
            face_hair,
            cached: Mutex::new(None),
            strand_budget,
            full_strand_budget: strand_budget,
            lod_tier: PersonaLodTier::HeroLod0,
            lod_budgets,
            contact_correction: None,
            hair_contact,
            hair_fill,
            rest_roots,
            contact_correction_applied: Mutex::new(None),
            contact_correction_logged_budget: Mutex::new(None),
            look: look_with_env_overrides(look),
            self_shadow: player_authored_groom_self_shadow(),
        })
    }

    pub(super) fn scalp(&self) -> Scalp {
        self.scalp
    }

    /// Paint the hair-coloured scalp underlay into the head draw's albedo.
    pub(super) fn paint_scalp_underlay(
        &self,
        head: &mut super::PersonaDraw,
    ) -> Option<super::scalp_underlay::UnderlayReport> {
        super::scalp_underlay::apply(head, self.scalp, &self.rest_roots, &self.look)
    }

    /// Attach a persisted G5-4 contact-correction receipt to the authored-groom
    /// draw. It is applied to the sampled strands with
    /// `ContactCorrectionReceipt::apply_to_sampled_strands` (receipt sampled-1000
    /// basis → the current tier's rendered budget) on every prepared draw.
    pub(super) fn set_contact_correction(&mut self, receipt: Option<&ContactCorrectionReceipt>) {
        self.contact_correction = receipt.cloned();
        if let Ok(mut applied) = self.contact_correction_applied.lock() {
            *applied = None;
        }
        if let Ok(mut logged) = self.contact_correction_logged_budget.lock() {
            *logged = None;
        }
        if let Ok(mut cached) = self.cached.lock() {
            *cached = None;
        }
    }

    /// Counts from the last prepared draw, when a contact-correction receipt is
    /// attached: `(hair point offsets applied, root offsets applied)`.
    pub(super) fn contact_correction_applied(&self) -> Option<(usize, usize)> {
        self.contact_correction_applied
            .lock()
            .ok()
            .and_then(|applied| *applied)
    }

    /// Replace the per-tier groom curve ladder `[Hero, Near, Crowd, Impostor]`.
    /// Must be monotonic non-increasing and cannot exceed the HeroLod0 budget
    /// selected at construction. Applies the current tier immediately.
    pub(super) fn set_lod_budget_ladder(&mut self, ladder: [usize; 4]) -> Result<(), String> {
        if ladder
            .iter()
            .any(|&budget| budget > self.full_strand_budget)
        {
            return Err(format!(
                "groom LOD budget ladder {ladder:?} exceeds the full budget {}",
                self.full_strand_budget
            ));
        }
        if ladder.windows(2).any(|pair| pair[0] < pair[1]) {
            return Err(format!(
                "groom LOD budget ladder {ladder:?} must be non-increasing Hero..Impostor"
            ));
        }
        self.lod_budgets = ladder;
        self.apply_current_lod_budget();
        Ok(())
    }

    fn apply_current_lod_budget(&mut self) {
        let budget = self.lod_budgets[lod_tier_index(self.lod_tier)];
        if budget == self.strand_budget {
            return;
        }
        self.strand_budget = budget;
        if let Ok(mut cached) = self.cached.lock() {
            *cached = None;
        }
    }

    /// Lower the authored-groom draw budget for a Persona LOD tier.
    ///
    /// HeroLod0 keeps the configured full budget; NearLod1 uses half,
    /// CrowdLod2 a quarter, and ImpostorLod3 a sixteenth (G7-2 contract v2);
    /// kept strands are widened by `lod_coverage_width_scale`. `strands_at_pose` samples the stored curve order
    /// evenly across the full packet, keeping scalp distribution. The cached
    /// posed draw is invalidated so the next draw uses the new budget.
    pub(super) fn set_lod_tier(&mut self, tier: PersonaLodTier) {
        self.lod_tier = tier;
        self.apply_current_lod_budget();
    }

    pub(super) fn counts(&self) -> (usize, usize) {
        (self.source.curve_count(), self.source.root_count())
    }

    /// Effective number of authored curves sent to the hero-strand pass.
    pub(super) fn rendered_curve_budget(&self) -> usize {
        self.strand_budget
    }

    pub(super) fn draw(
        &self,
        head: &HardwareDrawItem3D,
    ) -> Result<UnifiedAuthoredGroomDraw, String> {
        let positions = source_positions(head, self.scalp);
        let transform = head.model_matrix;
        let mut cached = self
            .cached
            .lock()
            .map_err(|_| "Authored groom cache unavailable")?;
        if let Some(previous) = cached.as_ref()
            && previous.transform == transform
            && previous.scalp == positions
        {
            return Ok(previous.draw.clone());
        }

        let radial_scale = transform.determinant().abs().cbrt() / self.scalp.height;
        if !radial_scale.is_finite() || radial_scale <= 0.0 {
            return Err("Authored groom needs a finite, nonzero world scale".into());
        }
        let mut strands = self
            .source
            .strands_at_pose(&positions, self.strand_budget)
            .map_err(|error| error.to_string())?;
        if !self.hair_contact.is_empty() {
            let applied = self
                .hair_contact
                .apply(&mut strands, self.source.curve_count());
            if self.contact_correction.is_some()
                && let Ok(mut slot) = self.contact_correction_applied.lock()
            {
                *slot = Some(applied);
            }
        } else if let Some(contact_correction) = &self.contact_correction {
            let (hair_applied, roots_applied) = contact_correction
                .apply_to_sampled_strands(&mut strands, self.source.curve_count())
                .map_err(|error| error.to_string())?;
            if let Ok(mut applied) = self.contact_correction_applied.lock() {
                *applied = Some((hair_applied, roots_applied));
            }
            if let Ok(mut logged) = self.contact_correction_logged_budget.lock()
                && *logged != Some(self.strand_budget)
            {
                eprintln!(
                    "G5-4 contact correction · applied {hair_applied} hair point offsets + {roots_applied} root offsets to {} rendered strands (budget {}, receipt sampled-1000 basis)",
                    strands.len(),
                    self.strand_budget
                );
                *logged = Some(self.strand_budget);
            }
        }
        let sampled = strands.len();
        let copies = self.hair_fill.grow(&strands, self.source.curve_count());
        strands.extend(copies);
        let filled = strands.len();
        // Hairline fuzz on the Hero tier, where the strand order matches the rest pose.
        if self.strand_budget >= self.source.curve_count() && super::hairline_fuzz::enabled() {
            let parents: Vec<_> = self
                .hairline_edges
                .iter()
                .filter_map(|&(index, away)| strands.get(index).map(|strand| (strand, away)))
                .collect();
            let fuzz = super::hairline_fuzz::grow(&parents, 0x4a1f_11e5);
            strands.extend(fuzz);
        }
        // Close up, round the bends of the front and crown hair.
        if self.strand_budget >= self.source.curve_count() {
            for (index, strand) in strands[..filled].iter_mut().enumerate() {
                if index >= sampled || self.hair_fill.covers(index) {
                    *strand = super::hair_fill::rounded(strand);
                }
            }
        }
        // Brows and lashes on every tier but the far impostor.
        if self.lod_tier != PersonaLodTier::ImpostorLod3 && super::face_hair::enabled() {
            strands.extend(self.face_hair.strands(&positions));
        }
        let world = |point: Vec3| {
            transform.transform_point3((point - self.scalp.center) / self.scalp.height)
        };
        // FOREPLAY_PERSONA_HAIR_WIDTH_COMP=0 turns the LOD width compensation
        // off (only for before/after comparisons).
        let coverage_scale =
            if std::env::var("FOREPLAY_PERSONA_HAIR_WIDTH_COMP").as_deref() == Ok("0") {
                1.0
            } else {
                lod_coverage_width_scale(self.full_strand_budget, self.strand_budget)
            };
        for strand in &mut strands {
            strand.root_pos = world(strand.root_pos);
            strand.root_normal = transform
                .transform_vector3(strand.root_normal)
                .normalize_or_zero();
            for point in &mut strand.control_points {
                *point = world(*point);
            }
            for radius in &mut strand.widths {
                *radius *= radial_scale * coverage_scale;
            }
        }
        normalize_strand_tints(&mut strands);
        self.look.tint_strands(&mut strands);
        // The radius clamp scales too, or widened LOD strands would be cut
        // back to the Hero maximum radius.
        let vertex_tints = root_to_tip_enabled().then(|| root_to_tip_tints(&strands));
        let mut draw = UnifiedAuthoredGroomDraw::from_world_strands_with_look_and_vertex_tints(
            &strands,
            vertex_tints.as_deref(),
            radial_scale * coverage_scale,
            self.look,
        );
        if self.self_shadow {
            // Round 19/20: same 32³ density grid the Studio hero pass builds;
            // fill/chroma come from the source-tint saturation rule.
            let grid = HairVolumeVoxelGrid::from_strands(&strands, [32, 32, 32], 0.016, 2.0, 0.0);
            let mean_tint = strands
                .iter()
                .fold(Vec3::ZERO, |acc, strand| acc + strand.tint)
                / strands.len().max(1) as f32;
            let (mut fill, mut chroma) =
                foreplay_persona::authored_groom::h06_shadow_normalization(mean_tint);
            // Round-21 Player calibration: the Studio rule's chroma retention
            // (1/r) made Player bun chroma regress (flatter Player lighting).
            // Player uses sqrt(1/r) instead (wavy chroma=1 is unaffected);
            // fill stays 3*r^0.75. High/Low Bun → c≈0.565.
            chroma = chroma.sqrt();
            // 2026-12-22 close-ups: the Studio fill (~1.5-3) re-lit the
            // shadowed inside of the groom so evenly that the whole mass read
            // as one flat orange shape. 0.35 keeps dark gaps between locks
            // and lets the lit tops show the strand colour.
            fill = fill.min(0.35);
            // Round-21 sweep/debug overrides (Player-only).
            if let Ok(v) = std::env::var("FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW_FILL")
                && let Ok(v) = v.parse::<f32>()
                && v.is_finite()
            {
                fill = v.max(0.0);
            }
            if let Ok(v) = std::env::var("FOREPLAY_PLAYER_AUTHORED_GROOM_SELF_SHADOW_CHROMA")
                && let Ok(v) = v.parse::<f32>()
                && v.is_finite()
            {
                chroma = v.clamp(0.0, 1.0);
            }
            draw = draw.with_self_shadow(grid, fill, chroma);
        }
        *cached = Some(PreparedGroom {
            scalp: positions,
            transform,
            draw: draw.clone(),
        });
        Ok(draw)
    }
}

pub(super) fn strand_budget_for_lod(full_budget: usize, tier: PersonaLodTier) -> usize {
    match tier {
        PersonaLodTier::HeroLod0 => full_budget,
        PersonaLodTier::NearLod1 => full_budget / 2,
        PersonaLodTier::CrowdLod2 => full_budget / 4,
        // G7-2 contract v2: hair stays on at >= 45 m (0 strands left the
        // character bald) at 1/16 of the Hero cost.
        PersonaLodTier::ImpostorLod3 => full_budget / 16,
    }
}

/// Strand width multiplier that keeps hair coverage when an LOD tier draws
/// fewer strands. The ladder keeps every `k`-th curve (nested subsets of the
/// Hero set), so each kept strand stands in for `full / rendered` strands;
/// widening it by that ratio keeps the projected hair area, instead of the
/// hair thinning and opening gaps. Hero (and any budget >= full) gets 1.0.
pub(super) fn lod_coverage_width_scale(full_budget: usize, rendered_budget: usize) -> f32 {
    if rendered_budget == 0 || rendered_budget >= full_budget {
        1.0
    } else {
        full_budget as f32 / rendered_budget as f32
    }
}

fn lod_tier_index(tier: PersonaLodTier) -> usize {
    match tier {
        PersonaLodTier::HeroLod0 => 0,
        PersonaLodTier::NearLod1 => 1,
        PersonaLodTier::CrowdLod2 => 2,
        PersonaLodTier::ImpostorLod3 => 3,
    }
}

/// Tina's packet stores tint 0 (black) for about 12 % of curves, mostly
/// short flyaways and baby hairs: an unset colour attribute, not black
/// hair. Those take the groom's median tint. Then each lock (strands whose
/// roots share a 6 mm cell) gets a brightness between 0.72 and 1.12, and
/// each strand a further +-8 %, so the mass shows light and dark locks with
/// shadow between them instead of one flat colour.
pub(super) fn normalize_strand_tints(strands: &mut [foreplay_persona::HairStrand]) {
    let mut set: Vec<f32> = strands
        .iter()
        .map(|strand| strand.tint.max_element())
        .filter(|&value| value > 0.02)
        .collect();
    if set.is_empty() {
        return;
    }
    set.sort_by(f32::total_cmp);
    let median = set[set.len() / 2];
    let hash = |mut h: u32| {
        h ^= h >> 15;
        h = h.wrapping_mul(0x2c1b_3c6d);
        h ^= h >> 12;
        h = h.wrapping_mul(0x297a_2d39);
        h ^= h >> 15;
        (h >> 8) as f32 / (1u32 << 24) as f32
    };
    for (index, strand) in strands.iter_mut().enumerate() {
        if strand.tint.max_element() <= 0.02 {
            strand.tint = Vec3::splat(median);
        }
        let cell = (strand.root_pos / 0.006).floor().as_ivec3();
        let lock = hash(
            (cell.x as u32).wrapping_mul(0x9e37_79b9)
                ^ (cell.y as u32).wrapping_mul(0x85eb_ca6b)
                ^ (cell.z as u32).wrapping_mul(0xc2b2_ae35),
        );
        let own = hash((index as u32).wrapping_mul(0x9e37_79b9) ^ 0x85eb_ca6b);
        strand.tint *= (0.72 + 0.40 * lock) * (0.92 + 0.16 * own);
    }
}

fn root_to_tip_enabled() -> bool {
    std::env::var("FOREPLAY_PERSONA_HAIR_ROOT_TIP").as_deref() != Ok("0")
}

/// Hair is not one colour along its length: the root is new, fully
/// pigmented hair in the shade of the strands around it, and the length
/// toward the tip is older, weathered and sun-bleached, so it carries less
/// pigment and turns lighter and warmer. Per point (root first, then each
/// control point): 0.75x the strand tint at the root rising to 1.25x at the
/// tip, with blue falling 10 % toward the tip (golden ends).
pub(super) fn root_to_tip_tints(strands: &[foreplay_persona::HairStrand]) -> Vec<Vec<Vec3>> {
    strands
        .iter()
        .map(|strand| {
            let last = strand.control_points.len().max(1) as f32;
            (0..=strand.control_points.len())
                .map(|k| {
                    let u = k as f32 / last;
                    let lift = 0.75 + 0.5 * u.powf(0.8);
                    strand.tint * lift * Vec3::new(1.0, 1.0, 1.0 - 0.1 * u)
                })
                .collect()
        })
        .collect()
}

fn source_positions(head: &HardwareDrawItem3D, scalp: Scalp) -> Vec<Vec3> {
    head.vertices
        .iter()
        .map(|vertex| Vec3::from_array(vertex.position) * scalp.height + scalp.center)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_black_tints_take_the_median_and_all_vary() {
        let strand = |tint: f32, x: f32| foreplay_persona::HairStrand {
            tint: Vec3::splat(tint),
            root_pos: Vec3::new(x, 1.6, 0.0),
            ..Default::default()
        };
        let mut strands: Vec<_> = (0..40)
            .map(|i| strand(if i % 4 == 2 { 0.0 } else { 0.5 }, i as f32 * 0.004))
            .collect();
        normalize_strand_tints(&mut strands);
        let range = 0.5 * 0.72 * 0.92..=0.5 * 1.12 * 1.08;
        assert!(strands.iter().all(|s| range.contains(&s.tint.x)), "black took the median");
        let (lo, hi) = strands.iter().fold((f32::MAX, 0.0_f32), |(lo, hi), s| {
            (lo.min(s.tint.x), hi.max(s.tint.x))
        });
        assert!(hi / lo > 1.25, "locks vary: {lo}..{hi}");
    }

    #[test]
    fn strands_lighten_and_warm_from_root_to_tip() {
        let strand = foreplay_persona::HairStrand {
            tint: Vec3::splat(0.4),
            control_points: vec![Vec3::ZERO; 4],
            ..Default::default()
        };
        let tints = root_to_tip_tints(&[strand]);
        assert_eq!(tints[0].len(), 5);
        let (root, tip) = (tints[0][0], tints[0][4]);
        assert!((root.x - 0.3).abs() < 1e-6 && (tip.x - 0.5).abs() < 1e-6);
        assert!(tip.z < tip.x, "tips turn golden");
        assert!(tints[0].windows(2).all(|w| w[1].x >= w[0].x));
    }

    #[test]
    fn player_defaults_use_all_curves_and_the_thick_look() {
        let (budget, look) = player_groom_defaults(false, false, false, 68_005);
        assert_eq!(budget, 68_005);
        assert_eq!(look, AuthoredGroomLook::THICK);
        assert!((look.roughness_longitudinal - 0.25).abs() < 1e-6);
        assert!((look.specular_scale - 0.03).abs() < 1e-6);
        assert!((look.roughness_azimuthal - 0.75).abs() < 1e-6);
        assert!((look.pheomelanin_redness - 0.60).abs() < 1e-6);
        assert_eq!(look.tint_rgb, [1.0, 0.85, 0.72]);
        assert!((look.dual_scatter_scale - 1.4).abs() < 1e-6);
        assert!((look.melanin - 0.93).abs() < 1e-6);
    }

    #[test]
    fn player_round14_reproduces_previous_default_look_at_all_curves() {
        let (budget, look) = player_groom_defaults(false, false, true, 68_005);
        assert_eq!(budget, 68_005);
        assert_eq!(look, AuthoredGroomLook::ROUND14);
        assert!((look.melanin - 0.83).abs() < 1e-6);
        assert!((look.dual_scatter_scale - 1.0).abs() < 1e-6);
    }

    #[test]
    fn player_round12_reproduces_previous_default_look_at_all_curves() {
        let (budget, look) = player_groom_defaults(false, true, false, 68_005);
        assert_eq!(budget, 68_005);
        assert_eq!(look, AuthoredGroomLook::ROUND12);
        assert_eq!(look.tint_rgb, [1.0, 1.0, 1.0]);
        assert!((look.pheomelanin_redness - 0.24).abs() < 1e-6);
    }

    #[test]
    fn player_legacy_reproduces_8000_curves_and_the_old_unified_look() {
        let (budget, look) = player_groom_defaults(true, false, false, 68_005);
        assert_eq!(budget, 8_000);
        assert_eq!(look, AuthoredGroomLook::PLAYER_LEGACY);
        assert!((look.roughness_longitudinal - 0.18).abs() < 1e-6);
        assert!((look.roughness_azimuthal - 0.24).abs() < 1e-6);
    }
}

#[cfg(test)]
mod lod_coverage_tests {
    use super::*;

    #[test]
    fn lod_ladder_is_contract_v2_and_width_keeps_coverage() {
        let full = 68_005;
        let ladder = [
            PersonaLodTier::HeroLod0,
            PersonaLodTier::NearLod1,
            PersonaLodTier::CrowdLod2,
            PersonaLodTier::ImpostorLod3,
        ]
        .map(|tier| strand_budget_for_lod(full, tier));
        assert_eq!(ladder, [68_005, 34_002, 17_001, 4_250]);
        // Contract v2 cost caps (strands; segments per strand are unchanged).
        for (budget, cap) in ladder.iter().zip([1.0, 0.5, 0.25, 0.0625]) {
            assert!(
                *budget as f64 <= full as f64 * cap + 1e-9,
                "{budget} > {cap}"
            );
        }
        // Total strand width (projected hair area for thin strands) stays
        // within 0.1% of Hero at every tier.
        for budget in ladder {
            let area = budget as f32 * lod_coverage_width_scale(full, budget);
            assert!((area / full as f32 - 1.0).abs() < 1e-3, "{budget}: {area}");
        }
        assert_eq!(lod_coverage_width_scale(full, 0), 1.0);
        assert_eq!(lod_coverage_width_scale(full, full), 1.0);
    }
}
