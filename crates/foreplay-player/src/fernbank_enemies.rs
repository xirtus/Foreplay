// SPDX-License-Identifier: MPL-2.0
//! Live 3D-Projected Enemy Visualizer, Starter Camp Anchoring, and Player Combat
//! Animation Pose State for Fernbank (`AssetProfile::Fernbank` only).
//!
//! Strictly gated to `--fernbank` so Track H (`--hyper`) remains 100% untouched.

use std::collections::BTreeMap;

use bevy_math::{Mat4, Vec3};
use egui::{Align2, Color32, FontId, Pos2, Rect, Shape, Stroke, StrokeKind, pos2, vec2};
use foreplay_player::fernbank_brand::FernbankBrandTokens;
use foreplay_sim::fernbank_encounter::{
    EnemyAiBehavior, EnemyArchetype, EnemyEntity, FernbankEncounterDirector,
};

/// Maximum render distance in meters for 3D-projected enemy figures and nameplates.
pub const MAX_ENEMY_RENDER_DIST_M: f32 = 85.0;
/// Maximum distance in meters for off-screen flanking warning chevrons.
pub const MAX_OFFSCREEN_ALERT_DIST_M: f32 = 36.0;
/// Duration in seconds of the dissolving ember burst after an enemy is defeated.
pub const DEFEAT_DISSOLVE_DURATION_S: f32 = 0.85;
/// Duration in seconds of the white-gold hit flash when an enemy takes damage.
pub const HIT_FLASH_DURATION_S: f32 = 0.18;

/// Decoupled per-frame snapshot of a live Fernbank encounter enemy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnemyVisualSnapshot {
    pub id: u64,
    pub archetype: EnemyArchetype,
    pub position: Vec3,
    pub facing: Vec3,
    pub health: f32,
    pub max_health: f32,
    pub behavior: EnemyAiBehavior,
    pub blocking: bool,
    pub counter_crit_window_ticks: u32,
}

impl EnemyVisualSnapshot {
    /// Build a visual snapshot from a `foreplay_sim` [`EnemyEntity`].
    #[must_use]
    pub fn from_entity(entity: &EnemyEntity) -> Self {
        Self {
            id: entity.id.0,
            archetype: entity.archetype,
            position: Vec3::from_array(entity.position),
            facing: Vec3::from_array(entity.facing).normalize_or(Vec3::NEG_Z),
            health: entity.health.max(0.0) as f32,
            max_health: entity.max_health.max(1.0) as f32,
            behavior: entity.behavior,
            blocking: entity.defense.blocking,
            counter_crit_window_ticks: entity.counter_crit_window_ticks,
        }
    }

    /// Returns `true` while this enemy is alive and active in the world.
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.health > 0.0 && self.behavior != EnemyAiBehavior::Defeated
    }

    /// Health fraction clamped to `[0.0, 1.0]`.
    #[must_use]
    pub fn health_fraction(&self) -> f32 {
        if !self.health.is_finite() || !self.max_health.is_finite() || self.max_health <= 0.0 {
            0.0
        } else {
            (self.health / self.max_health).clamp(0.0, 1.0)
        }
    }

    /// Display label for the enemy archetype (Fernbank-native, brand-isolated).
    #[must_use]
    pub const fn display_name(&self) -> &'static str {
        match self.archetype {
            EnemyArchetype::BanditRaider => "Bandit Raider",
            EnemyArchetype::ShieldSentinel => "Shield Sentinel",
            EnemyArchetype::WildWolf => "Wild Wolf",
            EnemyArchetype::CoastalStalker => "Coastal Stalker",
        }
    }

    /// Approximate standing silhouette height in meters.
    #[must_use]
    pub const fn height_m(&self) -> f32 {
        match self.archetype {
            EnemyArchetype::BanditRaider => 1.78,
            EnemyArchetype::ShieldSentinel => 1.92,
            EnemyArchetype::WildWolf => 0.96,
            EnemyArchetype::CoastalStalker => 1.66,
        }
    }

    /// Base ground telegraph ring radius in meters.
    #[must_use]
    pub const fn ring_radius_m(&self) -> f32 {
        match self.archetype {
            EnemyArchetype::BanditRaider => 0.88,
            EnemyArchetype::ShieldSentinel => 1.08,
            EnemyArchetype::WildWolf => 0.78,
            EnemyArchetype::CoastalStalker => 0.86,
        }
    }
}

/// Snapshot all enemies from [`FernbankEncounterDirector`] into `out`.
pub fn snapshot_enemies_from_director(
    director: &FernbankEncounterDirector,
    out: &mut Vec<EnemyVisualSnapshot>,
) {
    out.clear();
    for entity in director.enemies.values() {
        out.push(EnemyVisualSnapshot::from_entity(entity));
    }
}

/// Visual telegraph color scheme and status badge for an enemy's current AI state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnemyTelegraphStyle {
    /// Primary glowing telegraph ring & rim accent color.
    pub ring_color: Color32,
    /// Secondary highlight color (e.g., gold shimmer when staggered).
    pub accent_color: Color32,
    /// Dark body fill color for the projected silhouette.
    pub body_fill: Color32,
    /// Pulse amplitude in `[0.0, 1.0]` used for ring glow and scale breathing.
    pub pulse: f32,
    /// Short HUD state badge shown on the floating nameplate.
    pub badge: &'static str,
    /// Whether this state should display an urgent parry/crit callout above the nameplate.
    pub urgent_callout: Option<&'static str>,
}

/// Resolve the telegraph ring color, pulse intensity, and status badge for an enemy.
///
/// - Patrolling / Investigating / Chasing / Recovering: warm amber (`#F2B84B`)
/// - Telegraphing (attack windup): crimson pulse (`#FF3B4E`) + `"! PARRY [E]"` callout
/// - Staggered (or counter-crit open): electric cyan/gold (`#4BF2E6` / `#FFD866`)
/// - Defeated: dissolving ember orange-crimson (`#FF7A45`)
#[must_use]
pub fn telegraph_style(
    behavior: EnemyAiBehavior,
    counter_crit_window_ticks: u32,
    time_s: f64,
) -> EnemyTelegraphStyle {
    let t = if time_s.is_finite() {
        time_s as f32
    } else {
        0.0
    };
    if behavior == EnemyAiBehavior::Defeated {
        return EnemyTelegraphStyle {
            ring_color: Color32::from_rgb(255, 122, 69),
            accent_color: Color32::from_rgb(255, 214, 120),
            body_fill: Color32::from_rgba_unmultiplied(40, 22, 18, 120),
            pulse: 0.5,
            badge: "DEFEATED",
            urgent_callout: None,
        };
    }
    if behavior == EnemyAiBehavior::Staggered || counter_crit_window_ticks > 0 {
        let pulse = 0.5 + 0.5 * (t * 10.0).sin();
        return EnemyTelegraphStyle {
            ring_color: Color32::from_rgb(75, 242, 230),
            accent_color: Color32::from_rgb(255, 216, 102),
            body_fill: Color32::from_rgba_unmultiplied(16, 36, 44, 215),
            pulse,
            badge: "STAGGERED",
            urgent_callout: Some("CRIT OPEN [Q / LMB]"),
        };
    }
    match behavior {
        EnemyAiBehavior::Telegraphing { .. } => {
            let pulse = 0.5 + 0.5 * (t * 16.0).sin();
            EnemyTelegraphStyle {
                ring_color: Color32::from_rgb(255, 59, 78),
                accent_color: Color32::from_rgb(255, 165, 120),
                body_fill: Color32::from_rgba_unmultiplied(46, 16, 22, 224),
                pulse,
                badge: "WINDUP",
                urgent_callout: Some("! PARRY [E]"),
            }
        }
        EnemyAiBehavior::Chasing => {
            let pulse = 0.5 + 0.5 * (t * 6.0).sin();
            EnemyTelegraphStyle {
                ring_color: Color32::from_rgb(245, 168, 66),
                accent_color: Color32::from_rgb(255, 212, 130),
                body_fill: Color32::from_rgba_unmultiplied(30, 26, 22, 218),
                pulse,
                badge: "ALERT",
                urgent_callout: None,
            }
        }
        EnemyAiBehavior::Investigating => {
            let pulse = 0.5 + 0.5 * (t * 4.0).sin();
            EnemyTelegraphStyle {
                ring_color: Color32::from_rgb(242, 184, 75),
                accent_color: Color32::from_rgb(252, 218, 145),
                body_fill: Color32::from_rgba_unmultiplied(26, 26, 24, 212),
                pulse,
                badge: "SEARCHING",
                urgent_callout: None,
            }
        }
        EnemyAiBehavior::Recovering => {
            let pulse = 0.5 + 0.5 * (t * 3.5).sin();
            EnemyTelegraphStyle {
                ring_color: Color32::from_rgb(232, 174, 82),
                accent_color: Color32::from_rgb(246, 214, 150),
                body_fill: Color32::from_rgba_unmultiplied(24, 24, 26, 212),
                pulse,
                badge: "RECOVER",
                urgent_callout: None,
            }
        }
        EnemyAiBehavior::Patrolling | EnemyAiBehavior::Staggered | EnemyAiBehavior::Defeated => {
            let pulse = 0.5 + 0.5 * (t * 2.5).sin();
            EnemyTelegraphStyle {
                ring_color: Color32::from_rgb(242, 184, 75),
                accent_color: Color32::from_rgb(252, 220, 148),
                body_fill: Color32::from_rgba_unmultiplied(22, 24, 28, 212),
                pulse,
                badge: "PATROL",
                urgent_callout: None,
            }
        }
    }
}

/// Result of projecting a 3D world-space point into `egui` viewport coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectedPoint {
    pub screen: Pos2,
    pub clip_w: f32,
    pub in_viewport: bool,
}

/// Project a 3D world-space point through `clip` (`proj * view`) into `rect`.
///
/// Returns `None` when the point is behind the near plane, beyond `max_dist_m`,
/// or non-finite.
#[must_use]
pub fn project_world_point(
    clip: Mat4,
    rect: Rect,
    world: Vec3,
    max_dist_m: f32,
) -> Option<ProjectedPoint> {
    if !world.is_finite() || !rect.is_finite() || rect.width() <= 1.0 || rect.height() <= 1.0 {
        return None;
    }
    let c = clip * world.extend(1.0);
    if !c.is_finite() || c.w <= 0.1 || c.w > max_dist_m || c.z < 0.0 || c.z > c.w {
        return None;
    }
    let ndc_x = c.x / c.w;
    let ndc_y = c.y / c.w;
    if ndc_x.abs() > 1.35 || ndc_y.abs() > 1.35 {
        return None;
    }
    let center = rect.center();
    let screen = center + vec2(ndc_x, -ndc_y) * rect.size() * 0.5;
    let in_viewport = ndc_x.abs() <= 1.0 && ndc_y.abs() <= 1.0;
    Some(ProjectedPoint {
        screen,
        clip_w: c.w,
        in_viewport,
    })
}

/// Transient dissolving-burst animation for a recently defeated enemy.
#[derive(Debug, Clone, Copy)]
struct DefeatFade {
    archetype: EnemyArchetype,
    position: Vec3,
    age_s: f32,
}

/// Stateful Fernbank 3D-projected enemy visualizer & nameplate overlay.
#[derive(Debug, Default)]
pub struct FernbankEnemyOverlay {
    /// When `true` (live 3D `FernbankWorldPropsPass` active), skip the flat 2D
    /// silhouette & ground ring and render only overhead nameplates, parry callouts,
    /// offscreen chevrons, and defeat bursts.
    pub use_3d_meshes: bool,
    defeat_fades: BTreeMap<u64, DefeatFade>,
    hit_flashes: BTreeMap<u64, f32>,
    last_hp: BTreeMap<u64, f32>,
    last_time: Option<f64>,
}

impl FernbankEnemyOverlay {
    /// Create a fresh empty enemy overlay.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear transient dissolve fades and hit flashes (e.g. on scene reset).
    pub fn reset(&mut self) {
        self.defeat_fades.clear();
        self.hit_flashes.clear();
        self.last_hp.clear();
        self.last_time = None;
    }

    /// Number of active dissolving defeat bursts (useful for diagnostics/tests).
    #[cfg(test)]
    #[must_use]
    pub fn active_defeat_fades(&self) -> usize {
        self.defeat_fades.len()
    }

    fn update_transients(&mut self, time_s: f64, enemies: &[EnemyVisualSnapshot]) {
        let dt = self
            .last_time
            .map_or(0.0, |prev| (time_s - prev).clamp(0.0, 0.1) as f32);
        self.last_time = Some(time_s);

        for enemy in enemies {
            let prev_hp = self.last_hp.insert(enemy.id, enemy.health);
            if let Some(prev) = prev_hp {
                if enemy.health + 0.1 < prev {
                    self.hit_flashes.insert(enemy.id, HIT_FLASH_DURATION_S);
                }
                if prev > 0.0 && !enemy.is_alive() {
                    self.defeat_fades.entry(enemy.id).or_insert(DefeatFade {
                        archetype: enemy.archetype,
                        position: enemy.position,
                        age_s: 0.0,
                    });
                }
            } else if !enemy.is_alive() {
                // Already defeated before first frame; no need to burst repeatedly.
            }
        }

        if dt > 0.0 {
            self.hit_flashes.retain(|_, rem| {
                *rem -= dt;
                *rem > 0.0
            });
            self.defeat_fades.retain(|_, fade| {
                fade.age_s += dt;
                fade.age_s < DEFEAT_DISSOLVE_DURATION_S
            });
        }
    }

    /// Paint depth-sorted 3D-projected enemy silhouettes, glowing telegraph rings,
    /// dissolving defeat bursts, floating health/stagger nameplates, and flanking chevrons.
    pub fn paint_enemies(
        &mut self,
        ui: &egui::Ui,
        clip: Mat4,
        eye: Vec3,
        player_pos: Vec3,
        time_s: f64,
        enemies: &[EnemyVisualSnapshot],
    ) {
        let rect = ui.max_rect();
        if !rect.is_finite() || rect.width() <= 1.0 || rect.height() <= 1.0 {
            return;
        }
        self.update_transients(time_s, enemies);

        let painter = ui.painter();
        let tokens = FernbankBrandTokens::default();
        let cam_right = Vec3::new(clip.x_axis.x, clip.y_axis.x, clip.z_axis.x)
            .with_y(0.0)
            .normalize_or(Vec3::X);

        // 1. Dissolving defeat bursts (projected 3D expanding ring + rising embers).
        for fade in self.defeat_fades.values() {
            paint_defeat_dissolve(painter, clip, rect, fade);
        }

        // 2. Depth-sort live enemies back-to-front so closer enemies draw over farther ones.
        let mut draw_list: Vec<(f32, &EnemyVisualSnapshot, ProjectedPoint)> =
            Vec::with_capacity(enemies.len());
        for enemy in enemies {
            if !enemy.is_alive() {
                continue;
            }
            let dist_eye = enemy.position.distance(eye);
            if !dist_eye.is_finite() || dist_eye > MAX_ENEMY_RENDER_DIST_M {
                continue;
            }
            if let Some(proj) = project_world_point(
                clip,
                rect,
                enemy.position + Vec3::Y * (enemy.height_m() * 0.5),
                MAX_ENEMY_RENDER_DIST_M,
            ) {
                draw_list.push((proj.clip_w, enemy, proj));
            } else if matches!(
                enemy.behavior,
                EnemyAiBehavior::Chasing | EnemyAiBehavior::Telegraphing { .. }
            ) && enemy.position.distance(player_pos) <= MAX_OFFSCREEN_ALERT_DIST_M
            {
                paint_offscreen_chevron(painter, clip, rect, enemy, time_s);
            }
        }
        draw_list.sort_by(|a, b| b.0.total_cmp(&a.0));

        for (clip_w, enemy, _mid) in draw_list {
            let style = telegraph_style(enemy.behavior, enemy.counter_crit_window_ticks, time_s);
            let flash =
                self.hit_flashes.get(&enemy.id).copied().unwrap_or(0.0) / HIT_FLASH_DURATION_S;
            let dist_player = enemy.position.distance(player_pos);

            if !self.use_3d_meshes {
                // Ground telegraph ring (3D projected circle at feet).
                paint_ground_telegraph_ring(painter, clip, rect, enemy, &style, time_s);

                // 3D-projected archetype silhouette / warrior capsule.
                paint_enemy_silhouette(painter, clip, rect, cam_right, enemy, &style, flash);
            }

            // Crisp floating Obsidian-glass nameplate above head.
            if clip_w <= 62.0 {
                paint_enemy_nameplate(
                    painter,
                    clip,
                    rect,
                    enemy,
                    &style,
                    dist_player,
                    clip_w,
                    &tokens,
                );
            }
        }
    }
}

fn with_alpha(c: Color32, a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a)
}

fn paint_ground_telegraph_ring(
    painter: &egui::Painter,
    clip: Mat4,
    rect: Rect,
    enemy: &EnemyVisualSnapshot,
    style: &EnemyTelegraphStyle,
    time_s: f64,
) {
    const SEGMENTS: usize = 20;
    let base_r = enemy.ring_radius_m() * (1.0 + 0.06 * style.pulse);
    let mut ring_pts = Vec::with_capacity(SEGMENTS);
    for i in 0..SEGMENTS {
        let angle = (i as f32 / SEGMENTS as f32) * std::f32::consts::TAU;
        let (s, c) = angle.sin_cos();
        let world = enemy.position + Vec3::new(c * base_r, 0.06, s * base_r);
        let Some(p) = project_world_point(clip, rect, world, MAX_ENEMY_RENDER_DIST_M + 4.0) else {
            return;
        };
        ring_pts.push(p.screen);
    }

    // Soft dark ground contact shadow inside the ring.
    painter.add(Shape::convex_polygon(
        ring_pts.clone(),
        Color32::from_rgba_unmultiplied(6, 10, 14, 115),
        Stroke::NONE,
    ));

    // Outer luminous bloom halo.
    let halo_alpha = (72.0 + 55.0 * style.pulse).clamp(40.0, 160.0) as u8;
    painter.add(Shape::closed_line(
        ring_pts.clone(),
        Stroke::new(4.5, with_alpha(style.ring_color, halo_alpha)),
    ));

    // Crisp inner telegraph ring.
    let core_alpha = (185.0 + 65.0 * style.pulse).clamp(150.0, 255.0) as u8;
    painter.add(Shape::closed_line(
        ring_pts,
        Stroke::new(1.8, with_alpha(style.ring_color, core_alpha)),
    ));

    // During Telegraphing windup, add a fast contracting crimson timing ring so
    // the player can read the parry window at a glance.
    if let EnemyAiBehavior::Telegraphing { ticks_remaining } = enemy.behavior {
        let frac = (ticks_remaining as f32 / 42.0).clamp(0.15, 1.0);
        let inner_r = enemy.ring_radius_m() * (0.35 + 1.15 * frac);
        let mut warn_pts = Vec::with_capacity(SEGMENTS);
        let mut all_ok = true;
        for i in 0..SEGMENTS {
            let angle = (i as f32 / SEGMENTS as f32) * std::f32::consts::TAU + time_s as f32 * 2.5;
            let (s, c) = angle.sin_cos();
            let world = enemy.position + Vec3::new(c * inner_r, 0.10, s * inner_r);
            if let Some(p) = project_world_point(clip, rect, world, MAX_ENEMY_RENDER_DIST_M + 4.0) {
                warn_pts.push(p.screen);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok {
            painter.add(Shape::closed_line(
                warn_pts,
                Stroke::new(2.2, with_alpha(style.accent_color, 235)),
            ));
        }
    }
}

fn paint_enemy_silhouette(
    painter: &egui::Painter,
    clip: Mat4,
    rect: Rect,
    cam_right: Vec3,
    enemy: &EnemyVisualSnapshot,
    style: &EnemyTelegraphStyle,
    hit_flash: f32,
) {
    let h = enemy.height_m();
    let feet = enemy.position + Vec3::Y * 0.05;
    let waist = enemy.position + Vec3::Y * (h * 0.48);
    let chest = enemy.position + Vec3::Y * (h * 0.72);
    let head = enemy.position + Vec3::Y * (h * 0.90);

    let (Some(p_feet), Some(p_waist), Some(p_chest), Some(p_head)) = (
        project_world_point(clip, rect, feet, MAX_ENEMY_RENDER_DIST_M),
        project_world_point(clip, rect, waist, MAX_ENEMY_RENDER_DIST_M),
        project_world_point(clip, rect, chest, MAX_ENEMY_RENDER_DIST_M),
        project_world_point(clip, rect, head, MAX_ENEMY_RENDER_DIST_M),
    ) else {
        return;
    };

    let shoulder_half_w = match enemy.archetype {
        EnemyArchetype::ShieldSentinel => 0.44,
        EnemyArchetype::BanditRaider => 0.34,
        EnemyArchetype::CoastalStalker => 0.32,
        EnemyArchetype::WildWolf => 0.48,
    };
    let Some(p_left) = project_world_point(
        clip,
        rect,
        chest - cam_right * shoulder_half_w,
        MAX_ENEMY_RENDER_DIST_M,
    ) else {
        return;
    };
    let Some(p_right) = project_world_point(
        clip,
        rect,
        chest + cam_right * shoulder_half_w,
        MAX_ENEMY_RENDER_DIST_M,
    ) else {
        return;
    };

    let px_h = (p_feet.screen.y - p_head.screen.y).abs().clamp(8.0, 320.0);
    let px_w = (p_right.screen.x - p_left.screen.x).abs().clamp(6.0, 220.0);
    let rim_color = if hit_flash > 0.05 {
        Color32::from_rgb(255, 250, 225)
    } else {
        style.ring_color
    };
    let body_fill = if hit_flash > 0.05 {
        Color32::from_rgba_unmultiplied(245, 220, 165, 230)
    } else {
        style.body_fill
    };
    let rim_width = (px_h * 0.025).clamp(1.2, 3.0);

    if enemy.archetype == EnemyArchetype::WildWolf {
        // Low-slung quadrupedal predator silhouette with pointed ears and glowing eyes.
        let body_rect = Rect::from_center_size(
            pos2(p_waist.screen.x, p_waist.screen.y),
            vec2(px_w * 1.15, px_h * 0.52),
        );
        painter.rect(
            body_rect,
            px_h * 0.22,
            body_fill,
            Stroke::new(rim_width, with_alpha(rim_color, 220)),
            StrokeKind::Middle,
        );
        // Wolf head & ears
        let head_r = (px_h * 0.22).clamp(3.5, 24.0);
        let head_c = pos2(
            p_chest.screen.x + px_w * 0.34,
            p_head.screen.y + head_r * 0.35,
        );
        painter.circle(
            head_c,
            head_r,
            body_fill,
            Stroke::new(rim_width, with_alpha(rim_color, 230)),
        );
        // Glowing predator eyes
        let eye_r = (head_r * 0.20).clamp(1.2, 4.0);
        painter.circle_filled(
            head_c + vec2(head_r * 0.25, -head_r * 0.12),
            eye_r,
            style.accent_color,
        );
        return;
    }

    // Humanoid warrior/stalker silhouette: legs, tapered torso, shoulders, head, and gear.
    let hip_offset = px_w * 0.22;
    let leg_stroke = Stroke::new((px_w * 0.18).clamp(2.0, 16.0), body_fill);
    let leg_rim = Stroke::new(
        (rim_width * 0.85).clamp(1.0, 2.2),
        with_alpha(rim_color, 185),
    );
    let left_foot = pos2(p_feet.screen.x - hip_offset * 1.25, p_feet.screen.y);
    let right_foot = pos2(p_feet.screen.x + hip_offset * 1.25, p_feet.screen.y);
    let left_hip = pos2(p_waist.screen.x - hip_offset, p_waist.screen.y);
    let right_hip = pos2(p_waist.screen.x + hip_offset, p_waist.screen.y);
    painter.line_segment([left_hip, left_foot], leg_stroke);
    painter.line_segment([right_hip, right_foot], leg_stroke);
    painter.line_segment([left_hip, left_foot], leg_rim);
    painter.line_segment([right_hip, right_foot], leg_rim);

    // Tapered armored torso polygon
    let torso_poly = vec![
        p_left.screen,
        p_right.screen,
        pos2(p_waist.screen.x + hip_offset * 1.15, p_waist.screen.y),
        pos2(p_waist.screen.x - hip_offset * 1.15, p_waist.screen.y),
    ];
    painter.add(Shape::convex_polygon(
        torso_poly,
        body_fill,
        Stroke::new(rim_width, with_alpha(rim_color, 235)),
    ));

    // Archetype weapon / shield silhouette accent
    match enemy.archetype {
        EnemyArchetype::ShieldSentinel => {
            // Heavy kite shield on left side (brightens when blocking).
            let shield_w = px_w * 0.52;
            let shield_h = px_h * 0.44;
            let shield_center = pos2(
                p_left.screen.x - shield_w * 0.18,
                p_waist.screen.y - px_h * 0.12,
            );
            let shield_poly = vec![
                shield_center + vec2(-shield_w * 0.5, -shield_h * 0.45),
                shield_center + vec2(shield_w * 0.5, -shield_h * 0.45),
                shield_center + vec2(shield_w * 0.42, shield_h * 0.18),
                shield_center + vec2(0.0, shield_h * 0.55),
                shield_center + vec2(-shield_w * 0.42, shield_h * 0.18),
            ];
            let shield_rim = if enemy.blocking {
                Color32::from_rgb(130, 235, 255)
            } else {
                rim_color
            };
            painter.add(Shape::convex_polygon(
                shield_poly,
                Color32::from_rgba_unmultiplied(36, 46, 54, 235),
                Stroke::new(rim_width * 1.15, shield_rim),
            ));
        }
        EnemyArchetype::BanditRaider => {
            // Raised curved blade on right arm (flares crimson on telegraph).
            let blade_base = p_right.screen + vec2(px_w * 0.08, px_h * 0.08);
            let blade_tip = if matches!(enemy.behavior, EnemyAiBehavior::Telegraphing { .. }) {
                p_right.screen + vec2(px_w * 0.55, -px_h * 0.34)
            } else {
                p_right.screen + vec2(px_w * 0.45, px_h * 0.24)
            };
            painter.line_segment(
                [blade_base, blade_tip],
                Stroke::new((rim_width * 1.4).clamp(1.8, 4.5), style.accent_color),
            );
        }
        EnemyArchetype::CoastalStalker => {
            // Twin curved daggers on both flanks.
            let l_tip = p_left.screen + vec2(-px_w * 0.38, px_h * 0.20);
            let r_tip = p_right.screen + vec2(px_w * 0.38, px_h * 0.20);
            let blade_stroke = Stroke::new((rim_width * 1.2).clamp(1.5, 3.8), style.accent_color);
            painter.line_segment([p_left.screen, l_tip], blade_stroke);
            painter.line_segment([p_right.screen, r_tip], blade_stroke);
        }
        EnemyArchetype::WildWolf => {}
    }

    // Head / helm + glowing visor slit
    let head_r = (px_h * 0.115).clamp(3.0, 24.0);
    painter.circle(
        p_head.screen,
        head_r,
        body_fill,
        Stroke::new(rim_width, with_alpha(rim_color, 240)),
    );
    painter.line_segment(
        [
            p_head.screen + vec2(-head_r * 0.52, -head_r * 0.06),
            p_head.screen + vec2(head_r * 0.52, -head_r * 0.06),
        ],
        Stroke::new((head_r * 0.24).clamp(1.2, 4.0), style.accent_color),
    );
}

#[allow(clippy::too_many_arguments)]
fn paint_enemy_nameplate(
    painter: &egui::Painter,
    clip: Mat4,
    rect: Rect,
    enemy: &EnemyVisualSnapshot,
    style: &EnemyTelegraphStyle,
    dist_player: f32,
    clip_w: f32,
    tokens: &FernbankBrandTokens,
) {
    let anchor_world = enemy.position + Vec3::Y * (enemy.height_m() + 0.42);
    let Some(anchor) = project_world_point(clip, rect, anchor_world, MAX_ENEMY_RENDER_DIST_M)
    else {
        return;
    };
    if !anchor.in_viewport {
        return;
    }

    let scale = (14.0 / clip_w.max(6.0)).clamp(0.76, 1.12);
    let pill_w = 152.0 * scale;
    let pill_h = 34.0 * scale;
    let pill_rect = Rect::from_center_size(
        pos2(anchor.screen.x, anchor.screen.y - pill_h * 0.5),
        vec2(pill_w, pill_h),
    );

    let bg = with_alpha(tokens.surface_glass, 210);
    let border = with_alpha(style.ring_color, 215);
    painter.rect(
        pill_rect,
        6.0 * scale,
        bg,
        Stroke::new(1.1, border),
        StrokeKind::Inside,
    );

    // Top row: Archetype name + distance + state badge
    let name_font = FontId::proportional(10.5 * scale);
    let badge_font = FontId::monospace(9.0 * scale);
    let header_y = pill_rect.top() + 10.0 * scale;
    painter.text(
        pos2(pill_rect.left() + 7.0 * scale, header_y),
        Align2::LEFT_CENTER,
        format!("{} · {:.0}m", enemy.display_name(), dist_player),
        name_font,
        tokens.text_primary,
    );
    painter.text(
        pos2(pill_rect.right() - 7.0 * scale, header_y),
        Align2::RIGHT_CENTER,
        style.badge,
        badge_font,
        style.ring_color,
    );

    // Health bar track & fill
    let bar_margin = 7.0 * scale;
    let bar_h = 6.5 * scale;
    let bar_rect = Rect::from_min_max(
        pos2(
            pill_rect.left() + bar_margin,
            pill_rect.bottom() - bar_h - 5.5 * scale,
        ),
        pos2(
            pill_rect.right() - bar_margin,
            pill_rect.bottom() - 5.5 * scale,
        ),
    );
    painter.rect_filled(
        bar_rect,
        3.0 * scale,
        Color32::from_rgba_unmultiplied(12, 16, 20, 225),
    );
    let frac = enemy.health_fraction();
    if frac > 0.0 {
        let fill_rect = Rect::from_min_max(
            bar_rect.min,
            pos2(bar_rect.left() + bar_rect.width() * frac, bar_rect.bottom()),
        );
        let fill_color = if enemy.behavior == EnemyAiBehavior::Staggered
            || enemy.counter_crit_window_ticks > 0
        {
            Color32::from_rgb(75, 242, 230)
        } else if frac > 0.45 {
            Color32::from_rgb(232, 82, 74)
        } else {
            Color32::from_rgb(255, 134, 62)
        };
        painter.rect_filled(fill_rect, 3.0 * scale, fill_color);
    }

    // Urgent telegraph / stagger callout pill floating directly above nameplate
    if let Some(callout) = style.urgent_callout {
        let callout_pos = pos2(pill_rect.center().x, pill_rect.top() - 10.5 * scale);
        painter.text(
            callout_pos + vec2(0.0, 1.0),
            Align2::CENTER_CENTER,
            callout,
            FontId::monospace(10.5 * scale),
            Color32::from_black_alpha(210),
        );
        painter.text(
            callout_pos,
            Align2::CENTER_CENTER,
            callout,
            FontId::monospace(10.5 * scale),
            style.accent_color,
        );
    }
}

fn paint_defeat_dissolve(painter: &egui::Painter, clip: Mat4, rect: Rect, fade: &DefeatFade) {
    let t = (fade.age_s / DEFEAT_DISSOLVE_DURATION_S).clamp(0.0, 1.0);
    let alpha = ((1.0 - t) * 220.0).clamp(0.0, 220.0) as u8;
    if alpha == 0 {
        return;
    }
    let base_r = match fade.archetype {
        EnemyArchetype::ShieldSentinel => 1.05,
        EnemyArchetype::WildWolf => 0.78,
        _ => 0.88,
    };
    let radius = base_r * (1.0 + 1.85 * t);
    const SEGMENTS: usize = 16;
    let mut pts = Vec::with_capacity(SEGMENTS);
    let mut all_ok = true;
    for i in 0..SEGMENTS {
        let ang = (i as f32 / SEGMENTS as f32) * std::f32::consts::TAU;
        let (s, c) = ang.sin_cos();
        let w = fade.position + Vec3::new(c * radius, 0.08 + 0.35 * t, s * radius);
        if let Some(p) = project_world_point(clip, rect, w, MAX_ENEMY_RENDER_DIST_M) {
            pts.push(p.screen);
        } else {
            all_ok = false;
            break;
        }
    }
    if all_ok {
        painter.add(Shape::closed_line(
            pts,
            Stroke::new(
                2.4 * (1.0 - 0.5 * t),
                Color32::from_rgba_unmultiplied(255, 168, 88, alpha),
            ),
        ));
    }

    // 6 rising golden-crimson dissolution embers
    for i in 0..6 {
        let ang = (i as f32 / 6.0) * std::f32::consts::TAU + t * 2.2;
        let (s, c) = ang.sin_cos();
        let ember_r = 0.25 + 0.95 * t;
        let ember_y = 0.4 + 1.8 * t + 0.25 * (i as f32 % 3.0);
        let w = fade.position + Vec3::new(c * ember_r, ember_y, s * ember_r);
        if let Some(p) = project_world_point(clip, rect, w, MAX_ENEMY_RENDER_DIST_M) {
            let color = if i % 2 == 0 {
                Color32::from_rgba_unmultiplied(255, 216, 110, alpha)
            } else {
                Color32::from_rgba_unmultiplied(255, 96, 68, alpha)
            };
            painter.circle_filled(p.screen, (4.2 * (1.0 - t)).max(1.2), color);
        }
    }
}

fn paint_offscreen_chevron(
    painter: &egui::Painter,
    clip: Mat4,
    rect: Rect,
    enemy: &EnemyVisualSnapshot,
    time_s: f64,
) {
    let c = clip * (enemy.position + Vec3::Y * 1.1).extend(1.0);
    if !c.is_finite() {
        return;
    }
    let mut dir = vec2(c.x, -c.y);
    if c.w < 0.0 {
        dir = -dir;
    }
    let len = dir.length();
    if len < 1e-4 {
        return;
    }
    let unit = dir / len;
    let margin_x = (rect.width() * 0.5 - 42.0).max(8.0);
    let margin_y = (rect.height() * 0.5 - 52.0).max(8.0);
    let scale = (unit.x.abs() / margin_x)
        .max(unit.y.abs() / margin_y)
        .max(1e-4);
    let tip = rect.center() + unit / scale;
    let perp = vec2(-unit.y, unit.x);
    let style = telegraph_style(enemy.behavior, enemy.counter_crit_window_ticks, time_s);
    let poly = vec![
        tip + unit * 7.0,
        tip - unit * 6.0 + perp * 6.5,
        tip - unit * 6.0 - perp * 6.5,
    ];
    painter.add(Shape::convex_polygon(
        poly,
        with_alpha(style.ring_color, 210),
        Stroke::new(1.0, Color32::from_black_alpha(180)),
    ));
}

// ============================================================================
// Starter Camp Anchoring Around Fernbank Player Spawn
// ============================================================================

/// Anchor the default Fernbank encounter camp (4 hostile enemies, workbench, and
/// 3 gather nodes) directly around the player's actual world spawn so enemies are
/// immediately visible 13–24 m ahead on the beach/path at launch.
pub fn anchor_starter_camp_around_player(
    director: &mut FernbankEncounterDirector,
    player_pos: Vec3,
    forward_xz: Vec3,
    floor_at: impl Fn(f32, f32, f32) -> f32,
) {
    let fwd = forward_xz.with_y(0.0).normalize_or(Vec3::NEG_Z);
    let right = fwd.cross(Vec3::Y).normalize_or(Vec3::X);

    let place = |ahead_m: f32, right_m: f32| -> [f32; 3] {
        let xz = player_pos + fwd * ahead_m + right * right_m;
        let y = floor_at(xz.x, xz.z, player_pos.y);
        let safe_y = if y.is_finite() { y } else { player_pos.y };
        [xz.x, safe_y, xz.z]
    };

    // Place the 4 starter enemies in a readable semicircular patrol arc 13–24 m ahead.
    const ENEMY_LAYOUT: [((f32, f32), (f32, f32)); 4] = [
        // 0: BanditRaider — front-left beach patrol (~13.5 m ahead)
        ((13.5, -2.5), (14.5, 3.0)),
        // 1: ShieldSentinel — guarding the right-hand path (~18.0 m ahead)
        ((18.0, 4.5), (16.5, 7.5)),
        // 2: WildWolf — prowling the left flank (~16.0 m ahead)
        ((16.0, -7.5), (20.0, -5.0)),
        // 3: CoastalStalker — further down the path (~24.0 m ahead)
        ((24.0, 1.5), (22.5, -3.5)),
    ];

    for (idx, enemy) in director.enemies.values_mut().enumerate() {
        let ((a0, r0), (a1, r1)) = ENEMY_LAYOUT[idx % ENEMY_LAYOUT.len()];
        let p0 = place(a0, r0);
        let p1 = place(a1, r1);
        enemy.position = p0;
        enemy.patrol_waypoints = vec![p0, p1];
        enemy.patrol_index = 0;
        let to_player = (player_pos - Vec3::from_array(p0))
            .with_y(0.0)
            .normalize_or(-fwd);
        enemy.facing = to_player.to_array();
    }

    // Place the camp workbench 4.5 m ahead-right and resource nodes 6–10 m around spawn.
    for wb in director.workbenches.values_mut() {
        wb.position = place(4.5, 3.2);
    }
    const NODE_LAYOUT: [(f32, f32); 3] = [(7.5, -4.2), (9.0, 5.2), (6.0, -1.8)];
    for (idx, node) in director.resource_nodes.values_mut().enumerate() {
        let (a, r) = NODE_LAYOUT[idx % NODE_LAYOUT.len()];
        node.position = place(a, r);
    }

    director.player.position = player_pos.to_array();
    director.player.facing = fwd.to_array();
}

// ============================================================================
// Player Combat Animation Pose State (3P Visible Slash / Parry / Recoil)
// ============================================================================

/// Active combat animation action driving procedural 3P character motion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CombatPoseAction {
    MeleeSlash { combo_step: u8 },
    ParryGuard,
    PerfectParryFlare,
    VoyagerRecoil,
}

/// Procedural root & upper-body pose impulse sampled by `HyperActor` in `--fernbank`.
///
/// All values are zero/neutral when idle. In `HyperActor`'s local space:
/// `+X` is forward, `+Y` is up, `+Z` is right.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CombatPoseImpulse {
    /// Forward/backward root lunge offset in meters (`+` forward, `-` brace/recoil).
    pub lunge_m: f32,
    /// Root & spine yaw twist in radians.
    pub yaw_twist_rad: f32,
    /// Forward torso lean in radians (`+` lean forward into strike, `-` recoil back).
    pub pitch_lean_rad: f32,
    /// Right arm swing/raise in radians (melee slash or weapon aim kick).
    pub right_arm_swing_rad: f32,
    /// Right arm sweep across body in radians.
    pub right_arm_sweep_rad: f32,
    /// Left arm guard raise in radians (parry/block stance).
    pub left_arm_guard_rad: f32,
}

/// Tracks live Fernbank player combat animation pulses (`Q` slash, `E` parry, `LMB` recoil).
#[derive(Debug, Default, Clone)]
pub struct PlayerCombatPoseState {
    active: Option<(CombatPoseAction, f32, f32)>, // (action, elapsed_s, duration_s)
    guard_held: bool,
    guard_blend: f32,
}

impl PlayerCombatPoseState {
    /// Create an idle combat pose state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reset all active poses (e.g. on teleport or scene restart).
    pub fn reset(&mut self) {
        self.active = None;
        self.guard_held = false;
        self.guard_blend = 0.0;
    }

    /// Trigger a visible 3-hit melee combo lunge & slash (`Q`).
    pub fn trigger_melee_slash(&mut self, combo_step: u8) {
        let step = combo_step.clamp(1, 3);
        let duration = if step == 3 { 0.42 } else { 0.32 };
        self.active = Some((
            CombatPoseAction::MeleeSlash { combo_step: step },
            0.0,
            duration,
        ));
    }

    /// Trigger or release the timed guard / parry stance (`E`).
    pub fn trigger_parry_guard(&mut self, held: bool) {
        self.guard_held = held;
        if held {
            self.guard_blend = self.guard_blend.max(0.65);
            self.active = Some((CombatPoseAction::ParryGuard, 0.0, 0.36));
        }
    }

    /// Trigger a crisp counter-flare pose on a successful perfect parry.
    pub fn trigger_perfect_parry(&mut self) {
        self.active = Some((CombatPoseAction::PerfectParryFlare, 0.0, 0.34));
    }

    /// Trigger a sharp carbine recoil & aim-kick impulse (`LMB`).
    pub fn trigger_voyager_recoil(&mut self) {
        self.active = Some((CombatPoseAction::VoyagerRecoil, 0.0, 0.18));
    }

    /// Advance active combat pose timers by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        if let Some((action, elapsed, duration)) = self.active {
            let next = elapsed + dt;
            if next >= duration {
                self.active = None;
            } else {
                self.active = Some((action, next, duration));
            }
        }
        let target_guard = if self.guard_held { 1.0 } else { 0.0 };
        let rate = if self.guard_held { 14.0 } else { 9.0 };
        let alpha = 1.0 - (-dt * rate).exp();
        self.guard_blend += (target_guard - self.guard_blend) * alpha;
        if !self.guard_held && self.guard_blend < 0.01 {
            self.guard_blend = 0.0;
        }
    }

    /// Sample the combined procedural pose impulse, or `None` when completely idle.
    #[must_use]
    pub fn sample_impulse(&self) -> Option<CombatPoseImpulse> {
        let mut out = CombatPoseImpulse::default();
        let mut any = false;

        if self.guard_blend > 0.01 {
            let g = self.guard_blend.clamp(0.0, 1.0);
            out.lunge_m -= 0.10 * g;
            out.yaw_twist_rad -= 0.34 * g;
            out.pitch_lean_rad += 0.10 * g;
            out.left_arm_guard_rad += 1.15 * g;
            out.right_arm_swing_rad += 0.45 * g;
            any = true;
        }

        if let Some((action, elapsed, duration)) = self.active {
            let u = (elapsed / duration.max(1e-4)).clamp(0.0, 1.0);
            // Smooth attack-and-recover bell envelope: fast rise, clean ease-out.
            let bell = (u * std::f32::consts::PI).sin().powf(0.85);
            match action {
                CombatPoseAction::MeleeSlash { combo_step } => {
                    let sign = if combo_step % 2 == 0 { -1.0 } else { 1.0 };
                    let heavy = if combo_step == 3 { 1.35 } else { 1.0 };
                    // Sweep goes from windup (-0.6) through strike (+1.0)
                    let sweep = ((u * 1.65).min(1.0) * 2.0 - 0.65) * sign;
                    out.lunge_m += 0.36 * heavy * bell;
                    out.yaw_twist_rad += 0.62 * heavy * sweep * bell;
                    out.pitch_lean_rad += 0.24 * heavy * bell;
                    out.right_arm_swing_rad += 1.35 * heavy * bell;
                    out.right_arm_sweep_rad += 1.10 * sweep * bell;
                }
                CombatPoseAction::ParryGuard => {
                    out.lunge_m -= 0.08 * bell;
                    out.yaw_twist_rad -= 0.28 * bell;
                    out.left_arm_guard_rad += 0.55 * bell;
                    out.right_arm_swing_rad += 0.35 * bell;
                }
                CombatPoseAction::PerfectParryFlare => {
                    out.lunge_m += 0.18 * bell;
                    out.yaw_twist_rad += 0.48 * bell;
                    out.left_arm_guard_rad += 1.35 * bell;
                    out.right_arm_swing_rad += 0.95 * bell;
                }
                CombatPoseAction::VoyagerRecoil => {
                    let kick = (1.0 - u) * (1.0 - u);
                    out.lunge_m -= 0.11 * kick;
                    out.pitch_lean_rad -= 0.16 * kick;
                    out.yaw_twist_rad += 0.18 * bell;
                    out.right_arm_swing_rad += 0.85 * bell + 0.35 * kick;
                    out.left_arm_guard_rad += 0.42 * bell;
                }
            }
            any = true;
        }

        any.then_some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::proj;

    fn test_clip_looking_neg_z() -> Mat4 {
        let proj = proj::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 200.0);
        // Camera at (0, 2, 0) looking down -Z
        let view = Mat4::from_translation(Vec3::new(0.0, -2.0, 0.0));
        proj * view
    }

    #[test]
    fn fernbank_enemies_projection_and_culling() {
        let clip = test_clip_looking_neg_z();
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 720.0));

        // Directly ahead at 15 m should project near viewport center.
        let ahead = project_world_point(
            clip,
            rect,
            Vec3::new(0.0, 2.0, -15.0),
            MAX_ENEMY_RENDER_DIST_M,
        )
        .expect("enemy 15m ahead must project");
        assert!(ahead.in_viewport);
        assert!((ahead.screen.x - 640.0).abs() < 2.0);
        assert!((ahead.screen.y - 360.0).abs() < 2.0);

        // Behind camera must be culled.
        assert!(
            project_world_point(
                clip,
                rect,
                Vec3::new(0.0, 2.0, 10.0),
                MAX_ENEMY_RENDER_DIST_M
            )
            .is_none()
        );

        // Beyond max distance must be culled.
        assert!(
            project_world_point(
                clip,
                rect,
                Vec3::new(0.0, 2.0, -(MAX_ENEMY_RENDER_DIST_M + 20.0)),
                MAX_ENEMY_RENDER_DIST_M
            )
            .is_none()
        );

        // Non-finite world coordinates must never panic or project.
        assert!(
            project_world_point(
                clip,
                rect,
                Vec3::new(f32::NAN, 0.0, -10.0),
                MAX_ENEMY_RENDER_DIST_M
            )
            .is_none()
        );
    }

    #[test]
    fn fernbank_enemies_telegraph_state_colors_and_callouts() {
        let patrol = telegraph_style(EnemyAiBehavior::Patrolling, 0, 1.0);
        assert_eq!(patrol.badge, "PATROL");
        assert!(patrol.ring_color.r() > 200 && patrol.ring_color.g() > 150); // Amber
        assert!(patrol.urgent_callout.is_none());

        let windup = telegraph_style(
            EnemyAiBehavior::Telegraphing {
                ticks_remaining: 20,
            },
            0,
            1.0,
        );
        assert_eq!(windup.badge, "WINDUP");
        assert!(windup.ring_color.r() > 230 && windup.ring_color.g() < 90); // Crimson
        assert_eq!(windup.urgent_callout, Some("! PARRY [E]"));

        let staggered = telegraph_style(EnemyAiBehavior::Staggered, 30, 1.0);
        assert_eq!(staggered.badge, "STAGGERED");
        assert!(staggered.ring_color.g() > 200 && staggered.ring_color.b() > 200); // Cyan
        assert!(staggered.accent_color.r() > 230 && staggered.accent_color.g() > 200); // Gold
        assert!(staggered.urgent_callout.is_some());

        let defeated = telegraph_style(EnemyAiBehavior::Defeated, 0, 1.0);
        assert_eq!(defeated.badge, "DEFEATED");
    }

    #[test]
    fn fernbank_enemies_starter_camp_anchors_within_visible_range_ahead() {
        let mut dir = FernbankEncounterDirector::default_fernbank_zone(42);
        let player_pos = Vec3::new(142.0, 12.5, -88.0);
        let fwd = Vec3::new(0.0, 0.0, -1.0);
        anchor_starter_camp_around_player(&mut dir, player_pos, fwd, |_x, _z, y| y + 0.5);

        assert_eq!(dir.enemies.len(), 4);
        for enemy in dir.enemies.values() {
            let pos = Vec3::from_array(enemy.position);
            let dist = pos.distance(player_pos);
            assert!(
                (12.0..=28.0).contains(&dist),
                "starter enemy should be within 12..=28m of player spawn (got {dist:.2}m)"
            );
            let ahead = (pos - player_pos).dot(fwd);
            assert!(
                ahead > 10.0,
                "starter enemy should be visibly ahead of player spawn (ahead={ahead:.2}m)"
            );
            assert!((pos.y - (player_pos.y + 0.5)).abs() < 1e-4);
        }
    }

    #[test]
    fn fernbank_enemies_combat_pose_triggers_and_decays_cleanly() {
        let mut pose = PlayerCombatPoseState::new();
        assert!(pose.sample_impulse().is_none());

        // 1. Melee combo slash produces forward lunge and arm swing, then decays to None.
        pose.trigger_melee_slash(1);
        pose.step(0.08);
        let slash = pose.sample_impulse().expect("melee slash must be active");
        assert!(slash.lunge_m > 0.15, "slash should lunge forward");
        assert!(
            slash.right_arm_swing_rad > 0.5,
            "slash should swing right arm"
        );
        for _ in 0..40 {
            pose.step(0.02);
        }
        assert!(pose.sample_impulse().is_none(), "slash must decay to idle");

        // 2. Parry guard stays active while held and decays once released.
        pose.trigger_parry_guard(true);
        pose.step(0.05);
        let guard = pose.sample_impulse().expect("parry guard must be active");
        assert!(
            guard.left_arm_guard_rad > 0.6,
            "parry should raise left guard arm"
        );
        pose.trigger_parry_guard(false);
        for _ in 0..80 {
            pose.step(0.02);
        }
        assert!(
            pose.sample_impulse().is_none(),
            "released guard must decay to idle"
        );

        // 3. Voyager recoil kicks back cleanly and decays rapidly.
        pose.trigger_voyager_recoil();
        pose.step(0.02);
        let recoil = pose.sample_impulse().expect("recoil must be active");
        assert!(
            recoil.lunge_m < -0.02,
            "recoil should kick slightly backward"
        );
        assert!(
            recoil.pitch_lean_rad < -0.02,
            "recoil should pitch torso slightly back"
        );
        for _ in 0..20 {
            pose.step(0.02);
        }
        assert!(pose.sample_impulse().is_none(), "recoil must decay to idle");
    }

    #[test]
    fn fernbank_enemies_overlay_paints_live_and_defeated_states_without_panic() {
        let clip = test_clip_looking_neg_z();
        let eye = Vec3::new(0.0, 2.0, 0.0);
        let player_pos = Vec3::new(0.0, 0.0, 0.0);
        let mut overlay = FernbankEnemyOverlay::new();

        let mut enemies = vec![
            EnemyVisualSnapshot {
                id: 1,
                archetype: EnemyArchetype::BanditRaider,
                position: Vec3::new(-2.0, 0.0, -14.0),
                facing: Vec3::Z,
                health: 80.0,
                max_health: 80.0,
                behavior: EnemyAiBehavior::Telegraphing {
                    ticks_remaining: 15,
                },
                blocking: false,
                counter_crit_window_ticks: 0,
            },
            EnemyVisualSnapshot {
                id: 2,
                archetype: EnemyArchetype::ShieldSentinel,
                position: Vec3::new(3.0, 0.0, -18.0),
                facing: Vec3::Z,
                health: 100.0,
                max_health: 130.0,
                behavior: EnemyAiBehavior::Staggered,
                blocking: true,
                counter_crit_window_ticks: 24,
            },
            EnemyVisualSnapshot {
                id: 3,
                archetype: EnemyArchetype::WildWolf,
                position: Vec3::new(-5.0, 0.0, -16.0),
                facing: Vec3::Z,
                health: 45.0,
                max_health: 45.0,
                behavior: EnemyAiBehavior::Patrolling,
                blocking: false,
                counter_crit_window_ticks: 0,
            },
        ];

        let ctx = egui::Context::default();
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 720.0))),
            ..Default::default()
        };
        let mut out1 = ctx.run_ui(raw.clone(), |ui| {
            overlay.paint_enemies(ui, clip, eye, player_pos, 1.0, &enemies);
        });
        assert!(
            !out1.shapes.is_empty(),
            "live enemies must emit painted shapes"
        );
        out1.textures_delta.clear();

        // Defeat enemy 1 and verify dissolving fade spawns cleanly.
        enemies[0].health = 0.0;
        enemies[0].behavior = EnemyAiBehavior::Defeated;
        let mut out2 = ctx.run_ui(raw, |ui| {
            overlay.paint_enemies(ui, clip, eye, player_pos, 1.05, &enemies);
        });
        out2.textures_delta.clear();
        assert_eq!(overlay.active_defeat_fades(), 1);
    }
}
