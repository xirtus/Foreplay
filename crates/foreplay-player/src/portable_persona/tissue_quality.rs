// SPDX-License-Identifier: MPL-2.0

use std::collections::BTreeSet;

use bevy_math::Vec3;
use foreplay_ir::NodeId;
use foreplay_render::PerspectiveCamera3D;

const PREWARM_TICKS: u8 = 5;
const BLEND_TICKS: u8 = 8;

/// Global close-up admission limits for camera-driven portable Persona playback.
#[derive(Clone, Copy, Debug)]
pub struct PersonaTissueBudget {
    pub promote_px: f32,
    pub retain_px: f32,
    pub max_close_up_actors: usize,
    /// A deterministic per-tick limit on estimated constraint work, including prewarming.
    pub max_work_units: u32,
}

impl Default for PersonaTissueBudget {
    fn default() -> Self {
        Self {
            promote_px: 112.0,
            retain_px: 88.0,
            max_close_up_actors: 4,
            max_work_units: 32_000,
        }
    }
}

impl PersonaTissueBudget {
    pub(super) fn valid(self) -> bool {
        self.retain_px.is_finite()
            && self.promote_px.is_finite()
            && self.retain_px > 0.0
            && self.promote_px > self.retain_px
    }
}

/// Current presentation and estimated cost for an actor with a portable tissue profile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PersonaTissueQuality {
    pub close_up_weight: f32,
    pub simulating_close_up: bool,
    pub close_up_work_units: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TissueView {
    pub camera: PerspectiveCamera3D,
    pub viewport_height: u32,
}

impl TissueView {
    pub fn camera_cut_from(self, previous: Self) -> bool {
        self.camera.position.distance(previous.camera.position) > 4.0
            || self.camera.rotation.dot(previous.camera.rotation).abs() < 0.923_879_5
            || (self.camera.fov_y_radians - previous.camera.fov_y_radians).abs() > 0.35
    }

    /// Conservative vertical footprint of the authored, actor-transformed bounding sphere.
    pub fn projected_diameter(self, center: Vec3, radius: f32) -> Option<f32> {
        let camera = self.camera;
        if self.viewport_height == 0
            || !center.is_finite()
            || !radius.is_finite()
            || radius <= 0.0
            || !camera.position.is_finite()
            || !camera.rotation.is_finite()
            || (camera.rotation.length_squared() - 1.0).abs() > 1e-3
            || !(1e-4..std::f32::consts::PI - 1e-4).contains(&camera.fov_y_radians)
            || !camera.aspect_ratio.is_finite()
            || camera.aspect_ratio <= 0.0
            || !camera.near.is_finite()
            || !camera.far.is_finite()
            || camera.near <= 0.0
            || camera.far <= camera.near
        {
            return None;
        }
        let local = camera.rotation.conjugate() * (center - camera.position);
        let depth = -local.z;
        let vertical = (camera.fov_y_radians * 0.5).tan();
        let horizontal = vertical * camera.aspect_ratio;
        if !local.is_finite()
            || !horizontal.is_finite()
            || depth + radius < camera.near
            || depth - radius > camera.far
            || local.x.abs() > depth * horizontal + radius * horizontal.hypot(1.0)
            || local.y.abs() > depth * vertical + radius * vertical.hypot(1.0)
        {
            return None;
        }
        let viewport = self.viewport_height as f32;
        Some((radius / ((depth - radius).max(camera.near) * vertical) * viewport).min(viewport))
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Candidate {
    pub id: NodeId,
    pub projected_px: f32,
    pub work: u32,
}

#[derive(Debug, Default)]
pub(super) struct QualitySelector {
    pub view: Option<TissueView>,
    pub budget: PersonaTissueBudget,
    selected: BTreeSet<NodeId>,
    camera_cut: bool,
}

impl QualitySelector {
    pub fn set_view(&mut self, view: TissueView, camera_cut: bool) {
        self.camera_cut |= camera_cut || self.view.is_some_and(|old| view.camera_cut_from(old));
        self.view = Some(view);
    }

    pub fn select(&mut self, candidates: impl Iterator<Item = Candidate>) -> bool {
        let cut = std::mem::take(&mut self.camera_cut);
        if cut {
            self.selected.clear();
        }
        let mut ranked: Vec<_> = candidates
            .filter_map(|candidate| {
                let retained = self.selected.contains(&candidate.id);
                let minimum = if retained {
                    self.budget.retain_px
                } else {
                    self.budget.promote_px
                };
                if !candidate.projected_px.is_finite()
                    || candidate.projected_px < minimum
                    || candidate.work == 0
                {
                    return None;
                }
                let bias = if retained { 1.15 } else { 1.0 };
                Some((candidate.projected_px * bias, candidate))
            })
            .collect();
        ranked.sort_unstable_by(|(lhs_score, lhs), (rhs_score, rhs)| {
            rhs_score
                .total_cmp(lhs_score)
                .then_with(|| lhs.id.cmp(&rhs.id))
        });
        self.selected.clear();
        let mut remaining = self.budget.max_work_units;
        for (_, actor) in ranked {
            if self.selected.len() == self.budget.max_close_up_actors {
                break;
            }
            if actor.work <= remaining {
                remaining -= actor.work;
                self.selected.insert(actor.id);
            }
        }
        cut
    }

    pub fn selected(&self, id: NodeId) -> bool {
        self.selected.contains(&id)
    }
}

/// State in fixed simulation ticks. An outgoing cage stops solving immediately.
/// Its last field remains available for the presentation fade.
#[derive(Debug)]
pub(super) struct QualityHandoff {
    blend: u8,
    prewarm: u8,
    active: bool,
}

impl Default for QualityHandoff {
    fn default() -> Self {
        // A scene may have been intentionally advanced headless before attaching a view.
        Self {
            blend: BLEND_TICKS,
            prewarm: 0,
            active: true,
        }
    }
}

impl QualityHandoff {
    /// Return whether to advance the cage and whether a fresh cage must be seeded.
    pub fn tick(&mut self, requested: bool, discontinuous: bool) -> (bool, bool) {
        if discontinuous {
            self.blend = 0;
            self.prewarm = 0;
            self.active = false;
        }
        if !requested {
            self.active = false;
            self.prewarm = 0;
            self.blend = self.blend.saturating_sub(1);
            return (false, false);
        }
        if !self.active {
            if self.blend > 0 {
                self.blend -= 1;
                return (false, false);
            }
            self.active = true;
            self.prewarm = PREWARM_TICKS;
            return (true, true);
        }
        if self.prewarm > 0 {
            self.prewarm -= 1;
        } else {
            self.blend = (self.blend + 1).min(BLEND_TICKS);
        }
        (true, false)
    }

    pub fn blend(&self) -> f32 {
        f32::from(self.blend) / f32::from(BLEND_TICKS)
    }

    pub fn active(&self) -> bool {
        self.active
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(id: u32, projected_px: f32, work: u32) -> Candidate {
        Candidate {
            id: NodeId::new(id, 1).unwrap(),
            projected_px,
            work,
        }
    }

    #[test]
    fn selector_hysteresis_stable_ties_and_strict_budget() {
        let mut selector = QualitySelector {
            budget: PersonaTissueBudget {
                max_close_up_actors: 2,
                max_work_units: 10,
                ..Default::default()
            },
            ..Default::default()
        };
        let a = candidate(1, 128.0, 5);
        let b = candidate(2, 128.0, 5);
        let c = candidate(3, 140.0, 11);
        let d = candidate(4, 128.0, 5);
        selector.select([d, c, b, a].into_iter());
        assert_eq!(selector.selected, [a.id, b.id].into_iter().collect());
        selector.select([candidate(1, 100.0, 5), b, candidate(4, 113.0, 5)].into_iter());
        assert!(selector.selected(a.id));
        selector.select([candidate(1, 80.0, 5), b, d].into_iter());
        assert!(!selector.selected(a.id));
        assert!(selector.selected(d.id));
        selector.budget.max_work_units = 0;
        selector.select([a, b].into_iter());
        assert!(selector.selected.is_empty());
    }

    #[test]
    fn near_frustum_and_cut_reset_eligibility() {
        let view = TissueView {
            camera: PerspectiveCamera3D::new(Vec3::ZERO, 60.0, 1.0),
            viewport_height: 720,
        };
        assert!(view.projected_diameter(Vec3::NEG_Z * 3.0, 0.5).unwrap() > 112.0);
        assert!(view.projected_diameter(Vec3::Z * 3.0, 0.5).is_none());
        assert!(
            view.projected_diameter(Vec3::new(10.0, 0.0, -3.0), 0.5)
                .is_none()
        );
        assert!(view.projected_diameter(Vec3::ZERO, f32::NAN).is_none());
        let mut selector = QualitySelector::default();
        selector.set_view(view, false);
        selector.select([candidate(1, 128.0, 1)].into_iter());
        let cut = TissueView {
            camera: PerspectiveCamera3D::new(Vec3::X * 5.0, 60.0, 1.0),
            ..view
        };
        selector.set_view(cut, false);
        assert!(selector.select([candidate(1, 100.0, 1)].into_iter()));
        assert!(selector.selected.is_empty());
    }

    #[test]
    fn handoff_is_cold_after_cut_and_descends_without_cage_work() {
        let mut handoff = QualityHandoff::default();
        assert_eq!(handoff.tick(false, false), (false, false));
        assert_eq!(handoff.blend(), 0.875);
        assert_eq!(handoff.tick(true, true), (true, true));
        assert_eq!(handoff.blend(), 0.0);
        for _ in 0..PREWARM_TICKS {
            assert_eq!(handoff.tick(true, false), (true, false));
            assert_eq!(handoff.blend(), 0.0);
        }
        for i in 1..=BLEND_TICKS {
            assert_eq!(handoff.tick(true, false), (true, false));
            assert_eq!(handoff.blend(), f32::from(i) / f32::from(BLEND_TICKS));
        }
        for i in (0..BLEND_TICKS).rev() {
            assert_eq!(handoff.tick(false, false), (false, false));
            assert_eq!(handoff.blend(), f32::from(i) / f32::from(BLEND_TICKS));
        }
        assert_eq!(handoff.tick(true, false), (true, true));
        assert_eq!(handoff.blend(), 0.0);
    }
}
