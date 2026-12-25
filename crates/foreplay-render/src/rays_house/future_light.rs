// SPDX-License-Identifier: MPL-2.0
//! Light from the future: trace a known coming moment before it is on screen.
//!
//! An engine often knows what the next frames hold: a camera cut in a cutscene, a lamp on a
//! timer, a replay. For such a moment a second [`super::pipeline::RayPipeline`] renders the
//! coming view with a share of each frame's rays and keeps what it finds. When the moment
//! arrives, its history takes the place of the live one, so the first frame starts with many
//! samples per pixel instead of one.
//!
//! A wrong guess costs rays and little else: a history that is never adopted is never shown, one
//! gathered under other lights is refused, and an adopted one goes through the same reprojection
//! and surface checks as any other.
//!
//! [`SampleWindow`] splits the pixels, so live view and coming view together trace as many rays
//! per frame as the live view alone did.

use bevy_math::{Mat4, Vec3};

use crate::unified_pipeline::{UnifiedReadbackMode, UnifiedRenderFrameInput, UnifiedSceneRenderer};
use crate::wgpu_backend::{RenderHardwareError, WgpuRenderDevice};
use crate::{ClusteredLight3D, PerspectiveCamera3D};

/// The share of the pixels that trace rays in one frame, as a range of dither ranks `0..=255`.
/// The other pixels keep their history. In the live view, pixels without usable history always
/// trace; the coming view never exceeds its share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleWindow {
    first: u8,
    last: u8,
    strict: bool,
}

impl SampleWindow {
    /// Split a frame's rays: the first window gets `1 - future_share` of the pixels (live
    /// view), the second `future_share` (coming view). Shares are kept within 1/256..=255/256.
    #[must_use]
    pub fn split(future_share: f32) -> (Self, Self) {
        let share = if future_share.is_finite() {
            future_share
        } else {
            0.0
        };
        let future = (share * 256.0).round().clamp(1.0, 255.0) as u16;
        let live_last = (255 - future) as u8;
        (
            Self {
                first: 0,
                last: live_last,
                strict: false,
            },
            Self {
                first: live_last + 1,
                last: 255,
                strict: true,
            },
        )
    }

    /// Share of the pixels inside the window.
    #[must_use]
    pub fn share(self) -> f32 {
        f32::from(u16::from(self.last) - u16::from(self.first) + 1) / 256.0
    }

    /// Bit 11 and bits 16..=31 of the ray pipeline's flag word. The window `0..=0` would read as "off", so
    /// it is widened to two ranks.
    #[must_use]
    pub(crate) fn flag_bits(self) -> u32 {
        (u32::from(self.strict) << 11)
            | (u32::from(self.first) << 16)
            | (u32::from(self.last.max(1)) << 24)
    }
}

/// Gathers light for one coming moment and hands it to the live renderer when it arrives.
///
/// ```text
/// every frame until the moment:  future.trace(&mut live, device, &coming_input)?;
///                                live.render_frame(device, &input)?;
/// at the moment:                 future.adopt(&mut live, &mut input);
///                                live.render_frame(device, &input)?;
/// if it will not happen:         future.cancel(&mut live);
/// ```
#[derive(Debug)]
pub struct FutureLight {
    scout: UnifiedSceneRenderer,
    share: f32,
    /// What the scout last traced: the camera and model matrices of the coming moment.
    view: Option<(PerspectiveCamera3D, Vec<Mat4>)>,
    lights: Vec<ClusteredLight3D>,
    frames: u32,
}

impl FutureLight {
    /// `share` of each frame's rays goes to the coming moment while one is being traced.
    #[must_use]
    pub fn new(render_device: Option<&WgpuRenderDevice>, share: f32) -> Self {
        Self {
            scout: UnifiedSceneRenderer::new(render_device),
            share,
            view: None,
            lights: Vec::new(),
            frames: 0,
        }
    }

    /// Frames traced so far for the coming moment.
    #[must_use]
    pub fn frames(&self) -> u32 {
        self.frames
    }

    /// The renderer that holds the coming view (tools and tests).
    pub fn scout_mut(&mut self) -> &mut UnifiedSceneRenderer {
        &mut self.scout
    }

    /// Spend this frame's future share on `coming`, the best current guess of the frame input
    /// at the moment. Call it once per frame, before `live` renders. The guess may change
    /// between calls: what was gathered is reprojected into the new view.
    ///
    /// The scene must be drawn by Rays House with the denoiser on, and without content attached
    /// to the live ray pipeline itself (causal scene, sun bake, relightable splats, custom
    /// denoiser weights): the coming view would lack it.
    pub fn trace(
        &mut self,
        live: &mut UnifiedSceneRenderer,
        render_device: Option<&WgpuRenderDevice>,
        coming: &UnifiedRenderFrameInput,
    ) -> Result<(), RenderHardwareError> {
        if !coming.config.rays.enable_foreplay_denoiser {
            return Err(RenderHardwareError::Execution(
                "future light needs the Rays House denoiser".into(),
            ));
        }
        if live.ray_pipeline_mut().has_attached_content() {
            return Err(RenderHardwareError::Execution(
                "future light does not carry content attached to the live ray pipeline yet".into(),
            ));
        }
        let (live_window, future_window) = SampleWindow::split(self.share);
        live.ray_pipeline_mut().set_sample_window(Some(live_window));
        let scout_rays = self.scout.ray_pipeline_mut();
        scout_rays.share_shaders_from(live.ray_pipeline_mut());
        scout_rays.set_sample_window(Some(future_window));

        let models: Vec<Mat4> = coming.draw_items.iter().map(|d| d.model_matrix).collect();
        let same_view = self
            .view
            .as_ref()
            .is_some_and(|(cam, m)| *cam == coming.camera && *m == models);
        if same_view {
            // The surfaces are already there: only rays, no raster.
            self.scout.retrace_rays(render_device, coming)?;
        } else {
            let mut input = coming.clone();
            input.prev_camera = self.view.as_ref().map(|(cam, _)| *cam);
            input.config.readback_mode = UnifiedReadbackMode::ZeroCopyGpuOnly;
            input.config.enable_taa = false;
            input.config.enable_ssr = false;
            input.config.enable_ssgi = false;
            input.config.enable_sss = false;
            input.config.enable_volumetric_fog = false;
            self.scout.render_frame(render_device, &input)?;
            if let Some((device, queue)) =
                render_device.and_then(|rd| Some((rd.device()?, rd.queue()?)))
                && self.view.is_none()
            {
                self.scout.ray_pipeline_mut().copy_learned_light_from(
                    device,
                    queue,
                    live.ray_pipeline_mut(),
                );
            }
            self.view = Some((coming.camera, models));
        }
        self.lights.clone_from(&coming.lights);
        self.frames += 1;
        Ok(())
    }

    /// The moment is now: `live` continues from the gathered history, and `input` (this frame's
    /// input) is told where the camera and the objects were in it. Returns `false`, changing
    /// nothing but the ray budget, when nothing was gathered or it was gathered under lights
    /// that differ too much from `input`'s: old light would then hurt more than it helps.
    pub fn adopt(
        &mut self,
        live: &mut UnifiedSceneRenderer,
        input: &mut UnifiedRenderFrameInput,
    ) -> bool {
        let lights_match = light_mismatch(&self.lights, &input.lights) <= MAX_LIGHT_MISMATCH;
        let Some((camera, models)) = self.view.take().filter(|_| lights_match) else {
            self.cancel(live);
            return false;
        };
        live.swap_ray_pipelines(&mut self.scout);
        input.prev_camera = Some(camera);
        if models.len() == input.draw_items.len() {
            input
                .draw_item_extras
                .resize(input.draw_items.len(), Default::default());
            for ((extra, item), model) in input
                .draw_item_extras
                .iter_mut()
                .zip(&input.draw_items)
                .zip(models)
            {
                extra.prev_model_matrix = (model != item.model_matrix).then_some(model);
            }
        }
        self.cancel(live);
        true
    }

    /// The moment will not happen: drop what was gathered and give the live view all rays back.
    pub fn cancel(&mut self, live: &mut UnifiedSceneRenderer) {
        live.ray_pipeline_mut().set_sample_window(None);
        self.scout.reset_temporal_history();
        self.view = None;
        self.frames = 0;
    }
}

const MAX_LIGHT_MISMATCH: f32 = 0.1;

/// How much light changed places, colour or strength between two sets, as a share of the second.
fn light_mismatch(guess: &[ClusteredLight3D], real: &[ClusteredLight3D]) -> f32 {
    let power = |l: &ClusteredLight3D| Vec3::from(l.color) * l.energy;
    let total: f32 = real.iter().map(|l| power(l).element_sum()).sum();
    let mut off = 0.0;
    for i in 0..guess.len().max(real.len()) {
        off += match (guess.get(i), real.get(i)) {
            (Some(a), Some(b)) => {
                let moved = Vec3::from(a.position).distance(Vec3::from(b.position)) > 0.5
                    || Vec3::from(a.direction).dot(Vec3::from(b.direction)) < 0.97;
                if moved || a.light_type != b.light_type {
                    power(a).element_sum() + power(b).element_sum()
                } else {
                    (power(a) - power(b)).abs().element_sum()
                }
            }
            (Some(l), None) | (None, Some(l)) => power(l).element_sum(),
            (None, None) => 0.0,
        };
    }
    if total > 0.0 { off / total } else { off }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_covers_every_rank_once() {
        for share in [0.0, 0.01, 0.25, 0.35, 0.5, 0.99, 1.0, f32::NAN] {
            let (live, future) = SampleWindow::split(share);
            assert_eq!(live.first, 0);
            assert_eq!(future.last, 255);
            assert_eq!(u16::from(live.last) + 1, u16::from(future.first));
            assert!((live.share() + future.share() - 1.0).abs() < 1e-6);
        }
        let (live, future) = SampleWindow::split(0.25);
        assert_eq!((live.share(), future.share()), (0.75, 0.25));
    }

    #[test]
    fn only_a_real_light_change_counts_as_a_wrong_guess() {
        let light =
            |x: f32, e: f32| ClusteredLight3D::point([x, 2.0, 0.0], [1.0; 3], e, 10.0, true);
        let real = [light(0.0, 5.0), light(3.0, 5.0)];
        assert_eq!(light_mismatch(&real, &real), 0.0);
        assert!(light_mismatch(&[light(0.1, 5.2), light(3.0, 5.0)], &real) < MAX_LIGHT_MISMATCH);
        assert!(light_mismatch(&[light(0.0, 5.0)], &real) > MAX_LIGHT_MISMATCH);
        assert!(light_mismatch(&[light(0.0, 5.0), light(-3.0, 5.0)], &real) > MAX_LIGHT_MISMATCH);
        assert!(light_mismatch(&[], &real) > MAX_LIGHT_MISMATCH);
        assert_eq!(light_mismatch(&[], &[]), 0.0);
    }
}
