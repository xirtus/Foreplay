// SPDX-License-Identifier: MPL-2.0
//! One generation of required GPU passes for a single device and target format.
//! Stage is a complete key here because shader, layouts, format and MSAA are
//! constant for the lifetime of this gate. A new renderer builds a new gate.

use super::Pass;
use foreplay_core::scene_residency::{LoadingGate, Progress};
use wgpu::{Device, ErrorFilter};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum Stage {
    Sun,
    District,
    DistrictSun,
    Scene,
    Sky,
    ModelSun,
    Model,
}

impl Stage {
    const ALL: [Self; 7] = [
        Self::Sun,
        Self::District,
        Self::DistrictSun,
        Self::Scene,
        Self::Sky,
        Self::ModelSun,
        Self::Model,
    ];
}

// Native wgpu scopes report creation errors without a command submission or
// device-wide fence. Pop all scopes even if the first one found an error.
pub(crate) fn checked<T>(device: &Device, build: impl FnOnce() -> T) -> Result<T, String> {
    let internal = device.push_error_scope(ErrorFilter::Internal);
    let memory = device.push_error_scope(ErrorFilter::OutOfMemory);
    let validation = device.push_error_scope(ErrorFilter::Validation);
    let value = build();
    let errors = [
        pollster::block_on(validation.pop()),
        pollster::block_on(memory.pop()),
        pollster::block_on(internal.pop()),
    ];
    match errors.into_iter().flatten().next() {
        Some(e) => Err(e.to_string()),
        None => Ok(value),
    }
}

pub(super) struct Ready(LoadingGate<Stage, Pass, String>);

impl Ready {
    pub(super) fn prepare(
        device: &Device,
        mut build: impl FnMut(Stage) -> Result<Pass, String>,
        mut report: impl FnMut(Progress),
    ) -> Result<Self, String> {
        let mut gate = LoadingGate::default();
        // Both the color and sun passes are mandatory. In particular, a
        // missing district shader must not silently hide the waterfront.
        for stage in Stage::ALL {
            gate.request(stage, true);
        }
        report(gate.progress());
        let mut failed = None;
        while gate.prepare(1, |&stage| {
            let result = checked(device, || build(stage)).and_then(|pass| pass);
            if result.is_err() {
                failed = Some(stage);
            }
            result
        }) != 0
        {
            let status = gate.progress();
            report(status);
            if let Some(stage) = failed {
                return Err(format!(
                    "Coastal GPU {stage:?} failed ({}/{} ready): {}",
                    status.required.ready,
                    Stage::ALL.len(),
                    gate.error(&stage).unwrap()
                ));
            }
        }
        if !gate.progress().can_enter() {
            return Err("Coastal GPU pipeline preparation incomplete".into());
        }
        Ok(Self(gate))
    }

    // Cloning a wgpu handle does not compile another pipeline. Move these
    // handles into the renderers so no gate lookup occurs in a frame.
    pub(super) fn pass(&self, stage: Stage) -> Pass {
        self.0
            .ready(&stage)
            .expect("all required passes ready")
            .clone()
    }
    pub(super) fn progress(&self) -> Progress {
        self.0.progress()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Game, Graphics, Session, read_frame};
    use wgpu::TextureFormat;

    #[test]
    #[ignore = "requires native hardware and the showcase material mounts"]
    fn live_pipelines_block_invalid_color_then_render_both_styles() -> Result<(), String> {
        let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
        let adapter = gpu.adapter().ok_or("no native adapter")?.get_info();
        assert_ne!(adapter.device_type, wgpu::DeviceType::Cpu);
        let device = gpu.device().ok_or("no native device")?;
        let queue = gpu.queue().ok_or("no native queue")?;

        // The sun depth pipeline can compile. A fragment shader returning
        // floating-point color cannot write this unsigned integer attachment.
        let mut states = Vec::new();
        let bad =
            Graphics::with_progress(device, queue, TextureFormat::Rgba8Uint, |p| states.push(p));
        let error = bad.err().ok_or("invalid target accepted")?;
        assert!(error.contains("District failed"), "{error}");
        let failed = states.last().unwrap();
        assert!(!failed.can_enter());
        assert_eq!((failed.required.ready, failed.required.failed), (1, 1));
        states.clear();
        let mut graphics =
            Graphics::with_progress(device, queue, TextureFormat::Rgba8Unorm, |p| states.push(p))?;
        assert_eq!(states.len(), 8);
        for (i, state) in states.iter().enumerate() {
            let c = state.required;
            assert_eq!((c.ready, c.pending, c.failed), (i, 7 - i, 0));
            assert_eq!(state.can_enter(), i == 7);
        }
        let mut session = Session::new(Game::Driving, true)?;
        for _ in 0..430 {
            session.step(Default::default());
        }
        graphics.hidden = true;
        let frame = |graphics: &mut Graphics| {
            let hash = read_frame(graphics, device, queue, &session, |pixels, w, h| {
                assert_eq!((w, h), (1280, 720));
                Ok(pixels.iter().fold(0xcbf29ce484222325u64, |h, b| {
                    (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
                }))
            })?;
            Ok::<_, String>(hash)
        };
        let golden = frame(&mut graphics)?;
        // Check first use as well as the round trip. No warm-up discard.
        assert_eq!(golden, frame(&mut graphics)?);
        graphics.switch_style();
        let moan = frame(&mut graphics)?;
        graphics.switch_style();
        let restored = frame(&mut graphics)?;
        assert_ne!(golden, moan);
        assert_eq!(golden, restored);
        assert_eq!(graphics.progress, *states.last().unwrap());
        println!(
            "{:?} {}/7 ready after invalid-target rejection. RGBA8 {golden:016x} → {moan:016x} → {restored:016x}",
            adapter.backend, graphics.progress.required.ready
        );
        Ok(())
    }
}
