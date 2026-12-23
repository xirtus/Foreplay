// SPDX-License-Identifier: MPL-2.0
//! Native raster preview for a scene with a matching offline SH9 probe bake.

use foreplay_player::PlayerRuntime;
use foreplay_render::gi_probes::GiEnvironment;
use foreplay_render::lightmapper_bake::CookedRelightableProbes;
use foreplay_render::{HardwareSceneConfig, ZeroCopyViewportBridge};
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;

const ASSET_FLAG: &str = "--baked-probes";
const GROUPS_FLAG: &str = "--baked-probe-groups";

pub(crate) struct Launch {
    path: PathBuf,
    groups: Option<Vec<[f32; 3]>>,
}

impl Launch {
    pub(crate) fn requested(args: &[String]) -> bool {
        args.iter()
            .any(|arg| arg == ASSET_FLAG || arg == GROUPS_FLAG)
    }

    pub(crate) fn parse(args: &[String]) -> Result<Option<Self>, String> {
        let path = argument(args, ASSET_FLAG)?;
        let groups = argument(args, GROUPS_FLAG)?;
        let Some(path) = path else {
            if groups.is_some() {
                return Err(format!("{GROUPS_FLAG} requires {ASSET_FLAG}"));
            }
            return Ok(None);
        };
        let groups = groups
            .map(|mask| {
                mask.bytes()
                    .map(|state| match state {
                        b'0' => Ok([0.0; 3]),
                        b'1' => Ok([1.0; 3]),
                        _ => Err(format!("{GROUPS_FLAG} expects an on/off mask such as 10")),
                    })
                    .collect::<Result<_, _>>()
            })
            .transpose()?;
        Ok(Some(Self {
            path: path.into(),
            groups,
        }))
    }

    fn load(&self) -> Result<HardwareSceneConfig, String> {
        let mut bytes = Vec::new();
        File::open(&self.path)
            .and_then(|file| {
                file.take(CookedRelightableProbes::MAX_ASSET_BYTES as u64 + 1)
                    .read_to_end(&mut bytes)
            })
            .map_err(|error| error.to_string())?;
        let probes =
            CookedRelightableProbes::from_bytes(&bytes).map_err(|error| error.to_string())?;
        let all_on;
        let groups = if let Some(groups) = &self.groups {
            if groups.len() != probes.group_count() {
                return Err(format!(
                    "expected {} group switches, received {}",
                    probes.group_count(),
                    groups.len()
                ));
            }
            groups
        } else {
            all_on = vec![[1.0; 3]; probes.group_count()];
            &all_on
        };
        let mut gi = GiEnvironment::minimal_ambient([0.0; 3], 0.0);
        gi.lightmap_sh = Some(
            probes
                .compose_raster_volume(groups, 1.0)
                .map_err(|error| error.to_string())?,
        );
        Ok(HardwareSceneConfig {
            gi,
            ..Default::default()
        })
    }
}

fn argument<'a>(args: &'a [String], flag: &str) -> Result<Option<&'a str>, String> {
    let mut positions = args.iter().enumerate().filter(|(_, arg)| *arg == flag);
    let Some((index, _)) = positions.next() else {
        return Ok(None);
    };
    if positions.next().is_some() {
        return Err(format!("{flag} may be supplied once"));
    }
    args.get(index + 1)
        .filter(|value| !value.is_empty() && !value.starts_with("--"))
        .map(String::as_str)
        .map(Some)
        .ok_or_else(|| format!("{flag} requires a value"))
}

pub(crate) struct View {
    scene: HardwareSceneConfig,
    viewport: ZeroCopyViewportBridge,
    blitter: wgpu::util::TextureBlitter,
    first_frame: bool,
}

impl View {
    pub(crate) fn new(launch: &Launch, device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let scene = match launch.load() {
            Ok(scene) => {
                let volume = scene.gi.lightmap_sh.as_ref().expect("loaded SH9 volume");
                println!(
                    "Loaded {} with a {} × {} × {} SH9 grid",
                    launch.path.display(),
                    volume.dims[0],
                    volume.dims[1],
                    volume.dims[2],
                );
                scene
            }
            Err(error) => {
                eprintln!(
                    "Could not use baked probes from {} ({error}). Using scene raster lighting.",
                    launch.path.display()
                );
                HardwareSceneConfig::default()
            }
        };
        Self::from_scene(scene, device, format)
    }

    pub(crate) fn from_scene(
        scene: HardwareSceneConfig,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> Self {
        Self {
            scene,
            viewport: ZeroCopyViewportBridge::new(),
            blitter: wgpu::util::TextureBlitter::new(device, format),
            first_frame: true,
        }
    }

    pub(crate) fn draw(
        &mut self,
        runtime: &mut PlayerRuntime,
        target: &wgpu::Texture,
    ) -> Result<(), String> {
        let device = runtime
            .render_device
            .device()
            .ok_or("missing raster device")?;
        self.viewport
            .ensure_target(device, target.width(), target.height());
        let output = runtime
            .render_windowed_raster(&mut self.viewport, &mut self.scene)
            .map_err(|error| error.to_string())?;
        let device = runtime
            .render_device
            .device()
            .ok_or("missing raster device")?;
        let queue = runtime
            .render_device
            .queue()
            .ok_or("missing raster queue")?;
        let source = self
            .viewport
            .texture()
            .ok_or("missing raster output texture")?;
        let source = source.create_view(&wgpu::TextureViewDescriptor {
            // The unified resolve already encoded sRGB. Decode when the swapchain encodes it.
            format: target
                .format()
                .is_srgb()
                .then_some(wgpu::TextureFormat::Rgba8UnormSrgb),
            ..Default::default()
        });
        let target = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("baked_probe_present"),
        });
        self.blitter.copy(device, &mut encoder, &source, &target);
        queue.submit(Some(encoder.finish()));
        if self.first_frame {
            println!(
                "Raster lighting: SH9 {}, {} direct lights, ray tracing {}, {} CPU pixel bytes",
                self.scene.gi.lightmap_sh.is_some(),
                output.active_lights,
                output.rt_backend_used.is_some(),
                output.rgba8.len(),
            );
            self.first_frame = false;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3;
    use foreplay_render::gi_probes::{LightmapShVolume, Sh9Coefficients};
    use foreplay_render::gpu_scratch::{
        create_readback_buffer, create_texture_2d, read_mapped_bytes,
    };

    #[test]
    fn launch_requires_an_explicit_asset_and_binary_group_mask() {
        let parse = |args: &[&str]| {
            Launch::parse(&args.iter().map(ToString::to_string).collect::<Vec<_>>())
        };
        assert!(parse(&[]).unwrap().is_none());
        assert!(parse(&[GROUPS_FLAG, "10"]).is_err());
        assert!(parse(&[ASSET_FLAG, GROUPS_FLAG]).is_err());
        assert!(parse(&[ASSET_FLAG, "a", ASSET_FLAG, "b"]).is_err());
        assert!(parse(&[ASSET_FLAG, "a", GROUPS_FLAG, "2"]).is_err());
        let launch = parse(&[ASSET_FLAG, "a", GROUPS_FLAG, "01"])
            .unwrap()
            .unwrap();
        assert_eq!(launch.path, PathBuf::from("a"));
        assert_eq!(launch.groups, Some(vec![[0.0; 3], [1.0; 3]]));
    }

    #[test]
    fn window_raster_presents_distinct_sh9_states_on_gpu() {
        let scene = foreplay_ir::IrScene::from_fscn_str(
            r#"[foreplay_scene name="SH9 test" format=1]
[node id="1:1" name="Receiver" type="MeshInstance3D"]
scale = Vec3(2, 2, 2)
albedo_color = Color(0.7, 0.7, 0.7, 1.0)
[node id="2:1" name="Camera" type="Camera3D"]
position = Vec3(0, 0, 4)
"#,
        )
        .unwrap();
        let mut runtime = PlayerRuntime::new(scene);
        let Some(device) = runtime.render_device.device() else {
            eprintln!("Window raster presentation requires a graphics device");
            return;
        };
        let extent = 64;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let target = create_texture_2d(
            device,
            "baked_probe_test_surface",
            extent,
            extent,
            1,
            1,
            format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let total_bytes = (extent * extent * 4) as usize;
        let readback =
            create_readback_buffer(device, "baked_probe_test_readback", total_bytes as u64);
        let mut view = View {
            scene: HardwareSceneConfig {
                gi: GiEnvironment::minimal_ambient([0.0; 3], 0.0),
                ..Default::default()
            },
            viewport: ZeroCopyViewportBridge::new(),
            blitter: wgpu::util::TextureBlitter::new(device, format),
            first_frame: true,
        };
        let mut render = |rgb| {
            let mut probe = Sh9Coefficients::default();
            probe.bands[0] = rgb;
            view.scene.gi.lightmap_sh = Some(LightmapShVolume {
                bounds_min: Vec3::splat(-2.0),
                bounds_max: Vec3::splat(2.0),
                dims: [2; 3],
                intensity: 1.0,
                probes: vec![probe; 8],
            });
            view.draw(&mut runtime, &target).unwrap();
            let device = runtime.render_device.device().unwrap();
            let queue = runtime.render_device.queue().unwrap();
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            encoder.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(extent * 4),
                        rows_per_image: Some(extent),
                    },
                },
                target.size(),
            );
            queue.submit(Some(encoder.finish()));
            let bytes = read_mapped_bytes(device, &readback, total_bytes).unwrap();
            let center = (extent * (extent / 2) + extent / 2) as usize * 4;
            <[u8; 4]>::try_from(&bytes[center..center + 4]).unwrap()
        };
        let warm = render([6.0, 0.3, 0.1]);
        let cool = render([0.1, 0.3, 6.0]);
        eprintln!("Native raster target center texel: warm {warm:?}, cool {cool:?}");
        assert!(warm[0] > warm[2].saturating_add(40));
        assert!(cool[2] > cool[0].saturating_add(40));
    }
}
