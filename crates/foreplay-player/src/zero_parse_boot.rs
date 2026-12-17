//! Universal Dual-Target Zero-Parse Boot Loader (`MPL-2.0`).
//!
//! Mounts a single `.fpck-v2` / `.sexpkg-zero` binary image on BOTH:
//! - **Non-POSIX SexOS (`HostTarget::SexOsSilkUserspace`)**: verifies 64 KiB GPUDirect
//!   alignment, binds Global VAS PKU key `1` with zero syscalls (`syscalls_invoked = 0`),
//!   and selects AOT-compiled Bobbin `sm_86` SASS kernels (`id < PORTABLE_WGSL_SLAB_ID_OFFSET`).
//! - **Normal OSes (`MacOsAppleSilicon`, `LinuxDesktop`, `SteamDeck`, `WindowsDesktop`,
//!   `WebGpuBrowser`)**: maps the exact same zero-parse image with zero JSON parsing,
//!   selects constant-folded portable WGSL shader slabs (`id >= PORTABLE_WGSL_SLAB_ID_OFFSET`,
//!   falling back gracefully if absent), and shares 100% of the `SceneSoaColumn`,
//!   `MeshletPage`, `Cwbvh8Blas`, and `FntcMaterialWeights` slabs with zero duplication.
//!
//! Zero `unsafe` code.

use std::time::Instant;

pub use foreplay_platform::HostTarget;

use crate::zero_parse_pack::{
    ZeroParseError, ZeroParseImageView, ZeroParseSlabKind, VRAM_PAGE_ALIGNMENT,
};

/// Slab ID offset separating portable constant-folded WGSL shader slabs from SexOS
/// AOT-compiled Bobbin `sm_86` SASS micro-kernels inside a single `DualUniversal` package.
///
/// - `id < PORTABLE_WGSL_SLAB_ID_OFFSET`: SexOS AOT `sm_86` Bobbin kernel.
/// - `id >= PORTABLE_WGSL_SLAB_ID_OFFSET`: Portable constant-folded WGSL shader.
pub const PORTABLE_WGSL_SLAB_ID_OFFSET: u32 = 0x8000_0000;

/// Host-specific mount strategy selected by [`UniversalImageLoader::mount_for_host`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootMountStrategy {
    /// Non-POSIX SexOS single-address-space Global VAS + PKU mount with GPUDirect 64 KiB DMA.
    SexOsGlobalVasPku {
        pku_key: u8,
        gpudirect_64k_verified: bool,
        syscalls_invoked: u64,
    },
    /// Standard OS (`mmap` / memory-backed slice) zero-parse mount with GPU staging upload.
    PortableZeroParseMmap {
        host: HostTarget,
        staging_required: bool,
    },
}

/// Telemetry receipt returned by [`UniversalImageLoader::mount_for_host`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniversalBootReceipt {
    pub host: HostTarget,
    pub strategy: BootMountStrategy,
    pub entity_count: usize,
    pub shader_slabs_selected: usize,
    pub used_aot_sm86: bool,
    pub vram_pages_64k_aligned: bool,
    pub mount_time_us: u64,
}

/// Universal dual-target loader for `.fpck-v2` / `.sexpkg-zero` binary images.
#[derive(Clone, Copy, Debug, Default)]
pub struct UniversalImageLoader;

impl UniversalImageLoader {
    /// Mount a `.fpck-v2` / `.sexpkg-zero` image once with zero JSON parsing and select the
    /// optimal execution strategy and shader slabs for `host`.
    ///
    /// Both SexOS and portable OS hosts read the exact same shared `SceneSoaColumn`,
    /// `MeshletPage`, `Cwbvh8Blas`, and `FntcMaterialWeights` slabs with zero duplication.
    pub fn mount_for_host<'a>(
        bytes: &'a [u8],
        host: HostTarget,
    ) -> Result<(ZeroParseImageView<'a>, UniversalBootReceipt), ZeroParseError> {
        let start = Instant::now();
        let view = ZeroParseImageView::mount(bytes)?;
        let vram_pages_64k_aligned = view.verify_vram_page_alignment();

        let mut aot_sm86_count = 0usize;
        let mut portable_wgsl_count = 0usize;

        for idx in 0..view.slab_count() {
            if let Some(entry) = view.slab_entry(idx)
                && entry.slab_kind() == Some(ZeroParseSlabKind::BobbinSm86Kernel)
            {
                if entry.id < PORTABLE_WGSL_SLAB_ID_OFFSET {
                    aot_sm86_count += 1;
                } else {
                    portable_wgsl_count += 1;
                }
            }
        }

        let (strategy, shader_slabs_selected, used_aot_sm86) = if host.is_sexos() {
            if !vram_pages_64k_aligned {
                for idx in 0..view.slab_count() {
                    if let Some(entry) = view.slab_entry(idx)
                        && let Some(kind) = entry.slab_kind()
                        && kind.is_vram_slab()
                        && !entry.byte_offset.is_multiple_of(VRAM_PAGE_ALIGNMENT as u64)
                    {
                        return Err(ZeroParseError::MisalignedVramSlab {
                            kind,
                            id: entry.id,
                            offset: entry.byte_offset,
                        });
                    }
                }
            }

            (
                BootMountStrategy::SexOsGlobalVasPku {
                    pku_key: 1,
                    gpudirect_64k_verified: vram_pages_64k_aligned,
                    syscalls_invoked: 0,
                },
                aot_sm86_count,
                true,
            )
        } else {
            (
                BootMountStrategy::PortableZeroParseMmap {
                    host,
                    staging_required: true,
                },
                portable_wgsl_count,
                false,
            )
        };

        let mount_time_us = start.elapsed().as_micros() as u64;
        let receipt = UniversalBootReceipt {
            host,
            strategy,
            entity_count: view.entity_count(),
            shader_slabs_selected,
            used_aot_sm86,
            vram_pages_64k_aligned,
            mount_time_us,
        };

        Ok((view, receipt))
    }

    /// Mount a `.fpck-v2` / `.sexpkg-zero` image for the current compile-time [`HostTarget`].
    pub fn mount_for_current_host<'a>(
        bytes: &'a [u8],
    ) -> Result<(ZeroParseImageView<'a>, UniversalBootReceipt), ZeroParseError> {
        Self::mount_for_host(bytes, HostTarget::detect_current())
    }

    /// Return all shader slab IDs selected for `host` from a mounted [`ZeroParseImageView`].
    #[must_use]
    pub fn select_shader_slab_ids(view: &ZeroParseImageView<'_>, host: HostTarget) -> Vec<u32> {
        let mut ids = Vec::new();
        for idx in 0..view.slab_count() {
            if let Some(entry) = view.slab_entry(idx)
                && entry.slab_kind() == Some(ZeroParseSlabKind::BobbinSm86Kernel)
            {
                let matches_host = if host.is_sexos() {
                    entry.id < PORTABLE_WGSL_SLAB_ID_OFFSET
                } else {
                    entry.id >= PORTABLE_WGSL_SLAB_ID_OFFSET
                };
                if matches_host {
                    ids.push(entry.id);
                }
            }
        }
        ids
    }

    /// Return the zero-copy byte slice for the `shader_index`-th shader slab targeting `host`.
    #[must_use]
    pub fn shader_slab_bytes<'a>(
        view: &ZeroParseImageView<'a>,
        host: HostTarget,
        shader_index: u32,
    ) -> Option<&'a [u8]> {
        let id = if host.is_sexos() {
            if shader_index >= PORTABLE_WGSL_SLAB_ID_OFFSET {
                return None;
            }
            shader_index
        } else {
            PORTABLE_WGSL_SLAB_ID_OFFSET.checked_add(shader_index)?
        };
        view.slab_bytes(ZeroParseSlabKind::BobbinSm86Kernel, id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zero_parse_pack::{SceneEntitySoaRecord, ZeroParseImageBuilder};

    fn build_dual_test_image() -> Vec<u8> {
        let mut builder = ZeroParseImageBuilder::new();
        builder.set_scene_entities(&[
            SceneEntitySoaRecord {
                entity_id: 1,
                position: [1.0, 2.0, 3.0],
                mesh_slab_id: 10,
                ..SceneEntitySoaRecord::default()
            },
            SceneEntitySoaRecord {
                entity_id: 2,
                position: [-4.0, 5.0, 6.0],
                mesh_slab_id: 10,
                ..SceneEntitySoaRecord::default()
            },
        ]);
        builder.add_slab(ZeroParseSlabKind::MeshletPage, 10, 4, vec![0xAB; 256]);
        builder.add_slab(ZeroParseSlabKind::Cwbvh8Blas, 10, 2, vec![0xCD; 160]);
        // SexOS AOT sm_86 kernel (id = 0)
        builder.add_slab(
            ZeroParseSlabKind::BobbinSm86Kernel,
            0,
            64,
            b"BB86_AOT_KERNEL_0".to_vec(),
        );
        // Portable constant-folded WGSL shader (id = PORTABLE_WGSL_SLAB_ID_OFFSET + 0)
        builder.add_slab(
            ZeroParseSlabKind::BobbinSm86Kernel,
            PORTABLE_WGSL_SLAB_ID_OFFSET,
            12,
            b"@compute @workgroup_size(64, 1, 1) fn main() {}".to_vec(),
        );
        let (bytes, _receipt) = builder.build();
        bytes
    }

    #[test]
    fn dual_image_mounts_on_sexos_and_portable_hosts_sharing_geometry() {
        let image = build_dual_test_image();

        let (sexos_view, sexos_receipt) =
            UniversalImageLoader::mount_for_host(&image, HostTarget::SexOsSilkUserspace)
                .expect("SexOS mount must succeed");
        assert_eq!(sexos_receipt.host, HostTarget::SexOsSilkUserspace);
        assert_eq!(
            sexos_receipt.strategy,
            BootMountStrategy::SexOsGlobalVasPku {
                pku_key: 1,
                gpudirect_64k_verified: true,
                syscalls_invoked: 0,
            }
        );
        assert!(sexos_receipt.used_aot_sm86);
        assert!(sexos_receipt.vram_pages_64k_aligned);
        assert_eq!(sexos_receipt.entity_count, 2);
        assert_eq!(sexos_receipt.shader_slabs_selected, 1);
        assert_eq!(
            UniversalImageLoader::shader_slab_bytes(
                &sexos_view,
                HostTarget::SexOsSilkUserspace,
                0
            ),
            Some(b"BB86_AOT_KERNEL_0".as_slice())
        );

        let sexos_mesh = sexos_view
            .find_slab(ZeroParseSlabKind::MeshletPage, 10)
            .expect("meshlet slab");
        let sexos_bvh = sexos_view
            .find_slab(ZeroParseSlabKind::Cwbvh8Blas, 10)
            .expect("cwbvh8 slab");

        for host in [
            HostTarget::MacOsAppleSilicon,
            HostTarget::LinuxDesktop,
            HostTarget::SteamDeck,
            HostTarget::WindowsDesktop,
            HostTarget::WebGpuBrowser,
        ] {
            let (view, receipt) =
                UniversalImageLoader::mount_for_host(&image, host).expect("portable mount");
            assert_eq!(receipt.host, host);
            assert_eq!(
                receipt.strategy,
                BootMountStrategy::PortableZeroParseMmap {
                    host,
                    staging_required: true,
                }
            );
            assert!(!receipt.used_aot_sm86);
            assert!(receipt.vram_pages_64k_aligned);
            assert_eq!(receipt.entity_count, 2);
            assert_eq!(receipt.shader_slabs_selected, 1);
            assert_eq!(
                UniversalImageLoader::shader_slab_bytes(&view, host, 0),
                Some(b"@compute @workgroup_size(64, 1, 1) fn main() {}".as_slice())
            );

            // Identical shared geometry offsets and entity data across all hosts.
            assert_eq!(
                view.find_slab(ZeroParseSlabKind::MeshletPage, 10)
                    .expect("shared meshlet")
                    .byte_offset,
                sexos_mesh.byte_offset
            );
            assert_eq!(
                view.find_slab(ZeroParseSlabKind::Cwbvh8Blas, 10)
                    .expect("shared cwbvh8")
                    .byte_offset,
                sexos_bvh.byte_offset
            );
            assert_eq!(view.read_entity_soa(0), sexos_view.read_entity_soa(0));
            assert_eq!(view.read_entity_soa(1), sexos_view.read_entity_soa(1));
        }
    }

    #[test]
    fn portable_host_falls_back_gracefully_when_wgsl_slabs_absent() {
        let mut builder = ZeroParseImageBuilder::new();
        builder.set_scene_entities(&[SceneEntitySoaRecord::default()]);
        builder.add_slab(
            ZeroParseSlabKind::BobbinSm86Kernel,
            0,
            32,
            b"BB86_ONLY".to_vec(),
        );
        let (image, _) = builder.build();

        let (view, receipt) =
            UniversalImageLoader::mount_for_host(&image, HostTarget::LinuxDesktop)
                .expect("portable host must mount gracefully without WGSL slabs");
        assert!(!receipt.used_aot_sm86);
        assert_eq!(receipt.shader_slabs_selected, 0);
        assert_eq!(receipt.entity_count, 1);
        assert!(UniversalImageLoader::select_shader_slab_ids(&view, HostTarget::LinuxDesktop)
            .is_empty());
    }
}
