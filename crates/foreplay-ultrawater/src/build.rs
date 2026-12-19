//! Which Ultra Water build the port reproduces (uw4-live).
//!
//! `Src` is the GitHub `src/` tree (what the parity tests were written
//! against). `Live` is the page served at gelatin.dev/demos/ultra-water:
//! `src/` pushed through the native/realism, native/photo and
//! `scripts/island-web.mjs` stages (`tools/live/transform.mjs` reproduces
//! them; the live WGSL is extracted into `shaders/live/`).

/// Upstream build selector. The library default is `Src`; the `ultra_water`
/// binary defaults to `Live` (`--build src` switches back).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Build {
    #[default]
    Src,
    Live,
}

impl Build {
    pub fn is_live(self) -> bool {
        self == Build::Live
    }
    /// `--build src|live`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "src" => Some(Build::Src),
            "live" => Some(Build::Live),
            _ => None,
        }
    }
}

/// Bytes the live build appends to `WaterShared` (`jetWater: array<vec4f, 17>`,
/// web stage `froth`/photo `wake`). A shared buffer this much larger binds to
/// both the src and the live shaders.
pub const LIVE_SHARED_EXTRA_BYTES: usize = 17 * 16;

/// The live build's photo material package (`native/photo/bake.mjs`
/// `compileMaterials()`, uploaded by `native/photo/atlas.mjs uploadPhoto`):
/// `'UWPHOTO1'`, width, height, layers, then the sky plate, the 1024² foam
/// plate and 21 layers of 512² rgba8 for the sand array.
///
/// The bytes are generated from upstream's PNG sources by
/// `tools/live/materials.mjs` into `data/live/materials.bin` (32 MB, not
/// committed); `ULTRA_WATER_MATERIALS` overrides the path.
pub struct PhotoMaterials {
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
}

impl PhotoMaterials {
    /// The default location (`ULTRA_WATER_MATERIALS` or the crate's `data/live/materials.bin`).
    pub fn path() -> std::path::PathBuf {
        std::env::var_os("ULTRA_WATER_MATERIALS")
            .map(Into::into)
            .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/live/materials.bin"))
    }

    /// Reads and checks the package like `uploadPhoto` does. `None` if absent or mismatched.
    pub fn load() -> Option<Self> {
        let bytes = std::fs::read(Self::path()).ok()?;
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        if bytes.len() < 32 || &bytes[..8] != b"UWPHOTO1" {
            return None;
        }
        let (width, height, layers) = (u32_at(8), u32_at(12), u32_at(16));
        let want = 32 + (width * height * 4) as usize + 4194304 + layers as usize * 1048576;
        if layers != 21 || width != 2172 || height != 724 || bytes.len() != want {
            return None;
        }
        Some(Self { bytes, width, height, layers })
    }

    /// `upload('photo-sky', width, height, 1)`: `globalThis.__photoSky`.
    pub fn upload_sky(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
        let size = wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 };
        let t = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("photo-sky"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let n = (self.width * self.height * 4) as usize;
        queue.write_texture(
            t.as_image_copy(),
            &self.bytes[32..32 + n],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * self.width), rows_per_image: Some(self.height) },
            size,
        );
        t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), ..Default::default() })
    }
}

static CURRENT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The build the frame host was last created for ([`crate::app::frame::Frame::new`]
/// sets it from `Quality::build`). Systems whose live change is only the WGSL
/// text (shared `WaterShared` grew, same bindings) pick their shader with
/// [`uw_wgsl!`](crate::uw_wgsl) when they are built. Process-wide: keep live
/// and src frames in separate test binaries.
pub fn current() -> Build {
    if CURRENT.load(std::sync::atomic::Ordering::Relaxed) == 1 { Build::Live } else { Build::Src }
}

/// Sets [`current`].
pub fn set_current(build: Build) {
    CURRENT.store(build.is_live() as u8, std::sync::atomic::Ordering::Relaxed);
}

/// `uw_wgsl!("name.wgsl")`: `shaders/live/name.wgsl` when [`current`] is
/// `Live`, else `shaders/name.wgsl` (both embedded).
#[macro_export]
macro_rules! uw_wgsl {
    ($name:literal) => {
        if $crate::build::current().is_live() {
            include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/live/", $name))
        } else {
            include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/", $name))
        }
    };
}

impl PhotoMaterials {
    /// `upload('photo-foam', 1024, 1024, 11)` with its mips (`shore.foamPhoto`).
    pub fn upload_foam(&self, device: &wgpu::Device, queue: &wgpu::Queue, mipgen: &mut crate::gpu::mipgen::MipGenerator) -> wgpu::TextureView {
        let fmt = wgpu::TextureFormat::Rgba8Unorm;
        let size = wgpu::Extent3d { width: 1024, height: 1024, depth_or_array_layers: 1 };
        let t = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("photo-foam"),
            size,
            mip_level_count: 11,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let o = 32 + (self.width * self.height * 4) as usize;
        queue.write_texture(t.as_image_copy(), &self.bytes[o..o + 4194304], wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4096), rows_per_image: Some(1024) }, size);
        let plan = mipgen.prepare_pow2(&t, 1024, 1024, 11, 1, fmt);
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            crate::gpu::mipgen::MipGenerator::encode(&mut pass, &plan);
        }
        queue.submit([enc.finish()]);
        t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), ..Default::default() })
    }

    /// `globalThis.__photoLayers`: 21 layers of 512² rgba8 for the sand array.
    pub fn layers(&self) -> &[u8] {
        &self.bytes[32 + (self.width * self.height * 4) as usize + 4194304..]
    }
}
