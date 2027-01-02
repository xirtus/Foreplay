//! Host abstraction isolating OS/windowing specifics so the exact same `foreplay-editor`
//! and runtime crates ship on Linux, Steam Deck, macOS, Windows, Web, and SexOS (`sexlife` suite).

pub mod gamepad_gilrs;
pub mod input_map;
pub mod local_control;
pub mod ring_transport;
pub mod save_slot;
pub mod sexos_runtime;
pub mod xr_server;

pub use gamepad_gilrs::RumbleEffect;
#[cfg(not(target_os = "hermit"))]
pub use gamepad_gilrs::GilrsGamepadBridge;
#[cfg(not(target_os = "hermit"))]
pub use gamepad_gilrs::{
    from_winit_keycode, from_winit_mouse_button, map_gilrs_axis, map_gilrs_button,
};
pub use input_map::{
    ActionConfig, ActionId, GamepadAxisId, GamepadButtonId, InputEvent, InputMap, InputServer,
    InputTrigger, KeyCodeId, MouseButtonId,
};
pub use ring_transport::{
    DoorbellSubmitReceipt, HostSatinDoorbell, MAX_RING_CAPACITY, PACKET_RING_SLOT_BYTES,
    PacketRingStats, PacketSlot, PreallocatedPacketRing, SatinDoorbellTransport, TransportError,
    TransportExecutionMode, ZeroCopyPacketRing,
};
pub use sexos_runtime::{
    CoreAssignment, CorePinningPlan, CoreRole, DirectStorageError, DirectStorageLendTransport,
    DirectStorageOp, DirectStorageTransferReceipt, DirectStorageTransferRequest,
    GPUDIRECT_PAGE_BYTES, HidSample, HostDirectStorageLend, POSIX_IPC_HANDOFF_LATENCY_NS,
    PdxChannelStats, PdxDomain, PdxMessage, PdxPartnerChannel, PdxReceipt,
    SEXOS_PDX_HANDOFF_LATENCY_NS, SEXOS_SYSCALL_GPUDIRECT_LEND, UsermodeHidRing,
};
pub use xr_server::*;

/// Target execution host detected or configured at compile/boot time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HostTarget {
    LinuxDesktop,
    SteamDeck,
    MacOsAppleSilicon,
    WindowsDesktop,
    WebGpuBrowser,
    /// Native SexOS single-address-space userspace (`Silk` desktop shell + SexOS `egui` backend).
    SexOsSilkUserspace,
}

impl HostTarget {
    /// Detect the compile-time baseline target host without probing runtime environment.
    #[must_use]
    pub const fn detect_compile_time() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::MacOsAppleSilicon
        }
        #[cfg(target_os = "windows")]
        {
            Self::WindowsDesktop
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self::WebGpuBrowser
        }
        #[cfg(all(target_os = "linux", not(feature = "sexos-userspace")))]
        {
            Self::LinuxDesktop
        }
        #[cfg(feature = "sexos-userspace")]
        {
            Self::SexOsSilkUserspace
        }
        #[cfg(not(any(
            target_os = "macos",
            target_os = "windows",
            target_arch = "wasm32",
            target_os = "linux",
            feature = "sexos-userspace"
        )))]
        {
            Self::LinuxDesktop
        }
    }

    /// Detect whether a Linux host environment is a Steam Deck / SteamOS handheld from
    /// environment variables and `/etc/os-release` contents.
    #[must_use]
    pub fn is_steam_deck_env(
        steam_deck: Option<&str>,
        steam_deck_camel: Option<&str>,
        gamescope_wayland_display: Option<&str>,
        os_release: Option<&str>,
    ) -> bool {
        let is_truthy = |val: Option<&str>| -> bool {
            matches!(
                val.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
                Some("1" | "true" | "yes")
            )
        };
        if is_truthy(steam_deck) || is_truthy(steam_deck_camel) {
            return true;
        }
        if gamescope_wayland_display.is_some_and(|v| !v.trim().is_empty()) {
            return true;
        }
        if let Some(release) = os_release {
            for raw_line in release.lines() {
                let line = raw_line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                if let Some((key, val)) = line.split_once('=') {
                    let key = key.trim();
                    let val = val.trim().trim_matches('"').trim_matches('\'');
                    if (key.eq_ignore_ascii_case("ID") && val.eq_ignore_ascii_case("steamos"))
                        || (key.eq_ignore_ascii_case("VARIANT_ID")
                            && val.eq_ignore_ascii_case("steamdeck"))
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Resolve a [`HostTarget`] from a compile-time baseline plus optional Linux Steam Deck
    /// environment and `/etc/os-release` probes.
    #[must_use]
    pub fn detect_from_env(
        base: Self,
        steam_deck: Option<&str>,
        steam_deck_camel: Option<&str>,
        gamescope_wayland_display: Option<&str>,
        os_release: Option<&str>,
    ) -> Self {
        if matches!(base, Self::LinuxDesktop)
            && Self::is_steam_deck_env(
                steam_deck,
                steam_deck_camel,
                gamescope_wayland_display,
                os_release,
            )
        {
            Self::SteamDeck
        } else {
            base
        }
    }

    /// Detect the target host environment, upgrading Linux desktop to [`Self::SteamDeck`] when
    /// running under SteamOS / Gamescope / `STEAM_DECK` / `SteamDeck`.
    #[must_use]
    pub fn detect_current() -> Self {
        let base = Self::detect_compile_time();
        #[cfg(all(target_os = "linux", not(feature = "sexos-userspace")))]
        {
            let steam_deck = std::env::var("STEAM_DECK").ok();
            let steam_deck_camel = std::env::var("SteamDeck").ok();
            let gamescope = std::env::var("GAMESCOPE_WAYLAND_DISPLAY").ok();
            let os_release = std::fs::read_to_string("/etc/os-release").ok();
            Self::detect_from_env(
                base,
                steam_deck.as_deref(),
                steam_deck_camel.as_deref(),
                gamescope.as_deref(),
                os_release.as_deref(),
            )
        }
        #[cfg(not(all(target_os = "linux", not(feature = "sexos-userspace"))))]
        {
            base
        }
    }

    /// Whether this target runs natively inside SexOS userspace.
    #[must_use]
    pub const fn is_sexos(&self) -> bool {
        matches!(self, Self::SexOsSilkUserspace)
    }

    /// Whether this host is a handheld console or embedded device (e.g. Steam Deck).
    #[must_use]
    pub const fn is_handheld(&self) -> bool {
        matches!(self, Self::SteamDeck)
    }
}

/// Controller stick calibration (`skate2-rust-port` RPCS3-grade parity).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct StickCalibration {
    pub multiplier: f32,
    pub deadzone: f32,
    pub anti_deadzone: f32,
}

impl Default for StickCalibration {
    fn default() -> Self {
        Self {
            multiplier: 1.0,
            deadzone: 0.12,
            anti_deadzone: 0.0,
        }
    }
}

impl StickCalibration {
    /// Apply radial deadzone, anti-deadzone remapping, sensitivity multiplier scaling,
    /// and unit-circle clamping.
    ///
    /// Matches the RPCS3 / `skate2-rust-port` stick deadzone transfer function.
    /// Safely handles zero vectors, subnormal values, and NaN/infinity floats without panicking.
    #[must_use]
    pub fn apply_radial(&self, raw_xy: [f32; 2]) -> [f32; 2] {
        let x = raw_xy[0];
        let y = raw_xy[1];

        // Reject non-finite values safely
        if !x.is_finite() || !y.is_finite() {
            return [0.0, 0.0];
        }

        let radius = (x * x + y * y).sqrt();
        if radius <= 1e-7 {
            return [0.0, 0.0];
        }

        let deadzone = self.deadzone.clamp(0.0, 0.9999);
        if radius <= deadzone {
            return [0.0, 0.0];
        }

        // Remap magnitude past deadzone into normalized [0.0, 1.0] range
        let normalized = ((radius - deadzone) / (1.0 - deadzone)).clamp(0.0, 1.0);

        // Anti-deadzone offset jumps from 0 to anti_deadzone immediately past the deadzone threshold
        let anti_deadzone = self.anti_deadzone.clamp(0.0, 0.9999);
        let remapped_radius = anti_deadzone + (1.0 - anti_deadzone) * normalized;

        // Apply multiplier and clamp to unit circle
        let scaled_radius = (remapped_radius * self.multiplier.max(0.0)).clamp(0.0, 1.0);

        let inv_r = 1.0 / radius;
        let unit_x = x * inv_r;
        let unit_y = y * inv_r;

        [unit_x * scaled_radius, unit_y * scaled_radius]
    }
}

/// Target frame-rate limiter behavior.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrameRateCap {
    /// Uncapped render rate.
    Uncapped,
    /// Fixed target frames per second (e.g. 30, 60, 120, 144).
    Fixed(u32),
    /// Lock to monitor refresh rate (typically via presentation timing / VSync).
    MonitorRefresh,
}

/// High-level display and presentation settings.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DisplaySettings {
    /// Target frame-rate cap mode.
    pub frame_rate_cap: FrameRateCap,
    /// Whether vertical synchronization is enabled.
    pub vsync: bool,
    /// Resolution scale factor in the range `0.5..=2.0`.
    /// 3D gameplay viewports render scaled, while UI / HUD remains at native screen resolution.
    resolution_scale: f32,
    /// Borderless fullscreen presentation mode.
    pub borderless_fullscreen: bool,
}

impl Default for DisplaySettings {
    fn default() -> Self {
        Self {
            frame_rate_cap: FrameRateCap::MonitorRefresh,
            vsync: true,
            resolution_scale: 1.0,
            borderless_fullscreen: false,
        }
    }
}

impl DisplaySettings {
    /// Create new display settings with default parameters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Current resolution scale factor (guaranteed in `0.5..=2.0`).
    #[must_use]
    pub const fn resolution_scale(&self) -> f32 {
        self.resolution_scale
    }

    /// Set resolution scale clamped to `0.5..=2.0`.
    pub fn set_resolution_scale(&mut self, scale: f32) {
        if scale.is_finite() {
            self.resolution_scale = scale.clamp(0.5, 2.0);
        }
    }

    /// Calculate scaled 3D viewport dimensions based on native display dimensions.
    #[must_use]
    pub fn scaled_viewport_size(&self, native_width: u32, native_height: u32) -> (u32, u32) {
        let scaled_w = ((native_width as f32) * self.resolution_scale)
            .round()
            .max(1.0) as u32;
        let scaled_h = ((native_height as f32) * self.resolution_scale)
            .round()
            .max(1.0) as u32;
        (scaled_w, scaled_h)
    }
}

/// Bounding dirty rectangle for partial scanout damage tracking.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DirtyRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl DirtyRect {
    /// Create a new dirty rectangle.
    #[must_use]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Merge two rectangles into their minimal bounding union without integer overflow.
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        let x1 = self.x.min(other.x);
        let y1 = self.y.min(other.y);
        let x2 = self
            .x
            .saturating_add(self.width)
            .max(other.x.saturating_add(other.width));
        let y2 = self
            .y
            .saturating_add(self.height)
            .max(other.y.saturating_add(other.height));
        Self {
            x: x1,
            y: y1,
            width: x2.saturating_sub(x1),
            height: y2.saturating_sub(y1),
        }
    }
}

/// Maximum scanout width or height accepted by [`SexOsScanoutSurface`] (16K pixels per axis).
pub const MAX_SCANOUT_DIM: u32 = 16_384;

/// Maximum RGBA8 scanout backing allocation (64 MiB = 16,777,216 pixels) preventing OOM DoS.
pub const MAX_SCANOUT_BYTES: usize = 64 * 1024 * 1024;

/// Errors returned by [`SexOsScanoutSurface::try_new`] when dimensions violate safety bounds.
#[derive(Clone, Copy, PartialEq, Eq, Debug, thiserror::Error)]
pub enum ScanoutSurfaceError {
    #[error("scanout dimensions {width}x{height} must be in 1..={MAX_SCANOUT_DIM}")]
    DimensionOutOfBounds { width: u32, height: u32 },
    #[error(
        "scanout buffer for {width}x{height} ({bytes} bytes) exceeds cap of {MAX_SCANOUT_BYTES} bytes"
    )]
    ByteBudgetExceeded {
        width: u32,
        height: u32,
        bytes: usize,
    },
    #[error("scanout byte-size calculation overflowed for {width}x{height}")]
    SizeOverflow { width: u32, height: u32 },
}

fn checked_scanout_layout(width: u32, height: u32) -> Result<(u32, u32, usize, usize), ScanoutSurfaceError> {
    if width == 0 || height == 0 || width > MAX_SCANOUT_DIM || height > MAX_SCANOUT_DIM {
        return Err(ScanoutSurfaceError::DimensionOutOfBounds { width, height });
    }
    let pitch = (width as usize)
        .checked_mul(4)
        .ok_or(ScanoutSurfaceError::SizeOverflow { width, height })?;
    let total_bytes = pitch
        .checked_mul(height as usize)
        .ok_or(ScanoutSurfaceError::SizeOverflow { width, height })?;
    if total_bytes > MAX_SCANOUT_BYTES {
        return Err(ScanoutSurfaceError::ByteBudgetExceeded {
            width,
            height,
            bytes: total_bytes,
        });
    }
    Ok((width, height, pitch, total_bytes))
}

fn clamp_scanout_layout(width: u32, height: u32) -> (u32, u32, usize, usize) {
    let w = width.clamp(1, MAX_SCANOUT_DIM);
    let pitch = (w as usize).checked_mul(4).unwrap_or(4);
    let max_h_for_budget = (MAX_SCANOUT_BYTES / pitch).clamp(1, MAX_SCANOUT_DIM as usize) as u32;
    let h = height.clamp(1, max_h_for_budget);
    let total_bytes = pitch.checked_mul(h as usize).unwrap_or(pitch);
    (w, h, pitch, total_bytes)
}

/// Silk desktop window resize handshake tracking.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SilkResizeHandshake {
    pub pending_width: u32,
    pub pending_height: u32,
    pub request_generation: u64,
    pub acked_generation: u64,
}

impl SilkResizeHandshake {
    /// Check whether a window resize request from Silk is pending scanout surface reallocation.
    #[must_use]
    pub const fn is_pending(&self) -> bool {
        self.request_generation > self.acked_generation
    }
}

/// RGBA8 software scanout framebuffer with pitch, dirty-rect tracking,
/// and Silk window resize handshake metadata.
///
/// Serves as the zero-dependency display target for SexOS userspace (`Silk` desktop compositor)
/// and headless CI test rasterization.
#[derive(Clone, Debug)]
pub struct SexOsScanoutSurface {
    width: u32,
    height: u32,
    pitch: usize,
    pixels: Vec<u8>,
    dirty_rect: Option<DirtyRect>,
    handshake: SilkResizeHandshake,
}

impl SexOsScanoutSurface {
    /// Fallible constructor enforcing `1..=MAX_SCANOUT_DIM` and `MAX_SCANOUT_BYTES` with
    /// checked arithmetic so `pixels.len() == pitch * height` holds unconditionally.
    pub fn try_new(width: u32, height: u32) -> Result<Self, ScanoutSurfaceError> {
        let (w, h, pitch, total_bytes) = checked_scanout_layout(width, height)?;
        Ok(Self {
            width: w,
            height: h,
            pitch,
            pixels: vec![0; total_bytes],
            dirty_rect: Some(DirtyRect::new(0, 0, w, h)),
            handshake: SilkResizeHandshake::default(),
        })
    }

    /// Create a new scanout surface of given width and height (RGBA8: 4 bytes per pixel).
    ///
    /// Dimensions are clamped to `1..=MAX_SCANOUT_DIM` and the `MAX_SCANOUT_BYTES` budget using
    /// overflow-checked arithmetic so `pixels.len() == pitch * height` is an unbreakable invariant.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let (w, h, pitch, total_bytes) = clamp_scanout_layout(width, height);
        Self {
            width: w,
            height: h,
            pitch,
            pixels: vec![0; total_bytes],
            dirty_rect: Some(DirtyRect::new(0, 0, w, h)),
            handshake: SilkResizeHandshake::default(),
        }
    }

    /// Surface width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Surface height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Row pitch in bytes (typically `width * 4`).
    #[must_use]
    pub const fn pitch(&self) -> usize {
        self.pitch
    }

    /// Read-only access to raw RGBA8 pixel bytes.
    #[must_use]
    pub fn buffer(&self) -> &[u8] {
        &self.pixels
    }

    /// Mutable access to raw RGBA8 pixel bytes.
    pub fn buffer_mut(&mut self) -> &mut [u8] {
        &mut self.pixels
    }

    /// Current dirty bounds if any region has been modified.
    #[must_use]
    pub const fn dirty_rect(&self) -> Option<DirtyRect> {
        self.dirty_rect
    }

    /// True if the surface has damage pending scanout composition.
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.dirty_rect.is_some()
    }

    /// Clear dirty tracking after successful scanout presentation.
    pub fn clear_dirty(&mut self) {
        self.dirty_rect = None;
    }

    /// Mark a damaged rectangular region as dirty.
    pub fn mark_dirty(&mut self, rect: DirtyRect) {
        let clamped = DirtyRect {
            x: rect.x.min(self.width),
            y: rect.y.min(self.height),
            width: rect.width.min(self.width.saturating_sub(rect.x)),
            height: rect.height.min(self.height.saturating_sub(rect.y)),
        };

        if clamped.width == 0 || clamped.height == 0 {
            return;
        }

        self.dirty_rect = Some(match self.dirty_rect {
            Some(existing) => existing.union(&clamped),
            None => clamped,
        });
    }

    /// Mark the entire surface as dirty.
    pub fn mark_all_dirty(&mut self) {
        self.dirty_rect = Some(DirtyRect::new(0, 0, self.width, self.height));
    }

    /// Silk resize handshake state.
    #[must_use]
    pub const fn resize_handshake(&self) -> &SilkResizeHandshake {
        &self.handshake
    }

    /// Request a window resize from the Silk compositor.
    ///
    /// Pending dimensions are clamped to safe scanout bounds so `ack_silk_resize` can never
    /// overflow or exceed `MAX_SCANOUT_BYTES`.
    pub fn request_silk_resize(&mut self, new_width: u32, new_height: u32) {
        let (w, h, _, _) = clamp_scanout_layout(new_width, new_height);
        self.handshake.pending_width = w;
        self.handshake.pending_height = h;
        self.handshake.request_generation = self.handshake.request_generation.saturating_add(1);
    }

    /// Acknowledge the pending resize request, reallocating the framebuffer safely.
    pub fn ack_silk_resize(&mut self) {
        if !self.handshake.is_pending() {
            return;
        }

        let (w, h, pitch, total_bytes) =
            clamp_scanout_layout(self.handshake.pending_width, self.handshake.pending_height);
        self.width = w;
        self.height = h;
        self.pitch = pitch;
        if self.pixels.len() == total_bytes {
            self.pixels.fill(0);
        } else {
            self.pixels = vec![0; total_bytes];
        }

        self.handshake.pending_width = w;
        self.handshake.pending_height = h;
        self.handshake.acked_generation = self.handshake.request_generation;
        self.mark_all_dirty();
    }

    /// Write an RGBA8 pixel at `(x, y)` and expand the dirty rect.
    pub fn put_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x >= self.width || y >= self.height {
            return;
        }

        let Some(offset) = (y as usize)
            .checked_mul(self.pitch)
            .and_then(|row| (x as usize).checked_mul(4).and_then(|col| row.checked_add(col)))
        else {
            return;
        };
        let Some(dst) = self.pixels.get_mut(offset..offset + 4) else {
            return;
        };
        dst.copy_from_slice(&rgba);
        self.mark_dirty(DirtyRect::new(x, y, 1, 1));
    }

    /// Read an RGBA8 pixel at `(x, y)`.
    #[must_use]
    pub fn get_pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }

        let offset = (y as usize)
            .checked_mul(self.pitch)
            .and_then(|row| (x as usize).checked_mul(4).and_then(|col| row.checked_add(col)))?;
        let src = self.pixels.get(offset..offset + 4)?;
        let mut rgba = [0u8; 4];
        rgba.copy_from_slice(src);
        Some(rgba)
    }

    /// Clear the entire surface with a solid color.
    pub fn clear(&mut self, rgba: [u8; 4]) {
        for chunk in self.pixels.chunks_exact_mut(4) {
            chunk.copy_from_slice(&rgba);
        }
        self.mark_all_dirty();
    }
}

use serde::{Deserialize, Serialize};

/// Standard keyboard scancodes for cross-platform input mapping.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum KeyCode {
    KeyA,
    KeyB,
    KeyC,
    KeyD,
    KeyE,
    KeyF,
    KeyG,
    KeyH,
    KeyI,
    KeyJ,
    KeyK,
    KeyL,
    KeyM,
    KeyN,
    KeyO,
    KeyP,
    KeyQ,
    KeyR,
    KeyS,
    KeyT,
    KeyU,
    KeyV,
    KeyW,
    KeyX,
    KeyY,
    KeyZ,
    Num0,
    Num1,
    Num2,
    Num3,
    Num4,
    Num5,
    Num6,
    Num7,
    Num8,
    Num9,
    Space,
    Enter,
    Escape,
    Tab,
    Backspace,
    ShiftLeft,
    ShiftRight,
    ControlLeft,
    ControlRight,
    AltLeft,
    AltRight,
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
}

/// Real-time frame input state tracker matching Godot 4 `Input.get_vector`,
/// `is_action_pressed`, `is_action_just_pressed`, and `is_action_just_released`.
#[derive(Clone, Debug, Default)]
pub struct InputState {
    pressed_keys: std::collections::BTreeSet<KeyCode>,
    just_pressed_keys: std::collections::BTreeSet<KeyCode>,
    just_released_keys: std::collections::BTreeSet<KeyCode>,
}

impl InputState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark a key as pressed down.
    pub fn press_key(&mut self, key: KeyCode) {
        if self.pressed_keys.insert(key) {
            self.just_pressed_keys.insert(key);
        }
    }

    /// Mark a key as released.
    pub fn release_key(&mut self, key: KeyCode) {
        if self.pressed_keys.remove(&key) {
            self.just_released_keys.insert(key);
        }
    }

    /// True if key is currently held down.
    #[must_use]
    pub fn is_pressed(&self, key: KeyCode) -> bool {
        self.pressed_keys.contains(&key)
    }

    /// True if key was pressed during the current frame step.
    #[must_use]
    pub fn is_just_pressed(&self, key: KeyCode) -> bool {
        self.just_pressed_keys.contains(&key)
    }

    /// True if key was released during the current frame step.
    #[must_use]
    pub fn is_just_released(&self, key: KeyCode) -> bool {
        self.just_released_keys.contains(&key)
    }

    /// Complete current frame step, clearing single-frame transition sets.
    pub fn end_frame(&mut self) {
        self.just_pressed_keys.clear();
        self.just_released_keys.clear();
    }

    /// Godot 4 `Input.get_vector(negative_x, positive_x, negative_y, positive_y)` parity.
    ///
    /// Computes directional vector from 4 keys and clamps diagonal length to 1.0.
    #[must_use]
    pub fn get_vector(
        &self,
        neg_x: KeyCode,
        pos_x: KeyCode,
        neg_y: KeyCode,
        pos_y: KeyCode,
    ) -> [f32; 2] {
        let mut x = 0.0_f32;
        let mut y = 0.0_f32;

        if self.is_pressed(pos_x) {
            x += 1.0;
        }
        if self.is_pressed(neg_x) {
            x -= 1.0;
        }
        if self.is_pressed(pos_y) {
            y += 1.0;
        }
        if self.is_pressed(neg_y) {
            y -= 1.0;
        }

        let len = (x * x + y * y).sqrt();
        if len > 1.0 {
            [x / len, y / len]
        } else {
            [x, y]
        }
    }
}

/// OS system clipboard interface.
#[derive(Clone, Debug, Default)]
pub struct OsClipboard {
    content: Option<String>,
}

impl OsClipboard {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_text(&mut self, text: String) {
        self.content = Some(text);
    }

    #[must_use]
    pub fn get_text(&self) -> Option<&str> {
        self.content.as_deref()
    }

    pub fn clear(&mut self) {
        self.content = None;
    }
}

/// Mouse cursor visibility and lock mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CursorMode {
    #[default]
    Visible,
    Hidden,
    Captured,
    Confined,
}

/// Mouse cursor icon shape.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CursorShape {
    #[default]
    Arrow,
    IBeam,
    PointingHand,
    Crosshair,
    Wait,
    ResizeHorizontal,
    ResizeVertical,
}

/// OS mouse cursor state tracker.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct CursorState {
    pub mode: CursorMode,
    pub shape: CursorShape,
    pub position: [f32; 2],
}

impl Default for CursorState {
    fn default() -> Self {
        Self {
            mode: CursorMode::Visible,
            shape: CursorShape::Arrow,
            position: [0.0, 0.0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radial_deadzone_zero_and_nan_safe() {
        let calib = StickCalibration::default();
        assert_eq!(calib.apply_radial([0.0, 0.0]), [0.0, 0.0]);
        assert_eq!(calib.apply_radial([f32::NAN, 0.5]), [0.0, 0.0]);
        assert_eq!(calib.apply_radial([0.5, f32::INFINITY]), [0.0, 0.0]);
    }

    #[test]
    fn radial_deadzone_filters_inner_range() {
        let calib = StickCalibration {
            multiplier: 1.0,
            deadzone: 0.15,
            anti_deadzone: 0.0,
        };

        // Within deadzone (r = 0.1) -> 0.0
        assert_eq!(calib.apply_radial([0.1, 0.0]), [0.0, 0.0]);
        assert_eq!(calib.apply_radial([0.0, 0.1]), [0.0, 0.0]);
        assert_eq!(calib.apply_radial([0.1, 0.1]), [0.0, 0.0]); // sqrt(0.02) ~= 0.1414 <= 0.15
    }

    #[test]
    fn radial_deadzone_anti_deadzone_and_unit_clamp() {
        let calib = StickCalibration {
            multiplier: 1.5,
            deadzone: 0.10,
            anti_deadzone: 0.20,
        };

        // Exactly at unit radius
        let res = calib.apply_radial([1.0, 0.0]);
        assert!((res[0] - 1.0).abs() < 1e-4);
        assert!((res[1] - 0.0).abs() < 1e-4);

        // Outside deadzone but scaled by 1.5 -> clamped to 1.0
        let res2 = calib.apply_radial([0.9, 0.0]);
        assert!((res2[0] - 1.0).abs() < 1e-4);

        // Just past deadzone (r = 0.1001), output magnitude should start at anti_deadzone * multiplier
        let res_edge = calib.apply_radial([0.1001, 0.0]);
        assert!(res_edge[0] >= 0.20 * 1.5 - 0.01);
    }

    #[test]
    fn display_settings_resolution_scale_clamped() {
        let mut settings = DisplaySettings::default();
        assert_eq!(settings.resolution_scale(), 1.0);

        settings.set_resolution_scale(0.2);
        assert_eq!(settings.resolution_scale(), 0.5);

        settings.set_resolution_scale(3.0);
        assert_eq!(settings.resolution_scale(), 2.0);

        settings.set_resolution_scale(1.5);
        let (scaled_w, scaled_h) = settings.scaled_viewport_size(1920, 1080);
        assert_eq!(scaled_w, 2880);
        assert_eq!(scaled_h, 1620);
    }

    #[test]
    fn scanout_surface_pixel_and_dirty_tracking() {
        let mut surface = SexOsScanoutSurface::new(64, 64);
        assert!(surface.is_dirty());
        surface.clear_dirty();
        assert!(!surface.is_dirty());

        let color = [255, 128, 64, 255];
        surface.put_pixel(10, 20, color);
        assert_eq!(surface.get_pixel(10, 20), Some(color));
        assert!(surface.is_dirty());

        let dirty = surface.dirty_rect().unwrap();
        assert_eq!(dirty.x, 10);
        assert_eq!(dirty.y, 20);
        assert_eq!(dirty.width, 1);
        assert_eq!(dirty.height, 1);
    }

    #[test]
    fn scanout_surface_silk_resize_handshake() {
        let mut surface = SexOsScanoutSurface::new(100, 100);
        assert!(!surface.resize_handshake().is_pending());

        surface.request_silk_resize(200, 150);
        assert!(surface.resize_handshake().is_pending());
        assert_eq!(surface.width(), 100);

        surface.ack_silk_resize();
        assert!(!surface.resize_handshake().is_pending());
        assert_eq!(surface.width(), 200);
        assert_eq!(surface.height(), 150);
        assert_eq!(surface.pitch(), 200 * 4);
    }

    #[test]
    fn input_state_press_release_and_just_pressed() {
        let mut input = InputState::new();
        assert!(!input.is_pressed(KeyCode::KeyW));
        assert!(!input.is_just_pressed(KeyCode::KeyW));

        input.press_key(KeyCode::KeyW);
        assert!(input.is_pressed(KeyCode::KeyW));
        assert!(input.is_just_pressed(KeyCode::KeyW));

        input.end_frame();
        assert!(input.is_pressed(KeyCode::KeyW));
        assert!(!input.is_just_pressed(KeyCode::KeyW));

        input.release_key(KeyCode::KeyW);
        assert!(!input.is_pressed(KeyCode::KeyW));
        assert!(input.is_just_released(KeyCode::KeyW));
    }

    #[test]
    fn input_state_get_vector_normalization() {
        let mut input = InputState::new();
        // Diagonal: W + D
        input.press_key(KeyCode::KeyW); // pos_y
        input.press_key(KeyCode::KeyD); // pos_x

        let vec = input.get_vector(KeyCode::KeyA, KeyCode::KeyD, KeyCode::KeyS, KeyCode::KeyW);
        let len = (vec[0] * vec[0] + vec[1] * vec[1]).sqrt();
        assert!(
            (len - 1.0).abs() < 1e-4,
            "diagonal vector must be clamped to length 1.0"
        );
        assert!((vec[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);
        assert!((vec[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);
    }

    #[test]
    fn host_target_steam_deck_detection_from_env_and_os_release() {
        assert_eq!(
            HostTarget::detect_from_env(HostTarget::LinuxDesktop, Some("1"), None, None, None),
            HostTarget::SteamDeck
        );
        assert_eq!(
            HostTarget::detect_from_env(HostTarget::LinuxDesktop, None, Some("1"), None, None),
            HostTarget::SteamDeck
        );
        assert_eq!(
            HostTarget::detect_from_env(
                HostTarget::LinuxDesktop,
                Some("0"),
                Some("false"),
                Some("gamescope-0"),
                None
            ),
            HostTarget::SteamDeck
        );
        assert_eq!(
            HostTarget::detect_from_env(
                HostTarget::LinuxDesktop,
                None,
                None,
                None,
                Some("NAME=\"SteamOS\"\nID=steamos\nVARIANT_ID=\"steamdeck\"\n")
            ),
            HostTarget::SteamDeck
        );
        assert_eq!(
            HostTarget::detect_from_env(
                HostTarget::LinuxDesktop,
                Some("0"),
                None,
                Some(""),
                Some("NAME=\"Ubuntu\"\nID=ubuntu\n")
            ),
            HostTarget::LinuxDesktop
        );
        // Non-Linux hosts are never reclassified as SteamDeck even if env vars are set
        assert_eq!(
            HostTarget::detect_from_env(
                HostTarget::MacOsAppleSilicon,
                Some("1"),
                Some("1"),
                Some("gamescope-0"),
                Some("ID=steamos")
            ),
            HostTarget::MacOsAppleSilicon
        );
        assert!(HostTarget::SteamDeck.is_handheld());
        assert!(!HostTarget::LinuxDesktop.is_handheld());
    }

    #[test]
    fn os_clipboard_and_cursor_state() {
        let mut clip = OsClipboard::new();
        assert_eq!(clip.get_text(), None);
        clip.set_text("Godot4-Port".into());
        assert_eq!(clip.get_text(), Some("Godot4-Port"));

        let mut cursor = CursorState::default();
        assert_eq!(cursor.mode, CursorMode::Visible);
        assert_eq!(cursor.shape, CursorShape::Arrow);
        cursor.mode = CursorMode::Captured;
        cursor.shape = CursorShape::Crosshair;
        assert_eq!(cursor.mode, CursorMode::Captured);
        assert_eq!(cursor.shape, CursorShape::Crosshair);
    }

    #[test]
    fn scanout_surface_adversarial_dimensions_zero_panics_and_invariant() {
        let edges: [u32; 5] = [0, 1, 65_536, 1 << 31, u32::MAX];
        for &w in &edges {
            for &h in &edges {
                let mut surface = SexOsScanoutSurface::new(w, h);
                assert!(surface.width() >= 1 && surface.width() <= MAX_SCANOUT_DIM);
                assert!(surface.height() >= 1 && surface.height() <= MAX_SCANOUT_DIM);
                assert_eq!(surface.pitch(), (surface.width() as usize) * 4);
                assert_eq!(
                    surface.buffer().len(),
                    surface.pitch() * (surface.height() as usize)
                );
                assert!(surface.buffer().len() <= MAX_SCANOUT_BYTES);

                // Pixel access at valid corners and adversarial OOB coords must never panic
                let pixel = [0xAA, 0xBB, 0xCC, 0xDD];
                let last_x = surface.width() - 1;
                let last_y = surface.height() - 1;
                surface.put_pixel(0, 0, pixel);
                assert_eq!(surface.get_pixel(0, 0), Some(pixel));
                surface.put_pixel(last_x, last_y, pixel);
                assert_eq!(surface.get_pixel(last_x, last_y), Some(pixel));
                surface.put_pixel(u32::MAX, u32::MAX, pixel);
                assert_eq!(surface.get_pixel(u32::MAX, u32::MAX), None);
            }
        }

        // Silk resize handshake under adversarial dimensions preserves exact buffer invariant
        let mut surface = SexOsScanoutSurface::new(4, 4);
        for &w in &edges {
            for &h in &edges {
                surface.request_silk_resize(w, h);
                surface.ack_silk_resize();
                assert_eq!(surface.pitch(), (surface.width() as usize) * 4);
                assert_eq!(
                    surface.buffer().len(),
                    surface.pitch() * (surface.height() as usize)
                );
                assert!(surface.buffer().len() <= MAX_SCANOUT_BYTES);
            }
        }

        // Fallible try_new rejects out-of-bounds and budget-exceeding sizes cleanly
        assert!(matches!(
            SexOsScanoutSurface::try_new(0, 10),
            Err(ScanoutSurfaceError::DimensionOutOfBounds { .. })
        ));
        assert!(matches!(
            SexOsScanoutSurface::try_new(MAX_SCANOUT_DIM + 1, 1),
            Err(ScanoutSurfaceError::DimensionOutOfBounds { .. })
        ));
        assert!(matches!(
            SexOsScanoutSurface::try_new(1 << 31, 1),
            Err(ScanoutSurfaceError::DimensionOutOfBounds { .. })
        ));
        assert!(matches!(
            SexOsScanoutSurface::try_new(MAX_SCANOUT_DIM, MAX_SCANOUT_DIM),
            Err(ScanoutSurfaceError::ByteBudgetExceeded { .. })
        ));
        assert!(SexOsScanoutSurface::try_new(MAX_SCANOUT_DIM, 1).is_ok());

        // DirtyRect::union never overflows on u32::MAX coordinates/extents
        let a = DirtyRect::new(u32::MAX - 5, u32::MAX - 5, 100, 100);
        let b = DirtyRect::new(10, 20, u32::MAX, u32::MAX);
        let merged = a.union(&b);
        assert_eq!(merged.x, 10);
        assert_eq!(merged.y, 20);
        assert_eq!(merged.width, u32::MAX - 10);
        assert_eq!(merged.height, u32::MAX - 20);
    }
}
