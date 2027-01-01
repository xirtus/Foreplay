//! Hardware gamepad polling, dual-motor force feedback, a virtual command queue, and a
//! deterministic bounded HID ring bridge (`HermitGamepadRingBridge`) for SexOS (`hermit`) and
//! headless/embedded targets.
//!
//! Provides `GilrsGamepadBridge::try_new_or_virtual` on desktop targets (connecting to host
//! `gilrs` gamepad APIs or transparently entering virtual fallback mode) and
//! `HermitGamepadRingBridge` (aliased as `GilrsGamepadBridge` on `target_os = "hermit"`) for
//! deterministic OS HID ring ingestion with explicit overflow accounting.

use crate::input_map::{GamepadAxisId, GamepadButtonId, InputEvent, InputServer};
#[cfg(not(target_os = "hermit"))]
use crate::KeyCode;
#[cfg(not(target_os = "hermit"))]
use crate::input_map::MouseButtonId;
#[cfg(not(target_os = "hermit"))]
use gilrs::ff::{BaseEffect, BaseEffectType, Effect, EffectBuilder, Repeat, Replay, Ticks};
#[cfg(not(target_os = "hermit"))]
use gilrs::{Axis, Button, EventType, GamepadId, Gilrs};
use std::collections::{BTreeMap, VecDeque};
#[cfg(not(target_os = "hermit"))]
use std::time::{Duration, Instant};

/// Default bounded HID event ring capacity for [`HermitGamepadRingBridge`].
pub const HERMIT_GAMEPAD_EVENT_RING_CAPACITY: usize = 256;
/// Default bounded force-feedback rumble ring capacity for [`HermitGamepadRingBridge`].
pub const HERMIT_GAMEPAD_RUMBLE_RING_CAPACITY: usize = 64;

// Gilrs schedules force feedback in 50 ms ticks.
#[cfg(not(target_os = "hermit"))]
const RUMBLE_TICK_MS: u32 = 50;
#[cfg(not(target_os = "hermit"))]
const RUMBLE_REFRESH: Duration = Duration::from_millis(RUMBLE_TICK_MS as u64);

/// Dual-motor force-feedback vibration request.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RumbleEffect {
    /// Zero-based target gamepad identifier.
    pub pad: u32,
    /// High-frequency weak motor intensity (`0.0..=1.0`).
    pub weak_magnitude: f32,
    /// Low-frequency strong motor intensity (`0.0..=1.0`).
    pub strong_magnitude: f32,
    /// Vibration duration in milliseconds.
    pub duration_ms: u32,
}

impl RumbleEffect {
    /// Create a new rumble effect.
    #[must_use]
    pub fn new(pad: u32, weak_magnitude: f32, strong_magnitude: f32, duration_ms: u32) -> Self {
        Self {
            pad,
            weak_magnitude: weak_magnitude.clamp(0.0, 1.0),
            strong_magnitude: strong_magnitude.clamp(0.0, 1.0),
            duration_ms,
        }
    }
}

/// Explicit telemetry counters for [`HermitGamepadRingBridge`] (zero silent drops).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HermitGamepadRingStats {
    pub events_pushed: u64,
    pub events_drained: u64,
    pub events_dropped_overflow: u64,
    pub rumbles_queued: u64,
    pub rumbles_popped: u64,
    pub rumbles_dropped_overflow: u64,
}

/// Deterministic bounded gamepad HID ring bridge for SexOS (`target_os = "hermit"`) and
/// host-driven input pipelines.
///
/// Accepts OS HID button/axis packets into a preallocated bounded FIFO ring, tracks connected
/// pads and active force-feedback target, and exposes explicit overflow counters rather than
/// silently dropping events or panicking.
#[derive(Clone, Debug)]
pub struct HermitGamepadRingBridge {
    event_ring: VecDeque<InputEvent>,
    event_capacity: usize,
    rumble_ring: VecDeque<RumbleEffect>,
    rumble_capacity: usize,
    connected_pads_mask: u32,
    active_pad: Option<u32>,
    latest_buttons: BTreeMap<(u32, GamepadButtonId), (bool, f32)>,
    latest_axes: BTreeMap<(u32, GamepadAxisId), f32>,
    overflow_resync_needed: bool,
    stats: HermitGamepadRingStats,
}

impl Default for HermitGamepadRingBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl HermitGamepadRingBridge {
    /// Create a bounded HID gamepad ring bridge with default capacities (256 events / 64 rumbles).
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacities(
            HERMIT_GAMEPAD_EVENT_RING_CAPACITY,
            HERMIT_GAMEPAD_RUMBLE_RING_CAPACITY,
        )
    }

    /// Create a bounded HID gamepad ring bridge with explicit event and rumble capacities.
    #[must_use]
    pub fn with_capacities(event_capacity: usize, rumble_capacity: usize) -> Self {
        let ev_cap = event_capacity.max(1);
        let rm_cap = rumble_capacity.max(1);
        Self {
            event_ring: VecDeque::with_capacity(ev_cap),
            event_capacity: ev_cap,
            rumble_ring: VecDeque::with_capacity(rm_cap),
            rumble_capacity: rm_cap,
            connected_pads_mask: 0,
            active_pad: None,
            latest_buttons: BTreeMap::new(),
            latest_axes: BTreeMap::new(),
            overflow_resync_needed: false,
            stats: HermitGamepadRingStats::default(),
        }
    }

    /// Compatibility constructor matching desktop `GilrsGamepadBridge::try_new_or_virtual`.
    #[must_use]
    pub fn try_new_or_virtual() -> Self {
        Self::new()
    }

    /// Compatibility constructor matching desktop `GilrsGamepadBridge::new_virtual`.
    #[must_use]
    pub fn new_virtual() -> Self {
        Self::new()
    }

    /// Whether any OS HID pad is currently marked connected.
    #[must_use]
    pub fn is_hardware(&self) -> bool {
        self.connected_pads_mask != 0
    }

    /// Whether no OS HID pad is currently connected.
    #[must_use]
    pub fn is_virtual(&self) -> bool {
        self.connected_pads_mask == 0
    }

    /// Mark a pad (`0..32`) connected or disconnected from the OS HID subsystem.
    pub fn set_pad_connected(&mut self, pad: u32, connected: bool) {
        if pad < 32 {
            let bit = 1u32 << pad;
            if connected {
                self.connected_pads_mask |= bit;
            } else {
                self.connected_pads_mask &= !bit;
                if self.active_pad == Some(pad) {
                    self.active_pad = None;
                }
            }
        }
    }

    /// Whether `pad` is currently connected.
    #[must_use]
    pub fn is_pad_connected(&self, pad: u32) -> bool {
        pad < 32 && (self.connected_pads_mask & (1u32 << pad)) != 0
    }

    /// Push a raw [`InputEvent`] into the bounded HID ring.
    ///
    /// Returns `true` if enqueued without eviction, or `false` if the oldest unread event was
    /// evicted to preserve bounded memory (incrementing `stats.events_dropped_overflow`).
    pub fn push_hid_event(&mut self, event: InputEvent) -> bool {
        match event {
            InputEvent::GamepadButton {
                pad,
                button,
                pressed,
                strength,
            } => {
                let clamped = if strength.is_finite() {
                    strength.clamp(0.0, 1.0)
                } else if pressed {
                    1.0
                } else {
                    0.0
                };
                self.latest_buttons.insert((pad, button), (pressed, clamped));
                if pressed && clamped >= 0.5 {
                    self.set_pad_connected(pad, true);
                    self.active_pad = Some(pad);
                }
            }
            InputEvent::GamepadAxis { pad, axis, value } => {
                let sanitized = if value.is_finite() {
                    value.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                self.latest_axes.insert((pad, axis), sanitized);
                let actuated = match axis {
                    GamepadAxisId::LeftZ | GamepadAxisId::RightZ => sanitized > 0.35,
                    GamepadAxisId::Unknown(_) => false,
                    _ => sanitized.abs() > 0.35,
                };
                if actuated {
                    self.set_pad_connected(pad, true);
                    self.active_pad = Some(pad);
                }
            }
            _ => {}
        }

        let mut no_drop = true;
        if self.event_ring.len() >= self.event_capacity {
            self.event_ring.pop_front();
            self.stats.events_dropped_overflow += 1;
            self.overflow_resync_needed = true;
            no_drop = false;
        }
        self.event_ring.push_back(event);
        self.stats.events_pushed += 1;
        no_drop
    }

    /// Push a sanitized OS HID gamepad button event into the bounded ring.
    pub fn push_hid_button(
        &mut self,
        pad: u32,
        button: GamepadButtonId,
        pressed: bool,
        strength: f32,
    ) -> bool {
        let clamped_strength = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else if pressed {
            1.0
        } else {
            0.0
        };
        self.push_hid_event(InputEvent::GamepadButton {
            pad,
            button,
            pressed,
            strength: clamped_strength,
        })
    }

    /// Push a sanitized OS HID gamepad axis sample (`-1.0..=1.0`, non-finite -> `0.0`).
    pub fn push_hid_axis(&mut self, pad: u32, axis: GamepadAxisId, value: f32) -> bool {
        let sanitized = if value.is_finite() {
            value.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self.push_hid_event(InputEvent::GamepadAxis {
            pad,
            axis,
            value: sanitized,
        })
    }

    /// Alias for [`Self::push_hid_event`] matching `GilrsGamepadBridge::inject_virtual_event`.
    pub fn inject_virtual_event(&mut self, event: InputEvent) {
        let _ = self.push_hid_event(event);
    }

    /// Drain all queued HID events into `InputServer`, returning the number of drained events.
    ///
    /// If ring overflow evicted older events since the previous poll, replays the authoritative
    /// latest state of every tracked button and axis afterwards so `InputServer` can never stay
    /// stuck pressed or tilted.
    pub fn poll_events(&mut self, server: &mut InputServer) -> usize {
        let mut count = 0usize;
        while let Some(ev) = self.event_ring.pop_front() {
            server.feed_event(ev);
            count += 1;
        }
        if self.overflow_resync_needed {
            self.overflow_resync_needed = false;
            for (&(pad, button), &(pressed, strength)) in &self.latest_buttons {
                server.feed_event(InputEvent::GamepadButton {
                    pad,
                    button,
                    pressed,
                    strength,
                });
            }
            for (&(pad, axis), &value) in &self.latest_axes {
                server.feed_event(InputEvent::GamepadAxis { pad, axis, value });
            }
        }
        self.stats.events_drained += count as u64;
        count
    }

    /// Advance `InputServer` frame and drain all queued HID events.
    pub fn begin_frame_and_poll(&mut self, server: &mut InputServer) -> usize {
        server.begin_frame();
        self.poll_events(server)
    }

    /// Queue a bounded force-feedback rumble command for the OS HID writer.
    ///
    /// Returns `true` if queued without overflow, or `false` if the oldest unread rumble was
    /// evicted (incrementing `stats.rumbles_dropped_overflow`).
    pub fn queue_rumble(&mut self, effect: RumbleEffect) -> bool {
        let mut no_drop = true;
        if self.rumble_ring.len() >= self.rumble_capacity {
            self.rumble_ring.pop_front();
            self.stats.rumbles_dropped_overflow += 1;
            no_drop = false;
        }
        self.rumble_ring.push_back(effect);
        self.stats.rumbles_queued += 1;
        no_drop
    }

    /// Pop the next pending force-feedback rumble command for OS HID dispatch.
    pub fn pop_rumble(&mut self) -> Option<RumbleEffect> {
        let popped = self.rumble_ring.pop_front();
        if popped.is_some() {
            self.stats.rumbles_popped += 1;
        }
        popped
    }

    /// Number of pending rumble commands in the ring.
    #[must_use]
    pub fn pending_rumble_count(&self) -> usize {
        self.rumble_ring.len()
    }

    /// Number of pending unread HID events in the ring.
    #[must_use]
    pub fn pending_event_count(&self) -> usize {
        self.event_ring.len()
    }

    /// Clear all pending rumble commands.
    pub fn clear_rumble(&mut self) {
        self.rumble_ring.clear();
    }

    /// Last actuated connected pad eligible for force feedback.
    #[must_use]
    pub fn active_force_feedback_pad(&self) -> Option<u32> {
        self.active_pad.filter(|&pad| self.is_pad_connected(pad))
    }

    /// Clear the active pad (e.g., on focus loss).
    pub fn release_active_gamepad(&mut self) {
        self.active_pad = None;
    }

    /// Snapshot of explicit ring counters (pushed, drained, overflow drops).
    #[must_use]
    pub fn stats(&self) -> HermitGamepadRingStats {
        self.stats
    }
}

#[cfg(target_os = "hermit")]
pub type GilrsGamepadBridge = HermitGamepadRingBridge;

#[cfg(not(target_os = "hermit"))]
/// Hardware gamepad polling hub with live `gilrs` support and headless virtual simulation.
pub struct GilrsGamepadBridge {
    gilrs: Option<Gilrs>,
    virtual_events: Vec<InputEvent>,
    rumble_queue: Vec<RumbleEffect>,
    active_gamepad: Option<GamepadId>,
    playing_rumble: Option<(GamepadId, Effect)>,
    last_rumble_update: Option<Instant>,
}

#[cfg(not(target_os = "hermit"))]
impl std::fmt::Debug for GilrsGamepadBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GilrsGamepadBridge")
            .field("is_hardware", &self.gilrs.is_some())
            .field("virtual_events_queued", &self.virtual_events.len())
            .field("pending_rumbles", &self.rumble_queue.len())
            .finish()
    }
}

#[cfg(not(target_os = "hermit"))]
impl GilrsGamepadBridge {
    /// Initialize gamepad bridge with hardware `gilrs` or virtual fallback.
    ///
    /// Never panics or fails if OS gamepad subsystem is absent or unpermitted.
    #[must_use]
    pub fn try_new_or_virtual() -> Self {
        let mut bridge = Self::new_virtual();
        bridge.gilrs = Gilrs::new().ok();
        bridge
    }

    /// Explicitly create a virtual gamepad bridge for headless unit testing.
    #[must_use]
    pub fn new_virtual() -> Self {
        Self {
            gilrs: None,
            virtual_events: Vec::new(),
            rumble_queue: Vec::new(),
            active_gamepad: None,
            playing_rumble: None,
            last_rumble_update: None,
        }
    }

    /// Whether connected to live hardware gamepad subsystem.
    #[must_use]
    pub fn is_hardware(&self) -> bool {
        self.gilrs.is_some()
    }

    /// Whether running in headless virtual mode.
    #[must_use]
    pub fn is_virtual(&self) -> bool {
        self.gilrs.is_none()
    }

    /// Queue a dual-motor vibration rumble command.
    pub fn queue_rumble(&mut self, effect: RumbleEffect) {
        self.rumble_queue.push(effect);
    }

    /// Pop next pending rumble effect from queue.
    pub fn pop_rumble(&mut self) -> Option<RumbleEffect> {
        if self.rumble_queue.is_empty() {
            None
        } else {
            Some(self.rumble_queue.remove(0))
        }
    }

    /// Count of pending rumble effects in queue.
    #[must_use]
    pub fn pending_rumble_count(&self) -> usize {
        self.rumble_queue.len()
    }

    /// Clear all pending rumble commands.
    pub fn clear_rumble(&mut self) {
        self.rumble_queue.clear();
    }

    /// The last controller with physical input, when connected and capable of rumble.
    #[must_use]
    pub fn active_force_feedback_pad(&self) -> Option<u32> {
        self.active_force_feedback_gamepad()
            .map(|id| usize::from(id) as u32)
    }

    fn active_force_feedback_gamepad(&self) -> Option<GamepadId> {
        let id = self.active_gamepad?;
        self.gilrs
            .as_ref()?
            .connected_gamepad(id)?
            .is_ff_supported()
            .then_some(id)
    }

    /// Forget the active controller and stop its live effect, for example on focus loss.
    pub fn release_active_gamepad(&mut self) {
        self.active_gamepad = None;
        self.stop_playing_rumble();
    }

    fn stop_playing_rumble(&mut self) {
        if let Some((_, effect)) = self.playing_rumble.take() {
            let _ = effect.stop();
        }
    }

    /// Submit a short dual-band hardware effect for the active controller.
    /// Returns whether a new effect was submitted. A missing, silent, or
    /// ineligible request stops playback. Virtual commands stay in their queue.
    pub fn update_active_rumble(&mut self, request: Option<RumbleEffect>, now: Instant) -> bool {
        let Some((id, request)) = self.active_force_feedback_gamepad().zip(request) else {
            self.stop_playing_rumble();
            return false;
        };
        let (weak, strong) = (
            motor_magnitude(request.weak_magnitude),
            motor_magnitude(request.strong_magnitude),
        );
        if request.pad != usize::from(id) as u32
            || request.duration_ms == 0
            || (weak == 0 && strong == 0)
        {
            self.stop_playing_rumble();
            return false;
        }
        if self
            .playing_rumble
            .as_ref()
            .is_some_and(|(playing, _)| *playing != id)
        {
            self.stop_playing_rumble();
        }
        if self
            .last_rumble_update
            .is_some_and(|last| now.saturating_duration_since(last) < RUMBLE_REFRESH)
        {
            return false;
        }
        self.last_rumble_update = Some(now);
        self.stop_playing_rumble();
        let Some(gilrs) = &mut self.gilrs else {
            return false;
        };
        let play_for = Ticks::from_ms(request.duration_ms.min(RUMBLE_TICK_MS));
        // Keep the base envelope silent after its first tick even while the
        // finite repeat window finishes on the Gilrs worker.
        let scheduling = Replay {
            play_for,
            with_delay: play_for * 3,
            ..Default::default()
        };
        let Ok(effect) = EffectBuilder::new()
            .gamepads(&[id])
            .add_effect(BaseEffect {
                kind: BaseEffectType::Weak { magnitude: weak },
                scheduling,
                ..Default::default()
            })
            .add_effect(BaseEffect {
                kind: BaseEffectType::Strong { magnitude: strong },
                scheduling,
                ..Default::default()
            })
            .repeat(Repeat::For(play_for))
            .finish(gilrs)
        else {
            return false;
        };
        if effect.play().is_err() {
            return false;
        }
        self.playing_rumble = Some((id, effect));
        true
    }

    /// Inject a virtual gamepad event (used in unit tests and automated playback).
    pub fn inject_virtual_event(&mut self, event: InputEvent) {
        self.virtual_events.push(event);
    }

    /// Poll all pending gamepad events from hardware or virtual queue and feed into `InputServer`.
    pub fn poll_events(&mut self, server: &mut InputServer) {
        // 1. Drain hardware gilrs events if available
        #[cfg(not(target_os = "hermit"))]
        if let Some(gilrs) = &mut self.gilrs {
            while let Some(event) = gilrs.next_event() {
                let pad_id = usize::from(event.id) as u32;

                match event.event {
                    EventType::ButtonPressed(button, _)
                    | EventType::ButtonChanged(button, 0.5..=1.0, _)
                        if button != Button::Unknown =>
                    {
                        self.active_gamepad = Some(event.id)
                    }
                    EventType::AxisChanged(axis, value, _) if axis_activity(axis, value) => {
                        self.active_gamepad = Some(event.id);
                    }
                    EventType::Disconnected if self.active_gamepad == Some(event.id) => {
                        self.active_gamepad = None
                    }
                    _ => {}
                }

                match event.event {
                    EventType::ButtonPressed(btn, _) => {
                        let button_id = map_gilrs_button(btn);
                        server.feed_event(InputEvent::GamepadButton {
                            pad: pad_id,
                            button: button_id,
                            pressed: true,
                            strength: 1.0,
                        });
                    }
                    EventType::ButtonReleased(btn, _) => {
                        let button_id = map_gilrs_button(btn);
                        server.feed_event(InputEvent::GamepadButton {
                            pad: pad_id,
                            button: button_id,
                            pressed: false,
                            strength: 0.0,
                        });
                    }
                    EventType::ButtonChanged(btn, val, _) => {
                        let button_id = map_gilrs_button(btn);
                        let pressed = val > 0.05;
                        server.feed_event(InputEvent::GamepadButton {
                            pad: pad_id,
                            button: button_id,
                            pressed,
                            strength: val,
                        });
                    }
                    EventType::AxisChanged(axis, val, _) => {
                        let axis_id = map_gilrs_axis(axis);
                        server.feed_event(InputEvent::GamepadAxis {
                            pad: pad_id,
                            axis: axis_id,
                            value: val,
                        });
                    }
                    _ => {}
                }
            }
        }

        // 2. Drain virtual events
        let queued = std::mem::take(&mut self.virtual_events);
        for ev in queued {
            server.feed_event(ev);
        }
    }

    /// Advance server frame and poll gamepad events in a single step.
    pub fn begin_frame_and_poll(&mut self, server: &mut InputServer) {
        server.begin_frame();
        self.poll_events(server);
    }
}

#[cfg(not(target_os = "hermit"))]
impl Drop for GilrsGamepadBridge {
    fn drop(&mut self) {
        self.stop_playing_rumble();
    }
}

#[cfg(not(target_os = "hermit"))]
fn axis_activity(axis: Axis, value: f32) -> bool {
    match axis {
        Axis::Unknown => false,
        Axis::LeftZ | Axis::RightZ => value > 0.35,
        _ => value.abs() > 0.35,
    }
}

#[cfg(not(target_os = "hermit"))]
fn motor_magnitude(value: f32) -> u16 {
    if value.is_finite() {
        (value.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16
    } else {
        0
    }
}

#[cfg(not(target_os = "hermit"))]
/// Map `gilrs::Button` to engine `GamepadButtonId`.
#[must_use]
pub fn map_gilrs_button(button: Button) -> GamepadButtonId {
    match button {
        Button::South => GamepadButtonId::South,
        Button::East => GamepadButtonId::East,
        Button::North => GamepadButtonId::North,
        Button::West => GamepadButtonId::West,
        Button::C => GamepadButtonId::C,
        Button::Z => GamepadButtonId::Z,
        Button::LeftTrigger => GamepadButtonId::LeftTrigger,
        Button::LeftTrigger2 => GamepadButtonId::LeftTrigger2,
        Button::RightTrigger => GamepadButtonId::RightTrigger,
        Button::RightTrigger2 => GamepadButtonId::RightTrigger2,
        Button::Select => GamepadButtonId::Select,
        Button::Start => GamepadButtonId::Start,
        Button::Mode => GamepadButtonId::Mode,
        Button::LeftThumb => GamepadButtonId::LeftThumb,
        Button::RightThumb => GamepadButtonId::RightThumb,
        Button::DPadUp => GamepadButtonId::DPadUp,
        Button::DPadDown => GamepadButtonId::DPadDown,
        Button::DPadLeft => GamepadButtonId::DPadLeft,
        Button::DPadRight => GamepadButtonId::DPadRight,
        Button::Unknown => GamepadButtonId::Unknown(0),
    }
}

#[cfg(not(target_os = "hermit"))]
/// Map `gilrs::Axis` to engine `GamepadAxisId`.
#[must_use]
pub fn map_gilrs_axis(axis: Axis) -> GamepadAxisId {
    match axis {
        Axis::LeftStickX => GamepadAxisId::LeftStickX,
        Axis::LeftStickY => GamepadAxisId::LeftStickY,
        Axis::LeftZ => GamepadAxisId::LeftZ,
        Axis::RightStickX => GamepadAxisId::RightStickX,
        Axis::RightStickY => GamepadAxisId::RightStickY,
        Axis::RightZ => GamepadAxisId::RightZ,
        Axis::DPadX => GamepadAxisId::DPadX,
        Axis::DPadY => GamepadAxisId::DPadY,
        Axis::Unknown => GamepadAxisId::Unknown(0),
    }
}

#[cfg(not(target_os = "hermit"))]
/// Convert a `winit 0.30` keyboard `KeyCode` to engine `KeyCode`.
#[must_use]
pub fn from_winit_keycode(key: winit::keyboard::KeyCode) -> Option<KeyCode> {
    use winit::keyboard::KeyCode as W;
    match key {
        W::KeyA => Some(KeyCode::KeyA),
        W::KeyB => Some(KeyCode::KeyB),
        W::KeyC => Some(KeyCode::KeyC),
        W::KeyD => Some(KeyCode::KeyD),
        W::KeyE => Some(KeyCode::KeyE),
        W::KeyF => Some(KeyCode::KeyF),
        W::KeyG => Some(KeyCode::KeyG),
        W::KeyH => Some(KeyCode::KeyH),
        W::KeyI => Some(KeyCode::KeyI),
        W::KeyJ => Some(KeyCode::KeyJ),
        W::KeyK => Some(KeyCode::KeyK),
        W::KeyL => Some(KeyCode::KeyL),
        W::KeyM => Some(KeyCode::KeyM),
        W::KeyN => Some(KeyCode::KeyN),
        W::KeyO => Some(KeyCode::KeyO),
        W::KeyP => Some(KeyCode::KeyP),
        W::KeyQ => Some(KeyCode::KeyQ),
        W::KeyR => Some(KeyCode::KeyR),
        W::KeyS => Some(KeyCode::KeyS),
        W::KeyT => Some(KeyCode::KeyT),
        W::KeyU => Some(KeyCode::KeyU),
        W::KeyV => Some(KeyCode::KeyV),
        W::KeyW => Some(KeyCode::KeyW),
        W::KeyX => Some(KeyCode::KeyX),
        W::KeyY => Some(KeyCode::KeyY),
        W::KeyZ => Some(KeyCode::KeyZ),
        W::Digit0 => Some(KeyCode::Num0),
        W::Digit1 => Some(KeyCode::Num1),
        W::Digit2 => Some(KeyCode::Num2),
        W::Digit3 => Some(KeyCode::Num3),
        W::Digit4 => Some(KeyCode::Num4),
        W::Digit5 => Some(KeyCode::Num5),
        W::Digit6 => Some(KeyCode::Num6),
        W::Digit7 => Some(KeyCode::Num7),
        W::Digit8 => Some(KeyCode::Num8),
        W::Digit9 => Some(KeyCode::Num9),
        W::Space => Some(KeyCode::Space),
        W::Enter => Some(KeyCode::Enter),
        W::Escape => Some(KeyCode::Escape),
        W::Tab => Some(KeyCode::Tab),
        W::Backspace => Some(KeyCode::Backspace),
        W::ShiftLeft => Some(KeyCode::ShiftLeft),
        W::ShiftRight => Some(KeyCode::ShiftRight),
        W::ControlLeft => Some(KeyCode::ControlLeft),
        W::ControlRight => Some(KeyCode::ControlRight),
        W::AltLeft => Some(KeyCode::AltLeft),
        W::AltRight => Some(KeyCode::AltRight),
        W::ArrowUp => Some(KeyCode::ArrowUp),
        W::ArrowDown => Some(KeyCode::ArrowDown),
        W::ArrowLeft => Some(KeyCode::ArrowLeft),
        W::ArrowRight => Some(KeyCode::ArrowRight),
        _ => None,
    }
}

#[cfg(not(target_os = "hermit"))]
/// Convert a `winit 0.30` `MouseButton` to engine `MouseButtonId`.
#[must_use]
pub fn from_winit_mouse_button(button: winit::event::MouseButton) -> MouseButtonId {
    match button {
        winit::event::MouseButton::Left => MouseButtonId::Left,
        winit::event::MouseButton::Right => MouseButtonId::Right,
        winit::event::MouseButton::Middle => MouseButtonId::Middle,
        winit::event::MouseButton::Back => MouseButtonId::Other(3),
        winit::event::MouseButton::Forward => MouseButtonId::Other(4),
        winit::event::MouseButton::Other(code) => MouseButtonId::Other(code),
    }
}

#[cfg(all(test, not(target_os = "hermit")))]
mod tests {
    use super::*;

    #[test]
    fn test_gilrs_bridge_virtual_mode() {
        let mut bridge = GilrsGamepadBridge::new_virtual();
        assert!(bridge.is_virtual());
        assert!(!bridge.is_hardware());

        let mut server = InputServer::default();
        bridge.poll_events(&mut server);
    }

    #[test]
    fn test_gilrs_bridge_try_new_or_virtual() {
        let bridge = GilrsGamepadBridge::try_new_or_virtual();
        // Regardless of OS hardware availability, must not panic and must be a valid bridge
        assert!(bridge.is_virtual() || bridge.is_hardware());
    }

    #[test]
    fn test_gilrs_bridge_inject_virtual_button_and_axis() {
        let mut bridge = GilrsGamepadBridge::new_virtual();
        let mut server = InputServer::default(); // has ui_accept mapped to GamepadButton South

        bridge.inject_virtual_event(InputEvent::GamepadButton {
            pad: 0,
            button: GamepadButtonId::South,
            pressed: true,
            strength: 1.0,
        });

        bridge.poll_events(&mut server);
        assert!(server.is_action_pressed("ui_accept"));
        assert!(server.is_action_just_pressed("ui_accept"));

        // Release
        bridge.inject_virtual_event(InputEvent::GamepadButton {
            pad: 0,
            button: GamepadButtonId::South,
            pressed: false,
            strength: 0.0,
        });
        bridge.begin_frame_and_poll(&mut server);
        assert!(!server.is_action_pressed("ui_accept"));
        assert!(server.is_action_just_released("ui_accept"));
    }

    #[test]
    fn test_gilrs_bridge_rumble_queue() {
        let mut bridge = GilrsGamepadBridge::new_virtual();
        assert_eq!(bridge.pending_rumble_count(), 0);

        let effect = RumbleEffect::new(0, 0.75, 0.5, 300);
        bridge.queue_rumble(effect);
        assert_eq!(bridge.pending_rumble_count(), 1);

        let popped = bridge.pop_rumble().expect("rumble effect popped");
        assert_eq!(popped.pad, 0);
        assert_eq!(popped.weak_magnitude, 0.75);
        assert_eq!(popped.strong_magnitude, 0.5);
        assert_eq!(popped.duration_ms, 300);
        assert_eq!(bridge.pending_rumble_count(), 0);

        bridge.queue_rumble(effect);
        bridge.clear_rumble();
        assert_eq!(bridge.pending_rumble_count(), 0);
    }

    #[test]
    fn virtual_input_never_claims_a_live_rumble_target() {
        let mut bridge = GilrsGamepadBridge::new_virtual();
        let request = RumbleEffect::new(0, 0.6, 0.4, 9);
        bridge.inject_virtual_event(InputEvent::GamepadButton {
            pad: 0,
            button: GamepadButtonId::South,
            pressed: true,
            strength: 1.0,
        });
        let mut server = InputServer::default();
        bridge.begin_frame_and_poll(&mut server);
        assert!(server.is_action_just_pressed("ui_accept"));
        assert_eq!(bridge.active_force_feedback_pad(), None);
        bridge.queue_rumble(request);
        assert!(!bridge.update_active_rumble(Some(request), Instant::now()));
        bridge.release_active_gamepad();
        assert!(!bridge.update_active_rumble(None, Instant::now()));
        assert!(bridge.playing_rumble.is_none());
        assert_eq!(bridge.pop_rumble(), Some(request));
    }

    #[test]
    fn live_motor_conversion_is_bounded_and_input_requires_actuation() {
        assert_eq!(motor_magnitude(f32::NAN), 0);
        assert_eq!(motor_magnitude(-0.1), 0);
        assert_eq!(motor_magnitude(1.2), u16::MAX);
        assert_eq!(motor_magnitude(0.5), 32768);
        assert!(!axis_activity(Axis::LeftStickX, 0.1));
        assert!(axis_activity(Axis::LeftStickX, -0.8));
        assert!(!axis_activity(Axis::LeftZ, -1.0));
        assert!(axis_activity(Axis::LeftZ, 0.8));
        assert!(!axis_activity(Axis::Unknown, 1.0));
    }

    #[test]
    fn test_from_winit_keycode_conversion() {
        assert_eq!(
            from_winit_keycode(winit::keyboard::KeyCode::KeyW),
            Some(KeyCode::KeyW)
        );
        assert_eq!(
            from_winit_keycode(winit::keyboard::KeyCode::KeyA),
            Some(KeyCode::KeyA)
        );
        assert_eq!(
            from_winit_keycode(winit::keyboard::KeyCode::KeyS),
            Some(KeyCode::KeyS)
        );
        assert_eq!(
            from_winit_keycode(winit::keyboard::KeyCode::KeyD),
            Some(KeyCode::KeyD)
        );
        assert_eq!(
            from_winit_keycode(winit::keyboard::KeyCode::Space),
            Some(KeyCode::Space)
        );
        assert_eq!(
            from_winit_keycode(winit::keyboard::KeyCode::Enter),
            Some(KeyCode::Enter)
        );
        assert_eq!(
            from_winit_keycode(winit::keyboard::KeyCode::Escape),
            Some(KeyCode::Escape)
        );
        assert_eq!(
            from_winit_keycode(winit::keyboard::KeyCode::Tab),
            Some(KeyCode::Tab)
        );
        assert_eq!(
            from_winit_keycode(winit::keyboard::KeyCode::Digit5),
            Some(KeyCode::Num5)
        );
        assert_eq!(
            from_winit_keycode(winit::keyboard::KeyCode::ArrowUp),
            Some(KeyCode::ArrowUp)
        );
    }

    #[test]
    fn test_from_winit_mouse_button_conversion() {
        assert_eq!(
            from_winit_mouse_button(winit::event::MouseButton::Left),
            MouseButtonId::Left
        );
        assert_eq!(
            from_winit_mouse_button(winit::event::MouseButton::Right),
            MouseButtonId::Right
        );
        assert_eq!(
            from_winit_mouse_button(winit::event::MouseButton::Middle),
            MouseButtonId::Middle
        );
        assert_eq!(
            from_winit_mouse_button(winit::event::MouseButton::Other(99)),
            MouseButtonId::Other(99)
        );
    }

    #[test]
    fn test_map_gilrs_button_and_axis() {
        assert_eq!(map_gilrs_button(Button::South), GamepadButtonId::South);
        assert_eq!(map_gilrs_button(Button::East), GamepadButtonId::East);
        assert_eq!(map_gilrs_button(Button::North), GamepadButtonId::North);
        assert_eq!(map_gilrs_button(Button::West), GamepadButtonId::West);
        assert_eq!(map_gilrs_button(Button::DPadUp), GamepadButtonId::DPadUp);
        assert_eq!(
            map_gilrs_button(Button::LeftTrigger2),
            GamepadButtonId::LeftTrigger2
        );

        assert_eq!(map_gilrs_axis(Axis::LeftStickX), GamepadAxisId::LeftStickX);
        assert_eq!(map_gilrs_axis(Axis::LeftStickY), GamepadAxisId::LeftStickY);
        assert_eq!(
            map_gilrs_axis(Axis::RightStickX),
            GamepadAxisId::RightStickX
        );
    }
}

#[cfg(test)]
mod hermit_ring_tests {
    use super::*;

    #[test]
    fn hermit_gamepad_ring_ingests_hid_events_sanitizes_axes_and_tracks_active_pad() {
        let mut ring = HermitGamepadRingBridge::new();
        let mut server = InputServer::default();

        assert!(ring.is_virtual());
        assert_eq!(ring.active_force_feedback_pad(), None);

        assert!(ring.push_hid_button(2, GamepadButtonId::South, true, 1.0));
        assert!(ring.push_hid_axis(2, GamepadAxisId::LeftStickX, f32::NAN));
        assert!(ring.push_hid_axis(2, GamepadAxisId::LeftStickY, 2.5));
        assert!(ring.is_hardware());
        assert!(ring.is_pad_connected(2));
        assert_eq!(ring.active_force_feedback_pad(), Some(2));
        assert_eq!(ring.pending_event_count(), 3);

        let drained = ring.poll_events(&mut server);
        assert_eq!(drained, 3);
        assert!(server.is_action_pressed("ui_accept"));
        assert_eq!(ring.stats().events_pushed, 3);
        assert_eq!(ring.stats().events_drained, 3);
        assert_eq!(ring.stats().events_dropped_overflow, 0);

        ring.set_pad_connected(2, false);
        assert_eq!(ring.active_force_feedback_pad(), None);
        assert!(ring.is_virtual());
    }

    #[test]
    fn hermit_gamepad_ring_overflow_accounting_never_silently_drops() {
        let mut ring = HermitGamepadRingBridge::with_capacities(2, 2);
        assert!(ring.push_hid_button(0, GamepadButtonId::South, true, 1.0));
        assert!(ring.push_hid_button(0, GamepadButtonId::East, true, 1.0));
        // Third push overflows capacity 2, evicting oldest and recording exact drop count
        assert!(!ring.push_hid_button(0, GamepadButtonId::North, true, 1.0));
        assert_eq!(ring.pending_event_count(), 2);
        assert_eq!(ring.stats().events_dropped_overflow, 1);

        let r0 = RumbleEffect::new(0, 0.2, 0.1, 50);
        let r1 = RumbleEffect::new(0, 0.5, 0.4, 100);
        let r2 = RumbleEffect::new(0, 0.9, 0.8, 150);
        assert!(ring.queue_rumble(r0));
        assert!(ring.queue_rumble(r1));
        assert!(!ring.queue_rumble(r2));
        assert_eq!(ring.stats().rumbles_dropped_overflow, 1);
        assert_eq!(ring.pop_rumble(), Some(r1));
        assert_eq!(ring.pop_rumble(), Some(r2));
        assert_eq!(ring.pop_rumble(), None);
        assert_eq!(ring.stats().rumbles_popped, 2);
    }

    #[test]
    fn hermit_gamepad_ring_overflow_resyncs_authoritative_state_without_stuck_controls() {
        let mut ring = HermitGamepadRingBridge::with_capacities(2, 2);
        let mut server = InputServer::default();

        // Frame 1: hold South (ui_accept) and tilt LeftStickX right (+1.0)
        assert!(ring.push_hid_button(0, GamepadButtonId::South, true, 1.0));
        assert!(ring.push_hid_axis(0, GamepadAxisId::LeftStickX, 1.0));
        ring.begin_frame_and_poll(&mut server);
        assert!(server.is_action_pressed("ui_accept"));
        assert!(server.get_axis("ui_left", "ui_right") > 0.5);

        // Frame 2: release South and center LeftStickX, then overflow the ring so both events
        // are evicted before poll_events runs.
        assert!(ring.push_hid_button(0, GamepadButtonId::South, false, 0.0));
        assert!(ring.push_hid_axis(0, GamepadAxisId::LeftStickX, 0.0));
        assert!(!ring.push_hid_button(0, GamepadButtonId::North, true, 1.0));
        assert!(!ring.push_hid_button(0, GamepadButtonId::West, true, 1.0));
        assert_eq!(ring.stats().events_dropped_overflow, 2);

        ring.begin_frame_and_poll(&mut server);
        assert!(
            !server.is_action_pressed("ui_accept"),
            "evicted button release must not leave ui_accept stuck pressed"
        );
        assert_eq!(
            server.get_axis("ui_left", "ui_right"),
            0.0,
            "evicted axis neutral must not leave stick stuck tilted"
        );
    }
}
