//! Complete Godot 4 `InputMap` and frame-stateful `InputServer`.
//!
//! Mirrors Godot 4 `InputMap` action mapping, trigger binding, and `InputServer`
//! frame lifecycle (`begin_frame`, `feed_event`, `is_action_pressed`, `is_action_just_pressed`,
//! `is_action_just_released`, `get_action_strength`, `get_axis`, `get_vector`).

use crate::KeyCode;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Compact interned identifier for an action inside [`InputServer`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ActionId(pub u16);

impl ActionId {
    /// Dense array index corresponding to this action id.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Type alias for platform key code identifier.
pub type KeyCodeId = KeyCode;

/// Mouse button identifiers.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum MouseButtonId {
    Left,
    Right,
    Middle,
    Other(u16),
}

/// Standard gamepad physical button identifiers.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum GamepadButtonId {
    South, // Xbox A / PS Cross / Nintendo B
    East,  // Xbox B / PS Circle / Nintendo A
    North, // Xbox Y / PS Triangle / Nintendo X
    West,  // Xbox X / PS Square / Nintendo Y
    C,
    Z,
    LeftTrigger,
    LeftTrigger2,
    RightTrigger,
    RightTrigger2,
    Select,
    Start,
    Mode,
    LeftThumb,
    RightThumb,
    DPadUp,
    DPadDown,
    DPadLeft,
    DPadRight,
    Unknown(u32),
}

/// Gamepad analog stick and trigger axis identifiers.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum GamepadAxisId {
    LeftStickX,
    LeftStickY,
    LeftZ,
    RightStickX,
    RightStickY,
    RightZ,
    DPadX,
    DPadY,
    Unknown(u32),
}

/// Input trigger binding mapping hardware inputs to abstract actions.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum InputTrigger {
    /// Keyboard key with optional modifier requirements.
    Key {
        key: KeyCodeId,
        ctrl: bool,
        shift: bool,
        alt: bool,
        meta: bool,
    },
    /// Mouse button click.
    MouseButton(MouseButtonId),
    /// Gamepad digital or analog button.
    GamepadButton {
        pad: Option<u32>,
        button: GamepadButtonId,
    },
    /// Gamepad axis deflection in positive or negative direction.
    GamepadAxis {
        pad: Option<u32>,
        axis: GamepadAxisId,
        direction: f32,
    },
}

impl InputTrigger {
    /// Create a simple key trigger without modifier requirements.
    #[must_use]
    pub const fn key(key: KeyCodeId) -> Self {
        Self::Key {
            key,
            ctrl: false,
            shift: false,
            alt: false,
            meta: false,
        }
    }

    /// Create a key trigger with specific modifier requirements.
    #[must_use]
    pub const fn key_with_modifiers(
        key: KeyCodeId,
        ctrl: bool,
        shift: bool,
        alt: bool,
        meta: bool,
    ) -> Self {
        Self::Key {
            key,
            ctrl,
            shift,
            alt,
            meta,
        }
    }

    /// Create a mouse button trigger.
    #[must_use]
    pub const fn mouse(button: MouseButtonId) -> Self {
        Self::MouseButton(button)
    }

    /// Create a gamepad button trigger for any pad or a specific pad.
    #[must_use]
    pub const fn gamepad_button(pad: Option<u32>, button: GamepadButtonId) -> Self {
        Self::GamepadButton { pad, button }
    }

    /// Create a gamepad axis directional trigger (direction typically +1.0 or -1.0).
    #[must_use]
    pub const fn gamepad_axis(pad: Option<u32>, axis: GamepadAxisId, direction: f32) -> Self {
        Self::GamepadAxis {
            pad,
            axis,
            direction,
        }
    }
}

/// Single input action configuration in `InputMap`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ActionConfig {
    /// Action analog deadzone (default 0.5).
    pub deadzone: f32,
    /// List of physical triggers mapped to this action.
    pub triggers: Vec<InputTrigger>,
}

impl Default for ActionConfig {
    fn default() -> Self {
        Self {
            deadzone: 0.5,
            triggers: Vec::new(),
        }
    }
}

/// Central registry mapping abstract action names to physical input triggers (Godot 4 `InputMap`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct InputMap {
    actions: BTreeMap<String, ActionConfig>,
    #[serde(skip)]
    revision: u64,
}

impl PartialEq for InputMap {
    fn eq(&self, other: &Self) -> bool {
        self.actions == other.actions
    }
}

impl InputMap {
    /// Create an empty input map.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct `InputMap` populated with Godot 4 standard UI actions (`ui_*`).
    #[must_use]
    pub fn with_godot_defaults() -> Self {
        let mut map = Self::new();

        // ui_accept
        map.add_action("ui_accept", 0.5);
        map.action_add_trigger("ui_accept", InputTrigger::key(KeyCode::Space));
        map.action_add_trigger("ui_accept", InputTrigger::key(KeyCode::Enter));
        map.action_add_trigger(
            "ui_accept",
            InputTrigger::gamepad_button(None, GamepadButtonId::South),
        );

        // ui_cancel
        map.add_action("ui_cancel", 0.5);
        map.action_add_trigger("ui_cancel", InputTrigger::key(KeyCode::Escape));
        map.action_add_trigger(
            "ui_cancel",
            InputTrigger::gamepad_button(None, GamepadButtonId::East),
        );

        // ui_left
        map.add_action("ui_left", 0.5);
        map.action_add_trigger("ui_left", InputTrigger::key(KeyCode::ArrowLeft));
        map.action_add_trigger("ui_left", InputTrigger::key(KeyCode::KeyA));
        map.action_add_trigger(
            "ui_left",
            InputTrigger::gamepad_button(None, GamepadButtonId::DPadLeft),
        );
        map.action_add_trigger(
            "ui_left",
            InputTrigger::gamepad_axis(None, GamepadAxisId::LeftStickX, -1.0),
        );

        // ui_right
        map.add_action("ui_right", 0.5);
        map.action_add_trigger("ui_right", InputTrigger::key(KeyCode::ArrowRight));
        map.action_add_trigger("ui_right", InputTrigger::key(KeyCode::KeyD));
        map.action_add_trigger(
            "ui_right",
            InputTrigger::gamepad_button(None, GamepadButtonId::DPadRight),
        );
        map.action_add_trigger(
            "ui_right",
            InputTrigger::gamepad_axis(None, GamepadAxisId::LeftStickX, 1.0),
        );

        // ui_up
        map.add_action("ui_up", 0.5);
        map.action_add_trigger("ui_up", InputTrigger::key(KeyCode::ArrowUp));
        map.action_add_trigger("ui_up", InputTrigger::key(KeyCode::KeyW));
        map.action_add_trigger(
            "ui_up",
            InputTrigger::gamepad_button(None, GamepadButtonId::DPadUp),
        );
        map.action_add_trigger(
            "ui_up",
            InputTrigger::gamepad_axis(None, GamepadAxisId::LeftStickY, -1.0),
        );

        // ui_down
        map.add_action("ui_down", 0.5);
        map.action_add_trigger("ui_down", InputTrigger::key(KeyCode::ArrowDown));
        map.action_add_trigger("ui_down", InputTrigger::key(KeyCode::KeyS));
        map.action_add_trigger(
            "ui_down",
            InputTrigger::gamepad_button(None, GamepadButtonId::DPadDown),
        );
        map.action_add_trigger(
            "ui_down",
            InputTrigger::gamepad_axis(None, GamepadAxisId::LeftStickY, 1.0),
        );

        // ui_focus_next
        map.add_action("ui_focus_next", 0.5);
        map.action_add_trigger("ui_focus_next", InputTrigger::key(KeyCode::Tab));

        map
    }

    /// Add an action if it does not already exist.
    pub fn add_action(&mut self, action: impl Into<String>, deadzone: f32) {
        let mut inserted = false;
        self.actions.entry(action.into()).or_insert_with(|| {
            inserted = true;
            ActionConfig {
                deadzone: deadzone.clamp(0.0, 1.0),
                triggers: Vec::new(),
            }
        });
        if inserted {
            self.revision = self.revision.wrapping_add(1);
        }
    }

    /// Check whether an action exists in the map.
    #[must_use]
    pub fn has_action(&self, action: &str) -> bool {
        self.actions.contains_key(action)
    }

    /// Erase an action from the map.
    pub fn erase_action(&mut self, action: &str) -> bool {
        let removed = self.actions.remove(action).is_some();
        if removed {
            self.revision = self.revision.wrapping_add(1);
        }
        removed
    }

    /// Add an input trigger to an action.
    pub fn action_add_trigger(&mut self, action: &str, trigger: InputTrigger) {
        if let Some(config) = self.actions.get_mut(action) {
            config.triggers.push(trigger);
            self.revision = self.revision.wrapping_add(1);
        }
    }

    /// Get list of triggers registered for an action.
    #[must_use]
    pub fn triggers_for(&self, action: &str) -> &[InputTrigger] {
        self.actions.get(action).map_or(&[], |cfg| &cfg.triggers)
    }

    /// Get action deadzone threshold.
    #[must_use]
    pub fn action_get_deadzone(&self, action: &str) -> f32 {
        self.actions.get(action).map_or(0.5, |cfg| cfg.deadzone)
    }

    /// Set action deadzone threshold.
    pub fn action_set_deadzone(&mut self, action: &str, deadzone: f32) {
        if let Some(config) = self.actions.get_mut(action) {
            config.deadzone = deadzone.clamp(0.0, 1.0);
            self.revision = self.revision.wrapping_add(1);
        }
    }

    /// Load bindings from Foreplay IR `InputMapIr`.
    pub fn load_from_ir(&mut self, ir: &foreplay_ir::InputMapIr) {
        for (action, bindings) in &ir.actions {
            self.add_action(action, 0.5);
            for b in bindings {
                match b {
                    foreplay_ir::InputBinding::Key { keycode } => {
                        if let Some(key) = parse_key_str(keycode) {
                            self.action_add_trigger(action, InputTrigger::key(key));
                        }
                    }
                    foreplay_ir::InputBinding::MouseButton { button } => {
                        let btn = match *button {
                            0 => MouseButtonId::Left,
                            1 => MouseButtonId::Right,
                            2 => MouseButtonId::Middle,
                            other => MouseButtonId::Other(other as u16),
                        };
                        self.action_add_trigger(action, InputTrigger::mouse(btn));
                    }
                    foreplay_ir::InputBinding::JoyButton { button } => {
                        let btn = match *button {
                            0 => GamepadButtonId::South,
                            1 => GamepadButtonId::East,
                            2 => GamepadButtonId::West,
                            3 => GamepadButtonId::North,
                            other => GamepadButtonId::Unknown(other),
                        };
                        self.action_add_trigger(action, InputTrigger::gamepad_button(None, btn));
                    }
                    foreplay_ir::InputBinding::JoyAxis {
                        axis,
                        direction,
                        deadzone,
                    } => {
                        self.action_set_deadzone(action, *deadzone);
                        let axis_id = match *axis {
                            0 => GamepadAxisId::LeftStickX,
                            1 => GamepadAxisId::LeftStickY,
                            2 => GamepadAxisId::RightStickX,
                            3 => GamepadAxisId::RightStickY,
                            other => GamepadAxisId::Unknown(other),
                        };
                        self.action_add_trigger(
                            action,
                            InputTrigger::gamepad_axis(None, axis_id, *direction),
                        );
                    }
                }
            }
        }
    }
}

fn parse_key_str(s: &str) -> Option<KeyCodeId> {
    match s {
        "Space" => Some(KeyCode::Space),
        "Enter" => Some(KeyCode::Enter),
        "Escape" => Some(KeyCode::Escape),
        "Tab" => Some(KeyCode::Tab),
        "Backspace" => Some(KeyCode::Backspace),
        "Left" => Some(KeyCode::ArrowLeft),
        "Right" => Some(KeyCode::ArrowRight),
        "Up" => Some(KeyCode::ArrowUp),
        "Down" => Some(KeyCode::ArrowDown),
        "A" => Some(KeyCode::KeyA),
        "B" => Some(KeyCode::KeyB),
        "C" => Some(KeyCode::KeyC),
        "D" => Some(KeyCode::KeyD),
        "E" => Some(KeyCode::KeyE),
        "F" => Some(KeyCode::KeyF),
        "G" => Some(KeyCode::KeyG),
        "H" => Some(KeyCode::KeyH),
        "I" => Some(KeyCode::KeyI),
        "J" => Some(KeyCode::KeyJ),
        "K" => Some(KeyCode::KeyK),
        "L" => Some(KeyCode::KeyL),
        "M" => Some(KeyCode::KeyM),
        "N" => Some(KeyCode::KeyN),
        "O" => Some(KeyCode::KeyO),
        "P" => Some(KeyCode::KeyP),
        "Q" => Some(KeyCode::KeyQ),
        "R" => Some(KeyCode::KeyR),
        "S" => Some(KeyCode::KeyS),
        "T" => Some(KeyCode::KeyT),
        "U" => Some(KeyCode::KeyU),
        "V" => Some(KeyCode::KeyV),
        "W" => Some(KeyCode::KeyW),
        "X" => Some(KeyCode::KeyX),
        "Y" => Some(KeyCode::KeyY),
        "Z" => Some(KeyCode::KeyZ),
        "0" => Some(KeyCode::Num0),
        "1" => Some(KeyCode::Num1),
        "2" => Some(KeyCode::Num2),
        "3" => Some(KeyCode::Num3),
        "4" => Some(KeyCode::Num4),
        "5" => Some(KeyCode::Num5),
        "6" => Some(KeyCode::Num6),
        "7" => Some(KeyCode::Num7),
        "8" => Some(KeyCode::Num8),
        "9" => Some(KeyCode::Num9),
        _ => None,
    }
}

/// Normalized raw hardware input event fed into `InputServer`.
#[derive(Clone, Debug, PartialEq)]
pub enum InputEvent {
    /// Keyboard key event.
    Key {
        key: KeyCodeId,
        pressed: bool,
        ctrl: bool,
        shift: bool,
        alt: bool,
        meta: bool,
    },
    /// Mouse button event.
    MouseButton {
        button: MouseButtonId,
        pressed: bool,
    },
    /// Mouse motion relative and absolute coordinates.
    MouseMotion { delta: [f32; 2], position: [f32; 2] },
    /// Gamepad button event.
    GamepadButton {
        pad: u32,
        button: GamepadButtonId,
        pressed: bool,
        strength: f32,
    },
    /// Gamepad analog axis event.
    GamepadAxis {
        pad: u32,
        axis: GamepadAxisId,
        value: f32, // -1.0 ..= 1.0
    },
}

const KEY_CODE_COUNT: usize = 51;
const GAMEPAD_BTN_STD_COUNT: usize = 19;
const GAMEPAD_AXIS_STD_COUNT: usize = 8;

#[inline]
const fn keycode_index(key: KeyCodeId) -> usize {
    match key {
        KeyCode::KeyA => 0,
        KeyCode::KeyB => 1,
        KeyCode::KeyC => 2,
        KeyCode::KeyD => 3,
        KeyCode::KeyE => 4,
        KeyCode::KeyF => 5,
        KeyCode::KeyG => 6,
        KeyCode::KeyH => 7,
        KeyCode::KeyI => 8,
        KeyCode::KeyJ => 9,
        KeyCode::KeyK => 10,
        KeyCode::KeyL => 11,
        KeyCode::KeyM => 12,
        KeyCode::KeyN => 13,
        KeyCode::KeyO => 14,
        KeyCode::KeyP => 15,
        KeyCode::KeyQ => 16,
        KeyCode::KeyR => 17,
        KeyCode::KeyS => 18,
        KeyCode::KeyT => 19,
        KeyCode::KeyU => 20,
        KeyCode::KeyV => 21,
        KeyCode::KeyW => 22,
        KeyCode::KeyX => 23,
        KeyCode::KeyY => 24,
        KeyCode::KeyZ => 25,
        KeyCode::Num0 => 26,
        KeyCode::Num1 => 27,
        KeyCode::Num2 => 28,
        KeyCode::Num3 => 29,
        KeyCode::Num4 => 30,
        KeyCode::Num5 => 31,
        KeyCode::Num6 => 32,
        KeyCode::Num7 => 33,
        KeyCode::Num8 => 34,
        KeyCode::Num9 => 35,
        KeyCode::Space => 36,
        KeyCode::Enter => 37,
        KeyCode::Escape => 38,
        KeyCode::Tab => 39,
        KeyCode::Backspace => 40,
        KeyCode::ShiftLeft => 41,
        KeyCode::ShiftRight => 42,
        KeyCode::ControlLeft => 43,
        KeyCode::ControlRight => 44,
        KeyCode::AltLeft => 45,
        KeyCode::AltRight => 46,
        KeyCode::ArrowUp => 47,
        KeyCode::ArrowDown => 48,
        KeyCode::ArrowLeft => 49,
        KeyCode::ArrowRight => 50,
    }
}

#[inline]
const fn mouse_std_index(button: MouseButtonId) -> Option<usize> {
    match button {
        MouseButtonId::Left => Some(0),
        MouseButtonId::Right => Some(1),
        MouseButtonId::Middle => Some(2),
        MouseButtonId::Other(_) => None,
    }
}

#[inline]
const fn gamepad_btn_std_index(button: GamepadButtonId) -> Option<usize> {
    match button {
        GamepadButtonId::South => Some(0),
        GamepadButtonId::East => Some(1),
        GamepadButtonId::North => Some(2),
        GamepadButtonId::West => Some(3),
        GamepadButtonId::C => Some(4),
        GamepadButtonId::Z => Some(5),
        GamepadButtonId::LeftTrigger => Some(6),
        GamepadButtonId::LeftTrigger2 => Some(7),
        GamepadButtonId::RightTrigger => Some(8),
        GamepadButtonId::RightTrigger2 => Some(9),
        GamepadButtonId::Select => Some(10),
        GamepadButtonId::Start => Some(11),
        GamepadButtonId::Mode => Some(12),
        GamepadButtonId::LeftThumb => Some(13),
        GamepadButtonId::RightThumb => Some(14),
        GamepadButtonId::DPadUp => Some(15),
        GamepadButtonId::DPadDown => Some(16),
        GamepadButtonId::DPadLeft => Some(17),
        GamepadButtonId::DPadRight => Some(18),
        GamepadButtonId::Unknown(_) => None,
    }
}

#[inline]
const fn gamepad_axis_std_index(axis: GamepadAxisId) -> Option<usize> {
    match axis {
        GamepadAxisId::LeftStickX => Some(0),
        GamepadAxisId::LeftStickY => Some(1),
        GamepadAxisId::LeftZ => Some(2),
        GamepadAxisId::RightStickX => Some(3),
        GamepadAxisId::RightStickY => Some(4),
        GamepadAxisId::RightZ => Some(5),
        GamepadAxisId::DPadX => Some(6),
        GamepadAxisId::DPadY => Some(7),
        GamepadAxisId::Unknown(_) => None,
    }
}

/// Inline zero-allocation per-pad float storage for up to 4 concurrent pads (desktop + dual XR
/// controllers), falling back to a tiny `Vec` if more than 4 distinct pad IDs are active.
#[derive(Clone, Debug, Default)]
struct PadValues {
    inline: [(u32, f32); 4],
    inline_len: u8,
    overflow: Vec<(u32, f32)>,
}

impl PadValues {
    #[inline]
    fn set(&mut self, pad: u32, value: f32) -> bool {
        let len = usize::from(self.inline_len);
        for slot in &mut self.inline[..len] {
            if slot.0 == pad {
                if slot.1.to_bits() == value.to_bits() {
                    return false;
                }
                slot.1 = value;
                return true;
            }
        }
        for slot in &mut self.overflow {
            if slot.0 == pad {
                if slot.1.to_bits() == value.to_bits() {
                    return false;
                }
                slot.1 = value;
                return true;
            }
        }
        if value == 0.0 {
            return false;
        }
        if len < self.inline.len() {
            self.inline[len] = (pad, value);
            self.inline_len += 1;
        } else {
            self.overflow.push((pad, value));
        }
        true
    }

    #[inline]
    fn get(&self, pad: u32) -> f32 {
        let len = usize::from(self.inline_len);
        for &(p, v) in &self.inline[..len] {
            if p == pad {
                return v;
            }
        }
        for &(p, v) in &self.overflow {
            if p == pad {
                return v;
            }
        }
        0.0
    }

    #[inline]
    fn max_positive(&self) -> f32 {
        let mut max_s = 0.0_f32;
        let len = usize::from(self.inline_len);
        for &(_, v) in &self.inline[..len] {
            if v > max_s {
                max_s = v;
            }
        }
        for &(_, v) in &self.overflow {
            if v > max_s {
                max_s = v;
            }
        }
        max_s
    }

    #[inline]
    fn max_projected(&self, dir_sign: f32) -> f32 {
        let mut max_proj = 0.0_f32;
        let len = usize::from(self.inline_len);
        for &(_, v) in &self.inline[..len] {
            let proj = v * dir_sign;
            if proj > max_proj {
                max_proj = proj;
            }
        }
        for &(_, v) in &self.overflow {
            let proj = v * dir_sign;
            if proj > max_proj {
                max_proj = proj;
            }
        }
        max_proj
    }
}

fn set_unknown_pad_value(
    list: &mut Vec<(u32, PadValues)>,
    raw_id: u32,
    pad: u32,
    value: f32,
) -> bool {
    if let Some((_, vals)) = list.iter_mut().find(|(id, _)| *id == raw_id) {
        vals.set(pad, value)
    } else if value == 0.0 {
        false
    } else {
        let mut vals = PadValues::default();
        let changed = vals.set(pad, value);
        list.push((raw_id, vals));
        changed
    }
}

#[derive(Clone, Copy, PartialEq, Debug, Default)]
struct ActionRuntimeState {
    strength: f32,
    is_pressed: bool,
    just_pressed: bool,
    just_released: bool,
}

#[derive(Clone, Copy, Debug)]
struct CompiledAction {
    deadzone: f32,
    trigger_start: usize,
    trigger_len: usize,
}

impl CompiledAction {
    const TOMBSTONE: Self = Self {
        deadzone: 1.0,
        trigger_start: 0,
        trigger_len: 0,
    };
}

/// Central frame-stateful input server managing action transitions and vector computation (Godot 4 `Input`).
///
/// Internally interns action names into stable append-only [`ActionId`] slots (with tombstones
/// for removed actions) and a flat reverse trigger index + dirty-action bitset so steady-state
/// `feed_event` and batched XR sync run with zero heap allocations and O(affected actions) work.
#[derive(Clone, Debug)]
pub struct InputServer {
    map: InputMap,
    synced_map_revision: u64,
    index_dirty: bool,
    action_ids: HashMap<String, ActionId>,
    action_states: Vec<ActionRuntimeState>,
    compiled_actions: Vec<CompiledAction>,
    compiled_triggers: Vec<InputTrigger>,
    reverse_pool: Vec<ActionId>,
    key_ranges: [(usize, usize); KEY_CODE_COUNT],
    modifier_range: (usize, usize),
    mouse_std_ranges: [(usize, usize); 3],
    mouse_other_ranges: HashMap<u16, (usize, usize)>,
    gamepad_btn_std_ranges: [(usize, usize); GAMEPAD_BTN_STD_COUNT],
    gamepad_btn_unknown_ranges: HashMap<u32, (usize, usize)>,
    gamepad_axis_std_ranges: [(usize, usize); GAMEPAD_AXIS_STD_COUNT],
    gamepad_axis_unknown_ranges: HashMap<u32, (usize, usize)>,
    dirty_words: Vec<u64>,
    any_dirty: bool,
    // Zero-allocation raw state caches
    pressed_keys_mask: u64,
    pressed_mouse_std_mask: u8,
    pressed_mouse_other: Vec<u16>,
    gamepad_buttons_std: [PadValues; GAMEPAD_BTN_STD_COUNT],
    gamepad_buttons_unknown: Vec<(u32, PadValues)>,
    gamepad_axes_std: [PadValues; GAMEPAD_AXIS_STD_COUNT],
    gamepad_axes_unknown: Vec<(u32, PadValues)>,
    ctrl_down: bool,
    shift_down: bool,
    alt_down: bool,
    meta_down: bool,
}

impl Default for InputServer {
    fn default() -> Self {
        Self::new(InputMap::with_godot_defaults())
    }
}

impl InputServer {
    /// Initialize input server with the given input map.
    #[must_use]
    pub fn new(map: InputMap) -> Self {
        let initial_rev = map.revision.wrapping_sub(1);
        let mut server = Self {
            map,
            synced_map_revision: initial_rev,
            index_dirty: true,
            action_ids: HashMap::new(),
            action_states: Vec::new(),
            compiled_actions: Vec::new(),
            compiled_triggers: Vec::new(),
            reverse_pool: Vec::new(),
            key_ranges: [(0, 0); KEY_CODE_COUNT],
            modifier_range: (0, 0),
            mouse_std_ranges: [(0, 0); 3],
            mouse_other_ranges: HashMap::new(),
            gamepad_btn_std_ranges: [(0, 0); GAMEPAD_BTN_STD_COUNT],
            gamepad_btn_unknown_ranges: HashMap::new(),
            gamepad_axis_std_ranges: [(0, 0); GAMEPAD_AXIS_STD_COUNT],
            gamepad_axis_unknown_ranges: HashMap::new(),
            dirty_words: Vec::new(),
            any_dirty: false,
            pressed_keys_mask: 0,
            pressed_mouse_std_mask: 0,
            pressed_mouse_other: Vec::new(),
            gamepad_buttons_std: std::array::from_fn(|_| PadValues::default()),
            gamepad_buttons_unknown: Vec::new(),
            gamepad_axes_std: std::array::from_fn(|_| PadValues::default()),
            gamepad_axes_unknown: Vec::new(),
            ctrl_down: false,
            shift_down: false,
            alt_down: false,
            meta_down: false,
        };
        server.rebuild_index();
        server.flush_dirty_actions();
        server
    }

    /// Access active input map.
    #[must_use]
    pub const fn map(&self) -> &InputMap {
        &self.map
    }

    /// Mutable access to input map.
    ///
    /// Marks the compiled binding index dirty so mutations and whole-map replacements rebuild on
    /// the next [`Self::begin_frame`], [`Self::feed_event`], [`Self::feed_event_batched`], or
    /// [`Self::flush_batched_events`] call.
    pub fn map_mut(&mut self) -> &mut InputMap {
        self.index_dirty = true;
        &mut self.map
    }

    /// Resolve an action name to its compact [`ActionId`] for zero-hash indexed queries.
    #[inline]
    #[must_use]
    pub fn resolve_action(&self, action: &str) -> Option<ActionId> {
        self.action_ids.get(action).copied()
    }

    /// Begin a new engine frame.
    ///
    /// Clears single-frame transition flags (`just_pressed` and `just_released`).
    pub fn begin_frame(&mut self) {
        if self.index_dirty || self.synced_map_revision != self.map.revision {
            self.rebuild_index();
        }
        for state in &mut self.action_states {
            state.just_pressed = false;
            state.just_released = false;
        }
    }

    /// Feed a raw hardware input event into the server and immediately update affected actions.
    pub fn feed_event(&mut self, event: InputEvent) {
        self.apply_event_internal(event, false);
    }

    /// Feed a raw hardware input event into the server, deferring action recomputation until
    /// [`Self::flush_batched_events`] is called (ideal for multi-binding per-frame XR/HID sync).
    #[inline]
    pub fn feed_event_batched(&mut self, event: InputEvent) {
        self.apply_event_internal(event, true);
    }

    /// Recompute every action affected by prior [`Self::feed_event_batched`] calls in a single
    /// cache-friendly pass with zero heap allocations.
    #[inline]
    pub fn flush_batched_events(&mut self) {
        if self.index_dirty || self.synced_map_revision != self.map.revision {
            self.rebuild_index();
        }
        if self.any_dirty {
            self.flush_dirty_actions();
        }
    }

    fn rebuild_index(&mut self) {
        let mut prev_ids = std::mem::take(&mut self.action_ids);
        self.action_ids.reserve(self.map.actions.len());
        for compiled in &mut self.compiled_actions {
            *compiled = CompiledAction::TOMBSTONE;
        }
        self.compiled_triggers.clear();

        let mut key_buckets: [Vec<ActionId>; KEY_CODE_COUNT] = std::array::from_fn(|_| Vec::new());
        let mut modifier_bucket: Vec<ActionId> = Vec::new();
        let mut mouse_std_buckets: [Vec<ActionId>; 3] = std::array::from_fn(|_| Vec::new());
        let mut mouse_other_buckets: HashMap<u16, Vec<ActionId>> = HashMap::new();
        let mut pad_btn_std_buckets: [Vec<ActionId>; GAMEPAD_BTN_STD_COUNT] =
            std::array::from_fn(|_| Vec::new());
        let mut pad_btn_unknown_buckets: HashMap<u32, Vec<ActionId>> = HashMap::new();
        let mut pad_axis_std_buckets: [Vec<ActionId>; GAMEPAD_AXIS_STD_COUNT] =
            std::array::from_fn(|_| Vec::new());
        let mut pad_axis_unknown_buckets: HashMap<u32, Vec<ActionId>> = HashMap::new();

        for (action_name, config) in &self.map.actions {
            // Preserve existing ActionId slots for surviving actions; append fresh slots for new
            // actions so cached IDs are never silently redirected to unrelated actions.
            let id = if let Some(existing_id) = prev_ids.remove(action_name) {
                existing_id
            } else {
                let next_idx = self.action_states.len();
                if next_idx >= u16::MAX as usize {
                    continue;
                }
                self.action_states.push(ActionRuntimeState::default());
                self.compiled_actions.push(CompiledAction::TOMBSTONE);
                ActionId(next_idx as u16)
            };
            self.action_ids.insert(action_name.clone(), id);

            let trigger_start = self.compiled_triggers.len();
            for trigger in &config.triggers {
                self.compiled_triggers.push(trigger.clone());
                match *trigger {
                    InputTrigger::Key {
                        key,
                        ctrl,
                        shift,
                        alt,
                        meta,
                    } => {
                        key_buckets[keycode_index(key)].push(id);
                        if ctrl || shift || alt || meta {
                            modifier_bucket.push(id);
                        }
                    }
                    InputTrigger::MouseButton(button) => {
                        if let Some(m_idx) = mouse_std_index(button) {
                            mouse_std_buckets[m_idx].push(id);
                        } else if let MouseButtonId::Other(other) = button {
                            mouse_other_buckets.entry(other).or_default().push(id);
                        }
                    }
                    InputTrigger::GamepadButton { button, .. } => {
                        if let Some(b_idx) = gamepad_btn_std_index(button) {
                            pad_btn_std_buckets[b_idx].push(id);
                        } else if let GamepadButtonId::Unknown(raw) = button {
                            pad_btn_unknown_buckets.entry(raw).or_default().push(id);
                        }
                    }
                    InputTrigger::GamepadAxis { axis, .. } => {
                        if let Some(a_idx) = gamepad_axis_std_index(axis) {
                            pad_axis_std_buckets[a_idx].push(id);
                        } else if let GamepadAxisId::Unknown(raw) = axis {
                            pad_axis_unknown_buckets.entry(raw).or_default().push(id);
                        }
                    }
                }
            }
            let trigger_len = self.compiled_triggers.len() - trigger_start;
            self.compiled_actions[id.index()] = CompiledAction {
                deadzone: config.deadzone,
                trigger_start,
                trigger_len,
            };
        }

        // Tombstone removed actions: clear their runtime state and leave their slot unallocated.
        for dead_id in prev_ids.into_values() {
            self.action_states[dead_id.index()] = ActionRuntimeState::default();
        }

        self.reverse_pool.clear();
        let append_bucket = |pool: &mut Vec<ActionId>, mut bucket: Vec<ActionId>| -> (usize, usize) {
            if bucket.is_empty() {
                return (0, 0);
            }
            bucket.sort_unstable();
            bucket.dedup();
            let start = pool.len();
            pool.extend_from_slice(&bucket);
            (start, pool.len())
        };

        for (i, bucket) in key_buckets.into_iter().enumerate() {
            self.key_ranges[i] = append_bucket(&mut self.reverse_pool, bucket);
        }
        self.modifier_range = append_bucket(&mut self.reverse_pool, modifier_bucket);

        for (i, bucket) in mouse_std_buckets.into_iter().enumerate() {
            self.mouse_std_ranges[i] = append_bucket(&mut self.reverse_pool, bucket);
        }
        self.mouse_other_ranges.clear();
        for (other, bucket) in mouse_other_buckets {
            let range = append_bucket(&mut self.reverse_pool, bucket);
            self.mouse_other_ranges.insert(other, range);
        }

        for (i, bucket) in pad_btn_std_buckets.into_iter().enumerate() {
            self.gamepad_btn_std_ranges[i] = append_bucket(&mut self.reverse_pool, bucket);
        }
        self.gamepad_btn_unknown_ranges.clear();
        for (raw, bucket) in pad_btn_unknown_buckets {
            let range = append_bucket(&mut self.reverse_pool, bucket);
            self.gamepad_btn_unknown_ranges.insert(raw, range);
        }

        for (i, bucket) in pad_axis_std_buckets.into_iter().enumerate() {
            self.gamepad_axis_std_ranges[i] = append_bucket(&mut self.reverse_pool, bucket);
        }
        self.gamepad_axis_unknown_ranges.clear();
        for (raw, bucket) in pad_axis_unknown_buckets {
            let range = append_bucket(&mut self.reverse_pool, bucket);
            self.gamepad_axis_unknown_ranges.insert(raw, range);
        }

        let words = self.action_states.len().div_ceil(64);
        self.dirty_words.clear();
        self.dirty_words.resize(words, 0);
        let mut any_live = false;
        for &id in self.action_ids.values() {
            let idx = id.index();
            self.dirty_words[idx >> 6] |= 1u64 << (idx & 63);
            any_live = true;
        }
        self.any_dirty = any_live;
        self.index_dirty = false;
        self.synced_map_revision = self.map.revision;
    }

    #[inline]
    fn mark_range_dirty(&mut self, range: (usize, usize)) {
        let (start, end) = range;
        if start >= end {
            return;
        }
        self.any_dirty = true;
        for i in start..end {
            let idx = self.reverse_pool[i].index();
            self.dirty_words[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    fn recalculate_range_now(&mut self, range: (usize, usize)) {
        let (start, end) = range;
        for i in start..end {
            let id = self.reverse_pool[i];
            self.recalculate_action(id);
        }
    }

    fn flush_dirty_actions(&mut self) {
        for word_idx in 0..self.dirty_words.len() {
            let mut bits = self.dirty_words[word_idx];
            if bits == 0 {
                continue;
            }
            self.dirty_words[word_idx] = 0;
            let base = word_idx << 6;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let action_idx = base + tz;
                if action_idx < self.action_states.len() {
                    self.recalculate_action(ActionId(action_idx as u16));
                }
            }
        }
        self.any_dirty = false;
    }

    #[inline]
    fn apply_event_internal(&mut self, event: InputEvent, defer_recompute: bool) {
        if matches!(event, InputEvent::MouseMotion { .. }) {
            return;
        }
        if self.index_dirty || self.synced_map_revision != self.map.revision {
            self.rebuild_index();
        }

        match event {
            InputEvent::Key {
                key,
                pressed,
                ctrl,
                shift,
                alt,
                meta,
            } => {
                let mods_changed = (ctrl != self.ctrl_down)
                    || (shift != self.shift_down)
                    || (alt != self.alt_down)
                    || (meta != self.meta_down);
                self.ctrl_down = ctrl;
                self.shift_down = shift;
                self.alt_down = alt;
                self.meta_down = meta;

                let k_idx = keycode_index(key);
                let bit = 1u64 << k_idx;
                let was_pressed = (self.pressed_keys_mask & bit) != 0;
                if pressed {
                    self.pressed_keys_mask |= bit;
                } else {
                    self.pressed_keys_mask &= !bit;
                }
                let key_changed = was_pressed != pressed;

                if !key_changed && !mods_changed && !self.any_dirty {
                    return;
                }
                if defer_recompute || self.any_dirty || (key_changed && mods_changed) {
                    if key_changed {
                        self.mark_range_dirty(self.key_ranges[k_idx]);
                    }
                    if mods_changed {
                        self.mark_range_dirty(self.modifier_range);
                    }
                    if !defer_recompute {
                        self.flush_dirty_actions();
                    }
                } else if key_changed {
                    self.recalculate_range_now(self.key_ranges[k_idx]);
                } else {
                    self.recalculate_range_now(self.modifier_range);
                }
            }
            InputEvent::MouseButton { button, pressed } => {
                let (changed, range) = if let Some(m_idx) = mouse_std_index(button) {
                    let bit = 1u8 << m_idx;
                    let was = (self.pressed_mouse_std_mask & bit) != 0;
                    if pressed {
                        self.pressed_mouse_std_mask |= bit;
                    } else {
                        self.pressed_mouse_std_mask &= !bit;
                    }
                    (was != pressed, self.mouse_std_ranges[m_idx])
                } else if let MouseButtonId::Other(other) = button {
                    let changed = if pressed {
                        if self.pressed_mouse_other.contains(&other) {
                            false
                        } else {
                            self.pressed_mouse_other.push(other);
                            true
                        }
                    } else if let Some(pos) =
                        self.pressed_mouse_other.iter().position(|&b| b == other)
                    {
                        self.pressed_mouse_other.swap_remove(pos);
                        true
                    } else {
                        false
                    };
                    (
                        changed,
                        self.mouse_other_ranges.get(&other).copied().unwrap_or((0, 0)),
                    )
                } else {
                    (false, (0, 0))
                };

                if !changed && !self.any_dirty {
                    return;
                }
                if defer_recompute || self.any_dirty {
                    if changed {
                        self.mark_range_dirty(range);
                    }
                    if !defer_recompute {
                        self.flush_dirty_actions();
                    }
                } else {
                    self.recalculate_range_now(range);
                }
            }
            InputEvent::MouseMotion { .. } => {}
            InputEvent::GamepadButton {
                pad,
                button,
                pressed,
                strength,
            } => {
                let st = if pressed {
                    if strength.is_finite() && strength > 0.0 {
                        strength.clamp(0.0, 1.0)
                    } else {
                        1.0
                    }
                } else {
                    0.0
                };
                let (changed, range) = if let Some(b_idx) = gamepad_btn_std_index(button) {
                    (
                        self.gamepad_buttons_std[b_idx].set(pad, st),
                        self.gamepad_btn_std_ranges[b_idx],
                    )
                } else if let GamepadButtonId::Unknown(raw) = button {
                    let changed = set_unknown_pad_value(&mut self.gamepad_buttons_unknown, raw, pad, st);
                    (
                        changed,
                        self.gamepad_btn_unknown_ranges
                            .get(&raw)
                            .copied()
                            .unwrap_or((0, 0)),
                    )
                } else {
                    (false, (0, 0))
                };

                if !changed && !self.any_dirty {
                    return;
                }
                if defer_recompute || self.any_dirty {
                    if changed {
                        self.mark_range_dirty(range);
                    }
                    if !defer_recompute {
                        self.flush_dirty_actions();
                    }
                } else {
                    self.recalculate_range_now(range);
                }
            }
            InputEvent::GamepadAxis { pad, axis, value } => {
                let clean = if value.is_finite() {
                    value.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let (changed, range) = if let Some(a_idx) = gamepad_axis_std_index(axis) {
                    (
                        self.gamepad_axes_std[a_idx].set(pad, clean),
                        self.gamepad_axis_std_ranges[a_idx],
                    )
                } else if let GamepadAxisId::Unknown(raw) = axis {
                    let changed = set_unknown_pad_value(&mut self.gamepad_axes_unknown, raw, pad, clean);
                    (
                        changed,
                        self.gamepad_axis_unknown_ranges
                            .get(&raw)
                            .copied()
                            .unwrap_or((0, 0)),
                    )
                } else {
                    (false, (0, 0))
                };

                if !changed && !self.any_dirty {
                    return;
                }
                if defer_recompute || self.any_dirty {
                    if changed {
                        self.mark_range_dirty(range);
                    }
                    if !defer_recompute {
                        self.flush_dirty_actions();
                    }
                } else {
                    self.recalculate_range_now(range);
                }
            }
        }
    }

    #[inline]
    fn recalculate_action(&mut self, id: ActionId) {
        let idx = id.index();
        let compiled = self.compiled_actions[idx];
        let mut max_strength = 0.0_f32;

        let end = compiled.trigger_start + compiled.trigger_len;
        for t_idx in compiled.trigger_start..end {
            let s = self.evaluate_trigger_strength(&self.compiled_triggers[t_idx]);
            if s > max_strength {
                max_strength = s;
            }
        }

        let effective_strength = if max_strength >= compiled.deadzone {
            max_strength
        } else {
            0.0
        };

        let is_now_pressed = effective_strength > 0.0;
        let current_entry = &mut self.action_states[idx];

        if is_now_pressed && !current_entry.is_pressed {
            current_entry.just_pressed = true;
        } else if !is_now_pressed && current_entry.is_pressed {
            current_entry.just_released = true;
        }

        current_entry.is_pressed = is_now_pressed;
        current_entry.strength = effective_strength;
    }

    #[inline]
    fn evaluate_trigger_strength(&self, trigger: &InputTrigger) -> f32 {
        match *trigger {
            InputTrigger::Key {
                key,
                ctrl,
                shift,
                alt,
                meta,
            } => {
                if (self.pressed_keys_mask & (1u64 << keycode_index(key))) == 0 {
                    return 0.0;
                }
                if (ctrl && !self.ctrl_down)
                    || (shift && !self.shift_down)
                    || (alt && !self.alt_down)
                    || (meta && !self.meta_down)
                {
                    return 0.0;
                }
                1.0
            }
            InputTrigger::MouseButton(button) => {
                let pressed = if let Some(m_idx) = mouse_std_index(button) {
                    (self.pressed_mouse_std_mask & (1u8 << m_idx)) != 0
                } else if let MouseButtonId::Other(other) = button {
                    self.pressed_mouse_other.contains(&other)
                } else {
                    false
                };
                if pressed { 1.0 } else { 0.0 }
            }
            InputTrigger::GamepadButton { pad, button } => {
                let values = if let Some(b_idx) = gamepad_btn_std_index(button) {
                    &self.gamepad_buttons_std[b_idx]
                } else if let GamepadButtonId::Unknown(raw) = button {
                    let Some((_, vals)) = self.gamepad_buttons_unknown.iter().find(|(id, _)| *id == raw)
                    else {
                        return 0.0;
                    };
                    vals
                } else {
                    return 0.0;
                };
                if let Some(p) = pad {
                    values.get(p)
                } else {
                    values.max_positive()
                }
            }
            InputTrigger::GamepadAxis {
                pad,
                axis,
                direction,
            } => {
                let dir_sign = if direction >= 0.0 { 1.0 } else { -1.0 };
                let values = if let Some(a_idx) = gamepad_axis_std_index(axis) {
                    &self.gamepad_axes_std[a_idx]
                } else if let GamepadAxisId::Unknown(raw) = axis {
                    let Some((_, vals)) = self.gamepad_axes_unknown.iter().find(|(id, _)| *id == raw)
                    else {
                        return 0.0;
                    };
                    vals
                } else {
                    return 0.0;
                };
                let deflection = if let Some(p) = pad {
                    values.get(p) * dir_sign
                } else {
                    values.max_projected(dir_sign)
                };
                if deflection > 0.0 {
                    deflection.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
        }
    }

    /// Returns `true` if the interned action is currently pressed.
    #[inline]
    #[must_use]
    pub fn is_action_id_pressed(&self, id: ActionId) -> bool {
        self.action_states
            .get(id.index())
            .is_some_and(|s| s.is_pressed)
    }

    /// Returns `true` only on the frame step the interned action was initially pressed.
    #[inline]
    #[must_use]
    pub fn is_action_id_just_pressed(&self, id: ActionId) -> bool {
        self.action_states
            .get(id.index())
            .is_some_and(|s| s.just_pressed)
    }

    /// Returns `true` only on the frame step the interned action was released.
    #[inline]
    #[must_use]
    pub fn is_action_id_just_released(&self, id: ActionId) -> bool {
        self.action_states
            .get(id.index())
            .is_some_and(|s| s.just_released)
    }

    /// Returns interned action strength in range `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn get_action_id_strength(&self, id: ActionId) -> f32 {
        self.action_states
            .get(id.index())
            .map_or(0.0, |s| s.strength)
    }

    /// Returns `true` if the action is currently pressed.
    #[inline]
    #[must_use]
    pub fn is_action_pressed(&self, action: &str) -> bool {
        self.resolve_action(action)
            .is_some_and(|id| self.is_action_id_pressed(id))
    }

    /// Returns `true` only on the frame step the action was initially pressed.
    #[inline]
    #[must_use]
    pub fn is_action_just_pressed(&self, action: &str) -> bool {
        self.resolve_action(action)
            .is_some_and(|id| self.is_action_id_just_pressed(id))
    }

    /// Returns `true` only on the frame step the action was released.
    #[inline]
    #[must_use]
    pub fn is_action_just_released(&self, action: &str) -> bool {
        self.resolve_action(action)
            .is_some_and(|id| self.is_action_id_just_released(id))
    }

    /// Returns action strength in range `0.0..=1.0`.
    #[inline]
    #[must_use]
    pub fn get_action_strength(&self, action: &str) -> f32 {
        self.resolve_action(action)
            .map_or(0.0, |id| self.get_action_id_strength(id))
    }

    /// Computes 1D axis deflection (`positive_action_strength - negative_action_strength`).
    #[must_use]
    pub fn get_axis(&self, negative_action: &str, positive_action: &str) -> f32 {
        let neg = self.get_action_strength(negative_action);
        let pos = self.get_action_strength(positive_action);
        pos - neg
    }

    /// Computes a 2D directional vector from 4 actions with radial deadzone clamping (Godot 4 `Input.get_vector`).
    #[must_use]
    pub fn get_vector(
        &self,
        neg_x: &str,
        pos_x: &str,
        neg_y: &str,
        pos_y: &str,
        deadzone: f32,
    ) -> [f32; 2] {
        let x = self.get_axis(neg_x, pos_x);
        let y = self.get_axis(neg_y, pos_y);

        let len = (x * x + y * y).sqrt();
        let dz = deadzone.clamp(0.0, 0.999);

        if len <= dz || len <= 1e-7 {
            return [0.0, 0.0];
        }

        // Remap length past deadzone to [0.0, 1.0] and clamp to unit circle
        let remapped = ((len - dz) / (1.0 - dz)).clamp(0.0, 1.0);
        let inv_len = 1.0 / len;

        [x * inv_len * remapped, y * inv_len * remapped]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_input_map_godot_defaults() {
        let map = InputMap::with_godot_defaults();
        assert!(map.has_action("ui_accept"));
        assert!(map.has_action("ui_cancel"));
        assert!(map.has_action("ui_left"));
        assert!(map.has_action("ui_right"));
        assert!(map.has_action("ui_up"));
        assert!(map.has_action("ui_down"));
        assert!(map.has_action("ui_focus_next"));

        let accept_triggers = map.triggers_for("ui_accept");
        assert!(accept_triggers.len() >= 3);
        assert_eq!(map.action_get_deadzone("ui_accept"), 0.5);
    }

    #[test]
    fn test_input_map_add_erase_trigger() {
        let mut map = InputMap::new();
        assert!(!map.has_action("custom_jump"));

        map.add_action("custom_jump", 0.3);
        assert!(map.has_action("custom_jump"));
        assert_eq!(map.action_get_deadzone("custom_jump"), 0.3);

        map.action_add_trigger("custom_jump", InputTrigger::key(KeyCode::Space));
        map.action_add_trigger(
            "custom_jump",
            InputTrigger::gamepad_button(None, GamepadButtonId::South),
        );
        assert_eq!(map.triggers_for("custom_jump").len(), 2);

        map.action_set_deadzone("custom_jump", 0.4);
        assert_eq!(map.action_get_deadzone("custom_jump"), 0.4);

        assert!(map.erase_action("custom_jump"));
        assert!(!map.has_action("custom_jump"));
        assert!(map.triggers_for("custom_jump").is_empty());
    }

    #[test]
    fn test_input_map_load_from_ir() {
        let mut ir = foreplay_ir::InputMapIr::new();
        ir.bind("skate_ollie", foreplay_ir::InputBinding::key("Space"));
        ir.bind("skate_ollie", foreplay_ir::InputBinding::joy_button(0));
        ir.bind("steer", foreplay_ir::InputBinding::joy_axis(0, 1.0, 0.25));

        let mut map = InputMap::new();
        map.load_from_ir(&ir);

        assert!(map.has_action("skate_ollie"));
        assert_eq!(map.triggers_for("skate_ollie").len(), 2);
        assert!(map.has_action("steer"));
        assert_eq!(map.action_get_deadzone("steer"), 0.25);
    }

    #[test]
    fn test_input_server_key_press_and_just_pressed_lifecycle() {
        let map = InputMap::with_godot_defaults();
        let mut server = InputServer::new(map);

        assert!(!server.is_action_pressed("ui_accept"));
        assert!(!server.is_action_just_pressed("ui_accept"));

        // Frame 1: Key down
        server.feed_event(InputEvent::Key {
            key: KeyCode::Space,
            pressed: true,
            ctrl: false,
            shift: false,
            alt: false,
            meta: false,
        });

        assert!(server.is_action_pressed("ui_accept"));
        assert!(server.is_action_just_pressed("ui_accept"));
        assert!(!server.is_action_just_released("ui_accept"));
        assert_eq!(server.get_action_strength("ui_accept"), 1.0);

        // Frame 2: Begin new frame
        server.begin_frame();
        assert!(server.is_action_pressed("ui_accept"));
        assert!(
            !server.is_action_just_pressed("ui_accept"),
            "just_pressed must clear on new frame"
        );
        assert!(!server.is_action_just_released("ui_accept"));

        // Frame 3: Key up
        server.feed_event(InputEvent::Key {
            key: KeyCode::Space,
            pressed: false,
            ctrl: false,
            shift: false,
            alt: false,
            meta: false,
        });

        assert!(!server.is_action_pressed("ui_accept"));
        assert!(!server.is_action_just_pressed("ui_accept"));
        assert!(server.is_action_just_released("ui_accept"));

        // Frame 4: Next frame
        server.begin_frame();
        assert!(!server.is_action_pressed("ui_accept"));
        assert!(
            !server.is_action_just_released("ui_accept"),
            "just_released must clear on new frame"
        );
    }

    #[test]
    fn test_input_server_analog_axis_deadzone() {
        let map = InputMap::with_godot_defaults(); // ui_right deadzone is 0.5
        let mut server = InputServer::new(map);

        // Deflect stick X to 0.3 (below 0.5 deadzone)
        server.feed_event(InputEvent::GamepadAxis {
            pad: 0,
            axis: GamepadAxisId::LeftStickX,
            value: 0.3,
        });
        assert!(!server.is_action_pressed("ui_right"));
        assert_eq!(server.get_action_strength("ui_right"), 0.0);

        // Deflect stick X to 0.8 (above deadzone)
        server.feed_event(InputEvent::GamepadAxis {
            pad: 0,
            axis: GamepadAxisId::LeftStickX,
            value: 0.8,
        });
        assert!(server.is_action_pressed("ui_right"));
        assert!((server.get_action_strength("ui_right") - 0.8).abs() < 1e-4);
    }

    #[test]
    fn test_input_server_get_axis_and_vector() {
        let map = InputMap::with_godot_defaults();
        let mut server = InputServer::new(map);

        assert_eq!(server.get_axis("ui_left", "ui_right"), 0.0);

        // Press right
        server.feed_event(InputEvent::Key {
            key: KeyCode::KeyD,
            pressed: true,
            ctrl: false,
            shift: false,
            alt: false,
            meta: false,
        });
        assert_eq!(server.get_axis("ui_left", "ui_right"), 1.0);

        // Press left as well -> balance to 0.0
        server.feed_event(InputEvent::Key {
            key: KeyCode::KeyA,
            pressed: true,
            ctrl: false,
            shift: false,
            alt: false,
            meta: false,
        });
        assert_eq!(server.get_axis("ui_left", "ui_right"), 0.0);

        // Release left
        server.feed_event(InputEvent::Key {
            key: KeyCode::KeyA,
            pressed: false,
            ctrl: false,
            shift: false,
            alt: false,
            meta: false,
        });

        // Also press up
        server.feed_event(InputEvent::Key {
            key: KeyCode::KeyW,
            pressed: true,
            ctrl: false,
            shift: false,
            alt: false,
            meta: false,
        });

        // 2D diagonal vector: x=1.0, y=-1.0 (ui_up is neg_y, ui_down is pos_y)
        let vec = server.get_vector("ui_left", "ui_right", "ui_down", "ui_up", 0.1);
        let len = (vec[0] * vec[0] + vec[1] * vec[1]).sqrt();
        assert!(
            (len - 1.0).abs() < 1e-4,
            "Diagonal vector must be normalized to unit circle length"
        );
        assert!((vec[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);
        assert!((vec[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4);
    }

    #[test]
    fn test_input_server_modifier_keys() {
        let mut map = InputMap::new();
        map.add_action("save", 0.5);
        map.action_add_trigger(
            "save",
            InputTrigger::key_with_modifiers(KeyCode::KeyS, true, false, false, false),
        );

        let mut server = InputServer::new(map);

        // Press S without Ctrl -> does NOT trigger
        server.feed_event(InputEvent::Key {
            key: KeyCode::KeyS,
            pressed: true,
            ctrl: false,
            shift: false,
            alt: false,
            meta: false,
        });
        assert!(!server.is_action_pressed("save"));

        // Press S with Ctrl -> triggers!
        server.feed_event(InputEvent::Key {
            key: KeyCode::KeyS,
            pressed: true,
            ctrl: true,
            shift: false,
            alt: false,
            meta: false,
        });
        assert!(server.is_action_pressed("save"));
    }

    #[test]
    fn test_input_server_mouse_and_gamepad_buttons() {
        let mut map = InputMap::new();
        map.add_action("fire", 0.5);
        map.action_add_trigger("fire", InputTrigger::mouse(MouseButtonId::Left));
        map.action_add_trigger(
            "fire",
            InputTrigger::gamepad_button(Some(0), GamepadButtonId::RightTrigger2),
        );

        let mut server = InputServer::new(map);

        // Mouse click
        server.feed_event(InputEvent::MouseButton {
            button: MouseButtonId::Left,
            pressed: true,
        });
        assert!(server.is_action_pressed("fire"));

        server.feed_event(InputEvent::MouseButton {
            button: MouseButtonId::Left,
            pressed: false,
        });
        assert!(!server.is_action_pressed("fire"));

        // Gamepad trigger on pad 0
        server.feed_event(InputEvent::GamepadButton {
            pad: 0,
            button: GamepadButtonId::RightTrigger2,
            pressed: true,
            strength: 0.9,
        });
        assert!(server.is_action_pressed("fire"));
        assert!((server.get_action_strength("fire") - 0.9).abs() < 1e-4);
    }

    #[test]
    fn test_input_server_map_mut_sync_action_id_and_batched_parity() {
        let mut map = InputMap::with_godot_defaults();
        map.add_action("boost", 0.4);
        map.action_add_trigger(
            "boost",
            InputTrigger::gamepad_button(Some(1), GamepadButtonId::RightTrigger),
        );
        let mut server = InputServer::new(map);

        let boost_id = server.resolve_action("boost").expect("interned action id");
        assert!(!server.is_action_id_pressed(boost_id));

        // MouseMotion must be a pure no-op on action state
        for i in 0..500 {
            server.feed_event(InputEvent::MouseMotion {
                delta: [i as f32 * 0.1, -0.5],
                position: [100.0, 200.0],
            });
        }
        assert!(!server.is_action_id_pressed(boost_id));

        // Batched sync: multiple events flushed once
        server.begin_frame();
        server.feed_event_batched(InputEvent::GamepadButton {
            pad: 1,
            button: GamepadButtonId::RightTrigger,
            pressed: true,
            strength: 0.75,
        });
        server.feed_event_batched(InputEvent::GamepadAxis {
            pad: 0,
            axis: GamepadAxisId::LeftStickX,
            value: 0.85,
        });
        server.flush_batched_events();
        assert!(server.is_action_id_pressed(boost_id));
        assert!(server.is_action_id_just_pressed(boost_id));
        assert!((server.get_action_id_strength(boost_id) - 0.75).abs() < 1e-6);
        assert!(server.is_action_pressed("ui_right"));
        assert!(server.is_action_just_pressed("ui_right"));

        // Dynamic map_mut mutation (deadzone raised above 0.75 + new action added)
        server.begin_frame();
        server.map_mut().action_set_deadzone("boost", 0.9);
        server.map_mut().add_action("dash", 0.2);
        server
            .map_mut()
            .action_add_trigger("dash", InputTrigger::key(KeyCode::ShiftLeft));
        server.feed_event(InputEvent::Key {
            key: KeyCode::ShiftLeft,
            pressed: true,
            ctrl: false,
            shift: true,
            alt: false,
            meta: false,
        });
        let dash_id = server.resolve_action("dash").expect("new action indexed");
        assert!(server.is_action_id_pressed(dash_id));
        assert!(server.is_action_id_just_pressed(dash_id));
        assert!(
            !server.is_action_pressed("boost"),
            "raised deadzone must drop boost below threshold"
        );
        assert!(server.is_action_just_released("boost"));
    }

    #[test]
    fn test_action_ids_preserved_across_map_rebuilds() {
        let mut map = InputMap::new();
        map.add_action("jump", 0.5);
        map.action_add_trigger("jump", InputTrigger::key(KeyCode::Space));
        let mut server = InputServer::new(map);

        let jump_id = server.resolve_action("jump").expect("jump id");

        // Adding a lexicographically earlier action ("crouch") must not redirect jump's ID.
        server.map_mut().add_action("crouch", 0.5);
        server
            .map_mut()
            .action_add_trigger("crouch", InputTrigger::key(KeyCode::KeyC));
        server.feed_event(InputEvent::Key {
            key: KeyCode::Space,
            pressed: true,
            ctrl: false,
            shift: false,
            alt: false,
            meta: false,
        });

        assert_eq!(server.resolve_action("jump"), Some(jump_id));
        let crouch_id = server.resolve_action("crouch").expect("crouch id");
        assert_ne!(crouch_id, jump_id);
        assert!(
            server.is_action_id_pressed(jump_id),
            "cached jump_id must still respond to Space"
        );
        assert!(
            !server.is_action_id_pressed(crouch_id),
            "Space must never activate crouch"
        );
        assert!(server.is_action_pressed("jump"));
        assert!(!server.is_action_pressed("crouch"));

        // Removing "jump" tombstones its slot so adding a new action never aliases it.
        assert!(server.map_mut().erase_action("jump"));
        server.map_mut().add_action("attack", 0.5);
        server
            .map_mut()
            .action_add_trigger("attack", InputTrigger::key(KeyCode::KeyF));
        server.feed_event(InputEvent::Key {
            key: KeyCode::KeyF,
            pressed: true,
            ctrl: false,
            shift: false,
            alt: false,
            meta: false,
        });
        assert_eq!(server.resolve_action("jump"), None);
        let attack_id = server.resolve_action("attack").expect("attack id");
        assert_ne!(attack_id, jump_id);
        assert!(
            !server.is_action_id_pressed(jump_id),
            "tombstoned jump_id must never alias newly added attack"
        );
        assert!(server.is_action_id_pressed(attack_id));
    }

    #[test]
    fn test_whole_map_replacement_with_equal_revision_rebuilds_index() {
        let mut jump_map = InputMap::new();
        jump_map.add_action("jump", 0.5);
        jump_map.action_add_trigger("jump", InputTrigger::key(KeyCode::Space));

        let mut fire_map = InputMap::new();
        fire_map.add_action("fire", 0.5);
        fire_map.action_add_trigger("fire", InputTrigger::key(KeyCode::KeyF));
        assert_eq!(
            jump_map.revision, fire_map.revision,
            "precondition: both freshly built maps share the same revision counter"
        );

        let mut server = InputServer::new(jump_map);
        let old_jump_id = server.resolve_action("jump").expect("jump id");

        *server.map_mut() = fire_map;
        server.feed_event(InputEvent::Key {
            key: KeyCode::KeyF,
            pressed: true,
            ctrl: false,
            shift: false,
            alt: false,
            meta: false,
        });

        assert!(server.map().has_action("fire"));
        assert_eq!(server.resolve_action("jump"), None);
        let fire_id = server
            .resolve_action("fire")
            .expect("replacement map action must be indexed despite equal revision");
        assert_ne!(
            fire_id, old_jump_id,
            "stale jump handle must not alias replacement fire action"
        );
        assert!(server.is_action_pressed("fire"));
        assert!(server.is_action_id_pressed(fire_id));
        assert!(!server.is_action_id_pressed(old_jump_id));
    }
}
