// SPDX-License-Identifier: MPL-2.0
//! Resolve mounted input contexts against desktop physical keys.
use bevy_math::Vec3;
use foreplay_core::mounted_input::{EnhancedInput, InputMap, Phase};
use foreplay_player::hyper::session::*;
use std::{collections::HashSet, path::Path};
use winit::keyboard::KeyCode;

pub(crate) struct Keys {
    input: EnhancedInput,
    held: HashSet<KeyCode>,
    taps: HashSet<KeyCode>,
    swimming: bool,
    mouse: [f32; 2],
    axis: [f32; 2],
    original: Vec<String>,
    overrides: Overrides,
    translations: std::collections::HashMap<KeyCode, KeyCode>,
    pub walking: bool,
}

// The physical override follows a key across the movement and swimming
// contexts so the latter still suppresses lower-priority actions.
pub(crate) type Overrides = std::collections::BTreeMap<String, String>;
const ACTIONS: [(&str, &str); 15] = [
    ("IA_MoveForward", "Forward"),
    ("IA_MoveBackward", "Back"),
    ("IA_MoveLeft", "Left"),
    ("IA_MoveRight", "Right"),
    ("IA_Jump", "Jump"),
    ("IA_Dodge", "Dodge"),
    ("IA_Crouch", "Crouch"),
    ("IA_Walk", "Toggle walk"),
    ("IA_Sprint", "Sprint"),
    ("IA_Toggle_Jetpack", "Jetpack"),
    ("IA_FirstPerson_ThirdPerson_Switch", "Camera"),
    ("IA_ShoulderCamera_Switch", "Shoulder"),
    ("IA_RearCamera", "Rear view"),
    ("IA_TryInteract", "Interact"),
    ("IA_OpenClose_OpenInventory", "Inventory"),
];
fn physical(k: KeyCode) -> Option<String> {
    use KeyCode::*;
    match k {
        Space => Some("SpaceBar".into()),
        ShiftLeft | ShiftRight => Some("LeftShift".into()),
        CapsLock => Some("CapsLock".into()),
        KeyE | KeyK | KeyL | KeyM | KeyZ | KeyG | KeyP | KeyT => None,
        _ => (b'A'..=b'Z')
            .map(|c| (c as char).to_string())
            .find(|s| code(s) == Some(k)),
    }
}
impl Keys {
    fn defaults(map: &InputMap) -> Result<Vec<String>, String> {
        ACTIONS
            .iter()
            .map(|(action, _)| {
                map.contexts
                    .iter()
                    .filter(|c| {
                        matches!(
                            c.name.as_str(),
                            "IM_Movement" | "IM_Camera" | "IM_Interaction" | "IM_OpenInventory"
                        )
                    })
                    .flat_map(|c| &c.mappings)
                    .find(|m| m.action == *action && code(&m.key).is_some())
                    .map(|m| m.key.clone())
                    .ok_or_else(|| format!("No keyboard mapping for {action}"))
            })
            .collect()
    }
    pub(crate) fn keyboard(&self) -> Vec<(String, String)> {
        self.original
            .iter()
            .zip(ACTIONS)
            .map(|(s, (_, label))| (label.to_owned(), self.overrides.get(s).unwrap_or(s).clone()))
            .collect()
    }
    pub(crate) fn configure(&mut self, o: &Overrides) -> Result<(), String> {
        if o.len() > self.original.len() || o.keys().any(|key| !self.original.contains(key)) {
            return Err("Unknown keyboard layout".into());
        }
        let mut seen = HashSet::new();
        let mut replacements = std::collections::HashMap::new();
        for s in &self.original {
            let t = o.get(s).unwrap_or(s);
            let c = code(t).ok_or("Invalid key")?;
            if physical(c).as_ref() != Some(t) {
                return Err("Reserved key".into());
            }
            if !seen.insert(c) {
                return Err(format!("{t} is already assigned"));
            }
            if t != s {
                replacements.insert(code(s).unwrap(), c);
            }
        }
        self.translations = replacements;
        self.overrides = o.clone();
        self.clear();
        Ok(())
    }
    pub(crate) fn bind(&mut self, index: usize, k: KeyCode) -> Result<Overrides, String> {
        let key = physical(k).ok_or("Choose an unused letter, Shift, Space or Caps Lock")?;
        let original = self.original.get(index).ok_or("Unknown action")?;
        let mut o = self.overrides.clone();
        if original != &key {
            o.insert(original.clone(), key);
        } else {
            o.remove(original);
        }
        self.configure(&o)?;
        Ok(o)
    }
    pub(crate) fn settings(&mut self, o: &crate::hyper_widgets::settings::Options) {
        self.axis = [
            o.sensitivity_x * if o.invert_x { -1. } else { 1. },
            o.sensitivity_y * if o.invert_y { -1. } else { 1. },
        ];
    }
}

fn code(k: &str) -> Option<KeyCode> {
    use KeyCode::*;
    let letters = [
        KeyA, KeyB, KeyC, KeyD, KeyE, KeyF, KeyG, KeyH, KeyI, KeyJ, KeyK, KeyL, KeyM, KeyN, KeyO,
        KeyP, KeyQ, KeyR, KeyS, KeyT, KeyU, KeyV, KeyW, KeyX, KeyY, KeyZ,
    ];
    if k.len() == 1 && k.as_bytes()[0].is_ascii_uppercase() {
        return Some(letters[(k.as_bytes()[0] - b'A') as usize]);
    }
    match k {
        "SpaceBar" => Some(Space),
        "LeftShift" => Some(ShiftLeft),
        "CapsLock" => Some(CapsLock),
        "Enter" => Some(Enter),
        "Tab" => Some(Tab),
        "Equals" => Some(Equal),
        "Hyphen" => Some(Minus),
        "Escape" => Some(Escape),
        _ => None,
    }
}
impl Keys {
    pub(crate) fn load(archive: &Path) -> Result<Self, String> {
        let path = archive.join("gameplay/input.json");
        let map: InputMap = serde_json::from_slice(
            &std::fs::read(&path).map_err(|e| format!("{}   {e}", path.display()))?,
        )
        .map_err(|e| e.to_string())?;
        let original = Self::defaults(&map)?;
        let mut input = EnhancedInput::new(map)?;
        for name in [
            "IM_Movement",
            "IM_Camera",
            "IM_Interaction",
            "IM_OpenInventory",
        ] {
            input.set_context(name, Some(10))?;
        }
        Ok(Self {
            input,
            held: Default::default(),
            taps: Default::default(),
            swimming: false,
            mouse: [0.; 2],
            axis: [1.; 2],
            original,
            overrides: Default::default(),
            translations: Default::default(),
            walking: false,
        })
    }
    pub(crate) fn clear(&mut self) {
        self.held.clear();
        self.input.release_all();
        self.taps.clear();
        self.mouse = [0.; 2];
    }
    pub(crate) fn mouse(&mut self, delta: [f32; 2]) {
        for (value, d) in self.mouse.iter_mut().zip(delta) {
            *value = (*value + d).clamp(-1500., 1500.)
        }
    }
    pub(crate) fn key(&mut self, k: KeyCode, down: bool) {
        let k = if k == KeyCode::ShiftRight {
            KeyCode::ShiftLeft
        } else {
            k
        };
        if down {
            if self.held.insert(k) {
                self.taps.insert(k);
            }
        } else {
            self.held.remove(&k);
        }
    }
    pub(crate) fn step(&mut self, swimming: bool) -> Result<Command, String> {
        self.step_for(swimming, false)
    }
    pub(crate) fn step_for(&mut self, swimming: bool, wayfarer: bool) -> Result<Command, String> {
        use KeyCode::*;
        if swimming != self.swimming {
            self.input
                .set_context("IM_Swimming", swimming.then_some(20))?;
            self.swimming = swimming;
        }
        let pressed = |k| self.taps.contains(&k);
        let down = |k| pressed(k) || self.held.contains(&k);
        let source = |k| down(*self.translations.get(&k).unwrap_or(&k));
        let mut buttons = 0;
        let mut walk_toggle = false;
        self.input.tick(
            1. / 120.,
            |k| {
                let state = match k {
                    "MouseX" => self.mouse[0],
                    "MouseY" => self.mouse[1],
                    _ => f32::from(u8::from(code(k).is_some_and(source))),
                };
                Vec3::X * state
            },
            |event| {
                if event.phase == Phase::Started {
                    buttons |= match event.action {
                        "IA_Toggle_Jetpack" => JET,
                        "IA_TryInteract" => INTERACT,
                        "IA_Jump" => JUMP,
                        "IA_Dodge" => VAULT,
                        "IA_FirstPerson_ThirdPerson_Switch" => CAMERA,
                        "IA_ShoulderCamera_Switch" => SHOULDER,
                        "IA_OpenClose_OpenInventory" => INVENTORY,
                        "IA_Walk" => {
                            walk_toggle = true;
                            0
                        }
                        _ => 0,
                    };
                }
            },
        )?;
        if walk_toggle {
            self.walking = !self.walking
        }
        let val = |action| self.input.value(action).x;
        let x = val("IA_MoveRight") + val("IA_MoveLeft");
        let y = val("IA_SwimVerticalUp") - val("IA_SwimVerticalDown").abs() - val("IA_Dive").abs();
        let z = val("IA_MoveForward") + val("IA_MoveBackward");
        let mut apply = |active: bool, key| {
            if active {
                buttons |= key
            }
        };
        apply(source(Space), LIFT);
        apply(val("IA_Sprint").abs() > 0., SPRINT);
        apply(self.walking, WALK);
        apply(val("IA_Crouch").abs() > 0., CROUCH);
        apply(val("IA_RearCamera").abs() > 0., REAR);
        // Preserve any existing user binding to N. The punctuation key
        // remains available in Wayfarer even with a conflicting remap.
        let steed = pressed(Semicolon)
            || (pressed(KeyN) && !self.translations.values().any(|k| *k == KeyN));
        apply(wayfarer && steed, MOUNT);
        apply(pressed(KeyE), ALTERNATE);
        apply(pressed(Enter) || pressed(NumpadEnter), CONFIRM);
        apply(pressed(KeyK), CRAFT);
        apply(pressed(KeyG), BUILD);
        apply(pressed(KeyP), PROFILE);
        apply(pressed(KeyL), QUESTS);
        apply(pressed(Backspace), BACK);
        apply(pressed(BracketLeft), PREVIOUS);
        apply(pressed(BracketRight), NEXT);
        let slot = [
            Digit1, Digit2, Digit3, Digit4, Digit5, Digit6, Digit7, Digit8, Digit9,
        ]
        .into_iter()
        .position(pressed)
        .map_or(0, |i| i as u8 + 1);
        let slot = if slot != 0 {
            slot
        } else if pressed(Comma) {
            17
        } else if wayfarer && pressed(Period) {
            if down(ShiftLeft) { 21 } else { 18 }
        } else if wayfarer && pressed(Quote) {
            20
        } else if wayfarer && pressed(Backslash) {
            19
        } else {
            0
        };
        let axis = |a, b| f32::from(u8::from(down(a))) - f32::from(u8::from(down(b)));
        let mut look = [
            val("IA_Turn") * 0.0024 + axis(ArrowRight, ArrowLeft) * 0.019,
            val("IA_LookUp") * 0.0024 + axis(ArrowUp, ArrowDown) * 0.014,
        ];
        for (value, factor) in look.iter_mut().zip(self.axis) {
            *value = (*value * factor).clamp(-3., 3.);
        }
        let movement = [x, y, z].map(|n| n.clamp(-1., 1.));
        self.taps.clear();
        self.mouse = [0.; 2];
        Ok(Command {
            movement,
            buttons,
            slot,
            look,
            arrival: None,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires local project input data"]
    fn keyboard_contexts_and_tap_release() {
        let path = std::env::var_os("FOREPLAY_HYPER_ARCHIVE").unwrap();
        let mut input = Keys::load(Path::new(&path)).unwrap();
        for (key, mode, slot) in [
            (KeyCode::Comma, false, 17),
            (KeyCode::Comma, true, 17),
            (KeyCode::Period, false, 0),
            (KeyCode::Backslash, false, 0),
            (KeyCode::Period, true, 18),
            (KeyCode::Backslash, true, 19),
            (KeyCode::Quote, false, 0),
            (KeyCode::Quote, true, 20),
        ] {
            input.key(key, true);
            assert_eq!(input.step_for(false, mode).unwrap().slot, slot);
            input.key(key, true);
            assert_eq!(input.step_for(false, mode).unwrap().slot, 0);
            input.key(key, false);
        }
        input.key(KeyCode::KeyW, true);
        input.key(KeyCode::KeyA, true);
        input.key(KeyCode::KeyF, true);
        input.key(KeyCode::KeyF, false);
        let a = input.step(false).unwrap();
        assert_eq!(a.movement, [-1., 0., 1.]);
        assert_eq!(a.buttons & INTERACT, INTERACT);
        assert_eq!(input.step(false).unwrap().buttons & INTERACT, 0);
        input.key(KeyCode::Space, true);
        let dive = input.step(true).unwrap();
        assert_eq!(dive.buttons & JUMP, 0);
        assert!(dive.movement[1] < 0.);
        input.clear();
        let before = input.keyboard();
        assert!(input.bind(0, KeyCode::KeyS).is_err());
        assert!(input.bind(0, KeyCode::KeyM).is_err());
        assert_eq!(before, input.keyboard());
        assert!(input.bind(0, KeyCode::KeyP).is_err());
        assert!(input.bind(0, KeyCode::KeyT).is_err());
        let profile = input.bind(0, KeyCode::KeyO).unwrap();
        input.key(KeyCode::KeyW, true);
        assert_eq!(input.step(false).unwrap().movement, [0.; 3]);
        input.key(KeyCode::KeyO, true);
        assert_eq!(input.step(false).unwrap().movement, [0., 0., 1.]);
        input.clear();
        input.key(KeyCode::KeyO, true);
        assert_eq!(input.step(true).unwrap().movement, [0., 0., 1.]);
        let mut next = Keys::load(Path::new(&path)).unwrap();
        next.configure(&profile).unwrap();
        assert_eq!(next.keyboard(), input.keyboard());
        next.key(KeyCode::KeyF, true);
        assert_ne!(next.step(false).unwrap().buttons & INTERACT, 0);
        next.clear();
        next.key(KeyCode::KeyF, true);
        assert_ne!(next.step(false).unwrap().buttons & INTERACT, 0);
        next.settings(&crate::hyper_widgets::settings::Options {
            invert_x: true,
            sensitivity_y: 2.,
            ..Default::default()
        });
        next.key(KeyCode::ArrowRight, true);
        next.key(KeyCode::ArrowUp, true);
        assert_eq!(next.step(false).unwrap().look, [-0.019, 0.028]);
    }
}
