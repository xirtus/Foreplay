// SPDX-License-Identifier: MPL-2.0
//! What a person can turn on a kind, and how it stands.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// What has to be done again when a setting changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Changes {
    /// The thing is grown again.
    #[default]
    Shape,
    /// Only its colour: the grown shape is kept, and [`crate::Skin::dye`] says which parts take it.
    Look,
}

/// A number between two ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dial {
    pub lowest: f32,
    pub highest: f32,
    pub usual: f32,
    /// Shown behind the number: "m", "years", "". Free text.
    pub unit: &'static str,
    /// Only whole numbers.
    pub whole: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SettingKind {
    Dial(Dial),
    /// One of a list, by its key and the name a person sees.
    Choice {
        options: &'static [(&'static str, &'static str)],
        usual: &'static str,
    },
    /// Linear colour. `None` leaves the kind its natural colours.
    Colour {
        usual: Option<[f32; 3]>,
    },
    Switch {
        usual: bool,
    },
}

/// One thing to turn. The key is saved in plans, so it never changes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Setting {
    pub key: &'static str,
    pub label: &'static str,
    /// What it does, in a few plain words: "how long the leaves get".
    pub hint: &'static str,
    pub kind: SettingKind,
    /// Shown at once. The others wait behind "More". Three or four a kind.
    pub front: bool,
    pub changes: Changes,
}

impl Setting {
    /// What its dial counts, `""` for anything else.
    #[must_use]
    pub const fn unit(&self) -> &'static str {
        match &self.kind {
            SettingKind::Dial(d) => d.unit,
            _ => "",
        }
    }
    #[must_use]
    pub const fn dial(
        key: &'static str,
        label: &'static str,
        hint: &'static str,
        [lowest, highest]: [f32; 2],
        usual: f32,
        unit: &'static str,
    ) -> Self {
        let kind = SettingKind::Dial(Dial {
            lowest,
            highest,
            usual,
            unit,
            whole: false,
        });
        Self {
            key,
            label,
            hint,
            kind,
            front: false,
            changes: Changes::Shape,
        }
    }
    #[must_use]
    pub const fn count(
        key: &'static str,
        label: &'static str,
        hint: &'static str,
        [lowest, highest]: [u16; 2],
        usual: u16,
    ) -> Self {
        let kind = SettingKind::Dial(Dial {
            lowest: lowest as f32,
            highest: highest as f32,
            usual: usual as f32,
            unit: "",
            whole: true,
        });
        Self {
            key,
            label,
            hint,
            kind,
            front: false,
            changes: Changes::Shape,
        }
    }
    #[must_use]
    pub const fn choice(
        key: &'static str,
        label: &'static str,
        hint: &'static str,
        options: &'static [(&'static str, &'static str)],
        usual: &'static str,
    ) -> Self {
        let kind = SettingKind::Choice { options, usual };
        Self {
            key,
            label,
            hint,
            kind,
            front: false,
            changes: Changes::Shape,
        }
    }
    #[must_use]
    pub const fn colour(key: &'static str, label: &'static str, hint: &'static str) -> Self {
        let kind = SettingKind::Colour { usual: None };
        Self {
            key,
            label,
            hint,
            kind,
            front: true,
            changes: Changes::Look,
        }
    }
    #[must_use]
    pub const fn switch(
        key: &'static str,
        label: &'static str,
        hint: &'static str,
        usual: bool,
    ) -> Self {
        let kind = SettingKind::Switch { usual };
        Self {
            key,
            label,
            hint,
            kind,
            front: false,
            changes: Changes::Shape,
        }
    }
    /// Show it at once instead of behind "More".
    #[must_use]
    pub const fn front(mut self) -> Self {
        self.front = true;
        self
    }
    /// It changes colour or finish only.
    #[must_use]
    pub const fn look(mut self) -> Self {
        self.changes = Changes::Look;
        self
    }
    /// The value it has until somebody turns it.
    #[must_use]
    pub fn usual(&self) -> Value {
        match self.kind {
            SettingKind::Dial(d) => Value::Number(d.usual),
            SettingKind::Choice { usual, .. } => Value::Choice(usual.into()),
            SettingKind::Colour { usual } => Value::Colour(usual),
            SettingKind::Switch { usual } => Value::Switch(usual),
        }
    }
    /// The nearest value this setting can really have. A value of another sort, as from an old
    /// plan, gives the usual one.
    #[must_use]
    pub fn fit(&self, v: &Value) -> Value {
        match (self.kind, v) {
            (SettingKind::Dial(d), Value::Number(n)) if n.is_finite() => {
                let n = n.clamp(d.lowest, d.highest);
                Value::Number(if d.whole { n.round() } else { n })
            }
            (SettingKind::Choice { options, .. }, Value::Choice(c))
                if options.iter().any(|o| o.0 == c) =>
            {
                v.clone()
            }
            (SettingKind::Colour { .. }, Value::Colour(Some(c)))
                if c.iter().all(|x| x.is_finite()) =>
            {
                Value::Colour(Some(c.map(|x| x.clamp(0.0, 1.0))))
            }
            (SettingKind::Colour { .. }, Value::Colour(None))
            | (SettingKind::Switch { .. }, Value::Switch(_)) => v.clone(),
            _ => self.usual(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Value {
    Number(f32),
    Choice(String),
    Colour(Option<[f32; 3]>),
    Switch(bool),
}

/// How the settings of a kind stand. Holds only what somebody turned, so a kind can improve its
/// usual values and gain settings without breaking old plans.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Settings(pub BTreeMap<String, Value>);

impl Settings {
    /// The value of a setting, always one it can have.
    #[must_use]
    pub fn get(&self, s: &Setting) -> Value {
        self.0.get(s.key).map_or_else(|| s.usual(), |v| s.fit(v))
    }
    /// Turn a setting. Its usual value is forgotten rather than kept.
    pub fn set(&mut self, s: &Setting, v: &Value) {
        let v = s.fit(v);
        if v == s.usual() {
            self.0.remove(s.key);
        } else {
            self.0.insert(s.key.into(), v);
        }
    }
    /// The number of a dial, by key, from the list of its kind.
    ///
    /// # Panics
    /// When the list has no dial of that key: a mistake in the kind.
    #[must_use]
    pub fn number(&self, of: &[Setting], key: &str) -> f32 {
        match self.find(of, key) {
            Value::Number(n) => n,
            v => panic!("{key} is no dial but {v:?}"),
        }
    }
    /// The key of the chosen option.
    ///
    /// # Panics
    /// When the list has no choice of that key.
    #[must_use]
    pub fn choice(&self, of: &[Setting], key: &str) -> String {
        match self.find(of, key) {
            Value::Choice(c) => c,
            v => panic!("{key} is no choice but {v:?}"),
        }
    }
    /// The picked colour, or `None` for natural ones.
    ///
    /// # Panics
    /// When the list has no colour of that key.
    #[must_use]
    pub fn colour(&self, of: &[Setting], key: &str) -> Option<[f32; 3]> {
        match self.find(of, key) {
            Value::Colour(c) => c,
            v => panic!("{key} is no colour but {v:?}"),
        }
    }
    /// Whether a switch is on.
    ///
    /// # Panics
    /// When the list has no switch of that key.
    #[must_use]
    pub fn on(&self, of: &[Setting], key: &str) -> bool {
        match self.find(of, key) {
            Value::Switch(b) => b,
            v => panic!("{key} is no switch but {v:?}"),
        }
    }
    fn find(&self, of: &[Setting], key: &str) -> Value {
        let s = of.iter().find(|s| s.key == key);
        self.get(s.unwrap_or_else(|| panic!("no setting {key}")))
    }
    /// The same settings with every value that needs no new growing left out: two that agree here
    /// can share a grown shape.
    #[must_use]
    pub fn shape_only(&self, of: &[Setting]) -> Self {
        let mut out = Self::default();
        for s in of.iter().filter(|s| s.changes == Changes::Shape) {
            out.set(s, &self.get(s));
        }
        out
    }
}
