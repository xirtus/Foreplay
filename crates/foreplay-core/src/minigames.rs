//! Moore's-style Tactile Minigames (`foreplay-core::minigames`).
//!
//! Provides deterministic, rendering-agnostic state machines for:
//! - **Radial Lockpicking (`LockpickMinigame`)**: Skyrim/Moore's-style `-90..=90` degree pick
//!   sweep, sweet-spot band with partial-turn falloff, tension torque, pick durability/breakage,
//!   and unlock state machine.
//! - **Dynamic 3D Book (`DynamicBookState`)**: Multi-page word-wrapped pagination, left/right
//!   spread view, smooth `0.0..=1.0` page-turn progress animation, and named bookmarking.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[inline]
fn clamp_finite_f32(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    let v = if value.is_finite() {
        value.clamp(lo, hi)
    } else {
        fallback.clamp(lo, hi)
    };
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn finite_min_f32(value: f32, min_val: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.max(min_val)
    } else {
        fallback.max(min_val)
    }
}

/// Difficulty preset for radial lockpicking sweet-spot width and durability drain.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum LockDifficulty {
    Novice,
    Apprentice,
    Adept,
    Expert,
    Master,
}

/// Configuration for a [`LockpickMinigame`] instance.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LockpickConfig {
    /// Target sweet-spot center angle in degrees (`-90.0..=90.0`).
    pub sweet_spot_deg: f32,
    /// Half-width of the sweet spot in degrees where the cylinder turns all the way to `1.0`.
    pub sweet_spot_half_width_deg: f32,
    /// Outer falloff width in degrees where the cylinder turns partially before binding.
    pub partial_turn_falloff_deg: f32,
    /// Full durability of a fresh lockpick (`> 0.0`).
    pub max_pick_durability: f32,
    /// Durability drained per second at full tension torque while the pick is binding.
    pub binding_damage_per_sec: f32,
    /// Cylinder rotation progress rate per second at full tension torque.
    pub turn_speed: f32,
    /// Cylinder spring-return speed per second when tension is released.
    pub return_speed: f32,
}

impl Default for LockpickConfig {
    fn default() -> Self {
        Self::for_difficulty(LockDifficulty::Adept, 0.0)
    }
}

impl LockpickConfig {
    /// Construct a balanced lock configuration for a standard difficulty preset.
    #[must_use]
    pub fn for_difficulty(difficulty: LockDifficulty, sweet_spot_deg: f32) -> Self {
        let clamped_spot = clamp_finite_f32(
            sweet_spot_deg,
            LockpickMinigame::MIN_ANGLE_DEG,
            LockpickMinigame::MAX_ANGLE_DEG,
            0.0,
        );
        match difficulty {
            LockDifficulty::Novice => Self {
                sweet_spot_deg: clamped_spot,
                sweet_spot_half_width_deg: 18.0,
                partial_turn_falloff_deg: 36.0,
                max_pick_durability: 1.0,
                binding_damage_per_sec: 0.45,
                turn_speed: 1.4,
                return_speed: 3.0,
            },
            LockDifficulty::Apprentice => Self {
                sweet_spot_deg: clamped_spot,
                sweet_spot_half_width_deg: 12.0,
                partial_turn_falloff_deg: 28.0,
                max_pick_durability: 1.0,
                binding_damage_per_sec: 0.65,
                turn_speed: 1.3,
                return_speed: 3.0,
            },
            LockDifficulty::Adept => Self {
                sweet_spot_deg: clamped_spot,
                sweet_spot_half_width_deg: 8.0,
                partial_turn_falloff_deg: 22.0,
                max_pick_durability: 1.0,
                binding_damage_per_sec: 0.85,
                turn_speed: 1.2,
                return_speed: 3.2,
            },
            LockDifficulty::Expert => Self {
                sweet_spot_deg: clamped_spot,
                sweet_spot_half_width_deg: 4.5,
                partial_turn_falloff_deg: 16.0,
                max_pick_durability: 1.0,
                binding_damage_per_sec: 1.15,
                turn_speed: 1.15,
                return_speed: 3.5,
            },
            LockDifficulty::Master => Self {
                sweet_spot_deg: clamped_spot,
                sweet_spot_half_width_deg: 2.2,
                partial_turn_falloff_deg: 11.0,
                max_pick_durability: 1.0,
                binding_damage_per_sec: 1.5,
                turn_speed: 1.1,
                return_speed: 3.8,
            },
        }
    }
}

/// Current state of the radial lockpicking state machine.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum LockpickStatus {
    /// Cylinder at rest, awaiting tension torque.
    Locked,
    /// Cylinder smoothly turning under tension toward the allowed stop.
    Turning,
    /// Pick is pressed against a bound pin; durability is draining.
    Binding,
    /// The active pick just snapped; another pick is available.
    PickBroken,
    /// Cylinder reached `1.0` inside the sweet spot and unlocked.
    Unlocked,
    /// Final pick snapped and zero picks remain.
    OutOfPicks,
}

/// Skyrim / Moore's-style radial lockpicking minigame state machine.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct LockpickMinigame {
    pub config: LockpickConfig,
    /// Current radial pick angle in degrees (`-90.0..=90.0`).
    pub pick_angle_deg: f32,
    /// Most recent applied tension torque (`0.0..=1.0`).
    pub tension_torque: f32,
    /// Current lock cylinder rotation progress (`0.0..=1.0`).
    pub cylinder_progress: f32,
    /// Remaining durability of the currently inserted pick.
    pub pick_durability: f32,
    /// Total lockpicks remaining (including the currently inserted one).
    pub picks_remaining: u32,
    /// Current tactile jitter intensity (`0.0..=1.0`) when binding.
    pub jitter_intensity: f32,
    /// Current unlock state machine status.
    pub status: LockpickStatus,
}

impl LockpickMinigame {
    /// Minimum allowed radial pick angle in degrees.
    pub const MIN_ANGLE_DEG: f32 = -90.0;
    /// Maximum allowed radial pick angle in degrees.
    pub const MAX_ANGLE_DEG: f32 = 90.0;

    /// Create a new radial lockpicking minigame with custom configuration.
    #[must_use]
    pub fn new(config: LockpickConfig, picks_remaining: u32) -> Self {
        let config = LockpickConfig {
            sweet_spot_deg: clamp_finite_f32(
                config.sweet_spot_deg,
                Self::MIN_ANGLE_DEG,
                Self::MAX_ANGLE_DEG,
                0.0,
            ),
            sweet_spot_half_width_deg: clamp_finite_f32(
                config.sweet_spot_half_width_deg,
                0.0,
                90.0,
                8.0,
            ),
            partial_turn_falloff_deg: clamp_finite_f32(
                config.partial_turn_falloff_deg,
                1e-4,
                180.0,
                22.0,
            ),
            max_pick_durability: finite_min_f32(config.max_pick_durability, 0.01, 1.0),
            binding_damage_per_sec: finite_min_f32(config.binding_damage_per_sec, 0.0, 0.85),
            turn_speed: finite_min_f32(config.turn_speed, 0.0, 1.2),
            return_speed: finite_min_f32(config.return_speed, 0.0, 3.2),
        };
        let status = if picks_remaining == 0 {
            LockpickStatus::OutOfPicks
        } else {
            LockpickStatus::Locked
        };
        let pick_durability = if picks_remaining == 0 {
            0.0
        } else {
            config.max_pick_durability
        };
        Self {
            config,
            pick_angle_deg: 0.0,
            tension_torque: 0.0,
            cylinder_progress: 0.0,
            pick_durability,
            picks_remaining,
            jitter_intensity: 0.0,
            status,
        }
    }

    /// Create a new radial lockpicking minigame from a difficulty preset and target sweet spot.
    #[must_use]
    pub fn from_difficulty(
        difficulty: LockDifficulty,
        sweet_spot_deg: f32,
        picks_remaining: u32,
    ) -> Self {
        Self::new(
            LockpickConfig::for_difficulty(difficulty, sweet_spot_deg),
            picks_remaining,
        )
    }

    /// Set the pick angle directly in degrees (clamped to `-90.0..=90.0`).
    /// While tension is actively being applied (`tension_torque > 0.0`), pick angle is held fixed.
    pub fn set_pick_angle(&mut self, angle_deg: f32) {
        if !angle_deg.is_finite() {
            return;
        }
        if self.tension_torque <= 0.0
            && !matches!(
                self.status,
                LockpickStatus::Unlocked | LockpickStatus::OutOfPicks
            )
        {
            self.pick_angle_deg =
                clamp_finite_f32(angle_deg, Self::MIN_ANGLE_DEG, Self::MAX_ANGLE_DEG, 0.0);
        }
    }

    /// Rotate the pick by `delta_deg` degrees (clamped to `-90.0..=90.0`).
    pub fn rotate_pick(&mut self, delta_deg: f32) {
        if !delta_deg.is_finite() {
            return;
        }
        let base = clamp_finite_f32(
            self.pick_angle_deg,
            Self::MIN_ANGLE_DEG,
            Self::MAX_ANGLE_DEG,
            0.0,
        );
        self.set_pick_angle(base + delta_deg);
    }

    /// Returns true if the current pick angle lies inside the sweet-spot band.
    #[must_use]
    pub fn is_in_sweet_spot(&self) -> bool {
        if !self.pick_angle_deg.is_finite()
            || !self.config.sweet_spot_deg.is_finite()
            || !self.config.sweet_spot_half_width_deg.is_finite()
        {
            return false;
        }
        (self.pick_angle_deg - self.config.sweet_spot_deg).abs()
            <= self.config.sweet_spot_half_width_deg.max(0.0)
    }

    /// Maximum cylinder turn progress (`0.0..=1.0`) permitted at the current pick angle.
    #[must_use]
    pub fn max_allowed_progress(&self) -> f32 {
        let angle = clamp_finite_f32(
            self.pick_angle_deg,
            Self::MIN_ANGLE_DEG,
            Self::MAX_ANGLE_DEG,
            0.0,
        );
        let spot = clamp_finite_f32(
            self.config.sweet_spot_deg,
            Self::MIN_ANGLE_DEG,
            Self::MAX_ANGLE_DEG,
            0.0,
        );
        let dist = (angle - spot).abs();
        let half_w = finite_min_f32(self.config.sweet_spot_half_width_deg, 0.0, 0.0);
        if dist <= half_w {
            return 1.0;
        }
        let falloff = finite_min_f32(self.config.partial_turn_falloff_deg, 1e-4, 1e-4);
        let outside = dist - half_w;
        if outside >= falloff {
            0.05
        } else {
            let t = clamp_finite_f32(1.0 - (outside / falloff), 0.0, 1.0, 0.0);
            0.05 + 0.90 * t
        }
    }

    /// Acknowledge a broken pick and ready the next pick in the lock.
    pub fn insert_next_pick(&mut self) {
        if self.status == LockpickStatus::PickBroken && self.picks_remaining > 0 {
            self.status = LockpickStatus::Locked;
            self.pick_durability = finite_min_f32(self.config.max_pick_durability, 0.01, 1.0);
            self.cylinder_progress = 0.0;
            self.jitter_intensity = 0.0;
        }
    }

    /// Advance the lockpicking simulation by `dt` seconds with `tension_torque` in `0.0..=1.0`.
    pub fn step(&mut self, dt: f32, tension_torque: f32) -> LockpickStatus {
        if matches!(
            self.status,
            LockpickStatus::Unlocked | LockpickStatus::OutOfPicks
        ) {
            self.tension_torque = 0.0;
            self.jitter_intensity = 0.0;
            return self.status;
        }

        if dt <= 0.0 || !dt.is_finite() || !tension_torque.is_finite() {
            return self.status;
        }

        let max_dur = finite_min_f32(self.config.max_pick_durability, 0.01, 1.0);
        if !self.cylinder_progress.is_finite() {
            self.cylinder_progress = 0.0;
        }
        if !self.pick_durability.is_finite() {
            self.pick_durability = max_dur;
        }

        let torque = clamp_finite_f32(tension_torque, 0.0, 1.0, 0.0);
        self.tension_torque = torque;

        // If a pick just broke, require tension release (or insert_next_pick) before resuming.
        if self.status == LockpickStatus::PickBroken {
            if torque <= 0.0 {
                self.insert_next_pick();
            }
            return self.status;
        }

        if torque > 0.0 {
            let max_prog = clamp_finite_f32(self.max_allowed_progress(), 0.0, 1.0, 0.05);
            let turn_speed = finite_min_f32(self.config.turn_speed, 0.0, 0.0);
            let damage_rate = finite_min_f32(self.config.binding_damage_per_sec, 0.0, 0.0);
            let next_prog = clamp_finite_f32(
                self.cylinder_progress + turn_speed * torque * dt,
                0.0,
                max_prog,
                self.cylinder_progress.clamp(0.0, max_prog),
            );
            self.cylinder_progress = next_prog;

            if max_prog >= 1.0 - 1e-5 && self.cylinder_progress >= 1.0 - 1e-5 {
                self.cylinder_progress = 1.0;
                self.jitter_intensity = 0.0;
                self.status = LockpickStatus::Unlocked;
            } else if self.cylinder_progress >= max_prog - 1e-5 {
                // Cylinder hit the pin stop and is binding.
                self.status = LockpickStatus::Binding;
                self.jitter_intensity = torque;
                let next_dur = self.pick_durability - damage_rate * torque * dt;
                self.pick_durability = if next_dur.is_finite() { next_dur } else { 0.0 };

                if self.pick_durability <= 0.0 {
                    self.picks_remaining = self.picks_remaining.saturating_sub(1);
                    self.cylinder_progress = 0.0;
                    self.jitter_intensity = 0.0;
                    if self.picks_remaining > 0 {
                        self.pick_durability = max_dur;
                        self.status = LockpickStatus::PickBroken;
                    } else {
                        self.pick_durability = 0.0;
                        self.status = LockpickStatus::OutOfPicks;
                    }
                }
            } else {
                self.status = LockpickStatus::Turning;
                self.jitter_intensity = 0.0;
            }
        } else {
            let return_speed = finite_min_f32(self.config.return_speed, 0.0, 0.0);
            self.cylinder_progress = clamp_finite_f32(
                self.cylinder_progress - return_speed * dt,
                0.0,
                1.0,
                0.0,
            );
            self.jitter_intensity = 0.0;
            self.status = LockpickStatus::Locked;
        }

        self.status
    }
}

/// Direction of an active 3D book page-turn animation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum PageTurnDirection {
    Forward,
    Backward,
}

/// In-flight page turn transition state (`progress` in `0.0..=1.0`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PageTurnAnimation {
    pub direction: PageTurnDirection,
    /// Normalized turn progress in `0.0..=1.0`.
    pub progress: f32,
    /// Total duration of the page turn in seconds.
    pub duration_secs: f32,
}

/// Visible left/right open spread of a [`DynamicBookState`].
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct BookSpread {
    pub spread_index: usize,
    pub left_page_index: Option<usize>,
    pub left_text: String,
    pub right_page_index: Option<usize>,
    pub right_text: String,
}

/// Dynamic 3D Book state with word-wrapped pagination, left/right spread view,
/// smooth page-turn progress (`0.0..=1.0`), and bookmarking.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct DynamicBookState {
    pub title: String,
    pages: Vec<String>,
    current_spread: usize,
    active_turn: Option<PageTurnAnimation>,
    bookmarks: BTreeMap<usize, String>,
    pub chars_per_line: usize,
    pub lines_per_page: usize,
}

impl DynamicBookState {
    /// Paginate arbitrary UTF-8 text into pages respecting `chars_per_line` and `lines_per_page`.
    #[must_use]
    pub fn paginate_text(text: &str, chars_per_line: usize, lines_per_page: usize) -> Vec<String> {
        let max_cols = chars_per_line.max(1);
        let max_lines = lines_per_page.max(1);

        let mut wrapped_lines: Vec<String> = Vec::new();
        for raw_line in text.split('\n') {
            let trimmed = raw_line.trim_end_matches('\r');
            if trimmed.is_empty() {
                wrapped_lines.push(String::new());
                continue;
            }

            let mut current = String::new();
            let mut current_len = 0usize;

            for word in trimmed.split_whitespace() {
                let word_len = word.chars().count();
                if current_len == 0 {
                    if word_len <= max_cols {
                        current.push_str(word);
                        current_len = word_len;
                    } else {
                        // Hard-split oversized token across lines without dropping characters.
                        let mut chars = word.chars().peekable();
                        while chars.peek().is_some() {
                            let chunk: String = chars.by_ref().take(max_cols).collect();
                            let chunk_len = chunk.chars().count();
                            if chars.peek().is_some() {
                                wrapped_lines.push(chunk);
                            } else {
                                current = chunk;
                                current_len = chunk_len;
                            }
                        }
                    }
                } else if current_len + 1 + word_len <= max_cols {
                    current.push(' ');
                    current.push_str(word);
                    current_len += 1 + word_len;
                } else {
                    wrapped_lines.push(std::mem::take(&mut current));
                    if word_len <= max_cols {
                        current.push_str(word);
                        current_len = word_len;
                    } else {
                        current_len = 0;
                        let mut chars = word.chars().peekable();
                        while chars.peek().is_some() {
                            let chunk: String = chars.by_ref().take(max_cols).collect();
                            let chunk_len = chunk.chars().count();
                            if chars.peek().is_some() {
                                wrapped_lines.push(chunk);
                            } else {
                                current = chunk;
                                current_len = chunk_len;
                            }
                        }
                    }
                }
            }

            if !current.is_empty() {
                wrapped_lines.push(current);
            }
        }

        if wrapped_lines.is_empty() {
            return vec![String::new()];
        }

        wrapped_lines
            .chunks(max_lines)
            .map(|chunk| chunk.join("\n"))
            .collect()
    }

    /// Create a dynamic book by paginating raw body text.
    #[must_use]
    pub fn from_text(
        title: impl Into<String>,
        text: &str,
        chars_per_line: usize,
        lines_per_page: usize,
    ) -> Self {
        let pages = Self::paginate_text(text, chars_per_line, lines_per_page);
        Self {
            title: title.into(),
            pages,
            current_spread: 0,
            active_turn: None,
            bookmarks: BTreeMap::new(),
            chars_per_line: chars_per_line.max(1),
            lines_per_page: lines_per_page.max(1),
        }
    }

    /// Create a dynamic book from pre-paginated page strings.
    #[must_use]
    pub fn from_pages(title: impl Into<String>, pages: Vec<String>) -> Self {
        let pages = if pages.is_empty() {
            vec![String::new()]
        } else {
            pages
        };
        Self {
            title: title.into(),
            pages,
            current_spread: 0,
            active_turn: None,
            bookmarks: BTreeMap::new(),
            chars_per_line: 40,
            lines_per_page: 16,
        }
    }

    /// Total number of paginated pages.
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.pages.len()
    }

    /// Total number of two-page spreads.
    #[must_use]
    pub fn spread_count(&self) -> usize {
        self.pages.len().div_ceil(2).max(1)
    }

    /// Current zero-based spread index.
    #[must_use]
    pub const fn current_spread_index(&self) -> usize {
        self.current_spread
    }

    /// Read-only access to all paginated page contents.
    #[must_use]
    pub fn pages(&self) -> &[String] {
        &self.pages
    }

    /// View of the currently open left and right pages.
    #[must_use]
    pub fn current_spread_view(&self) -> BookSpread {
        let left_idx = self.current_spread * 2;
        let right_idx = left_idx + 1;
        let (left_page_index, left_text) = match self.pages.get(left_idx) {
            Some(text) => (Some(left_idx), text.clone()),
            None => (None, String::new()),
        };
        let (right_page_index, right_text) = match self.pages.get(right_idx) {
            Some(text) => (Some(right_idx), text.clone()),
            None => (None, String::new()),
        };
        BookSpread {
            spread_index: self.current_spread,
            left_page_index,
            left_text,
            right_page_index,
            right_text,
        }
    }

    /// Begin a smooth forward page turn to the next spread.
    /// Returns `false` if already on the last spread or a turn is already in progress.
    pub fn turn_next(&mut self, duration_secs: f32) -> bool {
        if self.active_turn.is_some() || self.current_spread + 1 >= self.spread_count() {
            return false;
        }
        self.active_turn = Some(PageTurnAnimation {
            direction: PageTurnDirection::Forward,
            progress: 0.0,
            duration_secs: duration_secs.max(1e-4),
        });
        true
    }

    /// Begin a smooth backward page turn to the previous spread.
    /// Returns `false` if already on the first spread or a turn is already in progress.
    pub fn turn_prev(&mut self, duration_secs: f32) -> bool {
        if self.active_turn.is_some() || self.current_spread == 0 {
            return false;
        }
        self.active_turn = Some(PageTurnAnimation {
            direction: PageTurnDirection::Backward,
            progress: 0.0,
            duration_secs: duration_secs.max(1e-4),
        });
        true
    }

    /// Active page-turn animation state, if turning.
    #[must_use]
    pub const fn active_turn(&self) -> Option<PageTurnAnimation> {
        self.active_turn
    }

    /// Normalized page-turn progress in `0.0..=1.0` (`0.0` when idle).
    #[must_use]
    pub fn turn_progress(&self) -> f32 {
        self.active_turn.map_or(0.0, |t| t.progress)
    }

    /// Advance the active page-turn animation by `dt_secs`.
    /// Returns the updated turn progress (`0.0..=1.0`), committing the spread when reaching `1.0`.
    pub fn step_turn(&mut self, dt_secs: f32) -> f32 {
        let Some(mut turn) = self.active_turn else {
            return 0.0;
        };
        if dt_secs <= 0.0 || !dt_secs.is_finite() {
            return turn.progress;
        }

        turn.progress = (turn.progress + dt_secs / turn.duration_secs).clamp(0.0, 1.0);
        if turn.progress >= 1.0 {
            match turn.direction {
                PageTurnDirection::Forward => {
                    if self.current_spread + 1 < self.spread_count() {
                        self.current_spread += 1;
                    }
                }
                PageTurnDirection::Backward => {
                    self.current_spread = self.current_spread.saturating_sub(1);
                }
            }
            self.active_turn = None;
            1.0
        } else {
            self.active_turn = Some(turn);
            turn.progress
        }
    }

    /// Add or update a named bookmark on `page_index`. Returns `false` if out of bounds.
    pub fn add_bookmark(&mut self, page_index: usize, label: impl Into<String>) -> bool {
        if page_index >= self.pages.len() {
            return false;
        }
        self.bookmarks.insert(page_index, label.into());
        true
    }

    /// Remove a bookmark on `page_index`. Returns `true` if one existed.
    pub fn remove_bookmark(&mut self, page_index: usize) -> bool {
        self.bookmarks.remove(&page_index).is_some()
    }

    /// Toggle a bookmark on `page_index`. Returns `true` if bookmarked after toggling.
    pub fn toggle_bookmark(&mut self, page_index: usize) -> bool {
        if page_index >= self.pages.len() {
            return false;
        }
        if self.bookmarks.remove(&page_index).is_some() {
            false
        } else {
            self.bookmarks
                .insert(page_index, format!("Page {}", page_index + 1));
            true
        }
    }

    /// Check whether `page_index` is bookmarked.
    #[must_use]
    pub fn is_bookmarked(&self, page_index: usize) -> bool {
        self.bookmarks.contains_key(&page_index)
    }

    /// Read-only access to all bookmarks ordered by page index.
    #[must_use]
    pub fn bookmarks(&self) -> &BTreeMap<usize, String> {
        &self.bookmarks
    }

    /// Jump directly to the spread containing `page_index`, cancelling any active page turn.
    pub fn jump_to_page(&mut self, page_index: usize) -> bool {
        if page_index >= self.pages.len() {
            return false;
        }
        self.current_spread = page_index / 2;
        self.active_turn = None;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lockpick_unlocks_when_in_sweet_spot() {
        let mut game = LockpickMinigame::from_difficulty(LockDifficulty::Adept, 35.0, 3);
        game.set_pick_angle(37.0); // Within +/- 8 deg sweet spot
        assert!(game.is_in_sweet_spot());

        let mut unlocked = false;
        for _ in 0..30 {
            if game.step(0.05, 1.0) == LockpickStatus::Unlocked {
                unlocked = true;
                break;
            }
        }
        assert!(unlocked);
        assert!((game.cylinder_progress - 1.0).abs() < 1e-5);
        assert_eq!(game.picks_remaining, 3);
    }

    #[test]
    fn lockpick_clamps_angle_binds_and_breaks_picks() {
        let mut game = LockpickMinigame::from_difficulty(LockDifficulty::Expert, -40.0, 2);
        game.set_pick_angle(150.0);
        assert!((game.pick_angle_deg - 90.0).abs() < 1e-5);
        assert!(!game.is_in_sweet_spot());

        let mut broke_first = false;
        for _ in 0..60 {
            let status = game.step(0.05, 1.0);
            if status == LockpickStatus::PickBroken {
                broke_first = true;
                break;
            }
        }
        assert!(
            broke_first,
            "pick should snap when forced outside sweet spot"
        );
        assert_eq!(game.picks_remaining, 1);

        // Release tension to insert next pick
        assert_eq!(game.step(0.05, 0.0), LockpickStatus::Locked);

        // Break the final pick
        let mut out_of_picks = false;
        for _ in 0..60 {
            if game.step(0.05, 1.0) == LockpickStatus::OutOfPicks {
                out_of_picks = true;
                break;
            }
        }
        assert!(out_of_picks);
        assert_eq!(game.picks_remaining, 0);
    }

    #[test]
    fn lockpick_partial_turn_increases_closer_to_sweet_spot() {
        let mut game = LockpickMinigame::from_difficulty(LockDifficulty::Novice, 0.0, 3);
        game.set_pick_angle(60.0);
        let far_max = game.max_allowed_progress();
        game.set_pick_angle(25.0);
        let near_max = game.max_allowed_progress();
        game.set_pick_angle(5.0);
        let sweet_max = game.max_allowed_progress();

        assert!(far_max < near_max);
        assert!(near_max < sweet_max);
        assert!((sweet_max - 1.0).abs() < 1e-5);
    }

    #[test]
    fn dynamic_book_paginates_turns_spreads_and_bookmarks() {
        let text = "Chapter One\nThe quick brown fox jumps over the lazy dog repeatedly in the quiet library.\n\nChapter Two\nDust motes drifted through golden shafts of sunlight across ancient leather bindings.";
        let mut book = DynamicBookState::from_text("Codex of Caves", text, 24, 3);

        assert!(book.page_count() >= 3, "text should span at least 3 pages");
        assert!(book.spread_count() >= 2);

        let spread0 = book.current_spread_view();
        assert_eq!(spread0.left_page_index, Some(0));
        assert_eq!(spread0.right_page_index, Some(1));
        assert!(spread0.left_text.contains("Chapter One"));

        // Smooth forward turn
        assert!(book.turn_next(0.5));
        assert!(
            !book.turn_next(0.5),
            "cannot start second turn while turning"
        );
        let p_mid = book.step_turn(0.25);
        assert!((p_mid - 0.5).abs() < 1e-5);
        assert_eq!(book.current_spread_index(), 0);

        let p_end = book.step_turn(0.25);
        assert!((p_end - 1.0).abs() < 1e-5);
        assert_eq!(book.current_spread_index(), 1);
        assert_eq!(book.turn_progress(), 0.0);

        // Bookmarking and jumping
        assert!(book.add_bookmark(2, "Chapter Two"));
        assert!(book.is_bookmarked(2));
        assert!(book.jump_to_page(0));
        assert_eq!(book.current_spread_index(), 0);
        assert!(book.jump_to_page(2));
        assert_eq!(book.current_spread_index(), 1);
        assert!(!book.toggle_bookmark(2));
        assert!(!book.is_bookmarked(2));
    }
}
