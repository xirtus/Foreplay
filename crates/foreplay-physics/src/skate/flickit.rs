//! Clean-room `MPL-2.0` Flick-It right-stick gesture recognizer.
//!
//! Zero-allocation, Bevy-free, deterministic 201-sample ring buffer with radial
//! deadzone/anti-deadzone normalization, stance mirroring (`Regular`, `Goofy`,
//! `Switch`, `Fakie`), and priority-arbitrated trick pattern matching.

use serde::{Deserialize, Serialize};

/// Fixed capacity of the right-stick sample ring buffer (`201` samples ≈ 3.35 s at 60 Hz).
pub const STICK_HISTORY_LEN: usize = 201;

/// Magnitude below which stick input is treated as exact zero.
pub const ZERO_EPSILON: f32 = 0.001;

/// Default radial deadzone radius (`0.25`).
pub const DEFAULT_RADIAL_DEADZONE: f32 = 0.25;

/// Default radial gain (`1.4285715`, mapping `[0.25, 0.95]` onto `[0.0, 1.0]`).
pub const DEFAULT_RADIAL_GAIN: f32 = 1.428_571_5;

/// Per-axis component filter threshold (`0.1`).
pub const COMPONENT_FILTER_THRESHOLD: f32 = 0.1;

/// Default anticipation magnitude gate (`0.9`) required to arm a pop/crouch node.
pub const DEFAULT_ANTICIPATION_GATE: f32 = 0.9;

/// Default maximum sample gap allowed between consecutive matched pattern nodes.
pub const DEFAULT_MAX_GAP: usize = 10;

/// Maximum number of trick patterns evaluated simultaneously.
pub const MAX_TRICK_CANDIDATES: usize = 10;

/// 2D analog stick sample in `[-1.0, 1.0]^2`.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct Stick2 {
    pub x: f32,
    pub y: f32,
}

impl Stick2 {
    /// Zero stick deflection.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    /// Construct a new stick sample.
    #[must_use]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Euclidean length of the stick vector.
    #[must_use]
    pub fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y).sqrt()
    }

    /// Euclidean distance to another stick vector.
    #[must_use]
    pub fn distance(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        (dx * dx + dy * dy).sqrt()
    }

    /// Feed exact IEEE-754 bits into an FNV-1a hash accumulator.
    pub(crate) fn hash_bits(self, hash: &mut u64) {
        fnv1a_u32(hash, self.x.to_bits());
        fnv1a_u32(hash, self.y.to_bits());
    }
}

/// Skater riding stance used to mirror stick gestures into canonical space.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum Stance {
    /// Left foot forward, riding forward (canonical unmirrored frame).
    #[default]
    Regular,
    /// Right foot forward, riding forward (X mirrored).
    Goofy,
    /// Opposite foot forward from natural stance (X mirrored).
    Switch,
    /// Natural stance riding tail-first (Y mirrored).
    Fakie,
}

impl Stance {
    /// Compute the axis-mirroring transform from raw stick space to canonical Regular space.
    #[must_use]
    pub const fn mirror_state(self) -> MirrorState {
        match self {
            Self::Regular => MirrorState {
                flip_x: false,
                flip_y: false,
            },
            Self::Goofy | Self::Switch => MirrorState {
                flip_x: true,
                flip_y: false,
            },
            Self::Fakie => MirrorState {
                flip_x: false,
                flip_y: true,
            },
        }
    }

    /// Toggle between primary and switch stances.
    #[must_use]
    pub const fn toggle_switch(self) -> Self {
        match self {
            Self::Regular => Self::Switch,
            Self::Switch => Self::Regular,
            Self::Goofy => Self::Fakie,
            Self::Fakie => Self::Goofy,
        }
    }
}

/// Axis-mirroring state applied to right-stick samples before pattern matching.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct MirrorState {
    pub flip_x: bool,
    pub flip_y: bool,
}

impl MirrorState {
    /// Transform a stick vector between raw and canonical coordinates (self-inverse).
    #[must_use]
    pub const fn apply(self, stick: Stick2) -> Stick2 {
        Stick2 {
            x: if self.flip_x { -stick.x } else { stick.x },
            y: if self.flip_y { -stick.y } else { stick.y },
        }
    }
}

/// Tunable configuration for radial stick normalization and gesture matching.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct FlickItConfig {
    /// Radial deadzone radius (`0.25` default).
    pub radial_deadzone: f32,
    /// Radial anti-deadzone offset added after deadzone subtraction (`0.0` default).
    pub anti_deadzone: f32,
    /// Radial gain applied to post-deadzone magnitude (`1.4285715` default).
    pub radial_gain: f32,
    /// Per-axis noise gate (`0.1` default).
    pub component_filter: f32,
    /// Minimum normalized magnitude required to arm an anticipation node (`0.9` default).
    pub anticipation_gate: f32,
    /// User-tunable stick sensitivity multiplier clamped to `0.40..=1.20`.
    pub stick_multiplier: f32,
    /// Analog trigger threshold in `0.0..=0.9` (`0.20` default).
    pub trigger_threshold: f32,
    /// Maximum number of samples permitted between consecutive pattern nodes (`10` default).
    pub max_gap: usize,
    /// Cooldown samples after a recognized trick to avoid duplicate firing (`8` default).
    pub cooldown_samples: u16,
}

impl Default for FlickItConfig {
    fn default() -> Self {
        Self {
            radial_deadzone: DEFAULT_RADIAL_DEADZONE,
            anti_deadzone: 0.0,
            radial_gain: DEFAULT_RADIAL_GAIN,
            component_filter: COMPONENT_FILTER_THRESHOLD,
            anticipation_gate: DEFAULT_ANTICIPATION_GATE,
            stick_multiplier: 1.0,
            trigger_threshold: 0.20,
            max_gap: DEFAULT_MAX_GAP,
            cooldown_samples: 8,
        }
    }
}

/// Normalize a raw right-stick sample using radial deadzone, anti-deadzone, gain,
/// sensitivity multiplier, and per-axis component filtering.
#[must_use]
pub fn normalize_stick(raw: Stick2, cfg: &FlickItConfig) -> Stick2 {
    if !raw.x.is_finite() || !raw.y.is_finite() {
        return Stick2::ZERO;
    }

    let mult = cfg.stick_multiplier.clamp(0.40, 1.20);
    let sx = raw.x * mult;
    let sy = raw.y * mult;
    let mag = (sx * sx + sy * sy).sqrt();

    if mag <= ZERO_EPSILON || mag <= cfg.radial_deadzone {
        return Stick2::ZERO;
    }

    let remapped =
        ((mag - cfg.radial_deadzone) * cfg.radial_gain + cfg.anti_deadzone).clamp(0.0, 1.0);
    if remapped <= ZERO_EPSILON {
        return Stick2::ZERO;
    }

    let inv_mag = 1.0 / mag;
    let mut nx = sx * inv_mag * remapped;
    let mut ny = sy * inv_mag * remapped;

    if nx.abs() < cfg.component_filter {
        nx = 0.0;
    }
    if ny.abs() < cfg.component_filter {
        ny = 0.0;
    }

    Stick2 { x: nx, y: ny }
}

/// Zero-allocation 201-sample ring buffer storing normalized right-stick history.
#[derive(Clone, PartialEq, Debug)]
pub struct StickRingBuffer {
    samples: [Stick2; STICK_HISTORY_LEN],
    head: usize,
    len: usize,
}

impl Default for StickRingBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl StickRingBuffer {
    /// Create an empty 201-sample ring buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            samples: [Stick2::ZERO; STICK_HISTORY_LEN],
            head: 0,
            len: 0,
        }
    }

    /// Push a new sample, overwriting the oldest sample once full.
    pub fn push(&mut self, sample: Stick2) {
        self.samples[self.head] = sample;
        self.head = (self.head + 1) % STICK_HISTORY_LEN;
        if self.len < STICK_HISTORY_LEN {
            self.len += 1;
        }
    }

    /// Clear all recorded samples.
    pub fn clear(&mut self) {
        self.samples = [Stick2::ZERO; STICK_HISTORY_LEN];
        self.head = 0;
        self.len = 0;
    }

    /// Number of valid samples currently stored (`0..=201`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no samples have been pushed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Retrieve sample by chronological index (`0` = oldest, `len() - 1` = newest).
    #[must_use]
    pub fn get(&self, chrono_idx: usize) -> Option<Stick2> {
        if chrono_idx >= self.len {
            return None;
        }
        let start = (self.head + STICK_HISTORY_LEN - self.len) % STICK_HISTORY_LEN;
        let idx = (start + chrono_idx) % STICK_HISTORY_LEN;
        Some(self.samples[idx])
    }

    /// Retrieve sample counting backwards from newest (`0` = newest).
    #[must_use]
    pub fn latest(&self, offset_from_newest: usize) -> Option<Stick2> {
        if offset_from_newest >= self.len {
            return None;
        }
        let idx = (self.head + STICK_HISTORY_LEN - 1 - offset_from_newest) % STICK_HISTORY_LEN;
        Some(self.samples[idx])
    }

    /// Feed exact ring buffer state into an FNV-1a hash accumulator.
    pub(crate) fn hash_bits(&self, hash: &mut u64) {
        fnv1a_u64(hash, self.head as u64);
        fnv1a_u64(hash, self.len as u64);
        for s in self.samples {
            s.hash_bits(hash);
        }
    }
}

// Manual serde for `[Stick2; 201]` (serde only derives arrays up to 32 elements).
impl Serialize for StickRingBuffer {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Repr<'a> {
            samples: &'a [Stick2],
            head: usize,
            len: usize,
        }
        Repr {
            samples: &self.samples,
            head: self.head,
            len: self.len,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for StickRingBuffer {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Repr {
            samples: Vec<Stick2>,
            head: usize,
            len: usize,
        }
        let repr = Repr::deserialize(deserializer)?;
        let mut samples = [Stick2::ZERO; STICK_HISTORY_LEN];
        let copy_len = repr.samples.len().min(STICK_HISTORY_LEN);
        samples[..copy_len].copy_from_slice(&repr.samples[..copy_len]);
        Ok(Self {
            samples,
            head: repr.head % STICK_HISTORY_LEN,
            len: repr.len.min(STICK_HISTORY_LEN),
        })
    }
}

/// Supported Flick-It flip and pop tricks.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum TrickKind {
    Ollie,
    Nollie,
    Kickflip,
    Heelflip,
    PopShuvit,
    FrontsideShuvit,
    TreFlip,
    LaserFlip,
    Hardflip,
    InwardHeelflip,
}

impl TrickKind {
    /// Base point value for scoring a cleanly landed trick.
    #[must_use]
    pub const fn base_points(self) -> u32 {
        match self {
            Self::Ollie | Self::Nollie => 100,
            Self::Kickflip | Self::Heelflip | Self::PopShuvit | Self::FrontsideShuvit => 250,
            Self::Hardflip | Self::InwardHeelflip => 400,
            Self::TreFlip | Self::LaserFlip => 500,
        }
    }

    /// Canonical display name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ollie => "Ollie",
            Self::Nollie => "Nollie",
            Self::Kickflip => "Kickflip",
            Self::Heelflip => "Heelflip",
            Self::PopShuvit => "Pop Shuvit",
            Self::FrontsideShuvit => "FS Shuvit",
            Self::TreFlip => "360 Flip",
            Self::LaserFlip => "Laser Flip",
            Self::Hardflip => "Hardflip",
            Self::InwardHeelflip => "Inward Heelflip",
        }
    }
}

/// A single waypoint in a canonical Flick-It gesture pattern.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PatternNode {
    pub target: Stick2,
    pub tolerance: f32,
    pub require_anticipation: bool,
}

/// Static definition of a Flick-It gesture pattern in canonical Regular stance.
#[derive(Clone, Copy, Debug)]
pub struct TrickPattern {
    pub trick: TrickKind,
    pub nodes: &'static [PatternNode],
    pub priority: u8,
}

const DIAG: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Canonical Flick-It trick pattern table (ordered for deterministic tie-breaking).
pub const TRICK_PATTERNS: [TrickPattern; MAX_TRICK_CANDIDATES] = [
    TrickPattern {
        trick: TrickKind::TreFlip,
        priority: 5,
        nodes: &[
            PatternNode {
                target: Stick2::new(0.0, -1.0),
                tolerance: 0.35,
                require_anticipation: true,
            },
            PatternNode {
                target: Stick2::new(DIAG, -DIAG),
                tolerance: 0.38,
                require_anticipation: false,
            },
            PatternNode {
                target: Stick2::new(0.95, 0.0),
                tolerance: 0.40,
                require_anticipation: false,
            },
            PatternNode {
                target: Stick2::new(-DIAG, DIAG),
                tolerance: 0.40,
                require_anticipation: false,
            },
        ],
    },
    TrickPattern {
        trick: TrickKind::LaserFlip,
        priority: 5,
        nodes: &[
            PatternNode {
                target: Stick2::new(0.0, -1.0),
                tolerance: 0.35,
                require_anticipation: true,
            },
            PatternNode {
                target: Stick2::new(-DIAG, -DIAG),
                tolerance: 0.38,
                require_anticipation: false,
            },
            PatternNode {
                target: Stick2::new(-0.95, 0.0),
                tolerance: 0.40,
                require_anticipation: false,
            },
            PatternNode {
                target: Stick2::new(DIAG, DIAG),
                tolerance: 0.40,
                require_anticipation: false,
            },
        ],
    },
    TrickPattern {
        trick: TrickKind::Hardflip,
        priority: 4,
        nodes: &[
            PatternNode {
                target: Stick2::new(0.0, -1.0),
                tolerance: 0.35,
                require_anticipation: true,
            },
            PatternNode {
                target: Stick2::new(-DIAG, -DIAG),
                tolerance: 0.38,
                require_anticipation: false,
            },
            PatternNode {
                target: Stick2::new(-DIAG, DIAG),
                tolerance: 0.40,
                require_anticipation: false,
            },
        ],
    },
    TrickPattern {
        trick: TrickKind::InwardHeelflip,
        priority: 4,
        nodes: &[
            PatternNode {
                target: Stick2::new(0.0, -1.0),
                tolerance: 0.35,
                require_anticipation: true,
            },
            PatternNode {
                target: Stick2::new(DIAG, -DIAG),
                tolerance: 0.38,
                require_anticipation: false,
            },
            PatternNode {
                target: Stick2::new(DIAG, DIAG),
                tolerance: 0.40,
                require_anticipation: false,
            },
        ],
    },
    TrickPattern {
        trick: TrickKind::PopShuvit,
        priority: 3,
        nodes: &[
            PatternNode {
                target: Stick2::new(0.0, -1.0),
                tolerance: 0.35,
                require_anticipation: true,
            },
            PatternNode {
                target: Stick2::new(0.95, 0.0),
                tolerance: 0.40,
                require_anticipation: false,
            },
            PatternNode {
                target: Stick2::new(0.0, 1.0),
                tolerance: 0.40,
                require_anticipation: false,
            },
        ],
    },
    TrickPattern {
        trick: TrickKind::FrontsideShuvit,
        priority: 3,
        nodes: &[
            PatternNode {
                target: Stick2::new(0.0, -1.0),
                tolerance: 0.35,
                require_anticipation: true,
            },
            PatternNode {
                target: Stick2::new(-0.95, 0.0),
                tolerance: 0.40,
                require_anticipation: false,
            },
            PatternNode {
                target: Stick2::new(0.0, 1.0),
                tolerance: 0.40,
                require_anticipation: false,
            },
        ],
    },
    TrickPattern {
        trick: TrickKind::Kickflip,
        priority: 2,
        nodes: &[
            PatternNode {
                target: Stick2::new(0.0, -1.0),
                tolerance: 0.35,
                require_anticipation: true,
            },
            PatternNode {
                target: Stick2::new(-DIAG, DIAG),
                tolerance: 0.35,
                require_anticipation: false,
            },
        ],
    },
    TrickPattern {
        trick: TrickKind::Heelflip,
        priority: 2,
        nodes: &[
            PatternNode {
                target: Stick2::new(0.0, -1.0),
                tolerance: 0.35,
                require_anticipation: true,
            },
            PatternNode {
                target: Stick2::new(DIAG, DIAG),
                tolerance: 0.35,
                require_anticipation: false,
            },
        ],
    },
    TrickPattern {
        trick: TrickKind::Ollie,
        priority: 1,
        nodes: &[
            PatternNode {
                target: Stick2::new(0.0, -1.0),
                tolerance: 0.35,
                require_anticipation: true,
            },
            PatternNode {
                target: Stick2::new(0.0, 1.0),
                tolerance: 0.35,
                require_anticipation: false,
            },
        ],
    },
    TrickPattern {
        trick: TrickKind::Nollie,
        priority: 1,
        nodes: &[
            PatternNode {
                target: Stick2::new(0.0, 1.0),
                tolerance: 0.35,
                require_anticipation: true,
            },
            PatternNode {
                target: Stick2::new(0.0, -1.0),
                tolerance: 0.35,
                require_anticipation: false,
            },
        ],
    },
];

/// A single matched trick candidate before arbitration.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TrickCandidate {
    pub trick: TrickKind,
    pub priority: u8,
    pub score: f32,
    pub span_samples: usize,
}

/// Zero-allocation collection of matched trick candidates for the current frame.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct GestureCandidates {
    items: [Option<TrickCandidate>; MAX_TRICK_CANDIDATES],
    len: usize,
}

impl Default for GestureCandidates {
    fn default() -> Self {
        Self::new()
    }
}

impl GestureCandidates {
    /// Create an empty candidate list.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            items: [None; MAX_TRICK_CANDIDATES],
            len: 0,
        }
    }

    /// Push a matched candidate into the fixed-capacity buffer.
    pub fn push(&mut self, candidate: TrickCandidate) {
        if self.len < MAX_TRICK_CANDIDATES {
            self.items[self.len] = Some(candidate);
            self.len += 1;
        }
    }

    /// Number of matched candidates.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no patterns matched.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Deterministically select the highest-priority, best-scoring candidate
    /// with stable tie-breaking by `TrickKind` discriminant order.
    #[must_use]
    pub fn best(&self) -> Option<TrickCandidate> {
        let mut best: Option<TrickCandidate> = None;
        for slot in &self.items[..self.len] {
            let Some(cand) = *slot else { continue };
            best = match best {
                None => Some(cand),
                Some(curr) => {
                    let better = if cand.priority != curr.priority {
                        cand.priority > curr.priority
                    } else if (cand.score - curr.score).abs() > 1e-5 {
                        cand.score > curr.score
                    } else {
                        cand.trick < curr.trick
                    };
                    if better { Some(cand) } else { Some(curr) }
                }
            };
        }
        best
    }
}

/// Emitted trick intent decoupled from rigid-body velocity mutation.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TrickIntent {
    pub trick: TrickKind,
    pub score: f32,
    pub stance: Stance,
    pub flick_velocity: f32,
}

/// Stateful, zero-allocation Flick-It gesture recognizer.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct FlickItRecognizer {
    pub config: FlickItConfig,
    history: StickRingBuffer,
    cooldown: u16,
}

impl Default for FlickItRecognizer {
    fn default() -> Self {
        Self::new(FlickItConfig::default())
    }
}

impl FlickItRecognizer {
    /// Create a new recognizer with the given normalization/matching config.
    #[must_use]
    pub const fn new(config: FlickItConfig) -> Self {
        Self {
            config,
            history: StickRingBuffer::new(),
            cooldown: 0,
        }
    }

    /// Read-only access to the 201-sample normalized stick history.
    #[must_use]
    pub const fn history(&self) -> &StickRingBuffer {
        &self.history
    }

    /// Reset history and cooldown.
    pub fn clear(&mut self) {
        self.history.clear();
        self.cooldown = 0;
    }

    /// Push a raw right-stick sample, normalize it, and emit a `TrickIntent` if a gesture completes.
    pub fn push_sample(&mut self, raw: Stick2, stance: Stance) -> Option<TrickIntent> {
        let normalized = normalize_stick(raw, &self.config);
        self.history.push(normalized);

        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }

        let candidates = self.evaluate(stance);
        let best = candidates.best()?;

        // Compute flick velocity from the final transition into the newest sample.
        let newest = self.history.latest(0).unwrap_or(Stick2::ZERO);
        let prev = self.history.latest(1).unwrap_or(Stick2::ZERO);
        let flick_velocity = newest.distance(prev).clamp(0.25, 2.0);

        self.cooldown = self.config.cooldown_samples;
        self.history.clear();

        Some(TrickIntent {
            trick: best.trick,
            score: best.score,
            stance,
            flick_velocity,
        })
    }

    /// Evaluate all canonical trick patterns against the current ring buffer
    /// without mutating state.
    #[must_use]
    pub fn evaluate(&self, stance: Stance) -> GestureCandidates {
        let mut out = GestureCandidates::new();
        let len = self.history.len();
        if len < 2 {
            return out;
        }

        let mirror = stance.mirror_state();
        let newest = match self.history.get(len - 1) {
            Some(s) => mirror.apply(s),
            None => return out,
        };

        for pattern in &TRICK_PATTERNS {
            if let Some(cand) = self.match_pattern(pattern, mirror, newest, len) {
                out.push(cand);
            }
        }

        out
    }

    fn match_pattern(
        &self,
        pattern: &TrickPattern,
        mirror: MirrorState,
        newest_canonical: Stick2,
        len: usize,
    ) -> Option<TrickCandidate> {
        let nodes = pattern.nodes;
        let node_count = nodes.len();
        if node_count == 0 || len < node_count {
            return None;
        }

        // The newest sample must satisfy the final node of the gesture.
        let last_node = nodes[node_count - 1];
        let last_dist = newest_canonical.distance(last_node.target);
        if last_dist > last_node.tolerance {
            return None;
        }
        if last_node.require_anticipation
            && newest_canonical.length() < self.config.anticipation_gate
        {
            return None;
        }

        let mut total_fit = 1.0 - (last_dist / last_node.tolerance);
        let mut matched_idx = len - 1;
        let max_gap = self.config.max_gap.max(1);

        // Walk backwards from node `node_count - 2` down to `0`.
        for node_idx in (0..node_count - 1).rev() {
            let node = nodes[node_idx];
            let earliest_search = matched_idx.saturating_sub(max_gap);
            let mut best_match: Option<(usize, f32)> = None;

            for sample_idx in (earliest_search..matched_idx).rev() {
                let raw_sample = self.history.get(sample_idx)?;
                let canonical = mirror.apply(raw_sample);
                if node.require_anticipation && canonical.length() < self.config.anticipation_gate {
                    continue;
                }
                let dist = canonical.distance(node.target);
                if dist <= node.tolerance {
                    let fit = 1.0 - (dist / node.tolerance);
                    if best_match.is_none_or(|(_, prev_fit)| fit > prev_fit) {
                        best_match = Some((sample_idx, fit));
                    }
                }
            }

            let (found_idx, fit) = best_match?;
            total_fit += fit;
            matched_idx = found_idx;
        }

        let avg_fit = total_fit / (node_count as f32);
        let span_samples = (len - 1) - matched_idx;

        Some(TrickCandidate {
            trick: pattern.trick,
            priority: pattern.priority,
            score: avg_fit.clamp(0.0, 1.0),
            span_samples,
        })
    }

    /// Feed exact recognizer state into an FNV-1a hash accumulator.
    pub(crate) fn hash_bits(&self, hash: &mut u64) {
        fnv1a_u32(hash, self.config.radial_deadzone.to_bits());
        fnv1a_u32(hash, self.config.anti_deadzone.to_bits());
        fnv1a_u32(hash, self.config.radial_gain.to_bits());
        fnv1a_u32(hash, self.config.component_filter.to_bits());
        fnv1a_u32(hash, self.config.anticipation_gate.to_bits());
        fnv1a_u32(hash, self.config.stick_multiplier.to_bits());
        fnv1a_u32(hash, self.config.trigger_threshold.to_bits());
        fnv1a_u64(hash, self.config.max_gap as u64);
        fnv1a_u64(hash, u64::from(self.config.cooldown_samples));
        fnv1a_u64(hash, u64::from(self.cooldown));
        self.history.hash_bits(hash);
    }
}

pub(crate) fn fnv1a_u32(hash: &mut u64, value: u32) {
    for b in value.to_le_bytes() {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
}

pub(crate) fn fnv1a_u64(hash: &mut u64, value: u64) {
    for b in value.to_le_bytes() {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed_sequence(
        rec: &mut FlickItRecognizer,
        stance: Stance,
        seq: &[Stick2],
    ) -> Option<TrickIntent> {
        let mut result = None;
        for &s in seq {
            if let Some(intent) = rec.push_sample(s, stance) {
                result = Some(intent);
            }
        }
        result
    }

    #[test]
    fn ring_buffer_wraps_at_201_samples() {
        let mut buf = StickRingBuffer::new();
        for i in 0..250_u32 {
            buf.push(Stick2::new(i as f32, 0.0));
        }
        assert_eq!(buf.len(), STICK_HISTORY_LEN);
        assert_eq!(buf.get(0), Some(Stick2::new(49.0, 0.0)));
        assert_eq!(buf.latest(0), Some(Stick2::new(249.0, 0.0)));
        assert_eq!(buf.latest(200), Some(Stick2::new(49.0, 0.0)));
        assert_eq!(buf.latest(201), None);
    }

    #[test]
    fn radial_normalization_deadzone_gain_and_filter() {
        let cfg = FlickItConfig::default();
        assert_eq!(normalize_stick(Stick2::new(0.20, 0.0), &cfg), Stick2::ZERO);
        assert_eq!(normalize_stick(Stick2::new(0.25, 0.0), &cfg), Stick2::ZERO);

        // At magnitude 0.95: (0.95 - 0.25) * 1.4285715 ≈ 1.0
        let full = normalize_stick(Stick2::new(0.0, -0.95), &cfg);
        assert_eq!(full.x, 0.0);
        assert!((full.y + 1.0).abs() < 1e-4, "expected -1.0, got {}", full.y);

        // Component filter drops tiny orthogonal bleed (< 0.1)
        let filtered = normalize_stick(Stick2::new(0.05, -0.95), &cfg);
        assert_eq!(filtered.x, 0.0);
        assert!(filtered.y < -0.9);
    }

    #[test]
    fn anticipation_gate_blocks_half_deflection_ollie() {
        let mut rec = FlickItRecognizer::default();
        // Raw 0.70 -> (0.70 - 0.25) * 1.4285715 = 0.643 < 0.90 anticipation gate
        let intent = feed_sequence(
            &mut rec,
            Stance::Regular,
            &[Stick2::new(0.0, -0.70), Stick2::new(0.0, 1.0)],
        );
        assert!(
            intent.is_none(),
            "should not pop below 0.9 anticipation gate"
        );
    }

    #[test]
    fn recognizes_all_ten_canonical_tricks() {
        let cases: &[(&[Stick2], TrickKind)] = &[
            (
                &[Stick2::new(0.0, -1.0), Stick2::new(0.0, 1.0)],
                TrickKind::Ollie,
            ),
            (
                &[Stick2::new(0.0, 1.0), Stick2::new(0.0, -1.0)],
                TrickKind::Nollie,
            ),
            (
                &[Stick2::new(0.0, -1.0), Stick2::new(-0.75, 0.75)],
                TrickKind::Kickflip,
            ),
            (
                &[Stick2::new(0.0, -1.0), Stick2::new(0.75, 0.75)],
                TrickKind::Heelflip,
            ),
            (
                &[
                    Stick2::new(0.0, -1.0),
                    Stick2::new(1.0, 0.0),
                    Stick2::new(0.0, 1.0),
                ],
                TrickKind::PopShuvit,
            ),
            (
                &[
                    Stick2::new(0.0, -1.0),
                    Stick2::new(-1.0, 0.0),
                    Stick2::new(0.0, 1.0),
                ],
                TrickKind::FrontsideShuvit,
            ),
            (
                &[
                    Stick2::new(0.0, -1.0),
                    Stick2::new(0.75, -0.75),
                    Stick2::new(1.0, 0.0),
                    Stick2::new(-0.75, 0.75),
                ],
                TrickKind::TreFlip,
            ),
            (
                &[
                    Stick2::new(0.0, -1.0),
                    Stick2::new(-0.75, -0.75),
                    Stick2::new(-1.0, 0.0),
                    Stick2::new(0.75, 0.75),
                ],
                TrickKind::LaserFlip,
            ),
            (
                &[
                    Stick2::new(0.0, -1.0),
                    Stick2::new(-0.75, -0.75),
                    Stick2::new(-0.75, 0.75),
                ],
                TrickKind::Hardflip,
            ),
            (
                &[
                    Stick2::new(0.0, -1.0),
                    Stick2::new(0.75, -0.75),
                    Stick2::new(0.75, 0.75),
                ],
                TrickKind::InwardHeelflip,
            ),
        ];

        for &(seq, expected) in cases {
            let mut rec = FlickItRecognizer::default();
            let got = feed_sequence(&mut rec, Stance::Regular, seq).map(|i| i.trick);
            assert_eq!(got, Some(expected), "failed to recognize {expected:?}");
        }
    }

    #[test]
    fn stance_mirroring_transforms_goofy_and_fakie() {
        // In Goofy stance, flicking Down -> Up-Right is a Kickflip (X mirrored).
        let mut rec = FlickItRecognizer::default();
        let goofy_kf = feed_sequence(
            &mut rec,
            Stance::Goofy,
            &[Stick2::new(0.0, -1.0), Stick2::new(0.75, 0.75)],
        );
        assert_eq!(goofy_kf.map(|i| i.trick), Some(TrickKind::Kickflip));

        // In Fakie stance, flicking Up -> Down maps to canonical Down -> Up (Ollie).
        let mut rec_fakie = FlickItRecognizer::default();
        let fakie_ollie = feed_sequence(
            &mut rec_fakie,
            Stance::Fakie,
            &[Stick2::new(0.0, 1.0), Stick2::new(0.0, -1.0)],
        );
        assert_eq!(fakie_ollie.map(|i| i.trick), Some(TrickKind::Ollie));
    }

    #[test]
    fn max_gap_rejects_stale_anticipation() {
        let mut rec = FlickItRecognizer::default();
        let _ = rec.push_sample(Stick2::new(0.0, -1.0), Stance::Regular);
        for _ in 0..12 {
            let _ = rec.push_sample(Stick2::ZERO, Stance::Regular);
        }
        let intent = rec.push_sample(Stick2::new(0.0, 1.0), Stance::Regular);
        assert!(intent.is_none(), "gap > 10 samples should not match");
    }
}
