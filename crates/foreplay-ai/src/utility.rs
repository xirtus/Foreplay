//! Utility AI scoring engine with response curves, hysteresis/inertia bonuses,
//! and deterministic tie-breaking.

use serde::{Deserialize, Serialize};

use crate::blackboard::Blackboard;
use crate::finite_math::{
    fnv1a_init, mix_bool, mix_f64, mix_i32, mix_str, mix_u8, mix_usize, safe_clamp_f64,
    sanitize_f64,
};

/// Parametric response curve mapping a normalized input `x in [0, 1]` to `[0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ResponseCurve {
    /// `clamp(slope * x + intercept, 0.0, 1.0)`
    Linear { slope: f64, intercept: f64 },
    /// `clamp(slope * (x - x_shift)^exponent + y_shift, 0.0, 1.0)`
    Quadratic {
        exponent: f64,
        slope: f64,
        x_shift: f64,
        y_shift: f64,
    },
    /// `clamp(1 / (1 + exp(-steepness * (x - midpoint))), 0.0, 1.0)`
    Logistic { steepness: f64, midpoint: f64 },
    /// Returns `high` when `x >= threshold`, otherwise `low`, clamped to `[0.0, 1.0]`.
    Step { threshold: f64, low: f64, high: f64 },
}

impl ResponseCurve {
    /// Evaluates the response curve at normalized input `x` (clamped to `[0.0, 1.0]`).
    pub fn evaluate(&self, x: f64) -> f64 {
        let nx = safe_clamp_f64(x, 0.0, 1.0);
        let raw = match *self {
            Self::Linear { slope, intercept } => {
                if !slope.is_finite() || !intercept.is_finite() {
                    0.0
                } else {
                    slope * nx + intercept
                }
            }
            Self::Quadratic {
                exponent,
                slope,
                x_shift,
                y_shift,
            } => {
                if !exponent.is_finite()
                    || !slope.is_finite()
                    || !x_shift.is_finite()
                    || !y_shift.is_finite()
                {
                    0.0
                } else {
                    let shifted = (nx - x_shift).max(0.0);
                    slope * shifted.powf(exponent) + y_shift
                }
            }
            Self::Logistic {
                steepness,
                midpoint,
            } => {
                if !steepness.is_finite() || !midpoint.is_finite() {
                    0.0
                } else {
                    1.0 / (1.0 + (-steepness * (nx - midpoint)).exp())
                }
            }
            Self::Step {
                threshold,
                low,
                high,
            } => {
                if !threshold.is_finite() {
                    0.0
                } else {
                    let selected = if nx >= threshold { high } else { low };
                    sanitize_f64(selected, 0.0)
                }
            }
        };
        if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Single blackboard-driven consideration scored through a [`ResponseCurve`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Consideration {
    pub blackboard_key: String,
    pub min_input: f64,
    pub max_input: f64,
    pub curve: ResponseCurve,
    /// When `true`, returns `1.0 - curve(x)`.
    pub invert: bool,
}

impl Consideration {
    /// Evaluates this consideration against the given [`Blackboard`].
    pub fn evaluate(&self, blackboard: &Blackboard) -> f64 {
        let raw = blackboard
            .get_number(&self.blackboard_key)
            .unwrap_or(self.min_input);
        if !raw.is_finite() || !self.min_input.is_finite() || !self.max_input.is_finite() {
            return 0.0;
        }
        let span = self.max_input - self.min_input;
        let normalized = if !span.is_finite() || span.abs() <= f64::EPSILON {
            0.0
        } else {
            safe_clamp_f64((raw - self.min_input) / span, 0.0, 1.0)
        };
        let y = self.curve.evaluate(normalized);
        if self.invert { 1.0 - y } else { y }
    }
}

/// Candidate action evaluated by [`UtilityBrain`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UtilityAction {
    pub id: String,
    pub base_weight: f64,
    /// Hysteresis bonus added when this action is already active and not vetoed (`score > 0`).
    pub inertia_bonus: f64,
    /// Deterministic tie-breaker (higher wins when scores are within `tie_epsilon`).
    pub priority: i32,
    pub considerations: Vec<Consideration>,
}

impl UtilityAction {
    /// Computes the compensated consideration score multiplied by `base_weight`,
    /// applying `inertia_bonus` when `is_current` and the action is not vetoed.
    pub fn score(&self, blackboard: &Blackboard, is_current: bool) -> f64 {
        let base = sanitize_f64(self.base_weight, 0.0).max(0.0);
        let inertia = sanitize_f64(self.inertia_bonus, 0.0).max(0.0);

        if self.considerations.is_empty() {
            return if is_current && base > 0.0 {
                let total = base + inertia;
                if total.is_finite() { total } else { base }
            } else {
                base
            };
        }

        let mut product = 1.0;
        for c in &self.considerations {
            let v = c.evaluate(blackboard);
            if !v.is_finite() || v <= 0.0 {
                return 0.0;
            }
            product *= v;
        }

        // Dave Mark's compensation factor so actions with more considerations are not unfairly penalized.
        let n = self.considerations.len() as f64;
        let mod_factor = 1.0 - (1.0 / n);
        let make_up = (1.0 - product) * mod_factor;
        let compensated = safe_clamp_f64(product + make_up * product, 0.0, 1.0);
        let raw_weighted = compensated * base;
        let weighted = if raw_weighted.is_finite() {
            raw_weighted
        } else {
            0.0
        };

        if is_current && weighted > 0.0 {
            let total = weighted + inertia;
            if total.is_finite() { total } else { weighted }
        } else {
            weighted
        }
    }
}

/// Scored result returned by [`UtilityBrain`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UtilityDecision {
    pub action_id: String,
    pub score: f64,
}

/// Deterministic Utility AI selector with hysteresis and inertia support.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UtilityBrain {
    pub actions: Vec<UtilityAction>,
    pub current_action: Option<String>,
    /// Extra score margin a challenger must beat the current action by in order to switch.
    pub switch_threshold: f64,
    /// Floating-point tolerance for deterministic tie-breaking.
    pub tie_epsilon: f64,
}

impl Default for UtilityBrain {
    fn default() -> Self {
        Self {
            actions: Vec::new(),
            current_action: None,
            switch_threshold: 0.0,
            tie_epsilon: 1e-9,
        }
    }
}

#[inline]
fn quantized_score_key(score: f64, eps: f64) -> (bool, f64) {
    let s = sanitize_f64(score, 0.0).max(0.0);
    if eps > 0.0 && eps.is_finite() {
        let q = (s / eps).round();
        if q.is_finite() {
            return (false, if q == 0.0 { 0.0 } else { q });
        }
        return (true, s);
    }
    (false, s)
}

impl UtilityBrain {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_action(&mut self, action: UtilityAction) {
        self.actions.push(action);
    }

    /// Evaluates every action and returns scores in deterministic descending rank order.
    pub fn evaluate_all(&self, blackboard: &Blackboard) -> Vec<UtilityDecision> {
        let eps = sanitize_f64(self.tie_epsilon, 0.0).max(0.0);
        let mut ranked: Vec<(&UtilityAction, f64, (bool, f64))> = self
            .actions
            .iter()
            .map(|a| {
                let is_cur = self.current_action.as_deref() == Some(a.id.as_str());
                let score = sanitize_f64(a.score(blackboard, is_cur), 0.0).max(0.0);
                let bucket = quantized_score_key(score, eps);
                (a, score, bucket)
            })
            .collect();

        // Exact strict total ordering via quantized bucket -> priority DESC -> action id ASC.
        ranked.sort_by(|(a, _, (ao, ab)), (b, _, (bo, bb))| {
            bo.cmp(ao)
                .then_with(|| bb.total_cmp(ab))
                .then_with(|| b.priority.cmp(&a.priority))
                .then_with(|| a.id.cmp(&b.id))
        });

        ranked
            .into_iter()
            .map(|(a, score, _)| UtilityDecision {
                action_id: a.id.clone(),
                score,
            })
            .collect()
    }

    /// Selects the winning action, applying hysteresis (`inertia_bonus` + `switch_threshold`),
    /// and updates `current_action`.
    pub fn select(&mut self, blackboard: &Blackboard) -> Option<UtilityDecision> {
        let ranked = self.evaluate_all(blackboard);
        let best = ranked.first()?.clone();
        if !best.score.is_finite() || best.score <= 0.0 {
            self.current_action = None;
            return None;
        }

        let switch_threshold = sanitize_f64(self.switch_threshold, 0.0).max(0.0);
        if let Some(cur_id) = &self.current_action
            && cur_id != &best.action_id
            && let Some(cur_decision) = ranked.iter().find(|d| &d.action_id == cur_id)
            && cur_decision.score.is_finite()
            && cur_decision.score > 0.0
            && (best.score - cur_decision.score) < switch_threshold
        {
            return Some(cur_decision.clone());
        }

        self.current_action = Some(best.action_id.clone());
        Some(best)
    }

    /// Computes a canonical FNV-1a state digest over all actions, curves, and active selection.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv1a_init();
        h = mix_usize(h, self.actions.len());
        for action in &self.actions {
            h = mix_str(h, &action.id);
            h = mix_f64(h, action.base_weight);
            h = mix_f64(h, action.inertia_bonus);
            h = mix_i32(h, action.priority);
            h = mix_usize(h, action.considerations.len());
            for c in &action.considerations {
                h = mix_str(h, &c.blackboard_key);
                h = mix_f64(h, c.min_input);
                h = mix_f64(h, c.max_input);
                h = mix_bool(h, c.invert);
                match c.curve {
                    ResponseCurve::Linear { slope, intercept } => {
                        h = mix_u8(h, 0);
                        h = mix_f64(h, slope);
                        h = mix_f64(h, intercept);
                    }
                    ResponseCurve::Quadratic {
                        exponent,
                        slope,
                        x_shift,
                        y_shift,
                    } => {
                        h = mix_u8(h, 1);
                        h = mix_f64(h, exponent);
                        h = mix_f64(h, slope);
                        h = mix_f64(h, x_shift);
                        h = mix_f64(h, y_shift);
                    }
                    ResponseCurve::Logistic {
                        steepness,
                        midpoint,
                    } => {
                        h = mix_u8(h, 2);
                        h = mix_f64(h, steepness);
                        h = mix_f64(h, midpoint);
                    }
                    ResponseCurve::Step {
                        threshold,
                        low,
                        high,
                    } => {
                        h = mix_u8(h, 3);
                        h = mix_f64(h, threshold);
                        h = mix_f64(h, low);
                        h = mix_f64(h, high);
                    }
                }
            }
        }
        match &self.current_action {
            Some(cur) => {
                h = mix_u8(h, 1);
                h = mix_str(h, cur);
            }
            None => {
                h = mix_u8(h, 0);
            }
        }
        h = mix_f64(h, self.switch_threshold);
        h = mix_f64(h, self.tie_epsilon);
        h
    }
}
