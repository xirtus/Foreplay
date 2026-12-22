//! Utility AI scoring engine with response curves, hysteresis/inertia bonuses,
//! and deterministic tie-breaking.

use serde::{Deserialize, Serialize};

use crate::blackboard::Blackboard;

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
        let nx = x.clamp(0.0, 1.0);
        let raw = match *self {
            Self::Linear { slope, intercept } => slope * nx + intercept,
            Self::Quadratic {
                exponent,
                slope,
                x_shift,
                y_shift,
            } => {
                let shifted = (nx - x_shift).max(0.0);
                slope * shifted.powf(exponent) + y_shift
            }
            Self::Logistic {
                steepness,
                midpoint,
            } => 1.0 / (1.0 + (-steepness * (nx - midpoint)).exp()),
            Self::Step {
                threshold,
                low,
                high,
            } => {
                if nx >= threshold {
                    high
                } else {
                    low
                }
            }
        };
        if raw.is_nan() {
            0.0
        } else {
            raw.clamp(0.0, 1.0)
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
        let span = self.max_input - self.min_input;
        let normalized = if span.abs() <= f64::EPSILON {
            0.0
        } else {
            ((raw - self.min_input) / span).clamp(0.0, 1.0)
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
        if self.considerations.is_empty() {
            let base = self.base_weight.max(0.0);
            return if is_current && base > 0.0 {
                base + self.inertia_bonus.max(0.0)
            } else {
                base
            };
        }

        let mut product = 1.0;
        for c in &self.considerations {
            let v = c.evaluate(blackboard);
            if v <= 0.0 {
                return 0.0;
            }
            product *= v;
        }

        // Dave Mark's compensation factor so actions with more considerations are not unfairly penalized.
        let n = self.considerations.len() as f64;
        let mod_factor = 1.0 - (1.0 / n);
        let make_up = (1.0 - product) * mod_factor;
        let compensated = (product + make_up * product).clamp(0.0, 1.0);
        let weighted = compensated * self.base_weight.max(0.0);

        if is_current && weighted > 0.0 {
            weighted + self.inertia_bonus.max(0.0)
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

impl UtilityBrain {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_action(&mut self, action: UtilityAction) {
        self.actions.push(action);
    }

    /// Evaluates every action and returns scores in deterministic descending rank order.
    pub fn evaluate_all(&self, blackboard: &Blackboard) -> Vec<UtilityDecision> {
        let mut ranked: Vec<(&UtilityAction, f64)> = self
            .actions
            .iter()
            .map(|a| {
                let is_cur = self.current_action.as_deref() == Some(a.id.as_str());
                (a, a.score(blackboard, is_cur))
            })
            .collect();

        let eps = self.tie_epsilon.max(0.0);
        ranked.sort_by(|(a, sa), (b, sb)| {
            if (sa - sb).abs() > eps {
                sb.total_cmp(sa)
            } else {
                b.priority.cmp(&a.priority).then_with(|| a.id.cmp(&b.id))
            }
        });

        ranked
            .into_iter()
            .map(|(a, score)| UtilityDecision {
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
        if best.score <= 0.0 {
            self.current_action = None;
            return None;
        }

        if let Some(cur_id) = &self.current_action
            && cur_id != &best.action_id
            && let Some(cur_decision) = ranked.iter().find(|d| &d.action_id == cur_id)
            && cur_decision.score > 0.0
            && (best.score - cur_decision.score) < self.switch_threshold
        {
            return Some(cur_decision.clone());
        }

        self.current_action = Some(best.action_id.clone());
        Some(best)
    }
}
