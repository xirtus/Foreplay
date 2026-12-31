// SPDX-License-Identifier: GPL-3.0-only
//! Makes the face live: speech, quick smiles, and the instinct that moves it by
//! itself.

use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use egui::{CornerRadius, Frame, Key, Margin, RichText, Ui};
use foreplay_motion::{
    EgmFaceConstraints, FaceContext, FaceInstinct, FaceJepa, FaceMuscleState, InstinctPack,
    RigClass, SomaFaceCraft, SpeechVisemeDriver,
};
use foreplay_people::{FaceMuscles, MicroPulse, MicroPulseKind};
use foreplay_persona::face_anthropometry::FluctuatingAsymmetry;
use foreplay_persona::face_instinct_bridge::{
    SomaCraftPreset, apply_craft_fallback, face_muscles_to_instinct, instinct_to_face_muscles,
};

use crate::FaceStudioPanel;
use crate::theme::{Dial, MINT, Turned, VIOLET, dial, heading};

/// Frame rate for synthesized speech viseme timelines.
const SPEECH_FPS: f32 = 30.0;
/// Default text for the live Speech Director bar.
pub(crate) const DEFAULT_SPEECH_TEXT: &str = "Hello world! Amazing to meet you.";

/// Process-wide caches so reopening or toggling starter facial models is instant.
static STARTER_INSTINCT_CACHE: OnceLock<FaceInstinct> = OnceLock::new();
static STARTER_JEPA_CACHE: OnceLock<FaceJepa> = OnceLock::new();
static STARTER_JOB: OnceLock<Mutex<StarterJob>> = OnceLock::new();

#[derive(Default)]
struct StarterJob {
    in_flight: bool,
    waiters: Vec<mpsc::Sender<Result<(), String>>>,
}

fn starter_job() -> &'static Mutex<StarterJob> {
    STARTER_JOB.get_or_init(|| Mutex::new(StarterJob::default()))
}

struct InFlightGuard;

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Ok(mut job) = starter_job().lock() {
            let still_flight = job.in_flight;
            job.in_flight = false;
            if still_flight {
                for tx in job.waiters.drain(..) {
                    let _ = tx.send(Err("starter initialization interrupted".into()));
                }
            }
        }
    }
}

/// Ensures starter `FaceInstinct` / `FaceJepa` training runs at most once per
/// process on a background thread and returns immediately without blocking.
/// Returns `Some(rx)` only while background initialization is still pending.
fn request_starter_models(
    need_instinct: bool,
    need_jepa: bool,
) -> Option<mpsc::Receiver<Result<(), String>>> {
    let missing_instinct = need_instinct && STARTER_INSTINCT_CACHE.get().is_none();
    let missing_jepa = need_jepa && STARTER_JEPA_CACHE.get().is_none();
    if !missing_instinct && !missing_jepa {
        return None;
    }

    let (tx, rx) = mpsc::channel();
    let should_spawn = {
        let mut job = match starter_job().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        job.waiters.push(tx);
        if job.in_flight {
            false
        } else {
            job.in_flight = true;
            true
        }
    };

    if should_spawn {
        std::thread::Builder::new()
            .name("face-starter-init".into())
            .spawn(move || {
                let _guard = InFlightGuard;
                if STARTER_INSTINCT_CACHE.get().is_none() {
                    let model = FaceInstinct::train_default_starter();
                    let _ = STARTER_INSTINCT_CACHE.set(model);
                }
                if need_jepa && STARTER_JEPA_CACHE.get().is_none() {
                    let jepa = FaceJepa::train_default_starter();
                    let _ = STARTER_JEPA_CACHE.set(jepa);
                }
                if let Ok(mut job) = starter_job().lock() {
                    job.in_flight = false;
                    for waiter in job.waiters.drain(..) {
                        let _ = waiter.send(Ok(()));
                    }
                }
            })
            .expect("spawn face-starter-init thread");
    }

    Some(rx)
}

/// What moves the face by itself.
pub(crate) struct Director {
    speech_text: String,
    speech_frames: Vec<FaceMuscleState>,
    speech_started: Option<Instant>,
    use_instinct: bool,
    use_jepa: bool,
    craft_preset: SomaCraftPreset,
    craft: Option<SomaFaceCraft>,
    instinct: Option<FaceInstinct>,
    jepa: Option<FaceJepa>,
    starter_rx: Option<mpsc::Receiver<Result<(), String>>>,
    starter_loading: bool,
    starter_error: Option<String>,
    prev_instinct_state: FaceMuscleState,
    instinct_state: FaceMuscleState,
    instinct_ctx: FaceContext,
    micro_active_until: Option<Instant>,
    flash_started_living: bool,
    use_fluctuating_asymmetry: bool,
    last_director_tick: Instant,
    director_phase_s: f32,
}

impl Default for Director {
    fn default() -> Self {
        let now = Instant::now();
        Self {
            speech_text: DEFAULT_SPEECH_TEXT.into(),
            speech_frames: Vec::new(),
            speech_started: None,
            use_instinct: false,
            use_jepa: true,
            craft_preset: SomaCraftPreset::Neutral,
            craft: None,
            instinct: None,
            jepa: None,
            starter_rx: None,
            starter_loading: false,
            starter_error: None,
            prev_instinct_state: FaceMuscleState::neutral(),
            instinct_state: FaceMuscleState::neutral(),
            instinct_ctx: FaceContext {
                arousal: 0.25,
                ..FaceContext::default()
            },
            micro_active_until: None,
            flash_started_living: false,
            use_fluctuating_asymmetry: false,
            last_director_tick: now,
            director_phase_s: 0.0,
        }
    }
}

impl Director {
    /// Non-blocking poll and mount of cached/background starter models.
    /// Never trains synchronously on the UI thread.
    fn sync_starter_models(&mut self) {
        if self.instinct.is_none()
            && let Some(cached) = STARTER_INSTINCT_CACHE.get()
        {
            self.instinct = Some(cached.clone());
        }
        if self.use_jepa
            && self.jepa.is_none()
            && let Some(cached) = STARTER_JEPA_CACHE.get()
        {
            self.jepa = Some(cached.clone());
        }

        if let Some(rx) = &self.starter_rx {
            match rx.try_recv() {
                Ok(Ok(())) => {
                    self.starter_rx = None;
                    self.starter_error = None;
                    if self.instinct.is_none()
                        && let Some(cached) = STARTER_INSTINCT_CACHE.get()
                    {
                        self.instinct = Some(cached.clone());
                    }
                    if self.use_jepa
                        && self.jepa.is_none()
                        && let Some(cached) = STARTER_JEPA_CACHE.get()
                    {
                        self.jepa = Some(cached.clone());
                    }
                }
                Ok(Err(err)) => {
                    self.starter_rx = None;
                    self.starter_error = Some(err);
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.starter_rx = None;
                }
            }
        }

        let need_instinct = self.instinct.is_none();
        let need_jepa = self.use_jepa && self.jepa.is_none();
        if !need_instinct && !need_jepa {
            self.starter_rx = None;
            self.starter_loading = false;
            return;
        }
        if self.use_instinct && self.starter_rx.is_none() {
            if let Some(rx) = request_starter_models(need_instinct, need_jepa) {
                self.starter_rx = Some(rx);
            }
            if self.instinct.is_none()
                && let Some(cached) = STARTER_INSTINCT_CACHE.get()
            {
                self.instinct = Some(cached.clone());
            }
            if self.use_jepa
                && self.jepa.is_none()
                && let Some(cached) = STARTER_JEPA_CACHE.get()
            {
                self.jepa = Some(cached.clone());
            }
        }

        let still_missing = self.instinct.is_none() || (self.use_jepa && self.jepa.is_none());
        if !still_missing {
            self.starter_rx = None;
        }
        self.starter_loading = self.use_instinct && still_missing && self.starter_rx.is_some();
    }
}

/// Natural speaking duration in seconds for arbitrary text.
fn speech_duration_for(text: &str) -> f32 {
    let chars = text.chars().filter(|c| !c.is_whitespace()).count();
    (chars as f32 * 0.085 + 0.35).clamp(0.6, 30.0)
}

/// Affect-preserving co-articulation merge of live speech visemes onto an
/// emotional/instinct base state: upper-face expression stays intact, anger
/// lip-press/tighten, pain grimace, and breathless mouth opening survive
/// underneath speech, and bilabial `/m/b/p/` contact still seals cleanly.
fn merge_speech_viseme(base: &mut FaceMuscleState, speech: &FaceMuscleState) {
    let closure = speech.values[44].max(speech.values[45]).clamp(0.0, 1.0);
    let vowel_open = speech.values[57].clamp(0.0, 1.0);
    let grimace_keep = 1.0 - 0.35 * closure;
    let affect_keep = 0.45 + 0.55 * (1.0 - vowel_open);

    // Pain grimace / upper & lower lip sneer survive underneath speech, yielding slightly on seal.
    for idx in [14, 15, 22, 23] {
        base.values[idx] = (base.values[idx] * grimace_keep).max(speech.values[idx]);
    }
    // Lip rounding, rolls, and jaw protrusion blend via max-gated affect retention.
    for idx in [26, 27, 34, 35, 36, 37, 38, 39, 60] {
        base.values[idx] = (base.values[idx] * 0.65).max(speech.values[idx]);
    }
    // Anger lip press & tighten remain readable under vowels and full strength on stops.
    for idx in [40, 41, 42, 43] {
        base.values[idx] = (base.values[idx] * affect_keep).max(speech.values[idx]);
    }
    // Bilabial /m/b/p/ contact seals cleanly.
    for idx in [44, 45] {
        base.values[idx] = base.values[idx].max(speech.values[idx]);
    }
    // Preserve breathless mouth opening unless closed by a bilabial stop.
    base.values[57] = (base.values[57] * (1.0 - 0.85 * closure)).max(speech.values[57]);
    // Smile corners and horizontal stretch stay max-gated.
    for idx in [16, 17, 24, 25] {
        base.values[idx] = base.values[idx].max(speech.values[idx]);
    }
    // Tongue articulation follows live speech when active, otherwise softens gracefully.
    for idx in [62, 63, 64] {
        if speech.values[idx].abs() > 1e-4 {
            base.values[idx] = speech.values[idx];
        } else {
            base.values[idx] *= 0.5;
        }
    }
    base.sanitized();
}

impl FaceStudioPanel {
    fn start_speech(&mut self) {
        if self.alive.speech_text.trim().is_empty() {
            self.stop_speech();
            return;
        }
        let duration = speech_duration_for(&self.alive.speech_text);
        let frames = SpeechVisemeDriver::from_text(&self.alive.speech_text, duration, SPEECH_FPS);
        if frames.is_empty() {
            self.stop_speech();
        } else {
            self.alive.speech_frames = frames;
            self.alive.speech_started = Some(Instant::now());
        }
    }

    fn stop_speech(&mut self) {
        self.alive.speech_started = None;
        self.alive.speech_frames.clear();
    }

    fn trigger_flash_smile(&mut self) {
        let now_t = self.look.alive.unwrap_or(0.0);
        if self.look.alive.is_none() {
            self.look.alive = Some(now_t);
        }
        if self.living.is_none() {
            self.living = Some(Instant::now());
            self.alive.flash_started_living = true;
        }
        self.look.pulse = Some(MicroPulse {
            kind: MicroPulseKind::FlashSmile,
            start_s: now_t,
            duration_s: 0.34,
            peak: 0.85,
        });
        self.alive.micro_active_until = Some(Instant::now() + Duration::from_millis(420));
    }

    fn active_speech_frame(&mut self, now: Instant) -> Option<FaceMuscleState> {
        let started = self.alive.speech_started?;
        let elapsed = now.saturating_duration_since(started).as_secs_f32();
        let idx = (elapsed * SPEECH_FPS).floor().max(0.0) as usize;
        if let Some(frame) = self.alive.speech_frames.get(idx).copied() {
            Some(frame)
        } else {
            self.stop_speech();
            None
        }
    }

    /// Mounts a pre-trained `FPACK02` `SECTION_FACE` [`FaceInstinct`] directly
    /// without running starter training.
    pub fn load_face_instinct_from_pack_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let pack = InstinctPack::from_bytes(bytes).map_err(|e| e.to_string())?;
        let face = pack
            .into_face()
            .ok_or_else(|| "FPACK02 pack does not contain SECTION_FACE".to_string())?;
        self.alive.instinct = Some(face);
        self.alive.starter_error = None;
        if !self.alive.use_jepa || self.alive.jepa.is_some() {
            self.alive.starter_rx = None;
            self.alive.starter_loading = false;
        }
        Ok(())
    }

    /// Evaluates the live Speech & Instinct Director muscles for `now`.
    /// Single unified blink owner: blinks & micro-pulses live inside
    /// `RestingFace` via `Look::alive` + `Look::pulse` (never double-stacked).
    /// Returns `(muscles, director_animating)`.
    pub(crate) fn evaluate_director_muscles(&mut self, now: Instant) -> (FaceMuscles, bool) {
        let dt = now
            .saturating_duration_since(self.alive.last_director_tick)
            .as_secs_f32()
            .clamp(0.0, 0.1);
        self.alive.last_director_tick = now;
        self.alive.director_phase_s += dt;
        if self
            .alive
            .micro_active_until
            .is_some_and(|until| now >= until)
        {
            self.alive.micro_active_until = None;
            self.look.pulse = None;
            if self.alive.flash_started_living {
                self.living = None;
                self.alive.flash_started_living = false;
            }
        }
        let speech = self.active_speech_frame(now);
        let breath_phase = (self.alive.director_phase_s * 0.28).rem_euclid(1.0);

        if self.alive.use_instinct {
            self.alive.sync_starter_models();
            let Some(instinct) = self.alive.instinct.as_ref() else {
                let base = self.muscles.clone();
                if speech.is_some() {
                    let mut state = face_muscles_to_instinct(&base);
                    if let Some(sp) = speech {
                        merge_speech_viseme(&mut state, &sp);
                    }
                    return (instinct_to_face_muscles(&state), true);
                }
                return (
                    base,
                    self.alive.starter_loading || self.alive.micro_active_until.is_some(),
                );
            };
            let mut ctx = self.alive.instinct_ctx;
            ctx.breath_phase = breath_phase;
            if let Some(sp) = speech {
                ctx.speech_open = sp.values[57];
                ctx.speech_energy =
                    (0.5 * sp.values[57] + 0.25 * (sp.values[34] + sp.values[35])).clamp(0.0, 1.0);
            }
            let step_dt = if dt > 0.0 { dt } else { 1.0 / 60.0 };
            self.alive.prev_instinct_state = self.alive.instinct_state;
            let _ = instinct.step_checked(
                &RigClass::BipedFace,
                &ctx,
                &mut self.alive.instinct_state,
                step_dt,
            );
            let mut combined = if self.alive.use_jepa
                && let Some(jepa) = self.alive.jepa.as_ref()
            {
                let mut lookahead = ctx;
                if let Some(started) = self.alive.speech_started {
                    let next_idx = ((now.saturating_duration_since(started).as_secs_f32() + 0.067)
                        * SPEECH_FPS)
                        .floor()
                        .max(0.0) as usize;
                    if let Some(next_sp) = self.alive.speech_frames.get(next_idx) {
                        lookahead.speech_open = next_sp.values[57];
                    }
                }
                if let Ok(pred) = jepa.step_anticipatory(
                    &RigClass::BipedFace,
                    &self.alive.instinct_state,
                    &self.alive.prev_instinct_state,
                    &ctx,
                    Some(&lookahead),
                    step_dt,
                    self.alive.craft.as_ref(),
                ) {
                    let mut mixed = FaceMuscleState::neutral();
                    for i in 0..mixed.values.len() {
                        mixed.values[i] =
                            0.45 * self.alive.instinct_state.values[i] + 0.55 * pred.values[i];
                    }
                    EgmFaceConstraints::project(&mixed)
                } else {
                    EgmFaceConstraints::project(&self.alive.instinct_state)
                }
            } else if let Some(craft) = &self.alive.craft {
                apply_craft_fallback(&self.alive.instinct_state, craft)
            } else {
                EgmFaceConstraints::project(&self.alive.instinct_state)
            };
            if let Some(sp) = speech {
                merge_speech_viseme(&mut combined, &sp);
            }
            return (instinct_to_face_muscles(&combined), true);
        }

        let base = self.muscles.clone();
        if speech.is_some() || self.alive.micro_active_until.is_some() {
            let mut state = face_muscles_to_instinct(&base);
            if let Some(sp) = speech {
                merge_speech_viseme(&mut state, &sp);
            }
            return (instinct_to_face_muscles(&state), true);
        }

        (base, false)
    }

    /// Talking, blinking and moving by itself.
    pub(crate) fn director(&mut self, ui: &mut Ui) {
        let mut natural = self.look.alive.is_some();
        let r = ui
            .checkbox(&mut natural, "Their own relaxed face")
            .on_hover_text("Off shows the plain shape.");
        self.name("alive natural", r.rect);
        let mut living = natural && self.living.is_some();
        let r = ui.add_enabled(
            natural,
            egui::Checkbox::new(&mut living, "Blink and look around"),
        );
        self.name("alive blink", r.rect);
        if living != self.living.is_some() {
            self.living = living.then(Instant::now);
        }
        self.look.alive = natural.then(|| self.living.map_or(0.0, |t| t.elapsed().as_secs_f32()));
        let r = ui.checkbox(
            &mut self.look.tissue_dynamics,
            "Skin creases and flushes as it moves",
        );
        self.name("alive creases", r.rect);
        let r = ui.checkbox(
            &mut self.alive.use_fluctuating_asymmetry,
            "Left and right not quite alike",
        );
        self.name("alive uneven", r.rect);
        if r.changed() {
            let seed = self
                .draft
                .face
                .cast
                .bytes()
                .fold(17u64, |h, b| h.wrapping_mul(31).wrapping_add(u64::from(b)));
            self.look.fluctuating_asymmetry = self
                .alive
                .use_fluctuating_asymmetry
                .then(|| FluctuatingAsymmetry::from_seed(seed, 1.0));
        }

        heading(ui, "Say something");
        let input = ui.add(
            egui::TextEdit::singleline(&mut self.alive.speech_text)
                .hint_text("Type what they say")
                .desired_width(f32::INFINITY)
                .margin(egui::vec2(10.0, 7.0)),
        );
        self.name("alive words", input.rect);
        if input.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
            self.start_speech();
        }
        ui.horizontal(|ui| {
            if let Some(started) = self.alive.speech_started {
                if ui.button("Stop").clicked() {
                    self.stop_speech();
                } else {
                    let total = (self.alive.speech_frames.len() as f32 / SPEECH_FPS).max(0.01);
                    let part = (started.elapsed().as_secs_f32() / total * 100.0).clamp(0.0, 100.0);
                    ui.label(RichText::new(format!("Speaking {part:.0}%")).color(MINT));
                }
            } else {
                let r = ui.button("Speak");
                self.name("alive speak", r.rect);
                if r.clicked() {
                    self.start_speech();
                }
            }
            let r = ui
                .button("Quick smile")
                .on_hover_text("A brief smile, a little uneven, as people do in passing.");
            self.name("alive quick smile", r.rect);
            if r.clicked() {
                self.trigger_flash_smile();
            }
        });

        heading(ui, "Mood");
        let a = &mut self.alive;
        let toggled = ui
            .checkbox(&mut a.use_instinct, "Face moves by its own mood")
            .on_hover_text("Instinct drives the face from the mood below.");
        if !a.use_instinct {
            return;
        }
        if toggled.changed() || a.starter_loading || a.instinct.is_none() || (a.use_jepa && a.jepa.is_none()) {
            a.sync_starter_models();
        }
        if a.starter_loading {
            ui.horizontal(|ui| {
                ui.spinner();
                Frame::new()
                    .fill(VIOLET)
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::symmetric(8, 3))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new("Training starter FaceInstinct...")
                                .small()
                                .color(MINT),
                        );
                    });
            });
            ui.ctx().request_repaint();
        } else if let Some(err) = &a.starter_error {
            ui.label(RichText::new(format!("Starter init failed: {err}")).small().color(MINT));
        }
        for (title, ends, range, value) in [
            (
                "Mood",
                ["unhappy", "happy"],
                [-1.0, 1.0],
                &mut a.instinct_ctx.valence,
            ),
            (
                "Energy",
                ["calm", "excited"],
                [0.0, 1.0],
                &mut a.instinct_ctx.arousal,
            ),
            (
                "Friendliness",
                ["reserved", "beaming"],
                [0.0, 1.0],
                &mut a.instinct_ctx.social_smile,
            ),
            (
                "Surprise",
                ["none", "startled"],
                [0.0, 1.0],
                &mut a.instinct_ctx.surprise,
            ),
        ] {
            let d = Dial {
                title,
                ends,
                range,
                value: *value,
                said: format!("{:.0}", *value * 100.0),
                moved: false,
            };
            match dial(ui, &d).1 {
                Some(Turned::To(v)) => *value = v,
                Some(Turned::Reset) => *value = 0.0,
                None => {}
            }
        }
        ui.checkbox(&mut a.use_jepa, "Prepares for what comes next")
            .on_hover_text("The face gets ready before a word or a smile, as faces do.");
        let before = a.craft_preset;
        ui.horizontal(|ui| {
            ui.label("Manner");
            egui::ComboBox::from_id_salt("persona-manner")
                .selected_text(a.craft_preset.label())
                .show_ui(ui, |ui| {
                    for preset in SomaCraftPreset::ALL {
                        ui.selectable_value(&mut a.craft_preset, preset, preset.label());
                    }
                });
        });
        if a.craft_preset != before {
            a.craft = (a.craft_preset != SomaCraftPreset::Neutral)
                .then(|| a.craft_preset.build(a.craft_preset.label()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_and_instinct_director_drive_muscles_lazily_and_cleanly() {
        let mut panel = FaceStudioPanel::default();
        assert_eq!(panel.alive.speech_text, DEFAULT_SPEECH_TEXT);
        assert!(
            panel.alive.instinct.is_none(),
            "FaceInstinct must stay lazily uninitialized until enabled"
        );
        assert!(
            foreplay_persona::face_cast::latest_cast()
                .iter()
                .any(|m| m.name == panel.draft().face.cast),
            "FaceStudioPanel::default() must open on latest_cast()"
        );

        panel.start_speech();
        assert!(panel.alive.speech_started.is_some());
        assert!(!panel.alive.speech_frames.is_empty());
        let speech_start = panel.alive.speech_started.unwrap();
        let (speaking_muscles, animating) =
            panel.evaluate_director_muscles(speech_start + Duration::from_millis(300));
        assert!(animating);
        assert!(speaking_muscles.jaw_open.is_finite());

        panel.alive.use_instinct = true;
        panel.alive.instinct_ctx.valence = 0.8;
        panel.alive.instinct_ctx.social_smile = 0.9;
        panel.trigger_flash_smile();
        let t0 = Instant::now();
        let (merged, animating) =
            panel.evaluate_director_muscles(speech_start + Duration::from_millis(450));
        let trigger_elapsed = t0.elapsed();
        assert!(
            trigger_elapsed < Duration::from_millis(5),
            "triggering starter init must be non-blocking (< 5 ms), took {trigger_elapsed:?}"
        );
        assert!(animating);
        assert!(merged.zygomaticus_major[0].is_finite());
        assert!(merged.jaw_open.is_finite());

        // Poll non-blockingly until both background starters mount cleanly.
        let deadline = Instant::now() + Duration::from_secs(30);
        while (panel.alive.instinct.is_none()
            || panel.alive.jepa.is_none()
            || panel.alive.starter_loading)
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(2));
            let _ = panel.evaluate_director_muscles(speech_start + Duration::from_millis(480));
        }
        assert!(
            panel.alive.instinct.is_some(),
            "background FaceInstinct starter failed to mount within timeout"
        );
        assert!(
            panel.alive.jepa.is_some(),
            "background FaceJepa starter failed to mount within timeout"
        );
        assert!(
            !panel.alive.starter_loading,
            "starter loading pill must clear once cached models mount"
        );

        panel.stop_speech();
        assert!(panel.alive.speech_started.is_none());
        assert!(panel.alive.speech_frames.is_empty());
    }

    #[test]
    fn fpack02_section_face_mounts_immediately_and_reopen_is_instant() {
        let face = FaceInstinct::train_default_starter();
        let meta = foreplay_motion::PackMetadata {
            name: "test-face-pack".into(),
            ..foreplay_motion::PackMetadata::default()
        };
        let pack = InstinctPack::new_multi_bus(meta, None, Vec::new()).with_face(face);
        let bytes = pack.to_bytes();

        let mut panel = FaceStudioPanel::default();
        panel.alive.use_instinct = true;
        panel.alive.use_jepa = false;
        let t_pack = Instant::now();
        panel
            .load_face_instinct_from_pack_bytes(&bytes)
            .expect("mount FPACK02 SECTION_FACE");
        let pack_elapsed = t_pack.elapsed();
        assert!(
            pack_elapsed < Duration::from_millis(5),
            "FPACK02 SECTION_FACE mount must be immediate, took {pack_elapsed:?}"
        );
        assert!(panel.alive.instinct.is_some());
        assert!(!panel.alive.starter_loading);
        let (m, anim) = panel.evaluate_director_muscles(Instant::now());
        assert!(anim);
        assert!(m.jaw_open.is_finite());

        // Reject corrupt/invalid bytes cleanly.
        assert!(panel.load_face_instinct_from_pack_bytes(b"BAD").is_err());

        // Non-blocking toggle check (instant < 5 ms even on cold cache,
        // and < 0.1 ms once cached in process-wide OnceLock).
        let mut second = FaceStudioPanel::default();
        second.alive.use_instinct = true;
        second.alive.use_jepa = false;
        let t_toggle = Instant::now();
        let _ = second.evaluate_director_muscles(Instant::now());
        let toggle_elapsed = t_toggle.elapsed();
        assert!(
            toggle_elapsed < Duration::from_millis(5),
            "reopening/toggling starter init must return in < 5 ms, took {toggle_elapsed:?}"
        );
        // Wait for cache readiness if cold, then verify warm reopen is sub-ms.
        let deadline = Instant::now() + Duration::from_secs(15);
        while second.alive.instinct.is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
            let _ = second.evaluate_director_muscles(Instant::now());
        }
        assert!(second.alive.instinct.is_some());
        let mut third = FaceStudioPanel::default();
        third.alive.use_instinct = true;
        third.alive.use_jepa = false;
        let t_warm = Instant::now();
        let _ = third.evaluate_director_muscles(Instant::now());
        let warm_elapsed = t_warm.elapsed();
        assert!(third.alive.instinct.is_some());
        assert!(
            warm_elapsed < Duration::from_millis(1),
            "cached OnceLock reopen should be sub-millisecond, took {warm_elapsed:?}"
        );
    }

    #[test]
    fn merge_speech_viseme_preserves_affect_and_seals_bilabials() {
        let mut angry = FaceMuscleState::angry();
        let vowel = FaceMuscleState::talk_ah();
        merge_speech_viseme(&mut angry, &vowel);
        assert!(angry.values[40] > 0.35 && angry.values[42] > 0.35);
        assert!(angry.values[14] > 0.30);
        assert!(angry.values[60] > 0.15);
        assert!(angry.values[57] >= vowel.values[57]);

        let mut breathless = FaceMuscleState::sprint_exertion();
        let quiet = FaceMuscleState::neutral();
        merge_speech_viseme(&mut breathless, &quiet);
        assert!(breathless.values[57] > 0.40);

        let mut sealing = FaceMuscleState::sprint_exertion();
        let mut mbp = FaceMuscleState::neutral();
        mbp.values[44] = 1.0;
        mbp.values[45] = 1.0;
        merge_speech_viseme(&mut sealing, &mbp);
        assert!(sealing.values[44] >= 0.99 && sealing.values[45] >= 0.99);
        assert!(sealing.values[57] < 0.25);
    }
}
