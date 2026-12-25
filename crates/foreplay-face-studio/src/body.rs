// SPDX-License-Identifier: GPL-3.0-only
//! Draws the whole person: their body in charcoal sportswear, with their own
//! face, eyes, skin and hair. [`BodyWorker`] does it on a thread of its own.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use bevy_math::{Quat, Vec3};
use foreplay_people::{LivingSkin, Motion, Person};
use foreplay_persona::face_space::FaceParams;
use foreplay_persona::person_draft::PersonDraft;
use foreplay_skin::{Drive, Surroundings};

// Persona's photo studio for living skin, shared with its examples.
#[path = "../../foreplay-persona/examples/common/living_studio.rs"]
mod studio;

/// How a body is looked at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyLook {
    pub width: usize,
    pub height: usize,
    /// Degrees about the upright.
    pub yaw: f32,
    /// 1 shows all of them.
    pub zoom: f32,
    /// Height of the middle of the picture as a share of theirs.
    pub middle: f32,
    pub fine: bool,
}

impl Default for BodyLook {
    fn default() -> Self {
        Self {
            width: 480,
            height: 900,
            yaw: 0.0,
            zoom: 1.0,
            middle: 0.495,
            fine: false,
        }
    }
}

/// A drawn body.
#[derive(Debug, Clone)]
pub struct BodyPicture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    pub fine: bool,
    pub took: Duration,
    /// What a scale and a tape measure would say.
    pub facts: Facts,
}

/// Sizes of the finished body.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Facts {
    pub height_m: f32,
    pub mass_kg: f32,
    /// Girths, centimetres.
    pub chest: f32,
    pub waist: f32,
    pub hips: f32,
}

struct Made {
    draft: PersonDraft,
    person: Person,
    living: LivingSkin,
    skin: Vec<Vec3>,
    cloth: Vec<f32>,
    params: FaceParams,
}

/// Draws drafts, and keeps the last person made.
#[derive(Default)]
pub struct BodyStudio {
    made: Option<Made>,
}

impl std::fmt::Debug for BodyStudio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BodyStudio").finish_non_exhaustive()
    }
}

impl BodyStudio {
    /// Draws a person.
    ///
    /// # Errors
    /// If the person cannot be made.
    pub fn draw(&mut self, draft: &PersonDraft, look: &BodyLook) -> Result<BodyPicture, String> {
        use foreplay_people::BodyArea as A;
        let began = Instant::now();
        if self.made.as_ref().is_none_or(|m| m.draft != *draft) {
            self.made = Some(make(draft)?);
        }
        let Some(m) = &self.made else {
            return Err("nobody to draw".into());
        };
        let subject = studio::Subject {
            person: &m.person,
            living: &m.living,
            skin: m.skin.clone(),
            folded: look.fine,
            paint: studio::Paint::Skin,
            cloth: &m.cloth,
            cloth_colour: Vec3::new(0.028, 0.03, 0.036),
            hair_strands: if look.fine { 60_000 } else { 8_000 },
            look_at: Some(Vec3::new(0.0, m.person.height_m * 0.93, 6.0)),
            look: Some(m.params.clone()),
        };
        let turn = Quat::from_rotation_y(look.yaw.to_radians());
        let middle = Vec3::new(0.0, m.person.height_m * look.middle, 0.0);
        // Everybody stands before the same camera, so tall people look tall.
        let tall = 2.06 / look.zoom.max(0.5);
        let shot = studio::Shot {
            width: look.width.max(16),
            height: look.height.max(16),
            camera: studio::Camera::look(middle + turn * Vec3::new(0.0, 0.1, 6.0), middle, tall),
            samples: if look.fine { 2 } else { 1 },
            split: if look.fine { 2 } else { 1 },
            exposure: 0.8,
            light_yaw: look.yaw.to_radians(),
        };
        let rgb = studio::shoot(&subject, &shot);
        let p = &m.person;
        Ok(BodyPicture {
            width: shot.width,
            height: shot.height,
            rgb,
            fine: look.fine,
            took: began.elapsed(),
            facts: Facts {
                height_m: p.height_m,
                mass_kg: p.mass_kg,
                chest: p.tape.cm(A::Ribcage),
                waist: p.tape.cm(A::Waist),
                hips: p.tape.cm(A::Hips),
            },
        })
    }
}

fn make(draft: &PersonDraft) -> Result<Made, String> {
    let person = draft.person().map_err(|e| e.to_string())?;
    let age = draft.face.build.age_years;
    let mut pose = Motion::Idle.pose(&person.anatomy, 0.0);
    person.recipe.life().stoop(&mut pose);
    let body = person.pose(&pose).map_err(|e| e.to_string())?;
    let mut living = LivingSkin::new(&person);
    living.set_age(age);
    living
        .vitals
        .advance(120.0, &Drive::REST, &Surroundings::at(21.0));
    for _ in 0..4 {
        living.settle(&body);
    }
    let skin = living
        .settle(&body)
        .iter()
        .map(|&p| Vec3::from(p))
        .collect();
    let cloth = studio::sportswear(&person);
    Ok(Made {
        draft: draft.clone(),
        params: draft.face.resolve().params,
        person,
        living,
        skin,
        cloth,
    })
}

/// A [`BodyStudio`] on its own thread; it draws the newest thing asked for.
#[derive(Debug)]
pub struct BodyWorker {
    ask: Sender<(PersonDraft, BodyLook)>,
    drawn: Receiver<Result<BodyPicture, String>>,
}

impl BodyWorker {
    /// `drawn` is called after each picture (to wake the window).
    pub fn start(drawn: impl Fn() + Send + 'static) -> Self {
        let (ask, asked) = channel::<(PersonDraft, BodyLook)>();
        let (send, receive) = channel();
        std::thread::spawn(move || {
            let mut studio = BodyStudio::default();
            while let Ok(mut job) = asked.recv() {
                while let Ok(newer) = asked.try_recv() {
                    job = newer;
                }
                if send.send(studio.draw(&job.0, &job.1)).is_err() {
                    return;
                }
                drawn();
            }
        });
        Self {
            ask,
            drawn: receive,
        }
    }

    /// Asks for a picture.
    pub fn ask(&self, draft: &PersonDraft, look: &BodyLook) {
        // Fails only when the thread is gone, and `newest` then stays empty.
        let _ = self.ask.send((draft.clone(), *look));
    }

    /// The newest picture since the last call.
    #[must_use]
    pub fn newest(&self) -> Option<Result<BodyPicture, String>> {
        self.drawn.try_iter().last()
    }
}
