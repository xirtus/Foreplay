// SPDX-License-Identifier: GPL-3.0-only
//! Draws the whole person: their body with their own face, eyes, skin and hair,
//! in real clothes that hang on them, or in charcoal sportswear. [`BodyWorker`]
//! does it on threads of its own, and shows the clothes going on.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use bevy_math::{Quat, Vec3};
use foreplay_anatomy::pose::PoseSpec;
use foreplay_people::closet::{Footwear, Garment};
use foreplay_people::hanger::{Hanger, Moment, finish};
use foreplay_people::tailored::{Finished, Outfit};
use foreplay_people::{Dressed, LivingSkin, Motion, Person};
use foreplay_persona::face_space::FaceParams;
use foreplay_persona::person_draft::PersonDraft;
use foreplay_persona::scalp_hair::GrownStrand;
use foreplay_skin::{Drive, Surroundings};

// Persona's photo studio for living skin and its dressing room, shared with
// its examples.
#[allow(dead_code)]
#[path = "../../foreplay-persona/examples/common/dressing_room.rs"]
mod room;
#[path = "../../foreplay-persona/examples/common/living_studio.rs"]
mod studio;

/// How coarse cloth is cut before it hangs, metres.
const EDGE: f32 = 0.03;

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
    /// How far they are with dressing, 0 to 1.
    pub dressed: f32,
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
    /// What they were made from, without their clothes.
    draft: PersonDraft,
    person: Arc<Person>,
    living: LivingSkin,
    /// How they stand, and their skin there: as posed, and settled.
    pose: PoseSpec,
    stand: Vec<[f32; 3]>,
    skin: Vec<Vec3>,
    params: FaceParams,
    man: bool,
    /// Their hair, once it was grown: for quick pictures, and finished ones.
    hair: [Option<Arc<Vec<GrownStrand>>>; 2],
}

/// Sewn clothes as they hang at some moment.
#[derive(Clone)]
struct Hung {
    sewn: Vec<Garment>,
    shoes: f32,
    /// The standing skin of whom they were hung on.
    stand: Arc<Vec<[f32; 3]>>,
    dressed: Dressed,
    pose: PoseSpec,
    done: f32,
}

/// Dressed and ready to be drawn from any side.
struct Shown {
    wear: Outfit,
    clothed: room::Clothed,
    /// Skin in the pose the clothes are in; `None` is the usual one.
    living: Option<LivingSkin>,
}

/// Draws drafts, and keeps the last person made.
#[derive(Default)]
pub struct BodyStudio {
    made: Option<Made>,
    hanger: Hanger,
    hung: Option<Hung>,
    shown: Option<Shown>,
    /// The last thing drawn, for other sides of it: whether it was finished,
    /// and in what clothes.
    set: Option<(bool, Outfit, studio::Set)>,
}

impl std::fmt::Debug for BodyStudio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BodyStudio").finish_non_exhaustive()
    }
}

/// The pieces that are sewn, inner first, and the shoes.
fn pieces(wear: &Outfit, man: bool) -> (Vec<Garment>, Option<Footwear>) {
    let (mut sewn, mut shoes) = (Vec::new(), None);
    for p in wear.layers(man) {
        match p {
            Finished::Sewn(g) => sewn.push(g),
            Finished::Shoes(s) => shoes = Some(s),
            Finished::Close(..) => {}
        }
    }
    (sewn, shoes)
}

/// The same skin from the chin down, where clothes are.
fn same_body(a: &[[f32; 3]], b: &[[f32; 3]], high: f32) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| b[1] > 0.8 * high || (0..3).all(|k| (a[k] - b[k]).abs() < 0.0004))
}

impl BodyStudio {
    /// What they wear has to be put together anew.
    fn undress(&mut self) {
        (self.shown, self.set) = (None, None);
    }

    /// Draws a person, once they are dressed.
    ///
    /// # Errors
    /// If the person cannot be made.
    pub fn draw(&mut self, draft: &PersonDraft, look: &BodyLook) -> Result<BodyPicture, String> {
        if let Some(job) = self.wanted(draft)? {
            let mut last = None;
            job.hang(&mut self.hanger, look.fine, &|| true, &mut |h| {
                last = Some(h)
            })?;
            self.hung = last;
            self.undress();
        }
        self.shoot(draft, look)
    }

    /// Makes them if they changed, and says what is to be hung on them.
    fn wanted(&mut self, draft: &PersonDraft) -> Result<Option<Job>, String> {
        let bare = PersonDraft {
            wear: Outfit::default(),
            ..draft.clone()
        };
        if self.made.as_ref().is_none_or(|m| m.draft != bare) {
            self.made = Some(make(bare)?);
            self.undress();
        }
        let Some(m) = &self.made else {
            return Err("nobody to draw".into());
        };
        let (sewn, shoes) = pieces(&draft.wear, m.man);
        let shoes = shoes.map_or(0.0, |s| s.shoe.collar[0]);
        if sewn.is_empty() {
            return Ok(None);
        }
        let ready = self.hung.as_ref().is_some_and(|h| {
            h.done >= 1.0
                && h.shoes == shoes
                && h.sewn.len() == sewn.len()
                && h.sewn.iter().zip(&sewn).all(|(a, b)| alike(a, b))
                && same_body(&h.stand, &m.stand, m.person.height_m)
        });
        Ok((!ready).then(|| Job {
            person: Arc::clone(&m.person),
            pose: m.pose.clone(),
            stand: Arc::new(m.stand.clone()),
            sewn,
            shoes,
        }))
    }

    /// Puts together what they wear at this moment.
    fn dress(&mut self, wear: &Outfit) -> Result<(), String> {
        let Some(m) = &self.made else {
            return Err("nobody to dress".into());
        };
        if self.shown.as_ref().is_some_and(|s| s.wear == *wear) {
            return Ok(());
        }
        let said = |e: foreplay_people::PersonError| e.to_string();
        let (want, _) = pieces(wear, m.man);
        let hung = self.hung.as_ref().filter(|_| !want.is_empty());
        // Each garment that hangs, in the colours it should have by now. One
        // that was taken off is not seen any more.
        let mut hidden = Vec::new();
        let sewn: Vec<Garment> = hung.map_or(Vec::new(), |h| {
            let all = h.sewn.iter().take(h.dressed.worn.len()).enumerate();
            all.map(|(i, g)| match want.iter().find(|w| w.name == g.name) {
                Some(w) => Garment {
                    design: g.design,
                    fabric: g.fabric,
                    ..*w
                },
                None => {
                    hidden.push(i);
                    *g
                }
            })
            .collect()
        });
        // Something plain is under all that does not hang yet.
        let on = |name: &str| {
            !want.iter().any(|w| w.name == name)
                || sewn
                    .iter()
                    .enumerate()
                    .any(|(i, g)| g.name == name && !hidden.contains(&i))
        };
        let (mut close, mut shoes) = (Vec::new(), None);
        for p in wear.only(on).layers(m.man) {
            match p {
                Finished::Close(c, f) => close.push((c, f)),
                Finished::Shoes(s) => shoes = Some(s),
                Finished::Sewn(_) => {}
            }
        }
        let mut dressed = match hung {
            Some(h) => h.dressed.clone(),
            None => Dressed::new(&m.person).map_err(said)?,
        };
        let pose = hung.map_or(&m.pose, |h| &h.pose);
        let body = m.person.pose(pose).map_err(said)?;
        if hung.is_some_and(|h| !same_body(&h.stand, &m.stand, m.person.height_m)) {
            dressed.moved_onto(&body);
        }
        let living = (*pose != m.pose).then(|| {
            let mut l = m.living.clone();
            l.settle(&body);
            l
        });
        let skin = match &living {
            Some(_) => body.iter().map(|p| Vec3::from(*p)).collect(),
            None => m.skin.clone(),
        };
        let stood = room::Stand {
            pose: &m.pose,
            skin: &m.stand,
        };
        let mut clothed = room::Clothed::new(
            &m.person,
            dressed,
            sewn,
            &close,
            shoes.as_ref(),
            stood,
            living.is_some().then_some(pose),
            skin,
            &[],
        )
        .map_err(said)?;
        clothed.hidden = hidden;
        self.shown = Some(Shown {
            wear: wear.clone(),
            clothed,
            living,
        });
        Ok(())
    }

    /// Draws them in what they have on by now.
    fn shoot(&mut self, draft: &PersonDraft, look: &BodyLook) -> Result<BodyPicture, String> {
        use foreplay_people::BodyArea as A;
        let began = Instant::now();
        let plain = draft.wear.is_empty();
        if !plain {
            self.dress(&draft.wear)?;
        }
        let (Some(m), shown) = (&mut self.made, self.shown.as_ref().filter(|_| !plain)) else {
            return Err("nobody to draw".into());
        };
        let cloth = if plain {
            studio::sportswear(&m.person)
        } else {
            vec![0.0; m.stand.len()]
        };
        let subject = studio::Subject {
            person: &m.person,
            living: shown.and_then(|s| s.living.as_ref()).unwrap_or(&m.living),
            skin: shown.map_or(&m.skin, |s| &s.clothed.skin).clone(),
            folded: look.fine,
            paint: studio::Paint::Skin,
            cloth: &cloth,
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
        let old = |s: &(bool, Outfit, _)| s.0 == look.fine && s.1 == draft.wear;
        if !self.set.as_ref().is_some_and(old) {
            let hair = m.hair[usize::from(look.fine)].clone();
            let up =
                |g: &[studio::Garb]| studio::Set::up(&subject, &shot, g, hair.clone(), look.fine);
            let set = shown.map_or_else(|| up(&[]), |s| s.clothed.garb(up));
            self.set = Some((look.fine, draft.wear.clone(), set));
        }
        let Some((.., set)) = &self.set else {
            return Err("nothing to draw".into());
        };
        let rgb = match shown {
            Some(s) => s.clothed.shoot_set(&subject, &shot, set),
            None => studio::shoot_set(&subject, &shot, &[], set),
        };
        m.hair[usize::from(look.fine)] = Some(Arc::clone(&set.hair));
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
            dressed: 1.0,
        })
    }
}

fn make(draft: PersonDraft) -> Result<Made, String> {
    let person = draft.person().map_err(|e| e.to_string())?;
    let age = draft.face.build.age_years;
    let mut pose = Motion::Idle.pose(&person.anatomy, 0.0);
    person.recipe.life().stoop(&mut pose);
    let stand = person.pose(&pose).map_err(|e| e.to_string())?;
    let mut living = LivingSkin::new(&person);
    living.set_age(age);
    living
        .vitals
        .advance(120.0, &Drive::REST, &Surroundings::at(21.0));
    for _ in 0..4 {
        living.settle(&stand);
    }
    let skin = living
        .settle(&stand)
        .iter()
        .map(|&p| Vec3::from(p))
        .collect();
    Ok(Made {
        params: draft.face.resolve().params,
        // Whoever has breasts gets a top.
        man: person.recipe.sex >= 0.5 && person.recipe.hormones().estrogen <= 0.4,
        draft,
        person: Arc::new(person),
        living,
        pose,
        stand,
        skin,
        hair: [None, None],
    })
}

/// A square of a garment's cloth `wide` metres across, `n` pixels a side.
#[must_use]
pub fn swatch(g: &Garment, wide: f32, n: usize) -> Vec<u8> {
    room::swatch(g, wide, n)
}

/// Cut and hung alike; colours do not matter.
fn alike(a: &Garment, b: &Garment) -> bool {
    a.name == b.name && a.design == b.design && a.fabric == b.fabric
}

/// Clothes to hang on somebody.
struct Job {
    person: Arc<Person>,
    pose: PoseSpec,
    stand: Arc<Vec<[f32; 3]>>,
    sewn: Vec<Garment>,
    shoes: f32,
}

impl Job {
    /// Hangs them as long as somebody `waits`, and shows how it goes. The last
    /// one shown is finished (`done` is 1).
    fn hang(
        &self,
        hanger: &mut Hanger,
        fine: bool,
        waits: &dyn Fn() -> bool,
        show: &mut dyn FnMut(Hung),
    ) -> Result<(), String> {
        let said = |e: foreplay_people::PersonError| e.to_string();
        let hung = |dressed: &Dressed, pose: &PoseSpec, done: f32| Hung {
            sewn: self.sewn.clone(),
            shoes: self.shoes,
            stand: Arc::clone(&self.stand),
            dressed: dressed.clone(),
            pose: pose.clone(),
            done,
        };
        // The cut finer still to come is a tenth of it all.
        let much = if fine { 0.9 } else { 0.999 };
        let mut see = |m: Moment| {
            show(hung(m.dressed, m.pose, m.done * much));
            waits()
        };
        let (p, pose) = (&self.person, &self.pose);
        let Some(mut d) = hanger
            .hang(p, pose, &self.sewn, self.shoes, EDGE, &mut see)
            .map_err(said)?
        else {
            return Ok(());
        };
        if fine {
            let Some(f) = finish(d, p, pose, &mut || waits()).map_err(said)? else {
                return Ok(());
            };
            d = f;
        }
        show(hung(&d, pose, 1.0));
        Ok(())
    }
}

/// What the drawing thread is told.
enum Told<H = Hung> {
    Draw(Box<PersonDraft>, BodyLook),
    Hung(u64, Box<H>),
    Failed(String),
    End,
}

/// Releases every `Told::Hung` counted in a draw-loop batch even on early
/// `continue` or `return`, so `unseen` never leaks and freezes progress renders.
struct SeenGuard<'a> {
    unseen: &'a AtomicU64,
    seen: u64,
}

impl<'a> SeenGuard<'a> {
    fn new(unseen: &'a AtomicU64) -> Self {
        Self { unseen, seen: 0 }
    }

    fn record(&mut self) {
        self.seen += 1;
    }
}

impl Drop for SeenGuard<'_> {
    fn drop(&mut self) {
        if self.seen > 0 {
            self.unseen.fetch_sub(self.seen, Ordering::AcqRel);
        }
    }
}

trait DrawBackend {
    type Hung;
    type Job;
    type Asked;

    fn apply_hung(&mut self, hung: Self::Hung);
    fn hung_done(&self) -> Option<f32>;
    fn wanted(&mut self, draft: &PersonDraft) -> Result<Option<Self::Job>, String>;
    fn asked_key(job: &Self::Job) -> Self::Asked;
    fn same_asked(prev: &Self::Asked, now: &Self::Asked, job: &Self::Job) -> bool;
    fn shoot(&mut self, draft: &PersonDraft, look: &BodyLook) -> Result<BodyPicture, String>;
}

impl DrawBackend for BodyStudio {
    type Hung = Hung;
    type Job = Job;
    type Asked = (Vec<Garment>, f32, Arc<Vec<[f32; 3]>>);

    fn apply_hung(&mut self, hung: Self::Hung) {
        self.hung = Some(hung);
        self.undress();
    }

    fn hung_done(&self) -> Option<f32> {
        self.hung.as_ref().map(|h| h.done)
    }

    fn wanted(&mut self, draft: &PersonDraft) -> Result<Option<Self::Job>, String> {
        BodyStudio::wanted(self, draft)
    }

    fn asked_key(job: &Self::Job) -> Self::Asked {
        (job.sewn.clone(), job.shoes, Arc::clone(&job.stand))
    }

    fn same_asked(prev: &Self::Asked, now: &Self::Asked, job: &Self::Job) -> bool {
        prev.0.len() == now.0.len()
            && prev.0.iter().zip(&now.0).all(|(a, b)| alike(a, b))
            && prev.1 == now.1
            && same_body(&prev.2, &now.2, job.person.height_m)
    }

    fn shoot(&mut self, draft: &PersonDraft, look: &BodyLook) -> Result<BodyPicture, String> {
        BodyStudio::shoot(self, draft, look)
    }
}

fn run_draw_loop<B: DrawBackend>(
    mut studio: B,
    told: Receiver<Told<B::Hung>>,
    send: Sender<Result<BodyPicture, String>>,
    order: Sender<(u64, B::Job)>,
    newest: Arc<AtomicU64>,
    unseen: Arc<AtomicU64>,
    drawn: impl Fn(),
) {
    let mut want: Option<(PersonDraft, BodyLook)> = None;
    let (mut id, mut asked) = (0, None);
    while let Ok(first) = told.recv() {
        let mut seen = SeenGuard::new(&unseen);
        let mut new = false;
        for t in std::iter::once(first).chain(told.try_iter()) {
            match t {
                Told::Draw(d, l) => {
                    new |= want.as_ref().is_none_or(|w| w.0 != *d);
                    want = Some((*d, l));
                }
                Told::Hung(of, h) => {
                    seen.record();
                    if of == id {
                        studio.apply_hung(*h);
                    }
                }
                Told::Failed(e) => {
                    if send.send(Err(e)).is_err() {
                        return;
                    }
                }
                Told::End => {
                    newest.store(u64::MAX, Ordering::Relaxed);
                    return;
                }
            }
        }
        let Some((draft, look)) = &want else {
            continue;
        };
        if new {
            match studio.wanted(draft) {
                Ok(Some(job)) => {
                    let now = B::asked_key(&job);
                    let same = asked
                        .as_ref()
                        .is_some_and(|prev| B::same_asked(prev, &now, &job));
                    if !same {
                        id += 1;
                        newest.store(id, Ordering::Relaxed);
                        asked = Some(now);
                        let _ = order.send((id, job));
                    }
                }
                Ok(None) => {
                    // Nothing to hang, or it hangs already.
                    id += 1;
                    newest.store(id, Ordering::Relaxed);
                    asked = None;
                }
                Err(e) => {
                    if send.send(Err(e)).is_err() {
                        return;
                    }
                    continue;
                }
            }
        }
        let done = match (&asked, studio.hung_done()) {
            (Some(_), Some(done)) => done,
            (Some(_), None) => 0.0,
            _ => 1.0,
        };
        // Quick pictures while the clothes still move.
        let quick = BodyLook {
            width: look.width * 6 / 10,
            height: look.height * 6 / 10,
            fine: false,
            ..*look
        };
        let look = if done < 1.0 && look.fine {
            &quick
        } else {
            look
        };
        let made = studio
            .shoot(draft, look)
            .map(|p| BodyPicture { dressed: done, ..p });
        drop(seen);
        if send.send(made).is_err() {
            return;
        }
        drawn();
    }
}

/// A [`BodyStudio`] on its own thread; it draws the newest thing asked for.
/// Clothes are hung on another one meanwhile.
#[derive(Debug)]
pub struct BodyWorker {
    tell: Sender<Told>,
    drawn: Receiver<Result<BodyPicture, String>>,
}

impl BodyWorker {
    /// `drawn` is called after each picture (to wake the window).
    pub fn start(drawn: impl Fn() + Send + 'static) -> Self {
        let (tell, told) = channel::<Told>();
        let (send, receive) = channel();
        let (order, orders) = channel::<(u64, Job)>();
        // The number of the newest job, and of moments nobody has seen yet.
        let newest = Arc::new(AtomicU64::new(0));
        let unseen = Arc::new(AtomicU64::new(0));
        let (n, u, back) = (Arc::clone(&newest), Arc::clone(&unseen), tell.clone());
        std::thread::spawn(move || {
            let mut hanger = Hanger::default();
            while let Ok(mut job) = orders.recv() {
                while let Ok(newer) = orders.try_recv() {
                    job = newer;
                }
                let (id, job) = job;
                let waits = || n.load(Ordering::Relaxed) == id;
                let mut show = |h: Hung| {
                    // One at a time: the next is shown once this one is drawn.
                    if h.done >= 1.0 || u.load(Ordering::Acquire) == 0 {
                        u.fetch_add(1, Ordering::AcqRel);
                        // Fails only when the window is gone.
                        let _ = back.send(Told::Hung(id, Box::new(h)));
                    }
                };
                if let Err(e) = job.hang(&mut hanger, true, &waits, &mut show) {
                    let _ = back.send(Told::Failed(e));
                }
            }
        });
        std::thread::spawn(move || {
            run_draw_loop(
                BodyStudio::default(),
                told,
                send,
                order,
                newest,
                unseen,
                drawn,
            );
        });
        Self {
            tell,
            drawn: receive,
        }
    }

    /// Asks for a picture.
    pub fn ask(&self, draft: &PersonDraft, look: &BodyLook) {
        // Fails only when the thread is gone, and `newest` then stays empty.
        let _ = self.tell.send(Told::Draw(Box::new(draft.clone()), *look));
    }

    /// The newest picture since the last call.
    #[must_use]
    pub fn newest(&self) -> Option<Result<BodyPicture, String>> {
        self.drawn.try_iter().last()
    }
}

impl Drop for BodyWorker {
    fn drop(&mut self) {
        let _ = self.tell.send(Told::End);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubBackend {
        hung: Option<f32>,
        fail_when_empty_wear: bool,
        on_first_shoot: Option<(Sender<()>, Receiver<()>)>,
    }

    impl DrawBackend for StubBackend {
        type Hung = f32;
        type Job = usize;
        type Asked = usize;

        fn apply_hung(&mut self, hung: Self::Hung) {
            self.hung = Some(hung);
        }

        fn hung_done(&self) -> Option<f32> {
            self.hung
        }

        fn wanted(&mut self, draft: &PersonDraft) -> Result<Option<Self::Job>, String> {
            if self.fail_when_empty_wear && draft.wear.is_empty() {
                return Err("simulated wanted failure".to_string());
            }
            Ok(Some(draft.wear.pieces().len()))
        }

        fn asked_key(job: &Self::Job) -> Self::Asked {
            *job
        }

        fn same_asked(prev: &Self::Asked, now: &Self::Asked, _job: &Self::Job) -> bool {
            prev == now
        }

        fn shoot(&mut self, _draft: &PersonDraft, look: &BodyLook) -> Result<BodyPicture, String> {
            if let Some((entered, release)) = self.on_first_shoot.take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
            Ok(BodyPicture {
                width: look.width,
                height: look.height,
                rgb: Vec::new(),
                fine: look.fine,
                took: Duration::ZERO,
                facts: Facts::default(),
                dressed: 1.0,
            })
        }
    }

    #[test]
    fn unseen_counter_does_not_leak_on_wanted_error_or_missing_want() {
        let (tell, told) = channel::<Told<f32>>();
        let (send, receive) = channel();
        let (order, _orders) = channel::<(u64, usize)>();
        let (entered_tx, entered_rx) = channel();
        let (release_tx, release_rx) = channel();
        let newest = Arc::new(AtomicU64::new(0));
        let unseen = Arc::new(AtomicU64::new(0));

        let n = Arc::clone(&newest);
        let u = Arc::clone(&unseen);
        let worker = std::thread::spawn(move || {
            run_draw_loop(
                StubBackend {
                    hung: None,
                    fail_when_empty_wear: true,
                    on_first_shoot: Some((entered_tx, release_rx)),
                },
                told,
                send,
                order,
                n,
                u,
                || (),
            );
        });

        let look = BodyLook::default();
        let mut dressed = PersonDraft::of("Selene").unwrap();
        dressed.wear = Outfit::of(&["tank top"]);
        let failing = PersonDraft::of("Selene").unwrap(); // empty wear triggers wanted() Err

        // 1. Told::Hung arrives while `want == None` (must hit `continue` and drop SeenGuard).
        unseen.fetch_add(1, Ordering::AcqRel);
        tell.send(Told::Hung(99, Box::new(0.25))).unwrap();
        let t0 = Instant::now();
        while unseen.load(Ordering::Acquire) != 0 {
            assert!(
                t0.elapsed() < Duration::from_secs(5),
                "unseen leaked when Told::Hung arrived with want == None"
            );
            std::thread::sleep(Duration::from_millis(1));
        }

        // 2. First valid draw pauses inside `shoot()`, letting us enqueue both
        //    `Told::Hung` and `Told::Draw(failing)` into the exact same batch.
        tell.send(Told::Draw(Box::new(dressed.clone()), look))
            .unwrap();
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker should enter first shoot");

        unseen.fetch_add(1, Ordering::AcqRel);
        tell.send(Told::Hung(1, Box::new(0.5))).unwrap();
        tell.send(Told::Draw(Box::new(failing), look)).unwrap();
        release_tx.send(()).unwrap();

        let first = receive
            .recv_timeout(Duration::from_secs(5))
            .expect("expected initial frame")
            .expect("valid draft should succeed");
        assert_eq!(first.dressed, 0.0);

        let err = receive
            .recv_timeout(Duration::from_secs(5))
            .expect("expected wanted error")
            .unwrap_err();
        assert_eq!(err, "simulated wanted failure");
        let t1 = Instant::now();
        while unseen.load(Ordering::Acquire) != 0 {
            assert!(
                t1.elapsed() < Duration::from_secs(5),
                "unseen counter leaked when wanted() returned Err after Told::Hung"
            );
            std::thread::sleep(Duration::from_millis(1));
        }

        // 3. Subsequent valid draft + Told::Hung proves `unseen` stayed at 0 and
        //    live dressing progress renders still flow cleanly.
        tell.send(Told::Draw(Box::new(dressed), look)).unwrap();
        let resumed = receive
            .recv_timeout(Duration::from_secs(5))
            .expect("expected resumed frame")
            .expect("resumed draft should succeed");
        assert_eq!(resumed.dressed, 0.5);
        assert_eq!(unseen.load(Ordering::Acquire), 0);

        unseen.fetch_add(1, Ordering::AcqRel);
        tell.send(Told::Hung(1, Box::new(0.75))).unwrap();
        let progress = receive
            .recv_timeout(Duration::from_secs(5))
            .expect("expected live dressing progress frame")
            .expect("progress frame should succeed");
        assert!((progress.dressed - 0.75).abs() < 1e-6);
        assert_eq!(unseen.load(Ordering::Acquire), 0);

        tell.send(Told::End).unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn clothes_go_on_and_a_new_colour_shows_at_once() {
        let mut d = PersonDraft::of("Selene").unwrap();
        d.wear = Outfit::of(&["mini skirt", "tank top"]);
        let look = BodyLook {
            width: 120,
            height: 240,
            ..BodyLook::default()
        };
        let w = BodyWorker::start(|| ());
        let wait = |until: &dyn Fn(&BodyPicture) -> bool| {
            let t = Instant::now();
            loop {
                if let Some(p) = w.newest() {
                    let p = p.unwrap();
                    if until(&p) {
                        return p;
                    }
                }
                assert!(t.elapsed().as_secs() < 300, "never came");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        w.ask(&d, &look);
        assert!(wait(&|_| true).dressed < 1.0);
        let on = wait(&|p| p.dressed >= 1.0);
        d.wear.get_mut("tank top").unwrap().dye[0] = Some([0.9, 0.0, 0.02]);
        w.ask(&d, &look);
        let red = wait(&|_| true);
        assert!(red.dressed >= 1.0 && red.rgb != on.rgb);
        let reds = |p: &BodyPicture| {
            p.rgb
                .chunks_exact(3)
                .filter(|c| c[0] > 90 && c[1] < 40)
                .count()
        };
        assert!(reds(&red) > reds(&on) + 100, "{} {}", reds(&red), reds(&on));
    }
}
