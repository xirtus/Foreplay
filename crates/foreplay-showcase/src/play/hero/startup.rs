//! The player can be fitted without terrain, a renderer or an NPC roster.
//! Start as soon as the launch outfit is known, hand over once at the first
//! game frame, and only then listen for changes to the live wardrobe.
use super::{Character, Gait, Hero, board_mesh, fight, person::PersonBody, rig::Skeleton};
use crate::play::{
    flesh::GameFlesh,
    people::{Clothed, GamePerson, HAIR, PLAYER, shared_motion},
    skin::GameSkin,
    wardrobe,
};
use crate::settings::Clothes;
use foreplay_motion::own::Style;
use std::sync::{Arc, mpsc};
use std::time::Instant;

pub(super) type Changes = (mpsc::Receiver<Clothed>, Arc<()>);

pub(super) struct Fitted {
    pub(super) body: PersonBody,
    pub(super) sk: Skeleton,
    board_model: Option<Arc<crate::mesh::Mesh>>,
    motion: Option<Arc<foreplay_motion::database::Database>>,
    ready_ms: f64,
    outfit_cache: &'static str,
}

pub(crate) struct StartupHero {
    pub(super) body: mpsc::Receiver<Fitted>,
    pub(super) changes: Changes,
}

impl StartupHero {
    pub(crate) fn begin(set: Clothes, with_motion: bool) -> Self {
        Self::start(PLAYER, set, true, with_motion)
    }

    pub(super) fn spawn(name: &'static str, set: Clothes) -> Self {
        Self::start(name, set, false, false)
    }

    fn start(name: &'static str, set: Clothes, initial: bool, with_motion: bool) -> Self {
        let start = Instant::now();
        // A rendezvous keeps the worker from fitting a second, default outfit
        // while the live settings are still being loaded by another thread.
        let (tx, body) = mpsc::sync_channel(0);
        let (put, changes) = mpsc::channel();
        let until = Arc::new(());
        let keep = Arc::downgrade(&until);
        let spawned = std::thread::Builder::new()
            .name("hero-person".into())
            .spawn(move || {
                let wanted = || keep.strong_count() > 0;
                if !wanted() {
                    return;
                }
                let Some((mut body, sk)) =
                    GamePerson::named_in(name, HAIR, |o| wardrobe::painted_in(set, name, o))
                        .and_then(PersonBody::new)
                else {
                    return;
                };
                body.body.wrinkle(1);
                body.body.skin = Some(GameSkin::new(&body.body.person));
                body.body.flesh = Some(GameFlesh::new(&body.body.person));
                let fitting = body.body.fitting();
                // The first outfit hides covered skin. Publishing just the body
                // would expose it while the solver is still hanging the clothes.
                let sewn = !cfg!(test) && wardrobe::sewn();
                let outfit_cache = if sewn && name == PLAYER {
                    let Some((first, source)) =
                        wardrobe::clothes_in(set, name, name, &fitting, &wanted)
                    else {
                        if wanted() {
                            eprintln!("[hero] initial fitting failed");
                        }
                        return;
                    };
                    body.body.change_into(first);
                    source
                } else {
                    "disabled"
                };
                if !wanted() {
                    return;
                }
                // A mounted roster may need a full model import and clip
                // retargeting to resolve the original board. Finish this
                // beside world generation. Live cast changes keep their board.
                let board_model = if initial && crate::play::models::hero_asset().is_some() {
                    board_mesh()
                } else {
                    None
                };
                // Build the same shared, immutable library while the scene is
                // cooking. Live cast changes keep their existing style.
                let motion = with_motion.then(|| shared_motion(&Style::confident()).database());
                let ready_ms = start.elapsed().as_secs_f64() * 1000.0;
                if tx
                    .send(Fitted {
                        body,
                        sk,
                        board_model,
                        motion,
                        ready_ms,
                        outfit_cache,
                    })
                    .is_err()
                    || !sewn
                {
                    return;
                }
                if name == PLAYER {
                    if std::env::var_os("FP_WAIT_MODELS").is_some() {
                        return;
                    }
                    while wardrobe::chosen() == set {
                        if !wanted() {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(200));
                    }
                }
                wardrobe::keep_dressed(
                    &[((), name, name.to_owned(), fitting)],
                    &wanted,
                    |(), c| put.send(c).is_ok(),
                );
            });
        if let Err(e) = spawned {
            eprintln!("[hero] could not start fitting worker: {e}");
        }
        Self {
            body,
            changes: (changes, until),
        }
    }

    pub(crate) fn finish(self, active: impl Fn() -> Result<(), String>) -> Result<Hero, String> {
        let at = Instant::now();
        // Closing a window while the fitting is queued must drop the owner
        // token, not wait for a blocking handoff or start a fallback actor.
        let Fitted {
            body,
            sk,
            board_model,
            motion,
            ready_ms,
            outfit_cache,
        } = loop {
            active()?;
            match self.body.recv_timeout(std::time::Duration::from_millis(25)) {
                Ok(fitted) => break fitted,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    active()?;
                    eprintln!("[hero] startup fitting unavailable, restoring the original hero");
                    return Ok(Hero::andreas());
                }
            }
        };
        active()?;
        let wait_ms = at.elapsed().as_secs_f64() * 1000.0;
        // Construct the animation rig once from the real person's proportions.
        // A temporary procedural SDF body here would never be displayed.
        let mut h = Hero::from_character(
            Arc::new(Character {
                sk,
                mesh: Default::default(),
            }),
            Gait::BRAWLER,
        );
        h.person = Some(body);
        h.anim.fight = fight::Fight::new(&h.ch.sk);
        h.clothes_rx = Some(self.changes);
        h.board_model = board_model;
        if let Some(db) = motion {
            h.anim.learned = super::learned::Learned::new(db.clone(), &h.ch.sk);
            h.learned_db = Some(db);
        }
        eprintln!(
            "{}",
            serde_json::json!({
                "schema": "foreplay.island.hero/1", "ready_ms": ready_ms,
                "wait_ms": wait_ms, "outfit_cache": outfit_cache,
            })
        );
        Ok(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_hero_binds_cached_motion_to_the_requested_rig_or_the_surviving_actor() {
        let db = shared_motion(&Style::confident()).database();
        for success in [true, false] {
            let mut h = Hero::from_character(
                Arc::new(Character {
                    sk: Skeleton::new(super::super::rig::Proportions::andreas()),
                    mesh: Default::default(),
                }),
                Gait::BRAWLER,
            );
            let (send_fit, fit) = mpsc::channel();
            let (send_motion, motion) = mpsc::channel();
            h.person_rx = Some(fit);
            h.learned_rx = Some(motion);
            send_motion.send(db.clone()).unwrap();
            // No sleeps. The database is available before the first draw
            // while the body is still held by the fitting worker.
            h.move_in();
            assert!(h.anim.learned.is_none() && h.learned_db.is_none());
            if success {
                let job = StartupHero::begin(Clothes::Dark, false);
                send_fit.send(job.body.recv().unwrap()).unwrap();
            }
            drop(send_fit);
            h.move_in();
            assert_eq!(h.person.is_some(), success);
            assert!(h.person_rx.is_none() && h.learned_rx.is_none());
            assert!(h.anim.learned.is_some());
            assert!(Arc::ptr_eq(h.learned_db.as_ref().unwrap(), &db));
        }
    }

    #[test]
    fn startup_hero_releases_a_queued_fitting_when_the_window_closes() {
        let (tx, body) = mpsc::sync_channel(0);
        let (put, changes) = mpsc::channel();
        let until = Arc::new(());
        let keep = Arc::downgrade(&until);
        let job = StartupHero {
            body,
            changes: (changes, until),
        };
        let open = std::cell::Cell::new(true);
        let result = job.finish(|| {
            if open.replace(false) {
                Ok(())
            } else {
                Err("closed".into())
            }
        });
        assert_eq!(result.unwrap_err(), "closed");
        assert!(keep.upgrade().is_none());
        drop((tx, put));
    }

    #[test]
    fn startup_hero_uses_the_requested_palette_and_fitted_skeleton() {
        let player = StartupHero::begin(Clothes::Dark, false)
            .finish(|| Ok(()))
            .unwrap();
        let body = &player.person.as_ref().expect("fitted player").body;
        assert!(body.skin.is_some() && body.flesh.is_some());
        assert!((player.ch.sk.prop.height - body.person.height_m).abs() < 1e-3);
        assert_eq!(player.ch.triangle_count(), 0, "unused SDF mesh");
        assert!(player.person_rx.is_none());
        assert!(player.learned_db.is_none() && player.anim.learned.is_none());

        // Unit tests skip the solver. The native player check covers the
        // fitted outfit. Its painted base must use the launch palette, too.
        let mut expected = body.person.outfit;
        wardrobe::painted_in(Clothes::Dark, PLAYER, &mut expected);
        assert_eq!(body.person.outfit.top, expected.top);
        wardrobe::painted_in(Clothes::Colorful, PLAYER, &mut expected);
        assert_ne!(body.person.outfit.top, expected.top);
    }
}
