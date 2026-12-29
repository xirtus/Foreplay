//! The player can be fitted without terrain, a renderer or an NPC roster.
//! Start as soon as the launch outfit is known, hand over once at the first
//! game frame, and only then listen for changes to the live wardrobe.
use super::{Character, Gait, Hero, board_mesh, fight, person::PersonBody, rig::Skeleton};
use crate::play::{
    flesh::GameFlesh,
    people::{Clothed, GamePerson, HAIR, PLAYER},
    skin::GameSkin,
    wardrobe,
};
use crate::settings::Clothes;
use std::sync::{Arc, mpsc};
use std::time::Instant;

pub(super) type Changes = (mpsc::Receiver<Clothed>, Arc<()>);

pub(super) struct Fitted {
    pub(super) body: PersonBody,
    pub(super) sk: Skeleton,
    ready_ms: f64,
    outfit_cache: &'static str,
}

pub(crate) struct StartupHero {
    pub(super) body: mpsc::Receiver<Fitted>,
    pub(super) changes: Changes,
}

impl StartupHero {
    pub(crate) fn begin(set: Clothes) -> Self {
        Self::spawn(PLAYER, set)
    }

    pub(super) fn spawn(name: &'static str, set: Clothes) -> Self {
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
                let ready_ms = start.elapsed().as_secs_f64() * 1000.0;
                if tx
                    .send(Fitted {
                        body,
                        sk,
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

    pub(crate) fn finish(self) -> Hero {
        let at = Instant::now();
        let Ok(Fitted {
            body,
            sk,
            ready_ms,
            outfit_cache,
        }) = self.body.recv()
        else {
            eprintln!("[hero] startup fitting unavailable, restoring the original hero");
            return Hero::andreas();
        };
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
        // Preserve the imported board used by a mounted character roster.
        if crate::play::models::hero_asset().is_some() {
            h.board_model = board_mesh();
        }
        eprintln!(
            "{}",
            serde_json::json!({
                "schema": "foreplay.island.hero/1", "ready_ms": ready_ms,
                "wait_ms": wait_ms, "outfit_cache": outfit_cache,
            })
        );
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_hero_uses_the_requested_palette_and_fitted_skeleton() {
        let player = StartupHero::begin(Clothes::Dark).finish();
        let body = &player.person.as_ref().expect("fitted player").body;
        assert!(body.skin.is_some() && body.flesh.is_some());
        assert!((player.ch.sk.prop.height - body.person.height_m).abs() < 1e-3);
        assert_eq!(player.ch.triangle_count(), 0, "unused SDF mesh");
        assert!(player.person_rx.is_none());

        // Unit tests skip the solver. The native player check covers the
        // fitted outfit. Its painted base must use the launch palette, too.
        let mut expected = body.person.outfit;
        wardrobe::painted_in(Clothes::Dark, PLAYER, &mut expected);
        assert_eq!(body.person.outfit.top, expected.top);
        wardrobe::painted_in(Clothes::Colorful, PLAYER, &mut expected);
        assert_ne!(body.person.outfit.top, expected.top);
    }
}
