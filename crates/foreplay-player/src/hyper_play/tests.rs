use super::*;
use crate::hyper::Project;

fn archive() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite")
}

fn level(p: &Project, name: &str) -> PlayState {
    let w = p.instantiate(p.resolve(name).unwrap()).unwrap();
    let state = PlayState::load(&archive(), &w.scene).unwrap();
    assert!(state.hero.bag.slots.is_empty());
    assert!(state.hero.equipped().is_empty());
    assert!(state.hero.xp.is_empty());
    state
}

fn use_at(s: &mut PlayState, i: usize) {
    let here = s.objects[i].pos;
    s.step(
        here,
        PlayInput {
            use_object: true,
            ..Default::default()
        },
    );
}

#[test]
#[ignore = "requires local Hyper mount"]
fn placed_pickups_and_station_commit_on_final_tick() {
    let p = Project::mount(&archive()).unwrap();
    let replay = || {
        let mut s = level(&p, "LI_Crafting");
        let mut logs = vec![];
        let mut bench = None;
        for (i, a) in s.objects.iter().enumerate() {
            match &a.kind {
                Kind::Pickup(id, _) if s.label(id).eq_ignore_ascii_case("wooden log") => {
                    logs.push(i)
                }
                Kind::Bench(tag)
                    if s.book.recipes.values().any(|r| {
                        r.stations.contains(tag)
                            && r.output
                                .id
                                .as_deref()
                                .is_some_and(|id| s.label(id).eq_ignore_ascii_case("wooden plank"))
                    }) =>
                {
                    bench = Some(i)
                }
                _ => {}
            }
        }
        assert_eq!(logs.len(), 2);
        for i in logs {
            use_at(&mut s, i);
            assert!(s.taken(s.objects[i].node));
        }
        let i = bench.unwrap();
        let here = s.objects[i].pos;
        use_at(&mut s, i);
        assert_eq!(s.menu, Menu::Craft(Some(i)));
        let choices = s.choices();
        let index = choices
            .iter()
            .position(|k| {
                s.label(s.book.recipes[k].output.id.as_ref().unwrap())
                    .eq_ignore_ascii_case("wooden plank")
            })
            .unwrap();
        let output = s.book.recipes[&choices[index]].output.id.clone().unwrap();
        assert!(index < 9);
        let start = PlayInput {
            selected: Some((index + 1) as u8),
            ..Default::default()
        };
        let before = s.hero.clone();
        s.step(here, start);
        assert!(s.work.is_some());
        assert_eq!(s.action_view().work, Some((0, 600)));
        s.step(here + Vec3::X * 10., PlayInput::default());
        assert_eq!(s.action_view().work, None);
        assert_eq!(s.hero, before);
        assert!(s.work.is_none());
        use_at(&mut s, i);
        s.step(here, start);
        for _ in 1..600 {
            s.step(here, PlayInput::default());
        }
        assert_eq!(s.hero, before);
        s.step(here, PlayInput::default());
        assert_eq!(s.choices()[s.cursor], choices[index]);
        assert_eq!(s.hero.bag.count(&output), 4);
        assert_eq!(s.hero.xp.values().sum::<f64>(), 7.5);
        // Isolated batch stress uses an explicit six-batch supply. The
        // mounted recipe allows only five. Existing outputs stay intact.
        let key = choices[index].clone();
        let r = &s.book.recipes[&key];
        assert_eq!(r.queue, 5);
        for cost in &r.inputs {
            s.hero
                .bag
                .add_item(
                    cost.id.as_deref().unwrap(),
                    6 * cost.quantity,
                    &s.book.catalog,
                )
                .unwrap();
        }
        s.menu(Menu::Craft(Some(i)));
        let row = s.choices().iter().position(|x| x == &key).unwrap();
        let before = s.hero.clone();
        s.step(
            here,
            PlayInput {
                alternate: true,
                selected: Some(row as u8 + 1),
                ..Default::default()
            },
        );
        assert_eq!(s.work.as_ref().unwrap().batches, 5);
        s = snapshot::roundtrip(&s, "LI_Crafting");
        assert_eq!(s.action_view().work, Some((0, 3000)));
        for _ in 0..2999 {
            s.step(here, PlayInput::default());
        }
        assert_eq!(before, s.hero);
        s.step(here, PlayInput::default());
        assert_eq!(s.choices()[s.cursor], key);
        assert_eq!(s.hero.bag.count(&output), 24);
        assert_eq!(s.hero.xp.values().sum::<f64>(), 45.);
        s.digest()
    };
    assert_eq!(replay(), replay());
}

#[test]
#[ignore = "requires local Hyper mount"]
fn placed_vendor_uses_physical_stock_and_currency() {
    let p = Project::mount(&archive()).unwrap();
    let mut s = level(&p, "LI_Vendors");
    let i = s
        .objects
        .iter()
        .position(|o| matches!(&o.kind, Kind::Pickup(_, 3000)))
        .unwrap();
    let Kind::Pickup(ref id, _) = s.objects[i].kind else {
        unreachable!()
    };
    let currency = id.clone();
    use_at(&mut s, i);
    assert_eq!(s.hero.bag.count(&currency), 3000);
    assert!(s.taken(s.objects[i].node));
    let i = s
        .objects
        .iter()
        .position(|o| matches!(&o.kind, Kind::Shop))
        .unwrap();
    let here = s.objects[i].pos;
    use_at(&mut s, i);
    assert!(s.rows().len() <= 10);
    let item = s.choices()[0].clone();
    let price = s.unit_price(&item, false);
    let count = s.shops[&i].count(&item);
    s.step(
        here,
        PlayInput {
            confirm: true,
            ..Default::default()
        },
    );
    assert_eq!(s.hero.bag.count(&currency), 3000 - price);
    assert_eq!(s.shops[&i].count(&item), count - 1);
    assert_eq!(s.hero.bag.count(&item), 1);
    s.step(
        here,
        PlayInput {
            alternate: true,
            ..Default::default()
        },
    );
    assert_eq!(s.menu, Menu::Market(i, true));
    s.step(
        here,
        PlayInput {
            confirm: true,
            ..Default::default()
        },
    );
    assert_eq!(s.hero.bag.count(&item), 0);
    assert_eq!(s.shops[&i].count(&item), count);
}

#[test]
#[ignore = "requires local Hyper mount"]
fn quest_areas_route_by_tag_and_check_proximity() {
    let p = Project::mount(&archive()).unwrap();
    let mut s = level(&p, "LI_Quests");
    let areas = s
        .objects
        .iter()
        .filter_map(|a| {
            if let Kind::Area(tag) = &a.kind {
                Some((a.pos, tag.clone()))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(areas.len(), 2);
    assert_eq!(
        s.objects
            .iter()
            .filter(|a| matches!(a.kind, Kind::Discover(_)))
            .count(),
        4
    );
    for (pos, id) in areas {
        s.step(pos + Vec3::Y * 100., PlayInput::default());
        assert!(s.hero.progress(&id).is_none());
        s.step(pos, PlayInput::default());
        assert_eq!(s.hero.progress(&id).unwrap().stage, 0);
        let progress = s.hero.clone();
        s.step(pos, PlayInput::default());
        assert_eq!(s.hero, progress);
    }
}

#[test]
#[ignore = "requires local Hyper mount"]
fn authored_survival_rates_and_status_pads() {
    let p = Project::mount(&archive()).unwrap();
    let mut s = level(&p, "LI_Attributes");
    assert_eq!(
        s.objects
            .iter()
            .filter(|o| matches!(o.kind, Kind::Pad(_)))
            .count(),
        43
    );
    assert_eq!(
        s.objects
            .iter()
            .filter(|o| matches!(o.kind, Kind::Pad(Pad::Remove(_))))
            .count(),
        16
    );
    let apply = s
        .objects
        .iter()
        .position(|o| matches!(&o.kind,Kind::Pad(Pad::Activate(t)) if t.ends_with(".Sick")))
        .unwrap();
    let clear = s
        .objects
        .iter()
        .position(|o| matches!(&o.kind,Kind::Pad(Pad::Remove(t)) if t.ends_with(".Sick")))
        .unwrap();
    assert_eq!(s.movement_scale(), 1.);
    use_at(&mut s, apply);
    assert!((s.movement_scale() - 0.9).abs() < 1e-5);
    use_at(&mut s, clear);
    assert_eq!(s.movement_scale(), 1.);
    let oxygen = s
        .objects
        .iter()
        .position(|o| matches!(&o.kind,Kind::Pad(Pad::Consume(t)) if t=="Oxygen"))
        .unwrap();
    let here = s.objects[oxygen].pos;
    for _ in 0..120 {
        s.step(here, PlayInput::default());
    }
    let fraction = |s: &PlayState, k: &str| {
        s.survival_rows()
            .into_iter()
            .find(|(name, _)| name == k)
            .unwrap()
            .1
    };
    assert!((fraction(&s, "Oxygen") - 0.96).abs() < 1e-5);
    let burn = s
        .objects
        .iter()
        .position(|o| matches!(&o.kind,Kind::Pad(Pad::Activate(t)) if t.ends_with(".On Fire")))
        .unwrap();
    use_at(&mut s, burn);
    for _ in 0..239 {
        s.step(here + Vec3::Y * 12., PlayInput::default());
    }
    assert_eq!(fraction(&s, "Health"), 1.);
    s.step(here + Vec3::Y * 12., PlayInput::default());
    assert!((fraction(&s, "Health") - 0.85).abs() < 1e-4);
}

#[test]
#[ignore = "requires local Hyper mount"]
fn authored_storage_preserves_stack_and_loot_is_seeded() {
    let p = Project::mount(&archive()).unwrap();
    let mut s = level(&p, "LI_Storage");
    assert_eq!(s.chests.len(), 11);
    assert_eq!(
        s.chests
            .values()
            .map(|bag| bag.max_slots)
            .collect::<BTreeSet<_>>(),
        [12, 24, 36].into()
    );
    let mut loot = level(&p, "LI_LootChests");
    assert_eq!(loot.chests.len(), 9);
    assert_eq!(loot.chests, level(&p, "LI_LootChests").chests);
    let (&i, _) = loot
        .chests
        .iter()
        .find(|(_, c)| !c.slots.is_empty())
        .unwrap();
    use_at(&mut loot, i);
    assert_eq!(loot.menu, Menu::Storage(i, false));
    assert_eq!(loot.item_icons().len(), loot.rows().len());
    let here = loot.objects[i].pos;
    let first = loot.choices()[0].clone();
    let old = loot.chests[&i].count(&first);
    loot.step(
        here,
        PlayInput {
            selected: Some(1),
            ..Default::default()
        },
    );
    assert!(loot.hero.bag.count(&first) > 0);
    assert_eq!(
        loot.hero.bag.count(&first) + loot.chests[&i].count(&first),
        old
    );
    // Carry the player's actual acquired stack between mounted sublevel fixtures.
    s.hero = loot.hero;
    let before = s.hero.bag.clone();
    // Use the authored empty returns chest, since other stores start stocked.
    let scene = p
        .instantiate(p.resolve("LI_Storage").unwrap())
        .unwrap()
        .scene;
    let i = *s
        .chests
        .keys()
        .find(|&&i| {
            scene.nodes[&s.objects[i].node].properties.get("export_id") == Some(&IrValue::I64(59))
        })
        .unwrap();
    let here = s.objects[i].pos;
    use_at(&mut s, i);
    s.step(
        here,
        PlayInput {
            confirm: true,
            ..Default::default()
        },
    );
    assert!(s.hero.bag.slots.is_empty());
    s.step(
        here,
        PlayInput {
            alternate: true,
            ..Default::default()
        },
    );
    s.step(
        here,
        PlayInput {
            confirm: true,
            ..Default::default()
        },
    );
    assert_eq!(s.hero.bag, before);
    assert!(s.chests[&i].slots.is_empty());
}

#[test]
#[ignore = "requires local Hyper mount"]
fn dialogue_to_delivery_through_real_placements() {
    let p = Project::mount(&archive()).unwrap();
    let mut s = level(&p, "LI_GDS-C");
    // Select the five-stage route via the same quest menu as a live player.
    let (q, _) = s
        .play
        .quests
        .iter()
        .find(|(_, v)| {
            v.stages
                .iter()
                .any(|s| s.objectives.iter().any(|o| o.kind == Task::Deliver))
        })
        .unwrap();
    let q = q.clone();
    let clerk = *s
        .routes
        .iter()
        .find(|(_, links)| links.iter().any(|l| l.quest == q && l.stage == 0))
        .unwrap()
        .0;
    let recipient = *s
        .routes
        .iter()
        .find(|(_, links)| links.iter().any(|l| l.quest == q && l.kind == "deliver"))
        .unwrap()
        .0;
    let timber=s.objects.iter().position(|o|matches!(&o.kind,Kind::Pickup(k,2) if s.label(k).eq_ignore_ascii_case("wooden log"))).unwrap();
    let station = s
        .objects
        .iter()
        .position(|o| matches!(&o.kind, Kind::Bench(_)))
        .unwrap();
    let at = s.objects[clerk].pos;
    s.step(
        at,
        PlayInput {
            quests: true,
            ..Default::default()
        },
    );
    let row = s.choices().iter().position(|id| id == &q).unwrap();
    s.step(
        at,
        PlayInput {
            selected: Some(row as u8 + 1),
            ..Default::default()
        },
    );
    s.step(
        at,
        PlayInput {
            back: true,
            ..Default::default()
        },
    );
    use_at(&mut s, clerk);
    assert_eq!(s.hero.progress(&q).unwrap().stage, 1);
    use_at(&mut s, timber);
    assert_eq!(s.hero.progress(&q).unwrap().stage, 2);
    use_at(&mut s, station);
    let at = s.objects[station].pos;
    let entries = s.choices();
    let row = entries
        .iter()
        .position(|k| {
            s.label(s.book.recipes[k].output.id.as_ref().unwrap())
                .eq_ignore_ascii_case("wooden plank")
        })
        .unwrap();
    assert!(row < 9);
    assert!(s.item_icons()[row + 1].is_some());
    s.step(
        at,
        PlayInput {
            selected: Some(row as u8 + 1),
            ..Default::default()
        },
    );
    for _ in 0..600 {
        s.step(at, PlayInput::default());
    }
    assert_eq!(s.hero.progress(&q).unwrap().stage, 3);
    assert_eq!(s.hero.bag.slots[0].quantity, 4);
    s.step(
        at,
        PlayInput {
            back: true,
            ..Default::default()
        },
    );
    use_at(&mut s, recipient);
    assert_eq!(s.hero.progress(&q).unwrap().stage, 4);
    assert!(s.hero.bag.slots.is_empty());
    use_at(&mut s, clerk);
    assert!(s.hero.completed(&q));
    assert_eq!(s.hero.xp.values().sum::<f64>(), 7.5);
    // The next conversation starts the eligible follow-up quest.
    use_at(&mut s, clerk);
    use_at(&mut s, recipient);
    let chest = s
        .objects
        .iter()
        .position(|o| matches!(o.kind, Kind::Chest))
        .unwrap();
    use_at(&mut s, chest);
    assert_eq!(
        s.play
            .quests
            .keys()
            .filter(|id| s.hero.completed(id))
            .count(),
        2
    );
    assert_eq!(s.hero.xp.values().sum::<f64>(), 107.5);
    let completed = |s: &PlayState| s.play.quests.keys().filter(|q| s.hero.completed(q)).count();
    s.step(
        s.objects[chest].pos,
        PlayInput {
            back: true,
            ..Default::default()
        },
    );
    use_at(&mut s, clerk);
    let markers = s
        .routes
        .iter()
        .filter_map(|(i, routes)| {
            routes
                .iter()
                .any(|r| r.kind == "action" && s.hero.progress(&r.quest).is_some())
                .then_some(*i)
        })
        .collect::<Vec<_>>();
    assert_eq!(markers.len(), 2);
    for i in markers {
        use_at(&mut s, i);
    }
    assert_eq!(completed(&s), 3);
    use_at(&mut s, recipient);
    use foreplay_physics::expedition::Mode;
    s.traversal(Mode::Grounded, Mode::Swimming);
    s.traversal(Mode::Grounded, Mode::Vaulting);
    s.traversal(Mode::Swimming, Mode::Swimming);
    assert_eq!(completed(&s), 3);
    s.traversal(Mode::Grounded, Mode::Swimming);
    assert_eq!(completed(&s), 4);
    use_at(&mut s, recipient);
    let target = &s
        .play
        .quests
        .values()
        .map(|q| &q.stages[0].objectives[0])
        .find(|o| o.kind == Task::Equip)
        .unwrap()
        .target;
    let i = s
        .objects
        .iter()
        .position(|o| matches!(&o.kind, Kind::Pickup(id,_) if s.bindings.tags[id].contains(target)))
        .unwrap();
    use_at(&mut s, i);
    let pos = s.objects[i].pos;
    s.step(
        pos,
        PlayInput {
            inventory: true,
            ..Default::default()
        },
    );
    s.step(
        pos,
        PlayInput {
            selected: Some(1),
            ..Default::default()
        },
    );
    assert_eq!(s.hero.equipped().len(), 1);
    assert_eq!(completed(&s), 5);
    s.step(
        pos,
        PlayInput {
            alternate: true,
            ..Default::default()
        },
    );
    assert_eq!(s.quick_slots()[0].0, 1);
    s = snapshot::roundtrip(&s, "LI_GDS-C");
    s.step(
        pos,
        PlayInput {
            back: true,
            ..Default::default()
        },
    );
    for expected in [0, 1] {
        s.step(
            pos,
            PlayInput {
                selected: Some(1),
                ..Default::default()
            },
        );
        assert_eq!(s.hero.equipped().len(), expected);
        assert_eq!(s.quick_slots().len(), 1);
    }
    assert_eq!(s.hero.xp.values().sum::<f64>(), 307.5);
}

#[test]
#[ignore = "requires local Hyper mount"]
fn one_use_per_quest_actor_and_discovery_chain() {
    let p = Project::mount(&archive()).unwrap();
    // The two vendors in LI_Quests are editor-only. Use real LI_Vendors
    // stock in the shared showcase world and pay with the prior rewards.
    let mut s = level(&p, "showcase");
    let areas = s
        .objects
        .iter()
        .filter_map(|a| {
            if let Kind::Area(tag) = &a.kind {
                Some((a.pos, tag.clone()))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    // The third quest uses purchased goods. It has no automatic area trigger.
    let third = s
        .play
        .quests
        .iter()
        .find(|(_, q)| q.stages[0].objectives.len() == 3)
        .unwrap()
        .0
        .clone();
    let mut sources = areas;
    sources.push((Vec3::ZERO, third.clone()));
    for (pos, id) in sources {
        if id == third {
            s.step(
                pos,
                PlayInput {
                    quests: true,
                    ..Default::default()
                },
            );
            let row = s.choices().iter().position(|v| v == &third).unwrap();
            s.step(
                pos,
                PlayInput {
                    selected: Some(row as u8 + 1),
                    ..Default::default()
                },
            );
            s.step(
                pos,
                PlayInput {
                    back: true,
                    ..Default::default()
                },
            );
            assert!(s.hero.progress(&id).is_some(), "{}", s.status());
        }
        s.step(pos, PlayInput::default());
        let quest_len = s.play.quests[&id].stages.len();
        for stage in 0..quest_len {
            let objectives = s.play.quests[&id].stages[stage]
                .objectives
                .iter()
                .map(|o| (o.target.clone(), o.amount.max(1), o.kind))
                .collect::<Vec<_>>();
            for (tag, count, kind) in objectives {
                if id == third && kind == Task::Collect {
                    for _ in 0..count {
                        let (i, item) = s
                            .shops
                            .iter()
                            .flat_map(|(i, stock)| {
                                stock.slots.iter().map(|v| (*i, v.item_id.clone()))
                            })
                            .filter(|(_, k)| {
                                s.bindings.tags[k].contains(&tag)
                                    && s.play.items[k].sell
                                    && s.book.items[k].trade.contains_key("buy")
                            })
                            .min_by_key(|(_, k)| s.unit_price(k, false))
                            .expect("matching vendor stock");
                        use_at(&mut s, i);
                        let item_pos = s.objects[i].pos;
                        let row = s.choices().iter().position(|v| v == &item).unwrap();
                        for _ in 0..row {
                            s.step(
                                item_pos,
                                PlayInput {
                                    next: true,
                                    ..Default::default()
                                },
                            );
                        }
                        let before = s.shops[&i].count(&item);
                        s.step(
                            item_pos,
                            PlayInput {
                                confirm: true,
                                ..Default::default()
                            },
                        );
                        assert_eq!(s.shops[&i].count(&item), before - 1, "{}", s.status());
                        s.step(
                            item_pos,
                            PlayInput {
                                back: true,
                                ..Default::default()
                            },
                        );
                    }
                } else if kind == Task::Discover {
                    let pos = s
                        .objects
                        .iter()
                        .find_map(|o| {
                            matches!(&o.kind,Kind::Discover(t) if *t==tag).then_some(o.pos)
                        })
                        .unwrap();
                    s.step(pos, PlayInput::default());
                } else {
                    let nodes = s
                        .routes
                        .iter()
                        .filter_map(|(i, r)| {
                            r.iter()
                                .any(|l| l.quest == id && l.tag == tag && l.stage == stage)
                                .then_some(*i)
                        })
                        .collect::<Vec<_>>();
                    assert!(nodes.len() >= count as usize);
                    for i in nodes.into_iter().take(count as usize) {
                        use_at(&mut s, i);
                        if count > 1 {
                            let progress = s.hero.progress(&id).cloned();
                            use_at(&mut s, i);
                            assert_eq!(s.hero.progress(&id), progress.as_ref());
                        }
                        s.step(
                            s.objects[i].pos,
                            PlayInput {
                                back: true,
                                ..Default::default()
                            },
                        );
                    }
                }
            }
        }
        assert!(s.hero.completed(&id));
    }
}

#[test]
#[ignore = "requires local Hyper mount"]
fn experience_pads_apply_once_with_overflow_and_distinct_tracks() {
    let p = Project::mount(&archive()).unwrap();
    let mut s = level(&p, "LI_Levels");
    let drops = s
        .objects
        .iter()
        .enumerate()
        .filter_map(|(i, obj)| {
            if let Kind::Experience(k, v) = &obj.kind
                && !s.practice_target(obj.node)
            {
                Some((i, k.clone(), *v))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(drops.len(), 4);
    for (i, tag, xp) in drops {
        assert_eq!(s.hero.levels[&tag], 1);
        use_at(&mut s, i);
        assert_eq!(s.hero.xp[&tag], xp);
        assert_eq!(s.hero.levels[&tag], if xp >= 225. { 4 } else { 2 });
        assert!(s.taken(s.objects[i].node));
        let before = s.hero.clone();
        s.settle();
        assert_eq!(s.hero, before);
    }
    assert_eq!(s.character_level(), 2);
    assert_eq!(s.earned_points(), [1; 3]);
}

#[test]
#[ignore = "requires local Hyper mount"]
fn remote_pickups_first_grant_wins() {
    let p = Project::mount(&archive()).unwrap();
    for name in ["LI_Crafting", "LI_Levels"] {
        let mut host = level(&p, name);
        let mut guest = level(&p, name);
        let o = host
            .objects
            .iter()
            .find(|o| matches!(o.kind, Kind::Pickup(..) | Kind::Experience(..)))
            .unwrap();
        let pos = o.pos;
        let node = o.node;
        assert_eq!(host.pickup_claim(o.pos), Some(node));
        assert_eq!(host.pickup_claim(Vec3::NAN), None);
        assert_ne!(host.pickup_claim(o.pos + Vec3::Y * 4.), Some(node));
        let unknown = NodeId::new(u32::MAX, 1).unwrap();
        assert!(host.mark_taken(unknown).is_err());
        assert!(guest.award_pickup(unknown).is_err());
        let original = host.hero.clone();
        guest.step(
            pos,
            PlayInput {
                use_object: true,
                confirm: true,
                guest: true,
                ..Default::default()
            },
        );
        assert_eq!(guest.hero, original);
        assert!(!guest.taken(node));
        guest.award_pickup(node).unwrap();
        let paid = guest.hero.clone();
        assert_ne!(paid, original);
        host.mark_taken(node).unwrap();
        for s in [&mut host, &mut guest] {
            s.mark_taken(node).unwrap();
            s.award_pickup(node).unwrap();
            assert_eq!(s.taken_nodes().collect::<Vec<_>>(), vec![node]);
        }
        assert_eq!(host.hero, original);
        assert_eq!(guest.hero, paid);
    }
}

#[test]
#[ignore = "requires local Hyper"]
fn wearable_categories_swap_without_destroying_items() {
    let p = Project::mount(&archive()).unwrap();
    let mut s = level(&p, "LI_GDS-C");
    assert_eq!(s.wearables.len(), 30);
    for category in 0..5 {
        let items = s
            .wearables
            .iter()
            .filter_map(|(k, &i)| (i == category).then_some(k.clone()))
            .collect::<Vec<_>>();
        assert_eq!(items.len(), 6);
        for (i, id) in items.iter().enumerate() {
            s.hero.bag.add_item(id, 1, &s.book.catalog).unwrap();
            s.use_item(id, false).unwrap();
            assert_eq!(s.hero.equipped().len(), usize::from(category) + 1);
            if i > 0 {
                assert_eq!(s.hero.bag.count(&items[i - 1]), 1);
            }
        }
    }
    assert_eq!(s.hero.bag.slots.len(), 25);
    snapshot::roundtrip(&s, "LI_GDS-C");
}

#[test]
#[ignore = "requires mounted Hyper"]
fn fitting_pads_respect_authority_capacity_and_returned_slots() -> Result<(), String> {
    let p = Project::mount(&archive())?;
    let mut s = level(&p, "LI_Equipment");
    let display = s
        .objects
        .iter()
        .enumerate()
        .filter(|(i, _)| s.fitting(*i))
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    assert_eq!(display.len(), 51);
    let i = display[0];
    let feet = s.objects[i].pos;
    let node = s.objects[i].node;
    let alternate = PlayInput {
        alternate: true,
        ..Default::default()
    };
    s.start_cycle_tick(true, None);
    s.step_room(feet, alternate, 0, false);
    s.step_room(
        feet,
        PlayInput {
            guest: true,
            ..alternate
        },
        0,
        true,
    );
    assert!(!s.taken(node));
    assert!(s.hero.equipped().is_empty() && s.hero.bag.slots.is_empty());
    s.start_cycle_tick(false, None);
    let cap = s.hero.bag.max_slots;
    s.hero.bag.max_slots = 0;
    assert!(s.apply_interaction(i, true).is_err());
    assert!(!s.taken(node));
    assert!(s.hero.equipped().is_empty() && s.hero.bag.slots.is_empty());
    s.hero.bag.max_slots = cap;
    let mut count = 0;
    let mut all = vec![];
    for i in display {
        if !s.fitting(i) {
            continue;
        }
        let Kind::Pickup(id, _) = &s.objects[i].kind else {
            unreachable!()
        };
        let id = id.clone();
        if all.contains(&id) {
            continue;
        }
        s.apply_interaction(i, true)?;
        assert!(s.hero.equipped().values().any(|k| *k == id));
        all.push(id);
        count += 1;
    }
    assert_eq!(count, 36);
    for id in all {
        assert_eq!(
            s.hero.bag.count(&id) + u32::from(s.hero.equipped().values().any(|k| *k == id)),
            1
        );
    }
    let _ = snapshot::roundtrip(&s, "LI_Equipment");
    Ok(())
}
