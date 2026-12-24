// SPDX-License-Identifier: MPL-2.0
use super::*;
#[test]
#[ignore = "requires local Moore archive"]
fn mounted_both_variants() {
    for file in ["story.json", "story-mh.json"] {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/moores-rpg/gameplay");
        let spec = StoryProfile::from_bytes(&std::fs::read(dir.join(file)).unwrap()).unwrap();
        assert_eq!(spec.sites.len(), 83);
        let mut trees = BTreeMap::new();
        for site in &spec.sites {
            if let Binding::Fruit(tree) = site.binding {
                *trees.entry(tree).or_insert(0) += 1;
            }
        }
        assert_eq!(trees.values().copied().collect::<Vec<_>>(), [15; 5]);
        exercise(spec);
    }
}
fn exercise(spec: StoryProfile) {
    use Event::*;
    let site = |binding| spec.sites.iter().find(|s| s.binding == binding).unwrap().id;
    let actor = |n| site(Binding::Speaker(n));
    let waypoint = |n| site(Binding::Place(n));
    let visit = |n| Enter {
        place: waypoint(n),
        companion: None,
    };
    let fruit = spec
        .sites
        .iter()
        .find(|s| matches!(s.binding, Binding::Fruit(_)))
        .unwrap()
        .id;
    let loose = site(Binding::Loose(true));
    let mut empty = Story::new(spec.clone(), 0, 0, 0.).unwrap();
    let before = empty.state.clone();
    assert!(empty.apply(Take(fruit)).is_err());
    assert_eq!(before, empty.state);
    assert!(Story::new(spec.clone(), 49, 2, 100.).is_err());
    let mut trained = Story::new(spec.clone(), 25, 1, 100.).unwrap();
    assert_eq!(
        trained.apply(Take(fruit)),
        Ok(Outcome::Received {
            units: 2,
            credited: false
        })
    );
    let mut run = Story::new(spec.clone(), 50, 2, 100.).unwrap();
    assert!(run.apply(visit(5)).is_err());
    run.apply(Talk(actor(4))).unwrap();
    assert!(run.apply(Reply(12)).is_err());
    run.apply(Wait(6)).unwrap();
    run.apply(Reply(13)).unwrap();
    assert_eq!(run.phase(2), Some(Phase::Offered));
    for e in [Talk(actor(4)), Wait(6), Reply(12), visit(5)] {
        run.apply(e).unwrap();
    }
    assert_eq!(
        run.apply(Take(fruit)),
        Ok(Outcome::Received {
            units: 3,
            credited: true
        })
    );
    assert_eq!(run.phase(2), Some(Phase::Collect));
    assert!(run.apply(Take(fruit)).is_err());
    let mut rollback = run.clone();
    let finish = [Take(loose), Talk(actor(4)), Wait(3), Reply(15)];
    for e in finish {
        run.apply(e).unwrap();
        rollback.apply(e).unwrap();
    }
    assert_eq!(run.state, rollback.state);
    assert_eq!(run.wallet().xp, 200);
    assert!(run.apply(Reply(15)).is_err());
    assert!(run.apply(Talk(actor(4))).is_err());
    assert_eq!(run.remaining(loose), Some(u64::MAX));
    run.apply(Wait(3596)).unwrap();
    assert_eq!(run.remaining(fruit), Some(1));
    run.apply(Wait(1)).unwrap();
    assert_eq!(
        run.apply(Take(fruit)),
        Ok(Outcome::Received {
            units: 3,
            credited: false
        })
    );
    for e in [Talk(actor(2)), Wait(6), Reply(9)] {
        run.apply(e).unwrap();
    }
    assert_eq!(run.marker(), Some(6));
    assert_eq!(run.conversation().unwrap().step, 57);
    assert!(run.apply(visit(4)).is_err());
    for e in [Wait(3), visit(4), Talk(actor(3)), Wait(6), Reply(30)] {
        run.apply(e).unwrap();
    }
    assert!(run.follower().is_none());
    for e in [Talk(actor(3)), Wait(6), Reply(31)] {
        run.apply(e).unwrap();
    }
    assert_eq!(run.follower(), Some(3));
    assert!(run.apply(visit(3)).is_err());
    assert!(
        run.apply(Enter {
            place: waypoint(3),
            companion: Some(actor(4))
        })
        .is_err()
    );
    for e in [
        Enter {
            place: waypoint(3),
            companion: Some(actor(3)),
        },
        Talk(actor(2)),
        Wait(4),
    ] {
        run.apply(e).unwrap();
    }
    assert!(run.apply(Reply(11)).is_err());
    run.apply(Wait(1)).unwrap();
    run.apply(Reply(11)).unwrap();
    assert_eq!(run.phase(3), Some(Phase::Finished));
    assert_eq!((run.wallet().xp, run.wallet().gold), (500, 20));
    assert_eq!((run.follower(), run.marker()), (None, None));
    assert!(run.apply(Reply(11)).is_err());
    assert_eq!(run.wallet().gold, 20);
}

const DEMO: &[u8] = include_bytes!("../../examples/orchard/profile.json");
#[test]
fn original_fixture_and_replay() {
    use Event::*;
    let demo = StoryProfile::from_bytes(DEMO).unwrap();
    let mut s = Story::new(demo.clone(), 4, 1, 2.).unwrap();
    let mut r = s.clone();
    let events = [
        Talk(10),
        Wait(1),
        Reply(1),
        Enter {
            place: 20,
            companion: None,
        },
        Take(30),
        Take(31),
        Take(32),
        Talk(10),
        Wait(1),
        Reply(3),
    ];
    for e in events {
        s.apply(e).unwrap();
    }
    for e in serde_json::from_slice::<Vec<Event>>(&serde_json::to_vec(&events).unwrap()).unwrap() {
        r.apply(e).unwrap();
    }
    assert_eq!(s.state, r.state);
    assert_eq!((s.fruit(), s.wallet().xp, s.wallet().gold), (5, 15, 4));
    assert!(s.apply(Reply(3)).is_err());
    assert_eq!(s.state, r.state);
    for e in [
        Talk(11),
        Wait(2),
        Reply(4),
        Wait(1),
        Enter {
            place: 21,
            companion: None,
        },
        Talk(12),
        Wait(1),
        Reply(5),
        Enter {
            place: 22,
            companion: Some(12),
        },
        Talk(11),
        Wait(1),
        Reply(7),
    ] {
        s.apply(e).unwrap();
    }
    assert_eq!((s.wallet().xp, s.wallet().gold), (45, 12));
}

#[test]
fn reject_unreachable_or_ambiguous_profiles() {
    let spec = StoryProfile::from_bytes(DEMO).unwrap();
    let reject = |mutate: fn(&mut StoryProfile)| {
        let mut p = spec.clone();
        mutate(&mut p);
        assert!(Story::new(p, 99, 0, 12.).is_err());
    };
    reject(|s| s.regrow = 0);
    reject(|s| s.weight = f64::NAN);
    reject(|s| s.sites[0].id = s.sites[1].id);
    reject(|s| s.routes[0].turn_in.choices[0].act = Choice::Leave);
    reject(|s| s.routes[1].offer.choices[0].followup = Some(2));
    reject(|s| s.routes[1].invite = None);
    reject(|s| s.routes[1].visit = 99);
    reject(|s| s.tiers[0].quantity = 1);
    assert!(StoryProfile::from_bytes(&vec![0; 128 * 1024 + 1]).is_err());
}
