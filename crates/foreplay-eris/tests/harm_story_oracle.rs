//! Fast (< 1 s) deterministic E2E oracle for #1031 harm, bleeding, pain, hit-and-run,
//! joint hyperextension, leg-hampered walking, and packed-person size invariants.

use foreplay_eris::inner::Source;
use foreplay_eris::living::{
    World,
    land::PlaceKind,
    life::*,
    player::Do,
    story::What,
    stuff::{Spot, Stuff},
    wounds::{Care, How, Injury, Part, Site, Tissue, Wound},
};

fn place_person_at(w: &mut World, id: Id, place: u32) {
    if w.beings[id as usize].trip.take().is_some() {
        let town = w.beings[id as usize].town as usize;
        // Let the world stay consistent with place occupancy.
        let _ = town;
    } else {
        let old = w.beings[id as usize].at as usize;
        w.land.places[old].here.retain(|&o| o != id);
    }
    let b = &mut w.beings[id as usize];
    b.at = place;
    b.act = Act::Idle;
    b.health = 1.0;
    b.hunger = 0.1;
    b.tired = 0.1;
    if !w.land.places[place as usize].here.contains(&id) {
        w.land.places[place as usize].here.push(id);
    }
}

#[test]
fn h2_bleeding_rates_treatment_blood_spill_and_lethal_hemorrhage() {
    // Concussion, bruises, closed fractures, sprains, and bumps MUST NOT bleed.
    for non_bleeder in [
        Wound::Concussion,
        Wound::BlackEye,
        Wound::Bump,
        Wound::BruisedRibs,
        Wound::BrokenArm,
        Wound::BrokenAnkle,
        Wound::BrokenThigh,
        Wound::SprainedAnkle,
        Wound::ShoulderOut,
        Wound::TwistedKnee,
    ] {
        assert_eq!(
            non_bleeder.bleed_rate(),
            0.0,
            "{non_bleeder:?} must not bleed"
        );
    }

    // Open vascular and internal organ wounds DO have positive bleed rates.
    for bleeder in [
        Wound::TornSpleen,
        Wound::ShotBody,
        Wound::LostArm,
        Wound::ShotLeg,
        Wound::ShotArm,
        Wound::TornLeg,
        Wound::TornArm,
        Wound::TornBack,
        Wound::DeepCut,
        Wound::CrackedSkull,
        Wound::CutHand,
        Wound::CutFoot,
    ] {
        assert!(bleeder.bleed_rate() > 0.0, "{bleeder:?} must bleed");
    }

    // 1. Concussion does NOT lose health over 6 hours.
    {
        let mut w = World::small(11);
        let id = w.join(0, "Alex", 30);
        w.beings[id as usize].health = 0.9;
        let now = w.now;
        w.who_mut(id)
            .injuries
            .push(Injury::new(Wound::Concussion, false, now, 0));
        w.advance(6 * HOUR);
        assert!(w.beings[id as usize].alive);
        assert!(
            w.beings[id as usize].health >= 0.9,
            "concussion must not bleed: {}",
            w.beings[id as usize].health
        );
    }

    // 2. DeepCut bleeds when fresh and untreated, then self-clots rather than killing.
    {
        let mut w = World::small(12);
        let id = w.join(0, "Casey", 30);
        w.beings[id as usize].health = 0.9;
        let now = w.now;
        w.who_mut(id)
            .injuries
            .push(Injury::new(Wound::DeepCut, true, now, 0));
        w.advance(2 * HOUR);
        let after_2h = w.beings[id as usize].health;
        assert!(
            after_2h < 0.89,
            "untreated DeepCut should bleed initially: {after_2h}"
        );
        w.advance(14 * HOUR);
        assert!(w.beings[id as usize].alive, "DeepCut should self-clot");
    }

    // 3. Treated TornSpleen stops bleeding immediately.
    {
        let mut w = World::small(13);
        let id = w.join(0, "Morgan", 30);
        w.beings[id as usize].health = 0.8;
        let mut inj = Injury::new(Wound::TornSpleen, false, w.now, 0);
        inj.care = Care::Treated;
        w.who_mut(id).injuries.push(inj);
        w.advance(10 * HOUR);
        assert!(w.beings[id as usize].alive);
        assert!(
            w.beings[id as usize].health >= 0.8,
            "treated TornSpleen must not bleed: {}",
            w.beings[id as usize].health
        );
    }

    // 4. Untreated TornSpleen & ShotBody spill blood, accelerate in shock, and kill with exact causal EventId.
    for (seed, how, expected_wound) in [
        (14, How::Fall, Wound::TornSpleen),
        (15, How::Shot, Wound::ShotBody),
    ] {
        let mut w = World::small(seed);
        let id = w.join(0, "Taylor", 30);
        let here = w.beings[id as usize].at;
        // Inflict wound via accident (with low direct hit so survival depends on hemorrhage).
        let cause = w.note(What::Accident, id, None, Some(here), 0, how as i64);
        let inj_event = w.note(
            What::Injured,
            id,
            None,
            Some(here),
            cause,
            expected_wound as i64,
        );
        w.beings[id as usize].health = 0.95;
        let now = w.now;
        w.who_mut(id)
            .injuries
            .push(Injury::new(expected_wound, false, now, inj_event));

        w.advance(2 * HOUR);
        assert!(
            w.lies_at(Spot::At(here))
                .iter()
                .any(|p| p.stuff == Stuff::Blood && p.much > 10.0),
            "severe hemorrhage from {expected_wound:?} must spill blood at {here}"
        );

        // Advance up to 12 more hours: must die from untreated hemorrhage with exact cause.
        w.advance(12 * HOUR);
        assert!(
            !w.beings[id as usize].alive,
            "untreated {expected_wound:?} must be lethal"
        );
        let died = w
            .book
            .events
            .iter()
            .rev()
            .find(|e| e.what == What::Died && e.who == id)
            .expect("What::Died recorded");
        assert_eq!(
            died.cause, inj_event,
            "death cause must point to the exact bleeding injury event"
        );
    }
}

#[test]
fn h3_injury_pain_persists_beyond_memory_decay_and_drops_with_treatment() {
    let mut w = World::small(21);
    let id = w.join(0, "Jordan", 30);
    let here = w.beings[id as usize].at;
    let ev = w.note(
        What::Injured,
        id,
        None,
        Some(here),
        0,
        Wound::BrokenArm as i64,
    );
    w.beings[id as usize].health = 0.92;
    let now = w.now;
    w.who_mut(id)
        .injuries
        .push(Injury::new(Wound::BrokenArm, true, now, ev));

    // Advance 2 hours so the 12-minute acute What::Injured memory has completely decayed.
    w.advance(2 * HOUR);
    w.beings[id as usize].health = 0.92;
    assert!(w.beings[id as usize].act != Act::Sleep);
    let f = w.feels(id);
    assert!(
        f.pain >= 0.5,
        "untreated BrokenArm must cause persistent pain >= 0.5 even at high health: {f:?}"
    );

    // Treated injury has noticeably reduced soreness.
    w.who_mut(id).injuries[0].care = Care::Treated;
    let treated = w.feels(id);
    assert!(
        treated.pain < f.pain && treated.pain > 0.2,
        "treated soreness should be lower than untreated: untreated={f:?} treated={treated:?}"
    );

    // Permanent healed scar leaves only a mild chronic ache.
    let stays = w.who(id).injuries[0].stays;
    w.who_mut(id).injuries[0].bad = stays;
    let scar = w.feels(id);
    assert!(
        scar.pain < 0.2,
        "permanent healed scar should only be a mild ache: {scar:?}"
    );
}

#[test]
fn h4_hit_and_run_grudge_witness_police_report_and_rescue() {
    let mut w = World::small(31);
    let driver = w.join(0, "Driver", 30);
    assert_eq!(w.player_id(), Some(driver));

    let park = w.land.in_town(0, PlaceKind::Park).next().unwrap();
    let adults: Vec<Id> = (0..w.beings.len() as Id)
        .filter(|&i| {
            i != driver && w.is_person(i) && w.beings[i as usize].alive && w.who(i).age >= 18
        })
        .take(3)
        .collect();
    let victim = adults[0];
    let witness = adults[1];
    let bystander_3d = adults[2];

    place_person_at(&mut w, victim, park);
    place_person_at(&mut w, witness, park);
    w.who_mut(witness).nature.kind = 0.9; // kind witness helps victim to clinic

    // Keep bystander_3d at a different place so witness_harm proves 3D-proximity bridging.
    let bar = w.land.in_town(0, PlaceKind::Bar).next().unwrap();
    place_person_at(&mut w, bystander_3d, bar);

    // Hit victim at ~12 m/s (~27 mph): severe impact, typically survives with broken bone / low health.
    // Pick deterministic seed on world so victim survives severely hurt.
    w.beings[victim as usize].health = 1.0;
    let cases_before = w.cases.len();
    let incident = w.run_over(victim, 11.5, w.player_id());
    let incident_id = incident.expect("run_over on live victim must return the accident EventId");
    assert_eq!(w.book.events[incident_id as usize].what, What::Accident);

    // 1. Police report & open Case naming driver.
    assert!(
        w.cases.len() > cases_before,
        "severe hit-and-run must open a police case"
    );
    let case = w.cases.last().unwrap();
    assert_eq!(case.who, driver);
    assert!(case.known && case.open);
    assert!(
        w.book
            .events
            .iter()
            .any(|e| e.what == What::ToldPolice && e.other == Some(driver)),
        "hit-and-run must emit What::ToldPolice naming the driver"
    );

    // 2. Witness saw it -> hearsay Source::Saw + shocked face + lowered opinion of driver.
    assert!(
        w.who(witness)
            .hearsay
            .list
            .iter()
            .any(|word| word.source == Source::Saw && word.about == driver),
        "witness at scene must remember seeing driver hit victim"
    );
    let wf = w.feels(witness);
    assert!(
        wf.afraid > 0.3 || wf.surprised > 0.3,
        "witness must visibly react in shock: {wf:?}"
    );
    assert!(
        w.who(witness).likes(driver) < 0.0,
        "witness must think worse of hit-and-run driver"
    );

    // 3. Victim grudge + foes + clinic rescue (if alive).
    if w.beings[victim as usize].alive {
        let tie = w.who(victim).tie(driver).expect("victim remembers driver");
        assert!(tie.like < -0.3, "victim must hold grudge: {tie:?}");
        assert!(tie.foes, "severe hit-and-run must mark driver as foe");
        let b = &w.beings[victim as usize];
        let going_to_clinic = b.act == Act::Heal
            || b.trip
                .as_ref()
                .is_some_and(|t| t.plan.act == Act::Heal);
        if b.health < 0.45 || !w.can_stand(victim) {
            assert!(
                going_to_clinic,
                "severely hurt victim with kind witness must be rescued to clinic"
            );
        }
    }

    // 4. Direct witness_harm helper bridges an external 3D bystander into Eris using the exact
    // incident event (never a trailing What::Helped / What::LeftLying) and never re-triggers help.
    let help_events_before = w
        .book
        .events
        .iter()
        .filter(|e| matches!(e.what, What::Helped | What::LeftLying) && e.cause == incident_id)
        .count();
    w.witness_harm(bystander_3d, victim, w.player_id(), true, Some(incident_id));
    assert!(
        w.who(bystander_3d)
            .hearsay
            .list
            .iter()
            .any(|word| word.source == Source::Saw && word.about == driver && word.event == incident_id),
        "witness_harm must record Source::Saw hearsay for the exact incident event"
    );
    assert!(
        w.who(bystander_3d).likes(driver) < 0.0,
        "witness_harm must register grudge against offender"
    );
    let help_events_after = w
        .book
        .events
        .iter()
        .filter(|e| matches!(e.what, What::Helped | What::LeftLying) && e.cause == incident_id)
        .count();
    assert_eq!(
        help_events_after, help_events_before,
        "witness_harm must not spuriously re-trigger somebody_helps for an already-handled incident"
    );

    // 5. Fallback when cause is None must unwrap What::Helped / What::LeftLying back to incident.
    let bystander_fallback = (0..w.beings.len() as Id)
        .find(|&i| {
            i != driver
                && i != victim
                && i != witness
                && i != bystander_3d
                && w.is_person(i)
                && w.beings[i as usize].alive
                && w.who(i).age >= 18
                && !matches!(w.beings[i as usize].act, Act::Sleep | Act::Jail | Act::Heal)
        })
        .expect("extra awake adult bystander");
    w.witness_harm(bystander_fallback, victim, w.player_id(), true, None);
    let fallback_word = w
        .who(bystander_fallback)
        .hearsay
        .list
        .iter()
        .find(|word| word.source == Source::Saw && word.about == driver)
        .expect("fallback witness_harm must record Source::Saw hearsay");
    assert!(
        !matches!(w.book.events[fallback_word.event as usize].what, What::Helped | What::LeftLying),
        "fallback witness_harm must never record Helped/LeftLying as the harm event"
    );
}

#[test]
fn step5_joint_strain_bands_and_guards() {
    let mut w = World::small(41);
    let id = w.join(0, "Sam", 30);

    // Sub-threshold and non-finite angles are ignored completely.
    for bad_angle in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5, 0.0, 0.14] {
        w.joint_strain(id, Site::Shoulder, bad_angle, None);
    }
    assert!(
        w.who(id).injuries.is_empty(),
        "sub-threshold / non-finite angles must produce no injury"
    );

    // Tier 1 (0.15..=0.45): soft strain / sprain.
    w.joint_strain(id, Site::Foot, 0.25, None);
    assert!(
        w.who(id)
            .injuries
            .iter()
            .any(|i| i.what == Wound::SprainedAnkle),
        "0.25 rad at Foot should sprain ankle: {:?}",
        w.who(id).injuries
    );

    // Tier 2 (0.45..=0.80): joint dislocation / severe twist.
    w.who_mut(id).injuries.clear();
    w.beings[id as usize].health = 1.0;
    w.joint_strain(id, Site::Shoulder, 0.60, None);
    assert!(
        w.who(id)
            .injuries
            .iter()
            .any(|i| i.what == Wound::ShoulderOut && i.is_out()),
        "0.60 rad at Shoulder should dislocate shoulder: {:?}",
        w.who(id).injuries
    );

    w.who_mut(id).injuries.clear();
    w.beings[id as usize].health = 1.0;
    w.joint_strain(id, Site::Knee, 0.60, None);
    assert!(
        w.who(id)
            .injuries
            .iter()
            .any(|i| i.what == Wound::TwistedKnee),
        "0.60 rad at Knee should twist knee: {:?}",
        w.who(id).injuries
    );

    // Tier 3 (> 0.80): fracture.
    w.who_mut(id).injuries.clear();
    w.beings[id as usize].health = 1.0;
    w.joint_strain(id, Site::Shoulder, 0.95, None);
    assert!(
        w.who(id)
            .injuries
            .iter()
            .any(|i| i.what == Wound::BrokenArm && i.what.facts().tissue == Tissue::Bone),
        "0.95 rad at Shoulder should fracture arm: {:?}",
        w.who(id).injuries
    );

    // Child guard: age < 18 is never hurt by joint_strain.
    w.who_mut(id).injuries.clear();
    w.who_mut(id).age = 12;
    w.joint_strain(id, Site::Shoulder, 1.0, None);
    assert!(
        w.who(id).injuries.is_empty(),
        "children under 18 must never be hurt by joint_strain"
    );
}

#[test]
fn step5_leg_hamper_slows_walking_only_and_pack_stays_under_1000_bytes() {
    let trip_secs = |hurt: bool, with_car: bool| {
        let mut w = World::small(51);
        let id = w.join(0, "Walker", 30);
        let start = w.beings[id as usize].at;
        let dest = w
            .land
            .in_town(0, PlaceKind::Park)
            .find(|&p| p != start)
            .unwrap();
        if with_car {
            w.who_mut(id).car = Some(start);
            w.who_mut(id).home = None; // ensures car is used on any trip
        }
        if hurt {
            w.who_mut(id)
                .injuries
                .push(Injury::new(Wound::BrokenAnkle, true, 0, 0));
            assert!(w.who(id).hampered(Part::Leg) > 0.8);
        }
        assert!(w.choose(Do::Go(dest)));
        let t = w.beings[id as usize].trip.as_ref().unwrap();
        (t.mode, t.arrive - t.left)
    };

    let (m_healthy, t_healthy) = trip_secs(false, false);
    let (m_hurt, t_hurt) = trip_secs(true, false);
    assert_eq!((m_healthy, m_hurt), (Mode::Walk, Mode::Walk));
    assert!(
        t_hurt as f32 > t_healthy as f32 * 1.4,
        "leg injury must slow walking: healthy={t_healthy}s hurt={t_hurt}s"
    );

    let (dm_healthy, dt_healthy) = trip_secs(false, true);
    let (dm_hurt, dt_hurt) = trip_secs(true, true);
    assert_eq!((dm_healthy, dm_hurt), (Mode::Drive, Mode::Drive));
    assert_eq!(
        dt_healthy, dt_hurt,
        "leg injury must not slow driving trips"
    );

    // Packed person size stays strictly < 1,000 bytes even after injuries & hit-and-run.
    let mut w = World::small(53);
    let me = w.join(0, "Compact", 30);
    w.joint_strain(me, Site::Shoulder, 0.95, None);
    w.joint_strain(me, Site::Foot, 0.25, None);
    let bytes = w.pack(me).len();
    assert!(
        bytes < 1000,
        "packed person must stay under 1,000 bytes: got {bytes} B"
    );
}
