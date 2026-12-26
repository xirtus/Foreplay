use foreplay_eris::inner::{Source, Twist, Word};
use foreplay_eris::living::life::{DAY, Id, Trade};
use foreplay_eris::living::story::{EventId, What, dollars};
use foreplay_eris::living::talk::{
    InterruptIntent, LineContext, TalkBeat, TalkSession, TopicContext, TopicRing, overhear,
    pick_topic, prosody_for, realize_line, register_between, warp_text_for_state,
};
use foreplay_eris::living::voice::{ClaimSource, MemeId, OutletId, Register, SpeechAct, VoiceId};
use foreplay_eris::living::World;

fn grown_world() -> World {
    let mut w = World::small(7);
    w.advance(25 * DAY);
    w
}

fn people_ids(w: &World) -> Vec<Id> {
    (0..w.beings.len() as Id)
        .filter(|&id| w.is_person(id) && w.beings[id as usize].alive)
        .collect()
}

fn real_event(w: &World) -> EventId {
    w.book
        .events
        .numbered()
        .rev()
        .find(|&(_, e)| e.what != What::Nothing && e.what.weight() >= 1.5 && e.place.is_some())
        .map(|(id, _)| id)
        .expect("25-day world should contain real notable events")
}

fn assert_traceable(w: &World, src: ClaimSource) {
    match src {
        ClaimSource::Event(id) => {
            assert!(id != 0, "Event(0) is invalid");
            assert_ne!(
                w.book.events[id as usize].what,
                What::Nothing,
                "Event({id}) missing from chronicle"
            );
        }
        ClaimSource::Hearsay { event, .. } => {
            assert!(event != 0, "Hearsay event 0 is invalid");
            assert_ne!(
                w.book.events[event as usize].what,
                What::Nothing,
                "Hearsay({event}) missing from chronicle"
            );
        }
        ClaimSource::MarketPrice { town, price_cents } => {
            assert!(
                (town as usize) < w.markets.len(),
                "MarketPrice town {town} out of bounds"
            );
            assert_eq!(
                price_cents,
                w.food_price(town),
                "MarketPrice cents mismatch for town {town}"
            );
        }
        ClaimSource::BadHour { place, hour_bin } => {
            assert!((place as usize) < w.land.places.len());
            assert!(hour_bin < 8);
        }
        ClaimSource::PlaceState(place) => {
            assert!((place as usize) < w.land.places.len());
        }
        ClaimSource::Meme(_) | ClaimSource::AmbientState => {}
    }
}

#[test]
fn topic_ring_is_compact_copy_and_dedups() {
    assert!(std::mem::size_of::<TopicRing>() <= 28);
    let mut ring = TopicRing::new();
    for tag in 1..=6 {
        ring.push(tag);
    }
    let copy = ring;
    assert_eq!(copy.len(), 6);
    assert!(copy.contains(1));
    assert!(copy.contains(6));
    ring.push(7);
    assert!(!ring.contains(1));
    assert!(ring.contains(7));
}

#[test]
fn all_18_acts_by_6_registers_emit_grounded_non_empty_lines() {
    let w = grown_world();
    let ppl = people_ids(&w);
    let speaker = ppl[0];
    let listener = ppl[1];
    let about = ppl[2];
    let event = real_event(&w);
    let place = w.book.events[event as usize].place.unwrap();
    let town = w.beings[speaker as usize].town;
    let meme = MemeId(42);
    let outlet = OutletId(3);
    let food_cents = w.food_price(town);
    let ctx = LineContext {
        bad_hour: Some((place, 6)),
        meme_text: Some("rent keeps climbing faster than coffee"),
        outlet_name: Some("Oakridge Wire"),
        recent_event_text: None,
    };

    let acts: [(SpeechAct, ClaimSource); 18] = [
        (
            SpeechAct::Gossip {
                event,
                twisted: false,
            },
            ClaimSource::Hearsay {
                event,
                passed: 1,
                twisted: false,
            },
        ),
        (
            SpeechAct::WarnPlaceHour { place, hour_bin: 6 },
            ClaimSource::BadHour { place, hour_bin: 6 },
        ),
        (SpeechAct::AskLoan, ClaimSource::AmbientState),
        (SpeechAct::PayBack, ClaimSource::AmbientState),
        (
            SpeechAct::Accuse { about, event },
            ClaimSource::Event(event),
        ),
        (SpeechAct::Deflect, ClaimSource::AmbientState),
        (
            SpeechAct::ComplainPrice { town },
            ClaimSource::MarketPrice {
                town,
                price_cents: food_cents,
            },
        ),
        (
            SpeechAct::PraisePlace { place },
            ClaimSource::PlaceState(place),
        ),
        (SpeechAct::Flirt, ClaimSource::AmbientState),
        (SpeechAct::BreakUp, ClaimSource::AmbientState),
        (SpeechAct::Apologize, ClaimSource::AmbientState),
        (
            SpeechAct::CallOutDanger { place },
            ClaimSource::PlaceState(place),
        ),
        (
            SpeechAct::MemeQuote { meme, ironic: true },
            ClaimSource::Meme(meme),
        ),
        (SpeechAct::SharePost { meme }, ClaimSource::Meme(meme)),
        (
            SpeechAct::NewsHeadline { meme, outlet },
            ClaimSource::Meme(meme),
        ),
        (SpeechAct::SmallTalk, ClaimSource::AmbientState),
        (
            SpeechAct::AskAboutEvent { event },
            ClaimSource::Event(event),
        ),
        (SpeechAct::ReactMood, ClaimSource::AmbientState),
    ];

    let mut samples = Vec::new();
    let expected_place = w.land.places[place as usize].name.as_str();
    let expected_price = dollars(food_cents);
    let expected_about = w.name(about);
    let mut cell_count = 0usize;

    for (ai, &(act, source)) in acts.iter().enumerate() {
        assert_traceable(&w, source);
        for (ri, &reg) in Register::ALL.iter().enumerate() {
            let seed = 1000 + (ai as u64) * 31 + (ri as u64) * 7;
            let line = realize_line(&w, speaker, Some(listener), act, reg, source, &ctx, seed);
            assert!(!line.text.trim().is_empty(), "empty line for {act:?} x {reg:?}");
            assert_eq!(line.voice, VoiceId::for_being(7, speaker));
            assert_eq!(line.source, source);
            assert!(line.duration_s >= 0.45 && line.duration_s.is_finite());
            match act {
                SpeechAct::WarnPlaceHour { .. }
                | SpeechAct::PraisePlace { .. }
                | SpeechAct::CallOutDanger { .. } => {
                    assert!(
                        line.text.contains(expected_place),
                        "missing place '{expected_place}' in '{}'",
                        line.text
                    );
                }
                SpeechAct::ComplainPrice { .. } => {
                    assert!(
                        line.text.contains(&expected_price),
                        "missing price '{expected_price}' in '{}'",
                        line.text
                    );
                }
                SpeechAct::Accuse { .. } => {
                    assert!(
                        line.text.contains(&expected_about),
                        "missing accused '{expected_about}' in '{}'",
                        line.text
                    );
                }
                SpeechAct::MemeQuote { .. } | SpeechAct::SharePost { .. } => {
                    assert!(
                        line.text.contains("rent keeps climbing"),
                        "missing meme text in '{}'",
                        line.text
                    );
                }
                SpeechAct::NewsHeadline { .. } => {
                    assert!(
                        line.text.contains("Oakridge Wire"),
                        "missing outlet in '{}'",
                        line.text
                    );
                }
                _ => {}
            }
            if ri == 0 && matches!(ai, 0 | 1 | 6 | 12 | 14) {
                samples.push(format!("{reg:?}: {}", line.text));
            }
            cell_count += 1;
        }
    }

    assert_eq!(cell_count, 108);
    // Also check twisted gossip explicitly attributes the misblamed actor.
    let mut wt = grown_world();
    let wt_now = f64::from(wt.now);
    wt.who_mut(speaker).hearsay.learn(Word {
        event,
        about,
        worth: -0.7,
        source: Source::Told(listener),
        passed: 2,
        when: wt_now,
    });
    let twisted = realize_line(
        &wt,
        speaker,
        Some(listener),
        SpeechAct::Gossip {
            event,
            twisted: true,
        },
        Register::CloseFriend,
        ClaimSource::Hearsay {
            event,
            passed: 2,
            twisted: true,
        },
        &ctx,
        777,
    );
    let real_ev = wt.book.events[event as usize];
    let real_actor = real_ev.what.judged(real_ev.who, real_ev.other).map_or(real_ev.who, |(a, _)| a);
    if about != real_actor {
        assert!(
            twisted.text.contains(&wt.name(about)),
            "twisted gossip should name blamed actor in '{}'",
            twisted.text
        );
    }
    println!("matrix_cells={cell_count}");
    for s in samples {
        println!("SAMPLE {s}");
    }
}

#[test]
fn three_hundred_exchanges_have_low_repeats_and_100pct_traceability() {
    let w = grown_world();
    let ppl = people_ids(&w);
    assert!(ppl.len() >= 10);
    let town = w.beings[ppl[0] as usize].town;
    let place = w.beings[ppl[0] as usize].at;
    let ev = real_event(&w);
    let ev_text = w.say(ev);
    let ctx = TopicContext {
        bad_hour: Some((place, 7)),
        meme: Some((MemeId(9), "nobody trusts the Tuesday soup", false)),
        outlet: Some((OutletId(1), "Milltown FM")),
        recent_event: Some((ev, &ev_text)),
        place: Some(place),
    };
    let line_ctx = ctx.as_line_context();
    let mut ring = TopicRing::new();
    let mut prev_text = String::new();
    let mut repeats = 0usize;
    let mut traceable = 0usize;
    let total = 360usize;

    for i in 0..total {
        let a = ppl[i % ppl.len()];
        let b = ppl[(i * 7 + 3) % ppl.len()];
        let (a, b) = if a == b {
            (a, ppl[(i + 1) % ppl.len()])
        } else {
            (a, b)
        };
        let seed = 50_000 + (i as u64) * 97;
        let (act, src, _) = pick_topic(&w, a, b, &ctx, &mut ring, seed);
        assert_traceable(&w, src);
        traceable += 1;

        let reg = register_between(&w, a, b);
        let line = realize_line(&w, a, Some(b), act, reg, src, &line_ctx, seed ^ 0xCAFE);
        if i > 0 && line.text == prev_text {
            repeats += 1;
        }
        prev_text = line.text;
        let _ = town;
    }

    let repeat_pct = (repeats as f64 / total as f64) * 100.0;
    let trace_pct = (traceable as f64 / total as f64) * 100.0;
    println!("exchanges={total} repeats={repeats} repeat_pct={repeat_pct:.2}% trace_pct={trace_pct:.1}%");
    assert!(repeat_pct < 1.0, "repeat rate {repeat_pct:.2}% >= 1.0%");
    assert_eq!(traceable, total);
}

#[test]
fn registers_prosody_and_text_warping_reflect_real_state() {
    let mut w = grown_world();
    let ppl = people_ids(&w);
    let a = ppl[0];
    let b = ppl[1];

    // Close friend tie.
    {
        let t = w.who_mut(a).tie_mut(b);
        t.like = 0.85;
        t.trust = 0.80;
        t.known = 0.90;
        t.friends = true;
        t.foes = false;
        t.sore = 0;
        t.irked = 0.0;
    }
    assert_eq!(register_between(&w, a, b), Register::CloseFriend);

    // Rival tie.
    {
        let t = w.who_mut(a).tie_mut(b);
        t.like = -0.7;
        t.foes = true;
        t.friends = false;
    }
    assert_eq!(register_between(&w, a, b), Register::Rival);

    // Authority when listening to an officer (not close friend).
    if let Some(&officer) = ppl.iter().find(|&&id| {
        w.who(id)
            .job
            .is_some_and(|j| w.jobs[j as usize].trade == Trade::Officer)
    }) {
        if officer != a {
            w.who_mut(a).ties.retain(|t| t.who != officer);
            assert_eq!(register_between(&w, a, officer), Register::Authority);
        }
    }

    // Distrustful tie.
    {
        let t = w.who_mut(a).tie_mut(b);
        t.like = 0.0;
        t.trust = 0.1;
        t.known = 0.6;
        t.foes = false;
        t.friends = false;
    }
    assert_eq!(register_between(&w, a, b), Register::Distrustful);

    // Stranger (no tie, not officer/boss/mayor).
    let non_auth = ppl
        .iter()
        .copied()
        .find(|&id| {
            id != a
                && id != b
                && !w
                    .who(id)
                    .job
                    .is_some_and(|j| w.jobs[j as usize].trade == Trade::Officer)
                && w.mayors
                    .get(w.beings[id as usize].town as usize)
                    .and_then(|m| m.as_ref())
                    .is_none_or(|m| m.who != id)
                && w.who(a)
                    .job
                    .and_then(|j| w.jobs.get(j as usize))
                    .and_then(|j| w.firm(j.place))
                    .is_none_or(|f| f.boss != Some(id))
        })
        .expect("found ordinary resident");
    w.who_mut(a).ties.retain(|t| t.who != non_auth);
    assert_eq!(register_between(&w, a, non_auth), Register::Stranger);

    // Prosody: calm baseline vs drunk, tired, afraid.
    w.who_mut(a).drunk = 0.0;
    w.who_mut(a).strain.0 = 0.0;
    w.who_mut(a).memories.list.clear();
    w.who_mut(a).memories.marks.clear();
    w.who_mut(a).hearsay.list.clear();
    w.beings[a as usize].tired = 0.0;
    w.beings[a as usize].health = 1.0;
    let calm = prosody_for(&w, a, Register::Neutral, 99);

    w.who_mut(a).drunk = 0.85;
    let drunk = prosody_for(&w, a, Register::Neutral, 99);
    assert!(
        drunk.slurry > calm.slurry,
        "drunk slurry {} <= calm {}",
        drunk.slurry,
        calm.slurry
    );

    w.who_mut(a).drunk = 0.0;
    w.beings[a as usize].tired = 0.90;
    let tired = prosody_for(&w, a, Register::Neutral, 99);
    assert!(
        tired.pace < calm.pace,
        "tired pace {} >= calm {}",
        tired.pace,
        calm.pace
    );

    w.beings[a as usize].tired = 0.0;
    // Inject a very fresh frightening event witnessed by `a`.
    let place = w.beings[a as usize].at;
    let scare_ev = w.note(What::Mugged, b, Some(a), Some(place), 0, 1200);
    assert!(w.feels(a).afraid > 0.2, "expected fresh Mugged event to cause fear");
    let _ = scare_ev;
    let afraid = prosody_for(&w, a, Register::Neutral, 99);
    assert!(
        afraid.pace > calm.pace,
        "afraid pace {} <= calm {}",
        afraid.pace,
        calm.pace
    );

    let plain = "I am going to tell you something before dark.";
    let sober = warp_text_for_state(plain, 0.0, 0.0, 0.0, 0.0, 7);
    assert_eq!(sober, plain);
    let warped_drunk = warp_text_for_state(plain, 0.8, 0.0, 0.0, 0.7, 7);
    assert_ne!(warped_drunk, plain);
    assert!(warped_drunk.contains("gonna") || warped_drunk.contains("somethin'") || warped_drunk.contains("..."));
    let warped_tired = warp_text_for_state(plain, 0.0, 0.85, 0.0, 0.2, 7);
    assert!(warped_tired.ends_with("..."));
    let warped_afraid = warp_text_for_state(plain, 0.0, 0.0, 0.8, 0.0, 7);
    assert!(warped_afraid.contains('—'));
}

#[test]
fn talk_session_turns_interrupts_and_eavesdropping_twists() {
    let w = grown_world();
    let ppl = people_ids(&w);
    let a = ppl[0];
    let b = ppl[1];
    let listener = ppl[2];
    let ev = real_event(&w);
    let ctx = LineContext::default();

    let mut session = TalkSession::new(
        &w,
        a,
        b,
        SpeechAct::Gossip {
            event: ev,
            twisted: false,
        },
        ClaimSource::Event(ev),
        Some(w.say(ev)),
        1234,
    );
    assert!((3..=6).contains(&session.beat_count()));
    assert_eq!(session.current_beat(), Some(TalkBeat::Hook));

    let choices = session.player_interrupt_choices();
    assert_eq!(choices.len(), 5);
    assert!(choices.iter().any(|c| c.intent == InterruptIntent::AskDetails));
    assert!(choices.iter().any(|c| c.intent == InterruptIntent::Doubt));
    assert!(choices.iter().any(|c| c.intent == InterruptIntent::Agree));
    assert!(choices.iter().any(|c| c.intent == InterruptIntent::ChangeSubject));
    assert!(choices.iter().any(|c| c.intent == InterruptIntent::Leave));

    let mut speakers = Vec::new();
    let mut delivered_line = None;
    while !session.is_done() {
        let beat = session.current_beat();
        let line = session.next_line(&w, &ctx, 555).expect("line emitted");
        let (gs, gl) = session.lounge_turn();
        assert_eq!(gs, line.speaker);
        assert_ne!(gs, gl);
        speakers.push(line.speaker);
        if beat == Some(TalkBeat::Deliver) {
            delivered_line = Some(line);
        }
    }
    assert!(speakers.contains(&a) && speakers.contains(&b), "both parties should speak: {speakers:?}");
    assert!(session.next_line(&w, &ctx, 556).is_none());

    // Leave interrupt closes immediately.
    let mut s2 = TalkSession::new(&w, a, b, SpeechAct::SmallTalk, ClaimSource::AmbientState, None, 9);
    s2.apply_interrupt(InterruptIntent::Leave);
    assert!(s2.is_done());

    // Eavesdropping distance bands.
    let spoken = delivered_line.expect("Deliver beat produced an event-backed line");
    let max_hear = 12.0;

    let close = overhear(&w, listener, &spoken, 3.0, max_hear, 11).expect("close overhear");
    assert_eq!(close.twist, Twist::None);
    assert_eq!(close.event, ev);
    assert_eq!(close.word.source, Source::Told(spoken.speaker));
    assert!(close.clarity >= 0.55);

    let mut saw_twist = false;
    let mut saw_blame = false;
    let mut saw_size = false;
    for seed in 0..32u64 {
        let marg = overhear(&w, listener, &spoken, 9.5, max_hear, seed).expect("marginal overhear");
        assert_ne!(marg.twist, Twist::None);
        assert!(marg.clarity <= 0.45);
        saw_twist = true;
        match marg.twist {
            Twist::Blame => {
                let blamed = marg.blamed.expect("Blame twist names someone");
                assert!(w.is_person(blamed) && w.beings[blamed as usize].alive);
                assert_ne!(blamed, listener);
                assert_ne!(blamed, spoken.speaker);
                saw_blame = true;
            }
            Twist::Size => saw_size = true,
            Twist::None => unreachable!(),
        }
    }
    assert!(saw_twist && saw_blame && saw_size, "expected both Blame and Size twists across seeds");

    assert!(overhear(&w, listener, &spoken, 12.1, max_hear, 11).is_none());

    // Non-event-backed line yields None when overheard.
    let ambient = realize_line(
        &w,
        a,
        Some(b),
        SpeechAct::SmallTalk,
        Register::Neutral,
        ClaimSource::AmbientState,
        &ctx,
        12,
    );
    assert!(overhear(&w, listener, &ambient, 2.0, max_hear, 11).is_none());
}
