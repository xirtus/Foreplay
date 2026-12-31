use super::*;

fn all() -> [(Skill, Score); 6] {
    let band = tunes::plaza_waltz();
    [
        (Skill::Piano, tunes::fur_elise()),
        (Skill::Guitar, tunes::romance()),
        (Skill::Drums, tunes::groove(8)),
        (Skill::Piano, band.piano),
        (Skill::Guitar, band.guitar),
        (Skill::Drums, band.drums),
    ]
    .map(|(skill, tune)| (skill, tune.later(1.0)))
}

#[test]
fn a_midi_file_brings_the_same_notes_back() {
    for (skill, tune) in all() {
        let back = Score::from_midi(&tune.to_midi(3), &[3]).unwrap();
        assert_eq!(back.notes.len(), tune.notes.len(), "{skill:?}");
        assert!((back.beat - tune.beat).abs() < 1e-4);
        for a in &tune.notes {
            let same = |b: &&Note| (a.at - b.at).abs() < 0.002 && (a.long - b.long).abs() < 0.003 && (a.key, a.hand) == (b.key, b.hand);
            assert!(back.notes.iter().any(|b| same(&b)), "{skill:?} {a:?}");
        }
        assert_eq!(back.pedal.len(), tune.pedal.len());
    }
    assert!(Score::from_midi(b"MThd", &[]).is_err());
    assert!(Score::from_midi(b"not music at all", &[]).is_err());
}

/// How far the hand that should be there is off, for every note.
#[test]
fn every_note_is_played_where_and_when_it_sounds() {
    let mut failed = false;
    for height in [1.58, 1.72, 1.88] {
        for (skill, tune) in all() {
            let mut one = Musician::plain(skill, &tune, height);
            let mut now = Played::default();
            let mut worst = (0.0f32, 0.0, 0);
            for n in &tune.notes {
                one.at(n.at, &mut now);
                let off = match &one.part {
                    Part::Piano(k) => {
                        assert!(now.keys[usize::from(n.key - 21)] > 0.95 * Piano::DIP, "key {} is up at {}", n.key, n.at);
                        let black = if Piano::is_black(n.key) { Piano::RAISED } else { 0.0 };
                        let (x, y) = (Piano::across(n.key), k.piano.top + black - Piano::DIP);
                        let tips = one.fingertips(usize::from(n.hand.unwrap()), &now);
                        tips.iter().map(|p| Vec3::new(((p.x - x).abs() - 0.0025).max(0.0), p.y - y, 0.0).length()).fold(f32::MAX, f32::min)
                    }
                    Part::Guitar(f, at, _) => {
                        let (_, turn) = now.guitar.unwrap();
                        let p = f.placed.iter().find(|p| p.note == *n).unwrap_or_else(|| panic!("{n:?} is not played"));
                        assert_eq!(Guitar::OPEN[p.string] + p.fret, n.key);
                        if p.finger == 0 || p.barre {
                            0.0
                        } else {
                            let to = at + turn * Guitar::spot(p.string, p.fret);
                            one.fingertips(0, &now)[p.finger].distance(to)
                        }
                    }
                    Part::Drums(d) => match Drum::of(n.key) {
                        Some(Drum::Kick) => (1.0 - now.pedals[1]) * 0.05,
                        Some(drum) => {
                            let p = d.kit.piece(drum);
                            let near = |s: &Stick| {
                                let v = s.tip - p.at;
                                let dome = if drum.is_cymbal() { 0.075 * p.radius } else { 0.0 };
                                let out = v.reject_from_normalized(p.up).length() - p.radius;
                                let up = v.dot(p.up);
                                (up - dome).max(-up).max(0.0).max(out)
                            };
                            now.sticks.iter().flatten().map(near).fold(f32::MAX, f32::min)
                        }
                        None => 0.0,
                    },
                };
                if off > 0.006 && std::env::var_os("MUSIC").is_some() {
                    println!("  {:.2} key {} {:?} off {off:.4}", n.at, n.key, n.hand);
                }
                if off > worst.0 {
                    worst = (off, n.at, n.key);
                }
            }
            println!("{skill:?} {height}: worst {:.4} m at {:.2} s, key {}", worst.0, worst.1, worst.2);
            // A small hand can't quite hold the widest grip on the guitar.
            failed |= worst.0 >= if skill == Skill::Guitar { 0.012 } else { 0.006 };
        }
    }
    assert!(!failed);
}

/// Hands go where they are sent, and nothing jumps or races.
#[test]
fn nothing_jumps() {
    let mut failed = false;
    for (skill, tune) in all() {
        let mut one = Musician::plain(skill, &tune, 1.72);
        let (mut now, dt) = (Played::default(), 1.0 / 240.0);
        let names = one.one.build.sk.names.clone();
        let mut last: Option<(Vec<Vec3>, Vec<Quat>, [[Vec3; 5]; 2])> = None;
        let mut worst = [(0.0f32, 0.0f32, String::new()), (0.0, 0.0, String::new()), (0.0, 0.0, String::new()), (0.0, 0.0, String::new())];
        for i in 0..(tune.seconds() / dt) as usize {
            let t = i as f32 * dt;
            one.at(t, &mut now);
            let tips = [0, 1].map(|h| one.fingertips(h, &now));
            let mut most = |k: usize, v: f32, n: &str| {
                if v > worst[k].0 {
                    worst[k] = (v, t, n.into());
                }
            };
            for h in 0..2 {
                let (at, turn) = one.wrist(h, &now);
                most(0, at.distance(now.hands[h].wrist), ["left", "right"][h]);
                most(3, turn.angle_between(now.hands[h].turn), ["left", "right"][h]);
            }
            if let Some((pos, rot, was)) = &last {
                for (j, n) in names.iter().enumerate() {
                    most(1, pos[j].distance(now.body.pos[j]) / dt, n);
                    most(2, rot[j].angle_between(now.body.rot[j]) / dt, n);
                }
                for h in 0..2 {
                    for f in 0..5 {
                        most(1, 0.5 * was[h][f].distance(tips[h][f]) / dt, &format!("tip {f} of {h}"));
                    }
                }
            }
            last = Some((now.body.pos.clone(), now.body.rot.clone(), tips));
        }
        println!("{skill:?}: wrist off {:.3?}, fastest {:.2?} m/s, {:.1?} rad/s, hand turned off {:.2?}", worst[0], worst[1], worst[2], worst[3]);
        failed |= worst[0].0 > 0.006;
        let fast = if skill == Skill::Drums { [9.0, 45.0] } else { [4.0, 12.0] };
        failed |= worst[1].0 > fast[0] || worst[2].0 > fast[1];
    }
    assert!(!failed);
}

#[test]
fn hands_do_what_players_do() {
    // C major up five notes: one finger each.
    let scale: Vec<Note> = [60, 62, 64, 65, 67].iter().enumerate().map(|(i, k)| Note { at: 1.0 + 0.25 * i as f32, long: 0.24, key: *k, force: 0.5, hand: Some(1) }).collect();
    let one = Musician::plain(Skill::Piano, &Score::new(scale, 0.5), 1.72);
    let fingers: Vec<String> = one.fingering().into_iter().map(|f| f.1).collect();
    assert_eq!(fingers, ["60: right 1", "62: right 2", "64: right 3", "65: right 4", "67: right 5"]);
    // The right hand has the hat, the left the snare on two and four.
    let beat = Musician::plain(Skill::Drums, &tunes::groove(1), 1.72).fingering();
    let hats = beat.iter().filter(|b| b.1.starts_with("Hat")).count();
    let right = beat.iter().filter(|b| b.1 == "Hat: right").count();
    assert!(right + 1 >= hats, "{beat:?}");
    assert!(beat.iter().filter(|b| b.1 == "Snare: left").count() >= 4, "{beat:?}");
    // The romance goes up the first string, over open ones.
    let romance = Musician::plain(Skill::Guitar, &tunes::romance(), 1.72).fingering();
    assert!(romance.iter().take(12).filter(|n| n.1.starts_with("71:")).all(|n| n.1.contains("string 1 fret 7")), "{:?}", &romance[..12]);
}

#[test]
fn the_band_and_the_dancers_share_a_clock() {
    let tune = tunes::groove(8).later(1.0);
    let clock = tune.clock(4);
    // The loud snare is on two and four of every bar but the fills.
    let on = |t: f32| tune.notes.iter().any(|n| n.key == 38 && (n.at - t).abs() < 0.02);
    for beat in [1.0, 3.0] {
        assert!(on(clock.seconds(0, beat) as f32) && on(clock.seconds(4, beat) as f32), "beat {beat}");
    }
}

#[test]
fn the_waltz_keeps_together() {
    let band = tunes::plaza_waltz();
    let long = [&band.piano, &band.guitar, &band.drums].map(Score::seconds);
    assert!(long.iter().all(|s| (80.0..86.0).contains(s)), "{long:?}");
    // The bass, the bass drum and whoever dances have the same one.
    for bar in 0..40 {
        let one = band.beat.seconds(bar, 0.0) as f32;
        for (part, low) in [(&band.guitar, 52), (&band.drums, 36)] {
            assert!(part.notes.iter().any(|n| (n.at - one).abs() < 0.002 && n.key <= low), "bar {bar}");
        }
    }
}

/// The upper arms start and stop softly: no twitch from one picture to the next.
#[test]
fn elbows_do_not_twitch() {
    let mut worst = (0.0f32, String::new());
    for (skill, tune) in all().into_iter().filter(|a| a.0 != Skill::Drums) {
        for height in [1.62, 1.72, 1.8] {
            let mut one = Musician::plain(skill, &tune, height);
            let (mut now, dt) = (Played::default(), 1.0 / 120.0);
            let shoulders = [0, 1].map(|h| one.one.joints.arms[h][1]);
            let mut past: Vec<[Vec3; 2]> = vec![];
            for i in 0..(tune.seconds() / dt) as usize {
                one.at(i as f32 * dt, &mut now);
                past.push(shoulders.map(|j| now.body.pos[j]));
                if let [.., a, b, c] = past[..] {
                    for h in 0..2 {
                        let jerk = (c[h] + a[h] - 2.0 * b[h]).length() / dt;
                        if jerk > worst.0 {
                            worst = (jerk, format!("{skill:?} {height} m, hand {h} at {:.2} s", i as f32 * dt));
                        }
                    }
                }
            }
        }
    }
    println!("{worst:?}");
    assert!(worst.0 < 0.25, "{worst:?}");
}

#[test]
fn musician_gives_softly_and_is_idempotent_at_same_t() {
    let tune = tunes::groove(4).later(1.0);
    let mut live = Musician::plain(Skill::Drums, &tune, 1.72);
    let mut stiff = Musician::plain(Skill::Drums, &tune, 1.72);
    if let Some(g) = &mut stiff.give {
        g.much = 0.0;
    }
    let chest = live.one.joints.trunk[3];
    let head = live.one.joints.neck[2];
    let (mut pl, mut ps) = (Played::default(), Played::default());
    let mut peak = [0.0f32; 2];
    let dt = 1.0 / 60.0;
    for i in 0..240 {
        let t = 1.0 + i as f32 * dt;
        live.at(t, &mut pl);
        stiff.at(t, &mut ps);
        peak[0] = peak[0].max(pl.body.rot[chest].angle_between(ps.body.rot[chest]).to_degrees());
        peak[1] = peak[1].max(pl.body.rot[head].angle_between(ps.body.rot[head]).to_degrees());
    }
    assert!(peak[0] > 0.01 && peak[1] > 0.01, "expected soft waist/neck give in Musician::Drums: {peak:?}");
    assert!(peak[0] < 4.0 && peak[1] < 6.0, "give too large in Musician::Drums: {peak:?}");

    // Idempotent repeat at the exact same timestamp.
    let t_same = 1.0 + 240.0 * dt;
    let (mut a, mut b) = (Played::default(), Played::default());
    live.at(t_same, &mut a);
    live.at(t_same, &mut b);
    assert_eq!(a.body.pos, b.body.pos);
    assert_eq!(a.body.rot, b.body.rot);

    // NaN / seek resets cleanly with finite outputs.
    live.at(f32::NAN, &mut a);
    assert!(live.prev.is_none());
    assert!(a.body.pos.iter().all(|v| v.is_finite()));
    live.at(1.25, &mut a);
    assert!(a.body.rot.iter().all(|q| q.is_finite()));
}
