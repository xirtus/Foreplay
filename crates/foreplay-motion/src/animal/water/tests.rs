use super::*;

const SPINE: [f32; 8] = [0.30, 0.42, 0.53, 0.63, 0.73, 0.82, 0.90, 0.955];
const DT: f32 = 1.0 / 240.0;

struct Swum {
    /// Speed, beats a second, swing, phase: at every step.
    log: Vec<[f32; 4]>,
}

fn swim(way: &Way, long: f32, from: f32, want: f32, hurry: bool, seconds: f32) -> Swum {
    let (mut b, mut u) = (Beat::default(), from);
    let log = (0..(seconds / DT) as usize)
        .map(|_| {
            u = b.step(way, long, DT, u, want, hurry);
            [u, b.rate, b.swing, b.phase]
        })
        .collect();
    Swum { log }
}

impl Swum {
    fn mean(&self, k: usize, from: f32) -> f32 {
        let l = &self.log[(from / DT) as usize..];
        l.iter().map(|x| x[k]).sum::<f32>() / l.len() as f32
    }
}

/// A steady pace settles at the rate, the swing and the Strouhal number that
/// were measured.
#[test]
fn steady_swimming_is_as_measured() {
    // kind, length, speed, beats a second, swing, how far off they may be
    for (name, way, long, u, rate, swing, off) in [
        ("bottlenose", BOTTLENOSE, 2.6, 5.2, 2.31, 0.20, 0.10),
        ("orca", ORCA, 5.0, 6.0, 1.63, 0.20, 0.10),
        ("white shark", WHITE_SHARK, 3.5, 0.94, 0.42, 0.19, 0.10),
        ("blacktip", REEF_SHARK, 1.6, 1.2, 0.82, 0.24, 0.12),
        ("leopard shark", LEOPARD_SHARK, 1.2, 1.2, 1.13, 0.20, 0.10),
        ("blue whale", BLUE_WHALE, 22.4, 2.2, 0.18, 0.20, 0.10),
        ("orca at sea", ORCA, 5.6, 1.4, 0.43, 0.20, 0.10),
        ("sperm whale", SPERM_WHALE, 11.5, 1.6, 0.20, 0.20, 0.10),
        ("humpback", HUMPBACK, 11.1, 2.61, 0.25, 0.237, 0.10),
        ("whale shark", WHALE_SHARK, 7.0, 1.0, 0.14, 0.22, 0.10),
        ("trout", TROUT, 0.25, 0.5, 3.48, 0.156, 0.10),
        ("yellowfin", TUNA, 0.53, 1.0, 3.18, 0.18, 0.10),
        ("eel", EEL, 0.208, 0.285, 3.11, 0.139, 0.10),
        ("sunfish", SUNFISH, 1.2, 0.6, 0.45, 0.26, 0.15),
        ("plaice", HALIBUT, 0.221, 0.25, 3.5, 0.115, 0.10),
        ("plaice, fast", HALIBUT, 0.221, 0.54, 4.7, 0.115, 0.10),
        ("surfperch, tail", ROWER, 0.28, 0.7, 3.49, 0.18, 0.10),
    ] {
        // At a steady pace: no kick and glide.
        let way = Way {
            glides: false,
            loose: None,
            ..way
        };
        let s = swim(&way, long, u, u, false, 60.0);
        let (v, f, a) = (s.mean(0, 30.0), s.mean(1, 30.0), s.mean(2, 30.0));
        println!(
            "{name}: {v:.2} m/s, {f:.2} beats/s, swing {a:.3} L, Strouhal {:.2}",
            f * a * long / v
        );
        assert!((v / u - 1.0).abs() < 0.08, "{name} {v} m/s");
        assert!((f / rate - 1.0).abs() < off, "{name} {f} beats a second");
        assert!((a / swing - 1.0).abs() < off, "{name} swing {a}");
        let st = f * a * long / v;
        assert!((0.17..0.40).contains(&st), "{name} Strouhal {st}");
    }
}

/// Tanaka's dolphin: 2.1 m, from 5.0 to 8.7 m/s in five strokes and 0.7 s, 3.7
/// beats a second, all of it on the way down.
#[test]
fn a_dolphin_sprints_as_filmed() {
    let s = swim(&BOTTLENOSE, 2.1, 5.0, 9.3, true, 2.5);
    let at = |t: f32| s.log[(t / DT) as usize][0];
    // The film starts with the tail already beating.
    let first = 0.25;
    let gained = at(first + 0.72) - at(first);
    let rate = s.log[(first / DT) as usize..((first + 0.72) / DT) as usize]
        .iter()
        .map(|x| x[1])
        .sum::<f32>()
        / (0.72 / DT);
    println!(
        "from {:.1} up by {gained:.1} m/s, {rate:.1} beats/s, then {:.1} m/s",
        at(first),
        s.mean(0, 2.0)
    );
    assert!((2.4..4.8).contains(&gained), "{gained}");
    assert!((3.2..4.9).contains(&rate), "{rate}");
    let (mut down, mut up) = ((0.0, 0.0), (0.0, 0.0));
    for w in s.log[(first / DT) as usize..((first + 0.72) / DT) as usize].windows(2) {
        let a = (w[1][0] - w[0][0]) / DT;
        let side = if (w[1][3] * TAU).cos() < 0.0 {
            &mut down
        } else {
            &mut up
        };
        *side = (side.0 + a, side.1 + 1.0);
    }
    let (down, up) = (down.0 / down.1, up.0 / up.1);
    println!("{down:.1} m/s2 on the way down, {up:.1} on the way up");
    assert!((6.0..11.0).contains(&down) && (-2.5..2.5).contains(&up));
}

/// Surfperch and bird wrasse go by their breast fins alone and hold the tail
/// still, until they have to hurry.
#[test]
fn rowers_keep_the_tail_for_haste() {
    for (name, way, long, u, strokes) in [
        ("surfperch", ROWER, 0.28, 0.28, 1.57),
        ("bird wrasse", WRASSE, 0.15, 0.22, 2.9),
        ("bird wrasse", WRASSE, 0.15, 0.50, 3.9),
    ] {
        let (mut b, mut v, mut n) = (Beat::default(), u, 0.0);
        for k in 0..(20.0 / DT) as usize {
            let was = b.stroke;
            v = b.step(&way, long, DT, v, u, false);
            if k as f32 * DT >= 10.0 && b.stroke < was {
                n += 0.1;
            }
        }
        println!("{name}: {v:.2} m/s, {n:.1} strokes a second");
        assert!((v / u - 1.0).abs() < 0.10, "{name} {v} m/s");
        assert!((n / strokes - 1.0f32).abs() < 0.10, "{name} {n} strokes");
        assert!(b.swing < 0.01 && b.rows > 0.95, "{name} beats its tail");
        for _ in 0..(1.0 / DT) as usize {
            v = b.step(&way, long, DT, v, 8.0 * long, true);
        }
        assert!(b.swing > 0.15 && b.rows < 0.01, "{name} rows in haste");
        assert!(v > 5.0 * long, "{name} {v} m/s in a second");
    }
}

/// How far the line from the flank to the flukes bends from the line from the
/// snout to the flank, as that film's marks do, over one hard beat.
#[test]
fn it_throws_its_back_into_a_sprint() {
    let rest: Vec<Vec3> = SPINE.iter().map(|x| Vec3::Z * (0.30 - x) * 2.1).collect();
    let bent = |swing: f32, hard: f32| {
        let mut most = (0.0f32, 0.0f32);
        for k in 0..100 {
            let b = Beat {
                phase: k as f32 / 100.0,
                rate: 3.7,
                swing,
                hard,
                ..Beat::default()
            };
            let j = b.spine(
                &BOTTLENOSE,
                2.1,
                7.0,
                &SPINE,
                &rest,
                Quat::IDENTITY,
                Vec3::ZERO,
            );
            let snout = j[0].1 + j[0].0 * Vec3::Z * 0.30 * 2.1;
            let flank = j[1].1;
            let fluke = j[7].1;
            let (a, c) = (snout - flank, flank - fluke);
            let angle = (a.y.atan2(a.z) - c.y.atan2(c.z)).to_degrees();
            most = (most.0.min(angle), most.1.max(angle));
        }
        most
    };
    let (easy, hard) = (bent(0.20, 0.0), bent(BOTTLENOSE.swing[1], 1.0));
    println!("at ease {easy:.0?} degrees, in a sprint {hard:.0?}");
    assert!((-60.0..-44.0).contains(&hard.0), "towards its belly");
    assert!((22.0..38.0).contains(&hard.1), "towards its back");
    assert!(hard.1 - hard.0 > 1.8 * (easy.1 - easy.0));
}

/// A white shark goes for a seal: up to 2.5 beats a second and over 6 m/s
/// within the 7 to 16 s that were recorded.
#[test]
fn a_white_shark_rushes() {
    let s = swim(&WHITE_SHARK, 3.8, 1.0, 6.5, true, 12.0);
    let when = s.log.iter().position(|x| x[0] > 6.0).map(|k| k as f32 * DT);
    let most = s.log.iter().map(|x| x[1]).fold(0.0, f32::max);
    println!("6 m/s after {when:?} s, at most {most:.2} beats/s");
    assert!(when.is_some_and(|t| (1.5..10.0).contains(&t)));
    assert!((2.0..3.1).contains(&most));
}

/// Kicks, then glides, and keeps its pace on the whole.
#[test]
fn a_dolphin_kicks_and_glides() {
    let s = swim(&BOTTLENOSE, 2.6, 2.0, 2.0, false, 60.0);
    let still = s.log.iter().filter(|x| x[2] < 0.03).count() as f32 / s.log.len() as f32;
    println!(
        "{:.2} m/s, gliding {:.0} % of the time",
        s.mean(0, 10.0),
        still * 100.0
    );
    assert!((0.25..0.85).contains(&still));
    assert!((s.mean(0, 10.0) / 2.0 - 1.0).abs() < 0.12);
}

/// What was measured on the film: one kick swings the tail over a quarter of a
/// length against the way it goes, tips the chest 10 degrees up and 12 down,
/// lifts and drops the trunk by 0.06 of a length, and is over in under two
/// seconds. Then it glides for longer than it kicked.
#[test]
fn a_dolphin_at_ease_moves_as_filmed() {
    let long = 2.6;
    let rest: Vec<Vec3> = SPINE.iter().map(|x| Vec3::Z * (0.30 - x) * long).collect();
    let (mut b, mut u) = (Beat::default(), 1.7);
    let (mut chest, mut heave, mut tail) = ([0.0f32; 2], [0.0f32; 2], [0.0f32; 2]);
    let (mut kicks, mut glides, mut fast) = (0.0, 0.0, [9.0f32, 0.0]);
    for k in 0..(60.0 / DT) as usize {
        u = b.step(&BOTTLENOSE, long, DT, u, 1.7, false);
        if (k as f32) * DT < 10.0 {
            continue;
        }
        let j = b.spine(
            &BOTTLENOSE,
            long,
            u,
            &SPINE,
            &rest,
            Quat::IDENTITY,
            Vec3::ZERO,
        );
        let ahead = j[0].0 * Vec3::Z;
        let both = |w: &mut [f32; 2], x: f32| *w = [w[0].min(x), w[1].max(x)];
        both(&mut chest, ahead.y.asin().to_degrees());
        both(&mut heave, j[0].1.y / long);
        both(&mut tail, b.off(&BOTTLENOSE, 1.0));
        fast = [fast[0].min(u), fast[1].max(u)];
        if b.swing > 0.05 {
            kicks += DT
        } else {
            glides += DT
        }
    }
    println!(
        "chest {chest:.0?} degrees, trunk {heave:.3?} L, tail {tail:.3?} L, {kicks:.0} s of kicks and {glides:.0} of gliding, {fast:.2?} m/s"
    );
    assert!((-15.0..-8.0).contains(&chest[0]) && (7.0..14.0).contains(&chest[1]));
    assert!((0.04..0.08).contains(&(heave[1] - heave[0])));
    assert!((0.27..0.46).contains(&(tail[1] - tail[0])));
    assert!(glides > kicks * 0.8);
}

/// Places on its midline, a sixteenth apart, and what the tracing measured on
/// them: how the chest points up, how the tail does, and how far the end of
/// the tail is off the line of the chest, in lengths.
fn traced(j: &[(Quat, Vec3)], long: f32) -> [f32; 3] {
    let p: Vec<Vec3> = (0..16)
        .map(|i| {
            let x = i as f32 / 15.0;
            let k = (1..SPINE.len()).rfind(|k| x > SPINE[*k]).unwrap_or(0);
            j[k].1 + j[k].0 * Vec3::Z * (SPINE[k] - x) * long
        })
        .collect();
    let up = |a: usize, b: usize| (p[a] - p[b]).y.atan2((p[a] - p[b]).z);
    let (chest, tail) = (up(2, 7), up(9, 14));
    let mid = p[2..8].iter().sum::<Vec3>() / 6.0;
    let off = (p[15] - mid).dot(Vec3::new(0.0, chest.cos(), -chest.sin())) / long;
    [chest.to_degrees(), tail.to_degrees(), off]
}

/// One kick and the glide after it, against the film: how far the chest points
/// up and down, how far the body bends to its back and its belly, how far the
/// tail goes up and down off the line of the chest, and that it then hangs
/// slack for a while.
#[test]
fn a_kick_is_the_one_on_film() {
    let long = 2.6;
    let rest: Vec<Vec3> = SPINE.iter().map(|x| Vec3::Z * (0.30 - x) * long).collect();
    let (mut b, mut u) = (Beat::default(), 1.7);
    let mut seen = [[f32::MAX, f32::MIN]; 3];
    let mut slack = 0.0f32;
    for k in 0..(40.0 / DT) as usize {
        u = b.step(&BOTTLENOSE, long, DT, u, 1.7, false);
        if (k as f32) * DT < 6.0 {
            continue;
        }
        let j = b.spine(
            &BOTTLENOSE,
            long,
            u,
            &SPINE,
            &rest,
            Quat::IDENTITY,
            Vec3::ZERO,
        );
        let [chest, tail, off] = traced(&j, long);
        for (s, v) in seen.iter_mut().zip([chest, tail - chest, off]) {
            *s = [s[0].min(v), s[1].max(v)];
        }
        if b.swing < 0.02 {
            slack = slack.min(off);
        }
    }
    println!("{seen:.2?}, slack {slack:.2}");
    let film = [[-12.0, 10.0, 3.0], [-25.0, 42.0, 4.0], [-0.32, 0.18, 0.04]];
    for (s, [low, high, near]) in seen.iter().zip(film) {
        assert!((s[0] - low).abs() < near, "{} on film {low}", s[0]);
        assert!((s[1] - high).abs() < near, "{} on film {high}", s[1]);
    }
    assert!((slack + 0.17).abs() < 0.06, "{slack} on film -0.17");
}

/// Nothing jumps from one frame to the next, whatever is asked, and no joint
/// bends further than a spine does.
#[test]
fn it_never_jumps() {
    for (way, long) in [
        (BOTTLENOSE, 2.6),
        (WHITE_SHARK, 4.6),
        (LEOPARD_SHARK, 1.35),
        (BLUE_WHALE, 24.0),
        (REEF_SHARK, 1.6),
        (TROUT, 0.4),
        (SARDINE, 0.2),
        (TUNA, 1.3),
        (MARLIN, 2.4),
        (EEL, 1.3),
        (ROWER, 0.25),
        (WRASSE, 0.45),
        (BASS, 0.45),
        (PUFFER, 0.3),
        (SUNFISH, 1.9),
        (HALIBUT, 0.67),
        (ANGLERFISH, 0.16),
    ] {
        let rest: Vec<Vec3> = SPINE.iter().map(|x| Vec3::Z * (0.30 - x) * long).collect();
        // A fish's tail goes through a quarter of a beat in one frame of a game.
        let dt = if way.quick > 5.0 { DT } else { 1.0 / 60.0 };
        let (mut b, mut u) = (Beat::default(), 0.0);
        let mut was: Option<Vec<(Quat, Vec3)>> = None;
        for k in 0..60 * 60 {
            let part = k / 400;
            let want = [0.6, 3.5, 0.0, 1.0, 2.5, 0.3][part % 6] * long.min(4.0);
            u = b.step(&way, long, dt, u, want, part % 2 == 1);
            b.bend(
                &way,
                long,
                dt,
                u,
                [0.0, 1.5, -3.0][part % 3],
                [0.5, 0.0][part % 2],
            );
            let now = b.spine(&way, long, u, &SPINE, &rest, Quat::IDENTITY, Vec3::ZERO);
            for w in now.windows(2) {
                let bend = w[0].0.angle_between(w[1].0);
                // An eel is let go further than the rest.
                assert!(
                    bend < 1.05_f32.max(0.33 * way.supple),
                    "{long} m: {bend} at one joint"
                );
            }
            if let Some(was) = &was {
                for (a, c) in was.iter().zip(&now) {
                    assert!(
                        a.0.angle_between(c.0) < 0.50 && a.1.distance(c.1) < 0.10 * long,
                        "{long} m: a jump at {k}, {} {}",
                        a.0.angle_between(c.0),
                        a.1.distance(c.1) / long
                    );
                }
            }
            was = Some(now);
        }
    }
}

/// One that wants to go slowly after a sprint stops kicking and lets it run
/// out; it brakes only where it has to stop.
#[test]
fn a_dolphin_lets_its_speed_run_out() {
    let slower = |want: f32| {
        let (mut b, mut u, mut most) = (Beat::default(), 7.0, 0.0f32);
        for _ in 0..(1.0 / DT) as usize {
            let was = u;
            u = b.step(&BOTTLENOSE, 2.6, DT, u, want, false);
            most = most.max((was - u) / DT);
        }
        most
    };
    let (runs, stops) = (slower(1.7), slower(0.1));
    println!("slows by {runs:.1} m/s2, stops by {stops:.1}");
    assert!(runs < 2.0 && stops > 4.0);
}

/// A flatfish lies on its right side: its left looks up, its tail beats up and
/// down in the world, as far as the plaice's, and its nose is a little up.
#[test]
fn a_flatfish_beats_up_and_down() {
    let (way, long) = (HALIBUT, 0.67);
    let rest: Vec<Vec3> = SPINE.iter().map(|x| Vec3::Z * (0.30 - x) * long).collect();
    let (mut b, mut u) = (Beat::default(), 0.3);
    let (mut low, mut high, mut left) = (Vec3::MAX, Vec3::MIN, 1.0f32);
    let (mut nose, mut n, mut steep) = (0.0, 0.0, 0.0f32);
    for k in 0..(20.0 / DT) as usize {
        u = b.step(&way, long, DT, u, 0.3, false);
        let j = b.spine(&way, long, u, &SPINE, &rest, Quat::IDENTITY, Vec3::ZERO);
        if (k as f32) * DT < 5.0 {
            continue;
        }
        let tip = (j[7].1 + j[7].0 * Vec3::NEG_Z * 0.045 * long) / long;
        (low, high) = (low.min(tip), high.max(tip));
        left = left.min((j[0].0 * Vec3::X).y);
        nose += (j[0].0 * Vec3::Z).y.asin().to_degrees();
        steep = steep.max((j[7].0 * Vec3::Z).y.abs().asin().to_degrees());
        n += 1.0;
    }
    let far = high - low;
    println!("tail {far}, left side up {left}, nose {} degrees", nose / n);
    // A wave of 0.74 lengths that swings so far is 26 degrees steep there, and
    // its nose is 4 up.
    println!("tail fin {steep} degrees");
    assert!((22.0..34.0).contains(&steep), "tail fin {steep} degrees");
    assert!((0.09..0.15).contains(&far.y), "{far}");
    assert!(far.x < 0.01, "sideways {far}");
    assert!(left > 0.97, "{left}");
    assert!((nose / n - 4.0).abs() < 1.0, "{}", nose / n);
}

/// It turns about the world's upright and climbs with the bend it swims with.
#[test]
fn a_flatfish_turns_and_climbs_the_right_way() {
    let long = 0.67;
    let rest: Vec<Vec3> = SPINE.iter().map(|x| Vec3::Z * (0.30 - x) * long).collect();
    let tail = |way: &Way, yaw: f32, tilt: f32| {
        let mut b = Beat::default();
        for _ in 0..400 {
            b.bend(way, long, DT, 0.3, yaw, tilt);
        }
        // How it leans into the turn is another matter.
        b.roll = 0.0;
        let j = b.spine(way, long, 0.3, &SPINE, &rest, Quat::IDENTITY, Vec3::ZERO);
        j[7].1 - j[0].1
    };
    for (yaw, tilt) in [(0.5, 0.0), (0.0, 0.5)] {
        let flat = tail(&HALIBUT, yaw, tilt) - tail(&HALIBUT, 0.0, 0.0);
        let trout = tail(&TROUT, yaw, tilt) - tail(&TROUT, 0.0, 0.0);
        println!("{flat} {trout}");
        let same = if tilt == 0.0 {
            flat.x * trout.x
        } else {
            flat.y * trout.y
        };
        assert!(same > 0.0, "{flat} {trout}");
    }
}

/// The anglerfish rows and drifts by turns, as long as was filmed; each roll
/// takes as long as was filmed, and it goes as fast.
#[test]
fn an_anglerfish_rows_and_drifts() {
    let (way, long) = (ANGLERFISH, 0.16);
    let (mut b, mut u) = (Beat::default(), 0.0);
    let (mut row, mut drift, mut spells) = (0.0, 0.0, 0);
    let (mut sum, mut n, mut strokes) = (0.0, 0.0, 0.0);
    let mut was = false;
    let steps = (1200.0 / DT) as usize;
    for _ in 0..steps {
        u = b.step(&way, long, DT, u, 0.24 * long, false);
        let rows = b.spell > 0.0;
        spells += usize::from(rows && !was);
        was = rows;
        if rows {
            row += DT;
        } else {
            drift += DT;
        }
        if b.rows > 0.9 {
            sum += u / long;
            strokes += b.strokes;
            n += 1.0;
        }
    }
    let each = [row / spells as f32, drift / spells as f32];
    let (pace, side) = (sum / n, 0.5 * n / strokes);
    println!("{spells} spells, {each:?} s, {pace} lengths a second, {side} s a roll");
    assert!((each[0] / 25.7 - 1.0).abs() < 0.25, "{each:?}");
    assert!((each[1] / 10.7 - 1.0).abs() < 0.25, "{each:?}");
    assert!((pace / 0.24 - 1.0).abs() < 0.15, "{pace}");
    assert!((side / 0.95 - 1.0).abs() < 0.15, "{side}");
}

/// Its mouth is never still: it breathes as often as was filmed, gapes now and
/// then and when it is startled, and its gills open after its jaw has. While it
/// drifts its tail curls to either side, and it is straight again when it rows.
#[test]
fn an_anglerfish_breathes_gapes_and_curls() {
    let (way, long) = (ANGLERFISH, 0.16);
    let (mut b, mut u) = (Beat::default(), 0.0);
    let (mut breaths, mut wide, mut most) = (0, 0.0f32, [0.0f32; 2]);
    let (mut late, mut was) = (0.0f32, Flesh::default());
    let (mut jump, mut rowed) = (0.0f32, 0.0);
    let minutes = 20.0;
    for k in 0..(60.0 * minutes / DT) as usize {
        let before = b.flesh.breath;
        u = b.step(&way, long, DT, u, 0.24 * long, false);
        breaths += usize::from(b.flesh.breath < before);
        let f = b.flesh(&way).unwrap();
        assert!((0.07..0.83).contains(&f.jaw), "{f:?}");
        assert!((0.0..=1.0).contains(&f.gills) && (0.0..=1.0).contains(&f.throat));
        wide = wide.max(f.jaw);
        most = [most[0].min(b.flesh.curl[2]), most[1].max(b.flesh.curl[2])];
        rowed = if b.spell > 0.0 { rowed + DT } else { 0.0 };
        if rowed > 4.0 {
            late = late.max(b.flesh.curl[2].abs());
        }
        if k > 0 {
            jump = jump.max((f.jaw - was.jaw).abs() / DT);
            jump = jump.max((f.tail_fin - was.tail_fin).abs() / DT);
        }
        was = f;
    }
    let each = 60.0 * minutes / breaths as f32;
    println!("{each} s a breath, {wide} wide, curls {most:?}, {late} left, {jump} rad/s");
    assert!((each / 9.6 - 1.0).abs() < 0.10, "{each}");
    assert!(wide > 0.70, "{wide}");
    assert!(most[0] < -0.8 && most[1] > 0.8, "{most:?}");
    assert!(late < 0.10, "{late}");
    assert!(jump < 4.0, "{jump}");
    // Startled, it opens its mouth within a second.
    for _ in 0..(1.0 / DT) as usize {
        u = b.step(&way, long, DT, u, 3.0 * long, true);
    }
    assert!(b.flesh(&way).unwrap().jaw > 0.6);
    assert!(TROUT.soft.is_none() && Beat::default().flesh(&TROUT).is_none());
}
