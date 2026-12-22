// SPDX-License-Identifier: MPL-2.0
//! The original gesture sound is outside the shared media allow-list.
//! A short synthesized two-note bell follows the emitting pawn. Both device
//! playback and capture use the same effects fader and sample-rate clock.
use super::*;
use foreplay_player::hyper::session::Replica;

#[derive(Default)]
pub(super) struct Bell {
    observed: Option<Replica>,
    elapsed: Option<f64>,
    stereo: [f32; 2],
}
impl Bell {
    fn observe(&mut self, now: Replica, offset: Vec3, right: Vec3) {
        let distance = offset.length();
        let pan = offset.normalize_or_zero().dot(right).clamp(-1., 1.) * 0.8;
        let gain = 0.135 / (1. + 0.035 * distance * distance);
        self.stereo = [gain * (1. - pan).sqrt(), gain * (1. + pan).sqrt()];
        let Some(last) = self.observed.replace(now) else {
            return;
        };
        if now.sound > last.sound {
            self.elapsed = Some(0.)
        } else if now.montage > last.montage {
            // Montage's one actual sound-state notify. The graph's separate
            // string test has no matching notify in this segment.
            self.elapsed = Some(-0.257_605);
        } else if now.sound < last.sound || now.montage < last.montage {
            self.elapsed = None
        }
    }
    pub(super) fn mix(&mut self, rate: u32) -> [f32; 2] {
        let Some(t) = self.elapsed else {
            return [0.; 2];
        };
        self.elapsed = (t < 0.65).then_some(t + 1. / f64::from(rate));
        if t < 0. {
            return [0.; 2];
        }
        let t = t as f32;
        let chime = |freq: f32, t: f32| {
            let x = t.max(0.);
            (std::f32::consts::TAU * freq * x).sin() * (x * 180.).min(1.) * (-10. * x).exp()
        };
        let envelope = ((0.65 - t) * 55.).clamp(0., 1.);
        let sample = envelope * (chime(660., t) + 0.66 * chime(990., t - 0.097));
        self.stereo.map(|v| v * sample)
    }
}
impl Sound {
    pub(super) fn replicas(&mut self, game: &Campaign) {
        let ear = game.player.position;
        let right = game.player.forward().cross(Vec3::Y).normalize_or_zero();
        self.replica[0].observe(game.replica(), Vec3::ZERO, right);
        if let Some((pos, e)) = game.peer_replica() {
            self.replica[1].observe(e, pos - ear, right)
        } else {
            self.replica[1] = Bell::default();
        }
    }
}
#[test]
fn replica_bell_is_edge_triggered_and_follows_its_emitter() {
    let mut bell = Bell::default();
    let cue = Replica {
        sound: 3,
        ..Default::default()
    };
    bell.observe(cue, Vec3::X, Vec3::X);
    // A joining observer must not hear old cues.
    assert_eq!(bell.mix(48000), [0., 0.]);
    let next = Replica { sound: 4, ..cue };
    let mut energy = [0.; 2];
    for side in [1., -1.] {
        bell.observe(next, Vec3::X * side, Vec3::X);
        let mut sum = [0.; 2];
        for _ in 0..4096 {
            let [a, b] = bell.mix(48000);
            sum[0] += a * a;
            sum[1] += b * b;
        }
        assert!((sum[1] - sum[0]) * side > 0.);
        energy[usize::from(side < 0.)] = sum[0] + sum[1];
    }
    assert!(energy[0] > energy[1]);
    for _ in 0..48000 {
        bell.mix(48000);
    }
    bell.observe(next, Vec3::ZERO, Vec3::X);
    assert!(bell.elapsed.is_none())
}

#[test]
#[ignore = "requires local Hyper mount"]
fn mounted_replica_bell_offline() -> Result<(), String> {
    use foreplay_player::hyper::Project;
    use foreplay_player::hyper_play::navigation::replication_tour;
    let archive = std::env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Set FOREPLAY_HYPER_ARCHIVE")?;
    let dir = Path::new(&archive);
    let p = Project::mount(dir)?;
    let open = || Campaign::open(dir, &p, p.showcase, Some("5729"));
    let tape = replication_tour(&mut open()?, |_, _| {})?;
    let mut game = open()?;
    let mut mix = Sound::new(vec![]);
    let mut count = 0;
    let mut energy = 0.;
    for cmd in tape {
        game.step(cmd)?;
        let silent = mix.replica[0].elapsed.is_none();
        mix.replicas(&game);
        count += usize::from(silent && mix.replica[0].elapsed.is_some());
        for _ in 0..400 {
            let [l, r] = mix.mix(48000, [0., 1., 0.]);
            assert!(l.is_finite() && l.abs() <= 0.24 && l == r);
            energy += l * l;
        }
    }
    println!(
        "{} events · {} stereo frames · {energy} per channel",
        count,
        game.tick * 400
    );
    assert_eq!(count, 2);
    assert!(energy > 1.);
    Ok(())
}
