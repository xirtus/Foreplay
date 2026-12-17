// SPDX-License-Identifier: MPL-2.0
//! LI_Footsteps authored cues. Walk and run use the same cues. The wet
//! trigger adds AC_CH_Footsteps_Abstract's splash layer, independent of PM.
use super::*;
use foreplay_player::hyper_play::{Footing, StepSurface};
use std::collections::{BTreeMap, BTreeSet};

pub(super) const BASE: usize = NAMES.len() + 1; // Wayfarer owns the optional extra slot.
#[derive(serde::Deserialize)]
struct Index {
    version: u8,
    banks: BTreeMap<StepSurface, [Vec<(u32, String)>; 3]>,
}
#[derive(Default)]
pub(super) struct Steps {
    pub(super) clips: Vec<DecodedAudioAsset>,
    slots: BTreeMap<StepSurface, [Vec<usize>; 3]>,
    pub(super) footing: Option<Footing>,
    variation: usize,
}
impl Steps {
    pub(super) fn load(root: &Path) -> Result<Self, String> {
        let mut s = Self::default();
        let path = root.join("scene/audio/steps");
        let file = path.join("index.json");
        if !file.try_exists().map_err(|e| e.to_string())? {
            return Ok(s);
        }
        let data = crate::hyper_widgets::read(&file, 64 * 1024)?;
        let idx: Index = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
        if idx.version != 1 || idx.banks.len() != 7 || idx.banks.contains_key(&StepSurface::Cloth) {
            return Err("Unknown footstep assignments".into());
        }
        let mut seen = BTreeSet::new();
        for (surface, events) in idx.banks {
            let mut slots: [Vec<usize>; 3] = Default::default();
            for (event, choices) in events.into_iter().enumerate() {
                let count = if event == 0 && surface == StepSurface::Sand {
                    4
                } else {
                    1
                };
                if choices.len() != count {
                    return Err("Wrong movement variants".into());
                }
                for (id, hash) in choices {
                    if !(7844..=7889).contains(&id)
                        || !seen.insert(id)
                        || hash.len() != 64
                        || !hash.bytes().all(|x| x.is_ascii_hexdigit())
                    {
                        return Err("Invalid movement cue".into());
                    }
                    let clip = read_clip(&path.join(format!("{id}.wav")), "footstep", 2 << 20)?;
                    slots[event].push(BASE + s.clips.len());
                    s.clips.push(clip);
                }
            }
            s.slots.insert(surface, slots);
        }
        Ok(s)
    }
    pub(super) fn reset(&mut self) {
        self.variation = 0;
        self.footing = None;
    }
    fn pick(&mut self, surface: StepSurface, event: usize) -> Option<usize> {
        let choices = &self.slots.get(&surface)?[event];
        let id = choices[self.variation % choices.len()];
        if choices.len() > 1 {
            self.variation = self.variation.wrapping_add(1);
        }
        Some(id)
    }
}
impl Sound {
    pub(super) fn surface_step(&mut self, event: usize, gain: f32) -> bool {
        let Some(foot) = self.steps.footing else {
            return false;
        };
        let clip = self.steps.pick(foot.surface, event);
        if let Some(index) = clip {
            self.play(index, gain, 1.);
        }
        if foot.splash
            && foot.surface != StepSurface::Water
            && let Some(splash) = self.steps.pick(StepSurface::Water, event)
        {
            self.play(splash, gain * 0.15, 1.);
        }
        clip.is_some()
    }
}

#[test]
#[ignore = "requires project-local footstep bank"]
fn mounted_footstep_pcm_and_walk() -> Result<(), String> {
    use foreplay_player::{hyper::Project, hyper_play::navigation::footsteps_tour};
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = Project::mount(&dir)?;
    let open = || Campaign::open(&dir, &p, p.showcase, Some("1689"));
    let tape = footsteps_tour(&mut open()?, |_, _| {})?;
    let sky = crate::hyper_draw::climate::Atmosphere::open(&dir)?;
    let mut s = Sound::load(&dir)?;
    assert_eq!(s.steps.clips.len(), 24);
    assert_eq!(s.clips.len(), NAMES.len());
    s.add_chime();
    assert_eq!(s.clips.len(), BASE);
    for id in BASE..BASE + 24 {
        s.reset();
        s.play(id, 0.5, 1.);
        let mut peak = 0f32;
        for _ in 0..48_000 {
            let frame = s.mix(48000, [0., 1., 0.]);
            assert!(frame.iter().all(|x| x.is_finite() && x.abs() <= 1.));
            peak = peak.max(frame[0].abs()).max(frame[1].abs());
        }
        assert!(peak > 0.00001, "empty step {id}");
    }
    s.reset();
    s.levels = [0.; 3];
    s.steps.footing = Some(Footing {
        surface: StepSurface::Grass,
        splash: true,
        shallow: false,
    });
    let before = s.sequence;
    s.vary(0);
    assert_eq!(s.sequence - before, 2);
    for _ in 0..12000 {
        assert_eq!(s.mix(48000, [0.; 3]), [0.; 2]);
    }
    s.reset();
    let mut c = open()?;
    let mut clips = BTreeSet::new();
    let mut energy = 0.;
    for cmd in tape {
        c.step(cmd)?;
        s.step(&c, &sky)?;
        clips.extend(
            s.voices
                .iter()
                .filter(|v| v.born != 0 && v.clip >= BASE)
                .map(|v| v.clip),
        );
        for _ in 0..400 {
            let sample = s.mix(48000, [0., 1., 0.]);
            assert!(sample.iter().all(|v| v.is_finite() && v.abs() <= 1.));
            energy += f64::from(sample[0]).powi(2);
        }
    }
    for surface in [
        StepSurface::Grass,
        StepSurface::Rock,
        StepSurface::Snow,
        StepSurface::Water,
        StepSurface::Wood,
        StepSurface::Sand,
    ] {
        assert!(
            s.steps.slots[&surface][0].iter().any(|i| clips.contains(i)),
            "{surface:?}"
        );
    }
    assert!(energy > 0.1);
    println!(
        "{} stereo frames, {} distinct movement waves, left energy {energy:.2}",
        c.tick * 400,
        clips.len()
    );
    Ok(())
}
