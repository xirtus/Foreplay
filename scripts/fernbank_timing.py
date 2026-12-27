#!/usr/bin/env python3
"""Times Fernbank's game steps and scene on Linux, without a graphics card.

Puts a throwaway test into the working tree; never commit what it changes:

    git switch -c timing && python3 scripts/fernbank_timing.py
    FP_REAL=1 FP_WAIT_MODELS=1 FP_AT=harbor cargo test --release -p foreplay-showcase --lib \\
        tmp_harbour -- --ignored --nocapture | grep TT
    git checkout crates/foreplay-showcase

FP_REAL=1 brings back what tests leave out (sewn clothes, the train, cars' bodies). The first run
hangs everybody's clothes and takes about eight minutes; later ones read them from the cache.
FP_POSE_ASIDE=0 poses the player, townspeople, ball players and raiders inside the frame, to compare.
FP_CROWD=16 brings so many townspeople; FP_AT=bar with FP_TIME=12:20 is the plaza when most are out.
"""
import pathlib
import sys

SRC = pathlib.Path(__file__).resolve().parent.parent / "crates/foreplay-showcase/src"
BEFORE = "    /// Dev aid: trace the skate capture script"
TEST = '''    #[test]
    #[ignore]
    fn tmp_harbour() {
        // else the processor skins birds and townsfolk, which the game leaves to the graphics card
        crate::gpu_skin::enable_from_env();
        let at = std::env::var("FP_AT").unwrap_or_else(|_| "harbor".into());
        let mut g = IslandGame::new(scene(), &at);
        g.use_persona_people();
        let aside = std::env::var("FP_POSE_ASIDE").map_or(true, |v| v != "0");
        g.alive.games.aside = aside;
        g.combat.pose_aside(aside);
        g.pose_aside = aside;
        g.rpg.aside = aside;
        if let Some(c) = &mut g.alive.crowd {
            c.aside = aside;
        }
        let mut n = 0u32;
        let ms = |i: std::time::Instant| i.elapsed().as_secs_f32() * 1000.0;
        for round in 0..4 {
            let (mut steps, mut scenes) = (Vec::new(), Vec::new());
            for _ in 0..(if round == 0 { 300 } else { 150 }) {
                let i = std::time::Instant::now();
                for _ in 0..5 {
                    n += 1;
                    g.step_120hz(&PlayInput::default(), n as f32 / 120.0);
                }
                steps.push(ms(i));
                let i = std::time::Instant::now();
                std::hint::black_box(g.frame(0.5, n as f32 / 120.0));
                scenes.push(ms(i));
            }
            steps.sort_by(f32::total_cmp);
            scenes.sort_by(f32::total_cmp);
            let of = |v: &[f32]| format!("{:.1} (slowest tenth {:.1})", v[v.len() / 2], v[v.len() * 9 / 10]);
            let near = g.alive.crowd.as_ref().map_or(0, |c| c.positions().iter().filter(|p| p.distance(g.avatar.pos) < 30.0).count());
            println!("TT {at} round {round}: five steps {}, scene {}, {near} townspeople within 30 m", of(&steps), of(&scenes));
        }
    }

'''

game = SRC / "play/game.rs"
text = game.read_text()
if "fn tmp_harbour" in text:
    sys.exit("already there")
if text.count(BEFORE) != 1:
    sys.exit("play/game.rs has changed: put the test into its test module by hand")
game.write_text(text.replace(BEFORE, TEST + BEFORE))
for f in SRC.rglob("*.rs"):
    s = f.read_text()
    if "cfg!(test)" in s:
        f.write_text(s.replace("cfg!(test)", '(cfg!(test) && std::env::var_os("FP_REAL").is_none())'))
print("ready; undo with: git checkout crates/foreplay-showcase")
