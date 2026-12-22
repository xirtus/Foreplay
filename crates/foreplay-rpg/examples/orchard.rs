// SPDX-License-Identifier: MPL-2.0
//! An original host-owned vignette. No external files needed.
use foreplay_rpg::moore_story::{Event::*, Story, StoryProfile};
fn main() -> Result<(), String> {
    let rules = StoryProfile::from_bytes(include_bytes!("orchard/profile.json"))?;
    let mut game = Story::new(rules, 4, 1, 2.)?;
    let enter = |place| Enter {
        place,
        companion: None,
    };
    for (title, commands) in [
        (
            "Three pickings for the tide mill",
            vec![
                Talk(10),
                Wait(1),
                Reply(1),
                enter(20),
                Take(30),
                Take(31),
                Take(32),
                Talk(10),
                Wait(1),
                Reply(3),
            ],
        ),
        (
            "Walk the miller home through the reeds",
            vec![
                Talk(11),
                Wait(2),
                Reply(4),
                Wait(1),
                enter(21),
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
            ],
        ),
    ] {
        println!("{title}");
        for event in commands {
            println!("  {event:?} -> {:?}", game.apply(event)?);
        }
    }
    println!(
        "{} fruit, {} XP, {} coins",
        game.fruit(),
        game.wallet().xp,
        game.wallet().gold
    );
    Ok(())
}
