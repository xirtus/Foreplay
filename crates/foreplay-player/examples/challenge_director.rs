// SPDX-License-Identifier: MPL-2.0
//! Use measured avatar landing outcomes to offer an authored next challenge.

use bevy_math::{Vec2, Vec3};
use foreplay_ai::encounter_director::{
    AuthoredChallenge, ChallengeChoice, ChallengeDirector, ChallengeDirectorConfig,
    ChallengeObservation, ChallengeObservationResult,
};
use foreplay_gameplay::SIM_DT;
use foreplay_gameplay::avatar::{Avatar, AvatarEvent, AvatarInput};
use foreplay_gameplay::testworld::{Deck, TestWorld};

const BROAD: u32 = 10;
const STANDARD: u32 = 20;
const PRECISE: u32 = 30;
const VARIANTS: [AuthoredChallenge; 3] = [
    AuthoredChallenge {
        id: BROAD,
        difficulty: 250,
    },
    AuthoredChallenge {
        id: STANDARD,
        difficulty: 500,
    },
    AuthoredChallenge {
        id: PRECISE,
        difficulty: 750,
    },
];

#[derive(Clone, Copy, Debug, PartialEq)]
struct Attempt {
    event_tick: u32,
    feet_z: f32,
    observation: ChallengeObservation,
}

fn jump(variant_id: u32, attempt_id: u64, jump_hold: u32) -> Attempt {
    let (target_z, half_depth, half_width) = match variant_id {
        BROAD => (4.45_f32, 1.18_f32, 1.20_f32),
        STANDARD => (4.77, 0.70, 0.85),
        PRECISE => (4.87, 0.42, 0.56),
        _ => unreachable!("only authored variants are played by the fixture"),
    };
    let mut world = TestWorld::with_ground(|_, _| -3.0);
    world.decks.extend([
        Deck {
            min: Vec2::new(-1.2, -3.0),
            max: Vec2::new(1.2, 0.45),
            y: 1.0,
        },
        Deck {
            min: Vec2::new(-half_width, target_z - half_depth),
            max: Vec2::new(half_width, target_z + half_depth),
            y: 1.0,
        },
    ]);
    let mut avatar = Avatar::new(Vec3::new(0.0, 1.0, -0.16), 0.0);
    avatar.vel = Vec3::Z * avatar.tuning.sprint;
    let mut elapsed = 0;
    let mut completion = false;
    for tick in 1..=240 {
        avatar.step_120hz(
            &AvatarInput {
                mv: Vec2::Y,
                sprint: true,
                jump: tick <= jump_hold,
                ..AvatarInput::default()
            },
            &world,
            tick as f32 * SIM_DT,
        );
        elapsed = tick;
        let landed = avatar
            .events()
            .iter()
            .any(|event| matches!(event, AvatarEvent::Landed { .. }));
        if landed || avatar.grounded {
            completion = landed
                && (avatar.pos.y - 1.0).abs() <= 0.02
                && (avatar.pos.z - target_z).abs() <= half_depth
                && avatar.pos.x.abs() <= half_width;
            break;
        }
    }
    let (pace_reserve, control_margin) = if completion {
        (
            1.0 - elapsed as f32 / 240.0,
            1.0 - ((avatar.pos.z - target_z).abs() / half_depth).clamp(0.0, 1.0),
        )
    } else {
        (0.0, 0.0)
    };
    Attempt {
        event_tick: elapsed,
        feet_z: avatar.pos.z,
        observation: ChallengeObservation {
            attempt_id,
            variant_id,
            completion: if completion { 1.0 } else { 0.0 },
            pace_reserve,
            control_margin,
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Row {
    stage: &'static str,
    observation: ChallengeObservationResult,
    attempt: Attempt,
    choice: ChallengeChoice,
}

fn run() -> Vec<Row> {
    let mut director = ChallengeDirector::new(
        ChallengeDirectorConfig::default(),
        VARIANTS.to_vec(),
        STANDARD,
    )
    .unwrap();
    let mut rows = Vec::new();
    let mut record = |stage, director: &mut ChallengeDirector, attempt: Attempt, player_choice| {
        let observation = director.observe_completed(attempt.observation);
        rows.push(Row {
            stage,
            observation,
            attempt,
            choice: director.recommend(player_choice),
        });
    };
    record("disabled", &mut director, jump(STANDARD, 1, 240), None);
    director.set_enabled(true);
    for id in 1..=4 {
        record(
            "clean-standard",
            &mut director,
            jump(STANDARD, id, 240),
            None,
        );
    }
    let prior = jump(STANDARD, 4, 240);
    let unrecognized = Attempt {
        observation: ChallengeObservation {
            variant_id: 99,
            attempt_id: 500,
            ..prior.observation
        },
        ..prior
    };
    record("unrecognized", &mut director, unrecognized, None);
    record("manual-override", &mut director, prior, Some(BROAD));
    assert!(director.activate(PRECISE));
    for id in 5..=8 {
        record("short-expert", &mut director, jump(PRECISE, id, 9), None);
    }
    assert!(director.activate(STANDARD));
    assert!(director.activate(PRECISE));
    for id in 9..=12 {
        record("clean-expert", &mut director, jump(PRECISE, id, 240), None);
    }
    rows
}

fn main() {
    println!(
        "stage,observed_variant,attempt,result,completed,landing_tick,feet_z_m,comfort,confidence,recommended_variant,difficulty,reason"
    );
    for row in run() {
        let observation = row.attempt.observation;
        let (comfort, confidence) =
            row.choice
                .estimate
                .map_or((String::new(), String::new()), |estimate| {
                    (
                        format!("{:.6}", estimate.mean),
                        format!("{:.6}", estimate.confidence),
                    )
                });
        println!(
            "{},{},{},{:?},{:.0},{},{:.6},{comfort},{confidence},{},{},{:?}",
            row.stage,
            observation.variant_id,
            observation.attempt_id,
            row.observation,
            observation.completion,
            row.attempt.event_tick,
            row.attempt.feet_z,
            row.choice.variant.id,
            row.choice.variant.difficulty,
            row.choice.reason
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ai::encounter_director::ChallengeChoiceReason;

    #[test]
    fn observed_landings_recommend_tiers_and_preserve_manual_choice() {
        let rows = run();
        assert_eq!(rows[0].choice.reason, ChallengeChoiceReason::Disabled);
        assert_eq!(rows[4].choice.reason, ChallengeChoiceReason::MoreChallenge);
        assert_eq!(rows[4].choice.variant.id, PRECISE);
        assert_eq!(
            rows[5].observation,
            ChallengeObservationResult::UnknownVariant
        );
        assert_eq!(rows[5].choice, rows[4].choice);
        assert_eq!(
            rows[6].observation,
            ChallengeObservationResult::StaleAttempt
        );
        assert_eq!(rows[6].choice.reason, ChallengeChoiceReason::PlayerChoice);
        assert_eq!(rows[6].choice.variant.id, BROAD);
        assert_eq!(rows[10].choice.reason, ChallengeChoiceReason::LessChallenge);
        assert_eq!(rows[10].choice.variant.id, STANDARD);
        assert_eq!(rows[14].choice.reason, ChallengeChoiceReason::AuthoredLimit);
        assert_eq!(rows[14].choice.variant.id, PRECISE);
        assert_eq!(run(), rows);
    }
}
