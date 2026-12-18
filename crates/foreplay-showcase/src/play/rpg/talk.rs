//! Conversations: authored [`Script`]s compiled into a `foreplay_rpg`
//! `DialogueGraph` (choice conditions, ledger history) per character, and a
//! `CinematicDlgSession` per talk (line timing, skippable lines, skill-gated
//! replies, over-the-shoulder camera cuts).

use super::content::{Cond, Line, Reply, Script};
use bevy_math::Vec3;
use foreplay_abilities::GameplayTagContainer;
use foreplay_rpg::{
    CameraCutSpec, CameraShotPreset, CinematicDlgSession, CoopDialogueVoteConfig, DialogueChoice, DialogueCondition, DialogueContext,
    DialogueGraph, DialogueNode, DlgEntryNode, DlgReplyOption, Inventory, KotorSkill, QuestLog, SaveLedger, SkillCheckGate,
};
use std::collections::BTreeMap;

pub const PLAYER: &str = "player";

/// Player state every condition reads.
#[derive(Debug)]
pub struct World<'a> {
    pub tags: &'a GameplayTagContainer,
    pub inv: &'a Inventory,
    pub quests: &'a QuestLog,
    pub ledger: &'a SaveLedger,
}

impl World<'_> {
    pub fn holds(&self, c: &Cond) -> bool {
        match c {
            Cond::Not(c) => !self.holds(c),
            Cond::Ready(q) => self.quests.quests.get(*q).is_some_and(|s| {
                self.quests.is_active(q) && s.def.objectives.iter().all(|o| o.is_complete())
            }),
            other => to_graph(other).is_some_and(|dc| {
                dc.is_satisfied(&DialogueContext { actor_tags: self.tags, inventory: self.inv, quests: self.quests, ledger: self.ledger })
            }),
        }
    }
}

/// Conditions the generic graph can express directly.
fn to_graph(c: &Cond) -> Option<DialogueCondition> {
    Some(match c {
        Cond::Has(i, n) => DialogueCondition::HasItem { item_id: (*i).into(), min_quantity: *n },
        Cond::Flag(f) => DialogueCondition::LedgerFlagSet((*f).into()),
        Cond::Active(q) => DialogueCondition::QuestActive((*q).into()),
        Cond::Done(q) => DialogueCondition::QuestCompleted((*q).into()),
        Cond::Ready(_) | Cond::Not(_) => return None,
    })
}

/// A character's compiled conversation.
#[derive(Debug)]
pub struct Dialogue {
    pub script: Script,
    pub graph: DialogueGraph,
    pub entries: BTreeMap<String, DlgEntryNode>,
}

fn fov(p: &CameraShotPreset) -> f32 {
    match p {
        CameraShotPreset::SpeakerCloseUp | CameraShotPreset::ListenerCloseUp => 28.0,
        CameraShotPreset::SpeakerOverShoulder | CameraShotPreset::ListenerOverShoulder => 38.0,
        _ => 46.0,
    }
}

/// Reading time for a line: a beat plus ~3 words a second.
pub fn line_secs(text: &str) -> f32 {
    1.4 + text.split_whitespace().count() as f32 * 0.31
}

impl Dialogue {
    pub fn compile(script: Script, speaker: &str) -> Self {
        let mut graph = DialogueGraph::new();
        let mut entries = BTreeMap::new();
        for line in &script.lines {
            graph.add_node(DialogueNode {
                id: line.id.into(),
                speaker: speaker.into(),
                text: line.text.into(),
                choices: line
                    .replies
                    .iter()
                    .map(|r| DialogueChoice {
                        id: r.id.clone(),
                        text: r.text.into(),
                        next_node: r.next.map(Into::into),
                        conditions: r.conds.iter().filter_map(to_graph).collect(),
                        set_ledger_key: Some(format!("said.{speaker}.{}", r.id)),
                    })
                    .collect(),
            });
            entries.insert(
                line.id.to_string(),
                DlgEntryNode {
                    id: line.id.into(),
                    speaker_tag: speaker.into(),
                    listener_tag: PLAYER.into(),
                    text: line.text.into(),
                    camera_cut: CameraCutSpec { preset: line.cam.clone(), fov_deg: fov(&line.cam), camera_id: None, speaker_height_offset: 0.0, avoid_los_occlusion: true },
                    duration_secs: line_secs(line.text),
                    skippable: true,
                    replies: line
                        .replies
                        .iter()
                        .map(|r| DlgReplyOption {
                            id: r.id.clone(),
                            text: r.text.into(),
                            next_entry_id: r.next.map(Into::into),
                            skill_gate: r.gate.map(|(skill, min_rank)| SkillCheckGate { skill, min_rank, show_tag_prefix: true }),
                            alignment_shift: 0,
                            influence_delta: 0,
                            set_flag: None,
                        })
                        .collect(),
                },
            );
        }
        Self { script, graph, entries }
    }

    /// First opener whose conditions hold.
    pub fn opener(&self, w: &World) -> Option<&'static str> {
        self.script.openers.iter().find(|(_, cs)| cs.iter().all(|c| w.holds(c))).map(|(id, _)| *id)
    }

    pub fn line(&self, id: &str) -> Option<&Line> {
        self.script.lines.iter().find(|l| l.id == id)
    }

    pub fn reply(&self, line: &str, id: &str) -> Option<&Reply> {
        self.line(line)?.replies.iter().find(|r| r.id == id)
    }

    pub fn session(&self, root: &str) -> Option<CinematicDlgSession> {
        CinematicDlgSession::new(root, self.entries.clone(), CoopDialogueVoteConfig::solo(PLAYER)).ok()
    }

    /// Replies the player may pick now: the session's skill gates, the graph's
    /// conditions, and the conditions the graph cannot express.
    pub fn available<'s>(&self, s: &'s CinematicDlgSession, ranks: &BTreeMap<KotorSkill, i32>, w: &World) -> Vec<&'s DlgReplyOption> {
        let Some(node) = s.current_entry_id.as_deref() else {
            return Vec::new();
        };
        let ctx = DialogueContext { actor_tags: w.tags, inventory: w.inv, quests: w.quests, ledger: w.ledger };
        let ok: Vec<String> = self.graph.available_choices(node, &ctx).map(|v| v.iter().map(|c| c.id.clone()).collect()).unwrap_or_default();
        s.available_replies(ranks)
            .into_iter()
            .filter(|r| ok.contains(&r.id))
            .filter(|r| self.reply(node, &r.id).is_some_and(|rep| rep.conds.iter().all(|c| w.holds(c))))
            .collect()
    }
}

/// Camera for a shot: (eye, target, vertical fov in radians).
/// `speaker` is the character's head, `listener` the player's.
pub fn shot(preset: &CameraShotPreset, fov_deg: f32, speaker: Vec3, listener: Vec3, t: f32) -> (Vec3, Vec3, f32) {
    let d = (speaker - listener).with_y(0.0).normalize_or(Vec3::Z);
    let right = Vec3::new(d.z, 0.0, -d.x);
    let drift = 0.04 * (t * 0.35).sin();
    let (eye, target) = match preset {
        CameraShotPreset::SpeakerOverShoulder => {
            // behind the player's right shoulder, looking at the speaker
            (listener - d * 0.95 + right * (0.42 + drift) + Vec3::Y * 0.06, speaker + Vec3::Y * -0.04 - right * 0.1)
        }
        CameraShotPreset::ListenerOverShoulder => (speaker + d * 0.95 - right * (0.42 + drift) + Vec3::Y * 0.06, listener + Vec3::Y * -0.04 + right * 0.1),
        CameraShotPreset::SpeakerCloseUp => (speaker - d * 1.05 + right * (0.28 + drift) + Vec3::Y * 0.02, speaker - Vec3::Y * 0.03),
        CameraShotPreset::ListenerCloseUp => (listener + d * 1.05 - right * (0.28 + drift) + Vec3::Y * 0.02, listener - Vec3::Y * 0.03),
        CameraShotPreset::TwoShotBoth | CameraShotPreset::AnimatedCut { .. } => {
            let mid = (speaker + listener) * 0.5;
            (mid + right * (2.4 + drift * 4.0) + Vec3::Y * 0.1 - d * 0.2, mid - Vec3::Y * 0.12)
        }
    };
    (eye, target, fov_deg.to_radians())
}
