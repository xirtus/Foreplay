// SPDX-License-Identifier: MPL-2.0
//! Bounded host profile for two distinct quests sharing one scene.
use super::*;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StoryProfile {
    pub version: u8,
    pub regrow: u32,
    pub weight: f64,
    pub tiers: Vec<Tier>,
    pub sites: Vec<Site>,
    pub routes: Vec<Route>,
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Tier {
    pub minimum: u16,
    pub quantity: u32,
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Site {
    pub id: u32,
    pub binding: Binding,
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Binding {
    Fruit(u32),
    Loose(bool),
    Speaker(u16),
    Place(u16),
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Task {
    Collect { required: u32 },
    Escort { actor: u16, place: u16 },
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Route {
    pub id: u16,
    pub giver: u16,
    pub visit: u16,
    pub task: Task,
    pub offer: Prompt,
    pub invite: Option<Prompt>,
    pub turn_in: Prompt,
    pub gold: u32,
    pub xp: u32,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Prompt {
    pub step: u16,
    pub seconds: u32,
    pub choices: Vec<Reply>,
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Reply {
    pub id: u16,
    pub act: Choice,
    pub marker: Option<u16>,
    pub followup: Option<u16>,
    #[serde(default)]
    pub delay: u32,
}
impl Route {
    pub(super) fn prompts(&self) -> impl Iterator<Item = &Prompt> {
        [&self.offer, &self.turn_in].into_iter().chain(&self.invite)
    }
    pub(super) fn subject(&self) -> Option<u16> {
        if let Task::Escort { actor, .. } = self.task {
            Some(actor)
        } else {
            None
        }
    }
    pub(super) fn definition(&self) -> QuestDef {
        let goal = |id: &str, n| QuestObjective {
            id: id.into(),
            description: id.into(),
            required_count: n,
            current_count: 0,
        };
        let mut objectives = vec![goal("visit", 1)];
        match self.task {
            Task::Collect { required } => objectives.push(goal("collect", required)),
            Task::Escort { .. } => objectives.extend([goal("recruit", 1), goal("escort", 1)]),
        }
        objectives.push(goal("return", 1));
        QuestDef {
            id: self.id.to_string(),
            title: format!("Journey {}", self.id),
            objectives,
            prerequisites: vec![],
            reward: QuestReward {
                gold: self.gold.into(),
                xp: self.xp.into(),
                ..Default::default()
            },
        }
    }
}
impl StoryProfile {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > 128 * 1024 {
            return Err("Story profile too large".into());
        }
        let spec: Self = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        spec.compile()?;
        Ok(spec)
    }
    pub(super) fn compile(&self) -> Result<DialogueGraph, String> {
        if self.version != 1
            || !(1..=604800).contains(&self.regrow)
            || !self.weight.is_finite()
            || self.weight <= 0.
            || self.routes.len() != 2
            || !(1..=1024).contains(&self.sites.len())
            || self.tiers.len() > 32
            || self
                .tiers
                .iter()
                .any(|t| t.minimum == 0 || !(2..=1024).contains(&t.quantity))
            || self
                .tiers
                .windows(2)
                .any(|v| v[0].minimum >= v[1].minimum || v[0].quantity >= v[1].quantity)
        {
            return Err("Incompatible story curve".into());
        }
        let (mut ids, mut places, mut roles) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        let mut fruit = false;
        for site in &self.sites {
            if site.id == 0 || !ids.insert(site.id) {
                return Err("Duplicate or empty actor".into());
            }
            match site.binding {
                Binding::Speaker(n) if n > 0 && roles.insert(n) => (),
                Binding::Place(n) if n > 0 && places.insert(n) => (),
                Binding::Fruit(t) if t > 0 => fruit = true,
                Binding::Loose(true) => (),
                _ => return Err("Invalid actor reference".into()),
            }
        }
        let mut graph = DialogueGraph::new();
        let (mut steps, mut choices, mut quests) =
            (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        let mut escorts = 0;
        for q in &self.routes {
            if q.id == 0
                || !quests.insert(q.id)
                || !roles.remove(&q.giver)
                || !places.remove(&q.visit)
            {
                return Err("Ambiguous quest binding".into());
            }
            match q.task {
                Task::Escort { actor, place }
                    if q.invite.is_some() && roles.remove(&actor) && places.remove(&place) =>
                {
                    escorts += 1
                }
                Task::Collect { required }
                    if (1..=1024).contains(&required) && q.invite.is_none() && fruit => {}
                _ => return Err("Incomplete objective chain".into()),
            }
            for (prompt, kind, role) in [
                (&q.offer, Choice::Accept, q.giver),
                (&q.turn_in, Choice::Finish, q.giver),
            ]
            .into_iter()
            .chain(
                q.invite
                    .as_ref()
                    .zip(q.subject())
                    .map(|(p, s)| (p, Choice::Invite, s)),
            ) {
                if prompt.step == 0
                    || !steps.insert(prompt.step)
                    || prompt.seconds > 300
                    || prompt.choices.len() > 12
                    || prompt.choices.iter().filter(|r| r.act == kind).count() != 1
                {
                    return Err("Invalid prompt".into());
                }
                let mut node = DialogueNode {
                    id: prompt.step.to_string(),
                    speaker: role.to_string(),
                    text: String::new(),
                    choices: vec![],
                };
                for r in &prompt.choices {
                    if r.id == 0
                        || !choices.insert(r.id)
                        || !(r.act == kind || r.act == Choice::Leave)
                        || r.delay > 300
                        || r.followup.is_some() != (r.delay != 0)
                        || r.followup.is_some_and(|s| s == 0 || !steps.insert(s))
                        || (r.followup.is_some() || r.marker.is_some()) && r.act != Choice::Accept
                        || r.marker.is_some() && q.subject().is_none()
                        || r.marker == Some(0)
                    {
                        return Err("Invalid reply".into());
                    }
                    if let Some(id) = r.followup {
                        graph.add_node(DialogueNode {
                            id: id.to_string(),
                            speaker: role.to_string(),
                            text: String::new(),
                            choices: vec![],
                        });
                    }
                    node.choices.push(DialogueChoice {
                        id: r.id.to_string(),
                        text: format!("{:?}", r.act),
                        next_node: r.followup.map(|id| id.to_string()),
                        set_ledger_key: None,
                        conditions: if kind == Choice::Accept {
                            vec![]
                        } else {
                            vec![DialogueCondition::QuestActive(q.id.to_string())]
                        },
                    });
                }
                graph.add_node(node);
            }
        }
        if escorts != 1 {
            return Err("Need one escort and one collection".into());
        }
        Ok(graph)
    }
}
