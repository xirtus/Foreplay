// SPDX-License-Identifier: MPL-2.0
//! Ember Garden. A close-range pulse feeds a ranged spell. Each wisp leaves
//! a seed that must be recovered and returned to the moonwell.
use super::api::*;
use bevy_math::{Quat, Vec3};
use foreplay_abilities::{
    AbilityError, AbilityFrameData, AbilitySystemComponent, AttributeModifier, AttributeSet,
    EffectDuration, GameplayAbilitySpec, GameplayEffect, GameplayTagContainer, ModifierOp,
    ResourceCost,
    duel::{DefendOutcome, DuelState, IncomingAttack},
};
use foreplay_ir::{IrNode, IrScene, IrValue};
use foreplay_rpg::{
    Inventory, ItemCatalog, ItemCategory, ItemDef, ItemRarity, ItemStack, QuestDef, QuestLog,
    QuestObjective, QuestReward, SaveLedger,
};

pub(super) const SCENE: &str = include_str!("../../../../templates/ember-garden/ember_garden.fscn");
const QUEST: &str = "moonwell";
const SEED: &str = "ember_seed";
const CHARM: &str = "dawn_charm";
const COST: f64 = 15.0;
const REACH: f32 = 2.3;
const RANGE: f32 = 6.5;
const PICKUP: f32 = 1.7;
const WINDUP: u32 = 48;
const PERIOD: u32 = 120;

struct Wisp {
    pos: Vec3,
    duel: DuelState,
    countdown: u32,
    harvested: bool,
    flash: u32,
}

#[derive(Default)]
struct Record {
    spells: u64,
    pulses: u64,
    cooldowns: u64,
    depleted: u64,
    hits: u64,
    blocks: u64,
    deflects: u64,
}

pub struct Adventure {
    pos: Vec3,
    facing: f32,
    shrine: Vec3,
    hero: DuelState,
    wisps: Vec<Wisp>,
    magic: AbilitySystemComponent,
    inventory: Inventory,
    catalog: ItemCatalog,
    log: QuestLog,
    ledger: SaveLedger,
    stats: Record,
    burst: Option<(Vec3, Vec3, bool, u32)>,
    hurt: u32,
}

pub(super) fn ability(
    id: &str,
    cooldown_ticks: u32,
    costs: Vec<ResourceCost>,
) -> GameplayAbilitySpec {
    GameplayAbilitySpec {
        id: id.into(),
        ability_level: 1,
        ability_tags: GameplayTagContainer::from_strs(&["Ability.Garden"]),
        activation_required_tags: Default::default(),
        activation_blocked_tags: Default::default(),
        cancel_abilities_with_tags: Default::default(),
        cooldown_ticks,
        cooldown_tags: Default::default(),
        costs,
        frame_data: AbilityFrameData {
            active_ticks: 1,
            recovery_ticks: 14,
            ..Default::default()
        },
        on_activate_effects: vec![],
        event_triggers: vec![],
        effect_containers: Default::default(),
    }
}

fn ground(p: Vec3) -> Vec3 {
    p.with_y(super::terrain::offset(super::Game::Adventure, p.x, p.z))
}

fn position(node: &IrNode) -> Result<Vec3, String> {
    match node.properties.get("position") {
        Some(IrValue::Vec3(v)) if Vec3::from_array(*v).is_finite() => {
            Ok(ground(Vec3::from_array(*v)))
        }
        _ => Err(format!("{} needs a position", node.name)),
    }
}

fn stat(node: &IrNode, key: &str) -> Result<u32, String> {
    match node.properties.get(key) {
        Some(IrValue::I64(v)) if (1..=10000).contains(v) => Ok(*v as u32),
        _ => Err(format!("{} needs a positive {key}", node.name)),
    }
}

impl Adventure {
    pub const TICKS: u64 = 1200;
    pub const CONTROLS: &'static str =
        "WASD Move | Space Pulse +mana | F Cast | Shift Guard | G Collect / plant";

    pub fn new() -> Result<Self, String> {
        let scene = IrScene::from_fscn_str(SCENE).map_err(|e| e.to_string())?;
        let find = |group: &str| {
            scene
                .nodes
                .values()
                .find(|n| n.groups.iter().any(|g| g == group))
                .ok_or_else(|| format!("Missing {group}"))
        };
        let keeper = find("hero")?;
        let garden = find("garden")?;
        let mut wisps = Vec::new();
        for enemy in scene
            .nodes
            .values()
            .filter(|n| n.groups.iter().any(|g| g == "enemies"))
        {
            wisps.push(Wisp {
                pos: position(enemy)?,
                duel: DuelState::new(
                    stat(enemy, "gas_health")?.into(),
                    Default::default(),
                    Default::default(),
                ),
                countdown: WINDUP,
                harvested: false,
                flash: 0,
            });
        }
        if wisps.len() != 2 {
            return Err("The garden needs two wisps".into());
        }
        let mut attributes = AttributeSet::new();
        let mana = stat(keeper, "gas_mana")?.into();
        attributes.define("Mana", mana, 0.0, mana);
        let mut magic = AbilitySystemComponent::new(attributes);
        magic.grant_ability(ability("pulse", 37, vec![]));
        magic.grant_ability(ability(
            "bloom",
            60,
            vec![ResourceCost {
                attribute: "Mana".into(),
                amount: COST,
            }],
        ));
        let mut catalog = ItemCatalog::new();
        for (id, name) in [(SEED, "Ember seed"), (CHARM, "Dawn charm")] {
            catalog.register(ItemDef {
                id: id.into(),
                name: name.into(),
                category: ItemCategory::Quest,
                rarity: ItemRarity::Rare,
                max_stack: 2,
                weight: 0.1,
                equip_slot: None,
                equip_effects: vec![],
                granted_ability: None,
            });
        }
        let mut log = QuestLog::new();
        log.accept(QuestDef {
            id: QUEST.into(),
            title: "Rekindle the moonwell".into(),
            prerequisites: vec![],
            objectives: [
                ("free", "Free both wisps"),
                ("gather", "Recover both seeds"),
            ]
            .into_iter()
            .map(|(id, description)| QuestObjective {
                id: id.into(),
                description: description.into(),
                required_count: 2,
                current_count: 0,
            })
            .collect(),
            reward: QuestReward {
                xp: stat(garden, "reward_xp")?.into(),
                gold: stat(garden, "reward_gold")?.into(),
                items: vec![ItemStack {
                    item_id: CHARM.into(),
                    quantity: 1,
                }],
                grant_tags: vec![],
            },
        })
        .map_err(|e| e.to_string())?;
        Ok(Self {
            pos: position(keeper)?,
            facing: 0.0,
            shrine: position(find("shrine")?)?,
            hero: DuelState::new(
                stat(keeper, "gas_health")?.into(),
                Default::default(),
                Default::default(),
            ),
            wisps,
            magic,
            inventory: Inventory::new(3, 1.0),
            catalog,
            log,
            ledger: SaveLedger::new(),
            stats: Record::default(),
            burst: None,
            hurt: 0,
        })
    }

    fn mana(&self) -> f64 {
        self.magic.attributes.current("Mana").unwrap_or(0.0)
    }
    fn level(&self) -> u32 {
        1 + (self.ledger.xp / 100) as u32
    }
    fn nearest(&self, alive: bool) -> Option<usize> {
        self.wisps
            .iter()
            .enumerate()
            .filter(|(_, w)| !w.harvested && (w.duel.hp > 0.0) == alive)
            .min_by(|(_, a), (_, b)| {
                self.pos
                    .distance_squared(a.pos)
                    .total_cmp(&self.pos.distance_squared(b.pos))
            })
            .map(|(i, _)| i)
    }

    fn interact(&mut self) {
        if let Some(i) = self.nearest(false)
            && self.pos.distance(self.wisps[i].pos) <= PICKUP
        {
            self.inventory
                .add_item(SEED, 1, &self.catalog)
                .expect("two quest items fit");
            self.wisps[i].harvested = true;
            self.log
                .advance_objective(QUEST, "gather", 1)
                .expect("active gather objective");
        }
        if self.pos.distance(self.shrine) > PICKUP || self.inventory.count(SEED) != 2 {
            return;
        }
        if let Ok(reward) = self.log.complete(QUEST)
            && self.ledger.grant_once(QUEST)
        {
            self.inventory.remove_item(SEED, 2).expect("checked seeds");
            self.ledger.xp += reward.xp;
            self.ledger.gold += reward.gold;
            for item in reward.items {
                self.inventory
                    .add_item(&item.item_id, item.quantity, &self.catalog)
                    .expect("reward fits");
            }
            let rank = self.level();
            self.magic
                .granted_abilities
                .get_mut("bloom")
                .expect("granted spell")
                .ability_level = rank;
            self.hero.max_hp += 10.0 * f64::from(rank - 1);
            self.hero.hp = self.hero.max_hp;
        }
    }

    fn attack(&mut self, spell: bool) {
        let Some(i) = self.nearest(true) else {
            return;
        };
        let target = self.wisps[i].pos;
        if self.pos.distance(target) > if spell { RANGE } else { REACH } {
            return;
        }
        let id = if spell { "bloom" } else { "pulse" };
        match self.magic.try_activate(id) {
            Ok(()) => {}
            Err(AbilityError::OnCooldown(..)) => {
                self.stats.cooldowns += 1;
                return;
            }
            Err(AbilityError::InsufficientResource(..)) => {
                self.stats.depleted += 1;
                return;
            }
            Err(_) => return,
        }
        let delta = target - self.pos;
        self.facing = (-delta.x).atan2(-delta.z);
        let damage = if spell {
            self.stats.spells += 1;
            28.0 * f64::from(self.magic.granted_abilities[id].ability_level)
        } else {
            self.stats.pulses += 1;
            self.magic.apply_effect(GameplayEffect {
                id: "resonance".into(),
                duration: EffectDuration::Instant,
                modifiers: vec![AttributeModifier {
                    attribute: "Mana".into(),
                    op: ModifierOp::Add,
                    magnitude: 10.0,
                }],
                granted_tags: Default::default(),
                max_stacks: 1,
                period_ticks: None,
            });
            18.0
        };
        let w = &mut self.wisps[i];
        w.duel.resolve_incoming_attack(
            &IncomingAttack {
                hp_damage: damage,
                posture_damage: 15.0,
                ..Default::default()
            },
            None,
        );
        w.flash = 14;
        self.burst = Some((self.pos, target, spell, 18));
        if w.duel.hp <= 0.0 {
            self.log
                .advance_objective(QUEST, "free", 1)
                .expect("active wisp objective");
        }
    }

    fn encounters(&mut self) {
        for w in &mut self.wisps {
            if w.duel.hp <= 0.0 {
                continue;
            }
            w.duel.step_tick();
            w.flash = w.flash.saturating_sub(1);
            let toward = self.pos - w.pos;
            let distance = toward.length();
            if distance > RANGE {
                continue;
            }
            if distance > 1.5 {
                w.pos = ground(w.pos + toward.normalize() * 0.019);
            }
            if distance > REACH {
                w.countdown = w.countdown.max(WINDUP);
                continue;
            }
            w.countdown -= 1;
            if w.countdown > 0 {
                continue;
            }
            w.countdown = PERIOD;
            match self.hero.resolve_incoming_attack(
                &IncomingAttack {
                    hp_damage: 20.0,
                    block_chip_ratio: 0.1,
                    ..Default::default()
                },
                Some(&mut w.duel.posture),
            ) {
                DefendOutcome::PerfectDeflect { .. } => {
                    self.stats.deflects += 1;
                    w.countdown += 45;
                }
                DefendOutcome::LateBlock { .. } => self.stats.blocks += 1,
                DefendOutcome::DirectHit { .. } => {
                    self.stats.hits += 1;
                    self.hurt = 22;
                }
            }
        }
    }
}

impl Trial for Adventure {
    fn finished(&self) -> bool {
        self.hero.hp <= 0.0 || self.log.is_completed(QUEST)
    }

    fn step(&mut self, input: LabInput) {
        if self.finished() {
            return;
        }
        self.hero.step_tick();
        self.magic.step_tick();
        self.magic.events.clear();
        self.hurt = self.hurt.saturating_sub(1);
        if let Some((_, _, _, ttl)) = &mut self.burst {
            *ttl -= 1;
            if *ttl == 0 {
                self.burst = None;
            }
        }
        if input.modifier && !self.hero.posture.is_guarding() {
            self.hero.posture.start_guard();
        }
        if !input.modifier {
            self.hero.posture.release_guard();
        }
        let v = Vec3::new(input.right, 0.0, -input.forward).clamp_length_max(1.0);
        if v.is_finite() && v.length_squared() > 0.0 {
            let normal = super::terrain::normal(super::Game::Adventure, self.pos.x, self.pos.z);
            let tangent = (v - normal * normal.dot(v)).normalize_or_zero() * v.length();
            self.pos = ground(
                (self.pos + tangent * if input.modifier { 0.023 } else { 0.05 })
                    .clamp(Vec3::new(-6.0, -2.0, -17.0), Vec3::new(6.0, 2.0, 11.0)),
            );
            self.facing = (-v.x).atan2(-v.z);
        }
        if !input.modifier && (input.primary || input.secondary) {
            self.attack(input.secondary);
        }
        self.encounters();
        if input.interact && self.hero.hp > 0.0 {
            self.interact();
        }
    }

    fn script(&self, _tick: u64) -> LabInput {
        let mut input = LabInput::default();
        let (target, stop) = if let Some(i) = self.nearest(false) {
            input.interact = true;
            (self.wisps[i].pos, 1.0)
        } else if let Some(i) = self.nearest(true) {
            let w = &self.wisps[i];
            if self.stats.depleted == 0 {
                input.secondary = true;
            } else if self.stats.hits > 0 && self.stats.deflects == 0 {
                input.modifier = w.countdown <= 5;
            } else if self.stats.deflects > 0 {
                input.secondary =
                    self.mana() >= COST && !self.magic.cooldowns.contains_key("bloom");
                input.primary = !input.secondary;
                input.modifier = w.countdown <= 5;
            }
            (w.pos, 1.5)
        } else {
            input.interact = true;
            (self.shrine, 1.0)
        };
        let delta = target - self.pos;
        if delta.length() > stop {
            let unit = delta.normalize();
            input.forward = -unit.z;
            input.right = unit.x;
        }
        input
    }

    fn view(&self) -> LabView {
        self.garden_view()
    }

    fn state_hash(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        let mut add = |v: u64| {
            h = (h ^ v).wrapping_mul(0x100000001b3);
        };
        for v in [
            self.hero.tick,
            self.hero.hp.to_bits(),
            self.mana().to_bits(),
            self.ledger.xp,
            self.ledger.gold,
            self.inventory.count(SEED) as u64,
            self.inventory.count(CHARM) as u64,
            self.stats.spells,
            self.stats.pulses,
            self.stats.hits,
            self.stats.deflects,
            self.stats.blocks,
            self.stats.cooldowns,
            self.stats.depleted,
            self.hero.posture.is_guarding() as u64,
        ] {
            add(v);
        }
        for key in ["pulse", "bloom"] {
            add(self.magic.cooldowns.get(key).copied().unwrap_or(0) as u64);
        }
        for p in std::iter::once(self.pos).chain(self.wisps.iter().map(|w| w.pos)) {
            add(u64::from(p.x.to_bits()));
            add(u64::from(p.z.to_bits()));
        }
        for w in &self.wisps {
            add(w.duel.hp.to_bits());
            add(w.countdown as u64);
            add(w.harvested as u64);
        }
        h
    }

    fn verify(&self) -> Result<String, String> {
        if !self.log.is_completed(QUEST)
            || !self.ledger.has_granted(QUEST)
            || self.level() < 2
            || self.inventory.count(CHARM) != 1
            || self.inventory.count(SEED) != 0
            || self.hero.hp <= 0.0
            || self.wisps.iter().any(|w| !w.harvested || w.duel.hp > 0.0)
        {
            return Err("Return both seeds to the moonwell".into());
        }
        Ok(format!(
            "2 wisps, {} pulses, {} spells, {} deflects, {} XP, {} gold, level {}, Dawn charm",
            self.stats.pulses,
            self.stats.spells,
            self.stats.deflects,
            self.ledger.xp,
            self.ledger.gold,
            self.level()
        ))
    }
}

impl Adventure {
    fn garden_view(&self) -> LabView {
        use Shape::*;
        let completed = self.log.is_completed(QUEST);
        let failed = self.hero.hp <= 0.0;
        let hero = self.pos + Vec3::Y * 0.9;
        let mut items = vec![Item::new(
            Box,
            Vec3::new(0.0, -0.3, -3.0),
            Vec3::new(17.0, 0.6, 32.0),
            0x31695a,
        )];
        for i in 0..15 {
            let z = 10.5 - 2.0 * i as f32;
            items.push(Item::new(
                Box,
                Vec3::new(0.0, 0.01, z),
                Vec3::new(5.0, 0.04, 1.92),
                if i % 2 == 0 { 0x809d88 } else { 0x749784 },
            ));
            for side in [-1.0, 1.0] {
                let x = side * 7.2;
                if i % 2 == 0 {
                    items.push(Item::new(
                        Tree,
                        Vec3::new(x, 2.0, z),
                        Vec3::new(2.6, 4.0, 2.6),
                        if i % 4 == 0 { 0xc86b42 } else { 0xe29952 },
                    ));
                } else {
                    items.push(Item::new(
                        Crystal,
                        Vec3::new(x, 0.65, z),
                        Vec3::new(0.55, 1.3, 0.55),
                        0xffc957,
                    ));
                }
            }
        }
        let color = if completed { 0xffdc62 } else { 0x72f5e0 };
        items.push(Item::new(
            Box,
            self.shrine + Vec3::Y * 0.3,
            Vec3::new(2.8, 0.6, 1.5),
            0x264054,
        ));
        items.push(Item::new(
            Ring,
            self.shrine + Vec3::Y * 2.25,
            Vec3::splat(3.0),
            color,
        ));
        items.push(Item::new(
            Crystal,
            self.shrine + Vec3::Y * 2.25,
            Vec3::splat(1.0),
            color,
        ));
        items.push(
            Item::new(
                Hero,
                hero,
                Vec3::new(0.85, 1.8, 0.65),
                if self.hurt > 0 { 0xff6254 } else { 0x48d8eb },
            )
            .rotated(Quat::from_rotation_y(self.facing))
            .gesturing(if self.hero.posture.is_guarding() {
                super::api::Gesture::Guard
            } else if self.burst.is_some() {
                super::api::Gesture::Cast
            } else {
                super::api::Gesture::Moving
            }),
        );
        if self.hero.posture.is_guarding() {
            items.push(Item::new(Ring, hero, Vec3::splat(2.4), 0x92f7ff));
        }
        for (i, w) in self.wisps.iter().enumerate() {
            if w.harvested {
                continue;
            }
            let p = w.pos + Vec3::Y * 0.9;
            if w.duel.hp <= 0.0 {
                items.push(Item::new(Crystal, p, Vec3::new(0.85, 1.4, 0.85), 0xffe754));
                continue;
            }
            let warn = w.countdown <= WINDUP && w.pos.distance(self.pos) <= REACH;
            let facing = self.pos - w.pos;
            let tint = if w.flash > 0 {
                0xffffff
            } else if i == 0 {
                0xd2533d
            } else {
                0x9650c9
            };
            items.push(
                Item::new(Rival, p, Vec3::new(1.0, 1.8, 0.8), tint)
                    .rotated(Quat::from_rotation_y((-facing.x).atan2(-facing.z))),
            );
            let hp = (w.duel.hp / w.duel.max_hp) as f32;
            items.push(Item::new(
                Box,
                p + Vec3::Y * 1.4,
                Vec3::new(1.55 * hp, 0.14, 0.13),
                0xff554d,
            ));
            if warn {
                items.push(Item::new(
                    Ring,
                    p,
                    Vec3::splat(2.0 + w.countdown as f32 * 0.025),
                    0xff5225,
                ));
            }
        }
        if let Some((from, to, spell, ttl)) = self.burst {
            let t = 1.0 - ttl as f32 / 18.0;
            let p = from.lerp(to, t) + Vec3::Y;
            if spell {
                items.push(Item::new(Sphere, p, Vec3::splat(0.55), 0x99ecff));
                items.push(Item::new(Ring, p, Vec3::splat(1.0 + t), 0x329eea));
            } else {
                items.push(Item::new(Ring, p, Vec3::splat(0.6 + t * 2.0), 0xfbe18b));
            }
        }
        let seeds = self.inventory.count(SEED);
        let objective = if failed {
            "The garden faded. Restart to try again.".into()
        } else if completed {
            "Moonwell awakened! Dawn charm acquired.".into()
        } else if let Some(i) = self.nearest(false) {
            format!(
                "G  Collect the golden seed  {:.1} m",
                self.pos.distance(self.wisps[i].pos)
            )
        } else if let Some(i) = self.nearest(true) {
            let w = &self.wisps[i];
            let d = self.pos.distance(w.pos);
            if d <= REACH && w.countdown <= self.hero.posture.deflect_window_ticks {
                "Impact! Tap Shift to deflect".into()
            } else if d <= REACH && w.countdown <= WINDUP {
                "Hold Shift to block or tap just before impact".into()
            } else if d > RANGE {
                format!("Move toward the next wisp  {d:.1} m")
            } else if self.mana() < COST {
                "Close in and pulse with Space to recover mana".into()
            } else {
                "F  Cast Bloom  /  Space  Pulse up close".into()
            }
        } else {
            format!(
                "G  Plant both seeds at the moonwell  {:.1} m",
                self.pos.distance(self.shrine)
            )
        };
        let status = if completed {
            format!(
                "Level {}   +{} XP    +{} gold    +10 max HP",
                self.level(),
                self.ledger.xp,
                self.ledger.gold
            )
        } else {
            format!(
                "Seeds {seeds}/2   HP {:.0}   Mana {:.0}   Bloom {:.1}s   Deflects {}",
                self.hero.hp,
                self.mana(),
                self.magic.cooldowns.get("bloom").copied().unwrap_or(0) as f32 / 120.0,
                self.stats.deflects
            )
        };
        LabView {
            focus: hero + Vec3::NEG_Z * 1.3,
            forward: Vec3::NEG_Z,
            distance: 8.8,
            items,
            objective,
            status,
            bars: [
                ("HP", (self.hero.hp / self.hero.max_hp) as f32),
                (
                    "Mana",
                    (self.mana() / self.magic.attributes.effective_max("Mana").unwrap()) as f32,
                ),
            ],
            completed,
            failed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn garden_replay_completes_both_objectives_once() {
        let mut trial = Adventure::new().unwrap();
        let mut replay = Adventure::new().unwrap();
        assert!(trial.log.complete(QUEST).is_err());
        assert!(trial.verify().is_err());
        let mut both = false;
        for tick in 0..Adventure::TICKS {
            let input = trial.script(tick);
            trial.step(input);
            replay.step(input);
            assert_eq!(trial.state_hash(), replay.state_hash());
            both |= trial.inventory.count(SEED) == 2;
            if tick % 30 == 0 {
                let v = trial.view();
                assert!(v.objective.len() <= 60 && v.status.len() <= 75);
                assert!(v.bars.iter().all(|(_, ratio)| (0.0..=1.0).contains(ratio)));
            }
        }
        println!(
            "{} at tick {}, hash {:016x}",
            trial.verify().unwrap(),
            trial.hero.tick,
            trial.state_hash()
        );
        assert!(both && trial.stats.spells >= 2 && trial.stats.pulses > 0);
        assert!(trial.stats.hits > 0 && trial.stats.deflects > 0);
        assert!(trial.stats.cooldowns > 0 && trial.stats.depleted > 0);
        assert_eq!(
            (trial.ledger.xp, trial.ledger.gold, trial.hero.max_hp),
            (120, 32, 110.0)
        );
        assert_eq!(trial.magic.granted_abilities["bloom"].ability_level, 2);
        let hash = trial.state_hash();
        trial.step(LabInput {
            interact: true,
            ..Default::default()
        });
        assert_eq!(trial.state_hash(), hash);
        assert!(trial.log.complete(QUEST).is_err());
    }

    #[test]
    fn bloom_spends_mana_and_needs_recovery() {
        let mut trial = Adventure::new().unwrap();
        let cast = LabInput {
            secondary: true,
            ..Default::default()
        };
        trial.step(cast);
        assert_eq!((trial.mana(), trial.wisps[0].duel.hp), (15.0, 62.0));
        for _ in 0..59 {
            trial.step(cast);
        }
        assert_eq!((trial.mana(), trial.stats.spells), (15.0, 1));
        trial.step(cast);
        for _ in 0..60 {
            trial.step(cast);
        }
        assert_eq!(
            (trial.stats.spells, trial.mana(), trial.wisps[0].duel.hp),
            (2, 0.0, 34.0)
        );
        assert_eq!(trial.stats.depleted, 1);
    }

    #[test]
    fn late_guard_reduces_damage_and_idle_loses() {
        let mut guarded = Adventure::new().unwrap();
        let mut idle = Adventure::new().unwrap();
        for _ in 0..300 {
            guarded.step(LabInput {
                modifier: true,
                ..Default::default()
            });
            idle.step(LabInput::default());
        }
        assert_eq!((guarded.hero.hp, idle.hero.hp), (98.0, 80.0));
        assert_eq!(guarded.stats.blocks, 1);
        for _ in 0..600 {
            idle.step(LabInput::default());
        }
        assert!(idle.view().failed);
        assert!(!idle.ledger.has_granted(QUEST));
    }
}
