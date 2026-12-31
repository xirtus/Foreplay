//! `foreplay-rpg`: Lean, deterministic Bevy `0.20` ECS RPG toolkit.
//!
//! Synthesizes Hyper Gamedev Suite, Moore's RPG, and TekkaJem's renderer-free RPG ledger
//! atop `foreplay-abilities` (GAS) and `foreplay-ir` (`FeelSpecKnob`).
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

pub mod building_survival;
pub mod crafting;
pub mod factory_waves;
pub mod hyper_items;
pub mod inventory;
pub mod kotor_immersive;
pub mod loot;
pub mod moore_story;
pub mod perks_upgrades;
pub mod progression;
pub mod quest;
pub mod save;
pub mod settlement;
pub mod spatial_grid;
pub mod turn_combat;

pub(crate) mod digest {
    const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Fnv1a64(u64);

    impl Fnv1a64 {
        #[inline]
        pub(crate) const fn new() -> Self {
            Self(FNV1A_OFFSET_BASIS)
        }

        #[inline]
        pub(crate) fn write_bytes(&mut self, bytes: &[u8]) {
            let mut h = self.0;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(FNV1A_PRIME);
            }
            self.0 = h;
        }

        #[inline]
        pub(crate) fn write_bool(&mut self, v: bool) {
            self.write_bytes(&[u8::from(v)]);
        }

        #[inline]
        pub(crate) fn write_u8(&mut self, v: u8) {
            self.write_bytes(&[v]);
        }

        #[inline]
        pub(crate) fn write_u16(&mut self, v: u16) {
            self.write_bytes(&v.to_le_bytes());
        }

        #[inline]
        pub(crate) fn write_u32(&mut self, v: u32) {
            self.write_bytes(&v.to_le_bytes());
        }

        #[inline]
        pub(crate) fn write_i32(&mut self, v: i32) {
            self.write_bytes(&v.to_le_bytes());
        }

        #[inline]
        pub(crate) fn write_u64(&mut self, v: u64) {
            self.write_bytes(&v.to_le_bytes());
        }

        #[inline]
        pub(crate) fn write_usize(&mut self, v: usize) {
            self.write_u64(v as u64);
        }

        #[inline]
        pub(crate) fn write_f32(&mut self, v: f32) {
            let bits = if v == 0.0 {
                0.0_f32.to_bits()
            } else if v.is_nan() {
                0x7fc0_0000
            } else {
                v.to_bits()
            };
            self.write_bytes(&bits.to_le_bytes());
        }

        #[inline]
        pub(crate) fn write_f64(&mut self, v: f64) {
            let bits = if v == 0.0 {
                0.0_f64.to_bits()
            } else if v.is_nan() {
                0x7ff8_0000_0000_0000
            } else {
                v.to_bits()
            };
            self.write_bytes(&bits.to_le_bytes());
        }

        #[inline]
        pub(crate) fn write_str(&mut self, s: &str) {
            self.write_usize(s.len());
            self.write_bytes(s.as_bytes());
        }

        #[inline]
        pub(crate) const fn finish(self) -> u64 {
            self.0
        }
    }
}

use std::collections::BTreeMap;

use foreplay_abilities::{GameplayAbilitySpec, GameplayEffect};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use building_survival::{
    BuildGraphConfig, BuildGridGraph, BuildMaterial, BuildPiece, BuildPieceKind,
    BuildPiecePlacement, BuildingSurvivalError, BuybackEntry, CardinalDir, ClothingInsulation,
    CollapseReport, CollapsedPiece, CornerDir, CropPlot, CropSpec, CropStage, CropTickOutcome,
    DEFAULT_MIN_STABILITY, DamageOutcome, DynamicVendorShop, EdgeAxis, FactionProfile,
    FactionStandingMatrix, FastTravelBeacon, FastTravelNetwork, GridCoord, HeatSource,
    METAL_STABILITY_LOSS, PerishableEntry, PerishableTracker, ReputationChangeReport,
    ReputationDelta, ReputationTier, STONE_STABILITY_LOSS, SnapSlot, SpoilageReport, SpoilageState,
    StoragePreservation, SurvivalConfig, SurvivalVitals, ThermalState, TradeReceipt, TravelContext,
    TravelQuote, TravelReceipt, VendorStockEntry, WOOD_STABILITY_LOSS, WeatherExposure,
    WeatherKind,
};
pub use crafting::{CraftingRecipe, CraftingRegistry, RecipeIngredient};
pub use factory_waves::{
    AnalyticalTier3Report, BeltEntry, BeltLink, BeltTier, BeltTransportLine,
    DEFAULT_ANALYTICAL_TICKS_PER_SEC, EnemyArchetype, FactoryError, FactoryNetwork, FactoryRecipe,
    FactoryTickReport, GeneratorKind, HordeWaveDirector, MachineKind, MachineNode,
    MachineSleepBitset, ProductionState, ResearchCategory, ScoreEvent, ScorestreakConfig,
    ScorestreakReward, ScorestreakTracker, ScorestreakUnlockEvent, SpawnCommand, TechNode,
    TechResearchTree, WaveConfig, WaveEvent, WavePhase,
};
pub use inventory::{EquipSlot, EquipmentSlots, Inventory, ItemStack};
pub use kotor_immersive::{
    AttackResolutionRecord, AugBodySlot, AugCanisterSlot, AugmentationKind, BioAugmentationBank,
    BioEnergyTickReport, CameraCutSpec, CameraShotPreset, CinematicDlgSession,
    CoopDialogueVoteConfig, CoopVoteTieBreak, D20AttackOutcome, D20CombatRoundQueue,
    D20CombatantStats, D20RoundTickReport, DEFAULT_COMBAT_ROUND_SECS, DEFAULT_MAX_COMBAT_QUEUE,
    DialogueVoteTally, DlgEntryNode, DlgReplyOption, IceHackingGrid, IceNode, IceNodeKind,
    IceNodeStatus, IceOutcome, IceProbeStep, KotorImmersiveError, KotorSkill, QueuedCombatAction,
    QueuedCombatActionKind, SaveKind, SavingThrowBonuses, SavingThrowRecord, SkillCheckGate,
    TWODA_DELETED_CELL, TwoDaTable,
};
pub use loot::{DeterministicRng, LootEntry, LootTable, sanitize_spawn_chance};
pub use perks_upgrades::{
    ActiveVisualAttachment, EquipmentVisualMount, GearAttributeMapping, GearUpgradeTable,
    NonlinearCurveParams, PerkDefinition, PerkRegistry, PerkSlotColor, PerkSocket,
    PerkUpgradeError, SocketAttachmentSpec, SynthesizedPerkLoadout, UpgradeAttemptOutcome,
    UpgradeCurveStats, UpgradeMaterialCost, UpgradeTierSpec, UpgradeableItem,
    VisualSocketTransition, WeaponDrawState,
};
pub use progression::{
    HYPER_BASE_XP_THRESHOLD, HYPER_CHARACTER_SKILL_TAG, HYPER_INTERVAL_COUNT, HYPER_MAX_LEVEL,
    HYPER_POINT_INCREMENTS, HYPER_SKILL_TRACK_COUNT, HYPER_SKILL_TRACKS, HYPER_START_LEVEL,
    HYPER_XP_CURVE_STEP, HYPER_XP_CURVE_THRESHOLDS, HYPER_XP_GROWTH_FACTOR, HyperSkillTrack,
    LevelError, LevelManager, PointPoolKind, SkillTrackState, XpAwardOutcome,
    compute_hyper_xp_thresholds,
};
pub use quest::{
    DialogueChoice, DialogueCondition, DialogueContext, DialogueGraph, DialogueNode, QuestDef,
    QuestLog, QuestObjective, QuestReward, QuestState, QuestStatus,
};
pub use save::{RpgSavePayload, SaveLedger};
pub use spatial_grid::{
    GridPlacement, QUICKBAR_SLOTS, SpatialGridError, SpatialGridInventory, SpatialItemInstance,
    SpatialItemSpec,
};
pub use turn_combat::{
    AffinityResolution, AttackKind, CombatTeam, CombatantTurnState, CtbTurnTimeline, Element,
    ElementalAffinity, ElementalAffinityMatrix, OverdriveGauge, PartyRow, PredictedTurn,
};

/// Errors returned by `foreplay-rpg` operations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum RpgError {
    #[error("unknown item `{0}` in item catalog")]
    UnknownItem(String),
    #[error("inventory full (max slots: {0})")]
    InventoryFull(usize),
    #[error("inventory weight limit exceeded ({current:.2} + {added:.2} > {max:.2})")]
    WeightExceeded { current: f64, added: f64, max: f64 },
    #[error("insufficient quantity of `{item_id}` (need {needed}, have {available})")]
    InsufficientItems {
        item_id: String,
        needed: u32,
        available: u32,
    },
    #[error("item `{item_id}` cannot be equipped in slot `{slot:?}`")]
    InvalidEquipSlot { item_id: String, slot: EquipSlot },
    #[error("unknown crafting recipe `{0}`")]
    UnknownRecipe(String),
    #[error("missing required tag `{0}` for recipe `{1}`")]
    MissingRequiredTag(String, String),
    #[error("quest `{0}` is already accepted or completed")]
    QuestAlreadyTracked(String),
    #[error("quest `{0}` is missing prerequisite `{1}`")]
    MissingPrerequisite(String, String),
    #[error("quest `{0}` not found")]
    UnknownQuest(String),
    #[error("quest `{0}` is not active")]
    QuestNotActive(String),
    #[error("objective `{1}` not found in quest `{0}`")]
    UnknownObjective(String, String),
    #[error("quest `{0}` has incomplete objectives")]
    QuestIncomplete(String),
    #[error("dialogue node `{0}` not found")]
    UnknownDialogueNode(String),
    #[error("dialogue choice `{1}` is unavailable or not found on node `{0}`")]
    UnavailableDialogueChoice(String, String),
    #[error("serialization error: {0}")]
    Serialization(String),
}

/// High-level item category used for deterministic sorting and filtering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ItemCategory {
    Weapon,
    Armor,
    Consumable,
    Material,
    Quest,
    Currency,
}

/// Item rarity tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ItemRarity {
    Common,
    Uncommon,
    Rare,
    Epic,
    Legendary,
}

/// Static item definition stored in `ItemCatalog`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ItemDef {
    pub id: String,
    pub name: String,
    pub category: ItemCategory,
    pub rarity: ItemRarity,
    pub max_stack: u32,
    pub weight: f64,
    #[serde(default)]
    pub equip_slot: Option<EquipSlot>,
    #[serde(default)]
    pub equip_effects: Vec<GameplayEffect>,
    #[serde(default)]
    pub granted_ability: Option<GameplayAbilitySpec>,
}

/// Deterministic item registry.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ItemCatalog {
    pub items: BTreeMap<String, ItemDef>,
}

impl ItemCatalog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, def: ItemDef) {
        self.items.insert(def.id.clone(), def);
    }

    pub fn get(&self, item_id: &str) -> Option<&ItemDef> {
        self.items.get(item_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_abilities::{
        AbilityFrameData, AbilitySystemComponent, AttributeModifier, AttributeSet, EffectDuration,
        GameplayTag, GameplayTagContainer, ModifierOp,
    };

    fn sample_catalog() -> ItemCatalog {
        let mut catalog = ItemCatalog::new();
        catalog.register(ItemDef {
            id: "iron_ore".into(),
            name: "Iron Ore".into(),
            category: ItemCategory::Material,
            rarity: ItemRarity::Common,
            max_stack: 20,
            weight: 1.5,
            equip_slot: None,
            equip_effects: vec![],
            granted_ability: None,
        });
        catalog.register(ItemDef {
            id: "wood_hilt".into(),
            name: "Oak Hilt".into(),
            category: ItemCategory::Material,
            rarity: ItemRarity::Common,
            max_stack: 10,
            weight: 0.5,
            equip_slot: None,
            equip_effects: vec![],
            granted_ability: None,
        });
        catalog.register(ItemDef {
            id: "iron_sword".into(),
            name: "Iron Longsword".into(),
            category: ItemCategory::Weapon,
            rarity: ItemRarity::Rare,
            max_stack: 1,
            weight: 4.0,
            equip_slot: Some(EquipSlot::MainHand),
            equip_effects: vec![GameplayEffect {
                id: "sword_atk_bonus".into(),
                duration: EffectDuration::Infinite,
                period_ticks: None,
                modifiers: vec![AttributeModifier {
                    attribute: "AttackPower".into(),
                    op: ModifierOp::Add,
                    magnitude: 15.0,
                }],
                granted_tags: GameplayTagContainer::from_strs(&["Gear.Weapon.Sword"]),
                max_stacks: 1,
            }],
            granted_ability: Some(GameplayAbilitySpec {
                id: "sword_cleave".into(),
                ability_level: 1,
                ability_tags: GameplayTagContainer::from_strs(&["Ability.Melee.Sword"]),
                activation_required_tags: GameplayTagContainer::new(),
                activation_blocked_tags: GameplayTagContainer::new(),
                cancel_abilities_with_tags: GameplayTagContainer::new(),
                cooldown_ticks: 12,
                cooldown_tags: GameplayTagContainer::new(),
                costs: vec![],
                frame_data: AbilityFrameData::default(),
                on_activate_effects: vec![],
                event_triggers: vec![],
                effect_containers: BTreeMap::new(),
            }),
        });
        catalog.register(ItemDef {
            id: "health_potion".into(),
            name: "Crimson Vial".into(),
            category: ItemCategory::Consumable,
            rarity: ItemRarity::Uncommon,
            max_stack: 5,
            weight: 0.4,
            equip_slot: Some(EquipSlot::Consumable1),
            equip_effects: vec![],
            granted_ability: None,
        });
        catalog
    }

    fn sample_asc() -> AbilitySystemComponent {
        let mut attrs = AttributeSet::new();
        attrs.define("Health", 100.0, 0.0, 1000.0);
        attrs.define("MaxHealth", 100.0, 1.0, 1000.0);
        attrs.bind_max_attribute("Health", "MaxHealth");
        attrs.define("AttackPower", 10.0, 0.0, 500.0);
        AbilitySystemComponent::new(attrs)
    }

    #[test]
    fn inventory_stacking_weight_sort_and_transfer() {
        let catalog = sample_catalog();
        let mut hero = Inventory::new(4, 20.0);
        let mut chest = Inventory::new(4, 50.0);

        hero.add_item("health_potion", 3, &catalog).unwrap();
        hero.add_item("iron_ore", 5, &catalog).unwrap();
        hero.add_item("health_potion", 4, &catalog).unwrap(); // splits into 5 + 2
        assert_eq!(hero.count("health_potion"), 7);
        assert_eq!(hero.slots.len(), 3);

        // Weight check: 7*0.4 (2.8) + 5*1.5 (7.5) = 10.3. Adding 10 iron_ore (+15.0) exceeds 20.0.
        let err = hero.add_item("iron_ore", 10, &catalog).unwrap_err();
        assert!(matches!(err, RpgError::WeightExceeded { .. }));
        assert_eq!(hero.count("iron_ore"), 5); // atomic rollback

        hero.sort_deterministic(&catalog);
        // Consumable comes before Material in ItemCategory ordering.
        assert_eq!(hero.slots[0].item_id, "health_potion");
        assert_eq!(hero.slots[0].quantity, 5);
        assert_eq!(hero.slots[1].item_id, "health_potion");
        assert_eq!(hero.slots[1].quantity, 2);
        assert_eq!(hero.slots[2].item_id, "iron_ore");

        hero.transfer(&mut chest, "iron_ore", 3, &catalog).unwrap();
        assert_eq!(hero.count("iron_ore"), 2);
        assert_eq!(chest.count("iron_ore"), 3);
    }

    #[test]
    fn equipment_applies_and_removes_gas_buffs_and_slotted_ability() {
        let catalog = sample_catalog();
        let mut inv = Inventory::new(8, 50.0);
        let mut equip = EquipmentSlots::new();
        let mut asc = sample_asc();

        inv.add_item("iron_sword", 1, &catalog).unwrap();
        equip
            .equip(
                EquipSlot::MainHand,
                "iron_sword",
                &mut inv,
                &mut asc,
                &catalog,
            )
            .unwrap();

        assert_eq!(inv.count("iron_sword"), 0);
        assert_eq!(asc.attributes.current("AttackPower"), Some(25.0));
        assert!(
            asc.effective_tags()
                .has_tag(&GameplayTag::new("Gear.Weapon.Sword"))
        );
        assert_eq!(asc.try_activate_slot("MainHand").unwrap(), "sword_cleave");

        let unequipped = equip
            .unequip(EquipSlot::MainHand, &mut inv, &mut asc, &catalog)
            .unwrap();
        assert_eq!(unequipped.as_deref(), Some("iron_sword"));
        assert_eq!(inv.count("iron_sword"), 1);
        assert_eq!(asc.attributes.current("AttackPower"), Some(10.0));
        assert!(
            !asc.effective_tags()
                .has_tag(&GameplayTag::new("Gear.Weapon.Sword"))
        );
        assert!(asc.try_activate_slot("MainHand").is_err());
    }

    #[test]
    fn crafting_atomic_verification_and_execution() {
        let catalog = sample_catalog();
        let mut inv = Inventory::new(8, 50.0);
        let mut registry = CraftingRegistry::new();
        registry.register(CraftingRecipe {
            id: "craft_iron_sword".into(),
            output_item_id: "iron_sword".into(),
            output_quantity: 1,
            ingredients: vec![
                RecipeIngredient {
                    item_id: "iron_ore".into(),
                    quantity: 3,
                },
                RecipeIngredient {
                    item_id: "wood_hilt".into(),
                    quantity: 1,
                },
            ],
            required_tags: GameplayTagContainer::from_strs(&["Station.Forge"]),
        });

        inv.add_item("iron_ore", 3, &catalog).unwrap();
        inv.add_item("wood_hilt", 1, &catalog).unwrap();

        let no_tags = GameplayTagContainer::new();
        assert!(matches!(
            registry.craft("craft_iron_sword", &mut inv, &no_tags, &catalog),
            Err(RpgError::MissingRequiredTag(_, _))
        ));
        assert_eq!(inv.count("iron_ore"), 3);

        let forge_tags = GameplayTagContainer::from_strs(&["Station.Forge"]);
        registry
            .craft("craft_iron_sword", &mut inv, &forge_tags, &catalog)
            .unwrap();
        assert_eq!(inv.count("iron_ore"), 0);
        assert_eq!(inv.count("wood_hilt"), 0);
        assert_eq!(inv.count("iron_sword"), 1);
    }

    #[test]
    fn quest_log_prerequisites_dialogue_and_save_ledger_roundtrip() {
        let catalog = sample_catalog();
        let mut inv = Inventory::new(10, 50.0);
        let mut equip = EquipmentSlots::new();
        let mut asc = sample_asc();
        let mut quests = QuestLog::new();
        let mut ledger = SaveLedger::new();

        // Idempotent grant_once ledger check.
        assert!(ledger.grant_once("chest:crypt_01"));
        assert!(!ledger.grant_once("chest:crypt_01"));
        assert!(ledger.has_granted("chest:crypt_01"));

        let q1 = QuestDef {
            id: "q_forge_blade".into(),
            title: "Forge Your First Blade".into(),
            prerequisites: vec![],
            objectives: vec![QuestObjective {
                id: "gather_ore".into(),
                description: "Gather 3 Iron Ore".into(),
                required_count: 3,
                current_count: 0,
            }],
            reward: QuestReward {
                xp: 150,
                gold: 50,
                items: vec![ItemStack {
                    item_id: "health_potion".into(),
                    quantity: 2,
                }],
                grant_tags: vec!["Title.ApprenticeSmith".into()],
            },
        };
        let q2 = QuestDef {
            id: "q_slay_warden".into(),
            title: "Slay the Crypt Warden".into(),
            prerequisites: vec!["q_forge_blade".into()],
            objectives: vec![],
            reward: QuestReward::default(),
        };

        assert!(matches!(
            quests.accept(q2.clone()),
            Err(RpgError::MissingPrerequisite(_, _))
        ));
        quests.accept(q1).unwrap();
        assert!(
            !quests
                .advance_objective("q_forge_blade", "gather_ore", 2)
                .unwrap()
        );
        assert!(
            quests
                .advance_objective("q_forge_blade", "gather_ore", 1)
                .unwrap()
        );
        let reward = quests.complete("q_forge_blade").unwrap();
        ledger.xp += reward.xp;
        ledger.gold += reward.gold;
        for stack in &reward.items {
            inv.add_item(&stack.item_id, stack.quantity, &catalog)
                .unwrap();
        }
        quests.accept(q2).unwrap();

        // Condition-gated dialogue.
        let mut graph = DialogueGraph::new();
        graph.add_node(DialogueNode {
            id: "blacksmith_root".into(),
            speaker: "Vela the Smith".into(),
            text: "Need steel for the crypt?".into(),
            choices: vec![
                DialogueChoice {
                    id: "claim_blessing".into(),
                    text: "Bless my blade.".into(),
                    next_node: Some("blacksmith_blessed".into()),
                    conditions: vec![
                        DialogueCondition::QuestCompleted("q_forge_blade".into()),
                        DialogueCondition::HasItem {
                            item_id: "health_potion".into(),
                            min_quantity: 1,
                        },
                    ],
                    set_ledger_key: Some("dialogue:vela_blessing".into()),
                },
                DialogueChoice {
                    id: "secret_option".into(),
                    text: "Speak of the sunken crown.".into(),
                    next_node: None,
                    conditions: vec![DialogueCondition::HasTag("Lore.SunkenCrown".into())],
                    set_ledger_key: None,
                },
            ],
        });

        let tags = asc.effective_tags();
        {
            let ctx = DialogueContext {
                actor_tags: &tags,
                inventory: &inv,
                quests: &quests,
                ledger: &ledger,
            };
            let choices = graph.available_choices("blacksmith_root", &ctx).unwrap();
            assert_eq!(choices.len(), 1);
            assert_eq!(choices[0].id, "claim_blessing");
        }
        let next = graph
            .select_choice(
                "blacksmith_root",
                "claim_blessing",
                &tags,
                &inv,
                &quests,
                &mut ledger,
            )
            .unwrap();
        assert_eq!(next.as_deref(), Some("blacksmith_blessed"));
        assert!(ledger.has_granted("dialogue:vela_blessing"));

        // Deterministic JSON save/load round-trip.
        let payload = RpgSavePayload {
            schema_version: 1,
            ledger,
            inventory: inv,
            equipment: equip.clone(),
            quests,
            abilities: asc.snapshot(),
        };
        let json1 = payload.to_json_deterministic().unwrap();
        let restored = RpgSavePayload::from_json(&json1).unwrap();
        let json2 = restored.to_json_deterministic().unwrap();
        assert_eq!(payload, restored);
        assert_eq!(json1, json2);
        equip.equipped.clear();
        asc.restore(restored.abilities);
        assert_eq!(asc.attributes.current("Health"), Some(100.0));
    }

    #[test]
    fn loot_table_deterministic_seeded_rolls() {
        let table = LootTable {
            id: "crypt_chest".into(),
            entries: vec![
                LootEntry {
                    item_id: "iron_ore".into(),
                    min_quantity: 1,
                    max_quantity: 3,
                    weight: 60,
                    spawn_chance: 1.0,
                },
                LootEntry {
                    item_id: "health_potion".into(),
                    min_quantity: 1,
                    max_quantity: 2,
                    weight: 30,
                    spawn_chance: 1.0,
                },
                LootEntry {
                    item_id: "iron_sword".into(),
                    min_quantity: 1,
                    max_quantity: 1,
                    weight: 10,
                    spawn_chance: 1.0,
                },
            ],
        };

        let roll_a = table.roll(0xDEAD_BEEF_CAFE_BABE, 5);
        let roll_b = table.roll(0xDEAD_BEEF_CAFE_BABE, 5);
        assert_eq!(roll_a, roll_b);
        assert_eq!(roll_a.len(), 5);
        for stack in &roll_a {
            assert!(stack.quantity >= 1);
        }
    }
}
