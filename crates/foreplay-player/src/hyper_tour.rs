// SPDX-License-Identifier: MPL-2.0
//! A walkthrough made entirely from ordinary Campaign commands. The walk
//! planner is a separate oracle, so dialogue, timing and payouts are tested
//! on an independent instance before the player ever sees the first frame.
use super::*;
use foreplay_player::hyper::session::{ALTERNATE, BACK, CONFIRM, INTERACT, INVENTORY, QUESTS};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Walk {
    Gates,
    Palette,
    Guard,
    Loadout,
    Starwheel,
    World,
    Bubbles,
    Hints,
    Relay,
    Yard,
    Salvage,
    Larder,
    Doe,
    Readout,
    Counters,
    Memory,
    Affiliation,
    Residents,
    Escort,
    Trail,
    Chime,
    Homestead,
    Focus,
    Pooling,
    Precache,
    Pack,
    Infirmary,
    Roll,
    Catch,
    Production,
    Replication,
    Sliding,
    Portals,
    Shortcuts,
    Clock,
    Network,
    Outline,
    Village,
    Loading,
    Survey,
    Distance,
    Footsteps,
    Perspective,
    Queue,
    Guides,
    Cinema,
    Roster,
    Pantry,
    Gathering,
    Swimming,
    Fitting,
    Foundry,
    Delivery,
    Circuits,
    Carpentry,
    Progression,
    Wardrobe,
    Expedition,
    Market,
    Workshop,
    Conversation,
    Scholar,
    Appearance,
    Training,
    Field,
    Library,
    Respawn,
    Outfitter,
    Information,
    Pickups,
    Builder,
    Barter,
    Landmarks,
    KeyQuest,
    Storage,
    Markers,
}
impl Walk {
    pub(super) fn parse(args: &[String]) -> Result<Option<Self>, String> {
        let mut mode = None;
        for arg in args {
            let m = match arg.as_str() {
                "--foundry" => Self::Foundry,
                "--fitting" => Self::Fitting,
                "--swimming" => Self::Swimming,
                "--gathering" => Self::Gathering,
                "--pantry" => Self::Pantry,
                "--roster" => Self::Roster,
                "--cinema" => Self::Cinema,
                "--guides" => Self::Guides,
                "--queue" => Self::Queue,
                "--perspective" => Self::Perspective,
                "--footsteps" => Self::Footsteps,
                "--distance" => Self::Distance,
                "--survey" => Self::Survey,
                "--loading" => Self::Loading,
                "--village" => Self::Village,
                "--outline" => Self::Outline,
                "--network" => Self::Network,
                "--clock" => Self::Clock,
                "--shortcuts" => Self::Shortcuts,
                "--portals" => Self::Portals,
                "--sliding" => Self::Sliding,
                "--replication" => Self::Replication,
                "--production" => Self::Production,
                "--catch" => Self::Catch,
                "--roll" => Self::Roll,
                "--infirmary" => Self::Infirmary,
                "--pack" => Self::Pack,
                "--precache" => Self::Precache,
                "--pooling" => Self::Pooling,
                "--trail" => Self::Trail,
                "--gates" => Self::Gates,
                "--guard" => Self::Guard,
                "--palette" => Self::Palette,
                "--starwheel" => Self::Starwheel,
                "--escort" => Self::Escort,
                "--chime" => Self::Chime,
                "--homestead" => Self::Homestead,
                "--focus" => Self::Focus,
                "--residents" => Self::Residents,
                "--affiliation" => Self::Affiliation,
                "--memory" => Self::Memory,
                "--counters" => Self::Counters,
                "--readout" => Self::Readout,
                "--doe" => Self::Doe,
                "--larder" => Self::Larder,
                "--salvage" => Self::Salvage,
                "--yard" => Self::Yard,
                "--relay" => Self::Relay,
                "--hints" => Self::Hints,
                "--bubbles" => Self::Bubbles,
                "--world" => Self::World,
                "--loadout" => Self::Loadout,
                "--delivery" => Self::Delivery,
                "--circuits" => Self::Circuits,
                "--carpentry" => Self::Carpentry,
                "--progression" => Self::Progression,
                "--wardrobe" => Self::Wardrobe,
                "--expedition" => Self::Expedition,
                "--market" => Self::Market,
                "--workshop" => Self::Workshop,
                "--conversation" => Self::Conversation,
                "--scholar" => Self::Scholar,
                "--appearance" => Self::Appearance,
                "--training" => Self::Training,
                "--field" => Self::Field,
                "--library" => Self::Library,
                "--respawn" => Self::Respawn,
                "--outfitter" => Self::Outfitter,
                "--information" => Self::Information,
                "--pickups" => Self::Pickups,
                "--builder" => Self::Builder,
                "--barter" => Self::Barter,
                "--landmarks" => Self::Landmarks,
                "--keyquest" => Self::KeyQuest,
                "--markers" => Self::Markers,
                "--storage" => Self::Storage,
                _ => continue,
            };
            if mode.replace(m).is_some() {
                return Err("Choose one guided walk".into());
            }
        }
        Ok(mode)
    }
    pub(super) fn wayfarer(self) -> bool {
        matches!(
            self,
            Self::Trail
                | Self::Homestead
                | Self::Chime
                | Self::Escort
                | Self::Starwheel
                | Self::Guard
                | Self::Gates
                | Self::Palette
        )
    }
    pub(super) fn standalone(self) -> bool {
        matches!(self, Self::Roster)
    }
    pub(super) fn start(self) -> &'static str {
        match self {
            Self::Foundry => "LI_Crafting",
            Self::Fitting => "LI_Equipment",
            Self::Swimming => "LI_Swimming",
            Self::Gathering => "LI_Save",
            Self::Pantry => "LI_Crafting",
            Self::Roster => "LI_OMF_Player_Manager",
            Self::Cinema => "LI_Sequences",
            Self::Guides => "LI_Guide",
            Self::Queue => "LI_Crafting",
            Self::Perspective => "LI_FirstPerson",
            Self::Footsteps => "LI_Footsteps",
            Self::Distance => "LI_Distance",
            Self::Survey => "LI_Ping",
            Self::Loading => "LI_LoadingScreens",
            Self::Village => "LI_Level_Instance_Manager",
            Self::Outline => "LI_Outliner",
            Self::Network => "LI_Network",
            Self::Clock => "LI_OMF_Session_Manager",
            Self::Shortcuts => "LI_Hotbar",
            Self::Portals => "LI_Save",
            Self::Sliding => "LI_Locomotion",
            Self::Replication => "LI_Replication",
            Self::Production => "LI_Crafting",
            Self::Catch => "LI_Locomotion",
            Self::Roll => "LI_Locomotion",
            Self::Infirmary => "LI_Attributes",
            Self::Pack => "LI_Vendors",
            Self::Precache => "LI_Precache",
            Self::Pooling | Self::Gates => "LI_Pooling",
            Self::Trail => "LI_Ragdoll",
            Self::Starwheel => "LI_Guide",
            Self::Escort => "LI_MapAndTravel",
            Self::Chime | Self::Guard => "LI_Ping",
            Self::Palette => "LI_Combat_Framework_Actions",
            Self::Homestead => "LI_Vendors",
            Self::Focus => "LI_Attributes",
            Self::Residents => "LI_BasicAI",
            Self::Affiliation => "LI_TeamAffiliation",
            Self::Memory => "LI_Memory",
            Self::Counters => "LI_ActorHealth",
            Self::Readout => "LI_AvatarContext",
            Self::Doe => "LI_Ragdoll",
            Self::Larder => "LI_Storage",
            Self::Salvage => "LI_LootChests",
            Self::Yard => "LI_InventoryCraftingHotbarLootChestVendor",
            Self::Relay => "LI_Event_Manager",
            Self::Hints => "LI_InputPrompt",
            Self::Bubbles => "LI_InformationBubbles",
            Self::World => "LI_WorldDialogue",
            Self::Loadout => "LI_Vendors",
            Self::Circuits => "LI_Interaction",
            Self::Progression => "LI_Levels",
            Self::Wardrobe => "LI_Equipment",
            Self::KeyQuest | Self::Market => "LI_Quests",
            Self::Workshop | Self::Builder => "LI_Crafting",
            Self::Conversation => "LI_Dialogue",
            Self::Markers | Self::Landmarks => "LI_MapAndTravel",
            Self::Storage => "LI_InventorySlot",
            Self::Barter | Self::Scholar | Self::Field | Self::Outfitter => "LI_Vendors",
            Self::Respawn => "8843",
            Self::Appearance => "LI_CharacterVisuals",
            Self::Training => "5434",
            Self::Information => "LI_Information",
            Self::Pickups => "LI_PickupRespawn",
            _ => "LI_GDS-C",
        }
    }
}
pub(super) struct Tour {
    pub(super) mode: Walk,
    pub(super) tape: Vec<Command>,
    pub(super) stages: Vec<(u32, String, u64)>,
}

impl Tour {
    fn stage(&mut self, game: &Campaign, name: &str) {
        self.stages
            .push((game.tick, name.to_owned(), game.digest()));
    }

    fn append(&mut self, game: &mut Campaign, c: Command) -> Result<(), String> {
        let p = game.player.position;
        game.step(c)?;
        if c.arrival.is_some()
            || p.distance(game.player.position) > 0.50
            || game.floor.blocked(game.player.position, 0.33)
        {
            return Err(format!("Invalid step during walk at tick {}", game.tick));
        }
        self.tape.push(c);
        Ok(())
    }

    fn wait(&mut self, game: &mut Campaign, ticks: u32) -> Result<(), String> {
        for _ in 0..ticks {
            self.append(game, Command::default())?;
        }
        Ok(())
    }

    fn press(&mut self, game: &mut Campaign, buttons: u32) -> Result<(), String> {
        self.append(
            game,
            Command {
                buttons,
                ..Default::default()
            },
        )
    }

    fn circuits(open: impl Fn() -> Result<Campaign, String>) -> Result<Self, String> {
        use foreplay_ir::IrValue;
        use foreplay_player::hyper_play::navigation::fixture_tour;
        let mut stops = std::collections::BTreeMap::new();
        let plan = fixture_tour(&mut open()?, |c, label| {
            stops.insert(c.tick as usize, label.to_owned());
        })?;
        let mut game = open()?;
        let mut tour = Self {
            mode: Walk::Circuits,
            tape: vec![],
            stages: vec![],
        };
        tour.stage(&game, "switches");
        for (i, c) in plan.iter().enumerate() {
            tour.append(&mut game, *c)?;
            if let Some(name) = stops.remove(&(i + 1)) {
                let export = if name == "gate" || name == "open" {
                    66
                } else {
                    106
                };
                let f = game
                    .play
                    .fixtures()
                    .find(|f| {
                        let n = &game.world.scene.nodes[&f.node];
                        n.properties.get("package_id") == Some(&IrValue::I64(1767))
                            && n.properties.get("export_id") == Some(&IrValue::I64(export))
                    })
                    .ok_or("Missing fixture target")?;
                let delta = f.pos - game.player.position;
                let angle = delta.x.atan2(-delta.z) - game.player.yaw;
                // Hold an identical camera through the cycle. A counter-turn
                // restores the simulated heading before walking the next leg.
                let angle = angle.sin().atan2(angle.cos());
                let turn = |x| Command {
                    look: [x, 0.],
                    ..Default::default()
                };
                tour.append(&mut game, turn(angle))?;
                tour.wait(&mut game, 132)?;
                tour.stage(&game, &name);
                tour.wait(&mut game, 120)?;
                if name != "open" {
                    tour.append(&mut game, turn(-angle))?;
                }
            }
        }
        if !stops.is_empty() {
            return Err("Missing fixture checkpoints".into());
        }
        tour.complete(&mut game)?;
        Ok(tour)
    }
    fn complete(&mut self, game: &mut Campaign) -> Result<(), String> {
        self.wait(game, (4 - self.tape.len() as u32 % 4) % 4)?;
        self.stage(game, "end");
        if self.tape.len() != game.tick as usize || !game.play.walking() {
            return Err("Invalid handover at end of demonstration".into());
        }
        Ok(())
    }
    fn chair(&mut self, game: &mut Campaign) -> Result<(), String> {
        use foreplay_player::hyper::session::BUILD;
        self.press(game, BUILD)?;
        let mut slot = None;
        for _ in 0..24 {
            self.append(
                game,
                Command {
                    look: [std::f32::consts::TAU / 24., 0.],
                    ..Default::default()
                },
            )?;
            slot =
                game.play.rows().iter().position(|(label, detail)| {
                    label.contains("Chair") && detail.starts_with("Ready")
                });
            if slot.is_some() {
                break;
            }
        }
        let slot = slot.ok_or("No clear site for the chair")?;
        self.wait(game, 145)?;
        self.stage(game, "plan");
        self.append(
            game,
            Command {
                slot: slot as u8,
                ..Default::default()
            },
        )?;
        if game.play.build_draws().len() != 1
            || game.play.hero().bag.slots.first().map(|s| s.quantity) != Some(1)
        {
            return Err("Chair did not consume three earned planks".into());
        }
        if !game.play.walking() {
            self.press(game, BACK)?;
        }
        self.wait(game, 82)?;
        self.stage(game, "chair");
        self.wait(game, 170)?;
        let origin = game.player.position;
        for _ in 0..180 {
            self.append(
                game,
                Command {
                    movement: [0., 0., 1.],
                    ..Default::default()
                },
            )?;
            if game.play.building_blocked(game.player.position, 0.33) {
                return Err("Walk through built chair".into());
            }
        }
        if !(0.50..3.).contains(&origin.distance(game.player.position)) {
            return Err("Chair collision not observed".into());
        }
        self.stage(game, "contact");
        self.wait(game, 120)?;
        self.complete(game)
    }
    fn demonstration(
        mode: Walk,
        open: impl Fn() -> Result<Campaign, String>,
    ) -> Result<Self, String> {
        use foreplay_player::hyper_play::navigation::{progression_tour, wardrobe_tour};
        let mut stops = std::collections::BTreeMap::new();
        let mut inspect = |c: &Campaign, s: &str| {
            stops
                .entry(c.tick as usize)
                .or_insert_with(Vec::new)
                .push(s.to_owned())
        };
        let plan = match mode {
            Walk::Progression => progression_tour(&mut open()?, &mut inspect)?,
            Walk::Wardrobe => wardrobe_tour(&mut open()?, &mut inspect)?,
            _ => return Err("No walk for this location".into()),
        };
        let mut game = open()?;
        let mut tour = Self {
            mode,
            tape: Vec::new(),
            stages: Vec::new(),
        };
        tour.stage(
            &game,
            if mode == Walk::Progression {
                "level"
            } else {
                "gear"
            },
        );
        for (i, c) in plan.into_iter().enumerate() {
            tour.append(&mut game, c)?;
            if let Some(names) = stops.remove(&(i + 1)) {
                for name in names {
                    tour.wait(&mut game, 74)?;
                    tour.stage(&game, &name);
                    let pause = if game.play.walking() { 96 } else { 202 };
                    tour.wait(&mut game, pause)?;
                }
            }
        }
        if !stops.is_empty() {
            return Err("Missing selection checkpoint".into());
        }
        if mode == Walk::Progression
            && (game.play.character_level() != 2
                || game.play.available_points()[0] != 0
                || game.play.hero().xp.values().sum::<f64>() != 160.)
        {
            return Err("Progression changed during walk".into());
        }
        if mode == Walk::Wardrobe && game.play.hero().equipped().len() != 5 {
            return Err("Appearance missing equipment".into());
        }
        tour.wait(&mut game, 64)?;
        tour.complete(&mut game)?;
        Ok(tour)
    }
    /// Every checkpoint is recorded on the planning instance. The in-game
    /// player starts on another one and compares each checkpoint before display.
    fn journey(
        mode: Walk,
        project: &Project,
        open: impl Fn() -> Result<Campaign, String>,
    ) -> Result<Self, String> {
        use foreplay_player::hyper_play::navigation::{
            appearance_tour, barter_tour, builder_tour, expedition_tour, field_tour, key_tour,
            landmark_tour, library_tour, marker_tour, outfitter_tour, pickup_tour, prompt_tour,
            quest_tour, respawn_tour, scholar_tour, storage_tour, voice_tour, workshop_tour,
        };
        let mut game = open()?;
        let mut tour = Self {
            mode,
            tape: vec![],
            stages: vec![],
        };
        if mode == Walk::Trail {
            tour.stage(&game, "trail-start");
        }
        if mode == Walk::Escort {
            tour.stage(&game, "escort-start");
        }
        if mode == Walk::Chime {
            tour.stage(&game, "chime-start");
        }
        if mode == Walk::Homestead {
            tour.stage(&game, "homestead-start");
        }
        if mode == Walk::Foundry {
            tour.stage(&game, "yard-supplies");
        }
        if mode == Walk::Fitting {
            tour.stage(&game, "changing-room");
        }
        if mode == Walk::Markers {
            tour.stage(&game, "valley-gate");
        }
        if mode == Walk::Storage {
            tour.stage(&game, "storehouse");
        }
        if mode == Walk::Swimming {
            tour.stage(&game, "pool");
        }
        if mode == Walk::Gathering {
            tour.stage(&game, "scavenge");
        }
        if mode == Walk::Pantry {
            tour.stage(&game, "forage");
        }
        if mode == Walk::Roster {
            tour.stage(&game, "hall");
        }
        if mode == Walk::Queue {
            tour.stage(&game, "work-orders");
        }
        if mode == Walk::Perspective {
            tour.stage(&game, "lens-yard");
        }
        if mode == Walk::Footsteps {
            tour.stage(&game, "sound-yard");
        }
        if mode == Walk::Loading {
            tour.stage(&game, "foyer");
        }
        if mode == Walk::Village {
            tour.stage(&game, "hamlet");
        }
        if mode == Walk::Outline {
            tour.stage(&game, "colour-stands");
        }
        if mode == Walk::Network {
            tour.stage(&game, "plinth");
        }
        if mode == Walk::Clock {
            tour.stage(&game, "clock-room");
        }
        if mode == Walk::Shortcuts {
            tour.stage(&game, "berry-stall");
        }
        if mode == Walk::Sliding {
            tour.stage(&game, "slope-rail");
        }
        if mode == Walk::Replication {
            tour.stage(&game, "stage-left");
        }
        if mode == Walk::Production {
            tour.stage(&game, "stock-start");
        }
        if mode == Walk::Catch {
            tour.stage(&game, "catch-start");
        }
        if mode == Walk::Roll {
            tour.stage(&game, "roll-start");
        }
        if mode == Walk::Infirmary {
            tour.stage(&game, "care-start");
        }
        if mode == Walk::Pack {
            tour.stage(&game, "pack-start");
        }
        if mode == Walk::Precache {
            tour.stage(&game, "warm-start");
        }
        if mode == Walk::Pooling {
            tour.stage(&game, "pool-start");
        }
        if mode == Walk::Focus {
            tour.stage(&game, "focus-start");
        }
        if mode == Walk::Residents {
            tour.stage(&game, "residents-start");
        }
        if mode == Walk::Affiliation {
            tour.stage(&game, "affiliation-start");
        }
        if mode == Walk::Memory {
            tour.stage(&game, "memory-start");
        }
        if mode == Walk::Counters {
            tour.stage(&game, "counters-start");
        }
        if mode == Walk::Readout {
            tour.stage(&game, "readout-start");
        }
        if mode == Walk::Doe {
            tour.stage(&game, "doe-start");
        }
        if mode == Walk::Larder {
            tour.stage(&game, "larder-start");
        }
        if mode == Walk::Salvage {
            tour.stage(&game, "salvage-start");
        }
        if mode == Walk::Yard {
            tour.stage(&game, "yard-start");
        }
        if mode == Walk::Relay {
            tour.stage(&game, "relay-start");
        }
        if mode == Walk::Hints {
            tour.stage(&game, "hints-start");
        }
        if mode == Walk::Bubbles {
            tour.stage(&game, "bubbles-start");
        }
        if mode == Walk::World {
            tour.stage(&game, "world-start");
        }
        if mode == Walk::Loadout {
            tour.stage(&game, "loadout-start");
        }
        if mode == Walk::Landmarks {
            tour.stage(&game, "valley-path");
        }
        if mode == Walk::Barter {
            tour.stage(&game, "trade");
        }
        if mode == Walk::Pickups {
            tour.stage(&game, "suppliers");
        }
        if mode == Walk::Information {
            tour.stage(&game, "information");
        }
        if mode == Walk::Appearance {
            tour.stage(&game, "profiles");
        }
        if mode == Walk::Conversation {
            tour.stage(&game, "voices");
        }
        if mode == Walk::Market {
            tour.stage(&game, "valley");
        }
        let mut inspect = |c: &Campaign, label: &str| {
            let label = match (mode, label) {
                (Walk::Foundry, "fiber") => "fiber-roll",
                (Walk::Foundry, "fuel") => "charcoal",
                (Walk::Foundry, "ore") => "iron-ore",
                (Walk::Foundry, "plan") => "bench-plan",
                (Walk::Foundry, "planks") => "floorboards",
                (Walk::Foundry, "smelt") => "pour",
                (Walk::Fitting, "pack") => "backpack",
                (Walk::Storage, "stored") => "divided",
                (Walk::Swimming, "swim") => "submerge",
                (Walk::Gathering, "bundle") => "sticks",
                (Walk::Gathering, "pair") => "stones",
                (Walk::Gathering, "fiber") => "tinder",
                (Walk::Gathering, "campfire") => "made",
                (Walk::Cinema, "court") => "screening",
                (Walk::Cinema, "overview") => "aerial",
                (Walk::Cinema, "orbit") => "stills",
                (Walk::Cinema, "protected") => "uncut",
                (Walk::Cinema, "landed") => "touchdown",
                (Walk::Cinema, "reverse") => "return-flight",
                (Walk::Guides, "greeting") => "guide-welcome",
                (Walk::Guides, "harvest") => "mushroom-picked",
                (Walk::Guides, "movement") => "motion-keys",
                (Walk::Perspective, "console") => "view-toggle",
                (Walk::Footsteps, "rock") => "stone-path",
                (Walk::Footsteps, "snow") => "snowfall",
                (Walk::Footsteps, "wood") => "boards",
                (Walk::Footsteps, "shallow") => "shallows",
                (Walk::Footsteps, "sand") => "dune",
                (Walk::Footsteps, "cloth") => "felt",
                (Walk::Footsteps, "water") => "stream",
                (Walk::Distance, "distant") => "outside-zone",
                (Walk::Distance, "entered") => "inside-zone",
                (Walk::Distance, "halfway") => "half-turn",
                (Walk::Distance, "together") => "combined-range",
                (Walk::Distance, "departing") => "leaving-range",
                (Walk::Distance, "vacant") => "empty-zone",
                (Walk::Survey, "hold") => "signal-start",
                (Walk::Survey, "radial") => "signal-wheel",
                (Walk::Survey, "following") => "moving-pack",
                (Walk::Survey, "faded") => "expired",
                (Walk::Survey, "cleared") => "signal-end",
                (Walk::Village, "greeting") => "hello",
                (Walk::Village, "restore") => "intact",
                (Walk::Network, "single") => "one-cube",
                (Walk::Network, "trio") => "three-cubes",
                (Walk::Network, "five") => "five-cubes",
                (Walk::Network, "reset") => "no-cubes",
                (Walk::Clock, "countdown") => "start-clock",
                (Walk::Clock, "timed") => "time-limit",
                (Walk::Clock, "paused") => "pause-clock",
                (Walk::Clock, "resumed") => "restart-clock",
                (Walk::Clock, "finished") => "stop-clock",
                (Walk::Sliding, "approach") => "slope-approach",
                (Walk::Sliding, "sprint") => "run-up",
                (Walk::Sliding, "boost") => "slide-entry",
                (Walk::Sliding, "slide") => "sliding",
                (Walk::Sliding, "crouch") => "low-speed",
                (Walk::Sliding, "recover") => "upright",
                (Walk::Sliding, "finish") => "slide-exit",
                (Walk::Replication, "montage") => "replica-montage",
                (Walk::Replication, "animation") => "replica-animation",
                (Walk::Replication, "sound") => "replica-sound",
                (Walk::Replication, "attached") => "cube-on",
                (Walk::Replication, "detached") => "cube-off",
                (Walk::Production, "supplies") => "stock-supplies",
                (Walk::Production, "workshop") => "stock-workshop",
                (Walk::Production, "reserved") => "stock-reserved",
                (Walk::Production, "refunded") => "stock-refunded",
                (Walk::Production, "first-run") => "stock-first-run",
                (Walk::Production, "second-run") => "stock-second-run",
                (Walk::Production, "wall") => "stock-wall",
                (Walk::Production, "finished") => "stock-finished",
                (Walk::Production, "withdrawn") => "stock-withdrawn",
                (Walk::Catch, "edge") => "catch-edge",
                (Walk::Catch, "released") => "catch-released",
                (Walk::Catch, "miss") => "catch-miss",
                (Walk::Catch, "hold") => "catch-hold",
                (Walk::Catch, "grip") => "catch-grip",
                (Walk::Catch, "pull") => "catch-pull",
                (Walk::Catch, "top") => "catch-top",
                (Walk::Roll, "lane") => "roll-lane",
                (Walk::Roll, "first") => "roll-first",
                (Walk::Roll, "launch") => "roll-launch",
                (Walk::Roll, "roll") => "roll-spin",
                (Walk::Roll, "land") => "roll-land",
                (Walk::Roll, "side") => "roll-side",
                (Walk::Roll, "done") => "roll-done",
                (Walk::Infirmary, "supplies") => "care-supplies",
                (Walk::Infirmary, "poison") => "care-poison",
                (Walk::Infirmary, "pulse") => "care-pulse",
                (Walk::Infirmary, "antidote") => "care-antidote",
                (Walk::Infirmary, "bleeding") => "care-bleeding",
                (Walk::Infirmary, "recovered") => "care-recovered",
                (Walk::Infirmary, "wound") => "care-wound",
                (Walk::Infirmary, "bandage") => "care-bandage",
                (Walk::Infirmary, "infection") => "care-infection",
                (Walk::Infirmary, "healthy") => "care-healthy",
                (Walk::Pack, "coins") => "pack-coins",
                (Walk::Pack, "tanner") => "pack-tanner",
                (Walk::Pack, "equipped") => "pack-equipped",
                (Walk::Pack, "general") => "pack-general",
                (Walk::Pack, "fisher") => "pack-fisher",
                (Walk::Pack, "woodcutter") => "pack-woodcutter",
                (Walk::Pack, "open") => "pack-open",
                (Walk::Pack, "timber") => "pack-timber",
                (Walk::Pack, "packed") => "pack-packed",
                (Walk::Pack, "guarded") => "pack-guarded",
                (Walk::Pack, "take") => "pack-take",
                (Walk::Pack, "returned") => "pack-returned",
                (Walk::Pack, "stowed") => "pack-stowed",
                (Walk::Precache, "primer") => "warm-primer",
                (Walk::Precache, "prepare") => "warm-prepare",
                (Walk::Precache, "present") => "warm-present",
                (Walk::Precache, "continue") => "warm-continue",
                (Walk::Precache, "prepared") => "warm-prepared",
                (Walk::KeyQuest, "start") => "old-court",
                (Walk::KeyQuest, "opening") => "doorway",
                (Walk::Outline, "through") => "through-wall",
                (Walk::KeyQuest, "passage") => "through",
                (Walk::Landmarks, "first") => "point-one",
                (Walk::Landmarks, "second") => "point-two",
                (Walk::Landmarks, "third") => "point-three",
                (Walk::Barter, "custom") => "order",
                (Walk::Barter, "funded") => "cash",
                (Walk::Builder, "arrival") => "construction",
                (Walk::Builder, "supplies") => "logs",
                (Walk::Pickups, "return") => "reappear",
                (Walk::Outfitter, "coins") => "allowance",
                (Walk::Outfitter, "outfit") => "complete-outfit",
                (Walk::Field, "coins") => "supplies",
                (Walk::Field, "planks") => "milled",
                (Walk::Training, "vault") => "low-vault",
                (Walk::Expedition, "end") => "delivered",
                (Walk::Workshop, "plan") => "storage-plan",
                (Walk::Market, "report") => "reported",
                (Walk::Market, "gate") => "courtyard",
                (Walk::Market, "contact") => "contact-group",
                _ => label,
            };
            let mut name = match mode {
                Walk::Trail => format!("trail-{label}"),
                Walk::Residents => format!("residents-{label}"),
                Walk::Affiliation => format!("affiliation-{label}"),
                Walk::Memory => format!("memory-{label}"),
                Walk::Counters => format!("counters-{label}"),
                Walk::Readout => format!("readout-{label}"),
                Walk::Doe => format!("doe-{label}"),
                Walk::Larder => format!("larder-{label}"),
                Walk::Salvage => format!("salvage-{label}"),
                Walk::Yard => format!("yard-{label}"),
                Walk::Relay => format!("relay-{label}"),
                Walk::Hints => format!("hints-{label}"),
                Walk::Bubbles => format!("bubbles-{label}"),
                Walk::World => format!("world-{label}"),
                Walk::Loadout => format!("loadout-{label}"),
                Walk::Escort => format!("escort-{label}"),
                Walk::Chime => format!("chime-{label}"),
                Walk::Homestead => format!("homestead-{label}"),
                _ => label.to_owned(),
            };
            for no in 2.. {
                if !tour.stages.iter().any(|(_, n, _)| *n == name) {
                    break;
                }
                name = format!("{label}-{no}");
            }
            tour.stage(c, &name);
        };
        tour.tape = match mode {
            Walk::Training => {
                foreplay_player::hyper::session::training_tour(&mut game, &mut inspect)?
            }
            Walk::Respawn => respawn_tour(&mut game, &mut inspect)?,
            Walk::Foundry => {
                foreplay_player::hyper_play::navigation::foundry_tour(&mut game, &mut inspect)?
            }
            Walk::Fitting => {
                foreplay_player::hyper_play::navigation::fitting_tour(&mut game, &mut inspect)?
            }
            Walk::Swimming => {
                foreplay_player::hyper::session::swimming_tour(&mut game, &mut inspect)?
            }
            Walk::Gathering => {
                foreplay_player::hyper_play::navigation::gathering_tour(&mut game, &mut inspect)?
            }
            Walk::Pantry => {
                foreplay_player::hyper_play::navigation::pantry_tour(&mut game, &mut inspect)?
            }
            Walk::Roster => {
                foreplay_player::hyper_play::navigation::roster_tour(&mut game, &mut inspect)?
            }
            Walk::Cinema => {
                foreplay_player::hyper_play::navigation::cinema_tour(&mut game, &mut inspect)?
            }
            Walk::Guides => {
                foreplay_player::hyper_play::navigation::guide_tour(&mut game, &mut inspect)?
            }
            Walk::Queue => {
                foreplay_player::hyper_play::navigation::queue_tour(&mut game, &mut inspect)?
            }
            Walk::Perspective => {
                foreplay_player::hyper_play::navigation::first_person_tour(&mut game, &mut inspect)?
            }
            Walk::Footsteps => {
                foreplay_player::hyper_play::navigation::footsteps_tour(&mut game, &mut inspect)?
            }
            Walk::Distance => {
                foreplay_player::hyper_play::navigation::distance_tour(&mut game, &mut inspect)?
            }
            Walk::Survey => {
                foreplay_player::hyper_play::navigation::survey_tour(&mut game, &mut inspect)?
            }
            Walk::Loading => {
                foreplay_player::hyper_play::navigation::loading_tour(&mut game, &mut inspect)?
            }
            Walk::Village => {
                foreplay_player::hyper_play::navigation::village_tour(&mut game, &mut inspect)?
            }
            Walk::Outline => {
                foreplay_player::hyper_play::navigation::outline_tour(&mut game, &mut inspect)?
            }
            Walk::Network => {
                foreplay_player::hyper_play::navigation::network_tour(&mut game, &mut inspect)?
            }
            Walk::Clock => {
                foreplay_player::hyper_play::navigation::clock_tour(&mut game, &mut inspect)?
            }
            Walk::Shortcuts => {
                foreplay_player::hyper_play::navigation::shortcuts_tour(&mut game, &mut inspect)?
            }
            Walk::Portals => return super::passage::record(&mut game, project),
            Walk::Sliding => {
                foreplay_player::hyper_play::navigation::sliding_tour(&mut game, &mut inspect)?
            }
            Walk::Replication => {
                foreplay_player::hyper_play::navigation::replication_tour(&mut game, &mut inspect)?
            }
            Walk::Production => {
                foreplay_player::hyper_play::navigation::production_tour(&mut game, &mut inspect)?
            }
            Walk::Catch => {
                foreplay_player::hyper_play::navigation::catch_tour(&mut game, &mut inspect)?
            }
            Walk::Roll => {
                foreplay_player::hyper_play::navigation::roll_tour(&mut game, &mut inspect)?
            }
            Walk::Infirmary => {
                foreplay_player::hyper_play::navigation::infirmary_tour(&mut game, &mut inspect)?
            }
            Walk::Pack => {
                foreplay_player::hyper_play::navigation::pack_tour(&mut game, &mut inspect)?
            }
            Walk::Precache => {
                foreplay_player::hyper_play::navigation::precache_tour(&mut game, &mut inspect)?
            }
            Walk::Pooling => {
                foreplay_player::hyper_play::navigation::pooling_tour(&mut game, &mut inspect)?
            }
            Walk::Trail => foreplay_player::hyper::session::trail_tour(&mut game, &mut inspect)?,
            Walk::Gates => {
                foreplay_player::hyper_play::navigation::gates_tour(&mut game, &mut inspect)?
            }
            Walk::Palette => {
                foreplay_player::hyper_play::navigation::palette_tour(&mut game, &mut inspect)?
            }
            Walk::Guard => {
                foreplay_player::hyper_play::navigation::guard_tour(&mut game, &mut inspect)?
            }
            Walk::Starwheel => {
                foreplay_player::hyper_play::navigation::starwheel_tour(&mut game, &mut inspect)?
            }
            Walk::Escort => {
                foreplay_player::hyper_play::navigation::escort_tour(&mut game, &mut inspect)?
            }
            Walk::Chime => {
                foreplay_player::hyper_play::navigation::chime_tour(&mut game, &mut inspect)?
            }
            Walk::Homestead => {
                foreplay_player::hyper_play::navigation::homestead_tour(&mut game, &mut inspect)?
            }
            Walk::Focus => {
                foreplay_player::hyper_play::navigation::focus_tour(&mut game, &mut inspect)?
            }
            Walk::Residents => {
                foreplay_player::hyper_play::navigation::residents_tour(&mut game, &mut inspect)?
            }
            Walk::Affiliation => {
                foreplay_player::hyper_play::navigation::affiliation_tour(&mut game, &mut inspect)?
            }
            Walk::Memory => {
                foreplay_player::hyper_play::navigation::memory_tour(&mut game, &mut inspect)?
            }
            Walk::Counters => {
                foreplay_player::hyper_play::navigation::counters_tour(&mut game, &mut inspect)?
            }
            Walk::Readout => {
                foreplay_player::hyper_play::navigation::readout_tour(&mut game, &mut inspect)?
            }
            Walk::Doe => {
                foreplay_player::hyper_play::navigation::doe_tour(&mut game, &mut inspect)?
            }
            Walk::Larder => {
                foreplay_player::hyper_play::navigation::larder_tour(&mut game, &mut inspect)?
            }
            Walk::Salvage => {
                foreplay_player::hyper_play::navigation::salvage_tour(&mut game, &mut inspect)?
            }
            Walk::Yard => {
                foreplay_player::hyper_play::navigation::yard_tour(&mut game, &mut inspect)?
            }
            Walk::Relay => {
                foreplay_player::hyper_play::navigation::relay_tour(&mut game, &mut inspect)?
            }
            Walk::Hints => {
                foreplay_player::hyper_play::navigation::input_hint_tour(&mut game, &mut inspect)?
            }
            Walk::Bubbles => {
                foreplay_player::hyper_play::navigation::bubbles_tour(&mut game, &mut inspect)?
            }
            Walk::World => {
                foreplay_player::hyper_play::navigation::world_tour(&mut game, &mut inspect)?
            }
            Walk::Loadout => {
                foreplay_player::hyper_play::navigation::loadout_tour(&mut game, &mut inspect)?
            }
            Walk::Barter => barter_tour(&mut game, &mut inspect)?,
            Walk::KeyQuest => key_tour(&mut game, &mut inspect)?,
            Walk::Storage => storage_tour(&mut game, &mut inspect)?,
            Walk::Markers => marker_tour(&mut game, &mut inspect)?,
            Walk::Landmarks => landmark_tour(&mut game, &mut inspect)?,
            Walk::Builder => builder_tour(&mut game, &mut inspect)?,
            Walk::Pickups => pickup_tour(&mut game, &mut inspect)?,
            Walk::Information => prompt_tour(&mut game, &mut inspect)?,
            Walk::Outfitter => outfitter_tour(&mut game, &mut inspect)?,
            Walk::Field => field_tour(&mut game, &mut inspect)?,
            Walk::Library => library_tour(&mut game, &mut inspect)?,
            Walk::Appearance => appearance_tour(&mut game, &mut inspect)?,
            Walk::Market => quest_tour(&mut game, &mut inspect)?,
            Walk::Workshop => workshop_tour(&mut game, &mut inspect)?,
            Walk::Conversation => voice_tour(&mut game, &mut inspect)?,
            Walk::Scholar => scholar_tour(&mut game, &mut inspect)?,
            Walk::Expedition => expedition_tour(&mut game, &mut inspect)?,
            _ => return Err("Journey origin is missing".into()),
        };
        if matches!(mode, Walk::Fitting | Walk::Pantry | Walk::Queue) && !game.play.walking() {
            tour.press(&mut game, BACK)?;
        }
        let travel = tour.tape.iter().filter(|c| c.arrival.is_some()).count();
        let expected = match mode {
            Walk::Market => 2,
            Walk::Gathering => 1,
            _ => 0,
        };
        if travel != expected || !game.play.walking() {
            return Err("Unexpected map transfer or incomplete journey".into());
        }
        tour.wait(&mut game, 60)?;
        if !matches!(mode, Walk::Market | Walk::Workshop | Walk::Expedition) {
            tour.wait(&mut game, 124)?;
            tour.complete(&mut game)?;
            return Ok(tour);
        }
        if mode == Walk::Workshop {
            tour.press(&mut game, INVENTORY)?;
            tour.stage(&game, "salvaged");
        } else {
            tour.press(&mut game, QUESTS)?;
            tour.stage(&game, "journal-full");
        }
        tour.wait(&mut game, 290)?;
        tour.press(&mut game, BACK)?;
        tour.wait(&mut game, 140)?;
        tour.complete(&mut game)?;
        Ok(tour)
    }
    pub(super) fn load(
        mode: Walk,
        project: &Project,
        open: impl Fn() -> Result<Campaign, String>,
    ) -> Result<Self, String> {
        match mode {
            Walk::Progression | Walk::Wardrobe => return Self::demonstration(mode, open),
            Walk::Circuits => return Self::circuits(open),
            Walk::Delivery | Walk::Carpentry => {}
            _ => return Self::journey(mode, project, open),
        }
        let mut stops = std::collections::BTreeMap::new();
        let plan =
            foreplay_player::hyper_play::navigation::delivery_tour(&mut open()?, |g, name| {
                stops.insert(g.tick as usize, name.to_owned());
            })?;
        let mut game = open()?;
        let mut tour = Self {
            mode,
            tape: Vec::with_capacity(plan.len() + 4800),
            stages: vec![],
        };
        for (tick, c) in plan.iter().copied().enumerate() {
            if let Some(name) = stops.remove(&tick) {
                match name.as_str() {
                    "start" => {
                        tour.stage(&game, &name);
                        tour.wait(&mut game, 120)?;
                    }
                    "talk" | "deliver" | "report" => {
                        if c.buttons != INTERACT {
                            return Err(format!("Invalid conversation start at {name}"));
                        }
                        tour.wait(&mut game, 94)?;
                        tour.stage(&game, &name);
                        tour.press(&mut game, ALTERNATE)?;
                        let panel = game
                            .play
                            .narrative_panel()
                            .ok_or_else(|| format!("Missing conversation at {name}"))?;
                        if panel.options.is_empty() {
                            return Err(format!("Missing choice at {name}"));
                        }
                        tour.wait(&mut game, 94)?;
                        tour.stage(&game, &format!("{name}-choice"));
                        tour.wait(&mut game, 338)?;
                        tour.press(&mut game, CONFIRM)?;
                        tour.wait(&mut game, 80)?;
                        tour.stage(&game, &format!("{name}-reply"));
                        tour.wait(&mut game, 144)?;
                        tour.press(&mut game, BACK)?;
                        if name == "deliver" && !game.play.hero().bag.slots.is_empty() {
                            return Err("Delivery did not consume the requested planks".into());
                        }
                        if name == "report" {
                            tour.press(&mut game, INVENTORY)?;
                            tour.stage(&game, "reward");
                            tour.wait(&mut game, 210)?;
                            tour.press(&mut game, BACK)?;
                        }
                        continue;
                    }
                    "crafted" => {
                        tour.stage(&game, &name);
                        tour.wait(&mut game, 49)?;
                        tour.append(&mut game, c)?;
                        tour.press(&mut game, INVENTORY)?;
                        if game.play.hero().bag.slots.first().map(|s| s.quantity) != Some(4) {
                            return Err("Expected four crafted planks".into());
                        }
                        tour.stage(&game, "planks");
                        tour.wait(&mut game, 188)?;
                        tour.press(&mut game, BACK)?;
                        if mode == Walk::Carpentry {
                            tour.chair(&mut game)?;
                            return Ok(tour);
                        }
                        continue;
                    }
                    _ => {
                        tour.wait(&mut game, 82)?;
                        tour.stage(&game, &name);
                    }
                }
            }
            tour.append(&mut game, c)?;
            if c.buttons == QUESTS && tick < 4 {
                tour.stage(&game, "journal");
                tour.wait(&mut game, 164)?;
            } else if c.buttons == INTERACT && game.play.in_storage() {
                tour.press(&mut game, BACK)?;
            }
        }
        if game.play.hero().bag.slots.first().map(|s| s.quantity) != Some(25)
            || (game.play.hero().xp.values().sum::<f64>() - 107.5).abs() > 0.001
            || stops.remove(&plan.len()).as_deref() != Some("end")
            || !stops.is_empty()
        {
            return Err("Incomplete delivery or incorrect reward".into());
        }
        tour.wait(&mut game, 70)?;
        tour.press(&mut game, QUESTS)?;
        tour.stage(&game, "completed");
        tour.wait(&mut game, 260)?;
        tour.press(&mut game, BACK)?;
        tour.wait(&mut game, 159)?;
        tour.complete(&mut game)?;
        Ok(tour)
    }

    pub(super) fn goal(&self, tick: u32) -> &'static str {
        match self
            .stages
            .iter()
            .rev()
            .find(|s| s.0 <= tick)
            .map(|s| s.1.as_str())
        {
            Some("yard-supplies" | "fiber-roll" | "charcoal" | "iron-ore") => {
                "Collect supplies for the foundry"
            }
            Some("materials" | "bench-plan") => "Build a new workbench",
            Some("saw") => "Saw planks for the smelter",
            Some("floorboards" | "second-plan") => "Place a new smelter",
            Some("pour") => "Make an iron ingot",
            Some("ingot") => "Stock the new station",
            Some("stocked") => "Foundry open",
            Some("changing-room" | "coat" | "hood") => "Try on an outfit at the stands",
            Some("replace" | "match") => "Change the coat and hood",
            Some("backpack" | "kit") => "Review the new outfit",
            Some("valley-gate" | "mark") => "Activate both quest markers",
            Some("pair" | "clear") => "Clear the markers at the next pads",
            Some("done") => "Markers cleared",
            Some("storehouse" | "supply" | "withdraw") => "Take ten from the first chest",
            Some("held" | "deposit") => "Store three in the second chest",
            Some("divided" | "short") => "Check your share of the supplies",
            Some("pool" | "deck") => "Jump into the pool",
            Some("submerge") => "Dive beneath the surface",
            Some("dive") => "Return to the surface for air",
            Some("surface" | "sprint") => "Swim to the ramp",
            Some("ramp") => "Out of the water",
            Some("scavenge" | "stick") => "Collect two sticks",
            Some("sticks" | "stone") => "Find two stones",
            Some("stones") => "Travel to the fiber supply",
            Some("tinder" | "recipe") => "Craft a campfire",
            Some("made") => "Campfire ready",
            Some("forage") => "Gather ingredients and wood",
            Some("provisions" | "sawing") => "Saw planks for a preserving bin",
            Some("cooking") => "Cook two meals",
            Some("pantry-plan") => "Build a preserving bin",
            Some("carried") => "Store one portion",
            Some("preserved") => "One meal is now preserved",
            Some("hall" | "create-third" | "create-fourth" | "limit") => "Create up to four teams",
            Some("roster-one" | "roster-two" | "roster-three" | "roster-four") => {
                "Choose your team"
            }
            Some("balance" | "toggle") => "Adjust team balance",
            Some("waiting" | "active") => "Begin the round",
            Some("team-point" | "player-point") => "Check your team and personal scores",
            Some("deduction" | "assist" | "remove-point") => "Follow the score on each pad",
            Some("round-end") => "Round complete",
            Some("screening") => "Find the two camera pads",
            Some("aerial" | "stills" | "uncut") => "Watch the island flight",
            Some("touchdown") => "Find the second camera pad",
            Some("return-flight" | "skip-ready") => "Press Enter to cut the second shot",
            Some("skipped") => "Return to the courtyard",
            Some("trailhead" | "motion-keys") => "Try the movement guide",
            Some("quiet" | "guide-welcome") => "Read the welcome guide",
            Some("marathon" | "health" | "points") => "Step on the status pads",
            Some("shared" | "mushroom") => "Look for a wild mushroom",
            Some("mushroom-picked" | "safe-keeping" | "locker") => "Try the storage chest",
            Some("locked-note" | "sealed") => "Examine the sealed chest",
            Some("work-orders") => "Fill the crafting queue",
            Some("six-orders") => "Remove one order",
            Some("one-cancelled" | "clear-prompt") => "Review the remaining orders",
            Some("first-batch") => "Watch the planks finish",
            Some("wall-ready") => "Use the planks to make a wall",
            Some("wall-made") => "All orders completed",
            Some("lens-yard" | "right-shoulder" | "left-shoulder") => "Change shoulders with Q",
            Some("look-back") => "Hold B to look behind you",
            Some("view-toggle") => "Use the camera console",
            Some("eye-level" | "body-view" | "body-return" | "low-view") => {
                "Look around in first person"
            }
            Some("third-person" | "clearance") => "Return to third person with V",
            Some("sound-yard" | "wet-grass" | "dry-grass") => "Listen to wet and dry grass",
            Some("stone-path" | "snowfall" | "boards") => "Listen to the surface underfoot",
            Some("shallows" | "dune" | "felt" | "stream") => "Wade across the water",
            Some("outside-zone") => "Step into the marked range",
            Some("inside-zone" | "half-turn") => "Wait for the orbiting display",
            Some("combined-range" | "leaving-range") => "Watch both displays change",
            Some("empty-zone") => "Both sensors are clear",
            Some("survey-point" | "signal-start") => "Watch the moving pack",
            Some("signal-wheel") => "Hold Z and move the mouse",
            Some("tracking" | "moving-pack") => "The signal follows the pack",
            Some("expired" | "mark-wall") => "Tap Z to mark the wall",
            Some("wall-mark" | "signal-end") => "Watch the mark fade",
            Some("foyer" | "approach") => "Step into the studio",
            Some("overview") => "Choose a loading screen",
            Some("hamlet" | "village") => "Walk onto the village switch",
            Some("ruins") => "Visit the buildings in ruins",
            Some("intact") => "Return to the restored village",
            Some("hello" | "unload") => "Show and hide the greeting",
            Some("colour-stands" | "gallery") => "Approach the amber handle",
            Some("amber" | "scarlet") => "Light the next two outlines",
            Some("indigo" | "through-wall" | "screened") => "Compare both sides of the wall",
            Some("symbols") => "Inspect the animated symbols",
            Some("plinth" | "one-cube") => "Find the single cube switch",
            Some("three-cubes") => "Raise the count to five",
            Some("five-cubes" | "no-cubes") => "Clear the display",
            Some("clock-room" | "start-clock") => "Start a timed session",
            Some("time-limit" | "pause-clock") => "Pause and resume the timer",
            Some("restart-clock" | "unlimited") => "Try the open session",
            Some("stop-clock") => "End the local session",
            Some("berry-stall" | "contents") => "Take the berries from the chest",
            Some("redberry" | "pinned") => "Open the pack and pin the stack",
            Some("eight" | "used" | "last-berry") => "Eat the berries with the number key",
            Some("all-eaten" | "empty-slot") => "The shortcut clears when the stack runs out",
            Some("portals-start" | "cave-gate") => "Walk to the cave entrance",
            Some("stay" | "cave-request" | "cave-confirm") => "Confirm travel to the cave",
            Some("cave-arrival" | "cave-before") => "Change the color of the cave block",
            Some("cave-color") => "Pick up a log for the return trip",
            Some("cave-log" | "cave-return" | "cave-leave") => "Carry the log back to the island",
            Some("cave-home" | "partition-gate" | "partition-confirm") => {
                "Find the World Partition door"
            }
            Some("partition-arrival" | "partition-before") => "Find the nearest block in the hills",
            Some("partition-color" | "partition-return" | "partition-leave") => {
                "Leave your mark and return home"
            }
            Some("partition-home") => "Both visits recorded",
            Some("slope-rail" | "slope-approach") => "Line up with the ramps",
            Some("run-up" | "slide-entry") => "Crouch at speed to slide",
            Some("sliding" | "low-speed") => "Stay low as speed falls",
            Some("upright" | "slide-exit") => "Stand and recover",
            Some("stage-left") => "Enter the cue hall",
            Some("replica-montage") => "Watch the first gesture",
            Some("replica-animation") => "Cross the animation pad",
            Some("replica-sound") => "Listen for a cue",
            Some("cube-on") => "Take the cube across the hall",
            Some("cube-off") => "Step back onto the pad",
            Some("stock-start") => "Find the stocked bench",
            Some("stock-supplies" | "stock-workshop") => "Choose the station inventory",
            Some("stock-reserved") => "Cancel the third plank order",
            Some("stock-refunded" | "stock-first-run") => "Finish two orders of planks",
            Some("stock-second-run" | "stock-wall") => "Craft a wall with stored planks",
            Some("stock-finished" | "stock-withdrawn") => "Collect the wall from storage",
            Some("catch-start" | "catch-edge") => "Approach the drop",
            Some("catch-released" | "catch-miss") => "Let go of Jump and fall",
            Some("catch-hold" | "catch-grip") => "Hold Jump to catch the ledge",
            Some("catch-pull" | "catch-top") => "Climb back onto the platform",
            Some("roll-start" | "roll-lane") => "Find open ground for a roll",
            Some("roll-first" | "roll-launch") => "Wait for the roll to start",
            Some("roll-spin" | "roll-land") => "Recover on your feet",
            Some("roll-side" | "roll-done") => "Try rolling to one side",
            Some("care-start") => "Gather a first aid kit",
            Some("care-supplies" | "care-poison") => "Watch the health meter between pulses",
            Some("care-pulse") => "Use the antidote from your inventory",
            Some("care-antidote" | "care-bleeding") => "Test the recovery timer",
            Some("care-recovered" | "care-wound") => "Treat the next wound with a bandage",
            Some("care-bandage" | "care-infection") => "Remove the infection",
            Some("care-healthy") => "Check that all conditions have cleared",
            Some("pack-start" | "pack-coins") => "Bring coins to the tanner",
            Some("pack-tanner" | "pack-equipped") => "Wear the backpack",
            Some("pack-general" | "pack-fisher" | "pack-woodcutter") => {
                "Pick up supplies at the market"
            }
            Some("pack-open" | "pack-timber") => "Store cargo in the pack",
            Some("pack-packed" | "pack-guarded") => "Keep the contents safe while equipped",
            Some("pack-take" | "pack-returned" | "pack-stowed") => "Empty the pack and put it away",
            Some("warm-start" | "warm-primer") => "Read how the engine prepares a scene",
            Some("warm-prepare") => "Check what gets prepared",
            Some("warm-present") => "See how the first frame is drawn",
            Some("warm-continue" | "warm-prepared") => "Confirm the device is ready",
            Some("pool-start") => "Step on a ring to start its timer",
            Some("pool-shimmer") => "Wake the floating labels",
            Some("pool-clock") => "Run the third ring at 100 per second",
            Some("pool-overflow") => "Step on the ring again to stop it",
            Some("pool-release") => "Stop both remaining timers",
            Some("pool-rest") => "Wait for the last actors to return",
            Some("pool-idle") => "All actors returned to the pool",
            Some("trail-start") => "Approach the antlered mount",
            Some("trail-hart") => "Use N to get into the saddle",
            Some("trail-board" | "trail-saddle") => "Ride out across the yard",
            Some("trail-stride") => "Steer toward the clearing",
            Some("trail-turn") => "Use N on clear ground to dismount",
            Some("trail-leave" | "trail-park") => "The hart stays where you leave it",
            Some("gates-start" | "gate-static") => "Approach the tide gate",
            Some("gate-lift") => "Wait for the gate to clear",
            Some("gate-clear" | "gate-pass") => "Walk beneath the raised gate",
            Some("gate-reset" | "gate-second") => "Check the second gate",
            Some("gates-end") => "Both gates are back in place",
            Some("palette-row") => "Approach the target boards",
            Some("palette-focus") => "Press Period to paint the focused board",
            Some("palette-gold" | "palette-blue") => "Wait for the light to recharge",
            Some("palette-finish") => "Both painted boards will keep their colors",
            Some("guard-watch") => "Use Shift+Period as the hand reaches the center",
            Some("guard-hit") => "Let the guard recover before trying again",
            Some("guard-miss") => "Wait for the next pulse",
            Some("guard-return" | "guard-clear") => "Release focus after the last pulse",
            Some("starwheel-start") => "Find the practice wheel near the guide",
            Some("starwheel" | "starwheel-reset") => "Turn the wheel to align its marks",
            Some("starwheel-align" | "starwheel-next") => "Hold Space to engage the wheel",
            Some("starwheel-solve" | "starwheel-end") => "The practice wheel is aligned",
            Some("escort-start") => "Find a traveling guide",
            Some("escort-greet") => "Invite the guide with apostrophe",
            Some("escort-invite" | "escort-alongside") => "Walk together to the next clearing",
            Some("escort-wait") => "Ask the guide to follow again",
            Some("escort-resume") => "Leave the path to part ways",
            Some("escort-return" | "escort-home") => "Watch the guide return home",
            Some("chime-start" | "chime-courier") => "Use comma to follow the moving pack",
            Some("chime-listen") => "Chime as the hand reaches the green arc",
            Some("chime-resonate") => "The next chime comes early",
            Some("chime-off-beat") => "Wait for the next beat",
            Some("chime-harmony" | "chime-release") => "Release focus with comma",
            Some("homestead-start" | "homestead-coins") => "Find seed and supplies at the market",
            Some("homestead-farmer" | "homestead-general") => "Buy a fishing rod",
            Some("homestead-fisher") => "Follow the chart to your field",
            Some("homestead-seed") => "Water the new bed",
            Some("homestead-watered" | "homestead-fed") => "Tend the bed and plant a cutting",
            Some("homestead-cutting") => "Equip your rod and find the bank",
            Some("homestead-cast") => "Watch the line",
            Some("homestead-bite") => "Set the hook when the fish bites",
            Some("homestead-settled") => "Bring in the catch",
            Some("homestead-landed") => "Walk back to the willow",
            Some("homestead-willow" | "homestead-harvest") => "Collect the crop",
            Some("focus-start") => "Find the attribute guide",
            Some("approach-guide") => "Use comma to follow the guide",
            Some("focus-guide") => "Walk while keeping the guide in view",
            Some("hold-guide") => "Release the camera with comma",
            Some("clear-guide") => "Free camera restored",
            Some("residents-start" | "residents-observe") => "Approach the residents on foot",
            Some("residents-noticed" | "residents-retreat") => "Give the listener room to move",
            Some("residents-wander" | "residents-notice") => "Follow the path toward the guide",
            Some("residents-follow") => "Step away from the route",
            Some("residents-rest") => "Watch the guide return",
            Some("affiliation-start") => "Enter the Order ring",
            Some("affiliation-join-order" | "affiliation-different") => {
                "Check your standing with both groups"
            }
            Some("affiliation-order-query" | "affiliation-chaos-query" | "affiliation-neutral") => {
                "Visit the resident with no affiliation"
            }
            Some("affiliation-join-chaos" | "affiliation-both") => "Check the shared affiliation",
            Some("affiliation-leave-chaos" | "affiliation-leave-order") => "Leave both groups",
            Some("affiliation-unaffiliated") => "Check that no ties remain",
            Some("memory-start") => "Check the empty memory",
            Some("memory-unseen") => "Set the memory on the left",
            Some("memory-remember") => "Read the memory again",
            Some("memory-recall") => "Step onto the spring",
            Some("memory-rise" | "memory-above") => "Steer back toward the clear ring",
            Some("memory-return") => "Erase the stored memory",
            Some("memory-forget") => "Try the spring again",
            Some("memory-still") => "Memory cleared",
            Some("counters-start" | "counters-west") => "Check the first two health meters",
            Some("counters-north" | "counters-east") => "Read the changing panel colors",
            Some("counters-south") => "Return to the lowest meter",
            Some("counters-empty") => "See the empty state",
            Some("readout-start" | "readout-before") => "Approach the avatar readout",
            Some("readout-active") => "Read the controlled actor and avatar",
            Some("readout-nearby") => "Leave the tracking radius",
            Some("readout-outside") => "Return without crossing the trigger",
            Some("readout-cleared") => "The panel is ready again",
            Some("doe-start") => "Approach the exhibit",
            Some("doe-standing" | "doe-blend") => "Start the joint simulation",
            Some("doe-rest") => "Restore the standing pose",
            Some("doe-reset") => "The doe is standing",
            Some("larder-start" | "larder-small" | "larder-medium" | "larder-large") => {
                "Compare the storage capacities"
            }
            Some("larder-supply" | "larder-return" | "larder-dynamic") => {
                "Move supplies between containers"
            }
            Some("larder-fresh" | "larder-slow") => "Compare how the food ages",
            Some("larder-bin") => "Store food in the preserving bin",
            Some("larder-kept") => "Food is stored and aging slowly",
            Some("salvage-start" | "salvage-low" | "salvage-common") => {
                "Check the first pair of chests"
            }
            Some("salvage-medium" | "salvage-second" | "salvage-high") => {
                "Compare the higher-tier chests"
            }
            Some("salvage-coins" | "salvage-market") => "Spend the collected coins at market",
            Some("salvage-paid") => "Collect the purchased supplies",
            Some("yard-start" | "yard-fuel" | "yard-ore") => "Gather coal, ore and timber",
            Some("yard-timber") => "Open the furnace",
            Some("yard-furnace") => "Smelt an iron ingot",
            Some("yard-ingot" | "yard-mill") => "Turn logs into planks",
            Some("yard-planks") => "Collect the finished planks",
            Some("relay-start" | "relay-evening") => "Cross the two relay rings",
            Some("relay-daylight") => "Return to the first ring",
            Some("relay-repeat") => "Check that the first state returns",
            Some("hints-start" | "hints-exit") => "Leave before the prompt expires",
            Some("hints-expired") => "Return to the prompt zone",
            Some("hints-reentry") => "Wait until the prompt clears",
            Some("hints-cleared" | "hints-binding") => "Check your active binding",
            Some("bubbles-start" | "bubbles-nearby") => "Approach the first board",
            Some("bubbles-bubble" | "bubbles-overview" | "bubbles-details") => {
                "Read each page and find the second board"
            }
            Some("bubbles-media" | "bubbles-caption" | "bubbles-example") => {
                "Read the illustrated example"
            }
            Some("world-start") => "Read the greeting",
            Some("world-greeting") => "Walk through the discovery trigger",
            Some("world-discover") => "Leave the trigger area",
            Some("world-outside") => "Return to the same path",
            Some("world-rediscover") => "Read the next line",
            Some("loadout-start" | "loadout-coins") => "Collect coins and visit the market",
            Some("loadout-tanner" | "loadout-farmer" | "loadout-fisher") => {
                "Gather gear for two presets"
            }
            Some("loadout-garden") => "Save the garden equipment and shortcuts",
            Some("loadout-inlet") => "Save the fishing equipment in a separate slot",
            Some("loadout-recall") => "Equip the garden preset again",
            Some("loadout-clear") => "Clear the inactive preset",
            Some("old-court" | "latch" | "threshold") => "Enter the old courtyard",
            Some("locked") => "Earn the Ancient Key",
            Some("key" | "unlock" | "doorway") => "Return to the gate with the key",
            Some("through") => "Passage open",
            Some("valley-path" | "unknown") => "Explore the valley",
            Some("point-one" | "point-two") => "Discover the next landmark",
            Some("point-three") => "Three landmarks found",
            Some("trade" | "cash") => "Find the trader",
            Some("offer" | "refused" | "order") => "Choose a quantity you can afford",
            Some("bought" | "resale") => "Sell a stack back to the trader",
            Some("sold") => "Trade complete",
            Some("construction" | "fiber") => "Gather two bundles of fiber",
            Some("bundle") => "Find the stored logs",
            Some("logs" | "batch") => "Make a batch of planks",
            Some("mount") => "Hang a picture on the wall",
            Some("frame" | "curve") => "Set out a curved fence",
            Some("fence") => "Fence built",
            Some("supplies" | "farmer" | "can" | "fertilizer" | "cure") => {
                "Choose tools at the farm stall"
            }
            Some("general" | "fisher" | "rod") => "Trade for wood and fresh fish",
            Some("woodcutter" | "campfire") => "Cook a meal at the fire",
            Some("cooked" | "meal" | "workbench") => "Cut planks at the workbench",
            Some("milled") => "Four planks ready",
            Some("orientation" | "prologue" | "opening" | "horizon") => {
                "Read the illustrated story"
            }
            Some("welcome" | "index" | "reread") => "Revisit the journal",
            Some("allowance" | "tanner" | "hat" | "pack") => "Pick a pack and a hat",
            Some("jeweler" | "ring" | "necklace") => "Visit the jeweler",
            Some("suppliers" | "single" | "fixed") => "Collect three pickups",
            Some("radius") => "Wait ten seconds for supplies",
            Some("reappear") => "Find the relocated supply",
            Some("relocated") => "Return to the fixed supply",
            Some("restocked") => "Both supplies collected again",
            Some("complete-outfit") => "Four accessories equipped",
            Some("information" | "notice" | "custom") => "Walk across the information pads",
            Some(
                "top" | "center" | "bottom" | "top-right" | "right" | "bottom-right" | "top-left"
                | "left" | "bottom-left",
            ) => "Watch the notices change position",
            Some("team-zero" | "countdown") => "Return to the arena",
            Some("arena") => "New position reached",
            Some("yard") => "Climb the high wall",
            Some("climb" | "drop") => "Vault the barrier",
            Some("low-vault" | "mantle") => "Mantle the ledge",
            Some("landing" | "cable") => "Find the lower cable station",
            Some("ride") => "Ride to the upper platform",
            Some("summit") => "Take in the view",
            Some("profiles") => "Visit the appearance pads",
            Some("primary") => "Try the second character",
            Some("secondary") => "Find the reset pad",
            Some("reset") => "Original character restored",
            Some("voices" | "listen") => "Find the speaker",
            Some(
                "greeting" | "question" | "memory" | "choice" | "answer" | "farewell" | "depart",
            ) => "A conversation by the sea",
            Some("coins" | "funded") => "Meet the scholar",
            Some("scholar" | "offer-one" | "offer-two" | "offer-three" | "offer-four") => {
                "Buy four lessons"
            }
            Some("known-one" | "learned" | "known-two" | "unavailable" | "reviewed") => {
                "Learn a new recipe"
            }
            Some("arrival" | "timber" | "fuel") => "Gather timber, fuel and ore",
            Some("ore" | "bottle") => "Fill a bottle at the clean well",
            Some("refill") => "Drink from the bottle",
            Some("drink" | "smelter") => "Smelt the ore",
            Some("smelt" | "bench") => "Cut planks at the bench",
            Some("cut" | "storage-plan") => "Build a storage chest",
            Some("built") => "Store supplies",
            Some("stored" | "protected") => "Empty the chest before reclaiming",
            Some("withdrawn" | "preview") => "Review the material refund",
            Some("returned" | "salvaged") => "Materials reclaimed",
            Some("valley" | "trail" | "optional") => "Follow the trail",
            Some("chain" | "door") => "Enter the stronghold",
            Some("guard" | "watch" | "court" | "courtyard" | "passage") => "Explore the courtyard",
            Some("keep" | "reported" | "search") => "Find the hidden chest",
            Some("first" | "second" | "third") => "Collect the clues",
            Some("chest" | "accepted" | "earnings") => "Visit the market",
            Some("market" | "order-one" | "order-two" | "order-three") => "Buy the supplies",
            Some("paid" | "return") => "Return with the supplies",
            Some(label) if label == "contact-group" || label.starts_with("group-") => {
                "Reach the remaining contacts"
            }
            Some(
                "shipment" | "shipment-paid" | "delivered" | "training" | "marker-one"
                | "marker-two",
            ) => "Find the markers",
            Some("markers" | "traverse") => "Vault over the stand",
            Some("vault") => "Reach the sea",
            Some("swim") => "Return to shore and equip the reward",
            Some("equipped") => "Five quests complete",
            Some("finish") => "Three quests complete",
            Some("journal-full" | "end") => "Journey complete",
            Some("level" | "experience") => "Collect experience",
            Some("earned" | "spent") => "Improve health",
            Some("practice") => "Train a skill",
            Some("skills") => "Skills updated",
            Some("gear" | "display") => "Find the equipment stands",
            Some("body" | "legs" | "hands" | "head") => "Equip the full set",
            Some("feet" | "outfit") => "Five pieces equipped",
            Some("switches") => "Find the switch panel",
            Some("before") => "Invert the three lamps",
            Some("inverted") => "Restore the lamp group",
            Some("restored") => "Find the door control",
            Some("gate") => "Open the door",
            Some("open") => "Door open",
            Some("plan") => "Build with earned planks",
            Some("chair") => "Approach the chair",
            Some("contact") => "Chair blocks movement",
            Some("start" | "journal") => "Find the quest giver",
            Some("talk" | "talk-choice" | "talk-reply") => "Collect the timber",
            Some("collect") => "Go to the workbench",
            Some("station" | "crafted") => "Craft four planks",
            Some("planks" | "deliver" | "deliver-choice") => "Deliver the planks",
            Some("deliver-reply" | "report" | "report-choice") => "Return for payment",
            Some("report-reply" | "reward") => "Accept the next task",
            Some("accept") => "Speak to the recipient",
            Some("signal") => "Find the shipment",
            Some("completed") => "Both quests complete",
            _ => "Follow the path",
        }
    }
}
