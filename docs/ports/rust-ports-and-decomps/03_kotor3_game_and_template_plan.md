# *Zodiac Prince* — Original Space-Opera cRPG & Diegetic Sandbox Plan

> **Working Title / Template:** *Zodiac Prince* (`templates/zodiac-prince/`, clean-room original IP, `MPL-2.0` runtime)  
> **Engine Foundations:** `foreplay-rpg`, `foreplay-abilities`, `foreplay-ai`, `foreplay-core`, `foreplay-net`, `foreplay-polyamour`, `foreplay-render`  
> **REA Sources:** `reone` (VFS/2DA/DLG/NWScript/d20), `kotor-coop` (party co-op), `brotor` (modern UI/controller/PBR), `kotor-recomp` (60+ FPS/widescreen), `kjk-engine` (optional real-time blade/astral mode)

---

## 0. Setting, Factions & Dual-Axis Psychology (Post-KOTOR 2 Spiritual Sequel)

Jumping off from a shattered post-war galaxy (echoing the aftermath of *KOTOR 2*: a vanished council, a hollowed-out "cosmic wound" in the Outer Rim, and fractured remnant orders), *Zodiac Prince* replaces cartoon good-vs-evil with three morally complex factions and **two independent character meters**:

### 0.1 The Three Factions
1. **Corpus-Invictus (Order / Ascetic Monasticism):**
   - Treated **at least as ruthless and sinister as the Saturnites**. They **abduct children** from families across the Rim to indoctrinate them into emotionless monastic soldiers, enforce ideological orthodoxy, and erase personal attachments.
   - *Tangible Benefits:* Unmatched institutional logistics, civic protection, orbital quarantine, healing arts, and disciplined collective defense.
2. **Saturnites (Willpower / Objectivist Individualists):**
   - See themselves as the **oppressed creators, architects, and sovereign minds** (explicitly inspired by *The Fountainhead* and *Atlas Shrugged*). They reject Corpus-Invictus child-conscription and forced collectivism, championing radical merit, personal ambition, and breaking the Order's monopoly.
   - *Tangible Benefits & Flaws:* Just as many real benefits as Corpus-Invictus—technological innovation, meritocratic patronage, self-determination, and fierce loyalty to chosen peers—paired with ruthless egoism and collateral damage when unchecked.
3. **Pagans (The Grey / Earthly-Cosmic Pragmatists):**
   - Reject both monastic child-stealing and hyper-individualist dogma. Grounded in local worlds, ancestral stellar rites, and pragmatic balance—distrusted by both Orders.

### 0.2 Dual Alignment & Psychology Meters (`foreplay-rpg::alignment`)
1. **Light ↔ Dark Axis** *(Classic KOTOR 1/2):* Self-sacrifice, harmony, and collective order vs. self-will, passion, and personal dominion.
2. **Psychology Meter — Grounded ↔ Out of Touch (Detached):**
   - **Independent of Light/Dark** and **equally double-edged** (can be just as good or bad as Light or Dark).
   - **High Grounded:** Street-smart, present, sees people as real individuals. Unlocks barter/streetwise/companion-bond bonuses and Pagan folk-insight, but leaves you vulnerable to grief, betrayal, and emotional attachment.
   - **High Out of Touch (Detached / Cosmic):** Ivory-tower abstraction or megalomaniacal tunnel vision—shared by both cold Corpus-Invictus elders *and* obsessive Saturnite architects. Unlocks terrifying authority, fear/persuasion immunity, and cosmic-scale tactical clarity, but alienates ordinary citizens and warps companion Influence.

### 0.3 Premise (Jumping Off from *KOTOR 2*)
After the last galactic war tore a silent scar across the Outer Rim, the old **Corpus-Invictus** elders vanished into the deep core while **Saturnite** enclaves fractured into competing industrial baronies. You are the **Zodiac Prince**—an exiled heir with a fractured memory and a resonance tied to that cosmic scar—hunted by Corpus-Invictus child-collectors, courted by Saturnite industrialists looking to "shrug off" the Order's grip, and watched by Pagan mystics who believe either side will burn the sky.

---

## 1. Core Vision: Best of KOTOR 1 + KOTOR 2 + Modern Upgrades

Yes—combining the architectural lessons from `reone`, `kotor-coop`, `brotor`, `kotor-recomp`, and `kjk-engine` gives Foreplay everything needed to build a **brand-new, original-IP "KOTOR 3-style" space-opera cRPG** (and reusable `templates/space-opera-crpg/` template):

| Feature Source | What We Take | Foreplay Implementation |
| :--- | :--- | :--- |
| **KOTOR 1** | Crisp 3-act pacing, mobile starship hub, planet-hop galaxy map, iconic companion banter, swoop/turret mini-games, RTwP d20 combat | `foreplay-rpg::{QuestLog, DialogueGraph}`, `foreplay-abilities` turn/round queue |
| **KOTOR 2 (TSL)** | **Companion Influence** (light/dark drift & teaching Force/mystic arts), **Prestige Classes**, **Workbench + Lab Breakdown** (deconstruct loot into Components/Chemicals, slot emitters/lenses/crystals/overlays/underlays), **7 Combat Forms + Force Forms**, **Passive Party Skill Checks** (Repair/Awareness/Computer/Security/Treat Injury), **Inter-Party Ship Scenes**, and **Split-Party Missions** | `foreplay-rpg::{CraftingRegistry, EquipmentSlots, LootTable}`, `foreplay-abilities` stance/form tags |
| **KOTOR Co-Op** | Drop-in 2–4 player host-authoritative co-op where friends control companions, vote/share in dialogue, and sync area transitions | `foreplay-net` + `foreplay-rpg` party ownership |
| **Brotor / Recomp** | 120Hz+ uncapped sim, modern controller radial/quick-bar HUD, weapon holstering, PBR lighting, SSAO, dynamic grass/water | `foreplay-render`, `foreplay-platform::InputMap`, `foreplay-editor` |
| **kjk-engine** | **Dual Combat Mode** toggle: Classic RTwP d20 *or* Real-Time 3rd-Person Action/Blade combat | `foreplay-abilities::duel` + `foreplay-physics` |

---

## 2. Engine Gaps to Close (Small, High-Leverage Additions)

Foreplay already has `Inventory`, `EquipmentSlots`, `CraftingRegistry`, `QuestLog`, `DialogueGraph`, `SaveLedger`, `UtilityBrain`, `HtnPlanner`, `AbilitySystemComponent`, and `AnimationTree`. To reach 100% KOTOR-3 parity, we add 4 focused modules:

1. **Data-Table Loader (`foreplay-rpg::tables`):** CSV/RON/2DA-style relational stat tables (Classes, Feats, Powers, Stances, Skill DCs, Upgrade Parts) so designers and AI agents can balance the whole RPG without recompiling Rust.
2. **Cinematic Dialogue Director (`foreplay-rpg::dialogue` + `foreplay-core`):** Extend `DialogueGraph` with speaker-tag camera presets (over-the-shoulder, 2-shot, close-up), animation/emote triggers, skill/influence check branches (`[Persuade]`, `[Awareness]`, `[Influence >= 70]`), and co-op vote/speaker-lock hooks.
3. **RTwP Queue + Tactical Pause (`foreplay-abilities::rtwp`):** 3-second combat round ticker, 4-action per-character command queue, auto-pause triggers (Enemy Sighted, Party Low HP, Target Defeated), and seamless toggle to real-time action (`duel`).
4. **Companion Influence & Dual-Axis Matrix (`foreplay-rpg::party`):** Per-companion `influence: i32` (`-100..=100`), `light_dark: i32`, and `grounded_detached: i32` (so companions react not just to *whether* you're Light/Dark, but *how out of touch* you've become), plus training/prestige-class thresholds and hidden backstory dialogues.

---

## 3. All-New Galaxy: Planets & Maps Blueprint

6 playable zones (1 mobile hub + 5 full planets), each designed around Foreplay's strongest subsystems:

| # | World / Map | Visual & Biome Theme | Core Gameplay & Moral Hook | Foreplay Tech Showcase |
| :-: | :--- | :--- | :--- | :--- |
| **0** | **The *Ashwalker* (Hub Ship)** | Modular gunmetal/warm-lit corvette; cargo bay, medbay, workbench, holomap bridge | Companion quarters, workbench crafting, turret/board-game mini-games, galaxy travel | `foreplay-polyamour` modular interior, `foreplay-rpg` stash & crafting |
| **1** | **Vespera Station (Starter World)** | Rain-slicked vertical ring-city, neon lower docks, syndicate spire, cantina | Stranded-on-arrival intrigue: side with Dockworkers, Syndicate, or Port Authority | `foreplay-render` wet PBR/GI, `foreplay-ai::crowd` cantina/street NPCs |
| **2** | **Thalassia (Sunken Monoliths)** | Tropical archipelago, half-submerged ancient temples, bioluminescent sea caves | Ancient Force/psionic echoes; awaken or seal the submerged resonator | `foreplay-render::water` (FluidFlux + waves), Surface Nets SDF caves |
| **3** | **Krag-7 (Foundry & Ash)** | Geothermal mining canyon, automated droid foundry, corporate labor camps | Resource-scarcity dilemma; sabotage or weaponize the foundry's AI core | `foreplay-rpg` heavy crafting/droids, `foreplay-ai` patrol stealth |
| **4** | **Iskandar (Glacial Enclave)** | High-altitude frozen monastery, aurora skybox, shattered-moon horizon | Isolated scholars & exiles; uncover the truth behind the player's lost past | `foreplay-render::celestial_sky`, snow/ice shaders |
| **5** | **Nyx-Null (Endgame Citadel)** | Dead-star obsidian world & derelict dreadnought graveyard | Multi-party split assault (your non-active companions run a parallel squad!) | `foreplay-core::world_director`, multi-squad boss encounters |

---

## 4. All-New Character Roster & Meshy AI Asset Pipeline

### 4.1 Meshy AI → Foreplay Character Pipeline (Proven Ready)
Foreplay's [01_feature_audit.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/rust-ports-and-decomps/01_feature_audit.md) already verified the **24-joint Mixamo `.glb`** pipeline (`Meshy_AI_..._animated_mixamo_All_animation.glb`). For every new character:
1. **Generate in Meshy AI:** Create base character mesh + PBR textures (Albedo, Normal, Roughness/Metallic/AO).
2. **Rig & Animate:** Auto-rig to the standard 24-bone Mixamo skeleton; export `.glb` with core locomotion/combat clips (idle, walk, run, 1H/2H blade, blaster/dual-pistol, cast, hit, knockdown).
3. **Facial & Variant Polish in `foreplay-polyamour`:** Add `ShapeKeySet` blendshapes (blink, talk/visemes, angry, smirk) for dialogue close-ups + modular armor/robe attachment sockets (`Head`, `Chest`, `Hands`, `Belt`, `WeaponR`, `WeaponL`).
4. **Compress & Package:** Pack textures via `.fntc` (`foreplay-render::ntc`) so a full cast of high-res Meshy characters stays lightweight in VRAM and `.fpck` size.

### 4.2 Party Archetypes (6 Companions + Player)
1. **The Zodiac Prince (Customizable Protagonist):** Exiled heir with a fractured memory and resonance to the Rim's cosmic scar; can walk Corpus-Invictus, Saturnite, or Pagan paths.
2. **Ex-Invictus Deserter (Soldier/Tank):** Escaped child-conscript who hates the Order's abductions; high Influence unlocks squad-level defensive doctrines.
3. **Saturnite Guild Engineer / Slicer (Tech Specialist):** *Fountainhead*-style visionary architect/pilot; unlocks ship upgrades, droid mods, and corporate bypasses.
4. **Pagan Star-Seer (Mystic/Healer):** Folk-mystic who reads your `Grounded ↔ Out of Touch` drift and warns when either Order goes too far.
5. **Relic Hunter / Bounty Tracker (Ranged DPS):** Dual-pistol/rifle mercenary with grapple/gadget abilities.
6. **Ancient Synthesized Construct (Droid/Golem):** Dry-humored combat/protocol chassis with modular parts crafting.
7. **Rival Turned Ally (Wildcard Duelist):** Saturnite or Corpus-Invictus prodigy unlocked mid-game on Krag-7; tests your Influence and `Out of Touch` persuasion checks.

---

## 5. Phased Build Roadmap

- **Phase K1 — Engine Core (`foreplay-rpg` + `foreplay-abilities`):** `2DA`/RON tables, Cinematic `DialogueGraph` camera/skill-check nodes, `rtwp` 3s round queue, and `Influence` tracking.
- **Phase K2 — Greybox Hub + Planet 1 (*The Ashwalker* + *Vespera Station*):** Blockout with `foreplay-polyamour` `PolyPipe`, wire 1st companion + workbench + 1st main quest + co-op join.
- **Phase K3 — Meshy Cast & Combat Polish:** Import rigged Meshy `.glb` cast, wire `AnimationTree` + `ShapeKeySet` dialogue visemes + dual RTwP/Real-Time combat toggle.
- **Phase K4 — Planets 2–5 & Endgame Split-Squad:** Build *Thalassia*, *Krag-7*, *Iskandar*, and *Nyx-Null* with reusable biome/lighting presets.

---

## 6. "GTA × KOTOR": Making It a Fully Diegetic, Lived-In Sandbox

By combining Foreplay's UE ports (`Hyper`, `Moore's`, `Voyager`, `WorldDirector`, `AthenaAI`, `Procedural Climbing`) with the Rust/GTA/Immersive-Sim ports (`openrw`, `dx-rust`, `reburn3`, `OpenMCM2`, `OpenGOAL`), we can elevate the game from "corridor-and-hub cRPG" into a **seamless, diegetic, lived-in galaxy**:

1. **Lived-In City Simulation (`WorldDirector` + `NpcSchedule` + `CelestialVault`):**
   - Full diurnal cycle on each planet: shops/cantinas shift crowds, dockworkers clock out, security patrols sweep alleys at night, and 4-tier `WorldDirector` LOD streaming keeps streets dense without frame drops.
2. **GTA-Style Wanted Heat, Bounty Hunters & Immersive-Sim Freedom (`openrw` + `dx-rust` + `foreplay-ai`):**
   - **Planet/Faction Heat:** Committing crimes or drawing blades in restricted zones escalates local security -> heavy enforcers -> cross-planet bounty hunter ambushes.
   - **Multiple Solutions:** Hack cameras/turrets (`dx-rust`), radial-pick locks (`Moore's`), sneak via light/shadow stealth (`NPC Eyes Sight`), or slice/blast through vents.
3. **Seamless Drivable Speeders & Swoop Bikes (`foreplay-physics::vehicle` + `reburn3` + `OpenMCM2`):**
   - Hop on/hijack hover-speeders and swoop bikes across open districts and canyons with zero loading-screen transitions.
4. **100% Diegetic UI & Physicalized World (`Moore's` + `brotor` + `foreplay-polyamour`):**
   - **In-World Interfaces:** Physical 3D ship holomap on the *Ashwalker* bridge, diegetic wrist-comm datapad, 3D page-turning lore books (`Moore's`), in-world security terminals, visible holstered weapons/upgrades, and 3D workbench weapon-part assembly.
5. **Seamless Interiors & Verticality (`OpenGOAL` + `Voyager` + `Procedural Climbing`):**
   - Walk straight from street -> cantina -> hangar -> ship ramp without loading screens, plus Control Rig climbing/vaulting and TPS cover (`Voyager`) blended seamlessly with RTwP tactical pause.

---

## 7. KOTOR 1 & 2 Iconic Moments → GTA/RDR2-Scale World & Mechanics Matrix

Every world in *Zodiac Prince* strings together the greatest moments from *KOTOR 1 & 2* and upgrades them with modern seamless scale, spry superhero/parkour locomotion, vehicles, alien ecosystems, and *Life is Strange: True Colors*-level diegetic intimacy:

| World | KOTOR 1 & 2 Equivalents | Classic Moments Kept | Modern "GTA × RDR2 × Life is Strange" Upgrade |
| :--- | :--- | :--- | :--- |
| **0. *The Ashwalker* & Prologue** | *Endar Spire* + *Peragus* + *Ebon Hawk* | Eerie derelict prologue escape; ship as living home with crew banter, crafting, and mini-games | **No fade-to-black:** Walk straight up/down the boarding ramp into live cities; inspect physical ship systems; crew follows daily sleep/repair/training schedules |
| **1. Vespera Station** | *Taris* + *Nar Shaddaa* + *Citadel Station* | Multi-tier Upper/Lower/Undercity, cantina dueling ring, pazaak/bounty board, swoop turf war, syndicate spire heist | **GTA-scale vertical megacity:** Hijack/fly hovercars in 3D traffic lanes; wall-run, vault & grapple across neon rooftops; walk seamlessly into dozens of live cantinas/shops/apartments; **diegetic aura-reading** on objects & NPCs (*True Colors*-style emotional echoes tied to `Grounded ↔ Out of Touch`) |
| **2. Thalassia** | *Manaan* + *Kashyyyk* + *Rakata Prime* | Neutral ocean-city courtrooms, deep-sea lab with leviathan tension, canopy vs. shadow-floor, sunlit temple ruins | **Interactive FluidFlux Ocean + Diving:** Swim/dive into half-submerged SDF sea caves with real caustics; ride amphibious alien mounts; seamless boat/skimmer traversal; dynamic tides & storm swells |
| **3. Krag-7** | *Korriban* + *Dxun* + *Onderon* | Saturnite Academy trials & tomb delving, rival prodigy politics, Beast Riders, predator jungle & bunker siege | **RDR2-style Living Ecosystem + Canyon Racing:** Tame/ride alien beasts across geothermal canyons; dynamic predator/pack AI (`AthenaAI` + `Flock`); destructible Saturnite duel arenas; high-speed canyon swoop chases (`reburn3` / `OpenMCM2`) |
| **4. Iskandar** | *Dantooine* + *Atris's Polar Academy* | Frontier murder mystery, crystal caves, enclave ruins, icy sanctuary of stolen relics & philosophical confrontation | **RDR2 Frontier + Intimate Character Drama:** Ride snow-beasts across aurora glaciers (`celestial_sky`); physical crime-scene investigation (no HUD waypoints); quiet fireside/monastery scenes where companions confront your `Out of Touch` drift |
| **5. Nyx-Null** | *Malachor V* + *Star Forge* + *Ravager* | Shattered dead world, boarding a colossal derelict dreadnought, split-party B-team assault | **Zero-Cut Multi-Squad Climax:** Low-gravity superhero leaps across crumbling hulls; real-time switching between your protagonist's strike team and your companion B-team |

### Core Modern Traversal & Interaction Pillars (Impossible in 2003)
- **Spry Parkour & Superhero Locomotion:** Wall-running, ledge-mantling (`Procedural Climbing`), force/astral air-dashes, kinetic leaps, and grapple-hooks—making vertical cities and ruined monoliths a playground.
- **Seamless Vehicles & Alien Mounts:** Hovercars in 3D city traffic, canyon swoop bikes, and tamed alien fauna with distinct handling, stamina, and combat-mounting (`foreplay-physics::vehicle` + `reburn3` + `OpenMCM2`).
- **True Seamless Interiors:** Every cantina, clinic, apartment, and hangar is streamed live in-world (`WorldDirector` + `OpenGOAL` zone streaming)—zero loading doors.
- **Diegetic Empathy & Environmental Storytelling:** Like *Life is Strange: True Colors*, touching personal relics, reading room atmospheres, and listening to ambient street conversations reveals quests and shifts your `Grounded ↔ Out of Touch` meter organically without floating quest-marker clutter.

---

## 8. World-by-World Modern Mechanics & Bounty-Hunter Systems

### 8.1 *Star Wars: Bounty Hunter* (2024 Remaster) & *Outlaws* Mechanics to Incorporate
- **Slow-Mo Bounty Visor & "Dead or Alive" Warrants (*Bounty Hunter* 2024):** Toggle a first-person/HUD scanner that slightly slows time so you can scan live crowds, cantinas, and traffic for **optional secondary bounties**, weakspots, and warrant terms (*Alive-only* via whipcord/stun/non-lethal takedowns pays double vs. lethal elimination).
- **Dual-Target Gunplay & Gadget Arsenal (*Bounty Hunter*):** Independent dual-pistol lock-on (track two targets simultaneously), recharging jetpack/jump-thrusters for verticality, wrist-flamethrower/toxic-darts/stasis-cord, and a **plasma cutting torch** to slice open sealed vents and grates for non-linear entry.
- **Companion Field Assist & Syndicate Turf (*Outlaws*):** Command your droid/creature companion mid-stealth to distract guards, fetch keycards, or sabotage alarms; juggle dynamic **Faction Reputation** across Corpus-Invictus, Saturnites, and local syndicates.

### 8.2 Deep Modern Experiences Per World
1. **Vespera Station (Vertical Neon Megacity):**
   - *Mechanics:* Slow-mo bounty scanning in packed cantinas; alive-capture whipcord chases across rooftops; *GTA*-style 3D hovercar traffic hijacking; *Mirror's Edge*-style wall-run/grapple/jetpack parkour; *Deus Ex* camera/turret hacking; high-stakes Pazaak/Sabacc tables with bluffing/empathy tells.
2. **Thalassia (Sunken Monoliths & Archipelago):**
   - *Mechanics:* Seamless skimmer/boat piloting + *Subnautica*-style deep-sea diving into Surface Nets sea caves; dynamic tides and storm swells (`foreplay-render::water`); amphibious alien mounts; sonar/visor scanning for sunken relics; non-lethal stasis traps against abyssal leviathans; floating-spire tribunal politics.
3. **Krag-7 (Geothermal Foundry & Beast Canyons):**
   - *Mechanics:* *RDR2*-style tracking, taming, and riding alien canyon beasts across live predator/pack ecosystems; *Burnout/OpenMCM2*-style high-speed canyon swoop chases and vehicle takedowns; *Hitman*-style multi-route infiltration of the droid foundry; destructible Saturnite duel arenas.
4. **Iskandar (Glacial Enclave & Frontier):**
   - *Mechanics:* *Witcher 3/RDR2*-style physical crime-scene forensics & thermal/aura tracking in dynamic blizzards (`celestial_sky`); snow-beast traversal; *Life is Strange*-style fireside companion confrontations over your `Grounded ↔ Out of Touch` drift; plasma-torch stealth heist inside the Corpus-Invictus relic vault.
5. **Nyx-Null (Shattered Dead-Star Citadel):**
   - *Mechanics:* Variable/low-gravity jetpack & superhero-leap platforming across derelict dreadnought hulls; live **multi-squad switching** (swap between your strike team and companion B-team mid-battle); cosmic-scar gravity/time anomalies in boss encounters.
