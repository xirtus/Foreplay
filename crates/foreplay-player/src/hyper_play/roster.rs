// SPDX-License-Identifier: MPL-2.0
//! Local LI_OMF_Player_Manager exercise. Mirrors BP_InteractionPad_* overlap
//! calls to AC_GS_TeamManager and AC_GS_ScoreManager. One human, no simulated
//! members. Session buttons set the local phase, never control the network.
use super::*;

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
enum Action {
    JoinSpecificTeam,
    RemoveSpecificTeam,
    CreateTeam,
    LeaveTeam,
    BalancePlayer,
    BalanceTeams,
    SwitchTeam,
    SwitchBalanceTeams,
    CleanupTeams,
    AddScoreToPlayer,
    AddScoreToTeam,
    RemoveScoreFromTeam,
    StartWaitingForStart,
    ActiveSession,
    EndSession,
    CreateParty,
    JoinParty,
    LeaveParty,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    version: u8,
    property_sha256: String,
    entries: BTreeMap<u32, (Action, i8)>,
    auto: bool,
    initial: u8,
    maximum: u8,
    members: u8,
    difference: u8,
    balance: bool,
}
#[derive(Debug)]
struct Pad {
    center: Vec3,
    radius: f32,
    action: Action,
    arg: i8,
    export: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, Deserialize, Default)]
enum Phase {
    #[default]
    Ready,
    Waiting,
    Active,
    Ended,
}
#[derive(Debug, Clone, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Journal {
    source: u64,
    scores: Vec<i32>,
    own: Option<usize>,
    player: i32,
    balance: bool,
    phase: Phase,
    contacts: u32,
}
#[derive(Default, Debug)]
pub(super) struct Roster {
    source: u64,
    pads: Vec<Pad>,
    state: Option<Journal>,
    suspended: bool,
}

impl Journal {
    fn new(source: u64) -> Self {
        Self {
            source,
            scores: vec![0; 2],
            own: Some(0),
            player: 0,
            balance: true,
            phase: Phase::Ready,
            contacts: 0,
        }
    }
    fn join(&mut self, i: usize) -> String {
        if i >= self.scores.len() {
            return format!("Team {} unavailable", i + 1);
        }
        self.own = Some(i);
        format!("Joined team {}", i + 1)
    }
    fn apply(&mut self, p: &Pad) -> String {
        use Action::*;
        let n = p.arg as usize;
        match p.action {
            JoinSpecificTeam => self.join(n),
            LeaveTeam => {
                self.own = None;
                "Left team".into()
            }
            SwitchTeam => {
                let i = self.own.map_or(0, |i| (i + 1) % self.scores.len());
                self.join(i)
            }
            BalancePlayer => self.join(self.own.unwrap_or(0)),
            // With one member, team sizes never exceed the authored difference of one.
            BalanceTeams => "No rebalance needed".into(),
            SwitchBalanceTeams => {
                self.balance = !self.balance;
                format!("Balance {}", if self.balance { "on" } else { "off" })
            }
            RemoveSpecificTeam => {
                if n >= self.scores.len() {
                    return format!("Team {} unavailable", n + 1);
                }
                self.scores.remove(n);
                self.own = self.own.filter(|i| *i != n).map(|i| i - usize::from(i > n));
                format!("Removed team {}", n + 1)
            }
            CreateTeam => {
                if self.scores.len() >= 4 {
                    return "Team limit reached".into();
                }
                self.scores.push(0);
                format!("Created team {}", self.scores.len())
            }
            CleanupTeams => {
                let before = self.scores.len();
                if let Some(i) = self.own {
                    self.scores = vec![self.scores[i]];
                    self.own = Some(0);
                } else {
                    self.scores.clear();
                }
                format!("Removed {} empty teams", before - self.scores.len())
            }
            AddScoreToPlayer => {
                self.player = self.player.saturating_add(i32::from(p.arg));
                format!("Player {:+}", p.arg)
            }
            AddScoreToTeam | RemoveScoreFromTeam => {
                let Some(i) = self.own else {
                    return "Join a team first".into();
                };
                self.scores[i] = self.scores[i].saturating_add(i32::from(p.arg));
                format!("Team {} {:+}", i + 1, p.arg)
            }
            ActiveSession | EndSession | StartWaitingForStart => {
                self.phase = match p.action {
                    ActiveSession => Phase::Active,
                    EndSession => Phase::Ended,
                    _ => Phase::Waiting,
                };
                format!("Local match {:?}", self.phase)
            }
            CreateParty | JoinParty | LeaveParty => "Party pad disconnected".into(),
        }
    }
    fn summary(&self) -> String {
        let team = self.own.map_or_else(
            || "No team".into(),
            |i| format!("Team {} · {} pts", i + 1, self.scores[i]),
        );
        format!("{team} / Player {} / {:?}", self.player, self.phase)
    }
}
impl Roster {
    pub(super) fn load(root: &Path, scene: &IrScene, properties: &str) -> Result<Self, String> {
        let mut r = Self::default();
        if !root
            .join("roster.json")
            .try_exists()
            .map_err(|e| e.to_string())?
        {
            return Ok(r);
        }
        let raw = read(root, "roster.json")?;
        let f: File = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if f.property_sha256 != properties
            || f.version != 1
            || f.entries.len() != 28
            || !f.auto
            || (f.initial, f.maximum, f.members, f.difference, f.balance) != (2, 4, 6, 1, true)
        {
            return Err("Unsupported player manager settings".into());
        }
        for n in scene.nodes.values() {
            let p = &n.properties;
            if p.get("package_id") != Some(&IrValue::I64(5661))
                || p.get("hidden") == Some(&IrValue::Bool(true))
            {
                continue;
            }
            let Some(IrValue::I64(id)) = p.get("export_id") else {
                continue;
            };
            let export = u32::try_from(*id).map_err(|_| "Invalid roster export")?;
            let Some(&(action, arg)) = f.entries.get(&export) else {
                continue;
            };
            use Action::*;
            let expected = match action {
                JoinSpecificTeam | RemoveSpecificTeam => (0..=3).contains(&arg),
                AddScoreToTeam => arg == 1,
                RemoveScoreFromTeam => arg == -1,
                AddScoreToPlayer => matches!(arg, -1 | 1 | 2),
                _ => arg == 0,
            };
            if n.class_name != format!("BP_InteractionPad_{action:?}_C")
                || !expected
                || r.pads.iter().any(|p| p.export == export)
            {
                return Err("Malformed roster pad".into());
            }
            let (center, radius) = social::sphere(p, 110., 100.)?;
            r.pads.push(Pad {
                center,
                radius,
                action,
                arg,
                export,
            });
        }
        r.pads.sort_by_key(|p| p.export);
        if !r.pads.is_empty() {
            if r.pads.len() != 28 {
                return Err("Incomplete manager level".into());
            }
            r.source = social::mix(0xcbf29ce484222325, raw.as_bytes());
        }
        Ok(r)
    }
    pub(super) fn snapshot(&self) -> Option<Journal> {
        self.state.clone()
    }
    pub(super) fn restore(&mut self, saved: Option<Journal>) -> Result<(), String> {
        if let Some(j) = &saved
            && (self.pads.is_empty()
                || j.source != self.source
                || j.scores.len() > 4
                || j.own.is_some_and(|i| i >= j.scores.len())
                || j.contacts >> self.pads.len() != 0
                || j.contacts.count_ones() > 1)
        {
            return Err("Invalid player manager checkpoint".into());
        }
        self.state = saved;
        Ok(())
    }
    pub(super) fn digest(&self, seed: u64) -> u64 {
        let Some(j) = &self.state else {
            return seed;
        };
        let mut h = social::mix(seed, &j.source.to_le_bytes());
        h = social::mix(
            h,
            &[
                j.scores.len() as u8,
                j.own.map_or(0, |n| n as u8 + 1),
                u8::from(j.balance),
                j.phase as u8,
            ],
        );
        for score in &j.scores {
            h = social::mix(h, &score.to_le_bytes());
        }
        social::mix(
            social::mix(h, &j.player.to_le_bytes()),
            &j.contacts.to_le_bytes(),
        )
    }
    pub(super) fn step(&mut self, feet: Vec3) -> Option<String> {
        if self.suspended {
            return None;
        }
        let hit = self
            .pads
            .iter()
            .position(|p| social::overlaps(feet, p.center, p.radius));
        if hit.is_none() && self.state.is_none() {
            return None;
        }
        let j = self.state.get_or_insert_with(|| Journal::new(self.source));
        let current = hit.map_or(0, |k| 1 << k);
        let new = current != j.contacts;
        j.contacts = current;
        hit.filter(|_| new).map(|k| j.apply(&self.pads[k]))
    }
    pub(super) fn target(&self, export: u32) -> Option<Vec3> {
        self.pads
            .iter()
            .find(|p| p.export == export)
            .map(|p| p.center)
    }
    pub(super) fn at(&self, export: u32) -> bool {
        self.pads
            .iter()
            .position(|p| p.export == export)
            .is_some_and(|i| self.state.as_ref().is_some_and(|j| j.contacts == 1 << i))
    }
    pub(super) fn scores(&self) -> Option<(Option<usize>, i32, i32)> {
        let j = self.state.as_ref()?;
        Some((j.own, j.player, j.own.map_or(0, |i| j.scores[i])))
    }
    pub(super) fn contact(&self) -> Option<String> {
        self.state
            .as_ref()
            .filter(|j| j.contacts != 0)
            .map(Journal::summary)
    }
}
impl PlayState {
    pub(crate) fn roster_source(&self) -> u64 {
        self.roster.source
    }
    pub(crate) fn suspend_roster(&mut self, v: bool) {
        self.roster.suspended = v;
    }
}

#[test]
#[ignore = "requires mounted Hyper"]
fn mounted_manager_contacts() -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let p = crate::hyper::Project::mount(&dir)?;
    let s = PlayState::load(&dir, &p.instantiate(5661)?.scene)?;
    let mut r = s.roster;
    assert_eq!(r.pads.len(), 28);
    for k in [
        96, 88, 85, 86, 87, 97, 104, 111, 98, 99, 109, 84, 94, 92, 95, 100,
    ] {
        let pos = r.pads[(k - 84) as usize].center;
        assert!(r.step(pos).is_some());
        assert_eq!(r.step(pos), None);
    }
    let j = r.state.as_ref().unwrap();
    assert_eq!((j.own, j.player, j.phase), (Some(0), 2, Phase::Ended));
    assert_eq!(j.scores, [1, -1]);
    let mut bad = j.clone();
    bad.own = Some(2);
    assert!(r.restore(Some(bad)).is_err());
    for k in [93, 110, 93, 90, 93, 99] {
        assert!(r.step(r.target(k).unwrap()).is_some());
    }
    let j = r.state.as_ref().unwrap();
    assert_eq!(j.scores, [1, -1, 0, 0]);
    assert_eq!(j.own, Some(3));
    assert!(!j.balance);
    for k in [105, 91, 103, 91, 89, 93, 89] {
        assert!(r.step(r.target(k).unwrap()).is_some());
    }
    let j = r.state.as_ref().unwrap();
    assert_eq!(j.scores, [0]);
    assert_eq!(j.own, Some(0));
    Ok(())
}
