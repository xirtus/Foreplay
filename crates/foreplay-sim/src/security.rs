// SPDX-License-Identifier: MPL-2.0
//! Security, ownership, permissions, and unified lock/lockpicking systems (`foreplay-sim`).
//!
//! Provides deterministic 120 Hz Bevy `0.20` ECS systems for:
//! - **Permission & Ownership ACLs**: [`PrincipalId`], [`PartyId`], [`GuildId`], [`FactionId`],
//!   [`KeyTagId`], [`ActorCredentials`], [`PermissionAction`] bitflags, [`PermissionScope`], and
//!   [`PermissionSet`] authorization.
//! - **Locks & Radial Lockpicking**: [`LockState`] wrapping [`LockpickMinigame`] with key
//!   unlocking, pick rotation/tension stepping, pick-breakage alarm emission, and 120 Hz
//!   auto-relock timers.
//! - **Deterministic Digesting**: [`SimHasher`] helpers and [`compute_security_digest`].

use std::collections::BTreeMap;
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, Not};

use bevy_ecs::prelude::{Component, Entity, Query, Res, ResMut, World};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use foreplay_core::minigames::{
    LockDifficulty, LockpickConfig, LockpickMinigame, LockpickStatus,
};

use crate::clock::{SimClock, SimRng};
use crate::digest::SimHasher;
use crate::events::SimEventQueue;
use crate::finite_math::{clamp_finite_f32, finite_nonneg_f32};
use crate::ids::{StableEntityIndex, StableSimId};

macro_rules! define_security_id {
    ($name:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(
            Clone,
            Copy,
            Debug,
            Default,
            PartialEq,
            Eq,
            PartialOrd,
            Ord,
            Hash,
            Serialize,
            Deserialize,
        )]
        pub struct $name(pub u32);

        impl $name {
            /// Returns the underlying `usize` index.
            #[must_use]
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }
    };
}

define_security_id!(
    PrincipalId,
    "Unique security principal / player / NPC identifier."
);
define_security_id!(FactionId, "Interned faction identifier.");
define_security_id!(PartyId, "Interned party / squad identifier.");
define_security_id!(GuildId, "Interned guild / clan identifier.");
define_security_id!(KeyTagId, "Interned physical or virtual key tag identifier.");

/// Actor identity, group memberships, admin flag, and carried keys.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActorCredentials {
    pub principal: PrincipalId,
    pub party: Option<PartyId>,
    pub guild: Option<GuildId>,
    pub guild_rank: u8,
    pub faction: Option<FactionId>,
    pub is_admin: bool,
    pub held_keys: Vec<KeyTagId>,
}

impl ActorCredentials {
    /// Creates credentials for `principal` with no group memberships and no keys.
    #[must_use]
    pub const fn new(principal: PrincipalId) -> Self {
        Self {
            principal,
            party: None,
            guild: None,
            guild_rank: 0,
            faction: None,
            is_admin: false,
            held_keys: Vec::new(),
        }
    }

    /// Assigns party membership.
    #[must_use]
    pub const fn with_party(mut self, party: PartyId) -> Self {
        self.party = Some(party);
        self
    }

    /// Assigns guild membership and rank.
    #[must_use]
    pub const fn with_guild(mut self, guild: GuildId, rank: u8) -> Self {
        self.guild = Some(guild);
        self.guild_rank = rank;
        self
    }

    /// Assigns faction membership.
    #[must_use]
    pub const fn with_faction(mut self, faction: FactionId) -> Self {
        self.faction = Some(faction);
        self
    }

    /// Marks this actor as an administrative superuser.
    #[must_use]
    pub const fn with_admin(mut self, is_admin: bool) -> Self {
        self.is_admin = is_admin;
        self
    }

    /// Returns `true` if the actor carries `key`.
    #[must_use]
    pub fn has_key(&self, key: KeyTagId) -> bool {
        self.held_keys.contains(&key)
    }

    /// Adds `key` to `held_keys` if not already present (keeping deterministic sorted order).
    pub fn grant_key(&mut self, key: KeyTagId) {
        if let Err(idx) = self.held_keys.binary_search(&key) {
            self.held_keys.insert(idx, key);
        }
    }

    /// Removes `key` from `held_keys`. Returns `true` if it was present.
    pub fn revoke_key(&mut self, key: KeyTagId) -> bool {
        if let Ok(idx) = self.held_keys.binary_search(&key) {
            self.held_keys.remove(idx);
            true
        } else {
            false
        }
    }
}

/// Bitflag mask of security-gated gameplay actions.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct PermissionAction(pub u32);

impl PermissionAction {
    pub const NONE: Self = Self(0);
    pub const VIEW: Self = Self(1 << 0);
    pub const OPEN: Self = Self(1 << 1);
    pub const LOOT: Self = Self(1 << 2);
    pub const BUILD: Self = Self(1 << 3);
    pub const DISMANTLE: Self = Self(1 << 4);
    pub const CRAFT: Self = Self(1 << 5);
    pub const OPERATE: Self = Self(1 << 6);
    pub const ADMIN: Self = Self(1 << 7);
    pub const ALL: Self = Self(
        Self::VIEW.0
            | Self::OPEN.0
            | Self::LOOT.0
            | Self::BUILD.0
            | Self::DISMANTLE.0
            | Self::CRAFT.0
            | Self::OPERATE.0
            | Self::ADMIN.0,
    );

    /// Constructs a mask truncated to valid [`PermissionAction`] bits.
    #[must_use]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits & Self::ALL.0)
    }

    /// Returns the raw `u32` bitmask.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns `true` when no action bits are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if all bits in `required` are present in `self`.
    #[must_use]
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    /// Returns the bitwise union of `self` and `other`.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `self` with all bits in `other` cleared.
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl BitOr for PermissionAction {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for PermissionAction {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for PermissionAction {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for PermissionAction {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl Not for PermissionAction {
    type Output = Self;

    fn not(self) -> Self::Output {
        Self(!self.0 & Self::ALL.0)
    }
}

/// Access-control scope used to configure [`PermissionSet`] masks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PermissionScope {
    Owner,
    Party,
    GuildMinRank(u8),
    Whitelist,
    Faction,
    Public,
}

/// Entity access-control list component supporting owner, party, ranked guild, whitelist, faction, and public masks.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionSet {
    pub owner: Option<PrincipalId>,
    pub party: Option<PartyId>,
    pub guild: Option<GuildId>,
    pub faction: Option<FactionId>,
    pub whitelist: BTreeMap<PrincipalId, PermissionAction>,
    pub owner_actions: PermissionAction,
    pub party_actions: PermissionAction,
    pub guild_rank_actions: BTreeMap<u8, PermissionAction>,
    pub whitelist_actions: PermissionAction,
    pub faction_actions: PermissionAction,
    pub public_actions: PermissionAction,
}

impl PermissionSet {
    /// Creates an empty [`PermissionSet`] with no owner and no permissions granted.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`PermissionSet`] owned by `owner` with [`PermissionAction::ALL`] for the owner.
    #[must_use]
    pub fn owned_by(owner: PrincipalId) -> Self {
        Self {
            owner: Some(owner),
            owner_actions: PermissionAction::ALL,
            ..Self::default()
        }
    }

    /// Sets the party ID and grants `actions` to party members.
    #[must_use]
    pub fn with_party(mut self, party: PartyId, actions: PermissionAction) -> Self {
        self.party = Some(party);
        self.party_actions = actions;
        self
    }

    /// Sets the guild ID and grants `actions` to guild members of at least `min_rank`.
    #[must_use]
    pub fn with_guild(mut self, guild: GuildId, min_rank: u8, actions: PermissionAction) -> Self {
        self.guild = Some(guild);
        self.guild_rank_actions.insert(min_rank, actions);
        self
    }

    /// Sets the faction ID and grants `actions` to faction members.
    #[must_use]
    pub fn with_faction(mut self, faction: FactionId, actions: PermissionAction) -> Self {
        self.faction = Some(faction);
        self.faction_actions = actions;
        self
    }

    /// Sets public actions allowed for any actor.
    #[must_use]
    pub fn with_public(mut self, actions: PermissionAction) -> Self {
        self.public_actions = actions;
        self
    }

    /// Overwrites the action mask for `scope`.
    pub fn set_scope_actions(&mut self, scope: PermissionScope, actions: PermissionAction) {
        match scope {
            PermissionScope::Owner => self.owner_actions = actions,
            PermissionScope::Party => self.party_actions = actions,
            PermissionScope::GuildMinRank(rank) => {
                if actions.is_empty() {
                    self.guild_rank_actions.remove(&rank);
                } else {
                    self.guild_rank_actions.insert(rank, actions);
                }
            }
            PermissionScope::Whitelist => self.whitelist_actions = actions,
            PermissionScope::Faction => self.faction_actions = actions,
            PermissionScope::Public => self.public_actions = actions,
        }
    }

    /// Adds `actions` bits to `scope`.
    pub fn grant_scope(&mut self, scope: PermissionScope, actions: PermissionAction) {
        let updated = self.scope_actions(scope).union(actions);
        self.set_scope_actions(scope, updated);
    }

    /// Clears `actions` bits from `scope`.
    pub fn revoke_scope(&mut self, scope: PermissionScope, actions: PermissionAction) {
        let updated = self.scope_actions(scope).difference(actions);
        self.set_scope_actions(scope, updated);
    }

    /// Returns the currently configured action mask for `scope`.
    #[must_use]
    pub fn scope_actions(&self, scope: PermissionScope) -> PermissionAction {
        match scope {
            PermissionScope::Owner => self.owner_actions,
            PermissionScope::Party => self.party_actions,
            PermissionScope::GuildMinRank(rank) => self
                .guild_rank_actions
                .get(&rank)
                .copied()
                .unwrap_or(PermissionAction::NONE),
            PermissionScope::Whitelist => self.whitelist_actions,
            PermissionScope::Faction => self.faction_actions,
            PermissionScope::Public => self.public_actions,
        }
    }

    /// Adds or updates a principal on the explicit whitelist with `actions`.
    pub fn grant_whitelist(&mut self, principal: PrincipalId, actions: PermissionAction) {
        self.whitelist.insert(principal, actions);
    }

    /// Removes `principal` from the explicit whitelist. Returns `true` if previously present.
    pub fn revoke_whitelist(&mut self, principal: PrincipalId) -> bool {
        self.whitelist.remove(&principal).is_some()
    }

    /// Computes the effective [`PermissionAction`] mask available to `actor`.
    #[must_use]
    pub fn effective_actions(&self, actor: &ActorCredentials) -> PermissionAction {
        if actor.is_admin {
            return PermissionAction::ALL;
        }

        let mut mask = self.public_actions;

        if self.owner == Some(actor.principal) {
            mask |= self.owner_actions;
        }
        if self.party.is_some() && self.party == actor.party {
            mask |= self.party_actions;
        }
        if self.guild.is_some() && self.guild == actor.guild {
            for (&min_rank, &rank_mask) in &self.guild_rank_actions {
                if actor.guild_rank >= min_rank {
                    mask |= rank_mask;
                }
            }
        }
        if let Some(&wl_mask) = self.whitelist.get(&actor.principal) {
            mask |= wl_mask | self.whitelist_actions;
        }
        if self.faction.is_some() && self.faction == actor.faction {
            mask |= self.faction_actions;
        }

        mask
    }

    /// Verifies that `actor` is permitted to perform all bits in `action`.
    pub fn authorize(
        &self,
        actor: &ActorCredentials,
        action: PermissionAction,
    ) -> Result<(), SecurityError> {
        let granted = self.effective_actions(actor);
        if action.is_empty() || granted.contains(action) {
            Ok(())
        } else {
            Err(SecurityError::PermissionDenied {
                principal: actor.principal,
                required: action,
                granted,
            })
        }
    }
}

/// Deterministic security and lock error type.
#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SecurityError {
    #[error("permission denied for {principal:?}: required {required:?}, granted {granted:?}")]
    PermissionDenied {
        principal: PrincipalId,
        required: PermissionAction,
        granted: PermissionAction,
    },
    #[error("target lock is already unlocked")]
    AlreadyUnlocked,
    #[error("target lock is already locked")]
    AlreadyLocked,
    #[error("lock is currently being picked by {active_picker:?}")]
    LockBusy { active_picker: StableSimId },
    #[error("no active lockpicking session on target")]
    NoActiveLockpick,
    #[error("actor {actual:?} is not the active picker ({expected:?})")]
    NotActivePicker {
        expected: Option<StableSimId>,
        actual: StableSimId,
    },
    #[error("missing required key {required:?}")]
    MissingKey { required: Option<KeyTagId> },
    #[error("no lockpicks available")]
    OutOfPicks,
    #[error("unknown entity {0:?}")]
    UnknownEntity(StableSimId),
    #[error("entity {entity:?} missing required component {component}")]
    MissingComponent {
        entity: StableSimId,
        component: String,
    },
    #[error("non-finite floating-point parameter `{parameter}`")]
    NonFiniteParameter { parameter: String },
}

/// ECS lock component combining key matching, alarm radius, auto-relock timer, and [`LockpickMinigame`].
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LockState {
    pub difficulty: LockDifficulty,
    pub locked: bool,
    pub key_tag: Option<KeyTagId>,
    pub alarm_noise_radius: f32,
    pub relock_after_ticks: Option<u32>,
    pub relock_remaining_ticks: u32,
    pub active_picker: Option<StableSimId>,
    pub minigame: Option<LockpickMinigame>,
}

impl Default for LockState {
    fn default() -> Self {
        Self::new(LockDifficulty::Adept, true)
    }
}

impl LockState {
    /// Creates a new lock with the given `difficulty` and initial `locked` state.
    #[must_use]
    pub const fn new(difficulty: LockDifficulty, locked: bool) -> Self {
        Self {
            difficulty,
            locked,
            key_tag: None,
            alarm_noise_radius: 0.0,
            relock_after_ticks: None,
            relock_remaining_ticks: 0,
            active_picker: None,
            minigame: None,
        }
    }

    /// Associates a key tag that can unlock/lock this target without lockpicking.
    #[must_use]
    pub const fn with_key_tag(mut self, key_tag: KeyTagId) -> Self {
        self.key_tag = Some(key_tag);
        self
    }

    /// Sets the noise radius emitted when a lockpick breaks or runs out of picks.
    #[must_use]
    pub fn with_alarm_noise_radius(mut self, radius: f32) -> Self {
        self.alarm_noise_radius = finite_nonneg_f32(radius);
        self
    }

    /// Configures automatic relocking `ticks` ticks after unlocking.
    #[must_use]
    pub const fn with_relock_after_ticks(mut self, ticks: u32) -> Self {
        self.relock_after_ticks = Some(ticks);
        self
    }

    /// Configures automatic relocking `secs` seconds after unlocking at `hz` tick rate.
    #[must_use]
    pub fn with_relock_after_secs(mut self, secs: f32, hz: u32) -> Self {
        let safe_secs = finite_nonneg_f32(secs);
        let ticks = (safe_secs * (hz.max(1) as f32)).round();
        let ticks_u32 = if !ticks.is_finite() || ticks <= 0.0 {
            0
        } else if ticks >= u32::MAX as f32 {
            u32::MAX
        } else {
            ticks as u32
        };
        self.relock_after_ticks = Some(ticks_u32);
        self
    }
}

/// How a lock transitioned to the unlocked state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnlockMethod {
    Key,
    Permission,
    Lockpick,
}

/// Reason an alarm noise event was emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AlarmReason {
    PickBroken,
    OutOfPicks,
    UnauthorizedAttempt,
}

/// Deterministic command targeting security permissions and locks.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum SecurityCmd {
    /// Checks whether `actor` can perform `action` on `target`.
    Authorize {
        actor: StableSimId,
        target: StableSimId,
        action: PermissionAction,
    },
    /// Grants `actions` to `scope` on `target` (requires `ADMIN` on `target`).
    GrantScope {
        actor: StableSimId,
        target: StableSimId,
        scope: PermissionScope,
        actions: PermissionAction,
    },
    /// Revokes `actions` from `scope` on `target` (requires `ADMIN` on `target`).
    RevokeScope {
        actor: StableSimId,
        target: StableSimId,
        scope: PermissionScope,
        actions: PermissionAction,
    },
    /// Grants whitelist `actions` to `principal` on `target` (requires `ADMIN` on `target`).
    GrantWhitelist {
        actor: StableSimId,
        target: StableSimId,
        principal: PrincipalId,
        actions: PermissionAction,
    },
    /// Removes `principal` from `target`'s whitelist (requires `ADMIN` on `target`).
    RevokeWhitelist {
        actor: StableSimId,
        target: StableSimId,
        principal: PrincipalId,
    },
    /// Transfers ownership of `target` to `new_owner` (requires `ADMIN` on `target`).
    TransferOwnership {
        actor: StableSimId,
        target: StableSimId,
        new_owner: PrincipalId,
    },
    /// Unlocks `lock` using a matching `KeyTagId` (or `OPEN` permission when no key tag is set).
    UnlockWithKey {
        actor: StableSimId,
        lock: StableSimId,
    },
    /// Manually locks `lock` (requires matching key, `OPEN`/`ADMIN` permission, or `is_admin`).
    LockTarget {
        actor: StableSimId,
        lock: StableSimId,
    },
    /// Starts a radial lockpicking session on `lock`.
    StartLockpick {
        actor: StableSimId,
        lock: StableSimId,
        picks_available: u32,
        sweet_spot_deg: Option<f32>,
    },
    /// Rotates the active pick on `lock` by `delta_deg`.
    RotateLockpick {
        actor: StableSimId,
        lock: StableSimId,
        delta_deg: f32,
    },
    /// Sets the active pick angle on `lock` directly in degrees (`-90..=90`).
    SetLockpickAngle {
        actor: StableSimId,
        lock: StableSimId,
        angle_deg: f32,
    },
    /// Advances the active lockpicking minigame on `lock` by one simulation tick with `tension_torque`.
    StepLockpick {
        actor: StableSimId,
        lock: StableSimId,
        tension_torque: f32,
    },
    /// Inserts the next pick after a pick breakage on `lock`.
    InsertNextPick {
        actor: StableSimId,
        lock: StableSimId,
    },
    /// Cancels an active lockpicking session on `lock`.
    CancelLockpick {
        actor: StableSimId,
        lock: StableSimId,
    },
}

/// Structured security outcome emitted by [`step_security_system`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SecurityEvent {
    Authorized {
        actor: StableSimId,
        target: StableSimId,
        action: PermissionAction,
    },
    Denied {
        actor: StableSimId,
        target: StableSimId,
        error: SecurityError,
    },
    PermissionsUpdated {
        target: StableSimId,
    },
    Unlocked {
        lock: StableSimId,
        actor: StableSimId,
        method: UnlockMethod,
    },
    Locked {
        lock: StableSimId,
        actor: StableSimId,
    },
    AutoRelocked {
        lock: StableSimId,
    },
    LockpickStarted {
        lock: StableSimId,
        actor: StableSimId,
        difficulty: LockDifficulty,
        picks_remaining: u32,
    },
    LockpickStepped {
        lock: StableSimId,
        actor: StableSimId,
        status: LockpickStatus,
        cylinder_progress: f32,
        pick_durability: f32,
    },
    PickBroken {
        lock: StableSimId,
        actor: StableSimId,
        picks_remaining: u32,
    },
    OutOfPicks {
        lock: StableSimId,
        actor: StableSimId,
    },
    LockpickCancelled {
        lock: StableSimId,
        actor: StableSimId,
    },
    AlarmTriggered {
        lock: StableSimId,
        culprit: StableSimId,
        noise_radius: f32,
        reason: AlarmReason,
    },
    CommandRejected {
        error: SecurityError,
    },
}

fn resolve_entity(index: &StableEntityIndex, id: StableSimId) -> Result<Entity, SecurityError> {
    index.get(id).ok_or(SecurityError::UnknownEntity(id))
}

fn get_credentials<'a>(
    index: &StableEntityIndex,
    creds_query: &'a Query<&ActorCredentials>,
    id: StableSimId,
) -> Result<&'a ActorCredentials, SecurityError> {
    let entity = resolve_entity(index, id)?;
    creds_query
        .get(entity)
        .map_err(|_| SecurityError::MissingComponent {
            entity: id,
            component: "ActorCredentials".to_owned(),
        })
}

fn authorize_admin_mutation(
    index: &StableEntityIndex,
    creds_query: &Query<&ActorCredentials>,
    perm_query: &mut Query<&mut PermissionSet>,
    actor_id: StableSimId,
    target_id: StableSimId,
) -> Result<(), SecurityError> {
    let actor_creds = get_credentials(index, creds_query, actor_id)?.clone();
    let target_entity = resolve_entity(index, target_id)?;
    let perms = perm_query
        .get(target_entity)
        .map_err(|_| SecurityError::MissingComponent {
            entity: target_id,
            component: "PermissionSet".to_owned(),
        })?;
    perms.authorize(&actor_creds, PermissionAction::ADMIN)
}

fn emit_alarm_if_configured(
    events: &mut SimEventQueue<SecurityEvent>,
    lock_id: StableSimId,
    culprit: StableSimId,
    noise_radius: f32,
    reason: AlarmReason,
) {
    let radius = finite_nonneg_f32(noise_radius);
    if radius > 0.0 {
        events.push(SecurityEvent::AlarmTriggered {
            lock: lock_id,
            culprit,
            noise_radius: radius,
            reason,
        });
    }
}

/// Advances all security state for one fixed tick:
/// 1. Counts down 120 Hz auto-relock timers on unlocked [`LockState`] components.
/// 2. Drains [`SimEventQueue<SecurityCmd>`] in FIFO order, executing ACL checks/mutations,
///    key unlocks/locks, and [`LockpickMinigame`] steps while emitting [`SecurityEvent`]s.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn step_security_system(
    clock: Res<SimClock>,
    mut rng: ResMut<SimRng>,
    entity_index: Res<StableEntityIndex>,
    mut cmds: ResMut<SimEventQueue<SecurityCmd>>,
    mut events: ResMut<SimEventQueue<SecurityEvent>>,
    creds_query: Query<&ActorCredentials>,
    mut perm_query: Query<&mut PermissionSet>,
    mut lock_query: Query<(&StableSimId, &mut LockState)>,
) {
    // 1. Step 120 Hz auto-relock timers deterministically (sorted by StableSimId).
    let mut relocked_ids = Vec::new();
    for (&stable_id, mut lock) in &mut lock_query {
        if !lock.locked && lock.relock_after_ticks.is_some() && lock.relock_remaining_ticks > 0 {
            lock.relock_remaining_ticks -= 1;
            if lock.relock_remaining_ticks == 0 {
                lock.locked = true;
                lock.active_picker = None;
                lock.minigame = None;
                relocked_ids.push(stable_id);
            }
        }
    }
    relocked_ids.sort();
    for lock_id in relocked_ids {
        events.push(SecurityEvent::AutoRelocked { lock: lock_id });
    }

    // 2. Process queued security commands in FIFO order.
    let dt_secs = clock.dt_secs() as f32;
    let drained: Vec<SecurityCmd> = cmds.drain().collect();

    for cmd in drained {
        match cmd {
            SecurityCmd::Authorize {
                actor,
                target,
                action,
            } => {
                let res = (|| -> Result<(), SecurityError> {
                    let creds = get_credentials(&entity_index, &creds_query, actor)?;
                    let target_entity = resolve_entity(&entity_index, target)?;
                    let perms = perm_query.get(target_entity).map_err(|_| {
                        SecurityError::MissingComponent {
                            entity: target,
                            component: "PermissionSet".to_owned(),
                        }
                    })?;
                    perms.authorize(creds, action)
                })();
                match res {
                    Ok(()) => events.push(SecurityEvent::Authorized {
                        actor,
                        target,
                        action,
                    }),
                    Err(error) => {
                        events.push(SecurityEvent::Denied {
                            actor,
                            target,
                            error: error.clone(),
                        });
                        events.push(SecurityEvent::CommandRejected { error });
                    }
                }
            }

            SecurityCmd::GrantScope {
                actor,
                target,
                scope,
                actions,
            } => {
                let res = (|| -> Result<(), SecurityError> {
                    authorize_admin_mutation(
                        &entity_index,
                        &creds_query,
                        &mut perm_query,
                        actor,
                        target,
                    )?;
                    let target_entity = resolve_entity(&entity_index, target)?;
                    let mut perms = perm_query.get_mut(target_entity).map_err(|_| {
                        SecurityError::MissingComponent {
                            entity: target,
                            component: "PermissionSet".to_owned(),
                        }
                    })?;
                    perms.grant_scope(scope, actions);
                    Ok(())
                })();
                match res {
                    Ok(()) => events.push(SecurityEvent::PermissionsUpdated { target }),
                    Err(error) => events.push(SecurityEvent::CommandRejected { error }),
                }
            }

            SecurityCmd::RevokeScope {
                actor,
                target,
                scope,
                actions,
            } => {
                let res = (|| -> Result<(), SecurityError> {
                    authorize_admin_mutation(
                        &entity_index,
                        &creds_query,
                        &mut perm_query,
                        actor,
                        target,
                    )?;
                    let target_entity = resolve_entity(&entity_index, target)?;
                    let mut perms = perm_query.get_mut(target_entity).map_err(|_| {
                        SecurityError::MissingComponent {
                            entity: target,
                            component: "PermissionSet".to_owned(),
                        }
                    })?;
                    perms.revoke_scope(scope, actions);
                    Ok(())
                })();
                match res {
                    Ok(()) => events.push(SecurityEvent::PermissionsUpdated { target }),
                    Err(error) => events.push(SecurityEvent::CommandRejected { error }),
                }
            }

            SecurityCmd::GrantWhitelist {
                actor,
                target,
                principal,
                actions,
            } => {
                let res = (|| -> Result<(), SecurityError> {
                    authorize_admin_mutation(
                        &entity_index,
                        &creds_query,
                        &mut perm_query,
                        actor,
                        target,
                    )?;
                    let target_entity = resolve_entity(&entity_index, target)?;
                    let mut perms = perm_query.get_mut(target_entity).map_err(|_| {
                        SecurityError::MissingComponent {
                            entity: target,
                            component: "PermissionSet".to_owned(),
                        }
                    })?;
                    perms.grant_whitelist(principal, actions);
                    Ok(())
                })();
                match res {
                    Ok(()) => events.push(SecurityEvent::PermissionsUpdated { target }),
                    Err(error) => events.push(SecurityEvent::CommandRejected { error }),
                }
            }

            SecurityCmd::RevokeWhitelist {
                actor,
                target,
                principal,
            } => {
                let res = (|| -> Result<(), SecurityError> {
                    authorize_admin_mutation(
                        &entity_index,
                        &creds_query,
                        &mut perm_query,
                        actor,
                        target,
                    )?;
                    let target_entity = resolve_entity(&entity_index, target)?;
                    let mut perms = perm_query.get_mut(target_entity).map_err(|_| {
                        SecurityError::MissingComponent {
                            entity: target,
                            component: "PermissionSet".to_owned(),
                        }
                    })?;
                    perms.revoke_whitelist(principal);
                    Ok(())
                })();
                match res {
                    Ok(()) => events.push(SecurityEvent::PermissionsUpdated { target }),
                    Err(error) => events.push(SecurityEvent::CommandRejected { error }),
                }
            }

            SecurityCmd::TransferOwnership {
                actor,
                target,
                new_owner,
            } => {
                let res = (|| -> Result<(), SecurityError> {
                    authorize_admin_mutation(
                        &entity_index,
                        &creds_query,
                        &mut perm_query,
                        actor,
                        target,
                    )?;
                    let target_entity = resolve_entity(&entity_index, target)?;
                    let mut perms = perm_query.get_mut(target_entity).map_err(|_| {
                        SecurityError::MissingComponent {
                            entity: target,
                            component: "PermissionSet".to_owned(),
                        }
                    })?;
                    perms.owner = Some(new_owner);
                    Ok(())
                })();
                match res {
                    Ok(()) => events.push(SecurityEvent::PermissionsUpdated { target }),
                    Err(error) => events.push(SecurityEvent::CommandRejected { error }),
                }
            }

            SecurityCmd::UnlockWithKey { actor, lock } => {
                let res = (|| -> Result<UnlockMethod, SecurityError> {
                    let creds = get_credentials(&entity_index, &creds_query, actor)?.clone();
                    let lock_entity = resolve_entity(&entity_index, lock)?;
                    let (_, mut lock_state) = lock_query.get_mut(lock_entity).map_err(|_| {
                        SecurityError::MissingComponent {
                            entity: lock,
                            component: "LockState".to_owned(),
                        }
                    })?;

                    if !lock_state.locked {
                        return Err(SecurityError::AlreadyUnlocked);
                    }

                    let method = if let Some(required_key) = lock_state.key_tag {
                        if creds.has_key(required_key) {
                            UnlockMethod::Key
                        } else {
                            emit_alarm_if_configured(
                                &mut events,
                                lock,
                                actor,
                                lock_state.alarm_noise_radius,
                                AlarmReason::UnauthorizedAttempt,
                            );
                            return Err(SecurityError::MissingKey {
                                required: Some(required_key),
                            });
                        }
                    } else if let Ok(perms) = perm_query.get(lock_entity) {
                        perms.authorize(&creds, PermissionAction::OPEN)?;
                        UnlockMethod::Permission
                    } else if creds.is_admin {
                        UnlockMethod::Permission
                    } else {
                        return Err(SecurityError::MissingKey { required: None });
                    };

                    lock_state.locked = false;
                    lock_state.active_picker = None;
                    lock_state.minigame = None;
                    lock_state.relock_remaining_ticks = lock_state.relock_after_ticks.unwrap_or(0);
                    Ok(method)
                })();

                match res {
                    Ok(method) => events.push(SecurityEvent::Unlocked {
                        lock,
                        actor,
                        method,
                    }),
                    Err(error) => events.push(SecurityEvent::CommandRejected { error }),
                }
            }

            SecurityCmd::LockTarget { actor, lock } => {
                let res = (|| -> Result<(), SecurityError> {
                    let creds = get_credentials(&entity_index, &creds_query, actor)?.clone();
                    let lock_entity = resolve_entity(&entity_index, lock)?;
                    let (_, mut lock_state) = lock_query.get_mut(lock_entity).map_err(|_| {
                        SecurityError::MissingComponent {
                            entity: lock,
                            component: "LockState".to_owned(),
                        }
                    })?;

                    if lock_state.locked {
                        return Err(SecurityError::AlreadyLocked);
                    }

                    let allowed = if creds.is_admin {
                        true
                    } else if let Some(req_key) = lock_state.key_tag {
                        creds.has_key(req_key)
                    } else if let Ok(perms) = perm_query.get(lock_entity) {
                        perms.authorize(&creds, PermissionAction::OPEN).is_ok()
                    } else {
                        false
                    };

                    if !allowed {
                        return Err(SecurityError::MissingKey {
                            required: lock_state.key_tag,
                        });
                    }

                    lock_state.locked = true;
                    lock_state.relock_remaining_ticks = 0;
                    lock_state.active_picker = None;
                    lock_state.minigame = None;
                    Ok(())
                })();

                match res {
                    Ok(()) => events.push(SecurityEvent::Locked { lock, actor }),
                    Err(error) => events.push(SecurityEvent::CommandRejected { error }),
                }
            }

            SecurityCmd::StartLockpick {
                actor,
                lock,
                picks_available,
                sweet_spot_deg,
            } => {
                let res = (|| -> Result<(LockDifficulty, u32), SecurityError> {
                    let _ = get_credentials(&entity_index, &creds_query, actor)?;
                    let lock_entity = resolve_entity(&entity_index, lock)?;
                    let (_, mut lock_state) = lock_query.get_mut(lock_entity).map_err(|_| {
                        SecurityError::MissingComponent {
                            entity: lock,
                            component: "LockState".to_owned(),
                        }
                    })?;

                    if !lock_state.locked {
                        return Err(SecurityError::AlreadyUnlocked);
                    }
                    if let Some(active) = lock_state.active_picker
                        && active != actor
                    {
                        return Err(SecurityError::LockBusy {
                            active_picker: active,
                        });
                    }
                    if picks_available == 0 {
                        return Err(SecurityError::OutOfPicks);
                    }
                    if let Some(raw_spot) = sweet_spot_deg
                        && !raw_spot.is_finite()
                    {
                        return Err(SecurityError::NonFiniteParameter {
                            parameter: "sweet_spot_deg".to_owned(),
                        });
                    }

                    let spot = clamp_finite_f32(
                        sweet_spot_deg.unwrap_or_else(|| (rng.next_f32() * 180.0) - 90.0),
                        -90.0,
                        90.0,
                        0.0,
                    );
                    let mg = LockpickMinigame::from_difficulty(
                        lock_state.difficulty,
                        spot,
                        picks_available,
                    );
                    let difficulty = lock_state.difficulty;
                    lock_state.active_picker = Some(actor);
                    lock_state.minigame = Some(mg);
                    Ok((difficulty, picks_available))
                })();

                match res {
                    Ok((difficulty, picks_remaining)) => {
                        events.push(SecurityEvent::LockpickStarted {
                            lock,
                            actor,
                            difficulty,
                            picks_remaining,
                        })
                    }
                    Err(error) => events.push(SecurityEvent::CommandRejected { error }),
                }
            }

            SecurityCmd::RotateLockpick {
                actor,
                lock,
                delta_deg,
            } => {
                if !delta_deg.is_finite() {
                    events.push(SecurityEvent::CommandRejected {
                        error: SecurityError::NonFiniteParameter {
                            parameter: "delta_deg".to_owned(),
                        },
                    });
                    continue;
                }
                let res =
                    with_active_minigame_mut(&entity_index, &mut lock_query, actor, lock, |mg| {
                        mg.rotate_pick(delta_deg);
                    });
                if let Err(error) = res {
                    events.push(SecurityEvent::CommandRejected { error });
                }
            }

            SecurityCmd::SetLockpickAngle {
                actor,
                lock,
                angle_deg,
            } => {
                if !angle_deg.is_finite() {
                    events.push(SecurityEvent::CommandRejected {
                        error: SecurityError::NonFiniteParameter {
                            parameter: "angle_deg".to_owned(),
                        },
                    });
                    continue;
                }
                let res =
                    with_active_minigame_mut(&entity_index, &mut lock_query, actor, lock, |mg| {
                        mg.set_pick_angle(angle_deg);
                    });
                if let Err(error) = res {
                    events.push(SecurityEvent::CommandRejected { error });
                }
            }

            SecurityCmd::StepLockpick {
                actor,
                lock,
                tension_torque,
            } => {
                let res = (|| -> Result<(), SecurityError> {
                    if !tension_torque.is_finite() {
                        return Err(SecurityError::NonFiniteParameter {
                            parameter: "tension_torque".to_owned(),
                        });
                    }
                    let lock_entity = resolve_entity(&entity_index, lock)?;
                    let (_, mut lock_state) = lock_query.get_mut(lock_entity).map_err(|_| {
                        SecurityError::MissingComponent {
                            entity: lock,
                            component: "LockState".to_owned(),
                        }
                    })?;

                    if !lock_state.locked {
                        return Err(SecurityError::AlreadyUnlocked);
                    }
                    if lock_state.active_picker != Some(actor) {
                        return Err(SecurityError::NotActivePicker {
                            expected: lock_state.active_picker,
                            actual: actor,
                        });
                    }
                    let alarm_radius = lock_state.alarm_noise_radius;
                    let relock_after = lock_state.relock_after_ticks;
                    let mg = lock_state
                        .minigame
                        .as_mut()
                        .ok_or(SecurityError::NoActiveLockpick)?;

                    let prev_status = mg.status;
                    let prev_picks = mg.picks_remaining;
                    let status = mg.step(dt_secs, tension_torque);
                    let progress = mg.cylinder_progress;
                    let durability = mg.pick_durability;
                    let picks_remaining = mg.picks_remaining;

                    events.push(SecurityEvent::LockpickStepped {
                        lock,
                        actor,
                        status,
                        cylinder_progress: progress,
                        pick_durability: durability,
                    });

                    match status {
                        LockpickStatus::Unlocked => {
                            lock_state.locked = false;
                            lock_state.active_picker = None;
                            lock_state.minigame = None;
                            lock_state.relock_remaining_ticks = relock_after.unwrap_or(0);
                            events.push(SecurityEvent::Unlocked {
                                lock,
                                actor,
                                method: UnlockMethod::Lockpick,
                            });
                        }
                        LockpickStatus::PickBroken => {
                            if prev_status != LockpickStatus::PickBroken
                                || picks_remaining < prev_picks
                            {
                                events.push(SecurityEvent::PickBroken {
                                    lock,
                                    actor,
                                    picks_remaining,
                                });
                                emit_alarm_if_configured(
                                    &mut events,
                                    lock,
                                    actor,
                                    alarm_radius,
                                    AlarmReason::PickBroken,
                                );
                            }
                        }
                        LockpickStatus::OutOfPicks => {
                            events.push(SecurityEvent::PickBroken {
                                lock,
                                actor,
                                picks_remaining: 0,
                            });
                            events.push(SecurityEvent::OutOfPicks { lock, actor });
                            emit_alarm_if_configured(
                                &mut events,
                                lock,
                                actor,
                                alarm_radius,
                                AlarmReason::OutOfPicks,
                            );
                            lock_state.active_picker = None;
                            lock_state.minigame = None;
                        }
                        LockpickStatus::Locked
                        | LockpickStatus::Turning
                        | LockpickStatus::Binding => {}
                    }

                    Ok(())
                })();

                if let Err(error) = res {
                    events.push(SecurityEvent::CommandRejected { error });
                }
            }

            SecurityCmd::InsertNextPick { actor, lock } => {
                let res = with_active_minigame_mut(
                    &entity_index,
                    &mut lock_query,
                    actor,
                    lock,
                    LockpickMinigame::insert_next_pick,
                );
                if let Err(error) = res {
                    events.push(SecurityEvent::CommandRejected { error });
                }
            }

            SecurityCmd::CancelLockpick { actor, lock } => {
                let res = (|| -> Result<(), SecurityError> {
                    let lock_entity = resolve_entity(&entity_index, lock)?;
                    let (_, mut lock_state) = lock_query.get_mut(lock_entity).map_err(|_| {
                        SecurityError::MissingComponent {
                            entity: lock,
                            component: "LockState".to_owned(),
                        }
                    })?;
                    if lock_state.active_picker != Some(actor) {
                        return Err(SecurityError::NotActivePicker {
                            expected: lock_state.active_picker,
                            actual: actor,
                        });
                    }
                    lock_state.active_picker = None;
                    lock_state.minigame = None;
                    Ok(())
                })();
                match res {
                    Ok(()) => events.push(SecurityEvent::LockpickCancelled { lock, actor }),
                    Err(error) => events.push(SecurityEvent::CommandRejected { error }),
                }
            }
        }
    }
}

fn with_active_minigame_mut(
    entity_index: &StableEntityIndex,
    lock_query: &mut Query<(&StableSimId, &mut LockState)>,
    actor: StableSimId,
    lock: StableSimId,
    f: impl FnOnce(&mut LockpickMinigame),
) -> Result<(), SecurityError> {
    let lock_entity = resolve_entity(entity_index, lock)?;
    let (_, mut lock_state) =
        lock_query
            .get_mut(lock_entity)
            .map_err(|_| SecurityError::MissingComponent {
                entity: lock,
                component: "LockState".to_owned(),
            })?;
    if !lock_state.locked {
        return Err(SecurityError::AlreadyUnlocked);
    }
    if lock_state.active_picker != Some(actor) {
        return Err(SecurityError::NotActivePicker {
            expected: lock_state.active_picker,
            actual: actor,
        });
    }
    let mg = lock_state
        .minigame
        .as_mut()
        .ok_or(SecurityError::NoActiveLockpick)?;
    f(mg);
    Ok(())
}

/// Feeds [`ActorCredentials`] deterministically into `h`.
pub fn hash_actor_credentials(h: &mut SimHasher, creds: &ActorCredentials) {
    h.write_u32(creds.principal.0);
    h.write_u32(creds.party.map_or(u32::MAX, |p| p.0));
    h.write_u32(creds.guild.map_or(u32::MAX, |g| g.0));
    h.write_u8(creds.guild_rank);
    h.write_u32(creds.faction.map_or(u32::MAX, |f| f.0));
    h.write_bool(creds.is_admin);
    h.write_u32(creds.held_keys.len() as u32);
    for key in &creds.held_keys {
        h.write_u32(key.0);
    }
}

/// Feeds [`PermissionSet`] deterministically into `h`.
pub fn hash_permission_set(h: &mut SimHasher, perms: &PermissionSet) {
    h.write_u32(perms.owner.map_or(u32::MAX, |p| p.0));
    h.write_u32(perms.party.map_or(u32::MAX, |p| p.0));
    h.write_u32(perms.guild.map_or(u32::MAX, |g| g.0));
    h.write_u32(perms.faction.map_or(u32::MAX, |f| f.0));
    h.write_u32(perms.owner_actions.0);
    h.write_u32(perms.party_actions.0);
    h.write_u32(perms.whitelist_actions.0);
    h.write_u32(perms.faction_actions.0);
    h.write_u32(perms.public_actions.0);
    h.write_u32(perms.guild_rank_actions.len() as u32);
    for (&rank, &mask) in &perms.guild_rank_actions {
        h.write_u8(rank);
        h.write_u32(mask.0);
    }
    h.write_u32(perms.whitelist.len() as u32);
    for (&principal, &mask) in &perms.whitelist {
        h.write_u32(principal.0);
        h.write_u32(mask.0);
    }
}

fn hash_lock_difficulty(h: &mut SimHasher, diff: LockDifficulty) {
    h.write_u8(match diff {
        LockDifficulty::Novice => 0,
        LockDifficulty::Apprentice => 1,
        LockDifficulty::Adept => 2,
        LockDifficulty::Expert => 3,
        LockDifficulty::Master => 4,
    });
}

fn hash_lockpick_status(h: &mut SimHasher, status: LockpickStatus) {
    h.write_u8(match status {
        LockpickStatus::Locked => 0,
        LockpickStatus::Turning => 1,
        LockpickStatus::Binding => 2,
        LockpickStatus::PickBroken => 3,
        LockpickStatus::Unlocked => 4,
        LockpickStatus::OutOfPicks => 5,
    });
}

/// Feeds [`LockState`] deterministically into `h`.
pub fn hash_lock_state(h: &mut SimHasher, lock: &LockState) {
    hash_lock_difficulty(h, lock.difficulty);
    h.write_bool(lock.locked);
    h.write_u32(lock.key_tag.map_or(u32::MAX, |k| k.0));
    h.write_f32(lock.alarm_noise_radius);
    h.write_u32(lock.relock_after_ticks.unwrap_or(u32::MAX));
    h.write_u32(lock.relock_remaining_ticks);
    h.write_u64(lock.active_picker.map_or(u64::MAX, |id| id.0));
    if let Some(mg) = &lock.minigame {
        h.write_u8(1);
        h.write_f32(mg.config.sweet_spot_deg);
        h.write_f32(mg.config.sweet_spot_half_width_deg);
        h.write_f32(mg.config.partial_turn_falloff_deg);
        h.write_f32(mg.config.max_pick_durability);
        h.write_f32(mg.config.binding_damage_per_sec);
        h.write_f32(mg.config.turn_speed);
        h.write_f32(mg.config.return_speed);
        h.write_f32(mg.pick_angle_deg);
        h.write_f32(mg.tension_torque);
        h.write_f32(mg.cylinder_progress);
        h.write_f32(mg.pick_durability);
        h.write_u32(mg.picks_remaining);
        h.write_f32(mg.jitter_intensity);
        hash_lockpick_status(h, mg.status);
    } else {
        h.write_u8(0);
    }
}

/// Computes a canonical FNV-1a 64-bit digest over all security resources and entities in `world`.
pub fn compute_security_digest(world: &mut World) -> u64 {
    let mut h = SimHasher::new();

    if let Some(clock) = world.get_resource::<SimClock>() {
        h.write_u8(0x01);
        h.write_u64(clock.tick);
        h.write_u32(clock.hz);
    }
    if let Some(rng) = world.get_resource::<SimRng>() {
        h.write_u8(0x02);
        h.write_u64(rng.state());
    }

    let mut entities: Vec<(StableSimId, Entity)> = {
        let mut q = world.query::<(Entity, &StableSimId)>();
        q.iter(world).map(|(e, &id)| (id, e)).collect()
    };
    entities.sort_by_key(|(id, _)| *id);

    h.write_u8(0x60);
    h.write_u32(entities.len() as u32);
    for (stable_id, entity) in entities {
        h.write_u64(stable_id.0);
        if let Some(creds) = world.get::<ActorCredentials>(entity) {
            h.write_u8(0x61);
            hash_actor_credentials(&mut h, creds);
        }
        if let Some(perms) = world.get::<PermissionSet>(entity) {
            h.write_u8(0x62);
            hash_permission_set(&mut h, perms);
        }
        if let Some(lock) = world.get::<LockState>(entity) {
            h.write_u8(0x63);
            hash_lock_state(&mut h, lock);
        }
    }

    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{DEFAULT_SIM_HZ, advance_clock};
    use crate::events::SimOutcome;
    use crate::ids::StableIdAllocator;
    use bevy_ecs::prelude::{IntoScheduleConfigs, Schedule};

    struct SecurityTestHarness {
        world: World,
        schedule: Schedule,
    }

    impl SecurityTestHarness {
        fn new(seed: u64) -> Self {
            let mut world = World::new();
            world.insert_resource(SimClock::new(DEFAULT_SIM_HZ));
            world.insert_resource(SimRng::new(seed));
            world.insert_resource(StableIdAllocator::default());
            world.insert_resource(StableEntityIndex::default());
            world.insert_resource(SimEventQueue::<SecurityCmd>::new());
            world.insert_resource(SimEventQueue::<SecurityEvent>::new());
            world.insert_resource(SimEventQueue::<SimOutcome>::new());

            let mut schedule = Schedule::default();
            schedule.add_systems((advance_clock, step_security_system).chain());
            Self { world, schedule }
        }

        fn spawn<B: bevy_ecs::bundle::Bundle>(&mut self, bundle: B) -> StableSimId {
            let id = self.world.resource_mut::<StableIdAllocator>().alloc();
            let entity = self.world.spawn((id, bundle)).id();
            self.world
                .resource_mut::<StableEntityIndex>()
                .register(id, entity);
            id
        }

        fn push(&mut self, cmd: SecurityCmd) {
            self.world
                .resource_mut::<SimEventQueue<SecurityCmd>>()
                .push(cmd);
        }

        fn step(&mut self) {
            self.schedule.run(&mut self.world);
        }

        fn step_n(&mut self, n: u32) {
            for _ in 0..n {
                self.schedule.run(&mut self.world);
            }
        }

        fn drain_events(&mut self) -> Vec<SecurityEvent> {
            self.world
                .resource_mut::<SimEventQueue<SecurityEvent>>()
                .drain()
                .collect()
        }

        fn get_lock(&self, id: StableSimId) -> &LockState {
            let entity = self.world.resource::<StableEntityIndex>().get(id).unwrap();
            self.world.get::<LockState>(entity).unwrap()
        }

        fn get_perms(&self, id: StableSimId) -> &PermissionSet {
            let entity = self.world.resource::<StableEntityIndex>().get(id).unwrap();
            self.world.get::<PermissionSet>(entity).unwrap()
        }
    }

    #[test]
    fn permission_acl_scopes_and_mutations() {
        let mut h = SecurityTestHarness::new(101);
        let owner_p = PrincipalId(1);
        let party_p = PrincipalId(2);
        let low_guild_p = PrincipalId(3);
        let high_guild_p = PrincipalId(4);
        let wl_p = PrincipalId(5);
        let faction_p = PrincipalId(6);
        let stranger_p = PrincipalId(7);
        let admin_p = PrincipalId(99);

        let owner_ent = h.spawn(ActorCredentials::new(owner_p).with_party(PartyId(10)));
        let party_ent = h.spawn(ActorCredentials::new(party_p).with_party(PartyId(10)));
        let low_guild_ent = h.spawn(ActorCredentials::new(low_guild_p).with_guild(GuildId(20), 2));
        let high_guild_ent =
            h.spawn(ActorCredentials::new(high_guild_p).with_guild(GuildId(20), 5));
        let wl_ent = h.spawn(ActorCredentials::new(wl_p));
        let faction_ent = h.spawn(ActorCredentials::new(faction_p).with_faction(FactionId(30)));
        let stranger_ent = h.spawn(ActorCredentials::new(stranger_p));
        let admin_ent = h.spawn(ActorCredentials::new(admin_p).with_admin(true));

        let mut perms = PermissionSet::owned_by(owner_p)
            .with_party(PartyId(10), PermissionAction::VIEW | PermissionAction::OPEN)
            .with_guild(
                GuildId(20),
                4,
                PermissionAction::VIEW | PermissionAction::OPEN | PermissionAction::LOOT,
            )
            .with_faction(FactionId(30), PermissionAction::VIEW)
            .with_public(PermissionAction::NONE);
        perms.grant_whitelist(wl_p, PermissionAction::CRAFT | PermissionAction::OPERATE);
        let chest = h.spawn(perms);

        // Direct authorization checks across all scopes.
        assert!(
            h.get_perms(chest)
                .authorize(&ActorCredentials::new(owner_p), PermissionAction::ALL)
                .is_ok()
        );
        assert!(
            h.get_perms(chest)
                .authorize(
                    &ActorCredentials::new(party_p).with_party(PartyId(10)),
                    PermissionAction::OPEN
                )
                .is_ok()
        );
        assert!(
            h.get_perms(chest)
                .authorize(
                    &ActorCredentials::new(party_p).with_party(PartyId(10)),
                    PermissionAction::LOOT
                )
                .is_err()
        );
        assert!(
            h.get_perms(chest)
                .authorize(
                    &ActorCredentials::new(low_guild_p).with_guild(GuildId(20), 2),
                    PermissionAction::OPEN
                )
                .is_err()
        );
        assert!(
            h.get_perms(chest)
                .authorize(
                    &ActorCredentials::new(high_guild_p).with_guild(GuildId(20), 5),
                    PermissionAction::LOOT
                )
                .is_ok()
        );
        assert!(
            h.get_perms(chest)
                .authorize(&ActorCredentials::new(wl_p), PermissionAction::CRAFT)
                .is_ok()
        );
        assert!(
            h.get_perms(chest)
                .authorize(
                    &ActorCredentials::new(faction_p).with_faction(FactionId(30)),
                    PermissionAction::VIEW
                )
                .is_ok()
        );
        assert!(
            h.get_perms(chest)
                .authorize(&ActorCredentials::new(stranger_p), PermissionAction::VIEW)
                .is_err()
        );
        assert!(
            h.get_perms(chest)
                .authorize(
                    &ActorCredentials::new(admin_p).with_admin(true),
                    PermissionAction::DISMANTLE
                )
                .is_ok()
        );

        // Non-admin cannot grant scope; owner can grant & revoke.
        h.push(SecurityCmd::GrantScope {
            actor: stranger_ent,
            target: chest,
            scope: PermissionScope::Public,
            actions: PermissionAction::VIEW,
        });
        h.push(SecurityCmd::GrantScope {
            actor: owner_ent,
            target: chest,
            scope: PermissionScope::GuildMinRank(2),
            actions: PermissionAction::VIEW,
        });
        h.push(SecurityCmd::RevokeWhitelist {
            actor: owner_ent,
            target: chest,
            principal: wl_p,
        });
        h.step();

        let events = h.drain_events();
        assert!(matches!(
            events[0],
            SecurityEvent::CommandRejected {
                error: SecurityError::PermissionDenied { .. }
            }
        ));
        assert!(matches!(
            events[1],
            SecurityEvent::PermissionsUpdated { .. }
        ));
        assert!(matches!(
            events[2],
            SecurityEvent::PermissionsUpdated { .. }
        ));

        // Verify updated ACL via Authorize commands.
        h.push(SecurityCmd::Authorize {
            actor: low_guild_ent,
            target: chest,
            action: PermissionAction::VIEW,
        });
        h.push(SecurityCmd::Authorize {
            actor: high_guild_ent,
            target: chest,
            action: PermissionAction::LOOT,
        });
        h.push(SecurityCmd::Authorize {
            actor: wl_ent,
            target: chest,
            action: PermissionAction::CRAFT,
        });
        h.push(SecurityCmd::Authorize {
            actor: party_ent,
            target: chest,
            action: PermissionAction::OPEN,
        });
        h.push(SecurityCmd::Authorize {
            actor: faction_ent,
            target: chest,
            action: PermissionAction::VIEW,
        });
        h.push(SecurityCmd::Authorize {
            actor: admin_ent,
            target: chest,
            action: PermissionAction::ALL,
        });
        h.step();

        let auth_events = h.drain_events();
        assert!(matches!(auth_events[0], SecurityEvent::Authorized { .. }));
        assert!(matches!(auth_events[1], SecurityEvent::Authorized { .. }));
        assert!(matches!(auth_events[2], SecurityEvent::Denied { .. }));
        assert!(matches!(auth_events[4], SecurityEvent::Authorized { .. }));
        assert!(matches!(auth_events[5], SecurityEvent::Authorized { .. }));
        assert!(matches!(auth_events[6], SecurityEvent::Authorized { .. }));
    }

    #[test]
    fn key_unlock_and_auto_relock_120hz() {
        let mut h = SecurityTestHarness::new(202);
        let key_id = KeyTagId(77);

        let wrong_actor = h.spawn(ActorCredentials::new(PrincipalId(1)));
        let mut key_creds = ActorCredentials::new(PrincipalId(2));
        key_creds.grant_key(key_id);
        let key_actor = h.spawn(key_creds);

        let door = h.spawn(
            LockState::new(LockDifficulty::Adept, true)
                .with_key_tag(key_id)
                .with_alarm_noise_radius(15.0)
                .with_relock_after_ticks(120),
        );

        // Wrong actor fails and triggers alarm.
        h.push(SecurityCmd::UnlockWithKey {
            actor: wrong_actor,
            lock: door,
        });
        h.step();
        let evs = h.drain_events();
        assert!(evs.iter().any(|e| matches!(
            e,
            SecurityEvent::AlarmTriggered {
                reason: AlarmReason::UnauthorizedAttempt,
                noise_radius,
                ..
            } if (*noise_radius - 15.0).abs() < 1e-6
        )));
        assert!(evs.iter().any(|e| matches!(
            e,
            SecurityEvent::CommandRejected {
                error: SecurityError::MissingKey { required: Some(k) }
            } if *k == key_id
        )));
        assert!(h.get_lock(door).locked);

        // Key holder unlocks.
        h.push(SecurityCmd::UnlockWithKey {
            actor: key_actor,
            lock: door,
        });
        h.step();
        let evs = h.drain_events();
        assert!(evs.contains(&SecurityEvent::Unlocked {
            lock: door,
            actor: key_actor,
            method: UnlockMethod::Key,
        }));
        assert!(!h.get_lock(door).locked);
        assert_eq!(h.get_lock(door).relock_remaining_ticks, 120);

        // Still unlocked after 119 ticks.
        h.step_n(119);
        assert!(!h.get_lock(door).locked);
        assert_eq!(h.get_lock(door).relock_remaining_ticks, 1);

        // Auto-relocks on tick 120.
        h.step();
        assert!(h.get_lock(door).locked);
        assert_eq!(h.get_lock(door).relock_remaining_ticks, 0);
        let relock_evs = h.drain_events();
        assert!(relock_evs.contains(&SecurityEvent::AutoRelocked { lock: door }));
    }

    #[test]
    fn lockpick_sweet_spot_unlock_and_pick_breakage_alarm() {
        let mut h = SecurityTestHarness::new(303);
        let thief = h.spawn(ActorCredentials::new(PrincipalId(10)));
        let rival = h.spawn(ActorCredentials::new(PrincipalId(11)));

        let safe = h.spawn(
            LockState::new(LockDifficulty::Master, true)
                .with_alarm_noise_radius(24.0)
                .with_relock_after_secs(2.0, DEFAULT_SIM_HZ),
        );

        // Start lockpick with sweet spot at +35 degrees and 2 picks.
        h.push(SecurityCmd::StartLockpick {
            actor: thief,
            lock: safe,
            picks_available: 2,
            sweet_spot_deg: Some(35.0),
        });
        // Contention check: rival cannot hijack.
        h.push(SecurityCmd::StartLockpick {
            actor: rival,
            lock: safe,
            picks_available: 3,
            sweet_spot_deg: Some(0.0),
        });
        h.step();
        let evs = h.drain_events();
        assert!(
            evs.iter()
                .any(|e| matches!(e, SecurityEvent::LockpickStarted { .. }))
        );
        assert!(evs.iter().any(|e| matches!(
            e,
            SecurityEvent::CommandRejected {
                error: SecurityError::LockBusy { .. }
            }
        )));

        // Rotate far outside sweet spot (-60 deg) and apply full torque until first pick snaps.
        h.push(SecurityCmd::SetLockpickAngle {
            actor: thief,
            lock: safe,
            angle_deg: -60.0,
        });
        h.step();
        let mut broke_pick = false;
        let mut alarm_fired = false;
        for _ in 0..160 {
            h.push(SecurityCmd::StepLockpick {
                actor: thief,
                lock: safe,
                tension_torque: 1.0,
            });
            h.step();
            for e in h.drain_events() {
                if matches!(
                    e,
                    SecurityEvent::PickBroken {
                        picks_remaining: 1,
                        ..
                    }
                ) {
                    broke_pick = true;
                }
                if matches!(
                    e,
                    SecurityEvent::AlarmTriggered {
                        reason: AlarmReason::PickBroken,
                        noise_radius,
                        ..
                    } if (noise_radius - 24.0).abs() < 1e-6
                ) {
                    alarm_fired = true;
                }
            }
            if broke_pick {
                break;
            }
        }
        assert!(broke_pick, "expected pick to break while binding");
        assert!(alarm_fired, "expected alarm noise event on pick breakage");
        assert!(h.get_lock(safe).locked);

        // Release tension to insert next pick, rotate into sweet spot (+35 deg), and unlock.
        h.push(SecurityCmd::StepLockpick {
            actor: thief,
            lock: safe,
            tension_torque: 0.0,
        });
        h.push(SecurityCmd::SetLockpickAngle {
            actor: thief,
            lock: safe,
            angle_deg: 35.0,
        });
        h.step();

        let mut unlocked = false;
        for _ in 0..200 {
            h.push(SecurityCmd::StepLockpick {
                actor: thief,
                lock: safe,
                tension_torque: 1.0,
            });
            h.step();
            for e in h.drain_events() {
                if matches!(
                    e,
                    SecurityEvent::Unlocked {
                        method: UnlockMethod::Lockpick,
                        ..
                    }
                ) {
                    unlocked = true;
                }
            }
            if unlocked {
                break;
            }
        }
        assert!(unlocked, "expected cylinder to unlock inside sweet spot");
        assert!(!h.get_lock(safe).locked);
        assert_eq!(h.get_lock(safe).relock_remaining_ticks, 240);
    }

    #[test]
    fn serde_round_trip_and_bit_exact_determinism() {
        fn run_once() -> (u64, String, Vec<SecurityEvent>) {
            let mut h = SecurityTestHarness::new(0xDEAD_BEEF_CAFE_BABE);
            let a = h.spawn(ActorCredentials::new(PrincipalId(1)).with_guild(GuildId(2), 3));
            let chest = h.spawn((
                PermissionSet::owned_by(PrincipalId(1)).with_guild(
                    GuildId(2),
                    3,
                    PermissionAction::OPEN,
                ),
                LockState::new(LockDifficulty::Apprentice, true)
                    .with_alarm_noise_radius(8.0)
                    .with_relock_after_ticks(60),
            ));

            h.push(SecurityCmd::StartLockpick {
                actor: a,
                lock: chest,
                picks_available: 3,
                sweet_spot_deg: None,
            });
            h.step();
            for _ in 0..20 {
                h.push(SecurityCmd::RotateLockpick {
                    actor: a,
                    lock: chest,
                    delta_deg: 2.5,
                });
                h.push(SecurityCmd::StepLockpick {
                    actor: a,
                    lock: chest,
                    tension_torque: 0.75,
                });
                h.step();
            }

            let digest = compute_security_digest(&mut h.world);
            let lock_json = serde_json::to_string(h.get_lock(chest)).unwrap();
            let lock_back: LockState = serde_json::from_str(&lock_json).unwrap();
            assert_eq!(&lock_back, h.get_lock(chest));

            let perms_json = serde_json::to_string(h.get_perms(chest)).unwrap();
            let perms_back: PermissionSet = serde_json::from_str(&perms_json).unwrap();
            assert_eq!(&perms_back, h.get_perms(chest));

            (digest, lock_json, h.drain_events())
        }

        let (d1, j1, e1) = run_once();
        let (d2, j2, e2) = run_once();
        assert_eq!(d1, d2);
        assert_eq!(j1, j2);
        assert_eq!(e1, e2);
    }
}
