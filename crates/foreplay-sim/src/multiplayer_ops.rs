// SPDX-License-Identifier: MPL-2.0
//! Channelized chat, console commands, emotes, N-player guilds, and wave director (`foreplay-sim`).
//!
//! Implements 5 clean-room, deterministic 120 Hz Bevy `0.20` ECS multiplayer-ops subsystems
//! with zero `unsafe`, zero `todo!()`, `BTreeMap`/`BTreeSet` deterministic ordering, and
//! canonical [`SimHasher`] 64-bit state digests:
//! 1. **Chat System**: [`ChatChannel`], [`ChatRichToken`], [`ChatMessage`], [`ChatRouter`] —
//!    token-bucket rate limiting at 120 Hz, mute/block filtering, proximity radius checks,
//!    bounded scrollback ring buffer, and control-character sanitization.
//! 2. **Console Command Manager**: [`CommandPrivilege`], [`CommandArgSpec`], [`CommandDef`],
//!    [`ParsedCommand`], [`ConsoleCommandRegistry`] — registration, sorted prefix autocomplete,
//!    typed argument validation, privilege checks, and cheat-flag audit logging.
//! 3. **Emote System**: [`EmoteId`], [`EmoteDef`], [`EmoteCatalog`], [`EmoteState`],
//!    [`trigger_emote`], [`step_emotes_system`] — movement cancellation, one-shot completion /
//!    loop wrap, network [`EmoteBroadcast`], and nearby NPC reaction hooks.
//! 4. **Guild & Clan System**: [`GuildId`], [`GuildRankId`], [`GuildPermission`], [`GuildRankDef`],
//!    [`GuildMember`], [`GuildBankLogEntry`], [`GuildRecord`], [`GuildRegistry`] — N-player
//!    roster, rank hierarchy enforcement, shared [`SimInventory`] bank with atomic withdrawals
//!    and audit ring log, and inter-guild diplomacy.
//! 5. **Wave System**: [`WavePhase`], [`WaveEnemyArchetype`], [`WaveScheduleDef`],
//!    [`WaveDirector`], [`ScoreTracker`] — player-scaled escalating point budget, concurrent
//!    alive cap, deterministic [`SimRng`] spawns, boss wave cadence, objective HP fail gate,
//!    inter-wave shop/grace window, and per-player kills/assists/scorestreaks.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

use bevy_ecs::prelude::{Component, Query, Res, ResMut, Resource};
use foreplay_core::causal_field::{
    CausalFieldError, WorldField, WorldFieldCompactDiffPacket, WorldFieldDeltaPacket,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::SimError;
use crate::clock::{DEFAULT_SIM_HZ, SimClock, SimRng};
use crate::digest::SimHasher;
use crate::finite_math::{finite_nonneg_f64, finite_pos_f64};
use crate::ids::{ItemId, StableSimId, TagId};
use crate::inventory::{SimInventory, SimItemCatalog};

// ============================================================================
// 1. Chat System
// ============================================================================

/// Reserved sender identifier for system-originated chat messages.
pub const SYSTEM_CHAT_SENDER: StableSimId = StableSimId(0);

/// Default scrollback ring buffer capacity in [`ChatRouter`].
pub const DEFAULT_CHAT_SCROLLBACK_CAP: usize = 256;

/// Default maximum character count permitted for a single plain-text chat segment.
pub const DEFAULT_CHAT_MAX_CHARS: usize = 512;

/// Delivery scope for a chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ChatChannel {
    Global,
    Proximity,
    Party,
    Guild,
    Whisper,
    System,
}

impl ChatChannel {
    const fn discriminant(self) -> u8 {
        match self {
            Self::Global => 0,
            Self::Proximity => 1,
            Self::Party => 2,
            Self::Guild => 3,
            Self::Whisper => 4,
            Self::System => 5,
        }
    }
}

/// Rich inline payload segment inside a [`ChatMessage`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChatRichToken {
    Plain(String),
    ItemLink(ItemId),
    QuestLink(u32),
}

impl ChatRichToken {
    fn hash_into(&self, hasher: &mut SimHasher) {
        match self {
            Self::Plain(text) => {
                hasher.write_u8(0);
                hasher.write_u64(text.len() as u64);
                hasher.write_bytes(text.as_bytes());
            }
            Self::ItemLink(item_id) => {
                hasher.write_u8(1);
                hasher.write_u32(item_id.0);
            }
            Self::QuestLink(quest_id) => {
                hasher.write_u8(2);
                hasher.write_u32(*quest_id);
            }
        }
    }
}

/// Sanitized, routed chat message recorded in scrollback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub id: u64,
    pub sender: StableSimId,
    pub channel: ChatChannel,
    pub recipient: Option<StableSimId>,
    pub tokens: Vec<ChatRichToken>,
    pub sent_tick: u64,
}

impl ChatMessage {
    /// Feeds this message's canonical representation into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.id);
        hasher.write_u64(self.sender.0);
        hasher.write_u8(self.channel.discriminant());
        hasher.write_bool(self.recipient.is_some());
        if let Some(r) = self.recipient {
            hasher.write_u64(r.0);
        }
        hasher.write_u64(self.tokens.len() as u64);
        for token in &self.tokens {
            token.hash_into(hasher);
        }
        hasher.write_u64(self.sent_tick);
    }
}

/// Fixed-point milli-token rate-limiter configuration (1,000 milli-tokens = 1 message).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatRateLimitConfig {
    pub capacity_milli: u64,
    pub refill_per_tick_milli: u64,
    pub cost_milli: u64,
}

impl Default for ChatRateLimitConfig {
    fn default() -> Self {
        Self::from_rate_hz(5, 2.0, DEFAULT_SIM_HZ)
    }
}

impl ChatRateLimitConfig {
    /// Builds a deterministic fixed-point rate limit from burst capacity and messages/sec at `sim_hz`.
    #[must_use]
    pub fn from_rate_hz(burst_messages: u32, msgs_per_sec: f64, sim_hz: u32) -> Self {
        let hz = f64::from(sim_hz.max(1));
        let burst = u64::from(burst_messages.max(1));
        let safe_rate = finite_nonneg_f64(msgs_per_sec);
        let refill_f = ((safe_rate * 1000.0) / hz).round();
        let refill_per_tick_milli = if !refill_f.is_finite() || refill_f <= 0.0 {
            0
        } else if refill_f >= u64::MAX as f64 {
            u64::MAX
        } else {
            refill_f as u64
        };
        Self {
            capacity_milli: burst.saturating_mul(1000),
            refill_per_tick_milli,
            cost_milli: 1000,
        }
    }

    fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.capacity_milli);
        hasher.write_u64(self.refill_per_tick_milli);
        hasher.write_u64(self.cost_milli);
    }
}

/// Per-sender token bucket state inside [`ChatRouter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatTokenBucket {
    pub tokens_milli: u64,
    pub last_refill_tick: u64,
}

/// Registered participant metadata used for channel/proximity filtering.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChatParticipant {
    pub id: StableSimId,
    pub position: [f64; 3],
    pub party_id: Option<u32>,
    pub guild_id: Option<GuildId>,
}

/// Optional ECS component synced into [`ChatRouter`] by [`step_chat_router_system`].
#[derive(Component, Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChatParticipantState {
    pub stable_id: StableSimId,
    pub position: [f64; 3],
    pub party_id: Option<u32>,
    pub guild_id: Option<GuildId>,
}

/// Queued outbound chat command processed by [`step_chat_router_system`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatSendCommand {
    pub sender: StableSimId,
    pub channel: ChatChannel,
    pub recipient: Option<StableSimId>,
    pub tokens: Vec<ChatRichToken>,
}

/// Per-recipient delivery record emitted when a message is routed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatDelivery {
    pub message_id: u64,
    pub recipient: StableSimId,
}

/// Return value from routing a single chat message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatRouteReceipt {
    pub message: ChatMessage,
    pub recipients: Vec<StableSimId>,
}

/// Deterministic error returned by [`ChatRouter`] operations.
#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChatError {
    #[error("sender {sender:?} is muted")]
    SenderMuted {
        sender: StableSimId,
        until_tick: Option<u64>,
    },
    #[error(
        "sender {sender:?} is rate limited ({available_milli} < {required_milli} milli-tokens)"
    )]
    RateLimited {
        sender: StableSimId,
        available_milli: u64,
        required_milli: u64,
    },
    #[error("chat message has no non-empty content after sanitization")]
    EmptyMessage,
    #[error("sender {0:?} is not a registered chat participant")]
    UnknownParticipant(StableSimId),
    #[error("whisper requires an explicit recipient")]
    MissingRecipient,
    #[error("whisper recipient {0:?} is not registered")]
    UnknownRecipient(StableSimId),
    #[error("whisper from {sender:?} blocked by recipient {recipient:?}")]
    BlockedByRecipient {
        sender: StableSimId,
        recipient: StableSimId,
    },
    #[error("sender {0:?} is not in a party")]
    NotInParty(StableSimId),
    #[error("sender {0:?} is not in a guild")]
    NotInGuild(StableSimId),
}

/// ECS queue of outbound chat commands and per-tick routing outcomes.
#[derive(Resource, Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatEventQueue {
    pub outbound: Vec<ChatSendCommand>,
    pub receipts: Vec<ChatRouteReceipt>,
    pub rejected: Vec<ChatError>,
}

/// Strips ASCII/Unicode control characters and bidi override formatting characters, enforcing `max_chars`.
#[must_use]
pub fn sanitize_chat_text(input: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(input.len().min(max_chars));
    let mut count = 0usize;
    for ch in input.chars() {
        if ch.is_control()
            || matches!(
                ch,
                '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{200E}' | '\u{200F}'
            )
        {
            continue;
        }
        if count >= max_chars {
            break;
        }
        out.push(ch);
        count += 1;
    }
    out
}

/// Channelized, rate-limited, sanitized chat router resource.
#[derive(Resource, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatRouter {
    pub rate_limit: ChatRateLimitConfig,
    pub proximity_radius: f64,
    pub scrollback_capacity: usize,
    pub max_plain_chars: usize,
    next_message_id: u64,
    participants: BTreeMap<StableSimId, ChatParticipant>,
    buckets: BTreeMap<StableSimId, ChatTokenBucket>,
    muted: BTreeMap<StableSimId, Option<u64>>,
    blocked: BTreeMap<StableSimId, BTreeSet<StableSimId>>,
    scrollback: VecDeque<ChatMessage>,
    deliveries: VecDeque<ChatDelivery>,
    delivery_capacity: usize,
}

impl Default for ChatRouter {
    fn default() -> Self {
        Self::new(
            ChatRateLimitConfig::default(),
            30.0,
            DEFAULT_CHAT_SCROLLBACK_CAP,
        )
    }
}

impl ChatRouter {
    /// Creates a new [`ChatRouter`] with explicit rate-limit, proximity radius, and scrollback cap.
    #[must_use]
    pub fn new(
        rate_limit: ChatRateLimitConfig,
        proximity_radius: f64,
        scrollback_capacity: usize,
    ) -> Self {
        Self {
            rate_limit,
            proximity_radius: finite_nonneg_f64(proximity_radius),
            scrollback_capacity,
            max_plain_chars: DEFAULT_CHAT_MAX_CHARS,
            next_message_id: 1,
            participants: BTreeMap::new(),
            buckets: BTreeMap::new(),
            muted: BTreeMap::new(),
            blocked: BTreeMap::new(),
            scrollback: VecDeque::with_capacity(scrollback_capacity),
            deliveries: VecDeque::new(),
            delivery_capacity: scrollback_capacity.saturating_mul(16).max(256),
        }
    }

    /// Registers or updates a chat participant's position, party, and guild membership.
    pub fn upsert_participant(&mut self, participant: ChatParticipant) {
        self.participants.insert(participant.id, participant);
    }

    /// Removes a chat participant.
    pub fn remove_participant(&mut self, id: StableSimId) {
        self.participants.remove(&id);
    }

    /// Returns a participant record if registered.
    #[must_use]
    pub fn participant(&self, id: StableSimId) -> Option<&ChatParticipant> {
        self.participants.get(&id)
    }

    /// Mutes `sender` permanently (`until_tick: None`) or until `until_tick` (exclusive).
    pub fn mute(&mut self, sender: StableSimId, until_tick: Option<u64>) {
        self.muted.insert(sender, until_tick);
    }

    /// Removes any active mute on `sender`.
    pub fn unmute(&mut self, sender: StableSimId) {
        self.muted.remove(&sender);
    }

    /// Returns `true` if `sender` is currently muted at `tick`.
    #[must_use]
    pub fn is_muted(&self, sender: StableSimId, tick: u64) -> bool {
        match self.muted.get(&sender) {
            None => false,
            Some(None) => true,
            Some(Some(until)) => tick < *until,
        }
    }

    /// Adds `blocked_sender` to `listener`'s block list.
    pub fn block(&mut self, listener: StableSimId, blocked_sender: StableSimId) {
        self.blocked
            .entry(listener)
            .or_default()
            .insert(blocked_sender);
    }

    /// Removes `blocked_sender` from `listener`'s block list.
    pub fn unblock(&mut self, listener: StableSimId, blocked_sender: StableSimId) {
        if let Some(set) = self.blocked.get_mut(&listener) {
            set.remove(&blocked_sender);
            if set.is_empty() {
                self.blocked.remove(&listener);
            }
        }
    }

    /// Returns `true` if `listener` has blocked `sender`.
    #[must_use]
    pub fn is_blocked(&self, listener: StableSimId, sender: StableSimId) -> bool {
        self.blocked
            .get(&listener)
            .is_some_and(|set| set.contains(&sender))
    }

    /// Returns the bounded scrollback ring buffer.
    #[must_use]
    pub fn scrollback(&self) -> &VecDeque<ChatMessage> {
        &self.scrollback
    }

    /// Returns recent delivery records.
    #[must_use]
    pub fn deliveries(&self) -> &VecDeque<ChatDelivery> {
        &self.deliveries
    }

    /// Returns remaining milli-tokens for `sender` at `tick` without mutating state.
    #[must_use]
    pub fn peek_tokens_milli(&self, sender: StableSimId, tick: u64) -> u64 {
        match self.buckets.get(&sender) {
            None => self.rate_limit.capacity_milli,
            Some(b) => {
                let elapsed = tick.saturating_sub(b.last_refill_tick);
                b.tokens_milli
                    .saturating_add(elapsed.saturating_mul(self.rate_limit.refill_per_tick_milli))
                    .min(self.rate_limit.capacity_milli)
            }
        }
    }

    fn consume_rate_limit(&mut self, sender: StableSimId, tick: u64) -> Result<(), ChatError> {
        let cap = self.rate_limit.capacity_milli;
        let refill = self.rate_limit.refill_per_tick_milli;
        let cost = self.rate_limit.cost_milli;

        let bucket = self.buckets.entry(sender).or_insert(ChatTokenBucket {
            tokens_milli: cap,
            last_refill_tick: tick,
        });
        let elapsed = tick.saturating_sub(bucket.last_refill_tick);
        bucket.tokens_milli = bucket
            .tokens_milli
            .saturating_add(elapsed.saturating_mul(refill))
            .min(cap);
        bucket.last_refill_tick = tick;

        if bucket.tokens_milli < cost {
            return Err(ChatError::RateLimited {
                sender,
                available_milli: bucket.tokens_milli,
                required_milli: cost,
            });
        }
        bucket.tokens_milli -= cost;
        Ok(())
    }

    fn sanitize_tokens(&self, tokens: Vec<ChatRichToken>) -> Result<Vec<ChatRichToken>, ChatError> {
        let mut sanitized = Vec::with_capacity(tokens.len());
        let mut has_content = false;
        for token in tokens {
            match token {
                ChatRichToken::Plain(text) => {
                    let clean = sanitize_chat_text(&text, self.max_plain_chars);
                    if !clean.is_empty() {
                        has_content = true;
                        sanitized.push(ChatRichToken::Plain(clean));
                    }
                }
                other @ (ChatRichToken::ItemLink(_) | ChatRichToken::QuestLink(_)) => {
                    has_content = true;
                    sanitized.push(other);
                }
            }
        }
        if !has_content {
            return Err(ChatError::EmptyMessage);
        }
        Ok(sanitized)
    }

    /// Routes a chat message at `tick`, enforcing mute/block lists, rate limiting, and channel scope.
    pub fn route_message(
        &mut self,
        sender: StableSimId,
        channel: ChatChannel,
        recipient: Option<StableSimId>,
        tokens: Vec<ChatRichToken>,
        tick: u64,
    ) -> Result<ChatRouteReceipt, ChatError> {
        if channel != ChatChannel::System
            && let Some(&until_tick) = self.muted.get(&sender)
        {
            match until_tick {
                None => {
                    return Err(ChatError::SenderMuted {
                        sender,
                        until_tick: None,
                    });
                }
                Some(until) if tick < until => {
                    return Err(ChatError::SenderMuted {
                        sender,
                        until_tick: Some(until),
                    });
                }
                Some(_) => {
                    self.muted.remove(&sender);
                }
            }
        }

        // Validate structural channel preconditions before charging the rate-limit bucket so
        // malformed lookups (e.g. missing recipient) don't silently drain tokens, or charge
        // after validating tokens & channel participants.
        let clean_tokens = self.sanitize_tokens(tokens)?;
        let recipients = self.resolve_recipients(sender, channel, recipient)?;

        if channel != ChatChannel::System {
            self.consume_rate_limit(sender, tick)?;
        }

        let id = self.next_message_id;
        self.next_message_id = self.next_message_id.wrapping_add(1);

        let message = ChatMessage {
            id,
            sender,
            channel,
            recipient,
            tokens: clean_tokens,
            sent_tick: tick,
        };

        if self.scrollback_capacity > 0 {
            if self.scrollback.len() >= self.scrollback_capacity {
                self.scrollback.pop_front();
            }
            self.scrollback.push_back(message.clone());
        }

        for &target in &recipients {
            if self.delivery_capacity > 0 {
                if self.deliveries.len() >= self.delivery_capacity {
                    self.deliveries.pop_front();
                }
                self.deliveries.push_back(ChatDelivery {
                    message_id: id,
                    recipient: target,
                });
            }
        }

        Ok(ChatRouteReceipt {
            message,
            recipients,
        })
    }

    fn resolve_recipients(
        &self,
        sender: StableSimId,
        channel: ChatChannel,
        recipient: Option<StableSimId>,
    ) -> Result<Vec<StableSimId>, ChatError> {
        let mut out = Vec::new();
        match channel {
            ChatChannel::System => {
                out.extend(self.participants.keys().copied());
            }
            ChatChannel::Global => {
                for &id in self.participants.keys() {
                    if id == sender || !self.is_blocked(id, sender) {
                        out.push(id);
                    }
                }
            }
            ChatChannel::Proximity => {
                let sender_p = self
                    .participants
                    .get(&sender)
                    .ok_or(ChatError::UnknownParticipant(sender))?;
                if !self.proximity_radius.is_finite() || self.proximity_radius < 0.0 {
                    return Ok(out);
                }
                let r_sq = self.proximity_radius * self.proximity_radius;
                if !r_sq.is_finite() {
                    return Ok(out);
                }
                for (&id, p) in &self.participants {
                    let dx = p.position[0] - sender_p.position[0];
                    let dy = p.position[1] - sender_p.position[1];
                    let dz = p.position[2] - sender_p.position[2];
                    let dist_sq = dx * dx + dy * dy + dz * dz;
                    if dist_sq.is_finite()
                        && dist_sq <= r_sq
                        && (id == sender || !self.is_blocked(id, sender))
                    {
                        out.push(id);
                    }
                }
            }
            ChatChannel::Party => {
                let sender_p = self
                    .participants
                    .get(&sender)
                    .ok_or(ChatError::UnknownParticipant(sender))?;
                let party_id = sender_p.party_id.ok_or(ChatError::NotInParty(sender))?;
                for (&id, p) in &self.participants {
                    if p.party_id == Some(party_id)
                        && (id == sender || !self.is_blocked(id, sender))
                    {
                        out.push(id);
                    }
                }
            }
            ChatChannel::Guild => {
                let sender_p = self
                    .participants
                    .get(&sender)
                    .ok_or(ChatError::UnknownParticipant(sender))?;
                let guild_id = sender_p.guild_id.ok_or(ChatError::NotInGuild(sender))?;
                for (&id, p) in &self.participants {
                    if p.guild_id == Some(guild_id)
                        && (id == sender || !self.is_blocked(id, sender))
                    {
                        out.push(id);
                    }
                }
            }
            ChatChannel::Whisper => {
                let target = recipient.ok_or(ChatError::MissingRecipient)?;
                if !self.participants.contains_key(&target) {
                    return Err(ChatError::UnknownRecipient(target));
                }
                if target != sender && self.is_blocked(target, sender) {
                    return Err(ChatError::BlockedByRecipient {
                        sender,
                        recipient: target,
                    });
                }
                if self.participants.contains_key(&sender) && sender != target {
                    out.push(sender);
                }
                out.push(target);
                out.sort_unstable();
            }
        }
        Ok(out)
    }

    /// Feeds canonical state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        self.rate_limit.hash_into(hasher);
        hasher.write_f64(self.proximity_radius);
        hasher.write_u64(self.scrollback_capacity as u64);
        hasher.write_u64(self.max_plain_chars as u64);
        hasher.write_u64(self.next_message_id);

        hasher.write_u64(self.participants.len() as u64);
        for (&id, p) in &self.participants {
            hasher.write_u64(id.0);
            for coord in p.position {
                hasher.write_f64(coord);
            }
            hasher.write_bool(p.party_id.is_some());
            if let Some(pid) = p.party_id {
                hasher.write_u32(pid);
            }
            hasher.write_bool(p.guild_id.is_some());
            if let Some(gid) = p.guild_id {
                hasher.write_u32(gid.0);
            }
        }

        hasher.write_u64(self.buckets.len() as u64);
        for (&id, b) in &self.buckets {
            hasher.write_u64(id.0);
            hasher.write_u64(b.tokens_milli);
            hasher.write_u64(b.last_refill_tick);
        }

        hasher.write_u64(self.muted.len() as u64);
        for (&id, until) in &self.muted {
            hasher.write_u64(id.0);
            hasher.write_bool(until.is_some());
            if let Some(t) = until {
                hasher.write_u64(*t);
            }
        }

        hasher.write_u64(self.blocked.len() as u64);
        for (&listener, set) in &self.blocked {
            hasher.write_u64(listener.0);
            hasher.write_u64(set.len() as u64);
            for &blocked in set {
                hasher.write_u64(blocked.0);
            }
        }

        hasher.write_u64(self.scrollback.len() as u64);
        for msg in &self.scrollback {
            msg.hash_into(hasher);
        }
    }

    /// Computes a deterministic 64-bit FNV-1a digest of the [`ChatRouter`] state.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Bevy ECS system syncing [`ChatParticipantState`] components and draining [`ChatEventQueue`].
pub fn step_chat_router_system(
    participants: Query<&ChatParticipantState>,
    clock: Res<SimClock>,
    mut router: ResMut<ChatRouter>,
    mut queue: ResMut<ChatEventQueue>,
) {
    for p in &participants {
        router.upsert_participant(ChatParticipant {
            id: p.stable_id,
            position: p.position,
            party_id: p.party_id,
            guild_id: p.guild_id,
        });
    }

    queue.receipts.clear();
    queue.rejected.clear();
    let outbound = std::mem::take(&mut queue.outbound);
    for cmd in outbound {
        match router.route_message(
            cmd.sender,
            cmd.channel,
            cmd.recipient,
            cmd.tokens,
            clock.tick,
        ) {
            Ok(receipt) => queue.receipts.push(receipt),
            Err(err) => queue.rejected.push(err),
        }
    }
}

// ============================================================================
// 2. Console Command Manager
// ============================================================================

/// Default capacity of the cheat-flag audit log ring buffer.
pub const DEFAULT_CONSOLE_AUDIT_CAP: usize = 256;

/// Ordered execution privilege tier for console commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CommandPrivilege {
    Player = 0,
    Moderator = 1,
    Admin = 2,
}

impl CommandPrivilege {
    const fn discriminant(self) -> u8 {
        match self {
            Self::Player => 0,
            Self::Moderator => 1,
            Self::Admin => 2,
        }
    }
}

/// Typed argument specification for a console command parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CommandArgSpec {
    Str,
    Int,
    Float,
    Bool,
    EntityId,
}

impl CommandArgSpec {
    const fn discriminant(self) -> u8 {
        match self {
            Self::Str => 0,
            Self::Int => 1,
            Self::Float => 2,
            Self::Bool => 3,
            Self::EntityId => 4,
        }
    }
}

/// Validated typed value parsed from a console command invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CommandValue {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    EntityId(StableSimId),
}

impl CommandValue {
    /// Feeds canonical argument value into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        match self {
            Self::Str(s) => {
                hasher.write_u8(0);
                hasher.write_u64(s.len() as u64);
                hasher.write_bytes(s.as_bytes());
            }
            Self::Int(v) => {
                hasher.write_u8(1);
                hasher.write_u64(*v as u64);
            }
            Self::Float(v) => {
                hasher.write_u8(2);
                hasher.write_f64(*v);
            }
            Self::Bool(v) => {
                hasher.write_u8(3);
                hasher.write_bool(*v);
            }
            Self::EntityId(id) => {
                hasher.write_u8(4);
                hasher.write_u64(id.0);
            }
        }
    }
}

/// Registered console command schema definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandDef {
    pub name: String,
    pub help: String,
    pub min_privilege: CommandPrivilege,
    pub args: Vec<CommandArgSpec>,
    pub cheats_flagged: bool,
}

impl CommandDef {
    fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.name.len() as u64);
        hasher.write_bytes(self.name.as_bytes());
        hasher.write_u64(self.help.len() as u64);
        hasher.write_bytes(self.help.as_bytes());
        hasher.write_u8(self.min_privilege.discriminant());
        hasher.write_u64(self.args.len() as u64);
        for &arg in &self.args {
            hasher.write_u8(arg.discriminant());
        }
        hasher.write_bool(self.cheats_flagged);
    }
}

/// Validated, parsed command ready for execution dispatch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedCommand {
    pub name: String,
    pub args: Vec<CommandValue>,
    pub cheats_flagged: bool,
    pub min_privilege: CommandPrivilege,
}

impl ParsedCommand {
    /// Feeds canonical parsed command state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.name.len() as u64);
        hasher.write_bytes(self.name.as_bytes());
        hasher.write_u64(self.args.len() as u64);
        for arg in &self.args {
            arg.hash_into(hasher);
        }
        hasher.write_bool(self.cheats_flagged);
        hasher.write_u8(self.min_privilege.discriminant());
    }

    /// Computes a deterministic 64-bit FNV-1a digest of this [`ParsedCommand`].
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Audit log record emitted whenever a `cheats_flagged` command is invoked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheatAuditEntry {
    pub caller: StableSimId,
    pub privilege: CommandPrivilege,
    pub command: String,
    pub raw_line: String,
    pub tick: u64,
    pub allowed: bool,
}

impl CheatAuditEntry {
    fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.caller.0);
        hasher.write_u8(self.privilege.discriminant());
        hasher.write_u64(self.command.len() as u64);
        hasher.write_bytes(self.command.as_bytes());
        hasher.write_u64(self.raw_line.len() as u64);
        hasher.write_bytes(self.raw_line.as_bytes());
        hasher.write_u64(self.tick);
        hasher.write_bool(self.allowed);
    }
}

/// Errors produced by [`ConsoleCommandRegistry`] registration, parsing, and execution.
#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConsoleError {
    #[error("invalid command name `{0}`")]
    InvalidCommandName(String),
    #[error("duplicate command `{0}`")]
    DuplicateCommand(String),
    #[error("empty command line")]
    EmptyCommand,
    #[error("unterminated quoted argument")]
    UnterminatedQuote,
    #[error("unknown command `{0}`")]
    UnknownCommand(String),
    #[error("command `{command}` expects {expected} arguments, got {actual}")]
    ArgCountMismatch {
        command: String,
        expected: usize,
        actual: usize,
    },
    #[error("invalid {spec:?} argument at index {index}: `{raw}`")]
    InvalidArgType {
        index: usize,
        spec: CommandArgSpec,
        raw: String,
    },
    #[error("insufficient privilege for `{command}` (required {required:?}, caller {caller:?})")]
    InsufficientPrivilege {
        command: String,
        required: CommandPrivilege,
        caller: CommandPrivilege,
    },
    #[error("cheat-flagged command `{0}` is disabled")]
    CheatsDisabled(String),
}

/// Console command registry with prefix autocomplete, typed parsing, privileges, and cheat audit log.
#[derive(Resource, Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsoleCommandRegistry {
    commands: BTreeMap<String, CommandDef>,
    pub allow_cheats: bool,
    audit_log: VecDeque<CheatAuditEntry>,
    pub audit_capacity: usize,
}

impl Default for ConsoleCommandRegistry {
    fn default() -> Self {
        Self::new(true, DEFAULT_CONSOLE_AUDIT_CAP)
    }
}

impl ConsoleCommandRegistry {
    /// Creates an empty [`ConsoleCommandRegistry`].
    #[must_use]
    pub fn new(allow_cheats: bool, audit_capacity: usize) -> Self {
        Self {
            commands: BTreeMap::new(),
            allow_cheats,
            audit_log: VecDeque::with_capacity(audit_capacity),
            audit_capacity,
        }
    }

    /// Registers a new command definition (lowercased name, non-empty, no whitespace).
    pub fn register(&mut self, mut def: CommandDef) -> Result<(), ConsoleError> {
        let normalized = def.name.trim().to_ascii_lowercase();
        if normalized.is_empty() || normalized.chars().any(char::is_whitespace) {
            return Err(ConsoleError::InvalidCommandName(def.name));
        }
        if self.commands.contains_key(&normalized) {
            return Err(ConsoleError::DuplicateCommand(normalized));
        }
        def.name = normalized.clone();
        self.commands.insert(normalized, def);
        Ok(())
    }

    /// Looks up a command definition by name (case-insensitive).
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&CommandDef> {
        self.commands.get(&name.trim().to_ascii_lowercase())
    }

    /// Returns lexicographically sorted command names matching `prefix`.
    #[must_use]
    pub fn suggest(&self, prefix: &str) -> Vec<String> {
        let norm = prefix.trim().to_ascii_lowercase();
        self.commands
            .keys()
            .filter(|name| name.starts_with(&norm))
            .cloned()
            .collect()
    }

    /// Returns the cheat-flag audit log ring buffer.
    #[must_use]
    pub fn audit_log(&self) -> &VecDeque<CheatAuditEntry> {
        &self.audit_log
    }

    /// Parses and validates a raw command line against registered [`CommandDef`] argument types.
    pub fn parse(&self, line: &str) -> Result<ParsedCommand, ConsoleError> {
        let tokens = tokenize_console_line(line)?;
        let Some((cmd_raw, arg_tokens)) = tokens.split_first() else {
            return Err(ConsoleError::EmptyCommand);
        };
        let cmd_name = cmd_raw.to_ascii_lowercase();
        let def = self
            .commands
            .get(&cmd_name)
            .ok_or_else(|| ConsoleError::UnknownCommand(cmd_name.clone()))?;

        if arg_tokens.len() != def.args.len() {
            return Err(ConsoleError::ArgCountMismatch {
                command: def.name.clone(),
                expected: def.args.len(),
                actual: arg_tokens.len(),
            });
        }

        let mut parsed_args = Vec::with_capacity(def.args.len());
        for (idx, (&spec, raw)) in def.args.iter().zip(arg_tokens.iter()).enumerate() {
            parsed_args.push(parse_typed_arg(idx, spec, raw)?);
        }

        Ok(ParsedCommand {
            name: def.name.clone(),
            args: parsed_args,
            cheats_flagged: def.cheats_flagged,
            min_privilege: def.min_privilege,
        })
    }

    /// Parses, authorizes, and logs cheat-flagged invocations, returning the validated [`ParsedCommand`].
    pub fn execute(
        &mut self,
        caller: StableSimId,
        caller_privilege: CommandPrivilege,
        line: &str,
        tick: u64,
    ) -> Result<ParsedCommand, ConsoleError> {
        let parsed = self.parse(line)?;
        if caller_privilege < parsed.min_privilege {
            return Err(ConsoleError::InsufficientPrivilege {
                command: parsed.name,
                required: parsed.min_privilege,
                caller: caller_privilege,
            });
        }

        if parsed.cheats_flagged {
            let allowed = self.allow_cheats;
            self.push_audit(CheatAuditEntry {
                caller,
                privilege: caller_privilege,
                command: parsed.name.clone(),
                raw_line: line.to_owned(),
                tick,
                allowed,
            });
            if !allowed {
                return Err(ConsoleError::CheatsDisabled(parsed.name));
            }
        }

        Ok(parsed)
    }

    fn push_audit(&mut self, entry: CheatAuditEntry) {
        if self.audit_capacity == 0 {
            return;
        }
        if self.audit_log.len() >= self.audit_capacity {
            self.audit_log.pop_front();
        }
        self.audit_log.push_back(entry);
    }

    /// Feeds canonical registry and audit-log state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_bool(self.allow_cheats);
        hasher.write_u64(self.audit_capacity as u64);
        hasher.write_u64(self.commands.len() as u64);
        for def in self.commands.values() {
            def.hash_into(hasher);
        }
        hasher.write_u64(self.audit_log.len() as u64);
        for entry in &self.audit_log {
            entry.hash_into(hasher);
        }
    }

    /// Computes a deterministic 64-bit FNV-1a digest of the [`ConsoleCommandRegistry`] state.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

fn tokenize_console_line(line: &str) -> Result<Vec<String>, ConsoleError> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote_char: Option<char> = None;
    let mut escaped = false;

    for ch in line.chars() {
        if escaped {
            current.push(ch);
            escaped = false;
            in_token = true;
            continue;
        }
        if let Some(q) = quote_char {
            if ch == '\\' && q == '"' {
                escaped = true;
            } else if ch == q {
                quote_char = None;
            } else {
                current.push(ch);
            }
            in_token = true;
        } else if ch == '"' || ch == '\'' {
            quote_char = Some(ch);
            in_token = true;
        } else if ch.is_whitespace() {
            if in_token {
                tokens.push(std::mem::take(&mut current));
                in_token = false;
            }
        } else {
            current.push(ch);
            in_token = true;
        }
    }

    if quote_char.is_some() || escaped {
        return Err(ConsoleError::UnterminatedQuote);
    }
    if in_token {
        tokens.push(current);
    }
    if tokens.is_empty() {
        return Err(ConsoleError::EmptyCommand);
    }
    Ok(tokens)
}

fn parse_typed_arg(
    index: usize,
    spec: CommandArgSpec,
    raw: &str,
) -> Result<CommandValue, ConsoleError> {
    let err = || ConsoleError::InvalidArgType {
        index,
        spec,
        raw: raw.to_owned(),
    };
    match spec {
        CommandArgSpec::Str => Ok(CommandValue::Str(raw.to_owned())),
        CommandArgSpec::Int => raw.parse::<i64>().map(CommandValue::Int).map_err(|_| err()),
        CommandArgSpec::Float => {
            let v = raw.parse::<f64>().map_err(|_| err())?;
            if !v.is_finite() {
                return Err(err());
            }
            Ok(CommandValue::Float(v))
        }
        CommandArgSpec::Bool => match raw.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Ok(CommandValue::Bool(true)),
            "false" | "0" | "no" | "off" => Ok(CommandValue::Bool(false)),
            _ => Err(err()),
        },
        CommandArgSpec::EntityId => raw
            .parse::<u64>()
            .map(|id| CommandValue::EntityId(StableSimId(id)))
            .map_err(|_| err()),
    }
}

// ============================================================================
// 3. Emote System
// ============================================================================

/// Interned emote definition identifier.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct EmoteId(pub u32);

/// Static definition of a character emote.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmoteDef {
    pub id: EmoteId,
    pub name: String,
    pub duration_ticks: u32,
    pub looping: bool,
    pub cancel_on_move: bool,
    pub social_tag: TagId,
}

impl EmoteDef {
    fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u32(self.id.0);
        hasher.write_u64(self.name.len() as u64);
        hasher.write_bytes(self.name.as_bytes());
        hasher.write_u32(self.duration_ticks);
        hasher.write_bool(self.looping);
        hasher.write_bool(self.cancel_on_move);
        hasher.write_u32(self.social_tag.0);
    }
}

/// Catalog of available [`EmoteDef`] entries indexed by [`EmoteId`] and name.
#[derive(Resource, Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmoteCatalog {
    defs: BTreeMap<EmoteId, EmoteDef>,
    by_name: BTreeMap<String, EmoteId>,
}

impl EmoteCatalog {
    /// Creates an empty [`EmoteCatalog`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces an [`EmoteDef`].
    pub fn register(&mut self, def: EmoteDef) {
        let key = def.name.trim().to_ascii_lowercase();
        self.by_name.insert(key, def.id);
        self.defs.insert(def.id, def);
    }

    /// Looks up an emote definition by [`EmoteId`].
    #[must_use]
    pub fn get(&self, id: EmoteId) -> Option<&EmoteDef> {
        self.defs.get(&id)
    }

    /// Looks up an emote definition by case-insensitive name.
    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&EmoteDef> {
        let id = self.by_name.get(&name.trim().to_ascii_lowercase())?;
        self.defs.get(id)
    }

    /// Feeds canonical catalog state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.defs.len() as u64);
        for def in self.defs.values() {
            def.hash_into(hasher);
        }
    }

    /// Computes a deterministic 64-bit FNV-1a digest of [`EmoteCatalog`].
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Per-entity active emote playback state component.
#[derive(Component, Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmoteState {
    pub active_emote: Option<EmoteId>,
    pub elapsed_ticks: u32,
    pub target_entity: Option<StableSimId>,
}

impl EmoteState {
    /// Feeds canonical emote state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_bool(self.active_emote.is_some());
        if let Some(id) = self.active_emote {
            hasher.write_u32(id.0);
        }
        hasher.write_u32(self.elapsed_ticks);
        hasher.write_bool(self.target_entity.is_some());
        if let Some(target) = self.target_entity {
            hasher.write_u64(target.0);
        }
    }
}

/// Locomotion & spatial state component paired with [`EmoteState`] for move-cancel and NPC proximity checks.
#[derive(Component, Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct EmoteMotionState {
    pub is_moving: bool,
    pub position: [f64; 3],
}

/// Nearby NPC reaction listener component triggered by [`EmoteBroadcast`] events.
#[derive(Component, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmoteNpcListener {
    pub npc_id: StableSimId,
    pub reaction_radius: f64,
    pub position: [f64; 3],
    pub watched_tags: BTreeSet<TagId>,
    pub last_reaction: Option<EmoteNpcReaction>,
}

/// Lifecycle phase of an [`EmoteBroadcast`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EmoteBroadcastKind {
    Started,
    Cancelled,
    Completed,
}

impl EmoteBroadcastKind {
    const fn discriminant(self) -> u8 {
        match self {
            Self::Started => 0,
            Self::Cancelled => 1,
            Self::Completed => 2,
        }
    }
}

/// Network-replicable emote notification emitted on start, movement cancel, or one-shot completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmoteBroadcast {
    pub actor: StableSimId,
    pub emote_id: EmoteId,
    pub social_tag: TagId,
    pub target_entity: Option<StableSimId>,
    pub kind: EmoteBroadcastKind,
    pub tick: u64,
}

impl EmoteBroadcast {
    fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.actor.0);
        hasher.write_u32(self.emote_id.0);
        hasher.write_u32(self.social_tag.0);
        hasher.write_bool(self.target_entity.is_some());
        if let Some(t) = self.target_entity {
            hasher.write_u64(t.0);
        }
        hasher.write_u8(self.kind.discriminant());
        hasher.write_u64(self.tick);
    }
}

/// Reaction hook record emitted when a nearby NPC observes a matching [`EmoteBroadcast`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmoteNpcReaction {
    pub npc_id: StableSimId,
    pub actor: StableSimId,
    pub emote_id: EmoteId,
    pub social_tag: TagId,
    pub tick: u64,
}

/// Error returned when triggering an emote.
#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmoteError {
    #[error("unknown emote {0:?}")]
    UnknownEmote(EmoteId),
}

/// Maximum emote broadcasts or NPC reactions retained per tick in [`EmoteEventQueue`].
pub const MAX_EMOTE_EVENTS_PER_TICK: usize = 1024;

/// Per-tick buffer of [`EmoteBroadcast`] and [`EmoteNpcReaction`] events.
#[derive(Resource, Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmoteEventQueue {
    pub broadcasts: Vec<EmoteBroadcast>,
    pub npc_reactions: Vec<EmoteNpcReaction>,
}

impl EmoteEventQueue {
    /// Trims queues to [`MAX_EMOTE_EVENTS_PER_TICK`], preserving the most recent entries.
    pub fn enforce_bounds(&mut self) {
        if self.broadcasts.len() > MAX_EMOTE_EVENTS_PER_TICK {
            let excess = self.broadcasts.len() - MAX_EMOTE_EVENTS_PER_TICK;
            self.broadcasts.drain(0..excess);
        }
        if self.npc_reactions.len() > MAX_EMOTE_EVENTS_PER_TICK {
            let excess = self.npc_reactions.len() - MAX_EMOTE_EVENTS_PER_TICK;
            self.npc_reactions.drain(0..excess);
        }
    }

    /// Feeds queued emote broadcasts and NPC reactions into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.broadcasts.len() as u64);
        for b in &self.broadcasts {
            b.hash_into(hasher);
        }
        hasher.write_u64(self.npc_reactions.len() as u64);
        for r in &self.npc_reactions {
            hasher.write_u64(r.npc_id.0);
            hasher.write_u64(r.actor.0);
            hasher.write_u32(r.emote_id.0);
            hasher.write_u32(r.social_tag.0);
            hasher.write_u64(r.tick);
        }
    }
}

/// Starts `emote_id` on `state` and emits an [`EmoteBroadcastKind::Started`] event.
pub fn trigger_emote(
    actor: StableSimId,
    emote_id: EmoteId,
    target_entity: Option<StableSimId>,
    state: &mut EmoteState,
    catalog: &EmoteCatalog,
    events: &mut EmoteEventQueue,
    tick: u64,
) -> Result<(), EmoteError> {
    let def = catalog
        .get(emote_id)
        .ok_or(EmoteError::UnknownEmote(emote_id))?;

    state.active_emote = Some(emote_id);
    state.elapsed_ticks = 0;
    state.target_entity = target_entity;

    events.broadcasts.push(EmoteBroadcast {
        actor,
        emote_id,
        social_tag: def.social_tag,
        target_entity,
        kind: EmoteBroadcastKind::Started,
        tick,
    });
    events.enforce_bounds();
    Ok(())
}

/// Pure per-entity emote step helper (useful outside full ECS queries as well).
pub fn step_single_emote(
    actor: StableSimId,
    state: &mut EmoteState,
    is_moving: bool,
    catalog: &EmoteCatalog,
    tick: u64,
) -> Option<EmoteBroadcast> {
    let emote_id = state.active_emote?;
    let Some(def) = catalog.get(emote_id) else {
        state.active_emote = None;
        state.elapsed_ticks = 0;
        state.target_entity = None;
        return None;
    };

    if is_moving && def.cancel_on_move {
        let target = state.target_entity;
        state.active_emote = None;
        state.elapsed_ticks = 0;
        state.target_entity = None;
        return Some(EmoteBroadcast {
            actor,
            emote_id,
            social_tag: def.social_tag,
            target_entity: target,
            kind: EmoteBroadcastKind::Cancelled,
            tick,
        });
    }

    state.elapsed_ticks = state.elapsed_ticks.saturating_add(1);
    if !def.looping && state.elapsed_ticks >= def.duration_ticks {
        let target = state.target_entity;
        state.active_emote = None;
        state.elapsed_ticks = 0;
        state.target_entity = None;
        return Some(EmoteBroadcast {
            actor,
            emote_id,
            social_tag: def.social_tag,
            target_entity: target,
            kind: EmoteBroadcastKind::Completed,
            tick,
        });
    }

    if def.looping && def.duration_ticks > 0 && state.elapsed_ticks >= def.duration_ticks {
        state.elapsed_ticks %= def.duration_ticks;
    }
    None
}

/// Bevy ECS system stepping all active [`EmoteState`] components, emitting broadcasts, and
/// triggering nearby [`EmoteNpcListener`] reaction hooks deterministically sorted by [`StableSimId`].
pub fn step_emotes_system(
    mut actors: Query<(&StableSimId, &mut EmoteState, Option<&EmoteMotionState>)>,
    mut npcs: Query<&mut EmoteNpcListener>,
    catalog: Res<EmoteCatalog>,
    clock: Res<SimClock>,
    mut events: ResMut<EmoteEventQueue>,
) {
    // Purge prior-tick stale events while preserving current-tick `Started` broadcasts
    // queued by `trigger_emote` before this system ran.
    events.broadcasts.retain(|b| b.tick == clock.tick);
    events.npc_reactions.clear();

    let mut actor_positions: BTreeMap<StableSimId, [f64; 3]> = BTreeMap::new();
    let mut new_broadcasts = Vec::new();

    for (&actor_id, mut state, motion) in &mut actors {
        let (is_moving, pos) = motion.map_or((false, [0.0; 3]), |m| (m.is_moving, m.position));
        actor_positions.insert(actor_id, pos);
        if let Some(b) = step_single_emote(actor_id, &mut state, is_moving, &catalog, clock.tick) {
            new_broadcasts.push(b);
        }
    }

    new_broadcasts.sort_by_key(|b| (b.actor, b.emote_id));
    events.broadcasts.extend(new_broadcasts);

    // Collect Started broadcasts (including those queued by `trigger_emote` before this system ran)
    // and dispatch NPC reaction hooks in deterministic NPC ID order.
    let started: Vec<EmoteBroadcast> = events
        .broadcasts
        .iter()
        .copied()
        .filter(|b| b.kind == EmoteBroadcastKind::Started && b.tick == clock.tick)
        .collect();

    if !started.is_empty() {
        let mut npc_list: Vec<_> = npcs.iter_mut().collect();
        npc_list.sort_by_key(|n| n.npc_id);
        for mut npc in npc_list {
            if !npc.reaction_radius.is_finite() || npc.reaction_radius < 0.0 {
                continue;
            }
            let r_sq = npc.reaction_radius * npc.reaction_radius;
            if !r_sq.is_finite() {
                continue;
            }
            for b in &started {
                if !npc.watched_tags.is_empty() && !npc.watched_tags.contains(&b.social_tag) {
                    continue;
                }
                let actor_pos = actor_positions.get(&b.actor).copied().unwrap_or([0.0; 3]);
                let dx = npc.position[0] - actor_pos[0];
                let dy = npc.position[1] - actor_pos[1];
                let dz = npc.position[2] - actor_pos[2];
                let dist_sq = dx * dx + dy * dy + dz * dz;
                if dist_sq.is_finite() && dist_sq <= r_sq {
                    let reaction = EmoteNpcReaction {
                        npc_id: npc.npc_id,
                        actor: b.actor,
                        emote_id: b.emote_id,
                        social_tag: b.social_tag,
                        tick: clock.tick,
                    };
                    npc.last_reaction = Some(reaction);
                    events.npc_reactions.push(reaction);
                }
            }
        }
    }

    events.enforce_bounds();
}

// ============================================================================
// 4. Guild & Clan System
// ============================================================================

/// Default bounded guild bank audit log size.
pub const DEFAULT_GUILD_BANK_LOG_CAP: usize = 128;

/// Interned guild identifier.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct GuildId(pub u32);

/// Guild rank tier identifier (`0` = highest authority / Leader; larger numbers = lower authority).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct GuildRankId(pub u8);

/// Deterministic bitflags governing guild member permissions.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct GuildPermission(pub u32);

impl GuildPermission {
    pub const NONE: Self = Self(0);
    pub const INVITE: Self = Self(1 << 0);
    pub const KICK: Self = Self(1 << 1);
    pub const PROMOTE: Self = Self(1 << 2);
    pub const EDIT_MOTD: Self = Self(1 << 3);
    pub const WITHDRAW_BANK: Self = Self(1 << 4);
    pub const DEPOSIT_BANK: Self = Self(1 << 5);
    pub const DIPLOMACY: Self = Self(1 << 6);
    pub const ALL: Self = Self(
        Self::INVITE.0
            | Self::KICK.0
            | Self::PROMOTE.0
            | Self::EDIT_MOTD.0
            | Self::WITHDRAW_BANK.0
            | Self::DEPOSIT_BANK.0
            | Self::DIPLOMACY.0,
    );

    /// Returns `true` if all bits in `other` are set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` if no permission bits are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for GuildPermission {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for GuildPermission {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for GuildPermission {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for GuildPermission {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// Guild rank definition mapping a [`GuildRankId`] to a display name and [`GuildPermission`] mask.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuildRankDef {
    pub id: GuildRankId,
    pub name: String,
    pub permissions: GuildPermission,
}

/// Member record inside a [`GuildRecord`] roster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuildMember {
    pub member_id: StableSimId,
    pub rank_id: GuildRankId,
    pub joined_tick: u64,
}

/// Audit log entry for guild bank deposits and withdrawals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuildBankLogEntry {
    pub actor: StableSimId,
    pub item: ItemId,
    pub quantity: u32,
    pub is_withdraw: bool,
    pub tick: u64,
}

/// Diplomatic relation between two guilds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GuildDiplomacyStanding {
    Ally,
    Neutral,
    Rival,
}

impl GuildDiplomacyStanding {
    const fn discriminant(self) -> u8 {
        match self {
            Self::Ally => 0,
            Self::Neutral => 1,
            Self::Rival => 2,
        }
    }
}

/// Persistent N-player guild record with rank hierarchy, shared [`SimInventory`] bank, and diplomacy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuildRecord {
    pub id: GuildId,
    pub name: String,
    pub tag: String,
    pub motd: String,
    pub leader: StableSimId,
    pub ranks: BTreeMap<GuildRankId, GuildRankDef>,
    pub members: BTreeMap<StableSimId, GuildMember>,
    pub pending_invites: BTreeMap<StableSimId, u64>,
    pub bank: SimInventory,
    pub bank_log: VecDeque<GuildBankLogEntry>,
    pub bank_log_capacity: usize,
    pub diplomacy: BTreeMap<GuildId, GuildDiplomacyStanding>,
}

impl GuildRecord {
    /// Returns `true` if `member_id` holds `permission` via their assigned rank.
    #[must_use]
    pub fn has_permission(&self, member_id: StableSimId, permission: GuildPermission) -> bool {
        let Some(member) = self.members.get(&member_id) else {
            return false;
        };
        self.ranks
            .get(&member.rank_id)
            .is_some_and(|rank| rank.permissions.contains(permission))
    }

    fn push_bank_log(&mut self, entry: GuildBankLogEntry) {
        if self.bank_log_capacity == 0 {
            return;
        }
        if self.bank_log.len() >= self.bank_log_capacity {
            self.bank_log.pop_front();
        }
        self.bank_log.push_back(entry);
    }

    /// Feeds canonical guild state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u32(self.id.0);
        hasher.write_u64(self.name.len() as u64);
        hasher.write_bytes(self.name.as_bytes());
        hasher.write_u64(self.tag.len() as u64);
        hasher.write_bytes(self.tag.as_bytes());
        hasher.write_u64(self.motd.len() as u64);
        hasher.write_bytes(self.motd.as_bytes());
        hasher.write_u64(self.leader.0);

        hasher.write_u64(self.ranks.len() as u64);
        for (&rid, rdef) in &self.ranks {
            hasher.write_u8(rid.0);
            hasher.write_u64(rdef.name.len() as u64);
            hasher.write_bytes(rdef.name.as_bytes());
            hasher.write_u32(rdef.permissions.0);
        }

        hasher.write_u64(self.members.len() as u64);
        for (&mid, m) in &self.members {
            hasher.write_u64(mid.0);
            hasher.write_u8(m.rank_id.0);
            hasher.write_u64(m.joined_tick);
        }

        hasher.write_u64(self.pending_invites.len() as u64);
        for (&pid, &tick) in &self.pending_invites {
            hasher.write_u64(pid.0);
            hasher.write_u64(tick);
        }

        hasher.write_u64(self.bank.max_slots as u64);
        hasher.write_f64(self.bank.max_weight);
        hasher.write_u64(self.bank.slots.len() as u64);
        for stack in &self.bank.slots {
            hasher.write_u32(stack.item.0);
            hasher.write_u32(stack.quantity);
        }

        hasher.write_u64(self.bank_log.len() as u64);
        for entry in &self.bank_log {
            hasher.write_u64(entry.actor.0);
            hasher.write_u32(entry.item.0);
            hasher.write_u32(entry.quantity);
            hasher.write_bool(entry.is_withdraw);
            hasher.write_u64(entry.tick);
        }

        hasher.write_u64(self.diplomacy.len() as u64);
        for (&other, &standing) in &self.diplomacy {
            hasher.write_u32(other.0);
            hasher.write_u8(standing.discriminant());
        }
    }
}

/// Errors returned by [`GuildRegistry`] operations.
#[derive(Debug, Error, Clone, PartialEq, Serialize, Deserialize)]
pub enum GuildError {
    #[error("guild name or tag cannot be empty")]
    InvalidGuildIdentity,
    #[error("guild `{0}` already exists")]
    DuplicateGuildName(String),
    #[error("unknown guild {0:?}")]
    UnknownGuild(GuildId),
    #[error("player {0:?} is already a member of a guild")]
    AlreadyInGuild(StableSimId),
    #[error("player {0:?} is not a member of guild {1:?}")]
    NotMember(StableSimId, GuildId),
    #[error("player {0:?} does not have a pending invite to guild {1:?}")]
    NoPendingInvite(StableSimId, GuildId),
    #[error("player {0:?} lacks permission {1:?}")]
    MissingPermission(StableSimId, GuildPermission),
    #[error("unknown guild rank {0:?}")]
    UnknownRank(GuildRankId),
    #[error(
        "actor {actor:?} (rank {actor_rank:?}) lacks authority over target {target:?} (rank {target_rank:?})"
    )]
    InsufficientRankAuthority {
        actor: StableSimId,
        actor_rank: GuildRankId,
        target: StableSimId,
        target_rank: GuildRankId,
    },
    #[error("cannot assign rank {requested:?} equal to or higher than actor rank {actor_rank:?}")]
    CannotPromoteToOrAboveSelf {
        actor_rank: GuildRankId,
        requested: GuildRankId,
    },
    #[error("cannot kick self; use leave or disband")]
    CannotKickSelf,
    #[error("only guild leader {leader:?} may disband guild {guild:?}")]
    LeaderOnly {
        guild: GuildId,
        leader: StableSimId,
        actor: StableSimId,
    },
    #[error("leader {0:?} cannot leave without transferring leadership or disbanding")]
    LeaderCannotLeave(StableSimId),
    #[error("quantity must be greater than zero")]
    ZeroQuantity,
    #[error("cannot set diplomacy toward own guild {0:?}")]
    SelfDiplomacy(GuildId),
    #[error("inventory error: {0}")]
    Inventory(#[from] SimError),
}

/// Authoritative guild & clan registry resource.
#[derive(Resource, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuildRegistry {
    guilds: BTreeMap<GuildId, GuildRecord>,
    player_guild: BTreeMap<StableSimId, GuildId>,
    next_guild_id: u32,
    pub default_bank_slots: usize,
    pub default_bank_weight: f64,
    pub default_bank_log_cap: usize,
}

impl Default for GuildRegistry {
    fn default() -> Self {
        Self::new(40, 10_000.0, DEFAULT_GUILD_BANK_LOG_CAP)
    }
}

impl GuildRegistry {
    /// Creates an empty [`GuildRegistry`] with shared bank defaults.
    #[must_use]
    pub fn new(
        default_bank_slots: usize,
        default_bank_weight: f64,
        default_bank_log_cap: usize,
    ) -> Self {
        Self {
            guilds: BTreeMap::new(),
            player_guild: BTreeMap::new(),
            next_guild_id: 1,
            default_bank_slots,
            default_bank_weight,
            default_bank_log_cap,
        }
    }

    /// Returns the [`GuildId`] a player currently belongs to, if any.
    #[must_use]
    pub fn guild_of(&self, player: StableSimId) -> Option<GuildId> {
        self.player_guild.get(&player).copied()
    }

    /// Looks up a [`GuildRecord`] by [`GuildId`].
    #[must_use]
    pub fn get(&self, id: GuildId) -> Option<&GuildRecord> {
        self.guilds.get(&id)
    }

    /// Creates a new guild with a default 4-tier rank hierarchy (`Leader`, `Officer`, `Member`, `Recruit`).
    pub fn create_guild(
        &mut self,
        founder: StableSimId,
        name: impl Into<String>,
        tag: impl Into<String>,
        tick: u64,
    ) -> Result<GuildId, GuildError> {
        if self.player_guild.contains_key(&founder) {
            return Err(GuildError::AlreadyInGuild(founder));
        }
        let name = name.into().trim().to_owned();
        let tag = tag.into().trim().to_owned();
        if name.is_empty() || tag.is_empty() {
            return Err(GuildError::InvalidGuildIdentity);
        }
        if self
            .guilds
            .values()
            .any(|g| g.name.eq_ignore_ascii_case(&name))
        {
            return Err(GuildError::DuplicateGuildName(name));
        }

        let id = GuildId(self.next_guild_id);
        self.next_guild_id = self.next_guild_id.wrapping_add(1);

        let mut ranks = BTreeMap::new();
        ranks.insert(
            GuildRankId(0),
            GuildRankDef {
                id: GuildRankId(0),
                name: "Leader".to_owned(),
                permissions: GuildPermission::ALL,
            },
        );
        ranks.insert(
            GuildRankId(1),
            GuildRankDef {
                id: GuildRankId(1),
                name: "Officer".to_owned(),
                permissions: GuildPermission::INVITE
                    | GuildPermission::KICK
                    | GuildPermission::PROMOTE
                    | GuildPermission::EDIT_MOTD
                    | GuildPermission::WITHDRAW_BANK
                    | GuildPermission::DEPOSIT_BANK,
            },
        );
        ranks.insert(
            GuildRankId(2),
            GuildRankDef {
                id: GuildRankId(2),
                name: "Member".to_owned(),
                permissions: GuildPermission::DEPOSIT_BANK,
            },
        );
        ranks.insert(
            GuildRankId(3),
            GuildRankDef {
                id: GuildRankId(3),
                name: "Recruit".to_owned(),
                permissions: GuildPermission::NONE,
            },
        );

        let mut members = BTreeMap::new();
        members.insert(
            founder,
            GuildMember {
                member_id: founder,
                rank_id: GuildRankId(0),
                joined_tick: tick,
            },
        );

        let record = GuildRecord {
            id,
            name,
            tag,
            motd: String::new(),
            leader: founder,
            ranks,
            members,
            pending_invites: BTreeMap::new(),
            bank: SimInventory::new(self.default_bank_slots, self.default_bank_weight),
            bank_log: VecDeque::with_capacity(self.default_bank_log_cap),
            bank_log_capacity: self.default_bank_log_cap,
            diplomacy: BTreeMap::new(),
        };

        self.guilds.insert(id, record);
        self.player_guild.insert(founder, id);
        Ok(id)
    }

    /// Invites `target` to `guild_id` if `actor` has [`GuildPermission::INVITE`].
    pub fn invite(
        &mut self,
        guild_id: GuildId,
        actor: StableSimId,
        target: StableSimId,
        tick: u64,
    ) -> Result<(), GuildError> {
        if self.player_guild.contains_key(&target) {
            return Err(GuildError::AlreadyInGuild(target));
        }
        let guild = self
            .guilds
            .get_mut(&guild_id)
            .ok_or(GuildError::UnknownGuild(guild_id))?;
        if !guild.members.contains_key(&actor) {
            return Err(GuildError::NotMember(actor, guild_id));
        }
        if !guild.has_permission(actor, GuildPermission::INVITE) {
            return Err(GuildError::MissingPermission(
                actor,
                GuildPermission::INVITE,
            ));
        }
        guild.pending_invites.insert(target, tick);
        Ok(())
    }

    /// Accepts a pending invite for `player` into `guild_id`, assigning the lowest configured rank.
    pub fn accept(
        &mut self,
        guild_id: GuildId,
        player: StableSimId,
        tick: u64,
    ) -> Result<(), GuildError> {
        if self.player_guild.contains_key(&player) {
            return Err(GuildError::AlreadyInGuild(player));
        }
        let guild = self
            .guilds
            .get_mut(&guild_id)
            .ok_or(GuildError::UnknownGuild(guild_id))?;
        if guild.pending_invites.remove(&player).is_none() {
            return Err(GuildError::NoPendingInvite(player, guild_id));
        }
        let default_rank = guild
            .ranks
            .keys()
            .next_back()
            .copied()
            .unwrap_or(GuildRankId(3));
        guild.members.insert(
            player,
            GuildMember {
                member_id: player,
                rank_id: default_rank,
                joined_tick: tick,
            },
        );
        self.player_guild.insert(player, guild_id);
        Ok(())
    }

    /// Changes `target`'s rank to `new_rank`, enforcing [`GuildPermission::PROMOTE`] and rank hierarchy.
    pub fn promote(
        &mut self,
        guild_id: GuildId,
        actor: StableSimId,
        target: StableSimId,
        new_rank: GuildRankId,
    ) -> Result<(), GuildError> {
        let guild = self
            .guilds
            .get_mut(&guild_id)
            .ok_or(GuildError::UnknownGuild(guild_id))?;
        let actor_rank = guild
            .members
            .get(&actor)
            .ok_or(GuildError::NotMember(actor, guild_id))?
            .rank_id;
        if !guild.has_permission(actor, GuildPermission::PROMOTE) {
            return Err(GuildError::MissingPermission(
                actor,
                GuildPermission::PROMOTE,
            ));
        }
        if !guild.ranks.contains_key(&new_rank) {
            return Err(GuildError::UnknownRank(new_rank));
        }
        let target_rank = guild
            .members
            .get(&target)
            .ok_or(GuildError::NotMember(target, guild_id))?
            .rank_id;
        if actor_rank.0 >= target_rank.0 {
            return Err(GuildError::InsufficientRankAuthority {
                actor,
                actor_rank,
                target,
                target_rank,
            });
        }
        if new_rank.0 <= actor_rank.0 {
            return Err(GuildError::CannotPromoteToOrAboveSelf {
                actor_rank,
                requested: new_rank,
            });
        }
        if let Some(member) = guild.members.get_mut(&target) {
            member.rank_id = new_rank;
        }
        Ok(())
    }

    /// Removes `target` from `guild_id` after verifying [`GuildPermission::KICK`] and strict superiority.
    pub fn kick_with_authority_check(
        &mut self,
        guild_id: GuildId,
        actor: StableSimId,
        target: StableSimId,
    ) -> Result<(), GuildError> {
        if actor == target {
            return Err(GuildError::CannotKickSelf);
        }
        let guild = self
            .guilds
            .get_mut(&guild_id)
            .ok_or(GuildError::UnknownGuild(guild_id))?;
        let actor_rank = guild
            .members
            .get(&actor)
            .ok_or(GuildError::NotMember(actor, guild_id))?
            .rank_id;
        if !guild.has_permission(actor, GuildPermission::KICK) {
            return Err(GuildError::MissingPermission(actor, GuildPermission::KICK));
        }
        let target_rank = guild
            .members
            .get(&target)
            .ok_or(GuildError::NotMember(target, guild_id))?
            .rank_id;
        if actor_rank.0 >= target_rank.0 {
            return Err(GuildError::InsufficientRankAuthority {
                actor,
                actor_rank,
                target,
                target_rank,
            });
        }
        guild.members.remove(&target);
        self.player_guild.remove(&target);
        Ok(())
    }

    /// Atomically deposits `quantity` of `item` from `from_inventory` into the guild bank.
    #[allow(clippy::too_many_arguments)]
    pub fn bank_deposit(
        &mut self,
        guild_id: GuildId,
        actor: StableSimId,
        from_inventory: &mut SimInventory,
        item: ItemId,
        quantity: u32,
        catalog: &SimItemCatalog,
        tick: u64,
    ) -> Result<(), GuildError> {
        self.bank_transfer_internal(
            guild_id,
            actor,
            from_inventory,
            crate::inventory::SimItemStack::new(item, quantity),
            false,
            catalog,
            tick,
        )
    }

    /// Atomically withdraws `quantity` of `item` from the guild bank into `to_inventory`.
    #[allow(clippy::too_many_arguments)]
    pub fn bank_withdraw(
        &mut self,
        guild_id: GuildId,
        actor: StableSimId,
        to_inventory: &mut SimInventory,
        item: ItemId,
        quantity: u32,
        catalog: &SimItemCatalog,
        tick: u64,
    ) -> Result<(), GuildError> {
        self.bank_transfer_internal(
            guild_id,
            actor,
            to_inventory,
            crate::inventory::SimItemStack::new(item, quantity),
            true,
            catalog,
            tick,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn bank_transfer_internal(
        &mut self,
        guild_id: GuildId,
        actor: StableSimId,
        member_inventory: &mut SimInventory,
        stack: crate::inventory::SimItemStack,
        is_withdraw: bool,
        catalog: &SimItemCatalog,
        tick: u64,
    ) -> Result<(), GuildError> {
        if stack.quantity == 0 {
            return Err(GuildError::ZeroQuantity);
        }
        let guild = self
            .guilds
            .get_mut(&guild_id)
            .ok_or(GuildError::UnknownGuild(guild_id))?;
        if !guild.members.contains_key(&actor) {
            return Err(GuildError::NotMember(actor, guild_id));
        }
        let required_perm = if is_withdraw {
            GuildPermission::WITHDRAW_BANK
        } else {
            GuildPermission::DEPOSIT_BANK
        };
        if !guild.has_permission(actor, required_perm) {
            return Err(GuildError::MissingPermission(actor, required_perm));
        }
        if is_withdraw {
            guild
                .bank
                .transfer(member_inventory, stack.item, stack.quantity, catalog)?;
        } else {
            member_inventory.transfer(&mut guild.bank, stack.item, stack.quantity, catalog)?;
        }
        guild.push_bank_log(GuildBankLogEntry {
            actor,
            item: stack.item,
            quantity: stack.quantity,
            is_withdraw,
            tick,
        });
        Ok(())
    }

    /// Updates the guild message of the day if `actor` has [`GuildPermission::EDIT_MOTD`].
    pub fn set_motd(
        &mut self,
        guild_id: GuildId,
        actor: StableSimId,
        motd: impl Into<String>,
    ) -> Result<(), GuildError> {
        let guild = self
            .guilds
            .get_mut(&guild_id)
            .ok_or(GuildError::UnknownGuild(guild_id))?;
        if !guild.members.contains_key(&actor) {
            return Err(GuildError::NotMember(actor, guild_id));
        }
        if !guild.has_permission(actor, GuildPermission::EDIT_MOTD) {
            return Err(GuildError::MissingPermission(
                actor,
                GuildPermission::EDIT_MOTD,
            ));
        }
        guild.motd = sanitize_chat_text(&motd.into(), DEFAULT_CHAT_MAX_CHARS);
        Ok(())
    }

    /// Sets diplomatic standing from `guild_id` toward `other_guild`.
    pub fn set_diplomacy(
        &mut self,
        guild_id: GuildId,
        actor: StableSimId,
        other_guild: GuildId,
        standing: GuildDiplomacyStanding,
    ) -> Result<(), GuildError> {
        if guild_id == other_guild {
            return Err(GuildError::SelfDiplomacy(guild_id));
        }
        if !self.guilds.contains_key(&other_guild) {
            return Err(GuildError::UnknownGuild(other_guild));
        }
        let guild = self
            .guilds
            .get_mut(&guild_id)
            .ok_or(GuildError::UnknownGuild(guild_id))?;
        if !guild.members.contains_key(&actor) {
            return Err(GuildError::NotMember(actor, guild_id));
        }
        if !guild.has_permission(actor, GuildPermission::DIPLOMACY) {
            return Err(GuildError::MissingPermission(
                actor,
                GuildPermission::DIPLOMACY,
            ));
        }
        if standing == GuildDiplomacyStanding::Neutral {
            guild.diplomacy.remove(&other_guild);
        } else {
            guild.diplomacy.insert(other_guild, standing);
        }
        Ok(())
    }

    /// Returns diplomatic standing from `guild_id` toward `other_guild` (defaults to `Neutral`).
    #[must_use]
    pub fn diplomacy_standing(
        &self,
        guild_id: GuildId,
        other_guild: GuildId,
    ) -> GuildDiplomacyStanding {
        self.guilds
            .get(&guild_id)
            .and_then(|g| g.diplomacy.get(&other_guild).copied())
            .unwrap_or(GuildDiplomacyStanding::Neutral)
    }

    /// Allows a non-leader member to leave their guild voluntarily.
    pub fn leave_guild(
        &mut self,
        guild_id: GuildId,
        player: StableSimId,
    ) -> Result<(), GuildError> {
        let guild = self
            .guilds
            .get_mut(&guild_id)
            .ok_or(GuildError::UnknownGuild(guild_id))?;
        if !guild.members.contains_key(&player) {
            return Err(GuildError::NotMember(player, guild_id));
        }
        if guild.leader == player {
            return Err(GuildError::LeaderCannotLeave(player));
        }
        guild.members.remove(&player);
        self.player_guild.remove(&player);
        Ok(())
    }

    /// Disbands `guild_id` (leader only), clearing member indices and diplomacy links.
    pub fn disband(&mut self, guild_id: GuildId, actor: StableSimId) -> Result<(), GuildError> {
        let guild = self
            .guilds
            .get(&guild_id)
            .ok_or(GuildError::UnknownGuild(guild_id))?;
        if guild.leader != actor {
            return Err(GuildError::LeaderOnly {
                guild: guild_id,
                leader: guild.leader,
                actor,
            });
        }
        let removed = self
            .guilds
            .remove(&guild_id)
            .ok_or(GuildError::UnknownGuild(guild_id))?;
        for member_id in removed.members.keys() {
            self.player_guild.remove(member_id);
        }
        for other in self.guilds.values_mut() {
            other.diplomacy.remove(&guild_id);
        }
        Ok(())
    }

    /// Feeds canonical registry state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u32(self.next_guild_id);
        hasher.write_u64(self.default_bank_slots as u64);
        hasher.write_f64(self.default_bank_weight);
        hasher.write_u64(self.default_bank_log_cap as u64);

        hasher.write_u64(self.guilds.len() as u64);
        for guild in self.guilds.values() {
            guild.hash_into(hasher);
        }

        hasher.write_u64(self.player_guild.len() as u64);
        for (&pid, &gid) in &self.player_guild {
            hasher.write_u64(pid.0);
            hasher.write_u32(gid.0);
        }
    }

    /// Computes a deterministic 64-bit FNV-1a digest of the [`GuildRegistry`] state.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

// ============================================================================
// 5. Wave System & Scoretracker
// ============================================================================

/// Lifecycle state of [`WaveDirector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WavePhase {
    Idle,
    Intermission { remaining_ticks: u32 },
    Spawning,
    ActiveCombat,
    Completed,
    Failed,
}

impl WavePhase {
    fn hash_into(self, hasher: &mut SimHasher) {
        match self {
            Self::Idle => hasher.write_u8(0),
            Self::Intermission { remaining_ticks } => {
                hasher.write_u8(1);
                hasher.write_u32(remaining_ticks);
            }
            Self::Spawning => hasher.write_u8(2),
            Self::ActiveCombat => hasher.write_u8(3),
            Self::Completed => hasher.write_u8(4),
            Self::Failed => hasher.write_u8(5),
        }
    }
}

/// Wave enemy archetype specification for point-budget spawning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaveEnemyArchetype {
    pub archetype_id: u32,
    pub cost_points: u32,
    pub min_wave: u32,
    pub is_boss: bool,
}

impl WaveEnemyArchetype {
    fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u32(self.archetype_id);
        hasher.write_u32(self.cost_points);
        hasher.write_u32(self.min_wave);
        hasher.write_bool(self.is_boss);
    }
}

/// Tuning parameters for 120 Hz wave escalation, player scaling, boss cadence, and shop intermission.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaveScheduleDef {
    pub base_budget: u32,
    pub budget_per_wave_linear: u32,
    pub budget_growth_factor: f64,
    /// Additional budget fraction per player beyond 1 (e.g. `0.5` -> 2 players = `1.5x` budget).
    pub player_budget_scale: f64,
    /// Boss wave occurs whenever `boss_wave_interval > 0 && wave % boss_wave_interval == 0`.
    pub boss_wave_interval: u32,
    pub boss_budget_multiplier: f64,
    pub max_concurrent_alive: usize,
    pub spawn_interval_ticks: u32,
    pub intermission_ticks: u32,
    pub spawn_point_count: usize,
    pub max_waves: Option<u32>,
}

impl Default for WaveScheduleDef {
    fn default() -> Self {
        Self {
            base_budget: 10,
            budget_per_wave_linear: 5,
            budget_growth_factor: 1.2,
            player_budget_scale: 0.5,
            boss_wave_interval: 5,
            boss_budget_multiplier: 1.5,
            max_concurrent_alive: 24,
            spawn_interval_ticks: 90,
            intermission_ticks: 1200,
            spawn_point_count: 4,
            max_waves: None,
        }
    }
}

impl WaveScheduleDef {
    fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u32(self.base_budget);
        hasher.write_u32(self.budget_per_wave_linear);
        hasher.write_f64(self.budget_growth_factor);
        hasher.write_f64(self.player_budget_scale);
        hasher.write_u32(self.boss_wave_interval);
        hasher.write_f64(self.boss_budget_multiplier);
        hasher.write_u64(self.max_concurrent_alive as u64);
        hasher.write_u32(self.spawn_interval_ticks);
        hasher.write_u32(self.intermission_ticks);
        hasher.write_u64(self.spawn_point_count as u64);
        hasher.write_bool(self.max_waves.is_some());
        if let Some(m) = self.max_waves {
            hasher.write_u32(m);
        }
    }
}

/// Concrete spawn directive emitted by [`WaveDirector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaveSpawnCommand {
    pub wave: u32,
    pub archetype_id: u32,
    pub cost_points: u32,
    pub is_boss: bool,
    pub spawn_point_index: usize,
}

/// Lifecycle event emitted by [`WaveDirector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WaveEvent {
    WaveStarted {
        wave: u32,
        budget: u32,
        is_boss_wave: bool,
    },
    EnemySpawned(WaveSpawnCommand),
    EnemyDied {
        archetype_id: u32,
        remaining_alive: usize,
        remaining_budget: u32,
    },
    WaveCleared {
        wave: u32,
    },
    IntermissionStarted {
        next_wave: u32,
        duration_ticks: u32,
    },
    MatchVictory {
        final_wave: u32,
    },
    MatchFailed {
        wave: u32,
        objective_hp: i32,
    },
}

/// Deterministic 120 Hz wave director resource with player-scaled budget and objective HP gate.
#[derive(Resource, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaveDirector {
    pub schedule: WaveScheduleDef,
    pub archetypes: Vec<WaveEnemyArchetype>,
    rng: SimRng,
    phase: WavePhase,
    current_wave: u32,
    remaining_budget: u32,
    alive_enemies: usize,
    active_player_count: u32,
    objective_hp: i32,
    objective_max_hp: i32,
    spawn_cooldown_ticks: u32,
    boss_pending_this_wave: bool,
    total_spawns: u64,
    total_kills: u64,
    pub last_tick_events: Vec<WaveEvent>,
}

impl Default for WaveDirector {
    fn default() -> Self {
        Self::new(WaveScheduleDef::default(), Vec::new(), 1, 100, 0x5741_5645)
    }
}

impl WaveDirector {
    /// Creates a new deterministic [`WaveDirector`].
    #[must_use]
    pub fn new(
        schedule: WaveScheduleDef,
        mut archetypes: Vec<WaveEnemyArchetype>,
        active_player_count: u32,
        objective_max_hp: i32,
        seed: u64,
    ) -> Self {
        archetypes.sort_by_key(|a| a.archetype_id);
        let max_hp = objective_max_hp.max(1);
        Self {
            schedule,
            archetypes,
            rng: SimRng::new(seed),
            phase: WavePhase::Idle,
            current_wave: 0,
            remaining_budget: 0,
            alive_enemies: 0,
            active_player_count: active_player_count.max(1),
            objective_hp: max_hp,
            objective_max_hp: max_hp,
            spawn_cooldown_ticks: 0,
            boss_pending_this_wave: false,
            total_spawns: 0,
            total_kills: 0,
            last_tick_events: Vec::new(),
        }
    }

    #[must_use]
    pub const fn phase(&self) -> WavePhase {
        self.phase
    }

    #[must_use]
    pub const fn current_wave(&self) -> u32 {
        self.current_wave
    }

    #[must_use]
    pub const fn remaining_budget(&self) -> u32 {
        self.remaining_budget
    }

    #[must_use]
    pub const fn alive_enemies(&self) -> usize {
        self.alive_enemies
    }

    #[must_use]
    pub const fn active_player_count(&self) -> u32 {
        self.active_player_count
    }

    #[must_use]
    pub const fn objective_hp(&self) -> i32 {
        self.objective_hp
    }

    #[must_use]
    pub const fn total_spawns(&self) -> u64 {
        self.total_spawns
    }

    #[must_use]
    pub const fn total_kills(&self) -> u64 {
        self.total_kills
    }

    /// Returns `true` when the inter-wave grace/shop window is active.
    #[must_use]
    pub const fn is_shop_open(&self) -> bool {
        matches!(self.phase, WavePhase::Intermission { .. })
    }

    /// Updates the active player count (clamped to `>= 1`) used to scale subsequent wave budgets.
    pub fn set_active_player_count(&mut self, count: u32) {
        self.active_player_count = count.max(1);
    }

    /// Returns `true` when `wave` falls on the configured boss wave cadence.
    #[must_use]
    pub const fn is_boss_wave(&self, wave: u32) -> bool {
        wave > 0
            && self.schedule.boss_wave_interval > 0
            && wave.is_multiple_of(self.schedule.boss_wave_interval)
    }

    /// Computes the escalating point budget for `wave`, scaled by [`Self::active_player_count`].
    #[must_use]
    pub fn compute_wave_budget(&self, wave: u32) -> u32 {
        if wave == 0 {
            return 0;
        }
        let wave_minus_one = wave - 1;
        let exp = i32::try_from(wave_minus_one).unwrap_or(i32::MAX);
        let growth = finite_pos_f64(self.schedule.budget_growth_factor, 1.0);
        let base = f64::from(self.schedule.base_budget);
        let scaled = if base == 0.0 {
            0.0
        } else if growth == 1.0 || exp == 0 {
            base
        } else {
            let factor = growth.powi(exp);
            if factor.is_finite() {
                base * factor
            } else if growth > 1.0 {
                f64::from(u32::MAX)
            } else {
                0.0
            }
        };
        let linear = f64::from(self.schedule.budget_per_wave_linear) * f64::from(wave_minus_one);
        let player_scale = finite_nonneg_f64(self.schedule.player_budget_scale);
        let player_mult = 1.0 + f64::from(self.active_player_count.saturating_sub(1)) * player_scale;
        let mut total = (scaled + linear) * player_mult;
        if self.is_boss_wave(wave) {
            let boss_mult = if self.schedule.boss_budget_multiplier.is_finite() {
                self.schedule.boss_budget_multiplier.max(1.0)
            } else {
                1.0
            };
            total *= boss_mult;
        }
        if !total.is_finite() {
            if total.is_sign_positive() && total.is_infinite() {
                return u32::MAX;
            }
            return 1;
        }
        let rounded = total.round();
        if rounded <= 1.0 {
            1
        } else if rounded >= f64::from(u32::MAX) {
            u32::MAX
        } else {
            rounded as u32
        }
    }

    /// Starts Wave 1 immediately (or enters `Failed` if objective HP is already `<= 0`).
    pub fn start(&mut self) -> Vec<WaveEvent> {
        let mut events = Vec::new();
        if self.objective_hp <= 0 {
            self.phase = WavePhase::Failed;
            events.push(WaveEvent::MatchFailed {
                wave: self.current_wave,
                objective_hp: self.objective_hp,
            });
            self.last_tick_events = events.clone();
            return events;
        }
        self.begin_wave(1, &mut events);
        self.last_tick_events = events.clone();
        events
    }

    /// Opens the initial grace/shop intermission preceding Wave 1.
    pub fn start_with_intermission(&mut self) -> Vec<WaveEvent> {
        let mut events = Vec::new();
        if self.objective_hp <= 0 {
            self.phase = WavePhase::Failed;
            events.push(WaveEvent::MatchFailed {
                wave: self.current_wave,
                objective_hp: self.objective_hp,
            });
            self.last_tick_events = events.clone();
            return events;
        }
        self.current_wave = 0;
        self.phase = WavePhase::Intermission {
            remaining_ticks: self.schedule.intermission_ticks,
        };
        events.push(WaveEvent::IntermissionStarted {
            next_wave: 1,
            duration_ticks: self.schedule.intermission_ticks,
        });
        self.last_tick_events = events.clone();
        events
    }

    /// Skips the active inter-wave shop/grace window and starts the next wave immediately.
    pub fn skip_intermission(&mut self) -> Vec<WaveEvent> {
        let mut events = Vec::new();
        if matches!(self.phase, WavePhase::Intermission { .. }) {
            let next_wave = self.current_wave.saturating_add(1);
            self.begin_wave(next_wave, &mut events);
        }
        self.last_tick_events = events.clone();
        events
    }

    /// Applies damage to the defended objective; transitions to [`WavePhase::Failed`] if HP `<= 0`.
    pub fn apply_objective_damage(&mut self, damage: i32) -> Vec<WaveEvent> {
        let mut events = Vec::new();
        if matches!(self.phase, WavePhase::Completed | WavePhase::Failed) || damage <= 0 {
            return events;
        }
        self.objective_hp = self.objective_hp.saturating_sub(damage).max(0);
        if self.objective_hp == 0 {
            self.phase = WavePhase::Failed;
            self.remaining_budget = 0;
            events.push(WaveEvent::MatchFailed {
                wave: self.current_wave,
                objective_hp: 0,
            });
        }
        self.last_tick_events = events.clone();
        events
    }

    /// Heals the defended objective up to `objective_max_hp` (no-op if already `Failed`).
    pub fn heal_objective(&mut self, amount: i32) {
        if self.phase == WavePhase::Failed || amount <= 0 {
            return;
        }
        self.objective_hp = self
            .objective_hp
            .saturating_add(amount)
            .min(self.objective_max_hp);
    }

    /// Advances one fixed 120 Hz simulation tick.
    pub fn tick(&mut self) -> Vec<WaveEvent> {
        let mut events = Vec::new();

        if self.objective_hp <= 0
            && !matches!(
                self.phase,
                WavePhase::Idle | WavePhase::Completed | WavePhase::Failed
            )
        {
            self.phase = WavePhase::Failed;
            self.remaining_budget = 0;
            events.push(WaveEvent::MatchFailed {
                wave: self.current_wave,
                objective_hp: self.objective_hp,
            });
            self.last_tick_events = events.clone();
            return events;
        }

        match self.phase {
            WavePhase::Idle | WavePhase::Completed | WavePhase::Failed => {
                self.last_tick_events.clear();
                return events;
            }
            WavePhase::Intermission { remaining_ticks } => {
                if remaining_ticks <= 1 {
                    let next_wave = self.current_wave.saturating_add(1);
                    self.begin_wave(next_wave, &mut events);
                } else {
                    self.phase = WavePhase::Intermission {
                        remaining_ticks: remaining_ticks - 1,
                    };
                    self.last_tick_events = events.clone();
                    return events;
                }
            }
            WavePhase::Spawning | WavePhase::ActiveCombat => {}
        }

        if self.phase == WavePhase::Spawning {
            if self.spawn_cooldown_ticks > 0 {
                self.spawn_cooldown_ticks -= 1;
            }
            let alive_cap = self.schedule.max_concurrent_alive.max(1);
            while self.spawn_cooldown_ticks == 0
                && self.remaining_budget > 0
                && self.alive_enemies < alive_cap
            {
                if let Some(cmd) = self.try_spend_next_spawn() {
                    self.alive_enemies = self.alive_enemies.saturating_add(1);
                    self.total_spawns = self.total_spawns.saturating_add(1);
                    events.push(WaveEvent::EnemySpawned(cmd));
                    self.spawn_cooldown_ticks = self.schedule.spawn_interval_ticks;
                    if self.schedule.spawn_interval_ticks == 0 {
                        // Burst mode when spawn_interval_ticks == 0.
                        continue;
                    }
                    break;
                }
                // Remaining budget cannot afford any eligible archetype.
                self.remaining_budget = 0;
                break;
            }

            if self.remaining_budget == 0 || !self.has_affordable_archetype() {
                self.remaining_budget = 0;
                if self.alive_enemies == 0 {
                    self.finish_active_wave(&mut events);
                } else {
                    self.phase = WavePhase::ActiveCombat;
                }
            }
        } else if self.phase == WavePhase::ActiveCombat && self.alive_enemies == 0 {
            self.finish_active_wave(&mut events);
        }

        self.last_tick_events = events.clone();
        events
    }

    /// Reports an enemy kill and advances from `ActiveCombat` to intermission/victory when cleared.
    pub fn notify_enemy_died(&mut self, archetype_id: u32) -> Vec<WaveEvent> {
        let mut events = Vec::new();
        if self.alive_enemies > 0 {
            self.alive_enemies -= 1;
            self.total_kills = self.total_kills.saturating_add(1);
        }
        events.push(WaveEvent::EnemyDied {
            archetype_id,
            remaining_alive: self.alive_enemies,
            remaining_budget: self.remaining_budget,
        });

        if matches!(self.phase, WavePhase::Spawning | WavePhase::ActiveCombat)
            && self.alive_enemies == 0
            && (self.remaining_budget == 0 || !self.has_affordable_archetype())
        {
            self.remaining_budget = 0;
            self.finish_active_wave(&mut events);
        }
        self.last_tick_events = events.clone();
        events
    }

    fn begin_wave(&mut self, wave: u32, events: &mut Vec<WaveEvent>) {
        let is_boss = self.is_boss_wave(wave);
        let budget = self.compute_wave_budget(wave);
        self.current_wave = wave;
        self.remaining_budget = budget;
        self.spawn_cooldown_ticks = 0;
        self.boss_pending_this_wave = is_boss;
        self.phase = WavePhase::Spawning;
        events.push(WaveEvent::WaveStarted {
            wave,
            budget,
            is_boss_wave: is_boss,
        });
    }

    fn finish_active_wave(&mut self, events: &mut Vec<WaveEvent>) {
        let cleared_wave = self.current_wave;
        events.push(WaveEvent::WaveCleared { wave: cleared_wave });

        if let Some(max_w) = self.schedule.max_waves
            && cleared_wave >= max_w
        {
            self.phase = WavePhase::Completed;
            events.push(WaveEvent::MatchVictory {
                final_wave: cleared_wave,
            });
            return;
        }

        if self.schedule.intermission_ticks == 0 {
            self.begin_wave(cleared_wave.saturating_add(1), events);
        } else {
            self.phase = WavePhase::Intermission {
                remaining_ticks: self.schedule.intermission_ticks,
            };
            events.push(WaveEvent::IntermissionStarted {
                next_wave: cleared_wave.saturating_add(1),
                duration_ticks: self.schedule.intermission_ticks,
            });
        }
    }

    fn has_affordable_archetype(&self) -> bool {
        self.archetypes.iter().any(|a| {
            a.min_wave <= self.current_wave
                && a.cost_points > 0
                && a.cost_points <= self.remaining_budget
        })
    }

    fn try_spend_next_spawn(&mut self) -> Option<WaveSpawnCommand> {
        let wave = self.current_wave;
        let budget = self.remaining_budget;

        if self.boss_pending_this_wave {
            let bosses: Vec<WaveEnemyArchetype> = self
                .archetypes
                .iter()
                .copied()
                .filter(|a| {
                    a.is_boss && a.min_wave <= wave && a.cost_points > 0 && a.cost_points <= budget
                })
                .collect();
            if !bosses.is_empty() {
                let idx = (self.rng.next_u32() as usize) % bosses.len();
                let picked = bosses[idx];
                self.boss_pending_this_wave = false;
                self.remaining_budget -= picked.cost_points;
                let sp_count = self.schedule.spawn_point_count.max(1);
                let spawn_point_index = (self.rng.next_u32() as usize) % sp_count;
                return Some(WaveSpawnCommand {
                    wave,
                    archetype_id: picked.archetype_id,
                    cost_points: picked.cost_points,
                    is_boss: true,
                    spawn_point_index,
                });
            }
            self.boss_pending_this_wave = false;
        }

        let eligible: Vec<WaveEnemyArchetype> = self
            .archetypes
            .iter()
            .copied()
            .filter(|a| {
                !a.is_boss && a.min_wave <= wave && a.cost_points > 0 && a.cost_points <= budget
            })
            .collect();

        let pool = if eligible.is_empty() {
            self.archetypes
                .iter()
                .copied()
                .filter(|a| a.min_wave <= wave && a.cost_points > 0 && a.cost_points <= budget)
                .collect::<Vec<_>>()
        } else {
            eligible
        };

        if pool.is_empty() {
            return None;
        }

        let idx = (self.rng.next_u32() as usize) % pool.len();
        let picked = pool[idx];
        self.remaining_budget -= picked.cost_points;
        let sp_count = self.schedule.spawn_point_count.max(1);
        let spawn_point_index = (self.rng.next_u32() as usize) % sp_count;
        Some(WaveSpawnCommand {
            wave,
            archetype_id: picked.archetype_id,
            cost_points: picked.cost_points,
            is_boss: picked.is_boss,
            spawn_point_index,
        })
    }

    /// Feeds canonical wave director state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        self.schedule.hash_into(hasher);
        hasher.write_u64(self.archetypes.len() as u64);
        for a in &self.archetypes {
            a.hash_into(hasher);
        }
        hasher.write_u64(self.rng.state());
        self.phase.hash_into(hasher);
        hasher.write_u32(self.current_wave);
        hasher.write_u32(self.remaining_budget);
        hasher.write_u64(self.alive_enemies as u64);
        hasher.write_u32(self.active_player_count);
        hasher.write_i32(self.objective_hp);
        hasher.write_i32(self.objective_max_hp);
        hasher.write_u32(self.spawn_cooldown_ticks);
        hasher.write_bool(self.boss_pending_this_wave);
        hasher.write_u64(self.total_spawns);
        hasher.write_u64(self.total_kills);
    }

    /// Computes a deterministic 64-bit FNV-1a digest of [`WaveDirector`].
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Bevy ECS system stepping [`WaveDirector`] once per 120 Hz tick.
pub fn step_wave_director_system(mut director: ResMut<WaveDirector>) {
    let _ = director.tick();
}

/// Scorestreak reward definition unlocked at a single-life point threshold.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ScorestreakDef {
    pub reward_id: u32,
    pub name: String,
    pub point_threshold: u32,
}

/// Per-player kill, assist, death, and scorestreak ledger entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlayerScoreRecord {
    pub player_id: StableSimId,
    pub kills: u32,
    pub assists: u32,
    pub deaths: u32,
    pub total_score: u64,
    pub streak_points: u32,
    pub kills_this_life: u32,
    pub unlocked_streaks: BTreeSet<u32>,
    pub ready_streaks: VecDeque<u32>,
}

impl PlayerScoreRecord {
    fn new(player_id: StableSimId) -> Self {
        Self {
            player_id,
            kills: 0,
            assists: 0,
            deaths: 0,
            total_score: 0,
            streak_points: 0,
            kills_this_life: 0,
            unlocked_streaks: BTreeSet::new(),
            ready_streaks: VecDeque::new(),
        }
    }

    fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.player_id.0);
        hasher.write_u32(self.kills);
        hasher.write_u32(self.assists);
        hasher.write_u32(self.deaths);
        hasher.write_u64(self.total_score);
        hasher.write_u32(self.streak_points);
        hasher.write_u32(self.kills_this_life);
        hasher.write_u64(self.unlocked_streaks.len() as u64);
        for &id in &self.unlocked_streaks {
            hasher.write_u32(id);
        }
        hasher.write_u64(self.ready_streaks.len() as u64);
        for &id in &self.ready_streaks {
            hasher.write_u32(id);
        }
    }
}

/// Per-player kills, assists, and scorestreak tracker resource.
#[derive(Resource, Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScoreTracker {
    pub rewards: Vec<ScorestreakDef>,
    pub kill_points: u32,
    pub assist_points: u32,
    pub clear_ready_on_death: bool,
    players: BTreeMap<StableSimId, PlayerScoreRecord>,
}

impl Default for ScoreTracker {
    fn default() -> Self {
        Self::new(Vec::new(), 100, 50, false)
    }
}

impl ScoreTracker {
    /// Creates a new [`ScoreTracker`] with sorted scorestreak definitions.
    #[must_use]
    pub fn new(
        mut rewards: Vec<ScorestreakDef>,
        kill_points: u32,
        assist_points: u32,
        clear_ready_on_death: bool,
    ) -> Self {
        rewards.sort_by(|a, b| {
            a.point_threshold
                .cmp(&b.point_threshold)
                .then_with(|| a.reward_id.cmp(&b.reward_id))
        });
        Self {
            rewards,
            kill_points,
            assist_points,
            clear_ready_on_death,
            players: BTreeMap::new(),
        }
    }

    /// Returns a player's score record, if any events have been recorded for them.
    #[must_use]
    pub fn player(&self, player_id: StableSimId) -> Option<&PlayerScoreRecord> {
        self.players.get(&player_id)
    }

    /// Records a kill for `player_id`, returning any newly unlocked scorestreak reward IDs.
    pub fn record_kill(&mut self, player_id: StableSimId, bonus_points: u32) -> Vec<u32> {
        let pts = self.kill_points.saturating_add(bonus_points);
        let entry = self
            .players
            .entry(player_id)
            .or_insert_with(|| PlayerScoreRecord::new(player_id));
        entry.kills = entry.kills.saturating_add(1);
        entry.kills_this_life = entry.kills_this_life.saturating_add(1);
        entry.total_score = entry.total_score.saturating_add(u64::from(pts));
        entry.streak_points = entry.streak_points.saturating_add(pts);
        Self::unlock_thresholds(&self.rewards, entry)
    }

    /// Records an assist for `player_id` without resetting their active scorestreak.
    pub fn record_assist(&mut self, player_id: StableSimId, bonus_points: u32) -> Vec<u32> {
        let pts = self.assist_points.saturating_add(bonus_points);
        let entry = self
            .players
            .entry(player_id)
            .or_insert_with(|| PlayerScoreRecord::new(player_id));
        entry.assists = entry.assists.saturating_add(1);
        entry.total_score = entry.total_score.saturating_add(u64::from(pts));
        entry.streak_points = entry.streak_points.saturating_add(pts);
        Self::unlock_thresholds(&self.rewards, entry)
    }

    /// Records an objective/bonus point award for `player_id`.
    pub fn record_objective(&mut self, player_id: StableSimId, points: u32) -> Vec<u32> {
        let entry = self
            .players
            .entry(player_id)
            .or_insert_with(|| PlayerScoreRecord::new(player_id));
        entry.total_score = entry.total_score.saturating_add(u64::from(points));
        entry.streak_points = entry.streak_points.saturating_add(points);
        Self::unlock_thresholds(&self.rewards, entry)
    }

    /// Resets single-life streak counters for `player_id` on death.
    pub fn record_death(&mut self, player_id: StableSimId) {
        let entry = self
            .players
            .entry(player_id)
            .or_insert_with(|| PlayerScoreRecord::new(player_id));
        entry.deaths = entry.deaths.saturating_add(1);
        entry.streak_points = 0;
        entry.kills_this_life = 0;
        entry.unlocked_streaks.clear();
        if self.clear_ready_on_death {
            entry.ready_streaks.clear();
        }
    }

    /// Pops the next ready scorestreak reward ID for `player_id`.
    pub fn consume_ready_streak(&mut self, player_id: StableSimId) -> Option<u32> {
        self.players
            .get_mut(&player_id)
            .and_then(|entry| entry.ready_streaks.pop_front())
    }

    fn unlock_thresholds(rewards: &[ScorestreakDef], entry: &mut PlayerScoreRecord) -> Vec<u32> {
        let mut unlocked = Vec::new();
        for reward in rewards {
            if entry.streak_points >= reward.point_threshold
                && entry.unlocked_streaks.insert(reward.reward_id)
            {
                entry.ready_streaks.push_back(reward.reward_id);
                unlocked.push(reward.reward_id);
            }
        }
        unlocked
    }

    /// Feeds canonical score tracker state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.rewards.len() as u64);
        for r in &self.rewards {
            hasher.write_u32(r.reward_id);
            hasher.write_u64(r.name.len() as u64);
            hasher.write_bytes(r.name.as_bytes());
            hasher.write_u32(r.point_threshold);
        }
        hasher.write_u32(self.kill_points);
        hasher.write_u32(self.assist_points);
        hasher.write_bool(self.clear_ready_on_death);
        hasher.write_u64(self.players.len() as u64);
        for entry in self.players.values() {
            entry.hash_into(hasher);
        }
    }

    /// Computes a deterministic 64-bit FNV-1a digest of [`ScoreTracker`].
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Computes a combined 64-bit FNV-1a digest across all multiplayer-ops resources.
#[must_use]
pub fn compute_multiplayer_ops_digest(
    chat: &ChatRouter,
    console: &ConsoleCommandRegistry,
    emotes: &EmoteCatalog,
    guilds: &GuildRegistry,
    waves: &WaveDirector,
    scores: &ScoreTracker,
) -> u64 {
    let mut h = SimHasher::new();
    chat.hash_into(&mut h);
    console.hash_into(&mut h);
    emotes.hash_into(&mut h);
    guilds.hash_into(&mut h);
    waves.hash_into(&mut h);
    scores.hash_into(&mut h);
    h.finish()
}

// ============================================================================
// 6. CausalField Net-Delta Replication & Digest Convergence Verification
// ============================================================================

/// Wire encoding mode for [`CausalNetCheckpointPacket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CausalDeltaEncoding {
    /// Full modified-cell packet (`WorldFieldDeltaPacket::encode_bytes`).
    FullCellDelta,
    /// Word-masked compact diff packet (`WorldFieldCompactDiffPacket::encode_bytes`).
    CompactWordDiff,
}

/// Server-authored CausalField replication frame carrying wire bytes and expected FNV-1a digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalNetCheckpointPacket {
    pub server_tick: u64,
    pub encoding: CausalDeltaEncoding,
    pub wire_bytes: Vec<u8>,
    pub expected_field_digest: u64,
    pub expected_world_digest: Option<u64>,
}

/// Result of applying a [`CausalNetCheckpointPacket`] to a client [`WorldField`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvergenceCheckResult {
    pub server_tick: u64,
    pub bytes_len: usize,
    pub server_field_digest: u64,
    pub client_field_digest: u64,
    pub converged: bool,
}

/// Authoritative server-side delta extractor tracking replication epoch and previous snapshot.
#[derive(Resource, Debug, Clone)]
pub struct CausalReplicationServer {
    pub last_replicated_epoch: u16,
    pub baseline_snapshot: Option<WorldField>,
}

impl Default for CausalReplicationServer {
    fn default() -> Self {
        Self::new(0)
    }
}

impl CausalReplicationServer {
    /// Creates a new server replication tracker anchored at `initial_epoch`.
    #[must_use]
    pub fn new(initial_epoch: u16) -> Self {
        Self {
            last_replicated_epoch: initial_epoch,
            baseline_snapshot: None,
        }
    }

    /// Emits a [`WorldFieldDeltaPacket`]-encoded checkpoint packet since [`Self::last_replicated_epoch`].
    pub fn emit_delta_packet(
        &mut self,
        server_tick: u64,
        field: &WorldField,
        world_digest: Option<u64>,
    ) -> CausalNetCheckpointPacket {
        let pkt = field.extract_delta_since(self.last_replicated_epoch);
        self.last_replicated_epoch = field.epoch;
        let wire_bytes = pkt.encode_bytes();
        CausalNetCheckpointPacket {
            server_tick,
            encoding: CausalDeltaEncoding::FullCellDelta,
            wire_bytes,
            expected_field_digest: field.digest_fnv1a(),
            expected_world_digest: world_digest,
        }
    }

    /// Emits a [`WorldFieldCompactDiffPacket`]-encoded checkpoint packet against the previous baseline.
    pub fn emit_compact_diff_packet(
        &mut self,
        server_tick: u64,
        field: &WorldField,
        world_digest: Option<u64>,
    ) -> CausalNetCheckpointPacket {
        let base = self
            .baseline_snapshot
            .get_or_insert_with(|| WorldField::new(field.cell_size_m));
        let diff = field.extract_diff_packet(base);
        let wire_bytes = diff.encode_bytes();
        *base = field.clone();
        self.last_replicated_epoch = field.epoch;
        CausalNetCheckpointPacket {
            server_tick,
            encoding: CausalDeltaEncoding::CompactWordDiff,
            wire_bytes,
            expected_field_digest: field.digest_fnv1a(),
            expected_world_digest: world_digest,
        }
    }
}

/// Client-side CausalField delta applier verifying bit-exact `digest_fnv1a()` convergence.
#[derive(Resource, Debug, Clone, Default)]
pub struct CausalReplicationClient {
    pub packets_applied: u64,
    pub total_bytes_received: u64,
    pub last_check: Option<ConvergenceCheckResult>,
}

impl CausalReplicationClient {
    /// Decodes `packet` and applies it to `client_field`, verifying bit-exact `digest_fnv1a()` parity.
    pub fn apply_checkpoint(
        &mut self,
        client_field: &mut WorldField,
        packet: &CausalNetCheckpointPacket,
    ) -> Result<ConvergenceCheckResult, CausalFieldError> {
        let bytes_len = packet.wire_bytes.len();
        match packet.encoding {
            CausalDeltaEncoding::FullCellDelta => {
                let decoded = WorldFieldDeltaPacket::decode_bytes(&packet.wire_bytes)?;
                client_field.apply_delta(&decoded)?;
            }
            CausalDeltaEncoding::CompactWordDiff => {
                let decoded = WorldFieldCompactDiffPacket::decode_bytes(&packet.wire_bytes)?;
                client_field.apply_compact_diff(&decoded)?;
            }
        }
        self.packets_applied = self.packets_applied.saturating_add(1);
        self.total_bytes_received = self.total_bytes_received.saturating_add(bytes_len as u64);
        let client_field_digest = client_field.digest_fnv1a();
        let res = ConvergenceCheckResult {
            server_tick: packet.server_tick,
            bytes_len,
            server_field_digest: packet.expected_field_digest,
            client_field_digest,
            converged: client_field_digest == packet.expected_field_digest,
        };
        self.last_check = Some(res);
        Ok(res)
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inventory::SimItemDef;
    use bevy_ecs::prelude::World;

    fn item_catalog() -> SimItemCatalog {
        let mut cat = SimItemCatalog::new();
        cat.register(SimItemDef {
            id: ItemId(1),
            max_stack: 20,
            weight: 1.0,
            equip_slot: None,
        });
        cat.register(SimItemDef {
            id: ItemId(2),
            max_stack: 5,
            weight: 2.0,
            equip_slot: None,
        });
        cat
    }

    #[test]
    fn chat_channel_routing_mute_throttle_and_sanitization() {
        let mut router = ChatRouter::new(ChatRateLimitConfig::from_rate_hz(2, 2.0, 120), 10.0, 3);
        let p1 = StableSimId(1);
        let p2 = StableSimId(2);
        let p3 = StableSimId(3);

        router.upsert_participant(ChatParticipant {
            id: p1,
            position: [0.0, 0.0, 0.0],
            party_id: Some(7),
            guild_id: Some(GuildId(1)),
        });
        router.upsert_participant(ChatParticipant {
            id: p2,
            position: [5.0, 0.0, 0.0],
            party_id: Some(7),
            guild_id: None,
        });
        router.upsert_participant(ChatParticipant {
            id: p3,
            position: [50.0, 0.0, 0.0],
            party_id: None,
            guild_id: Some(GuildId(1)),
        });

        // Control-character & bidi sanitization + rich tokens
        let r1 = router
            .route_message(
                p1,
                ChatChannel::Proximity,
                None,
                vec![
                    ChatRichToken::Plain("hi\x1b[31m\n\r\t\u{202E} there\x00".to_owned()),
                    ChatRichToken::ItemLink(ItemId(42)),
                    ChatRichToken::QuestLink(9),
                ],
                0,
            )
            .expect("proximity message should route");
        assert_eq!(r1.recipients, vec![p1, p2]);
        assert_eq!(
            r1.message.tokens[0],
            ChatRichToken::Plain("hi[31m there".to_owned())
        );

        // Party routing (burst token #2)
        let r2 = router
            .route_message(
                p1,
                ChatChannel::Party,
                None,
                vec![ChatRichToken::Plain("party up".to_owned())],
                1,
            )
            .expect("party message should route");
        assert_eq!(r2.recipients, vec![p1, p2]);

        // Rate limit exhausted (burst was 2, only ~17ms/tick refill at 2/s @ 120Hz)
        let err = router
            .route_message(
                p1,
                ChatChannel::Global,
                None,
                vec![ChatRichToken::Plain("spam".to_owned())],
                2,
            )
            .unwrap_err();
        assert!(matches!(err, ChatError::RateLimited { sender, .. } if sender == p1));

        // After 60 ticks (0.5s @ 120Hz, 2 msgs/sec -> +1.0 token), bucket refills
        let r3 = router
            .route_message(
                p1,
                ChatChannel::Guild,
                None,
                vec![ChatRichToken::Plain("guild".to_owned())],
                62,
            )
            .expect("guild message should route after refill");
        assert_eq!(r3.recipients, vec![p1, p3]);

        // Block filtering on Whisper & Global
        router.block(p2, p1);
        let whisper_err = router
            .route_message(
                p1,
                ChatChannel::Whisper,
                Some(p2),
                vec![ChatRichToken::Plain("psst".to_owned())],
                180,
            )
            .unwrap_err();
        assert_eq!(
            whisper_err,
            ChatError::BlockedByRecipient {
                sender: p1,
                recipient: p2
            }
        );

        // Mute check and expiry
        router.mute(p1, Some(300));
        let muted_err = router
            .route_message(
                p1,
                ChatChannel::Global,
                None,
                vec![ChatRichToken::Plain("muted".to_owned())],
                250,
            )
            .unwrap_err();
        assert!(matches!(muted_err, ChatError::SenderMuted { .. }));

        // System bypasses mute and block and respects bounded scrollback (cap=3)
        let sys = router
            .route_message(
                SYSTEM_CHAT_SENDER,
                ChatChannel::System,
                None,
                vec![ChatRichToken::Plain("maintenance".to_owned())],
                260,
            )
            .expect("system message bypasses mute");
        assert_eq!(sys.recipients, vec![p1, p2, p3]);
        assert_eq!(router.scrollback().len(), 3);
        assert_eq!(router.scrollback().front().unwrap().id, 2);

        // Unmuted after tick 300
        let r4 = router
            .route_message(
                p1,
                ChatChannel::Global,
                None,
                vec![ChatRichToken::Plain("back".to_owned())],
                300,
            )
            .expect("unmuted at tick 300");
        assert_eq!(r4.recipients, vec![p1, p3]);
    }

    #[test]
    fn console_command_parsing_privilege_autocomplete_and_audit() {
        let mut reg = ConsoleCommandRegistry::new(true, 8);
        reg.register(CommandDef {
            name: "spawn".to_owned(),
            help: "Spawn entity".to_owned(),
            min_privilege: CommandPrivilege::Admin,
            args: vec![
                CommandArgSpec::Str,
                CommandArgSpec::Int,
                CommandArgSpec::Float,
                CommandArgSpec::Bool,
                CommandArgSpec::EntityId,
            ],
            cheats_flagged: true,
        })
        .unwrap();
        reg.register(CommandDef {
            name: "spectate".to_owned(),
            help: "Spectate player".to_owned(),
            min_privilege: CommandPrivilege::Moderator,
            args: vec![CommandArgSpec::EntityId],
            cheats_flagged: false,
        })
        .unwrap();
        reg.register(CommandDef {
            name: "status".to_owned(),
            help: "Show status".to_owned(),
            min_privilege: CommandPrivilege::Player,
            args: vec![],
            cheats_flagged: false,
        })
        .unwrap();

        assert_eq!(reg.suggest("sp"), vec!["spawn", "spectate"]);
        assert_eq!(reg.suggest("ST"), vec!["status"]);

        let admin = StableSimId(99);
        let player = StableSimId(10);

        // Privilege enforcement
        let err = reg
            .execute(
                player,
                CommandPrivilege::Player,
                "spawn \"iron golem\" 3 1.5 true 42",
                10,
            )
            .unwrap_err();
        assert!(matches!(err, ConsoleError::InsufficientPrivilege { .. }));

        // Typed argument validation
        let type_err = reg
            .execute(
                admin,
                CommandPrivilege::Admin,
                "spawn wolf not_an_int 1.0 true 42",
                11,
            )
            .unwrap_err();
        assert!(matches!(
            type_err,
            ConsoleError::InvalidArgType {
                index: 1,
                spec: CommandArgSpec::Int,
                ..
            }
        ));

        // Successful cheat-flagged execution + audit log
        let parsed = reg
            .execute(
                admin,
                CommandPrivilege::Admin,
                "spawn \"iron golem\" 3 1.5 yes 42",
                12,
            )
            .expect("admin spawn should parse & execute");
        assert_eq!(
            parsed.args,
            vec![
                CommandValue::Str("iron golem".to_owned()),
                CommandValue::Int(3),
                CommandValue::Float(1.5),
                CommandValue::Bool(true),
                CommandValue::EntityId(StableSimId(42)),
            ]
        );
        assert_eq!(reg.audit_log().len(), 1);
        assert!(reg.audit_log()[0].allowed);

        // Disabled cheats still audit denied attempt
        reg.allow_cheats = false;
        let cheat_err = reg
            .execute(
                admin,
                CommandPrivilege::Admin,
                "spawn wolf 1 1.0 false 7",
                13,
            )
            .unwrap_err();
        assert_eq!(cheat_err, ConsoleError::CheatsDisabled("spawn".to_owned()));
        assert_eq!(reg.audit_log().len(), 2);
        assert!(!reg.audit_log()[1].allowed);
    }

    #[test]
    fn emote_movement_cancel_one_shot_expiry_and_npc_reaction() {
        let mut world = World::new();
        let mut catalog = EmoteCatalog::new();
        let wave_id = EmoteId(1);
        let dance_id = EmoteId(2);
        let tag_greet = TagId(10);
        let tag_dance = TagId(11);

        catalog.register(EmoteDef {
            id: wave_id,
            name: "wave".to_owned(),
            duration_ticks: 3,
            looping: false,
            cancel_on_move: true,
            social_tag: tag_greet,
        });
        catalog.register(EmoteDef {
            id: dance_id,
            name: "dance".to_owned(),
            duration_ticks: 2,
            looping: true,
            cancel_on_move: true,
            social_tag: tag_dance,
        });

        let mut events = EmoteEventQueue::default();
        let mut actor_state = EmoteState::default();
        let actor_id = StableSimId(1);
        let npc_id = StableSimId(2);

        trigger_emote(
            actor_id,
            wave_id,
            Some(npc_id),
            &mut actor_state,
            &catalog,
            &mut events,
            0,
        )
        .unwrap();

        world.insert_resource(catalog);
        world.insert_resource(SimClock::default());
        world.insert_resource(events);
        let actor_ent = world
            .spawn((
                actor_id,
                actor_state,
                EmoteMotionState {
                    is_moving: false,
                    position: [0.0, 0.0, 0.0],
                },
            ))
            .id();
        let npc_ent = world
            .spawn(EmoteNpcListener {
                npc_id,
                reaction_radius: 5.0,
                position: [2.0, 0.0, 0.0],
                watched_tags: BTreeSet::from([tag_greet]),
                last_reaction: None,
            })
            .id();

        let mut schedule = bevy_ecs::prelude::Schedule::default();
        schedule.add_systems(step_emotes_system);

        // Tick 0: Started broadcast triggers nearby NPC reaction, elapsed 0 -> 1
        schedule.run(&mut world);
        assert_eq!(world.get::<EmoteState>(actor_ent).unwrap().elapsed_ticks, 1);
        assert_eq!(
            world
                .get::<EmoteNpcListener>(npc_ent)
                .unwrap()
                .last_reaction
                .unwrap()
                .emote_id,
            wave_id
        );

        // Tick 1 & Tick 2: completes one-shot at duration_ticks == 3
        world.resource_mut::<SimClock>().advance();
        schedule.run(&mut world);
        world.resource_mut::<SimClock>().advance();
        schedule.run(&mut world);
        let st = world.get::<EmoteState>(actor_ent).unwrap();
        assert_eq!(st.active_emote, None);
        assert_eq!(st.elapsed_ticks, 0);
        let q = world.resource::<EmoteEventQueue>();
        assert_eq!(
            q.broadcasts.last().unwrap().kind,
            EmoteBroadcastKind::Completed
        );

        // Looping emote cancels immediately when is_moving becomes true
        world.resource_mut::<SimClock>().advance();
        let tick = world.resource::<SimClock>().tick;
        let mut st_copy = *world.get::<EmoteState>(actor_ent).unwrap();
        let cat_clone = world.resource::<EmoteCatalog>().clone();
        let mut q_clone = world.resource::<EmoteEventQueue>().clone();
        trigger_emote(
            actor_id,
            dance_id,
            None,
            &mut st_copy,
            &cat_clone,
            &mut q_clone,
            tick,
        )
        .unwrap();
        *world.get_mut::<EmoteState>(actor_ent).unwrap() = st_copy;
        *world.resource_mut::<EmoteEventQueue>() = q_clone;

        world
            .get_mut::<EmoteMotionState>(actor_ent)
            .unwrap()
            .is_moving = true;
        schedule.run(&mut world);
        assert_eq!(
            world.get::<EmoteState>(actor_ent).unwrap().active_emote,
            None
        );
        assert_eq!(
            world
                .resource::<EmoteEventQueue>()
                .broadcasts
                .last()
                .unwrap()
                .kind,
            EmoteBroadcastKind::Cancelled
        );
    }

    #[test]
    fn guild_rank_authority_shared_bank_atomic_withdraw_and_audit_log() {
        let catalog = item_catalog();
        let mut reg = GuildRegistry::new(10, 50.0, 2);
        let leader = StableSimId(1);
        let officer = StableSimId(2);
        let member = StableSimId(3);
        let recruit = StableSimId(4);

        let gid = reg
            .create_guild(leader, "Iron Vanguard", "IRON", 0)
            .unwrap();
        let gid2 = reg
            .create_guild(StableSimId(99), "Shadow Pact", "SHAD", 0)
            .unwrap();

        for &p in &[officer, member, recruit] {
            reg.invite(gid, leader, p, 1).unwrap();
            reg.accept(gid, p, 2).unwrap();
        }

        reg.promote(gid, leader, officer, GuildRankId(1)).unwrap();
        reg.promote(gid, leader, member, GuildRankId(2)).unwrap();

        // Authority check: officer cannot kick leader, cannot promote to leader
        assert!(matches!(
            reg.kick_with_authority_check(gid, officer, leader),
            Err(GuildError::InsufficientRankAuthority { .. })
        ));
        assert!(matches!(
            reg.promote(gid, officer, member, GuildRankId(0)),
            Err(GuildError::CannotPromoteToOrAboveSelf { .. })
        ));
        // Member lacks KICK permission
        assert!(matches!(
            reg.kick_with_authority_check(gid, member, recruit),
            Err(GuildError::MissingPermission(..))
        ));
        // Officer CAN kick recruit
        reg.kick_with_authority_check(gid, officer, recruit)
            .unwrap();
        assert_eq!(reg.guild_of(recruit), None);

        // Shared bank atomic deposit/withdraw & permission checks
        let mut member_bag = SimInventory::new(5, 100.0);
        member_bag.add(ItemId(1), 10, &catalog).unwrap();
        reg.bank_deposit(gid, member, &mut member_bag, ItemId(1), 6, &catalog, 10)
            .unwrap();
        assert_eq!(member_bag.count(ItemId(1)), 4);
        assert_eq!(reg.get(gid).unwrap().bank.count(ItemId(1)), 6);

        // Member cannot withdraw (lacks WITHDRAW_BANK)
        assert!(matches!(
            reg.bank_withdraw(gid, member, &mut member_bag, ItemId(1), 2, &catalog, 11),
            Err(GuildError::MissingPermission(..))
        ));

        // Overdraft by officer must fail atomically without mutating bank or bag
        let bag_before = member_bag.clone();
        assert!(matches!(
            reg.bank_withdraw(gid, officer, &mut member_bag, ItemId(1), 99, &catalog, 12),
            Err(GuildError::Inventory(SimError::InsufficientItems { .. }))
        ));
        assert_eq!(member_bag, bag_before);
        assert_eq!(reg.get(gid).unwrap().bank.count(ItemId(1)), 6);

        // Valid officer withdrawal + bounded audit log ring (cap=2)
        reg.bank_withdraw(gid, officer, &mut member_bag, ItemId(1), 2, &catalog, 13)
            .unwrap();
        reg.bank_withdraw(gid, leader, &mut member_bag, ItemId(1), 1, &catalog, 14)
            .unwrap();
        let log = &reg.get(gid).unwrap().bank_log;
        assert_eq!(log.len(), 2);
        assert_eq!(log[0].tick, 13);
        assert_eq!(log[1].tick, 14);
        assert!(log[0].is_withdraw && log[1].is_withdraw);

        // Diplomacy & disband cleanup
        reg.set_diplomacy(gid, leader, gid2, GuildDiplomacyStanding::Rival)
            .unwrap();
        assert_eq!(
            reg.diplomacy_standing(gid, gid2),
            GuildDiplomacyStanding::Rival
        );
        reg.disband(gid, leader).unwrap();
        assert_eq!(reg.guild_of(leader), None);
        assert_eq!(reg.guild_of(officer), None);
        assert_eq!(reg.guild_of(member), None);
    }

    #[test]
    fn wave_escalation_budget_cap_intermission_and_objective_fail() {
        let schedule = WaveScheduleDef {
            base_budget: 10,
            budget_per_wave_linear: 5,
            budget_growth_factor: 1.0,
            player_budget_scale: 0.5,
            boss_wave_interval: 2,
            boss_budget_multiplier: 2.0,
            max_concurrent_alive: 2,
            spawn_interval_ticks: 1,
            intermission_ticks: 3,
            spawn_point_count: 4,
            max_waves: Some(3),
        };
        let archetypes = vec![
            WaveEnemyArchetype {
                archetype_id: 1,
                cost_points: 5,
                min_wave: 1,
                is_boss: false,
            },
            WaveEnemyArchetype {
                archetype_id: 99,
                cost_points: 15,
                min_wave: 2,
                is_boss: true,
            },
        ];

        // 2 players => 1.5x budget: Wave 1 = 15 pts, Wave 2 (boss) = (15 * 1.5) * 2.0 = 45 pts
        let mut dir = WaveDirector::new(schedule, archetypes, 2, 100, 12345);
        assert_eq!(dir.compute_wave_budget(1), 15);
        assert_eq!(dir.compute_wave_budget(2), 45);

        dir.start_with_intermission();
        assert!(dir.is_shop_open());
        assert_eq!(dir.phase(), WavePhase::Intermission { remaining_ticks: 3 });

        // Tick down 3-tick intermission -> begins Wave 1 in Spawning
        dir.tick();
        dir.tick();
        let ev = dir.tick();
        assert!(!dir.is_shop_open());
        assert_eq!(dir.current_wave(), 1);
        assert!(ev.iter().any(|e| matches!(
            e,
            WaveEvent::WaveStarted {
                wave: 1,
                budget: 15,
                is_boss_wave: false
            }
        )));
        assert_eq!(dir.alive_enemies(), 1);

        // Concurrent alive cap = 2: next tick spawns 2nd enemy, 3rd wait blocked by cap
        dir.tick();
        assert_eq!(dir.alive_enemies(), 2);
        dir.tick();
        assert_eq!(dir.alive_enemies(), 2);
        assert_eq!(dir.remaining_budget(), 5);

        // Kill 1 -> allows final 5-pt enemy to spawn, exhausting budget -> ActiveCombat
        dir.notify_enemy_died(1);
        dir.tick();
        assert_eq!(dir.remaining_budget(), 0);
        assert_eq!(dir.phase(), WavePhase::ActiveCombat);

        // Clear remaining 2 enemies -> enters intermission before Wave 2
        dir.notify_enemy_died(1);
        let clear_ev = dir.notify_enemy_died(1);
        assert!(
            clear_ev
                .iter()
                .any(|e| matches!(e, WaveEvent::WaveCleared { wave: 1 }))
        );
        assert!(dir.is_shop_open());

        // Skip shop -> Wave 2 (boss wave) spawns boss first
        dir.skip_intermission();
        let w2 = dir.tick();
        assert!(w2.iter().any(|e| matches!(
            e,
            WaveEvent::EnemySpawned(WaveSpawnCommand {
                wave: 2,
                archetype_id: 99,
                is_boss: true,
                ..
            })
        )));

        // Objective HP fail gate
        let fail_ev = dir.apply_objective_damage(100);
        assert_eq!(dir.phase(), WavePhase::Failed);
        assert!(fail_ev.iter().any(|e| matches!(
            e,
            WaveEvent::MatchFailed {
                wave: 2,
                objective_hp: 0
            }
        )));
        assert!(dir.tick().is_empty());

        // ScoreTracker: assists preserve streak, death resets streak
        let mut tracker = ScoreTracker::new(
            vec![
                ScorestreakDef {
                    reward_id: 10,
                    name: "UAV".to_owned(),
                    point_threshold: 150,
                },
                ScorestreakDef {
                    reward_id: 20,
                    name: "Airstrike".to_owned(),
                    point_threshold: 250,
                },
            ],
            100,
            50,
            false,
        );
        let p = StableSimId(7);
        assert!(tracker.record_kill(p, 0).is_empty());
        assert_eq!(tracker.record_assist(p, 0), vec![10]);
        assert_eq!(tracker.record_kill(p, 0), vec![20]);
        assert_eq!(tracker.player(p).unwrap().streak_points, 250);
        tracker.record_death(p);
        assert_eq!(tracker.player(p).unwrap().streak_points, 0);
        assert_eq!(tracker.consume_ready_streak(p), Some(10));
        assert_eq!(tracker.consume_ready_streak(p), Some(20));
    }

    #[test]
    fn serde_roundtrip_and_bit_exact_determinism() {
        let mut chat_a = ChatRouter::default();
        let p1 = StableSimId(1);
        let p2 = StableSimId(2);
        chat_a.upsert_participant(ChatParticipant {
            id: p1,
            position: [0.0, 0.0, 0.0],
            party_id: Some(1),
            guild_id: Some(GuildId(1)),
        });
        chat_a.upsert_participant(ChatParticipant {
            id: p2,
            position: [1.0, 2.0, 3.0],
            party_id: Some(1),
            guild_id: Some(GuildId(1)),
        });
        chat_a
            .route_message(
                p1,
                ChatChannel::Global,
                None,
                vec![ChatRichToken::Plain("hello".to_owned())],
                5,
            )
            .unwrap();

        let mut console_a = ConsoleCommandRegistry::default();
        console_a
            .register(CommandDef {
                name: "give".to_owned(),
                help: "Give item".to_owned(),
                min_privilege: CommandPrivilege::Admin,
                args: vec![CommandArgSpec::Int, CommandArgSpec::Int],
                cheats_flagged: true,
            })
            .unwrap();
        console_a
            .execute(p1, CommandPrivilege::Admin, "give 1 5", 5)
            .unwrap();

        let mut emotes_a = EmoteCatalog::new();
        emotes_a.register(EmoteDef {
            id: EmoteId(1),
            name: "salute".to_owned(),
            duration_ticks: 60,
            looping: false,
            cancel_on_move: true,
            social_tag: TagId(3),
        });

        let mut guilds_a = GuildRegistry::default();
        guilds_a.create_guild(p1, "Dawn", "DAWN", 1).unwrap();

        let archetypes = vec![
            WaveEnemyArchetype {
                archetype_id: 1,
                cost_points: 4,
                min_wave: 1,
                is_boss: false,
            },
            WaveEnemyArchetype {
                archetype_id: 2,
                cost_points: 7,
                min_wave: 1,
                is_boss: false,
            },
        ];
        let mut wave_a =
            WaveDirector::new(WaveScheduleDef::default(), archetypes.clone(), 2, 100, 777);
        let mut wave_b = WaveDirector::new(WaveScheduleDef::default(), archetypes, 2, 100, 777);
        wave_a.start();
        wave_b.start();
        for _ in 0..200 {
            wave_a.tick();
            wave_b.tick();
        }
        assert_eq!(wave_a.digest(), wave_b.digest());

        let mut scores_a = ScoreTracker::default();
        scores_a.record_kill(p1, 25);

        let digest_before = compute_multiplayer_ops_digest(
            &chat_a, &console_a, &emotes_a, &guilds_a, &wave_a, &scores_a,
        );

        let chat_b: ChatRouter =
            serde_json::from_str(&serde_json::to_string(&chat_a).unwrap()).unwrap();
        let console_b: ConsoleCommandRegistry =
            serde_json::from_str(&serde_json::to_string(&console_a).unwrap()).unwrap();
        let emotes_b: EmoteCatalog =
            serde_json::from_str(&serde_json::to_string(&emotes_a).unwrap()).unwrap();
        let guilds_b: GuildRegistry =
            serde_json::from_str(&serde_json::to_string(&guilds_a).unwrap()).unwrap();
        let wave_restored: WaveDirector =
            serde_json::from_str(&serde_json::to_string(&wave_a).unwrap()).unwrap();
        let scores_b: ScoreTracker =
            serde_json::from_str(&serde_json::to_string(&scores_a).unwrap()).unwrap();

        let digest_after = compute_multiplayer_ops_digest(
            &chat_b,
            &console_b,
            &emotes_b,
            &guilds_b,
            &wave_restored,
            &scores_b,
        );
        assert_eq!(digest_before, digest_after);
    }

    #[test]
    fn causal_field_delta_packet_converges_over_1200_ticks_with_fire_rain_and_rutting() {
        use bevy_math::Vec3;
        use foreplay_core::causal_field::{
            ActiveTier, FieldCellCoord, PhysTalkCommand, ResponseCardId, WorldFieldCell32,
        };

        use crate::causal_ecs::{CausalEnvResource, CausalWorldFieldResource};
        use crate::{SimConfig, SimWorld};

        let mut server = SimWorld::new(SimConfig::default());
        {
            let mut wf = server
                .world_mut()
                .resource_mut::<CausalWorldFieldResource>();
            for x in 0..8 {
                for z in 0..8 {
                    let card = if x < 4 {
                        ResponseCardId::DryTimber
                    } else {
                        ResponseCardId::MuddyLoam
                    };
                    let mut cell = WorldFieldCell32::with_card(card, 20.0);
                    cell.set_active_tier(if x < 6 && z < 6 {
                        ActiveTier::Hz30
                    } else {
                        ActiveTier::Hz5
                    });
                    wf.0.set_cell(FieldCellCoord { x, y: 0, z }, cell);
                }
            }
        }

        let mut client_field = server
            .world()
            .resource::<CausalWorldFieldResource>()
            .0
            .clone();
        let mut rep_server = CausalReplicationServer::new(client_field.epoch);
        rep_server.baseline_snapshot = Some(client_field.clone());
        let mut rep_client = CausalReplicationClient::default();

        // Run 1,200 ticks (10 simulated seconds @ 120 Hz) with fire, rain, and rutting interventions.
        for tick in 1..=1_200_u64 {
            match tick {
                10 => {
                    // Causal fire intervention
                    server.push_phys_talk_cmd(PhysTalkCommand::IgniteStimulus {
                        center: Vec3::new(1.5, 0.5, 1.5),
                        radius_m: 1.8,
                        temperature_c: 440.0,
                        fuel_boost: 0.15,
                    });
                }
                360 => {
                    // Causal rain + moisture injection
                    server
                        .world_mut()
                        .resource_mut::<CausalEnvResource>()
                        .0
                        .precip_rate = 0.85;
                    server
                        .world_mut()
                        .resource_mut::<CausalEnvResource>()
                        .0
                        .humidity = 0.92;
                    server.push_phys_talk_cmd(PhysTalkCommand::InjectMoisture {
                        center: Vec3::new(2.5, 0.5, 2.5),
                        radius_m: 2.5,
                        delta_moisture: 0.45,
                        delta_water_depth_m: 0.12,
                    });
                }
                720 => {
                    // Causal rutting / trench carving + impulse
                    server.push_phys_talk_cmd(PhysTalkCommand::CarveTrench {
                        start: Vec3::new(4.0, 0.5, 1.0),
                        end: Vec3::new(7.0, 0.5, 5.0),
                        half_width_m: 1.1,
                        depth_m: 0.35,
                        looseness_boost: 0.4,
                    });
                    server.push_phys_talk_cmd(PhysTalkCommand::ApplyImpulse {
                        center: Vec3::new(5.5, 0.5, 3.0),
                        radius_m: 1.5,
                        impulse_dir: Vec3::new(1.0, 0.0, 0.5),
                        magnitude: 3.0,
                        rut_depth_m: 0.15,
                    });
                }
                _ => {}
            }

            server.step_tick();

            // Replicate every 4 ticks (30 Hz) using alternating WorldFieldDeltaPacket & CompactDiff
            if tick % 4 == 0 {
                let world_digest = server.digest();
                let wf_ref = &server.world().resource::<CausalWorldFieldResource>().0;
                let pkt = if (tick / 4) % 2 == 0 {
                    rep_server.emit_delta_packet(tick, wf_ref, Some(world_digest))
                } else {
                    rep_server.emit_compact_diff_packet(tick, wf_ref, Some(world_digest))
                };
                // Also verify baseline snapshot catches up after full delta so compact diff stays exact.
                rep_server.baseline_snapshot = Some(wf_ref.clone());

                let check = rep_client
                    .apply_checkpoint(&mut client_field, &pkt)
                    .expect("client apply delta");
                assert!(
                    check.converged,
                    "tick {tick}: server digest 0x{:016x} != client digest 0x{:016x}",
                    check.server_field_digest, check.client_field_digest
                );
            }
        }

        let srv_wf = &server.world().resource::<CausalWorldFieldResource>().0;
        assert_eq!(srv_wf.digest_fnv1a(), client_field.digest_fnv1a());
        assert_eq!(rep_client.packets_applied, 300);

        // Verify deterministic full-world replay produces identical checkpoint digest
        let mut replay = SimWorld::new(SimConfig::default());
        {
            let mut wf = replay
                .world_mut()
                .resource_mut::<CausalWorldFieldResource>();
            for x in 0..8 {
                for z in 0..8 {
                    let card = if x < 4 {
                        ResponseCardId::DryTimber
                    } else {
                        ResponseCardId::MuddyLoam
                    };
                    let mut cell = WorldFieldCell32::with_card(card, 20.0);
                    cell.set_active_tier(if x < 6 && z < 6 {
                        ActiveTier::Hz30
                    } else {
                        ActiveTier::Hz5
                    });
                    wf.0.set_cell(FieldCellCoord { x, y: 0, z }, cell);
                }
            }
        }
        for tick in 1..=1_200_u64 {
            match tick {
                10 => replay.push_phys_talk_cmd(PhysTalkCommand::IgniteStimulus {
                    center: Vec3::new(1.5, 0.5, 1.5),
                    radius_m: 1.8,
                    temperature_c: 440.0,
                    fuel_boost: 0.15,
                }),
                360 => {
                    replay
                        .world_mut()
                        .resource_mut::<CausalEnvResource>()
                        .0
                        .precip_rate = 0.85;
                    replay
                        .world_mut()
                        .resource_mut::<CausalEnvResource>()
                        .0
                        .humidity = 0.92;
                    replay.push_phys_talk_cmd(PhysTalkCommand::InjectMoisture {
                        center: Vec3::new(2.5, 0.5, 2.5),
                        radius_m: 2.5,
                        delta_moisture: 0.45,
                        delta_water_depth_m: 0.12,
                    });
                }
                720 => {
                    replay.push_phys_talk_cmd(PhysTalkCommand::CarveTrench {
                        start: Vec3::new(4.0, 0.5, 1.0),
                        end: Vec3::new(7.0, 0.5, 5.0),
                        half_width_m: 1.1,
                        depth_m: 0.35,
                        looseness_boost: 0.4,
                    });
                    replay.push_phys_talk_cmd(PhysTalkCommand::ApplyImpulse {
                        center: Vec3::new(5.5, 0.5, 3.0),
                        radius_m: 1.5,
                        impulse_dir: Vec3::new(1.0, 0.0, 0.5),
                        magnitude: 3.0,
                        rut_depth_m: 0.15,
                    });
                }
                _ => {}
            }
            replay.step_tick();
        }
        assert_eq!(server.digest(), replay.digest());
    }
}
