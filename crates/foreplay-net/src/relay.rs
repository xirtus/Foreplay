//! `horizon`-inspired Zero-Port-Forwarding Invite Relay Directory & Spatial Interest Filter
//! (`foreplay-net::relay`).
//!
//! Provides:
//! - [`InviteRelayDirectory`]: deterministic 6-character invite codes, session join/leave/expiry,
//!   and relayed peer packet routing with zero port-forwarding required.
//! - [`SpatialInterestFilter`]: chunk / view-distance entity visibility delta filtering
//!   (`entered`, `stayed`, `exited`) so clients only stream nearby entities.
//!
//! Licensed under `MPL-2.0`.

use foreplay_ir::NodeId;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Unambiguous 32-character Crockford-style alphabet (omits `0/O/1/I`) for 6-char invite codes.
const INVITE_ALPHABET: &[u8; 32] = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";

/// Length of generated invite codes.
pub const INVITE_CODE_LEN: usize = 6;

/// Errors returned by [`InviteRelayDirectory`] operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RelayError {
    SessionNotFound(String),
    SessionExpired(String),
    SessionFull { code: String, max_players: usize },
    PeerAlreadyInSession { code: String, peer_id: u8 },
    PeerNotInSession { code: String, peer_id: u8 },
    InvalidConfig(&'static str),
}

impl fmt::Display for RelayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SessionNotFound(code) => write!(f, "relay session '{code}' not found"),
            Self::SessionExpired(code) => write!(f, "relay session '{code}' has expired"),
            Self::SessionFull { code, max_players } => {
                write!(f, "relay session '{code}' is full (max {max_players})")
            }
            Self::PeerAlreadyInSession { code, peer_id } => {
                write!(f, "peer {peer_id} is already in relay session '{code}'")
            }
            Self::PeerNotInSession { code, peer_id } => {
                write!(f, "peer {peer_id} is not in relay session '{code}'")
            }
            Self::InvalidConfig(msg) => write!(f, "invalid relay configuration: {msg}"),
        }
    }
}

impl std::error::Error for RelayError {}

/// Active relayed multiplayer session entry (zero port-forwarding).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelaySession {
    pub invite_code: String,
    pub host_id: String,
    pub relay_endpoint: String,
    pub max_players: usize,
    pub members: BTreeSet<u8>,
    pub created_at_ms: u64,
    pub expires_at_ms: u64,
    pub last_heartbeat_ms: u64,
}

impl RelaySession {
    /// Returns true if the session is expired at timestamp `now_ms`.
    #[must_use]
    pub const fn is_expired(&self, now_ms: u64) -> bool {
        now_ms >= self.expires_at_ms
    }
}

/// Relayed datagram envelope routed through the relay server without direct NAT traversal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelayEnvelope {
    pub invite_code: String,
    pub from_peer: u8,
    pub to_peer: u8,
    pub payload: Vec<u8>,
}

/// Deterministic 6-char invite-code directory & zero-port-forwarding session relay.
#[derive(Clone, Debug)]
pub struct InviteRelayDirectory {
    relay_endpoint: String,
    default_ttl_ms: u64,
    next_seq: u64,
    sessions: BTreeMap<String, RelaySession>,
    outbox: Vec<RelayEnvelope>,
}

impl InviteRelayDirectory {
    /// Creates a new invite relay directory bound to a logical `relay_endpoint`
    /// (e.g. `"wss://relay.foreplay.local:443"`).
    #[must_use]
    pub fn new(relay_endpoint: impl Into<String>, default_ttl_ms: u64) -> Self {
        Self {
            relay_endpoint: relay_endpoint.into(),
            default_ttl_ms: default_ttl_ms.max(1_000),
            next_seq: 0,
            sessions: BTreeMap::new(),
            outbox: Vec::new(),
        }
    }

    /// Deterministically derives a 6-character invite code from `(host_id, salt, sequence)`.
    #[must_use]
    pub fn generate_invite_code(host_id: &str, salt: u64, sequence: u64) -> String {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ salt;
        for &b in host_id.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h ^= sequence.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        // SplitMix64 finalizer for uniform bit dispersion across all 30 bits.
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;

        let mut code = String::with_capacity(INVITE_CODE_LEN);
        for i in 0..INVITE_CODE_LEN {
            let idx = ((h >> (i * 5)) & 0x1f) as usize;
            code.push(INVITE_ALPHABET[idx] as char);
        }
        code
    }

    /// Creates a new relayed session and automatically joins the host as peer `0`.
    pub fn create_session(
        &mut self,
        host_id: impl Into<String>,
        salt: u64,
        max_players: usize,
        now_ms: u64,
    ) -> Result<RelaySession, RelayError> {
        if max_players == 0 {
            return Err(RelayError::InvalidConfig("max_players must be >= 1"));
        }
        let host_id = host_id.into();
        if host_id.trim().is_empty() {
            return Err(RelayError::InvalidConfig("host_id cannot be empty"));
        }

        // Deterministically probe sequence numbers on rare collision.
        let mut seq = self.next_seq;
        let code = loop {
            let candidate = Self::generate_invite_code(&host_id, salt, seq);
            seq = seq.wrapping_add(1);
            if !self.sessions.contains_key(&candidate) {
                break candidate;
            }
        };
        self.next_seq = seq;

        let mut members = BTreeSet::new();
        members.insert(0);

        let session = RelaySession {
            invite_code: code.clone(),
            host_id,
            relay_endpoint: self.relay_endpoint.clone(),
            max_players,
            members,
            created_at_ms: now_ms,
            expires_at_ms: now_ms.saturating_add(self.default_ttl_ms),
            last_heartbeat_ms: now_ms,
        };
        self.sessions.insert(code, session.clone());
        Ok(session)
    }

    /// Joins `peer_id` into an active, non-expired session by its 6-char invite code.
    pub fn join_session(
        &mut self,
        code: &str,
        peer_id: u8,
        now_ms: u64,
    ) -> Result<&RelaySession, RelayError> {
        let normalized = code.trim().to_ascii_uppercase();
        let Some(session) = self.sessions.get_mut(&normalized) else {
            return Err(RelayError::SessionNotFound(normalized));
        };
        if session.is_expired(now_ms) {
            return Err(RelayError::SessionExpired(normalized));
        }
        if session.members.contains(&peer_id) {
            return Err(RelayError::PeerAlreadyInSession {
                code: normalized,
                peer_id,
            });
        }
        if session.members.len() >= session.max_players {
            return Err(RelayError::SessionFull {
                code: normalized,
                max_players: session.max_players,
            });
        }
        session.members.insert(peer_id);
        session.last_heartbeat_ms = now_ms;
        Ok(session)
    }

    /// Removes `peer_id` from the session. Closes the session automatically if it becomes empty.
    pub fn leave_session(&mut self, code: &str, peer_id: u8) -> Result<bool, RelayError> {
        let normalized = code.trim().to_ascii_uppercase();
        let Some(session) = self.sessions.get_mut(&normalized) else {
            return Err(RelayError::SessionNotFound(normalized));
        };
        if !session.members.remove(&peer_id) {
            return Err(RelayError::PeerNotInSession {
                code: normalized,
                peer_id,
            });
        }
        let closed = session.members.is_empty();
        if closed {
            self.sessions.remove(&normalized);
        }
        Ok(closed)
    }

    /// Refreshes a session's expiration deadline on host/peer heartbeat.
    pub fn touch_heartbeat(&mut self, code: &str, now_ms: u64) -> Result<u64, RelayError> {
        let normalized = code.trim().to_ascii_uppercase();
        let Some(session) = self.sessions.get_mut(&normalized) else {
            return Err(RelayError::SessionNotFound(normalized));
        };
        if session.is_expired(now_ms) {
            return Err(RelayError::SessionExpired(normalized));
        }
        session.last_heartbeat_ms = now_ms;
        session.expires_at_ms = now_ms.saturating_add(self.default_ttl_ms);
        Ok(session.expires_at_ms)
    }

    /// Prunes all expired sessions at `now_ms`, returning their invite codes in sorted order.
    pub fn prune_expired(&mut self, now_ms: u64) -> Vec<String> {
        let expired: Vec<String> = self
            .sessions
            .iter()
            .filter(|(_, s)| s.is_expired(now_ms))
            .map(|(code, _)| code.clone())
            .collect();
        for code in &expired {
            self.sessions.remove(code);
        }
        expired
    }

    /// Relays a payload from `from_peer` to all other members of the session (or a specific peer).
    pub fn relay_broadcast(
        &mut self,
        code: &str,
        from_peer: u8,
        payload: &[u8],
        now_ms: u64,
    ) -> Result<usize, RelayError> {
        let normalized = code.trim().to_ascii_uppercase();
        let Some(session) = self.sessions.get(&normalized) else {
            return Err(RelayError::SessionNotFound(normalized));
        };
        if session.is_expired(now_ms) {
            return Err(RelayError::SessionExpired(normalized));
        }
        if !session.members.contains(&from_peer) {
            return Err(RelayError::PeerNotInSession {
                code: normalized,
                peer_id: from_peer,
            });
        }
        let mut count = 0usize;
        for &peer in &session.members {
            if peer != from_peer {
                self.outbox.push(RelayEnvelope {
                    invite_code: normalized.clone(),
                    from_peer,
                    to_peer: peer,
                    payload: payload.to_vec(),
                });
                count += 1;
            }
        }
        Ok(count)
    }

    /// Drains all queued relayed envelopes.
    pub fn drain_outbox(&mut self) -> Vec<RelayEnvelope> {
        std::mem::take(&mut self.outbox)
    }

    /// Looks up a session by invite code.
    #[must_use]
    pub fn get_session(&self, code: &str) -> Option<&RelaySession> {
        self.sessions.get(&code.trim().to_ascii_uppercase())
    }

    /// Number of currently registered sessions.
    #[must_use]
    pub fn active_session_count(&self) -> usize {
        self.sessions.len()
    }
}

/// Discrete 3D spatial chunk coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChunkCoord {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

/// Entity visibility delta computed by [`SpatialInterestFilter`] for a single observer peer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisibilityDelta {
    pub observer_chunk: ChunkCoord,
    /// Entities newly entering this peer's view distance (send full spawn/snapshot).
    pub entered: Vec<NodeId>,
    /// Entities remaining visible since the previous query (send compact delta).
    pub stayed: Vec<NodeId>,
    /// Entities that left this peer's view distance or were despawned (send despawn/sleep).
    pub exited: Vec<NodeId>,
}

/// Chunk & view-distance spatial interest filter for bandwidth-efficient entity replication.
#[derive(Clone, Debug)]
pub struct SpatialInterestFilter {
    chunk_size: f32,
    view_distance_chunks: i32,
    max_view_distance_sq: Option<f32>,
    entities: BTreeMap<NodeId, ([f32; 3], ChunkCoord)>,
    chunk_index: BTreeMap<ChunkCoord, BTreeSet<NodeId>>,
    peer_visible: BTreeMap<u8, BTreeSet<NodeId>>,
}

impl SpatialInterestFilter {
    /// Creates a new spatial interest filter with given `chunk_size` (meters) and
    /// Chebyshev chunk radius `view_distance_chunks`.
    #[must_use]
    pub fn new(chunk_size: f32, view_distance_chunks: i32) -> Self {
        let safe_chunk = if chunk_size.is_finite() && chunk_size > 0.0 {
            chunk_size
        } else {
            32.0
        };
        Self {
            chunk_size: safe_chunk,
            view_distance_chunks: view_distance_chunks.max(0),
            max_view_distance_sq: None,
            entities: BTreeMap::new(),
            chunk_index: BTreeMap::new(),
            peer_visible: BTreeMap::new(),
        }
    }

    /// Optionally enforces an additional Euclidean view-distance radius in meters.
    #[must_use]
    pub fn with_max_view_distance(mut self, radius_meters: f32) -> Self {
        if radius_meters.is_finite() && radius_meters > 0.0 {
            self.max_view_distance_sq = Some(radius_meters * radius_meters);
        }
        self
    }

    /// Maps a world-space position to its discrete [`ChunkCoord`].
    #[must_use]
    pub fn world_to_chunk(&self, pos: [f32; 3]) -> ChunkCoord {
        ChunkCoord {
            x: (pos[0] / self.chunk_size).floor() as i32,
            y: (pos[1] / self.chunk_size).floor() as i32,
            z: (pos[2] / self.chunk_size).floor() as i32,
        }
    }

    /// Inserts or updates an entity's world position. Ignores non-finite coordinates safely.
    pub fn update_entity(&mut self, entity: NodeId, pos: [f32; 3]) -> bool {
        if !pos.iter().all(|c| c.is_finite()) {
            return false;
        }
        let new_chunk = self.world_to_chunk(pos);
        if let Some((_, old_chunk)) = self.entities.insert(entity, (pos, new_chunk))
            && old_chunk != new_chunk
            && let Some(bucket) = self.chunk_index.get_mut(&old_chunk)
        {
            bucket.remove(&entity);
            if bucket.is_empty() {
                self.chunk_index.remove(&old_chunk);
            }
        }
        self.chunk_index
            .entry(new_chunk)
            .or_default()
            .insert(entity);
        true
    }

    /// Removes an entity from the spatial index.
    pub fn remove_entity(&mut self, entity: NodeId) -> bool {
        let Some((_, chunk)) = self.entities.remove(&entity) else {
            return false;
        };
        if let Some(bucket) = self.chunk_index.get_mut(&chunk) {
            bucket.remove(&entity);
            if bucket.is_empty() {
                self.chunk_index.remove(&chunk);
            }
        }
        true
    }

    /// Removes an observer peer's tracked visibility state (e.g. on disconnect).
    pub fn remove_peer(&mut self, peer_id: u8) {
        self.peer_visible.remove(&peer_id);
    }

    /// Returns the set of entities currently within `observer_pos`'s chunk/distance interest area.
    #[must_use]
    pub fn visible_entities(&self, observer_pos: [f32; 3]) -> BTreeSet<NodeId> {
        let mut visible = BTreeSet::new();
        if !observer_pos.iter().all(|c| c.is_finite()) {
            return visible;
        }
        let center = self.world_to_chunk(observer_pos);
        let r = self.view_distance_chunks;

        for dx in -r..=r {
            let Some(cx) = center.x.checked_add(dx) else {
                continue;
            };
            for dy in -r..=r {
                let Some(cy) = center.y.checked_add(dy) else {
                    continue;
                };
                for dz in -r..=r {
                    let Some(cz) = center.z.checked_add(dz) else {
                        continue;
                    };
                    let coord = ChunkCoord {
                        x: cx,
                        y: cy,
                        z: cz,
                    };
                    if let Some(bucket) = self.chunk_index.get(&coord) {
                        for &entity in bucket {
                            if let Some(max_sq) = self.max_view_distance_sq
                                && let Some((epos, _)) = self.entities.get(&entity)
                            {
                                let rx = epos[0] - observer_pos[0];
                                let ry = epos[1] - observer_pos[1];
                                let rz = epos[2] - observer_pos[2];
                                if rx * rx + ry * ry + rz * rz > max_sq {
                                    continue;
                                }
                            }
                            visible.insert(entity);
                        }
                    }
                }
            }
        }

        visible
    }

    /// Computes the visibility delta (`entered`, `stayed`, `exited`) for `peer_id` at
    /// `observer_pos` and updates the peer's tracked visibility set.
    pub fn compute_visibility_delta(
        &mut self,
        peer_id: u8,
        observer_pos: [f32; 3],
    ) -> VisibilityDelta {
        let observer_chunk = if observer_pos.iter().all(|c| c.is_finite()) {
            self.world_to_chunk(observer_pos)
        } else {
            ChunkCoord { x: 0, y: 0, z: 0 }
        };
        let current = self.visible_entities(observer_pos);
        let prev = self.peer_visible.entry(peer_id).or_default();

        let entered: Vec<NodeId> = current.difference(prev).copied().collect();
        let stayed: Vec<NodeId> = current.intersection(prev).copied().collect();
        let exited: Vec<NodeId> = prev.difference(&current).copied().collect();

        *prev = current;

        VisibilityDelta {
            observer_chunk,
            entered,
            stayed,
            exited,
        }
    }

    /// Total number of tracked entities.
    #[must_use]
    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }
}

/// Sentinel index for empty intrusive spatial-hash linked-list nodes.
const EMPTY_SLOT: u32 = u32::MAX;

/// Zero-allocation iterator over set bit indices in a 64-bit word slice.
#[derive(Clone, Debug)]
pub struct BitsetIndexIter<'a> {
    words: &'a [u64],
    word_idx: usize,
    current_word: u64,
}

impl<'a> BitsetIndexIter<'a> {
    #[inline]
    #[must_use]
    fn new(words: &'a [u64]) -> Self {
        let first = words.first().copied().unwrap_or(0);
        Self {
            words,
            word_idx: 0,
            current_word: first,
        }
    }
}

impl Iterator for BitsetIndexIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.current_word == 0 {
            self.word_idx += 1;
            if self.word_idx >= self.words.len() {
                return None;
            }
            self.current_word = self.words[self.word_idx];
        }
        let tz = self.current_word.trailing_zeros() as usize;
        // Clear lowest set bit (BLSR)
        self.current_word &= self.current_word - 1;
        Some(self.word_idx * 64 + tz)
    }
}

/// Borrowed zero-allocation visibility delta produced by [`BitsetSpatialInterest::update_observer`].
///
/// Backed by pre-allocated 64-bit word bitsets where:
/// - `entered = curr & !prev`
/// - `stayed  = curr & prev`
/// - `exited  = prev & !curr`
#[derive(Clone, Copy, Debug)]
pub struct BitsetVisibilityDelta<'a> {
    observer_chunk: ChunkCoord,
    curr_words: &'a [u64],
    entered_words: &'a [u64],
    stayed_words: &'a [u64],
    exited_words: &'a [u64],
}

impl<'a> BitsetVisibilityDelta<'a> {
    /// Discrete chunk coordinate of the observer.
    #[inline]
    #[must_use]
    pub const fn observer_chunk(&self) -> ChunkCoord {
        self.observer_chunk
    }

    /// Raw 64-bit word slice of currently visible entities (`entered | stayed`).
    #[inline]
    #[must_use]
    pub const fn visible_words(&self) -> &'a [u64] {
        self.curr_words
    }

    /// Raw 64-bit word slice of newly entered entities (`curr & !prev`).
    #[inline]
    #[must_use]
    pub const fn entered_words(&self) -> &'a [u64] {
        self.entered_words
    }

    /// Raw 64-bit word slice of entities remaining visible (`curr & prev`).
    #[inline]
    #[must_use]
    pub const fn stayed_words(&self) -> &'a [u64] {
        self.stayed_words
    }

    /// Raw 64-bit word slice of entities that left visibility (`prev & !curr`).
    #[inline]
    #[must_use]
    pub const fn exited_words(&self) -> &'a [u64] {
        self.exited_words
    }

    /// Zero-allocation iterator over entity indices currently visible.
    #[inline]
    #[must_use]
    pub fn visible_iter(&self) -> BitsetIndexIter<'a> {
        BitsetIndexIter::new(self.curr_words)
    }

    /// Zero-allocation iterator over entity indices that entered visibility this tick.
    #[inline]
    #[must_use]
    pub fn entered_iter(&self) -> BitsetIndexIter<'a> {
        BitsetIndexIter::new(self.entered_words)
    }

    /// Zero-allocation iterator over entity indices that stayed visible this tick.
    #[inline]
    #[must_use]
    pub fn stayed_iter(&self) -> BitsetIndexIter<'a> {
        BitsetIndexIter::new(self.stayed_words)
    }

    /// Zero-allocation iterator over entity indices that exited visibility this tick.
    #[inline]
    #[must_use]
    pub fn exited_iter(&self) -> BitsetIndexIter<'a> {
        BitsetIndexIter::new(self.exited_words)
    }

    /// Invokes `f` for every entity index that entered visibility this tick.
    #[inline]
    pub fn for_each_entered(&self, mut f: impl FnMut(usize)) {
        for idx in self.entered_iter() {
            f(idx);
        }
    }

    /// Invokes `f` for every entity index that stayed visible this tick.
    #[inline]
    pub fn for_each_stayed(&self, mut f: impl FnMut(usize)) {
        for idx in self.stayed_iter() {
            f(idx);
        }
    }

    /// Invokes `f` for every entity index that exited visibility this tick.
    #[inline]
    pub fn for_each_exited(&self, mut f: impl FnMut(usize)) {
        for idx in self.exited_iter() {
            f(idx);
        }
    }

    /// Count of newly entered entities (hardware `popcnt` across words).
    #[inline]
    #[must_use]
    pub fn entered_count(&self) -> usize {
        self.entered_words
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }

    /// Count of entities remaining visible.
    #[inline]
    #[must_use]
    pub fn stayed_count(&self) -> usize {
        self.stayed_words
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }

    /// Count of entities that exited visibility.
    #[inline]
    #[must_use]
    pub fn exited_count(&self) -> usize {
        self.exited_words
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }

    /// Returns true if entity `idx` newly entered visibility this tick.
    #[inline]
    #[must_use]
    pub fn is_entered(&self, idx: usize) -> bool {
        let w = idx >> 6;
        let b = idx & 63;
        w < self.entered_words.len() && ((self.entered_words[w] >> b) & 1) != 0
    }
}

/// Dense 64-bit bitset spatial interest engine with pre-allocated intrusive spatial-hash grid.
///
/// Designed for 1,000 Hz survival servers with 1,000+ concurrent players: all spatial buckets,
/// linked-list nodes, and per-observer visibility bitsets are pre-allocated at construction so
/// per-tick updates and visibility diffs execute with **zero heap allocations**.
#[derive(Clone, Debug)]
pub struct BitsetSpatialInterest {
    chunk_size: f32,
    inv_chunk_size: f32,
    view_distance_chunks: i32,
    max_view_distance_sq: Option<f32>,
    max_players: usize,
    max_entities: usize,
    word_count: usize,
    // Pre-allocated intrusive spatial hash grid
    table_mask: usize,
    cell_heads: Vec<u32>,
    entity_active: Vec<bool>,
    entity_pos: Vec<[f32; 3]>,
    entity_chunk: Vec<ChunkCoord>,
    entity_bucket: Vec<u32>,
    entity_prev: Vec<u32>,
    entity_next: Vec<u32>,
    active_entities: usize,
    // Pre-allocated flat 64-bit bitsets (max_players * word_count)
    prev_bits: Vec<u64>,
    // Shared scratch bitsets for zero-allocation per-observer delta computation
    curr_bits: Vec<u64>,
    entered_bits: Vec<u64>,
    stayed_bits: Vec<u64>,
    exited_bits: Vec<u64>,
}

impl BitsetSpatialInterest {
    /// Creates a new pre-allocated [`BitsetSpatialInterest`] supporting `max_players` observers
    /// and `max_entities` tracked entities.
    #[must_use]
    pub fn new(
        max_players: usize,
        max_entities: usize,
        chunk_size: f32,
        view_distance_chunks: i32,
    ) -> Self {
        let safe_chunk = if chunk_size.is_finite() && chunk_size > 0.0 {
            chunk_size
        } else {
            32.0
        };
        let players = max_players.max(1);
        let entities = max_entities.max(1);
        let word_count = entities.div_ceil(64);
        let table_size = (entities * 2).max(256).next_power_of_two();

        Self {
            chunk_size: safe_chunk,
            inv_chunk_size: 1.0 / safe_chunk,
            view_distance_chunks: view_distance_chunks.max(0),
            max_view_distance_sq: None,
            max_players: players,
            max_entities: entities,
            word_count,
            table_mask: table_size - 1,
            cell_heads: vec![EMPTY_SLOT; table_size],
            entity_active: vec![false; entities],
            entity_pos: vec![[0.0; 3]; entities],
            entity_chunk: vec![ChunkCoord { x: 0, y: 0, z: 0 }; entities],
            entity_bucket: vec![EMPTY_SLOT; entities],
            entity_prev: vec![EMPTY_SLOT; entities],
            entity_next: vec![EMPTY_SLOT; entities],
            active_entities: 0,
            prev_bits: vec![0u64; players * word_count],
            curr_bits: vec![0u64; word_count],
            entered_bits: vec![0u64; word_count],
            stayed_bits: vec![0u64; word_count],
            exited_bits: vec![0u64; word_count],
        }
    }

    /// Optionally enforces an additional Euclidean view-distance radius in meters.
    #[must_use]
    pub fn with_max_view_distance(mut self, radius_meters: f32) -> Self {
        if radius_meters.is_finite() && radius_meters > 0.0 {
            self.max_view_distance_sq = Some(radius_meters * radius_meters);
        }
        self
    }

    /// Maps a world-space position to its discrete [`ChunkCoord`].
    #[inline]
    #[must_use]
    pub fn world_to_chunk(&self, pos: [f32; 3]) -> ChunkCoord {
        ChunkCoord {
            x: (pos[0] * self.inv_chunk_size).floor() as i32,
            y: (pos[1] * self.inv_chunk_size).floor() as i32,
            z: (pos[2] * self.inv_chunk_size).floor() as i32,
        }
    }

    /// Configured chunk size in meters.
    #[inline]
    #[must_use]
    pub const fn chunk_size(&self) -> f32 {
        self.chunk_size
    }

    /// Maximum supported entity indices.
    #[inline]
    #[must_use]
    pub const fn max_entities(&self) -> usize {
        self.max_entities
    }

    /// Maximum supported observer player slots.
    #[inline]
    #[must_use]
    pub const fn max_players(&self) -> usize {
        self.max_players
    }

    /// Number of 64-bit words per observer bitset.
    #[inline]
    #[must_use]
    pub const fn word_count(&self) -> usize {
        self.word_count
    }

    /// Current number of active entities in the spatial grid.
    #[inline]
    #[must_use]
    pub const fn active_entity_count(&self) -> usize {
        self.active_entities
    }

    #[inline]
    fn hash_chunk(&self, c: ChunkCoord) -> usize {
        let h = (c.x.wrapping_mul(73_856_093)
            ^ c.y.wrapping_mul(19_349_663)
            ^ c.z.wrapping_mul(83_492_791)) as usize;
        h & self.table_mask
    }

    #[inline]
    fn unlink_entity(&mut self, entity_idx: usize) {
        let bucket = self.entity_bucket[entity_idx];
        if bucket == EMPTY_SLOT {
            return;
        }
        let prev = self.entity_prev[entity_idx];
        let next = self.entity_next[entity_idx];
        if prev != EMPTY_SLOT {
            self.entity_next[prev as usize] = next;
        } else {
            self.cell_heads[bucket as usize] = next;
        }
        if next != EMPTY_SLOT {
            self.entity_prev[next as usize] = prev;
        }
        self.entity_bucket[entity_idx] = EMPTY_SLOT;
        self.entity_prev[entity_idx] = EMPTY_SLOT;
        self.entity_next[entity_idx] = EMPTY_SLOT;
    }

    #[inline]
    fn link_entity(&mut self, entity_idx: usize, bucket: usize) {
        let head = self.cell_heads[bucket];
        self.entity_bucket[entity_idx] = bucket as u32;
        self.entity_prev[entity_idx] = EMPTY_SLOT;
        self.entity_next[entity_idx] = head;
        if head != EMPTY_SLOT {
            self.entity_prev[head as usize] = entity_idx as u32;
        }
        self.cell_heads[bucket] = entity_idx as u32;
    }

    /// Inserts or updates an entity's world position in O(1) with zero heap allocations.
    /// Returns `false` if `entity_idx >= max_entities` or `pos` contains non-finite floats.
    pub fn update_entity(&mut self, entity_idx: usize, pos: [f32; 3]) -> bool {
        if entity_idx >= self.max_entities || !pos.iter().all(|c| c.is_finite()) {
            return false;
        }
        let new_chunk = self.world_to_chunk(pos);
        let new_bucket = self.hash_chunk(new_chunk);

        self.entity_pos[entity_idx] = pos;
        if self.entity_active[entity_idx] {
            if self.entity_chunk[entity_idx] != new_chunk {
                self.entity_chunk[entity_idx] = new_chunk;
                if self.entity_bucket[entity_idx] as usize != new_bucket {
                    self.unlink_entity(entity_idx);
                    self.link_entity(entity_idx, new_bucket);
                }
            }
        } else {
            self.entity_active[entity_idx] = true;
            self.entity_chunk[entity_idx] = new_chunk;
            self.link_entity(entity_idx, new_bucket);
            self.active_entities += 1;
        }
        true
    }

    /// Removes an entity from the spatial grid in O(1) with zero heap allocations.
    pub fn remove_entity(&mut self, entity_idx: usize) -> bool {
        if entity_idx >= self.max_entities || !self.entity_active[entity_idx] {
            return false;
        }
        self.unlink_entity(entity_idx);
        self.entity_active[entity_idx] = false;
        self.active_entities = self.active_entities.saturating_sub(1);
        true
    }

    /// Clears a disconnected observer's previous-visibility bitset.
    pub fn clear_observer(&mut self, player_idx: usize) {
        if player_idx >= self.max_players {
            return;
        }
        let base = player_idx * self.word_count;
        self.prev_bits[base..base + self.word_count].fill(0);
    }

    /// Computes `entered = curr & !prev`, `stayed = curr & prev`, `exited = prev & !curr`
    /// using pure 64-bit word bitwise operations with zero heap allocations, updating the
    /// observer's stored visibility bitset in place.
    pub fn update_observer(
        &mut self,
        player_idx: usize,
        observer_pos: [f32; 3],
    ) -> BitsetVisibilityDelta<'_> {
        self.curr_bits.fill(0);

        let observer_chunk = if observer_pos.iter().all(|c| c.is_finite()) {
            let center = self.world_to_chunk(observer_pos);
            let r = self.view_distance_chunks;
            let max_sq = self.max_view_distance_sq;

            for dx in -r..=r {
                let Some(cx) = center.x.checked_add(dx) else {
                    continue;
                };
                for dy in -r..=r {
                    let Some(cy) = center.y.checked_add(dy) else {
                        continue;
                    };
                    for dz in -r..=r {
                        let Some(cz) = center.z.checked_add(dz) else {
                            continue;
                        };
                        let coord = ChunkCoord {
                            x: cx,
                            y: cy,
                            z: cz,
                        };
                        let bucket = self.hash_chunk(coord);
                        let mut cur = self.cell_heads[bucket];
                        while cur != EMPTY_SLOT {
                            let idx = cur as usize;
                            if self.entity_chunk[idx] == coord {
                                let in_range = if let Some(limit_sq) = max_sq {
                                    let p = self.entity_pos[idx];
                                    let rx = p[0] - observer_pos[0];
                                    let ry = p[1] - observer_pos[1];
                                    let rz = p[2] - observer_pos[2];
                                    rx * rx + ry * ry + rz * rz <= limit_sq
                                } else {
                                    true
                                };
                                if in_range {
                                    self.curr_bits[idx >> 6] |= 1u64 << (idx & 63);
                                }
                            }
                            cur = self.entity_next[idx];
                        }
                    }
                }
            }
            center
        } else {
            ChunkCoord { x: 0, y: 0, z: 0 }
        };

        if player_idx < self.max_players {
            let base = player_idx * self.word_count;
            for w in 0..self.word_count {
                let curr = self.curr_bits[w];
                let prev = self.prev_bits[base + w];
                self.entered_bits[w] = curr & !prev;
                self.stayed_bits[w] = curr & prev;
                self.exited_bits[w] = prev & !curr;
                self.prev_bits[base + w] = curr;
            }
        } else {
            self.entered_bits.fill(0);
            self.stayed_bits.fill(0);
            self.exited_bits.fill(0);
        }

        BitsetVisibilityDelta {
            observer_chunk,
            curr_words: &self.curr_bits,
            entered_words: &self.entered_bits,
            stayed_words: &self.stayed_bits,
            exited_words: &self.exited_bits,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invite_codes_are_deterministic_six_chars_from_unambiguous_alphabet() {
        let c1 = InviteRelayDirectory::generate_invite_code("host_alpha", 42, 0);
        let c2 = InviteRelayDirectory::generate_invite_code("host_alpha", 42, 0);
        let c3 = InviteRelayDirectory::generate_invite_code("host_alpha", 42, 1);

        assert_eq!(c1, c2);
        assert_ne!(c1, c3);
        assert_eq!(c1.len(), INVITE_CODE_LEN);
        assert!(c1.bytes().all(|b| INVITE_ALPHABET.contains(&b)));
        assert!(!c1.contains(['0', 'O', '1', 'I']));
    }

    #[test]
    fn invite_relay_directory_lifecycle_join_leave_relay_and_expiry() {
        let mut dir = InviteRelayDirectory::new("wss://relay.foreplay.local:443", 30_000);

        let session = dir
            .create_session("skater_host", 99, 3, 1_000)
            .expect("create session");
        let code = session.invite_code.clone();
        assert_eq!(code.len(), 6);
        assert_eq!(session.members.len(), 1);
        assert_eq!(session.expires_at_ms, 31_000);

        // Case-insensitive join
        let lower = code.to_ascii_lowercase();
        dir.join_session(&lower, 1, 2_000).expect("peer 1 joins");
        dir.join_session(&code, 2, 2_500).expect("peer 2 joins");

        // 4th peer rejected (session full)
        assert!(matches!(
            dir.join_session(&code, 3, 3_000),
            Err(RelayError::SessionFull { max_players: 3, .. })
        ));

        // Relay broadcast delivers to the other 2 peers without port forwarding
        let delivered = dir
            .relay_broadcast(&code, 0, b"FPRF_PING", 4_000)
            .expect("relay broadcast");
        assert_eq!(delivered, 2);
        let envelopes = dir.drain_outbox();
        assert_eq!(envelopes.len(), 2);
        assert_eq!(envelopes[0].to_peer, 1);
        assert_eq!(envelopes[1].to_peer, 2);

        // Heartbeat extends TTL
        let new_exp = dir.touch_heartbeat(&code, 20_000).expect("heartbeat");
        assert_eq!(new_exp, 50_000);

        // Leave peers 1 and 2 -> session still open with host
        assert!(!dir.leave_session(&code, 1).expect("leave 1"));
        assert!(!dir.leave_session(&code, 2).expect("leave 2"));

        // After expiry, join fails and prune_expired removes it
        assert!(matches!(
            dir.join_session(&code, 4, 50_000),
            Err(RelayError::SessionExpired(_))
        ));
        let pruned = dir.prune_expired(50_000);
        assert_eq!(pruned, vec![code]);
        assert_eq!(dir.active_session_count(), 0);
    }

    #[test]
    fn spatial_interest_filter_computes_entered_stayed_exited_deltas() {
        let mut filter = SpatialInterestFilter::new(10.0, 1).with_max_view_distance(15.0);

        let e_near = NodeId::new(1, 1).unwrap();
        let e_mid = NodeId::new(2, 1).unwrap();
        let e_far = NodeId::new(3, 1).unwrap();

        assert!(filter.update_entity(e_near, [2.0, 0.0, 2.0]));
        assert!(filter.update_entity(e_mid, [12.0, 0.0, 0.0]));
        assert!(filter.update_entity(e_far, [40.0, 0.0, 0.0]));
        // Reject NaN safely
        assert!(!filter.update_entity(e_far, [f32::NAN, 0.0, 0.0]));

        // Peer 0 starts at origin -> sees e_near (dist ~2.8) and e_mid (dist 12), not e_far (dist 40)
        let d1 = filter.compute_visibility_delta(0, [0.0, 0.0, 0.0]);
        assert_eq!(d1.entered, vec![e_near, e_mid]);
        assert!(d1.stayed.is_empty());
        assert!(d1.exited.is_empty());

        // Move e_mid out of range, move e_far into range
        filter.update_entity(e_mid, [50.0, 0.0, 0.0]);
        filter.update_entity(e_far, [5.0, 0.0, 0.0]);

        let d2 = filter.compute_visibility_delta(0, [0.0, 0.0, 0.0]);
        assert_eq!(d2.entered, vec![e_far]);
        assert_eq!(d2.stayed, vec![e_near]);
        assert_eq!(d2.exited, vec![e_mid]);

        // Despawning e_near causes it to appear in exited on next delta
        assert!(filter.remove_entity(e_near));
        let d3 = filter.compute_visibility_delta(0, [0.0, 0.0, 0.0]);
        assert!(d3.entered.is_empty());
        assert_eq!(d3.stayed, vec![e_far]);
        assert_eq!(d3.exited, vec![e_near]);
    }

    #[test]
    fn bitset_spatial_interest_entered_stayed_exited_across_64bit_words() {
        let mut grid = BitsetSpatialInterest::new(16, 256, 10.0, 1).with_max_view_distance(15.0);
        assert_eq!(grid.word_count(), 4);

        // Place entities spanning word boundaries (bits 0, 63, 64, 199)
        assert!(grid.update_entity(0, [1.0, 0.0, 1.0]));
        assert!(grid.update_entity(63, [12.0, 0.0, 0.0]));
        assert!(grid.update_entity(64, [45.0, 0.0, 0.0]));
        assert!(grid.update_entity(199, [-4.0, 0.0, 3.0]));
        assert_eq!(grid.active_entity_count(), 4);

        // Reject NaN and out-of-bounds entity indices safely
        assert!(!grid.update_entity(64, [f32::NAN, 0.0, 0.0]));
        assert!(!grid.update_entity(256, [0.0, 0.0, 0.0]));

        // Tick 1: observer 0 at origin sees 0, 63, 199 (not 64)
        {
            let d1 = grid.update_observer(0, [0.0, 0.0, 0.0]);
            assert_eq!(d1.observer_chunk(), ChunkCoord { x: 0, y: 0, z: 0 });
            let entered: Vec<usize> = d1.entered_iter().collect();
            let stayed: Vec<usize> = d1.stayed_iter().collect();
            let exited: Vec<usize> = d1.exited_iter().collect();
            assert_eq!(entered, vec![0, 63, 199]);
            assert!(stayed.is_empty());
            assert!(exited.is_empty());
            assert_eq!(d1.entered_count(), 3);
            assert!(d1.is_entered(63));
            assert!(!d1.is_entered(64));
        }

        // Move 63 out of range, move 64 into range
        assert!(grid.update_entity(63, [60.0, 0.0, 0.0]));
        assert!(grid.update_entity(64, [3.0, 0.0, -2.0]));

        // Tick 2: 64 entered, {0, 199} stayed, 63 exited
        {
            let d2 = grid.update_observer(0, [0.0, 0.0, 0.0]);
            let entered: Vec<usize> = d2.entered_iter().collect();
            let stayed: Vec<usize> = d2.stayed_iter().collect();
            let exited: Vec<usize> = d2.exited_iter().collect();
            assert_eq!(entered, vec![64]);
            assert_eq!(stayed, vec![0, 199]);
            assert_eq!(exited, vec![63]);
            assert_eq!(d2.entered_count(), 1);
            assert_eq!(d2.stayed_count(), 2);
            assert_eq!(d2.exited_count(), 1);
        }

        // Remove entity 199 -> appears in exited on Tick 3
        assert!(grid.remove_entity(199));
        assert_eq!(grid.active_entity_count(), 3);
        {
            let d3 = grid.update_observer(0, [0.0, 0.0, 0.0]);
            let mut exited = Vec::new();
            d3.for_each_exited(|idx| exited.push(idx));
            assert_eq!(exited, vec![199]);
            assert_eq!(d3.stayed_iter().collect::<Vec<_>>(), vec![0, 64]);
            assert_eq!(d3.entered_count(), 0);
        }

        // Clearing observer resets prev_bits so next update sees all visible as entered again
        grid.clear_observer(0);
        let d4 = grid.update_observer(0, [0.0, 0.0, 0.0]);
        assert_eq!(d4.entered_iter().collect::<Vec<_>>(), vec![0, 64]);
        assert_eq!(d4.stayed_count(), 0);
        assert_eq!(d4.exited_count(), 0);
    }

    #[test]
    fn spatial_interest_handles_extreme_world_coords_without_chunk_overflow() {
        let mut filter = SpatialInterestFilter::new(1.0, 2);
        let e = NodeId::new(1, 1).unwrap();
        assert!(filter.update_entity(e, [1e20, -1e20, 1e20]));
        let visible = filter.visible_entities([1e20, -1e20, 1e20]);
        assert!(visible.contains(&e));

        let mut bitset = BitsetSpatialInterest::new(2, 8, 1.0, 2);
        assert!(bitset.update_entity(0, [1e20, -1e20, 1e20]));
        let delta = bitset.update_observer(0, [1e20, -1e20, 1e20]);
        assert_eq!(delta.entered_iter().collect::<Vec<_>>(), vec![0]);
    }
}
