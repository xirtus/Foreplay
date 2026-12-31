// SPDX-License-Identifier: MPL-2.0
//! Real `foreplay-net` 2–4P drop-in co-op UDP session, `CompactReplayFrame` movement/combat
//! streaming, `InviteRelayDirectory` invite-code matchmaking, and networked
//! `CoopDialogueVoteConfig` resolution.

use std::net::SocketAddr;
use std::time::{Duration, Instant};

use foreplay_ir::NodeId;
use foreplay_net::{
    CompactReplayFrame, InviteRelayDirectory, RelayError, ReplayNetError, RpcTransferMode,
    SERVER_PEER_ID, TARGET_PEER_BROADCAST, UdpConnectionStatus, UdpMultiplayerPeer, UdpPeerRole,
    UdpTransportConfig, UdpTransportError,
};
use foreplay_rpg::kotor_immersive::{
    CinematicDlgSession, KotorImmersiveError,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::vibe::build_waldaria_sasquatch_dialogue;

/// Transport channel for low-latency movement & combat `CompactReplayFrame` updates.
pub const COOP_CHANNEL_REPLAY_FRAMES: u8 = 0;

/// Transport channel for reliable KOTOR co-op dialogue votes & TekkaJem action broadcasts.
pub const COOP_CHANNEL_DIALOGUE_VOTES: u8 = 1;

/// Default maximum players supported by Starlight drop-in co-op (2–4P).
pub const STARLIGHT_MAX_COOP_PLAYERS: usize = 4;

/// Summary receipt returned by a live 2-peer loopback co-op verification session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoopSessionReceipt {
    pub invite_code: String,
    pub peers_connected: usize,
    pub frames_synced: usize,
    pub dialogue_votes_resolved: usize,
    pub winning_choice_index: usize,
}

/// Typed errors for Starlight `foreplay-net` co-op networking.
#[derive(Debug, Error)]
pub enum CoopNetError {
    #[error(transparent)]
    Udp(#[from] UdpTransportError),
    #[error(transparent)]
    Relay(#[from] RelayError),
    #[error(transparent)]
    ReplayWire(#[from] ReplayNetError),
    #[error(transparent)]
    Dialogue(#[from] KotorImmersiveError),
    #[error("wire control message serialization failed: {0}")]
    WireCodec(String),
    #[error("co-op UDP handshake did not complete within {0:?}")]
    HandshakeTimeout(Duration),
    #[error("expected max_players in 2..=4, got {0}")]
    InvalidPlayerCap(usize),
}

/// Reliable wire control packets exchanged over [`COOP_CHANNEL_DIALOGUE_VOTES`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoopControlPacket {
    CastDialogueVote {
        player_id: String,
        reply_id: String,
        choice_index: usize,
    },
    DialogueVoteResolved {
        winning_reply_id: String,
        winning_choice_index: usize,
    },
    TekkaActionEvent {
        player_id: String,
        action_name: String,
    },
}

/// Live `foreplay-net` 2–4P drop-in co-op session backed by real [`UdpMultiplayerPeer`]
/// sockets and [`InviteRelayDirectory`] invite codes.
#[derive(Debug)]
pub struct StarlightCoopSession {
    peer: UdpMultiplayerPeer,
    invite_code: String,
    local_player_id: String,
    max_players: usize,
    received_frames: Vec<CompactReplayFrame>,
    received_controls: Vec<CoopControlPacket>,
}

impl StarlightCoopSession {
    /// Creates a new co-op host session, registers a deterministic 6-char invite code in `relay`,
    /// and binds a non-blocking [`UdpMultiplayerPeer`] server socket at `bind_addr`.
    pub fn create_host(
        relay: &mut InviteRelayDirectory,
        host_player_id: impl Into<String>,
        salt: u64,
        max_players: usize,
        bind_addr: SocketAddr,
        now_ms: u64,
    ) -> Result<Self, CoopNetError> {
        if !(2..=STARLIGHT_MAX_COOP_PLAYERS).contains(&max_players) {
            return Err(CoopNetError::InvalidPlayerCap(max_players));
        }
        let host_player_id = host_player_id.into();
        let relay_session =
            relay.create_session(host_player_id.clone(), salt, max_players, now_ms)?;

        let mut cfg = UdpTransportConfig::default();
        cfg.max_clients = max_players - 1;
        let peer = UdpMultiplayerPeer::create_server(bind_addr, cfg)?;

        Ok(Self {
            peer,
            invite_code: relay_session.invite_code,
            local_player_id: host_player_id,
            max_players,
            received_frames: Vec::new(),
            received_controls: Vec::new(),
        })
    }

    /// Joins an active invite code in `relay` and connects a non-blocking [`UdpMultiplayerPeer`]
    /// client socket to `host_addr`.
    pub fn join_client(
        relay: &mut InviteRelayDirectory,
        invite_code: &str,
        peer_slot: u8,
        player_id: impl Into<String>,
        host_addr: SocketAddr,
        now_ms: u64,
    ) -> Result<Self, CoopNetError> {
        let joined = relay.join_session(invite_code, peer_slot, now_ms)?;
        let canonical_code = joined.invite_code.clone();
        let max_players = joined.max_players;
        let bind_addr: SocketAddr = "127.0.0.1:0"
            .parse()
            .expect("valid localhost ephemeral bind addr");
        let peer = UdpMultiplayerPeer::create_client(
            bind_addr,
            host_addr,
            UdpTransportConfig::default(),
        )?;

        Ok(Self {
            peer,
            invite_code: canonical_code,
            local_player_id: player_id.into(),
            max_players,
            received_frames: Vec::new(),
            received_controls: Vec::new(),
        })
    }

    #[must_use]
    pub fn invite_code(&self) -> &str {
        &self.invite_code
    }

    #[must_use]
    pub fn local_player_id(&self) -> &str {
        &self.local_player_id
    }

    #[must_use]
    pub const fn max_players(&self) -> usize {
        self.max_players
    }

    #[must_use]
    pub const fn role(&self) -> UdpPeerRole {
        self.peer.role()
    }

    pub fn local_addr(&self) -> Result<SocketAddr, CoopNetError> {
        Ok(self.peer.local_addr()?)
    }

    #[must_use]
    pub fn connection_status(&self) -> UdpConnectionStatus {
        self.peer.connection_status()
    }

    #[must_use]
    pub fn connected_remote_peers(&self) -> Vec<i32> {
        self.peer.connected_peers()
    }

    /// Total active players in this session including the local peer.
    #[must_use]
    pub fn total_connected_players(&self) -> usize {
        if self.connection_status() == UdpConnectionStatus::Connected {
            1 + self.peer.connected_peers().len()
        } else {
            0
        }
    }

    /// Sends a [`CompactReplayFrame`] movement/combat snapshot to all remote peers (or to Host).
    pub fn send_replay_frame(&mut self, frame: &CompactReplayFrame) -> Result<usize, CoopNetError> {
        let wire = frame.encode_bytes();
        let target = match self.peer.role() {
            UdpPeerRole::Server => TARGET_PEER_BROADCAST,
            UdpPeerRole::Client => SERVER_PEER_ID,
        };
        Ok(self.peer.send_packet(
            target,
            COOP_CHANNEL_REPLAY_FRAMES,
            RpcTransferMode::UnreliableOrdered,
            &wire,
        )?)
    }

    /// Sends a reliable co-op control packet (dialogue vote or TekkaJem action event).
    pub fn send_control(&mut self, packet: &CoopControlPacket) -> Result<usize, CoopNetError> {
        let wire = serde_json::to_vec(packet)
            .map_err(|e| CoopNetError::WireCodec(e.to_string()))?;
        let target = match self.peer.role() {
            UdpPeerRole::Server => TARGET_PEER_BROADCAST,
            UdpPeerRole::Client => SERVER_PEER_ID,
        };
        Ok(self.peer.send_packet(
            target,
            COOP_CHANNEL_DIALOGUE_VOTES,
            RpcTransferMode::Reliable,
            &wire,
        )?)
    }

    /// Polls the underlying non-blocking UDP socket and decodes inbound replay frames & control events.
    pub fn poll(&mut self) -> Result<usize, CoopNetError> {
        let summary = self.peer.poll()?;
        let _events = self.peer.drain_events();
        let packets = self.peer.drain_inbound_packets();
        for pkt in packets {
            match pkt.channel {
                COOP_CHANNEL_REPLAY_FRAMES => {
                    let frame = CompactReplayFrame::decode_bytes(&pkt.payload)?;
                    self.received_frames.push(frame);
                }
                COOP_CHANNEL_DIALOGUE_VOTES => {
                    let ctrl: CoopControlPacket = serde_json::from_slice(&pkt.payload)
                        .map_err(|e| CoopNetError::WireCodec(e.to_string()))?;
                    self.received_controls.push(ctrl);
                }
                _ => {}
            }
        }
        Ok(summary.messages_delivered)
    }

    #[must_use]
    pub fn received_frames(&self) -> &[CompactReplayFrame] {
        &self.received_frames
    }

    #[must_use]
    pub fn received_controls(&self) -> &[CoopControlPacket] {
        &self.received_controls
    }

    pub fn close(&mut self) -> Result<(), CoopNetError> {
        Ok(self.peer.close()?)
    }
}

/// Pumps two [`StarlightCoopSession`] endpoints until both report [`UdpConnectionStatus::Connected`]
/// and the host observes the connected client peer.
fn complete_loopback_handshake(
    host: &mut StarlightCoopSession,
    client: &mut StarlightCoopSession,
    timeout: Duration,
) -> Result<(), CoopNetError> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        host.poll()?;
        client.poll()?;
        if host.connection_status() == UdpConnectionStatus::Connected
            && client.connection_status() == UdpConnectionStatus::Connected
            && !host.connected_remote_peers().is_empty()
        {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    Err(CoopNetError::HandshakeTimeout(timeout))
}

/// Runs a live 2-peer UDP localhost loopback co-op verification session:
/// 1. Generates a real 6-character invite code via [`InviteRelayDirectory`].
/// 2. Connects P1 (Host) and P2 (Client) over real non-blocking localhost UDP sockets.
/// 3. Exchanges real binary [`CompactReplayFrame`] movement/combat packets bidirectionally.
/// 4. Resolves a live KOTOR [`CinematicDlgSession`] (`CoopDialogueVoteConfig`) vote across
///    both peers over reliable UDP and broadcasts the winning reply back to P2.
pub fn run_loopback_coop_session_verified() -> Result<CoopSessionReceipt, CoopNetError> {
    let mut relay = InviteRelayDirectory::new("udp://127.0.0.1", 60_000);
    let bind_addr: SocketAddr = "127.0.0.1:0"
        .parse()
        .expect("valid localhost ephemeral bind addr");

    let mut host = StarlightCoopSession::create_host(
        &mut relay,
        "player1",
        0x57A2_C009,
        STARLIGHT_MAX_COOP_PLAYERS,
        bind_addr,
        1_000,
    )?;
    let invite_code = host.invite_code().to_string();
    let host_addr = host.local_addr()?;

    let mut client = StarlightCoopSession::join_client(
        &mut relay,
        &invite_code,
        1,
        "player2",
        host_addr,
        1_050,
    )?;

    complete_loopback_handshake(&mut host, &mut client, Duration::from_secs(2))?;

    // Exchange 6 bidirectional CompactReplayFrame movement/combat frames over real UDP!
    let p1_entity = NodeId::new(101, 1).expect("non-zero NodeId generation");
    let p2_entity = NodeId::new(202, 1).expect("non-zero NodeId generation");

    for tick in 1..=6_u64 {
        let p1_frame = CompactReplayFrame {
            tick,
            entity: p1_entity,
            position: [tick as f32 * 0.8, 0.0, -14.0 + tick as f32 * 0.25],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [4.8, 0.0, 1.5],
        };
        let p2_frame = CompactReplayFrame {
            tick,
            entity: p2_entity,
            position: [-(tick as f32) * 0.7, 0.0, -12.0 + tick as f32 * 0.30],
            rotation_quat: [0.0, 0.70710677, 0.0, 0.70710677],
            linear_velocity: [-4.2, 0.0, 1.8],
        };
        host.send_replay_frame(&p1_frame)?;
        client.send_replay_frame(&p2_frame)?;
        std::thread::sleep(Duration::from_millis(2));
        host.poll()?;
        client.poll()?;
    }

    // Wait briefly for any trailing loopback datagrams.
    let drain_deadline = Instant::now() + Duration::from_millis(300);
    while Instant::now() < drain_deadline
        && (host.received_frames().len() < 6 || client.received_frames().len() < 6)
    {
        host.poll()?;
        client.poll()?;
        std::thread::sleep(Duration::from_millis(2));
    }

    // Live networked KOTOR CoopDialogueVoteConfig vote on Waldaria Sasquatch Canopy dialogue!
    let mut dlg: CinematicDlgSession = build_waldaria_sasquatch_dialogue()?;
    let mut party_ranks = std::collections::BTreeMap::new();
    party_ranks.insert(foreplay_rpg::kotor_immersive::KotorSkill::Persuade, 12);
    party_ranks.insert(foreplay_rpg::kotor_immersive::KotorSkill::Repair, 15);

    // P2 sends their dialogue vote over reliable UDP channel 1 to Host.
    client.send_control(&CoopControlPacket::CastDialogueVote {
        player_id: "player2".to_string(),
        reply_id: "good_vibe_calm".to_string(),
        choice_index: 0,
    })?;

    // Pump until Host receives P2's reliable vote packet.
    let vote_deadline = Instant::now() + Duration::from_millis(500);
    let mut remote_vote: Option<(String, String, usize)> = None;
    while Instant::now() < vote_deadline && remote_vote.is_none() {
        host.poll()?;
        client.poll()?;
        for ctrl in host.received_controls() {
            if let CoopControlPacket::CastDialogueVote {
                player_id,
                reply_id,
                choice_index,
            } = ctrl
            {
                remote_vote = Some((player_id.clone(), reply_id.clone(), *choice_index));
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let (p2_id, p2_reply, p2_idx) =
        remote_vote.ok_or_else(|| CoopNetError::WireCodec("P2 dialogue vote not delivered".into()))?;

    // Host casts P1's local vote + P2's networked vote into CinematicDlgSession & resolves!
    dlg.cast_vote("player1", "good_vibe_calm", &party_ranks)?;
    dlg.cast_vote(&p2_id, &p2_reply, &party_ranks)?;
    let tally = dlg
        .resolve_votes(false)?
        .ok_or_else(|| CoopNetError::WireCodec("dialogue vote failed to resolve".into()))?;

    let winning_choice_index = if tally.winning_reply_id == p2_reply {
        p2_idx
    } else {
        0
    };

    // Host broadcasts the winning dialogue resolution back to P2 over reliable UDP!
    host.send_control(&CoopControlPacket::DialogueVoteResolved {
        winning_reply_id: tally.winning_reply_id.clone(),
        winning_choice_index,
    })?;

    let confirm_deadline = Instant::now() + Duration::from_millis(500);
    let mut client_confirmed = false;
    while Instant::now() < confirm_deadline && !client_confirmed {
        host.poll()?;
        client.poll()?;
        client_confirmed = client.received_controls().iter().any(|c| {
            matches!(
                c,
                CoopControlPacket::DialogueVoteResolved {
                    winning_reply_id,
                    ..
                } if winning_reply_id == &tally.winning_reply_id
            )
        });
        std::thread::sleep(Duration::from_millis(2));
    }
    if !client_confirmed {
        return Err(CoopNetError::WireCodec(
            "P2 did not receive DialogueVoteResolved confirmation".into(),
        ));
    }

    let frames_synced = host.received_frames().len() + client.received_frames().len();
    let peers_connected = host.total_connected_players();

    let _ = client.close();
    let _ = host.close();

    Ok(CoopSessionReceipt {
        invite_code,
        peers_connected,
        frames_synced,
        dialogue_votes_resolved: 1,
        winning_choice_index,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_net::INVITE_CODE_LEN;

    #[test]
    fn live_udp_loopback_coop_session_syncs_replay_frames_and_resolves_dialogue_vote() {
        let receipt = run_loopback_coop_session_verified().expect("loopback co-op must succeed");
        assert_eq!(receipt.invite_code.len(), INVITE_CODE_LEN);
        assert_eq!(receipt.peers_connected, 2);
        assert!(
            receipt.frames_synced >= 12,
            "expected >= 12 synced CompactReplayFrames across both peers, got {}",
            receipt.frames_synced
        );
        assert_eq!(receipt.dialogue_votes_resolved, 1);
        assert_eq!(receipt.winning_choice_index, 0);
        eprintln!(
            "COOP_LOOPBACK_RECEIPT | invite_code={} peers_connected={} frames_synced={} dialogue_votes_resolved={} winning_choice_index={}",
            receipt.invite_code,
            receipt.peers_connected,
            receipt.frames_synced,
            receipt.dialogue_votes_resolved,
            receipt.winning_choice_index
        );
    }

    #[test]
    fn invite_relay_enforces_2_to_4_player_drop_in_cap_and_leader_tiebreak_vote() {
        let mut relay = InviteRelayDirectory::new("udp://127.0.0.1", 60_000);
        let bind_addr: SocketAddr = "127.0.0.1:0".parse().unwrap();

        // Reject invalid player caps (< 2 or > 4).
        assert!(matches!(
            StarlightCoopSession::create_host(&mut relay, "p1", 1, 1, bind_addr, 100),
            Err(CoopNetError::InvalidPlayerCap(1))
        ));
        assert!(matches!(
            StarlightCoopSession::create_host(&mut relay, "p1", 1, 5, bind_addr, 100),
            Err(CoopNetError::InvalidPlayerCap(5))
        ));

        let mut host = StarlightCoopSession::create_host(&mut relay, "player1", 42, 4, bind_addr, 100)
            .unwrap();
        let code = host.invite_code().to_string();
        let host_addr = host.local_addr().unwrap();

        // Join P2, P3, P4 up to max 4P.
        let mut p2 = StarlightCoopSession::join_client(&mut relay, &code, 1, "player2", host_addr, 110)
            .unwrap();
        assert!(relay.join_session(&code, 2, 120).is_ok());
        assert!(relay.join_session(&code, 3, 130).is_ok());
        // 5th player rejected with SessionFull!
        assert!(matches!(
            relay.join_session(&code, 4, 140),
            Err(RelayError::SessionFull { max_players: 4, .. })
        ));

        // Verify LeaderWins tie-break vote over live UDP when P1 and P2 disagree.
        complete_loopback_handshake(&mut host, &mut p2, Duration::from_secs(2)).unwrap();
        p2.send_control(&CoopControlPacket::CastDialogueVote {
            player_id: "player2".to_string(),
            reply_id: "bad_vibe_force".to_string(),
            choice_index: 2,
        })
        .unwrap();

        let deadline = Instant::now() + Duration::from_millis(400);
        while Instant::now() < deadline && host.received_controls().is_empty() {
            host.poll().unwrap();
            p2.poll().unwrap();
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(host.received_controls().len(), 1);

        let mut dlg = build_waldaria_sasquatch_dialogue().unwrap();
        let mut ranks = std::collections::BTreeMap::new();
        ranks.insert(foreplay_rpg::kotor_immersive::KotorSkill::Persuade, 12);
        dlg.cast_vote("player1", "good_vibe_calm", &ranks).unwrap();
        dlg.cast_vote("player2", "bad_vibe_force", &ranks).unwrap();
        let tally = dlg.resolve_votes(false).unwrap().unwrap();
        // Leader (player1) wins 1-1 tie cleanly!
        assert_eq!(tally.winning_reply_id, "good_vibe_calm");

        let _ = p2.close();
        let _ = host.close();
    }
}
