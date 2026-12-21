//! Bounded loopback transport for editing Rainline's live reach.

pub use foreplay_ir::rainline_bank::{RainlineBankPin, RainlineBankRecipe, RainlineBankSculpt};
use foreplay_ir::rainline_bank::{metre_json, validate_bank_position};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};

pub const RAINLINE_AUTHORING_DEFAULT_ADDR: &str = "127.0.0.1:49731";
const VERSION: u8 = 1;
const MAX_FRAME_BYTES: usize = 512;
const MAX_PEERS: usize = 4;
const PEER_TIMEOUT: Duration = Duration::from_secs(10);
pub const RAINLINE_CAVE_PORTAL_PAGE_SIZE: usize = 2;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RainlineCavePortalId {
    pub source: u32,
    pub generation: u32,
    pub passage: u32,
    pub end: bool,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RainlineCavePortalPose {
    pub id: RainlineCavePortalId,
    #[serde(deserialize_with = "metre_json::pair")]
    pub xz_m: [f32; 2],
    pub surface_open: bool,
}

impl RainlineCavePortalPose {
    fn validate(self) -> io::Result<()> {
        if self.id.generation == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid cave source generation",
            ));
        }
        validate_coordinates("cave portal", self.xz_m[0], self.xz_m[1])
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RainlineAuthoringCommand {
    ReadRock,
    MoveRock {
        expected_revision: u64,
        #[serde(deserialize_with = "metre_json::scalar")]
        x_m: f32,
        #[serde(deserialize_with = "metre_json::scalar")]
        z_m: f32,
    },
    ReadDitch,
    MoveDitch {
        expected_revision: u64,
        #[serde(deserialize_with = "metre_json::scalar")]
        x_m: f32,
        #[serde(deserialize_with = "metre_json::scalar")]
        z_m: f32,
    },
    ReadBank,
    EditBank {
        expected_revision: u64,
        recipe: RainlineBankRecipe,
    },
    FindBankPlant {
        #[serde(deserialize_with = "metre_json::scalar")]
        x_m: f32,
        #[serde(deserialize_with = "metre_json::scalar")]
        z_m: f32,
    },
    ReadCavePortal,
    ReadSelectedCavePortal,
    ReadCavePortals {
        offset: u32,
    },
    SelectCavePortal {
        expected_revision: u64,
        id: RainlineCavePortalId,
    },
    MoveSelectedCavePortal {
        expected_revision: u64,
        id: RainlineCavePortalId,
        #[serde(deserialize_with = "metre_json::scalar")]
        x_m: f32,
        #[serde(deserialize_with = "metre_json::scalar")]
        z_m: f32,
    },
    MoveCavePortal {
        expected_revision: u64,
        #[serde(deserialize_with = "metre_json::scalar")]
        x_m: f32,
        #[serde(deserialize_with = "metre_json::scalar")]
        z_m: f32,
    },
    ReadCavePath,
    FindCavePath {
        #[serde(deserialize_with = "metre_json::point")]
        from_floor_m: [f32; 3],
        #[serde(deserialize_with = "metre_json::point")]
        to_floor_m: [f32; 3],
    },
    ReadProject,
    SaveProject {
        expected_revision: u64,
    },
    ReloadProject {
        expected_revision: u64,
    },
}

impl RainlineAuthoringCommand {
    fn validate(self) -> io::Result<()> {
        match self {
            Self::ReadRock
            | Self::ReadDitch
            | Self::ReadBank
            | Self::ReadCavePortal
            | Self::ReadSelectedCavePortal
            | Self::ReadCavePortals { .. }
            | Self::ReadCavePath
            | Self::ReadProject
            | Self::SaveProject { .. }
            | Self::ReloadProject { .. } => Ok(()),
            Self::MoveRock { x_m, z_m, .. } => validate_coordinates("boulder", x_m, z_m),
            Self::MoveDitch { x_m, z_m, .. } => validate_coordinates("ditch outlet", x_m, z_m),
            Self::EditBank { recipe, .. } => recipe
                .validate()
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error)),
            Self::FindBankPlant { x_m, z_m } => validate_bank_position([x_m, z_m])
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error)),
            Self::MoveCavePortal { x_m, z_m, .. } => validate_coordinates("cave portal", x_m, z_m),
            Self::SelectCavePortal { id, .. } if id.generation != 0 => Ok(()),
            Self::MoveSelectedCavePortal { id, x_m, z_m, .. } if id.generation != 0 => {
                validate_coordinates("cave portal", x_m, z_m)
            }
            Self::SelectCavePortal { .. } | Self::MoveSelectedCavePortal { .. } => {
                Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid cave source generation",
                ))
            }
            Self::FindCavePath {
                from_floor_m,
                to_floor_m,
            } => {
                if from_floor_m
                    .into_iter()
                    .chain(to_floor_m)
                    .all(f32::is_finite)
                {
                    Ok(())
                } else {
                    Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "cave path endpoints must be finite world metres",
                    ))
                }
            }
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RainlineAuthoringResponse {
    RockState {
        revision: u64,
        #[serde(deserialize_with = "metre_json::scalar")]
        x_m: f32,
        #[serde(deserialize_with = "metre_json::scalar")]
        z_m: f32,
    },
    DitchState {
        revision: u64,
        #[serde(deserialize_with = "metre_json::scalar")]
        x_m: f32,
        #[serde(deserialize_with = "metre_json::scalar")]
        z_m: f32,
    },
    BankState {
        revision: u64,
        recipe: RainlineBankRecipe,
    },
    BankPlant {
        revision: u64,
        pin: RainlineBankPin,
    },
    CavePortalState {
        revision: u64,
        #[serde(deserialize_with = "metre_json::scalar")]
        x_m: f32,
        #[serde(deserialize_with = "metre_json::scalar")]
        z_m: f32,
    },
    CavePortals {
        revision: u64,
        offset: u32,
        total: u32,
        selected: RainlineCavePortalId,
        portals: Vec<RainlineCavePortalPose>,
    },
    CavePortalSelected {
        revision: u64,
        portal: RainlineCavePortalPose,
    },
    CavePathState {
        revision: u64,
        waypoints: usize,
        tiles: usize,
        #[serde(deserialize_with = "metre_json::scalar")]
        length_m: f32,
    },
    ProjectState {
        revision: u64,
        enabled: bool,
        saved_revision: Option<u64>,
        saved_tick: Option<u64>,
    },
    Rejected {
        reason: String,
    },
}

#[derive(Debug)]
pub struct RainlineAuthoringRequest {
    peer_id: u64,
    pub command: RainlineAuthoringCommand,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Frame<T> {
    version: u8,
    body: T,
}

fn ensure_loopback(address: SocketAddr) -> io::Result<()> {
    if address.ip().is_loopback() {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Rainline authoring requires a loopback address",
        ))
    }
}

fn encode<T: Serialize>(body: T) -> io::Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec(&Frame {
        version: VERSION,
        body,
    })?;
    bytes.push(b'\n');
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Rainline authoring frame is too large",
        ));
    }
    Ok(bytes)
}

fn decode<T: DeserializeOwned>(bytes: &[u8]) -> io::Result<T> {
    let Some((&b'\n', contents)) = bytes.split_last() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "incomplete Rainline authoring frame",
        ));
    };
    if bytes.len() > MAX_FRAME_BYTES || contents.contains(&b'\n') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Rainline authoring frame size or delimiter",
        ));
    }
    let frame: Frame<T> = serde_json::from_slice(contents)?;
    if frame.version != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported Rainline authoring protocol version",
        ));
    }
    Ok(frame.body)
}

fn validate_coordinates(target: &str, x_m: f32, z_m: f32) -> io::Result<()> {
    if x_m.is_finite() && z_m.is_finite() {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{target} coordinates must be finite metres"),
        ))
    }
}

/// Make one request to a local player. Call from a worker when driving an interactive UI.
pub fn rainline_authoring_request(
    address: SocketAddr,
    command: RainlineAuthoringCommand,
    timeout: Duration,
) -> io::Result<RainlineAuthoringResponse> {
    ensure_loopback(address)?;
    command.validate()?;
    let start = Instant::now();
    let time_left = || {
        let remaining = timeout.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Rainline authoring request timed out",
            ))
        } else {
            Ok(remaining)
        }
    };
    let mut stream = TcpStream::connect_timeout(&address, time_left()?)?;
    stream.set_write_timeout(Some(time_left()?))?;
    stream.write_all(&encode(command)?)?;
    let mut bytes = [0; MAX_FRAME_BYTES];
    let mut size = 0;
    while size < bytes.len() {
        stream.set_read_timeout(Some(time_left()?))?;
        match stream.read(&mut bytes[size..]) {
            Ok(0) => break,
            Ok(count) => {
                size += count;
                if bytes[size - count..size].contains(&b'\n') {
                    break;
                }
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    use RainlineAuthoringCommand::{
        MoveCavePortal, MoveDitch, MoveRock, ReadCavePortal, ReadDitch, ReadProject, ReadRock,
        ReloadProject, SaveProject,
    };
    use RainlineAuthoringResponse::{
        CavePortalState, DitchState, ProjectState, Rejected, RockState,
    };
    let response = decode(&bytes[..size])?;
    match (command, &response) {
        (ReadRock | MoveRock { .. }, RockState { x_m, z_m, .. }) => {
            validate_coordinates("boulder", *x_m, *z_m)?;
        }
        (ReadDitch | MoveDitch { .. }, DitchState { x_m, z_m, .. }) => {
            validate_coordinates("ditch outlet", *x_m, *z_m)?;
        }
        (
            RainlineAuthoringCommand::ReadBank | RainlineAuthoringCommand::EditBank { .. },
            RainlineAuthoringResponse::BankState { recipe, .. },
        ) => recipe
            .validate()
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?,
        (
            RainlineAuthoringCommand::FindBankPlant { .. },
            RainlineAuthoringResponse::BankPlant { pin, .. },
        ) => pin
            .validate()
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?,
        (ReadCavePortal | MoveCavePortal { .. }, CavePortalState { x_m, z_m, .. }) => {
            validate_coordinates("cave portal", *x_m, *z_m)?;
        }
        (
            RainlineAuthoringCommand::ReadCavePortals { offset },
            RainlineAuthoringResponse::CavePortals {
                offset: reply_offset,
                total,
                selected,
                portals,
                ..
            },
        ) if *reply_offset == offset
            && portals.len() <= RAINLINE_CAVE_PORTAL_PAGE_SIZE
            && (offset as usize).saturating_add(portals.len()) <= *total as usize
            && selected.generation != 0 =>
        {
            for portal in portals {
                portal.validate()?;
            }
        }
        (
            RainlineAuthoringCommand::SelectCavePortal { id, .. }
            | RainlineAuthoringCommand::MoveSelectedCavePortal { id, .. },
            RainlineAuthoringResponse::CavePortalSelected { portal, .. },
        ) if portal.id == id => portal.validate()?,
        (
            RainlineAuthoringCommand::ReadSelectedCavePortal,
            RainlineAuthoringResponse::CavePortalSelected { portal, .. },
        ) => portal.validate()?,
        (
            RainlineAuthoringCommand::ReadCavePath | RainlineAuthoringCommand::FindCavePath { .. },
            RainlineAuthoringResponse::CavePathState { length_m, .. },
        ) if length_m.is_finite() && *length_m >= 0.0 => {}
        (ReadProject | SaveProject { .. } | ReloadProject { .. }, ProjectState { .. }) => {}
        (_, Rejected { .. }) => {}
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Rainline replied with state for a different authoring target",
            ));
        }
    }
    Ok(response)
}

#[derive(Debug)]
enum PeerState {
    Reading(Vec<u8>),
    Pending,
    Writing { bytes: Vec<u8>, written: usize },
}

#[derive(Debug)]
struct Peer {
    id: u64,
    stream: TcpStream,
    deadline: Instant,
    state: PeerState,
}

impl Peer {
    fn queue_reply(&mut self, response: &RainlineAuthoringResponse) {
        let bytes = encode(response)
            .or_else(|_| {
                encode(RainlineAuthoringResponse::Rejected {
                    reason: "Rainline response could not be sent".into(),
                })
            })
            .expect("fixed error fits in a Rainline frame");
        self.state = PeerState::Writing { bytes, written: 0 };
        self.deadline = Instant::now() + PEER_TIMEOUT;
    }

    fn poll(&mut self, request: &mut Option<RainlineAuthoringRequest>) -> bool {
        if Instant::now() >= self.deadline {
            return false;
        }
        match &mut self.state {
            PeerState::Reading(bytes) if request.is_none() => {
                let mut chunk = [0; MAX_FRAME_BYTES];
                let count = match self.stream.read(&mut chunk) {
                    Ok(0) => return false,
                    Ok(count) => count,
                    Err(error) => {
                        return matches!(
                            error.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                        );
                    }
                };
                if bytes.len() + count > MAX_FRAME_BYTES {
                    return false;
                }
                bytes.extend_from_slice(&chunk[..count]);
                if !bytes.contains(&b'\n') {
                    return bytes.len() < MAX_FRAME_BYTES;
                }
                let decoded = decode::<RainlineAuthoringCommand>(bytes).and_then(|command| {
                    command.validate()?;
                    Ok(command)
                });
                match decoded {
                    Ok(command) => {
                        self.state = PeerState::Pending;
                        *request = Some(RainlineAuthoringRequest {
                            peer_id: self.id,
                            command,
                        });
                    }
                    Err(error) => self.queue_reply(&RainlineAuthoringResponse::Rejected {
                        reason: error.to_string(),
                    }),
                }
                true
            }
            PeerState::Writing { bytes, written } => match self.stream.write(&bytes[*written..]) {
                Ok(0) => false,
                Ok(count) => {
                    *written += count;
                    *written < bytes.len()
                }
                Err(error) => matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ),
            },
            PeerState::Reading(_) | PeerState::Pending => true,
        }
    }
}

/// Nonblocking player-side server. The caller replies only after validating or committing the request.
#[derive(Debug)]
pub struct RainlineAuthoringServer {
    listener: TcpListener,
    peers: Vec<Peer>,
    next_peer_id: u64,
}

impl RainlineAuthoringServer {
    pub fn bind(address: SocketAddr) -> io::Result<Self> {
        ensure_loopback(address)?;
        let listener = TcpListener::bind(address)?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener,
            peers: Vec::new(),
            next_peer_id: 0,
        })
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Check that the editor is still waiting before claiming a prepared frame.
    pub fn awaiting_reply(&self, request: &RainlineAuthoringRequest) -> bool {
        self.peers.iter().any(|peer| {
            peer.id == request.peer_id
                && matches!(peer.state, PeerState::Pending)
                && Instant::now() < peer.deadline
                && match peer.stream.peek(&mut [0]) {
                    Ok(count) => count != 0,
                    Err(error) => matches!(
                        error.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                    ),
                }
        })
    }

    /// Service connected clients and deliver at most one parsed command this frame.
    pub fn poll(&mut self) -> Option<RainlineAuthoringRequest> {
        if self.peers.len() < MAX_PEERS
            && let Ok((stream, address)) = self.listener.accept()
            && address.ip().is_loopback()
            && stream.set_nonblocking(true).is_ok()
        {
            let id = self.next_peer_id;
            self.next_peer_id = self.next_peer_id.wrapping_add(1);
            self.peers.push(Peer {
                id,
                stream,
                deadline: Instant::now() + PEER_TIMEOUT,
                state: PeerState::Reading(Vec::new()),
            });
        }
        let mut request = None;
        self.peers.retain_mut(|peer| peer.poll(&mut request));
        request
    }

    /// Write committed state or a rejection immediately, without waiting for another frame.
    /// A partial nonblocking write is completed by the next poll.
    pub fn reply(
        &mut self,
        request: RainlineAuthoringRequest,
        response: RainlineAuthoringResponse,
    ) {
        self.peers.retain_mut(|peer| {
            if peer.id != request.peer_id {
                return true;
            }
            peer.queue_reply(&response);
            peer.poll(&mut None)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn portal_inventory_and_selection_fit_revisioned_frames() {
        let id = RainlineCavePortalId {
            source: u32::MAX,
            generation: u32::MAX,
            passage: u32::MAX,
            end: false,
        };
        let portal = RainlineCavePortalPose {
            id,
            xz_m: [-f32::MAX, f32::MAX],
            surface_open: true,
        };
        assert_commit_reply(
            RainlineAuthoringCommand::ReadCavePortals {
                offset: u32::MAX - 2,
            },
            RainlineAuthoringResponse::CavePortals {
                revision: u64::MAX - 1,
                offset: u32::MAX - 2,
                total: u32::MAX,
                selected: id,
                portals: vec![
                    portal,
                    RainlineCavePortalPose {
                        id: RainlineCavePortalId { end: true, ..id },
                        ..portal
                    },
                ],
            },
        );
        assert_commit_reply(
            RainlineAuthoringCommand::SelectCavePortal {
                expected_revision: 8,
                id,
            },
            RainlineAuthoringResponse::CavePortalSelected {
                revision: 9,
                portal,
            },
        );
    }

    #[test]
    fn cave_move_can_only_publish_while_the_editor_is_waiting() {
        let mut server = RainlineAuthoringServer::bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let command = RainlineAuthoringCommand::MoveCavePortal {
            expected_revision: 5,
            x_m: 4.62,
            z_m: 44.02,
        };
        let mut client = TcpStream::connect(server.local_addr().unwrap()).unwrap();
        client.write_all(&encode(command).unwrap()).unwrap();
        let limit = Instant::now() + Duration::from_secs(1);
        let request = loop {
            if let Some(request) = server.poll() {
                break request;
            }
            assert!(
                Instant::now() < limit,
                "server did not receive the portal move"
            );
            thread::yield_now();
        };
        assert_eq!(request.command, command);
        assert!(server.awaiting_reply(&request));
        client.shutdown(std::net::Shutdown::Both).unwrap();
        while server.awaiting_reply(&request) {
            assert!(
                Instant::now() < limit,
                "disconnected editor was still treated as waiting"
            );
            thread::yield_now();
        }
    }

    #[test]
    fn rock_move_waits_for_explicit_commit_reply() {
        assert!(RainlineAuthoringServer::bind("0.0.0.0:0".parse().unwrap()).is_err());
        assert_commit_reply(
            RainlineAuthoringCommand::MoveRock {
                expected_revision: 0,
                x_m: -8.0,
                z_m: 15.0,
            },
            RainlineAuthoringResponse::RockState {
                revision: 1,
                x_m: -8.0,
                z_m: 15.0,
            },
        );
    }

    #[test]
    fn ditch_read_and_move_use_the_typed_state_reply() {
        assert_commit_reply(
            RainlineAuthoringCommand::ReadDitch,
            RainlineAuthoringResponse::DitchState {
                revision: 2,
                x_m: -92.5,
                z_m: 14.0,
            },
        );
        assert_commit_reply(
            RainlineAuthoringCommand::MoveDitch {
                expected_revision: 2,
                x_m: -95.75,
                z_m: 14.0,
            },
            RainlineAuthoringResponse::DitchState {
                revision: 3,
                x_m: -95.75,
                z_m: 14.0,
            },
        );
    }

    fn assert_commit_reply(
        command: RainlineAuthoringCommand,
        committed: RainlineAuthoringResponse,
    ) {
        let mut server = RainlineAuthoringServer::bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let address = server.local_addr().unwrap();
        let timeout = Duration::from_secs(2);
        let deadline = Instant::now() + timeout;
        let client = thread::spawn(move || rainline_authoring_request(address, command, timeout));
        let request = loop {
            if let Some(request) = server.poll() {
                break request;
            }
            assert!(Instant::now() < deadline, "player did not receive the move");
            thread::yield_now();
        };
        assert_eq!(request.command, command);
        assert!(server.poll().is_none());
        assert!(!client.is_finished());

        server.reply(request, committed.clone());
        assert_eq!(client.join().unwrap().unwrap(), committed);
    }

    #[test]
    fn ditch_move_rejects_nonfinite_coordinates_and_requires_a_revision() {
        let invalid = RainlineAuthoringCommand::MoveDitch {
            expected_revision: 2,
            x_m: f32::INFINITY,
            z_m: 14.0,
        };
        let error = rainline_authoring_request(
            "127.0.0.1:0".parse().unwrap(),
            invalid,
            Duration::from_secs(2),
        )
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("ditch outlet"));

        let no_revision =
            b"{\"version\":1,\"body\":{\"kind\":\"move_ditch\",\"x_m\":-95.75,\"z_m\":14.0}}\n";
        assert!(decode::<RainlineAuthoringCommand>(no_revision).is_err());
    }

    #[test]
    fn full_bank_recipe_fits_existing_wire_bound_and_round_trips() {
        let recipe = RainlineBankRecipe {
            sculpt: Some(RainlineBankSculpt {
                center_xz_m: [-2.019_153, 24.124_365],
                radius_m: 1.123_456,
                depth_m: 0.376_543_22,
            }),
            pins: [194, 195, 196, 197].map(|slot| {
                Some(RainlineBankPin {
                    slot,
                    root_xz_m: [-2.998_432, 23.876_543],
                })
            }),
            ..Default::default()
        };
        let command = RainlineAuthoringCommand::EditBank {
            expected_revision: u64::MAX - 2,
            recipe,
        };
        let response = RainlineAuthoringResponse::BankState {
            revision: u64::MAX - 1,
            recipe,
        };
        assert!(command.validate().is_ok());
        assert_eq!(
            decode::<RainlineAuthoringCommand>(&encode(command).unwrap()).unwrap(),
            command
        );
        assert_eq!(
            decode::<RainlineAuthoringResponse>(&encode(response.clone()).unwrap()).unwrap(),
            response
        );
    }

    #[test]
    fn wire_rejects_unknown_versions_and_incomplete_or_overlong_frames() {
        let unsupported = b"{\"version\":2,\"body\":{\"kind\":\"read_rock\"}}\n";
        assert!(decode::<RainlineAuthoringCommand>(unsupported).is_err());
        assert!(decode::<RainlineAuthoringCommand>(&unsupported[..unsupported.len() - 1]).is_err());
        let mut oversized = [b' '; MAX_FRAME_BYTES + 1];
        oversized[MAX_FRAME_BYTES] = b'\n';
        assert!(decode::<RainlineAuthoringCommand>(&oversized).is_err());
        let read = RainlineAuthoringCommand::ReadRock;
        assert_eq!(
            encode(read).unwrap(),
            b"{\"version\":1,\"body\":{\"kind\":\"read_rock\"}}\n"
        );
        assert_eq!(
            decode::<RainlineAuthoringCommand>(&encode(read).unwrap()).unwrap(),
            read
        );
    }

    #[test]
    fn ditch_wire_decodes_decimal_coordinates_in_both_directions() {
        assert_commit_reply(
            RainlineAuthoringCommand::MoveDitch {
                expected_revision: 0,
                x_m: 0.14,
                z_m: 23.02,
            },
            RainlineAuthoringResponse::DitchState {
                revision: 1,
                x_m: 0.14,
                z_m: 23.02,
            },
        );
    }
}
