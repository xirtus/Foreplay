//! Loopback TCP JSON-Lines Remote Play-In-Editor (PIE) Debug Protocol.
//!
//! Provides hardened, zero-churn two-way communication between the live standalone player
//! and editor/dev tools:
//! - Loopback-only bind enforcement by default (explicit opt-in for non-loopback)
//! - Cryptographic 256-bit per-session token authentication for mutating/control commands
//! - Strict 1 MiB (`MAX_IPC_FRAME_BYTES`) frame size cap preventing OOM DoS
//! - Reusable read/write buffers and cursor framing (zero steady-state per-frame heap churn)
//! - Breakpoint suspension, node property mutation, feel knob tuning, GDScript hot reload,
//!   and real-time telemetry

use foreplay_ir::IrValue;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Strict maximum size in bytes (1 MiB) allowed for any single IPC frame (including newline).
pub const MAX_IPC_FRAME_BYTES: usize = 1024 * 1024;

/// Environment variable providing a shared cryptographic session token to both
/// `DebugIpcServer` and out-of-process `DebugIpcClient` instances.
pub const DEBUG_IPC_TOKEN_ENV: &str = "FOREPLAY_DEBUG_IPC_TOKEN";

/// Environment variable specifying a path where the standalone player writes its
/// session authentication token (mode `0600` on Unix) for out-of-process clients.
pub const DEBUG_IPC_TOKEN_FILE_ENV: &str = "FOREPLAY_DEBUG_IPC_TOKEN_FILE";

const INITIAL_IPC_BUF_CAPACITY: usize = 8192;
const COMPACT_CURSOR_THRESHOLD: usize = 64 * 1024;
const READ_CHUNK_BYTES: usize = 8192;
const SESSION_TOKEN_BYTES: usize = 32;
const MIN_EXTERNAL_SESSION_TOKEN_LEN: usize = 32;

/// Process-local loopback session token directory so same-process `DebugIpcClient::connect`
/// authenticates seamlessly on loopback without extra round-trips or deadlocks.
static LOOPBACK_SESSION_TOKENS: OnceLock<Mutex<HashMap<SocketAddr, String>>> = OnceLock::new();

fn loopback_token_registry() -> &'static Mutex<HashMap<SocketAddr, String>> {
    LOOPBACK_SESSION_TOKENS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn register_loopback_token(addr: SocketAddr, token: String) {
    if addr.ip().is_loopback() {
        let mut guard = loopback_token_registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(addr, token);
    }
}

fn unregister_loopback_token(addr: SocketAddr) {
    let mut guard = loopback_token_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.remove(&addr);
}

fn lookup_loopback_token(addr: SocketAddr) -> Option<String> {
    if !addr.ip().is_loopback() {
        return None;
    }
    let guard = loopback_token_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .get(&addr)
        .cloned()
        .or_else(|| std::env::var(DEBUG_IPC_TOKEN_ENV).ok().filter(|s| !s.is_empty()))
}

fn validate_session_token(token: &str) -> Result<(), DebugIpcError> {
    if token.len() < MIN_EXTERNAL_SESSION_TOKEN_LEN {
        return Err(DebugIpcError::Protocol(format!(
            "debug IPC session token must be at least {MIN_EXTERNAL_SESSION_TOKEN_LEN} bytes"
        )));
    }
    if !token.bytes().all(|b| b.is_ascii_graphic()) {
        return Err(DebugIpcError::Protocol(
            "debug IPC session token must contain only printable ASCII characters without whitespace"
                .into(),
        ));
    }
    Ok(())
}

fn resolve_session_token_from(
    env_token: Result<String, std::env::VarError>,
) -> Result<String, DebugIpcError> {
    match env_token {
        Ok(token) => {
            validate_session_token(&token)?;
            Ok(token)
        }
        Err(std::env::VarError::NotPresent) => generate_session_token(),
        Err(std::env::VarError::NotUnicode(_)) => Err(DebugIpcError::Protocol(format!(
            "{DEBUG_IPC_TOKEN_ENV} must be valid UTF-8"
        ))),
    }
}

/// Reads and validates a debug IPC session token from a handoff file created by
/// [`DebugIpcServer::write_session_token_file`].
pub fn read_session_token_file(path: impl AsRef<Path>) -> Result<String, DebugIpcError> {
    let path = path.as_ref();
    let raw = std::fs::read_to_string(path).map_err(|e| {
        DebugIpcError::Io(format!(
            "failed to read debug IPC token file '{}': {e}",
            path.display()
        ))
    })?;
    let trimmed = raw.trim_end_matches(['\r', '\n']);
    validate_session_token(trimmed)?;
    Ok(trimmed.to_owned())
}

fn generate_session_token() -> Result<String, DebugIpcError> {
    let mut raw = [0u8; SESSION_TOKEN_BYTES];
    getrandom::fill(&mut raw).map_err(|e| {
        DebugIpcError::Protocol(format!("failed to generate cryptographic session token: {e}"))
    })?;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(SESSION_TOKEN_BYTES * 2);
    for byte in raw {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    Ok(out)
}

#[inline]
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[inline]
fn trim_ascii_bytes(mut slice: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = slice.split_first() {
        if first.is_ascii_whitespace() {
            slice = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = slice.split_last() {
        if last.is_ascii_whitespace() {
            slice = rest;
        } else {
            break;
        }
    }
    slice
}

fn command_variant_name(cmd: &DebugCommand) -> &'static str {
    match cmd {
        DebugCommand::Ping => "Ping",
        DebugCommand::GetSceneTree => "GetSceneTree",
        DebugCommand::SetBreakpoint { .. } => "SetBreakpoint",
        DebugCommand::ClearBreakpoints => "ClearBreakpoints",
        DebugCommand::Pause => "Pause",
        DebugCommand::Resume => "Resume",
        DebugCommand::StepFrame => "StepFrame",
        DebugCommand::SetNodeProperty { .. } => "SetNodeProperty",
        DebugCommand::SetFeelKnob { .. } => "SetFeelKnob",
        DebugCommand::HotReloadGdScript { .. } => "HotReloadGdScript",
        DebugCommand::GetTelemetry => "GetTelemetry",
        DebugCommand::Shutdown => "Shutdown",
    }
}

/// Command sent from debug client / editor to the running game player.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "payload")]
pub enum DebugCommand {
    Ping,
    GetSceneTree,
    SetBreakpoint {
        script_path: String,
        line: usize,
        enabled: bool,
    },
    ClearBreakpoints,
    Pause,
    Resume,
    StepFrame,
    SetNodeProperty {
        node_id: u64,
        key: String,
        value: IrValue,
    },
    SetFeelKnob {
        name: String,
        value: f64,
    },
    HotReloadGdScript {
        node_id: u64,
        source: String,
    },
    GetTelemetry,
    Shutdown,
}

impl DebugCommand {
    /// Returns `true` for commands that mutate runtime/debugger state, hot-reload code,
    /// or shut down the player process and therefore require session token authentication.
    #[must_use]
    pub const fn requires_auth(&self) -> bool {
        !matches!(self, Self::Ping | Self::GetSceneTree | Self::GetTelemetry)
    }
}

/// Lightweight summary of a scene node sent across the debug IPC.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DebugNodeSummary {
    pub id: u64,
    pub name: String,
    pub class_name: String,
    pub parent_id: Option<u64>,
    pub child_count: usize,
    pub properties: BTreeMap<String, IrValue>,
}

/// Event or reply sent from the running game player to the debug client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "payload")]
pub enum DebugEvent {
    Pong,
    SceneTreeSnapshot {
        scene_name: String,
        node_count: usize,
        nodes: Vec<DebugNodeSummary>,
    },
    PausedAtBreakpoint {
        node_id: u64,
        script_path: String,
        line: usize,
        locals: BTreeMap<String, IrValue>,
        call_stack: Vec<String>,
    },
    Telemetry {
        tick: u64,
        paused: bool,
        fps_estimate: f32,
        active_physics_bodies: usize,
        active_coroutines: usize,
        gpu_adapter: String,
        audio_backend: String,
        gdext_classes_registered: usize,
    },
    Ack {
        message: String,
    },
    Error {
        message: String,
    },
}

/// Errors produced during debug IPC communication.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DebugIpcError {
    #[error("I/O error: {0}")]
    Io(String),

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("disconnected from debug peer")]
    Disconnected,

    #[error("protocol error: {0}")]
    Protocol(String),

    #[error("non-loopback debug IPC bind rejected for '{0}'; use bind_allow_non_loopback to opt in")]
    NonLoopbackBindRejected(String),

    #[error("IPC frame size {size} bytes exceeds maximum {limit} bytes")]
    FrameTooLarge { size: usize, limit: usize },

    #[error("unauthorized debug IPC command: {0}")]
    Unauthorized(String),
}

#[derive(Deserialize)]
struct AuthWireEnvelope<'a> {
    auth: Cow<'a, str>,
    cmd: DebugCommand,
}

/// Encodes a command (with optional session auth envelope) into a reusable byte buffer.
pub(crate) fn encode_command_into(
    buf: &mut Vec<u8>,
    cmd: &DebugCommand,
    auth_token: Option<&str>,
) -> Result<(), DebugIpcError> {
    buf.clear();
    if let Some(token) = auth_token {
        buf.extend_from_slice(b"{\"auth\":");
        serde_json::to_writer(&mut *buf, token).map_err(|e| {
            DebugIpcError::Serialization(format!("failed to serialize auth token: {e}"))
        })?;
        buf.extend_from_slice(b",\"cmd\":");
        serde_json::to_writer(&mut *buf, cmd).map_err(|e| {
            DebugIpcError::Serialization(format!("failed to serialize command: {e}"))
        })?;
        buf.extend_from_slice(b"}\n");
    } else {
        serde_json::to_writer(&mut *buf, cmd).map_err(|e| {
            DebugIpcError::Serialization(format!("failed to serialize command: {e}"))
        })?;
        buf.push(b'\n');
    }

    if buf.len() > MAX_IPC_FRAME_BYTES {
        let size = buf.len();
        buf.clear();
        return Err(DebugIpcError::FrameTooLarge {
            size,
            limit: MAX_IPC_FRAME_BYTES,
        });
    }
    Ok(())
}

/// Encodes an event into a reusable byte buffer with trailing newline.
pub(crate) fn encode_event_into(
    buf: &mut Vec<u8>,
    event: &DebugEvent,
) -> Result<(), DebugIpcError> {
    buf.clear();
    serde_json::to_writer(&mut *buf, event).map_err(|e| {
        DebugIpcError::Serialization(format!("failed to serialize event: {e}"))
    })?;
    buf.push(b'\n');
    if buf.len() > MAX_IPC_FRAME_BYTES {
        let size = buf.len();
        buf.clear();
        return Err(DebugIpcError::FrameTooLarge {
            size,
            limit: MAX_IPC_FRAME_BYTES,
        });
    }
    Ok(())
}

/// Decodes a trimmed command line slice, enforcing session token auth on privileged commands.
pub(crate) fn decode_wire_command(
    raw_line: &[u8],
    expected_token: &str,
    client_authenticated: &mut bool,
) -> Result<DebugCommand, DebugIpcError> {
    if raw_line.starts_with(b"{\"auth\":") {
        let env = serde_json::from_slice::<AuthWireEnvelope<'_>>(raw_line).map_err(|e| {
            if std::str::from_utf8(raw_line).is_err() {
                DebugIpcError::Protocol(format!("invalid utf-8 command: {e}"))
            } else {
                DebugIpcError::Serialization(format!("failed to parse command: {e}"))
            }
        })?;
        if !constant_time_eq(env.auth.as_bytes(), expected_token.as_bytes()) {
            *client_authenticated = false;
            return Err(DebugIpcError::Unauthorized(
                "invalid debug IPC session authentication token".into(),
            ));
        }
        *client_authenticated = true;
        return Ok(env.cmd);
    }

    match serde_json::from_slice::<DebugCommand>(raw_line) {
        Ok(cmd) => {
            if cmd.requires_auth() && !*client_authenticated {
                return Err(DebugIpcError::Unauthorized(format!(
                    "{} requires valid session authentication token",
                    command_variant_name(&cmd)
                )));
            }
            Ok(cmd)
        }
        Err(cmd_err) => {
            // Support whitespace-formatted authenticated envelopes like `{ "auth": "...", "cmd": ... }`.
            if let Ok(env) = serde_json::from_slice::<AuthWireEnvelope<'_>>(raw_line) {
                if !constant_time_eq(env.auth.as_bytes(), expected_token.as_bytes()) {
                    *client_authenticated = false;
                    return Err(DebugIpcError::Unauthorized(
                        "invalid debug IPC session authentication token".into(),
                    ));
                }
                *client_authenticated = true;
                return Ok(env.cmd);
            }
            if std::str::from_utf8(raw_line).is_err() {
                Err(DebugIpcError::Protocol(format!(
                    "invalid utf-8 command: {cmd_err}"
                )))
            } else {
                Err(DebugIpcError::Serialization(format!(
                    "failed to parse command: {cmd_err}"
                )))
            }
        }
    }
}

/// Decodes a trimmed event line slice without intermediate UTF-8 `String` allocation.
pub(crate) fn decode_wire_event(raw_line: &[u8]) -> Result<DebugEvent, DebugIpcError> {
    let trimmed = trim_ascii_bytes(raw_line);
    serde_json::from_slice::<DebugEvent>(trimmed).map_err(|e| {
        let preview = String::from_utf8_lossy(&trimmed[..trimmed.len().min(128)]);
        DebugIpcError::Serialization(format!("failed to deserialize event '{preview}': {e}"))
    })
}

/// Non-blocking TCP server hosting the PIE debug protocol inside the player runtime.
#[derive(Debug)]
pub struct DebugIpcServer {
    listener: TcpListener,
    bound_addr: SocketAddr,
    active_client: Option<TcpStream>,
    read_buffer: Vec<u8>,
    read_cursor: usize,
    write_buffer: Vec<u8>,
    session_token: String,
    token_file: Option<PathBuf>,
    client_authenticated: bool,
}

impl Drop for DebugIpcServer {
    fn drop(&mut self) {
        unregister_loopback_token(self.bound_addr);
        if let Some(path) = self.token_file.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl DebugIpcServer {
    /// Binds a TCP debug server to a loopback address (e.g. `"127.0.0.1:0"` or `"[::1]:0"`).
    ///
    /// Uses `FOREPLAY_DEBUG_IPC_TOKEN` when set (failing closed if malformed/too short),
    /// otherwise generates a fresh cryptographic 256-bit session token.
    /// Rejects any non-loopback bind address with [`DebugIpcError::NonLoopbackBindRejected`].
    pub fn bind(addr: &str) -> Result<Self, DebugIpcError> {
        Self::bind_internal(addr, false, None)
    }

    /// Binds a loopback TCP debug server using an explicit validated session token.
    pub fn bind_with_token(addr: &str, token: impl AsRef<str>) -> Result<Self, DebugIpcError> {
        Self::bind_internal(addr, false, Some(token.as_ref()))
    }

    /// Binds a TCP debug server allowing non-loopback addresses (explicit opt-in).
    ///
    /// Session token authentication remains strictly enforced on all mutating/control commands.
    pub fn bind_allow_non_loopback(addr: &str) -> Result<Self, DebugIpcError> {
        Self::bind_internal(addr, true, None)
    }

    fn bind_internal(
        addr: &str,
        allow_non_loopback: bool,
        explicit_token: Option<&str>,
    ) -> Result<Self, DebugIpcError> {
        if !allow_non_loopback {
            let mut resolved = addr.to_socket_addrs().map_err(|e| {
                DebugIpcError::Io(format!("failed to resolve bind address '{addr}': {e}"))
            })?;
            let mut saw_any = false;
            for sock_addr in &mut resolved {
                saw_any = true;
                if !sock_addr.ip().is_loopback() {
                    return Err(DebugIpcError::NonLoopbackBindRejected(addr.to_owned()));
                }
            }
            if !saw_any {
                return Err(DebugIpcError::Io(format!(
                    "bind address '{addr}' resolved to no socket addresses"
                )));
            }
        }

        let listener = TcpListener::bind(addr)
            .map_err(|e| DebugIpcError::Io(format!("failed to bind listener at {addr}: {e}")))?;
        let bound_addr = listener
            .local_addr()
            .map_err(|e| DebugIpcError::Io(format!("failed to get local_addr: {e}")))?;
        if !allow_non_loopback && !bound_addr.ip().is_loopback() {
            return Err(DebugIpcError::NonLoopbackBindRejected(
                bound_addr.to_string(),
            ));
        }

        listener.set_nonblocking(true).map_err(|e| {
            DebugIpcError::Io(format!("failed to set nonblocking on listener: {e}"))
        })?;

        let session_token = match explicit_token {
            Some(tok) => {
                validate_session_token(tok)?;
                tok.to_owned()
            }
            None => resolve_session_token_from(std::env::var(DEBUG_IPC_TOKEN_ENV))?,
        };
        register_loopback_token(bound_addr, session_token.clone());

        Ok(Self {
            listener,
            bound_addr,
            active_client: None,
            read_buffer: Vec::with_capacity(INITIAL_IPC_BUF_CAPACITY),
            read_cursor: 0,
            write_buffer: Vec::with_capacity(INITIAL_IPC_BUF_CAPACITY),
            session_token,
            token_file: None,
            client_authenticated: false,
        })
    }

    /// Writes the active session token to `path` with owner-only permissions (`0600` on Unix)
    /// and removes the file when this server is dropped. Refuses symlinks.
    pub fn write_session_token_file(&mut self, path: impl AsRef<Path>) -> Result<(), DebugIpcError> {
        let path = path.as_ref();
        if let Ok(meta) = std::fs::symlink_metadata(path)
            && meta.file_type().is_symlink()
        {
            return Err(DebugIpcError::Io(format!(
                "refusing to write debug IPC session token to symlink '{}'",
                path.display()
            )));
        }

        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(path).map_err(|e| {
            DebugIpcError::Io(format!(
                "failed to open debug IPC token file '{}': {e}",
                path.display()
            ))
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Err(e) = file.set_permissions(std::fs::Permissions::from_mode(0o600)) {
                drop(file);
                let _ = std::fs::remove_file(path);
                return Err(DebugIpcError::Io(format!(
                    "failed to restrict permissions on debug IPC token file '{}': {e}",
                    path.display()
                )));
            }
        }
        if let Err(e) = file
            .write_all(self.session_token.as_bytes())
            .and_then(|_| file.write_all(b"\n"))
            .and_then(|_| file.flush())
        {
            drop(file);
            let _ = std::fs::remove_file(path);
            return Err(DebugIpcError::Io(format!(
                "failed to write debug IPC token file '{}': {e}",
                path.display()
            )));
        }

        if let Some(prev) = self.token_file.replace(path.to_path_buf())
            && prev != path
        {
            let _ = std::fs::remove_file(prev);
        }
        Ok(())
    }

    /// Returns the local socket address this server is listening on.
    pub fn local_addr(&self) -> Result<SocketAddr, DebugIpcError> {
        self.listener
            .local_addr()
            .map_err(|e| DebugIpcError::Io(format!("failed to get local_addr: {e}")))
    }

    /// Returns the cryptographic session authentication token required for mutating commands.
    #[must_use]
    pub fn session_token(&self) -> &str {
        &self.session_token
    }

    /// Returns `true` if the currently connected client has presented the valid session token.
    #[must_use]
    pub fn is_client_authenticated(&self) -> bool {
        self.active_client.is_some() && self.client_authenticated
    }

    fn reset_client_state(&mut self) {
        self.active_client = None;
        self.client_authenticated = false;
        self.read_buffer.clear();
        self.read_cursor = 0;
        if self.read_buffer.capacity() > MAX_IPC_FRAME_BYTES * 2 {
            self.read_buffer.shrink_to(INITIAL_IPC_BUF_CAPACITY);
        }
    }

    fn reject_oversized_client(&mut self, size: usize) {
        let err_event = DebugEvent::Error {
            message: format!(
                "IPC frame size {size} bytes exceeds maximum {MAX_IPC_FRAME_BYTES} bytes"
            ),
        };
        if encode_event_into(&mut self.write_buffer, &err_event).is_ok()
            && let Some(stream) = self.active_client.as_mut()
        {
            let _ = stream.write_all(&self.write_buffer);
            let _ = stream.flush();
        }
        self.reset_client_state();
    }

    fn compact_read_buffer_if_needed(&mut self) {
        if self.read_cursor == 0 {
            return;
        }
        if self.read_cursor >= self.read_buffer.len() {
            self.read_cursor = 0;
            self.read_buffer.clear();
            return;
        }
        if self.read_cursor >= COMPACT_CURSOR_THRESHOLD
            || self.read_buffer.len().saturating_add(READ_CHUNK_BYTES) > MAX_IPC_FRAME_BYTES + 1
        {
            let unread = self.read_buffer.len() - self.read_cursor;
            self.read_buffer.copy_within(self.read_cursor.., 0);
            self.read_buffer.truncate(unread);
            self.read_cursor = 0;
        }
    }

    /// Decodes the next complete `\n`-terminated command frame from `read_buffer[read_cursor..]`.
    pub(crate) fn decode_next_buffered_command(&mut self) -> Result<Option<DebugCommand>, DebugIpcError> {
        loop {
            let unread = &self.read_buffer[self.read_cursor..];
            if unread.is_empty() {
                self.read_cursor = 0;
                self.read_buffer.clear();
                return Ok(None);
            }

            let Some(rel_nl) = unread.iter().position(|&b| b == b'\n') else {
                if unread.len() > MAX_IPC_FRAME_BYTES {
                    let size = unread.len();
                    self.reject_oversized_client(size);
                    return Err(DebugIpcError::FrameTooLarge {
                        size,
                        limit: MAX_IPC_FRAME_BYTES,
                    });
                }
                return Ok(None);
            };

            let frame_len = rel_nl + 1;
            let line_start = self.read_cursor;
            let line_end = self.read_cursor + rel_nl;
            self.read_cursor += frame_len;

            if frame_len > MAX_IPC_FRAME_BYTES {
                self.reject_oversized_client(frame_len);
                return Err(DebugIpcError::FrameTooLarge {
                    size: frame_len,
                    limit: MAX_IPC_FRAME_BYTES,
                });
            }

            let trimmed = trim_ascii_bytes(&self.read_buffer[line_start..line_end]);
            if trimmed.is_empty() {
                if self.read_cursor == self.read_buffer.len() {
                    self.read_cursor = 0;
                    self.read_buffer.clear();
                }
                continue;
            }

            let res = decode_wire_command(
                trimmed,
                &self.session_token,
                &mut self.client_authenticated,
            );

            if self.read_cursor == self.read_buffer.len() {
                self.read_cursor = 0;
                self.read_buffer.clear();
            }

            return res.map(Some);
        }
    }

    /// Polls for incoming client connections or incoming commands from connected client.
    ///
    /// Non-blocking: returns `Ok(None)` if no complete command is ready yet.
    pub fn poll_command(&mut self) -> Result<Option<DebugCommand>, DebugIpcError> {
        // 1. Check for new connection
        match self.listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(true);
                let _ = stream.set_nodelay(true);
                self.reset_client_state();
                self.active_client = Some(stream);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(e) => {
                return Err(DebugIpcError::Io(format!("listener accept error: {e}")));
            }
        }

        if self.active_client.is_none() {
            return Ok(None);
        }

        // 2. Fast path: if a complete frame is already buffered from an earlier read, decode it
        // immediately without an extra socket read syscall.
        if self.read_buffer[self.read_cursor..].contains(&b'\n') {
            return self.decode_next_buffered_command();
        }

        // 3. Read available bytes from active client into the reusable buffer up to frame cap.
        self.compact_read_buffer_if_needed();
        let mut chunk = [0u8; READ_CHUNK_BYTES];
        loop {
            let read_res = match self.active_client.as_mut() {
                Some(stream) => stream.read(&mut chunk),
                None => return Ok(None),
            };
            match read_res {
                Ok(0) => {
                    self.reset_client_state();
                    return Ok(None);
                }
                Ok(n) => {
                    self.read_buffer.extend_from_slice(&chunk[..n]);
                    let unread_len = self.read_buffer.len() - self.read_cursor;
                    let has_nl = chunk[..n].contains(&b'\n');
                    if !has_nl && unread_len > MAX_IPC_FRAME_BYTES {
                        self.reject_oversized_client(unread_len);
                        return Err(DebugIpcError::FrameTooLarge {
                            size: unread_len,
                            limit: MAX_IPC_FRAME_BYTES,
                        });
                    }
                    if has_nl {
                        break;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    break;
                }
                Err(e) => {
                    self.reset_client_state();
                    return Err(DebugIpcError::Io(format!("client read error: {e}")));
                }
            }
        }

        // 4. Decode buffered newline-delimited frame
        self.decode_next_buffered_command()
    }

    /// Sends a newline-delimited JSON `DebugEvent` reply to the active client using a
    /// reusable write buffer (single `write_all` syscall, zero steady-state allocations).
    pub fn send_event(&mut self, event: &DebugEvent) -> Result<(), DebugIpcError> {
        if self.active_client.is_none() {
            return Ok(());
        }

        encode_event_into(&mut self.write_buffer, event)?;

        let Some(stream) = self.active_client.as_mut() else {
            return Ok(());
        };
        if let Err(e) = stream.write_all(&self.write_buffer).and_then(|_| stream.flush()) {
            self.reset_client_state();
            return Err(DebugIpcError::Io(format!("failed to send event: {e}")));
        }

        Ok(())
    }

    /// Returns true if a client is currently connected.
    #[must_use]
    pub fn is_client_connected(&self) -> bool {
        self.active_client.is_some()
    }

    #[cfg(test)]
    pub(crate) fn read_buffer_capacity(&self) -> usize {
        self.read_buffer.capacity()
    }

    #[cfg(test)]
    pub(crate) fn write_buffer_capacity(&self) -> usize {
        self.write_buffer.capacity()
    }
}

/// Synchronous debug client used by editor tools or self-tests to drive the PIE session.
#[derive(Debug)]
pub struct DebugIpcClient {
    stream: TcpStream,
    reader: BufReader<TcpStream>,
    auth_token: Option<String>,
    auth_sent: bool,
    write_buffer: Vec<u8>,
    read_buffer: Vec<u8>,
}

impl DebugIpcClient {
    /// Connects to a running `DebugIpcServer` at the specified socket address.
    ///
    /// On loopback, automatically discovers the in-process server's session token (or
    /// `FOREPLAY_DEBUG_IPC_TOKEN` environment variable) when available.
    pub fn connect(addr: SocketAddr) -> Result<Self, DebugIpcError> {
        let token = lookup_loopback_token(addr);
        Self::connect_internal(addr, token)
    }

    /// Connects to a running `DebugIpcServer` with an explicit session authentication token.
    pub fn connect_with_token(
        addr: SocketAddr,
        token: impl Into<String>,
    ) -> Result<Self, DebugIpcError> {
        Self::connect_internal(addr, Some(token.into()))
    }

    /// Connects to a running `DebugIpcServer` without sending any authentication token.
    pub fn connect_unauthenticated(addr: SocketAddr) -> Result<Self, DebugIpcError> {
        Self::connect_internal(addr, None)
    }

    fn connect_internal(
        addr: SocketAddr,
        auth_token: Option<String>,
    ) -> Result<Self, DebugIpcError> {
        let stream = TcpStream::connect(addr)
            .map_err(|e| DebugIpcError::Io(format!("failed to connect to {addr}: {e}")))?;
        let _ = stream.set_nodelay(true);
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .map_err(|e| DebugIpcError::Io(format!("failed to set read timeout: {e}")))?;

        let reader_stream = stream
            .try_clone()
            .map_err(|e| DebugIpcError::Io(format!("failed to clone stream: {e}")))?;

        Ok(Self {
            stream,
            reader: BufReader::new(reader_stream),
            auth_token,
            auth_sent: false,
            write_buffer: Vec::with_capacity(INITIAL_IPC_BUF_CAPACITY),
            read_buffer: Vec::with_capacity(INITIAL_IPC_BUF_CAPACITY),
        })
    }

    /// Updates or clears the client's session authentication token.
    pub fn set_auth_token(&mut self, token: Option<String>) {
        self.auth_token = token;
        self.auth_sent = false;
    }

    /// Sends a `DebugCommand` as a newline-delimited JSON frame using a reusable write buffer.
    ///
    /// Authenticates once on the first command of the session (`{"auth":...,"cmd":...}`), then
    /// streams bare `DebugCommand` frames on the already-authenticated TCP connection to avoid
    /// repeating the 64-byte token envelope on every steady-state frame.
    pub fn send_command(&mut self, cmd: &DebugCommand) -> Result<(), DebugIpcError> {
        let token = if !self.auth_sent {
            self.auth_token.as_deref()
        } else {
            None
        };
        encode_command_into(&mut self.write_buffer, cmd, token)?;

        self.stream
            .write_all(&self.write_buffer)
            .and_then(|_| self.stream.flush())
            .map_err(|e| DebugIpcError::Io(format!("failed to send command: {e}")))?;

        if token.is_some() {
            self.auth_sent = true;
        }
        Ok(())
    }

    /// Reads a newline-delimited `DebugEvent` from the server with strict `MAX_IPC_FRAME_BYTES`
    /// enforcement and reusable read buffer.
    pub fn read_event(&mut self) -> Result<DebugEvent, DebugIpcError> {
        self.read_buffer.clear();
        let cap = (MAX_IPC_FRAME_BYTES + 1) as u64;
        let bytes_read = self
            .reader
            .by_ref()
            .take(cap)
            .read_until(b'\n', &mut self.read_buffer)
            .map_err(|e| DebugIpcError::Io(format!("failed to read line: {e}")))?;

        if bytes_read == 0 {
            return Err(DebugIpcError::Disconnected);
        }

        if self.read_buffer.len() > MAX_IPC_FRAME_BYTES {
            let size = self.read_buffer.len();
            self.read_buffer.clear();
            return Err(DebugIpcError::FrameTooLarge {
                size,
                limit: MAX_IPC_FRAME_BYTES,
            });
        }

        decode_wire_event(&self.read_buffer)
    }

    /// Alias for `read_event`.
    pub fn recv_event(&mut self) -> Result<DebugEvent, DebugIpcError> {
        self.read_event()
    }

    /// Sends a command and awaits its immediate reply.
    pub fn request(&mut self, cmd: &DebugCommand) -> Result<DebugEvent, DebugIpcError> {
        self.send_command(cmd)?;
        self.read_event()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_ping_pong_ipc() {
        let mut server = DebugIpcServer::bind("127.0.0.1:0").expect("server binds");
        let addr = server.local_addr().expect("valid local addr");

        let mut client = DebugIpcClient::connect(addr).expect("client connects");

        client
            .send_command(&DebugCommand::Ping)
            .expect("client sends ping");

        // Server receives command
        let mut received = None;
        for _ in 0..100 {
            if let Some(cmd) = server.poll_command().expect("poll succeeds") {
                received = Some(cmd);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        assert_eq!(received, Some(DebugCommand::Ping));

        // Server replies with Pong
        server
            .send_event(&DebugEvent::Pong)
            .expect("server sends pong");

        // Client reads Pong
        let reply = client.read_event().expect("client reads pong");
        assert_eq!(reply, DebugEvent::Pong);
    }

    #[test]
    fn command_event_serialization_roundtrip() {
        let cmd = DebugCommand::SetBreakpoint {
            script_path: "res://scripts/player.gd".into(),
            line: 42,
            enabled: true,
        };
        let serialized = serde_json::to_string(&cmd).unwrap();
        let deserialized: DebugCommand = serde_json::from_str(&serialized).unwrap();
        assert_eq!(cmd, deserialized);

        let event = DebugEvent::PausedAtBreakpoint {
            node_id: 101,
            script_path: "res://scripts/player.gd".into(),
            line: 42,
            locals: BTreeMap::from([
                ("speed".into(), IrValue::F64(12.5)),
                ("on_floor".into(), IrValue::Bool(true)),
            ]),
            call_stack: vec!["_physics_process:42".into(), "_process:10".into()],
        };
        let event_serialized = serde_json::to_string(&event).unwrap();
        let event_deserialized: DebugEvent = serde_json::from_str(&event_serialized).unwrap();
        assert_eq!(event, event_deserialized);
    }

    #[test]
    fn multi_command_stream_buffering() {
        let mut server = DebugIpcServer::bind("127.0.0.1:0").expect("server binds");
        let addr = server.local_addr().expect("valid local addr");
        let mut client = DebugIpcClient::connect(addr).expect("client connects");

        // Send two commands back-to-back
        client
            .send_command(&DebugCommand::Pause)
            .expect("send pause");
        client
            .send_command(&DebugCommand::Resume)
            .expect("send resume");

        let mut received = Vec::new();
        for _ in 0..100 {
            while let Some(cmd) = server.poll_command().expect("poll succeeds") {
                received.push(cmd);
            }
            if received.len() >= 2 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        assert_eq!(received.len(), 2);
        assert_eq!(received[0], DebugCommand::Pause);
        assert_eq!(received[1], DebugCommand::Resume);
    }

    #[test]
    fn client_reconnect_lifecycle() {
        let mut server = DebugIpcServer::bind("127.0.0.1:0").expect("server binds");
        let addr = server.local_addr().expect("valid local addr");

        // Client 1 connects and disconnects
        {
            let mut client1 = DebugIpcClient::connect(addr).expect("client1 connects");
            client1
                .send_command(&DebugCommand::Ping)
                .expect("client1 pings");
            for _ in 0..100 {
                if let Some(cmd) = server.poll_command().expect("poll succeeds") {
                    assert_eq!(cmd, DebugCommand::Ping);
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        } // client1 dropped

        // Server detects drop or accepts new client
        std::thread::sleep(std::time::Duration::from_millis(10));
        let _ = server.poll_command();

        // Client 2 connects to the same server
        let mut client2 = DebugIpcClient::connect(addr).expect("client2 connects");
        client2
            .send_command(&DebugCommand::GetTelemetry)
            .expect("client2 sends cmd");

        let mut received2 = None;
        for _ in 0..100 {
            if let Some(cmd) = server.poll_command().expect("poll succeeds") {
                received2 = Some(cmd);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        assert_eq!(received2, Some(DebugCommand::GetTelemetry));
    }

    #[test]
    fn bind_rejects_non_loopback_by_default_and_allows_explicit_opt_in() {
        let err = DebugIpcServer::bind("0.0.0.0:0").expect_err("0.0.0.0 must be rejected");
        assert!(
            matches!(err, DebugIpcError::NonLoopbackBindRejected(_)),
            "expected NonLoopbackBindRejected, got {err:?}"
        );

        let err_v6 = DebugIpcServer::bind("[::]:0").expect_err("[::] must be rejected");
        assert!(
            matches!(err_v6, DebugIpcError::NonLoopbackBindRejected(_)),
            "expected NonLoopbackBindRejected for IPv6 wildcard, got {err_v6:?}"
        );

        let opt_in = DebugIpcServer::bind_allow_non_loopback("0.0.0.0:0")
            .expect("explicit non-loopback opt-in succeeds");
        assert!(opt_in.local_addr().expect("local addr").port() > 0);
        assert_eq!(opt_in.session_token().len(), SESSION_TOKEN_BYTES * 2);
    }

    #[test]
    fn unauthenticated_and_wrong_token_sockets_rejected_on_mutating_commands() {
        let mut server = DebugIpcServer::bind("127.0.0.1:0").expect("server binds");
        let addr = server.local_addr().expect("local addr");

        // 1. Raw unauthenticated socket cannot execute HotReloadGdScript or Shutdown
        let mut raw = DebugIpcClient::connect_unauthenticated(addr).expect("raw connect");
        raw.send_command(&DebugCommand::HotReloadGdScript {
            node_id: 1,
            source: "extends Node3D\n".into(),
        })
        .expect("send raw hot reload");

        let mut err = None;
        for _ in 0..100 {
            match server.poll_command() {
                Err(e) => {
                    err = Some(e);
                    break;
                }
                Ok(Some(cmd)) => panic!("unauthenticated command must not pass: {cmd:?}"),
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(5)),
            }
        }
        assert!(
            matches!(err, Some(DebugIpcError::Unauthorized(_))),
            "expected Unauthorized for HotReloadGdScript, got {err:?}"
        );
        assert!(!server.is_client_authenticated());

        raw.send_command(&DebugCommand::Shutdown)
            .expect("send raw shutdown");
        let mut err_shutdown = None;
        for _ in 0..100 {
            match server.poll_command() {
                Err(e) => {
                    err_shutdown = Some(e);
                    break;
                }
                Ok(Some(cmd)) => panic!("unauthenticated Shutdown must not pass: {cmd:?}"),
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(5)),
            }
        }
        assert!(matches!(err_shutdown, Some(DebugIpcError::Unauthorized(_))));

        // Read-only Ping still works on unauthenticated socket
        raw.send_command(&DebugCommand::Ping).expect("send ping");
        let mut ping_ok = None;
        for _ in 0..100 {
            if let Some(cmd) = server.poll_command().expect("ping allowed") {
                ping_ok = Some(cmd);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(ping_ok, Some(DebugCommand::Ping));
        drop(raw);

        // 2. Wrong token is rejected even on Ping
        let mut bad = DebugIpcClient::connect_with_token(addr, "0000deadbeef").expect("connect");
        bad.send_command(&DebugCommand::Shutdown)
            .expect("send bad token shutdown");
        let mut bad_err = None;
        for _ in 0..100 {
            match server.poll_command() {
                Err(e) => {
                    bad_err = Some(e);
                    break;
                }
                Ok(Some(cmd)) => panic!("wrong token must not pass: {cmd:?}"),
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(5)),
            }
        }
        assert!(matches!(bad_err, Some(DebugIpcError::Unauthorized(_))));
        drop(bad);

        // 3. Explicit valid session token succeeds for Shutdown & HotReloadGdScript
        let valid_token = server.session_token().to_owned();
        let mut authed =
            DebugIpcClient::connect_with_token(addr, valid_token).expect("authed connect");
        authed
            .send_command(&DebugCommand::Shutdown)
            .expect("send authed shutdown");
        let mut authed_cmd = None;
        for _ in 0..100 {
            if let Some(cmd) = server.poll_command().expect("authed shutdown allowed") {
                authed_cmd = Some(cmd);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(authed_cmd, Some(DebugCommand::Shutdown));
        assert!(server.is_client_authenticated());
    }

    #[test]
    fn reconnect_never_inherits_previous_client_authentication() {
        let mut server = DebugIpcServer::bind("127.0.0.1:0").expect("server binds");
        let addr = server.local_addr().expect("local addr");

        // Authenticated client connects and authenticates
        {
            let mut authed = DebugIpcClient::connect(addr).expect("authed connect");
            authed.send_command(&DebugCommand::Pause).expect("send");
            for _ in 0..100 {
                if server.poll_command().expect("ok").is_some() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert!(server.is_client_authenticated());
        }

        // Unauthenticated client reconnects and tries Shutdown
        let mut rogue = DebugIpcClient::connect_unauthenticated(addr).expect("rogue connect");
        rogue.send_command(&DebugCommand::Shutdown).expect("send");
        let mut rejected = false;
        for _ in 0..100 {
            match server.poll_command() {
                Err(DebugIpcError::Unauthorized(_)) => {
                    rejected = true;
                    break;
                }
                Ok(Some(cmd)) => panic!("reconnected rogue client inherited auth: {cmd:?}"),
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(5)),
                Err(other) => panic!("unexpected error: {other:?}"),
            }
        }
        assert!(rejected, "reconnected unauthenticated client must be rejected");
    }

    #[test]
    fn oversized_frame_triggers_oom_dos_cap_and_disconnects() {
        let mut server = DebugIpcServer::bind("127.0.0.1:0").expect("server binds");
        let addr = server.local_addr().expect("local addr");

        let mut raw_stream = TcpStream::connect(addr).expect("raw tcp connect");
        let _ = raw_stream.set_nodelay(true);

        // Stream 1 MiB + 4 KiB without a newline in chunks on a background thread
        // so the server's non-blocking poll drains it and hits MAX_IPC_FRAME_BYTES.
        let writer = std::thread::spawn(move || {
            let chunk = vec![b'A'; 16 * 1024];
            for _ in 0..70 {
                if raw_stream.write_all(&chunk).is_err() {
                    break;
                }
            }
            let _ = raw_stream.flush();
        });

        let mut saw_too_large = false;
        for _ in 0..400 {
            match server.poll_command() {
                Err(DebugIpcError::FrameTooLarge { size, limit }) => {
                    assert!(size > MAX_IPC_FRAME_BYTES);
                    assert_eq!(limit, MAX_IPC_FRAME_BYTES);
                    saw_too_large = true;
                    break;
                }
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(2)),
                Ok(Some(cmd)) => panic!("garbage bytes parsed as command: {cmd:?}"),
                Err(other) => panic!("expected FrameTooLarge, got {other:?}"),
            }
        }
        let _ = writer.join();
        assert!(saw_too_large, "oversized frame must trigger FrameTooLarge");
        assert!(
            !server.is_client_connected(),
            "abusive client must be disconnected after FrameTooLarge"
        );
    }

    #[test]
    fn resolve_session_token_validates_env_and_generates_when_absent() {
        let generated = resolve_session_token_from(Err(std::env::VarError::NotPresent))
            .expect("generates token when env unset");
        assert_eq!(generated.len(), SESSION_TOKEN_BYTES * 2);

        let valid = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
        assert_eq!(
            resolve_session_token_from(Ok(valid.into())).expect("accepts valid token"),
            valid
        );

        for bad in [
            "",
            "too-short",
            "0123456789abcdef0123456789abcdef with space",
            "0123456789abcdef0123456789abcdef\nnewline",
        ] {
            let err = resolve_session_token_from(Ok(bad.into()))
                .expect_err("invalid env token must fail closed");
            assert!(
                matches!(err, DebugIpcError::Protocol(_)),
                "expected Protocol error for {bad:?}, got {err:?}"
            );
        }

        let err_utf8 = resolve_session_token_from(Err(std::env::VarError::NotUnicode(
            std::ffi::OsString::from("bad"),
        )))
        .expect_err("non-utf8 env token must fail closed");
        assert!(matches!(err_utf8, DebugIpcError::Protocol(_)));
    }

    #[test]
    fn bind_with_token_and_token_file_handoff_authenticate_external_clients() {
        let shared = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
        assert!(matches!(
            DebugIpcServer::bind_with_token("127.0.0.1:0", "weak"),
            Err(DebugIpcError::Protocol(_))
        ));

        let mut server =
            DebugIpcServer::bind_with_token("127.0.0.1:0", shared).expect("bind with token");
        assert_eq!(server.session_token(), shared);
        let addr = server.local_addr().expect("local addr");

        let unique = format!(
            "foreplay-debug-ipc-token-test-{}-{}",
            std::process::id(),
            addr.port()
        );
        let token_path = std::env::temp_dir().join(unique);
        server
            .write_session_token_file(&token_path)
            .expect("write token file");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&token_path)
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "token file must be owner-only (0600)");
        }

        let loaded = read_session_token_file(&token_path).expect("read token file");
        assert_eq!(loaded, shared);

        let mut client =
            DebugIpcClient::connect_with_token(addr, loaded).expect("connect with file token");
        client.send_command(&DebugCommand::Pause).expect("send pause");
        let mut received = None;
        for _ in 0..100 {
            if let Some(cmd) = server.poll_command().expect("poll") {
                received = Some(cmd);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(received, Some(DebugCommand::Pause));
        assert!(server.is_client_authenticated());

        #[cfg(unix)]
        {
            let link_path = token_path.with_extension("symlink");
            let _ = std::fs::remove_file(&link_path);
            std::os::unix::fs::symlink(&token_path, &link_path).expect("create symlink");
            let sym_err = server
                .write_session_token_file(&link_path)
                .expect_err("symlink token file must be rejected");
            assert!(matches!(sym_err, DebugIpcError::Io(_)));
            let _ = std::fs::remove_file(&link_path);
        }

        drop(client);
        drop(server);
        assert!(
            !token_path.exists(),
            "token file must be removed when DebugIpcServer drops"
        );
    }

    #[test]
    fn steady_state_reusable_buffers_have_zero_capacity_churn() {
        let mut server = DebugIpcServer::bind("127.0.0.1:0").expect("server binds");
        let addr = server.local_addr().expect("local addr");
        let mut client = DebugIpcClient::connect(addr).expect("client connects");

        // Warmup roundtrip
        client.send_command(&DebugCommand::Ping).expect("send");
        for _ in 0..100 {
            if server.poll_command().expect("poll").is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        server.send_event(&DebugEvent::Pong).expect("send pong");
        assert_eq!(client.read_event().expect("read"), DebugEvent::Pong);

        let read_cap_before = server.read_buffer_capacity();
        let write_cap_before = server.write_buffer_capacity();

        for i in 0..64 {
            client
                .send_command(&DebugCommand::SetFeelKnob {
                    name: "jump_gravity".into(),
                    value: 20.0 + f64::from(i),
                })
                .expect("send");
            let mut got = None;
            for _ in 0..100 {
                if let Some(cmd) = server.poll_command().expect("poll") {
                    got = Some(cmd);
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(got.is_some());
            server
                .send_event(&DebugEvent::Ack {
                    message: "ok".into(),
                })
                .expect("send ack");
            assert!(matches!(client.read_event().expect("read"), DebugEvent::Ack { .. }));
        }

        assert_eq!(server.read_buffer_capacity(), read_cap_before);
        assert_eq!(server.write_buffer_capacity(), write_cap_before);
    }
}
