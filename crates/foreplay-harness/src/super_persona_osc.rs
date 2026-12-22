//! Minimal UDP/OSC transport for the harness SuperPersona shared facade.
//!
//! The endpoint carries no program state of its own. It decodes one typed OSC
//! message, validates that its target token equals the persistent
//! `SuperPersonaMcp` selection snapshot token, and routes the command through
//! [`crate::super_persona_mcp::dispatch`]. Every successful request uses the
//! existing `SuperPersonaProgram` CAS/revision path and returns that real
//! outcome (including its `CommitReceipt`). A stale `expected_revision` is
//! rejected by the same `super_persona_set_title` / `super_persona_undo`
//! dispatcher used by JSON-RPC/MCP.
//!
//! Wire protocol (typed OSC 1.0 message, one message per UDP datagram):
//!
//! ```text
//! address: /super_persona/<selection_token>/set_title
//! args:    int32 expected_revision, string title
//! type:    ,is
//!
//! address: /super_persona/<selection_token>/undo
//! args:    int32 expected_revision
//! type:    ,i
//! ```
//!
//! The selection token is returned by `super_persona_select_character` (and
//! `super_persona_get_selection`); it is a deterministic digest of the full
//! persistent `SuperPersonaSelection` snapshot. Reselecting after a revision
//! change yields a new token. The selection snapshot is the only target state
//! used: no parallel selected character or program is stored here.

use std::net::{SocketAddr, ToSocketAddrs, UdpSocket};

use serde_json::{Value, json};

use crate::super_persona_mcp::{SuperPersonaMcp, dispatch, selection_target_token};

/// Root address for SuperPersona OSC messages.
pub const SUPER_PERSONA_OSC_ROOT: &str = "/super_persona/";
/// Maximum one-datagram UDP payload accepted by the endpoint.
pub const MAX_SUPER_PERSONA_OSC_PACKET_BYTES: usize = 65_535;

const DEFAULT_METHOD: &str = "super_persona_osc";

/// A decoded OSC argument. Only the fundamental OSC 1.0 numeric/string/blob
/// tags are accepted; unknown tags are a typed parse error.
#[derive(Clone, Debug, PartialEq)]
pub enum SuperPersonaOscArgument {
    Int(i32),
    Float(f32),
    Double(f64),
    String(String),
    Blob(Vec<u8>),
}

/// One decoded SuperPersona OSC message.
#[derive(Clone, Debug, PartialEq)]
pub struct SuperPersonaOscMessage {
    pub address: String,
    pub arguments: Vec<SuperPersonaOscArgument>,
}

fn osc_error(message: impl Into<String>) -> String {
    format!("{DEFAULT_METHOD}: {}", message.into())
}

fn pack_osc_string(text: &str) -> Result<Vec<u8>, String> {
    if text.contains('\0') {
        return Err(osc_error("OSC strings must not contain NUL"));
    }
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    Ok(bytes)
}

fn encode_message(address: &str, type_tag: &str, argument_bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut message = pack_osc_string(address)?;
    message.extend(pack_osc_string(type_tag)?);
    message.extend_from_slice(argument_bytes);
    Ok(message)
}

fn validate_address_segment(segment: &str, what: &str) -> Result<(), String> {
    if segment.is_empty()
        || !segment
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(osc_error(format!("invalid OSC {what} '{segment}'")));
    }
    Ok(())
}

/// Encodes a real UDP OSC `set_title` request for the selected target token.
///
/// The expected revision is a signed OSC int32 argument followed by the
/// title as an OSC string (`type tag ,is`). Revisions above `i32::MAX` are
/// rejected here because OSC int32 cannot represent them.
pub fn encode_super_persona_set_title(
    target_token: &str,
    expected_revision: u64,
    title: &str,
) -> Result<Vec<u8>, String> {
    validate_address_segment(target_token, "target token")?;
    let revision = i32::try_from(expected_revision)
        .map_err(|_| osc_error("expected_revision exceeds OSC int32"))?;
    let address = format!("{SUPER_PERSONA_OSC_ROOT}{target_token}/set_title");
    let mut arguments = revision.to_be_bytes().to_vec();
    arguments.extend(pack_osc_string(title)?);
    encode_message(&address, ",is", &arguments)
}

/// Encodes a real UDP OSC `undo` request for the selected target token.
/// The expected revision is a signed OSC int32 argument (`type tag ,i`).
pub fn encode_super_persona_undo(
    target_token: &str,
    expected_revision: u64,
) -> Result<Vec<u8>, String> {
    validate_address_segment(target_token, "target token")?;
    let revision = i32::try_from(expected_revision)
        .map_err(|_| osc_error("expected_revision exceeds OSC int32"))?;
    let address = format!("{SUPER_PERSONA_OSC_ROOT}{target_token}/undo");
    encode_message(&address, ",i", &revision.to_be_bytes())
}

fn read_osc_string(packet: &[u8], offset: &mut usize) -> Result<String, String> {
    if *offset >= packet.len() {
        return Err(osc_error("truncated OSC string"));
    }
    let relative_end = packet[*offset..]
        .iter()
        .position(|byte| *byte == 0)
        .ok_or_else(|| osc_error("unterminated OSC string"))?;
    let end = *offset + relative_end;
    let text = std::str::from_utf8(&packet[*offset..end])
        .map_err(|_| osc_error("OSC string is not UTF-8"))?
        .to_string();
    let padded = (end - *offset + 1 + 3) & !3;
    let next = *offset + padded;
    if next > packet.len() {
        return Err(osc_error("truncated padded OSC string"));
    }
    if packet[end + 1..next].iter().any(|byte| *byte != 0) {
        return Err(osc_error("OSC string has non-zero padding"));
    }
    *offset = next;
    Ok(text)
}

fn read_osc_bytes<'a>(
    packet: &'a [u8],
    offset: &mut usize,
    count: usize,
) -> Result<&'a [u8], String> {
    let end = offset
        .checked_add(count)
        .ok_or_else(|| osc_error("OSC argument offset overflow"))?;
    let bytes = packet
        .get(*offset..end)
        .ok_or_else(|| osc_error("truncated OSC argument"))?;
    *offset = end;
    Ok(bytes)
}

/// Decodes one bounded OSC 1.0 message. Bundles are deliberately rejected:
/// this endpoint accepts exactly one typed command per UDP datagram.
pub fn decode_super_persona_osc_packet(packet: &[u8]) -> Result<SuperPersonaOscMessage, String> {
    if packet.is_empty() {
        return Err(osc_error("empty OSC packet"));
    }
    if packet.len() > MAX_SUPER_PERSONA_OSC_PACKET_BYTES {
        return Err(osc_error("OSC packet exceeds its byte bound"));
    }
    let mut offset = 0usize;
    let address = read_osc_string(packet, &mut offset)?;
    if address == "#bundle" {
        return Err(osc_error("OSC bundles are not supported; send one message"));
    }
    if !address.starts_with(SUPER_PERSONA_OSC_ROOT) {
        return Err(osc_error(format!(
            "OSC address '{address}' is not a SuperPersona command"
        )));
    }
    let type_tag = read_osc_string(packet, &mut offset)?;
    let Some(tags) = type_tag.strip_prefix(',') else {
        return Err(osc_error("OSC type tag string must start with ','"));
    };
    let mut arguments = Vec::new();
    for tag in tags.bytes() {
        match tag {
            b'i' => {
                let bytes = read_osc_bytes(packet, &mut offset, 4)?;
                arguments.push(SuperPersonaOscArgument::Int(i32::from_be_bytes(
                    bytes.try_into().expect("4-byte int"),
                )));
            }
            b'f' => {
                let bytes = read_osc_bytes(packet, &mut offset, 4)?;
                arguments.push(SuperPersonaOscArgument::Float(f32::from_be_bytes(
                    bytes.try_into().expect("4-byte float"),
                )));
            }
            b'd' => {
                let bytes = read_osc_bytes(packet, &mut offset, 8)?;
                arguments.push(SuperPersonaOscArgument::Double(f64::from_be_bytes(
                    bytes.try_into().expect("8-byte double"),
                )));
            }
            b's' => arguments.push(SuperPersonaOscArgument::String(read_osc_string(
                packet,
                &mut offset,
            )?)),
            b'b' => {
                let length_bytes = read_osc_bytes(packet, &mut offset, 4)?;
                let length = i32::from_be_bytes(length_bytes.try_into().expect("4-byte length"));
                if length < 0 {
                    return Err(osc_error("OSC blob length is negative"));
                }
                let blob = read_osc_bytes(packet, &mut offset, length as usize)?;
                let pad = (4 - (blob.len() % 4)) % 4;
                let _padding = read_osc_bytes(packet, &mut offset, pad)?;
                if _padding.iter().any(|byte| *byte != 0) {
                    return Err(osc_error("OSC blob has non-zero padding"));
                }
                arguments.push(SuperPersonaOscArgument::Blob(blob.to_vec()));
            }
            other => {
                return Err(osc_error(format!(
                    "unsupported OSC argument type tag '{}'",
                    other as char
                )));
            }
        }
    }
    if offset != packet.len() {
        return Err(osc_error("OSC packet has trailing bytes"));
    }
    Ok(SuperPersonaOscMessage { address, arguments })
}

fn expected_revision_argument(arguments: &[SuperPersonaOscArgument]) -> Result<u64, String> {
    match arguments.first() {
        Some(SuperPersonaOscArgument::Int(revision)) if *revision >= 0 => Ok(*revision as u64),
        Some(SuperPersonaOscArgument::Int(_)) => {
            Err(osc_error("expected_revision must be non-negative"))
        }
        Some(_) => Err(osc_error(
            "first argument must be typed OSC int32 expected_revision",
        )),
        None => Err(osc_error("missing typed expected_revision argument")),
    }
}

/// Decodes and dispatches one SuperPersona OSC message against the same
/// `SuperPersonaMcp` selection/session and program CAS path used by JSON-RPC
/// and MCP. It returns the canonical dispatch outcome plus `transport: "osc"`
/// and `target_token`. Errors are deterministic strings and never mutate.
pub fn dispatch_super_persona_osc_packet(
    state: &SuperPersonaMcp,
    packet: &[u8],
) -> Result<Value, String> {
    let message = decode_super_persona_osc_packet(packet)?;
    let rest = message
        .address
        .strip_prefix(SUPER_PERSONA_OSC_ROOT)
        .expect("decoder checked SuperPersona prefix");
    let (target_token, command) = rest
        .split_once('/')
        .ok_or_else(|| osc_error("address needs <selection_token>/<command>"))?;
    if target_token.is_empty() || command.is_empty() || command.contains('/') {
        return Err(osc_error("OSC address needs one token and one command"));
    }
    validate_address_segment(target_token, "target token")?;
    let selection = state.load_selection(DEFAULT_METHOD)?.ok_or_else(|| {
        osc_error("no character is selected; call super_persona_select_character first")
    })?;
    let current_token = selection_target_token(&selection);
    if target_token != current_token {
        return Err(osc_error(
            "stale or unknown target token; select the character/revision again",
        ));
    }
    let expected_revision = expected_revision_argument(&message.arguments)?;
    let mut outcome = match command {
        "set_title" => {
            let title = match message.arguments.as_slice() {
                [
                    SuperPersonaOscArgument::Int(_),
                    SuperPersonaOscArgument::String(title),
                ] => title.clone(),
                _ => {
                    return Err(osc_error(
                        "set_title requires exactly: int32 expected_revision, string title",
                    ));
                }
            };
            dispatch(
                state,
                "super_persona_set_title",
                &json!({
                    "path": selection.project_path,
                    "expected_revision": expected_revision,
                    "title": title,
                }),
            )?
        }
        "undo" => {
            if message.arguments.len() != 1 {
                return Err(osc_error("undo requires exactly: int32 expected_revision"));
            }
            dispatch(
                state,
                "super_persona_undo",
                &json!({
                    "path": selection.project_path,
                    "expected_revision": expected_revision,
                }),
            )?
        }
        other => {
            return Err(osc_error(format!(
                "unknown SuperPersona OSC command '{other}'"
            )));
        }
    };
    if let Value::Object(ref mut object) = outcome {
        object.insert("transport".to_string(), Value::String("osc".to_string()));
        object.insert(
            "target_token".to_string(),
            Value::String(target_token.to_string()),
        );
        object.insert(
            "osc_command".to_string(),
            Value::String(command.to_string()),
        );
    }
    Ok(outcome)
}

/// A bound UDP socket driven synchronously by its caller. It owns no
/// SuperPersona state: `recv_and_apply` requires the live shared
/// [`SuperPersonaMcp`] and routes through its selected target and dispatcher.
#[derive(Debug)]
pub struct SuperPersonaOscEndpoint {
    socket: UdpSocket,
}

impl SuperPersonaOscEndpoint {
    /// Binds a configurable UDP port on IPv4 loopback (127.0.0.1).
    /// Port 0 asks the OS for an ephemeral port, readable via `local_addr`.
    pub fn bind_loopback(port: u16) -> Result<Self, String> {
        let address = SocketAddr::from(([127, 0, 0, 1], port));
        Self::bind(address)
    }

    /// Binds an explicit `ToSocketAddrs` address. Callers that want the
    /// required loopback-only surface should prefer `bind_loopback`.
    pub fn bind(address: impl ToSocketAddrs) -> Result<Self, String> {
        let socket = UdpSocket::bind(address)
            .map_err(|error| osc_error(format!("cannot bind UDP socket: {error}")))?;
        Ok(Self { socket })
    }

    /// The actual bound address (useful with ephemeral port 0).
    pub fn local_addr(&self) -> Result<SocketAddr, String> {
        self.socket
            .local_addr()
            .map_err(|error| osc_error(format!("cannot read local UDP address: {error}")))
    }

    /// Blocks for one UDP datagram, then decodes and dispatches it against
    /// `state`. The datagram is consumed even when it is invalid.
    pub fn recv_and_apply(&self, state: &SuperPersonaMcp) -> Result<Value, String> {
        let mut buffer = vec![0u8; MAX_SUPER_PERSONA_OSC_PACKET_BYTES];
        let (length, _peer) = self
            .socket
            .recv_from(&mut buffer)
            .map_err(|error| osc_error(format!("cannot receive UDP packet: {error}")))?;
        dispatch_super_persona_osc_packet(state, &buffer[..length])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::super_persona_mcp::dispatch;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};
    use super_persona::{
        CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance, SuperPersonaProgram,
    };

    fn glb(json: &[u8]) -> Vec<u8> {
        let json_len = json.len().next_multiple_of(4);
        let mut bytes = b"glTF".to_vec();
        bytes.extend(2_u32.to_le_bytes());
        bytes.extend((20 + json_len as u32).to_le_bytes());
        bytes.extend((json_len as u32).to_le_bytes());
        bytes.extend(b"JSON");
        bytes.extend(json);
        bytes.resize(20 + json_len, b' ');
        bytes
    }

    #[test]
    fn super_persona_osc_set_title_undo_loopback_roundtrip() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "foreplay_super_persona_osc_{}_{}",
            std::process::id(),
            nanos
        ));
        let project_dir = root.join("project");
        fs::create_dir_all(&project_dir).expect("project dir");
        let project_path = SuperPersonaProgram::new_project("OSC endpoint project")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let source = root.join("Assets/Hero GLB.glb");
        fs::create_dir_all(source.parent().expect("source parent")).expect("asset dir");
        fs::write(
            &source,
            glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"a"}}"#),
        )
        .expect("write GLB");
        let document_path = root.join("Hero.persona.json");
        CharacterDocument::create(
            &document_path,
            &source,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Humanoit,
                label: "OSC endpoint fixture".into(),
            },
        )
        .expect("create document");

        let mut state = SuperPersonaMcp::with_allowed_roots(vec![root.clone()]);
        state
            .set_selection_state_file(root.join("selection.json"))
            .expect("selection state file");
        let path_text = project_path.display().to_string();
        let attached = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path_text,
                "expected_revision": 0,
                "character_document_path": document_path.display().to_string()
            }),
        )
        .expect("attach document");
        assert_eq!(attached["receipt"]["new_revision"], 1);
        let selected = dispatch(
            &state,
            "super_persona_select_character",
            &json!({"path": path_text, "expected_revision": 1}),
        )
        .expect("select character");
        let token = selected["selection_token"]
            .as_str()
            .expect("selection token")
            .to_string();
        let fetched =
            dispatch(&state, "super_persona_get_selection", &json!({})).expect("get selection");
        assert_eq!(fetched["selection_token"], token);

        let endpoint = SuperPersonaOscEndpoint::bind_loopback(0).expect("bind OSC loopback");
        let address = endpoint.local_addr().expect("bound address");
        assert!(address.ip().is_loopback());
        let sender = UdpSocket::bind("127.0.0.1:0").expect("bind sender");

        let request = encode_super_persona_set_title(&token, 1, "OSC edited title")
            .expect("encode set_title");
        sender
            .send_to(&request, address)
            .expect("send OSC set_title");
        let outcome = endpoint
            .recv_and_apply(&state)
            .expect("receive OSC set_title");
        assert_eq!(outcome["success"], true);
        assert_eq!(outcome["transport"], "osc");
        assert_eq!(outcome["target_token"], token);
        assert_eq!(outcome["osc_command"], "set_title");
        assert_eq!(outcome["receipt"]["new_revision"], 2);
        assert_eq!(outcome["program"]["title"], "OSC edited title");
        let shown =
            dispatch(&state, "super_persona_show", &json!({})).expect("show default target");
        assert_eq!(shown["program"]["revision"], 2);
        assert_eq!(shown["program"]["title"], "OSC edited title");

        let before_stale = fs::read(&project_path).expect("project bytes");
        let stale_request = encode_super_persona_set_title(&token, 1, "stale OSC title")
            .expect("encode stale set_title");
        sender
            .send_to(&stale_request, address)
            .expect("send stale OSC set_title");
        let stale = endpoint
            .recv_and_apply(&state)
            .expect_err("stale OSC revision must reject");
        assert!(
            stale.contains("stale revision: expected 1, actual 2"),
            "{stale}"
        );
        assert_eq!(
            fs::read(&project_path).expect("unchanged after stale"),
            before_stale
        );
        let still = dispatch(&state, "super_persona_show", &json!({})).expect("show after stale");
        assert_eq!(still["program"]["revision"], 2);
        assert_eq!(still["program"]["title"], "OSC edited title");

        // Reselecting at the current revision yields a new target token.
        let reselected = dispatch(
            &state,
            "super_persona_select_character",
            &json!({"expected_revision": 2}),
        )
        .expect("reselect after OSC edit");
        let new_token = reselected["selection_token"]
            .as_str()
            .expect("new selection token")
            .to_string();
        assert_ne!(new_token, token);
        let old_token_request =
            encode_super_persona_set_title(&token, 2, "old token write").expect("encode old token");
        sender
            .send_to(&old_token_request, address)
            .expect("send old-token OSC request");
        let old_token = endpoint
            .recv_and_apply(&state)
            .expect_err("old target token must reject");
        assert!(old_token.contains("target token"), "{old_token}");
        assert_eq!(
            fs::read(&project_path).expect("unchanged after old token"),
            before_stale
        );

        let undo_request = encode_super_persona_undo(&new_token, 2).expect("encode OSC undo");
        sender
            .send_to(&undo_request, address)
            .expect("send OSC undo");
        let undone = endpoint.recv_and_apply(&state).expect("receive OSC undo");
        assert_eq!(undone["transport"], "osc");
        assert_eq!(undone["osc_command"], "undo");
        assert_eq!(undone["receipt"]["new_revision"], 3);
        assert_eq!(undone["receipt"]["actor"], "undo");
        assert_eq!(undone["program"]["title"], "OSC endpoint project");
        let final_show = dispatch(&state, "super_persona_show", &json!({})).expect("final show");
        assert_eq!(final_show["program"]["revision"], 3);
        assert_eq!(final_show["program"]["title"], "OSC endpoint project");
        let reopened = SuperPersonaProgram::open(&project_path).expect("reopen project");
        assert_eq!(reopened.revision(), 3);
        assert_eq!(reopened.title(), "OSC endpoint project");

        let _ = fs::remove_dir_all(&root);
    }
}
