//! OSC input and a stdio MCP adapter for the running sandbox.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{self, BufRead, Read, Write},
    time::{Duration, Instant},
};

pub const OSC_PORT: u16 = 17_470;
pub const COMMAND_PORT: u16 = 17_471;
pub(crate) const FILE_REPLY_TIMEOUT: Duration = Duration::from_secs(20);
pub(crate) type Controls = BTreeMap<String, f32>;
pub(crate) type Reply = Result<Value, String>;

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Command {
    ListLibrary,
    PreparePerson {
        character_id: String,
    },
    AddPerson {
        character_id: String,
        scene: usize,
    },
    Inspect,
    CheckCharacterFiles,
    ExportScene {
        target: String,
        revision: u64,
        path: String,
    },
    OpenScene {
        path: String,
    },
    OpenControlTake {
        target: String,
        revision: u64,
        path: String,
    },
    SeekControlTake {
        target: String,
        revision: u64,
        frame: i32,
    },
    RecordControlTakeFrame {
        target: String,
        revision: u64,
    },
    Set {
        target: String,
        revision: u64,
        #[serde(deserialize_with = "read_controls")]
        controls: Controls,
    },
    Commit {
        target: String,
        revision: u64,
    },
    UndoCommit {
        target: String,
        revision: u64,
    },
    Reset {
        target: String,
        revision: u64,
    },
}

fn read_controls<'de, D: serde::Deserializer<'de>>(decoder: D) -> Result<Controls, D::Error> {
    // JSON numbers survive Serde's enum field buffering under arbitrary_precision.
    let values = BTreeMap::<String, serde_json::Number>::deserialize(decoder)?;
    values
        .into_iter()
        .map(|(key, number)| {
            let value = number
                .as_f64()
                .map(|value| value as f32)
                .filter(|value| value.is_finite())
                .ok_or_else(|| serde::de::Error::custom(format!("{key} needs a finite number")))?;
            Ok((key, value))
        })
        .collect()
}

pub(crate) fn osc_packet(packet: &[u8]) -> Vec<(&str, f32)> {
    let mut messages = Vec::new();
    if parse_packet(packet, 0, &mut messages).is_none() {
        messages.clear();
    }
    messages
}

fn string(packet: &[u8]) -> Option<(&str, &[u8])> {
    let end = packet.iter().position(|&byte| byte == 0)?;
    let padded = (end + 4) & !3;
    if packet.get(end..padded)?.iter().any(|&byte| byte != 0) {
        return None;
    }
    Some((std::str::from_utf8(&packet[..end]).ok()?, &packet[padded..]))
}

fn parse_packet<'a>(packet: &'a [u8], depth: u8, messages: &mut Vec<(&'a str, f32)>) -> Option<()> {
    if depth > 4 || messages.len() >= 128 {
        return None;
    }
    let (address, rest) = string(packet)?;
    if address == "#bundle" {
        let mut elements = rest.get(8..)?;
        while !elements.is_empty() {
            let size = u32::from_be_bytes(elements.get(..4)?.try_into().ok()?) as usize;
            let tail = elements.get(4..)?;
            parse_packet(tail.get(..size)?, depth + 1, messages)?;
            elements = tail.get(size..)?;
        }
        return Some(());
    }
    if !address.starts_with('/') {
        return None;
    }
    let (tag, value) = string(rest)?;
    let weight = match tag {
        ",f" => f32::from_be_bytes(value.try_into().ok()?),
        ",i" => i32::from_be_bytes(value.try_into().ok()?) as f32,
        ",d" => f64::from_be_bytes(value.try_into().ok()?) as f32,
        _ => return Some(()),
    };
    if weight.is_finite() {
        messages.push((address, weight));
    }
    Some(())
}

fn target_schema(extra: Value) -> Value {
    let mut properties = json!({
        "target":{"type":"string","description":"Selection token from persona_inspect"},
        "revision":{"type":"integer","minimum":0,"description":"Current revision from persona_inspect or the previous edit"}
    });
    let mut required = vec!["target", "revision"];
    if !extra.is_null() {
        properties["controls"] = extra;
        required.push("controls");
    }
    json!({"type":"object","properties":properties,"required":required,"additionalProperties":false})
}

fn tools() -> Value {
    json!({"tools":[
        {"name":"persona_list_library","description":"List local characters that can be added from the sandbox Character Library.",
         "inputSchema":{"type":"object","properties":{},"additionalProperties":false}},
        {"name":"persona_add_person","description":"Place a Character Library entry as one undoable scene edit, select it, and return its live controls.",
         "inputSchema":{"type":"object","properties":{"character_id":{"type":"string","description":"Character ID from persona_list_library"}},"required":["character_id"],"additionalProperties":false}},
        {"name":"persona_inspect","description":"Inspect the selected sandbox person and its live control names, bounds, OSC addresses and values.",
         "inputSchema":{"type":"object","properties":{},"additionalProperties":false}},
        {"name":"persona_check_character_files","description":"Recheck character sources, pinned revisions and control takes in the active scene after restoring missing files.",
         "inputSchema":{"type":"object","properties":{},"additionalProperties":false}},
        {"name":"persona_set_controls","description":"Preview face and body changes on the selected sandbox person.",
         "inputSchema":target_schema(json!({"type":"object","additionalProperties":{"type":"number"},"minProperties":1,"maxProperties":64}))},
        {"name":"persona_commit","description":"Save the selected person's current preview controls as one undoable scene edit.",
         "inputSchema":target_schema(Value::Null)},
        {"name":"persona_undo_commit","description":"Undo the latest committed Persona control edit for the selected character. Leaves other history untouched.",
         "inputSchema":target_schema(Value::Null)},
        {"name":"persona_export_scene","description":"Export the active scene and its committed revisions to a new local portable folder.",
         "inputSchema":{"type":"object","properties":{"target":{"type":"string"},"revision":{"type":"integer","minimum":0},"path":{"type":"string","description":"New absolute local folder"}},"required":["target","revision","path"],"additionalProperties":false}},
        {"name":"persona_open_scene","description":"Open a local .fscn scene in a tab after checking its pinned character files.",
         "inputSchema":{"type":"object","properties":{"path":{"type":"string","description":"Absolute .fscn file path"}},"required":["path"],"additionalProperties":false}},
        {"name":"persona_open_control_take","description":"Open a local Houdini or GNM take and preview its first frame on the selected person.",
         "inputSchema":{"type":"object","properties":{"target":{"type":"string"},"revision":{"type":"integer","minimum":0},"path":{"type":"string","description":"Absolute local take path"}},"required":["target","revision","path"],"additionalProperties":false}},
        {"name":"persona_seek_control_take","description":"Pause the loaded take and preview its authored frame number.",
         "inputSchema":{"type":"object","properties":{"target":{"type":"string"},"revision":{"type":"integer","minimum":0},"frame":{"type":"integer"}},"required":["target","revision","frame"],"additionalProperties":false}},
        {"name":"persona_record_control_take_frame","description":"Save the selected person's current values for the loaded take's channels at its playhead, and attach the revised take to the open scene as one undoable edit.",
         "inputSchema":target_schema(Value::Null)},
        {"name":"persona_reset_preview","description":"Discard uncommitted preview controls on the selected person.",
         "inputSchema":target_schema(Value::Null)}
    ]})
}

fn exchange(port: u16, command: &Command) -> Reply {
    let data = serde_json::to_vec(command).map_err(|e| e.to_string())?;
    let reply = match command {
        Command::CheckCharacterFiles
        | Command::ExportScene { .. }
        | Command::OpenScene { .. }
        | Command::OpenControlTake { .. }
        | Command::RecordControlTakeFrame { .. } => {
            foreplay_platform::local_control::request_local_control_with_reply_timeout(
                port,
                &data,
                FILE_REPLY_TIMEOUT + Duration::from_secs(2),
            )
        }
        _ => foreplay_platform::local_control::request_local_control(port, &data),
    }
    .map_err(|error| {
        format!("Open Foreplay Sandbox and enable live controls on TCP {port}: {error}")
    })?;
    serde_json::from_slice(&reply).map_err(|e| e.to_string())?
}

fn add_person(port: u16, character_id: String) -> Reply {
    let prepare = Command::PreparePerson {
        character_id: character_id.clone(),
    };
    let mut state = exchange(port, &prepare)?;
    let scene = state["scene"]
        .as_u64()
        .and_then(|index| usize::try_from(index).ok())
        .ok_or("The sandbox did not identify the active scene.")?;
    let limit = Instant::now() + Duration::from_secs(45);
    while state["ready"] != true {
        if Instant::now() >= limit {
            return Err("Character loading is still in progress. No person was placed. Try again when the asset is ready.".into());
        }
        std::thread::sleep(Duration::from_millis(150));
        state = exchange(port, &prepare)?;
        if state["scene"].as_u64() != Some(scene as u64) {
            return Err("The active scene changed while loading the character.".into());
        }
    }
    exchange(
        port,
        &Command::AddPerson {
            character_id,
            scene,
        },
    )
}

fn call(port: u16, params: &Value) -> Reply {
    let action = match params["name"].as_str() {
        Some("persona_list_library") => "list_library",
        Some("persona_add_person") => "prepare_person",
        Some("persona_inspect") => "inspect",
        Some("persona_check_character_files") => "check_character_files",
        Some("persona_set_controls") => "set",
        Some("persona_commit") => "commit",
        Some("persona_undo_commit") => "undo_commit",
        Some("persona_export_scene") => "export_scene",
        Some("persona_open_scene") => "open_scene",
        Some("persona_open_control_take") => "open_control_take",
        Some("persona_seek_control_take") => "seek_control_take",
        Some("persona_record_control_take_frame") => "record_control_take_frame",
        Some("persona_reset_preview") => "reset",
        _ => return Err("Unknown Persona tool".into()),
    };
    let mut arguments = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let properties = arguments
        .as_object_mut()
        .ok_or("Tool arguments must be an object")?;
    properties.insert("action".into(), json!(action));
    let command: Command = serde_json::from_value(arguments).map_err(|e| e.to_string())?;
    match command {
        Command::PreparePerson { character_id } => add_person(port, character_id),
        command => exchange(port, &command),
    }
}

fn handle(port: u16, request: Value) -> Option<Value> {
    let id = request.get("id")?.clone();
    let send = |result: Value| json!({"jsonrpc":"2.0","id":id,"result":result});
    let invalid = || json!({"jsonrpc":"2.0","id":id,"error":{"code":-32600,"message":"Invalid JSON-RPC request"}});
    if request["jsonrpc"] != "2.0" {
        return Some(invalid());
    }
    Some(match request["method"].as_str() {
        Some("initialize") => {
            let proposed = request["params"]["protocolVersion"].as_str();
            let versions = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];
            let version = proposed
                .filter(|version| versions.contains(version))
                .unwrap_or(versions[3]);
            send(
                json!({"protocolVersion":version, "capabilities":{"tools":{"listChanged":false}},
                "serverInfo":{"name":"foreplay-persona-live","version":env!("CARGO_PKG_VERSION")}}),
            )
        }
        Some("ping") => send(json!({})),
        Some("tools/list") => send(tools()),
        Some("tools/call") => match call(port, &request["params"]) {
            Ok(data) => send(
                json!({"content":[{"type":"text","text":data.to_string()}],"structuredContent":data}),
            ),
            Err(message) => {
                send(json!({"isError":true,"content":[{"type":"text","text":message}]}))
            }
        },
        Some(_) => {
            json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"Method not found"}})
        }
        None => invalid(),
    })
}

pub fn serve_mcp(port: u16) -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut line = Vec::new();
    loop {
        line.clear();
        if (&mut input).take(65_537).read_until(b'\n', &mut line)? == 0 {
            break;
        }
        if line.len() > 65_536 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "MCP line exceeds 64 KiB",
            ));
        }
        let response = match serde_json::from_slice(&line) {
            Ok(request) => handle(port, request),
            Err(_) => Some(
                json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}),
            ),
        };
        if let Some(response) = response {
            writeln!(output, "{response}")?;
            output.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn packet(address: &str, value: f32) -> Vec<u8> {
        let mut bytes = address.as_bytes().to_vec();
        bytes.resize((bytes.len() + 4) & !3, 0);
        bytes.extend_from_slice(b",f\0\0");
        bytes.extend_from_slice(&value.to_be_bytes());
        bytes
    }

    #[test]
    fn osc_validates_padding_and_unpacks_bundles() {
        let single = packet("/persona/active/face/blink", 0.5);
        assert_eq!(osc_packet(&single), [("/persona/active/face/blink", 0.5)]);
        let mut bundle = b"#bundle\0\0\0\0\0\0\0\0\x01".to_vec();
        bundle.extend_from_slice(&(single.len() as u32).to_be_bytes());
        bundle.extend_from_slice(&single);
        assert_eq!(osc_packet(&bundle), osc_packet(&single));
        assert!(osc_packet(&bundle[..bundle.len() - 1]).is_empty());
        assert!(osc_packet(&packet("/persona/active/body/waist", f32::INFINITY)).is_empty());
    }
}
