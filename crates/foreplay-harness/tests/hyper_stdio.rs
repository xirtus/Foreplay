// SPDX-License-Identifier: GPL-3.0-only
//! Exercise actual framing, silence on notifications and CLI parity.
use serde_json::{Value, json};
use std::{
    io::Write,
    process::{Command, Stdio},
};

const EXE: &str = env!("CARGO_BIN_EXE_foreplay-harness");

fn cli(args: &[&str]) -> Value {
    let result = Command::new(EXE).arg("hyper").args(args).output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&result.stdout).unwrap()
}

#[test]
fn restricted_mcp_and_cli_agree() {
    let mut child = Command::new(EXE)
        .args(["hyper", "mcp-stdio"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let tools = [
        ("hyper.scorecard", json!({"id":93}), vec!["scorecard", "93"]),
        (
            "hyper.inspect",
            json!({"scene":"last_beacon"}),
            vec!["inspect", "last_beacon"],
        ),
        (
            "hyper.inspect",
            json!({"scene":"combat_arena"}),
            vec!["inspect", "combat_arena"],
        ),
        ("hyper.smoke", json!({}), vec!["smoke"]),
        ("project.capabilities", json!({}), vec!["capabilities"]),
        (
            "project.context",
            json!({"scene":"last_beacon","nodes":["2:1"],"details":true}),
            vec!["context", "last_beacon", "2:1", "--details"],
        ),
    ];
    for request in [
        json!({"jsonrpc":"2.0","id":"open","method":"initialize","params":{"protocolVersion":"2025-06-18"}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        json!({"jsonrpc":"2.0","id":"list","method":"tools/list"}),
        json!({"jsonrpc":"2.0","id":"denied","method":"foreplay/export_project","params":{}}),
    ] {
        writeln!(input, "{request}").unwrap();
    }
    for (i, (name, arguments, _)) in tools.iter().enumerate() {
        let req = json!({"jsonrpc":"2.0","id":i,"method":"tools/call","params":{"name":name,"arguments":arguments}});
        writeln!(input, "{req}").unwrap();
    }
    drop(input);
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rows: Vec<Value> = std::str::from_utf8(&out.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 3 + tools.len());
    assert_eq!(rows[0]["id"], "open");
    assert_eq!(rows[1]["result"]["tools"].as_array().unwrap().len(), 6);
    assert_eq!(rows[2]["error"]["code"], -32601);
    for (i, (_, _, args)) in tools.iter().enumerate() {
        let row = &rows[3 + i];
        assert_eq!(row["id"], i);
        let result = &row["result"];
        assert_eq!(result["isError"], false, "{row}");
        let expected = cli(args);
        assert_eq!(result["structuredContent"], expected);
        if expected["markdown"].is_string() {
            assert_eq!(result["content"][0]["text"], expected["markdown"]);
            continue;
        }
        let as_text: Value =
            serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(as_text, expected);
    }
}
