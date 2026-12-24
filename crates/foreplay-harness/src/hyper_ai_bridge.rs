// SPDX-License-Identifier: GPL-3.0-only
//! Hyper `HyperAIStudioLite` selection-context serializer & 5-client MCP config generator
//! (Domain 14, Audit Row 93).
//!
//! Schema-first pure-Rust implementation from `HYPER_SPEC.md` Sheet 11
//! (Mirrors `Plugins/HyperAIStudioLite`: `HyperAIStudioFramework.h/.cpp`,
//! `HyperAIStudioLiteModule.cpp`, `HyperAIStudioLiteSetup.cpp`):
//! - Bounded read-only `HyperAiSelectionContext` enforcing `MAX_SELECTED_ITEMS = 16`,
//!   `MAX_PINNED_NODES = 8`, and `MAX_PREVIEW_BYTES = 16_384` (16 KiB) with deterministic
//!   truncation indicators.
//! - `McpClientConfigGenerator` emitting valid JSON configs for all 5 supported AI clients
//!   (`ClaudeDesktop`, `Cursor`, `Windsurf`, `VSCode`, `Antigravity`) pointing at
//!   `foreplay-harness mcp-stdio`.
//!
//! Licensed under `GPL-3.0-only` as part of `foreplay-harness`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// Maximum selected items captured in a single `HyperAiSelectionContext` (source cap: 16).
pub const MAX_SELECTED_ITEMS: usize = 16;

/// Maximum pinned nodes captured in a single `HyperAiSelectionContext` (source cap: 8).
pub const MAX_PINNED_NODES: usize = 8;

/// Maximum serialized preview budget in UTF-8 bytes (16 KiB = 16,384 bytes).
pub const MAX_PREVIEW_BYTES: usize = 16_384;

/// Maximum character length for per-item summaries / comments (mirrors 256-char source clip).
pub const MAX_SUMMARY_CHARS: usize = 256;

/// Truncation marker appended to clipped Markdown previews.
pub const MARKDOWN_TRUNCATION_MARKER: &str =
    "\n<!-- TRUNCATED: exceeded 16384-byte preview budget -->";

/// Classification of a selected item in the editor selection context.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum SelectionItemKind {
    #[default]
    Actor,
    Asset,
    Node,
}

/// Single read-only selected item (actor, asset, or IR node).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectedItem {
    /// Stable identifier (e.g. `"1:1"` or asset/actor id).
    pub id: String,
    /// Human-readable label.
    pub label: String,
    /// Item kind (`actor`, `asset`, or `node`).
    pub kind: SelectionItemKind,
    /// Class or resource type name.
    pub class_name: String,
    /// Safe relative/scene path.
    pub path: String,
    /// Optional short summary/comment (clipped to [`MAX_SUMMARY_CHARS`] chars).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

/// Pinned node entry captured alongside selection context (capped at [`MAX_PINNED_NODES`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedNode {
    /// Stable node identifier.
    pub node_id: String,
    /// Display title of the pinned node.
    pub title: String,
    /// Class/node type name.
    pub class_name: String,
    /// Number of pins/ports exposed on this node.
    pub pin_count: usize,
    /// Connected peer node IDs (canonically sorted, capped at [`MAX_PINNED_NODES`]).
    pub linked_ids: Vec<String>,
}

/// Result of serializing [`HyperAiSelectionContext`] within [`MAX_PREVIEW_BYTES`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedPreview {
    /// Serialized UTF-8 payload (strictly `<= MAX_PREVIEW_BYTES`).
    pub payload: String,
    /// Exact byte length of `payload`.
    pub byte_len: usize,
    /// `true` if any item, pin, or preview budget truncation occurred.
    pub truncated: bool,
    /// `true` specifically if the 16,384-byte preview budget caused clipping.
    pub preview_budget_truncated: bool,
}

/// Bounded, canonically ordered read-only selection context matching `HyperAIStudioLite` caps.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HyperAiSelectionContext {
    /// Active scene or workspace name.
    pub scene_name: String,
    /// Bounded selected items (max [`MAX_SELECTED_ITEMS`]).
    pub selected_items: Vec<SelectedItem>,
    /// Bounded pinned nodes (max [`MAX_PINNED_NODES`]).
    pub pinned_nodes: Vec<PinnedNode>,
    /// Total distinct selected items prior to capping.
    pub total_selected_items: usize,
    /// Total distinct pinned nodes prior to capping.
    pub total_pinned_nodes: usize,
    /// `true` when `total_selected_items > MAX_SELECTED_ITEMS`.
    pub selection_truncated: bool,
    /// `true` when `total_pinned_nodes > MAX_PINNED_NODES`.
    pub pins_truncated: bool,
    /// `true` when serialization clipped content to fit [`MAX_PREVIEW_BYTES`].
    pub preview_truncated: bool,
}

impl HyperAiSelectionContext {
    /// Builds a bounded, deduplicated, canonically sorted [`HyperAiSelectionContext`].
    #[must_use]
    pub fn from_selection(
        scene_name: impl Into<String>,
        items: Vec<SelectedItem>,
        pinned_nodes: Vec<PinnedNode>,
    ) -> Self {
        let mut dedup_items: BTreeMap<String, SelectedItem> = BTreeMap::new();
        for mut item in items {
            if let Some(summary) = item.summary.as_mut() {
                *summary = clip_chars(summary, MAX_SUMMARY_CHARS);
            }
            dedup_items.entry(item.id.clone()).or_insert(item);
        }
        let total_selected_items = dedup_items.len();
        let selection_truncated = total_selected_items > MAX_SELECTED_ITEMS;
        let selected_items: Vec<SelectedItem> =
            dedup_items.into_values().take(MAX_SELECTED_ITEMS).collect();

        let mut dedup_pins: BTreeMap<String, PinnedNode> = BTreeMap::new();
        for mut pin in pinned_nodes {
            pin.linked_ids.sort();
            pin.linked_ids.dedup();
            pin.linked_ids.truncate(MAX_PINNED_NODES);
            dedup_pins.entry(pin.node_id.clone()).or_insert(pin);
        }
        let total_pinned_nodes = dedup_pins.len();
        let pins_truncated = total_pinned_nodes > MAX_PINNED_NODES;
        let pinned_nodes: Vec<PinnedNode> =
            dedup_pins.into_values().take(MAX_PINNED_NODES).collect();

        Self {
            scene_name: scene_name.into(),
            selected_items,
            pinned_nodes,
            total_selected_items,
            total_pinned_nodes,
            selection_truncated,
            pins_truncated,
            preview_truncated: false,
        }
    }

    /// Serializes this context to deterministic JSON strictly within [`MAX_PREVIEW_BYTES`].
    ///
    /// If the full JSON exceeds 16,384 bytes, sets `preview_truncated = true` and trims
    /// summaries, pinned nodes, and trailing selected items deterministically until the
    /// resulting valid JSON fits within [`MAX_PREVIEW_BYTES`].
    #[must_use]
    pub fn to_bounded_json(&self) -> BoundedPreview {
        self.to_bounded_json_with_budget(MAX_PREVIEW_BYTES)
    }

    /// Serializes to deterministic JSON within an explicit byte budget (clamped to [`MAX_PREVIEW_BYTES`]).
    #[must_use]
    pub fn to_bounded_json_with_budget(&self, budget: usize) -> BoundedPreview {
        let cap = budget.min(MAX_PREVIEW_BYTES);
        let initial = serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string());
        if initial.len() <= cap {
            let byte_len = initial.len();
            return BoundedPreview {
                payload: initial,
                byte_len,
                truncated: self.selection_truncated
                    || self.pins_truncated
                    || self.preview_truncated,
                preview_budget_truncated: self.preview_truncated,
            };
        }

        // Clone and mark `preview_truncated = true`, then trim deterministically until <= cap.
        let mut trimmed = self.clone();
        trimmed.preview_truncated = true;

        // Pass 1: drop optional item summaries first so item identities remain visible.
        for item in &mut trimmed.selected_items {
            item.summary = None;
        }
        if let Ok(s) = serde_json::to_string(&trimmed)
            && s.len() <= cap
        {
            let byte_len = s.len();
            return BoundedPreview {
                payload: s,
                byte_len,
                truncated: true,
                preview_budget_truncated: true,
            };
        }

        // Pass 2: trim trailing pinned nodes, then trailing selected items.
        while !trimmed.pinned_nodes.is_empty() {
            trimmed.pinned_nodes.pop();
            trimmed.pins_truncated = true;
            if let Ok(s) = serde_json::to_string(&trimmed)
                && s.len() <= cap
            {
                let byte_len = s.len();
                return BoundedPreview {
                    payload: s,
                    byte_len,
                    truncated: true,
                    preview_budget_truncated: true,
                };
            }
        }

        while !trimmed.selected_items.is_empty() {
            trimmed.selected_items.pop();
            trimmed.selection_truncated = true;
            if let Ok(s) = serde_json::to_string(&trimmed)
                && s.len() <= cap
            {
                let byte_len = s.len();
                return BoundedPreview {
                    payload: s,
                    byte_len,
                    truncated: true,
                    preview_budget_truncated: true,
                };
            }
        }

        // Pass 3: if scene_name itself blew the budget, clip scene_name.
        trimmed.scene_name = clip_chars(&trimmed.scene_name, 64);
        let final_json = serde_json::to_string(&trimmed)
            .unwrap_or_else(|_| "{\"preview_truncated\":true}".to_string());
        let byte_len = final_json.len();
        BoundedPreview {
            payload: final_json,
            byte_len,
            truncated: true,
            preview_budget_truncated: true,
        }
    }

    /// Renders deterministic Markdown preview strictly within [`MAX_PREVIEW_BYTES`].
    #[must_use]
    pub fn to_bounded_markdown(&self) -> BoundedPreview {
        let mut out = String::new();
        let _ = writeln!(out, "# Scene: {}", self.scene_name);
        let _ = writeln!(
            out,
            "\n## Selected Items ({}/{})",
            self.selected_items.len(),
            self.total_selected_items
        );
        for item in &self.selected_items {
            let _ = writeln!(
                out,
                "- `{}` **{}** (`{}` @ `{}`)",
                item.id, item.label, item.class_name, item.path
            );
            if let Some(summary) = &item.summary {
                let _ = writeln!(out, "  - {summary}");
            }
        }
        if self.selection_truncated {
            let _ = writeln!(
                out,
                "_Selection truncated to {MAX_SELECTED_ITEMS} of {} items._",
                self.total_selected_items
            );
        }

        let _ = writeln!(
            out,
            "\n## Pinned Nodes ({}/{})",
            self.pinned_nodes.len(),
            self.total_pinned_nodes
        );
        for pin in &self.pinned_nodes {
            let _ = writeln!(
                out,
                "- `{}` **{}** (`{}`, {} pins)",
                pin.node_id, pin.title, pin.class_name, pin.pin_count
            );
        }
        if self.pins_truncated {
            let _ = writeln!(
                out,
                "_Pinned nodes truncated to {MAX_PINNED_NODES} of {} nodes._",
                self.total_pinned_nodes
            );
        }

        if out.len() <= MAX_PREVIEW_BYTES {
            let byte_len = out.len();
            return BoundedPreview {
                payload: out,
                byte_len,
                truncated: self.selection_truncated || self.pins_truncated,
                preview_budget_truncated: false,
            };
        }

        let max_prefix_bytes = MAX_PREVIEW_BYTES.saturating_sub(MARKDOWN_TRUNCATION_MARKER.len());
        let cut = floor_char_boundary(&out, max_prefix_bytes);
        out.truncate(cut);
        out.push_str(MARKDOWN_TRUNCATION_MARKER);
        let byte_len = out.len();
        BoundedPreview {
            payload: out,
            byte_len,
            truncated: true,
            preview_budget_truncated: true,
        }
    }
}

/// Supported external AI MCP clients for `foreplay-harness mcp-stdio` onboarding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum McpClient {
    ClaudeDesktop,
    Cursor,
    Windsurf,
    VSCode,
    Antigravity,
}

impl McpClient {
    /// Canonical list of all 5 supported MCP clients.
    pub const ALL: [Self; 5] = [
        Self::ClaudeDesktop,
        Self::Cursor,
        Self::Windsurf,
        Self::VSCode,
        Self::Antigravity,
    ];

    /// Canonical relative or user-level config file path for this client.
    #[must_use]
    pub const fn default_config_path(self) -> &'static str {
        match self {
            Self::ClaudeDesktop => "claude_desktop_config.json",
            Self::Cursor => ".cursor/mcp.json",
            Self::Windsurf => ".codeium/windsurf/mcp_config.json",
            Self::VSCode => ".vscode/mcp.json",
            Self::Antigravity => ".antigravity/mcp.json",
        }
    }

    /// Top-level JSON container key expected by this client.
    #[must_use]
    pub const fn root_container_key(self) -> &'static str {
        match self {
            Self::VSCode => "servers",
            Self::ClaudeDesktop | Self::Cursor | Self::Windsurf | Self::Antigravity => "mcpServers",
        }
    }

    /// Whether this client requires an explicit `"type": "stdio"` transport field.
    #[must_use]
    pub const fn requires_stdio_type_field(self) -> bool {
        matches!(self, Self::VSCode)
    }
}

/// Generated MCP client configuration bundle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpClientConfig {
    /// Target client.
    pub client: McpClient,
    /// Canonical config file path.
    pub default_path: &'static str,
    /// Top-level JSON container key (`"mcpServers"` or `"servers"`).
    pub root_key: &'static str,
    /// Server key inside the container (default `"foreplay-harness"`).
    pub server_name: String,
    /// Pretty-printed valid JSON configuration payload.
    pub json: String,
}

/// Generator producing valid JSON MCP client configs pointing at `foreplay-harness mcp-stdio`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpClientConfigGenerator {
    /// Server key name in the client config (default `"foreplay-harness"`).
    pub server_name: String,
    /// Executable command name or path (default `"foreplay-harness"`).
    pub command: String,
    /// Additional arguments appended after `"mcp-stdio"`.
    pub extra_args: Vec<String>,
}

impl Default for McpClientConfigGenerator {
    fn default() -> Self {
        Self::new()
    }
}

impl McpClientConfigGenerator {
    /// Creates a generator targeting `foreplay-harness mcp-stdio`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            server_name: "foreplay-harness".to_string(),
            command: "foreplay-harness".to_string(),
            extra_args: Vec::new(),
        }
    }

    /// Generates a valid JSON configuration for `client`.
    #[must_use]
    pub fn generate(&self, client: McpClient) -> McpClientConfig {
        let mut args = Vec::with_capacity(1 + self.extra_args.len());
        args.push("mcp-stdio".to_string());
        args.extend(self.extra_args.iter().cloned());

        let mut server_obj = Map::new();
        if client.requires_stdio_type_field() {
            server_obj.insert("type".to_string(), json!("stdio"));
        }
        server_obj.insert("command".to_string(), json!(self.command));
        server_obj.insert("args".to_string(), json!(args));

        let mut servers_map = Map::new();
        servers_map.insert(self.server_name.clone(), Value::Object(server_obj));

        let mut root_map = Map::new();
        root_map.insert(
            client.root_container_key().to_string(),
            Value::Object(servers_map),
        );

        let json_str = serde_json::to_string_pretty(&Value::Object(root_map))
            .unwrap_or_else(|_| "{}".to_string());

        McpClientConfig {
            client,
            default_path: client.default_config_path(),
            root_key: client.root_container_key(),
            server_name: self.server_name.clone(),
            json: json_str,
        }
    }

    /// Generates configurations for all 5 supported AI clients in canonical order.
    #[must_use]
    pub fn generate_all(&self) -> Vec<McpClientConfig> {
        McpClient::ALL
            .into_iter()
            .map(|client| self.generate(client))
            .collect()
    }
}

fn clip_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    s.chars().take(max_chars).collect()
}

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_item(idx: usize, summary: Option<String>) -> SelectedItem {
        SelectedItem {
            id: format!("node:{idx:03}"),
            label: format!("Actor_{idx:03}"),
            kind: SelectionItemKind::Actor,
            class_name: "StaticMeshActor".to_string(),
            path: format!("/Game/Maps/Level/Actor_{idx:03}"),
            summary,
        }
    }

    fn make_pin(idx: usize) -> PinnedNode {
        PinnedNode {
            node_id: format!("pin:{idx:03}"),
            title: format!("GraphNode_{idx:03}"),
            class_name: "K2Node_CallFunction".to_string(),
            pin_count: 4,
            linked_ids: vec![format!("pin:{:03}", idx + 1)],
        }
    }

    /// Canonical Track H parity verifier for Audit Row 93 (`HyperAIStudioLite`).
    #[test]
    fn selection_context_caps_and_five_client_configs() {
        // 1. Verify 16-item and 8-pinned-node caps.
        let items: Vec<SelectedItem> = (0..24)
            .map(|i| make_item(i, Some(format!("Summary for actor {i}"))))
            .collect();
        let pins: Vec<PinnedNode> = (0..12).map(make_pin).collect();

        let ctx = HyperAiSelectionContext::from_selection("Wayfarer_Main", items, pins);
        assert_eq!(ctx.selected_items.len(), MAX_SELECTED_ITEMS);
        assert_eq!(ctx.pinned_nodes.len(), MAX_PINNED_NODES);
        assert_eq!(ctx.total_selected_items, 24);
        assert_eq!(ctx.total_pinned_nodes, 12);
        assert!(ctx.selection_truncated);
        assert!(ctx.pins_truncated);

        let json_preview = ctx.to_bounded_json();
        assert!(json_preview.byte_len <= MAX_PREVIEW_BYTES);
        assert!(json_preview.truncated);
        let parsed: Value = serde_json::from_str(&json_preview.payload).expect("valid JSON");
        assert_eq!(parsed["selection_truncated"], json!(true));
        assert_eq!(parsed["pins_truncated"], json!(true));

        let md_preview = ctx.to_bounded_markdown();
        assert!(md_preview.byte_len <= MAX_PREVIEW_BYTES);
        assert!(md_preview.payload.contains("## Selected Items (16/24)"));
        assert!(md_preview.payload.contains("## Pinned Nodes (8/12)"));

        // 2. Verify all 5 AI client configs point at `foreplay-harness mcp-stdio`.
        let generator = McpClientConfigGenerator::new();
        let configs = generator.generate_all();
        assert_eq!(configs.len(), 5);
        for cfg in &configs {
            let doc: Value = serde_json::from_str(&cfg.json).expect("client config is valid JSON");
            let server = &doc[cfg.root_key]["foreplay-harness"];
            assert_eq!(server["command"], json!("foreplay-harness"));
            assert_eq!(server["args"], json!(["mcp-stdio"]));
            if cfg.client == McpClient::VSCode {
                assert_eq!(server["type"], json!("stdio"));
            }
        }
    }

    #[test]
    fn selection_item_and_pin_caps_enforced_with_dedup() {
        let mut items: Vec<SelectedItem> = (0..20).map(|i| make_item(i, None)).collect();
        // Duplicate an existing item; dedup must not inflate total count.
        items.push(make_item(0, None));

        let mut pins: Vec<PinnedNode> = (0..10).map(make_pin).collect();
        pins.push(make_pin(0));

        let ctx = HyperAiSelectionContext::from_selection("Arena", items, pins);
        assert_eq!(ctx.total_selected_items, 20);
        assert_eq!(ctx.selected_items.len(), 16);
        assert!(ctx.selection_truncated);
        assert_eq!(ctx.total_pinned_nodes, 10);
        assert_eq!(ctx.pinned_nodes.len(), 8);
        assert!(ctx.pins_truncated);
    }

    #[test]
    fn preview_budget_16kib_truncation_preserves_valid_json_and_utf8() {
        // Construct items with long multi-byte UTF-8 paths/labels so raw serialization > 16 KiB.
        let long_path = format!("/Game/Maps/{}", "é".repeat(600));
        let items: Vec<SelectedItem> = (0..16)
            .map(|i| SelectedItem {
                id: format!("id:{i:02}"),
                label: format!("Label_{i:02}_{}", "α".repeat(120)),
                kind: SelectionItemKind::Node,
                class_name: "BlueprintNode".to_string(),
                path: long_path.clone(),
                summary: Some("β".repeat(400)),
            })
            .collect();
        let pins: Vec<PinnedNode> = (0..8).map(make_pin).collect();

        let ctx = HyperAiSelectionContext::from_selection("HugeScene", items, pins);
        // Verify summary clipping to MAX_SUMMARY_CHARS (256 chars).
        assert_eq!(
            ctx.selected_items[0]
                .summary
                .as_ref()
                .unwrap()
                .chars()
                .count(),
            MAX_SUMMARY_CHARS
        );

        let json_preview = ctx.to_bounded_json();
        assert!(
            json_preview.byte_len <= MAX_PREVIEW_BYTES,
            "JSON exceeded 16 KiB: {}",
            json_preview.byte_len
        );
        assert!(json_preview.preview_budget_truncated);
        let parsed: Value =
            serde_json::from_str(&json_preview.payload).expect("truncated JSON must remain valid");
        assert_eq!(parsed["preview_truncated"], json!(true));

        let md_preview = ctx.to_bounded_markdown();
        assert!(md_preview.byte_len <= MAX_PREVIEW_BYTES);
        assert!(md_preview.preview_budget_truncated);
        assert!(md_preview.payload.ends_with(MARKDOWN_TRUNCATION_MARKER));
    }

    #[test]
    fn deterministic_json_serialization_independent_of_input_order() {
        let items_a = vec![make_item(3, None), make_item(1, None), make_item(2, None)];
        let items_b = vec![make_item(2, None), make_item(3, None), make_item(1, None)];
        let pins_a = vec![make_pin(5), make_pin(2)];
        let pins_b = vec![make_pin(2), make_pin(5)];

        let ctx_a = HyperAiSelectionContext::from_selection("Determinism", items_a, pins_a);
        let ctx_b = HyperAiSelectionContext::from_selection("Determinism", items_b, pins_b);

        assert_eq!(ctx_a, ctx_b);
        assert_eq!(
            ctx_a.to_bounded_json().payload,
            ctx_b.to_bounded_json().payload
        );
        assert_eq!(
            ctx_a.to_bounded_markdown().payload,
            ctx_b.to_bounded_markdown().payload
        );
    }

    #[test]
    fn all_five_mcp_client_configs_emit_valid_schemas() {
        let generator = McpClientConfigGenerator::new();
        let expected = [
            (
                McpClient::ClaudeDesktop,
                "claude_desktop_config.json",
                "mcpServers",
            ),
            (McpClient::Cursor, ".cursor/mcp.json", "mcpServers"),
            (
                McpClient::Windsurf,
                ".codeium/windsurf/mcp_config.json",
                "mcpServers",
            ),
            (McpClient::VSCode, ".vscode/mcp.json", "servers"),
            (
                McpClient::Antigravity,
                ".antigravity/mcp.json",
                "mcpServers",
            ),
        ];

        for (client, expected_path, expected_key) in expected {
            let cfg = generator.generate(client);
            assert_eq!(cfg.default_path, expected_path);
            assert_eq!(cfg.root_key, expected_key);
            let parsed: Value = serde_json::from_str(&cfg.json).expect("valid JSON");
            let entry = parsed
                .get(expected_key)
                .and_then(|v| v.get("foreplay-harness"))
                .expect("foreplay-harness entry present");
            assert_eq!(entry["command"], json!("foreplay-harness"));
            assert_eq!(entry["args"], json!(["mcp-stdio"]));
        }
    }
}
