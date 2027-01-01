//! Godot 4 `.tscn` / `.tres` Faithful Importer.
//!
//! Mirrors `ResourceFormatLoaderText` (`scene/resources/resource_format_text.cpp`).
//! Translates Godot 4 text scenes into canonical `foreplay_ir::IrScene` with
//! deterministic `NodeId` allocation, hierarchy resolution, signal connections,
//! and variant property decoding.

use crate::godot_variant::{
    DelimiterTracker, MAX_NESTING_DEPTH, escape_godot_string, parse_attributes,
    split_comma_separated, split_dict_entry, split_first_word, split_key_value,
    strip_quoted_literal, unescape_godot_string, unquote_godot_token,
};
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId, SignalConnection};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

/// Canonical root-node property key used to preserve `[sub_resource]` definitions in `IrScene`.
pub const SUB_RESOURCES_META_KEY: &str = "__sub_resources";

/// Errors that can occur when parsing a Godot `.tscn` or `.tres` file.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
pub enum TscnParseError {
    #[error("unexpected end of file: {0}")]
    UnexpectedEof(String),
    #[error("syntax error at line {line}: {message}")]
    SyntaxError { line: usize, message: String },
    #[error("unresolved node path '{path}' referenced in '{context}'")]
    UnresolvedNodePath { path: String, context: String },
    #[error("missing root node in scene")]
    MissingRootNode,
    #[error("invalid value expression: '{0}'")]
    InvalidValue(String),
}

/// Metadata about an external resource declared via `[ext_resource ...]`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ExtResource {
    pub res_type: String,
    pub path: String,
    pub id: String,
    pub uid: Option<String>,
}

/// Embedded sub-resource declared via `[sub_resource type="..." id="..."]`.
#[derive(Clone, PartialEq, Debug)]
pub struct SubResource {
    pub res_type: String,
    pub id: String,
    pub properties: BTreeMap<String, IrValue>,
}

/// Complete parsed Godot 4 `.tscn` document including external and embedded sub-resources.
#[derive(Clone, PartialEq, Debug)]
pub struct ParsedTscnDocument {
    pub scene: IrScene,
    pub ext_resources: BTreeMap<String, ExtResource>,
    pub sub_resources: BTreeMap<String, SubResource>,
}

/// Parses Godot 4 `.tscn` text content into a canonical `IrScene`.
///
/// Mirrors Godot's `ResourceFormatLoaderText::load`.
pub fn parse_tscn_to_ir(source: &str) -> Result<IrScene, TscnParseError> {
    parse_tscn_document(source).map(|doc| doc.scene)
}

/// Parses Godot 4 `.tscn` text content into a full [`ParsedTscnDocument`] retaining
/// `[ext_resource]` and `[sub_resource]` sections alongside the canonical `IrScene`.
pub fn parse_tscn_document(source: &str) -> Result<ParsedTscnDocument, TscnParseError> {
    let mut header_scene_name = None;
    let mut ext_resources: BTreeMap<String, ExtResource> = BTreeMap::new();
    let mut sub_resources: BTreeMap<String, SubResource> = BTreeMap::new();
    let mut parsed_nodes: Vec<RawNode> = Vec::new();
    let mut raw_connections: Vec<RawConnection> = Vec::new();

    let lines: Vec<&str> = source.lines().collect();
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i].trim();
        if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
            i += 1;
            continue;
        }

        if line.starts_with('[') && line.ends_with(']') {
            let section_content = &line[1..line.len() - 1].trim();
            let (tag, attrs_str) = split_first_word(section_content);
            let attrs = parse_attributes(attrs_str);

            match tag {
                "gd_scene" => {
                    if let Some(uid) = attrs.get("uid") {
                        let clean_uid = unquote_godot_token(uid);
                        header_scene_name = Some(format!("scene_{clean_uid}"));
                    }
                    i += 1;
                }
                "ext_resource" => {
                    let res_type = attrs
                        .get("type")
                        .map(|s| unquote_godot_token(s))
                        .unwrap_or_default();
                    let path = attrs
                        .get("path")
                        .map(|s| unquote_godot_token(s))
                        .unwrap_or_default();
                    let id = attrs
                        .get("id")
                        .map(|s| unquote_godot_token(s))
                        .unwrap_or_default();
                    let uid = attrs.get("uid").map(|s| unquote_godot_token(s));

                    ext_resources.insert(
                        id.clone(),
                        ExtResource {
                            res_type,
                            path,
                            id,
                            uid,
                        },
                    );
                    i += 1;
                }
                "sub_resource" => {
                    let res_type = attrs
                        .get("type")
                        .map(|s| unquote_godot_token(s))
                        .unwrap_or_default();
                    let id = attrs
                        .get("id")
                        .map(|s| unquote_godot_token(s))
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| TscnParseError::SyntaxError {
                            line: i + 1,
                            message: "sub_resource tag missing 'id' attribute".into(),
                        })?;

                    i += 1;
                    let properties = read_section_properties(&lines, &mut i, &ext_resources)?;
                    sub_resources.insert(
                        id.clone(),
                        SubResource {
                            res_type,
                            id,
                            properties,
                        },
                    );
                }
                "node" => {
                    let name = attrs
                        .get("name")
                        .map(|s| unquote_godot_token(s))
                        .ok_or_else(|| TscnParseError::SyntaxError {
                            line: i + 1,
                            message: "node tag missing 'name' attribute".into(),
                        })?;

                    let parent = attrs.get("parent").map(|s| unquote_godot_token(s));
                    let class_name = attrs
                        .get("type")
                        .map(|s| unquote_godot_token(s))
                        .unwrap_or_else(|| "Node3D".to_string());

                    let instance_attr = attrs.get("instance").cloned();
                    let groups = if let Some(g_str) = attrs.get("groups") {
                        parse_string_array(g_str)
                    } else {
                        Vec::new()
                    };

                    i += 1;
                    let properties = read_section_properties(&lines, &mut i, &ext_resources)?;

                    parsed_nodes.push(RawNode {
                        name,
                        class_name,
                        parent,
                        instance_attr,
                        groups,
                        properties,
                    });
                }
                "connection" => {
                    let signal = attrs
                        .get("signal")
                        .map(|s| unquote_godot_token(s))
                        .ok_or_else(|| TscnParseError::SyntaxError {
                            line: i + 1,
                            message: "connection missing 'signal'".into(),
                        })?;
                    let from = attrs
                        .get("from")
                        .map(|s| unquote_godot_token(s))
                        .ok_or_else(|| TscnParseError::SyntaxError {
                            line: i + 1,
                            message: "connection missing 'from'".into(),
                        })?;
                    let to = attrs
                        .get("to")
                        .map(|s| unquote_godot_token(s))
                        .ok_or_else(|| TscnParseError::SyntaxError {
                            line: i + 1,
                            message: "connection missing 'to'".into(),
                        })?;
                    let method = attrs
                        .get("method")
                        .map(|s| unquote_godot_token(s))
                        .ok_or_else(|| TscnParseError::SyntaxError {
                            line: i + 1,
                            message: "connection missing 'method'".into(),
                        })?;

                    raw_connections.push(RawConnection {
                        signal,
                        from,
                        to,
                        method,
                    });
                    i += 1;
                }
                _ => {
                    // Ignore unrecognized top-level sections (e.g. editable)
                    i += 1;
                }
            }
        } else {
            i += 1;
        }
    }

    if parsed_nodes.is_empty() {
        return Err(TscnParseError::MissingRootNode);
    }

    // Root node is the first node without parent (or parsed_nodes[0])
    let root_raw = &parsed_nodes[0];
    let scene_name = if root_raw.name.is_empty() {
        header_scene_name.unwrap_or_else(|| "GodotImportedScene".to_string())
    } else {
        root_raw.name.clone()
    };

    let mut scene = IrScene::new(scene_name);
    let mut path_to_id: BTreeMap<String, NodeId> = BTreeMap::new();
    let mut name_to_id: BTreeMap<String, NodeId> = BTreeMap::new();

    // Pass 1: Allocate deterministic NodeIds and index by path
    for (idx, raw) in parsed_nodes.iter().enumerate() {
        let node_id = NodeId {
            index: (idx + 1) as u32,
            generation: NonZeroU32::new(1).unwrap(),
        };

        let node_path = match &raw.parent {
            None => {
                // Root node
                path_to_id.insert(".".to_string(), node_id);
                path_to_id.insert(raw.name.clone(), node_id);
                raw.name.clone()
            }
            Some(p) if p == "." => {
                // Child of root
                path_to_id.insert(raw.name.clone(), node_id);
                raw.name.clone()
            }
            Some(p) => {
                // Child of sub-path
                let p_clean = p.trim_start_matches("./");
                let full = format!("{p_clean}/{}", raw.name);
                path_to_id.insert(full.clone(), node_id);
                path_to_id.insert(raw.name.clone(), node_id);
                full
            }
        };

        name_to_id.insert(raw.name.clone(), node_id);
        path_to_id.insert(node_path, node_id);
    }

    let root_id = NodeId {
        index: 1,
        generation: NonZeroU32::new(1).unwrap(),
    };

    // Pass 2: Build `IrNode`s with resolved parent handles
    for (idx, mut raw) in parsed_nodes.into_iter().enumerate() {
        let node_id = NodeId {
            index: (idx + 1) as u32,
            generation: NonZeroU32::new(1).unwrap(),
        };

        if node_id == root_id && !sub_resources.is_empty() {
            let mut sub_map = BTreeMap::new();
            for (sub_id, sub) in &sub_resources {
                let mut entry = BTreeMap::new();
                entry.insert("type".to_string(), IrValue::String(sub.res_type.clone()));
                entry.insert(
                    "properties".to_string(),
                    IrValue::Map(sub.properties.clone()),
                );
                sub_map.insert(sub_id.clone(), IrValue::Map(entry));
            }
            raw.properties
                .insert(SUB_RESOURCES_META_KEY.to_string(), IrValue::Map(sub_map));
        }

        let resolved_parent = match raw.parent.as_deref() {
            None => None,
            Some(".") => Some(root_id),
            Some(p) => {
                let p_clean = p.trim_start_matches("./");
                path_to_id
                    .get(p_clean)
                    .or_else(|| name_to_id.get(p_clean))
                    .copied()
                    .or_else(|| {
                        let base = p_clean.split('/').next_back().unwrap_or(p_clean);
                        name_to_id.get(base).copied()
                    })
                    .or(Some(root_id))
            }
        };

        let instance_scene = if let Some(inst_str) = &raw.instance_attr {
            resolve_ext_resource_path(inst_str, &ext_resources)
        } else {
            None
        };

        let ir_node = IrNode {
            id: node_id,
            name: raw.name,
            class_name: raw.class_name,
            parent: resolved_parent,
            instance_scene,
            properties: raw.properties,
            groups: raw.groups,
        };

        scene.nodes.insert(node_id, ir_node);
    }

    // Pass 3: Resolve signal connections
    for raw_conn in raw_connections {
        let from_node = resolve_node_target(&raw_conn.from, &path_to_id, &name_to_id, root_id)
            .ok_or_else(|| TscnParseError::UnresolvedNodePath {
                path: raw_conn.from.clone(),
                context: format!("connection from {}", raw_conn.from),
            })?;

        let to_node = resolve_node_target(&raw_conn.to, &path_to_id, &name_to_id, root_id)
            .ok_or_else(|| TscnParseError::UnresolvedNodePath {
                path: raw_conn.to.clone(),
                context: format!("connection to {}", raw_conn.to),
            })?;

        scene.connections.push(SignalConnection {
            from_node,
            signal_name: raw_conn.signal,
            to_node,
            method_name: raw_conn.method,
        });
    }

    Ok(ParsedTscnDocument {
        scene,
        ext_resources,
        sub_resources,
    })
}

fn read_section_properties(
    lines: &[&str],
    i: &mut usize,
    ext_resources: &BTreeMap<String, ExtResource>,
) -> Result<BTreeMap<String, IrValue>, TscnParseError> {
    let mut properties = BTreeMap::new();
    while *i < lines.len() {
        let prop_line = lines[*i].trim();
        if prop_line.starts_with('[') {
            break;
        }
        if prop_line.is_empty() || prop_line.starts_with(';') || prop_line.starts_with('#') {
            *i += 1;
            continue;
        }

        if let Some((k, v_initial)) = split_key_value(prop_line) {
            let mut tracker = DelimiterTracker::default();
            tracker.feed(v_initial);
            let val = if tracker.is_balanced() {
                parse_godot_value_with_depth(v_initial, ext_resources, 0)?
            } else {
                let mut accumulated = String::from(v_initial);
                while !tracker.is_balanced() && *i + 1 < lines.len() {
                    *i += 1;
                    accumulated.push('\n');
                    accumulated.push_str(lines[*i]);
                    tracker.feed(lines[*i]);
                }
                parse_godot_value_with_depth(&accumulated, ext_resources, 0)?
            };
            properties.insert(k.to_string(), val);
        }
        *i += 1;
    }
    Ok(properties)
}

/// Exports a canonical `IrScene` to Godot 4 `.tscn` text format.
///
/// Produces deterministic, sorted output suitable for Git version control and Godot editor opening.
pub fn export_ir_to_tscn(scene: &IrScene) -> String {
    let mut out = format!(
        "[gd_scene format=3 uid=\"uid://foreplay_{}\"]\n",
        scene.name
    );

    // Collect external resources (instanced packed scenes)
    let mut ext_map = BTreeMap::new();
    let mut ext_counter = 1usize;
    for node in scene.nodes.values() {
        if let Some(inst) = &node.instance_scene
            && !ext_map.contains_key(inst)
        {
            let id = format!("{}_inst", ext_counter);
            ext_counter += 1;
            ext_map.insert(inst.clone(), id);
        }
    }

    for (path, id) in &ext_map {
        out.push_str(&format!(
            "\n[ext_resource type=\"PackedScene\" path=\"{}\" id=\"{}\"]\n",
            path, id
        ));
    }

    // Determine root node
    let root = scene.nodes.values().find(|n| n.parent.is_none());
    let root_id = root.map(|r| r.id);

    // Emit preserved [sub_resource ...] sections in topological dependency order
    if let Some(IrValue::Map(sub_map)) =
        root.and_then(|r| r.properties.get(SUB_RESOURCES_META_KEY))
    {
        for sub_id in ordered_sub_resource_ids(sub_map) {
            if let Some(IrValue::Map(fields)) = sub_map.get(sub_id) {
                let res_type = match fields.get("type") {
                    Some(IrValue::String(t)) => t.as_str(),
                    _ => "Resource",
                };
                out.push_str(&format!(
                    "\n[sub_resource type=\"{}\" id=\"{}\"]\n",
                    escape_godot_string(res_type),
                    escape_godot_string(sub_id)
                ));
                if let Some(IrValue::Map(props)) = fields.get("properties") {
                    for (k, v) in props {
                        out.push_str(&format!("{k} = {}\n", format_godot_value(v)));
                    }
                }
            }
        }
    }

    // Build hierarchy paths for all nodes via exact O(N log N) iterative DFS (arbitrary depth, cycle-safe)
    let mut children_by_parent: BTreeMap<NodeId, Vec<&IrNode>> = BTreeMap::new();
    let mut roots: Vec<&IrNode> = Vec::new();
    let mut all_nodes: Vec<&IrNode> = scene.nodes.values().collect();
    all_nodes.sort_by_key(|n| n.id.index);

    for &node in &all_nodes {
        match node.parent {
            None => roots.push(node),
            Some(parent_id) if scene.nodes.contains_key(&parent_id) => {
                children_by_parent.entry(parent_id).or_default().push(node);
            }
            Some(_) => roots.push(node),
        }
    }

    let mut node_paths: BTreeMap<NodeId, String> = BTreeMap::new();
    let mut visited: BTreeSet<NodeId> = BTreeSet::new();
    let mut stack: Vec<(&IrNode, String)> = Vec::with_capacity(all_nodes.len());

    for &root_node in roots.iter().rev() {
        let initial_path = if root_node.parent.is_none() {
            ".".to_string()
        } else {
            root_node.name.clone()
        };
        stack.push((root_node, initial_path));
    }

    while let Some((node, path)) = stack.pop() {
        if !visited.insert(node.id) {
            continue;
        }
        node_paths.insert(node.id, path.clone());
        if let Some(children) = children_by_parent.get(&node.id) {
            for &child in children.iter().rev() {
                if !visited.contains(&child.id) {
                    let child_path = if path == "." {
                        child.name.clone()
                    } else {
                        format!("{path}/{}", child.name)
                    };
                    stack.push((child, child_path));
                }
            }
        }
    }

    // Fallback for any nodes trapped in an isolated parent cycle
    for &node in &all_nodes {
        node_paths
            .entry(node.id)
            .or_insert_with(|| node.name.clone());
    }

    // Emit nodes in deterministic order (root first, then sorted by path)
    let mut sorted_nodes = all_nodes;
    sorted_nodes.sort_by(|a, b| {
        let is_a_root = a.parent.is_none();
        let is_b_root = b.parent.is_none();
        if is_a_root && !is_b_root {
            std::cmp::Ordering::Less
        } else if !is_a_root && is_b_root {
            std::cmp::Ordering::Greater
        } else {
            let path_a = node_paths.get(&a.id).map(String::as_str).unwrap_or("");
            let path_b = node_paths.get(&b.id).map(String::as_str).unwrap_or("");
            path_a.cmp(path_b)
        }
    });

    for node in sorted_nodes {
        out.push('\n');
        out.push_str(&format!(
            "[node name=\"{}\" type=\"{}\"",
            escape_godot_string(&node.name),
            escape_godot_string(&node.class_name)
        ));

        if let Some(parent_id) = node.parent {
            if Some(parent_id) == root_id {
                out.push_str(" parent=\".\"");
            } else if let Some(parent_path) = node_paths.get(&parent_id) {
                out.push_str(&format!(" parent=\"{}\"", escape_godot_string(parent_path)));
            }
        }

        if let Some(inst) = &node.instance_scene
            && let Some(id) = ext_map.get(inst)
        {
            out.push_str(&format!(" instance=ExtResource(\"{}\")", id));
        }

        if !node.groups.is_empty() {
            let groups_str = node
                .groups
                .iter()
                .map(|g| format!("\"{}\"", escape_godot_string(g)))
                .collect::<Vec<_>>()
                .join(", ");
            out.push_str(&format!(" groups=[{}]", groups_str));
        }

        out.push_str("]\n");

        for (k, v) in &node.properties {
            if k == SUB_RESOURCES_META_KEY && Some(node.id) == root_id {
                continue;
            }
            out.push_str(&format!("{} = {}\n", k, format_godot_value(v)));
        }
    }

    // Emit connections
    for conn in &scene.connections {
        let from_str = if Some(conn.from_node) == root_id {
            ".".to_string()
        } else {
            node_paths
                .get(&conn.from_node)
                .cloned()
                .unwrap_or_else(|| ".".into())
        };

        let to_str = if Some(conn.to_node) == root_id {
            ".".to_string()
        } else {
            node_paths
                .get(&conn.to_node)
                .cloned()
                .unwrap_or_else(|| ".".into())
        };

        out.push_str(&format!(
            "\n[connection signal=\"{}\" from=\"{}\" to=\"{}\" method=\"{}\"]\n",
            conn.signal_name, from_str, to_str, conn.method_name
        ));
    }

    out
}

fn collect_sub_resource_deps<'a>(
    value: &'a IrValue,
    sub_map: &'a BTreeMap<String, IrValue>,
    deps: &mut BTreeSet<&'a str>,
) {
    let mut stack = vec![value];
    while let Some(current) = stack.pop() {
        match current {
            IrValue::ResourcePath(path) => {
                if let Some(target_id) = path.strip_prefix("sub://")
                    && let Some((canonical_key, _)) = sub_map.get_key_value(target_id)
                {
                    deps.insert(canonical_key.as_str());
                }
            }
            IrValue::Array(items) => stack.extend(items),
            IrValue::Map(map) => stack.extend(map.values()),
            _ => {}
        }
    }
}

/// Returns sub-resource IDs in deterministic topological order so every referenced
/// `SubResource("...")` dependency is emitted before any sub-resource that references it.
/// Cycles terminate cleanly and emit remaining IDs in sorted order without dropping entries.
fn ordered_sub_resource_ids<'a>(sub_map: &'a BTreeMap<String, IrValue>) -> Vec<&'a str> {
    let mut dependents: BTreeMap<&'a str, Vec<&'a str>> = BTreeMap::new();
    let mut in_degree: BTreeMap<&'a str, usize> = BTreeMap::new();

    for id in sub_map.keys() {
        in_degree.insert(id.as_str(), 0);
    }

    for (sub_id, entry) in sub_map {
        let mut deps = BTreeSet::new();
        if let IrValue::Map(fields) = entry
            && let Some(props) = fields.get("properties")
        {
            collect_sub_resource_deps(props, sub_map, &mut deps);
        }
        deps.remove(sub_id.as_str());
        for dep_id in deps {
            dependents.entry(dep_id).or_default().push(sub_id.as_str());
            if let Some(deg) = in_degree.get_mut(sub_id.as_str()) {
                *deg += 1;
            }
        }
    }

    let mut ready: BTreeSet<&'a str> = in_degree
        .iter()
        .filter_map(|(&id, &deg)| (deg == 0).then_some(id))
        .collect();

    let mut ordered = Vec::with_capacity(sub_map.len());
    let mut emitted: BTreeSet<&'a str> = BTreeSet::new();

    while let Some(id) = ready.pop_first() {
        if !emitted.insert(id) {
            continue;
        }
        ordered.push(id);
        if let Some(children) = dependents.get(id) {
            for &child in children {
                if let Some(deg) = in_degree.get_mut(child) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        ready.insert(child);
                    }
                }
            }
        }
    }

    if ordered.len() < sub_map.len() {
        for id in sub_map.keys() {
            if emitted.insert(id.as_str()) {
                ordered.push(id.as_str());
            }
        }
    }

    ordered
}

fn format_godot_value(val: &IrValue) -> String {
    match val {
        IrValue::Nil => "null".to_string(),
        IrValue::Bool(b) => {
            if *b {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        IrValue::I64(i) => format!("{i}"),
        IrValue::F64(f) => {
            if f.fract() == 0.0 {
                format!("{f:.1}")
            } else {
                format!("{f}")
            }
        }
        IrValue::String(s) => format!("\"{}\"", escape_godot_string(s)),
        IrValue::Vec2([x, y]) => format!("Vector2({x}, {y})"),
        IrValue::Vec3([x, y, z]) => format!("Vector3({x}, {y}, {z})"),
        IrValue::Quat([x, y, z, w]) => format!("Quaternion({x}, {y}, {z}, {w})"),
        IrValue::Color([r, g, b, a]) => format!("Color({r}, {g}, {b}, {a})"),
        IrValue::NodePath(p) => format!("NodePath(\"{p}\")"),
        IrValue::ResourcePath(p) => {
            if let Some(id) = p.strip_prefix("sub://") {
                format!("SubResource(\"{id}\")")
            } else {
                format!("ExtResource(\"{p}\")")
            }
        }
        IrValue::Array(arr) => {
            let inner = arr
                .iter()
                .map(format_godot_value)
                .collect::<Vec<_>>()
                .join(", ");
            format!("[{inner}]")
        }
        IrValue::Map(map) => {
            let inner = map
                .iter()
                .map(|(k, v)| format!("\"{}\": {}", escape_godot_string(k), format_godot_value(v)))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{{{inner}}}")
        }
    }
}

#[derive(Debug)]
struct RawNode {
    name: String,
    class_name: String,
    parent: Option<String>,
    instance_attr: Option<String>,
    groups: Vec<String>,
    properties: BTreeMap<String, IrValue>,
}

#[derive(Debug)]
struct RawConnection {
    signal: String,
    from: String,
    to: String,
    method: String,
}

fn resolve_node_target(
    target: &str,
    path_to_id: &BTreeMap<String, NodeId>,
    name_to_id: &BTreeMap<String, NodeId>,
    root_id: NodeId,
) -> Option<NodeId> {
    if target == "." {
        return Some(root_id);
    }
    let clean = target.trim_start_matches("./");
    if let Some(&id) = path_to_id.get(clean) {
        return Some(id);
    }
    if let Some(&id) = name_to_id.get(clean) {
        return Some(id);
    }
    let base = clean.split('/').next_back().unwrap_or(clean);
    name_to_id.get(base).copied()
}

fn resolve_ext_resource_path(
    attr_val: &str,
    ext_resources: &BTreeMap<String, ExtResource>,
) -> Option<String> {
    let s = attr_val.trim();
    if s.starts_with("ExtResource(") && s.ends_with(')') {
        let inner = &s["ExtResource(".len()..s.len() - 1].trim();
        let id = unquote_godot_token(inner);
        if let Some(ext) = ext_resources.get(&id) {
            return Some(ext.path.clone());
        }
        return Some(id);
    }
    None
}

fn parse_string_array(s: &str) -> Vec<String> {
    let trimmed = s.trim();
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
        return Vec::new();
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    split_comma_separated(inner)
        .into_iter()
        .map(unquote_godot_token)
        .filter(|item| !item.is_empty())
        .collect()
}

/// Parses a Godot Variant textual expression into canonical `IrValue` with a hard depth limit.
pub fn parse_godot_value(
    expr: &str,
    ext_resources: &BTreeMap<String, ExtResource>,
) -> Result<IrValue, TscnParseError> {
    parse_godot_value_with_depth(expr, ext_resources, 0)
}

fn parse_godot_value_with_depth(
    expr: &str,
    ext_resources: &BTreeMap<String, ExtResource>,
    depth: usize,
) -> Result<IrValue, TscnParseError> {
    if depth > MAX_NESTING_DEPTH {
        return Err(TscnParseError::InvalidValue(format!(
            "maximum nesting depth ({MAX_NESTING_DEPTH}) exceeded"
        )));
    }

    let s = expr.trim();
    if s == "null" || s.is_empty() {
        return Ok(IrValue::Nil);
    }
    if s == "true" {
        return Ok(IrValue::Bool(true));
    }
    if s == "false" {
        return Ok(IrValue::Bool(false));
    }

    // String literal "..." (with proper \" / \\ escape awareness)
    if let Some(inner) = strip_quoted_literal(s) {
        return Ok(IrValue::String(unescape_godot_string(inner)));
    }

    // StringName &"..."
    if let Some(rest) = s.strip_prefix('&')
        && let Some(inner) = strip_quoted_literal(rest)
    {
        return Ok(IrValue::String(unescape_godot_string(inner)));
    }

    // Vector2(x, y)
    if s.starts_with("Vector2(") && s.ends_with(')') {
        let inner = &s["Vector2(".len()..s.len() - 1];
        let nums = parse_float_list(inner)?;
        if nums.len() == 2 {
            return Ok(IrValue::Vec2([nums[0], nums[1]]));
        }
        return Err(TscnParseError::InvalidValue(s.to_string()));
    }

    // Vector3(x, y, z)
    if s.starts_with("Vector3(") && s.ends_with(')') {
        let inner = &s["Vector3(".len()..s.len() - 1];
        let nums = parse_float_list(inner)?;
        if nums.len() == 3 {
            return Ok(IrValue::Vec3([nums[0], nums[1], nums[2]]));
        }
        return Err(TscnParseError::InvalidValue(s.to_string()));
    }

    // Quaternion(x, y, z, w)
    if s.starts_with("Quaternion(") && s.ends_with(')') {
        let inner = &s["Quaternion(".len()..s.len() - 1];
        let nums = parse_float_list(inner)?;
        if nums.len() == 4 {
            return Ok(IrValue::Quat([nums[0], nums[1], nums[2], nums[3]]));
        }
        return Err(TscnParseError::InvalidValue(s.to_string()));
    }

    // Color(r, g, b, a)
    if s.starts_with("Color(") && s.ends_with(')') {
        let inner = &s["Color(".len()..s.len() - 1];
        let nums = parse_float_list(inner)?;
        if nums.len() == 4 {
            return Ok(IrValue::Color([nums[0], nums[1], nums[2], nums[3]]));
        }
        if nums.len() == 3 {
            return Ok(IrValue::Color([nums[0], nums[1], nums[2], 1.0]));
        }
        return Err(TscnParseError::InvalidValue(s.to_string()));
    }

    // Transform3D(x1, y1, z1, x2, y2, z2, x3, y3, z3, ox, oy, oz)
    if s.starts_with("Transform3D(") && s.ends_with(')') {
        let inner = &s["Transform3D(".len()..s.len() - 1];
        let nums = parse_float_list(inner)?;
        let arr = nums.into_iter().map(|f| IrValue::F64(f as f64)).collect();
        return Ok(IrValue::Array(arr));
    }

    // NodePath("...")
    if s.starts_with("NodePath(") && s.ends_with(')') {
        let inner = &s["NodePath(".len()..s.len() - 1].trim();
        return Ok(IrValue::NodePath(unquote_godot_token(inner)));
    }

    // ExtResource("...")
    if s.starts_with("ExtResource(") && s.ends_with(')') {
        let inner = &s["ExtResource(".len()..s.len() - 1].trim();
        let id = unquote_godot_token(inner);
        if let Some(ext) = ext_resources.get(&id) {
            return Ok(IrValue::ResourcePath(ext.path.clone()));
        }
        return Ok(IrValue::ResourcePath(id));
    }

    // SubResource("...")
    if s.starts_with("SubResource(") && s.ends_with(')') {
        let inner = &s["SubResource(".len()..s.len() - 1].trim();
        let id = unquote_godot_token(inner);
        return Ok(IrValue::ResourcePath(format!("sub://{id}")));
    }

    // Array [...]
    if s.starts_with('[') && s.ends_with(']') {
        let next_depth = depth + 1;
        if next_depth > MAX_NESTING_DEPTH {
            return Err(TscnParseError::InvalidValue(format!(
                "maximum nesting depth ({MAX_NESTING_DEPTH}) exceeded"
            )));
        }
        let inner = &s[1..s.len() - 1];
        let elements = split_comma_separated(inner);
        let mut vals = Vec::with_capacity(elements.len());
        for elem in elements {
            let trimmed = elem.trim();
            if !trimmed.is_empty() {
                vals.push(parse_godot_value_with_depth(
                    trimmed,
                    ext_resources,
                    next_depth,
                )?);
            }
        }
        return Ok(IrValue::Array(vals));
    }

    // Dictionary { ... }
    if s.starts_with('{') && s.ends_with('}') {
        let next_depth = depth + 1;
        if next_depth > MAX_NESTING_DEPTH {
            return Err(TscnParseError::InvalidValue(format!(
                "maximum nesting depth ({MAX_NESTING_DEPTH}) exceeded"
            )));
        }
        let inner = &s[1..s.len() - 1];
        let pairs = split_comma_separated(inner);
        let mut map = BTreeMap::new();
        for pair in pairs {
            let pt = pair.trim();
            if pt.is_empty() {
                continue;
            }
            let Some((k_expr, v_expr)) = split_dict_entry(pt) else {
                return Err(TscnParseError::InvalidValue(format!(
                    "malformed dictionary entry: '{pt}'"
                )));
            };
            let key = unquote_godot_token(k_expr.trim().trim_start_matches('&'));
            let val = parse_godot_value_with_depth(v_expr.trim(), ext_resources, next_depth)?;
            map.insert(key, val);
        }
        return Ok(IrValue::Map(map));
    }

    // Integer
    if let Ok(i) = s.parse::<i64>() {
        return Ok(IrValue::I64(i));
    }

    // Float
    if let Ok(f) = s.parse::<f64>() {
        return Ok(IrValue::F64(f));
    }

    // Fallback: unquoted string/ident
    Ok(IrValue::String(s.to_string()))
}

fn parse_float_list(s: &str) -> Result<Vec<f32>, TscnParseError> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let p = part.trim();
        if !p.is_empty() {
            let val = p
                .parse::<f32>()
                .map_err(|_| TscnParseError::InvalidValue(s.to_string()))?;
            out.push(val);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_TSCN: &str = r#"
[gd_scene load_steps=3 format=3 uid="uid://c8xskatepark"]

[ext_resource type="PackedScene" uid="uid://obs01" path="res://skate_obstacle.tscn" id="1_obs"]

[node name="SkateSpot" type="Node3D"]

[node name="Skater" type="CharacterBody3D" parent="." groups=["players", "skaters"]]
position = Vector3(0, 1.5, 0)
rotation = Quaternion(0, 0, 0, 1)
max_speed = 14.5
trick_count = 5
is_grounded = true
camera_path = NodePath("../CameraRig")

[node name="CameraRig" type="Node3D" parent="."]
position = Vector3(0, 3, 5)

[node name="ObstacleRail" parent="." instance=ExtResource("1_obs")]
position = Vector3(5, 0, 0)

[connection signal="trick_landed" from="Skater" to="CameraRig" method="_on_trick_landed"]
"#;

    #[test]
    fn parses_godot4_tscn_scene_nodes_and_signals() {
        let ir = parse_tscn_to_ir(SAMPLE_TSCN).expect("tscn parse succeeds");
        assert_eq!(ir.name, "SkateSpot");
        assert_eq!(ir.nodes.len(), 4);

        // Find root node
        let root = ir.nodes.values().find(|n| n.name == "SkateSpot").unwrap();
        assert_eq!(root.parent, None);
        assert_eq!(root.class_name, "Node3D");

        // Find Skater
        let skater = ir.nodes.values().find(|n| n.name == "Skater").unwrap();
        assert_eq!(skater.parent, Some(root.id));
        assert_eq!(skater.class_name, "CharacterBody3D");
        assert_eq!(skater.groups, vec!["players", "skaters"]);
        assert_eq!(
            skater.properties.get("position"),
            Some(&IrValue::Vec3([0.0, 1.5, 0.0]))
        );
        assert_eq!(
            skater.properties.get("max_speed"),
            Some(&IrValue::F64(14.5))
        );
        assert_eq!(skater.properties.get("trick_count"), Some(&IrValue::I64(5)));
        assert_eq!(
            skater.properties.get("is_grounded"),
            Some(&IrValue::Bool(true))
        );

        // Find ObstacleRail with instance=ExtResource("1_obs")
        let obstacle = ir
            .nodes
            .values()
            .find(|n| n.name == "ObstacleRail")
            .unwrap();
        assert_eq!(
            obstacle.instance_scene.as_deref(),
            Some("res://skate_obstacle.tscn")
        );

        // Verify signal connection
        assert_eq!(ir.connections.len(), 1);
        let conn = &ir.connections[0];
        assert_eq!(conn.signal_name, "trick_landed");
        assert_eq!(conn.method_name, "_on_trick_landed");
        assert_eq!(conn.from_node, skater.id);
        let camera_rig = ir.nodes.values().find(|n| n.name == "CameraRig").unwrap();
        assert_eq!(conn.to_node, camera_rig.id);
    }

    #[test]
    fn parses_starter_template_skate_spot_end_to_end() {
        let tscn_src = include_str!("../../../templates/godot-migration/skate_spot.tscn");
        let ir = parse_tscn_to_ir(tscn_src).expect("template parse must succeed");
        assert_eq!(ir.name, "SkateSpot");
        assert!(ir.nodes.len() >= 5);

        let skater = ir
            .nodes
            .values()
            .find(|n| n.name == "Skater")
            .expect("skater node exists");
        assert_eq!(skater.class_name, "CharacterBody3D");
        assert!(skater.groups.contains(&"skaters".to_string()));

        let rail = ir
            .nodes
            .values()
            .find(|n| n.name == "ObstacleRail")
            .expect("obstacle rail exists");
        assert_eq!(
            rail.instance_scene.as_deref(),
            Some("res://skate_obstacle.tscn")
        );

        assert_eq!(ir.connections.len(), 1);
        assert_eq!(ir.connections[0].signal_name, "trick_landed");
    }

    #[test]
    fn export_ir_to_tscn_bidirectional_roundtrip() {
        let tscn_src = include_str!("../../../templates/godot-migration/skate_spot.tscn");
        let ir = parse_tscn_to_ir(tscn_src).expect("initial parse must succeed");

        let exported_tscn = export_ir_to_tscn(&ir);
        assert!(exported_tscn.contains("[gd_scene format=3"));
        assert!(exported_tscn.contains("[node name=\"SkateSpot\" type=\"Node3D\"]"));
        assert!(exported_tscn.contains("[node name=\"Skater\" type=\"CharacterBody3D\""));
        assert!(exported_tscn.contains("groups=[\"players\", \"skaters\"]"));

        // Parse back exported TSCN
        let roundtrip_ir =
            parse_tscn_to_ir(&exported_tscn).expect("parse of exported tscn must succeed");
        assert_eq!(roundtrip_ir.name, ir.name);
        assert_eq!(roundtrip_ir.nodes.len(), ir.nodes.len());
        assert_eq!(roundtrip_ir.connections.len(), ir.connections.len());
    }

    #[test]
    fn hostile_tscn_1024_deep_arrays_and_dicts_return_err_without_stack_overflow() {
        let deep_arr = format!("{}{}", "[".repeat(1024), "]".repeat(1024));
        let err_arr = parse_godot_value(&deep_arr, &BTreeMap::new())
            .expect_err("1024-deep array must fail with depth limit");
        assert!(matches!(err_arr, TscnParseError::InvalidValue(_)));

        let mut deep_dict = String::new();
        for _ in 0..1024 {
            deep_dict.push_str("{\"a\":");
        }
        deep_dict.push('1');
        for _ in 0..1024 {
            deep_dict.push('}');
        }
        let err_dict = parse_godot_value(&deep_dict, &BTreeMap::new())
            .expect_err("1024-deep dict must fail with depth limit");
        assert!(matches!(err_dict, TscnParseError::InvalidValue(_)));

        let raw_braces = format!("{}{}", "{".repeat(1024), "}".repeat(1024));
        let err_raw = parse_godot_value(&raw_braces, &BTreeMap::new())
            .expect_err("1024-deep raw braces must fail cleanly");
        assert!(matches!(err_raw, TscnParseError::InvalidValue(_)));

        let tscn_bomb = format!(
            "[gd_scene format=3]\n[node name=\"Root\" type=\"Node3D\"]\nbomb = {deep_arr}\n"
        );
        assert!(parse_tscn_to_ir(&tscn_bomb).is_err());
    }

    #[test]
    fn tscn_escaped_quotes_and_sub_resources_roundtrip_cleanly() {
        let src = r#"[gd_scene format=3 uid="uid://esc_sub"]

[sub_resource type="BoxShape3D" id="Box_1"]
size = Vector3(2, 3, 4)
label = "quoted \"box, 1\" \\end"

[node name="Root" type="Node3D"]
dialogue = ["Hello, \"world\"", "Second = \"quoted, item\"", "Trailing\\"]
meta = {
  "quote": "say \"hi, there: friend\"",
  "nested": [1, 2, 3]
}

[node name="Collider" type="CollisionShape3D" parent="."]
shape = SubResource("Box_1")
"#;
        let doc = parse_tscn_document(src).expect("sub_resource & escaped quotes parse");
        assert_eq!(doc.sub_resources.len(), 1);
        let box_sub = doc.sub_resources.get("Box_1").expect("Box_1 sub_resource");
        assert_eq!(box_sub.res_type, "BoxShape3D");
        assert_eq!(
            box_sub.properties.get("size"),
            Some(&IrValue::Vec3([2.0, 3.0, 4.0]))
        );
        assert_eq!(
            box_sub.properties.get("label"),
            Some(&IrValue::String("quoted \"box, 1\" \\end".to_string()))
        );

        let root = doc.scene.nodes.values().find(|n| n.name == "Root").unwrap();
        assert_eq!(
            root.properties.get("dialogue"),
            Some(&IrValue::Array(vec![
                IrValue::String("Hello, \"world\"".into()),
                IrValue::String("Second = \"quoted, item\"".into()),
                IrValue::String("Trailing\\".into()),
            ]))
        );

        let exported = export_ir_to_tscn(&doc.scene);
        assert!(exported.contains("[sub_resource type=\"BoxShape3D\" id=\"Box_1\"]"));
        let reparsed = parse_tscn_document(&exported).expect("exported sub_resource reparses");
        assert_eq!(reparsed.sub_resources, doc.sub_resources);
        assert_eq!(reparsed.scene.nodes.len(), doc.scene.nodes.len());
    }

    #[test]
    fn export_ir_to_tscn_handles_120_level_deep_tree_via_iterative_dfs() {
        let mut scene = IrScene::new("DeepTree");
        let mut prev_id = None;
        for depth in 0..120u32 {
            let id = NodeId::new(depth + 1, 1).unwrap();
            let node = IrNode {
                id,
                name: format!("L{depth}"),
                class_name: "Node3D".into(),
                parent: prev_id,
                instance_scene: None,
                properties: BTreeMap::new(),
                groups: Vec::new(),
            };
            scene.nodes.insert(id, node);
            prev_id = Some(id);
        }

        let exported = export_ir_to_tscn(&scene);
        let reparsed = parse_tscn_to_ir(&exported).expect("120-deep exported scene must reparse");
        assert_eq!(reparsed.nodes.len(), 120);

        // Verify the leaf node at depth 119 retained its full parent chain (not truncated at 50)
        let expected_leaf_parent = (1..119)
            .map(|d| format!("L{d}"))
            .collect::<Vec<_>>()
            .join("/");
        assert!(
            exported.contains(&format!("parent=\"{expected_leaf_parent}\"")),
            "120-deep leaf parent path must be intact"
        );
    }

    #[test]
    fn export_ir_to_tscn_emits_sub_resources_in_dependency_order() {
        let src = r#"[gd_scene format=3 uid="uid://sub_deps"]

[sub_resource type="StandardMaterial3D" id="Z_material"]
albedo_color = Color(1, 0, 0, 1)

[sub_resource type="ArrayMesh" id="M_nested"]
layers = {"mat": SubResource("Z_material")}

[sub_resource type="BoxMesh" id="A_mesh"]
material = SubResource("Z_material")
fallback = [SubResource("M_nested")]

[node name="Root" type="Node3D"]
mesh = SubResource("A_mesh")
"#;
        let doc = parse_tscn_document(src).expect("parse dependency scene");
        let exported = export_ir_to_tscn(&doc.scene);

        let pos_z = exported
            .find("[sub_resource type=\"StandardMaterial3D\" id=\"Z_material\"]")
            .expect("Z_material emitted");
        let pos_m = exported
            .find("[sub_resource type=\"ArrayMesh\" id=\"M_nested\"]")
            .expect("M_nested emitted");
        let pos_a = exported
            .find("[sub_resource type=\"BoxMesh\" id=\"A_mesh\"]")
            .expect("A_mesh emitted");

        assert!(
            pos_z < pos_m && pos_m < pos_a,
            "sub-resources must be emitted in dependency order (Z -> M -> A):\n{exported}"
        );

        let reparsed = parse_tscn_document(&exported).expect("reparse ordered scene");
        assert_eq!(reparsed.sub_resources, doc.sub_resources);
    }

    #[test]
    fn export_ir_to_tscn_sub_resource_cycle_terminates_and_preserves_all() {
        let src = r#"[gd_scene format=3 uid="uid://sub_cycle"]

[sub_resource type="Resource" id="B_cycle"]
other = SubResource("A_cycle")

[sub_resource type="Resource" id="A_cycle"]
other = SubResource("B_cycle")
self_ref = SubResource("A_cycle")

[node name="Root" type="Node3D"]
"#;
        let doc = parse_tscn_document(src).expect("parse cyclic sub-resources");
        let exported = export_ir_to_tscn(&doc.scene);
        assert!(exported.contains("[sub_resource type=\"Resource\" id=\"A_cycle\"]"));
        assert!(exported.contains("[sub_resource type=\"Resource\" id=\"B_cycle\"]"));
        let reparsed = parse_tscn_document(&exported).expect("reparse cyclic scene");
        assert_eq!(reparsed.sub_resources, doc.sub_resources);
    }
}
