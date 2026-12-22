//! Biovision Hierarchy (`.bvh`) Motion-Capture Importer, Forward Kinematics,
//! Motion-Matching Feature Extractor, and Mixamo 24-Bone Skeleton Remapper.
//!
//! Designed against real-world mocap corpora (Bandai Namco Research Motion
//! Datasets 1 & 2, Ubisoft LAFAN1, CMU Mocap, and Mixamo rigs):
//! - Zero-panic parsing with strict validation of `HIERARCHY` and `MOTION` blocks
//! - Handles both LAFAN1-style (`ROOT Hips` 6-channel + 3-channel child joints)
//!   and Bandai-style (`ROOT joint_Root` + per-joint 6-channel `Xposition..Yrotation`)
//! - Respects exact per-joint Euler rotation channel orders (`ZXY`, `ZYX`, `XYZ`, etc.)
//! - Extracts root planar velocity, facing direction, future root trajectories
//!   (`+0.2s`, `+0.4s`, `+0.6s`), foot local positions/velocities, and foot-lock flags
//! - Remaps BVH / CMU / Bandai / LAFAN1 / Mixamo joint names onto the 24-bone
//!   Andreas/Mixamo human skeleton.

use bevy_math::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Number of joints in the canonical Andreas/Mixamo 24-bone human skeleton.
pub const MIXAMO_24_BONE_COUNT: usize = 24;

/// Canonical 24 Mixamo joint names matching the Andreas hero skeleton.
pub const MIXAMO_24_BONE_NAMES: [&str; MIXAMO_24_BONE_COUNT] = [
    "mixamorig:Hips",
    "mixamorig:Spine",
    "mixamorig:Spine1",
    "mixamorig:Spine2",
    "mixamorig:Neck",
    "mixamorig:Head",
    "mixamorig:HeadTop_End",
    "mixamorig:LeftShoulder",
    "mixamorig:LeftArm",
    "mixamorig:LeftForeArm",
    "mixamorig:LeftHand",
    "mixamorig:RightShoulder",
    "mixamorig:RightArm",
    "mixamorig:RightForeArm",
    "mixamorig:RightHand",
    "mixamorig:LeftUpLeg",
    "mixamorig:LeftLeg",
    "mixamorig:LeftFoot",
    "mixamorig:LeftToeBase",
    "mixamorig:RightUpLeg",
    "mixamorig:RightLeg",
    "mixamorig:RightFoot",
    "mixamorig:RightToeBase",
    "mixamorig:HeadFront",
];

/// Errors returned by [`parse_bvh`] on malformed, non-finite, or truncated BVH data.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum BvhError {
    #[error("empty BVH input")]
    EmptyInput,
    #[error("missing HIERARCHY section")]
    MissingHierarchy,
    #[error("missing ROOT joint declaration")]
    MissingRoot,
    #[error("multiple ROOT declarations are not supported")]
    DuplicateRoot,
    #[error("unexpected token `{token}` at line {line}")]
    UnexpectedToken { line: usize, token: String },
    #[error("unexpected end of HIERARCHY block (unclosed brace)")]
    UnclosedBrace,
    #[error("unexpected closing brace `}}` at line {line}")]
    UnexpectedClosingBrace { line: usize },
    #[error("missing `{{` after joint declaration `{joint}` at line {line}")]
    MissingOpenBrace { line: usize, joint: String },
    #[error("missing joint name at line {line}")]
    MissingJointName { line: usize },
    #[error("joint `{joint}` is missing an OFFSET declaration")]
    MissingOffset { joint: String },
    #[error("invalid OFFSET at line {line}: {reason}")]
    InvalidOffset { line: usize, reason: String },
    #[error("invalid CHANNELS declaration at line {line}: {reason}")]
    InvalidChannels { line: usize, reason: String },
    #[error("invalid End Site block at line {line}: {reason}")]
    InvalidEndSite { line: usize, reason: String },
    #[error("missing MOTION section")]
    MissingMotion,
    #[error("missing `Frames:` header in MOTION section")]
    MissingFrameCount,
    #[error("invalid `Frames:` value `{value}` at line {line}")]
    InvalidFrameCount { line: usize, value: String },
    #[error("missing `Frame Time:` header in MOTION section")]
    MissingFrameTime,
    #[error("invalid `Frame Time:` value `{value}` at line {line}")]
    InvalidFrameTime { line: usize, value: String },
    #[error("non-finite or unparseable float `{value}` at line {line}")]
    InvalidFloat { line: usize, value: String },
    #[error("truncated MOTION data: declared {expected} frames, found {found}")]
    TruncatedMotion { expected: usize, found: usize },
    #[error("frame {frame} at line {line} has {found} channel values, expected {expected}")]
    FrameChannelMismatch {
        frame: usize,
        line: usize,
        expected: usize,
        found: usize,
    },
    #[error("unexpected trailing data after frame {expected} at line {line}")]
    TrailingMotionData { expected: usize, line: usize },
}

/// Single BVH degree-of-freedom channel on a joint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BvhChannel {
    XPosition,
    YPosition,
    ZPosition,
    XRotation,
    YRotation,
    ZRotation,
}

impl BvhChannel {
    fn from_token(token: &str) -> Option<Self> {
        match token {
            "Xposition" => Some(Self::XPosition),
            "Yposition" => Some(Self::YPosition),
            "Zposition" => Some(Self::ZPosition),
            "Xrotation" => Some(Self::XRotation),
            "Yrotation" => Some(Self::YRotation),
            "Zrotation" => Some(Self::ZRotation),
            _ => None,
        }
    }
}

/// One joint node in a parsed BVH skeleton hierarchy (stored in pre-order).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BvhJoint {
    /// Joint name from the `ROOT` or `JOINT` header.
    pub name: String,
    /// Parent joint index in [`BvhClip::joints`], or `None` for the root.
    pub parent: Option<usize>,
    /// Direct child joint indices in [`BvhClip::joints`].
    pub children: Vec<usize>,
    /// Static rest offset relative to parent.
    pub offset: [f32; 3],
    /// Ordered channels consumed per frame for this joint.
    pub channels: Vec<BvhChannel>,
    /// Starting index of this joint's channels inside each frame vector.
    pub channel_offset: usize,
    /// Optional `End Site` tip offset relative to this joint.
    pub end_site_offset: Option<[f32; 3]>,
}

/// Parsed BVH skeleton and motion capture clip.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BvhClip {
    /// Joints in pre-order traversal (`joints[0]` is always the `ROOT`).
    pub joints: Vec<BvhJoint>,
    /// Total number of float channels per frame.
    pub total_channels: usize,
    /// Duration of one frame in seconds (`Frame Time:`).
    pub frame_time: f32,
    /// Raw per-frame channel vectors (`frames.len() == declared_frame_count`).
    pub frames: Vec<Vec<f32>>,
}

impl BvhClip {
    /// Looks up a joint index by exact name, falling back to ASCII case-insensitive match.
    pub fn find_joint_index(&self, name: &str) -> Option<usize> {
        self.joints.iter().position(|j| j.name == name).or_else(|| {
            self.joints
                .iter()
                .position(|j| j.name.eq_ignore_ascii_case(name))
        })
    }

    /// Duration of the clip in seconds.
    pub fn duration_seconds(&self) -> f32 {
        self.frames.len() as f32 * self.frame_time
    }
}

/// Parses a finite `f32` from a token, rejecting `NaN`, `inf`, and invalid syntax.
fn parse_finite_f32(token: &str, line: usize) -> Result<f32, BvhError> {
    let val = token.parse::<f32>().map_err(|_| BvhError::InvalidFloat {
        line,
        value: token.to_owned(),
    })?;
    if !val.is_finite() {
        return Err(BvhError::InvalidFloat {
            line,
            value: token.to_owned(),
        });
    }
    Ok(val)
}

/// Parses an `OFFSET x y z` line (after stripping the `OFFSET` keyword).
fn parse_offset_tokens(tokens: &[&str], line: usize) -> Result<[f32; 3], BvhError> {
    if tokens.len() != 3 {
        return Err(BvhError::InvalidOffset {
            line,
            reason: format!("expected 3 coordinates, found {}", tokens.len()),
        });
    }
    let x = parse_finite_f32(tokens[0], line)?;
    let y = parse_finite_f32(tokens[1], line)?;
    let z = parse_finite_f32(tokens[2], line)?;
    Ok([x, y, z])
}

/// Parses a `CHANNELS n c1 ... cn` line (after stripping the `CHANNELS` keyword).
fn parse_channels_tokens(tokens: &[&str], line: usize) -> Result<Vec<BvhChannel>, BvhError> {
    if tokens.is_empty() {
        return Err(BvhError::InvalidChannels {
            line,
            reason: "missing channel count".to_owned(),
        });
    }
    let count = tokens[0]
        .parse::<usize>()
        .map_err(|_| BvhError::InvalidChannels {
            line,
            reason: format!("invalid channel count `{}`", tokens[0]),
        })?;
    if count != tokens.len() - 1 {
        return Err(BvhError::InvalidChannels {
            line,
            reason: format!(
                "declared {count} channels, found {} channel names",
                tokens.len() - 1
            ),
        });
    }
    let mut channels = Vec::with_capacity(count);
    for &ch_tok in &tokens[1..] {
        let ch = BvhChannel::from_token(ch_tok).ok_or_else(|| BvhError::InvalidChannels {
            line,
            reason: format!("unknown channel `{ch_tok}`"),
        })?;
        channels.push(ch);
    }
    Ok(channels)
}

#[derive(Debug)]
enum BlockFrame {
    Joint {
        joint_idx: usize,
        has_offset: bool,
        has_channels: bool,
        expect_open_brace: bool,
    },
    EndSite {
        owner_joint_idx: usize,
        has_offset: bool,
        expect_open_brace: bool,
    },
}

/// Parses a `.bvh` text document into a validated [`BvhClip`] without panicking.
///
/// Rejects malformed headers, unbalanced braces, unknown channels, `NaN`/`Inf`
/// floats, non-positive frame times, and truncated motion frames cleanly.
pub fn parse_bvh(text: &str) -> Result<BvhClip, BvhError> {
    if text.trim().is_empty() {
        return Err(BvhError::EmptyInput);
    }

    let mut lines = text.lines().enumerate().peekable();

    // Locate HIERARCHY header.
    let mut saw_hierarchy = false;
    while let Some((_, raw)) = lines.peek().copied() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            lines.next();
            continue;
        }
        if trimmed == "HIERARCHY" {
            saw_hierarchy = true;
            lines.next();
        }
        break;
    }
    if !saw_hierarchy {
        return Err(BvhError::MissingHierarchy);
    }

    let mut joints: Vec<BvhJoint> = Vec::new();
    let mut total_channels: usize = 0;
    let mut stack: Vec<BlockFrame> = Vec::new();
    let mut saw_root = false;
    let mut saw_motion = false;

    for (idx, raw) in &mut lines {
        let line_no = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }

        if trimmed == "MOTION" {
            if !stack.is_empty() {
                return Err(BvhError::UnclosedBrace);
            }
            saw_motion = true;
            break;
        }

        // If the previous header expected `{` on the next line, enforce it now.
        if let Some(top) = stack.last_mut() {
            let expecting = match top {
                BlockFrame::Joint {
                    expect_open_brace, ..
                }
                | BlockFrame::EndSite {
                    expect_open_brace, ..
                } => expect_open_brace,
            };
            if *expecting {
                if trimmed == "{" {
                    *expecting = false;
                    continue;
                }
                let joint_name = match top {
                    BlockFrame::Joint { joint_idx, .. } => joints[*joint_idx].name.clone(),
                    BlockFrame::EndSite { .. } => "End Site".to_owned(),
                };
                return Err(BvhError::MissingOpenBrace {
                    line: line_no,
                    joint: joint_name,
                });
            }
        }

        if trimmed == "}" {
            let popped = stack
                .pop()
                .ok_or(BvhError::UnexpectedClosingBrace { line: line_no })?;
            match popped {
                BlockFrame::Joint {
                    joint_idx,
                    has_offset,
                    ..
                } => {
                    if !has_offset {
                        return Err(BvhError::MissingOffset {
                            joint: joints[joint_idx].name.clone(),
                        });
                    }
                }
                BlockFrame::EndSite {
                    owner_joint_idx,
                    has_offset,
                    ..
                } => {
                    if !has_offset {
                        return Err(BvhError::InvalidEndSite {
                            line: line_no,
                            reason: format!(
                                "End Site under `{}` is missing OFFSET",
                                joints[owner_joint_idx].name
                            ),
                        });
                    }
                }
            }
            continue;
        }

        if trimmed == "{" {
            return Err(BvhError::UnexpectedToken {
                line: line_no,
                token: "{".to_owned(),
            });
        }

        // Strip an optional trailing `{` on declaration lines (e.g., `ROOT Hips {`).
        let (decl, inline_brace) = if let Some(prefix) = trimmed.strip_suffix('{') {
            (prefix.trim_end(), true)
        } else {
            (trimmed, false)
        };

        let tokens: Vec<&str> = decl.split_ascii_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }

        match tokens[0] {
            "ROOT" => {
                if saw_root {
                    return Err(BvhError::DuplicateRoot);
                }
                if !stack.is_empty() {
                    return Err(BvhError::UnexpectedToken {
                        line: line_no,
                        token: "ROOT".to_owned(),
                    });
                }
                let name = decl
                    .strip_prefix("ROOT")
                    .map(str::trim)
                    .unwrap_or("")
                    .to_owned();
                if name.is_empty() {
                    return Err(BvhError::MissingJointName { line: line_no });
                }
                saw_root = true;
                let joint_idx = joints.len();
                joints.push(BvhJoint {
                    name,
                    parent: None,
                    children: Vec::new(),
                    offset: [0.0; 3],
                    channels: Vec::new(),
                    channel_offset: total_channels,
                    end_site_offset: None,
                });
                stack.push(BlockFrame::Joint {
                    joint_idx,
                    has_offset: false,
                    has_channels: false,
                    expect_open_brace: !inline_brace,
                });
            }
            "JOINT" => {
                let parent_idx = match stack.last() {
                    Some(BlockFrame::Joint { joint_idx, .. }) => *joint_idx,
                    Some(BlockFrame::EndSite { .. }) => {
                        return Err(BvhError::InvalidEndSite {
                            line: line_no,
                            reason: "JOINT cannot appear inside End Site".to_owned(),
                        });
                    }
                    None => {
                        return Err(BvhError::UnexpectedToken {
                            line: line_no,
                            token: "JOINT".to_owned(),
                        });
                    }
                };
                let name = decl
                    .strip_prefix("JOINT")
                    .map(str::trim)
                    .unwrap_or("")
                    .to_owned();
                if name.is_empty() {
                    return Err(BvhError::MissingJointName { line: line_no });
                }
                let joint_idx = joints.len();
                joints[parent_idx].children.push(joint_idx);
                joints.push(BvhJoint {
                    name,
                    parent: Some(parent_idx),
                    children: Vec::new(),
                    offset: [0.0; 3],
                    channels: Vec::new(),
                    channel_offset: total_channels,
                    end_site_offset: None,
                });
                stack.push(BlockFrame::Joint {
                    joint_idx,
                    has_offset: false,
                    has_channels: false,
                    expect_open_brace: !inline_brace,
                });
            }
            "End" if tokens.len() == 2 && tokens[1] == "Site" => {
                let owner_joint_idx = match stack.last() {
                    Some(BlockFrame::Joint { joint_idx, .. }) => *joint_idx,
                    _ => {
                        return Err(BvhError::InvalidEndSite {
                            line: line_no,
                            reason: "End Site must be inside a JOINT or ROOT block".to_owned(),
                        });
                    }
                };
                stack.push(BlockFrame::EndSite {
                    owner_joint_idx,
                    has_offset: false,
                    expect_open_brace: !inline_brace,
                });
            }
            "OFFSET" => {
                if inline_brace {
                    return Err(BvhError::UnexpectedToken {
                        line: line_no,
                        token: "{".to_owned(),
                    });
                }
                let offset = parse_offset_tokens(&tokens[1..], line_no)?;
                match stack.last_mut() {
                    Some(BlockFrame::Joint {
                        joint_idx,
                        has_offset,
                        ..
                    }) => {
                        if *has_offset {
                            return Err(BvhError::InvalidOffset {
                                line: line_no,
                                reason: format!(
                                    "duplicate OFFSET on joint `{}`",
                                    joints[*joint_idx].name
                                ),
                            });
                        }
                        joints[*joint_idx].offset = offset;
                        *has_offset = true;
                    }
                    Some(BlockFrame::EndSite {
                        owner_joint_idx,
                        has_offset,
                        ..
                    }) => {
                        if *has_offset {
                            return Err(BvhError::InvalidEndSite {
                                line: line_no,
                                reason: "duplicate OFFSET inside End Site".to_owned(),
                            });
                        }
                        joints[*owner_joint_idx].end_site_offset = Some(offset);
                        *has_offset = true;
                    }
                    None => {
                        return Err(BvhError::UnexpectedToken {
                            line: line_no,
                            token: "OFFSET".to_owned(),
                        });
                    }
                }
            }
            "CHANNELS" => {
                if inline_brace {
                    return Err(BvhError::UnexpectedToken {
                        line: line_no,
                        token: "{".to_owned(),
                    });
                }
                let parsed_channels = parse_channels_tokens(&tokens[1..], line_no)?;
                match stack.last_mut() {
                    Some(BlockFrame::Joint {
                        joint_idx,
                        has_channels,
                        ..
                    }) => {
                        if *has_channels {
                            return Err(BvhError::InvalidChannels {
                                line: line_no,
                                reason: format!(
                                    "duplicate CHANNELS on joint `{}`",
                                    joints[*joint_idx].name
                                ),
                            });
                        }
                        joints[*joint_idx].channel_offset = total_channels;
                        total_channels += parsed_channels.len();
                        joints[*joint_idx].channels = parsed_channels;
                        *has_channels = true;
                    }
                    Some(BlockFrame::EndSite { .. }) => {
                        return Err(BvhError::InvalidEndSite {
                            line: line_no,
                            reason: "CHANNELS cannot appear inside End Site".to_owned(),
                        });
                    }
                    None => {
                        return Err(BvhError::UnexpectedToken {
                            line: line_no,
                            token: "CHANNELS".to_owned(),
                        });
                    }
                }
            }
            other => {
                return Err(BvhError::UnexpectedToken {
                    line: line_no,
                    token: other.to_owned(),
                });
            }
        }
    }

    if !saw_root {
        return Err(BvhError::MissingRoot);
    }
    if !stack.is_empty() {
        return Err(BvhError::UnclosedBrace);
    }
    if !saw_motion {
        return Err(BvhError::MissingMotion);
    }

    // Parse `Frames:` header.
    let mut frame_count: Option<usize> = None;
    for (idx, raw) in &mut lines {
        let line_no = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Frames:") {
            let val_str = rest.trim();
            let count = val_str
                .parse::<usize>()
                .map_err(|_| BvhError::InvalidFrameCount {
                    line: line_no,
                    value: val_str.to_owned(),
                })?;
            frame_count = Some(count);
            break;
        }
        return Err(BvhError::UnexpectedToken {
            line: line_no,
            token: trimmed.to_owned(),
        });
    }
    let expected_frames = frame_count.ok_or(BvhError::MissingFrameCount)?;

    // Parse `Frame Time:` header.
    let mut frame_time_opt: Option<f32> = None;
    for (idx, raw) in &mut lines {
        let line_no = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Frame Time:") {
            let val_str = rest.trim();
            let dt = val_str
                .parse::<f32>()
                .map_err(|_| BvhError::InvalidFrameTime {
                    line: line_no,
                    value: val_str.to_owned(),
                })?;
            if !dt.is_finite() || dt <= 0.0 {
                return Err(BvhError::InvalidFrameTime {
                    line: line_no,
                    value: val_str.to_owned(),
                });
            }
            frame_time_opt = Some(dt);
            break;
        }
        return Err(BvhError::UnexpectedToken {
            line: line_no,
            token: trimmed.to_owned(),
        });
    }
    let frame_time = frame_time_opt.ok_or(BvhError::MissingFrameTime)?;

    // Parse motion frame rows.
    let mut frames: Vec<Vec<f32>> = Vec::with_capacity(expected_frames.min(16_384));
    for (idx, raw) in lines {
        let line_no = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if frames.len() >= expected_frames {
            return Err(BvhError::TrailingMotionData {
                expected: expected_frames,
                line: line_no,
            });
        }

        let tokens: Vec<&str> = trimmed.split_ascii_whitespace().collect();
        if tokens.len() != total_channels {
            return Err(BvhError::FrameChannelMismatch {
                frame: frames.len(),
                line: line_no,
                expected: total_channels,
                found: tokens.len(),
            });
        }

        let mut row = Vec::with_capacity(total_channels);
        for tok in tokens {
            row.push(parse_finite_f32(tok, line_no)?);
        }
        frames.push(row);
    }

    if frames.len() < expected_frames {
        return Err(BvhError::TruncatedMotion {
            expected: expected_frames,
            found: frames.len(),
        });
    }

    Ok(BvhClip {
        joints,
        total_channels,
        frame_time,
        frames,
    })
}

/// Evaluates local `(translation, rotation)` for each joint on `frame_idx`.
///
/// Respects exact per-joint Euler channel order (`q = q * axis_rot`).
/// For joints that declare position channels (`Xposition`/`Yposition`/`Zposition`),
/// those frame values set the corresponding local translation component (matching
/// both LAFAN1 root-only 6-channel and Bandai all-joint 6-channel BVH files).
fn evaluate_frame_local_transforms(clip: &BvhClip, frame_idx: usize) -> Vec<(Vec3, Quat)> {
    let Some(frame) = clip.frames.get(frame_idx) else {
        return Vec::new();
    };
    let mut locals = Vec::with_capacity(clip.joints.len());
    for joint in &clip.joints {
        let mut local_pos = Vec3::from_array(joint.offset);
        let mut local_rot = Quat::IDENTITY;

        let end = joint.channel_offset.saturating_add(joint.channels.len());
        if let Some(vals) = frame.get(joint.channel_offset..end) {
            for (&ch, &val) in joint.channels.iter().zip(vals.iter()) {
                match ch {
                    BvhChannel::XPosition => local_pos.x = val,
                    BvhChannel::YPosition => local_pos.y = val,
                    BvhChannel::ZPosition => local_pos.z = val,
                    BvhChannel::XRotation => {
                        local_rot *= Quat::from_rotation_x(val.to_radians());
                    }
                    BvhChannel::YRotation => {
                        local_rot *= Quat::from_rotation_y(val.to_radians());
                    }
                    BvhChannel::ZRotation => {
                        local_rot *= Quat::from_rotation_z(val.to_radians());
                    }
                }
            }
        }
        locals.push((local_pos, local_rot.normalize()));
    }
    locals
}

/// Evaluates world-space `(position, rotation_quat)` for every joint at `frame_idx`.
///
/// Returns an empty `Vec` if `frame_idx >= clip.frames.len()` (never panics).
pub fn evaluate_frame_world_transforms(clip: &BvhClip, frame_idx: usize) -> Vec<(Vec3, Quat)> {
    let locals = evaluate_frame_local_transforms(clip, frame_idx);
    if locals.is_empty() {
        return Vec::new();
    }

    let mut world: Vec<(Vec3, Quat)> = Vec::with_capacity(clip.joints.len());
    for (idx, joint) in clip.joints.iter().enumerate() {
        let (local_pos, local_rot) = locals[idx];
        let (world_pos, world_rot) = match joint.parent {
            None => (local_pos, local_rot),
            Some(parent_idx) => {
                // Pre-order guarantees `parent_idx < idx`, using `.get` for zero-panic safety.
                if let Some(&(p_pos, p_rot)) = world.get(parent_idx) {
                    (p_pos + p_rot * local_pos, (p_rot * local_rot).normalize())
                } else {
                    (local_pos, local_rot)
                }
            }
        };
        world.push((world_pos, world_rot));
    }
    world
}

/// Evaluates world-space `[x, y, z]` joint positions at `frame_idx`.
///
/// Respects each joint's exact `CHANNELS` Euler rotation order and position
/// channels. Returns an empty `Vec` if `frame_idx` is out of bounds.
pub fn evaluate_frame_world_positions(clip: &BvhClip, frame_idx: usize) -> Vec<[f32; 3]> {
    evaluate_frame_world_transforms(clip, frame_idx)
        .into_iter()
        .map(|(pos, _)| pos.to_array())
        .collect()
}

/// Tuning parameters for [`extract_motion_matching_database_with_config`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotionMatchingConfig {
    /// Multiplier converting BVH coordinates into meters (`1.0` for meters, `0.01` for cm).
    pub unit_scale: f32,
    /// Maximum world Y height (after `unit_scale`) for a foot to be considered planted.
    pub foot_lock_height_threshold: f32,
    /// Maximum 3D foot speed (in scaled units/s) for a foot to be considered locked.
    pub foot_lock_speed_threshold: f32,
}

impl Default for MotionMatchingConfig {
    fn default() -> Self {
        Self {
            unit_scale: 1.0,
            foot_lock_height_threshold: 0.15,
            foot_lock_speed_threshold: 0.35,
        }
    }
}

impl MotionMatchingConfig {
    /// Preset configuration for centimeter-scale mocap datasets (Bandai Namco, LAFAN1).
    pub fn centimeters() -> Self {
        Self {
            unit_scale: 0.01,
            ..Self::default()
        }
    }
}

/// Extracted pose and trajectory feature vector for one frame of a BVH clip.
///
/// Local-space vectors use the character ground-plane basis where `[x, y, z]`
/// maps `x = anatomical left`, `y = world up`, and `z = forward facing direction`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotionPoseFeature {
    /// Source frame index in the [`BvhClip`].
    pub frame_index: usize,
    /// Timestamp of this frame in seconds.
    pub time_seconds: f32,
    /// Root world position (scaled by `unit_scale`).
    pub root_world_position: [f32; 3],
    /// Root planar velocity `[vx, vz]` in world XZ coordinates.
    pub root_planar_velocity: [f32; 2],
    /// Root planar velocity `[local_left, local_forward]` in root-local coordinates.
    pub root_local_velocity: [f32; 2],
    /// Unit horizontal facing direction `[fx, fz]` in world XZ coordinates.
    pub facing_direction: [f32; 2],
    /// Future root XZ offset at `+0.2s` in current root-local `[left, forward]` coordinates.
    pub trajectory_offset_200ms: [f32; 2],
    /// Future root XZ offset at `+0.4s` in current root-local `[left, forward]` coordinates.
    pub trajectory_offset_400ms: [f32; 2],
    /// Future root XZ offset at `+0.6s` in current root-local `[left, forward]` coordinates.
    pub trajectory_offset_600ms: [f32; 2],
    /// Left foot position relative to root in root-local `[left, up, forward]` coordinates.
    pub left_foot_local_pos: [f32; 3],
    /// Right foot position relative to root in root-local `[left, up, forward]` coordinates.
    pub right_foot_local_pos: [f32; 3],
    /// Left foot velocity in root-local `[left, up, forward]` coordinates.
    pub left_foot_local_velocity: [f32; 3],
    /// Right foot velocity in root-local `[left, up, forward]` coordinates.
    pub right_foot_local_velocity: [f32; 3],
    /// Left foot world Y height (scaled by `unit_scale`).
    pub left_foot_world_y: f32,
    /// Right foot world Y height (scaled by `unit_scale`).
    pub right_foot_world_y: f32,
    /// Left foot 3D world speed (scaled units/s).
    pub left_foot_speed: f32,
    /// Right foot 3D world speed (scaled units/s).
    pub right_foot_speed: f32,
    /// `true` when `left_foot_world_y < height_threshold && left_foot_speed < speed_threshold`.
    pub left_foot_locked: bool,
    /// `true` when `right_foot_world_y < height_threshold && right_foot_speed < speed_threshold`.
    pub right_foot_locked: bool,
}

/// Resolves the effective motion root joint index.
///
/// Bandai Namco BVH files wrap `Hips` inside a static `joint_Root` origin node;
/// in that case we promote `Hips`/`Pelvis` as the motion root so root velocity
/// and facing reflect actual character locomotion.
fn resolve_motion_root_index(clip: &BvhClip, frame_transforms: &[Vec<(Vec3, Quat)>]) -> usize {
    if clip.joints.len() > 1 {
        let root_name = normalize_joint_stem(&clip.joints[0].name);
        if root_name == "jointroot" || root_name == "root" {
            let root_is_static = frame_transforms
                .windows(2)
                .all(|w| w[0][0].0.distance_squared(w[1][0].0) < 1e-8);
            if root_is_static
                && let Some(hips_idx) = clip.joints.iter().position(|j| {
                    matches!(normalize_joint_stem(&j.name).as_str(), "hips" | "pelvis")
                })
            {
                return hips_idx;
            }
        }
    }
    0
}

/// Computes central/forward/backward velocity at `frame_idx`.
fn compute_velocity_3d(samples: &[Vec3], frame_idx: usize, dt: f32) -> Vec3 {
    let n = samples.len();
    if n <= 1 || dt <= 0.0 {
        return Vec3::ZERO;
    }
    if frame_idx == 0 {
        (samples[1] - samples[0]) / dt
    } else if frame_idx + 1 >= n {
        (samples[n - 1] - samples[n - 2]) / dt
    } else {
        (samples[frame_idx + 1] - samples[frame_idx - 1]) / (2.0 * dt)
    }
}

/// Samples a `Vec2` trajectory curve at `target_time` using linear interpolation, clamped to clip end.
fn sample_xz_at_time(positions: &[Vec3], dt: f32, target_time: f32) -> Vec2 {
    if positions.is_empty() {
        return Vec2::ZERO;
    }
    if positions.len() == 1 || dt <= 0.0 || target_time <= 0.0 {
        return Vec2::new(positions[0].x, positions[0].z);
    }
    let f_idx = target_time / dt;
    let max_idx = (positions.len() - 1) as f32;
    if f_idx >= max_idx {
        let last = positions[positions.len() - 1];
        return Vec2::new(last.x, last.z);
    }
    let lo = f_idx.floor() as usize;
    let hi = (lo + 1).min(positions.len() - 1);
    let alpha = f_idx - lo as f32;
    let p = positions[lo].lerp(positions[hi], alpha);
    Vec2::new(p.x, p.z)
}

/// Projects world delta `(dx, dy, dz)` into root-local `[left, up, forward]`.
fn world_to_root_local_3d(delta: Vec3, facing_xz: Vec2) -> [f32; 3] {
    let forward = Vec3::new(facing_xz.x, 0.0, facing_xz.y).normalize_or(Vec3::Z);
    let left = Vec3::Y.cross(forward).normalize_or(Vec3::X);
    [delta.dot(left), delta.y, delta.dot(forward)]
}

/// Projects world XZ delta into root-local `[left, forward]`.
fn world_to_root_local_2d(delta_xz: Vec2, facing_xz: Vec2) -> [f32; 2] {
    let local = world_to_root_local_3d(Vec3::new(delta_xz.x, 0.0, delta_xz.y), facing_xz);
    [local[0], local[2]]
}

/// Computes horizontal facing direction from anatomical hip/shoulder left-right pair,
/// falling back to `root_rot * Vec3::Z` on minimal rigs.
fn compute_facing_xz(
    world_pose: &[(Vec3, Quat)],
    root_idx: usize,
    left_hip: Option<usize>,
    right_hip: Option<usize>,
    left_shoulder: Option<usize>,
    right_shoulder: Option<usize>,
) -> Vec2 {
    let pair_facing = |l_idx: Option<usize>, r_idx: Option<usize>| -> Option<Vec2> {
        let l = l_idx.and_then(|i| world_pose.get(i)).map(|(p, _)| *p)?;
        let r = r_idx.and_then(|i| world_pose.get(i)).map(|(p, _)| *p)?;
        let left_xz = Vec3::new(l.x - r.x, 0.0, l.z - r.z);
        let fwd = left_xz.cross(Vec3::Y);
        let len_sq = fwd.length_squared();
        if len_sq > 1e-8 {
            Some(Vec2::new(fwd.x, fwd.z) / len_sq.sqrt())
        } else {
            None
        }
    };

    if let Some(dir) = pair_facing(left_hip, right_hip) {
        return dir;
    }
    if let Some(dir) = pair_facing(left_shoulder, right_shoulder) {
        return dir;
    }

    let root_fwd = world_pose
        .get(root_idx)
        .map(|(_, rot)| *rot * Vec3::Z)
        .unwrap_or(Vec3::Z);
    let planar = Vec2::new(root_fwd.x, root_fwd.z);
    if planar.length_squared() > 1e-8 {
        planar.normalize()
    } else {
        Vec2::new(0.0, 1.0)
    }
}

/// Extracts a Motion-Matching feature database from a [`BvhClip`] using default thresholds.
///
/// Computes root planar velocity, facing direction, future trajectory offsets at
/// `+0.2s`, `+0.4s`, `+0.6s`, left/right foot local positions & velocities, and
/// foot-contact lock detection (`foot_y < threshold && speed < threshold`).
pub fn extract_motion_matching_database(
    clip: &BvhClip,
    left_foot_name: &str,
    right_foot_name: &str,
) -> Vec<MotionPoseFeature> {
    extract_motion_matching_database_with_config(
        clip,
        left_foot_name,
        right_foot_name,
        &MotionMatchingConfig::default(),
    )
}

/// Extracts a Motion-Matching feature database using explicit [`MotionMatchingConfig`] scaling/thresholds.
pub fn extract_motion_matching_database_with_config(
    clip: &BvhClip,
    left_foot_name: &str,
    right_foot_name: &str,
    config: &MotionMatchingConfig,
) -> Vec<MotionPoseFeature> {
    if clip.frames.is_empty() || clip.joints.is_empty() {
        return Vec::new();
    }

    let scale = config.unit_scale;
    let world_frames: Vec<Vec<(Vec3, Quat)>> = (0..clip.frames.len())
        .map(|i| evaluate_frame_world_transforms(clip, i))
        .collect();

    let root_idx = resolve_motion_root_index(clip, &world_frames);
    let left_foot_idx = clip.find_joint_index(left_foot_name);
    let right_foot_idx = clip.find_joint_index(right_foot_name);

    let mapping = map_bvh_to_mixamo_24(clip);
    // Mixamo 24 indices: 15=LeftUpLeg, 19=RightUpLeg, 7=LeftShoulder, 11=RightShoulder.
    let left_hip_idx = mapping.mixamo_to_bvh_joint[15];
    let right_hip_idx = mapping.mixamo_to_bvh_joint[19];
    let left_shoulder_idx = mapping.mixamo_to_bvh_joint[7];
    let right_shoulder_idx = mapping.mixamo_to_bvh_joint[11];

    let root_positions: Vec<Vec3> = world_frames
        .iter()
        .map(|pose| {
            pose.get(root_idx)
                .map(|(p, _)| *p * scale)
                .unwrap_or(Vec3::ZERO)
        })
        .collect();
    let left_foot_positions: Vec<Vec3> = world_frames
        .iter()
        .map(|pose| {
            left_foot_idx
                .and_then(|idx| pose.get(idx))
                .map(|(p, _)| *p * scale)
                .unwrap_or(Vec3::ZERO)
        })
        .collect();
    let right_foot_positions: Vec<Vec3> = world_frames
        .iter()
        .map(|pose| {
            right_foot_idx
                .and_then(|idx| pose.get(idx))
                .map(|(p, _)| *p * scale)
                .unwrap_or(Vec3::ZERO)
        })
        .collect();

    let dt = clip.frame_time;
    let mut features = Vec::with_capacity(clip.frames.len());

    for (frame_idx, pose) in world_frames.iter().enumerate() {
        let time_seconds = frame_idx as f32 * dt;
        let root_pos = root_positions[frame_idx];
        let root_xz = Vec2::new(root_pos.x, root_pos.z);

        let facing = compute_facing_xz(
            pose,
            root_idx,
            left_hip_idx,
            right_hip_idx,
            left_shoulder_idx,
            right_shoulder_idx,
        );

        let root_vel_3d = compute_velocity_3d(&root_positions, frame_idx, dt);
        let root_planar_vel = Vec2::new(root_vel_3d.x, root_vel_3d.z);
        let root_local_velocity = world_to_root_local_2d(root_planar_vel, facing);

        let traj_200 = world_to_root_local_2d(
            sample_xz_at_time(&root_positions, dt, time_seconds + 0.2) - root_xz,
            facing,
        );
        let traj_400 = world_to_root_local_2d(
            sample_xz_at_time(&root_positions, dt, time_seconds + 0.4) - root_xz,
            facing,
        );
        let traj_600 = world_to_root_local_2d(
            sample_xz_at_time(&root_positions, dt, time_seconds + 0.6) - root_xz,
            facing,
        );

        let (left_foot_local_pos, left_foot_local_velocity, left_foot_world_y, left_foot_speed) =
            if left_foot_idx.is_some() {
                let lf_pos = left_foot_positions[frame_idx];
                let lf_vel = compute_velocity_3d(&left_foot_positions, frame_idx, dt);
                (
                    world_to_root_local_3d(lf_pos - root_pos, facing),
                    world_to_root_local_3d(lf_vel, facing),
                    lf_pos.y,
                    lf_vel.length(),
                )
            } else {
                ([0.0; 3], [0.0; 3], 0.0, 0.0)
            };

        let (right_foot_local_pos, right_foot_local_velocity, right_foot_world_y, right_foot_speed) =
            if right_foot_idx.is_some() {
                let rf_pos = right_foot_positions[frame_idx];
                let rf_vel = compute_velocity_3d(&right_foot_positions, frame_idx, dt);
                (
                    world_to_root_local_3d(rf_pos - root_pos, facing),
                    world_to_root_local_3d(rf_vel, facing),
                    rf_pos.y,
                    rf_vel.length(),
                )
            } else {
                ([0.0; 3], [0.0; 3], 0.0, 0.0)
            };

        let left_foot_locked = left_foot_idx.is_some()
            && left_foot_world_y < config.foot_lock_height_threshold
            && left_foot_speed < config.foot_lock_speed_threshold;
        let right_foot_locked = right_foot_idx.is_some()
            && right_foot_world_y < config.foot_lock_height_threshold
            && right_foot_speed < config.foot_lock_speed_threshold;

        features.push(MotionPoseFeature {
            frame_index: frame_idx,
            time_seconds,
            root_world_position: root_pos.to_array(),
            root_planar_velocity: root_planar_vel.to_array(),
            root_local_velocity,
            facing_direction: facing.to_array(),
            trajectory_offset_200ms: traj_200,
            trajectory_offset_400ms: traj_400,
            trajectory_offset_600ms: traj_600,
            left_foot_local_pos,
            right_foot_local_pos,
            left_foot_local_velocity,
            right_foot_local_velocity,
            left_foot_world_y,
            right_foot_world_y,
            left_foot_speed,
            right_foot_speed,
            left_foot_locked,
            right_foot_locked,
        });
    }

    features
}

/// Result of remapping a [`BvhClip`] skeleton onto the 24-bone Andreas/Mixamo skeleton.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mixamo24Mapping {
    /// For each of the 24 [`MIXAMO_24_BONE_NAMES`] slots, the matched BVH joint index.
    pub mixamo_to_bvh_joint: [Option<usize>; MIXAMO_24_BONE_COUNT],
    /// For each BVH joint index, the matched Mixamo bone slot (`0..24`).
    pub bvh_joint_to_mixamo: Vec<Option<usize>>,
}

impl Mixamo24Mapping {
    /// Returns the number of Mixamo 24-bone slots matched to a BVH joint.
    pub fn mapped_count(&self) -> usize {
        self.mixamo_to_bvh_joint
            .iter()
            .filter(|m| m.is_some())
            .count()
    }

    /// Looks up the BVH joint index mapped to a canonical Mixamo bone name.
    pub fn bvh_joint_for_mixamo(&self, mixamo_name: &str) -> Option<usize> {
        let slot = MIXAMO_24_BONE_NAMES
            .iter()
            .position(|&name| name == mixamo_name)?;
        self.mixamo_to_bvh_joint[slot]
    }
}

/// Strips `mixamorig...:` namespaces and punctuation/underscores for canonical matching.
fn normalize_joint_stem(name: &str) -> String {
    let without_ns = match name.split_once(':') {
        Some((ns, rest)) if ns.to_ascii_lowercase().starts_with("mixamorig") => rest,
        _ => name,
    };
    without_ns
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Left,
    Right,
}

/// Parses optional lateral side (`Left`/`Right`, `.L`/`.R`, `_L`/`_R`, `L_`/`R_`) and returns `(side, stem)`.
fn split_side_and_stem(raw: &str) -> (Option<Side>, String) {
    let without_ns = match raw.split_once(':') {
        Some((ns, rest)) if ns.to_ascii_lowercase().starts_with("mixamorig") => rest,
        _ => raw,
    };
    let lower = without_ns.to_ascii_lowercase();

    // Check explicit suffix `.l` / `_l` / `.r` / `_r` before stripping delimiters.
    if let Some(stem) = lower
        .strip_suffix(".l")
        .or_else(|| lower.strip_suffix("_l"))
    {
        return (Some(Side::Left), normalize_joint_stem(stem));
    }
    if let Some(stem) = lower
        .strip_suffix(".r")
        .or_else(|| lower.strip_suffix("_r"))
    {
        return (Some(Side::Right), normalize_joint_stem(stem));
    }
    if let Some(stem) = lower.strip_prefix("l_") {
        return (Some(Side::Left), normalize_joint_stem(stem));
    }
    if let Some(stem) = lower.strip_prefix("r_") {
        return (Some(Side::Right), normalize_joint_stem(stem));
    }

    let compact = normalize_joint_stem(without_ns);
    if let Some(rest) = compact.strip_prefix("left") {
        return (Some(Side::Left), rest.to_owned());
    }
    if let Some(rest) = compact.strip_prefix("right") {
        return (Some(Side::Right), rest.to_owned());
    }
    (None, compact)
}

/// Maps a single joint name to a Mixamo 24-bone slot index (`0..24`), given whether
/// the skeleton uses CMU's `LowerBack -> Spine -> Spine1` spine convention.
fn classify_joint_to_mixamo_slot(name: &str, cmu_spine_layout: bool) -> Option<usize> {
    let (side, stem) = split_side_and_stem(name);
    match (side, stem.as_str()) {
        // Center chain (slots 0..=6, 23)
        (None, "hips" | "pelvis") => Some(0),
        (None, "lowerback") => Some(1), // CMU Spine base
        (None, "spine") => Some(if cmu_spine_layout { 2 } else { 1 }),
        (None, "spine1" | "abdomen") => Some(if cmu_spine_layout { 3 } else { 2 }),
        (None, "spine2" | "chest" | "upperchest" | "thorax") => Some(3),
        (None, "neck") => Some(4),
        (None, "head") => Some(5),
        (None, "headtopend" | "headend") => Some(6),
        (None, "headfront") => Some(23),

        // Left arm (slots 7..=10)
        (Some(Side::Left), "shoulder" | "clavicle" | "collar") => Some(7),
        (Some(Side::Left), "arm" | "upperarm" | "uparm") => Some(8),
        (Some(Side::Left), "forearm" | "lowerarm" | "lowarm" | "elbow") => Some(9),
        (Some(Side::Left), "hand" | "wrist") => Some(10),

        // Right arm (slots 11..=14)
        (Some(Side::Right), "shoulder" | "clavicle" | "collar") => Some(11),
        (Some(Side::Right), "arm" | "upperarm" | "uparm") => Some(12),
        (Some(Side::Right), "forearm" | "lowerarm" | "lowarm" | "elbow") => Some(13),
        (Some(Side::Right), "hand" | "wrist") => Some(14),

        // Left leg (slots 15..=18)
        (Some(Side::Left), "upleg" | "upperleg" | "thigh") => Some(15),
        (Some(Side::Left), "leg" | "lowerleg" | "lowleg" | "shin" | "calf" | "knee") => Some(16),
        (Some(Side::Left), "foot" | "ankle") => Some(17),
        (Some(Side::Left), "toebase" | "toe" | "toes" | "ball") => Some(18),

        // Right leg (slots 19..=22)
        (Some(Side::Right), "upleg" | "upperleg" | "thigh") => Some(19),
        (Some(Side::Right), "leg" | "lowerleg" | "lowleg" | "shin" | "calf" | "knee") => Some(20),
        (Some(Side::Right), "foot" | "ankle") => Some(21),
        (Some(Side::Right), "toebase" | "toe" | "toes" | "ball") => Some(22),

        _ => None,
    }
}

/// Maps BVH/CMU/Bandai/LAFAN1/Mixamo joint names in `clip` onto the 24-bone
/// Andreas/Mixamo human skeleton ([`MIXAMO_24_BONE_NAMES`]).
pub fn map_bvh_to_mixamo_24(clip: &BvhClip) -> Mixamo24Mapping {
    let cmu_spine_layout = clip
        .joints
        .iter()
        .any(|j| normalize_joint_stem(&j.name) == "lowerback");

    let mut mixamo_to_bvh_joint = [None; MIXAMO_24_BONE_COUNT];
    let mut bvh_joint_to_mixamo = vec![None; clip.joints.len()];

    for (joint_idx, joint) in clip.joints.iter().enumerate() {
        if let Some(slot) = classify_joint_to_mixamo_slot(&joint.name, cmu_spine_layout)
            && mixamo_to_bvh_joint[slot].is_none()
        {
            mixamo_to_bvh_joint[slot] = Some(joint_idx);
            bvh_joint_to_mixamo[joint_idx] = Some(slot);
        }
    }

    Mixamo24Mapping {
        mixamo_to_bvh_joint,
        bvh_joint_to_mixamo,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_LAFAN_BVH: &str = "\
HIERARCHY\r
ROOT Hips\r
{\r
\tOFFSET 0.0 1.0 0.0\r
\tCHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation \r
\tJOINT LeftUpLeg\r
\t{\r
\t\tOFFSET 0.1 0.0 0.0\r
\t\tCHANNELS 3 Zrotation Yrotation Xrotation\r
\t\tJOINT LeftFoot\r
\t\t{\r
\t\t\tOFFSET 0.0 -0.9 0.0\r
\t\t\tCHANNELS 3 Zrotation Yrotation Xrotation\r
\t\t\tEnd Site\r
\t\t\t{\r
\t\t\t\tOFFSET 0.0 -0.1 0.0\r
\t\t\t}\r
\t\t}\r
\t}\r
\tJOINT RightUpLeg\r
\t{\r
\t\tOFFSET -0.1 0.0 0.0\r
\t\tCHANNELS 3 Zrotation Yrotation Xrotation\r
\t\tJOINT RightFoot\r
\t\t{\r
\t\t\tOFFSET 0.0 -0.9 0.0\r
\t\t\tCHANNELS 3 Zrotation Yrotation Xrotation\r
\t\t\tEnd Site\r
\t\t\t{\r
\t\t\t\tOFFSET 0.0 -0.1 0.0\r
\t\t\t}\r
\t\t}\r
\t}\r
}\r
MOTION\r
Frames:\t2\r
Frame Time:\t0.0333333\r
0.0 1.0 0.0 0.0 0.0 0.0  0.0 0.0 0.0  0.0 0.0 0.0  0.0 0.0 0.0  0.0 0.0 0.0 \r
0.0 1.0 0.5 0.0 90.0 0.0  0.0 0.0 0.0  0.0 0.0 0.0  0.0 0.0 0.0  0.0 0.0 0.0 \r
";

    const SAMPLE_BANDAI_STYLE_BVH: &str = r#"HIERARCHY
ROOT joint_Root
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Hips
  {
    OFFSET 0 0.95 0
    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
    JOINT Spine
    {
      OFFSET 0 0.15 0
      CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
      JOINT Chest
      {
        OFFSET 0 0.2 0
        CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
        JOINT Neck
        {
          OFFSET 0 0.15 0
          CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
          JOINT Head
          {
            OFFSET 0 0.1 0
            CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
            End Site
            {
              OFFSET 0 0 0
            }
          }
        }
        JOINT Shoulder_L
        {
          OFFSET 0.1 0.1 0
          CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
          JOINT UpperArm_L
          {
            OFFSET 0.1 0 0
            CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
            JOINT LowerArm_L
            {
              OFFSET 0.25 0 0
              CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
              JOINT Hand_L
              {
                OFFSET 0.2 0 0
                CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                End Site
                {
                  OFFSET 0 0 0
                }
              }
            }
          }
        }
        JOINT Shoulder_R
        {
          OFFSET -0.1 0.1 0
          CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
          JOINT UpperArm_R
          {
            OFFSET -0.1 0 0
            CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
            JOINT LowerArm_R
            {
              OFFSET -0.25 0 0
              CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
              JOINT Hand_R
              {
                OFFSET -0.2 0 0
                CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                End Site
                {
                  OFFSET 0 0 0
                }
              }
            }
          }
        }
      }
    }
    JOINT UpperLeg_L
    {
      OFFSET 0.1 -0.05 0
      CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
      JOINT LowerLeg_L
      {
        OFFSET 0 -0.45 0
        CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
        JOINT Foot_L
        {
          OFFSET 0 -0.4 0
          CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
          JOINT Toes_L
          {
            OFFSET 0 0 0.12
            CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
            End Site
            {
              OFFSET 0 0 0
            }
          }
        }
      }
    }
    JOINT UpperLeg_R
    {
      OFFSET -0.1 -0.05 0
      CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
      JOINT LowerLeg_R
      {
        OFFSET 0 -0.45 0
        CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
        JOINT Foot_R
        {
          OFFSET 0 -0.4 0
          CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
          JOINT Toes_R
          {
            OFFSET 0 0 0.12
            CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
            End Site
            {
              OFFSET 0 0 0
            }
          }
        }
      }
    }
  }
}
MOTION
Frames:	2
Frame Time:	0.0333333
0 0 0 0 0 -0  0 0.95 0 0 0 0  0 0.15 0 0 0 0  0 0.2 0 0 0 0  0 0.15 0 0 0 0  0 0.1 0 0 0 0  0.1 0.1 0 0 0 0  0.1 0 0 0 0 0  0.25 0 0 0 0 0  0.2 0 0 0 0 0  -0.1 0.1 0 0 0 0  -0.1 0 0 0 0 0  -0.25 0 0 0 0 0  -0.2 0 0 0 0 0  0.1 -0.05 0 0 0 0  0 -0.45 0 0 0 0  0 -0.4 0 0 0 0  0 0 0.12 0 0 0  -0.1 -0.05 0 0 0 0  0 -0.45 0 0 0 0  0 -0.4 0 0 0 0  0 0 0.12 0 0 0
0 0 0 0 0 -0  0 0.95 0.1 0 0 0  0 0.15 0 0 0 0  0 0.2 0 0 0 0  0 0.15 0 0 0 0  0 0.1 0 0 0 0  0.1 0.1 0 0 0 0  0.1 0 0 0 0 0  0.25 0 0 0 0 0  0.2 0 0 0 0 0  -0.1 0.1 0 0 0 0  -0.1 0 0 0 0 0  -0.25 0 0 0 0 0  -0.2 0 0 0 0 0  0.1 -0.05 0 0 0 0  0 -0.45 0 0 0 0  0 -0.4 0 0 0 0  0 0 0.12 0 0 0  -0.1 -0.05 0 0 0 0  0 -0.45 0 0 0 0  0 -0.4 0 0 0 0  0 0 0.12 0 0 0
"#;

    fn assert_vec3_close(actual: [f32; 3], expected: [f32; 3], eps: f32) {
        let diff = Vec3::from_array(actual).distance(Vec3::from_array(expected));
        assert!(
            diff <= eps,
            "expected {expected:?}, got {actual:?} (diff={diff})"
        );
    }

    fn assert_vec2_close(actual: [f32; 2], expected: [f32; 2], eps: f32) {
        let diff = Vec2::from_array(actual).distance(Vec2::from_array(expected));
        assert!(
            diff <= eps,
            "expected {expected:?}, got {actual:?} (diff={diff})"
        );
    }

    #[test]
    fn parses_lafan_and_bandai_bvh_conventions() {
        let lafan = parse_bvh(SAMPLE_LAFAN_BVH).expect("LAFAN BVH should parse");
        assert_eq!(lafan.joints.len(), 5);
        assert_eq!(lafan.total_channels, 18);
        assert_eq!(lafan.frames.len(), 2);
        assert!((lafan.frame_time - 0.033_333_3).abs() < 1e-6);
        assert_eq!(lafan.joints[2].end_site_offset, Some([0.0, -0.1, 0.0]));

        let bandai = parse_bvh(SAMPLE_BANDAI_STYLE_BVH).expect("Bandai BVH should parse");
        assert_eq!(bandai.joints.len(), 22);
        assert_eq!(bandai.total_channels, 22 * 6);
        assert_eq!(bandai.frames.len(), 2);
        assert_eq!(bandai.joints[0].name, "joint_Root");
        assert_eq!(bandai.joints[1].name, "Hips");
    }

    #[test]
    fn fk_respects_per_joint_euler_order_and_channel_overrides() {
        // Construct a 2-joint chain where ROOT uses `Zrotation Xrotation Yrotation`
        // with angles (90, 90, 0). Intrinsic Z(90) then X(90):
        // Child offset (0, 1, 0):
        // 1) After X(90): local (0, 1, 0) -> (0, 0, 1)
        // 2) After Z(90): (0, 0, 1) -> (0, 0, 1)
        // Contrast with `Xrotation Zrotation Yrotation` with (90, 90, 0):
        // 1) After Z(90): (0, 1, 0) -> (-1, 0, 0)
        // 2) After X(90): (-1, 0, 0) -> (-1, 0, 0)
        let bvh_zxy = r#"HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Child
  {
    OFFSET 0 1 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 0.5 0
    }
  }
}
MOTION
Frames: 1
Frame Time: 0.1
1 2 3 90 90 0  0 0 0
"#;
        let clip_zxy = parse_bvh(bvh_zxy).expect("ZXY BVH should parse");
        let pos_zxy = evaluate_frame_world_positions(&clip_zxy, 0);
        assert_eq!(pos_zxy.len(), 2);
        assert_vec3_close(pos_zxy[0], [1.0, 2.0, 3.0], 1e-5);
        assert_vec3_close(pos_zxy[1], [1.0, 2.0, 4.0], 1e-5);

        // Now reverse the Euler channel order to `Xrotation Zrotation Yrotation` with (90, 90, 0):
        let bvh_xzy = bvh_zxy.replace(
            "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation",
            "CHANNELS 6 Xposition Yposition Zposition Xrotation Zrotation Yrotation",
        );
        let clip_xzy = parse_bvh(&bvh_xzy).expect("XZY BVH should parse");
        let pos_xzy = evaluate_frame_world_positions(&clip_xzy, 0);
        assert_vec3_close(pos_xzy[1], [0.0, 2.0, 3.0], 1e-5);

        // Verify LAFAN yaw rotation: frame 1 rotates Hips by Y=90 deg around (0, 1, 0.5).
        // LeftUpLeg has local offset (0.1, 0, 0), which under Ry(+90) becomes (0, 0, -0.1).
        let lafan = parse_bvh(SAMPLE_LAFAN_BVH).expect("LAFAN BVH should parse");
        let lafan_pos = evaluate_frame_world_positions(&lafan, 1);
        assert_vec3_close(lafan_pos[0], [0.0, 1.0, 0.5], 1e-5);
        assert_vec3_close(lafan_pos[1], [0.0, 1.0, 0.4], 1e-5);
        assert_vec3_close(lafan_pos[2], [0.0, 0.1, 0.4], 1e-5);

        // Out-of-bounds frame returns empty without panicking.
        assert!(evaluate_frame_world_positions(&lafan, 99).is_empty());
    }

    #[test]
    fn extracts_motion_matching_trajectories_and_foot_locks() {
        // 10 frames at dt = 0.1s (total 0.9s).
        // Character starts at (0, 1, 0) turned +90° around Y (facing +X, left is -Z).
        // Root moves at 2.0 m/s along +X (`x = 0.2 * frame`).
        // LeftFoot is planted at world y = 0.05 (speed = 0) for frames 0..=4,
        // then swings forward (`y = 0.35`, moving fast) on frames 5..=9.
        // RightFoot stays swinging at y = 0.40 on frames 0..=4, then planted at y = 0.04 on frames 5..=9.
        let mut bvh = String::from(
            "HIERARCHY\n\
             ROOT Hips\n\
             {\n\
               OFFSET 0 1 0\n\
               CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n\
               JOINT LeftUpLeg\n\
               {\n\
                 OFFSET 0.1 0 0\n\
                 CHANNELS 3 Zrotation Yrotation Xrotation\n\
                 JOINT LeftFoot\n\
                 {\n\
                   OFFSET 0 -0.95 0\n\
                   CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n\
                 }\n\
               }\n\
               JOINT RightUpLeg\n\
               {\n\
                 OFFSET -0.1 0 0\n\
                 CHANNELS 3 Zrotation Yrotation Xrotation\n\
                 JOINT RightFoot\n\
                 {\n\
                   OFFSET 0 -0.95 0\n\
                   CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n\
                 }\n\
               }\n\
             }\n\
             MOTION\n\
             Frames: 10\n\
             Frame Time: 0.1\n",
        );

        for f in 0..10 {
            let rx = 0.2 * f as f32;
            // Under Hips Ry(+90): world X = local +Z, world Z = local -X.
            // Planted LeftFoot stays fixed at world (0.2, 0.05, -0.1) during f=0..=4:
            // Since Hips is at (rx, 1.0, 0.0) with Ry(+90), delta in world is (0.2 - rx, -0.95, -0.1).
            // In Hips local frame (Ry(+90)): local_x = -world_z = +0.1, local_z = world_x = 0.2 - rx.
            let (lf_lz, lf_ly) = if f <= 4 {
                (0.2 - rx, -0.95)
            } else {
                // Swinging fast forward and high.
                ((f - 4) as f32 * 0.25, -0.60)
            };
            let (rf_lz, rf_ly) = if f <= 4 {
                (f as f32 * 0.25, -0.60)
            } else {
                (1.4 - rx, -0.96)
            };

            bvh.push_str(&format!(
                "{rx} 1.0 0.0  0.0 90.0 0.0  0.0 0.0 0.0  0.0 {lf_ly} {lf_lz} 0.0 0.0 0.0  \
                 0.0 0.0 0.0  0.0 {rf_ly} {rf_lz} 0.0 0.0 0.0\n"
            ));
        }

        let clip = parse_bvh(&bvh).expect("motion matching test BVH should parse");
        let db = extract_motion_matching_database(&clip, "LeftFoot", "RightFoot");
        assert_eq!(db.len(), 10);

        let f1 = &db[1];
        // Facing +X (1.0, 0.0) from LeftUpLeg/RightUpLeg pair.
        assert_vec2_close(f1.facing_direction, [1.0, 0.0], 1e-4);
        assert_vec2_close(f1.root_planar_velocity, [2.0, 0.0], 1e-4);
        // In root-local [left, forward]: moving along facing (+X) => [0.0, 2.0].
        assert_vec2_close(f1.root_local_velocity, [0.0, 2.0], 1e-4);
        // Future trajectory offsets at +0.2s (+0.4m), +0.4s (+0.8m), +0.6s (+1.2m) forward.
        assert_vec2_close(f1.trajectory_offset_200ms, [0.0, 0.4], 1e-4);
        assert_vec2_close(f1.trajectory_offset_400ms, [0.0, 0.8], 1e-4);
        assert_vec2_close(f1.trajectory_offset_600ms, [0.0, 1.2], 1e-4);

        // Foot lock checks: frame 1 has LeftFoot planted (y=0.05, speed=0) and RightFoot swinging (y=0.40, speed>2).
        assert!(f1.left_foot_locked);
        assert!(f1.left_foot_speed < 1e-4);
        assert!(!f1.right_foot_locked);
        assert!(f1.right_foot_speed > 2.0);

        // Frame 7 has LeftFoot swinging and RightFoot planted (y=0.04, speed=0).
        let f7 = &db[7];
        assert!(!f7.left_foot_locked);
        assert!(f7.right_foot_locked);
        assert!(f7.right_foot_speed < 1e-4);

        // Verify Bandai `joint_Root` wrapper promotes `Hips` as motion root.
        let bandai = parse_bvh(SAMPLE_BANDAI_STYLE_BVH).expect("Bandai BVH should parse");
        let bandai_db = extract_motion_matching_database(&bandai, "Foot_L", "Foot_R");
        assert_eq!(bandai_db.len(), 2);
        // Hips moves from z=0.0 to z=0.1 in dt=0.0333333s => vz ~ 3.0
        assert!((bandai_db[0].root_planar_velocity[1] - 3.0).abs() < 1e-3);
    }

    #[test]
    fn remaps_mixamo_lafan_bandai_and_cmu_to_mixamo_24() {
        // 1. Bandai skeleton (21 anatomical joints + static joint_Root -> 21 mapped bones).
        let bandai = parse_bvh(SAMPLE_BANDAI_STYLE_BVH).expect("Bandai BVH should parse");
        let bandai_map = map_bvh_to_mixamo_24(&bandai);
        assert_eq!(bandai_map.mapped_count(), 21);
        assert_eq!(
            bandai_map.bvh_joint_for_mixamo("mixamorig:Hips"),
            bandai.find_joint_index("Hips")
        );
        assert_eq!(
            bandai_map.bvh_joint_for_mixamo("mixamorig:Spine2"),
            bandai.find_joint_index("Chest")
        );
        assert_eq!(
            bandai_map.bvh_joint_for_mixamo("mixamorig:LeftShoulder"),
            bandai.find_joint_index("Shoulder_L")
        );
        assert_eq!(
            bandai_map.bvh_joint_for_mixamo("mixamorig:RightForeArm"),
            bandai.find_joint_index("LowerArm_R")
        );
        assert_eq!(
            bandai_map.bvh_joint_for_mixamo("mixamorig:LeftToeBase"),
            bandai.find_joint_index("Toes_L")
        );

        // 2. CMU skeleton with `LowerBack -> Spine -> Spine1` disambiguation.
        let cmu_bvh = r#"HIERARCHY
ROOT Hips
{
  OFFSET 0 1 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
  JOINT LowerBack
  {
    OFFSET 0 0.1 0
    CHANNELS 3 Zrotation Yrotation Xrotation
    JOINT Spine
    {
      OFFSET 0 0.1 0
      CHANNELS 3 Zrotation Yrotation Xrotation
      JOINT Spine1
      {
        OFFSET 0 0.1 0
        CHANNELS 3 Zrotation Yrotation Xrotation
        JOINT Neck
        {
          OFFSET 0 0.1 0
          CHANNELS 3 Zrotation Yrotation Xrotation
          JOINT Head
          {
            OFFSET 0 0.1 0
            CHANNELS 3 Zrotation Yrotation Xrotation
          }
        }
      }
    }
  }
  JOINT LeftUpLeg
  {
    OFFSET 0.1 0 0
    CHANNELS 3 Zrotation Yrotation Xrotation
    JOINT LeftLeg
    {
      OFFSET 0 -0.4 0
      CHANNELS 3 Zrotation Yrotation Xrotation
      JOINT LeftFoot
      {
        OFFSET 0 -0.4 0
        CHANNELS 3 Zrotation Yrotation Xrotation
        JOINT LeftToeBase
        {
          OFFSET 0 0 0.1
          CHANNELS 3 Zrotation Yrotation Xrotation
        }
      }
    }
  }
}
MOTION
Frames: 0
Frame Time: 0.0333333
"#;
        let cmu = parse_bvh(cmu_bvh).expect("CMU BVH should parse");
        let cmu_map = map_bvh_to_mixamo_24(&cmu);
        assert_eq!(
            cmu_map.bvh_joint_for_mixamo("mixamorig:Spine"),
            cmu.find_joint_index("LowerBack")
        );
        assert_eq!(
            cmu_map.bvh_joint_for_mixamo("mixamorig:Spine1"),
            cmu.find_joint_index("Spine")
        );
        assert_eq!(
            cmu_map.bvh_joint_for_mixamo("mixamorig:Spine2"),
            cmu.find_joint_index("Spine1")
        );
        assert_eq!(
            cmu_map.bvh_joint_for_mixamo("mixamorig:LeftFoot"),
            cmu.find_joint_index("LeftFoot")
        );

        // 3. Full 24-bone Mixamo rig (including numbered `mixamorig2:` prefix).
        let mut mixamo_bvh = String::from(
            "HIERARCHY\nROOT mixamorig2:Hips\n{\n  OFFSET 0 1 0\n  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n",
        );
        for bone in &MIXAMO_24_BONE_NAMES[1..] {
            let renamed = bone.replace("mixamorig:", "mixamorig2:");
            mixamo_bvh.push_str(&format!(
                "  JOINT {renamed}\n  {{\n    OFFSET 0 0.1 0\n    CHANNELS 3 Zrotation Yrotation Xrotation\n"
            ));
        }
        for _ in 0..MIXAMO_24_BONE_COUNT {
            mixamo_bvh.push_str("  }\n");
        }
        mixamo_bvh.push_str("MOTION\nFrames: 0\nFrame Time: 0.0333333\n");
        let mixamo = parse_bvh(&mixamo_bvh).expect("Mixamo 24-bone BVH should parse");
        let mixamo_map = map_bvh_to_mixamo_24(&mixamo);
        assert_eq!(mixamo_map.mapped_count(), MIXAMO_24_BONE_COUNT);
    }

    #[test]
    fn rejects_hostile_malformed_and_truncated_bvh_without_panic() {
        let cases = [
            "",
            "   \n\t\r\n",
            "MOTION\nFrames: 0\nFrame Time: 0.033\n",
            "HIERARCHY\nMOTION\nFrames: 0\nFrame Time: 0.033\n",
            // Unclosed brace
            "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nMOTION\nFrames: 0\nFrame Time: 0.03\n",
            // Unknown channel
            "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 1 Wrotation\n}\nMOTION\nFrames: 0\nFrame Time: 0.03\n",
            // Channel count mismatch
            "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 3 Xrotation Yrotation\n}\nMOTION\nFrames: 0\nFrame Time: 0.03\n",
            // NaN in OFFSET
            "HIERARCHY\nROOT Hips\n{\nOFFSET NaN 0 0\nCHANNELS 3 Xrotation Yrotation Zrotation\n}\nMOTION\nFrames: 0\nFrame Time: 0.03\n",
            // Non-positive Frame Time
            "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 3 Xrotation Yrotation Zrotation\n}\nMOTION\nFrames: 0\nFrame Time: 0.0\n",
            // Inf in frame data
            "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 3 Xrotation Yrotation Zrotation\n}\nMOTION\nFrames: 1\nFrame Time: 0.03\n0 inf 0\n",
            // Truncated motion rows (declared 2, got 1)
            "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 3 Xrotation Yrotation Zrotation\n}\nMOTION\nFrames: 2\nFrame Time: 0.03\n0 0 0\n",
            // Truncated channels inside a frame row
            "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 3 Xrotation Yrotation Zrotation\n}\nMOTION\nFrames: 1\nFrame Time: 0.03\n0 0\n",
            // CHANNELS inside End Site
            "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 3 Xrotation Yrotation Zrotation\nEnd Site\n{\nOFFSET 0 0 0\nCHANNELS 1 Xrotation\n}\n}\nMOTION\nFrames: 0\nFrame Time: 0.03\n",
        ];

        for (i, hostile) in cases.iter().enumerate() {
            let res = parse_bvh(hostile);
            assert!(
                res.is_err(),
                "hostile case #{i} unexpectedly parsed: {hostile:?}"
            );
        }
    }
}
