//! Headless MCP session and Undo/Redo journal for `foreplay-persona` (`GPL-3.0-only`).
//!
//! Provides [`PersonaMcpSession`], backing both MCP tool calls and the
//! `foreplay-editor` Persona Studio panel through [`PersonaToolCommand`].

use bevy_math::Vec3;
use foreplay_persona::{
    HairCardAtlas, HairLockCluster, HairStrand, PersonaArchetype, PersonaBodyParams,
    PersonaExpressionState, PersonaToolCommand, RAW_EXPRESSION_COUNT, SkinComplexionParams,
    StrandToCardBaker,
};
use serde_json::{Value, json};

/// Discoverable Persona tools for the stateful Foreplay MCP transport.
pub(crate) fn schemas() -> [Value; 2] {
    let variant = |name: &str, fields: Value, required: &[&str]| {
        let mut properties = serde_json::Map::new();
        properties.insert(name.into(), json!({
            "type": "object", "properties": fields, "required": required, "additionalProperties": false
        }));
        json!({"type": "object", "properties": properties, "required": [name], "additionalProperties": false})
    };
    let normalized = json!({"type": "number", "minimum": 0, "maximum": 1});
    let positive = json!({"type": "number", "exclusiveMinimum": 0});
    let grid_dimension = json!({"type": "integer", "minimum": 1});
    let commands = [
        variant(
            "SetFaceIdentity",
            json!({
                "identity": {"type": "string", "enum": foreplay_persona::face_library::PersonaFaceId::ALL.map(|identity| identity.name())}
            }),
            &["identity"],
        ),
        variant(
            "SetExpressionChannel",
            json!({
                "index": {"type": "integer", "minimum": 0, "maximum": RAW_EXPRESSION_COUNT - 1}, "value": normalized
            }),
            &["index", "value"],
        ),
        variant(
            "SetBodyMeasurement",
            json!({"height_cm": positive, "waist_cm": positive}),
            &["height_cm", "waist_cm"],
        ),
        variant(
            "SetComplexion",
            json!({"melanin": normalized, "flush": normalized}),
            &["melanin", "flush"],
        ),
        variant(
            "BakeHairCards",
            json!({"atlas_cols": grid_dimension, "atlas_rows": grid_dimension}),
            &["atlas_cols", "atlas_rows"],
        ),
    ];
    [
        json!({
            "name": "persona_inspect",
            "description": "Inspect Persona identity, body measurements, complexion, active expression channels, and hair atlas in this session.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": false},
            "annotations": {"readOnlyHint": true}
        }),
        json!({
            "name": "persona_command",
            "description": "Edit Persona face, body, expression, complexion or hair atlas in this session. Returns the resulting Persona state.",
            "inputSchema": {"type": "object", "properties": {"command": {"oneOf": commands}}, "required": ["command"], "additionalProperties": false}
        }),
    ]
}

/// Snapshot entry stored in the [`PersonaMcpSession`] undo/redo stacks.
pub type PersonaSnapshot = (PersonaToolCommand, PersonaArchetype, PersonaExpressionState);

/// Stateful MCP session managing a Persona character's archetype, facial
/// expression weights, baked hair card atlas, and invertible undo/redo history.
#[derive(Debug, Clone)]
pub struct PersonaMcpSession {
    pub archetype: PersonaArchetype,
    pub expression: PersonaExpressionState,
    pub hair_atlas: HairCardAtlas,
    pub strands: Vec<HairStrand>,
    pub clusters: Vec<HairLockCluster>,
    undo_stack: Vec<PersonaSnapshot>,
    redo_stack: Vec<PersonaSnapshot>,
}

impl Default for PersonaMcpSession {
    fn default() -> Self {
        Self::new("DefaultPersona")
    }
}

impl PersonaMcpSession {
    /// Creates a new [`PersonaMcpSession`] initialized with default MHR body,
    /// skin complexion, neutral expression weights, and a starter guide strand.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        let body = PersonaBodyParams::default();
        let identity_hash = body.identity_key();
        let archetype = PersonaArchetype {
            name: name.into(),
            body,
            skin: SkinComplexionParams::default(),
            face_identity: None,
            identity_hash,
        };
        let default_strand = HairStrand {
            root_pos: Vec3::new(0.0, 1.68, 0.0),
            root_normal: Vec3::Y,
            control_points: vec![
                Vec3::new(0.0, 1.68, 0.0),
                Vec3::new(0.02, 1.64, -0.05),
                Vec3::new(0.03, 1.56, -0.08),
            ],
            widths: vec![0.012, 0.010, 0.006],
            tint: Vec3::ONE,
        };
        let default_cluster = HairLockCluster {
            id: 1,
            guide_index: 0,
            strand_indices: vec![0],
            clump_factor: 0.75,
            curl_amplitude: 0.01,
        };
        Self {
            archetype,
            expression: PersonaExpressionState::default(),
            hair_atlas: HairCardAtlas::default(),
            strands: vec![default_strand],
            clusters: vec![default_cluster],
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
        }
    }

    /// Executes a [`PersonaToolCommand`], recording a pre-command snapshot on
    /// the undo stack and clearing the redo stack.
    pub fn execute(&mut self, cmd: PersonaToolCommand) -> Result<String, String> {
        match cmd {
            PersonaToolCommand::SetFaceIdentity { identity } => {
                self.push_undo_snapshot(cmd);
                self.archetype.face_identity = Some(identity);
                self.archetype.skin = identity.complexion();
                self.refresh_identity_key();
                Ok(format!("Selected {}", identity.name()))
            }
            PersonaToolCommand::SetExpressionChannel { index, value } => {
                if index >= RAW_EXPRESSION_COUNT {
                    return Err(format!(
                        "expression channel index {index} out of range (0..{RAW_EXPRESSION_COUNT})"
                    ));
                }
                if !value.is_finite() {
                    return Err(format!("expression channel {index} value must be finite"));
                }
                let clamped = value.clamp(0.0, 1.0);
                self.push_undo_snapshot(cmd);
                self.expression.raw_expressions[index] = clamped;
                Ok(format!("set expression[{index}] = {clamped:.3}"))
            }
            PersonaToolCommand::SetBodyMeasurement {
                height_cm,
                waist_cm,
            } => {
                if !height_cm.is_finite() || height_cm <= 0.0 {
                    return Err(format!(
                        "height_cm must be finite and > 0 (got {height_cm})"
                    ));
                }
                if !waist_cm.is_finite() || waist_cm <= 0.0 {
                    return Err(format!("waist_cm must be finite and > 0 (got {waist_cm})"));
                }
                self.push_undo_snapshot(cmd);
                self.archetype.body.measurements.height_cm = height_cm;
                self.archetype.body.measurements.waist_cm = waist_cm;
                self.refresh_identity_key();
                Ok(format!(
                    "updated body measurements: height={height_cm:.1}cm, waist={waist_cm:.1}cm"
                ))
            }
            PersonaToolCommand::SetComplexion { melanin, flush } => {
                if !melanin.is_finite() || !flush.is_finite() {
                    return Err("complexion parameters must be finite".to_string());
                }
                let melanin_clamped = melanin.clamp(0.0, 1.0);
                let flush_clamped = flush.clamp(0.0, 1.0);
                self.push_undo_snapshot(cmd);
                self.archetype.skin.melanin = melanin_clamped;
                self.archetype.skin.hemoglobin_flush = flush_clamped;
                Ok(format!(
                    "updated complexion: melanin={melanin_clamped:.3}, flush={flush_clamped:.3}"
                ))
            }
            PersonaToolCommand::SetPhysiology {
                heart_rate_bpm,
                adrenaline,
                exertion_sweat,
                blush_intensity,
                respiration_bpm,
            } => {
                if !heart_rate_bpm.is_finite()
                    || !adrenaline.is_finite()
                    || !exertion_sweat.is_finite()
                    || !blush_intensity.is_finite()
                    || !respiration_bpm.is_finite()
                {
                    return Err("physiology parameters must be finite".to_string());
                }
                let phys = foreplay_persona::PhysiologicalSkinState {
                    heart_rate_bpm,
                    adrenaline,
                    exertion_sweat,
                    blush_intensity,
                    ..foreplay_persona::PhysiologicalSkinState::default()
                }
                .clamped();
                let resp = respiration_bpm.clamp(4.0, 60.0);
                self.push_undo_snapshot(cmd);
                self.archetype.skin = phys.modulate_complexion(&self.archetype.skin, 0.0);
                Ok(format!(
                    "updated physiology: hr={:.1}bpm, resp={resp:.1}bpm, sweat={:.2}, blush={:.2}",
                    phys.heart_rate_bpm, phys.exertion_sweat, phys.blush_intensity
                ))
            }
            PersonaToolCommand::BakeHairCards {
                atlas_cols,
                atlas_rows,
            } => {
                if atlas_cols == 0 || atlas_rows == 0 {
                    return Err("atlas_cols and atlas_rows must be >= 1".to_string());
                }
                self.push_undo_snapshot(cmd);
                self.hair_atlas = StrandToCardBaker::bake_cards(
                    &self.strands,
                    &self.clusters,
                    atlas_cols,
                    atlas_rows,
                );
                Ok(format!(
                    "baked {} hair card quad(s) into {}x{} atlas",
                    self.hair_atlas.quads.len(),
                    self.hair_atlas.atlas_cols,
                    self.hair_atlas.atlas_rows
                ))
            }
        }
    }

    fn refresh_identity_key(&mut self) {
        let body = self.archetype.body.identity_key();
        self.archetype.identity_hash = self
            .archetype
            .face_identity
            .map_or(body, |identity| identity.identity_key(body));
    }

    fn push_undo_snapshot(&mut self, cmd: PersonaToolCommand) {
        self.undo_stack
            .push((cmd, self.archetype.clone(), self.expression.clone()));
        self.redo_stack.clear();
    }

    /// Reverts the most recent [`PersonaToolCommand`] snapshot.
    pub fn undo(&mut self) -> bool {
        let Some((cmd, prev_archetype, prev_expression)) = self.undo_stack.pop() else {
            return false;
        };
        self.redo_stack
            .push((cmd, self.archetype.clone(), self.expression.clone()));
        self.archetype = prev_archetype;
        self.expression = prev_expression;
        true
    }

    /// Re-applies the most recently undone [`PersonaToolCommand`] snapshot.
    pub fn redo(&mut self) -> bool {
        let Some((cmd, next_archetype, next_expression)) = self.redo_stack.pop() else {
            return false;
        };
        self.undo_stack
            .push((cmd, self.archetype.clone(), self.expression.clone()));
        self.archetype = next_archetype;
        self.expression = next_expression;
        true
    }

    /// Returns whether an undo snapshot is available.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Returns whether a redo snapshot is available.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Returns the number of available undo steps.
    #[must_use]
    pub fn undo_depth(&self) -> usize {
        self.undo_stack.len()
    }

    /// Returns the number of available redo steps.
    #[must_use]
    pub fn redo_depth(&self) -> usize {
        self.redo_stack.len()
    }

    /// Exports a structured JSON inspection payload for MCP observation.
    #[must_use]
    pub fn inspect_json(&self) -> Value {
        let active_channels: Vec<Value> = self
            .expression
            .raw_expressions
            .iter()
            .enumerate()
            .filter(|(_, w)| w.abs() > 1e-6)
            .map(|(index, weight)| json!({ "index": index, "weight": weight }))
            .collect();

        json!({
            "archetype": {
                "name": self.archetype.name,
                "identity_hash": format!("0x{:016x}", self.archetype.identity_hash),
                "face_identity": self.archetype.face_identity,
                "body": {
                    "height_cm": self.archetype.body.measurements.height_cm,
                    "chest_cm": self.archetype.body.measurements.chest_cm,
                    "waist_cm": self.archetype.body.measurements.waist_cm,
                    "hips_cm": self.archetype.body.measurements.hips_cm,
                    "inseam_cm": self.archetype.body.measurements.inseam_cm,
                    "shoulder_width_cm": self.archetype.body.measurements.shoulder_width_cm,
                    "arm_length_cm": self.archetype.body.measurements.arm_length_cm,
                },
                "skin": {
                    "melanin": self.archetype.skin.melanin,
                    "hemoglobin_flush": self.archetype.skin.hemoglobin_flush,
                    "scatter_radius_mm": self.archetype.skin.scatter_radius_mm,
                    "oil_sheen": self.archetype.skin.oil_sheen,
                    "sweat_amount": self.archetype.skin.sweat_amount,
                    "freckle_density": self.archetype.skin.freckle_density,
                    "ior": self.archetype.skin.ior,
                }
            },
            "expression": {
                "raw_expression_count": RAW_EXPRESSION_COUNT,
                "active_channels": active_channels,
            },
            "hair_atlas": {
                "atlas_cols": self.hair_atlas.atlas_cols,
                "atlas_rows": self.hair_atlas.atlas_rows,
                "quad_count": self.hair_atlas.quads.len(),
                "byte_footprint": self.hair_atlas.byte_footprint(),
            },
            "history": {
                "undo_depth": self.undo_stack.len(),
                "redo_depth": self.redo_stack.len(),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execute_updates_body_expression_complexion_and_hair_cards() {
        let mut session = PersonaMcpSession::new("TestHero");
        let initial_hash = session.archetype.identity_hash;

        let body_msg = session
            .execute(PersonaToolCommand::SetBodyMeasurement {
                height_cm: 184.0,
                waist_cm: 76.0,
            })
            .expect("valid body measurement should succeed");
        assert!(body_msg.contains("184.0cm"));
        assert_eq!(session.archetype.body.measurements.height_cm, 184.0);
        assert_eq!(session.archetype.body.measurements.waist_cm, 76.0);
        assert_ne!(session.archetype.identity_hash, initial_hash);

        let expr_msg = session
            .execute(PersonaToolCommand::SetExpressionChannel {
                index: 14,
                value: 1.5,
            })
            .expect("valid expression channel should clamp and succeed");
        assert!(expr_msg.contains("1.000"));
        assert_eq!(session.expression.raw_expressions[14], 1.0);

        let skin_msg = session
            .execute(PersonaToolCommand::SetComplexion {
                melanin: 0.62,
                flush: 0.45,
            })
            .expect("valid complexion should succeed");
        assert!(skin_msg.contains("0.620"));
        assert_eq!(session.archetype.skin.melanin, 0.62);
        assert_eq!(session.archetype.skin.hemoglobin_flush, 0.45);

        let hair_msg = session
            .execute(PersonaToolCommand::BakeHairCards {
                atlas_cols: 4,
                atlas_rows: 2,
            })
            .expect("valid bake should succeed");
        assert!(hair_msg.contains("4x2"));
        assert_eq!(session.hair_atlas.atlas_cols, 4);
        assert_eq!(session.hair_atlas.atlas_rows, 2);
        assert!(!session.hair_atlas.quads.is_empty());
        assert_eq!(session.undo_depth(), 4);
    }

    #[test]
    fn execute_rejects_invalid_inputs_without_mutating_or_pushing_undo() {
        let mut session = PersonaMcpSession::default();

        assert!(
            session
                .execute(PersonaToolCommand::SetExpressionChannel {
                    index: RAW_EXPRESSION_COUNT,
                    value: 0.5,
                })
                .is_err()
        );
        assert!(
            session
                .execute(PersonaToolCommand::SetBodyMeasurement {
                    height_cm: -10.0,
                    waist_cm: 70.0,
                })
                .is_err()
        );
        assert!(
            session
                .execute(PersonaToolCommand::SetComplexion {
                    melanin: f32::NAN,
                    flush: 0.2,
                })
                .is_err()
        );
        assert!(
            session
                .execute(PersonaToolCommand::BakeHairCards {
                    atlas_cols: 0,
                    atlas_rows: 2,
                })
                .is_err()
        );

        assert_eq!(session.undo_depth(), 0);
        assert_eq!(session.redo_depth(), 0);
    }

    #[test]
    fn inspect_json_reflects_live_persona_state() {
        let mut session = PersonaMcpSession::new("InspectHero");
        session
            .execute(PersonaToolCommand::SetExpressionChannel {
                index: 3,
                value: 0.8,
            })
            .unwrap();
        session
            .execute(PersonaToolCommand::SetBodyMeasurement {
                height_cm: 190.0,
                waist_cm: 82.0,
            })
            .unwrap();
        session
            .execute(PersonaToolCommand::BakeHairCards {
                atlas_cols: 2,
                atlas_rows: 2,
            })
            .unwrap();

        let json = session.inspect_json();
        assert_eq!(json["archetype"]["name"], "InspectHero");
        assert_eq!(json["archetype"]["body"]["height_cm"], 190.0);
        assert_eq!(json["archetype"]["body"]["waist_cm"], 82.0);
        assert_eq!(
            json["expression"]["raw_expression_count"],
            RAW_EXPRESSION_COUNT
        );
        let active = json["expression"]["active_channels"]
            .as_array()
            .expect("active_channels should be an array");
        assert_eq!(active.len(), 1);
        assert_eq!(active[0]["index"], 3);
        assert_eq!(json["hair_atlas"]["atlas_cols"], 2);
        assert_eq!(json["hair_atlas"]["atlas_rows"], 2);
        assert_eq!(json["history"]["undo_depth"], 3);
        assert_eq!(json["history"]["redo_depth"], 0);
    }

    #[test]
    fn undo_redo_round_trip_restores_exact_snapshots() {
        let mut session = PersonaMcpSession::new("UndoHero");
        let default_height = session.archetype.body.measurements.height_cm;
        let default_hash = session.archetype.identity_hash;
        let default_melanin = session.archetype.skin.melanin;

        assert!(!session.undo());
        assert!(!session.redo());

        session
            .execute(PersonaToolCommand::SetBodyMeasurement {
                height_cm: 188.0,
                waist_cm: 79.0,
            })
            .unwrap();
        session
            .execute(PersonaToolCommand::SetExpressionChannel {
                index: 5,
                value: 0.75,
            })
            .unwrap();
        session
            .execute(PersonaToolCommand::SetComplexion {
                melanin: 0.9,
                flush: 0.1,
            })
            .unwrap();

        // Undo complexion
        assert!(session.undo());
        assert_eq!(session.archetype.skin.melanin, default_melanin);
        assert_eq!(session.expression.raw_expressions[5], 0.75);
        assert_eq!(session.redo_depth(), 1);

        // Undo expression
        assert!(session.undo());
        assert_eq!(session.expression.raw_expressions[5], 0.0);
        assert_eq!(session.archetype.body.measurements.height_cm, 188.0);

        // Undo body
        assert!(session.undo());
        assert_eq!(
            session.archetype.body.measurements.height_cm,
            default_height
        );
        assert_eq!(session.archetype.identity_hash, default_hash);
        assert!(!session.undo());
        assert_eq!(session.redo_depth(), 3);

        // Redo all 3
        assert!(session.redo());
        assert_eq!(session.archetype.body.measurements.height_cm, 188.0);
        assert!(session.redo());
        assert_eq!(session.expression.raw_expressions[5], 0.75);
        assert!(session.redo());
        assert_eq!(session.archetype.skin.melanin, 0.9);
        assert!(!session.redo());

        // Executing a new command clears redo_stack
        assert!(session.undo());
        assert_eq!(session.redo_depth(), 1);
        session
            .execute(PersonaToolCommand::SetComplexion {
                melanin: 0.35,
                flush: 0.25,
            })
            .unwrap();
        assert_eq!(session.redo_depth(), 0);
        assert_eq!(session.archetype.skin.melanin, 0.35);
    }
}
