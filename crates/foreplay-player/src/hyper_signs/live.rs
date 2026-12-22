// SPDX-License-Identifier: MPL-2.0
//! Mirrors BP_Health_Example::Update Health and BP_Example_AvatarReadout::
//! RefreshReadout. Reuse one atlas and select the corresponding draw range
//! each frame. Dynamic labels share the same depth and contact as static ones.
use super::*;
use foreplay_ir::NodeId;
use foreplay_player::hyper::session::Campaign;

#[derive(Debug, Clone, Copy)]
pub(super) enum Selector {
    Distance(usize, u8),
    Health(NodeId, u16),
    Avatar(bool),
}
impl Selector {
    pub(super) fn slot(self) -> f32 {
        match self {
            Self::Distance(i, _) => i as f32 + 1.,
            _ => 0.,
        }
    }
    pub(super) fn shift(self, game: Option<&Campaign>, shifts: &[(Vec3, u8); 2]) -> Option<Vec3> {
        match self {
            Self::Distance(i, k) => {
                let (shift, current) = shifts[i];
                (k == current).then_some(shift)
            }
            Self::Health(id, value) => {
                (game?.play.actor_health(id)?.0 == value).then_some(Vec3::ZERO)
            }
            Self::Avatar(on) => (game?.play.avatar_screen()?.1 == on).then_some(Vec3::ZERO),
        }
    }
}

#[derive(Default)]
pub(super) struct Meters {
    surfaces: Vec<(NodeId, usize)>,
}

impl Meters {
    pub(super) fn bind(game: &Campaign, labels: &mut Vec<Label>) -> Result<Self, String> {
        let mut meters = Self::default();
        let scene = &game.world.scene;
        for (node, [start, _, cost]) in game.play.health_screens() {
            let actor = scene.nodes.get(&node).ok_or("Missing health counter")?;
            let rows = game
                .placements
                .iter()
                .enumerate()
                .filter(|(_, v)| {
                    v.owner == node && v.mesh == 1_000_001 && v.materials.as_slice() == [8096]
                })
                .map(|(i, _)| i)
                .collect::<Vec<_>>();
            let [i] = rows.as_slice() else {
                return Err("Unknown health display surface".into());
            };
            meters.surfaces.push((node, *i));
            let model = world_sign_matrix(actor, &serde_json::json!([]))?
                * Mat4::from_translation(Vec3::Z * 130.);
            if cost == 0 || start.div_ceil(cost) > 32 || !model.is_finite() {
                return Err("Invalid health display states".into());
            }
            let mut value = start;
            loop {
                let text = if value == 0 {
                    "Health reached zero!".to_owned()
                } else {
                    format!("Current Health: {value}")
                };
                labels.push(Label {
                    node: Some(node),
                    variant: Some(Selector::Health(node, value)),
                    model,
                    field: Field {
                        text,
                        size: 23.,
                        alignment: "EHTA_Center".into(),
                        vertical: "EVRTA_TextCenter".into(),
                        chain: serde_json::Value::Null,
                        reach: 36.,
                    },
                });
                if value == 0 {
                    break;
                }
                value = value.saturating_sub(cost);
            }
        }
        if let Some((node, _)) = game.play.avatar_screen() {
            let scene_target = scene.nodes.values().find(|n| {
                n.properties.get("map_id") == Some(&IrValue::I64(game.map.into()))
                    && n.properties.contains_key("DefaultPawnClass")
            });
            if let Some(IrValue::String(class)) =
                scene_target.and_then(|s| s.properties.get("DefaultPawnClass"))
                && let Some(original) = labels.iter_mut().find(|l| {
                    l.node == Some(node) && l.field.text == "ACTIVATE TO FOLLOW YOUR AVATAR"
                })
            {
                let class = class.trim_end_matches("_C");
                if class.len() > 100
                    || !class
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
                {
                    return Err("Invalid avatar display name".into());
                }
                original.variant = Some(Selector::Avatar(false));
                let mut live = original.clone();
                live.variant = Some(Selector::Avatar(true));
                // Local possession has one pawn. Cosmetic body selection
                // does not change the controlled gameplay class.
                live.field.text =
                    format!("PLAYER: Local player\nCONTROLLED: {class}\nAVATAR: {class}");
                labels.push(live);
            }
        }
        Ok(meters)
    }

    pub(super) fn paint(
        &self,
        game: &Campaign,
        surface: &mut crate::hyper_geometry::HyperGeometry,
    ) -> Result<(), String> {
        for &(node, i) in &self.surfaces {
            let (current, max) = game
                .play
                .actor_health(node)
                .ok_or("Changed health display owner")?;
            let value = (current as f32 / max as f32).clamp(0., 1.);
            surface.tint(i, [1. - value, value, 0.])?;
        }
        Ok(())
    }
}
