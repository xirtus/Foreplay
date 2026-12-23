//! A short facial acting beat for the Petite source rig, layered over its head turn.

use bevy_math::Vec3;

use super::MorphNode;

mod smile;

const FRAMES: u16 = 36;
const BLINK: &str = "Blink both";
const LEFT: &str = "Gaze screen left";
const RIGHT: &str = "Gaze screen right";
const SMILE: &str = "Performance smile";
pub(super) const FACE_MESH: &str = "Fitted body";
const LASHES: &str = "Articulated lashes";

pub(super) fn is_eye_node(name: Option<&str>) -> bool {
    matches!(name, Some("Right eye" | "Left eye"))
}

pub(super) fn supports(nodes: &[MorphNode]) -> bool {
    let has = |name: &str, target: &str| {
        nodes.iter().any(|node| {
            node.name == name && node.controls.iter().any(|control| control.name == target)
        })
    };
    has(FACE_MESH, BLINK)
        && has(LASHES, BLINK)
        && ["Right eye", "Left eye"]
            .into_iter()
            .all(|eye| has(eye, LEFT) && has(eye, RIGHT))
}

pub(super) fn has_authored_smile(nodes: &[MorphNode]) -> bool {
    nodes.iter().any(|node| {
        node.name == FACE_MESH && node.controls.iter().any(|control| control.name == SMILE)
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Pose {
    pub gaze: f32,
    pub blink: f32,
    pub smile: f32,
    asymmetry: f32,
}

fn ease(frame: f32, first: f32, last: f32) -> f32 {
    let t = ((frame - first) / (last - first)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Pose {
    pub fn at_frame(frame: u16) -> Self {
        let t = f32::from(frame % FRAMES);
        Self {
            // Lead the turn with the eyes. Change their target as the lids close.
            gaze: 0.66 * ease(t, 1.0, 4.5) - 1.25 * ease(t, 14.0, 17.4)
                + 0.59 * ease(t, 29.0, 34.0),
            blink: ease(t, 13.0, 15.0) * (1.0 - ease(t, 15.7, 19.0)),
            smile: 0.81 * ease(t, 11.5, 19.0) * (1.0 - ease(t, 25.0, 35.0)),
            asymmetry: 0.13 - 0.04 * ease(t, 15.0, 23.0),
        }
    }

    pub fn morphs(&self, authored: &[MorphNode]) -> Vec<MorphNode> {
        let mut animated = authored.to_vec();
        for node in &mut animated {
            for control in &mut node.controls {
                match (node.name.as_str(), control.name.as_str()) {
                    (FACE_MESH | LASHES, BLINK) => control.weight = self.blink,
                    (FACE_MESH, SMILE) => control.weight = self.authored_smile_weight(),
                    (eye, LEFT) if is_eye_node(Some(eye)) => control.weight = (-self.gaze).max(0.0),
                    (eye, RIGHT) if is_eye_node(Some(eye)) => control.weight = self.gaze.max(0.0),
                    _ => {}
                }
            }
        }
        animated
    }

    pub fn deform(&self, rest_head: Vec3) -> Vec3 {
        smile::deform(rest_head, self.smile, self.asymmetry)
    }

    pub fn authored_smile_weight(&self) -> f32 {
        self.smile * 0.72
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persona_studio::source_intake::MorphControl;

    #[test]
    fn performance_synchronizes_eyes_lids_and_lashes_without_changing_identity() {
        let node = |index, name: &str, names: &[&str]| MorphNode {
            index,
            name: name.into(),
            controls: names
                .iter()
                .map(|&name| MorphControl {
                    name: name.into(),
                    weight: 0.75,
                })
                .collect(),
        };
        let source = [
            node(1, FACE_MESH, &["Face - Mouth and lips", BLINK, SMILE]),
            node(2, LASHES, &[BLINK]),
            node(3, "Right eye", &[LEFT, RIGHT]),
            node(4, "Left eye", &[LEFT, RIGHT]),
        ];
        assert!(supports(&source));
        assert!(has_authored_smile(&source));
        let closed = Pose::at_frame(15).morphs(&source);
        assert_eq!(closed[0].controls[0].weight, 0.75);
        assert_eq!(closed[0].controls[1].weight, 1.0);
        assert_eq!(
            closed[0].controls[2].weight,
            Pose::at_frame(15).authored_smile_weight()
        );
        assert!(closed[0].controls[2].weight < 0.30);
        assert_eq!(closed[1].controls[0].weight, 1.0);
        assert_eq!(source[1].controls[0].weight, 0.75);
        for frame in 0..FRAMES {
            let pose = Pose::at_frame(frame).morphs(&source);
            assert_eq!(pose[2].controls[0].weight, pose[3].controls[0].weight);
            assert_eq!(pose[2].controls[1].weight, pose[3].controls[1].weight);
            assert_eq!(pose[2].controls[0].weight * pose[2].controls[1].weight, 0.0);
        }
        assert!(Pose::at_frame(4).gaze > 0.5);
        assert!(Pose::at_frame(23).gaze < -0.5);
        assert!((0.52..=0.60).contains(&Pose::at_frame(23).authored_smile_weight()));
        assert_eq!(Pose::at_frame(36).smile, 0.0);
    }
}
