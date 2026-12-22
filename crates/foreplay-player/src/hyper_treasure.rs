// SPDX-License-Identifier: MPL-2.0
//! LI_Guide 1708/91. Mirrors USkeletalMeshComponent::PlayAnimation
//! (SkeletalMeshComponent.cpp), with a clamped non-looping preview clock.
//! No changes to the interaction lock, collision, rewards or save state.
use super::*;
use foreplay_ir::{IrScene, IrValue};
use foreplay_player::hyper::basis;

const N: usize = 9;
const BONES: usize = 16;

pub(super) struct Treasure {
    pub(super) model: Mat4,
    pub(super) preview: Option<f32>,
    clip: MountedMotion,
    binds: [(usize, Mat4); N],
}

impl Treasure {
    fn palette(&mut self) -> Result<[[f32; 16]; N], String> {
        let mut world = [Mat4::IDENTITY; BONES];
        let time = f64::from(self.preview.filter(|v| v.is_finite()).unwrap_or_default())
            .clamp(0., self.clip.duration);
        self.clip
            .sample_world(time, false, &mut world)
            .map_err(|e| e.to_string())?;
        let matrices = self.binds.map(|(i, inv)| self.model * world[i] * inv);
        if matrices.iter().any(|m| !m.is_finite()) {
            return Err("invalid guide chest pose".into());
        }
        Ok(matrices.map(|m| m.to_cols_array()))
    }
}

impl HyperActor<Treasure> {
    pub(super) fn guide(
        d: &Device,
        q: &Queue,
        format: TextureFormat,
        samples: u32,
        archive: &Path,
        source: &Path,
        scene: &IrScene,
    ) -> Result<Option<Self>, String> {
        let mut found = scene.nodes.values().filter(|n| {
            n.class_name == "BP_Lootchest_RPG_Locked_C"
                && n.properties.get("package_id") == Some(&IrValue::I64(1708))
                && n.properties.get("export_id") == Some(&IrValue::I64(91))
                && n.properties.get("hidden") != Some(&IrValue::Bool(true))
        });
        let Some(node) = found.next() else {
            return Ok(None);
        };
        if found.next().is_some() {
            return Err("ambiguous guide placement".into());
        }
        if !archive
            .join("motion/treasure.json")
            .try_exists()
            .map_err(|e| e.to_string())?
        {
            return Ok(None);
        }
        let Some(IrValue::Array(items)) = node.properties.get("world_cm") else {
            return Err("missing guide placement".into());
        };
        let mut m = [0.; 16];
        if items.len() != m.len() {
            return Err("invalid guide transform".into());
        }
        for (n, v) in m.iter_mut().zip(items) {
            let IrValue::F64(a) = v else {
                return Err("guide coordinate".into());
            };
            *n = *a as f32;
        }
        let placement = basis() * Mat4::from_cols_array(&m) * basis().inverse();
        if !placement.is_finite() || !placement.inverse().is_finite() {
            return Err("invalid guide placement".into());
        }
        Self::load_skin(
            d,
            q,
            format,
            samples,
            archive,
            source,
            "treasure",
            |mount, root, bytes, count| {
                let metadata: serde_json::Value =
                    serde_json::from_slice(&read(mount, "treasure.json")?)
                        .map_err(|e| e.to_string())?;
                let scale: [f32; 3] =
                    serde_json::from_value(metadata["scale"].clone()).map_err(|e| e.to_string())?;
                if count != N
                    || metadata["mesh"] != 7767
                    || metadata["clip"]["file_id"] != 7765
                    || scale != [1.25; 3]
                {
                    return Err("unexpected guide chest binding".into());
                }
                let model = placement * Mat4::from_scale(Vec3::splat(scale[0]));
                let clip = mounted_pose(mount, root, &metadata["clip"], false)?;
                if clip.parents.len() != BONES || !(4.54..4.55).contains(&clip.duration) {
                    return Err("unexpected guide animation".into());
                }
                // The mesh omits six end joints and the animation's latch marker.
                // Match by names, rejecting a missing joint or a reparented link.
                let mut binds = [(0, Mat4::IDENTITY); N];
                let mut rest = [Mat4::IDENTITY; N];
                for i in 0..N {
                    let (parent, local, name) = joint(bytes, i)?;
                    let index = clip
                        .joint_names
                        .iter()
                        .position(|s| s.eq_ignore_ascii_case(name))
                        .ok_or("missing guide bone")?;
                    let ancestor = if parent < 0 {
                        -1
                    } else {
                        binds[parent as usize].0 as i32
                    };
                    if binds[..i].iter().any(|b| b.0 == index) || clip.parents[index] != ancestor {
                        return Err("guide hierarchy differs from animation".into());
                    }
                    rest[i] = if parent < 0 {
                        local
                    } else {
                        rest[parent as usize] * local
                    };
                    let inverse = rest[i].inverse();
                    if !inverse.is_finite() {
                        return Err("invalid guide inverse bind".into());
                    }
                    binds[i] = (index, inverse);
                }
                let mut rig = Treasure {
                    model,
                    preview: None,
                    clip,
                    binds,
                };
                rig.palette()?;
                Ok((rig, N, None))
            },
        )
        .map(Some)
    }
    pub(super) fn guide_frame(&mut self, q: &Queue, clip: Mat4, eye: Vec3) {
        self.ready = false;
        if self.rig.model.w_axis.truncate().distance_squared(eye) > 54. * 54. {
            return;
        }
        let Ok(skin) = self.rig.palette() else { return };
        q.write_buffer(
            &self.camera,
            0,
            bytemuck::cast_slice(&view_uniform(clip, eye, self.sun)),
        );
        q.write_buffer(&self.palette, 0, bytemuck::cast_slice(&skin));
        self.ready = true;
    }
    pub(super) fn guide_draw(&self, pass: &mut RenderPass<'_>, shadow: bool) {
        if self.ready {
            self.draw_parts(
                pass,
                if shadow {
                    &self.shadow_frame
                } else {
                    &self.frame
                },
                shadow,
                self.parts.len(),
            )
        }
    }
}
