// SPDX-License-Identifier: MPL-2.0
//! Camera and sunlight need different visible sets. Reuse static GPU vertex,
//! index, and material resources. The extra transforms cost 112 B per caster.
use super::*;
pub(crate) struct Casters {
    pipe: RenderPipeline,
    camera: Buffer,
    frame: BindGroup,
    models: Buffer,
    rows: Vec<[f32; 28]>,
    spans: Vec<Range<u32>>,
}
impl Casters {
    pub(super) fn new(
        d: &Device,
        camera_layout: &BindGroupLayout,
        layout: &PipelineLayout,
        count: usize,
    ) -> Self {
        let camera = d.create_buffer(&BufferDescriptor {
            label: Some("Shadow camera"),
            size: 96,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let frame = d.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: camera_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            }],
        });
        let models = d.create_buffer(&BufferDescriptor {
            label: Some("Visible shadow casters"),
            size: count.max(1) as u64 * 112,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let src = concat!(
            include_str!("surface.wgsl"),
            r#"
@fragment fn cutout(v:Vertex){
    let opacity=textureSample(color_map,color_filter,v.uv).a;
    if opacity<paint.response.z {discard;}
}
"#
        );
        let shader = d.create_shader_module(ShaderModuleDescriptor {
            label: Some("Solar cutouts"),
            source: ShaderSource::Wgsl(src.into()),
        });
        let pipe=d.create_render_pipeline(&RenderPipelineDescriptor{
            label:Some("Mounted solar depth"),layout:Some(layout),
            vertex:VertexState{module:&shader,entry_point:Some("vs"),compilation_options:Default::default(),
                buffers:&[
                    Some(VertexBufferLayout{array_stride:32,step_mode:VertexStepMode::Vertex,attributes:&vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2]}),
                    Some(VertexBufferLayout{array_stride:112,step_mode:VertexStepMode::Instance,attributes:&vertex_attr_array![3=>Float32x4,4=>Float32x4,5=>Float32x4,6=>Float32x4,7=>Float32x4,8=>Float32x4,9=>Float32x4]}),
                ]},
            fragment:Some(FragmentState{module:&shader,entry_point:Some("cutout"),targets:&[],compilation_options:Default::default()}),
            primitive:Default::default(),depth_stencil:Some(DepthStencilState{format:TextureFormat::Depth32Float,depth_write_enabled:Some(true),
                depth_compare:Some(CompareFunction::LessEqual),stencil:Default::default(),
                bias:DepthBiasState{constant:1,slope_scale:1.35,clamp:0.}}),
            multisample:Default::default(),multiview_mask:None,cache:None,
        });
        Self {
            pipe,
            camera,
            frame,
            models,
            rows: Vec::with_capacity(count),
            spans: Vec::new(),
        }
    }
}
impl HyperGeometry {
    pub(crate) fn prepare_shadow(&mut self, q: &Queue, clip: Mat4) {
        let frustum = Frustum::new(clip);
        let s = &mut self.casters;
        s.rows.clear();
        s.spans.clear();
        let mask = self.cells.test(&frustum);
        for batch in &self.batches {
            let start = s.rows.len() as u32;
            mask.copy(
                batch.transforms.clone(),
                &self.placements,
                &self.hidden,
                &mut s.rows,
            );
            s.spans.push(start..s.rows.len() as u32);
        }
        q.write_buffer(&s.camera, 0, bytemuck::cast_slice(&clip.to_cols_array()));
        if !s.rows.is_empty() {
            q.write_buffer(&s.models, 0, bytemuck::cast_slice(&s.rows));
        }
    }
    pub(crate) fn draw_shadow(&self, pass: &mut RenderPass<'_>) {
        let s = &self.casters;
        pass.set_pipeline(&s.pipe);
        pass.set_bind_group(0, &s.frame, &[]);
        pass.set_bind_group(2, &self.detail.group, &[]);
        pass.set_vertex_buffer(1, s.models.slice(..));
        for (batch, range) in self.batches.iter().zip(&s.spans) {
            if range.is_empty() {
                continue;
            }
            let mesh = &self.meshes[batch.mesh];
            pass.set_vertex_buffer(0, mesh.vertex.slice(..));
            pass.set_index_buffer(mesh.index.slice(..), IndexFormat::Uint32);
            for section in &mesh.sections {
                pass.set_bind_group(1, self.surfaces.get(section.resolve(&batch.overrides)), &[]);
                pass.draw_indexed(section.range.clone(), 0, range.clone());
            }
        }
    }
}
