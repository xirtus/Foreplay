//! What there is to draw, apart from the ground and the water: shapes, the things that use them, and the
//! eye. Plain data, so everything that moves it runs without a graphics card.
use super::light::Hour;
use crate::volume::Mesh;
use bevy_math::{Mat4, Quat, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use std::ops::Range;

/// What a surface is made of. The fields are those of `Mat` in `common.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Mat {
    pub model: Mat4,
    pub col: Vec4,
    pub col2: Vec4,
    pub sand: Vec4,
    pub cake: Vec4,
    pub tint: Vec4,
    pub grid: Vec4,
}
impl Mat {
    pub const NONE: Mat = Mat {
        model: Mat4::IDENTITY,
        col: Vec4::ZERO,
        col2: Vec4::ZERO,
        sand: Vec4::ZERO,
        cake: Vec4::ZERO,
        tint: Vec4::ZERO,
        grid: Vec4::ZERO,
    };
    /// Built or held sand. `wet`: 0 to 1, or [`Mat::OWN`] or [`Mat::BUILT`]. `sink`: height over which its
    /// foot blends into the ground.
    pub fn sand(wet: f32, sink: f32, smooth: f32) -> Mat {
        Mat {
            sand: Vec4::new(wet, 1.0, sink, smooth),
            ..Mat::NONE
        }
    }
    /// moisture from each piece or each corner of the mesh
    pub const OWN: f32 = -1.0;
    /// moisture from the sea and the water table
    pub const BUILT: f32 = -2.0;
    /// `kind` is the number of the material in `fs_mat`; below 0 each corner of the mesh has its own.
    pub fn stuff(kind: f32, col: [f32; 3], col2: [f32; 3]) -> Mat {
        Mat {
            col: Vec3::from(col).extend(kind),
            col2: Vec3::from(col2).extend(0.0),
            cake: Vec4::new(0.0, 1.0, 1.0, 0.0),
            ..Mat::NONE
        }
    }
}
/// One of many: place and size, turn, stretch and tone.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Inst {
    pub pr: [f32; 4],
    pub q: [f32; 4],
    pub s: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshId(pub(super) usize);
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(usize);
pub type Skin = Vec<([u8; 4], [f32; 4])>;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Paint {
    Sand,
    Stuff,
    /// thin things, seen from both sides
    Sheet,
    /// moved by the bones from `Mat::tint.z` on
    Skin,
}
#[derive(Clone, Debug, Default)]
pub struct Shape {
    pub mesh: Mesh,
    pub skin: Option<Skin>,
    /// the whole of it is new
    pub(super) fresh: bool,
    /// only these corners are
    pub(super) patch: Vec<Range<usize>>,
}
#[derive(Clone, Debug)]
pub struct Node {
    pub mesh: MeshId,
    pub paint: Paint,
    pub mat: Mat,
    pub visible: bool,
    /// shown in the picture, throws a shadow
    pub show: bool,
    pub cast: bool,
}
impl Node {
    pub fn new(mesh: MeshId, paint: Paint, mat: Mat) -> Node {
        Node {
            mesh,
            paint,
            mat,
            visible: true,
            show: true,
            cast: true,
        }
    }
    pub fn at(&mut self, p: Vec3, q: Quat, s: Vec3) {
        self.mat.model = Mat4::from_scale_rotation_translation(s, q, p);
    }
}
/// Many small copies of one mesh.
#[derive(Clone, Debug)]
pub struct Swarm {
    pub mesh: MeshId,
    pub mat: Mat,
    pub at: Vec<Inst>,
}

#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub(super) shapes: Vec<Shape>,
    nodes: Vec<Option<Node>>,
    free_mesh: Vec<usize>,
    free_node: Vec<usize>,
    pub swarms: Vec<Swarm>,
    /// blades: foot and heading, then height, lean and tone
    pub grass: Vec<[[f32; 4]; 2]>,
    pub blade: Option<MeshId>,
    pub gulls: Vec<[[f32; 4]; 2]>,
    pub gull: Option<(MeshId, Mat)>,
    pub bones: Vec<Mat4>,

    pub eye: Vec3,
    pub turn: Quat,
    /// vertical, in radians
    pub fov: f32,
    pub time: f32,
    pub hour: Hour,
    /// nearest thing that shows, in metres
    pub clip: f32,
    /// where the finest ground is
    pub ground: Vec3,
    /// centre and half width of the sharp shadow map
    pub near: (Vec3, f32),
    /// aim rings: x, z, brightness, radius
    pub mark: [Vec4; 2],
    /// focal distance and aperture; aperture 0 keeps everything sharp
    pub focus: (f32, f32),
    /// 0 the beach, 1 moisture, 2 flow
    pub view: u32,
}
impl Scene {
    pub fn mesh(&mut self, mesh: Mesh) -> MeshId {
        self.skinned(mesh, None)
    }
    pub fn skinned(&mut self, mesh: Mesh, skin: Option<Skin>) -> MeshId {
        let s = Shape {
            mesh,
            skin,
            fresh: true,
            patch: vec![],
        };
        MeshId(put(&mut self.shapes, &mut self.free_mesh, s))
    }
    /// New contents for a shape.
    pub fn refill(&mut self, id: MeshId, m: &Mesh) {
        let s = &mut self.shapes[id.0];
        s.mesh.v.clone_from(&m.v);
        s.mesh.i.clone_from(&m.i);
        s.fresh = true;
    }
    /// Change a shape in place.
    pub fn edit(&mut self, id: MeshId) -> &mut Mesh {
        self.shapes[id.0].fresh = true;
        &mut self.shapes[id.0].mesh
    }
    /// Take these triangles out of a shape without sending it all again.
    pub fn blank(&mut self, id: MeshId, r: Range<usize>) {
        let s = &mut self.shapes[id.0];
        s.mesh.i[r.clone()].fill(0);
        s.patch.push(r);
    }
    pub fn shape(&self, id: MeshId) -> &Mesh {
        &self.shapes[id.0].mesh
    }
    pub fn add(&mut self, n: Node) -> NodeId {
        NodeId(put(&mut self.nodes, &mut self.free_node, Some(n)))
    }
    pub fn thing(&mut self, mesh: Mesh, paint: Paint, mat: Mat) -> NodeId {
        let m = self.mesh(mesh);
        self.add(Node::new(m, paint, mat))
    }
    pub fn node(&mut self, id: NodeId) -> &mut Node {
        self.nodes[id.0].as_mut().expect("a node in use")
    }
    /// Take a thing away, and its shape with it unless something else uses that.
    pub fn remove(&mut self, id: NodeId, mesh_too: bool) {
        if let Some(n) = self.nodes[id.0].take() {
            self.free_node.push(id.0);
            if mesh_too {
                self.shapes[n.mesh.0] = Shape {
                    fresh: true,
                    ..Default::default()
                };
                self.free_mesh.push(n.mesh.0);
            }
        }
    }
    /// Everything that is not hidden.
    pub fn seen(&self) -> impl Iterator<Item = &Node> {
        self.nodes.iter().flatten().filter(|n| n.visible)
    }
    pub fn view(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.turn, self.eye)
    }
}
fn put<T>(a: &mut Vec<T>, free: &mut Vec<usize>, v: T) -> usize {
    match free.pop() {
        Some(i) => {
            a[i] = v;
            i
        }
        None => {
            a.push(v);
            a.len() - 1
        }
    }
}
