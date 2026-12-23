// SPDX-License-Identifier: MPL-2.0
//! A vehicle as its parts: sheets with a thickness and a metal, solids, and how they are joined.

use bevy_math::Vec3;

/// How a material answers a load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MatterKind {
    /// Steel or aluminium sheet: springs back a little, then stays bent.
    #[default]
    Metal,
    /// Bumper skins, trim, tanks: bends far, then snaps.
    Plastic,
    Glass,
    Rubber,
    Foam,
    Elastic,
    /// Engine blocks, axles: do not bend at these loads.
    Rigid,
    Weld,
    /// Only there to be touched; has no strength.
    Null,
    /// Springs, dampers.
    Link,
}

/// A material: density in kg/m3, stresses in Pa.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Matter {
    pub name: String,
    pub kind: MatterKind,
    pub density: f32,
    pub young: f32,
    pub poisson: f32,
    /// `[plastic strain, yield stress]`, rising in strain.
    pub yield_curve: Vec<[f32; 2]>,
    /// Slope after yield when there is a single point in the curve.
    pub tangent: f32,
    /// Plastic strain at which it tears; infinite if it never does.
    pub fail_strain: f32,
    /// Cowper-Symonds rate terms; 0 means the material does not care how fast it is hit.
    pub rate_c: f32,
    pub rate_p: f32,
}

impl Matter {
    /// Stress needed to keep deforming after `strain` of plastic strain.
    #[must_use]
    pub fn flow(&self, strain: f32) -> f32 {
        let c = &self.yield_curve;
        match c.as_slice() {
            [] => f32::INFINITY,
            [p] => p[1] + self.tangent * strain,
            _ => {
                let i = c.partition_point(|p| p[0] <= strain).clamp(1, c.len() - 1);
                let (a, b) = (c[i - 1], c[i]);
                let t = ((strain - a[0]) / (b[0] - a[0]).max(1e-9)).clamp(0.0, 1.0);
                a[1] + (b[1] - a[1]) * t
            }
        }
    }
}

/// One part of the vehicle.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PartDef {
    /// The number it had where it came from.
    pub id: u32,
    pub name: String,
    /// Metres; 0 for solid parts.
    pub thickness: f32,
    /// Index into [`Vehicle::matters`].
    pub matter: u32,
}

/// What holds parts together. Numbers are node indices unless said otherwise.
#[derive(Clone, Debug, PartialEq)]
pub enum Join {
    /// These nodes move as one until the weld gives.
    Weld(Vec<u32>),
    /// A hinge or ball joint: the nodes come in pairs that stay together.
    Joint(Vec<u32>),
    /// Nodes carried by a rigid part.
    Rides(u32, Vec<u32>),
    /// Two rigid parts that are one body.
    Same(u32, u32),
}

/// Everything known about a vehicle before it is hit.
#[derive(Clone, Debug, Default)]
pub struct Vehicle {
    pub nodes: Vec<Vec3>,
    /// Four corners; a triangle repeats its last.
    pub shells: Vec<[u32; 4]>,
    pub shell_part: Vec<u32>,
    pub solids: Vec<[u32; 8]>,
    pub solid_part: Vec<u32>,
    pub beams: Vec<[u32; 2]>,
    pub beam_part: Vec<u32>,
    pub parts: Vec<PartDef>,
    pub matters: Vec<Matter>,
    pub joins: Vec<Join>,
}

impl Vehicle {
    #[must_use]
    pub fn matter(&self, part: u32) -> &Matter {
        &self.matters[self.parts[part as usize].matter as usize]
    }
}
