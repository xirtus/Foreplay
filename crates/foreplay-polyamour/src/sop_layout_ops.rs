// SPDX-License-Identifier: MPL-2.0
//! Cook dispatch and manifests of the attribute, clean-up, fit, scatter and copy operators
//! (`foreplay-polyamour::sop_layout_ops`). Each writes its report as JSON to the
//! [`crate::sop_kit::REPORT_ATTR`] detail attribute; read it with [`crate::sop_kit::read_report`].
//!
//! Licensed under `MPL-2.0`.

use crate::geo_detail::{AttrDomain, GeoDetail, GroupDomain};
use crate::sop_attr_ops::{GroupSource, PromoteMethod, convert_group, promote, surface_transfer};
use crate::sop_cleanup::{MeasureScope, clean, fuse, measure};
use crate::sop_dag::{CopyToPointsMode, SopOp};
use crate::sop_instance_copy::{VariantChooser, instance_copy};
use crate::sop_kit::{OpError, REPORT_ATTR, bad_param, is_pattern, write_report};
use crate::sop_manifest::{
    AttrAccess, AttrName, CarriedData, CostClass, GpuParity, Halo, InterpPolicy, PortSpec,
    TopologyEffect,
};
use crate::sop_match_size::{fit_align, restore_fit};
use crate::sop_normals::corner_normals;
use crate::topo_delta::TopoDelta;

/// Cooks one operator of this family on its first and (optional) second input.
pub(crate) fn cook(
    op: &SopOp,
    a: &GeoDetail,
    b: Option<&GeoDetail>,
) -> Result<(GeoDetail, Option<TopoDelta>), OpError> {
    let second = || {
        b.ok_or_else(|| OpError::BadInput {
            port: 1,
            why: "nothing is wired".into(),
            fix: "connect the second input".into(),
        })
    };
    macro_rules! in_place {
        (|$g:ident| $run:expr) => {{
            let mut $g = a.clone();
            let report = $run?;
            write_report(&mut $g, &report);
            Ok(($g, None))
        }};
    }
    match op {
        SopOp::CornerNormals(p) => in_place!(|g| corner_normals(&mut g, p)),
        SopOp::AttrPromote(p) => in_place!(|g| promote(&mut g, p)),
        SopOp::SurfaceTransfer(p) => in_place!(|g| surface_transfer(&mut g, second()?, p)),
        SopOp::GroupConvert(p) => in_place!(|g| convert_group(&mut g, p)),
        SopOp::Measure(p) => in_place!(|g| measure(&mut g, p).map(|mut r| {
            // Large tables stay in the attributes.
            r.results.truncate(256);
            r
        })),
        SopOp::FitAlign(p) => in_place!(|g| fit_align(&mut g, b, p)),
        SopOp::RestoreFit(p) => {
            let mut g = a.clone();
            restore_fit(&mut g, p)?;
            Ok((g, None))
        }
        SopOp::Fuse(p) => {
            let (mut g, report, delta) = fuse(a, p)?;
            write_report(&mut g, &report);
            Ok((g, Some(delta)))
        }
        SopOp::Clean(p) => {
            let (mut g, report, delta) = clean(a, p)?;
            write_report(&mut g, &report);
            Ok((g, Some(delta)))
        }
        SopOp::InstanceCopy(p) => {
            let (mut g, report) = instance_copy(a, second()?, p)?;
            write_report(&mut g, &report);
            Ok((g, None))
        }
        SopOp::ScatterAlign(p) => {
            let (mut g, report) = crate::scatter::scatter_align(a, b, p)?;
            write_report(&mut g, &report);
            Ok((g, None))
        }
        _ => Err(bad_param(
            "op",
            "not a layout operator",
            "report this as a bug",
        )),
    }
}

/// `(inputs, reads, writes, topology, delta, halo, interp, gpu, cost)`.
pub(crate) type ManifestParts = (
    Vec<PortSpec>,
    Vec<AttrAccess>,
    Vec<AttrAccess>,
    TopologyEffect,
    bool,
    Halo,
    InterpPolicy,
    GpuParity,
    CostClass,
);

fn named(domain: AttrDomain, name: &str) -> AttrAccess {
    AttrAccess {
        domain,
        name: AttrName::Named(name.into()),
    }
}

fn any(domain: AttrDomain) -> AttrAccess {
    AttrAccess {
        domain,
        name: AttrName::Any,
    }
}

fn port(name: &str, required: bool) -> PortSpec {
    PortSpec {
        name: name.into(),
        required,
        multi: false,
    }
}

/// Manifest facts of the operators [`cook`] runs.
pub(crate) fn manifest_parts(op: &SopOp) -> ManifestParts {
    use AttrDomain::{Detail, Point, Primitive, Vertex};
    use CostClass as C;
    use InterpPolicy as I;
    use TopologyEffect as T;
    let one = || vec![port("geometry", true)];
    let report = named(Detail, REPORT_ATTR);
    let mesh = || vec![named(Point, "P"), named(Vertex, "point_ref")];
    let cpu = GpuParity::CpuOnly;
    match op {
        SopOp::CornerNormals(p) => {
            let mut reads = mesh();
            if p.split_uv_seams {
                reads.push(named(Vertex, "uv0"));
            }
            let writes = vec![named(Vertex, "N"), report];
            (
                one(),
                reads,
                writes,
                T::None,
                false,
                Halo::OneRing,
                I::PassThrough,
                cpu,
                C::NLogN,
            )
        }
        SopOp::AttrPromote(p) => {
            let mut reads = vec![named(p.from, &p.attr), named(Vertex, "point_ref")];
            reads.extend(
                p.piece_attr
                    .iter()
                    .flat_map(|a| [Point, Vertex, Primitive].map(|d| named(d, a))),
            );
            let name = p.new_name.as_ref().unwrap_or(&p.attr);
            let mut writes = vec![named(p.to, name), report];
            writes.extend(p.index_attr.iter().map(|a| named(p.to, a)));
            let wide = p.to == Detail || p.piece_attr.is_some();
            let halo = if wide { Halo::Global } else { Halo::OneRing };
            let cost = match p.method {
                PromoteMethod::Mode | PromoteMethod::Median | PromoteMethod::Unique => C::NLogN,
                _ => C::Linear,
            };
            (
                one(),
                reads,
                writes,
                T::None,
                false,
                halo,
                I::PassThrough,
                cpu,
                cost,
            )
        }
        SopOp::SurfaceTransfer(p) => {
            let mut moved = Vec::new();
            for (d, list) in [
                (Point, &p.point_attrs),
                (Vertex, &p.vertex_attrs),
                (Primitive, &p.prim_attrs),
                (Detail, &p.detail_attrs),
            ] {
                if list.iter().any(|n| is_pattern(n)) {
                    moved.push(any(d));
                } else {
                    moved.extend(list.iter().map(|n| named(d, n)));
                }
            }
            let mut reads = mesh();
            reads.extend(moved.iter().cloned());
            reads.extend(p.island_attr.iter().map(|a| named(Vertex, a)));
            moved.push(report);
            let halo = p
                .distance
                .map_or(Halo::Global, |d| Halo::Radius(d + p.fade));
            let ports = vec![port("destination", true), port("source", true)];
            (
                ports,
                reads,
                moved,
                T::None,
                false,
                halo,
                I::PassThrough,
                cpu,
                C::NLogN,
            )
        }
        SopOp::GroupConvert(p) => {
            let mut reads = mesh();
            reads.extend(p.seam_attr.iter().map(|a| named(Vertex, a)));
            if let GroupSource::AttrSeams { attr, .. } = &p.source {
                reads.push(named(Vertex, attr));
            }
            let halo = if p.grow.unsigned_abs() > 1 {
                Halo::Component
            } else {
                Halo::OneRing
            };
            (
                one(),
                reads,
                vec![report],
                T::None,
                false,
                halo,
                I::PassThrough,
                cpu,
                C::NLogN,
            )
        }
        SopOp::Fuse(p) => {
            let mut reads = mesh();
            reads.push(any(Point));
            reads.extend(p.match_attr.iter().map(|a| named(Point, a)));
            let writes = vec![named(Point, "P"), named(Vertex, "point_ref"), report];
            // Chains of close points can be any length.
            (
                one(),
                reads,
                writes,
                T::Removes,
                true,
                Halo::Global,
                I::CopySource,
                cpu,
                C::NLogN,
            )
        }
        SopOp::Clean(p) => {
            let writes = vec![
                named(Vertex, "point_ref"),
                named(Vertex, "N"),
                named(Vertex, "tangent"),
                report,
            ];
            let halo = if p.orient {
                Halo::Component
            } else {
                Halo::OneRing
            };
            (
                one(),
                mesh(),
                writes,
                T::Removes,
                true,
                halo,
                I::CopySource,
                cpu,
                C::NLogN,
            )
        }
        SopOp::Measure(p) => {
            let (d, halo) = match &p.scope {
                MeasureScope::Element => (Primitive, Halo::None),
                MeasureScope::Piece { .. } => (Primitive, Halo::Global),
                MeasureScope::Whole => (Detail, Halo::Global),
            };
            let mut reads = mesh();
            if let MeasureScope::Piece { attr } = &p.scope {
                reads.push(named(Primitive, attr));
            }
            let mut writes: Vec<AttrAccess> = [
                &p.area_attr,
                &p.volume_attr,
                &p.perimeter_attr,
                &p.centroid_attr,
            ]
            .into_iter()
            .filter(|n| !n.is_empty())
            .map(|n| named(d, n))
            .collect();
            writes.push(report);
            (
                one(),
                reads,
                writes,
                T::None,
                false,
                halo,
                I::PassThrough,
                cpu,
                C::NLogN,
            )
        }
        SopOp::FitAlign(_) | SopOp::RestoreFit(_) => {
            let moved = vec![any(Point), any(Vertex), any(Primitive)];
            let mut writes = moved.clone();
            let mut ports = one();
            let mut reads = moved;
            match op {
                SopOp::FitAlign(p) => {
                    ports.push(port("target", false));
                    writes.push(report);
                    writes.extend(p.store_attr.iter().map(|a| named(Detail, a)));
                }
                SopOp::RestoreFit(p) => reads.push(named(Detail, &p.attr)),
                _ => {}
            }
            (
                ports,
                reads,
                writes,
                T::None,
                false,
                Halo::Global,
                I::PassThrough,
                cpu,
                C::Linear,
            )
        }
        SopOp::InstanceCopy(p) => {
            let mut reads = vec![any(Point), any(Vertex), any(Primitive)];
            reads.extend(
                crate::instance_attrs::PLACEMENT_NAMES
                    .iter()
                    .map(|n| named(Point, n)),
            );
            if p.chooser != VariantChooser::Whole {
                reads.push(named(Primitive, &p.piece_attr));
                reads.push(named(Point, &p.id_attr));
            }
            let writes = vec![
                named(Point, "P"),
                named(Vertex, "N"),
                named(Vertex, "tangent"),
                named(Primitive, "fracture_piece_id"),
                named(Primitive, "variant"),
                report,
            ];
            let ports = vec![port("prototype", true), port("points", true)];
            (
                ports,
                reads,
                writes,
                T::Generates,
                false,
                Halo::None,
                I::CopySource,
                cpu,
                C::Linear,
            )
        }
        SopOp::ScatterAlign(p) => {
            let mut reads = mesh();
            reads.extend([any(Point), any(Vertex), any(Primitive)]);
            for a in [&p.density_attr, &p.size_attr, &p.orient.up_blend_attr] {
                reads.extend(a.iter().map(|a| named(Point, a)));
            }
            let mut writes: Vec<AttrAccess> = [
                "P",
                "N",
                "orient",
                "pscale",
                "id",
                "source_prim",
                "source_uvw",
            ]
            .map(|n| named(Point, n))
            .to_vec();
            writes.push(report);
            let ports = vec![port("surface", true), port("obstacles", false)];
            (
                ports,
                reads,
                writes,
                T::Generates,
                false,
                Halo::Global,
                I::PerAttrRule,
                cpu,
                C::NLogN,
            )
        }
        _ => (
            vec![],
            vec![],
            vec![],
            T::None,
            false,
            Halo::Global,
            I::PassThrough,
            cpu,
            C::Linear,
        ),
    }
}

/// Custom data that survives, per input port.
pub(crate) fn carries(op: &SopOp) -> Vec<Vec<CarriedData>> {
    use AttrDomain::{Detail, Point, Primitive, Vertex};
    use CarriedData::{Attrs, Groups};
    let all = || {
        vec![
            Attrs(Point),
            Attrs(Vertex),
            Attrs(Primitive),
            Attrs(Detail),
            Groups(GroupDomain::Point),
            Groups(GroupDomain::Edge),
            Groups(GroupDomain::Prim),
        ]
    };
    let points = || vec![Attrs(Point), Attrs(Detail), Groups(GroupDomain::Point)];
    match op {
        SopOp::SurfaceTransfer(_) | SopOp::FitAlign(_) => vec![all(), vec![]],
        SopOp::InstanceCopy(p) => match p.mode {
            CopyToPointsMode::Realized => vec![all(), points()],
            CopyToPointsMode::Packed(_) => vec![vec![Attrs(Detail)], points()],
        },
        SopOp::ScatterAlign(_) => vec![points(), vec![]],
        _ => vec![all()],
    }
}
