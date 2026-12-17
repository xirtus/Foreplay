// SPDX-License-Identifier: MPL-2.0
//! Exercise the typed runtime rules with a locally mounted RuleProcessor
//! TestingData folder. No coordinates, package names or rows are exported.
//! The two source fixtures are unquoted CSV files despite the .psv suffix.
//! The probe assumes metres per source unit of 0.01 and treats the incoming
//! quaternion as Y up. It does not claim a placement match in Unreal.
use bevy_math::{Quat, Vec3};
use foreplay_core::city_rules::{Action, Address, Filter, Instance, InstanceMap, Prototype, Rule};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

fn integral(s: &str) -> Result<i32, String> {
    let value = s.parse::<f64>().map_err(|_| "bad identifier")?;
    if value != f64::from(value as i32) {
        return Err("expected exact 32-bit identifier".to_owned());
    }
    Ok(value as i32)
}

struct Rows {
    points: Vec<Instance>,
    suppressed: usize,
}

fn load(input: &str) -> Result<Rows, String> {
    if input.contains('"') {
        return Err("quoted CSV is outside this fixture dialect".into());
    }
    let mut lines = input.lines();
    let header = lines
        .next()
        .ok_or("empty input")?
        .split(',')
        .collect::<Vec<_>>();
    let indices = header
        .iter()
        .enumerate()
        .map(|(i, key)| (*key, i))
        .collect::<BTreeMap<_, _>>();
    if header.len() != indices.len() {
        return Err("duplicate field".into());
    }
    let street = indices.contains_key("asset_ID");
    let id_col = if street { "asset_ID" } else { "point" };
    let mut seen = BTreeSet::new();
    let mut mesh_ids = BTreeMap::new();
    let mut points = Vec::new();
    let mut suppressed = 0;
    for line in lines {
        let cols = line.split(',').collect::<Vec<_>>();
        if cols.len() != header.len() {
            return Err("column count mismatch".into());
        }
        let get = |key: &str| {
            indices
                .get(key)
                .map(|&i| cols[i])
                .ok_or_else(|| format!("missing {key}"))
        };
        let read = |key: &str| {
            get(key)?
                .parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("non-finite or invalid {key}"))
        };
        let id = u64::try_from(integral(get(id_col)?)?).map_err(|_| "negative identifier")?;
        if !seen.insert(id) {
            return Err("duplicate source identity".into());
        }
        let lot = if street {
            u64::try_from(integral(get("lot_ID")?)?).map_err(|_| "negative lot")?
        } else {
            0
        };
        let building = match integral(get("Building_ID")?)? {
            -1 => None,
            n => Some(u64::try_from(n).map_err(|_| "negative building")?),
        };
        let floor = if street {
            0
        } else {
            i16::try_from(integral(get("FloorIndex")?)?).map_err(|_| "invalid floor")?
        };
        let center = Vec3::new(read("Px")?, read("Py")?, read("Pz")?) * 0.01;
        let rotation = Quat::from_xyzw(
            read("orientx")?,
            read("orienty")?,
            read("orientz")?,
            read("orientw")?,
        );
        if !rotation.is_normalized() {
            return Err("invalid input rotation".into());
        }
        let size = Vec3::new(read("scalex")?, read("scaley")?, read("scalez")?);
        if size == Vec3::ZERO {
            suppressed += 1;
            continue;
        }
        if size.min_element() <= 0. {
            return Err("partial or negative scale".into());
        }
        // Intern equality only. Never follow the object path or read geometry.
        let key = if street {
            get("unreal_instance")?
        } else {
            "module"
        };
        let next = mesh_ids.len() as u32;
        let mesh = *mesh_ids.entry(key).or_insert(next);
        points.push(Instance {
            id,
            center,
            rotation,
            size,
            prototype: Prototype {
                mesh,
                material: 0,
                layer: u16::from(street),
                lod: 0,
            },
            address: Address {
                lot,
                building,
                floor,
                tags: 0,
            },
            color: 0xffffff,
        });
    }
    if points.is_empty() {
        return Err("no active placement".into());
    }
    Ok(Rows { points, suppressed })
}

fn probe(folder: &Path, name: &str) -> Result<String, String> {
    let input =
        std::fs::read_to_string(folder.join(format!("{name}.psv"))).map_err(|e| e.to_string())?;
    let Rows { points, suppressed } = load(&input)?;
    let mut map = InstanceMap::default();
    let first = map
        .rebuild(32., points.iter().copied(), &[])
        .map_err(|e| e.to_string())?;
    let snapshot = map.clone();
    let again = map
        .rebuild(32., points.iter().rev().copied(), &[])
        .map_err(|e| e.to_string())?;
    if first.added.len() != again.reused || map != snapshot {
        return Err("unstable batch identities".into());
    }
    let mask = if points[0].address.building.is_some() {
        Filter {
            floors: Some((0, 0)),
            ..Default::default()
        }
    } else {
        Filter {
            lot: Some(points[0].address.lot),
            ..Default::default()
        }
    };
    let direct = points
        .iter()
        .filter(|p| match mask.lot {
            Some(n) => p.address.lot == n,
            None => p.address.floor == 0,
        })
        .count();
    let r = map
        .rebuild(
            32.,
            points.iter().copied(),
            &[Rule {
                filter: mask,
                action: Action::Require,
            }],
        )
        .map_err(|e| e.to_string())?;
    if r.kept != direct
        || r.kept == 0
        || r.kept >= points.len()
        || r.kept + r.filtered != points.len()
    {
        return Err("metadata query mismatch".into());
    }
    let mut group = points.clone();
    group[0].center.y += 0.25;
    map = snapshot.clone();
    let moved = map.rebuild(32., group, &[]).map_err(|e| e.to_string())?;
    if moved.changed.len() != 1 || moved.reused + 1 != snapshot.batches().len() {
        return Err("non-local rebuild".into());
    }
    let tiles = snapshot
        .batches()
        .keys()
        .map(|k| k.tile)
        .collect::<BTreeSet<_>>()
        .len();
    let n = points.len();
    let count = n + suppressed;
    let (batches, kept) = (again.reused, r.kept);
    Ok(format!(
        r#""{name}":{{"rows":{count},"active":{n},"zero_scale":{suppressed},"tiles":{tiles},"reused":{batches},"selection":{kept},"modified_batches":1}}"#
    ))
}

fn main() -> Result<(), String> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("supply the local RuleProcessor/Content/TestingData directory")?;
    let root = Path::new(&path);
    let building = probe(root, "BuildingPointCloud")?;
    let street = probe(root, "CitySubset")?;
    println!(r#"{{"schema":"foreplay.point_probe/1",{building},{street}}}"#);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const HEAD: &str = "point,Px,Py,Pz,Building_ID,FloorIndex,orientx,orienty,orientz,orientw,scalex,scaley,scalez\n";
    #[test]
    fn sparse_ids_and_malformed_rows() {
        let active = "8,1,2,3,12.0,1,0,0,0,1,1,1,1";
        let hidden = "7,2,3,4,12.0,0,0,0,0,1,0,0,0";
        let rows = load(&format!("{HEAD}{hidden}\n{active}")).unwrap();
        assert_eq!(
            (rows.suppressed, rows.points.len(), rows.points[0].id),
            (1, 1, 8)
        );
        for bad in [
            active.to_string(),
            hidden.replace("7,2", "9,NaN"),
            hidden.replace("12.0", "4.25"),
            hidden.replace("1,0,0,0", "1,1,0,0"),
        ] {
            assert!(load(&format!("{HEAD}{active}\n{bad}")).is_err(), "{bad}");
        }
    }
}
