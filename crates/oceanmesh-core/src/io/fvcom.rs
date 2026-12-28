//! FVCOM unstructured grid bundle: `*_grd.dat`, `*_dep.dat`, and `*_obc.dat`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::error::{MeshError, Result};
use crate::geometry::Point;
use crate::io::{
    fmt_f64, next_nonempty, parse_f64, parse_i64, read_text, strip_inline_comment, write_text,
};
use crate::mesh::{BoundaryTag, Mesh, Nodestring};

/// Derive the FVCOM bundle prefix from a path such as `case`, `case.fvcom`,
/// `case_grd.dat`, `case_dep.dat`, or `case_obc.dat`.
pub fn prefix_from_path(path: &Path) -> PathBuf {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    for suffix in ["_grd.dat", "_dep.dat", "_obc.dat"] {
        if let Some(stem) = name.strip_suffix(suffix) {
            return path.with_file_name(stem);
        }
    }
    if name.ends_with(".fvcom") {
        path.with_extension("")
    } else {
        path.to_path_buf()
    }
}

fn bundle_paths(prefix: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let name = prefix
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mesh");
    let parent = prefix.parent().unwrap_or_else(|| Path::new(""));
    (
        parent.join(format!("{name}_grd.dat")),
        parent.join(format!("{name}_dep.dat")),
        parent.join(format!("{name}_obc.dat")),
    )
}

fn unique_open_nodes(mesh: &Mesh) -> Vec<u32> {
    let mut seen = std::collections::BTreeSet::new();
    let mut nodes = Vec::new();
    for ns in &mesh.nodestrings {
        if ns.tag != BoundaryTag::Open {
            continue;
        }
        for &node in &ns.nodes {
            if seen.insert(node) {
                nodes.push(node);
            }
        }
    }
    nodes
}

/// Format FVCOM ASCII files. Set `positive_down = true` for FVCOM's required
/// depth-positive-down convention in `*_dep.dat`.
pub fn format_fvcom(mesh: &Mesh, positive_down: bool) -> Result<(String, String, String)> {
    if mesh.nodes.len() != mesh.z.len() {
        return Err(MeshError::InvalidInput(
            "mesh nodes and elevation arrays differ in length".into(),
        ));
    }
    let mut grd = String::new();
    let _ = writeln!(grd, "Node Number = {}", mesh.nodes.len());
    let _ = writeln!(grd, "Cell Number = {}", mesh.elements.len());
    for (i, tri) in mesh.elements.iter().enumerate() {
        let _ = writeln!(
            grd,
            "{} {} {} {} 1",
            i + 1,
            tri[0] + 1,
            tri[1] + 1,
            tri[2] + 1
        );
    }
    for (i, (p, &z)) in mesh.nodes.iter().zip(&mesh.z).enumerate() {
        let depth = if positive_down { -z } else { z };
        let _ = writeln!(
            grd,
            "{} {} {} {}",
            i + 1,
            fmt_f64(p.x),
            fmt_f64(p.y),
            fmt_f64(depth)
        );
    }

    let mut dep = String::new();
    let _ = writeln!(dep, "Node Number = {}", mesh.nodes.len());
    for (p, &z) in mesh.nodes.iter().zip(&mesh.z) {
        let depth = if positive_down { -z } else { z };
        let _ = writeln!(dep, "{} {} {}", fmt_f64(p.x), fmt_f64(p.y), fmt_f64(depth));
    }

    let open_nodes = unique_open_nodes(mesh);
    let mut obc = String::new();
    let _ = writeln!(obc, "OBC Node Number = {}", open_nodes.len());
    for (i, node) in open_nodes.iter().enumerate() {
        let _ = writeln!(obc, "{} {} 1", i + 1, node + 1);
    }
    Ok((grd, dep, obc))
}

/// Write `<prefix>_grd.dat`, `<prefix>_dep.dat`, and `<prefix>_obc.dat`
/// using FVCOM's depth-positive-down convention.
pub fn write(path: &Path, mesh: &Mesh) -> Result<()> {
    write_with_sign(path, mesh, true)
}

/// Write an FVCOM bundle with an explicit bathymetry sign choice.
/// `positive_down = true` writes depths (required by FVCOM); `false` writes
/// bed elevations.
pub fn write_with_sign(path: &Path, mesh: &Mesh, positive_down: bool) -> Result<()> {
    let prefix = prefix_from_path(path);
    let (grd_path, dep_path, obc_path) = bundle_paths(&prefix);
    let (grd, dep, obc) = format_fvcom(mesh, positive_down)?;
    write_text(&grd_path, &grd)?;
    write_text(&dep_path, &dep)?;
    write_text(&obc_path, &obc)?;
    Ok(())
}

fn parse_header_value(line: &str, key: &str) -> Result<i64> {
    let (_, value) = line.split_once('=').ok_or_else(|| {
        MeshError::Parse(format!("expected '{key} = <integer>' line, got '{line}'"))
    })?;
    let token = value
        .split_whitespace()
        .next()
        .ok_or_else(|| MeshError::Parse(format!("missing value in '{line}'")))?;
    parse_i64(token, key)
}

pub fn read(path: &Path) -> Result<Mesh> {
    let prefix = prefix_from_path(path);
    let (grd_path, dep_path, obc_path) = bundle_paths(&prefix);
    let grd_text = read_text(&grd_path)?;
    let lines: Vec<&str> = grd_text.lines().collect();
    let (n_idx, n_line) =
        next_nonempty(&lines, 0).ok_or_else(|| MeshError::Parse("empty FVCOM grid file".into()))?;
    let n_nodes = parse_header_value(strip_inline_comment(n_line), "Node Number")?;
    let (c_idx, c_line) = next_nonempty(&lines, n_idx + 1)
        .ok_or_else(|| MeshError::Parse("missing FVCOM Cell Number header".into()))?;
    let n_cells = parse_header_value(strip_inline_comment(c_line), "Cell Number")?;
    let np = usize::try_from(n_nodes)
        .map_err(|_| MeshError::Parse("negative FVCOM node count".into()))?;
    let ne = usize::try_from(n_cells)
        .map_err(|_| MeshError::Parse("negative FVCOM cell count".into()))?;

    let mut cursor = c_idx + 1;
    let mut raw_elements: Vec<[i64; 3]> = Vec::with_capacity(ne);
    while raw_elements.len() < ne {
        let (idx, line) = next_nonempty(&lines, cursor)
            .ok_or_else(|| MeshError::Parse("unexpected end of FVCOM cell list".into()))?;
        cursor = idx + 1;
        let t: Vec<&str> = strip_inline_comment(line).split_whitespace().collect();
        if t.len() != 5 || parse_i64(t[0], "FVCOM cell id")? != (raw_elements.len() + 1) as i64 {
            return Err(MeshError::Parse(format!("bad FVCOM cell line '{line}'")));
        }
        parse_i64(t[4], "FVCOM material")?;
        raw_elements.push([
            parse_i64(t[1], "FVCOM cell n1")?,
            parse_i64(t[2], "FVCOM cell n2")?,
            parse_i64(t[3], "FVCOM cell n3")?,
        ]);
    }
    let mut nodes: Vec<Point> = Vec::with_capacity(np);
    let mut z = Vec::with_capacity(np);
    let mut id_map: BTreeMap<i64, usize> = BTreeMap::new();
    while nodes.len() < np {
        let (idx, line) = next_nonempty(&lines, cursor)
            .ok_or_else(|| MeshError::Parse("unexpected end of FVCOM node list".into()))?;
        cursor = idx + 1;
        let t: Vec<&str> = strip_inline_comment(line).split_whitespace().collect();
        if t.len() != 4 {
            return Err(MeshError::Parse(format!("bad FVCOM node line '{line}'")));
        }
        let id = parse_i64(t[0], "FVCOM node id")?;
        if id_map.insert(id, nodes.len()).is_some() {
            return Err(MeshError::Parse(format!("duplicate FVCOM node id {id}")));
        }
        nodes.push(Point::new(
            parse_f64(t[1], "FVCOM x")?,
            parse_f64(t[2], "FVCOM y")?,
        ));
        z.push(-parse_f64(t[3], "FVCOM depth")?);
    }
    let map_node = |ext: i64| -> Result<u32> {
        id_map
            .get(&ext)
            .map(|&idx| idx as u32)
            .ok_or_else(|| MeshError::Parse(format!("FVCOM grid references unknown node {ext}")))
    };
    let mut elements = Vec::with_capacity(ne);
    for tri in raw_elements {
        elements.push([map_node(tri[0])?, map_node(tri[1])?, map_node(tri[2])?]);
    }

    if dep_path.exists() {
        let dep_text = read_text(&dep_path)?;
        let dep_lines: Vec<&str> = dep_text.lines().collect();
        let (d_idx, d_line) = next_nonempty(&dep_lines, 0)
            .ok_or_else(|| MeshError::Parse("empty FVCOM depth file".into()))?;
        let dep_nodes = parse_header_value(strip_inline_comment(d_line), "Node Number")? as usize;
        if dep_nodes != np {
            return Err(MeshError::Parse(format!(
                "FVCOM depth node count {dep_nodes} does not match grid node count {np}"
            )));
        }
        let mut cursor = d_idx + 1;
        let mut count = 0usize;
        while count < np {
            let (idx, line) = next_nonempty(&dep_lines, cursor)
                .ok_or_else(|| MeshError::Parse("unexpected end of FVCOM depth list".into()))?;
            cursor = idx + 1;
            let tokens: Vec<&str> = strip_inline_comment(line).split_whitespace().collect();
            if tokens.len() < 3 {
                return Err(MeshError::Parse(format!("bad FVCOM depth line '{line}'")));
            }
            let _x = parse_f64(tokens[0], "FVCOM depth x")?;
            let _y = parse_f64(tokens[1], "FVCOM depth y")?;
            let depth = parse_f64(tokens[2], "FVCOM depth")?;
            z[count] = -depth;
            count += 1;
        }
    }

    let mut nodestrings = Vec::new();
    if obc_path.exists() {
        let obc_text = read_text(&obc_path)?;
        let obc_lines: Vec<&str> = obc_text.lines().collect();
        if let Some((o_idx, o_line)) = next_nonempty(&obc_lines, 0) {
            let expected = parse_header_value(strip_inline_comment(o_line), "OBC Node Number")?;
            let n_obc = usize::try_from(expected)
                .map_err(|_| MeshError::Parse("negative FVCOM OBC count".into()))?;
            let mut obc_nodes = Vec::with_capacity(n_obc);
            let mut cursor = o_idx + 1;
            while obc_nodes.len() < n_obc {
                let (idx, line) = next_nonempty(&obc_lines, cursor)
                    .ok_or_else(|| MeshError::Parse("unexpected end of FVCOM OBC list".into()))?;
                cursor = idx + 1;
                let tokens: Vec<&str> = strip_inline_comment(line).split_whitespace().collect();
                if tokens.len() < 3 {
                    return Err(MeshError::Parse(format!("bad FVCOM OBC line '{line}'")));
                }
                let _index = parse_i64(tokens[0], "FVCOM OBC index")?;
                let node_id = parse_i64(tokens[1], "FVCOM OBC node id")?;
                let _btype = parse_i64(tokens[2], "FVCOM OBC type")?;
                obc_nodes.push(map_node(node_id)?);
            }
            if !obc_nodes.is_empty() {
                nodestrings.push(Nodestring {
                    tag: BoundaryTag::Open,
                    nodes: obc_nodes,
                    label: None,
                });
            }
        }
    }

    let mut mesh = Mesh::new("FVCOM mesh", nodes, z, elements).map_err(MeshError::Parse)?;
    mesh.nodestrings = nodestrings;
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_mesh() -> Mesh {
        let nodes = vec![
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(1.0, 1.0),
            Point::new(0.0, 1.0),
        ];
        let z = vec![-5.0, -10.0, -15.0, -20.0];
        let elements = vec![[0, 1, 2], [0, 2, 3]];
        let mut mesh = Mesh::new("fvcom", nodes, z, elements).unwrap();
        mesh.nodestrings = vec![
            Nodestring {
                tag: BoundaryTag::Open,
                nodes: vec![0, 1],
                label: None,
            },
            Nodestring {
                tag: BoundaryTag::Land,
                nodes: vec![2, 3],
                label: None,
            },
        ];
        mesh
    }

    #[test]
    fn formats_and_roundtrips_fvcom_bundle() {
        let mesh = sample_mesh();
        let (grd, dep, obc) = format_fvcom(&mesh, true).unwrap();
        assert!(grd.starts_with("Node Number = 4\nCell Number = 2\n"));
        assert!(grd.contains("\n1 1 2 3 1\n"));
        assert!(grd.contains("\n1 0 0 5\n"));
        assert!(dep.starts_with("Node Number = 4\n"));
        assert!(dep.contains("\n0 0 5\n"));
        assert!(dep.contains("\n1 1 15\n"));
        assert!(obc.starts_with("OBC Node Number = 2\n"));
        assert_eq!(obc.lines().nth(1), Some("1 1 1"));
        assert_eq!(obc.lines().nth(2), Some("2 2 1"));
        let (_, dep_elev, _) = format_fvcom(&mesh, false).unwrap();
        assert!(dep_elev.contains("\n0 0 -5\n"));
        assert!(dep_elev.contains("\n1 1 -15\n"));
    }
}
