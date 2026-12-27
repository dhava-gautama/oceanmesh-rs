//! Triangle `.node` / `.ele` exporter for unstructured SWAN workflows.
//!
//! The `.node` file carries one node attribute (bathymetry; depth positive
//! down by default) and one boundary marker (`1` open boundary, `2` land
//! boundary, `0` interior). The `.ele` file uses zero attributes.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::error::{MeshError, Result};
use crate::geometry::Point;
use crate::io::{
    fmt_f64, next_nonempty, parse_f64, parse_i64, read_text, strip_inline_comment, write_text,
};
use crate::mesh::{BoundaryTag, Mesh};

const OPEN_MARKER: i64 = 1;
const LAND_MARKER: i64 = 2;
const INTERIOR_MARKER: i64 = 0;

/// Derive the Triangle prefix from `case`, `case.node`, or `case.ele`.
pub fn prefix_from_path(path: &Path) -> PathBuf {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    for suffix in [".node", ".ele"] {
        if let Some(stem) = name.strip_suffix(suffix) {
            return path.with_file_name(stem);
        }
    }
    path.to_path_buf()
}

fn bundle_paths(prefix: &Path) -> (PathBuf, PathBuf) {
    let name = prefix
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mesh");
    let parent = prefix.parent().unwrap_or_else(|| Path::new(""));
    (
        parent.join(format!("{name}.node")),
        parent.join(format!("{name}.ele")),
    )
}

fn node_markers(mesh: &Mesh) -> Vec<i64> {
    let mut open_nodes = BTreeSet::new();
    let mut land_nodes = BTreeSet::new();
    for ns in &mesh.nodestrings {
        match ns.tag {
            BoundaryTag::Open => open_nodes.extend(ns.nodes.iter().copied()),
            BoundaryTag::Land => land_nodes.extend(ns.nodes.iter().copied()),
        }
    }
    (0..mesh.nodes.len())
        .map(|i| {
            let node = i as u32;
            if open_nodes.contains(&node) {
                OPEN_MARKER
            } else if land_nodes.contains(&node) {
                LAND_MARKER
            } else {
                INTERIOR_MARKER
            }
        })
        .collect()
}

/// Format Triangle `.node` and `.ele` text. `positive_down = true` writes
/// depths (`-z`) as the node attribute; `false` writes bed elevation (`z`).
pub fn format_triangle(mesh: &Mesh, positive_down: bool) -> Result<(String, String)> {
    if mesh.nodes.len() != mesh.z.len() {
        return Err(MeshError::InvalidInput(
            "mesh nodes and elevation arrays differ in length".into(),
        ));
    }
    let markers = node_markers(mesh);
    let mut node = String::new();
    let _ = writeln!(node, "{} 2 1 1", mesh.nodes.len());
    for (i, ((p, &z), &marker)) in mesh.nodes.iter().zip(&mesh.z).zip(&markers).enumerate() {
        let attr = if positive_down { -z } else { z };
        let _ = writeln!(
            node,
            "{} {} {} {} {}",
            i + 1,
            fmt_f64(p.x),
            fmt_f64(p.y),
            fmt_f64(attr),
            marker
        );
    }
    let mut ele = String::new();
    let _ = writeln!(ele, "{} 3 0", mesh.elements.len());
    for (i, tri) in mesh.elements.iter().enumerate() {
        let _ = writeln!(
            ele,
            "{} {} {} {}",
            i + 1,
            tri[0] + 1,
            tri[1] + 1,
            tri[2] + 1
        );
    }
    Ok((node, ele))
}

/// Write `<prefix>.node` and `<prefix>.ele` with depth-positive-down nodes.
pub fn write(path: &Path, mesh: &Mesh) -> Result<()> {
    write_with_sign(path, mesh, true)
}

/// Write `<prefix>.node` and `<prefix>.ele` with an explicit sign convention.
pub fn write_with_sign(path: &Path, mesh: &Mesh, positive_down: bool) -> Result<()> {
    let prefix = prefix_from_path(path);
    let (node_path, ele_path) = bundle_paths(&prefix);
    let (node, ele) = format_triangle(mesh, positive_down)?;
    write_text(&node_path, &node)?;
    write_text(&ele_path, &ele)?;
    Ok(())
}

/// Read Triangle `.node` / `.ele` bundle assuming the attribute is
/// depth-positive-down (the writer default).
pub fn read(path: &Path) -> Result<Mesh> {
    read_with_sign(path, true)
}

/// Read Triangle `.node` / `.ele` with an explicit node-attribute sign.
pub fn read_with_sign(path: &Path, positive_down: bool) -> Result<Mesh> {
    let prefix = prefix_from_path(path);
    let (node_path, ele_path) = bundle_paths(&prefix);
    let node_text = read_text(&node_path)?;
    let ele_text = read_text(&ele_path)?;
    let node_lines: Vec<&str> = node_text.lines().collect();
    let (hdr_idx, hdr) = next_nonempty(&node_lines, 0)
        .ok_or_else(|| MeshError::Parse("empty Triangle .node file".into()))?;
    let hdr_tokens: Vec<&str> = hdr.split_whitespace().collect();
    if hdr_tokens.len() < 4 {
        return Err(MeshError::Parse(
            "Triangle .node header must have 4 integers".into(),
        ));
    }
    let n_nodes = parse_i64(hdr_tokens[0], "Triangle node count")? as usize;
    let dim = parse_i64(hdr_tokens[1], "Triangle dimension")?;
    let attrs = parse_i64(hdr_tokens[2], "Triangle attribute count")? as usize;
    let markers = parse_i64(hdr_tokens[3], "Triangle marker count")? as usize;
    if dim != 2 {
        return Err(MeshError::Parse(format!(
            "only 2D Triangle .node files are supported, got dimension {dim}"
        )));
    }
    let mut nodes: Vec<Point> = Vec::with_capacity(n_nodes);
    let mut z: Vec<f64> = Vec::with_capacity(n_nodes);
    let mut markers_by_node: Vec<i64> = Vec::with_capacity(n_nodes);
    let mut id_map: BTreeMap<i64, usize> = BTreeMap::new();
    let mut cursor = hdr_idx + 1;
    while nodes.len() < n_nodes {
        let (idx, line) = next_nonempty(&node_lines, cursor)
            .ok_or_else(|| MeshError::Parse("unexpected end of Triangle node list".into()))?;
        cursor = idx + 1;
        let tokens: Vec<&str> = strip_inline_comment(line).split_whitespace().collect();
        if tokens.len() < 3 + attrs + markers {
            return Err(MeshError::Parse(format!("bad Triangle node line '{line}'")));
        }
        let id = parse_i64(tokens[0], "Triangle node id")?;
        let x = parse_f64(tokens[1], "Triangle node x")?;
        let y = parse_f64(tokens[2], "Triangle node y")?;
        let attr = if attrs > 0 {
            parse_f64(tokens[3], "Triangle node attribute")?
        } else {
            0.0
        };
        let marker = if markers > 0 {
            parse_i64(tokens[3 + attrs], "Triangle boundary marker")?
        } else {
            INTERIOR_MARKER
        };
        if id_map.insert(id, nodes.len()).is_some() {
            return Err(MeshError::Parse(format!("duplicate Triangle node id {id}")));
        }
        nodes.push(Point::new(x, y));
        z.push(if positive_down { -attr } else { attr });
        markers_by_node.push(marker);
    }

    let ele_lines: Vec<&str> = ele_text.lines().collect();
    let (eidx, ehdr) = next_nonempty(&ele_lines, 0)
        .ok_or_else(|| MeshError::Parse("empty Triangle .ele file".into()))?;
    let ehdr_tokens: Vec<&str> = ehdr.split_whitespace().collect();
    if ehdr_tokens.len() < 3 {
        return Err(MeshError::Parse(
            "Triangle .ele header must have 3 integers".into(),
        ));
    }
    let n_elems = parse_i64(ehdr_tokens[0], "Triangle element count")? as usize;
    let nodes_per_elem = parse_i64(ehdr_tokens[1], "Triangle nodes per element")?;
    let elem_attrs = parse_i64(ehdr_tokens[2], "Triangle element attribute count")? as usize;
    if nodes_per_elem != 3 {
        return Err(MeshError::Parse(format!(
            "only triangular .ele files are supported, got {nodes_per_elem} nodes per element"
        )));
    }
    let map_node = |ext: i64| -> Result<u32> {
        id_map
            .get(&ext)
            .map(|&idx| idx as u32)
            .ok_or_else(|| MeshError::Parse(format!("Triangle .ele references unknown node {ext}")))
    };
    let mut elements = Vec::with_capacity(n_elems);
    let mut cursor = eidx + 1;
    while elements.len() < n_elems {
        let (idx, line) = next_nonempty(&ele_lines, cursor)
            .ok_or_else(|| MeshError::Parse("unexpected end of Triangle element list".into()))?;
        cursor = idx + 1;
        let tokens: Vec<&str> = strip_inline_comment(line).split_whitespace().collect();
        if tokens.len() < 4 + elem_attrs {
            return Err(MeshError::Parse(format!(
                "bad Triangle element line '{line}'"
            )));
        }
        elements.push([
            map_node(parse_i64(tokens[1], "Triangle elem n1")?)?,
            map_node(parse_i64(tokens[2], "Triangle elem n2")?)?,
            map_node(parse_i64(tokens[3], "Triangle elem n3")?)?,
        ]);
    }

    let mut mesh = Mesh::new("Triangle mesh", nodes, z, elements).map_err(MeshError::Parse)?;
    let open_lines: Vec<Vec<Point>> = mesh
        .boundary_edges()
        .into_iter()
        .filter(|(a, b)| {
            markers_by_node[*a as usize] == OPEN_MARKER
                && markers_by_node[*b as usize] == OPEN_MARKER
        })
        .map(|(a, b)| vec![mesh.nodes[a as usize], mesh.nodes[b as usize]])
        .collect();
    mesh.assign_nodestrings_from_open_boundaries(&open_lines);
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Nodestring;

    fn sample_mesh() -> Mesh {
        let nodes = vec![
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(1.0, 1.0),
            Point::new(0.0, 1.0),
        ];
        let elements = vec![[0, 1, 2], [0, 2, 3]];
        let mut mesh = Mesh::new("tri", nodes, vec![-5.0, -10.0, -15.0, -20.0], elements).unwrap();
        mesh.nodestrings = vec![
            Nodestring {
                tag: BoundaryTag::Open,
                nodes: vec![0, 1],
                label: None,
            },
            Nodestring {
                tag: BoundaryTag::Land,
                nodes: vec![1, 2, 3],
                label: None,
            },
        ];
        mesh
    }

    #[test]
    fn triangle_format_contains_expected_attributes_and_markers() {
        let mesh = sample_mesh();
        let (node, ele) = format_triangle(&mesh, true).unwrap();
        assert!(node.starts_with("4 2 1 1\n"));
        assert!(node.contains("\n1 0 0 5 1\n"));
        assert!(node.contains("\n2 1 0 10 1\n"));
        assert!(node.contains("\n3 1 1 15 2\n"));
        assert!(ele.starts_with("2 3 0\n"));
        assert!(ele.contains("\n1 1 2 3\n"));
        let (elev_node, _) = format_triangle(&mesh, false).unwrap();
        assert!(elev_node.contains("\n1 0 0 -5 1\n"));
    }
}
