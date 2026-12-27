//! DHI MIKE 21 Flow Model FM `.mesh` ASCII reader and writer.
//!
//! Layout (deterministic, 1-based node/element IDs):
//!
//! ```text
//! [MESH]
//! version = 1.0
//! node_count = N
//! element_count = M
//! boundary_count = B
//!
//! [NODES]
//! id x y z
//!
//! [ELEMENTS]
//! id n1 n2 n3
//!
//! [BOUNDARIES]
//! boundary_id type_code n_nodes node_1 ... node_n
//! ```
//!
//! Boundary type codes follow the MIKE 21 convention: `1` = land boundary,
//! `2` = open boundary. Node `z` is bed elevation (positive up) by default;
//! passing `positive_down = true` writes depths instead.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use crate::error::{MeshError, Result};
use crate::geometry::Point;
use crate::io::{
    fmt_f64, label_marker, parse_f64, parse_i64, parse_label_marker, read_text,
    strip_inline_comment, write_text,
};
use crate::mesh::{BoundaryTag, Mesh, Nodestring};

pub const LAND_BOUNDARY_TYPE: u8 = 1;
pub const OPEN_BOUNDARY_TYPE: u8 = 2;

/// Format MIKE 21 `.mesh` ASCII. `positive_down = false` writes bed elevation
/// (standard MIKE mesh z coordinate); `true` writes positive-down depths.
pub fn format_mike21(mesh: &Mesh, positive_down: bool) -> Result<String> {
    if mesh.nodes.len() != mesh.z.len() {
        return Err(MeshError::InvalidInput(
            "mesh nodes and elevation arrays differ in length".into(),
        ));
    }
    let boundaries: Vec<&Nodestring> = mesh
        .nodestrings
        .iter()
        .filter(|ns| ns.nodes.len() >= 2)
        .collect();
    let mut out = String::new();
    let _ = writeln!(out, "[MESH]");
    let _ = writeln!(out, "version = 1.0");
    let _ = writeln!(out, "node_count = {}", mesh.nodes.len());
    let _ = writeln!(out, "element_count = {}", mesh.elements.len());
    let _ = writeln!(out, "boundary_count = {}", boundaries.len());
    let _ = writeln!(out);
    let _ = writeln!(out, "[NODES]");
    for (i, (p, &z)) in mesh.nodes.iter().zip(&mesh.z).enumerate() {
        let zv = if positive_down { -z } else { z };
        let _ = writeln!(
            out,
            "{} {} {} {}",
            i + 1,
            fmt_f64(p.x),
            fmt_f64(p.y),
            fmt_f64(zv)
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "[ELEMENTS]");
    for (i, tri) in mesh.elements.iter().enumerate() {
        let _ = writeln!(
            out,
            "{} {} {} {}",
            i + 1,
            tri[0] + 1,
            tri[1] + 1,
            tri[2] + 1
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "[BOUNDARIES]");
    for (i, ns) in boundaries.iter().enumerate() {
        let code = match ns.tag {
            BoundaryTag::Open => OPEN_BOUNDARY_TYPE,
            BoundaryTag::Land => LAND_BOUNDARY_TYPE,
        };
        let _ = write!(out, "{} {} {}", i + 1, code, ns.nodes.len());
        for &node in &ns.nodes {
            let _ = write!(out, " {}", node + 1);
        }
        if let Some(label) = &ns.label {
            let _ = write!(out, " # {}", label_marker(i, label));
        }
        out.push('\n');
    }
    Ok(out)
}

/// Write MIKE 21 `.mesh` with bed elevation (positive up) nodes.
pub fn write(path: &Path, mesh: &Mesh) -> Result<()> {
    write_with_sign(path, mesh, false)
}

/// Write MIKE 21 `.mesh` with an explicit sign convention:
/// `positive_down = false` writes elevation, `true` writes depth.
pub fn write_with_sign(path: &Path, mesh: &Mesh, positive_down: bool) -> Result<()> {
    let content = format_mike21(mesh, positive_down)?;
    write_text(path, &content)
}

fn parse_count_map(line: &str) -> Option<(&str, &str)> {
    line.split_once('=').map(|(k, v)| (k.trim(), v.trim()))
}

pub fn read(path: &Path) -> Result<Mesh> {
    let text = read_text(path)?;
    let lines: Vec<&str> = text.lines().collect();
    let mut section = String::new();
    let mut expected_nodes: Option<usize> = None;
    let mut expected_elements: Option<usize> = None;
    let mut expected_boundaries: Option<usize> = None;
    let mut nodes: Vec<Point> = Vec::new();
    let mut z: Vec<f64> = Vec::new();
    let mut id_map: BTreeMap<i64, usize> = BTreeMap::new();
    let mut raw_elements: Vec<[i64; 3]> = Vec::new();
    let mut raw_boundaries: Vec<(BoundaryTag, Vec<i64>)> = Vec::new();
    let mut label_map: BTreeMap<usize, String> = BTreeMap::new();

    for raw_line in &lines {
        if let Some((idx, label)) = parse_label_marker(raw_line) {
            label_map.insert(idx, label);
        }
        let line = strip_inline_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_ascii_uppercase();
            continue;
        }
        match section.as_str() {
            "MESH" => {
                if let Some((key, value)) = parse_count_map(line) {
                    match key.to_ascii_lowercase().as_str() {
                        "node_count" => {
                            expected_nodes = Some(parse_i64(value, "MIKE node_count")? as usize)
                        }
                        "element_count" => {
                            expected_elements =
                                Some(parse_i64(value, "MIKE element_count")? as usize)
                        }
                        "boundary_count" => {
                            expected_boundaries =
                                Some(parse_i64(value, "MIKE boundary_count")? as usize)
                        }
                        _ => {}
                    }
                }
            }
            "NODES" => {
                let tokens: Vec<&str> = line.split_whitespace().collect();
                if tokens.len() < 4 {
                    return Err(MeshError::Parse(format!("bad MIKE 21 node line '{line}'")));
                }
                let id = parse_i64(tokens[0], "MIKE node id")?;
                let x = parse_f64(tokens[1], "MIKE node x")?;
                let y = parse_f64(tokens[2], "MIKE node y")?;
                let zv = parse_f64(tokens[3], "MIKE node z")?;
                if id_map.insert(id, nodes.len()).is_some() {
                    return Err(MeshError::Parse(format!("duplicate MIKE node id {id}")));
                }
                nodes.push(Point::new(x, y));
                z.push(zv);
            }
            "ELEMENTS" => {
                let tokens: Vec<&str> = line.split_whitespace().collect();
                if tokens.len() < 4 {
                    return Err(MeshError::Parse(format!(
                        "bad MIKE 21 element line '{line}'"
                    )));
                }
                raw_elements.push([
                    parse_i64(tokens[1], "MIKE element n1")?,
                    parse_i64(tokens[2], "MIKE element n2")?,
                    parse_i64(tokens[3], "MIKE element n3")?,
                ]);
            }
            "BOUNDARIES" => {
                let tokens: Vec<&str> = line.split_whitespace().collect();
                if tokens.len() < 4 {
                    return Err(MeshError::Parse(format!(
                        "bad MIKE 21 boundary line '{line}'"
                    )));
                }
                let code = parse_i64(tokens[1], "MIKE boundary type")?;
                let tag = match code {
                    c if c == OPEN_BOUNDARY_TYPE as i64 => BoundaryTag::Open,
                    c if c == LAND_BOUNDARY_TYPE as i64 => BoundaryTag::Land,
                    _ => {
                        return Err(MeshError::Parse(format!(
                            "unsupported MIKE boundary type code {code}"
                        )))
                    }
                };
                let count = parse_i64(tokens[2], "MIKE boundary node count")?;
                let n = usize::try_from(count)
                    .map_err(|_| MeshError::Parse("negative MIKE boundary count".into()))?;
                if tokens.len() < 3 + n {
                    return Err(MeshError::Parse(format!(
                        "MIKE boundary line '{line}' lists fewer nodes than declared"
                    )));
                }
                let mut ids = Vec::with_capacity(n);
                for token in &tokens[3..3 + n] {
                    ids.push(parse_i64(token, "MIKE boundary node id")?);
                }
                raw_boundaries.push((tag, ids));
            }
            _ => {}
        }
    }
    if let Some(n) = expected_nodes {
        if n != nodes.len() {
            return Err(MeshError::Parse(format!(
                "MIKE node_count {n} does not match {} parsed nodes",
                nodes.len()
            )));
        }
    }
    if let Some(n) = expected_elements {
        if n != raw_elements.len() {
            return Err(MeshError::Parse(format!(
                "MIKE element_count {n} does not match {} parsed elements",
                raw_elements.len()
            )));
        }
    }
    if let Some(n) = expected_boundaries {
        if n != raw_boundaries.len() {
            return Err(MeshError::Parse(format!(
                "MIKE boundary_count {n} does not match {} parsed boundaries",
                raw_boundaries.len()
            )));
        }
    }
    let map_node = |ext: i64| -> Result<u32> {
        id_map
            .get(&ext)
            .map(|&idx| idx as u32)
            .ok_or_else(|| MeshError::Parse(format!("MIKE 21 file references unknown node {ext}")))
    };
    let mut elements = Vec::with_capacity(raw_elements.len());
    for tri in raw_elements {
        elements.push([map_node(tri[0])?, map_node(tri[1])?, map_node(tri[2])?]);
    }
    let mut nodestrings = Vec::with_capacity(raw_boundaries.len());
    for (bi, (tag, ids)) in raw_boundaries.into_iter().enumerate() {
        let mut ns = Vec::with_capacity(ids.len());
        for id in ids {
            ns.push(map_node(id)?);
        }
        nodestrings.push(Nodestring {
            tag,
            nodes: ns,
            label: label_map.get(&bi).cloned(),
        });
    }
    let mut mesh = Mesh::new("MIKE 21 mesh", nodes, z, elements).map_err(MeshError::Parse)?;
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
        let elements = vec![[0, 1, 2], [0, 2, 3]];
        let mut mesh = Mesh::new("mike", nodes, vec![-5.0, -10.0, -15.0, -20.0], elements).unwrap();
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
    fn mike21_format_contains_expected_sections_and_type_codes() {
        let mesh = sample_mesh();
        let text = format_mike21(&mesh, false).unwrap();
        assert!(text.contains(
            "[MESH]\nversion = 1.0\nnode_count = 4\nelement_count = 2\nboundary_count = 2\n"
        ));
        assert!(text.contains("[NODES]\n1 0 0 -5\n"));
        assert!(text.contains("[ELEMENTS]\n1 1 2 3\n"));
        assert!(text.contains("[BOUNDARIES]\n1 2 2 1 2\n2 1 3 2 3 4\n"));
        let depth_text = format_mike21(&mesh, true).unwrap();
        assert!(depth_text.contains("\n1 0 0 5\n"));
        assert!(depth_text.contains("\n4 0 1 20\n"));
    }
}
