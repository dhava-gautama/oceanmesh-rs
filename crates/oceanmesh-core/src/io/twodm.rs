//! SMS `.2dm` (MESH2D) reader and writer.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use crate::error::{MeshError, Result};
use crate::geometry::Point;
use crate::io::{fmt_f64, parse_f64, parse_i64, read_text, strip_comment, write_text};
use crate::mesh::{BoundaryTag, Mesh, Nodestring};

pub fn read(path: &Path) -> Result<Mesh> {
    let text = read_text(path)?;
    parse(&text)
}

pub fn parse(text: &str) -> Result<Mesh> {
    let mut saw_header = false;
    let mut nodes: Vec<Point> = Vec::new();
    let mut z: Vec<f64> = Vec::new();
    let mut id_map: BTreeMap<i64, usize> = BTreeMap::new();
    let mut raw_elements: Vec<[i64; 3]> = Vec::new();
    let mut raw_nodestrings: Vec<(BoundaryTag, Vec<i64>)> = Vec::new();
    let mut title = "SMS 2DM mesh".to_string();

    for raw_line in text.lines() {
        let line = strip_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let key = tokens[0].to_ascii_uppercase();
        match key.as_str() {
            "MESH2D" => {
                saw_header = true;
            }
            "TITLE" => {
                if tokens.len() > 1 {
                    title = tokens[1..].join(" ");
                }
            }
            "ND" => {
                if tokens.len() < 5 {
                    return Err(MeshError::Parse(format!(
                        ".2dm ND line '{}' has fewer than 5 columns",
                        line
                    )));
                }
                let id = parse_i64(tokens[1], ".2dm node id")?;
                let x = parse_f64(tokens[2], ".2dm node x")?;
                let y = parse_f64(tokens[3], ".2dm node y")?;
                let zv = parse_f64(tokens[4], ".2dm node z")?;
                if id_map.insert(id, nodes.len()).is_some() {
                    return Err(MeshError::Parse(format!("duplicate .2dm node id {id}")));
                }
                nodes.push(Point::new(x, y));
                z.push(zv);
            }
            "E3T" => {
                if tokens.len() < 5 {
                    return Err(MeshError::Parse(format!(
                        ".2dm E3T line '{}' has fewer than 5 columns",
                        line
                    )));
                }
                raw_elements.push([
                    parse_i64(tokens[2], ".2dm element n1")?,
                    parse_i64(tokens[3], ".2dm element n2")?,
                    parse_i64(tokens[4], ".2dm element n3")?,
                ]);
            }
            "E4Q" | "E6T" | "E8Q" | "E9Q" => {
                return Err(MeshError::Parse(format!(
                    "unsupported non-triangular .2dm element type '{key}'"
                )));
            }
            "NS" => {
                if tokens.len() < 4 {
                    return Err(MeshError::Parse(format!(
                        ".2dm NS line '{}' is too short",
                        line
                    )));
                }
                let npts = parse_i64(tokens[2], ".2dm nodestring count")?;
                if npts <= 0 {
                    continue;
                }
                let n = npts as usize;
                if tokens.len() < 3 + n {
                    return Err(MeshError::Parse(format!(
                        ".2dm NS line '{}' declares {n} nodes but lists fewer",
                        line
                    )));
                }
                let mut ids = Vec::with_capacity(n);
                for tok in &tokens[3..3 + n] {
                    ids.push(parse_i64(tok, ".2dm nodestring node")?);
                }
                let tag = if ids[0] < 0 {
                    BoundaryTag::Open
                } else {
                    BoundaryTag::Land
                };
                raw_nodestrings.push((tag, ids));
            }
            _ => {}
        }
    }
    if !saw_header {
        return Err(MeshError::Parse(
            "missing MESH2D header in .2dm file".into(),
        ));
    }
    let map_node = |ext: i64| -> Result<u32> {
        id_map
            .get(&ext)
            .map(|&idx| idx as u32)
            .ok_or_else(|| MeshError::Parse(format!(".2dm references unknown node {ext}")))
    };
    let mut elements = Vec::with_capacity(raw_elements.len());
    for tri in raw_elements {
        elements.push([map_node(tri[0])?, map_node(tri[1])?, map_node(tri[2])?]);
    }
    let mut nodestrings = Vec::with_capacity(raw_nodestrings.len());
    for (tag, ids) in raw_nodestrings {
        let mut ns_nodes = Vec::with_capacity(ids.len());
        for raw in ids {
            ns_nodes.push(map_node(raw.unsigned_abs() as i64)?);
        }
        nodestrings.push(Nodestring {
            tag,
            nodes: ns_nodes,
            label: None,
        });
    }
    let mut mesh = Mesh::new(title, nodes, z, elements).map_err(MeshError::Parse)?;
    mesh.nodestrings = nodestrings;
    Ok(mesh)
}

pub fn write(path: &Path, mesh: &Mesh) -> Result<()> {
    let content = format_2dm(mesh)?;
    write_text(path, &content)
}

pub fn format_2dm(mesh: &Mesh) -> Result<String> {
    if mesh.nodes.len() != mesh.z.len() {
        return Err(MeshError::InvalidInput(
            "mesh nodes and elevation arrays differ in length".into(),
        ));
    }
    let mut out = String::new();
    let _ = writeln!(out, "MESH2D");
    let _ = writeln!(out, "TITLE {}", mesh.title);
    for (i, tri) in mesh.elements.iter().enumerate() {
        let _ = writeln!(
            out,
            "E3T {} {} {} {} 1",
            i + 1,
            tri[0] + 1,
            tri[1] + 1,
            tri[2] + 1
        );
    }
    for (i, (p, &zv)) in mesh.nodes.iter().zip(&mesh.z).enumerate() {
        let _ = writeln!(
            out,
            "ND {} {} {} {}",
            i + 1,
            fmt_f64(p.x),
            fmt_f64(p.y),
            fmt_f64(zv)
        );
    }
    let valid: Vec<&Nodestring> = mesh
        .nodestrings
        .iter()
        .filter(|ns| ns.nodes.len() >= 2)
        .collect();
    for (i, ns) in valid.iter().enumerate() {
        let _ = write!(out, "NS {} {}", i + 1, ns.nodes.len());
        for (k, &node) in ns.nodes.iter().enumerate() {
            let id = node as i64 + 1;
            if k == 0 && ns.tag == BoundaryTag::Open {
                let _ = write!(out, " {}", -id);
            } else {
                let _ = write!(out, " {}", id);
            }
        }
        out.push('\n');
    }
    Ok(out)
}
