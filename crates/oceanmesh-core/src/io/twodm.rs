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
    let mut raw_nodestrings: Vec<(BoundaryTag, Vec<i64>, Option<String>)> = Vec::new();
    let mut pending_ns: Vec<i64> = Vec::new();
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
                for (position, tok) in tokens[1..].iter().enumerate() {
                    let id = parse_i64(tok, ".2dm nodestring node")?;
                    match id.cmp(&0) {
                        std::cmp::Ordering::Greater => pending_ns.push(id),
                        std::cmp::Ordering::Less => {
                            pending_ns.push(-id);
                            if pending_ns.len() < 2 {
                                return Err(MeshError::Parse(".2dm nodestring too short".into()));
                            }
                            let suffix = &tokens[position + 2..];
                            let tag = if suffix.first() == Some(&"2") {
                                BoundaryTag::Open
                            } else {
                                BoundaryTag::Land
                            };
                            let label = suffix
                                .first()
                                .filter(|&&name| name != "1" && name != "2")
                                .map(|name| name.trim_matches('"').to_string());
                            raw_nodestrings.push((tag, std::mem::take(&mut pending_ns), label));
                            break;
                        }
                        std::cmp::Ordering::Equal => {
                            return Err(MeshError::Parse("zero .2dm node ID".into()));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if !saw_header {
        return Err(MeshError::Parse(
            "missing MESH2D header in .2dm file".into(),
        ));
    }
    if !pending_ns.is_empty() {
        return Err(MeshError::Parse("unterminated .2dm nodestring".into()));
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
    for (tag, ids, label) in raw_nodestrings {
        let mut ns_nodes = Vec::with_capacity(ids.len());
        for raw in ids {
            ns_nodes.push(map_node(raw.unsigned_abs() as i64)?);
        }
        nodestrings.push(Nodestring {
            tag,
            nodes: ns_nodes,
            label,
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
    for ns in valid {
        let _ = write!(out, "NS");
        for (k, &node) in ns.nodes.iter().enumerate() {
            let id = node as i64 + 1;
            if k + 1 == ns.nodes.len() {
                let _ = write!(out, " {}", -id);
            } else {
                let _ = write!(out, " {}", id);
            }
        }
        let _ = write!(out, " {}", if ns.tag == BoundaryTag::Open { 2 } else { 1 });
        out.push('\n');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapped_nodestring_and_optional_id_parse() {
        let text = "MESH2D\nE3T 1 1 2 3 1\nE3T 2 1 3 4 1\nND 1 0 0 -1\nND 2 1 0 -1\nND 3 1 1 -1\nND 4 0 1 -1\nNS 1 2\nNS 3 -4 2\n";
        let mesh = parse(text).unwrap();
        assert_eq!(mesh.nodestrings.len(), 1);
        assert_eq!(mesh.nodestrings[0].tag, BoundaryTag::Open);
        assert_eq!(mesh.nodestrings[0].nodes, vec![0, 1, 2, 3]);
    }
}
