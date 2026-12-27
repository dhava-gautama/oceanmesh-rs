//! SCHISM `.gr3` reader and writer with nodestring boundary tagging.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use crate::error::{MeshError, Result};
use crate::geometry::Point;
use crate::io::{
    attach_nodestring_labels, depth_from_elevation, elevation_from_depth, fmt_f64, label_marker,
    next_nonempty, parse_boundary_tokens, parse_f64, parse_i64, parse_label_marker, parse_tokens,
    read_text, strip_comment, write_text,
};
use crate::mesh::{BoundaryTag, Mesh, Nodestring};

pub fn read(path: &Path) -> Result<Mesh> {
    let text = read_text(path)?;
    parse(&text)
}

pub fn parse(text: &str) -> Result<Mesh> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Err(MeshError::Parse("empty .gr3 file".into()));
    }
    let title = lines[0].trim_end().to_string();
    let (counts_idx, counts_line) = next_nonempty(&lines, 1)
        .ok_or_else(|| MeshError::Parse("missing 'NE NP' header in .gr3".into()))?;
    let counts = parse_tokens(counts_line, ".gr3 header")?;
    if counts.len() < 2 {
        return Err(MeshError::Parse(
            ".gr3 header must contain NE and NP".into(),
        ));
    }
    let ne = usize::try_from(counts[0])
        .map_err(|_| MeshError::Parse("negative element count".into()))?;
    let np =
        usize::try_from(counts[1]).map_err(|_| MeshError::Parse("negative node count".into()))?;

    let mut cursor = counts_idx + 1;
    let mut nodes = Vec::with_capacity(np);
    let mut z = Vec::with_capacity(np);
    let mut id_map: BTreeMap<i64, usize> = BTreeMap::new();
    while nodes.len() < np {
        let (idx, line) = next_nonempty(&lines, cursor)
            .ok_or_else(|| MeshError::Parse("unexpected end of .gr3 while reading nodes".into()))?;
        cursor = idx + 1;
        let tokens: Vec<&str> = strip_comment(line).split_whitespace().collect();
        if tokens.len() < 4 {
            return Err(MeshError::Parse(format!(
                ".gr3 node line '{}' has fewer than 4 columns",
                line.trim()
            )));
        }
        let id = parse_i64(tokens[0], ".gr3 node id")?;
        let x = parse_f64(tokens[1], ".gr3 node x")?;
        let y = parse_f64(tokens[2], ".gr3 node y")?;
        let depth = parse_f64(tokens[3], ".gr3 node depth")?;
        if id_map.insert(id, nodes.len()).is_some() {
            return Err(MeshError::Parse(format!("duplicate .gr3 node id {id}")));
        }
        nodes.push(Point::new(x, y));
        z.push(elevation_from_depth(depth));
    }

    let mut elements = Vec::with_capacity(ne);
    while elements.len() < ne {
        let (idx, line) = next_nonempty(&lines, cursor).ok_or_else(|| {
            MeshError::Parse("unexpected end of .gr3 while reading elements".into())
        })?;
        cursor = idx + 1;
        let tokens: Vec<&str> = strip_comment(line).split_whitespace().collect();
        if tokens.len() < 4 {
            return Err(MeshError::Parse(format!(
                ".gr3 element line '{}' is too short",
                line.trim()
            )));
        }
        let start = if tokens.len() >= 5
            && parse_i64(tokens[1], ".gr3 element node count").unwrap_or(3) == 3
        {
            2usize
        } else {
            1usize
        };
        if tokens.len() < start + 3 {
            return Err(MeshError::Parse(format!(
                ".gr3 element line '{}' does not contain 3 node ids",
                line.trim()
            )));
        }
        let mut tri = [0u32; 3];
        for (k, slot) in tri.iter_mut().enumerate() {
            let ext = parse_i64(tokens[start + k], ".gr3 element node id")?;
            let internal = id_map.get(&ext).ok_or_else(|| {
                MeshError::Parse(format!(".gr3 element references unknown node {ext}"))
            })?;
            *slot = *internal as u32;
        }
        elements.push(tri);
    }

    let mut boundary_tokens: Vec<i64> = Vec::new();
    let mut labels = BTreeMap::new();
    for line in &lines[cursor..] {
        if let Some((idx, label)) = parse_label_marker(line) {
            labels.insert(idx, label);
        }
        let cleaned = strip_comment(line);
        if cleaned.is_empty() {
            continue;
        }
        for tok in cleaned.split_whitespace() {
            boundary_tokens.push(parse_i64(tok, ".gr3 boundary section")?);
        }
    }
    let mut nodestrings = parse_boundary_tokens(&boundary_tokens, np)?;
    attach_nodestring_labels(&mut nodestrings, &labels);
    let mut mesh = Mesh::new(title, nodes, z, elements).map_err(MeshError::Parse)?;
    mesh.nodestrings = nodestrings;
    Ok(mesh)
}

pub fn write(path: &Path, mesh: &Mesh) -> Result<()> {
    let content = format_gr3(mesh)?;
    write_text(path, &content)
}

pub fn format_gr3(mesh: &Mesh) -> Result<String> {
    if mesh.nodes.len() != mesh.z.len() {
        return Err(MeshError::InvalidInput(
            "mesh nodes and elevation arrays differ in length".into(),
        ));
    }
    let mut out = String::new();
    let _ = writeln!(out, "{}", mesh.title);
    let _ = writeln!(out, "{} {}", mesh.elements.len(), mesh.nodes.len());
    for (i, (p, &zv)) in mesh.nodes.iter().zip(&mesh.z).enumerate() {
        let depth = depth_from_elevation(zv);
        let _ = writeln!(
            out,
            "{} {} {} {}",
            i + 1,
            fmt_f64(p.x),
            fmt_f64(p.y),
            fmt_f64(depth)
        );
    }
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
    let valid: Vec<&Nodestring> = mesh
        .nodestrings
        .iter()
        .filter(|ns| ns.nodes.len() >= 2)
        .collect();
    let _ = writeln!(out, "{}", valid.len());
    for (ns_index, ns) in valid.iter().enumerate() {
        let _ = write!(out, "{}", ns.nodes.len());
        for (k, &node) in ns.nodes.iter().enumerate() {
            let id = node as i64 + 1;
            if k == 0 && ns.tag == BoundaryTag::Open {
                let _ = write!(out, " {}", -id);
            } else {
                let _ = write!(out, " {}", id);
            }
        }
        if let Some(label) = &ns.label {
            let _ = write!(out, " # {}", label_marker(ns_index, label));
        }
        out.push('\n');
    }
    Ok(out)
}
