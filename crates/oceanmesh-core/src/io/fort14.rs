//! ADCIRC `fort.14` reader and writer.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use crate::error::{MeshError, Result};
use crate::geometry::Point;
use crate::io::{
    attach_nodestring_labels, depth_from_elevation, elevation_from_depth, fmt_f64, label_marker,
    land_ibtype, next_nonempty, parse_boundary_tokens, parse_f64, parse_i64, parse_label_marker,
    parse_tokens, read_text, strip_comment, write_text,
};
use crate::mesh::{BoundaryTag, Mesh, Nodestring};

pub fn read(path: &Path) -> Result<Mesh> {
    let text = read_text(path)?;
    parse(&text)
}

pub fn parse(text: &str) -> Result<Mesh> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Err(MeshError::Parse("empty fort.14 file".into()));
    }
    let title = lines[0].trim_end().to_string();
    let (counts_idx, counts_line) = next_nonempty(&lines, 1)
        .ok_or_else(|| MeshError::Parse("missing 'NE NP' header in fort.14".into()))?;
    let counts = parse_tokens(counts_line, "fort.14 header")?;
    if counts.len() < 2 {
        return Err(MeshError::Parse(
            "fort.14 header must contain NE and NP".into(),
        ));
    }
    let ne = usize::try_from(counts[0])
        .map_err(|_| MeshError::Parse("negative element count".into()))?;
    let np =
        usize::try_from(counts[1]).map_err(|_| MeshError::Parse("negative node count".into()))?;

    let mut cursor = counts_idx + 1;
    let mut nodes: Vec<Point> = Vec::with_capacity(np);
    let mut z: Vec<f64> = Vec::with_capacity(np);
    let mut id_map: BTreeMap<i64, usize> = BTreeMap::new();
    while nodes.len() < np {
        let (idx, line) = next_nonempty(&lines, cursor).ok_or_else(|| {
            MeshError::Parse("unexpected end of fort.14 while reading nodes".into())
        })?;
        cursor = idx + 1;
        let tokens: Vec<&str> = strip_comment(line).split_whitespace().collect();
        if tokens.len() < 4 {
            return Err(MeshError::Parse(format!(
                "fort.14 node line '{}' has fewer than 4 columns",
                line.trim()
            )));
        }
        let id = parse_i64(tokens[0], "fort.14 node id")?;
        let x = parse_f64(tokens[1], "fort.14 node x")?;
        let y = parse_f64(tokens[2], "fort.14 node y")?;
        let depth = parse_f64(tokens[3], "fort.14 node depth")?;
        if id_map.insert(id, nodes.len()).is_some() {
            return Err(MeshError::Parse(format!("duplicate fort.14 node id {id}")));
        }
        nodes.push(Point::new(x, y));
        z.push(elevation_from_depth(depth));
    }

    let mut elements: Vec<[u32; 3]> = Vec::with_capacity(ne);
    while elements.len() < ne {
        let (idx, line) = next_nonempty(&lines, cursor).ok_or_else(|| {
            MeshError::Parse("unexpected end of fort.14 while reading elements".into())
        })?;
        cursor = idx + 1;
        let tokens: Vec<&str> = strip_comment(line).split_whitespace().collect();
        if tokens.len() < 4 {
            return Err(MeshError::Parse(format!(
                "fort.14 element line '{}' is too short",
                line.trim()
            )));
        }
        let (start, nv) = if tokens.len() >= 5 {
            (2usize, parse_i64(tokens[1], "fort.14 element node count")?)
        } else {
            (1usize, 3)
        };
        if nv != 3 || tokens.len() < start + 3 {
            return Err(MeshError::Parse(
                "only three-node triangular elements are supported by fort.14 reader".into(),
            ));
        }
        let mut tri = [0u32; 3];
        for (k, slot) in tri.iter_mut().enumerate() {
            let ext = parse_i64(tokens[start + k], "fort.14 element node id")?;
            let internal = id_map.get(&ext).ok_or_else(|| {
                MeshError::Parse(format!("fort.14 element references unknown node {ext}"))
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
            boundary_tokens.push(parse_i64(tok, "fort.14 boundary section")?);
        }
    }
    let mut nodestrings = parse_boundary_tokens(&boundary_tokens, np)?;
    attach_nodestring_labels(&mut nodestrings, &labels);
    let mut mesh = Mesh::new(title, nodes, z, elements).map_err(MeshError::Parse)?;
    mesh.nodestrings = nodestrings;
    Ok(mesh)
}

pub fn write(path: &Path, mesh: &Mesh) -> Result<()> {
    let content = format_fort14(mesh)?;
    write_text(path, &content)
}

pub fn format_fort14(mesh: &Mesh) -> Result<String> {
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
            "{} 3 {} {} {}",
            i + 1,
            tri[0] + 1,
            tri[1] + 1,
            tri[2] + 1
        );
    }
    let open: Vec<&Nodestring> = mesh
        .nodestrings
        .iter()
        .filter(|ns| ns.tag == BoundaryTag::Open && ns.nodes.len() >= 2)
        .collect();
    let land: Vec<&Nodestring> = mesh
        .nodestrings
        .iter()
        .filter(|ns| ns.tag == BoundaryTag::Land && ns.nodes.len() >= 2)
        .collect();
    let open_total: usize = open.iter().map(|ns| ns.nodes.len()).sum();
    let land_total: usize = land.iter().map(|ns| ns.nodes.len()).sum();

    let _ = writeln!(out, "{} = Number of open boundaries", open.len());
    let _ = writeln!(out, "{} = Total number of open boundary nodes", open_total);
    let mut ns_index = 0usize;
    for (i, ns) in open.iter().enumerate() {
        if let Some(label) = &ns.label {
            let _ = writeln!(
                out,
                "{} = Number of nodes for open boundary {} {}",
                ns.nodes.len(),
                i + 1,
                label_marker(ns_index, label)
            );
        } else {
            let _ = writeln!(
                out,
                "{} = Number of nodes for open boundary {}",
                ns.nodes.len(),
                i + 1
            );
        }
        ns_index += 1;
        for &node in &ns.nodes {
            let _ = writeln!(out, "{}", node + 1);
        }
    }
    let _ = writeln!(out, "{} = Number of land boundaries", land.len());
    let _ = writeln!(out, "{} = Total number of land boundary nodes", land_total);
    for (i, ns) in land.iter().enumerate() {
        let ibtype = land_ibtype(mesh, ns);
        if let Some(label) = &ns.label {
            let _ = writeln!(
                out,
                "{} {} = Number of nodes for land boundary {} {}",
                ns.nodes.len(),
                ibtype,
                i + 1,
                label_marker(ns_index, label)
            );
        } else {
            let _ = writeln!(
                out,
                "{} {} = Number of nodes for land boundary {}",
                ns.nodes.len(),
                ibtype,
                i + 1
            );
        }
        ns_index += 1;
        for &node in &ns.nodes {
            let _ = writeln!(out, "{}", node + 1);
        }
    }
    Ok(out)
}
