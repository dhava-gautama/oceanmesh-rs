//! DHI MIKE 21 FM ASCII `.mesh` reader and writer.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use crate::error::{MeshError, Result};
use crate::geometry::Point;
use crate::io::{fmt_f64, parse_f64, parse_i64, read_text, write_text};
use crate::mesh::{BoundaryTag, Mesh, Nodestring};

pub const LAND_BOUNDARY_TYPE: u8 = 1;
pub const OPEN_BOUNDARY_TYPE: u8 = 2;

pub fn format_mike21(mesh: &Mesh, positive_down: bool) -> Result<String> {
    format_with_projection(mesh, positive_down, "NON-UTM")
}

/// Projection must be a DHI projection string matching the supplied coordinates.
pub fn format_with_projection(
    mesh: &Mesh,
    positive_down: bool,
    projection: &str,
) -> Result<String> {
    if mesh.nodes.len() != mesh.z.len() || projection.trim().is_empty() || projection.contains('\n')
    {
        return Err(MeshError::InvalidInput(
            "invalid MIKE mesh nodes or projection".into(),
        ));
    }
    let mut codes = vec![0u32; mesh.nodes.len()];
    for ns in mesh
        .nodestrings
        .iter()
        .filter(|ns| ns.tag == BoundaryTag::Land)
    {
        for &node in &ns.nodes {
            codes[node as usize] = 1;
        }
    }
    let mut open_code = 2u32;
    for ns in mesh
        .nodestrings
        .iter()
        .filter(|ns| ns.tag == BoundaryTag::Open)
    {
        for &node in &ns.nodes {
            codes[node as usize] = open_code;
        }
        open_code += 1;
    }
    let mut out = String::new();
    let _ = writeln!(out, "100079 1000 {} {}", mesh.nodes.len(), projection);
    for (i, (p, &z)) in mesh.nodes.iter().zip(&mesh.z).enumerate() {
        let zv = if positive_down { -z } else { z };
        let _ = writeln!(
            out,
            "{} {} {} {} {}",
            i + 1,
            fmt_f64(p.x),
            fmt_f64(p.y),
            fmt_f64(zv),
            codes[i]
        );
    }
    let _ = writeln!(out, "{} 3 21", mesh.elements.len());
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
    Ok(out)
}

pub fn write(path: &Path, mesh: &Mesh) -> Result<()> {
    write_with_sign(path, mesh, false)
}

pub fn write_with_sign(path: &Path, mesh: &Mesh, positive_down: bool) -> Result<()> {
    write_with_projection(path, mesh, positive_down, "NON-UTM")
}

pub fn write_with_projection(
    path: &Path,
    mesh: &Mesh,
    positive_down: bool,
    projection: &str,
) -> Result<()> {
    write_text(
        path,
        &format_with_projection(mesh, positive_down, projection)?,
    )
}

pub fn read(path: &Path) -> Result<Mesh> {
    parse(&read_text(path)?)
}

pub fn parse(text: &str) -> Result<Mesh> {
    let lines: Vec<&str> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    let header = lines
        .first()
        .ok_or_else(|| MeshError::Parse("empty MIKE mesh".into()))?;
    let head: Vec<&str> = header.split_whitespace().collect();
    if head.len() < 4 {
        return Err(MeshError::Parse("invalid MIKE mesh header".into()));
    }
    parse_i64(head[0], "MIKE EUM type")?;
    parse_i64(head[1], "MIKE EUM unit")?;
    let np = usize::try_from(parse_i64(head[2], "MIKE node count")?)
        .map_err(|_| MeshError::Parse("negative MIKE node count".into()))?;
    if lines.len() < np + 2 {
        return Err(MeshError::Parse("truncated MIKE node table".into()));
    }
    let mut nodes = Vec::with_capacity(np);
    let mut z = Vec::with_capacity(np);
    let mut codes = Vec::with_capacity(np);
    let mut ids = BTreeMap::new();
    for line in &lines[1..=np] {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() != 5 {
            return Err(MeshError::Parse(
                "MIKE node row must have five columns".into(),
            ));
        }
        let id = parse_i64(t[0], "MIKE node id")?;
        if ids.insert(id, nodes.len()).is_some() {
            return Err(MeshError::Parse("duplicate MIKE node id".into()));
        }
        nodes.push(Point::new(
            parse_f64(t[1], "MIKE x")?,
            parse_f64(t[2], "MIKE y")?,
        ));
        z.push(parse_f64(t[3], "MIKE z")?);
        codes.push(parse_i64(t[4], "MIKE boundary code")?);
    }
    let eh: Vec<&str> = lines[np + 1].split_whitespace().collect();
    if eh.len() != 3 || eh[1] != "3" || eh[2] != "21" {
        return Err(MeshError::Parse("invalid MIKE element header".into()));
    }
    let ne = usize::try_from(parse_i64(eh[0], "MIKE element count")?)
        .map_err(|_| MeshError::Parse("negative MIKE element count".into()))?;
    if lines.len() != np + ne + 2 {
        return Err(MeshError::Parse("MIKE element count mismatch".into()));
    }
    let mut elements = Vec::with_capacity(ne);
    for (i, line) in lines[np + 2..].iter().enumerate() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() != 4 || parse_i64(t[0], "MIKE element id")? != (i + 1) as i64 {
            return Err(MeshError::Parse("invalid MIKE element row".into()));
        }
        let mut tri = [0u32; 3];
        for k in 0..3 {
            let id = parse_i64(t[k + 1], "MIKE element node")?;
            tri[k] = *ids
                .get(&id)
                .ok_or_else(|| MeshError::Parse("MIKE element references unknown node".into()))?
                as u32;
        }
        elements.push(tri);
    }
    let mut mesh = Mesh::new("MIKE 21 mesh", nodes, z, elements).map_err(MeshError::Parse)?;
    let boundary: std::collections::BTreeSet<_> = mesh
        .boundary_edges()
        .into_iter()
        .map(|(a, b)| (a.min(b), a.max(b)))
        .collect();
    let mut groups: BTreeMap<i64, Vec<(u32, u32)>> = BTreeMap::new();
    for (a, b) in boundary {
        let ca = codes[a as usize];
        let cb = codes[b as usize];
        let code = if ca >= 2 && ca == cb { ca } else { 1 };
        groups.entry(code).or_default().push((a, b));
    }
    for (code, edges) in groups {
        let mut remaining: std::collections::BTreeSet<_> = edges.into_iter().collect();
        while let Some(&(a, b)) = remaining.iter().next() {
            remaining.remove(&(a, b));
            let mut chain = vec![a, b];
            loop {
                let tail = *chain.last().unwrap();
                let next = remaining
                    .iter()
                    .find(|&&(u, v)| u == tail || v == tail)
                    .copied();
                let Some((u, v)) = next else {
                    break;
                };
                remaining.remove(&(u, v));
                chain.push(if u == tail { v } else { u });
            }
            loop {
                let head = chain[0];
                let next = remaining
                    .iter()
                    .find(|&&(u, v)| u == head || v == head)
                    .copied();
                let Some((u, v)) = next else {
                    break;
                };
                remaining.remove(&(u, v));
                chain.insert(0, if u == head { v } else { u });
            }
            if chain.len() > 2 && chain[0] == *chain.last().unwrap() {
                chain.pop();
            }
            mesh.nodestrings.push(Nodestring {
                tag: if code >= 2 {
                    BoundaryTag::Open
                } else {
                    BoundaryTag::Land
                },
                nodes: chain,
                label: None,
            });
        }
    }
    Ok(mesh)
}
