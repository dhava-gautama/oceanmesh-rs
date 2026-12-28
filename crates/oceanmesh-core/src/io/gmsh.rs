//! Gmsh 2.2 ASCII mesh reader/writer (triangles + tagged boundary lines).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use crate::error::{MeshError, Result};
use crate::geometry::Point;
use crate::io::{fmt_f64, parse_f64, parse_i64, read_text, write_text};
use crate::mesh::{BoundaryTag, Mesh, Nodestring};

pub fn read(path: &Path) -> Result<Mesh> {
    let text = read_text(path)?;
    parse(&text)
}

pub fn parse(text: &str) -> Result<Mesh> {
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    let mut nodes: Vec<Point> = Vec::new();
    let mut z: Vec<f64> = Vec::new();
    let mut id_map: BTreeMap<i64, usize> = BTreeMap::new();
    let mut raw_elements: Vec<(i32, Vec<i64>, Vec<i64>)> = Vec::new();
    let mut comment_labels: Vec<(String, Vec<i64>)> = Vec::new();
    let mut saw_format = false;

    while i < lines.len() {
        let line = lines[i].trim();
        i += 1;
        match line {
            "$MeshFormat" => {
                saw_format = true;
                if i < lines.len() {
                    let fmt = lines[i].trim();
                    if !fmt.starts_with("2.2") {
                        return Err(MeshError::Parse(format!(
                            "only Gmsh 2.2 ASCII is supported, got '{fmt}'"
                        )));
                    }
                    i += 1;
                }
            }
            "$Nodes" => {
                let n_line = lines
                    .get(i)
                    .ok_or_else(|| MeshError::Parse("truncated $Nodes section".into()))?;
                let n = parse_i64(n_line.trim(), "Gmsh node count")? as usize;
                i += 1;
                for _ in 0..n {
                    let l = lines
                        .get(i)
                        .ok_or_else(|| MeshError::Parse("truncated Gmsh node list".into()))?;
                    i += 1;
                    let t: Vec<&str> = l.split_whitespace().collect();
                    if t.len() < 4 {
                        return Err(MeshError::Parse(format!(
                            "Gmsh node line '{l}' is too short"
                        )));
                    }
                    let id = parse_i64(t[0], "Gmsh node id")?;
                    let x = parse_f64(t[1], "Gmsh node x")?;
                    let y = parse_f64(t[2], "Gmsh node y")?;
                    let zv = parse_f64(t[3], "Gmsh node z")?;
                    id_map.insert(id, nodes.len());
                    nodes.push(Point::new(x, y));
                    z.push(zv);
                }
            }
            "$Elements" => {
                let n_line = lines
                    .get(i)
                    .ok_or_else(|| MeshError::Parse("truncated $Elements section".into()))?;
                let n = parse_i64(n_line.trim(), "Gmsh element count")? as usize;
                i += 1;
                for _ in 0..n {
                    let l = lines
                        .get(i)
                        .ok_or_else(|| MeshError::Parse("truncated Gmsh element list".into()))?;
                    i += 1;
                    let t: Vec<&str> = l.split_whitespace().collect();
                    if t.len() < 4 {
                        return Err(MeshError::Parse(format!(
                            "Gmsh element line '{l}' is too short"
                        )));
                    }
                    let etype = parse_i64(t[1], "Gmsh element type")? as i32;
                    let ntags = parse_i64(t[2], "Gmsh element tag count")? as usize;
                    let tag_start = 3 + ntags;
                    if t.len() < tag_start {
                        return Err(MeshError::Parse(format!(
                            "Gmsh element line '{l}' has too few tags"
                        )));
                    }
                    let tags: Vec<i64> = t[3..tag_start]
                        .iter()
                        .map(|s| parse_i64(s, "Gmsh element tag"))
                        .collect::<Result<_>>()?;
                    let conn: Vec<i64> = t[tag_start..]
                        .iter()
                        .map(|s| parse_i64(s, "Gmsh element node"))
                        .collect::<Result<_>>()?;
                    raw_elements.push((etype, tags, conn));
                }
            }
            "$Comments" => {
                while i < lines.len() {
                    let l = lines[i].trim();
                    i += 1;
                    if l == "$EndComments" {
                        break;
                    }
                    if let Some(rest) = l.strip_prefix("nodestring ") {
                        if let Some((_idx_txt, after)) = rest.split_once(" label: ") {
                            if let Some((label, nodes_txt)) = after.rsplit_once(" nodes: ") {
                                let ids: Vec<i64> = nodes_txt
                                    .split_whitespace()
                                    .filter_map(|t| t.parse::<i64>().ok())
                                    .collect();
                                if !ids.is_empty() {
                                    comment_labels.push((label.to_string(), ids));
                                }
                            }
                        }
                    }
                }
            }
            "$EndNodes" | "$EndElements" | "$PhysicalNames" | "$EndPhysicalNames"
            | "$EndMeshFormat" | "$EndComments" => {}
            _ => {
                // Skip unknown sections until their matching $End... line.
                if line.starts_with('$') && line != "$End" {
                    let end = format!("$End{}", &line[1..]);
                    while i < lines.len() && lines[i].trim() != end {
                        i += 1;
                    }
                    if i < lines.len() {
                        i += 1;
                    }
                }
            }
        }
    }
    if !saw_format {
        return Err(MeshError::Parse("missing $MeshFormat in .msh file".into()));
    }
    let map = |ext: i64| -> Result<u32> {
        id_map
            .get(&ext)
            .map(|&idx| idx as u32)
            .ok_or_else(|| MeshError::Parse(format!("Gmsh element references unknown node {ext}")))
    };
    let mut elements = Vec::new();
    let mut line_edges: Vec<(BoundaryTag, u32, u32)> = Vec::new();
    for (etype, tags, conn) in raw_elements {
        match etype {
            2 => {
                if conn.len() < 3 {
                    return Err(MeshError::Parse(
                        "Gmsh triangle has fewer than 3 nodes".into(),
                    ));
                }
                elements.push([map(conn[0])?, map(conn[1])?, map(conn[2])?]);
            }
            1 => {
                if conn.len() >= 2 {
                    let tag = match tags.first().copied().unwrap_or(1) {
                        2 => BoundaryTag::Open,
                        _ => BoundaryTag::Land,
                    };
                    line_edges.push((tag, map(conn[0])?, map(conn[1])?));
                }
            }
            _ => {}
        }
    }
    let line_edge_keys: BTreeSet<(u32, u32)> =
        line_edges.iter().map(|&(_, a, b)| edge_key(a, b)).collect();
    let mut edge_labels: BTreeMap<(u32, u32), String> = BTreeMap::new();
    for (label, ext_ids) in comment_labels {
        let mapped: Option<Vec<u32>> = ext_ids
            .iter()
            .map(|id| id_map.get(id).map(|&v| v as u32))
            .collect();
        let Some(mapped) = mapped else {
            continue;
        };
        let n = mapped.len();
        if n < 2 {
            continue;
        }
        for i in 0..n {
            let a = mapped[i];
            let b = mapped[(i + 1) % n];
            let key = edge_key(a, b);
            if (i + 1 < n || line_edge_keys.contains(&key)) && line_edge_keys.contains(&key) {
                edge_labels.insert(key, label.clone());
            }
        }
    }
    let nodestrings = chain_nodestrings(&line_edges, &edge_labels);
    let mut mesh = Mesh::new("Gmsh mesh", nodes, z, elements).map_err(MeshError::Parse)?;
    mesh.nodestrings = nodestrings;
    Ok(mesh)
}

type LabeledEdgeGroup = (BoundaryTag, Option<String>);

fn chain_nodestrings(
    edges: &[(BoundaryTag, u32, u32)],
    edge_labels: &BTreeMap<(u32, u32), String>,
) -> Vec<Nodestring> {
    let mut out = Vec::new();
    let mut groups: BTreeMap<LabeledEdgeGroup, Vec<(u32, u32)>> = BTreeMap::new();
    for &(tag, a, b) in edges {
        let label = edge_labels.get(&edge_key(a, b)).cloned();
        groups.entry((tag, label)).or_default().push((a, b));
    }
    for ((tag, label), grouped) in groups {
        if grouped.is_empty() {
            continue;
        }
        let mut adjacency: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        for &(a, b) in &grouped {
            adjacency.entry(a).or_default().insert(b);
            adjacency.entry(b).or_default().insert(a);
        }
        let mut used: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut vertices: Vec<u32> = adjacency.keys().copied().collect();
        vertices.sort_unstable();
        // Prefer endpoints of open chains first, then closed loops.
        let starts: Vec<u32> = {
            let mut open_ends: Vec<u32> = vertices
                .iter()
                .copied()
                .filter(|v| adjacency[v].len() == 1)
                .collect();
            open_ends.extend(vertices.iter().copied().filter(|v| adjacency[v].len() != 1));
            open_ends
        };
        for start in starts {
            let start_used = adjacency[&start]
                .iter()
                .all(|&n| used.contains(&edge_key(start, n)));
            if start_used {
                continue;
            }
            let mut chain = vec![start];
            let mut prev = start;
            let mut cur = *adjacency[&start]
                .iter()
                .find(|&&n| !used.contains(&edge_key(start, n)))
                .unwrap();
            used.insert(edge_key(start, cur));
            loop {
                chain.push(cur);
                let next = adjacency[&cur]
                    .iter()
                    .copied()
                    .find(|&n| n != prev && !used.contains(&edge_key(cur, n)));
                let Some(next_node) = next else {
                    break;
                };
                used.insert(edge_key(cur, next_node));
                prev = cur;
                cur = next_node;
                if cur == start {
                    break;
                }
            }
            if chain.len() >= 2 {
                out.push(Nodestring {
                    tag,
                    nodes: chain,
                    label: label.clone(),
                });
            }
        }
    }
    out
}

fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

pub fn write(path: &Path, mesh: &Mesh) -> Result<()> {
    let content = format_msh(mesh)?;
    write_text(path, &content)
}

pub fn format_msh(mesh: &Mesh) -> Result<String> {
    if mesh.nodes.len() != mesh.z.len() {
        return Err(MeshError::InvalidInput(
            "mesh nodes and elevation arrays differ in length".into(),
        ));
    }
    // Tag every undirected boundary edge from the nodestrings.
    let boundary: BTreeSet<(u32, u32)> = mesh
        .boundary_edges()
        .into_iter()
        .map(|(a, b)| edge_key(a, b))
        .collect();
    let mut edge_tags: BTreeMap<(u32, u32), BoundaryTag> = BTreeMap::new();
    for ns in &mesh.nodestrings {
        let k = ns.nodes.len();
        for i in 0..k {
            let a = ns.nodes[i];
            let b = ns.nodes[(i + 1) % k];
            let key = edge_key(a, b);
            if boundary.contains(&key) {
                edge_tags.insert(key, ns.tag);
            } else if i + 1 < k {
                // Internal to a split nodestring: also record (harmless if absent from boundary).
                edge_tags.insert(key, ns.tag);
            }
        }
    }
    let boundary_list: Vec<(u32, u32)> = mesh.boundary_edges();
    let line_count = boundary_list.len();

    let mut out = String::new();
    let _ = writeln!(out, "$MeshFormat");
    let _ = writeln!(out, "2.2 0 8");
    let _ = writeln!(out, "$EndMeshFormat");
    let _ = writeln!(out, "$PhysicalNames");
    let _ = writeln!(out, "3");
    let _ = writeln!(out, "1 1 \"land_boundary\"");
    let _ = writeln!(out, "1 2 \"open_boundary\"");
    let _ = writeln!(out, "2 1 \"ocean\"");
    let _ = writeln!(out, "$EndPhysicalNames");
    let labeled: Vec<(usize, &Nodestring)> = mesh
        .nodestrings
        .iter()
        .enumerate()
        .filter(|(_, ns)| ns.label.is_some() && ns.nodes.len() >= 2)
        .collect();
    if !labeled.is_empty() {
        let _ = writeln!(out, "$Comments");
        for (idx, ns) in &labeled {
            let label = ns.label.as_deref().unwrap_or("");
            let _ = write!(out, "nodestring {} label: {} nodes:", idx, label);
            for &node in &ns.nodes {
                let _ = write!(out, " {}", node + 1);
            }
            out.push('\n');
        }
        let _ = writeln!(out, "$EndComments");
    }
    let _ = writeln!(out, "$Nodes");
    let _ = writeln!(out, "{}", mesh.nodes.len());
    for (i, (p, &zv)) in mesh.nodes.iter().zip(&mesh.z).enumerate() {
        let _ = writeln!(
            out,
            "{} {} {} {}",
            i + 1,
            fmt_f64(p.x),
            fmt_f64(p.y),
            fmt_f64(zv)
        );
    }
    let _ = writeln!(out, "$EndNodes");
    let _ = writeln!(out, "$Elements");
    let _ = writeln!(out, "{}", mesh.elements.len() + line_count);
    let mut eid = 1usize;
    for tri in &mesh.elements {
        let _ = writeln!(
            out,
            "{} 2 2 1 1 {} {} {}",
            eid,
            tri[0] + 1,
            tri[1] + 1,
            tri[2] + 1
        );
        eid += 1;
    }
    for (a, b) in boundary_list {
        let tag = edge_tags
            .get(&edge_key(a, b))
            .copied()
            .unwrap_or(BoundaryTag::Land);
        let phys = if tag == BoundaryTag::Open { 2 } else { 1 };
        let _ = writeln!(out, "{} 1 2 {} 1 {} {}", eid, phys, a + 1, b + 1);
        eid += 1;
    }
    let _ = writeln!(out, "$EndElements");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn junction_edges_are_chained_once() {
        let edges = [
            (BoundaryTag::Land, 0, 2),
            (BoundaryTag::Land, 1, 2),
            (BoundaryTag::Land, 2, 3),
            (BoundaryTag::Land, 2, 4),
        ];
        let chains = chain_nodestrings(&edges, &BTreeMap::new());
        let mut visited = BTreeMap::new();
        for ns in chains {
            for pair in ns.nodes.windows(2) {
                *visited.entry(edge_key(pair[0], pair[1])).or_insert(0) += 1;
            }
        }
        assert_eq!(visited.len(), edges.len());
        assert!(visited.values().all(|&count| count == 1));
    }
}
