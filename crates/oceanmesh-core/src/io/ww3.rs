//! WAVEWATCH III unstructured open-boundary file (`UGOBCFILE`).
//!
//! WW3's `READMSHOBC` expects a comment header followed by lines of the form
//! `element_index n_tags tag... node_id`, where `node_id` is 1-based. Each
//! listed node is marked as an open-boundary node by the model. The matching
//! main Gmsh 2.2 `.msh` file identifies open boundary segments with physical
//! tag `2` (`open_boundary`) and triangles with element type `2`.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

use crate::error::{MeshError, Result};
use crate::io::write_text;
use crate::mesh::{BoundaryTag, Mesh};

/// Physical tag used for open-boundary segments and WW3 OBC nodes.
pub const WW3_OPEN_BOUNDARY_TAG: i64 = 2;

pub fn format_ww3_obc(mesh: &Mesh) -> String {
    let mut seen = BTreeSet::new();
    let mut open_nodes = Vec::new();
    for ns in &mesh.nodestrings {
        if ns.tag != BoundaryTag::Open {
            continue;
        }
        for &node in &ns.nodes {
            if seen.insert(node) {
                open_nodes.push(node);
            }
        }
    }
    let mut out = String::new();
    let _ = writeln!(
        out,
        "$WAVEWATCH III open-boundary nodes (oceanmesh-rs); columns: element_index n_tags tag node_id"
    );
    for (i, node) in open_nodes.iter().enumerate() {
        let _ = writeln!(out, "{} 1 {} {}", i + 1, WW3_OPEN_BOUNDARY_TAG, node + 1);
    }
    out
}

pub fn write(path: &Path, mesh: &Mesh) -> Result<()> {
    if mesh.nodes.is_empty() {
        return Err(MeshError::InvalidInput(
            "cannot export open boundaries for an empty mesh".into(),
        ));
    }
    write_text(path, &format_ww3_obc(mesh))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Point;
    use crate::mesh::Nodestring;

    #[test]
    fn formats_ww3_obc_lines() {
        let nodes = vec![
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(0.0, 1.0),
        ];
        let mut mesh = Mesh::new("ww3", nodes, vec![-1.0; 3], vec![[0, 1, 2]]).unwrap();
        mesh.nodestrings = vec![
            Nodestring {
                tag: BoundaryTag::Open,
                nodes: vec![0, 1],
                label: None,
            },
            Nodestring {
                tag: BoundaryTag::Land,
                nodes: vec![1, 2],
                label: None,
            },
        ];
        let text = format_ww3_obc(&mesh);
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].starts_with("$WAVEWATCH III"));
        assert_eq!(lines[1], "1 1 2 1");
        assert_eq!(lines[2], "2 1 2 2");
        assert_eq!(lines.len(), 3);
    }
}
