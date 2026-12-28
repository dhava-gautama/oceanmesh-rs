//! `oceanmesh-core`: pure-Rust geometry, sizing, meshing, and ocean-model I/O.
//!
//! The crate implements the four OceanMesh2D stages with no C/C++ or
//! geographic-information-system dependencies:
//! 1. planar domain geometry (`inpoly`, `dpoly`, spatial indexes);
//! 2. coastal mesh size functions (`EdgeFx`-equivalent sizing grids);
//! 3. constrained DistMesh-style mesh generation and topology cleanup;
//! 4. native mesh I/O for ADCIRC, SCHISM, SMS, Gmsh, and SWAN boundaries.

pub mod error;
pub mod geometry;
pub mod gradient;
pub mod io;
pub mod mesh;
pub mod mesher;
pub mod sizing;

pub use error::{MeshError, Result};
pub use geometry::{
    dpoly, dpoly_indexed, inpoly, inpoly_indexed, point_in_ring, DomainIndex, MultiPolygon, Point,
    PointLocation, Polygon,
};
pub use gradient::{limgrad_graph, limgrad_grid, limgrad_grid_field, limgrad_grid_pinned};
pub use io::{read_mesh, write_mesh, MeshFormat};
pub use mesh::{
    BathymetrySmoothingReport, BoundaryTag, CleanupParams, CleanupReport, ConstraintGroup,
    FvOptimizeParams, FvOptimizeReport, Mesh, Nodestring, QualityReport, ValidationReport,
};
pub use mesher::{
    generate_mesh, generate_mesh_with_constraints, generate_mesh_with_constraints_progress,
    ConstraintPolyline, MeshGen, MeshGenParams, MeshProgress,
};
pub use sizing::{
    channel_size, combine_min, feature_size, refinement_zone_size, shoreline_distance_size,
    slope_size, wavelength_size, NestedSizeGrid, ScaledSize, SizeFn, SizeGrid,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Polygon;

    fn square(x0: f64, y0: f64, s: f64) -> Vec<Point> {
        vec![
            Point::new(x0, y0),
            Point::new(x0 + s, y0),
            Point::new(x0 + s, y0 + s),
            Point::new(x0, y0 + s),
        ]
    }

    fn annulus_mesh() -> Mesh {
        let domain = MultiPolygon::new(vec![Polygon::new(
            square(0.0, 0.0, 10_000.0),
            vec![square(3_000.0, 3_000.0, 4_000.0)],
        )]);
        let grid = SizeGrid::from_bounds(0.0, 0.0, 10_000.0, 10_000.0, 500.0).unwrap();
        let index = DomainIndex::new(domain.clone());
        let sizes = shoreline_distance_size(&grid, &index, 500.0, 0.08, Some(2_000.0)).unwrap();
        let params = MeshGenParams {
            max_iter: 12,
            cleanup: false,
            seed: 7,
            ..MeshGenParams::default()
        };
        let mut mesh = generate_mesh(
            &domain,
            &[vec![Point::new(0.0, 0.0), Point::new(10_000.0, 0.0)]],
            &sizes,
            &params,
        )
        .unwrap();
        let mut elev = grid.constant_like(-50.0);
        elev.values[0] = -10.0;
        mesh.interpolate_bathymetry(&elev, -50.0);
        mesh
    }

    #[test]
    fn fort14_roundtrip_is_lossless() {
        let mesh = annulus_mesh();
        let text = io::fort14::format_fort14(&mesh).unwrap();
        assert!(text
            .lines()
            .any(|line| line.contains(" 1 = Number of nodes for land boundary")));
        let back = io::fort14::parse(&text).unwrap();
        assert_eq!(mesh.title, back.title);
        assert_eq!(mesh.nodes, back.nodes);
        assert_eq!(mesh.z, back.z);
        assert_eq!(mesh.elements, back.elements);
        assert_eq!(mesh.nodestrings, back.nodestrings);
        assert_eq!(text, io::fort14::format_fort14(&back).unwrap());
    }

    #[test]
    fn gr3_roundtrip_is_lossless() {
        let mesh = annulus_mesh();
        let text = io::gr3::format_gr3(&mesh).unwrap();
        let back = io::gr3::parse(&text).unwrap();
        assert_eq!(mesh.nodes, back.nodes);
        assert_eq!(mesh.z, back.z);
        assert_eq!(mesh.elements, back.elements);
        assert_eq!(mesh.nodestrings, back.nodestrings);
    }

    #[test]
    fn twodm_roundtrip_is_lossless() {
        let mesh = annulus_mesh();
        let text = io::twodm::format_2dm(&mesh).unwrap();
        let back = io::twodm::parse(&text).unwrap();
        assert_eq!(mesh.nodes, back.nodes);
        assert_eq!(mesh.z, back.z);
        assert_eq!(mesh.elements, back.elements);
        assert_eq!(mesh.nodestrings, back.nodestrings);
    }

    #[test]
    fn gmsh_and_swan_exports_are_parseable() {
        let mesh = annulus_mesh();
        let msh = io::gmsh::format_msh(&mesh).unwrap();
        let back = io::gmsh::parse(&msh).unwrap();
        assert_eq!(mesh.nodes, back.nodes);
        assert_eq!(mesh.elements, back.elements);
        assert!(!back.nodestrings.is_empty());
        let swan = io::swan::format_swan_boundary(&mesh);
        assert!(swan.contains("SWAN open-boundary"));
        assert!(swan.lines().count() >= 3);
    }

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("oceanmesh_core_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn fvcom_bundle_roundtrip() {
        let mesh = annulus_mesh();
        let dir = temp_dir("fvcom");
        let prefix = dir.join("case");
        write_mesh(&prefix, MeshFormat::Fvcom, &mesh).unwrap();
        assert!(dir.join("case_grd.dat").exists());
        assert!(dir.join("case_dep.dat").exists());
        assert!(dir.join("case_obc.dat").exists());
        let back = read_mesh(&dir.join("case_grd.dat"), None).unwrap();
        assert_eq!(mesh.nodes, back.nodes);
        assert_eq!(mesh.z, back.z);
        assert_eq!(mesh.elements, back.elements);
        let open_orig = mesh
            .nodestrings
            .iter()
            .find(|ns| ns.tag == BoundaryTag::Open)
            .unwrap();
        let open_back = back
            .nodestrings
            .iter()
            .find(|ns| ns.tag == BoundaryTag::Open)
            .unwrap();
        assert_eq!(open_orig.nodes, open_back.nodes);
        let dep = std::fs::read_to_string(dir.join("case_dep.dat")).unwrap();
        let first_depth = dep
            .lines()
            .nth(1)
            .unwrap()
            .split_whitespace()
            .nth(2)
            .unwrap();
        let z0 = mesh.z[0];
        assert!((first_depth.parse::<f64>().unwrap() + z0).abs() < 1e-9);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mike21_roundtrip_preserves_supported_fields() {
        let mesh = annulus_mesh();
        let dir = temp_dir("mike21");
        let path = dir.join("mesh.mesh");
        write_mesh(&path, MeshFormat::Mike21, &mesh).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with("100079 1000 "));
        let back = read_mesh(&path, None).unwrap();
        assert_eq!(mesh.nodes, back.nodes);
        assert_eq!(mesh.z, back.z);
        assert_eq!(mesh.elements, back.elements);
        assert!(back
            .nodestrings
            .iter()
            .any(|ns| ns.tag == BoundaryTag::Open));
        assert!(back
            .nodestrings
            .iter()
            .any(|ns| ns.tag == BoundaryTag::Land));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn triangle_node_ele_roundtrip() {
        let mesh = annulus_mesh();
        let dir = temp_dir("triangle");
        let prefix = dir.join("swan");
        write_mesh(&prefix, MeshFormat::Triangle, &mesh).unwrap();
        assert!(dir.join("swan.node").exists());
        assert!(dir.join("swan.ele").exists());
        let back = read_mesh(&dir.join("swan.node"), None).unwrap();
        assert_eq!(mesh.nodes, back.nodes);
        assert_eq!(mesh.z, back.z);
        assert_eq!(mesh.elements, back.elements);
        let orig_open: Vec<_> = mesh
            .nodestrings
            .iter()
            .filter(|ns| ns.tag == BoundaryTag::Open)
            .map(|ns| ns.nodes.clone())
            .collect();
        let back_open: Vec<_> = back
            .nodestrings
            .iter()
            .filter(|ns| ns.tag == BoundaryTag::Open)
            .map(|ns| ns.nodes.clone())
            .collect();
        assert_eq!(orig_open, back_open);
        for (a, b) in mesh.nodestrings.iter().zip(&back.nodestrings) {
            assert_eq!(a.tag, b.tag);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ww3_obc_and_gmsh_open_boundary_tags() {
        let mesh = annulus_mesh();
        let obc = io::ww3::format_ww3_obc(&mesh);
        let open_nodes: std::collections::BTreeSet<u32> = mesh
            .nodestrings
            .iter()
            .filter(|ns| ns.tag == BoundaryTag::Open)
            .flat_map(|ns| ns.nodes.iter().copied())
            .collect();
        assert!(obc.starts_with("$WAVEWATCH III"));
        let lines: Vec<&str> = obc.lines().skip(1).collect();
        assert_eq!(lines.len(), open_nodes.len());
        for (i, line) in lines.iter().enumerate() {
            let t: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(t.len(), 4);
            assert_eq!(t[0].parse::<usize>().unwrap(), i + 1);
            assert_eq!(t[1], "1");
            assert_eq!(t[2], "2");
            assert!(open_nodes.contains(&(t[3].parse::<u32>().unwrap() - 1)));
        }
        let msh = io::gmsh::format_msh(&mesh).unwrap();
        assert!(msh.contains("1 2 \"open_boundary\""));
        let open_ns = mesh
            .nodestrings
            .iter()
            .find(|ns| ns.tag == BoundaryTag::Open)
            .unwrap();
        let a = open_ns.nodes[0] + 1;
        let b = open_ns.nodes[1] + 1;
        let needles = [format!(" 1 {a} {b}"), format!(" 1 {b} {a}")];
        assert!(
            msh.lines()
                .any(|l| l.contains(" 1 2 2 1 ") && needles.iter().any(|n| l.contains(n))),
            "open boundary segment {a}-{b} missing WW3 physical tag 2"
        );
    }

    #[test]
    fn nodestring_labels_roundtrip_all_formats() {
        let mut mesh = annulus_mesh();
        mesh.nodestrings[0].label = Some("south_strait".into());
        let f14 = io::fort14::format_fort14(&mesh).unwrap();
        assert!(f14.contains("[nodestring 0 label: south_strait]"));
        let back = io::fort14::parse(&f14).unwrap();
        assert_eq!(mesh.nodestrings[0].label, back.nodestrings[0].label);
        let g3 = io::gr3::format_gr3(&mesh).unwrap();
        let back = io::gr3::parse(&g3).unwrap();
        assert_eq!(mesh.nodestrings[0].label, back.nodestrings[0].label);
        let msh = io::gmsh::format_msh(&mesh).unwrap();
        assert!(msh.contains("$Comments"));
        let back = io::gmsh::parse(&msh).unwrap();
        let labeled: Vec<_> = back
            .nodestrings
            .iter()
            .filter_map(|ns| ns.label.clone())
            .collect();
        assert_eq!(labeled, vec!["south_strait".to_string()]);
        let dir = temp_dir("labels_mike");
        let path = dir.join("labels.mesh");
        io::mike21::write(&path, &mesh).unwrap();
        let back = io::mike21::read(&path).unwrap();
        assert!(back
            .nodestrings
            .iter()
            .any(|ns| ns.tag == BoundaryTag::Open));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clip_to_domain_preserves_labels_constraints_and_invariants() {
        let domain = MultiPolygon::new(vec![Polygon::new(square(0.0, 0.0, 10_000.0), vec![])]);
        let open = vec![vec![Point::new(0.0, 0.0), Point::new(10_000.0, 0.0)]];
        let constraint = ConstraintPolyline::new(
            vec![Point::new(1_500.0, 6_000.0), Point::new(4_500.0, 6_000.0)],
            "breakwater",
        );
        let params = MeshGenParams {
            max_iter: 10,
            seed: 11,
            open_boundary_labels: vec![Some("south_inlet".into())],
            ..MeshGenParams::default()
        };
        let size = |_p: Point| 700.0;
        let mesh = generate_mesh_with_constraints(
            &domain,
            &open,
            std::slice::from_ref(&constraint),
            &size,
            &params,
        )
        .unwrap();
        let clip_domain = MultiPolygon::new(vec![Polygon::new(
            vec![
                Point::new(0.0, 0.0),
                Point::new(5_000.0, 0.0),
                Point::new(5_000.0, 10_000.0),
                Point::new(0.0, 10_000.0),
            ],
            vec![],
        )]);
        let clipped = mesh.clip_to_domain(&clip_domain).unwrap();
        assert!(
            clipped.validate().is_valid(),
            "{:?}",
            clipped.validate().errors
        );
        assert!(clipped.signed_areas().iter().all(|&a| a > 0.0));
        assert!(clipped.nodes.len() < mesh.nodes.len());
        assert!(clipped
            .nodestrings
            .iter()
            .any(|ns| ns.tag == BoundaryTag::Open && ns.label.as_deref() == Some("south_inlet")));
        assert!(
            clipped
                .constraint_groups
                .iter()
                .any(|g| g.tag == "breakwater" && g.nodes.len() >= 2),
            "orig={:?} clipped={:?} nodes={} elems={}",
            mesh.constraint_groups,
            clipped.constraint_groups,
            mesh.nodes.len(),
            mesh.elements.len()
        );
        for (node, &zv) in clipped.nodes.iter().zip(&clipped.z) {
            let idx = mesh
                .nodes
                .iter()
                .position(|p| p.x == node.x && p.y == node.y)
                .expect("clipped node must be an original node");
            assert_eq!(zv, mesh.z[idx]);
        }
    }

    #[test]
    fn optimize_fv_flips_obtuse_diagonal_and_is_deterministic() {
        let nodes = vec![
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(8.6, 2.95),
            Point::new(4.0, 1.71),
        ];
        let mut mesh = Mesh::new("quad", nodes, vec![-5.0; 4], vec![[0, 1, 2], [0, 2, 3]]).unwrap();
        mesh.orient_ccw();
        let before = mesh.quality(None);
        let report = mesh.optimize_fv(&FvOptimizeParams {
            max_iter: 4,
            smoothing: 0.0,
            ..FvOptimizeParams::default()
        });
        let after = mesh.quality(None);
        assert!(report.flips >= 1, "report={report:?}");
        assert!(after.max_angle_deg < before.max_angle_deg - 1.0);
        assert!(mesh.validate().is_valid(), "{:?}", mesh.validate().errors);
        assert!(mesh.signed_areas().iter().all(|&a| a > 0.0));

        let mut again = Mesh::new(
            "quad",
            vec![
                Point::new(0.0, 0.0),
                Point::new(10.0, 0.0),
                Point::new(8.6, 2.95),
                Point::new(4.0, 1.71),
            ],
            vec![-5.0; 4],
            vec![[0, 1, 2], [0, 2, 3]],
        )
        .unwrap();
        again.orient_ccw();
        again.optimize_fv(&FvOptimizeParams {
            max_iter: 4,
            smoothing: 0.0,
            ..FvOptimizeParams::default()
        });
        assert_eq!(mesh.nodes, again.nodes);
        assert_eq!(mesh.elements, again.elements);
    }

    #[test]
    fn quality_reports_fv_metrics_and_obtuse_fraction() {
        let nodes = vec![
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(5.0, 1.0),
        ];
        let mesh = Mesh::new("flat", nodes, vec![-1.0; 3], vec![[0, 1, 2]]).unwrap();
        let q = mesh.quality(None);
        assert_eq!(q.obtuse_count, 1);
        assert!((q.obtuse_fraction - 1.0).abs() < 1e-12);
        assert_eq!(q.severely_obtuse_count, 1);
        assert!((q.severely_obtuse_fraction - 1.0).abs() < 1e-12);
        assert!(q.max_angle_deg > 150.0);
        assert!(q.fv_circumcenter_offset_mean.is_finite());
        assert!(q.fv_circumcenter_offset_mean > 0.0);
        assert!(q.fv_orthogonality_mean_deg.is_finite());
    }

    #[test]
    fn quality_distinguishes_obtuse_thresholds() {
        let angle = 100.0_f64.to_radians();
        let nodes = vec![
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(angle.cos(), angle.sin()),
        ];
        let mesh = Mesh::new("moderate", nodes, vec![-1.0; 3], vec![[0, 1, 2]]).unwrap();
        let q = mesh.quality(None);
        assert_eq!(q.obtuse_count, 1);
        assert_eq!(q.severely_obtuse_count, 0);
        assert_eq!(q.obtuse_fraction, 1.0);
        assert_eq!(q.severely_obtuse_fraction, 0.0);
    }

    #[test]
    fn new_formats_infer_and_parse() {
        use std::str::FromStr;
        assert_eq!(
            MeshFormat::infer(std::path::Path::new("x.mesh")).unwrap(),
            MeshFormat::Mike21
        );
        assert_eq!(
            MeshFormat::infer(std::path::Path::new("case_grd.dat")).unwrap(),
            MeshFormat::Fvcom
        );
        assert_eq!(
            MeshFormat::infer(std::path::Path::new("swan.node")).unwrap(),
            MeshFormat::Triangle
        );
        assert_eq!(
            MeshFormat::infer(std::path::Path::new("out.obc")).unwrap(),
            MeshFormat::Ww3Obc
        );
        assert_eq!(MeshFormat::from_str("fvcom").unwrap(), MeshFormat::Fvcom);
        assert_eq!(MeshFormat::from_str("mike21").unwrap(), MeshFormat::Mike21);
        assert_eq!(
            MeshFormat::from_str("triangle").unwrap(),
            MeshFormat::Triangle
        );
        assert_eq!(MeshFormat::from_str("ww3-obc").unwrap(), MeshFormat::Ww3Obc);
    }
}
