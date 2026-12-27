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
pub use gradient::{limgrad_graph, limgrad_grid, limgrad_grid_field};
pub use io::{read_mesh, write_mesh, MeshFormat};
pub use mesh::{
    BoundaryTag, CleanupParams, CleanupReport, Mesh, Nodestring, QualityReport, ValidationReport,
};
pub use mesher::{generate_mesh, MeshGen, MeshGenParams};
pub use sizing::{
    channel_size, combine_min, feature_size, shoreline_distance_size, slope_size, wavelength_size,
    SizeFn, SizeGrid,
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
        let back = io::fort14::parse(&text).unwrap();
        assert_eq!(mesh.title, back.title);
        assert_eq!(mesh.nodes, back.nodes);
        assert_eq!(mesh.z, back.z);
        assert_eq!(mesh.elements, back.elements);
        assert_eq!(mesh.nodestrings, back.nodestrings);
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
}
