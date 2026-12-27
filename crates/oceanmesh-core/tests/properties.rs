//! Property-based invariant tests for geometry, gradient limiting, meshing,
//! topology, and lossless native I/O.

use std::collections::BTreeSet;

use oceanmesh_core::geometry::{inpoly, DomainIndex, MultiPolygon, Point, Polygon};
use oceanmesh_core::gradient::limgrad_grid;
use oceanmesh_core::io::{fort14, gr3, twodm};
use oceanmesh_core::mesher::{
    generate_mesh, generate_mesh_with_constraints, ConstraintPolyline, MeshGenParams,
};
use oceanmesh_core::sizing::{
    refinement_zone_size, shoreline_distance_size, NestedSizeGrid, SizeFn, SizeGrid,
};
use oceanmesh_core::Mesh;
use proptest::prelude::*;

fn square(x0: f64, y0: f64, s: f64) -> Vec<Point> {
    vec![
        Point::new(x0, y0),
        Point::new(x0 + s, y0),
        Point::new(x0 + s, y0 + s),
        Point::new(x0, y0 + s),
    ]
}

fn annulus(size: f64, hole_frac: f64) -> MultiPolygon {
    let hole_size = size * hole_frac;
    let margin = 0.5 * (size - hole_size);
    MultiPolygon::new(vec![Polygon::new(
        square(0.0, 0.0, size),
        vec![square(margin, margin, hole_size)],
    )])
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(10))]

    #[test]
    fn limgrad_satisfies_gradient_inequality_everywhere(
        nx in 4usize..10,
        ny in 4usize..10,
        seed in 0u64..1_000_000,
        grade in 0.05f64..0.4,
    ) {
        let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut x = Vec::with_capacity(nx);
        let mut acc = 0.0;
        for _ in 0..nx {
            acc += 100.0 + 400.0 * next();
            x.push(acc);
        }
        let mut y = Vec::with_capacity(ny);
        acc = 0.0;
        for _ in 0..ny {
            acc += 100.0 + 400.0 * next();
            y.push(acc);
        }
        let original: Vec<f64> = (0..nx * ny)
            .map(|_| 50.0 * (1.0 + 10.0 * next()))
            .collect();
        let mut h = original.clone();
        limgrad_grid(&x, &y, &mut h, grade, (nx * ny * 200).max(100_000)).unwrap();
        for iy in 0..ny {
            for ix in 0..nx {
                let idx = iy * nx + ix;
                prop_assert!(h[idx] <= original[idx] + 1e-9);
                if ix + 1 < nx {
                    let len = x[ix + 1] - x[ix];
                    prop_assert!((h[idx + 1] - h[idx]).abs() <= grade * len + 1e-8 * h[idx].max(1.0));
                }
                if iy + 1 < ny {
                    let len = y[iy + 1] - y[iy];
                    prop_assert!((h[idx + nx] - h[idx]).abs() <= grade * len + 1e-8 * h[idx].max(1.0));
                }
            }
        }
    }

    #[test]
    fn inpoly_and_dpoly_agree_on_sign(
        size in 1000.0f64..5000.0,
        hole_frac in 0.2f64..0.5,
        seed in 0u64..1_000_000,
    ) {
        let domain = annulus(size, hole_frac);
        let index = DomainIndex::new(domain.clone());
        let mut rng = seed.wrapping_mul(2862933555777941757).wrapping_add(1);
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        let pts: Vec<Point> = (0..200)
            .map(|_| Point::new(-0.2 * size + 1.4 * size * next(), -0.2 * size + 1.4 * size * next()))
            .collect();
        let flags = inpoly(&pts, &domain, false);
        for (p, &inside) in pts.iter().zip(&flags) {
            let d = index.signed_distance(*p);
            if d.abs() > 1e-8 {
                prop_assert_eq!(d < 0.0, inside);
            }
            prop_assert!(index.contains_inclusive(*p) == inside);
        }
    }

    #[test]
    fn generated_annulus_mesh_satisfies_hard_invariants(
        size in 6000.0f64..12000.0,
        hole_frac in 0.25f64..0.45,
        seed in 0u64..100_000,
        fill in 0.9f64..1.15,
    ) {
        let domain = annulus(size, hole_frac);
        let index = DomainIndex::new(domain.clone());
        let h0 = size / 10.0;
        let spacing = h0 * 0.8;
        let grid = SizeGrid::from_bounds(0.0, 0.0, size, size, spacing).unwrap();
        let mut sizes = shoreline_distance_size(&grid, &index, h0, 0.06, Some(2.2 * h0)).unwrap();
        sizes.limit_gradient(0.15, 100_000).unwrap();
        let params = MeshGenParams {
            max_iter: 10,
            seed,
            fill_factor: fill,
            max_points: 200_000,
            ..MeshGenParams::default()
        };
        let mesh = generate_mesh(&domain, &[], &sizes, &params).unwrap();

        let areas = mesh.signed_areas();
        prop_assert!(areas.iter().all(|&a| a > 0.0));
        let report = mesh.validate();
        prop_assert!(report.is_valid(), "{:?}", report.errors);
        prop_assert_eq!(report.n_boundary_loops, 2);
        prop_assert!(mesh.n_elements() > 20);
        let q = mesh.quality(None);
        prop_assert!(q.min_angle_deg > 5.0, "min angle {}", q.min_angle_deg);
        prop_assert!(q.median_min_angle_deg > 30.0, "median min angle {}", q.median_min_angle_deg);

        // Byte-for-byte determinism under the same seed.
        let again = generate_mesh(&domain, &[], &sizes, &params).unwrap();
        prop_assert_eq!(&mesh.nodes, &again.nodes);
        prop_assert_eq!(&mesh.elements, &again.elements);
        prop_assert_eq!(&mesh.nodestrings, &again.nodestrings);

        // Lossless native round-trips.
        let f14 = fort14::format_fort14(&mesh).unwrap();
        let back = fort14::parse(&f14).unwrap();
        prop_assert_eq!(&mesh.nodes, &back.nodes);
        prop_assert_eq!(&mesh.z, &back.z);
        prop_assert_eq!(&mesh.elements, &back.elements);
        prop_assert_eq!(&mesh.nodestrings, &back.nodestrings);

        let g3 = gr3::format_gr3(&mesh).unwrap();
        let back = gr3::parse(&g3).unwrap();
        prop_assert_eq!(&mesh.nodes, &back.nodes);
        prop_assert_eq!(&mesh.z, &back.z);
        prop_assert_eq!(&mesh.elements, &back.elements);
        prop_assert_eq!(&mesh.nodestrings, &back.nodestrings);

        let t2 = twodm::format_2dm(&mesh).unwrap();
        let back = twodm::parse(&t2).unwrap();
        prop_assert_eq!(&mesh.nodes, &back.nodes);
        prop_assert_eq!(&mesh.z, &back.z);
        prop_assert_eq!(&mesh.elements, &back.elements);
        prop_assert_eq!(&mesh.nodestrings, &back.nodestrings);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(6))]

    #[test]
    fn bathymetry_smoothing_meets_rx0_and_is_deterministic(
        seed in 1u64..10_000,
        depth_scale in 1.0f64..100.0,
    ) {
        let nx = 6usize;
        let ny = 5usize;
        let mut nodes = Vec::new();
        for iy in 0..ny {
            for ix in 0..nx {
                nodes.push(Point::new((ix as f64) * 100.0, (iy as f64) * 100.0));
            }
        }
        let mut elements = Vec::new();
        for iy in 0..ny - 1 {
            for ix in 0..nx - 1 {
                let a = (iy * nx + ix) as u32;
                let b = a + 1;
                let c = a + nx as u32;
                let d = c + 1;
                elements.push([a, b, d]);
                elements.push([a, d, c]);
            }
        }
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let z: Vec<f64> = (0..nx * ny)
            .map(|_| -(0.5 + depth_scale * (1.0 + 6.0 * next())))
            .collect();
        let mut mesh = Mesh::new("prop", nodes, z.clone(), elements).unwrap();
        let cfl = mesh.quality(None).cfl_dt;
        prop_assert!(cfl.is_finite() && cfl > 0.0);

        let base_nodes = mesh.nodes.clone();
        let base_elements = mesh.elements.clone();
        let report = mesh.smooth_bathymetry(0.25, 2000).unwrap();
        prop_assert!(report.converged, "report={report:?}");
        let q = mesh.quality(None);
        prop_assert!(q.rx0 <= 0.25 + 1e-8, "rx0={}", q.rx0);
        prop_assert!(q.cfl_dt.is_finite() && q.cfl_dt > 0.0);
        prop_assert_eq!(&mesh.nodes, &base_nodes);
        prop_assert_eq!(&mesh.elements, &base_elements);
        prop_assert!(mesh.z.iter().all(|v| v.is_finite() && *v < 0.0));
        prop_assert!(mesh.validate().is_valid());

        let mut again = Mesh::new("prop", base_nodes, z, base_elements).unwrap();
        let report2 = again.smooth_bathymetry(0.25, 2000).unwrap();
        prop_assert_eq!(&again.z, &mesh.z);
        prop_assert_eq!(report2, report);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(5))]

    #[test]
    fn refinement_zones_meet_targets_and_gradient_limit(
        h_target in 40.0f64..100.0,
        buffer in 0.0f64..200.0,
        grade in 0.05f64..0.3,
    ) {
        let grid = SizeGrid::from_bounds(0.0, 0.0, 3_000.0, 3_000.0, 50.0).unwrap();
        let background = grid.constant_like(450.0);
        let poly = Polygon::new(square(1_000.0, 1_000.0, 800.0), vec![]);
        let line = vec![Point::new(2_400.0, 500.0), Point::new(2_400.0, 2_500.0)];
        let mut refined = refinement_zone_size(
            &grid,
            &background,
            std::slice::from_ref(&poly),
            std::slice::from_ref(&line),
            h_target,
            buffer,
        )
        .unwrap();
        refined.limit_gradient(grade, 1_000_000).unwrap();
        prop_assert!((refined.interpolate(Point::new(1_400.0, 1_400.0)) - h_target).abs() < 1e-6);
        prop_assert!((refined.interpolate(Point::new(2_400.0, 1_500.0)) - h_target).abs() < 1e-6);
        prop_assert!(refined.values.iter().all(|&v| v <= 450.0 + 1e-9));
        let nx = refined.nx();
        let ny = refined.ny();
        for iy in 0..ny {
            for ix in 0..nx {
                let idx = iy * nx + ix;
                if ix + 1 < nx {
                    let d = refined.x[ix + 1] - refined.x[ix];
                    prop_assert!(
                        (refined.values[idx + 1] - refined.values[idx]).abs()
                            <= grade * d + 1e-8
                    );
                }
                if iy + 1 < ny {
                    let d = refined.y[iy + 1] - refined.y[iy];
                    prop_assert!(
                        (refined.values[idx + nx] - refined.values[idx]).abs()
                            <= grade * d + 1e-8
                    );
                }
            }
        }
    }

    #[test]
    fn constraint_segments_are_preserved_and_deterministic(
        size in 8_000.0f64..12_000.0,
        seed in 0u64..100_000,
        fill in 0.9f64..1.15,
        y_frac in 0.3f64..0.7,
    ) {
        let domain = MultiPolygon::new(vec![Polygon::new(square(0.0, 0.0, size), vec![])]);
        let h0 = size / 10.0;
        let y = size * y_frac;
        let line = ConstraintPolyline::new(
            vec![
                Point::new(0.2 * size, y),
                Point::new(0.5 * size, y),
                Point::new(0.8 * size, y),
            ],
            "prop",
        );
        let params = MeshGenParams {
            max_iter: 10,
            seed,
            fill_factor: fill,
            max_points: 200_000,
            ..MeshGenParams::default()
        };
        let size_fn = |_p: Point| h0;
        let mesh = generate_mesh_with_constraints(
            &domain,
            &[],
            std::slice::from_ref(&line),
            &size_fn,
            &params,
        )
        .unwrap();
        prop_assert!(mesh.signed_areas().iter().all(|&a| a > 0.0));
        let report = mesh.validate();
        prop_assert!(report.is_valid(), "{:?}", report.errors);
        prop_assert_eq!(mesh.constraint_groups.len(), 1);
        prop_assert_eq!(mesh.constraint_groups[0].tag.as_str(), "prop");
        for &v in &mesh.constraint_groups[0].nodes {
            prop_assert!((mesh.nodes[v as usize].y - y).abs() < 1e-9);
        }
        let edges: BTreeSet<(u32, u32)> = mesh
            .elements
            .iter()
            .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
            .map(|(a, b)| (a.min(b), a.max(b)))
            .collect();
        let constraint_edges = mesh.constraint_edges();
        prop_assert!(!constraint_edges.is_empty());
        for edge in &constraint_edges {
            prop_assert!(edges.contains(edge), "missing constraint edge {edge:?}");
        }
        let again = generate_mesh_with_constraints(
            &domain,
            &[],
            std::slice::from_ref(&line),
            &size_fn,
            &params,
        )
        .unwrap();
        prop_assert_eq!(&mesh.nodes, &again.nodes);
        prop_assert_eq!(&mesh.elements, &again.elements);
        prop_assert_eq!(&mesh.constraint_groups, &again.constraint_groups);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(8))]

    #[test]
    fn nested_size_grid_gradient_across_patch_boundary_and_determinism(
        target_h in 100.0f64..250.0,
        grade in 0.12f64..0.4,
    ) {
        let mut base = SizeGrid::from_bounds(0.0, 0.0, 10_000.0, 10_000.0, 500.0).unwrap();
        base.sanitize(400.0);
        let mut patch = SizeGrid::from_bounds(1_000.0, 1_000.0, 9_000.0, 9_000.0, target_h).unwrap();
        let nx = patch.x.len();
        patch.values = vec![400.0; patch.x.len() * patch.y.len()];
        for (iy, &y) in patch.y.iter().enumerate() {
            for (ix, &x) in patch.x.iter().enumerate() {
                if (4_000.0..=6_000.0).contains(&x) && (4_000.0..=6_000.0).contains(&y) {
                    patch.values[iy * nx + ix] = target_h;
                }
            }
        }
        let mut nested = NestedSizeGrid::new(base.clone(), vec![patch.clone()]).unwrap();
        nested.synchronize_gradient(grade, 5_000_000).unwrap();
        let mut again = NestedSizeGrid::new(base, vec![patch]).unwrap();
        again.synchronize_gradient(grade, 5_000_000).unwrap();

        let lines: [((f64, f64), (f64, f64)); 4] = [
            ((200.0, 5_000.0), (2_200.0, 5_000.0)),
            ((7_800.0, 5_000.0), (9_800.0, 5_000.0)),
            ((5_000.0, 200.0), (5_000.0, 2_200.0)),
            ((5_000.0, 7_800.0), (5_000.0, 9_800.0)),
        ];
        for ((ax, ay), (bx, by)) in lines {
            let steps = 28usize;
            for step in 0..steps {
                let t0 = step as f64 / steps as f64;
                let t1 = (step + 1) as f64 / steps as f64;
                let p0 = Point::new(ax + (bx - ax) * t0, ay + (by - ay) * t0);
                let p1 = Point::new(ax + (bx - ax) * t1, ay + (by - ay) * t1);
                let h0 = nested.size_at(p0);
                let h1 = nested.size_at(p1);
                let dist = p0.distance(p1);
                prop_assert!(
                    (h0 - h1).abs() <= grade * dist + 1e-6 * h0.max(h1).max(1.0),
                    "gradient violation {h0} -> {h1} over {dist}"
                );
            }
        }
        for p in [
            Point::new(1_000.0, 5_000.0),
            Point::new(5_000.0, 5_000.0),
            Point::new(9_000.0, 5_000.0),
            Point::new(500.0, 5_000.0),
        ] {
            prop_assert!((nested.size_at(p) - again.size_at(p)).abs() <= 1e-12);
        }
    }
}
