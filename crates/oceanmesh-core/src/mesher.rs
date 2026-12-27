//! DistMesh-style force-equilibrium mesh generator over polygon domains.
//!
//! Boundary rings are resampled at the local size-function spacing and inserted
//! as constrained Delaunay edges. Interior nodes start from a deterministic
//! seeded variable-radius Poisson-disk distribution and relax under edge-length
//! spring forces plus a Laplacian regularizer. Every iteration retriangulates
//! with a constrained Delaunay triangulation and removes faces outside the water
//! domain, so islands and narrow passages stay conforming.

use std::collections::{BTreeMap, BTreeSet};

use rstar::{PointDistance, RTree, RTreeObject, AABB};
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};

use crate::error::{MeshError, Result};
use crate::geometry::{
    point_segment_distance, ring_area, ring_centroid, segments_intersect, signed_area, DomainIndex,
    MultiPolygon, Point, Polygon,
};
use crate::mesh::{CleanupParams, ConstraintGroup, Mesh};
use crate::sizing::SizeFn;

/// Parameters controlling mesh generation.
#[derive(Clone, Debug)]
pub struct MeshGenParams {
    /// Maximum number of force-equilibrium iterations.
    pub max_iter: usize,
    /// Deterministic PRNG seed for initial interior point placement.
    pub seed: u64,
    /// Minimum distance from the boundary as a fraction of local size.
    pub boundary_margin: f64,
    /// Minimum interior node separation as a fraction of local size.
    pub separation: f64,
    /// Spring-force relaxation weight.
    pub spring: f64,
    /// Laplacian regularizer weight.
    pub smoothing: f64,
    /// Maximum node displacement per iteration as a fraction of local size.
    pub max_step: f64,
    /// Convergence threshold on the normalized displacement.
    pub tolerance: f64,
    /// Number of consecutive converged iterations required before stopping.
    pub stable_iterations: usize,
    /// Minimum number of iterations before convergence can be declared.
    pub min_iterations: usize,
    /// Target edge length multiplier relative to the size function.
    pub fill_factor: f64,
    /// Safety cap on the estimated number of interior nodes.
    pub max_points: usize,
    /// Run topology/quality cleanup on the final mesh.
    pub cleanup: bool,
    /// Validate final topology and fail when non-manifold/inverted elements remain.
    pub validate_topology: bool,
    /// Cleanup settings.
    pub cleanup_params: CleanupParams,
    /// Mesh title.
    pub title: String,
    /// Optional labels corresponding to each open-boundary polyline.
    pub open_boundary_labels: Vec<Option<String>>,
}

impl Default for MeshGenParams {
    fn default() -> Self {
        Self {
            max_iter: 50,
            seed: 20_191_201,
            boundary_margin: 0.55,
            separation: 0.72,
            spring: 0.85,
            smoothing: 0.28,
            max_step: 0.28,
            tolerance: 0.012,
            stable_iterations: 3,
            min_iterations: 6,
            fill_factor: 1.0,
            max_points: 1_500_000,
            cleanup: true,
            validate_topology: true,
            cleanup_params: CleanupParams::default(),
            title: "oceanmesh-rs unstructured mesh".into(),
            open_boundary_labels: Vec::new(),
        }
    }
}

/// Internal hard-constraint polyline (breakwater, seawall, channel, etc.).
#[derive(Clone, Debug, PartialEq)]
pub struct ConstraintPolyline {
    pub points: Vec<Point>,
    pub tag: String,
}

impl ConstraintPolyline {
    pub fn new(points: Vec<Point>, tag: impl Into<String>) -> Self {
        Self {
            points,
            tag: tag.into(),
        }
    }
}

/// Progress event emitted during mesh generation.
#[derive(Clone, Debug)]
pub struct MeshProgress {
    pub stage: &'static str,
    pub iteration: usize,
    pub max_iterations: usize,
    pub displacement: f64,
    pub nodes: usize,
    pub elements: usize,
}

/// Mesh generator facade.
pub struct MeshGen;

impl MeshGen {
    /// Generate a mesh for `domain` using `size` and optional open-boundary polylines.
    pub fn generate(
        domain: &MultiPolygon,
        open_boundaries: &[Vec<Point>],
        size: &dyn SizeFn,
        params: &MeshGenParams,
    ) -> Result<Mesh> {
        generate_mesh(domain, open_boundaries, size, params)
    }

    /// Generate a mesh with internal hard-constraint polylines (PSLG breaklines).
    pub fn generate_with_constraints(
        domain: &MultiPolygon,
        open_boundaries: &[Vec<Point>],
        constraints: &[ConstraintPolyline],
        size: &dyn SizeFn,
        params: &MeshGenParams,
    ) -> Result<Mesh> {
        generate_mesh_with_constraints(domain, open_boundaries, constraints, size, params)
    }
}

/// Generate a mesh from a water-domain multipolygon and a sizing function.
pub fn generate_mesh(
    domain: &MultiPolygon,
    open_boundaries: &[Vec<Point>],
    size: &dyn SizeFn,
    params: &MeshGenParams,
) -> Result<Mesh> {
    generate_mesh_with_constraints(domain, open_boundaries, &[], size, params)
}

/// Generate a mesh with internal hard-constraint polylines (PSLG breaklines).
pub fn generate_mesh_with_constraints(
    domain: &MultiPolygon,
    open_boundaries: &[Vec<Point>],
    constraints_input: &[ConstraintPolyline],
    size: &dyn SizeFn,
    params: &MeshGenParams,
) -> Result<Mesh> {
    generate_mesh_with_constraints_progress(
        domain,
        open_boundaries,
        constraints_input,
        size,
        params,
        None,
    )
}

/// Generate a mesh with internal constraints and an optional progress callback.
#[allow(clippy::too_many_arguments)]
pub fn generate_mesh_with_constraints_progress(
    domain: &MultiPolygon,
    open_boundaries: &[Vec<Point>],
    constraints_input: &[ConstraintPolyline],
    size: &dyn SizeFn,
    params: &MeshGenParams,
    mut progress: Option<&mut dyn FnMut(&MeshProgress)>,
) -> Result<Mesh> {
    validate_params(params)?;
    let cleaned = clean_domain(domain)?;
    let bbox = cleaned
        .bbox()
        .ok_or_else(|| MeshError::Geometry("domain has no bounding box".into()))?;
    let scale = bbox.width().max(bbox.height()).max(1.0);
    let fallback_size = fallback_size(size, &bbox)?;
    let min_size = 1e-7 * scale;

    // 1. Resample fixed boundary rings at local spacing. Sub-grid islets and
    // boundary slivers are merged/dropped before building the CDT constraints;
    // the filter domain is updated to match so triangles are classified
    // against exactly the domain that was constrained.
    let (mut points, mut constraints, filter_domain) =
        resample_boundary(&cleaned, size, fallback_size, min_size, params.fill_factor)?;
    let index = DomainIndex::new(filter_domain);
    let boundary_count = points.len();
    if boundary_count < 3 {
        return Err(MeshError::Geometry(
            "domain boundary has fewer than 3 resampled nodes".into(),
        ));
    }

    // 1b. Resample internal hard constraints (PSLG breaklines) consistently
    // with the local size function and add them as CDT constraint edges.
    let mut constraint_groups: Vec<ConstraintGroup> = Vec::new();
    let mut constraint_segments: Vec<RingSegment> = Vec::new();
    let constraint_count = append_constraints(
        &mut points,
        &mut constraints,
        constraints_input,
        &index,
        size,
        fallback_size,
        min_size,
        params.fill_factor,
        &mut constraint_groups,
        &mut constraint_segments,
    )?;
    let first_movable = boundary_count + constraint_count;
    let constraint_tree = if constraint_segments.is_empty() {
        None
    } else {
        Some(RTree::bulk_load(constraint_segments))
    };
    let boundary_points = points.clone();

    if let Some(cb) = progress.as_deref_mut() {
        cb(&MeshProgress {
            stage: "resample",
            iteration: 0,
            max_iterations: params.max_iter,
            displacement: 0.0,
            nodes: points.len(),
            elements: 0,
        });
    }

    // 2. Estimate the target interior node count from the domain area.
    let estimated_total = estimate_node_count(&index, &bbox, size, fallback_size, min_size);
    let interior_target = (estimated_total - first_movable as f64).max(0.0);
    let max_interior = params.max_points.saturating_sub(first_movable);
    if interior_target > max_interior as f64 {
        return Err(MeshError::Meshing(format!(
            "estimated {estimated_total:.0} nodes exceeds max_points={}",
            params.max_points
        )));
    }
    let interior_target = interior_target.ceil() as usize;

    // 3. Adaptive Poisson-disk interior placement.
    let interior = poisson_interior(
        &index,
        &bbox,
        size,
        fallback_size,
        min_size,
        interior_target,
        params,
        constraint_tree.as_ref(),
    )?;
    points.extend(interior);
    if let Some(cb) = progress.as_deref_mut() {
        cb(&MeshProgress {
            stage: "poisson",
            iteration: 0,
            max_iterations: params.max_iter,
            displacement: 0.0,
            nodes: points.len(),
            elements: 0,
        });
    }

    // 4. Force-equilibrium iterations with constrained Delaunay retriangulation.

    let mut displacement = f64::INFINITY;
    let mut stable = 0usize;
    let mut cached_elements: Vec<[u32; 3]> = Vec::new();
    for iteration in 0..params.max_iter {
        if iteration % 2 == 0 || cached_elements.is_empty() {
            cached_elements = triangulate(&points, &constraints, &index)?;
            if cached_elements.is_empty() {
                return Err(MeshError::Meshing(
                    "triangulation produced no elements inside the domain".into(),
                ));
            }
        }
        let (updated, max_disp) = relax_step(
            &points,
            &boundary_points,
            first_movable,
            &cached_elements,
            &index,
            size,
            fallback_size,
            min_size,
            params,
            constraint_tree.as_ref(),
        );
        points = updated;
        displacement = max_disp;
        if max_disp < params.tolerance {
            stable += 1;
        } else {
            stable = 0;
        }
        if let Some(cb) = progress.as_deref_mut() {
            cb(&MeshProgress {
                stage: "relax",
                iteration: iteration + 1,
                max_iterations: params.max_iter,
                displacement: max_disp,
                nodes: points.len(),
                elements: cached_elements.len(),
            });
        }
        if iteration + 1 >= params.min_iterations && stable >= params.stable_iterations {
            break;
        }
    }
    if max_disp_never_updated(displacement) {
        return Err(MeshError::Meshing(
            "mesh relaxation did not produce a valid triangulation".into(),
        ));
    }

    // 5. Final triangulation and cleanup.
    let elements = triangulate(&points, &constraints, &index)?;
    if elements.is_empty() {
        return Err(MeshError::Meshing(
            "final triangulation produced no elements".into(),
        ));
    }
    let n_points = points.len();
    let mesh_z = vec![0.0; n_points];
    let mut mesh =
        Mesh::new(params.title.clone(), points, mesh_z, elements).map_err(MeshError::Meshing)?;
    mesh.constraint_groups = constraint_groups;
    if params.cleanup {
        mesh.cleanup(&params.cleanup_params);
    }
    mesh.assign_nodestrings_from_open_boundaries_labeled(
        open_boundaries,
        &params.open_boundary_labels,
    );
    if params.validate_topology {
        let report = mesh.validate();
        if !report.is_valid() {
            return Err(MeshError::Topology(format!(
                "generated mesh failed topology validation: {}",
                report.errors.join("; ")
            )));
        }
    }
    if let Some(cb) = progress {
        cb(&MeshProgress {
            stage: "finalize",
            iteration: params.max_iter,
            max_iterations: params.max_iter,
            displacement: displacement.min(f64::MAX),
            nodes: mesh.nodes.len(),
            elements: mesh.elements.len(),
        });
    }
    let _ = boundary_count;
    Ok(mesh)
}

fn max_disp_never_updated(displacement: f64) -> bool {
    displacement.is_infinite()
}

fn validate_params(params: &MeshGenParams) -> Result<()> {
    if params.fill_factor <= 0.0 || !params.fill_factor.is_finite() {
        return Err(MeshError::InvalidInput(
            "fill_factor must be positive and finite".into(),
        ));
    }
    if params.separation <= 0.0 || params.boundary_margin < 0.0 {
        return Err(MeshError::InvalidInput(
            "separation must be positive and boundary_margin non-negative".into(),
        ));
    }
    if params.max_step <= 0.0 || !params.max_step.is_finite() {
        return Err(MeshError::InvalidInput(
            "max_step must be positive and finite".into(),
        ));
    }
    Ok(())
}

fn clean_domain(domain: &MultiPolygon) -> Result<MultiPolygon> {
    if domain.is_empty() {
        return Err(MeshError::Geometry("domain contains no polygons".into()));
    }
    let mut polygons = Vec::with_capacity(domain.polygons.len());
    for (i, poly) in domain.polygons.iter().enumerate() {
        if poly.exterior.len() < 3 {
            return Err(MeshError::Geometry(format!(
                "polygon {i} exterior ring has fewer than 3 points"
            )));
        }
        let cleaned = Polygon::new(poly.exterior.clone(), poly.holes.clone());
        if cleaned.exterior.len() < 3 {
            return Err(MeshError::Geometry(format!(
                "polygon {i} exterior ring collapses after cleaning"
            )));
        }
        let mut holes = Vec::new();
        for (j, hole) in cleaned.holes.iter().enumerate() {
            if hole.len() < 3 {
                return Err(MeshError::Geometry(format!(
                    "polygon {i} hole {j} has fewer than 3 points"
                )));
            }
            holes.push(hole.clone());
        }
        polygons.push(Polygon::new(cleaned.exterior, holes));
    }
    Ok(MultiPolygon::new(polygons))
}

fn sample_size(size: &dyn SizeFn, p: Point, fallback: f64, min_size: f64) -> f64 {
    let h = size.size_at(p);
    if h.is_finite() && h > 0.0 {
        h.max(min_size)
    } else {
        fallback.max(min_size)
    }
}

fn fallback_size(size: &dyn SizeFn, bbox: &crate::geometry::BBox) -> Result<f64> {
    let center = bbox.center();
    let probes = [
        center,
        Point::new(bbox.min_x, center.y),
        Point::new(bbox.max_x, center.y),
        Point::new(center.x, bbox.min_y),
        Point::new(center.x, bbox.max_y),
    ];
    let mut values: Vec<f64> = probes
        .iter()
        .map(|&p| size.size_at(p))
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if values.is_empty() {
        return Err(MeshError::InvalidInput(
            "size function returned no finite positive values".into(),
        ));
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Ok(values[values.len() / 2])
}

#[derive(Clone, Copy, Debug)]
struct RingSegment {
    a: Point,
    b: Point,
}

impl RTreeObject for RingSegment {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners(
            [self.a.x.min(self.b.x), self.a.y.min(self.b.y)],
            [self.a.x.max(self.b.x), self.a.y.max(self.b.y)],
        )
    }
}

impl PointDistance for RingSegment {
    fn distance_2(&self, point: &[f64; 2]) -> f64 {
        let d = point_segment_distance(Point::new(point[0], point[1]), self.a, self.b);
        d * d
    }
}

fn insert_ring_segments(tree: &mut RTree<RingSegment>, ring: &[Point]) {
    let n = ring.len();
    for i in 0..n {
        tree.insert(RingSegment {
            a: ring[i],
            b: ring[(i + 1) % n],
        });
    }
}

fn ring_is_simple(ring: &[Point]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = ring[j];
            let d = ring[(j + 1) % n];
            if segments_intersect(a, b, c, d) {
                return false;
            }
        }
    }
    true
}

fn edge_clear_in_ring(ring: &[Point], u: usize, v: usize) -> bool {
    let n = ring.len();
    let a = ring[u];
    let b = ring[v];
    for k in 0..n {
        let k2 = (k + 1) % n;
        if k == u || k2 == u || k == v || k2 == v {
            continue;
        }
        if segments_intersect(a, b, ring[k], ring[k2]) {
            return false;
        }
    }
    true
}

fn merge_close_ring(pts: &mut Vec<Point>, local_h: &dyn Fn(Point) -> f64, min_vertices: usize) {
    let mut progress = true;
    while progress && pts.len() > min_vertices {
        progress = false;
        let mut i = 0;
        while i < pts.len() && pts.len() > min_vertices {
            let n = pts.len();
            let prev = (i + n - 1) % n;
            let next = (i + 1) % n;
            let tol = 0.60 * local_h(pts[i]);
            if pts[prev].distance(pts[i]) < tol
                && pts[prev].distance(pts[next]) > 1e-9
                && edge_clear_in_ring(pts, prev, next)
            {
                pts.remove(i);
                progress = true;
            } else {
                i += 1;
            }
        }
    }
}

fn resample_ring(
    ring: &[Point],
    size: &dyn SizeFn,
    fallback: f64,
    min_size: f64,
    fill_factor: f64,
    min_vertices: usize,
) -> Vec<Point> {
    let n_ring = ring.len();
    let mut sampled: Vec<Point> = Vec::new();
    for i in 0..n_ring {
        let a = ring[i];
        let b = ring[(i + 1) % n_ring];
        let len = a.distance(b);
        if len <= 0.0 {
            continue;
        }
        let mid = a.midpoint(b);
        let h_mid = sample_size(size, mid, fallback, min_size) * fill_factor;
        let count = ((len / h_mid).ceil() as usize).clamp(1, 2_000_000);
        for k in 0..count {
            let t = k as f64 / count as f64;
            sampled.push(Point::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t));
        }
    }

    let local_h = |p: Point| sample_size(size, p, fallback, min_size) * fill_factor;

    let mut merged = sampled;
    merge_close_ring(&mut merged, &local_h, min_vertices);
    // Resolve sub-grid boundary self-approaches (pinches, needles, tiny
    // loops): whenever two non-adjacent boundary vertices are closer than
    // 20% of the local target spacing, shortcut the shorter arc between them.
    // This avoids non-manifold pinch vertices and long sliver triangles.
    let max_shortcut_passes = merged.len().saturating_mul(4).max(64);
    for _ in 0..max_shortcut_passes {
        let n = merged.len();
        if n <= 4 {
            break;
        }
        let mut shortcut: Option<Vec<Point>> = None;
        let hs: Vec<f64> = merged.iter().map(|&p| local_h(p)).collect();
        'outer: for i in 0..n {
            let hi = hs[i];
            for j in (i + 2)..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                let threshold = 0.50 * hi.min(hs[j]);
                let d = merged[i].distance(merged[j]);
                if d >= threshold {
                    continue;
                }
                let arc1: f64 = (i..j).map(|k| merged[k].distance(merged[k + 1])).sum();
                let total: f64 = (0..n)
                    .map(|k| merged[k].distance(merged[(k + 1) % n]))
                    .sum();
                let arc2 = total - arc1;
                let arc1_shorter = arc1 <= arc2;
                let (next, new_u, new_v) = if arc1_shorter {
                    // Keep i and the prefix; drop the strictly shorter forward
                    // arc together with its terminal vertex j.
                    let mut next: Vec<Point> = merged[..=i].to_vec();
                    next.extend_from_slice(&merged[j + 1..]);
                    let len = next.len();
                    (next, i, (i + 1) % len)
                } else {
                    // Drop the wrap-around arc together with vertex i; keep j
                    // and the forward arc i+1..=j as the new ring.
                    let next = merged[i + 1..=j].to_vec();
                    let len = next.len();
                    (next, len - 1, 0)
                };
                if next.len() < 3 || !edge_clear_in_ring(&next, new_u, new_v) {
                    continue;
                }
                shortcut = Some(next);
                break 'outer;
            }
        }
        let Some(next) = shortcut else {
            break;
        };
        merged = next;
        merge_close_ring(&mut merged, &local_h, min_vertices);
    }
    merge_close_ring(&mut merged, &local_h, min_vertices);
    merged
}

fn resample_boundary(
    domain: &MultiPolygon,
    size: &dyn SizeFn,
    fallback: f64,
    min_size: f64,
    fill_factor: f64,
) -> Result<(Vec<Point>, Vec<[usize; 2]>, MultiPolygon)> {
    let mut points: Vec<Point> = Vec::new();
    let mut constraints: Vec<[usize; 2]> = Vec::new();
    let mut filter_polygons: Vec<Polygon> = Vec::with_capacity(domain.polygons.len());
    let coord_scale = domain
        .bbox()
        .map(|b| b.width().max(b.height()).max(1.0))
        .unwrap_or(1.0);
    let mut seen_points: BTreeMap<(i64, i64), Vec<Point>> = BTreeMap::new();
    for poly in &domain.polygons {
        // Drop water components too small to hold even a single element at
        // their local target spacing (tiny DEM ponds, isolated wet pixels).
        let sample_point = ring_centroid(&poly.exterior).unwrap_or_else(|| {
            let mut b = poly
                .bbox()
                .unwrap_or(crate::geometry::BBox::new(0.0, 0.0, 0.0, 0.0));
            if !b.min_x.is_finite() {
                b = crate::geometry::BBox::new(0.0, 0.0, 0.0, 0.0);
            }
            b.center()
        });
        let h_poly = sample_size(size, sample_point, fallback, min_size) * fill_factor;
        if poly.area() < 0.25 * h_poly * h_poly {
            continue;
        }
        let exterior = resample_ring(&poly.exterior, size, fallback, min_size, fill_factor, 3);
        if exterior.len() < 3 || !ring_is_simple(&exterior) {
            return Err(MeshError::Geometry(
                "exterior boundary ring resampled to an invalid or self-intersecting ring".into(),
            ));
        }
        if ring_area(&exterior) < 0.25 * h_poly * h_poly {
            continue;
        }
        // Drop sub-grid holes and holes separated from the exterior/other
        // islands by less than 20% of the local target spacing. Such gaps
        // cannot be meshed without sliver triangles; dropping the hole treats
        // the gap as unresolved land, shrinking the water domain slightly.
        let mut proximity_tree: RTree<RingSegment> = RTree::new();
        insert_ring_segments(&mut proximity_tree, &exterior);
        let mut kept_holes: Vec<Vec<Point>> = Vec::new();
        for hole in &poly.holes {
            // Holes may merge down to two vertices so sub-grid islands are
            // dropped instead of leaving short-edge boundary slivers.
            let merged = resample_ring(hole, size, fallback, min_size, fill_factor, 2);
            if merged.len() < 3 || !ring_is_simple(&merged) {
                continue;
            }
            let centroid = merged
                .iter()
                .fold(Point::new(0.0, 0.0), |acc, p| acc.add(*p))
                .scale(1.0 / merged.len() as f64);
            let h_here = sample_size(size, centroid, fallback, min_size) * fill_factor;
            if ring_area(&merged) < 0.25 * h_here * h_here {
                continue;
            }
            let min_gap = merged
                .iter()
                .map(|p| {
                    proximity_tree
                        .nearest_neighbor(&[p.x, p.y])
                        .map_or(f64::INFINITY, |seg| {
                            point_segment_distance(*p, seg.a, seg.b)
                        })
                })
                .fold(f64::INFINITY, f64::min);
            if min_gap < 0.45 * h_here {
                continue;
            }
            insert_ring_segments(&mut proximity_tree, &merged);
            kept_holes.push(merged);
        }
        let mut rings_to_emit: Vec<Vec<Point>> = Vec::with_capacity(1 + kept_holes.len());
        rings_to_emit.push(exterior);
        rings_to_emit.extend(kept_holes);
        for ring in &mut rings_to_emit {
            dedup_ring_points(
                ring,
                &mut seen_points,
                size,
                fallback,
                min_size,
                fill_factor,
                coord_scale,
            );
        }
        for ring in &rings_to_emit {
            let ring_start = points.len();
            points.extend_from_slice(ring);
            let ring_end = points.len();
            for idx in ring_start..ring_end - 1 {
                constraints.push([idx, idx + 1]);
            }
            constraints.push([ring_end - 1, ring_start]);
        }
        filter_polygons.push(Polygon::new(
            rings_to_emit[0].clone(),
            rings_to_emit[1..].to_vec(),
        ));
    }
    Ok((points, constraints, MultiPolygon::new(filter_polygons)))
}

#[allow(clippy::too_many_arguments)]
fn dedup_ring_points(
    ring: &mut [Point],
    seen: &mut BTreeMap<(i64, i64), Vec<Point>>,
    size: &dyn SizeFn,
    fallback: f64,
    min_size: f64,
    fill_factor: f64,
    coord_scale: f64,
) {
    let dup_tol = 1e-9 * coord_scale.max(1.0);
    let cell = dup_tol.max(1e-12);
    let n = ring.len();
    if n == 0 {
        return;
    }
    for i in 0..n {
        let mut p = ring[i];
        for _ in 0..16 {
            let cx = (p.x / cell).round() as i64;
            let cy = (p.y / cell).round() as i64;
            let mut collision = false;
            'search: for dx in -1..=1 {
                for dy in -1..=1 {
                    if let Some(existing) = seen.get(&(cx + dx, cy + dy)) {
                        for q in existing {
                            if q.distance(p) <= dup_tol {
                                collision = true;
                                break 'search;
                            }
                        }
                    }
                }
            }
            if !collision {
                break;
            }
            let next = ring[(i + 1) % n];
            let prev = ring[(i + n - 1) % n];
            let step =
                (1e-4 * sample_size(size, p, fallback, min_size) * fill_factor).max(10.0 * dup_tol);
            let dir = if p.distance(next) > 1e-12 {
                next.sub(p).scale(1.0 / p.distance(next))
            } else if p.distance(prev) > 1e-12 {
                prev.sub(p).scale(1.0 / p.distance(prev))
            } else {
                Point::new(1.0, 0.0)
            };
            p = p.add(dir.scale(step));
        }
        ring[i] = p;
        let cx = (p.x / cell).round() as i64;
        let cy = (p.y / cell).round() as i64;
        seen.entry((cx, cy)).or_default().push(p);
    }
}

fn resample_constraint(
    line: &[Point],
    closed: bool,
    size: &dyn SizeFn,
    fallback: f64,
    min_size: f64,
    fill_factor: f64,
) -> Vec<Point> {
    let m = line.len();
    if m < 2 {
        return Vec::new();
    }
    let segment_count = if closed { m } else { m - 1 };
    let mut sampled: Vec<Point> = Vec::new();
    for seg in 0..segment_count {
        let a = line[seg];
        let b = line[(seg + 1) % m];
        let len = a.distance(b);
        if len <= 0.0 {
            continue;
        }
        let mid = a.midpoint(b);
        let h_mid = sample_size(size, mid, fallback, min_size) * fill_factor;
        let count = ((len / h_mid.max(min_size)).ceil() as usize).clamp(1, 2_000_000);
        for k in 0..count {
            let t = k as f64 / count as f64;
            sampled.push(Point::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t));
        }
    }
    if !closed {
        if let Some(&last) = line.last() {
            sampled.push(last);
        }
    }
    let mut dedup: Vec<Point> = Vec::with_capacity(sampled.len());
    for p in sampled {
        if dedup.last().is_none_or(|q: &Point| p.distance(*q) > 1e-12) {
            dedup.push(p);
        }
    }
    if closed && dedup.len() > 1 && dedup[0].distance(*dedup.last().unwrap()) <= 1e-12 {
        dedup.pop();
    }
    dedup
}

#[allow(clippy::too_many_arguments)]
fn append_constraints(
    points: &mut Vec<Point>,
    constraints: &mut Vec<[usize; 2]>,
    input: &[ConstraintPolyline],
    index: &DomainIndex,
    size: &dyn SizeFn,
    fallback: f64,
    min_size: f64,
    fill_factor: f64,
    groups: &mut Vec<ConstraintGroup>,
    safety_segments: &mut Vec<RingSegment>,
) -> Result<usize> {
    if input.is_empty() {
        return Ok(0);
    }
    let scale = points
        .iter()
        .map(|p| p.x.abs().max(p.y.abs()))
        .fold(1.0_f64, f64::max);
    let boundary_tol = 1e-9 * scale;
    let boundary_edges: Vec<(Point, Point)> = constraints
        .iter()
        .map(|&[a, b]| (points[a], points[b]))
        .collect();
    let mut previous_edges: Vec<(Point, Point)> = Vec::new();
    let mut added_total = 0usize;
    for (ci, line) in input.iter().enumerate() {
        let mut clean: Vec<Point> = Vec::new();
        for &p in &line.points {
            if !(p.x.is_finite() && p.y.is_finite()) {
                return Err(MeshError::Geometry(format!(
                    "constraint {ci} contains non-finite coordinates"
                )));
            }
            if clean.last().is_none_or(|q: &Point| p.distance(*q) > 0.0) {
                clean.push(p);
            }
        }
        let mut closed = false;
        if clean.len() >= 2 && clean[0].distance(*clean.last().unwrap()) <= 1e-12 * scale.max(1.0) {
            clean.pop();
            closed = true;
        }
        let min_points = if closed { 3 } else { 2 };
        if clean.len() < min_points {
            return Err(MeshError::Geometry(format!(
                "constraint {ci} requires at least {min_points} distinct points"
            )));
        }
        let resampled = resample_constraint(&clean, closed, size, fallback, min_size, fill_factor);
        if resampled.len() < min_points {
            return Err(MeshError::Geometry(format!(
                "constraint {ci} collapsed during resampling"
            )));
        }
        for &p in &resampled {
            if !index.contains_inclusive(p) || index.boundary_distance(p) <= boundary_tol {
                return Err(MeshError::Geometry(format!(
                    "constraint {ci} must lie strictly inside the water domain"
                )));
            }
        }
        let mut seg_pairs: Vec<(usize, usize)> =
            (0..resampled.len() - 1).map(|i| (i, i + 1)).collect();
        if closed {
            seg_pairs.push((resampled.len() - 1, 0));
        }
        for (si, &(i, j)) in seg_pairs.iter().enumerate() {
            let (a, b) = (resampled[i], resampled[j]);
            for &(c, d) in &boundary_edges {
                if segments_intersect(a, b, c, d) {
                    return Err(MeshError::Geometry(format!(
                        "constraint {ci} intersects the domain boundary"
                    )));
                }
            }
            for &(c, d) in &previous_edges {
                if segments_intersect(a, b, c, d) {
                    return Err(MeshError::Geometry(format!(
                        "constraint {ci} intersects another constraint"
                    )));
                }
            }
            for (sj, &(k, l)) in seg_pairs.iter().enumerate() {
                if sj <= si + 1 {
                    continue;
                }
                if closed && si == 0 && sj == seg_pairs.len() - 1 {
                    continue;
                }
                if segments_intersect(a, b, resampled[k], resampled[l]) {
                    return Err(MeshError::Geometry(format!(
                        "constraint {ci} self-intersects"
                    )));
                }
            }
        }
        let start = points.len();
        points.extend_from_slice(&resampled);
        let end = points.len();
        let nodes: Vec<u32> = (start..end).map(|v| v as u32).collect();
        let edges_before = constraints.len();
        for w in nodes.windows(2) {
            constraints.push([w[0] as usize, w[1] as usize]);
            safety_segments.push(RingSegment {
                a: points[w[0] as usize],
                b: points[w[1] as usize],
            });
        }
        if closed {
            let last = *nodes.last().unwrap() as usize;
            constraints.push([last, start]);
            safety_segments.push(RingSegment {
                a: points[last],
                b: points[start],
            });
        }
        for &[u, v] in &constraints[edges_before..] {
            previous_edges.push((points[u], points[v]));
        }
        let tag = if line.tag.trim().is_empty() {
            format!("constraint_{ci}")
        } else {
            line.tag.clone()
        };
        groups.push(ConstraintGroup { tag, nodes, closed });
        added_total += resampled.len();
    }
    Ok(added_total)
}

fn estimate_node_count(
    index: &DomainIndex,
    bbox: &crate::geometry::BBox,
    size: &dyn SizeFn,
    fallback: f64,
    min_size: f64,
) -> f64 {
    let n = 192usize;
    let cell_w = bbox.width() / n as f64;
    let cell_h = bbox.height() / n as f64;
    let cell_area = cell_w * cell_h;
    let mut total = 0.0;
    for j in 0..n {
        let y = bbox.min_y + (j as f64 + 0.5) * cell_h;
        for i in 0..n {
            let x = bbox.min_x + (i as f64 + 0.5) * cell_w;
            let p = Point::new(x, y);
            if !index.contains_inclusive(p) {
                continue;
            }
            let h = sample_size(size, p, fallback, min_size);
            total += cell_area / (0.866_025_403_784_438_6 * h * h);
        }
    }
    total.max(4.0)
}

#[derive(Clone, Copy, Debug)]
struct IndexedNode {
    p: Point,
    h: f64,
}

impl RTreeObject for IndexedNode {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_point([self.p.x, self.p.y])
    }
}

impl PointDistance for IndexedNode {
    fn distance_2(&self, point: &[f64; 2]) -> f64 {
        let dx = self.p.x - point[0];
        let dy = self.p.y - point[1];
        dx * dx + dy * dy
    }
}

#[allow(clippy::too_many_arguments)]
fn poisson_interior(
    index: &DomainIndex,
    bbox: &crate::geometry::BBox,
    size: &dyn SizeFn,
    fallback: f64,
    min_size: f64,
    target: usize,
    params: &MeshGenParams,
    constraint_tree: Option<&RTree<RingSegment>>,
) -> Result<Vec<Point>> {
    if target == 0 {
        return Ok(Vec::new());
    }
    let mut rng = SplitMix64::new(params.seed);
    let mut tree: RTree<IndexedNode> = RTree::new();
    let mut accepted: Vec<Point> = Vec::with_capacity(target);
    let max_attempts = target.saturating_mul(60).saturating_add(50_000);
    let mut attempts = 0usize;
    while accepted.len() < target && attempts < max_attempts {
        attempts += 1;
        let x = bbox.min_x + rng.unit() * bbox.width();
        let y = bbox.min_y + rng.unit() * bbox.height();
        let p = Point::new(x, y);
        if !index.contains_inclusive(p) {
            continue;
        }
        let h = sample_size(size, p, fallback, min_size);
        if index.boundary_distance(p) < params.boundary_margin * h {
            continue;
        }
        if let Some(tree) = constraint_tree {
            let too_close = tree.nearest_neighbor(&[x, y]).is_some_and(|seg| {
                point_segment_distance(p, seg.a, seg.b) < params.boundary_margin * h
            });
            if too_close {
                continue;
            }
        }
        let sep = params.separation;
        if let Some(nearest) = tree.nearest_neighbor(&[x, y]) {
            let d = p.distance(nearest.p);
            let required = sep * h.min(nearest.h);
            if d < required {
                continue;
            }
        }
        tree.insert(IndexedNode { p, h });
        accepted.push(p);
    }
    Ok(accepted)
}

fn triangulate(
    points: &[Point],
    constraints: &[[usize; 2]],
    index: &DomainIndex,
) -> Result<Vec<[u32; 3]>> {
    let vertices: Vec<Point2<f64>> = points.iter().map(|p| Point2::new(p.x, p.y)).collect();
    let mut conflicts: Vec<[usize; 2]> = Vec::new();
    let cdt = ConstrainedDelaunayTriangulation::<Point2<f64>>::try_bulk_load_cdt(
        vertices,
        constraints.to_vec(),
        |edge| conflicts.push(edge),
    )
    .map_err(|e| MeshError::Meshing(format!("constrained Delaunay failed: {e:?}")))?;
    if !conflicts.is_empty() {
        let details: Vec<String> = conflicts
            .iter()
            .take(4)
            .map(|[a, b]| {
                format!(
                    "[{a},{b}] ({:.3},{:.3})->({:.3},{:.3})",
                    points[*a].x, points[*a].y, points[*b].x, points[*b].y
                )
            })
            .collect();
        return Err(MeshError::Meshing(format!(
            "constrained Delaunay encountered {} conflicting constraint edge(s): {}",
            conflicts.len(),
            details.join("; ")
        )));
    }

    let mut pos_to_index: BTreeMap<(u64, u64), u32> = BTreeMap::new();
    for (i, p) in points.iter().enumerate() {
        let x = if p.x == 0.0 { 0.0 } else { p.x };
        let y = if p.y == 0.0 { 0.0 } else { p.y };
        pos_to_index
            .entry((x.to_bits(), y.to_bits()))
            .or_insert(i as u32);
    }

    let coord_scale = points
        .iter()
        .map(|p| p.x.abs().max(p.y.abs()))
        .fold(1.0_f64, f64::max);
    let area_eps = 1e-12 * coord_scale * coord_scale;
    let mut elements: Vec<[u32; 3]> = Vec::new();
    for face in cdt.inner_faces() {
        let verts = face.vertices();
        let mut tri = [0u32; 3];
        for (k, v) in verts.iter().enumerate() {
            let pos = v.position();
            let x = if pos.x == 0.0 { 0.0 } else { pos.x };
            let y = if pos.y == 0.0 { 0.0 } else { pos.y };
            tri[k] = *pos_to_index
                .get(&(x.to_bits(), y.to_bits()))
                .ok_or_else(|| {
                    MeshError::Meshing(
                        "constrained Delaunay vertex could not be mapped back to input node".into(),
                    )
                })?;
        }
        let a = points[tri[0] as usize];
        let b = points[tri[1] as usize];
        let c = points[tri[2] as usize];
        let mut area = signed_area(a, b, c);
        if !area.is_finite() || area.abs() <= area_eps {
            continue;
        }
        let centroid = Point::new((a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0);
        if !index.contains_inclusive(centroid) {
            // For faces straddling a constraint the centroid is still well
            // defined; constrained edges prevent any true straddling.
            continue;
        }
        if area < 0.0 {
            tri.swap(1, 2);
            area = -area;
        }
        let _ = area;
        elements.push(canonical_triangle(tri));
    }
    elements.sort_unstable();
    let mut covered: BTreeSet<(u32, u32)> = BTreeSet::new();
    for tri in &elements {
        for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            covered.insert(if u < v { (u, v) } else { (v, u) });
        }
    }
    let missing_pairs: Vec<[usize; 2]> = constraints
        .iter()
        .copied()
        .filter(|[a, b]| {
            let (u, v) = (*a as u32, *b as u32);
            let key = if u < v { (u, v) } else { (v, u) };
            !covered.contains(&key)
        })
        .collect();
    if !missing_pairs.is_empty() {
        let details: Vec<String> = missing_pairs
            .iter()
            .take(4)
            .map(|&[a, b]| {
                format!(
                    "[{a},{b}] ({:.3},{:.3})->({:.3},{:.3})",
                    points[a].x, points[a].y, points[b].x, points[b].y
                )
            })
            .collect();
        return Err(MeshError::Meshing(format!(
            "constrained Delaunay dropped or split {} of {} boundary constraints; first pairs: {}; num_constraints={}",
            missing_pairs.len(),
            constraints.len(),
            details.join("; "),
            cdt.num_constraints()
        )));
    }
    Ok(elements)
}

fn canonical_triangle(mut tri: [u32; 3]) -> [u32; 3] {
    let min_pos = if tri[1] <= tri[0] && tri[1] <= tri[2] {
        1
    } else if tri[2] <= tri[0] && tri[2] <= tri[1] {
        2
    } else {
        0
    };
    match min_pos {
        1 => {
            tri = [tri[1], tri[2], tri[0]];
        }
        2 => {
            tri = [tri[2], tri[0], tri[1]];
        }
        _ => {}
    }
    tri
}

#[allow(clippy::too_many_arguments)]
fn relax_step(
    points: &[Point],
    _boundary_points: &[Point],
    first_movable: usize,
    elements: &[[u32; 3]],
    index: &DomainIndex,
    size: &dyn SizeFn,
    fallback: f64,
    min_size: f64,
    params: &MeshGenParams,
    constraint_tree: Option<&RTree<RingSegment>>,
) -> (Vec<Point>, f64) {
    let n = points.len();
    let mut edges: Vec<(u32, u32)> = Vec::with_capacity(elements.len() * 3 / 2);
    for tri in elements {
        for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            edges.push(if u < v { (u, v) } else { (v, u) });
        }
    }
    edges.sort_unstable();
    edges.dedup();

    let mut fx = vec![0.0; n];
    let mut fy = vec![0.0; n];
    let mut nx_sum = vec![0.0; n];
    let mut ny_sum = vec![0.0; n];
    let mut valence = vec![0u32; n];

    for &(u, v) in &edges {
        let a = points[u as usize];
        let b = points[v as usize];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len = (dx * dx + dy * dy).sqrt();
        if len <= f64::MIN_POSITIVE {
            continue;
        }
        let mid = a.midpoint(b);
        let h_mid = sample_size(size, mid, fallback, min_size) * params.fill_factor;
        let l0 = h_mid.max(min_size);
        let strain = (len - l0) / l0;
        let clamped = strain.clamp(-0.6, 0.6);
        // Force on u pulls toward v when the edge is too long, pushes away when short.
        let coef = clamped * len;
        let ux = coef * dx / len;
        let uy = coef * dy / len;
        if (u as usize) >= first_movable {
            fx[u as usize] += ux;
            fy[u as usize] += uy;
            nx_sum[u as usize] += b.x;
            ny_sum[u as usize] += b.y;
            valence[u as usize] += 1;
        }
        if (v as usize) >= first_movable {
            fx[v as usize] -= ux;
            fy[v as usize] -= uy;
            nx_sum[v as usize] += a.x;
            ny_sum[v as usize] += a.y;
            valence[v as usize] += 1;
        }
    }

    let mut updated = points.to_vec();
    let mut max_disp = 0.0_f64;
    for i in first_movable..n {
        let val = valence[i];
        if val == 0 {
            continue;
        }
        let p = points[i];
        let h = sample_size(size, p, fallback, min_size) * params.fill_factor;
        let inv = 1.0 / val as f64;
        let centroid = Point::new(nx_sum[i] * inv, ny_sum[i] * inv);
        let mut ddx = params.spring * fx[i] * inv + params.smoothing * (centroid.x - p.x);
        let mut ddy = params.spring * fy[i] * inv + params.smoothing * (centroid.y - p.y);
        let dlen = (ddx * ddx + ddy * ddy).sqrt();
        let max_allowed = params.max_step * h;
        if dlen > max_allowed && dlen > 0.0 {
            let s = max_allowed / dlen;
            ddx *= s;
            ddy *= s;
        }
        // Try full step, then damped steps, keeping the node inside the domain
        // and away from boundary slivers.
        let safety = params.boundary_margin.max(0.45) * h;
        let mut moved = false;
        for damp in [1.0, 0.5, 0.25] {
            let cand = Point::new(p.x + ddx * damp, p.y + ddy * damp);
            if !(index.contains_inclusive(cand) && index.boundary_distance(cand) >= safety) {
                continue;
            }
            if let Some(tree) = constraint_tree {
                let too_close = tree
                    .nearest_neighbor(&[cand.x, cand.y])
                    .is_some_and(|seg| point_segment_distance(cand, seg.a, seg.b) < safety);
                if too_close {
                    continue;
                }
            }
            updated[i] = cand;
            let step = (ddx * damp).hypot(ddy * damp);
            max_disp = max_disp.max(step / h.max(min_size));
            moved = true;
            break;
        }
        let _ = moved;
    }
    (updated, max_disp)
}

/// SplitMix64 deterministic PRNG.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}

/// Inspect whether a mesh's boundary edges lie on a set of open-boundary lines.
pub fn classify_open_edges(
    mesh: &Mesh,
    open_boundaries: &[Vec<Point>],
    tolerance: f64,
) -> Vec<(u32, u32, bool)> {
    let segments: Vec<(Point, Point)> = open_boundaries
        .iter()
        .flat_map(|line| line.windows(2).map(|w| (w[0], w[1])))
        .collect();
    let mut out = Vec::new();
    for (a, b) in mesh.boundary_edges() {
        let mid = mesh.nodes[a as usize].midpoint(mesh.nodes[b as usize]);
        let is_open = segments
            .iter()
            .any(|&(p, q)| point_segment_distance(mid, p, q) <= tolerance);
        out.push((a, b, is_open));
    }
    out
}

#[allow(dead_code)]
fn unique_sorted<T: Ord + Copy>(values: &mut Vec<T>) {
    values.sort_unstable();
    values.dedup();
}

#[allow(dead_code)]
fn point_sets_overlap(set: &BTreeSet<u32>, values: &[u32]) -> bool {
    values.iter().any(|v| set.contains(v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Polygon;
    use crate::mesh::BoundaryTag;
    use crate::sizing::{shoreline_distance_size, SizeGrid};

    fn square(x0: f64, y0: f64, s: f64) -> Vec<Point> {
        vec![
            Point::new(x0, y0),
            Point::new(x0 + s, y0),
            Point::new(x0 + s, y0 + s),
            Point::new(x0, y0 + s),
        ]
    }

    fn annulus() -> MultiPolygon {
        MultiPolygon::new(vec![Polygon::new(
            square(0.0, 0.0, 12_000.0),
            vec![square(4_000.0, 4_000.0, 4_000.0)],
        )])
    }

    #[test]
    fn resample_ring_keeps_narrow_fjord_comb_simple() {
        let h = 100.0;
        let mut ring = vec![
            Point::new(0.0, 0.0),
            Point::new(2_000.0, 0.0),
            Point::new(2_000.0, 2_000.0),
        ];
        let mut x = 1_960.0;
        while x >= 40.0 {
            ring.push(Point::new(x, 2_000.0));
            ring.push(Point::new(x, 1_500.0));
            ring.push(Point::new(x - 20.0, 1_500.0));
            ring.push(Point::new(x - 20.0, 2_000.0));
            x -= 40.0;
        }
        ring.push(Point::new(0.0, 2_000.0));
        assert!(ring_is_simple(&ring));
        let size = move |_p: Point| h;
        let resampled = resample_ring(&ring, &size, h, h, 1.0, 3);
        assert!(resampled.len() >= 3);
        assert!(
            ring_is_simple(&resampled),
            "resampled comb ring self-intersects ({} vertices)",
            resampled.len()
        );
        assert!(ring_area(&resampled) > 0.0);
    }

    #[test]
    fn generates_valid_annulus_mesh_with_constant_size() {
        let domain = annulus();
        let params = MeshGenParams {
            max_iter: 25,
            cleanup: true,
            ..MeshGenParams::default()
        };
        let size = |_p: Point| 1_000.0;
        let mesh = generate_mesh(&domain, &[], &size, &params).unwrap();
        let report = mesh.validate();
        assert!(report.is_valid(), "{:?}", report.errors);
        assert_eq!(report.n_boundary_loops, 2);
        assert!(mesh.n_elements() > 100);
        let q = mesh.quality(None);
        assert!(q.min_angle_deg > 15.0, "min angle {}", q.min_angle_deg);
        assert!(q.min_area > 0.0);
        assert_eq!(mesh.nodestrings.len(), 2);
        assert!(mesh.nodestrings.iter().all(|n| n.tag == BoundaryTag::Land));
    }

    #[test]
    fn generation_is_byte_deterministic() {
        let domain = annulus();
        let params = MeshGenParams {
            max_iter: 10,
            cleanup: false,
            ..MeshGenParams::default()
        };
        let size = |_p: Point| 1_500.0;
        let a = generate_mesh(&domain, &[], &size, &params).unwrap();
        let b = generate_mesh(&domain, &[], &size, &params).unwrap();
        assert_eq!(a.nodes, b.nodes);
        assert_eq!(a.elements, b.elements);
        assert_eq!(a.nodestrings, b.nodestrings);
    }

    #[test]
    fn constraints_are_preserved_tagged_and_deterministic() {
        let domain = MultiPolygon::new(vec![Polygon::new(square(0.0, 0.0, 10_000.0), vec![])]);
        let line = ConstraintPolyline::new(
            vec![Point::new(1_500.0, 5_000.0), Point::new(8_500.0, 5_000.0)],
            "breakwater",
        );
        let params = MeshGenParams {
            max_iter: 12,
            seed: 7,
            max_points: 200_000,
            ..MeshGenParams::default()
        };
        let size = |_p: Point| 1_000.0;
        let mesh = generate_mesh_with_constraints(
            &domain,
            &[],
            std::slice::from_ref(&line),
            &size,
            &params,
        )
        .unwrap();
        assert!(mesh.validate().is_valid(), "{:?}", mesh.validate().errors);
        assert!(mesh.signed_areas().iter().all(|&a| a > 0.0));
        assert_eq!(mesh.constraint_groups.len(), 1);
        assert_eq!(mesh.constraint_groups[0].tag, "breakwater");
        assert!(!mesh.constraint_groups[0].closed);
        assert!(mesh.constraint_groups[0].nodes.len() >= 2);
        for &v in &mesh.constraint_groups[0].nodes {
            assert!((mesh.nodes[v as usize].y - 5_000.0).abs() < 1e-9);
        }
        let edges: BTreeSet<(u32, u32)> = mesh
            .elements
            .iter()
            .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
            .map(|(a, b)| (a.min(b), a.max(b)))
            .collect();
        let constraint_edges = mesh.constraint_edges();
        assert!(!constraint_edges.is_empty());
        for edge in &constraint_edges {
            assert!(edges.contains(edge), "missing constraint edge {edge:?}");
        }
        let again = generate_mesh_with_constraints(&domain, &[], &[line], &size, &params).unwrap();
        assert_eq!(mesh.nodes, again.nodes);
        assert_eq!(mesh.elements, again.elements);
        assert_eq!(mesh.constraint_groups, again.constraint_groups);
    }

    #[test]
    fn closed_constraint_loop_and_invalid_constraints() {
        let domain = MultiPolygon::new(vec![Polygon::new(square(0.0, 0.0, 10_000.0), vec![])]);
        let ring = ConstraintPolyline::new(
            vec![
                Point::new(4_000.0, 4_000.0),
                Point::new(6_000.0, 4_000.0),
                Point::new(6_000.0, 6_000.0),
                Point::new(4_000.0, 6_000.0),
                Point::new(4_000.0, 4_000.0),
            ],
            "revetment",
        );
        let params = MeshGenParams {
            max_iter: 8,
            seed: 3,
            max_points: 100_000,
            ..MeshGenParams::default()
        };
        let size = |_p: Point| 1_000.0;
        let mesh = generate_mesh_with_constraints(&domain, &[], &[ring], &size, &params).unwrap();
        assert!(mesh.validate().is_valid(), "{:?}", mesh.validate().errors);
        assert!(mesh.constraint_groups[0].closed);
        let edges: BTreeSet<(u32, u32)> = mesh
            .elements
            .iter()
            .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
            .map(|(a, b)| (a.min(b), a.max(b)))
            .collect();
        for edge in mesh.constraint_edges() {
            assert!(
                edges.contains(&edge),
                "missing closed constraint edge {edge:?}"
            );
        }

        let outside = ConstraintPolyline::new(
            vec![Point::new(-100.0, 5_000.0), Point::new(5_000.0, 5_000.0)],
            "outside",
        );
        assert!(generate_mesh_with_constraints(&domain, &[], &[outside], &size, &params).is_err());
        let crossing = vec![
            ConstraintPolyline::new(
                vec![Point::new(2_000.0, 2_000.0), Point::new(8_000.0, 8_000.0)],
                "a",
            ),
            ConstraintPolyline::new(
                vec![Point::new(2_000.0, 8_000.0), Point::new(8_000.0, 2_000.0)],
                "b",
            ),
        ];
        assert!(generate_mesh_with_constraints(&domain, &[], &crossing, &size, &params).is_err());
        let self_crossing = vec![ConstraintPolyline::new(
            vec![
                Point::new(2_000.0, 2_000.0),
                Point::new(8_000.0, 8_000.0),
                Point::new(2_000.0, 8_000.0),
                Point::new(8_000.0, 2_000.0),
            ],
            "self",
        )];
        assert!(
            generate_mesh_with_constraints(&domain, &[], &self_crossing, &size, &params).is_err()
        );
    }

    #[test]
    fn adaptive_size_func_refines_shoreline() {
        let domain = annulus();
        let grid = SizeGrid::from_bounds(0.0, 0.0, 12_000.0, 12_000.0, 400.0).unwrap();
        let index = DomainIndex::new(domain.clone());
        let sizes = shoreline_distance_size(&grid, &index, 300.0, 0.12, Some(2_500.0)).unwrap();
        let params = MeshGenParams {
            max_iter: 12,
            cleanup: true,
            ..MeshGenParams::default()
        };
        let mesh = generate_mesh(&domain, &[], &sizes, &params).unwrap();
        assert!(mesh.validate().is_valid());
        let q = mesh.quality(None);
        assert!(q.min_angle_deg > 10.0, "min angle {}", q.min_angle_deg);
    }
}
