//! Mesh data structures, topology cleanup, quality diagnostics, and validation.

use std::collections::{BTreeMap, BTreeSet};

use rstar::{PointDistance, RTree, RTreeObject, AABB};

use crate::error::MeshError;
use crate::geometry::{
    closest_point_on_segment, min_angle_deg, point_segment_distance, signed_area,
    triangle_angles_deg, triangle_area, triangle_aspect_ratio, triangle_circumcenter,
    triangle_quality, BBox, MultiPolygon, Point,
};
use crate::sizing::SizeGrid;

/// Boundary classification for a nodestring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BoundaryTag {
    Open,
    Land,
}

impl BoundaryTag {
    pub fn as_str(self) -> &'static str {
        match self {
            BoundaryTag::Open => "open",
            BoundaryTag::Land => "land",
        }
    }

    pub fn code(self) -> u8 {
        match self {
            BoundaryTag::Open => 1,
            BoundaryTag::Land => 0,
        }
    }

    pub fn from_code(code: u8) -> Self {
        if code == 1 {
            BoundaryTag::Open
        } else {
            BoundaryTag::Land
        }
    }
}

/// A tagged sequence of node indices (0-based) forming a boundary nodestring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Nodestring {
    pub tag: BoundaryTag,
    pub nodes: Vec<u32>,
    /// Optional semantic label (e.g. ``north_strait``) for open boundaries.
    pub label: Option<String>,
}

/// A tagged internal constraint polyline (PSLG breakline) preserved in a mesh.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstraintGroup {
    pub tag: String,
    pub nodes: Vec<u32>,
    pub closed: bool,
}

/// Unstructured triangular mesh in projected coordinates (metres).
#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    pub title: String,
    pub nodes: Vec<Point>,
    /// Bed elevation in metres, positive up (negative below sea level).
    pub z: Vec<f64>,
    pub elements: Vec<[u32; 3]>,
    pub nodestrings: Vec<Nodestring>,
    pub constraint_groups: Vec<ConstraintGroup>,
}

/// Mesh cleanup options.
#[derive(Clone, Debug)]
pub struct CleanupParams {
    pub merge_duplicates: bool,
    pub fix_low_valence: bool,
    pub flip_slivers: bool,
    pub smooth_iterations: usize,
    pub sliver_angle_deg: f64,
    pub max_flip_passes: usize,
}

impl Default for CleanupParams {
    fn default() -> Self {
        Self {
            merge_duplicates: true,
            fix_low_valence: true,
            flip_slivers: true,
            smooth_iterations: 8,
            sliver_angle_deg: 20.0,
            max_flip_passes: 8,
        }
    }
}

/// Summary of cleanup operations.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CleanupReport {
    pub removed_degenerate: usize,
    pub merged_vertices: usize,
    pub removed_low_valence: usize,
    pub flipped_edges: usize,
    pub smoothed_moves: usize,
}

/// Triangle quality and Courant diagnostics.
#[derive(Clone, Debug)]
pub struct QualityReport {
    pub n_nodes: usize,
    pub n_elements: usize,
    pub n_nodestrings: usize,
    pub total_area: f64,
    pub min_area: f64,
    pub max_area: f64,
    pub min_angle_deg: f64,
    pub median_min_angle_deg: f64,
    pub max_angle_deg: f64,
    pub mean_quality: f64,
    pub min_quality: f64,
    pub median_quality: f64,
    pub max_aspect_ratio: f64,
    pub mean_skewness: f64,
    pub max_skewness: f64,
    pub cfl_min: Option<f64>,
    pub cfl_max: Option<f64>,
    /// Maximum Beckmann-Haidvogel topographic stiffness ratio over wet edges.
    pub rx0: f64,
    /// Mean Beckmann-Haidvogel stiffness ratio over wet edges.
    pub rx0_mean: f64,
    /// Minimum explicit gravity-wave CFL timestep over mesh edges (seconds).
    pub cfl_dt: f64,
    /// Number of triangles with an angle greater than 90 degrees.
    pub obtuse_count: usize,
    /// Fraction of triangles with an angle greater than 90 degrees.
    pub obtuse_fraction: f64,
    /// Number of triangles with an angle greater than 120 degrees.
    pub severely_obtuse_count: usize,
    /// Fraction of triangles with an angle greater than 120 degrees.
    pub severely_obtuse_fraction: f64,
    /// Mean finite-volume orthogonality deviation over interior edges (degrees).
    pub fv_orthogonality_mean_deg: f64,
    /// Maximum finite-volume orthogonality deviation over interior edges (degrees).
    pub fv_orthogonality_max_deg: f64,
    /// Mean dimensionless circumcenter-to-centroid offset (divided by longest edge).
    pub fv_circumcenter_offset_mean: f64,
    /// Maximum dimensionless circumcenter-to-centroid offset.
    pub fv_circumcenter_offset_max: f64,
}

/// Options for the deterministic finite-volume orthogonality optimizer.
#[derive(Clone, Debug)]
pub struct FvOptimizeParams {
    pub max_iter: usize,
    pub obtuse_angle_deg: f64,
    pub min_angle_deg: f64,
    pub smoothing: f64,
    pub flip_obtuse: bool,
    pub smooth_interior: bool,
}

impl Default for FvOptimizeParams {
    fn default() -> Self {
        Self {
            max_iter: 6,
            obtuse_angle_deg: 120.0,
            min_angle_deg: 20.0,
            smoothing: 0.25,
            flip_obtuse: true,
            smooth_interior: true,
        }
    }
}

/// Summary returned by finite-volume orthogonality optimization.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FvOptimizeReport {
    pub iterations: usize,
    pub flips: usize,
    pub smoothed_moves: usize,
    pub obtuse_before: usize,
    pub obtuse_after: usize,
    pub min_angle_before_deg: f64,
    pub min_angle_after_deg: f64,
    pub orthogonality_mean_before_deg: f64,
    pub orthogonality_mean_after_deg: f64,
    pub orthogonality_max_before_deg: f64,
    pub orthogonality_max_after_deg: f64,
}

/// Summary returned by deterministic bathymetry smoothing.
#[derive(Clone, Debug, PartialEq)]
pub struct BathymetrySmoothingReport {
    pub iterations: usize,
    pub initial_rx0: f64,
    pub final_rx0: f64,
    pub converged: bool,
    pub max_change_m: f64,
}

/// Topology validation report.
#[derive(Clone, Debug, Default)]
pub struct ValidationReport {
    pub errors: Vec<String>,
    pub n_boundary_edges: usize,
    pub n_boundary_loops: usize,
    pub n_components: usize,
}

impl ValidationReport {
    pub fn is_valid(&self) -> bool {
        self.errors.is_empty()
    }
}

impl Mesh {
    pub fn new(
        title: impl Into<String>,
        nodes: Vec<Point>,
        z: Vec<f64>,
        elements: Vec<[u32; 3]>,
    ) -> Result<Self, String> {
        if nodes.len() != z.len() {
            return Err(format!(
                "nodes ({}) and z ({}) must have the same length",
                nodes.len(),
                z.len()
            ));
        }
        Ok(Self {
            title: title.into(),
            nodes,
            z,
            elements,
            nodestrings: Vec::new(),
            constraint_groups: Vec::new(),
        })
    }

    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn n_elements(&self) -> usize {
        self.elements.len()
    }

    pub fn bbox(&self) -> Option<BBox> {
        BBox::from_points(&self.nodes)
    }

    pub fn triangle_points(&self, tri: [u32; 3]) -> (Point, Point, Point) {
        (
            self.nodes[tri[0] as usize],
            self.nodes[tri[1] as usize],
            self.nodes[tri[2] as usize],
        )
    }

    /// Undirected internal constraint edges as deterministic sorted pairs.
    pub fn constraint_edges(&self) -> Vec<(u32, u32)> {
        let mut set: BTreeSet<(u32, u32)> = BTreeSet::new();
        for group in &self.constraint_groups {
            let n = group.nodes.len();
            if n < 2 {
                continue;
            }
            for w in group.nodes.windows(2) {
                if w[0] != w[1] {
                    set.insert(edge_key(w[0], w[1]));
                }
            }
            if group.closed && group.nodes[0] != group.nodes[n - 1] {
                set.insert(edge_key(group.nodes[0], group.nodes[n - 1]));
            }
        }
        set.into_iter().collect()
    }

    fn constraint_vertex_set(&self) -> BTreeSet<u32> {
        let mut set = BTreeSet::new();
        for group in &self.constraint_groups {
            for &node in &group.nodes {
                set.insert(node);
            }
        }
        set
    }

    fn remap_constraint_groups(&mut self, map: &[Option<u32>]) {
        for group in &mut self.constraint_groups {
            let mut remapped: Vec<u32> = Vec::with_capacity(group.nodes.len());
            for &v in &group.nodes {
                if let Some(m) = map.get(v as usize).copied().flatten() {
                    if remapped.last().copied() != Some(m) {
                        remapped.push(m);
                    }
                }
            }
            if group.closed
                && remapped.len() > 1
                && remapped.first().copied() == remapped.last().copied()
            {
                remapped.pop();
            }
            group.nodes = remapped;
        }
        self.constraint_groups.retain(|g| g.nodes.len() >= 2);
    }

    pub fn signed_areas(&self) -> Vec<f64> {
        self.elements
            .iter()
            .map(|&t| {
                let (a, b, c) = self.triangle_points(t);
                signed_area(a, b, c)
            })
            .collect()
    }

    pub fn total_area(&self) -> f64 {
        self.elements
            .iter()
            .map(|&t| {
                let (a, b, c) = self.triangle_points(t);
                triangle_area(a, b, c)
            })
            .sum()
    }

    /// Ensure counter-clockwise orientation; returns the number of flipped triangles.
    pub fn orient_ccw(&mut self) -> usize {
        let mut flipped = 0;
        for tri in &mut self.elements {
            let a = self.nodes[tri[0] as usize];
            let b = self.nodes[tri[1] as usize];
            let c = self.nodes[tri[2] as usize];
            if signed_area(a, b, c) < 0.0 {
                tri.swap(1, 2);
                flipped += 1;
            }
        }
        flipped
    }

    /// Compute quality diagnostics. When `dt` is supplied, Courant numbers are
    /// computed per triangle as `dt * u / h_min` with `u = sqrt(g H) + sqrt(g / H)`.
    pub fn quality(&self, dt: Option<f64>) -> QualityReport {
        let n_elements = self.elements.len();
        if n_elements == 0 {
            return QualityReport {
                n_nodes: self.nodes.len(),
                n_elements: 0,
                n_nodestrings: self.nodestrings.len(),
                total_area: 0.0,
                min_area: f64::NAN,
                max_area: f64::NAN,
                min_angle_deg: f64::NAN,
                median_min_angle_deg: f64::NAN,
                max_angle_deg: f64::NAN,
                mean_quality: f64::NAN,
                min_quality: f64::NAN,
                median_quality: f64::NAN,
                max_aspect_ratio: f64::NAN,
                mean_skewness: f64::NAN,
                max_skewness: f64::NAN,
                cfl_min: None,
                cfl_max: None,
                rx0: f64::NAN,
                rx0_mean: f64::NAN,
                cfl_dt: f64::NAN,
                obtuse_count: 0,
                obtuse_fraction: f64::NAN,
                severely_obtuse_count: 0,
                severely_obtuse_fraction: f64::NAN,
                fv_orthogonality_mean_deg: f64::NAN,
                fv_orthogonality_max_deg: f64::NAN,
                fv_circumcenter_offset_mean: f64::NAN,
                fv_circumcenter_offset_max: f64::NAN,
            };
        }
        let mut min_area = f64::INFINITY;
        let mut max_area = f64::NEG_INFINITY;
        let mut total_area = 0.0;
        let mut min_angle = f64::INFINITY;
        let mut max_angle = f64::NEG_INFINITY;
        let mut min_angles = Vec::with_capacity(n_elements);
        let mut qualities = Vec::with_capacity(n_elements);
        let mut max_aspect = 0.0_f64;
        let mut skewness_sum = 0.0_f64;
        let mut max_skewness = 0.0_f64;
        let mut cfl_min = f64::INFINITY;
        let mut cfl_max = f64::NEG_INFINITY;
        let mut obtuse_count = 0usize;
        let mut severely_obtuse_count = 0usize;

        for &tri in &self.elements {
            let (a, b, c) = self.triangle_points(tri);
            let area = triangle_area(a, b, c);
            total_area += area;
            min_area = min_area.min(area);
            max_area = max_area.max(area);
            let angles = triangle_angles_deg(a, b, c);
            let tri_min = angles[0].min(angles[1]).min(angles[2]);
            let tri_max = angles[0].max(angles[1]).max(angles[2]);
            min_angle = min_angle.min(tri_min);
            max_angle = max_angle.max(tri_max);
            if tri_max > 90.0 {
                obtuse_count += 1;
            }
            if tri_max > 120.0 {
                severely_obtuse_count += 1;
            }
            min_angles.push(tri_min);
            qualities.push(triangle_quality(a, b, c));
            max_aspect = max_aspect.max(triangle_aspect_ratio(a, b, c));
            let skewness = ((tri_max - 60.0) / 120.0)
                .max((60.0 - tri_min) / 60.0)
                .clamp(0.0, 1.0);
            skewness_sum += skewness;
            max_skewness = max_skewness.max(skewness);

            if let Some(dt) = dt {
                let speed = self.triangle_wave_speed(tri);
                let h_min = a
                    .distance(b)
                    .min(b.distance(c))
                    .min(c.distance(a))
                    .max(f64::MIN_POSITIVE);
                let cfl = dt * speed / h_min;
                cfl_min = cfl_min.min(cfl);
                cfl_max = cfl_max.max(cfl);
            }
        }

        let mean_quality = qualities.iter().sum::<f64>() / n_elements as f64;
        min_angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        qualities.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median_min_angle = median_sorted(&min_angles);
        let median_quality = median_sorted(&qualities);
        let (rx0, rx0_mean, cfl_dt) = self.bathymetry_diagnostics();
        let fv = self.fv_stats();

        QualityReport {
            n_nodes: self.nodes.len(),
            n_elements,
            n_nodestrings: self.nodestrings.len(),
            total_area,
            min_area,
            max_area,
            min_angle_deg: min_angle,
            median_min_angle_deg: median_min_angle,
            max_angle_deg: max_angle,
            mean_quality,
            min_quality: qualities[0],
            median_quality,
            max_aspect_ratio: max_aspect,
            mean_skewness: skewness_sum / n_elements as f64,
            max_skewness,
            cfl_min: dt.map(|_| cfl_min),
            cfl_max: dt.map(|_| cfl_max),
            rx0,
            rx0_mean,
            cfl_dt,
            obtuse_count,
            obtuse_fraction: obtuse_count as f64 / n_elements as f64,
            severely_obtuse_count,
            severely_obtuse_fraction: severely_obtuse_count as f64 / n_elements as f64,
            fv_orthogonality_mean_deg: fv.ortho_mean,
            fv_orthogonality_max_deg: fv.ortho_max,
            fv_circumcenter_offset_mean: fv.offset_mean,
            fv_circumcenter_offset_max: fv.offset_max,
        }
    }

    /// Finite-volume orthogonality and circumcenter-offset diagnostics.
    fn fv_stats(&self) -> FvStats {
        self.fv_stats_with_centers().0
    }

    /// Compute FV diagnostics and return circumcenters for reuse by optimization.
    fn fv_stats_with_centers(&self) -> (FvStats, Vec<Option<Point>>) {
        let n_tri = self.elements.len();
        if n_tri == 0 {
            return (
                FvStats {
                    ortho_mean: f64::NAN,
                    ortho_max: f64::NAN,
                    offset_mean: f64::NAN,
                    offset_max: f64::NAN,
                },
                Vec::new(),
            );
        }
        let mut centers: Vec<Option<Point>> = Vec::with_capacity(n_tri);
        let mut centroids: Vec<Point> = Vec::with_capacity(n_tri);
        let mut offset_sum = 0.0;
        let mut offset_max = 0.0_f64;
        let mut offset_count = 0usize;
        for &tri in &self.elements {
            let (a, b, c) = self.triangle_points(tri);
            let cc = triangle_circumcenter(a, b, c);
            let centroid = Point::new((a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0);
            if let Some(center) = cc {
                let longest = a
                    .distance(b)
                    .max(b.distance(c))
                    .max(c.distance(a))
                    .max(f64::MIN_POSITIVE);
                let ratio = center.distance(centroid) / longest;
                if ratio.is_finite() {
                    offset_sum += ratio;
                    offset_max = offset_max.max(ratio);
                    offset_count += 1;
                }
            }
            centers.push(cc);
            centroids.push(centroid);
        }
        let mut edge_adj: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        for (ti, tri) in self.elements.iter().enumerate() {
            for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                edge_adj.entry(edge_key(e.0, e.1)).or_default().push(ti);
            }
        }
        let mut ortho_sum = 0.0;
        let mut ortho_max = 0.0_f64;
        let mut ortho_count = 0usize;
        for (&(ea, eb), tris) in &edge_adj {
            if tris.len() != 2 {
                continue;
            }
            let c1 = centroids[tris[0]];
            let c2 = centroids[tris[1]];
            let pa = self.nodes[ea as usize];
            let pb = self.nodes[eb as usize];
            let edge_vec = pb.sub(pa);
            let edge_len = edge_vec.x.hypot(edge_vec.y);
            let delta = c2.sub(c1);
            let delta_len = delta.x.hypot(delta.y);
            let angle = if edge_len <= 1e-30 || delta_len <= 1e-30 {
                0.0
            } else {
                let normal = Point::new(-edge_vec.y / edge_len, edge_vec.x / edge_len);
                let cos = (delta.dot(normal) / delta_len).abs().clamp(0.0, 1.0);
                cos.acos().to_degrees()
            };
            ortho_sum += angle;
            ortho_max = ortho_max.max(angle);
            ortho_count += 1;
        }
        let stats = FvStats {
            ortho_mean: if ortho_count > 0 {
                ortho_sum / ortho_count as f64
            } else {
                0.0
            },
            ortho_max,
            offset_mean: if offset_count > 0 {
                offset_sum / offset_count as f64
            } else {
                0.0
            },
            offset_max,
        };
        (stats, centers)
    }

    /// Sorted unique undirected edges of the triangulation.
    fn mesh_edges(&self) -> Vec<(u32, u32)> {
        let mut edges: Vec<(u32, u32)> = Vec::with_capacity(self.elements.len() * 3 / 2);
        for tri in &self.elements {
            for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                edges.push(if u < v { (u, v) } else { (v, u) });
            }
        }
        edges.sort_unstable();
        edges.dedup();
        edges
    }

    fn triangle_wave_speed(&self, tri: [u32; 3]) -> f64 {
        tri.iter()
            .map(|&idx| {
                let depth = (-self.z[idx as usize]).max(1.0);
                (9.807 * depth).sqrt() + (9.807 / depth).sqrt()
            })
            .sum::<f64>()
            / 3.0
    }

    /// Compute maximum/mean Beckmann-Haidvogel `rx0` stiffness ratio and the
    /// explicit gravity-wave CFL timestep from mesh edges.
    fn bathymetry_diagnostics(&self) -> (f64, f64, f64) {
        let edges = self.mesh_edges();
        let mut rx0_max = 0.0_f64;
        let mut rx0_sum = 0.0_f64;
        let mut wet_edges = 0usize;
        let mut cfl_dt = f64::INFINITY;
        for (a, b) in edges {
            let ia = a as usize;
            let ib = b as usize;
            let za = self.z.get(ia).copied().unwrap_or(0.0);
            let zb = self.z.get(ib).copied().unwrap_or(0.0);
            let da = (-za).max(0.0);
            let db = (-zb).max(0.0);
            if da > 0.0 && db > 0.0 {
                let ratio = (da - db).abs() / (da + db);
                rx0_max = rx0_max.max(ratio);
                rx0_sum += ratio;
                wet_edges += 1;
            }
        }
        for &tri in &self.elements {
            let (a, b, c) = self.triangle_points(tri);
            let speed = self.triangle_wave_speed(tri);
            let h_min = a
                .distance(b)
                .min(b.distance(c))
                .min(c.distance(a))
                .max(f64::MIN_POSITIVE);
            cfl_dt = cfl_dt.min(h_min / speed);
        }
        let rx0_mean = if wet_edges > 0 {
            rx0_sum / wet_edges as f64
        } else {
            0.0
        };
        let cfl_dt = if cfl_dt.is_finite() { cfl_dt } else { 0.0 };
        (rx0_max, rx0_mean, cfl_dt)
    }

    /// Deterministically smooth wet bathymetry in log-depth space until the
    /// Beckmann-Haidvogel stiffness ratio is at most `max_rx0`.
    ///
    /// Node coordinates, elements, nodestrings, and topology are unchanged.
    /// Dry nodes (`z >= 0`) remain untouched; depths are kept positive with a
    /// 1 mm floor. Boundary nodes move unless `smooth_bathymetry_with_boundary`
    /// is called with `preserve_boundary = true`.
    pub fn smooth_bathymetry(
        &mut self,
        max_rx0: f64,
        max_iter: usize,
    ) -> Result<BathymetrySmoothingReport, MeshError> {
        self.smooth_bathymetry_with_boundary(max_rx0, max_iter, false)
    }

    /// Bathymetry smoothing with optional fixed boundary-node depths.
    pub fn smooth_bathymetry_with_boundary(
        &mut self,
        max_rx0: f64,
        max_iter: usize,
        preserve_boundary: bool,
    ) -> Result<BathymetrySmoothingReport, MeshError> {
        if !(max_rx0.is_finite() && (0.0..1.0).contains(&max_rx0)) {
            return Err(MeshError::InvalidInput(
                "max_rx0 must satisfy 0 <= max_rx0 < 1".into(),
            ));
        }
        if self.nodes.len() != self.z.len() {
            return Err(MeshError::InvalidInput(
                "mesh nodes and z arrays differ in length".into(),
            ));
        }
        if self.z.iter().any(|v| !v.is_finite()) {
            return Err(MeshError::InvalidInput(
                "bathymetry contains non-finite values".into(),
            ));
        }
        let edges = self.mesh_edges();
        let boundary = if preserve_boundary {
            self.boundary_vertex_set()
        } else {
            BTreeSet::new()
        };
        let wet: Vec<bool> = self.z.iter().map(|&zv| zv < 0.0).collect();
        let mut u: Vec<f64> = self
            .z
            .iter()
            .map(|&zv| {
                if zv < 0.0 {
                    (-zv).max(1e-3).ln()
                } else {
                    f64::NAN
                }
            })
            .collect();
        let limit = ((1.0 + max_rx0) / (1.0 - max_rx0)).ln();
        let rx0_from_u = |u: &[f64], edges: &[(u32, u32)]| -> (f64, f64) {
            let mut mx = 0.0_f64;
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for &(a, b) in edges {
                let ia = a as usize;
                let ib = b as usize;
                if !wet[ia] || !wet[ib] {
                    continue;
                }
                let ratio = (0.5 * (u[ia] - u[ib])).abs().tanh();
                mx = mx.max(ratio);
                sum += ratio;
                count += 1;
            }
            (mx, if count > 0 { sum / count as f64 } else { 0.0 })
        };
        let (initial_rx0, _) = rx0_from_u(&u, &edges);
        let mut current_rx0 = initial_rx0;
        let mut iterations = 0usize;
        let mut changed_nodes = vec![false; self.nodes.len()];
        let tol = 1.0e-12;
        while current_rx0 > max_rx0 + tol && iterations < max_iter {
            iterations += 1;
            let mut changed = false;
            for &(a, b) in &edges {
                let ia = a as usize;
                let ib = b as usize;
                if !wet[ia] || !wet[ib] {
                    continue;
                }
                if preserve_boundary && (boundary.contains(&a) || boundary.contains(&b)) {
                    continue;
                }
                let diff = u[ia] - u[ib];
                let excess = diff.abs() - limit;
                if excess > tol {
                    let shift = 0.5 * excess.copysign(diff);
                    u[ia] -= shift;
                    u[ib] += shift;
                    changed_nodes[ia] = true;
                    changed_nodes[ib] = true;
                    changed = true;
                }
            }
            current_rx0 = rx0_from_u(&u, &edges).0;
            if !changed {
                break;
            }
        }
        let mut max_change_m = 0.0_f64;
        for (i, value) in u.iter().enumerate() {
            if wet[i] && changed_nodes[i] {
                let new_z = -value.exp();
                max_change_m = max_change_m.max((new_z - self.z[i]).abs());
                self.z[i] = new_z;
            }
        }
        // Recompute from z so the report matches quality().rx0 bit-for-bit.
        let final_rx0 = self.bathymetry_diagnostics().0;
        Ok(BathymetrySmoothingReport {
            iterations,
            initial_rx0,
            final_rx0,
            converged: final_rx0 <= max_rx0 + 1.0e-9,
            max_change_m,
        })
    }

    /// Run the topology and quality cleanup pipeline.
    pub fn cleanup(&mut self, params: &CleanupParams) -> CleanupReport {
        let mut report = CleanupReport::default();
        report.removed_degenerate += self.remove_degenerate();

        if params.merge_duplicates {
            let merged = self.merge_duplicate_vertices();
            report.merged_vertices = merged;
            report.removed_degenerate += self.remove_degenerate();
        }
        self.compact_used_nodes();

        if params.fix_low_valence {
            report.removed_low_valence = self.fix_low_valence();
            let scale = self
                .bbox()
                .map_or(1.0, |b| b.width().max(b.height()).max(1.0));
            let area_eps = 1e-14 * scale * scale;
            report.removed_low_valence += self.fix_boundary_slivers(params.sliver_angle_deg);
            report.removed_low_valence +=
                self.collapse_boundary_slivers(params.sliver_angle_deg, area_eps);
        }
        if params.flip_slivers {
            report.flipped_edges =
                self.flip_slivers(params.sliver_angle_deg, params.max_flip_passes);
        }
        if params.smooth_iterations > 0 {
            report.smoothed_moves = self.laplacian_smooth(params.smooth_iterations);
        }
        if params.fix_low_valence || params.flip_slivers {
            let scale = self
                .bbox()
                .map_or(1.0, |b| b.width().max(b.height()).max(1.0));
            let area_eps = 1e-14 * scale * scale;
            report.smoothed_moves +=
                self.improve_sliver_angles(params.sliver_angle_deg, area_eps, 8);
        }
        report.removed_degenerate += self.remove_degenerate();
        self.compact_used_nodes();
        report
    }

    fn remove_degenerate(&mut self) -> usize {
        let scale = self
            .bbox()
            .map_or(1.0, |b| b.width().max(b.height()).max(1.0));
        let area_eps = 1e-14 * scale * scale;
        let mut kept = Vec::with_capacity(self.elements.len());
        let mut removed = 0usize;
        for &tri in &self.elements {
            let [i, j, k] = tri;
            let valid_idx = (i as usize) < self.nodes.len()
                && (j as usize) < self.nodes.len()
                && (k as usize) < self.nodes.len();
            if !valid_idx || i == j || j == k || i == k {
                removed += 1;
                continue;
            }
            let (a, b, c) = self.triangle_points(tri);
            if !(a.x.is_finite()
                && a.y.is_finite()
                && b.x.is_finite()
                && b.y.is_finite()
                && c.x.is_finite()
                && c.y.is_finite())
            {
                removed += 1;
                continue;
            }
            let signed = signed_area(a, b, c);
            if signed.abs() <= area_eps {
                removed += 1;
                continue;
            }
            kept.push(if signed < 0.0 { [i, k, j] } else { tri });
        }
        self.elements = kept;
        removed
    }

    fn merge_duplicate_vertices(&mut self) -> usize {
        let Some(bbox) = self.bbox() else {
            return 0;
        };
        let scale = bbox.width().max(bbox.height()).max(1.0);
        let tol = 1e-10 * scale;
        let constraint_vertices = self.constraint_vertex_set();
        let mut order: Vec<usize> = (0..self.nodes.len()).collect();
        order.sort_by(|&a, &b| {
            self.nodes[a]
                .x
                .partial_cmp(&self.nodes[b].x)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    self.nodes[a]
                        .y
                        .partial_cmp(&self.nodes[b].y)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });
        let mut map: Vec<Option<u32>> = (0..self.nodes.len() as u32).map(Some).collect();
        let mut merged = 0usize;
        let mut canonical: Vec<usize> = Vec::new();
        for &idx in &order {
            let p = self.nodes[idx];
            if constraint_vertices.contains(&(idx as u32)) {
                canonical.push(idx);
                continue;
            }
            let mut found = None;
            for &c in &canonical {
                if self.nodes[c].distance_sq(p) <= tol * tol {
                    found = Some(c);
                    break;
                }
            }
            if let Some(c) = found {
                map[idx] = Some(c as u32);
                merged += 1;
            } else {
                canonical.push(idx);
            }
        }
        if merged == 0 {
            return 0;
        }
        for tri in &mut self.elements {
            for v in tri.iter_mut() {
                if let Some(m) = map[*v as usize] {
                    *v = m;
                }
            }
        }
        self.remap_nodestrings(&map);
        self.compact_used_nodes();
        merged
    }

    fn compact_used_nodes(&mut self) -> usize {
        let n = self.nodes.len();
        let mut used = vec![false; n];
        for tri in &self.elements {
            for &v in tri {
                if (v as usize) < n {
                    used[v as usize] = true;
                }
            }
        }
        let mut map: Vec<Option<u32>> = vec![None; n];
        let mut new_nodes = Vec::new();
        let mut new_z = Vec::new();
        for idx in 0..n {
            if used[idx] {
                let new_idx = new_nodes.len() as u32;
                map[idx] = Some(new_idx);
                new_nodes.push(self.nodes[idx]);
                new_z.push(self.z.get(idx).copied().unwrap_or(0.0));
            }
        }
        let removed = n - new_nodes.len();
        if removed > 0 {
            for tri in &mut self.elements {
                for v in tri.iter_mut() {
                    *v = map[*v as usize].unwrap_or(0);
                }
            }
            self.remap_nodestrings(&map);
            self.remap_constraint_groups(&map);
        }
        self.nodes = new_nodes;
        self.z = new_z;
        removed
    }

    fn remap_nodestrings(&mut self, map: &[Option<u32>]) {
        for ns in &mut self.nodestrings {
            let mut remapped = Vec::with_capacity(ns.nodes.len());
            for &v in &ns.nodes {
                if let Some(m) = map.get(v as usize).copied().flatten() {
                    if remapped.last().copied() != Some(m) {
                        remapped.push(m);
                    }
                }
            }
            ns.nodes = remapped;
        }
        self.nodestrings.retain(|ns| ns.nodes.len() >= 2);
    }

    /// Return undirected edge incidence counts.
    fn edge_counts(&self) -> BTreeMap<(u32, u32), usize> {
        let mut counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for tri in &self.elements {
            for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                *counts.entry(edge_key(e.0, e.1)).or_insert(0) += 1;
            }
        }
        counts
    }

    /// Directed boundary edges with the water domain on their left.
    pub fn boundary_edges(&self) -> Vec<(u32, u32)> {
        let counts = self.edge_counts();
        let mut edges = Vec::new();
        for tri in &self.elements {
            for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                if counts.get(&edge_key(e.0, e.1)).copied().unwrap_or(0) == 1 {
                    edges.push(e);
                }
            }
        }
        edges.sort_unstable();
        edges
    }

    /// Boundary loops in deterministic order.
    pub fn boundary_loops(&self) -> Vec<Vec<u32>> {
        let edges = self.boundary_edges();
        let mut next: BTreeMap<u32, u32> = BTreeMap::new();
        let mut vertices: BTreeSet<u32> = BTreeSet::new();
        for &(a, b) in &edges {
            next.insert(a, b);
            vertices.insert(a);
            vertices.insert(b);
        }
        let mut visited: BTreeSet<u32> = BTreeSet::new();
        let mut loops = Vec::new();
        for &start in &vertices {
            if visited.contains(&start) {
                continue;
            }
            let mut loop_nodes = Vec::new();
            let mut cur = start;
            loop {
                if !visited.insert(cur) {
                    break;
                }
                loop_nodes.push(cur);
                match next.get(&cur) {
                    Some(&nxt) => cur = nxt,
                    None => break,
                }
                if cur == start {
                    break;
                }
            }
            if loop_nodes.len() >= 3 {
                loops.push(loop_nodes);
            }
        }
        loops
    }

    /// Assign open/land nodestrings from boundary loops. Boundary edge midpoints
    /// within a small tolerance of any open-boundary polyline are tagged Open;
    /// all remaining boundary edges are tagged Land.
    pub fn assign_nodestrings_from_open_boundaries(&mut self, open_boundaries: &[Vec<Point>]) {
        self.assign_nodestrings_from_open_boundaries_labeled(open_boundaries, &[]);
    }

    /// Assign tagged nodestrings with optional labels per open-boundary polyline.
    pub fn assign_nodestrings_from_open_boundaries_labeled(
        &mut self,
        open_boundaries: &[Vec<Point>],
        labels: &[Option<String>],
    ) {
        let edges = self.boundary_edges();
        let edge_set: BTreeSet<(u32, u32)> = edges.iter().copied().collect();
        struct OpenSegment {
            a: Point,
            b: Point,
            label: Option<String>,
        }
        let open_segments: Vec<OpenSegment> = open_boundaries
            .iter()
            .enumerate()
            .flat_map(|(line_idx, line)| {
                let label = labels.get(line_idx).cloned().flatten();
                line.windows(2).map(move |w| OpenSegment {
                    a: w[0],
                    b: w[1],
                    label: label.clone(),
                })
            })
            .collect();

        let classify = |a: u32, b: u32| -> (BoundaryTag, Option<String>) {
            let pa = self.nodes[a as usize];
            let pb = self.nodes[b as usize];
            let mid = pa.midpoint(pb);
            let tol = 1e-5 * pa.distance(pb).max(1.0) + 1e-9;
            let mut best: Option<(f64, Option<String>)> = None;
            for seg in &open_segments {
                let d = point_segment_distance(mid, seg.a, seg.b);
                if d <= tol && best.as_ref().is_none_or(|(bd, _)| d < *bd) {
                    best = Some((d, seg.label.clone()));
                }
            }
            match best {
                Some((_, label)) => (BoundaryTag::Open, label),
                None => (BoundaryTag::Land, None),
            }
        };

        let mut nodestrings = Vec::new();
        for loop_nodes in self.boundary_loops() {
            let k = loop_nodes.len();
            let mut keys: Vec<(BoundaryTag, Option<String>)> = Vec::with_capacity(k);
            let mut all_edges_present = true;
            for i in 0..k {
                let a = loop_nodes[i];
                let b = loop_nodes[(i + 1) % k];
                if !edge_set.contains(&(a, b)) {
                    all_edges_present = false;
                    break;
                }
                keys.push(classify(a, b));
            }
            if !all_edges_present {
                continue;
            }
            if keys.iter().all(|k| *k == keys[0]) {
                nodestrings.push(Nodestring {
                    tag: keys[0].0,
                    nodes: loop_nodes,
                    label: keys[0].1.clone(),
                });
                continue;
            }
            // Start at a key transition so cyclic runs split cleanly.
            let start = (0..k)
                .find(|&i| keys[i] != keys[(i + k - 1) % k])
                .unwrap_or(0);
            let mut run_key = keys[start].clone();
            let mut run_nodes = vec![loop_nodes[start]];
            for step in 0..k {
                let i = (start + step) % k;
                let key = keys[i].clone();
                let next_node = loop_nodes[(i + 1) % k];
                if key != run_key {
                    nodestrings.push(Nodestring {
                        tag: run_key.0,
                        nodes: std::mem::take(&mut run_nodes),
                        label: run_key.1.clone(),
                    });
                    run_key = key;
                    run_nodes.push(loop_nodes[i]);
                }
                run_nodes.push(next_node);
            }
            if run_nodes.len() >= 2 {
                nodestrings.push(Nodestring {
                    tag: run_key.0,
                    nodes: run_nodes,
                    label: run_key.1,
                });
            }
        }
        // Deterministic ordering: open boundaries first, then land boundaries,
        // preserving boundary-loop order within each tag. This also makes
        // fort.14 round-trips order-preserving.
        nodestrings.sort_by_key(|ns| ns.tag);
        self.nodestrings = nodestrings;
    }

    /// Interpolate bed elevation onto all nodes from a size/elevation grid.
    pub fn interpolate_bathymetry(&mut self, elevation: &SizeGrid, fill: f64) {
        for (node, z) in self.nodes.iter().zip(self.z.iter_mut()) {
            let v = elevation.interpolate(*node);
            *z = if v.is_finite() { v } else { fill };
        }
    }

    fn fix_low_valence(&mut self) -> usize {
        let mut removed_total = 0usize;
        let constraint_vertices = self.constraint_vertex_set();
        let max_passes = 64;
        for _ in 0..max_passes {
            let counts = self.edge_counts();
            let mut boundary_vertices: BTreeSet<u32> = BTreeSet::new();
            for (&(a, b), &c) in &counts {
                if c == 1 {
                    boundary_vertices.insert(a);
                    boundary_vertices.insert(b);
                }
            }
            let mut incident: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
            for (ti, tri) in self.elements.iter().enumerate() {
                for &v in tri {
                    incident.entry(v).or_default().push(ti);
                }
            }
            let mut candidate: Option<(u32, [u32; 3])> = None;
            for (&v, tris) in &incident {
                if boundary_vertices.contains(&v)
                    || constraint_vertices.contains(&v)
                    || tris.len() != 3
                {
                    continue;
                }
                let mut neighbors: BTreeSet<u32> = BTreeSet::new();
                for &ti in tris {
                    for &u in &self.elements[ti] {
                        if u != v {
                            neighbors.insert(u);
                        }
                    }
                }
                if neighbors.len() != 3 {
                    continue;
                }
                let vp = self.nodes[v as usize];
                let mut ns: Vec<u32> = neighbors.into_iter().collect();
                ns.sort_by(|&a, &b| {
                    let pa = self.nodes[a as usize].sub(vp);
                    let pb = self.nodes[b as usize].sub(vp);
                    pa.y.atan2(pa.x)
                        .partial_cmp(&pb.y.atan2(pb.x))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut new_tri = [ns[0], ns[1], ns[2]];
                let (a, b, c) = self.triangle_points(new_tri);
                let area = signed_area(a, b, c);
                if area < 0.0 {
                    new_tri.swap(1, 2);
                }
                if area.abs() <= f64::MIN_POSITIVE {
                    continue;
                }
                // A new cavity triangle must not duplicate an existing face.
                let already_exists = self.elements.iter().any(|t| {
                    let mut st = *t;
                    st.sort_unstable();
                    let mut ns_sorted = new_tri;
                    ns_sorted.sort_unstable();
                    st == ns_sorted
                });
                if already_exists {
                    continue;
                }
                candidate = Some((v, new_tri));
                break;
            }
            let Some((v, new_tri)) = candidate else {
                break;
            };
            let tris: BTreeSet<usize> = incident[&v].iter().copied().collect();
            let mut new_elements = Vec::with_capacity(self.elements.len());
            for (ti, tri) in self.elements.iter().enumerate() {
                if !tris.contains(&ti) {
                    new_elements.push(*tri);
                }
            }
            new_elements.push([new_tri[0], new_tri[1], new_tri[2]]);
            self.elements = new_elements;
            self.compact_used_nodes();
            removed_total += 1;
        }
        removed_total
    }

    fn flip_slivers(&mut self, sliver_angle_deg: f64, max_passes: usize) -> usize {
        let scale = self
            .bbox()
            .map_or(1.0, |b| b.width().max(b.height()).max(1.0));
        let area_eps = 1e-14 * scale * scale;
        let protected: BTreeSet<(u32, u32)> = self.constraint_edges().into_iter().collect();
        let mut total = 0usize;

        for _ in 0..max_passes {
            type EdgeAdjacency = BTreeMap<(u32, u32), Vec<(usize, u32, u32)>>;
            let mut edge_map: EdgeAdjacency = BTreeMap::new();
            for (ti, tri) in self.elements.iter().enumerate() {
                for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                    edge_map
                        .entry(edge_key(e.0, e.1))
                        .or_default()
                        .push((ti, e.0, e.1));
                }
            }
            let mut touched_vertices: BTreeSet<u32> = BTreeSet::new();
            let mut flips: Vec<(usize, usize, [u32; 3], [u32; 3])> = Vec::new();
            for (&(a, b), adj) in &edge_map {
                if adj.len() != 2 || protected.contains(&(a, b)) {
                    continue;
                }
                if touched_vertices.contains(&a) || touched_vertices.contains(&b) {
                    continue;
                }
                let mut t_ab: Option<(usize, u32)> = None;
                let mut t_ba: Option<(usize, u32)> = None;
                for &(ti, from, to) in adj {
                    let tri = self.elements[ti];
                    let opp = tri
                        .iter()
                        .copied()
                        .find(|&v| v != from && v != to)
                        .unwrap_or(from);
                    if from == a && to == b {
                        t_ab = Some((ti, opp));
                    } else if from == b && to == a {
                        t_ba = Some((ti, opp));
                    }
                }
                let (Some((t1, c)), Some((t2, d))) = (t_ab, t_ba) else {
                    continue;
                };
                if t1 == t2 || c == d {
                    continue;
                }
                let old_triangles = [self.elements[t1], self.elements[t2]];
                let old_a = self.triangle_points(old_triangles[0]);
                let old_b = self.triangle_points(old_triangles[1]);
                let old_min = min_angle_deg(old_a.0, old_a.1, old_a.2)
                    .min(min_angle_deg(old_b.0, old_b.1, old_b.2));
                if old_min >= sliver_angle_deg {
                    continue;
                }
                let new1 = [c, a, d];
                let new2 = [c, d, b];
                let p1 = self.triangle_points(new1);
                let p2 = self.triangle_points(new2);
                let sa1 = signed_area(p1.0, p1.1, p1.2);
                let sa2 = signed_area(p2.0, p2.1, p2.2);
                if sa1 <= area_eps || sa2 <= area_eps {
                    continue;
                }
                let new_min = min_angle_deg(p1.0, p1.1, p1.2).min(min_angle_deg(p2.0, p2.1, p2.2));
                if new_min <= old_min + 1e-6 {
                    continue;
                }
                // The new diagonal must not already exist.
                if edge_map.contains_key(&edge_key(c, d)) {
                    continue;
                }
                if touched_vertices.contains(&c) || touched_vertices.contains(&d) {
                    continue;
                }
                for v in [a, b, c, d] {
                    touched_vertices.insert(v);
                }
                flips.push((t1, t2, new1, new2));
            }
            if flips.is_empty() {
                break;
            }
            for (t1, t2, new1, new2) in &flips {
                self.elements[*t1] = *new1;
                self.elements[*t2] = *new2;
            }
            total += flips.len();
        }
        total
    }

    fn laplacian_smooth(&mut self, iterations: usize) -> usize {
        let scale = self
            .bbox()
            .map_or(1.0, |b| b.width().max(b.height()).max(1.0));
        let area_eps = 1e-14 * scale * scale;
        let n = self.nodes.len();
        let boundary = self.boundary_vertex_set();
        let constraint_vertices = self.constraint_vertex_set();
        let boundary_segments: Vec<BoundarySegment> = self
            .boundary_edges()
            .into_iter()
            .map(|(a, b)| BoundarySegment {
                a: self.nodes[a as usize],
                b: self.nodes[b as usize],
            })
            .collect();
        let boundary_tree = RTree::bulk_load(boundary_segments);
        let mut neighbors: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut incident: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (ti, tri) in self.elements.iter().enumerate() {
            let [a, b, c] = *tri;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                neighbors[u as usize].push(v);
                neighbors[v as usize].push(u);
            }
            for v in tri {
                incident[*v as usize].push(ti);
            }
        }
        for list in &mut neighbors {
            list.sort_unstable();
            list.dedup();
        }
        let mut moved_total = 0usize;
        for _ in 0..iterations {
            let mut moved_this_pass = 0usize;
            for v in 0..n {
                if boundary.contains(&(v as u32))
                    || constraint_vertices.contains(&(v as u32))
                    || neighbors[v].is_empty()
                {
                    continue;
                }
                let old = self.nodes[v];
                let mut sx = 0.0;
                let mut sy = 0.0;
                for &u in &neighbors[v] {
                    sx += self.nodes[u as usize].x;
                    sy += self.nodes[u as usize].y;
                }
                let count = neighbors[v].len() as f64;
                let mean_edge_len = neighbors[v]
                    .iter()
                    .map(|&u| old.distance(self.nodes[u as usize]))
                    .sum::<f64>()
                    / count;
                let candidate = Point::new(sx / count, sy / count);
                let old_local = local_min_angle(self, v, &incident[v]);
                // Temporarily move and validate incident triangles.
                self.nodes[v] = candidate;
                let mut valid = true;
                for &ti in &incident[v] {
                    let (a, b, c) = self.triangle_points(self.elements[ti]);
                    if signed_area(a, b, c) <= area_eps {
                        valid = false;
                        break;
                    }
                }
                if valid {
                    // Keep interior nodes away from the boundary and from
                    // collapsing onto a neighbour; otherwise smoothing can
                    // create tiny boundary slivers even while improving
                    // local angles.
                    let min_boundary = boundary_tree
                        .nearest_neighbor(&[candidate.x, candidate.y])
                        .map_or(f64::INFINITY, |seg| {
                            point_segment_distance(candidate, seg.a, seg.b)
                        });
                    if min_boundary < 0.50 * mean_edge_len {
                        valid = false;
                    }
                }
                if valid {
                    for &u in &neighbors[v] {
                        if candidate.distance(self.nodes[u as usize]) < 0.40 * mean_edge_len {
                            valid = false;
                            break;
                        }
                    }
                }
                if !valid {
                    self.nodes[v] = old;
                    continue;
                }
                let new_local = local_min_angle(self, v, &incident[v]);
                if new_local > old_local + 1e-9 {
                    moved_this_pass += 1;
                } else {
                    self.nodes[v] = old;
                }
            }
            moved_total += moved_this_pass;
            if moved_this_pass == 0 {
                break;
            }
        }
        moved_total
    }

    fn fv_flip_obtuse(
        &mut self,
        obtuse_angle_deg: f64,
        min_angle_floor_deg: f64,
        area_eps: f64,
    ) -> usize {
        let protected: BTreeSet<(u32, u32)> = self.constraint_edges().into_iter().collect();
        type EdgeAdjacency = BTreeMap<(u32, u32), Vec<(usize, u32, u32)>>;
        let mut edge_map: EdgeAdjacency = BTreeMap::new();
        for (ti, tri) in self.elements.iter().enumerate() {
            for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                edge_map
                    .entry(edge_key(e.0, e.1))
                    .or_default()
                    .push((ti, e.0, e.1));
            }
        }
        let mut touched_vertices: BTreeSet<u32> = BTreeSet::new();
        let mut flips: Vec<(usize, usize, [u32; 3], [u32; 3])> = Vec::new();
        for (&(a, b), adj) in &edge_map {
            if adj.len() != 2 || protected.contains(&(a, b)) {
                continue;
            }
            if touched_vertices.contains(&a) || touched_vertices.contains(&b) {
                continue;
            }
            let mut t_ab: Option<(usize, u32)> = None;
            let mut t_ba: Option<(usize, u32)> = None;
            for &(ti, from, to) in adj {
                let tri = self.elements[ti];
                let opp = tri
                    .iter()
                    .copied()
                    .find(|&v| v != from && v != to)
                    .unwrap_or(from);
                if from == a && to == b {
                    t_ab = Some((ti, opp));
                } else if from == b && to == a {
                    t_ba = Some((ti, opp));
                }
            }
            let (Some((t1, c)), Some((t2, d))) = (t_ab, t_ba) else {
                continue;
            };
            if t1 == t2 || c == d {
                continue;
            }
            let old_t1 = self.triangle_points(self.elements[t1]);
            let old_t2 = self.triangle_points(self.elements[t2]);
            let old_angles1 = triangle_angles_deg(old_t1.0, old_t1.1, old_t1.2);
            let old_angles2 = triangle_angles_deg(old_t2.0, old_t2.1, old_t2.2);
            let old_max = old_angles1[0]
                .max(old_angles1[1])
                .max(old_angles1[2])
                .max(old_angles2[0].max(old_angles2[1]).max(old_angles2[2]));
            if old_max <= obtuse_angle_deg - 1e-9 {
                continue;
            }
            let old_min = old_angles1[0]
                .min(old_angles1[1])
                .min(old_angles1[2])
                .min(old_angles2[0].min(old_angles2[1]).min(old_angles2[2]));
            let new1 = [c, a, d];
            let new2 = [c, d, b];
            let p1 = self.triangle_points(new1);
            let p2 = self.triangle_points(new2);
            if signed_area(p1.0, p1.1, p1.2) <= area_eps
                || signed_area(p2.0, p2.1, p2.2) <= area_eps
            {
                continue;
            }
            let a1 = triangle_angles_deg(p1.0, p1.1, p1.2);
            let a2 = triangle_angles_deg(p2.0, p2.1, p2.2);
            let new_min = a1[0].min(a1[1]).min(a1[2]).min(a2[0].min(a2[1]).min(a2[2]));
            let new_max = a1[0].max(a1[1]).max(a1[2]).max(a2[0].max(a2[1]).max(a2[2]));
            let floor = old_min.min(min_angle_floor_deg);
            if new_min + 1e-9 < floor || new_max + 1e-6 >= old_max {
                continue;
            }
            if edge_map.contains_key(&edge_key(c, d)) {
                continue;
            }
            if touched_vertices.contains(&c) || touched_vertices.contains(&d) {
                continue;
            }
            for v in [a, b, c, d] {
                touched_vertices.insert(v);
            }
            flips.push((t1, t2, new1, new2));
        }
        for (t1, t2, new1, new2) in &flips {
            self.elements[*t1] = *new1;
            self.elements[*t2] = *new2;
        }
        flips.len()
    }

    fn fv_smooth_interior(
        &mut self,
        smoothing: f64,
        min_angle_floor_deg: f64,
        area_eps: f64,
    ) -> usize {
        let n = self.nodes.len();
        let boundary = self.boundary_vertex_set();
        let constraint_vertices = self.constraint_vertex_set();
        let mut neighbors: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut incident: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (ti, tri) in self.elements.iter().enumerate() {
            let [a, b, c] = *tri;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                neighbors[u as usize].push(v);
                neighbors[v as usize].push(u);
            }
            for v in tri {
                incident[*v as usize].push(ti);
            }
        }
        for list in &mut neighbors {
            list.sort_unstable();
            list.dedup();
        }
        let objective = |mesh: &Mesh, tris: &[usize]| -> f64 {
            let mut sum = 0.0;
            for &ti in tris {
                let (a, b, c) = mesh.triangle_points(mesh.elements[ti]);
                let angles = triangle_angles_deg(a, b, c);
                for ang in angles {
                    let d = ang - 60.0;
                    sum += d * d;
                }
            }
            sum
        };
        let mut moved = 0usize;
        for v in 0..n {
            if boundary.contains(&(v as u32))
                || constraint_vertices.contains(&(v as u32))
                || incident[v].is_empty()
            {
                continue;
            }
            let old = self.nodes[v];
            let mut old_min = f64::INFINITY;
            for &ti in &incident[v] {
                let (a, b, c) = self.triangle_points(self.elements[ti]);
                let angles = triangle_angles_deg(a, b, c);
                old_min = old_min.min(angles[0].min(angles[1]).min(angles[2]));
            }
            let old_obj = objective(self, &incident[v]);
            let count = neighbors[v].len() as f64;
            let mean_edge_len = neighbors[v]
                .iter()
                .map(|&u| old.distance(self.nodes[u as usize]))
                .sum::<f64>()
                / count;
            if mean_edge_len <= 0.0 {
                continue;
            }
            let mut sx = 0.0;
            let mut sy = 0.0;
            let mut weight = 0.0;
            for &ti in &incident[v] {
                let (a, b, c) = self.triangle_points(self.elements[ti]);
                let area = triangle_area(a, b, c);
                if area <= 0.0 {
                    continue;
                }
                let centroid = Point::new((a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0);
                let longest = a
                    .distance(b)
                    .max(b.distance(c))
                    .max(c.distance(a))
                    .max(f64::MIN_POSITIVE);
                let center = triangle_circumcenter(a, b, c)
                    .filter(|cc| cc.distance(centroid) <= 1.5 * longest)
                    .unwrap_or(centroid);
                let target =
                    Point::new(0.5 * (centroid.x + center.x), 0.5 * (centroid.y + center.y));
                sx += target.x * area;
                sy += target.y * area;
                weight += area;
            }
            if weight <= 0.0 {
                continue;
            }
            let target = Point::new(sx / weight, sy / weight);
            let candidate = Point::new(
                old.x + smoothing * (target.x - old.x),
                old.y + smoothing * (target.y - old.y),
            );
            let mut valid = true;
            for &u in &neighbors[v] {
                if candidate.distance(self.nodes[u as usize]) < 0.30 * mean_edge_len {
                    valid = false;
                    break;
                }
            }
            if !valid {
                continue;
            }
            self.nodes[v] = candidate;
            for &ti in &incident[v] {
                let (a, b, c) = self.triangle_points(self.elements[ti]);
                if signed_area(a, b, c) <= area_eps {
                    valid = false;
                    break;
                }
            }
            if valid {
                let mut new_min = f64::INFINITY;
                for &ti in &incident[v] {
                    let (a, b, c) = self.triangle_points(self.elements[ti]);
                    let angles = triangle_angles_deg(a, b, c);
                    new_min = new_min.min(angles[0].min(angles[1]).min(angles[2]));
                }
                let new_obj = objective(self, &incident[v]);
                if new_min + 1e-9 < old_min.min(min_angle_floor_deg) || new_obj >= old_obj - 1e-12 {
                    valid = false;
                }
            }
            if valid {
                moved += 1;
            } else {
                self.nodes[v] = old;
            }
        }
        moved
    }

    /// Deterministic finite-volume orthogonality optimization.
    ///
    /// Obtuse triangles are reduced by flipping interior non-constraint edges
    /// and free interior vertices are shifted toward an area-weighted
    /// centroid/circumcenter target. Boundary vertices and vertices/edges in
    /// PSLG constraint groups are locked. Triangle orientation, strict
    /// positive areas, 2-manifold topology, and fixed-seed determinism are
    /// preserved.
    pub fn optimize_fv(&mut self, params: &FvOptimizeParams) -> FvOptimizeReport {
        let before = self.quality(None);
        let mut report = FvOptimizeReport {
            min_angle_before_deg: before.min_angle_deg,
            min_angle_after_deg: before.min_angle_deg,
            obtuse_before: before.obtuse_count,
            obtuse_after: before.obtuse_count,
            orthogonality_mean_before_deg: before.fv_orthogonality_mean_deg,
            orthogonality_mean_after_deg: before.fv_orthogonality_mean_deg,
            orthogonality_max_before_deg: before.fv_orthogonality_max_deg,
            orthogonality_max_after_deg: before.fv_orthogonality_max_deg,
            ..FvOptimizeReport::default()
        };
        if self.elements.is_empty() {
            return report;
        }
        let scale = self
            .bbox()
            .map_or(1.0, |b| b.width().max(b.height()).max(1.0));
        let area_eps = 1e-14 * scale * scale;
        let min_floor = params.min_angle_deg.clamp(0.0, 60.0);
        let smoothing = params.smoothing.clamp(0.0, 1.0);
        let max_iter = params.max_iter.max(1);
        for _ in 0..max_iter {
            let mut changed = false;
            if params.flip_obtuse {
                let flips = self.fv_flip_obtuse(params.obtuse_angle_deg, min_floor, area_eps);
                report.flips += flips;
                changed |= flips > 0;
            }
            if params.smooth_interior && smoothing > 0.0 {
                let moves = self.fv_smooth_interior(smoothing, min_floor, area_eps);
                report.smoothed_moves += moves;
                changed |= moves > 0;
            }
            report.iterations += 1;
            if !changed {
                break;
            }
        }
        let after = self.quality(None);
        report.min_angle_after_deg = after.min_angle_deg;
        report.obtuse_after = after.obtuse_count;
        report.orthogonality_mean_after_deg = after.fv_orthogonality_mean_deg;
        report.orthogonality_max_after_deg = after.fv_orthogonality_max_deg;
        report
    }

    /// Extract a valid 2-manifold sub-mesh whose element centroids lie inside
    /// ``domain``. Elevation, constraint tags, and boundary open/land labels
    /// are preserved; new cut boundary segments are tagged as land.
    pub fn clip_to_domain(&self, domain: &MultiPolygon) -> Result<Mesh, MeshError> {
        if domain.is_empty() {
            return Err(MeshError::InvalidInput(
                "clip domain contains no polygons".into(),
            ));
        }
        if self.elements.is_empty() {
            return Err(MeshError::InvalidInput(
                "cannot clip a mesh with no elements".into(),
            ));
        }
        let index = crate::geometry::DomainIndex::new(domain.clone());
        let mut old_to_new: Vec<Option<u32>> = vec![None; self.nodes.len()];
        let mut new_to_old: Vec<u32> = Vec::new();
        let mut new_nodes: Vec<Point> = Vec::new();
        let mut new_z: Vec<f64> = Vec::new();
        let mut new_elements: Vec<[u32; 3]> = Vec::new();
        let mut kept = 0usize;
        for tri in &self.elements {
            let (a, b, c) = self.triangle_points(*tri);
            let centroid = Point::new((a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0);
            if !index.locate(centroid).is_inside_or_boundary() {
                continue;
            }
            let mut mapped = [0u32; 3];
            for (k, &v) in tri.iter().enumerate() {
                let vi = v as usize;
                let ni = if let Some(existing) = old_to_new[vi] {
                    existing
                } else {
                    let fresh = new_nodes.len() as u32;
                    old_to_new[vi] = Some(fresh);
                    new_nodes.push(self.nodes[vi]);
                    new_z.push(self.z.get(vi).copied().unwrap_or(0.0));
                    new_to_old.push(v);
                    fresh
                };
                mapped[k] = ni;
            }
            new_elements.push(mapped);
            kept += 1;
        }
        if kept == 0 {
            return Err(MeshError::InvalidInput(
                "clip polygon contains no mesh elements".into(),
            ));
        }

        // Record boundary edge metadata (tag + label) from original nodestrings.
        let orig_boundary: BTreeSet<(u32, u32)> = self
            .boundary_edges()
            .into_iter()
            .map(|(a, b)| edge_key(a, b))
            .collect();
        let mut edge_info: BTreeMap<(u32, u32), (BoundaryTag, Option<String>)> = BTreeMap::new();
        for ns in &self.nodestrings {
            let k = ns.nodes.len();
            for i in 0..k {
                let a = ns.nodes[i];
                let b = ns.nodes[(i + 1) % k];
                if i + 1 == k && !orig_boundary.contains(&edge_key(a, b)) {
                    continue;
                }
                edge_info.insert(edge_key(a, b), (ns.tag, ns.label.clone()));
            }
        }
        let mut out = Mesh::new(self.title.clone(), new_nodes, new_z, new_elements)
            .map_err(MeshError::InvalidInput)?;
        // Rebuild boundary nodestrings from the clipped boundary loops.
        let boundary = out.boundary_edges();
        let boundary_set: BTreeSet<(u32, u32)> = boundary.iter().copied().collect();
        let mut new_edge_info: BTreeMap<(u32, u32), (BoundaryTag, Option<String>)> =
            BTreeMap::new();
        for &(a, b) in &boundary {
            let oa = new_to_old[a as usize];
            let ob = new_to_old[b as usize];
            let info = edge_info
                .get(&edge_key(oa, ob))
                .cloned()
                .unwrap_or((BoundaryTag::Land, None));
            new_edge_info.insert(edge_key(a, b), info);
        }
        let mut nodestrings: Vec<Nodestring> = Vec::new();
        for loop_nodes in out.boundary_loops() {
            let k = loop_nodes.len();
            let mut keys: Vec<(BoundaryTag, Option<String>)> = Vec::with_capacity(k);
            let mut all_edges_present = true;
            for i in 0..k {
                let a = loop_nodes[i];
                let b = loop_nodes[(i + 1) % k];
                if !boundary_set.contains(&(a, b)) {
                    all_edges_present = false;
                    break;
                }
                keys.push(
                    new_edge_info
                        .get(&edge_key(a, b))
                        .cloned()
                        .unwrap_or((BoundaryTag::Land, None)),
                );
            }
            if !all_edges_present {
                continue;
            }
            if keys.iter().all(|key| *key == keys[0]) {
                nodestrings.push(Nodestring {
                    tag: keys[0].0,
                    nodes: loop_nodes,
                    label: keys[0].1.clone(),
                });
                continue;
            }
            let start = (0..k)
                .find(|&i| keys[i] != keys[(i + k - 1) % k])
                .unwrap_or(0);
            let mut run_key = keys[start].clone();
            let mut run_nodes = vec![loop_nodes[start]];
            for step in 0..k {
                let i = (start + step) % k;
                let key = keys[i].clone();
                let next_node = loop_nodes[(i + 1) % k];
                if key != run_key {
                    nodestrings.push(Nodestring {
                        tag: run_key.0,
                        nodes: std::mem::take(&mut run_nodes),
                        label: run_key.1.clone(),
                    });
                    run_key = key;
                    run_nodes.push(loop_nodes[i]);
                }
                run_nodes.push(next_node);
            }
            if run_nodes.len() >= 2 {
                nodestrings.push(Nodestring {
                    tag: run_key.0,
                    nodes: run_nodes,
                    label: run_key.1,
                });
            }
        }
        nodestrings.sort_by_key(|ns| ns.tag);
        out.nodestrings = nodestrings;

        // Preserve constraint groups whose edges survive the clip.
        let mut clipped_edge_counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        for tri in &out.elements {
            for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                *clipped_edge_counts.entry(edge_key(e.0, e.1)).or_insert(0) += 1;
            }
        }
        let has_edge = |a: u32, b: u32| clipped_edge_counts.contains_key(&edge_key(a, b));
        for group in &self.constraint_groups {
            let mapped: Vec<Option<u32>> = group
                .nodes
                .iter()
                .map(|&v| old_to_new.get(v as usize).copied().flatten())
                .collect();
            let n = mapped.len();
            if n < 2 {
                continue;
            }
            let closing_ok = group.closed && n > 1 && mapped.iter().all(|m| m.is_some()) && {
                let first = mapped[0].unwrap();
                let last = mapped[n - 1].unwrap();
                let mut ok = has_edge(first, last);
                for w in mapped.windows(2) {
                    if !has_edge(w[0].unwrap(), w[1].unwrap()) {
                        ok = false;
                        break;
                    }
                }
                ok
            };
            if closing_ok {
                out.constraint_groups.push(ConstraintGroup {
                    tag: group.tag.clone(),
                    nodes: mapped.into_iter().map(|m| m.unwrap()).collect(),
                    closed: true,
                });
                continue;
            }
            let mut run: Vec<u32> = Vec::new();
            for m in mapped {
                match m {
                    Some(node) => {
                        let connected = run.last().is_none_or(|&prev| has_edge(prev, node));
                        if connected {
                            if run.last().copied() != Some(node) {
                                run.push(node);
                            }
                        } else {
                            if run.len() >= 2 {
                                out.constraint_groups.push(ConstraintGroup {
                                    tag: group.tag.clone(),
                                    nodes: std::mem::take(&mut run),
                                    closed: false,
                                });
                            } else {
                                run.clear();
                            }
                            run.push(node);
                        }
                    }
                    None => {
                        if run.len() >= 2 {
                            out.constraint_groups.push(ConstraintGroup {
                                tag: group.tag.clone(),
                                nodes: std::mem::take(&mut run),
                                closed: false,
                            });
                        } else {
                            run.clear();
                        }
                    }
                }
            }
            if run.len() >= 2 {
                out.constraint_groups.push(ConstraintGroup {
                    tag: group.tag.clone(),
                    nodes: run,
                    closed: false,
                });
            }
        }
        Ok(out)
    }

    /// Remove low-valence boundary vertices that create boundary slivers.
    ///
    /// For a boundary vertex incident to exactly two triangles, the two
    /// triangles can be replaced by the single triangle joining the remaining
    /// neighbours (oriented consistently with the surrounding manifold). The
    /// removal is accepted only when it strictly raises the local minimum
    /// angle, preserves directed-edge orientation and 2-manifoldness, and the
    /// vertex is not a PSLG constraint vertex. Returns the number of removed
    /// boundary vertices.
    fn fix_boundary_slivers(&mut self, angle_target_deg: f64) -> usize {
        let scale = self
            .bbox()
            .map_or(1.0, |b| b.width().max(b.height()).max(1.0));
        let area_eps = 1e-14 * scale * scale;
        let constraint_vertices = self.constraint_vertex_set();
        let mut removed = 0usize;
        let max_passes = 128usize;
        for _ in 0..max_passes {
            let n = self.nodes.len();
            let boundary = self.boundary_vertex_set();
            let mut incident: Vec<Vec<usize>> = vec![Vec::new(); n];
            for (ti, tri) in self.elements.iter().enumerate() {
                for &v in tri {
                    incident[v as usize].push(ti);
                }
            }
            let mut candidate: Option<(usize, usize, [u32; 3])> = None;
            'vertices: for (v, tris) in incident.iter().enumerate() {
                if !boundary.contains(&(v as u32)) || constraint_vertices.contains(&(v as u32)) {
                    continue;
                }
                if tris.len() == 1 {
                    // Ear/tip boundary vertex: remove its single sliver triangle
                    // when its two neighbours already share an interior edge.
                    let ti = tris[0];
                    let tri = self.elements[ti];
                    let (a, b, c) = self.triangle_points(tri);
                    let ang = triangle_angles_deg(a, b, c);
                    if ang[0].min(ang[1]).min(ang[2]) >= angle_target_deg - 1e-9 {
                        continue;
                    }
                    let others: Vec<u32> =
                        tri.iter().copied().filter(|&u| u as usize != v).collect();
                    if others.len() != 2 {
                        continue;
                    }
                    let shared_count = self
                        .elements
                        .iter()
                        .filter(|t| t.contains(&others[0]) && t.contains(&others[1]))
                        .count();
                    if shared_count != 2 {
                        continue;
                    }
                    let mut trial: Vec<[u32; 3]> = Vec::with_capacity(self.elements.len() - 1);
                    for (tj, t) in self.elements.iter().enumerate() {
                        if tj != ti {
                            trial.push(*t);
                        }
                    }
                    if !mesh_links_are_manifold(&trial, &tri) {
                        continue;
                    }
                    candidate = Some((ti, usize::MAX, [0, 0, 0]));
                    break 'vertices;
                }
                if tris.len() != 2 {
                    continue;
                }
                let t1 = tris[0];
                let t2 = tris[1];
                if t1 == t2 {
                    continue;
                }
                let e1 = self.elements[t1];
                let e2 = self.elements[t2];
                let (a1, b1, c1) = self.triangle_points(e1);
                let (a2, b2, c2) = self.triangle_points(e2);
                let old_min = min_angle_deg(a1, b1, c1).min(min_angle_deg(a2, b2, c2));
                if old_min >= angle_target_deg - 1e-9 {
                    continue;
                }
                let shared: Vec<u32> = e1
                    .iter()
                    .copied()
                    .filter(|&u| u as usize != v && e2.contains(&u))
                    .collect();
                if shared.len() != 1 {
                    continue;
                }
                let x = shared[0];
                let mut neighbors: Vec<u32> = Vec::with_capacity(3);
                for tri in [e1, e2] {
                    for &u in &tri {
                        if u as usize != v && !neighbors.contains(&u) {
                            neighbors.push(u);
                        }
                    }
                }
                if neighbors.len() != 3 {
                    continue;
                }
                let ends: Vec<u32> = neighbors.iter().copied().filter(|&u| u != x).collect();
                if ends.len() != 2 {
                    continue;
                }
                let (p0, p1) = (ends[0], ends[1]);
                let mut new_tri = [p0, x, p1];
                let pa = self.nodes[new_tri[0] as usize];
                let pb = self.nodes[new_tri[1] as usize];
                let pc = self.nodes[new_tri[2] as usize];
                let mut area = signed_area(pa, pb, pc);
                if area.abs() <= area_eps {
                    continue;
                }
                if area < 0.0 {
                    new_tri.swap(1, 2);
                    area = -area;
                }
                let _ = area;
                let q0 = self.nodes[new_tri[0] as usize];
                let q1 = self.nodes[new_tri[1] as usize];
                let q2 = self.nodes[new_tri[2] as usize];
                let new_min = min_angle_deg(q0, q1, q2);
                if new_min <= old_min + 1e-6 {
                    continue;
                }
                let mut sorted_new = new_tri;
                sorted_new.sort_unstable();
                let duplicate_face = self.elements.iter().enumerate().any(|(ti, tri)| {
                    if ti == t1 || ti == t2 {
                        return false;
                    }
                    let mut s = *tri;
                    s.sort_unstable();
                    s == sorted_new
                });
                if duplicate_face {
                    continue;
                }
                // Validate orientation/manifoldness after the local retriangulation.
                let mut directed: BTreeSet<(u32, u32)> = BTreeSet::new();
                let mut edge_counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
                let mut valid = true;
                for (ti, tri) in self.elements.iter().enumerate() {
                    if ti == t1 || ti == t2 {
                        continue;
                    }
                    for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                        if !directed.insert(e) {
                            valid = false;
                            break;
                        }
                        *edge_counts.entry(edge_key(e.0, e.1)).or_insert(0) += 1;
                    }
                    if !valid {
                        break;
                    }
                }
                if !valid {
                    continue;
                }
                for e in [
                    (new_tri[0], new_tri[1]),
                    (new_tri[1], new_tri[2]),
                    (new_tri[2], new_tri[0]),
                ] {
                    if !directed.insert(e) {
                        valid = false;
                        break;
                    }
                    let count = edge_counts.entry(edge_key(e.0, e.1)).or_insert(0);
                    *count += 1;
                    if *count > 2 {
                        valid = false;
                        break;
                    }
                }
                if !valid {
                    continue;
                }
                let boundary_edges_new = [
                    (new_tri[0], new_tri[1]),
                    (new_tri[1], new_tri[2]),
                    (new_tri[2], new_tri[0]),
                ]
                .iter()
                .filter(|&&(a, b)| edge_counts.get(&edge_key(a, b)).copied().unwrap_or(0) == 1)
                .count();
                if boundary_edges_new == 0 {
                    continue;
                }
                let mut trial: Vec<[u32; 3]> = Vec::with_capacity(self.elements.len() - 1);
                for (ti, tri) in self.elements.iter().enumerate() {
                    if ti != t1 && ti != t2 {
                        trial.push(*tri);
                    }
                }
                trial.push(new_tri);
                if !mesh_links_are_manifold(&trial, &neighbors) {
                    continue;
                }
                candidate = Some((t1, t2, new_tri));
                break 'vertices;
            }
            let Some((t1, t2, new_tri)) = candidate else {
                break;
            };
            let mut new_elements = Vec::with_capacity(self.elements.len() - 1);
            for (ti, tri) in self.elements.iter().enumerate() {
                if ti == t1 || (t2 != usize::MAX && ti == t2) {
                    continue;
                }
                new_elements.push(*tri);
            }
            if t2 != usize::MAX {
                new_elements.push(new_tri);
            }
            self.elements = new_elements;
            removed += 1;
        }
        if removed > 0 {
            self.compact_used_nodes();
        }
        removed
    }

    /// Collapse short boundary edges on low-angle sliver triangles into one
    /// endpoint when the resulting local minimum angle strictly improves and
    /// all directed-edge/manifold invariants hold. Constraint vertices are
    /// never dropped. Returns the number of collapsed boundary edges.
    fn collapse_boundary_slivers(&mut self, angle_target_deg: f64, area_eps: f64) -> usize {
        let constraint_vertices = self.constraint_vertex_set();
        let mut collapsed = 0usize;
        let max_passes = 128usize;
        for _ in 0..max_passes {
            let n = self.nodes.len();
            let boundary = self.boundary_vertex_set();
            let mut incident: Vec<Vec<usize>> = vec![Vec::new(); n];
            for (ti, tri) in self.elements.iter().enumerate() {
                for &v in tri {
                    incident[v as usize].push(ti);
                }
            }
            // Collect boundary edges touching a low-angle triangle.
            let mut candidate_edges: Vec<(u32, u32)> = Vec::new();
            for tri in &self.elements {
                let (a, b, c) = self.triangle_points(*tri);
                let ang = triangle_angles_deg(a, b, c);
                if ang[0].min(ang[1]).min(ang[2]) >= angle_target_deg - 1e-9 {
                    continue;
                }
                for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                    let (u, v) = if u < v { (u, v) } else { (v, u) };
                    if boundary.contains(&u)
                        && boundary.contains(&v)
                        && !candidate_edges.contains(&(u, v))
                    {
                        candidate_edges.push((u, v));
                    }
                }
            }
            candidate_edges.sort_unstable();
            let mut best: Option<(f64, u32, u32, Vec<[u32; 3]>)> = None;
            for (u, v) in candidate_edges {
                for (keep, drop) in [(u, v), (v, u)] {
                    if constraint_vertices.contains(&drop) {
                        continue;
                    }
                    if !boundary.contains(&keep) || !boundary.contains(&drop) {
                        continue;
                    }
                    if incident[drop as usize].is_empty() || incident[drop as usize].len() > 8 {
                        continue;
                    }
                    // Limit collapses to locally short boundary edges.
                    let mut edge_lens: Vec<f64> = Vec::new();
                    for ti in incident[keep as usize]
                        .iter()
                        .chain(incident[drop as usize].iter())
                    {
                        let tri = self.elements[*ti];
                        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                            if !(a == drop && b == keep || a == keep && b == drop) {
                                edge_lens
                                    .push(self.nodes[a as usize].distance(self.nodes[b as usize]));
                            }
                        }
                    }
                    let mean_edge = if edge_lens.is_empty() {
                        1.0
                    } else {
                        edge_lens.iter().sum::<f64>() / edge_lens.len() as f64
                    };
                    let collapse_len =
                        self.nodes[keep as usize].distance(self.nodes[drop as usize]);
                    if collapse_len > 2.0 * mean_edge.max(1e-12) {
                        continue;
                    }
                    let mut new_elements: Vec<[u32; 3]> = Vec::with_capacity(self.elements.len());
                    for tri in &self.elements {
                        let has_drop = tri.contains(&drop);
                        let has_keep = tri.contains(&keep);
                        if has_drop && has_keep {
                            continue;
                        }
                        if has_drop {
                            new_elements.push([
                                if tri[0] == drop { keep } else { tri[0] },
                                if tri[1] == drop { keep } else { tri[1] },
                                if tri[2] == drop { keep } else { tri[2] },
                            ]);
                        } else {
                            new_elements.push(*tri);
                        }
                    }
                    let mut directed: BTreeSet<(u32, u32)> = BTreeSet::new();
                    let mut edge_counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
                    let mut valid = true;
                    for tri in &new_elements {
                        let (a, b, c) = self.triangle_points(*tri);
                        if signed_area(a, b, c) <= area_eps {
                            valid = false;
                            break;
                        }
                        for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                            if !directed.insert(e) {
                                valid = false;
                                break;
                            }
                            let count = edge_counts.entry(edge_key(e.0, e.1)).or_insert(0);
                            *count += 1;
                            if *count > 2 {
                                valid = false;
                                break;
                            }
                        }
                        if !valid {
                            break;
                        }
                    }
                    if !valid {
                        continue;
                    }
                    let mut affected: Vec<u32> = Vec::new();
                    for tri in &self.elements {
                        if tri.contains(&keep) || tri.contains(&drop) {
                            for &u in tri {
                                if !affected.contains(&u) {
                                    affected.push(u);
                                }
                            }
                        }
                    }
                    if !mesh_links_are_manifold(&new_elements, &affected) {
                        continue;
                    }
                    let old_local_min = incident[keep as usize]
                        .iter()
                        .chain(incident[drop as usize].iter())
                        .map(|&ti| {
                            let (a, b, c) = self.triangle_points(self.elements[ti]);
                            let ang = triangle_angles_deg(a, b, c);
                            ang[0].min(ang[1]).min(ang[2])
                        })
                        .fold(f64::INFINITY, f64::min);
                    let new_local_min = new_elements
                        .iter()
                        .filter(|tri| tri.contains(&keep))
                        .map(|tri| {
                            let (a, b, c) = self.triangle_points(*tri);
                            let ang = triangle_angles_deg(a, b, c);
                            ang[0].min(ang[1]).min(ang[2])
                        })
                        .fold(f64::INFINITY, f64::min);
                    if !new_local_min.is_finite() || new_local_min <= old_local_min + 1e-6 {
                        continue;
                    }
                    if best
                        .as_ref()
                        .is_none_or(|(best_min, _, _, _)| new_local_min > *best_min + 1e-12)
                    {
                        best = Some((new_local_min, keep, drop, new_elements));
                    }
                }
            }
            let Some((_, keep, drop, new_elements)) = best else {
                break;
            };
            let _ = (keep, drop);
            self.elements = new_elements;
            collapsed += 1;
            // Compact removed reference to drop before next pass indices shift.
            self.compact_used_nodes();
        }
        collapsed
    }

    /// Deterministically move free interior vertices to improve low-angle
    /// triangles (especially boundary-adjacent slivers).
    ///
    /// Candidate positions are generated along the line from the vertex
    /// toward the midpoint of the opposite edge of each incident low-angle
    /// triangle (and toward the neighbour centroid), then accepted only if
    /// every incident triangle stays strictly CCW and the local minimum angle
    /// strictly increases. Boundary and constraint vertices stay locked.
    fn improve_sliver_angles(
        &mut self,
        angle_target_deg: f64,
        area_eps: f64,
        max_passes: usize,
    ) -> usize {
        let n = self.nodes.len();
        if n == 0 || self.elements.is_empty() {
            return 0;
        }
        let boundary = self.boundary_vertex_set();
        let constraint_vertices = self.constraint_vertex_set();
        let boundary_segments: Vec<BoundarySegment> = self
            .boundary_edges()
            .into_iter()
            .map(|(a, b)| BoundarySegment {
                a: self.nodes[a as usize],
                b: self.nodes[b as usize],
            })
            .collect();
        let boundary_tree = if boundary_segments.is_empty() {
            None
        } else {
            Some(RTree::bulk_load(boundary_segments))
        };
        let mut total_moved = 0usize;
        let alphas = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45];
        for _ in 0..max_passes.max(1) {
            let has_low = self.elements.iter().any(|tri| {
                let (a, b, c) = self.triangle_points(*tri);
                let ang = triangle_angles_deg(a, b, c);
                ang[0].min(ang[1]).min(ang[2]) < angle_target_deg - 1e-9
            });
            if !has_low {
                break;
            }
            let mut incident: Vec<Vec<usize>> = vec![Vec::new(); n];
            for (ti, tri) in self.elements.iter().enumerate() {
                for &v in tri {
                    incident[v as usize].push(ti);
                }
            }
            let mut moved_pass = 0usize;
            for (v, incident_v) in incident.iter().enumerate() {
                if boundary.contains(&(v as u32))
                    || constraint_vertices.contains(&(v as u32))
                    || incident_v.is_empty()
                {
                    continue;
                }
                let old_pos = self.nodes[v];
                let mut old_min = f64::INFINITY;
                let mut bad_tris: Vec<usize> = Vec::new();
                for &ti in incident_v {
                    let (a, b, c) = self.triangle_points(self.elements[ti]);
                    let ang = triangle_angles_deg(a, b, c);
                    let m = ang[0].min(ang[1]).min(ang[2]);
                    old_min = old_min.min(m);
                    if m < angle_target_deg - 1e-9 {
                        bad_tris.push(ti);
                    }
                }
                if bad_tris.is_empty() {
                    continue;
                }
                let mut neighbors: Vec<u32> = Vec::new();
                for &ti in incident_v {
                    for &u in &self.elements[ti] {
                        if u as usize != v && !neighbors.contains(&u) {
                            neighbors.push(u);
                        }
                    }
                }
                if neighbors.is_empty() {
                    continue;
                }
                neighbors.sort_unstable();
                let mean_len = neighbors
                    .iter()
                    .map(|&u| old_pos.distance(self.nodes[u as usize]))
                    .sum::<f64>()
                    / neighbors.len() as f64;
                if mean_len <= 0.0 {
                    continue;
                }
                let mut candidates: Vec<Point> = Vec::new();
                for &ti in &bad_tris {
                    let opp: Vec<u32> = self.elements[ti]
                        .iter()
                        .copied()
                        .filter(|&u| u as usize != v)
                        .collect();
                    if opp.len() != 2 {
                        continue;
                    }
                    let mid = self.nodes[opp[0] as usize].midpoint(self.nodes[opp[1] as usize]);
                    for alpha in alphas {
                        candidates.push(Point::new(
                            old_pos.x + alpha * (mid.x - old_pos.x),
                            old_pos.y + alpha * (mid.y - old_pos.y),
                        ));
                    }
                }
                let mut sx = 0.0;
                let mut sy = 0.0;
                for &u in &neighbors {
                    sx += self.nodes[u as usize].x;
                    sy += self.nodes[u as usize].y;
                }
                let mean_pt = Point::new(sx / neighbors.len() as f64, sy / neighbors.len() as f64);
                for alpha in [0.25, 0.50] {
                    candidates.push(Point::new(
                        old_pos.x + alpha * (mean_pt.x - old_pos.x),
                        old_pos.y + alpha * (mean_pt.y - old_pos.y),
                    ));
                }
                let mut best: Option<(f64, Point)> = None;
                for cand in candidates {
                    if self.nodes[v].distance(cand) <= 1e-12 {
                        continue;
                    }
                    let min_neighbor = neighbors
                        .iter()
                        .map(|&u| cand.distance(self.nodes[u as usize]))
                        .fold(f64::INFINITY, f64::min);
                    if min_neighbor < 0.20 * mean_len {
                        continue;
                    }
                    if let Some(tree) = boundary_tree.as_ref() {
                        let clear = tree
                            .nearest_neighbor(&[cand.x, cand.y])
                            .map_or(f64::INFINITY, |seg| {
                                point_segment_distance(cand, seg.a, seg.b)
                            });
                        if clear < 0.08 * mean_len {
                            continue;
                        }
                    }
                    self.nodes[v] = cand;
                    let mut valid = true;
                    let mut new_min = f64::INFINITY;
                    for &ti in incident_v {
                        let (a, b, c) = self.triangle_points(self.elements[ti]);
                        if signed_area(a, b, c) <= area_eps {
                            valid = false;
                            break;
                        }
                        let ang = triangle_angles_deg(a, b, c);
                        new_min = new_min.min(ang[0].min(ang[1]).min(ang[2]));
                    }
                    self.nodes[v] = old_pos;
                    if valid
                        && new_min.is_finite()
                        && new_min > old_min + 1e-6
                        && best
                            .as_ref()
                            .is_none_or(|(best_min, _)| new_min > *best_min + 1e-12)
                    {
                        best = Some((new_min, cand));
                    }
                }
                if let Some((_, pos)) = best {
                    self.nodes[v] = pos;
                    moved_pass += 1;
                }
            }
            total_moved += moved_pass;
            if moved_pass == 0 {
                break;
            }
        }
        total_moved
    }

    fn boundary_vertex_set(&self) -> BTreeSet<u32> {
        let mut set = BTreeSet::new();
        for (a, b) in self.boundary_edges() {
            set.insert(a);
            set.insert(b);
        }
        set
    }

    /// Validate manifold topology, orientation, uniqueness, and boundary integrity.
    pub fn validate(&self) -> ValidationReport {
        let mut report = ValidationReport::default();
        if self.nodes.len() != self.z.len() {
            report.errors.push(format!(
                "node/elevation length mismatch: {} vs {}",
                self.nodes.len(),
                self.z.len()
            ));
        }
        if self.elements.is_empty() {
            report.errors.push("mesh has no elements".into());
            return report;
        }
        let n = self.nodes.len();
        for (i, p) in self.nodes.iter().enumerate() {
            if !(p.x.is_finite() && p.y.is_finite()) {
                report
                    .errors
                    .push(format!("node {i} has non-finite coordinates"));
            }
        }
        // Near-exact duplicate vertex detection.
        let scale = self
            .bbox()
            .map_or(1.0, |b| b.width().max(b.height()).max(1.0));
        let tol = 1e-11 * scale;
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            self.nodes[a]
                .x
                .partial_cmp(&self.nodes[b].x)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut duplicate_nodes = 0usize;
        for i in 1..order.len() {
            let a = order[i - 1];
            let b = order[i];
            if self.nodes[a].distance_sq(self.nodes[b]) <= tol * tol {
                duplicate_nodes += 1;
            }
        }
        if duplicate_nodes > 0 {
            report.errors.push(format!(
                "{duplicate_nodes} duplicate vertex pair(s) detected"
            ));
        }

        let mut used = vec![false; n];
        let mut edge_counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        let mut directed: BTreeSet<(u32, u32)> = BTreeSet::new();
        for (ti, tri) in self.elements.iter().enumerate() {
            let mut bad = false;
            for &v in tri {
                let idx = v as usize;
                if idx >= n {
                    report
                        .errors
                        .push(format!("element {ti} references out-of-range node {v}"));
                    bad = true;
                } else {
                    used[idx] = true;
                }
            }
            if bad {
                continue;
            }
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
                report
                    .errors
                    .push(format!("element {ti} has repeated vertices"));
                continue;
            }
            let (a, b, c) = self.triangle_points(*tri);
            let area = signed_area(a, b, c);
            if area == 0.0 {
                report.errors.push(format!("element {ti} has zero area"));
            } else if area < 0.0 {
                report.errors.push(format!(
                    "element {ti} is clockwise/inverted (signed area {area})"
                ));
            }
            for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                *edge_counts.entry(edge_key(e.0, e.1)).or_insert(0) += 1;
                if !directed.insert(e) {
                    report.errors.push(format!(
                        "duplicate directed edge ({}, {}) (inconsistent orientation or duplicate element)",
                        e.0, e.1
                    ));
                }
            }
        }
        for &(a, b) in edge_counts.keys() {
            let c = edge_counts[&(a, b)];
            if c > 2 {
                report.errors.push(format!(
                    "non-manifold edge ({a}, {b}) shared by {c} elements"
                ));
            } else if c == 2 && (!directed.contains(&(a, b)) || !directed.contains(&(b, a))) {
                report.errors.push(format!(
                    "interior edge ({a}, {b}) has inconsistent orientation"
                ));
            }
        }
        let isolated = used.iter().filter(|&&u| !u).count();
        if isolated > 0 {
            report
                .errors
                .push(format!("{isolated} isolated/unused node(s) present"));
        }

        // Boundary loops and vertex manifoldness.
        let boundary: Vec<(u32, u32)> = edge_counts
            .iter()
            .filter(|(_, &c)| c == 1)
            .map(|(&(a, b), _)| {
                // Recover the direction from the directed set.
                if directed.contains(&(a, b)) {
                    (a, b)
                } else {
                    (b, a)
                }
            })
            .collect();
        report.n_boundary_edges = boundary.len();
        if boundary.is_empty() {
            report.errors.push("mesh has no boundary edges".into());
        }
        let mut out_deg: BTreeMap<u32, usize> = BTreeMap::new();
        let mut in_deg: BTreeMap<u32, usize> = BTreeMap::new();
        for &(a, b) in &boundary {
            *out_deg.entry(a).or_insert(0) += 1;
            *in_deg.entry(b).or_insert(0) += 1;
        }
        for (&v, &d) in &out_deg {
            if d != 1 {
                report.errors.push(format!(
                    "boundary vertex {v} has {d} outgoing boundary edges"
                ));
            }
            if in_deg.get(&v).copied().unwrap_or(0) != 1 {
                report.errors.push(format!(
                    "boundary vertex {v} is not watertight (in-degree mismatch)"
                ));
            }
        }
        for (gi, group) in self.constraint_groups.iter().enumerate() {
            if group.nodes.len() < 2 {
                report
                    .errors
                    .push(format!("constraint group {gi} has fewer than 2 nodes"));
                continue;
            }
            for &node in &group.nodes {
                if node as usize >= n {
                    report.errors.push(format!(
                        "constraint group {gi} references out-of-range node {node}"
                    ));
                }
            }
            let mut pairs: Vec<(u32, u32)> = group.nodes.windows(2).map(|w| (w[0], w[1])).collect();
            if group.closed {
                let n_nodes = group.nodes.len();
                pairs.push((group.nodes[n_nodes - 1], group.nodes[0]));
            }
            for (a, b) in pairs {
                if a as usize >= n || b as usize >= n {
                    continue;
                }
                if edge_counts.get(&edge_key(a, b)).copied().unwrap_or(0) == 0 {
                    report.errors.push(format!(
                        "constraint group {gi} edge ({a}, {b}) is missing from mesh elements"
                    ));
                }
            }
        }
        report.n_boundary_loops = self.boundary_loops().len();
        report.n_components = self.connected_components();
        report
    }

    fn connected_components(&self) -> usize {
        let n = self.nodes.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        for tri in &self.elements {
            let a = find(&mut parent, tri[0] as usize);
            let b = find(&mut parent, tri[1] as usize);
            let c = find(&mut parent, tri[2] as usize);
            if a != b {
                parent[b] = a;
            }
            let a = find(&mut parent, a);
            if a != c {
                parent[c] = a;
            }
        }
        let mut roots = BTreeSet::new();
        for tri in &self.elements {
            roots.insert(find(&mut parent, tri[0] as usize));
        }
        roots.len()
    }
}

struct FvStats {
    ortho_mean: f64,
    ortho_max: f64,
    offset_mean: f64,
    offset_max: f64,
}

#[derive(Clone, Copy, Debug)]
struct BoundarySegment {
    a: Point,
    b: Point,
}

impl RTreeObject for BoundarySegment {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners(
            [self.a.x.min(self.b.x), self.a.y.min(self.b.y)],
            [self.a.x.max(self.b.x), self.a.y.max(self.b.y)],
        )
    }
}

impl PointDistance for BoundarySegment {
    fn distance_2(&self, point: &[f64; 2]) -> f64 {
        let d = point_segment_distance(Point::new(point[0], point[1]), self.a, self.b);
        d * d
    }
}

fn local_min_angle(mesh: &Mesh, _v: usize, incident: &[usize]) -> f64 {
    let mut best = f64::INFINITY;
    for &ti in incident {
        let (a, b, c) = mesh.triangle_points(mesh.elements[ti]);
        best = best.min(min_angle_deg(a, b, c));
    }
    best
}

fn median_sorted(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

fn mesh_links_are_manifold(elements: &[[u32; 3]], vertices: &[u32]) -> bool {
    let mut directed: BTreeSet<(u32, u32)> = BTreeSet::new();
    let mut edge_counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for tri in elements {
        for e in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            if !directed.insert(e) {
                return false;
            }
            let c = edge_counts.entry(edge_key(e.0, e.1)).or_insert(0);
            *c += 1;
            if *c > 2 {
                return false;
            }
        }
    }
    for &v in vertices {
        let tris: Vec<usize> = elements
            .iter()
            .enumerate()
            .filter(|(_, tri)| tri.contains(&v))
            .map(|(i, _)| i)
            .collect();
        if tris.is_empty() {
            continue;
        }
        let mut local: BTreeMap<u32, usize> = BTreeMap::new();
        for &ti in &tris {
            for &u in &elements[ti] {
                if u != v {
                    *local.entry(u).or_insert(0) += 1;
                }
            }
        }
        let boundary: Vec<u32> = local
            .iter()
            .filter(|(_, &c)| c == 1)
            .map(|(&u, _)| u)
            .collect();
        if !boundary.is_empty() && boundary.len() != 2 {
            return false;
        }
        if boundary.len() == 2 {
            let mut out_deg = 0usize;
            let mut in_deg = 0usize;
            for &u in &boundary {
                if directed.contains(&(v, u)) {
                    out_deg += 1;
                }
                if directed.contains(&(u, v)) {
                    in_deg += 1;
                }
            }
            if out_deg != 1 || in_deg != 1 {
                return false;
            }
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); tris.len()];
        for i in 0..tris.len() {
            for j in (i + 1)..tris.len() {
                let ti = elements[tris[i]];
                let tj = elements[tris[j]];
                if ti.iter().any(|&a| a != v && tj.contains(&a)) {
                    adj[i].push(j);
                    adj[j].push(i);
                }
            }
        }
        let mut seen = vec![false; tris.len()];
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(i) = stack.pop() {
            for &j in &adj[i] {
                if !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        if seen.iter().any(|&s| !s) {
            return false;
        }
    }
    true
}

#[inline]
fn edge_key(a: u32, b: u32) -> (u32, u32) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Helper for external callers: distance from a point to a polyline.
pub fn point_to_polyline_distance(p: Point, line: &[Point]) -> f64 {
    line.windows(2)
        .map(|w| point_segment_distance(p, w[0], w[1]))
        .fold(f64::INFINITY, f64::min)
}

/// Keep the closest point helper reachable for tests/utilities.
pub fn project_onto_polyline(p: Point, line: &[Point]) -> Option<Point> {
    let mut best_dist = f64::INFINITY;
    let mut best = None;
    for w in line.windows(2) {
        let q = closest_point_on_segment(p, w[0], w[1]);
        let d = q.distance(p);
        if d < best_dist {
            best_dist = d;
            best = Some(q);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_square_mesh() -> Mesh {
        let nodes = vec![
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(1.0, 1.0),
            Point::new(0.0, 1.0),
            Point::new(0.5, 0.5),
        ];
        let elems = vec![[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
        Mesh::new("test", nodes, vec![0.0; 5], elems).unwrap()
    }

    #[test]
    fn valid_mesh_passes_validation() {
        let mut mesh = unit_square_mesh();
        mesh.assign_nodestrings_from_open_boundaries(&[]);
        let report = mesh.validate();
        assert!(report.is_valid(), "{:?}", report.errors);
        assert_eq!(report.n_boundary_loops, 1);
        assert_eq!(mesh.nodestrings.len(), 1);
        assert_eq!(mesh.nodestrings[0].tag, BoundaryTag::Land);
    }

    #[test]
    fn open_boundary_tagging_splits_outer_loop() {
        let mut mesh = unit_square_mesh();
        let open = vec![vec![Point::new(0.0, 1.0), Point::new(0.0, 0.0)]];
        mesh.assign_nodestrings_from_open_boundaries(&open);
        let open_count = mesh
            .nodestrings
            .iter()
            .filter(|ns| ns.tag == BoundaryTag::Open)
            .count();
        let land_count = mesh
            .nodestrings
            .iter()
            .filter(|ns| ns.tag == BoundaryTag::Land)
            .count();
        assert_eq!(open_count, 1);
        assert_eq!(land_count, 1);
        assert!(mesh.validate().is_valid());
    }

    #[test]
    fn inverted_element_is_reported_and_fixed() {
        let mut mesh = unit_square_mesh();
        mesh.elements[0].swap(1, 2);
        assert!(!mesh.validate().is_valid());
        assert_eq!(mesh.orient_ccw(), 1);
        assert!(mesh.validate().is_valid());
    }

    #[test]
    fn low_valence_vertex_is_removed_cleanly() {
        let nodes = vec![
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(0.0, 1.0),
            Point::new(0.25, 0.25),
        ];
        let elems = vec![[0, 1, 3], [1, 2, 3], [2, 0, 3]];
        let mut mesh = Mesh::new("tri", nodes, vec![0.0; 4], elems).unwrap();
        let params = CleanupParams {
            fix_low_valence: true,
            smooth_iterations: 0,
            flip_slivers: false,
            ..CleanupParams::default()
        };
        let report = mesh.cleanup(&params);
        assert!(report.removed_low_valence >= 1);
        assert!(mesh.validate().is_valid(), "{:?}", mesh.validate().errors);
        assert_eq!(mesh.n_elements(), 1);
    }

    #[test]
    fn quality_is_equilateral_for_unit_triangle() {
        let nodes = vec![
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(0.5, 3.0_f64.sqrt() / 2.0),
        ];
        let mesh = Mesh::new("eq", nodes, vec![0.0; 3], vec![[0, 1, 2]]).unwrap();
        let q = mesh.quality(Some(1.0));
        assert!((q.min_angle_deg - 60.0).abs() < 1e-9);
        assert!((q.mean_quality - 1.0).abs() < 1e-12);
        assert!(q.cfl_min.unwrap() > 0.0);
    }
    #[test]
    fn rx0_cfl_diagnostics_and_bathymetry_smoothing() {
        let mut nodes = Vec::new();
        for iy in 0..5 {
            for ix in 0..5 {
                nodes.push(Point::new(ix as f64 * 100.0, iy as f64 * 100.0));
            }
        }
        let mut elements = Vec::new();
        for iy in 0..4 {
            for ix in 0..4 {
                let a = (iy * 5 + ix) as u32;
                let b = a + 1;
                let c = a + 5;
                let d = c + 1;
                elements.push([a, b, d]);
                elements.push([a, d, c]);
            }
        }
        let z: Vec<f64> = (0..25)
            .map(|idx| {
                let ix = idx % 5;
                let iy = idx / 5;
                let mut depth = 2.0 + 3.0 * ix as f64 + 4.0 * iy as f64;
                if ix == 2 && iy == 2 {
                    depth = 120.0;
                }
                -depth
            })
            .collect();
        let mut mesh = Mesh::new("steep", nodes, z, elements).unwrap();
        let q = mesh.quality(None);
        assert!(q.rx0 > 0.5, "expected steep rx0, got {}", q.rx0);
        assert!(q.rx0_mean >= 0.0 && q.rx0_mean <= q.rx0);
        assert!(q.cfl_dt.is_finite() && q.cfl_dt > 0.0);
        assert!(mesh.quality(Some(q.cfl_dt)).cfl_max.unwrap() <= 1.0 + 1e-9);
        let nodes_before = mesh.nodes.clone();
        let elems_before = mesh.elements.clone();
        let original_z = mesh.z.clone();

        let report = mesh.smooth_bathymetry(0.2, 500).unwrap();
        assert!(report.converged, "{report:?}");
        assert!(report.final_rx0 <= 0.2 + 1e-8, "{report:?}");
        assert!(report.initial_rx0 > 0.5);
        assert!(report.iterations > 0);
        let after = mesh.quality(None);
        assert!(after.rx0 <= 0.2 + 1e-8, "rx0={}", after.rx0);
        assert!(after.cfl_dt.is_finite() && after.cfl_dt > 0.0);
        assert_eq!(mesh.nodes, nodes_before);
        assert_eq!(mesh.elements, elems_before);
        assert!(mesh.z.iter().all(|zv| zv.is_finite() && *zv < 0.0));
        assert!(mesh.validate().is_valid());

        // Fixed-seed/deterministic z values.
        let mut again = Mesh::new(
            "steep",
            nodes_before.clone(),
            original_z.clone(),
            elems_before.clone(),
        )
        .unwrap();
        let report2 = again.smooth_bathymetry(0.2, 500).unwrap();
        assert_eq!(again.z, mesh.z);
        assert_eq!(report2, report);

        // Boundary-preserving mode leaves boundary depths untouched.
        let mut fixed = Mesh::new("steep", nodes_before, original_z, elems_before).unwrap();
        let boundary = fixed.boundary_vertex_set();
        fixed
            .smooth_bathymetry_with_boundary(0.8, 20, true)
            .unwrap();
        assert_eq!(fixed.nodes, mesh.nodes);
        for idx in boundary {
            assert_eq!(fixed.z[idx as usize], -{
                let ix = idx as usize % 5;
                let iy = idx as usize / 5;
                let mut depth = 2.0 + 3.0 * ix as f64 + 4.0 * iy as f64;
                if ix == 2 && iy == 2 {
                    depth = 120.0;
                }
                depth
            });
        }
    }
    #[test]
    fn cleanup_protects_constraint_edges_from_sliver_flips() {
        let nodes = vec![
            Point::new(0.0, 0.0),
            Point::new(1_000.0, 0.0),
            Point::new(500.0, 5.0),
            Point::new(500.0, -600.0),
        ];
        let mut mesh =
            Mesh::new("sliver", nodes, vec![0.0; 4], vec![[0, 1, 2], [0, 3, 1]]).unwrap();
        mesh.constraint_groups.push(ConstraintGroup {
            tag: "breakwater".into(),
            nodes: vec![0, 1],
            closed: false,
        });
        let params = CleanupParams {
            merge_duplicates: false,
            fix_low_valence: false,
            flip_slivers: true,
            smooth_iterations: 0,
            ..CleanupParams::default()
        };
        let report = mesh.cleanup(&params);
        assert_eq!(report.flipped_edges, 0);
        let edges: BTreeSet<(u32, u32)> = mesh
            .elements
            .iter()
            .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
            .map(|(a, b)| (a.min(b), a.max(b)))
            .collect();
        for edge in mesh.constraint_edges() {
            assert!(
                edges.contains(&edge),
                "constraint edge {edge:?} was removed"
            );
        }
        assert!(mesh.validate().is_valid(), "{:?}", mesh.validate().errors);
    }
}
