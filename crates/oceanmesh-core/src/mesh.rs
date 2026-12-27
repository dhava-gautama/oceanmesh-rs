//! Mesh data structures, topology cleanup, quality diagnostics, and validation.

use std::collections::{BTreeMap, BTreeSet};

use rstar::{PointDistance, RTree, RTreeObject, AABB};

use crate::error::MeshError;
use crate::geometry::{
    closest_point_on_segment, min_angle_deg, point_segment_distance, signed_area,
    triangle_angles_deg, triangle_area, triangle_aspect_ratio, triangle_quality, BBox, Point,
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
            min_angles.push(tri_min);
            qualities.push(triangle_quality(a, b, c));
            max_aspect = max_aspect.max(triangle_aspect_ratio(a, b, c));
            let skewness = ((tri_max - 60.0) / 120.0)
                .max((60.0 - tri_min) / 60.0)
                .clamp(0.0, 1.0);
            skewness_sum += skewness;
            max_skewness = max_skewness.max(skewness);

            if let Some(dt) = dt {
                let mut speed_sum = 0.0;
                for idx in tri {
                    let depth = (-self.z[idx as usize]).max(1.0);
                    speed_sum += (9.807 * depth).sqrt() + (9.807 / depth).sqrt();
                }
                let speed = speed_sum / 3.0;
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
        }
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
            let len = self.nodes[ia].distance(self.nodes[ib]);
            let depth_floor = (0.5 * (da + db)).max(1.0);
            let dt_limit = len / (9.807 * depth_floor).sqrt();
            cfl_dt = cfl_dt.min(dt_limit);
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
        }
        if params.flip_slivers {
            report.flipped_edges =
                self.flip_slivers(params.sliver_angle_deg, params.max_flip_passes);
        }
        if params.smooth_iterations > 0 {
            report.smoothed_moves = self.laplacian_smooth(params.smooth_iterations);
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
        let edges = self.boundary_edges();
        let edge_set: BTreeSet<(u32, u32)> = edges.iter().copied().collect();
        let open_segments: Vec<(Point, Point)> = open_boundaries
            .iter()
            .flat_map(|line| line.windows(2).map(|w| (w[0], w[1])))
            .collect();

        let is_open = |a: u32, b: u32| -> bool {
            let pa = self.nodes[a as usize];
            let pb = self.nodes[b as usize];
            let mid = pa.midpoint(pb);
            let tol = 1e-5 * pa.distance(pb).max(1.0) + 1e-9;
            open_segments
                .iter()
                .any(|&(s0, s1)| point_segment_distance(mid, s0, s1) <= tol)
        };

        let mut nodestrings = Vec::new();
        for loop_nodes in self.boundary_loops() {
            let k = loop_nodes.len();
            let mut tags: Vec<BoundaryTag> = Vec::with_capacity(k);
            let mut all_edges_present = true;
            for i in 0..k {
                let a = loop_nodes[i];
                let b = loop_nodes[(i + 1) % k];
                if !edge_set.contains(&(a, b)) {
                    all_edges_present = false;
                    break;
                }
                tags.push(if is_open(a, b) {
                    BoundaryTag::Open
                } else {
                    BoundaryTag::Land
                });
            }
            if !all_edges_present {
                continue;
            }
            if tags.iter().all(|&t| t == tags[0]) {
                nodestrings.push(Nodestring {
                    tag: tags[0],
                    nodes: loop_nodes,
                });
                continue;
            }
            // Start at a tag transition so cyclic runs split cleanly.
            let start = (0..k)
                .find(|&i| tags[i] != tags[(i + k - 1) % k])
                .unwrap_or(0);
            let mut run_tag = tags[start];
            let mut run_nodes = vec![loop_nodes[start]];
            for step in 0..k {
                let i = (start + step) % k;
                let tag = tags[i];
                let next_node = loop_nodes[(i + 1) % k];
                if tag != run_tag {
                    nodestrings.push(Nodestring {
                        tag: run_tag,
                        nodes: std::mem::take(&mut run_nodes),
                    });
                    run_tag = tag;
                    run_nodes.push(loop_nodes[i]);
                }
                run_nodes.push(next_node);
            }
            if run_nodes.len() >= 2 {
                nodestrings.push(Nodestring {
                    tag: run_tag,
                    nodes: run_nodes,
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
