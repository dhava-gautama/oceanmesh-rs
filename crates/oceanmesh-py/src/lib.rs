//! PyO3 bindings for `oceanmesh-core`, exposed as `oceanmesh_rs._core`.

use std::path::Path;
use std::str::FromStr;

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use oceanmesh_core::geometry::{self, MultiPolygon, Point, Polygon};
use oceanmesh_core::gradient;
use oceanmesh_core::io::{self, fvcom, mike21, triangle, ww3, MeshFormat};
use oceanmesh_core::mesh::{BoundaryTag, CleanupParams, Mesh, Nodestring};
use oceanmesh_core::mesher::{
    generate_mesh_with_constraints as core_generate_mesh, ConstraintPolyline, MeshGenParams,
};
use oceanmesh_core::sizing::{
    channel_size, combine_min, feature_size as core_feature_size, refinement_zone_size,
    shoreline_distance_size, slope_size, wavelength_size, ScaledSize, SizeFn, SizeGrid,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn to_py(err: oceanmesh_core::MeshError) -> PyErr {
    match err {
        oceanmesh_core::MeshError::InvalidInput(msg) | oceanmesh_core::MeshError::Geometry(msg) => {
            PyValueError::new_err(msg)
        }
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn parse_ring_flat(flat: &[f64]) -> Vec<Point> {
    flat.chunks_exact(2)
        .map(|c| Point::new(c[0], c[1]))
        .collect()
}

fn parse_polygons(polys: Vec<(Vec<f64>, Vec<Vec<f64>>)>) -> MultiPolygon {
    let polygons = polys
        .into_iter()
        .map(|(ext, holes)| {
            Polygon::new(
                parse_ring_flat(&ext),
                holes.iter().map(|h| parse_ring_flat(h)).collect(),
            )
        })
        .collect();
    MultiPolygon::new(polygons)
}

fn parse_polylines(lines: Vec<Vec<f64>>) -> Vec<Vec<Point>> {
    lines.iter().map(|l| parse_ring_flat(l)).collect()
}

fn parse_constraints(items: Vec<(Vec<f64>, String)>) -> PyResult<Vec<ConstraintPolyline>> {
    items
        .into_iter()
        .map(|(flat, tag)| {
            let pts = parse_ring_flat(&flat);
            if pts.len() < 2 {
                return Err(PyValueError::new_err(
                    "constraint polyline needs at least 2 points",
                ));
            }
            Ok(ConstraintPolyline { points: pts, tag })
        })
        .collect()
}

fn parse_nodestrings(items: Vec<(String, Vec<u32>)>) -> PyResult<Vec<Nodestring>> {
    items
        .into_iter()
        .map(|(tag, nodes)| {
            let tag = match tag.to_ascii_lowercase().as_str() {
                "open" | "ocean" | "1" => BoundaryTag::Open,
                "land" | "mainland" | "island" | "0" => BoundaryTag::Land,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown nodestring tag '{other}'"
                    )))
                }
            };
            Ok(Nodestring { tag, nodes })
        })
        .collect()
}

fn read_points(points: &PyReadonlyArray2<'_, f64>) -> PyResult<Vec<Point>> {
    let arr = points.as_array();
    if arr.ncols() != 2 {
        return Err(PyValueError::new_err("points array must have shape (n, 2)"));
    }
    Ok(arr
        .outer_iter()
        .map(|row| Point::new(row[0], row[1]))
        .collect())
}

#[pyfunction]
#[pyo3(signature = (points, polygons, parallel=true))]
fn inpoly<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    polygons: Vec<(Vec<f64>, Vec<Vec<f64>>)>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let pts = read_points(&points)?;
    let domain = parse_polygons(polygons);
    let out = geometry::inpoly(&pts, &domain, parallel);
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[pyo3(signature = (points, polygons, parallel=true))]
fn dpoly<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    polygons: Vec<(Vec<f64>, Vec<Vec<f64>>)>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let pts = read_points(&points)?;
    let domain = parse_polygons(polygons);
    let out = geometry::dpoly(&pts, &domain, parallel);
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[pyo3(signature = (x, y, h, grade, max_iter=0))]
fn limgrad_grid<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    h: PyReadonlyArray1<'py, f64>,
    grade: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xv = x.as_array().to_vec();
    let yv = y.as_array().to_vec();
    let mut hv = h.as_array().to_vec();
    let limit = if max_iter == 0 {
        (hv.len().saturating_mul(40)).max(100_000)
    } else {
        max_iter
    };
    gradient::limgrad_grid(&xv, &yv, &mut hv, grade, limit).map_err(to_py)?;
    Ok(PyArray1::from_vec(py, hv))
}

/// Regular-grid mesh sizing function.
#[pyclass(name = "SizeGrid")]
#[derive(Clone)]
struct PySizeGrid {
    inner: SizeGrid,
}

#[pymethods]
impl PySizeGrid {
    #[new]
    fn new(x: Vec<f64>, y: Vec<f64>, values: Vec<f64>) -> PyResult<Self> {
        Ok(Self {
            inner: SizeGrid::new(x, y, values).map_err(to_py)?,
        })
    }

    #[staticmethod]
    fn from_bounds(min_x: f64, min_y: f64, max_x: f64, max_y: f64, spacing: f64) -> PyResult<Self> {
        Ok(Self {
            inner: SizeGrid::from_bounds(min_x, min_y, max_x, max_y, spacing).map_err(to_py)?,
        })
    }

    #[getter]
    fn nx(&self) -> usize {
        self.inner.nx()
    }

    #[getter]
    fn ny(&self) -> usize {
        self.inner.ny()
    }

    #[getter]
    fn len(&self) -> usize {
        self.inner.len()
    }

    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.x.clone())
    }

    fn y<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.y.clone())
    }

    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.values.clone())
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    fn sample(&self, x: f64, y: f64) -> f64 {
        self.inner.interpolate(Point::new(x, y))
    }

    #[pyo3(signature = (px, pyv))]
    fn interpolate<'py>(
        &self,
        py: Python<'py>,
        px: PyReadonlyArray1<'py, f64>,
        pyv: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xs = px.as_array();
        let ys = pyv.as_array();
        if xs.len() != ys.len() {
            return Err(PyValueError::new_err(
                "x and y coordinate arrays must have equal length",
            ));
        }
        let pts: Vec<Point> = xs
            .iter()
            .zip(ys.iter())
            .map(|(&x, &y)| Point::new(x, y))
            .collect();
        let out = self.inner.interpolate_many(&pts);
        Ok(PyArray1::from_vec(py, out))
    }

    fn sanitize(&mut self, fill: f64) {
        self.inner.sanitize(fill);
    }

    fn clamp_bounds(&mut self, lower: f64, upper: f64) {
        self.inner.clamp_bounds(lower, upper);
    }

    #[pyo3(signature = (grade, max_iter=0))]
    fn limit_gradient(&mut self, grade: f64, max_iter: usize) -> PyResult<usize> {
        let limit = if max_iter == 0 {
            (self.inner.len() * 40).max(100_000)
        } else {
            max_iter
        };
        self.inner.limit_gradient(grade, limit).map_err(to_py)
    }

    fn min_with(&self, other: &PySizeGrid) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.min_with(&other.inner).map_err(to_py)?,
        })
    }

    fn blend(&self, other: &PySizeGrid, weight: f64) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.blend(&other.inner, weight).map_err(to_py)?,
        })
    }

    #[pyo3(signature = (background, polygons, h_target, buffer=0.0, polylines=None))]
    #[allow(clippy::too_many_arguments)]
    fn refinement_zone(
        &self,
        background: &PySizeGrid,
        polygons: Vec<(Vec<f64>, Vec<Vec<f64>>)>,
        h_target: f64,
        buffer: f64,
        polylines: Option<Vec<Vec<f64>>>,
    ) -> PyResult<Self> {
        let domain = parse_polygons(polygons);
        let lines = parse_polylines(polylines.unwrap_or_default());
        let inner = refinement_zone_size(
            &self.inner,
            &background.inner,
            &domain.polygons,
            &lines,
            h_target,
            buffer,
        )
        .map_err(to_py)?;
        Ok(Self { inner })
    }

    fn combine_min(&self, others: Vec<PyRef<'_, PySizeGrid>>) -> PyResult<Self> {
        let mut grids: Vec<&SizeGrid> = vec![&self.inner];
        for g in &others {
            grids.push(&g.inner);
        }
        Ok(Self {
            inner: combine_min(&grids).map_err(to_py)?,
        })
    }

    fn nest_inside(
        &self,
        nested: &PySizeGrid,
        polygons: Vec<(Vec<f64>, Vec<Vec<f64>>)>,
    ) -> PyResult<Self> {
        let domain = parse_polygons(polygons);
        Ok(Self {
            inner: self
                .inner
                .nest_inside(&nested.inner, &domain)
                .map_err(to_py)?,
        })
    }

    fn stats(&self) -> (f64, f64, f64) {
        self.inner.stats()
    }

    fn limit_cfl(
        &mut self,
        elevation: &PySizeGrid,
        dt: f64,
        min_cr: f64,
        max_cr: f64,
    ) -> PyResult<()> {
        self.inner
            .limit_cfl(&elevation.inner, dt, min_cr, max_cr)
            .map_err(to_py)
    }

    #[pyo3(signature = (polygons, h0, dis, max_el=None))]
    fn shoreline_distance(
        &self,
        polygons: Vec<(Vec<f64>, Vec<Vec<f64>>)>,
        h0: f64,
        dis: f64,
        max_el: Option<f64>,
    ) -> PyResult<Self> {
        let domain = parse_polygons(polygons);
        let index = geometry::DomainIndex::new(domain);
        Ok(Self {
            inner: shoreline_distance_size(&self.inner, &index, h0, dis, max_el).map_err(to_py)?,
        })
    }

    #[pyo3(signature = (elevation, elements_per_wavelength, period=None))]
    fn wavelength(
        &self,
        elevation: &PySizeGrid,
        elements_per_wavelength: f64,
        period: Option<f64>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: wavelength_size(
                &self.inner,
                &elevation.inner,
                elements_per_wavelength,
                period,
            )
            .map_err(to_py)?,
        })
    }

    #[pyo3(signature = (elevation, slope_param, smooth_passes=0))]
    fn slope(
        &self,
        elevation: &PySizeGrid,
        slope_param: f64,
        smooth_passes: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: slope_size(&self.inner, &elevation.inner, slope_param, smooth_passes)
                .map_err(to_py)?,
        })
    }

    fn feature_size(
        &self,
        polygons: Vec<(Vec<f64>, Vec<Vec<f64>>)>,
        h0: f64,
        fs: f64,
        grade: f64,
    ) -> PyResult<Self> {
        let domain = parse_polygons(polygons);
        let index = geometry::DomainIndex::new(domain);
        Ok(Self {
            inner: core_feature_size(&self.inner, &index, h0, fs, grade).map_err(to_py)?,
        })
    }

    fn channel(
        &self,
        elevation: &PySizeGrid,
        polylines: Vec<Vec<f64>>,
        ch: f64,
        min_el_ch: f64,
        buffer: f64,
    ) -> PyResult<Self> {
        let lines = parse_polylines(polylines);
        Ok(Self {
            inner: channel_size(&self.inner, &elevation.inner, &lines, ch, min_el_ch, buffer)
                .map_err(to_py)?,
        })
    }
}

/// Unstructured triangular mesh.
#[pyclass(name = "Mesh")]
#[derive(Clone)]
struct PyMesh {
    inner: Mesh,
}

#[pymethods]
impl PyMesh {
    #[new]
    #[pyo3(signature = (title, nodes, z, elements, nodestrings=None))]
    fn new(
        title: String,
        nodes: PyReadonlyArray2<'_, f64>,
        z: PyReadonlyArray1<'_, f64>,
        elements: PyReadonlyArray2<'_, i64>,
        nodestrings: Option<Vec<(String, Vec<u32>)>>,
    ) -> PyResult<Self> {
        let pts = read_points(&nodes)?;
        let zv = z.as_array().to_vec();
        let el_arr = elements.as_array();
        if el_arr.ncols() != 3 {
            return Err(PyValueError::new_err(
                "elements array must have shape (m, 3)",
            ));
        }
        let mut elems = Vec::with_capacity(el_arr.nrows());
        for row in el_arr.outer_iter() {
            if row[0] < 0 || row[1] < 0 || row[2] < 0 {
                return Err(PyValueError::new_err(
                    "element node indices must be non-negative",
                ));
            }
            elems.push([row[0] as u32, row[1] as u32, row[2] as u32]);
        }
        let mut mesh = Mesh::new(title, pts, zv, elems).map_err(PyValueError::new_err)?;
        if let Some(ns) = nodestrings {
            mesh.nodestrings = parse_nodestrings(ns)?;
        }
        Ok(Self { inner: mesh })
    }

    #[staticmethod]
    #[pyo3(signature = (path, format=None))]
    fn read(path: &str, format: Option<&str>) -> PyResult<Self> {
        let fmt = match format {
            Some(f) => Some(MeshFormat::from_str(f).map_err(to_py)?),
            None => None,
        };
        let mesh = io::read_mesh(Path::new(path), fmt).map_err(to_py)?;
        Ok(Self { inner: mesh })
    }

    #[pyo3(signature = (path, format=None))]
    fn write(&self, path: &str, format: Option<&str>) -> PyResult<()> {
        let fmt = match format {
            Some(f) => MeshFormat::from_str(f).map_err(to_py)?,
            None => MeshFormat::infer(Path::new(path)).map_err(to_py)?,
        };
        io::write_mesh(Path::new(path), fmt, &self.inner).map_err(to_py)
    }

    fn write_fort14(&self, path: &str) -> PyResult<()> {
        io::write_mesh(Path::new(path), MeshFormat::Fort14, &self.inner).map_err(to_py)
    }

    fn write_gr3(&self, path: &str) -> PyResult<()> {
        io::write_mesh(Path::new(path), MeshFormat::Gr3, &self.inner).map_err(to_py)
    }

    fn write_2dm(&self, path: &str) -> PyResult<()> {
        io::write_mesh(Path::new(path), MeshFormat::TwoDm, &self.inner).map_err(to_py)
    }

    fn write_msh(&self, path: &str) -> PyResult<()> {
        io::write_mesh(Path::new(path), MeshFormat::Gmsh, &self.inner).map_err(to_py)
    }

    fn write_swan_boundary(&self, path: &str) -> PyResult<()> {
        io::write_mesh(Path::new(path), MeshFormat::Swan, &self.inner).map_err(to_py)
    }

    #[pyo3(signature = (prefix, positive_down=true))]
    fn write_fvcom(&self, prefix: &str, positive_down: bool) -> PyResult<()> {
        fvcom::write_with_sign(Path::new(prefix), &self.inner, positive_down).map_err(to_py)
    }

    #[pyo3(signature = (path, positive_down=false))]
    fn write_mike21(&self, path: &str, positive_down: bool) -> PyResult<()> {
        mike21::write_with_sign(Path::new(path), &self.inner, positive_down).map_err(to_py)
    }

    #[pyo3(signature = (prefix, positive_down=true))]
    fn write_triangle(&self, prefix: &str, positive_down: bool) -> PyResult<()> {
        triangle::write_with_sign(Path::new(prefix), &self.inner, positive_down).map_err(to_py)
    }

    fn write_ww3_obc(&self, path: &str) -> PyResult<()> {
        ww3::write(Path::new(path), &self.inner).map_err(to_py)
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    #[getter]
    fn title(&self) -> String {
        self.inner.title.clone()
    }

    #[setter]
    fn set_title(&mut self, title: String) {
        self.inner.title = title;
    }

    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.n_nodes()
    }

    #[getter]
    fn n_elements(&self) -> usize {
        self.inner.n_elements()
    }

    fn nodes_flat<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let mut v = Vec::with_capacity(self.inner.nodes.len() * 2);
        for p in &self.inner.nodes {
            v.push(p.x);
            v.push(p.y);
        }
        PyArray1::from_vec(py, v)
    }

    fn set_nodes(&mut self, nodes: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let pts = read_points(&nodes)?;
        if pts.len() != self.inner.nodes.len() {
            return Err(PyValueError::new_err(
                "new node array length must match the existing mesh",
            ));
        }
        self.inner.nodes = pts;
        Ok(())
    }

    fn z<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.z.clone())
    }

    fn set_z(&mut self, z: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let zv = z.as_array().to_vec();
        if zv.len() != self.inner.nodes.len() {
            return Err(PyValueError::new_err(
                "z length must equal the number of nodes",
            ));
        }
        self.inner.z = zv;
        Ok(())
    }

    fn elements_flat<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        let mut v = Vec::with_capacity(self.inner.elements.len() * 3);
        for t in &self.inner.elements {
            v.extend_from_slice(t);
        }
        PyArray1::from_vec(py, v)
    }

    fn nodestrings(&self) -> Vec<(String, Vec<u32>)> {
        self.inner
            .nodestrings
            .iter()
            .map(|ns| (ns.tag.as_str().to_string(), ns.nodes.clone()))
            .collect()
    }

    fn constraint_groups(&self) -> Vec<(String, Vec<u32>, bool)> {
        self.inner
            .constraint_groups
            .iter()
            .map(|g| (g.tag.clone(), g.nodes.clone(), g.closed))
            .collect()
    }

    fn set_nodestrings(&mut self, nodestrings: Vec<(String, Vec<u32>)>) -> PyResult<()> {
        self.inner.nodestrings = parse_nodestrings(nodestrings)?;
        Ok(())
    }

    fn assign_nodestrings(&mut self, open_boundaries: Vec<Vec<f64>>) {
        let lines = parse_polylines(open_boundaries);
        self.inner.assign_nodestrings_from_open_boundaries(&lines);
    }

    fn boundary_loops(&self) -> Vec<Vec<u32>> {
        self.inner.boundary_loops()
    }

    fn boundary_edges_flat(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for (a, b) in self.inner.boundary_edges() {
            out.push(a);
            out.push(b);
        }
        out
    }

    fn total_area(&self) -> f64 {
        self.inner.total_area()
    }

    fn orient_ccw(&mut self) -> usize {
        self.inner.orient_ccw()
    }

    #[pyo3(signature = (smoothing_iterations=8, fix_low_valence=true, flip_slivers=true))]
    fn cleanup(
        &mut self,
        smoothing_iterations: usize,
        fix_low_valence: bool,
        flip_slivers: bool,
    ) -> (usize, usize, usize, usize, usize) {
        let params = CleanupParams {
            smooth_iterations: smoothing_iterations,
            fix_low_valence,
            flip_slivers,
            ..CleanupParams::default()
        };
        let r = self.inner.cleanup(&params);
        (
            r.removed_degenerate,
            r.merged_vertices,
            r.removed_low_valence,
            r.flipped_edges,
            r.smoothed_moves,
        )
    }

    fn interpolate_bathymetry(&mut self, elevation: &PySizeGrid, fill: f64) {
        self.inner.interpolate_bathymetry(&elevation.inner, fill);
    }

    fn validate(&self) -> (bool, Vec<String>, usize, usize, usize) {
        let r = self.inner.validate();
        (
            r.is_valid(),
            r.errors,
            r.n_boundary_edges,
            r.n_boundary_loops,
            r.n_components,
        )
    }

    #[pyo3(signature = (dt=None))]
    fn quality<'py>(&self, py: Python<'py>, dt: Option<f64>) -> PyResult<Bound<'py, PyDict>> {
        let q = self.inner.quality(dt);
        let dict = PyDict::new(py);
        dict.set_item("n_nodes", q.n_nodes)?;
        dict.set_item("n_elements", q.n_elements)?;
        dict.set_item("n_nodestrings", q.n_nodestrings)?;
        dict.set_item("total_area", q.total_area)?;
        dict.set_item("min_area", q.min_area)?;
        dict.set_item("max_area", q.max_area)?;
        dict.set_item("min_angle_deg", q.min_angle_deg)?;
        dict.set_item("median_min_angle_deg", q.median_min_angle_deg)?;
        dict.set_item("max_angle_deg", q.max_angle_deg)?;
        dict.set_item("mean_quality", q.mean_quality)?;
        dict.set_item("min_quality", q.min_quality)?;
        dict.set_item("median_quality", q.median_quality)?;
        dict.set_item("max_aspect_ratio", q.max_aspect_ratio)?;
        dict.set_item("mean_skewness", q.mean_skewness)?;
        dict.set_item("max_skewness", q.max_skewness)?;
        dict.set_item("cfl_min", q.cfl_min)?;
        dict.set_item("cfl_max", q.cfl_max)?;
        dict.set_item("rx0", q.rx0)?;
        dict.set_item("rx0_max", q.rx0)?;
        dict.set_item("rx0_mean", q.rx0_mean)?;
        dict.set_item("cfl_dt", q.cfl_dt)?;
        Ok(dict)
    }

    #[pyo3(signature = (max_rx0=0.2, max_iter=50, preserve_boundary=false))]
    fn smooth_bathymetry<'py>(
        &mut self,
        py: Python<'py>,
        max_rx0: f64,
        max_iter: usize,
        preserve_boundary: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let report = self
            .inner
            .smooth_bathymetry_with_boundary(max_rx0, max_iter, preserve_boundary)
            .map_err(to_py)?;
        let dict = PyDict::new(py);
        dict.set_item("iterations", report.iterations)?;
        dict.set_item("initial_rx0", report.initial_rx0)?;
        dict.set_item("final_rx0", report.final_rx0)?;
        dict.set_item("converged", report.converged)?;
        dict.set_item("max_change_m", report.max_change_m)?;
        Ok(dict)
    }
}

#[pyfunction]
#[pyo3(signature = (
    polygons,
    open_boundaries,
    size=None,
    h=None,
    max_iter=50,
    seed=20191201,
    boundary_margin=0.55,
    separation=0.72,
    spring=0.85,
    smoothing=0.28,
    max_step=0.28,
    tolerance=0.012,
    min_iterations=6,
    fill_factor=1.0,
    max_points=1_500_000,
    cleanup=true,
    validate_topology=true,
    title="oceanmesh-rs unstructured mesh",
    constraints=None,
    scale=None
))]
#[allow(clippy::too_many_arguments)]
fn generate_mesh(
    polygons: Vec<(Vec<f64>, Vec<Vec<f64>>)>,
    open_boundaries: Vec<Vec<f64>>,
    size: Option<PyRef<'_, PySizeGrid>>,
    h: Option<f64>,
    max_iter: usize,
    seed: u64,
    boundary_margin: f64,
    separation: f64,
    spring: f64,
    smoothing: f64,
    max_step: f64,
    tolerance: f64,
    min_iterations: usize,
    fill_factor: f64,
    max_points: usize,
    cleanup: bool,
    validate_topology: bool,
    title: &str,
    constraints: Option<Vec<(Vec<f64>, String)>>,
    scale: Option<PyRef<'_, PySizeGrid>>,
) -> PyResult<PyMesh> {
    let domain = parse_polygons(polygons);
    let open = parse_polylines(open_boundaries);
    let constraint_lines = parse_constraints(constraints.unwrap_or_default())?;
    let params = MeshGenParams {
        max_iter,
        seed,
        boundary_margin,
        separation,
        spring,
        smoothing,
        max_step,
        tolerance,
        min_iterations,
        fill_factor,
        max_points,
        cleanup,
        validate_topology,
        cleanup_params: CleanupParams::default(),
        title: title.to_string(),
        ..MeshGenParams::default()
    };
    let constant_fn = h.map(|constant| move |_p: Point| constant);
    let base: &dyn SizeFn = match (&size, &constant_fn) {
        (Some(grid), _) => &grid.inner,
        (None, Some(f)) => f,
        (None, None) => {
            return Err(PyValueError::new_err(
                "generate_mesh requires either a SizeGrid or a constant h",
            ))
        }
    };
    let scaled = scale.as_ref().map(|s| ScaledSize {
        base,
        scale: &s.inner,
    });
    let effective: &dyn SizeFn = match &scaled {
        Some(s) => s,
        None => base,
    };
    let mesh =
        core_generate_mesh(&domain, &open, &constraint_lines, effective, &params).map_err(to_py)?;
    Ok(PyMesh { inner: mesh })
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PySizeGrid>()?;
    m.add_class::<PyMesh>()?;
    m.add_function(wrap_pyfunction!(inpoly, m)?)?;
    m.add_function(wrap_pyfunction!(dpoly, m)?)?;
    m.add_function(wrap_pyfunction!(limgrad_grid, m)?)?;
    m.add_function(wrap_pyfunction!(generate_mesh, m)?)?;
    Ok(())
}
