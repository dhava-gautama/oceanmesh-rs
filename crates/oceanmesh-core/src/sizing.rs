//! Bathymetry-aware mesh size functions on regular grids.

use rayon::prelude::*;
use rstar::{RTree, RTreeObject, AABB};

use crate::error::{MeshError, Result};
use crate::geometry::{
    dpoly_indexed, point_segment_distance, DomainIndex, MultiPolygon, Point, Polygon,
};
use crate::gradient::{limgrad_grid, limgrad_grid_field, limgrad_grid_pinned};

const GRAVITY: f64 = 9.807;
const M2_PERIOD_SECONDS: f64 = 12.42 * 3600.0;

/// A regular rectangular grid of target mesh edge lengths (metres).
///
/// Values are stored row-major: `index = iy * nx + ix`.
#[derive(Clone, Debug)]
pub struct SizeGrid {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub values: Vec<f64>,
}

impl SizeGrid {
    pub fn new(x: Vec<f64>, y: Vec<f64>, values: Vec<f64>) -> Result<Self> {
        if x.len() < 2 || y.len() < 2 {
            return Err(MeshError::InvalidInput(
                "size grid requires at least 2x2 nodes".into(),
            ));
        }
        if values.len() != x.len() * y.len() {
            return Err(MeshError::InvalidInput(
                "size grid values do not match dimensions".into(),
            ));
        }
        if x.windows(2).any(|w| w[1] <= w[0]) {
            return Err(MeshError::InvalidInput(
                "size grid x coordinates must be strictly increasing".into(),
            ));
        }
        if y.windows(2).any(|w| w[1] <= w[0]) {
            return Err(MeshError::InvalidInput(
                "size grid y coordinates must be strictly increasing".into(),
            ));
        }
        Ok(Self { x, y, values })
    }

    /// Build a grid covering `[min_x, max_x] x [min_y, max_y]` with approximately
    /// `spacing` metres between nodes (the final row/column is clipped to the bbox).
    pub fn from_bounds(
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
        spacing: f64,
    ) -> Result<Self> {
        if !(spacing.is_finite() && spacing > 0.0) {
            return Err(MeshError::InvalidInput(
                "grid spacing must be finite and positive".into(),
            ));
        }
        if max_x <= min_x || max_y <= min_y {
            return Err(MeshError::InvalidInput(
                "grid bounds must have positive width and height".into(),
            ));
        }
        let linspace = |lo: f64, hi: f64| -> Vec<f64> {
            let n = ((hi - lo) / spacing).ceil().max(1.0) as usize;
            let mut v: Vec<f64> = (0..n)
                .map(|i| lo + (hi - lo) * (i as f64) / (n as f64))
                .collect();
            v.push(hi);
            v
        };
        let x = linspace(min_x, max_x);
        let y = linspace(min_y, max_y);
        let values = vec![f64::NAN; x.len() * y.len()];
        Self::new(x, y, values)
    }

    pub fn nx(&self) -> usize {
        self.x.len()
    }

    pub fn ny(&self) -> usize {
        self.y.len()
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn constant_like(&self, value: f64) -> Self {
        Self {
            x: self.x.clone(),
            y: self.y.clone(),
            values: vec![value; self.values.len()],
        }
    }

    pub fn same_grid(&self, other: &Self) -> bool {
        self.x.len() == other.x.len()
            && self.y.len() == other.y.len()
            && self.values.len() == other.values.len()
            && self
                .x
                .iter()
                .zip(&other.x)
                .all(|(a, b)| (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0))
            && self
                .y
                .iter()
                .zip(&other.y)
                .all(|(a, b)| (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0))
    }

    fn ensure_same_grid(&self, other: &Self) -> Result<()> {
        if !self.same_grid(other) {
            return Err(MeshError::InvalidInput(
                "size grids must share the same coordinates and dimensions".into(),
            ));
        }
        Ok(())
    }

    pub fn grid_points(&self) -> Vec<Point> {
        let mut points = Vec::with_capacity(self.values.len());
        for &yv in &self.y {
            for &xv in &self.x {
                points.push(Point::new(xv, yv));
            }
        }
        points
    }

    /// Bilinear interpolation, clamping outside the grid to the nearest edge.
    /// Returns NaN when any contributing value is non-finite.
    pub fn interpolate(&self, p: Point) -> f64 {
        let nx = self.nx();
        let (i0, i1, tx) = locate_axis(&self.x, p.x);
        let (j0, j1, ty) = locate_axis(&self.y, p.y);
        let v00 = self.values[j0 * nx + i0];
        let v10 = self.values[j0 * nx + i1];
        let v01 = self.values[j1 * nx + i0];
        let v11 = self.values[j1 * nx + i1];
        if !(v00.is_finite() && v10.is_finite() && v01.is_finite() && v11.is_finite()) {
            return f64::NAN;
        }
        let top = v00 * (1.0 - tx) + v10 * tx;
        let bottom = v01 * (1.0 - tx) + v11 * tx;
        top * (1.0 - ty) + bottom * ty
    }

    pub fn interpolate_many(&self, points: &[Point]) -> Vec<f64> {
        if points.len() >= 2048 {
            points.par_iter().map(|&p| self.interpolate(p)).collect()
        } else {
            points.iter().map(|&p| self.interpolate(p)).collect()
        }
    }

    /// Elementwise minimum of two compatible grids; non-finite values are ignored.
    pub fn min_with(&self, other: &Self) -> Result<Self> {
        self.ensure_same_grid(other)?;
        let values = self
            .values
            .iter()
            .zip(&other.values)
            .map(|(&a, &b)| match (a.is_finite(), b.is_finite()) {
                (true, true) => a.min(b),
                (true, false) => a,
                (false, true) => b,
                (false, false) => f64::NAN,
            })
            .collect();
        Ok(Self {
            x: self.x.clone(),
            y: self.y.clone(),
            values,
        })
    }

    /// Linear blend `(1 - w) * self + w * other` at finite values.
    pub fn blend(&self, other: &Self, weight: f64) -> Result<Self> {
        self.ensure_same_grid(other)?;
        if !(0.0..=1.0).contains(&weight) {
            return Err(MeshError::InvalidInput(
                "blend weight must lie in [0, 1]".into(),
            ));
        }
        let values = self
            .values
            .iter()
            .zip(&other.values)
            .map(|(&a, &b)| match (a.is_finite(), b.is_finite()) {
                (true, true) => (1.0 - weight) * a + weight * b,
                (true, false) => a,
                (false, true) => b,
                (false, false) => f64::NAN,
            })
            .collect();
        Ok(Self {
            x: self.x.clone(),
            y: self.y.clone(),
            values,
        })
    }

    /// Replace values with `nested` inside `domain` (nested multi-domain refinement).
    pub fn nest_inside(&self, nested: &Self, domain: &MultiPolygon) -> Result<Self> {
        self.ensure_same_grid(nested)?;
        let index = DomainIndex::new(domain.clone());
        let mut values = self.values.clone();
        for iy in 0..self.ny() {
            for ix in 0..self.nx() {
                let idx = iy * self.nx() + ix;
                if index.contains_inclusive(Point::new(self.x[ix], self.y[iy]))
                    && nested.values[idx].is_finite()
                {
                    values[idx] = nested.values[idx];
                }
            }
        }
        Ok(Self {
            x: self.x.clone(),
            y: self.y.clone(),
            values,
        })
    }

    /// Fill non-finite values with `fill`.
    pub fn sanitize(&mut self, fill: f64) {
        for v in &mut self.values {
            if !v.is_finite() {
                *v = fill;
            }
        }
    }

    /// Clamp values into `[lower, upper]`; non-finite values become `lower`.
    pub fn clamp_bounds(&mut self, lower: f64, upper: f64) {
        if !(lower.is_finite() && upper.is_finite() && lower > 0.0 && lower <= upper) {
            return;
        }
        for v in &mut self.values {
            if !v.is_finite() {
                *v = lower;
            }
            *v = v.clamp(lower, upper);
        }
    }

    pub fn stats(&self) -> (f64, f64, f64) {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut sum = 0.0;
        let mut count = 0usize;
        for &v in &self.values {
            if v.is_finite() {
                min = min.min(v);
                max = max.max(v);
                sum += v;
                count += 1;
            }
        }
        if count == 0 {
            (f64::NAN, f64::NAN, f64::NAN)
        } else {
            (min, max, sum / count as f64)
        }
    }

    /// Apply the gradient limiter in place.
    pub fn limit_gradient(&mut self, grade: f64, max_iter: usize) -> Result<usize> {
        limgrad_grid(&self.x, &self.y, &mut self.values, grade, max_iter)
    }

    /// Apply a spatially varying gradient limiter in place.
    pub fn limit_gradient_field(&mut self, grade: &SizeGrid, max_iter: usize) -> Result<usize> {
        self.ensure_same_grid(grade)?;
        limgrad_grid_field(&self.x, &self.y, &mut self.values, &grade.values, max_iter)
    }

    /// Enforce Courant-number bounds for a chosen timestep `dt` (seconds).
    /// `elevation` stores bed elevation (negative in water, positive on land).
    pub fn limit_cfl(
        &mut self,
        elevation: &SizeGrid,
        dt: f64,
        min_cr: f64,
        max_cr: f64,
    ) -> Result<()> {
        self.ensure_same_grid(elevation)?;
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(MeshError::InvalidInput(
                "dt must be finite and positive".into(),
            ));
        }
        if !(min_cr >= 0.0 && max_cr > 0.0 && min_cr < max_cr) {
            return Err(MeshError::InvalidInput(
                "require 0 <= min_cr < max_cr".into(),
            ));
        }
        for (h, &z) in self.values.iter_mut().zip(&elevation.values) {
            if !h.is_finite() || !z.is_finite() {
                continue;
            }
            let depth = (-z).max(1.0);
            let speed = (GRAVITY * depth).sqrt() + (GRAVITY / depth).sqrt();
            let cr = dt * speed / *h;
            if cr > max_cr {
                *h = speed * dt / max_cr;
            } else if cr < min_cr {
                *h = speed * dt / min_cr;
            }
        }
        Ok(())
    }
}

/// Two-level nested sizing grid: a coarse regional background grid refined by
/// finer local patch grids covering subregions.
///
/// Sampling uses the finest patch whose extent contains the query point, and
/// falls back to `base` elsewhere. Patches can overlap; ties break
/// deterministically by vector order. Use [`Self::synchronize_gradient`] to pin
/// patch perimeters to the surrounding coarser field and enforce the gradient
/// limit inside each patch so cross-boundary transitions are continuous.
#[derive(Clone, Debug)]
pub struct NestedSizeGrid {
    pub base: SizeGrid,
    pub patches: Vec<SizeGrid>,
    order: Vec<usize>,
    spacings: Vec<f64>,
}

impl NestedSizeGrid {
    pub fn new(base: SizeGrid, patches: Vec<SizeGrid>) -> Result<Self> {
        let mut spacings = Vec::with_capacity(patches.len());
        for patch in &patches {
            if patch.x.len() < 2 || patch.y.len() < 2 {
                return Err(MeshError::InvalidInput(
                    "nested size patches require at least 2x2 nodes".into(),
                ));
            }
            spacings.push(grid_min_spacing(patch));
        }
        let mut order: Vec<usize> = (0..patches.len()).collect();
        order.sort_by(|&a, &b| {
            spacings[a]
                .partial_cmp(&spacings[b])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        Ok(Self {
            base,
            patches,
            order,
            spacings,
        })
    }

    pub fn n_patches(&self) -> usize {
        self.patches.len()
    }

    pub fn patch_bounds(&self) -> Vec<(f64, f64, f64, f64, f64)> {
        self.patches
            .iter()
            .zip(&self.spacings)
            .map(|(p, &s)| {
                (
                    *p.x.first().unwrap(),
                    *p.y.first().unwrap(),
                    *p.x.last().unwrap(),
                    *p.y.last().unwrap(),
                    s,
                )
            })
            .collect()
    }

    #[inline]
    fn sample_subset(&self, indices: &[usize], p: Point) -> f64 {
        let mut best: Option<(f64, usize)> = None;
        for &i in indices {
            if grid_contains(&self.patches[i], p) {
                let key = (self.spacings[i], i);
                if best.is_none_or(|b| key < b) {
                    best = Some(key);
                }
            }
        }
        if let Some((_, i)) = best {
            return self.patches[i].interpolate(p);
        }
        self.base.interpolate(p)
    }

    pub fn interpolate(&self, p: Point) -> f64 {
        let mut best: Option<(f64, usize)> = None;
        for &i in &self.order {
            if grid_contains(&self.patches[i], p) {
                let key = (self.spacings[i], i);
                if best.is_none_or(|b| key < b) {
                    best = Some(key);
                }
            }
        }
        if let Some((_, i)) = best {
            return self.patches[i].interpolate(p);
        }
        self.base.interpolate(p)
    }

    /// Combine nested grid extents for summary statistics.
    pub fn stats(&self) -> (f64, f64, f64) {
        let (mut min, mut max, mut sum, mut count) =
            (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0usize);
        for value in self
            .base
            .values
            .iter()
            .chain(self.patches.iter().flat_map(|p| p.values.iter()))
        {
            if value.is_finite() {
                min = min.min(*value);
                max = max.max(*value);
                sum += *value;
                count += 1;
            }
        }
        if count == 0 {
            (f64::NAN, f64::NAN, f64::NAN)
        } else {
            (min, max, sum / count as f64)
        }
    }

    /// Pin every patch perimeter to the coarser background/composite field and
    /// gradient-limit each patch interior (`|∇h| <= grade`).
    ///
    /// Patches are processed from coarsest to finest spacing so that finer
    /// patch boundaries match the already-synchronized coarser field.
    pub fn synchronize_gradient(&mut self, grade: f64, max_iter: usize) -> Result<usize> {
        if grade < 0.0 || !grade.is_finite() {
            return Err(MeshError::InvalidInput(
                "gradient grade must be finite and non-negative".into(),
            ));
        }
        let mut total = self.base.limit_gradient(grade, max_iter)?;
        let mut coarse_order: Vec<usize> = (0..self.patches.len()).collect();
        coarse_order.sort_by(|&a, &b| {
            self.spacings[b]
                .partial_cmp(&self.spacings[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        let base_min_x = *self.base.x.first().unwrap();
        let base_max_x = *self.base.x.last().unwrap();
        let base_min_y = *self.base.y.first().unwrap();
        let base_max_y = *self.base.y.last().unwrap();
        let eps_x = 1e-9 * (base_max_x - base_min_x).max(1.0);
        let eps_y = 1e-9 * (base_max_y - base_min_y).max(1.0);
        let mut synced: Vec<usize> = Vec::with_capacity(self.patches.len());
        for pi in coarse_order {
            let x = self.patches[pi].x.clone();
            let y = self.patches[pi].y.clone();
            let nx = x.len();
            let ny = y.len();
            let mut pinned = vec![false; nx * ny];
            let mut boundary = Vec::with_capacity(2 * nx + 2 * ny);
            for (iy, &y_val) in y.iter().enumerate() {
                for (ix, &x_val) in x.iter().enumerate() {
                    if ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 {
                        let idx = iy * nx + ix;
                        let on_outer = (x_val - base_min_x).abs() <= eps_x
                            || (x_val - base_max_x).abs() <= eps_x
                            || (y_val - base_min_y).abs() <= eps_y
                            || (y_val - base_max_y).abs() <= eps_y;
                        // Domain-boundary patch edges are not pinned: the
                        // fine patch may need to lower those values further
                        // to stay Lipschitz-feasible near a fine zone.
                        if !on_outer {
                            pinned[idx] = true;
                        }
                        boundary.push((idx, self.sample_subset(&synced, Point::new(x_val, y_val))));
                    }
                }
            }
            for (idx, value) in boundary {
                self.patches[pi].values[idx] = value;
            }
            total += limgrad_grid_pinned(
                &x,
                &y,
                &mut self.patches[pi].values,
                grade,
                max_iter,
                &pinned,
            )?;
            synced.push(pi);
        }
        Ok(total)
    }
}

impl SizeFn for NestedSizeGrid {
    fn size_at(&self, p: Point) -> f64 {
        self.interpolate(p)
    }
}

fn grid_min_spacing(grid: &SizeGrid) -> f64 {
    let mut min_step = f64::INFINITY;
    for w in grid.x.windows(2) {
        min_step = min_step.min(w[1] - w[0]);
    }
    for w in grid.y.windows(2) {
        min_step = min_step.min(w[1] - w[0]);
    }
    min_step
}

fn grid_contains(grid: &SizeGrid, p: Point) -> bool {
    let (Some(&x0), Some(&x1), Some(&y0), Some(&y1)) =
        (grid.x.first(), grid.x.last(), grid.y.first(), grid.y.last())
    else {
        return false;
    };
    p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1
}

fn locate_axis(axis: &[f64], v: f64) -> (usize, usize, f64) {
    let n = axis.len();
    if n == 1 || v <= axis[0] {
        return (0, 0, 0.0);
    }
    if v >= axis[n - 1] {
        return (n - 1, n - 1, 0.0);
    }
    let hi = axis.partition_point(|&a| a < v).clamp(1, n - 1);
    let lo = hi - 1;
    let span = axis[hi] - axis[lo];
    let t = if span > 0.0 {
        (v - axis[lo]) / span
    } else {
        0.0
    };
    (lo, hi, t)
}

/// Trait implemented by any continuous sizing function used by the mesher.
pub trait SizeFn: Sync {
    fn size_at(&self, p: Point) -> f64;
}

impl SizeFn for SizeGrid {
    fn size_at(&self, p: Point) -> f64 {
        self.interpolate(p)
    }
}

impl<F> SizeFn for F
where
    F: Fn(Point) -> f64 + Sync,
{
    fn size_at(&self, p: Point) -> f64 {
        self(p)
    }
}

/// Wrapper applying a local map-projection scale factor `k(x, y)`.
///
/// The base size function returns true geodesic target edge lengths; the
/// projected target length used by the mesher is `h * k(x, y)`, because a
/// projected length `L_proj` corresponds to a true geodesic length
/// `L_proj / k`. Grids with `k = 1` (planar domains) pass through unchanged.
pub struct ScaledSize<'a> {
    pub base: &'a dyn SizeFn,
    pub scale: &'a SizeGrid,
}

impl SizeFn for ScaledSize<'_> {
    fn size_at(&self, p: Point) -> f64 {
        let h = self.base.size_at(p);
        if !h.is_finite() {
            return h;
        }
        let k = self.scale.interpolate(p);
        if k.is_finite() && k > 0.0 {
            h * k
        } else {
            h
        }
    }
}

/// Traditional shoreline-distance sizing: `h = h0 + dis * |d|`.
pub fn shoreline_distance_size(
    grid: &SizeGrid,
    index: &DomainIndex,
    h0: f64,
    dis: f64,
    max_el: Option<f64>,
) -> Result<SizeGrid> {
    if !(h0 > 0.0 && h0.is_finite()) {
        return Err(MeshError::InvalidInput(
            "h0 must be positive and finite".into(),
        ));
    }
    if !(dis >= 0.0 && dis.is_finite()) {
        return Err(MeshError::InvalidInput(
            "dis must be non-negative and finite".into(),
        ));
    }
    let points = grid.grid_points();
    let sdf = dpoly_indexed(&points, index, true);
    let cap = max_el.unwrap_or(f64::INFINITY);
    let values = sdf
        .into_iter()
        .map(|d| (h0 + dis * d.abs()).min(cap))
        .collect();
    Ok(SizeGrid {
        x: grid.x.clone(),
        y: grid.y.clone(),
        values,
    })
}

/// Wavelength / bathymetry sizing: `h = T * sqrt(g * max(-z, 1)) / wl`.
pub fn wavelength_size(
    grid: &SizeGrid,
    elevation: &SizeGrid,
    elements_per_wavelength: f64,
    period_seconds: Option<f64>,
) -> Result<SizeGrid> {
    grid.ensure_same_grid(elevation)?;
    let wl = elements_per_wavelength;
    let period = period_seconds.unwrap_or(M2_PERIOD_SECONDS);
    if !(wl > 0.0 && wl.is_finite()) {
        return Err(MeshError::InvalidInput(
            "elements_per_wavelength must be positive and finite".into(),
        ));
    }
    if !(period > 0.0 && period.is_finite()) {
        return Err(MeshError::InvalidInput(
            "wave period must be positive and finite".into(),
        ));
    }
    let values = elevation
        .values
        .iter()
        .map(|&z| {
            if !z.is_finite() {
                return f64::NAN;
            }
            let depth = (-z).max(1.0);
            let celerity = (GRAVITY * depth).sqrt();
            period * celerity / wl
        })
        .collect();
    Ok(SizeGrid {
        x: grid.x.clone(),
        y: grid.y.clone(),
        values,
    })
}

/// Slope sizing following OceanMesh2D's topographic length-scale heuristic:
/// `h = (2*pi / slp) * max(1, -z) / (|grad z| + eps)`.
pub fn slope_size(
    grid: &SizeGrid,
    elevation: &SizeGrid,
    slope_param: f64,
    smooth_passes: usize,
) -> Result<SizeGrid> {
    grid.ensure_same_grid(elevation)?;
    if !(slope_param > 0.0 && slope_param.is_finite()) {
        return Err(MeshError::InvalidInput(
            "slope_param must be positive and finite".into(),
        ));
    }
    let nx = grid.nx();
    let ny = grid.ny();
    let mut z = elevation.values.clone();
    for _ in 0..smooth_passes {
        z = smooth_grid(&z, nx, ny);
    }
    let (dzdx, dzdy) = gradient_components(&z, &grid.x, &grid.y, nx, ny);
    let values = z
        .iter()
        .enumerate()
        .map(|(idx, &zi)| {
            if !zi.is_finite() {
                return f64::NAN;
            }
            let slope = (dzdx[idx] * dzdx[idx] + dzdy[idx] * dzdy[idx]).sqrt();
            let dp = (-zi).max(1.0);
            (2.0 * std::f64::consts::PI / slope_param) * dp / (slope + f64::EPSILON)
        })
        .collect();
    Ok(SizeGrid {
        x: grid.x.clone(),
        y: grid.y.clone(),
        values,
    })
}

/// Medial-axis / feature-width sizing.
///
/// Ridge points of the signed-distance field (and center cells of narrow
/// channels) seed a medial axis. The local feature width is `W = d_med + |d|`,
/// and the target size is `2W / fs` (or `2W / ceil(W/h0)` for automatic `fs < 0`).
pub fn feature_size(
    grid: &SizeGrid,
    index: &DomainIndex,
    h0: f64,
    fs: f64,
    grade: f64,
) -> Result<SizeGrid> {
    if !(h0 > 0.0 && h0.is_finite()) {
        return Err(MeshError::InvalidInput(
            "h0 must be positive and finite".into(),
        ));
    }
    if !(fs != 0.0 && fs.is_finite()) {
        return Err(MeshError::InvalidInput(
            "fs must be non-zero and finite".into(),
        ));
    }
    let nx = grid.nx();
    let ny = grid.ny();
    let points = grid.grid_points();
    let sdf = dpoly_indexed(&points, index, true);
    let (ddx, ddy) = gradient_components(&sdf, &grid.x, &grid.y, nx, ny);
    let grad_mag: Vec<f64> = ddx
        .iter()
        .zip(&ddy)
        .map(|(&gx, &gy)| (gx * gx + gy * gy).sqrt())
        .collect();

    let mut medial: Vec<IndexedPoint> = Vec::new();
    for iy in 0..ny {
        for ix in 0..nx {
            let idx = iy * nx + ix;
            let d = sdf[idx];
            if !d.is_finite() || d >= -0.5 * h0 {
                continue;
            }
            let mut is_medial = grad_mag[idx] < 0.90;
            if ix > 0 && ix + 1 < nx && sdf[idx - 1] >= 0.0 && sdf[idx + 1] >= 0.0 {
                is_medial = true;
            }
            if iy > 0 && iy + 1 < ny && sdf[idx - nx] >= 0.0 && sdf[idx + nx] >= 0.0 {
                is_medial = true;
            }
            if is_medial {
                medial.push(IndexedPoint([grid.x[ix], grid.y[iy]]));
            }
        }
    }

    if medial.len() > 12 {
        let tree = RTree::bulk_load(medial.clone());
        let co = 2.0 * std::f64::consts::SQRT_2;
        let all = medial.clone();
        let pruned: Vec<IndexedPoint> = all
            .par_iter()
            .filter(|p| {
                let mut dists: Vec<f64> = tree
                    .nearest_neighbor_iter(&p.0)
                    .take(4)
                    .map(|q| {
                        let dx = q.0[0] - p.0[0];
                        let dy = q.0[1] - p.0[1];
                        (dx * dx + dy * dy).sqrt()
                    })
                    .collect();
                dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                dists.get(2).is_some_and(|&d| d <= 2.0 * co * h0)
            })
            .copied()
            .collect();
        if pruned.len() >= 4 {
            medial = pruned;
        }
    }

    let values = if medial.is_empty() {
        sdf.iter()
            .map(|&d| h0 + grade * d.abs())
            .collect::<Vec<_>>()
    } else {
        let tree = RTree::bulk_load(medial);
        let near = grid.x.len() * grid.y.len() >= 2048;
        let compute = |idx: usize| -> f64 {
            let (ix, iy) = (idx % nx, idx / nx);
            let probe = [grid.x[ix], grid.y[iy]];
            let d_pos = tree.nearest_neighbor(&probe).map_or(f64::INFINITY, |q| {
                let dx = q.0[0] - probe[0];
                let dy = q.0[1] - probe[1];
                (dx * dx + dy * dy).sqrt()
            });
            let width = d_pos + sdf[idx].abs();
            if fs > 0.0 {
                2.0 * width / fs
            } else {
                let auto = (-fs).min((width / h0).ceil().max(1.0));
                2.0 * width / auto
            }
        };
        if near {
            (0..values_len(nx, ny))
                .into_par_iter()
                .map(compute)
                .collect()
        } else {
            (0..values_len(nx, ny)).map(compute).collect()
        }
    };
    Ok(SizeGrid {
        x: grid.x.clone(),
        y: grid.y.clone(),
        values,
    })
}

fn values_len(nx: usize, ny: usize) -> usize {
    nx * ny
}

/// Channel sizing along polylines. Cells within `buffer` metres of a channel
/// receive `max(max(1, -z) / ch, min_el_ch)`; all other cells are NaN.
pub fn channel_size(
    grid: &SizeGrid,
    elevation: &SizeGrid,
    polylines: &[Vec<Point>],
    ch: f64,
    min_el_ch: f64,
    buffer: f64,
) -> Result<SizeGrid> {
    grid.ensure_same_grid(elevation)?;
    if !(ch > 0.0 && ch.is_finite()) {
        return Err(MeshError::InvalidInput(
            "ch must be positive and finite".into(),
        ));
    }
    if !(min_el_ch > 0.0 && min_el_ch.is_finite()) {
        return Err(MeshError::InvalidInput(
            "min_el_ch must be positive and finite".into(),
        ));
    }
    if !(buffer > 0.0 && buffer.is_finite()) {
        return Err(MeshError::InvalidInput(
            "channel buffer must be positive and finite".into(),
        ));
    }
    let segments: Vec<SegmentItem> = polylines
        .iter()
        .flat_map(|line| line.windows(2))
        .map(|w| SegmentItem::new(w[0], w[1]))
        .collect();
    let tree = RTree::bulk_load(segments.clone());
    let mut values = vec![f64::NAN; grid.values.len()];
    for iy in 0..grid.ny() {
        for ix in 0..grid.nx() {
            let idx = iy * grid.nx() + ix;
            let p = Point::new(grid.x[ix], grid.y[iy]);
            let Some(nearest) = tree.nearest_neighbor(&[p.x, p.y]) else {
                continue;
            };
            let dist = point_segment_distance(p, nearest.a, nearest.b);
            if dist <= buffer {
                let z = elevation.values[idx];
                if z.is_finite() {
                    let dp = (-z).max(1.0);
                    values[idx] = (dp / ch).max(min_el_ch);
                }
            }
        }
    }
    Ok(SizeGrid {
        x: grid.x.clone(),
        y: grid.y.clone(),
        values,
    })
}

/// Localized refinement zone sizing for polygons and polylines.
///
/// Polygons receive `h_target` in their interior and blend smoothly back to
/// `background` across a transition band of width `buffer` outside the
/// boundary. Polylines receive `h_target` within a corridor of half-width
/// `0.5 * h_target` around the line and blend back to `background` over
/// `buffer` beyond the corridor. Values never exceed the background grid, so
/// combining the result with `min_with` refines without coarsening.
///
/// Distances and point-location are evaluated with `rstar` spatial indexes and
/// `DomainIndex`; the returned field is typically followed by `limit_gradient`
/// to enforce the global `|grad h| <= grade` constraint.
pub fn refinement_zone_size(
    grid: &SizeGrid,
    background: &SizeGrid,
    polygons: &[Polygon],
    polylines: &[Vec<Point>],
    h_target: f64,
    buffer: f64,
) -> Result<SizeGrid> {
    grid.ensure_same_grid(background)?;
    if !(h_target > 0.0 && h_target.is_finite()) {
        return Err(MeshError::InvalidInput(
            "refinement h_target must be positive and finite".into(),
        ));
    }
    if !(buffer >= 0.0 && buffer.is_finite()) {
        return Err(MeshError::InvalidInput(
            "refinement buffer must be non-negative and finite".into(),
        ));
    }
    if polygons.is_empty() && polylines.iter().all(|line| line.len() < 2) {
        return Err(MeshError::InvalidInput(
            "refinement zone requires at least one polygon or polyline".into(),
        ));
    }
    if background.values.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::InvalidInput(
            "refinement background grid must contain only finite values".into(),
        ));
    }

    let polygon_domain = if polygons.is_empty() {
        None
    } else {
        Some(DomainIndex::new(MultiPolygon::new(polygons.to_vec())))
    };
    let line_segments: Vec<SegmentItem> = polylines
        .iter()
        .flat_map(|line| line.windows(2))
        .filter(|w| w[0].distance_sq(w[1]) > 0.0)
        .map(|w| SegmentItem::new(w[0], w[1]))
        .collect();
    let line_tree = if line_segments.is_empty() {
        None
    } else {
        Some(RTree::bulk_load(line_segments))
    };
    let poly_segments: Vec<SegmentItem> = polygons
        .iter()
        .flat_map(|poly| poly.rings())
        .flat_map(|ring| {
            let n = ring.len();
            (0..n).filter_map(move |i| {
                let a = ring[i];
                let b = ring[(i + 1) % n];
                (a.distance_sq(b) > 0.0).then(|| SegmentItem::new(a, b))
            })
        })
        .collect();
    let poly_tree = if poly_segments.is_empty() {
        None
    } else {
        Some(RTree::bulk_load(poly_segments))
    };

    let core_half_width = 0.5 * h_target;
    let smoothstep = |t: f64| {
        let c = t.clamp(0.0, 1.0);
        c * c * (3.0 - 2.0 * c)
    };
    let nx = grid.nx();
    let compute = |idx: usize| -> f64 {
        let ix = idx % nx;
        let iy = idx / nx;
        let p = Point::new(grid.x[ix], grid.y[iy]);
        let bg = background.values[idx];
        let mut value = bg;

        if let Some(index) = &polygon_domain {
            let inside = index.contains_inclusive(p);
            if inside {
                value = value.min(h_target);
            } else if buffer > 0.0 {
                let dist = poly_tree
                    .as_ref()
                    .and_then(|tree| tree.nearest_neighbor(&[p.x, p.y]))
                    .map_or(f64::INFINITY, |seg| point_segment_distance(p, seg.a, seg.b));
                if dist < buffer {
                    let weight = smoothstep(dist / buffer);
                    value = value.min(h_target + (bg - h_target) * weight);
                }
            }
        }

        if let Some(tree) = &line_tree {
            if let Some(seg) = tree.nearest_neighbor(&[p.x, p.y]) {
                let dist = point_segment_distance(p, seg.a, seg.b);
                if dist <= core_half_width {
                    value = value.min(h_target);
                } else if buffer > 0.0 {
                    let excess = dist - core_half_width;
                    if excess < buffer {
                        let weight = smoothstep(excess / buffer);
                        value = value.min(h_target + (bg - h_target) * weight);
                    }
                }
            }
        }
        value
    };
    let n = grid.values.len();
    let values: Vec<f64> = if n >= 2048 {
        (0..n).into_par_iter().map(compute).collect()
    } else {
        (0..n).map(compute).collect()
    };
    Ok(SizeGrid {
        x: grid.x.clone(),
        y: grid.y.clone(),
        values,
    })
}

pub fn combine_min(grids: &[&SizeGrid]) -> Result<SizeGrid> {
    let Some(first) = grids.first() else {
        return Err(MeshError::InvalidInput(
            "combine_min requires at least one grid".into(),
        ));
    };
    let mut out = (*first).clone();
    for grid in &grids[1..] {
        out = out.min_with(grid)?;
    }
    Ok(out)
}

fn smooth_grid(values: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let mut out = values.to_vec();
    for iy in 0..ny {
        for ix in 0..nx {
            let idx = iy * nx + ix;
            if !values[idx].is_finite() {
                continue;
            }
            let mut sum = 0.0;
            let mut weight = 0.0;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let x = ix as i32 + dx;
                    let y = iy as i32 + dy;
                    if x < 0 || y < 0 || x >= nx as i32 || y >= ny as i32 {
                        continue;
                    }
                    let w = if dx == 0 && dy == 0 { 4.0 } else { 1.0 };
                    let v = values[y as usize * nx + x as usize];
                    if v.is_finite() {
                        sum += w * v;
                        weight += w;
                    }
                }
            }
            if weight > 0.0 {
                out[idx] = sum / weight;
            }
        }
    }
    out
}

fn gradient_components(
    values: &[f64],
    x: &[f64],
    y: &[f64],
    nx: usize,
    ny: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut dzdx = vec![0.0; values.len()];
    let mut dzdy = vec![0.0; values.len()];
    for iy in 0..ny {
        for ix in 0..nx {
            let idx = iy * nx + ix;
            if !values[idx].is_finite() {
                continue;
            }
            let gx = if ix == 0 {
                (values[idx + 1] - values[idx]) / (x[1] - x[0])
            } else if ix + 1 == nx {
                (values[idx] - values[idx - 1]) / (x[ix] - x[ix - 1])
            } else {
                (values[idx + 1] - values[idx - 1]) / (x[ix + 1] - x[ix - 1])
            };
            let gy = if iy == 0 {
                (values[idx + nx] - values[idx]) / (y[1] - y[0])
            } else if iy + 1 == ny {
                (values[idx] - values[idx - nx]) / (y[iy] - y[iy - 1])
            } else {
                (values[idx + nx] - values[idx - nx]) / (y[iy + 1] - y[iy - 1])
            };
            dzdx[idx] = if gx.is_finite() { gx } else { 0.0 };
            dzdy[idx] = if gy.is_finite() { gy } else { 0.0 };
        }
    }
    (dzdx, dzdy)
}

#[derive(Clone, Copy, Debug)]
struct IndexedPoint([f64; 2]);

impl RTreeObject for IndexedPoint {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_point(self.0)
    }
}

impl rstar::PointDistance for IndexedPoint {
    fn distance_2(&self, point: &[f64; 2]) -> f64 {
        let dx = self.0[0] - point[0];
        let dy = self.0[1] - point[1];
        dx * dx + dy * dy
    }
}

#[derive(Clone, Copy, Debug)]
struct SegmentItem {
    a: Point,
    b: Point,
}

impl SegmentItem {
    fn new(a: Point, b: Point) -> Self {
        Self { a, b }
    }
}

impl RTreeObject for SegmentItem {
    type Envelope = AABB<[f64; 2]>;

    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners(
            [self.a.x.min(self.b.x), self.a.y.min(self.b.y)],
            [self.a.x.max(self.b.x), self.a.y.max(self.b.y)],
        )
    }
}

impl rstar::PointDistance for SegmentItem {
    fn distance_2(&self, point: &[f64; 2]) -> f64 {
        let d = point_segment_distance(Point::new(point[0], point[1]), self.a, self.b);
        d * d
    }
}

/// Convenience: compute a barycentric-style bilinear sample of a 2D slice.
pub fn bilinear_sample(x: &[f64], y: &[f64], values: &[f64], px: f64, py: f64) -> f64 {
    if let Ok(grid) = SizeGrid::new(x.to_vec(), y.to_vec(), values.to_vec()) {
        grid.interpolate(Point::new(px, py))
    } else {
        f64::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{MultiPolygon, Polygon};

    fn square(x0: f64, y0: f64, s: f64) -> Vec<Point> {
        vec![
            Point::new(x0, y0),
            Point::new(x0 + s, y0),
            Point::new(x0 + s, y0 + s),
            Point::new(x0, y0 + s),
        ]
    }

    fn annulus_domain() -> MultiPolygon {
        MultiPolygon::new(vec![Polygon::new(
            square(0.0, 0.0, 10_000.0),
            vec![square(3_000.0, 3_000.0, 4_000.0)],
        )])
    }

    #[test]
    fn bilinear_interpolation_is_exact_on_grid() {
        let x = vec![0.0, 1.0, 2.0];
        let y = vec![0.0, 1.0, 2.0];
        let values = vec![0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0];
        let grid = SizeGrid::new(x, y, values).unwrap();
        assert!((grid.interpolate(Point::new(0.5, 0.5)) - 1.0).abs() < 1e-12);
        assert!((grid.interpolate(Point::new(1.25, 1.5)) - 2.75).abs() < 1e-12);
        assert!((grid.interpolate(Point::new(-5.0, 5.0)) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn shoreline_distance_grows_offshore() {
        let domain = annulus_domain();
        let index = DomainIndex::new(domain);
        let grid = SizeGrid::from_bounds(0.0, 0.0, 10_000.0, 10_000.0, 500.0).unwrap();
        let sizes = shoreline_distance_size(&grid, &index, 200.0, 0.1, Some(2_000.0)).unwrap();
        let edge = sizes.interpolate(Point::new(50.0, 5_000.0));
        let water = sizes.interpolate(Point::new(1_000.0, 5_000.0));
        assert!((edge - 205.0).abs() < 1e-6, "{edge}");
        assert!((water - 300.0).abs() < 1e-6, "{water}");
    }

    #[test]
    fn wavelength_formula_matches_m2() {
        let grid = SizeGrid::from_bounds(0.0, 0.0, 1_000.0, 1_000.0, 500.0).unwrap();
        let mut elev = grid.constant_like(-100.0);
        elev.values[0] = -100.0;
        let sizes = wavelength_size(&grid, &elev, 50.0, None).unwrap();
        let expected = M2_PERIOD_SECONDS * (GRAVITY * 100.0_f64).sqrt() / 50.0;
        assert!((sizes.values[0] - expected).abs() < 1e-9);
        elev.values[1] = 100.0;
        let sizes = wavelength_size(&grid, &elev, 50.0, None).unwrap();
        let shallow = M2_PERIOD_SECONDS * GRAVITY.sqrt() / 50.0;
        assert!((sizes.values[1] - shallow).abs() < 1e-9);
    }

    #[test]
    fn slope_size_matches_formula() {
        let grid = SizeGrid::from_bounds(0.0, 0.0, 1_000.0, 1_000.0, 500.0).unwrap();
        let mut elev = grid.constant_like(0.0);
        for iy in 0..grid.ny() {
            for ix in 0..grid.nx() {
                elev.values[iy * grid.nx() + ix] = -(100.0 + grid.x[ix] * 0.1);
            }
        }
        let sizes = slope_size(&grid, &elev, 30.0, 0).unwrap();
        let expected = (2.0 * std::f64::consts::PI / 30.0) * 100.0 / (0.1 + f64::EPSILON);
        assert!((sizes.values[0] - expected).abs() < 1e-6);
    }

    #[test]
    fn refinement_zone_polygon_and_polyline_targets_with_gradient_limit() {
        let grid = SizeGrid::from_bounds(0.0, 0.0, 4_000.0, 4_000.0, 50.0).unwrap();
        let background = grid.constant_like(500.0);
        let polygon = Polygon::new(square(1_000.0, 1_000.0, 1_200.0), vec![]);
        let line = vec![
            Point::new(3_000.0, 500.0),
            Point::new(3_000.0, 2_500.0),
            Point::new(3_600.0, 3_100.0),
        ];
        let mut refined = refinement_zone_size(
            &grid,
            &background,
            std::slice::from_ref(&polygon),
            std::slice::from_ref(&line),
            100.0,
            400.0,
        )
        .unwrap();
        refined.limit_gradient(0.2, 200_000).unwrap();
        // Interior and corridor nodes meet the target length.
        assert!((refined.interpolate(Point::new(1_600.0, 1_600.0)) - 100.0).abs() < 1e-6);
        assert!((refined.interpolate(Point::new(3_000.0, 1_500.0)) - 100.0).abs() < 1e-6);
        // Far-field background is unchanged.
        assert!((refined.interpolate(Point::new(200.0, 3_800.0)) - 500.0).abs() < 1e-6);
        // Global gradient limit holds on every adjacent grid edge.
        for iy in 0..refined.ny() {
            for ix in 0..refined.nx() {
                let idx = iy * refined.nx() + ix;
                if ix + 1 < refined.nx() {
                    let d = refined.x[ix + 1] - refined.x[ix];
                    assert!(
                        (refined.values[idx + 1] - refined.values[idx]).abs() <= 0.2 * d + 1e-8
                    );
                }
                if iy + 1 < refined.ny() {
                    let d = refined.y[iy + 1] - refined.y[iy];
                    assert!(
                        (refined.values[idx + refined.nx()] - refined.values[idx]).abs()
                            <= 0.2 * d + 1e-8
                    );
                }
            }
        }
        assert!(refinement_zone_size(&grid, &background, &[], &[], 100.0, 0.0).is_err());
    }

    #[test]
    fn scaled_size_divides_by_local_projection_scale() {
        let grid = SizeGrid::from_bounds(0.0, 0.0, 1_000.0, 1_000.0, 500.0).unwrap();
        let scale = grid.constant_like(1.25);
        let base = |_p: Point| 500.0;
        let scaled = ScaledSize {
            base: &base,
            scale: &scale,
        };
        assert!((scaled.size_at(Point::new(250.0, 250.0)) - 625.0).abs() < 1e-9);
        let ones = grid.constant_like(1.0);
        let unscaled = ScaledSize {
            base: &base,
            scale: &ones,
        };
        assert!((unscaled.size_at(Point::new(250.0, 250.0)) - 500.0).abs() < 1e-9);
    }

    #[test]
    fn nested_grid_synchronizes_patch_boundaries_and_samples_finest_patch() {
        let base = SizeGrid::from_bounds(0.0, 0.0, 14_000.0, 14_000.0, 1_000.0)
            .unwrap()
            .constant_like(1_000.0);
        let mut patch = SizeGrid::from_bounds(1_000.0, 1_000.0, 13_000.0, 13_000.0, 100.0).unwrap();
        let px = patch.x.clone();
        let py = patch.y.clone();
        let pnx = patch.nx();
        for (iy, &y_val) in py.iter().enumerate() {
            for (ix, &x_val) in px.iter().enumerate() {
                let d = (x_val - 7_000.0).abs().max((y_val - 7_000.0).abs());
                patch.values[iy * pnx + ix] = if d <= 500.0 { 200.0 } else { 1_000.0 };
            }
        }
        let mut nested = NestedSizeGrid::new(base, vec![patch]).unwrap();
        let iters = nested.synchronize_gradient(0.2, 1_000_000).unwrap();
        assert!(iters > 0);
        assert!((nested.interpolate(Point::new(7_000.0, 7_000.0)) - 200.0).abs() < 1e-6);
        assert!((nested.interpolate(Point::new(300.0, 300.0)) - 1_000.0).abs() < 1e-6);
        assert!((nested.interpolate(Point::new(1_000.0, 7_000.0)) - 1_000.0).abs() < 1e-6);
        let bounds = nested.patch_bounds();
        assert_eq!(bounds.len(), 1);
        assert_eq!(bounds[0].4, 100.0);
        // Sample gradient across the patch boundary must respect the grade.
        for y in (1_000..=13_000).step_by(100) {
            let inside = nested.interpolate(Point::new(1_001.0, y as f64));
            let outside = nested.interpolate(Point::new(999.0, y as f64));
            assert!((inside - outside).abs() <= 0.2 * 2.0 + 1e-8);
        }
    }

    #[test]
    fn feature_size_resolves_narrow_channel() {
        let domain = MultiPolygon::new(vec![Polygon::new(
            square(0.0, 0.0, 10_000.0),
            vec![square(0.0, 2_000.0, 6_000.0), square(0.0, 8_000.0, 6_000.0)],
        )]);
        // The remaining horizontal channel is 2 km wide centered at y=7000.
        let index = DomainIndex::new(domain);
        let grid = SizeGrid::from_bounds(0.0, 0.0, 10_000.0, 10_000.0, 250.0).unwrap();
        let sizes = feature_size(&grid, &index, 250.0, 10.0, 0.2).unwrap();
        let (min, _, _) = sizes.stats();
        assert!(min.is_finite());
        assert!(min <= 500.0, "min feature size {min}");
    }
}
