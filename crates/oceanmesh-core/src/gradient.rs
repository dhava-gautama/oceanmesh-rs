//! Fast gradient limiting on graphs and regular grids.
//!
//! The solver computes the greatest function `h' <= h` satisfying the local
//! Lipschitz condition `|h'(u) - h'(v)| <= g * length(u, v)` on every edge.
//! It is the Rust counterpart of Engwirda's active-set `limgrad` algorithm.

use std::collections::VecDeque;

use crate::error::{MeshError, Result};

/// Gradient-limit an unstructured graph. `h` is modified in place.
/// Returns `true` when the queue emptied before `max_iter` pops.
pub fn limgrad_graph(
    edges: &[[usize; 2]],
    lengths: &[f64],
    h: &mut [f64],
    grade: f64,
    max_iter: usize,
) -> Result<bool> {
    if grade < 0.0 || !grade.is_finite() {
        return Err(MeshError::InvalidInput(
            "gradient grade must be finite and non-negative".into(),
        ));
    }
    if edges.len() != lengths.len() {
        return Err(MeshError::InvalidInput(
            "edges and lengths must have the same length".into(),
        ));
    }
    let n = h.len();
    if h.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::InvalidInput(
            "cannot gradient-limit non-finite values".into(),
        ));
    }
    let mut adjacency: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (edge, &len) in edges.iter().zip(lengths.iter()) {
        let [u, v] = *edge;
        if u >= n || v >= n {
            return Err(MeshError::InvalidInput(
                "edge endpoint out of bounds".into(),
            ));
        }
        if len < 0.0 || !len.is_finite() {
            return Err(MeshError::InvalidInput(
                "edge lengths must be finite and non-negative".into(),
            ));
        }
        adjacency[u].push((v, len));
        adjacency[v].push((u, len));
    }

    let mut queue: VecDeque<usize> = (0..n).collect();
    let mut in_queue = vec![true; n];
    let mut pops = 0usize;

    while let Some(u) = queue.pop_front() {
        in_queue[u] = false;
        pops += 1;
        if pops > max_iter {
            return Ok(false);
        }

        let mut changed_self = false;
        let mut incident: Vec<(usize, f64)> = adjacency[u].clone();
        incident.sort_unstable_by_key(|&(v, _)| v);
        for (v, len) in incident {
            let limit = grade * len;
            let tol = 1.0e-13 * h[u].abs().max(h[v].abs()).max(1.0);
            if h[u] > h[v] + limit + tol {
                h[u] = h[v] + limit;
                changed_self = true;
            } else if h[v] > h[u] + limit + tol {
                h[v] = h[u] + limit;
                if !in_queue[v] {
                    in_queue[v] = true;
                    queue.push_back(v);
                }
            }
        }
        if changed_self && !in_queue[u] {
            in_queue[u] = true;
            queue.push_back(u);
        }
    }
    Ok(true)
}

/// Gradient-limit a regular grid with uniform grade.
///
/// `x` and `y` are strictly monotonic grid coordinates in metres, `h` is stored
/// row-major (`index = iy * nx + ix`). Returns the number of relaxation passes.
pub fn limgrad_grid(
    x: &[f64],
    y: &[f64],
    h: &mut [f64],
    grade: f64,
    max_iter: usize,
) -> Result<usize> {
    if grade < 0.0 || !grade.is_finite() {
        return Err(MeshError::InvalidInput(
            "gradient grade must be finite and non-negative".into(),
        ));
    }
    let nx = x.len();
    let ny = y.len();
    if nx < 2 || ny < 2 {
        return Err(MeshError::InvalidInput(
            "gradient grid requires at least 2x2 nodes".into(),
        ));
    }
    if h.len() != nx * ny {
        return Err(MeshError::InvalidInput(
            "h length does not match grid dimensions".into(),
        ));
    }
    if h.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::InvalidInput(
            "cannot gradient-limit non-finite grid values".into(),
        ));
    }
    for i in 1..nx {
        if x[i] <= x[i - 1] {
            return Err(MeshError::InvalidInput(
                "x coordinates must be strictly increasing".into(),
            ));
        }
    }
    for j in 1..ny {
        if y[j] <= y[j - 1] {
            return Err(MeshError::InvalidInput(
                "y coordinates must be strictly increasing".into(),
            ));
        }
    }

    let dx: Vec<f64> = (0..nx - 1).map(|i| x[i + 1] - x[i]).collect();
    let dy: Vec<f64> = (0..ny - 1).map(|j| y[j + 1] - y[j]).collect();
    let n = nx * ny;

    let mut queue: VecDeque<usize> = (0..n).collect();
    let mut in_queue = vec![true; n];
    let mut pops = 0usize;

    while let Some(idx) = queue.pop_front() {
        in_queue[idx] = false;
        pops += 1;
        if pops > max_iter {
            return Err(MeshError::GradientNotConverged(max_iter));
        }

        let ix = idx % nx;
        let iy = idx / nx;
        let mut changed_self = false;

        let mut relax = |neighbor: usize, len: f64, h: &mut [f64], queue: &mut VecDeque<usize>| {
            let limit = grade * len;
            let tol = 1.0e-13 * h[idx].abs().max(h[neighbor].abs()).max(1.0);
            if h[idx] > h[neighbor] + limit + tol {
                h[idx] = h[neighbor] + limit;
                changed_self = true;
            } else if h[neighbor] > h[idx] + limit + tol {
                h[neighbor] = h[idx] + limit;
                if !in_queue[neighbor] {
                    in_queue[neighbor] = true;
                    queue.push_back(neighbor);
                }
            }
        };

        if ix > 0 {
            relax(idx - 1, dx[ix - 1], h, &mut queue);
        }
        if ix + 1 < nx {
            relax(idx + 1, dx[ix], h, &mut queue);
        }
        if iy > 0 {
            relax(idx - nx, dy[iy - 1], h, &mut queue);
        }
        if iy + 1 < ny {
            relax(idx + nx, dy[iy], h, &mut queue);
        }

        if changed_self && !in_queue[idx] {
            in_queue[idx] = true;
            queue.push_back(idx);
        }
    }
    Ok(pops)
}

/// Gradient-limit a regular grid with pinned boundary nodes.
///
/// Pinned nodes keep their values while unpinned neighbours are adjusted so
/// `|h_i - h_j| <= grade * length_ij` holds on every adjacent grid edge. This
/// is used to couple fine nested patches to a coarse background grid while
/// preserving exact values on the patch perimeter.
pub fn limgrad_grid_pinned(
    x: &[f64],
    y: &[f64],
    h: &mut [f64],
    grade: f64,
    max_iter: usize,
    pinned: &[bool],
) -> Result<usize> {
    if grade < 0.0 || !grade.is_finite() {
        return Err(MeshError::InvalidInput(
            "gradient grade must be finite and non-negative".into(),
        ));
    }
    let nx = x.len();
    let ny = y.len();
    if nx < 2 || ny < 2 {
        return Err(MeshError::InvalidInput(
            "gradient grid requires at least 2x2 nodes".into(),
        ));
    }
    if h.len() != nx * ny {
        return Err(MeshError::InvalidInput(
            "h length does not match grid dimensions".into(),
        ));
    }
    if pinned.len() != nx * ny {
        return Err(MeshError::InvalidInput(
            "pinned mask length does not match grid dimensions".into(),
        ));
    }
    if h.iter().any(|v| !v.is_finite()) {
        return Err(MeshError::InvalidInput(
            "cannot gradient-limit non-finite grid values".into(),
        ));
    }
    for i in 1..nx {
        if x[i] <= x[i - 1] {
            return Err(MeshError::InvalidInput(
                "x coordinates must be strictly increasing".into(),
            ));
        }
    }
    for j in 1..ny {
        if y[j] <= y[j - 1] {
            return Err(MeshError::InvalidInput(
                "y coordinates must be strictly increasing".into(),
            ));
        }
    }

    let dx: Vec<f64> = (0..nx - 1).map(|i| x[i + 1] - x[i]).collect();
    let dy: Vec<f64> = (0..ny - 1).map(|j| y[j + 1] - y[j]).collect();
    let n = nx * ny;
    let neighbors = |idx: usize| {
        let ix = idx % nx;
        let iy = idx / nx;
        let mut out = Vec::with_capacity(4);
        if ix > 0 {
            out.push((idx - 1, dx[ix - 1]));
        }
        if ix + 1 < nx {
            out.push((idx + 1, dx[ix]));
        }
        if iy > 0 {
            out.push((idx - nx, dy[iy - 1]));
        }
        if iy + 1 < ny {
            out.push((idx + nx, dy[iy]));
        }
        out
    };
    // Each pinned node imposes a lower cone h(v) >= h(pin) - g * distance.
    // Propagate those cones before the ordinary lowering pass.
    let mut lower = vec![f64::NEG_INFINITY; n];
    let mut queue = VecDeque::new();
    let mut queued = vec![false; n];
    for idx in 0..n {
        if pinned[idx] {
            lower[idx] = h[idx];
            queue.push_back(idx);
            queued[idx] = true;
        }
    }
    let mut pops = 0usize;
    while let Some(idx) = queue.pop_front() {
        queued[idx] = false;
        pops += 1;
        if pops > max_iter {
            return Err(MeshError::GradientNotConverged(max_iter));
        }
        for (neighbor, len) in neighbors(idx) {
            let candidate = lower[idx] - grade * len;
            let tol = 1.0e-13 * candidate.abs().max(1.0);
            if pinned[neighbor] {
                if candidate > h[neighbor] + tol {
                    return Err(MeshError::InvalidInput(
                        "pinned boundary values violate gradient grade".into(),
                    ));
                }
            } else if candidate > lower[neighbor] + tol {
                lower[neighbor] = candidate;
                if !queued[neighbor] {
                    queued[neighbor] = true;
                    queue.push_back(neighbor);
                }
            }
        }
    }
    for idx in 0..n {
        if !pinned[idx] {
            h[idx] = h[idx].max(lower[idx]);
        }
    }
    queue = (0..n).collect();
    queued.fill(true);
    while let Some(idx) = queue.pop_front() {
        queued[idx] = false;
        pops += 1;
        if pops > max_iter {
            return Err(MeshError::GradientNotConverged(max_iter));
        }
        for (neighbor, len) in neighbors(idx) {
            let limit = grade * len;
            let tol = 1.0e-13 * h[idx].abs().max(h[neighbor].abs()).max(1.0);
            if !pinned[neighbor] && h[neighbor] > h[idx] + limit + tol {
                h[neighbor] = h[idx] + limit;
                if !queued[neighbor] {
                    queued[neighbor] = true;
                    queue.push_back(neighbor);
                }
            }
        }
    }
    Ok(pops)
}

/// Gradient-limit a regular grid with a per-node grade field. Each edge uses the
/// smaller grade of its two endpoints, which enforces both nodal limits.
pub fn limgrad_grid_field(
    x: &[f64],
    y: &[f64],
    h: &mut [f64],
    grade: &[f64],
    max_iter: usize,
) -> Result<usize> {
    let nx = x.len();
    let ny = y.len();
    if grade.len() != nx * ny {
        return Err(MeshError::InvalidInput(
            "grade field does not match grid dimensions".into(),
        ));
    }
    if grade.iter().any(|g| !g.is_finite() || *g < 0.0) {
        return Err(MeshError::InvalidInput(
            "grade field must be finite and non-negative".into(),
        ));
    }
    let g_min = grade.iter().copied().fold(f64::INFINITY, f64::min);
    let g_max = grade.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if (g_max - g_min).abs() <= f64::EPSILON * g_max.max(1.0) {
        return limgrad_grid(x, y, h, g_min, max_iter);
    }
    let edges = grid_edges(nx, ny);
    let lengths = grid_edge_lengths(x, y, nx, ny);
    let edge_lens: Vec<f64> = edges
        .iter()
        .zip(lengths.iter())
        .map(|(e, len)| {
            let g = grade[e[0]].min(grade[e[1]]);
            // Encode the local grade into an equivalent length for the graph solver.
            if g > 0.0 {
                len * g
            } else {
                0.0
            }
        })
        .collect();
    // limgrad_graph multiplies lengths by `grade`; using grade=1 turns the
    // encoded lengths into per-edge limits.
    let ok = limgrad_graph(&edges, &edge_lens, h, 1.0, max_iter)?;
    if ok {
        Ok(max_iter)
    } else {
        Err(MeshError::GradientNotConverged(max_iter))
    }
}

fn grid_edges(nx: usize, ny: usize) -> Vec<[usize; 2]> {
    let mut edges = Vec::with_capacity((nx - 1) * ny + nx * (ny - 1));
    for iy in 0..ny {
        for ix in 0..nx {
            let idx = iy * nx + ix;
            if ix + 1 < nx {
                edges.push([idx, idx + 1]);
            }
            if iy + 1 < ny {
                edges.push([idx, idx + nx]);
            }
        }
    }
    edges
}

fn grid_edge_lengths(x: &[f64], y: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let mut lengths = Vec::with_capacity((nx - 1) * ny + nx * (ny - 1));
    for iy in 0..ny {
        for ix in 0..nx {
            if ix + 1 < nx {
                lengths.push(x[ix + 1] - x[ix]);
            }
            if iy + 1 < ny {
                lengths.push(y[iy + 1] - y[iy]);
            }
        }
    }
    lengths
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_a_single_peak() {
        let x = [0.0, 1.0, 2.0, 3.0];
        let y = [0.0, 1.0, 2.0];
        let mut h = vec![1.0; 12];
        h[5] = 10.0;
        let pops = limgrad_grid(&x, &y, &mut h, 0.5, 10_000).unwrap();
        assert!(pops > 0);
        for iy in 0..3 {
            for ix in 0..4 {
                let idx = iy * 4 + ix;
                if ix + 1 < 4 {
                    assert!(h[idx + 1] - h[idx] <= 0.5 + 1e-12);
                    assert!(h[idx] - h[idx + 1] <= 0.5 + 1e-12);
                }
                if iy + 1 < 3 {
                    assert!(h[idx + 4] - h[idx] <= 0.5 + 1e-12);
                    assert!(h[idx] - h[idx + 4] <= 0.5 + 1e-12);
                }
            }
        }
        assert!((h[5] - 1.5).abs() < 1e-12);
    }

    #[test]
    fn pinned_steep_patch_converges_monotonically() {
        let coords = [0.0, 1.0, 2.0, 3.0, 4.0];
        let mut h = vec![100.0; 25];
        let mut pinned = vec![false; 25];
        for iy in 0..5 {
            for ix in 0..5 {
                if ix == 0 || iy == 0 || ix == 4 || iy == 4 {
                    pinned[iy * 5 + ix] = true;
                    h[iy * 5 + ix] = 10.0;
                }
            }
        }
        h[12] = 0.0;
        limgrad_grid_pinned(&coords, &coords, &mut h, 1.0, 1000, &pinned).unwrap();
        assert_eq!(h[12], 8.0);
        for iy in 0..5 {
            for ix in 0..5 {
                let i = iy * 5 + ix;
                if pinned[i] {
                    assert_eq!(h[i], 10.0);
                }
                if ix < 4 {
                    assert!((h[i] - h[i + 1]).abs() <= 1.0 + 1e-12);
                }
                if iy < 4 {
                    assert!((h[i] - h[i + 5]).abs() <= 1.0 + 1e-12);
                }
            }
        }
    }

    #[test]
    fn graph_solver_respects_edge_limits() {
        let edges = [[0, 1], [1, 2], [2, 3], [0, 3]];
        let lengths = [1.0, 1.0, 1.0, 2.0];
        let mut h = vec![0.5, 5.0, 8.0, 1.0];
        assert!(limgrad_graph(&edges, &lengths, &mut h, 1.0, 1000).unwrap());
        for (e, len) in edges.iter().zip(lengths) {
            assert!((h[e[0]] - h[e[1]]).abs() <= len + 1e-12);
        }
    }

    #[test]
    fn field_solver_uses_local_grade() {
        let x = [0.0, 1.0, 2.0];
        let y = [0.0, 1.0];
        let mut h = vec![1.0, 10.0, 10.0, 1.0, 1.0, 1.0];
        let grade = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        limgrad_grid_field(&x, &y, &mut h, &grade, 10_000).unwrap();
        assert!((h[1] - 1.0).abs() < 1e-12);
    }
}
