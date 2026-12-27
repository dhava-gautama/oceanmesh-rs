//! Config-driven mesh generation for the `oceanmesh generate` subcommand.

use std::fs;
use std::path::{Path, PathBuf};

use oceanmesh_core::geometry::{DomainIndex, MultiPolygon, Point, Polygon};
use oceanmesh_core::io::{write_mesh, MeshFormat};
use oceanmesh_core::mesher::{generate_mesh_with_constraints, ConstraintPolyline, MeshGenParams};
use oceanmesh_core::sizing::{
    combine_min, feature_size, refinement_zone_size, shoreline_distance_size, slope_size,
    wavelength_size, SizeGrid,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PolygonConfig {
    exterior: Vec<[f64; 2]>,
    #[serde(default)]
    holes: Vec<Vec<[f64; 2]>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RefinementConfig {
    h_target: f64,
    #[serde(default)]
    buffer: f64,
    #[serde(default)]
    polygons: Vec<PolygonConfig>,
    #[serde(default)]
    polylines: Vec<Vec<[f64; 2]>>,
}

struct RefinementSpec {
    polygons: Vec<Polygon>,
    polylines: Vec<Vec<Point>>,
    h_target: f64,
    buffer: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConstraintConfig {
    points: Vec<[f64; 2]>,
    tag: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GenerateConfig {
    pub name: Option<String>,
    pub title: Option<String>,
    pub h0: f64,
    pub max_el: Option<f64>,
    pub dis: Option<f64>,
    pub wl: Option<f64>,
    pub slp: Option<f64>,
    pub fs: Option<f64>,
    pub grade: Option<f64>,
    pub period: Option<f64>,
    pub slope_smooth: Option<usize>,
    pub dt: Option<f64>,
    pub min_cr: Option<f64>,
    pub max_cr: Option<f64>,
    pub seed: Option<u64>,
    pub max_iter: Option<usize>,
    pub max_points: Option<usize>,
    pub cleanup: Option<bool>,
    pub constant_elevation: Option<f64>,
    pub elevation: Option<Vec<Vec<f64>>>,
    pub elevation_bounds: Option<[f64; 4]>,
    pub polygons: Vec<PolygonConfig>,
    #[serde(default)]
    pub open_boundaries: Vec<Vec<[f64; 2]>>,
    #[serde(default)]
    pub refinements: Vec<RefinementConfig>,
    #[serde(default)]
    pub constraints: Vec<ConstraintConfig>,
    #[serde(default)]
    pub formats: Vec<String>,
}

fn load_config(path: &Path) -> Result<GenerateConfig, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read config '{}': {e}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let parsed = match ext.as_str() {
        "json" => serde_json::from_str::<GenerateConfig>(&text).map_err(|e| e.to_string()),
        "toml" => toml::from_str::<GenerateConfig>(&text).map_err(|e| e.to_string()),
        _ => match toml::from_str::<GenerateConfig>(&text) {
            Ok(cfg) => Ok(cfg),
            Err(toml_err) => serde_json::from_str::<GenerateConfig>(&text)
                .map_err(|json_err| format!("TOML error: {toml_err}; JSON error: {json_err}")),
        },
    };
    parsed.map_err(|e| format!("failed to parse config '{}': {e}", path.display()))
}

fn points(flat: &[[f64; 2]], what: &str) -> Result<Vec<Point>, String> {
    if flat.len() < 3 {
        return Err(format!("{what} ring needs at least 3 points"));
    }
    if flat.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
        return Err(format!("{what} ring contains non-finite coordinates"));
    }
    Ok(flat.iter().map(|p| Point::new(p[0], p[1])).collect())
}

fn build_domain(config: &GenerateConfig) -> Result<MultiPolygon, String> {
    if config.polygons.is_empty() {
        return Err("config must define at least one [[polygons]] entry".into());
    }
    let mut polygons = Vec::with_capacity(config.polygons.len());
    for (i, poly) in config.polygons.iter().enumerate() {
        let exterior = points(&poly.exterior, &format!("polygon {i} exterior"))?;
        if ring_area(&exterior) <= 0.0 {
            return Err(format!("polygon {i} exterior has zero area"));
        }
        let mut holes = Vec::with_capacity(poly.holes.len());
        for (j, hole) in poly.holes.iter().enumerate() {
            let ring = points(hole, &format!("polygon {i} hole {j}"))?;
            holes.push(ring);
        }
        polygons.push(Polygon::new(exterior, holes));
    }
    Ok(MultiPolygon::new(polygons))
}

fn build_constraints(config: &GenerateConfig) -> Result<Vec<ConstraintPolyline>, String> {
    config
        .constraints
        .iter()
        .enumerate()
        .map(|(i, item)| {
            if item.points.len() < 2 {
                return Err(format!("constraint {i} needs at least 2 points"));
            }
            if item
                .points
                .iter()
                .any(|p| !p[0].is_finite() || !p[1].is_finite())
            {
                return Err(format!("constraint {i} contains non-finite coordinates"));
            }
            let points = item.points.iter().map(|p| Point::new(p[0], p[1])).collect();
            let tag = item
                .tag
                .clone()
                .unwrap_or_else(|| format!("constraint_{i}"));
            Ok(ConstraintPolyline { points, tag })
        })
        .collect()
}

fn ring_area(ring: &[Point]) -> f64 {
    oceanmesh_core::geometry::ring_signed_area(ring).abs()
}

fn build_open_boundaries(config: &GenerateConfig) -> Result<Vec<Vec<Point>>, String> {
    config
        .open_boundaries
        .iter()
        .enumerate()
        .map(|(i, line)| {
            if line.len() < 2 {
                return Err(format!("open boundary {i} needs at least 2 points"));
            }
            Ok(line.iter().map(|p| Point::new(p[0], p[1])).collect())
        })
        .collect()
}

fn build_refinements(config: &GenerateConfig) -> Result<Vec<RefinementSpec>, String> {
    config
        .refinements
        .iter()
        .enumerate()
        .map(|(i, zone)| {
            if !(zone.h_target.is_finite() && zone.h_target > 0.0) {
                return Err(format!(
                    "refinement {i} h_target must be positive and finite"
                ));
            }
            if !(zone.buffer.is_finite() && zone.buffer >= 0.0) {
                return Err(format!(
                    "refinement {i} buffer must be non-negative and finite"
                ));
            }
            if zone.polygons.is_empty() && zone.polylines.is_empty() {
                return Err(format!("refinement {i} requires polygons or polylines"));
            }
            let mut polygons = Vec::with_capacity(zone.polygons.len());
            for (j, poly) in zone.polygons.iter().enumerate() {
                let exterior = points(
                    &poly.exterior,
                    &format!("refinement {i} polygon {j} exterior"),
                )?;
                let mut holes = Vec::with_capacity(poly.holes.len());
                for (k, hole) in poly.holes.iter().enumerate() {
                    holes.push(points(
                        hole,
                        &format!("refinement {i} polygon {j} hole {k}"),
                    )?);
                }
                polygons.push(Polygon::new(exterior, holes));
            }
            let mut polylines = Vec::with_capacity(zone.polylines.len());
            for (j, line) in zone.polylines.iter().enumerate() {
                if line.len() < 2 {
                    return Err(format!(
                        "refinement {i} polyline {j} needs at least 2 points"
                    ));
                }
                if line.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
                    return Err(format!(
                        "refinement {i} polyline {j} contains non-finite values"
                    ));
                }
                polylines.push(line.iter().map(|p| Point::new(p[0], p[1])).collect());
            }
            Ok(RefinementSpec {
                polygons,
                polylines,
                h_target: zone.h_target,
                buffer: zone.buffer,
            })
        })
        .collect()
}

fn sample_elevation_grid(
    config: &GenerateConfig,
    base: &SizeGrid,
    domain_bbox: oceanmesh_core::geometry::BBox,
) -> Result<Option<SizeGrid>, String> {
    if let Some(value) = config.constant_elevation {
        if config.elevation.is_some() {
            return Err("use either constant_elevation or elevation, not both".into());
        }
        return Ok(Some(base.constant_like(value)));
    }
    let Some(rows) = &config.elevation else {
        return Ok(None);
    };
    let ny = rows.len();
    if ny < 2 {
        return Err("elevation needs at least 2 rows".into());
    }
    let nx = rows[0].len();
    if nx < 2 || rows.iter().any(|r| r.len() != nx) {
        return Err("elevation must be a rectangular grid with at least 2 columns".into());
    }
    let [west, south, east, north] = config.elevation_bounds.unwrap_or([
        domain_bbox.min_x,
        domain_bbox.min_y,
        domain_bbox.max_x,
        domain_bbox.max_y,
    ]);
    if east <= west || north <= south {
        return Err("elevation_bounds must satisfy west < east and south < north".into());
    }
    let finite_values: Vec<f64> = rows
        .iter()
        .flat_map(|r| r.iter().copied())
        .filter(|v| v.is_finite())
        .collect();
    if finite_values.is_empty() {
        return Err("elevation contains no finite values".into());
    }
    let fill = finite_values.iter().sum::<f64>() / finite_values.len() as f64;
    let mut values = Vec::with_capacity(base.len());
    for &y in &base.y {
        let row = ((north - y) / (north - south) * (ny - 1) as f64).clamp(0.0, (ny - 1) as f64);
        let r0 = row.floor() as usize;
        let r1 = (r0 + 1).min(ny - 1);
        let ty = row - r0 as f64;
        for &x in &base.x {
            let col = ((x - west) / (east - west) * (nx - 1) as f64).clamp(0.0, (nx - 1) as f64);
            let c0 = col.floor() as usize;
            let c1 = (c0 + 1).min(nx - 1);
            let tx = col - c0 as f64;
            let v00 = rows[r0][c0];
            let v10 = rows[r0][c1];
            let v01 = rows[r1][c0];
            let v11 = rows[r1][c1];
            let mut sum = 0.0;
            let mut weight = 0.0;
            for (v, w) in [
                (v00, (1.0 - tx) * (1.0 - ty)),
                (v10, tx * (1.0 - ty)),
                (v01, (1.0 - tx) * ty),
                (v11, tx * ty),
            ] {
                if v.is_finite() {
                    sum += v * w;
                    weight += w;
                }
            }
            values.push(if weight > 0.0 { sum / weight } else { fill });
        }
    }
    Ok(Some(SizeGrid {
        x: base.x.clone(),
        y: base.y.clone(),
        values,
    }))
}

fn build_size_grid(
    config: &GenerateConfig,
    domain: &MultiPolygon,
    bbox: oceanmesh_core::geometry::BBox,
    refinements: &[RefinementSpec],
) -> Result<(SizeGrid, Option<SizeGrid>), String> {
    if !(config.h0.is_finite() && config.h0 > 0.0) {
        return Err("h0 must be positive and finite".into());
    }
    if let Some(max_el) = config.max_el {
        if !max_el.is_finite() || max_el < config.h0 {
            return Err("max_el must be finite and >= h0".into());
        }
    }
    let grade = config.grade.unwrap_or(0.20);
    if !(grade.is_finite() && grade >= 0.0) {
        return Err("grade must be finite and non-negative".into());
    }
    let base = SizeGrid::from_bounds(bbox.min_x, bbox.min_y, bbox.max_x, bbox.max_y, config.h0)
        .map_err(|e| e.to_string())?;
    let elevation = sample_elevation_grid(config, &base, bbox)?;
    let needs_elevation = config.wl.is_some() || config.slp.is_some() || config.dt.is_some();
    if needs_elevation && elevation.is_none() {
        return Err("wl/slp/dt sizing requires constant_elevation or elevation".into());
    }
    let index = DomainIndex::new(domain.clone());
    let mut components: Vec<SizeGrid> = Vec::new();
    if let Some(dis) = config.dis {
        components.push(
            shoreline_distance_size(&base, &index, config.h0, dis, config.max_el)
                .map_err(|e| e.to_string())?,
        );
    }
    if let Some(wl) = config.wl {
        components.push(
            wavelength_size(&base, elevation.as_ref().unwrap(), wl, config.period)
                .map_err(|e| e.to_string())?,
        );
    }
    if let Some(slp) = config.slp {
        components.push(
            slope_size(
                &base,
                elevation.as_ref().unwrap(),
                slp,
                config.slope_smooth.unwrap_or(2),
            )
            .map_err(|e| e.to_string())?,
        );
    }
    if let Some(fs) = config.fs {
        components
            .push(feature_size(&base, &index, config.h0, fs, grade).map_err(|e| e.to_string())?);
    }
    let fill = config.max_el.unwrap_or(config.h0);
    let mut grid = if components.is_empty() {
        let mut constant = base.clone();
        constant.sanitize(config.h0);
        constant
    } else {
        let refs: Vec<&SizeGrid> = components.iter().collect();
        let mut combined = combine_min(&refs).map_err(|e| e.to_string())?;
        combined.sanitize(fill);
        combined
    };
    let (_, grid_max, _) = grid.stats();
    let upper = config.max_el.unwrap_or(grid_max.max(config.h0));
    grid.clamp_bounds(config.h0, upper);
    if !refinements.is_empty() {
        let mut effective_min = config.h0;
        let mut refine_grids = Vec::with_capacity(refinements.len());
        for refinement in refinements {
            refine_grids.push(
                refinement_zone_size(
                    &base,
                    &grid,
                    &refinement.polygons,
                    &refinement.polylines,
                    refinement.h_target,
                    refinement.buffer,
                )
                .map_err(|e| e.to_string())?,
            );
            effective_min = effective_min.min(refinement.h_target);
        }
        let mut refine = refine_grids[0].clone();
        for rgrid in &refine_grids[1..] {
            refine = refine.min_with(rgrid).map_err(|e| e.to_string())?;
        }
        grid = grid.min_with(&refine).map_err(|e| e.to_string())?;
        grid.clamp_bounds(effective_min, upper);
    }
    let limit = (grid.len().saturating_mul(40)).max(100_000);
    grid.limit_gradient(grade, limit)
        .map_err(|e| e.to_string())?;
    if let Some(dt) = config.dt {
        grid.limit_cfl(
            elevation.as_ref().unwrap(),
            dt,
            config.min_cr.unwrap_or(0.0),
            config.max_cr.unwrap_or(0.5),
        )
        .map_err(|e| e.to_string())?;
    }
    Ok((grid, elevation))
}

fn format_target(
    format: &str,
    name: &str,
    out_dir: &Path,
) -> Result<(MeshFormat, PathBuf), String> {
    let (fmt, filename) = match format.to_ascii_lowercase().trim_start_matches('.') {
        "fort14" | "fort.14" | "14" | "adcirc" => (MeshFormat::Fort14, format!("{name}.fort.14")),
        "gr3" | "schism" => (MeshFormat::Gr3, format!("{name}.gr3")),
        "2dm" | "sms" => (MeshFormat::TwoDm, format!("{name}.2dm")),
        "msh" | "gmsh" => (MeshFormat::Gmsh, format!("{name}.msh")),
        "swan" | "bnd" | "swan_bnd" => (MeshFormat::Swan, format!("{name}_open.swan")),
        "fvcom" => (MeshFormat::Fvcom, name.to_string()),
        "mike21" | "mike" | "mesh" => (MeshFormat::Mike21, format!("{name}.mesh")),
        "triangle" | "tri" => (MeshFormat::Triangle, name.to_string()),
        "ww3obc" | "ww3-obc" | "ww3_obc" | "obc" => (MeshFormat::Ww3Obc, format!("{name}.obc")),
        other => return Err(format!("unknown output format '{other}'")),
    };
    Ok((fmt, out_dir.join(filename)))
}

pub fn run_generate(config_path: &Path, out_dir: &Path) -> Result<String, String> {
    let config = load_config(config_path)?;
    let domain = build_domain(&config)?;
    let open_boundaries = build_open_boundaries(&config)?;
    let bbox = domain
        .bbox()
        .ok_or_else(|| "domain has no bounding box".to_string())?;
    let refinements = build_refinements(&config)?;
    let constraints = build_constraints(&config)?;
    let (size_grid, elevation) = build_size_grid(&config, &domain, bbox, &refinements)?;
    let name = config.name.clone().unwrap_or_else(|| "mesh".to_string());
    let params = MeshGenParams {
        max_iter: config.max_iter.unwrap_or(50),
        seed: config.seed.unwrap_or(20_191_201),
        max_points: config.max_points.unwrap_or(1_500_000),
        cleanup: config.cleanup.unwrap_or(true),
        title: config
            .title
            .clone()
            .unwrap_or_else(|| "oceanmesh-rs CLI mesh".to_string()),
        ..MeshGenParams::default()
    };
    let mut mesh = generate_mesh_with_constraints(
        &domain,
        &open_boundaries,
        &constraints,
        &size_grid,
        &params,
    )
    .map_err(|e| e.to_string())?;
    if let Some(elev) = &elevation {
        mesh.interpolate_bathymetry(elev, 0.0);
    }
    let report = mesh.validate();
    if !report.is_valid() {
        return Err(format!(
            "generated mesh failed topology validation: {}",
            report.errors.join("; ")
        ));
    }
    fs::create_dir_all(out_dir).map_err(|e| {
        format!(
            "failed to create output directory '{}': {e}",
            out_dir.display()
        )
    })?;
    let formats: Vec<String> = if config.formats.is_empty() {
        vec!["fort14".into(), "gr3".into()]
    } else {
        config.formats.clone()
    };
    let mut written = Vec::new();
    for format in &formats {
        let (fmt, path) = format_target(format, &name, out_dir)?;
        write_mesh(&path, fmt, &mesh).map_err(|e| e.to_string())?;
        written.push(path.display().to_string());
    }
    let quality = mesh.quality(None);
    Ok(format!(
        "generated {} nodes / {} elements | min_angle={:.2} deg median_min_angle={:.2} deg mean_quality={:.3} | outputs: {}",
        mesh.n_nodes(),
        mesh.n_elements(),
        quality.min_angle_deg,
        quality.median_min_angle_deg,
        quality.mean_quality,
        written.join(", ")
    ))
}
