//! Native ocean-model mesh I/O: ADCIRC fort.14, SCHISM .gr3, SMS .2dm,
//! Gmsh 2.2 ASCII, SWAN open-boundary export, FVCOM, MIKE 21, Triangle
//! `.node`/`.ele`, and WAVEWATCH III open-boundary files.

use std::fs;
use std::path::Path;
use std::str::FromStr;

use crate::error::{MeshError, Result};
use crate::mesh::{BoundaryTag, Mesh, Nodestring};

pub mod fort14;
pub mod fvcom;
pub mod gmsh;
pub mod gr3;
pub mod mike21;
pub mod swan;
pub mod triangle;
pub mod twodm;
pub mod ww3;

/// Supported mesh file formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshFormat {
    Fort14,
    Gr3,
    TwoDm,
    Gmsh,
    Swan,
    Fvcom,
    Mike21,
    Triangle,
    Ww3Obc,
}

impl FromStr for MeshFormat {
    type Err = MeshError;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().trim_start_matches('.') {
            "fort14" | "fort.14" | "14" | "adcirc" => Ok(MeshFormat::Fort14),
            "gr3" | "schism" => Ok(MeshFormat::Gr3),
            "2dm" | "sms" => Ok(MeshFormat::TwoDm),
            "msh" | "gmsh" => Ok(MeshFormat::Gmsh),
            "swan" | "bnd" | "swan_bnd" => Ok(MeshFormat::Swan),
            "fvcom" => Ok(MeshFormat::Fvcom),
            "mike21" | "mike" | "mesh" => Ok(MeshFormat::Mike21),
            "triangle" | "tri" | "node" | "ele" => Ok(MeshFormat::Triangle),
            "ww3obc" | "ww3-obc" | "ww3_obc" | "obc" | "ugobc" => Ok(MeshFormat::Ww3Obc),
            other => Err(MeshError::InvalidInput(format!(
                "unknown mesh format '{other}'"
            ))),
        }
    }
}

impl MeshFormat {
    pub fn infer(path: &Path) -> Result<Self> {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if name.contains("fort.14") || name.ends_with(".14") {
            return Ok(MeshFormat::Fort14);
        }
        if name.ends_with("_grd.dat") || name.ends_with("_dep.dat") || name.ends_with("_obc.dat") {
            return Ok(MeshFormat::Fvcom);
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "gr3" => Ok(MeshFormat::Gr3),
            "2dm" => Ok(MeshFormat::TwoDm),
            "msh" => Ok(MeshFormat::Gmsh),
            "bnd" | "swan" => Ok(MeshFormat::Swan),
            "mesh" => Ok(MeshFormat::Mike21),
            "node" | "ele" => Ok(MeshFormat::Triangle),
            "obc" => Ok(MeshFormat::Ww3Obc),
            _ => Err(MeshError::InvalidInput(format!(
                "cannot infer mesh format from path '{}'",
                path.display()
            ))),
        }
    }
}

/// Read a mesh from disk, inferring the format when omitted.
pub fn read_mesh(path: &Path, format: Option<MeshFormat>) -> Result<Mesh> {
    let fmt = match format {
        Some(f) => f,
        None => MeshFormat::infer(path)?,
    };
    match fmt {
        MeshFormat::Fort14 => fort14::read(path),
        MeshFormat::Gr3 => gr3::read(path),
        MeshFormat::TwoDm => twodm::read(path),
        MeshFormat::Gmsh => gmsh::read(path),
        MeshFormat::Swan => Err(MeshError::InvalidInput(
            "SWAN boundary export is write-only".into(),
        )),
        MeshFormat::Fvcom => fvcom::read(path),
        MeshFormat::Mike21 => mike21::read(path),
        MeshFormat::Triangle => triangle::read(path),
        MeshFormat::Ww3Obc => Err(MeshError::InvalidInput(
            "WAVEWATCH III open-boundary export is write-only".into(),
        )),
    }
}

/// Write a mesh to disk in the requested format.
pub fn write_mesh(path: &Path, format: MeshFormat, mesh: &Mesh) -> Result<()> {
    match format {
        MeshFormat::Fort14 => fort14::write(path, mesh),
        MeshFormat::Gr3 => gr3::write(path, mesh),
        MeshFormat::TwoDm => twodm::write(path, mesh),
        MeshFormat::Gmsh => gmsh::write(path, mesh),
        MeshFormat::Swan => swan::write(path, mesh),
        MeshFormat::Fvcom => fvcom::write(path, mesh),
        MeshFormat::Mike21 => mike21::write(path, mesh),
        MeshFormat::Triangle => triangle::write(path, mesh),
        MeshFormat::Ww3Obc => ww3::write(path, mesh),
    }
}

/// Deterministic shortest-round-trip formatting for f64.
pub(crate) fn fmt_f64(v: f64) -> String {
    if v == 0.0 {
        "0".to_string()
    } else {
        format!("{v}")
    }
}

/// Internal elevation (positive up) -> ocean-model depth (positive down).
pub(crate) fn depth_from_elevation(z: f64) -> f64 {
    let d = -z;
    if d == 0.0 {
        0.0
    } else {
        d
    }
}

/// Ocean-model depth (positive down) -> internal elevation (positive up).
pub(crate) fn elevation_from_depth(d: f64) -> f64 {
    let z = -d;
    if z == 0.0 {
        0.0
    } else {
        z
    }
}

/// Format an inline nodestring label marker that survives comments/tokenizers.
pub(crate) fn label_marker(index: usize, label: &str) -> String {
    let clean = label.replace(['\n', '\r'], " ");
    format!("[nodestring {index} label: {clean}]")
}

/// Parse an inline nodestring label marker produced by [`label_marker`].
pub(crate) fn parse_label_marker(line: &str) -> Option<(usize, String)> {
    let start = line.find("[nodestring ")?;
    let rest = &line[start + "[nodestring ".len()..];
    let (idx_txt, after) = rest.split_once(" label: ")?;
    let idx = idx_txt.trim().parse::<usize>().ok()?;
    let end = after.find(']')?;
    Some((idx, after[..end].to_string()))
}

pub(crate) fn attach_nodestring_labels(
    nodestrings: &mut [Nodestring],
    labels: &std::collections::BTreeMap<usize, String>,
) {
    for (i, ns) in nodestrings.iter_mut().enumerate() {
        if let Some(label) = labels.get(&i) {
            ns.label = Some(label.clone());
        }
    }
}

/// Strip a trailing `=`, `!`, or `#` comment from a line.
pub(crate) fn strip_comment(line: &str) -> &str {
    let end = line.find(['=', '!', '#']).unwrap_or(line.len());
    line[..end].trim()
}

/// Strip only `!` or `#` inline comments (preserving `key = value` headers).
pub(crate) fn strip_inline_comment(line: &str) -> &str {
    let end = line.find(['!', '#']).unwrap_or(line.len());
    line[..end].trim()
}

pub(crate) fn parse_i64(token: &str, context: &str) -> Result<i64> {
    token
        .parse::<i64>()
        .map_err(|_| MeshError::Parse(format!("invalid integer '{token}' in {context}")))
}

pub(crate) fn parse_f64(token: &str, context: &str) -> Result<f64> {
    token
        .parse::<f64>()
        .map_err(|_| MeshError::Parse(format!("invalid number '{token}' in {context}")))
}

pub(crate) fn parse_tokens(line: &str, context: &str) -> Result<Vec<i64>> {
    let cleaned = strip_comment(line);
    if cleaned.is_empty() {
        return Ok(Vec::new());
    }
    cleaned
        .split_whitespace()
        .map(|t| parse_i64(t, context))
        .collect()
}

/// Parse a boundary section in either modern nodestring format or the legacy
/// open/land boundary layout. Node ids are 1-based externally.
pub(crate) fn parse_boundary_tokens(tokens: &[i64], n_nodes: usize) -> Result<Vec<Nodestring>> {
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(ns) = try_modern_nodestrings(tokens, n_nodes) {
        return Ok(ns);
    }
    if let Some(ns) = try_legacy_boundaries(tokens, n_nodes) {
        return Ok(ns);
    }
    Err(MeshError::Parse(
        "could not parse boundary nodestrings/boundary sections".into(),
    ))
}

fn try_modern_nodestrings(tokens: &[i64], n_nodes: usize) -> Option<Vec<Nodestring>> {
    let nst = *tokens.first()?;
    if !(0..=10_000_000).contains(&nst) {
        return None;
    }
    let mut pos = 1usize;
    let mut out = Vec::with_capacity(nst as usize);
    for _ in 0..nst {
        let npts = *tokens.get(pos)?;
        if npts <= 0 {
            return None;
        }
        pos += 1;
        let npts_usize = usize::try_from(npts).ok()?;
        if pos.checked_add(npts_usize)? > tokens.len() {
            return None;
        }
        let ids = &tokens[pos..pos + npts_usize];
        let first = *ids.first()?;
        if first == 0 {
            return None;
        }
        let tag = if first < 0 {
            BoundaryTag::Open
        } else {
            BoundaryTag::Land
        };
        let mut nodes = Vec::with_capacity(npts_usize);
        for &raw in ids {
            let id = raw.unsigned_abs() as usize;
            if id == 0 || id > n_nodes {
                return None;
            }
            nodes.push((id - 1) as u32);
        }
        out.push(Nodestring {
            tag,
            nodes,
            label: None,
        });
        pos += npts_usize;
    }
    if pos == tokens.len() {
        Some(out)
    } else {
        None
    }
}

fn try_legacy_boundaries(tokens: &[i64], n_nodes: usize) -> Option<Vec<Nodestring>> {
    let mut pos = 0usize;
    let take = |pos: &mut usize| -> Option<i64> {
        let v = *tokens.get(*pos)?;
        *pos += 1;
        Some(v)
    };
    let nope = take(&mut pos)?;
    let _neta = take(&mut pos)?;
    if nope < 0 {
        return None;
    }
    let mut out = Vec::new();
    for _ in 0..nope {
        let nvdll = take(&mut pos)?;
        if nvdll <= 0 {
            return None;
        }
        let n = usize::try_from(nvdll).ok()?;
        if pos.checked_add(n)? > tokens.len() {
            return None;
        }
        let mut nodes = Vec::with_capacity(n);
        for &raw in &tokens[pos..pos + n] {
            let id = raw.unsigned_abs() as usize;
            if id == 0 || id > n_nodes {
                return None;
            }
            nodes.push((id - 1) as u32);
        }
        pos += n;
        out.push(Nodestring {
            tag: BoundaryTag::Open,
            nodes,
            label: None,
        });
    }
    let nbou = take(&mut pos)?;
    let _nvel = take(&mut pos)?;
    if nbou < 0 {
        return None;
    }
    for _ in 0..nbou {
        let nvell = take(&mut pos)?;
        let ibtype = take(&mut pos)?;
        if nvell <= 0 {
            return None;
        }
        let n = usize::try_from(nvell).ok()?;
        let row_width = match ibtype {
            3 | 13 | 23 => 3usize,
            4 | 24 => 5usize,
            5 | 25 => 8usize,
            94 => 2usize,
            _ => 1usize,
        };
        let mut nodes = Vec::with_capacity(n);
        for _ in 0..n {
            let first = take(&mut pos)?;
            let id = first.unsigned_abs() as usize;
            if id == 0 || id > n_nodes {
                return None;
            }
            nodes.push((id - 1) as u32);
            for _ in 1..row_width {
                take(&mut pos)?;
            }
        }
        if (!out.is_empty() || nbou > 0) && nodes.len() >= 2 {
            out.push(Nodestring {
                tag: BoundaryTag::Land,
                nodes,
                label: None,
            });
        }
    }
    if pos == tokens.len() {
        Some(out)
    } else {
        None
    }
}

pub(crate) fn read_text(path: &Path) -> Result<String> {
    fs::read_to_string(path).map_err(MeshError::Io)
}

pub(crate) fn write_text(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(MeshError::Io)?;
        }
    }
    fs::write(path, content).map_err(MeshError::Io)
}

pub(crate) fn next_nonempty<'a>(lines: &'a [&'a str], start: usize) -> Option<(usize, &'a str)> {
    let mut i = start;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if !trimmed.is_empty() {
            return Some((i, trimmed));
        }
        i += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modern_and_legacy_boundary_parsers_agree() {
        let modern = [2, 3, -1, 2, 3, 3, 4, 5, 6];
        let ns = parse_boundary_tokens(&modern, 6).unwrap();
        assert_eq!(ns.len(), 2);
        assert_eq!(ns[0].tag, BoundaryTag::Open);
        assert_eq!(ns[0].nodes, vec![0, 1, 2]);
        assert_eq!(ns[1].tag, BoundaryTag::Land);

        let legacy = [1, 3, 3, 1, 2, 3, 1, 3, 3, 0, 4, 5, 6];
        let ns = parse_boundary_tokens(&legacy, 6).unwrap();
        assert_eq!(ns.len(), 2);
        assert_eq!(ns[0].tag, BoundaryTag::Open);
        assert_eq!(ns[1].tag, BoundaryTag::Land);
    }
}
