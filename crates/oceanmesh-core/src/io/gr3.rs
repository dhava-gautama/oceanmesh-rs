//! SCHISM `.gr3` reader and writer using ADCIRC-compatible boundary sections.

use crate::error::Result;
use crate::io::fort14;
use crate::mesh::Mesh;
use std::path::Path;

pub fn read(path: &Path) -> Result<Mesh> {
    fort14::read(path)
}

pub fn parse(text: &str) -> Result<Mesh> {
    fort14::parse(text)
}

pub fn write(path: &Path, mesh: &Mesh) -> Result<()> {
    fort14::write(path, mesh)
}

pub fn format_gr3(mesh: &Mesh) -> Result<String> {
    fort14::format_fort14(mesh)
}
