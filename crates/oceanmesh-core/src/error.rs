use thiserror::Error;

/// Errors produced by oceanmesh-core.
#[derive(Debug, Error)]
pub enum MeshError {
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("geometry error: {0}")]
    Geometry(String),
    #[error("meshing failed: {0}")]
    Meshing(String),
    #[error("topology error: {0}")]
    Topology(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("parse error: {0}")]
    Parse(String),
    #[error("gradient limiter did not converge after {0} iterations")]
    GradientNotConverged(usize),
}

pub type Result<T> = std::result::Result<T, MeshError>;
