mod generate;

use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

use clap::{Parser, Subcommand};
use oceanmesh_core::io::MeshFormat;
use oceanmesh_core::{read_mesh, write_mesh, MeshError};

#[derive(Parser, Debug)]
#[command(
    name = "oceanmesh",
    version,
    about = "Standalone utility for oceanmesh-rs meshes (generate, info, validate, convert)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Generate a mesh from a TOML or JSON config file.
    Generate {
        /// TOML or JSON configuration file.
        config: PathBuf,
        /// Directory for generated mesh files.
        #[arg(long, default_value = ".")]
        out_dir: PathBuf,
    },
    /// Print mesh dimensions, quality diagnostics, and boundary tags.
    Info {
        /// Mesh file (fort.14, .gr3, .2dm, .msh).
        mesh: PathBuf,
        /// Explicit input format (fort14, gr3, 2dm, msh). Inferred when omitted.
        #[arg(long)]
        from: Option<String>,
    },
    /// Validate orientation, manifold topology, and watertight boundaries.
    Validate {
        mesh: PathBuf,
        #[arg(long)]
        from: Option<String>,
    },
    /// Convert a mesh between supported formats.
    ///
    /// FVCOM (--to fvcom) and Triangle (--to triangle) treat OUTPUT as a file
    /// prefix; other formats use OUTPUT as the output file path.
    Convert {
        input: PathBuf,
        output: PathBuf,
        #[arg(long)]
        from: Option<String>,
        #[arg(long)]
        to: Option<String>,
    },
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(1)
        }
    }
}

fn parse_format(value: Option<&str>) -> Result<Option<MeshFormat>, MeshError> {
    match value {
        Some(v) => MeshFormat::from_str(v).map(Some),
        None => Ok(None),
    }
}

fn run() -> Result<ExitCode, MeshError> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Generate { config, out_dir } => {
            let summary =
                generate::run_generate(&config, &out_dir).map_err(MeshError::InvalidInput)?;
            println!("{summary}");
            Ok(ExitCode::SUCCESS)
        }
        Commands::Info { mesh, from } => {
            let fmt = parse_format(from.as_deref())?;
            let m = read_mesh(&mesh, fmt)?;
            let q = m.quality(None);
            println!("title: {}", m.title);
            println!("nodes: {}", m.n_nodes());
            println!("elements: {}", m.n_elements());
            println!(
                "nodestrings: {} (open {}, land {})",
                m.nodestrings.len(),
                m.nodestrings
                    .iter()
                    .filter(|ns| ns.tag == oceanmesh_core::BoundaryTag::Open)
                    .count(),
                m.nodestrings
                    .iter()
                    .filter(|ns| ns.tag == oceanmesh_core::BoundaryTag::Land)
                    .count()
            );
            println!("total_area_m2: {:.6}", q.total_area);
            println!("min_angle_deg: {:.4}", q.min_angle_deg);
            println!("median_min_angle_deg: {:.4}", q.median_min_angle_deg);
            println!("mean_quality: {:.4}", q.mean_quality);
            println!("min_quality: {:.4}", q.min_quality);
            println!("max_aspect_ratio: {:.4}", q.max_aspect_ratio);
            println!("obtuse_count: {}", q.obtuse_count);
            println!("obtuse_fraction: {:.6}", q.obtuse_fraction);
            println!("severely_obtuse_count: {}", q.severely_obtuse_count);
            println!(
                "severely_obtuse_fraction: {:.6}",
                q.severely_obtuse_fraction
            );
            println!("rx0: {:.6}", q.rx0);
            println!("cfl_dt_s: {:.6}", q.cfl_dt);
            Ok(ExitCode::SUCCESS)
        }
        Commands::Validate { mesh, from } => {
            let fmt = parse_format(from.as_deref())?;
            let m = read_mesh(&mesh, fmt)?;
            let report = m.validate();
            if report.is_valid() {
                println!(
                    "valid: {} nodes, {} elements, {} boundary edges, {} boundary loops, {} component(s)",
                    m.n_nodes(),
                    m.n_elements(),
                    report.n_boundary_edges,
                    report.n_boundary_loops,
                    report.n_components
                );
                Ok(ExitCode::SUCCESS)
            } else {
                eprintln!("invalid mesh: {} issue(s)", report.errors.len());
                for e in &report.errors {
                    eprintln!("  - {e}");
                }
                Ok(ExitCode::from(1))
            }
        }
        Commands::Convert {
            input,
            output,
            from,
            to,
        } => {
            let from_fmt = parse_format(from.as_deref())?;
            let to_fmt = match to.as_deref() {
                Some(v) => MeshFormat::from_str(v)?,
                None => MeshFormat::infer(&output)?,
            };
            let m = read_mesh(&input, from_fmt)?;
            write_mesh(&output, to_fmt, &m)?;
            println!(
                "wrote {} ({} nodes, {} elements) to {}",
                to_fmt_label(to_fmt),
                m.n_nodes(),
                m.n_elements(),
                output.display()
            );
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn to_fmt_label(fmt: MeshFormat) -> &'static str {
    match fmt {
        MeshFormat::Fort14 => "fort.14",
        MeshFormat::Gr3 => "gr3",
        MeshFormat::TwoDm => "2dm",
        MeshFormat::Gmsh => "msh",
        MeshFormat::Swan => "swan",
        MeshFormat::Fvcom => "fvcom (grd/dep/obc)",
        MeshFormat::Mike21 => "mike21 (.mesh)",
        MeshFormat::Triangle => "triangle (.node/.ele)",
        MeshFormat::Ww3Obc => "ww3obc",
    }
}
