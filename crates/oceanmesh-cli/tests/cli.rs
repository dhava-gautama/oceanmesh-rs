use std::fs;
use std::path::PathBuf;
use std::process::Command;

use oceanmesh_core::io::MeshFormat;
use oceanmesh_core::read_mesh;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_oceanmesh")
}

fn test_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("oceanmesh_cli_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

const TOML_CONFIG: &str = r#"
name = "annulus"
title = "CLI annulus regression"
h0 = 600.0
max_el = 2400.0
dis = 0.08
wl = 60.0
grade = 0.2
seed = 7
max_iter = 12
max_points = 80000
constant_elevation = -50.0
formats = ["fort14", "gr3", "2dm", "swan"]
open_boundaries = [ [ [0.0, 0.0], [12000.0, 0.0] ] ]

[[polygons]]
exterior = [ [0.0, 0.0], [12000.0, 0.0], [12000.0, 12000.0], [0.0, 12000.0] ]
holes = [ [ [4000.0, 4000.0], [8000.0, 4000.0], [8000.0, 8000.0], [4000.0, 8000.0] ] ]
"#;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(bin())
        .args(args)
        .output()
        .expect("run oceanmesh binary")
}

#[test]
fn generate_toml_outputs_are_valid_and_deterministic() {
    let root = test_dir("generate_toml");
    let config = root.join("config.toml");
    fs::write(&config, TOML_CONFIG).unwrap();

    for dir_name in ["out_a", "out_b"] {
        let out = root.join(dir_name);
        let output = run(&[
            "generate",
            config.to_str().unwrap(),
            "--out-dir",
            out.to_str().unwrap(),
        ]);
        assert!(
            output.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("generated"), "{stdout}");
        assert!(stdout.contains("min_angle="), "{stdout}");
        for name in [
            "annulus.fort.14",
            "annulus.gr3",
            "annulus.2dm",
            "annulus_open.swan",
        ] {
            assert!(out.join(name).exists(), "missing {name}");
        }
    }

    let out_a = root.join("out_a");
    let out_b = root.join("out_b");
    for name in [
        "annulus.fort.14",
        "annulus.gr3",
        "annulus.2dm",
        "annulus_open.swan",
    ] {
        assert_eq!(
            fs::read(out_a.join(name)).unwrap(),
            fs::read(out_b.join(name)).unwrap(),
            "non-deterministic output {name}"
        );
    }

    let mesh = read_mesh(&out_a.join("annulus.fort.14"), Some(MeshFormat::Fort14)).unwrap();
    let report = mesh.validate();
    assert!(report.is_valid(), "{:?}", report.errors);
    assert!(mesh.n_nodes() > 50);
    assert_eq!(report.n_boundary_loops, 2);
    assert!(mesh.quality(None).min_angle_deg > 10.0);
    assert!(mesh.z.iter().all(|z| (z + 50.0).abs() < 1e-9));
    assert!(mesh
        .nodestrings
        .iter()
        .any(|ns| ns.tag == oceanmesh_core::BoundaryTag::Open));
    assert!(mesh
        .nodestrings
        .iter()
        .any(|ns| ns.tag == oceanmesh_core::BoundaryTag::Land));

    // The gr3 and 2dm round-trips preserve the same mesh.
    for (path, fmt) in [
        (out_a.join("annulus.gr3"), MeshFormat::Gr3),
        (out_a.join("annulus.2dm"), MeshFormat::TwoDm),
    ] {
        let back = read_mesh(&path, Some(fmt)).unwrap();
        assert_eq!(back.nodes, mesh.nodes);
        assert_eq!(back.elements, mesh.elements);
        assert!(back.validate().is_valid());
    }

    let swan = fs::read_to_string(out_a.join("annulus_open.swan")).unwrap();
    assert!(swan.starts_with("! SWAN open-boundary"));
    assert!(swan.lines().count() >= 3);

    let info = run(&["info", out_a.join("annulus.fort.14").to_str().unwrap()]);
    assert!(info.status.success());
    let info_text = String::from_utf8_lossy(&info.stdout);
    assert!(info_text.contains("nodes:"));
    assert!(info_text.contains("min_angle_deg:"));

    let validate = run(&["validate", out_a.join("annulus.gr3").to_str().unwrap()]);
    assert!(validate.status.success());
    assert!(String::from_utf8_lossy(&validate.stdout).contains("valid:"));

    let converted = root.join("converted.2dm");
    let convert = run(&[
        "convert",
        out_a.join("annulus.fort.14").to_str().unwrap(),
        converted.to_str().unwrap(),
    ]);
    assert!(
        convert.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&convert.stderr)
    );
    let back = read_mesh(&converted, None).unwrap();
    assert_eq!(back.nodes, mesh.nodes);
    assert_eq!(back.elements, mesh.elements);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn generate_json_with_elevation_grid_and_mesh_formats() {
    let root = test_dir("generate_json");
    let config = root.join("config.json");
    let json = r#"{
      "name": "strait",
      "h0": 300.0,
      "max_el": 1200.0,
      "dis": 0.05,
      "wl": 50.0,
      "grade": 0.2,
      "seed": 11,
      "max_iter": 10,
      "max_points": 40000,
      "elevation_bounds": [0.0, 0.0, 4000.0, 3000.0],
      "elevation": [
        [-8.0, -9.0, -10.0, -11.0, -12.0],
        [-8.5, -9.5, -10.5, -11.5, -12.5],
        [-9.0, -10.0, -11.0, -12.0, -13.0],
        [-9.5, -10.5, -11.5, -12.5, -13.5],
        [-10.0, -11.0, -12.0, -13.0, -14.0]
      ],
      "formats": ["2dm", "msh"],
      "open_boundaries": [ [[0.0, 0.0], [4000.0, 0.0]], [[4000.0, 3000.0], [0.0, 3000.0]] ],
      "polygons": [
        { "exterior": [[0.0,0.0],[4000.0,0.0],[4000.0,3000.0],[0.0,3000.0]],
          "holes": [ [[1500.0,1200.0],[2500.0,1200.0],[2500.0,1800.0],[1500.0,1800.0]] ] }
      ]
    }"#;
    fs::write(&config, json).unwrap();
    let out = root.join("out");
    let output = run(&[
        "generate",
        config.to_str().unwrap(),
        "--out-dir",
        out.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(out.join("strait.2dm").exists());
    assert!(out.join("strait.msh").exists());
    let mesh = read_mesh(&out.join("strait.2dm"), None).unwrap();
    assert!(mesh.validate().is_valid());
    assert!(mesh.z.iter().all(|z| z.is_finite()));
    assert!(mesh.z.iter().any(|z| *z < -8.5));
    assert!(mesh.z.iter().all(|z| *z > -14.5));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn generate_reports_bad_config_and_missing_files() {
    let root = test_dir("errors");
    let config = root.join("bad.toml");
    fs::write(&config, "h0 = 100.0\n").unwrap();
    let output = run(&[
        "generate",
        config.to_str().unwrap(),
        "--out-dir",
        root.join("out").to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("polygons"), "{stderr}");

    let missing = run(&["validate", root.join("missing.14").to_str().unwrap()]);
    assert!(!missing.status.success());
    let _ = fs::remove_dir_all(&root);
}
