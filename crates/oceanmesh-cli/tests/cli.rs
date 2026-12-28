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

#[test]
fn convert_and_generate_new_ascii_model_formats() {
    let root = test_dir("new_formats");
    let config = root.join("config.toml");
    let custom = TOML_CONFIG.replace(
        "formats = [\"fort14\", \"gr3\", \"2dm\", \"swan\"]",
        "formats = [\"fort14\", \"mesh\", \"triangle\", \"fvcom\", \"ww3obc\"]",
    );
    fs::write(&config, custom).unwrap();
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
    for name in [
        "annulus.fort.14",
        "annulus.mesh",
        "annulus.node",
        "annulus.ele",
        "annulus_grd.dat",
        "annulus_dep.dat",
        "annulus_obc.dat",
        "annulus.obc",
    ] {
        assert!(out.join(name).exists(), "missing {name}");
    }
    let base_mesh = read_mesh(&out.join("annulus.fort.14"), Some(MeshFormat::Fort14)).unwrap();

    let mike = read_mesh(&out.join("annulus.mesh"), None).unwrap();
    assert_eq!(mike.nodes, base_mesh.nodes);
    assert_eq!(mike.elements, base_mesh.elements);
    assert!(mike.validate().is_valid());
    let mike_text = fs::read_to_string(out.join("annulus.mesh")).unwrap();
    assert!(mike_text.starts_with("100079 1000 "));

    let tri = read_mesh(&out.join("annulus.node"), None).unwrap();
    assert_eq!(tri.nodes, base_mesh.nodes);
    assert_eq!(tri.elements, base_mesh.elements);
    assert!(tri.validate().is_valid());

    let fvcom = read_mesh(&out.join("annulus_grd.dat"), None).unwrap();
    assert_eq!(fvcom.nodes, base_mesh.nodes);
    assert_eq!(fvcom.elements, base_mesh.elements);
    assert!(fvcom.validate().is_valid());
    let dep_text = fs::read_to_string(out.join("annulus_dep.dat")).unwrap();
    let dep_depth: f64 = dep_text
        .lines()
        .nth(1)
        .unwrap()
        .split_whitespace()
        .nth(2)
        .unwrap()
        .parse()
        .unwrap();
    assert!((dep_depth + base_mesh.z[0]).abs() < 1e-9);

    let obc = fs::read_to_string(out.join("annulus.obc")).unwrap();
    assert!(obc.starts_with("$WAVEWATCH III"));
    assert!(obc.lines().count() > 1);

    // Convert from fort.14 to the new ASCII formats using --to.
    let converted_mesh = root.join("converted.mesh");
    let convert_mesh = run(&[
        "convert",
        out.join("annulus.fort.14").to_str().unwrap(),
        converted_mesh.to_str().unwrap(),
    ]);
    assert!(convert_mesh.status.success());

    let tri_prefix = root.join("converted_tri");
    let convert_tri = run(&[
        "convert",
        out.join("annulus.fort.14").to_str().unwrap(),
        tri_prefix.to_str().unwrap(),
        "--to",
        "triangle",
    ]);
    assert!(convert_tri.status.success());
    assert!(root.join("converted_tri.node").exists());
    assert!(root.join("converted_tri.ele").exists());

    let fvcom_prefix = root.join("converted_fvcom");
    let convert_fvcom = run(&[
        "convert",
        out.join("annulus.fort.14").to_str().unwrap(),
        fvcom_prefix.to_str().unwrap(),
        "--to",
        "fvcom",
    ]);
    assert!(convert_fvcom.status.success());
    assert!(root.join("converted_fvcom_grd.dat").exists());
    assert!(root.join("converted_fvcom_dep.dat").exists());
    assert!(root.join("converted_fvcom_obc.dat").exists());

    let obc_out = root.join("converted.obc");
    let convert_obc = run(&[
        "convert",
        out.join("annulus.fort.14").to_str().unwrap(),
        obc_out.to_str().unwrap(),
    ]);
    assert!(convert_obc.status.success());
    assert!(fs::read_to_string(&obc_out)
        .unwrap()
        .starts_with("$WAVEWATCH III"));

    let _ = fs::remove_dir_all(&root);
}

const FEATURE_TOML_CONFIG: &str = r#"
name = "features"
title = "CLI refinement and constraint regression"
h0 = 800.0
max_el = 2000.0
grade = 0.2
seed = 3
max_iter = 8
max_points = 60000
constant_elevation = -40.0
formats = ["fort14", "gr3"]
open_boundaries = [ [ [0.0, 0.0], [10000.0, 0.0] ] ]

[[polygons]]
exterior = [ [0.0, 0.0], [10000.0, 0.0], [10000.0, 8000.0], [0.0, 8000.0] ]
holes = []

[[refinements]]
h_target = 220.0
buffer = 400.0
polylines = [ [ [3000.0, 1000.0], [3000.0, 7000.0] ] ]

[[refinements]]
h_target = 180.0
buffer = 300.0
polygons = [ { exterior = [ [6000.0, 3000.0], [8000.0, 3000.0], [8000.0, 5000.0], [6000.0, 5000.0] ], holes = [] } ]

[[constraints]]
tag = "breakwater"
points = [ [1500.0, 6500.0], [4500.0, 6500.0] ]
"#;

#[test]
fn generate_supports_refinement_zones_and_constraint_polylines() {
    let root = test_dir("generate_features");
    let config = root.join("features.toml");
    fs::write(&config, FEATURE_TOML_CONFIG).unwrap();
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
        assert!(out.join("features.fort.14").exists());
        assert!(out.join("features.gr3").exists());
    }
    let out_a = root.join("out_a");
    let out_b = root.join("out_b");
    assert_eq!(
        fs::read(out_a.join("features.fort.14")).unwrap(),
        fs::read(out_b.join("features.fort.14")).unwrap()
    );
    let mesh = read_mesh(&out_a.join("features.fort.14"), Some(MeshFormat::Fort14)).unwrap();
    let report = mesh.validate();
    assert!(report.is_valid(), "{:?}", report.errors);
    assert!(mesh.n_elements() > 50);
    // The breakwater must appear as a connected chain of mesh edges along y=6500.
    let on_line: Vec<u32> = (0..mesh.nodes.len())
        .filter(|&i| (mesh.nodes[i].y - 6500.0).abs() < 1e-6)
        .map(|i| i as u32)
        .collect();
    assert!(on_line.len() >= 4, "breakwater nodes: {on_line:?}");
    let line_edges = mesh
        .elements
        .iter()
        .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
        .filter(|&(a, b)| {
            (mesh.nodes[a as usize].y - 6500.0).abs() < 1e-6
                && (mesh.nodes[b as usize].y - 6500.0).abs() < 1e-6
        })
        .count();
    assert!(
        line_edges >= 3,
        "expected breakwater edge chain, got {line_edges}"
    );
    let q = mesh.quality(None);
    assert!(q.min_angle_deg > 8.0, "min angle {}", q.min_angle_deg);
    let _ = fs::remove_dir_all(&root);
}

const V03_FEATURES_TOML: &str = r#"
name = "v03"
title = "CLI v0.3 nested sizing and named boundaries"
h0 = 800.0
max_el = 2000.0
grade = 0.2
seed = 11
max_iter = 8
max_points = 60000
nested = true
fv_optimize = true
fv_iterations = 3
formats = ["fort14", "gr3", "msh", "mesh"]

open_boundaries = [
  { points = [[0.0, 0.0], [10000.0, 0.0]], label = "south_inlet" },
  { points = [[10000.0, 0.0], [10000.0, 8000.0]], label = "east_open" }
]

[[polygons]]
exterior = [[0.0, 0.0], [10000.0, 0.0], [10000.0, 8000.0], [0.0, 8000.0]]
holes = []

[[refinements]]
h_target = 300.0
buffer = 400.0
polygons = [{ exterior = [[6000.0, 3000.0], [8500.0, 3000.0], [8500.0, 5500.0], [6000.0, 5500.0]], holes = [] }]

[[constraints]]
tag = "breakwater"
points = [[1500.0, 6500.0], [4500.0, 6500.0]]
"#;

#[test]
fn generate_supports_v03_nested_named_boundaries_and_fv() {
    let root = test_dir("generate_v03");
    let config = root.join("v03.toml");
    fs::write(&config, V03_FEATURES_TOML).unwrap();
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
        assert!(stdout.contains("nested=true"), "{stdout}");
        assert!(stdout.contains("obtuse_count="), "{stdout}");
        assert!(stdout.contains("obtuse_fraction="), "{stdout}");
        assert!(stdout.contains("severely_obtuse_count="), "{stdout}");
        assert!(stdout.contains("severely_obtuse_fraction="), "{stdout}");
        assert!(stdout.contains("rx0="), "{stdout}");
        assert!(stdout.contains("cfl_dt="), "{stdout}");
        for name in ["v03.fort.14", "v03.gr3", "v03.msh", "v03.mesh"] {
            assert!(out.join(name).exists(), "missing {name}");
        }
    }
    let out_a = root.join("out_a");
    let out_b = root.join("out_b");
    for name in ["v03.fort.14", "v03.gr3", "v03.msh", "v03.mesh"] {
        assert_eq!(
            fs::read(out_a.join(name)).unwrap(),
            fs::read(out_b.join(name)).unwrap(),
            "non-deterministic output {name}"
        );
    }
    for (file, fmt) in [
        ("v03.fort.14", MeshFormat::Fort14),
        ("v03.gr3", MeshFormat::Gr3),
        ("v03.msh", MeshFormat::Gmsh),
        ("v03.mesh", MeshFormat::Mike21),
    ] {
        let mesh = read_mesh(&out_a.join(file), Some(fmt)).unwrap();
        let report = mesh.validate();
        assert!(report.is_valid(), "{file}: {:?}", report.errors);
        let labels: Vec<&str> = mesh
            .nodestrings
            .iter()
            .filter_map(|ns| ns.label.as_deref())
            .collect();
        if fmt != MeshFormat::Mike21 {
            assert!(labels.contains(&"south_inlet"), "{file}: {labels:?}");
            assert!(labels.contains(&"east_open"), "{file}: {labels:?}");
        } else {
            assert!(mesh
                .nodestrings
                .iter()
                .any(|ns| ns.tag == oceanmesh_core::mesh::BoundaryTag::Open));
        }
    }
    let fort14 = read_mesh(&out_a.join("v03.fort.14"), Some(MeshFormat::Fort14)).unwrap();
    let on_breakwater: Vec<u32> = (0..fort14.nodes.len())
        .filter(|&i| (fort14.nodes[i].y - 6500.0).abs() < 1e-6)
        .map(|i| i as u32)
        .collect();
    assert!(
        on_breakwater.len() >= 4,
        "breakwater nodes: {on_breakwater:?}"
    );
    let _ = fs::remove_dir_all(&root);
}
