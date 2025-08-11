use criterion::{criterion_group, criterion_main, Criterion, black_box};

use satkit::{ITRFCoord, Instant, TLE};
use satlos::file_ops::load_tles_from_file;
use satlos::orbits::{generate_time_steps, propagate_tles_to_itrf};
use satlos::visibility_algorithm::{compute_all_pairwise_matrix, compute_distance_projection, compute_distance_quadratic, compute_heron};

fn all_pairs_quadratic(coords: Vec<ITRFCoord>) -> Vec<Option<f64>> {
    let mut pairs = Vec::new();
    for i in 0..coords.len() {
        for j in (i + 1)..coords.len() {
            pairs.push((coords[i].clone(), coords[j].clone()));
        }
    }
    let quad_results: Vec<_> = pairs.iter().map(|(a, b)| compute_distance_quadratic(a, b)).collect();
    quad_results
}

fn bench_distance(c: &mut Criterion) {
    let base_time = Instant::from_datetime(2025, 8, 1, 11, 0, 0.0);
    let increment_us = 300_000_000; // 5 minutes
    let duration_s = 300; // 5 minutes

    let mut tles: Vec<TLE> = load_tles_from_file("tle_data/starlink.txt");
    println!("Loaded {} TLEs", tles.len());

    let time_steps = generate_time_steps(base_time, increment_us, duration_s);

    // Toggle progress bar here
    let coords = propagate_tles_to_itrf(&mut tles, &time_steps, true)
        .iter()
        .map(|(_name, coords)| coords[0])
        .collect::<Vec<_>>();

    //let coords = generate_sample_coords();
    let mut pairs = Vec::with_capacity((coords.len() * (coords.len() - 1)) / 2);

    for i in 0..coords.len() {
        for j in (i + 1)..coords.len() {
            pairs.push((&coords[i], &coords[j]));
        }
    }

    // Validate correctness before benchmarking
    let quad_results: Vec<_> = pairs.iter().map(|(a, b)| compute_distance_quadratic(a, b)).collect();
    let proj_results: Vec<_> = pairs.iter().map(|(a, b)| compute_distance_projection(a, b)).collect();

    assert_eq!(quad_results.len(), proj_results.len());
    for (i, (qa, pa)) in quad_results.iter().zip(&proj_results).enumerate() {
        match (qa, pa) {
            (Some(x), Some(y)) => assert!((x - y).abs() < 1e-6, "Mismatch at index {}: {} vs {}", i, x, y),
            (None, None) => (),
            _ => println!("Mismatch at index {}: {:?} vs {:?}", i, qa, pa),
        }
    }

    c.bench_function("compute_all_pairwise_matrix", |b| {
        b.iter(|| {
            black_box(compute_all_pairwise_matrix(&coords));
        })
    });

    c.bench_function("distance_projection", |b| {
        b.iter(|| {
            for (a, b_) in &pairs {
                black_box(compute_distance_projection(a, b_));
            }
        })
    });

    c.bench_function("compute_heron", |b| {
        b.iter(|| {
            for (a, b_) in &pairs {
                black_box(compute_heron(a, b_));
            }
        })
    });
}

criterion_group!(benches, bench_distance);
criterion_main!(benches);
