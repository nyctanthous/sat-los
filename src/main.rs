// Parallelism and multithreading
use rayon::prelude::*;
use crossbeam_channel::bounded;
use std::sync::Arc;
use std::thread;

// I/O and filesystem
use std::fs::{create_dir_all, File};
use std::io::{BufRead, BufReader, BufWriter};
use std::path::Path;

// Serialization
use serde::Serialize;
use serde_json::to_writer_pretty;

// Progress UI
use indicatif::{ProgressBar, ProgressStyle};

// Time and simulation
use std::time::Duration as StdDuration;
use satkit::{Duration, Instant};

// Satellite propagation
use satkit::{frametransform, TLE};
use satkit::sgp4::{sgp4, SGP4Error};
use satkit::itrfcoord::ITRFCoord;

// Standard collections
use std::collections::HashMap;

const EARTH_RADIUS: f64 = 6371.0e3;

/// Load TLEs from a file in 3-line format (name, line1, line2)
fn load_tles_from_file<P: AsRef<Path>>(path: P) -> Vec<(String, TLE)> {
    let file = File::open(path).expect("Failed to open TLE file");
    let reader = BufReader::new(file);
    let lines: Vec<String> = reader.lines().map_while(Result::ok).collect();

    let mut tles = Vec::new();
    let mut i = 0;
    while i + 2 < lines.len() {
        let name = lines[i].trim().to_string();
        let line1 = &lines[i + 1];
        let line2 = &lines[i + 2];
        if let Ok(tle) = TLE::load_3line(&name, line1, line2) {
            tles.push((name, tle));
        }
        i += 3;
    }

    tles
}

/// Compute the ITRF coordinate of a satellite at a given instant.
/// 
/// # Panics
/// Panics if SGP4 fails or returns non-finite values.
fn compute_itrf(tle: &mut TLE, time: Instant) -> ITRFCoord {
    let (p_teme, _, errors) = sgp4(tle, &[time]);

    let p = p_teme.fixed_view::<3, 1>(0, 0);
    if p.iter().any(|x| !x.is_finite()) || errors[0] != SGP4Error::SGP4Success {
        panic!(
            "SGP4 error at time {} for {}: {:?}",
            time, tle.name, errors[0]
        );
    }

    let p_itrf = frametransform::qteme2itrf(&time) * p;
    ITRFCoord::from_slice(p_itrf.as_slice())
        .expect("Failed to convert to ITRFCoord — this should never happen if propagation succeeded")
}

#[derive(Serialize)]
struct SatelliteSnapshot {
    itrf_coord_xyz: [f64; 3],
    line_of_sight_km: HashMap<String, f64>,
}

/// Compute a visibility snapshot between all satellites, excluding pairs blocked by Earth.
/// The result is a mapping from satellite name to its coordinates and visible neighbors.
fn build_snapshot_with_neighbors(coords: &[(String, ITRFCoord)]) -> HashMap<String, SatelliteSnapshot> {
    let chunk_size = 100; // tune as needed

    coords
        .par_chunks(chunk_size)
        .flat_map_iter(|chunk| {
            chunk.iter().map(|(name_a, coord_a)| {
                let a_vec = coord_a.itrf.as_slice();
                let los_map = coords
                    .iter()
                    .filter_map(|(name_b, coord_b)| {
                        if name_a == name_b || is_blocked_by_earth(coord_a, coord_b) {
                            return None;
                        }

                        let dist_km = (coord_a.itrf - coord_b.itrf).norm() / 1000.0;
                        Some((name_b.clone(), dist_km))
                    })
                    .collect::<HashMap<_, _>>();

                let snapshot = SatelliteSnapshot {
                    itrf_coord_xyz: [a_vec[0], a_vec[1], a_vec[2]],
                    line_of_sight_km: los_map,
                };

                (name_a.clone(), snapshot)
            })
        })
        .collect()
}

/// Determines whether the straight-line path between two satellites is obstructed by the Earth.
///
/// This checks whether the segment connecting satellite `a` to satellite `b` intersects
/// the Earth, modeled as a sphere centered at the origin. It uses the standard
/// ray-sphere intersection formula, but restricted to the [0, 1] segment.
///
/// # Arguments
///
/// * `a` - The ITRF coordinate of the first satellite.
/// * `b` - The ITRF coordinate of the second satellite.
///
/// # Returns
///
/// * `true` if the line of sight between `a` and `b` is blocked by Earth.
/// * `false` if the satellites have a clear line of sight.
fn is_blocked_by_earth(a: &ITRFCoord, b: &ITRFCoord) -> bool {
    let a_vec = a.itrf;
    let b_vec = b.itrf;

    // Direction vector from satellite A to B
    let d = b_vec - a_vec;

    // Vector from Earth's center to satellite A
    let f = a_vec;

    // Quadratic coefficients for the line-sphere intersection test:
    // a*t^2 + b*t + c = 0, where t is the parameter along the segment
    let a_dot = d.dot(&d);
    let b_dot = 2.0 * f.dot(&d);
    let c = f.dot(&f) - EARTH_RADIUS * EARTH_RADIUS;

    let discriminant = b_dot * b_dot - 4.0 * a_dot * c;

    if discriminant < 0.0 {
        false
    } else {
        // Solve the quadratic for t values where the segment intersects the sphere
        let sqrt_disc = discriminant.sqrt();
        let t1 = (-b_dot - sqrt_disc) / (2.0 * a_dot);
        let t2 = (-b_dot + sqrt_disc) / (2.0 * a_dot);

        // If either intersection point lies within [0, 1], Earth blocks the path
        (0.0..=1.0).contains(&t1) || (0.0..=1.0).contains(&t2)
    }
}

/// Write visibility JSON for a given timestamp
fn write_visibility_to_json<T: Serialize>(
    timestamp: &Instant,
    visibility: &T,
    output_dir: &str,
) -> std::io::Result<()> {
    create_dir_all(output_dir)?;
    let filename = format!("{}/{}.json", output_dir, timestamp.as_unixtime());
    let file = File::create(&filename)?;
    let writer = BufWriter::new(file);
    to_writer_pretty(writer, visibility)?;
    Ok(())
}

/// Generate a sequence of simulation timestamps from `base_time`, spaced by `increment_us`, 
/// spanning `duration_s` seconds total.
fn generate_time_steps(base_time: Instant, increment_us: i64, duration_s: u64) -> Vec<Instant> {
    let total_steps = (duration_s * 1_000_000) / (increment_us as u64);
    (0..total_steps)
        .map(|step| base_time + Duration::from_microseconds(step as i64 * increment_us))
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let base_time = Instant::from_datetime(2025, 8, 1, 11, 0, 0.0);
    let increment_us = 300_000_000; // 5 minutes
    let duration_s = 24 * 60 * 60; // 1 day

    let telesat = load_tles_from_file("tle_data/telesat.txt");
    let spacex = load_tles_from_file("tle_data/starlink.txt");
    let mut tles: Vec<(String, TLE)> = telesat.into_iter().chain(spacex).collect();
    println!("Loaded {} TLEs", tles.len());

    let time_steps = generate_time_steps(base_time, increment_us, duration_s);
    let outer_pb = Arc::new(ProgressBar::new(time_steps.len() as u64));
    outer_pb.set_style(
        ProgressStyle::with_template("[{elapsed_precise}] {wide_bar:.cyan/blue} {pos}/{len} ({eta})")?
            .progress_chars("##-"),
    );
    outer_pb.enable_steady_tick(StdDuration::from_millis(100));

    let (tx, rx) = bounded::<(Instant, HashMap<String, SatelliteSnapshot>)>(8);
    let writer_handle = thread::spawn(move || {
        for (time, snapshot) in rx.iter() {
            if let Err(e) = write_visibility_to_json(&time, &snapshot, "results") {
                eprintln!("Failed to write JSON for {}: {}", time, e);
            }
        }
    });

    for time in &time_steps {
        let coords: Vec<_> = tles
            .par_iter_mut()
            .map(|(name, tle)| {
                let coord = compute_itrf(tle, *time);
                (name.trim().to_string(), coord)
            })
            .collect();

        let visibility = build_snapshot_with_neighbors(&coords);
        tx.send((*time, visibility)).expect("Failed to send snapshot to writer thread");

        outer_pb.inc(1);
    }

    drop(tx);
    writer_handle.join().expect("Writer thread panicked");
    outer_pb.finish_with_message("Done computing ITRF coordinates.");
    Ok(())
}
