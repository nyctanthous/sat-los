// Parallelism and multithreading
use crossbeam_channel::bounded;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use satlos::orbits::{build_snapshot_with_neighbors, propagate_tles_to_itrf};
use std::sync::Arc;
use std::thread;

// Progress UI
use indicatif::{ProgressBar, ProgressStyle};

// Time and simulation
use satkit::Instant;
use std::time::Duration as StdDuration;

// Satellite propagation
use satkit::TLE;

use satlos::file_ops::{load_tles_from_file, write_visibility_to_json};
use satlos::orbits::{SatelliteSnapshot, generate_time_steps};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Update the data files (download those that are missing; refresh those that are out of date)
    // This will always download the most-recent space weather data and Earth Orientation Parameters
    // Other data files will be skipped if they are already present
    let _ = satkit::utils::update_datafiles(None, false);

    let base_time = Instant::from_datetime(2025, 8, 1, 11, 0, 0.0);
    let increment_us = 300_000_000; // 1 minute
    let duration_s = 24 * 60 * 60; // 1 day

    let telesat = load_tles_from_file("tle_data/telesat.txt");
    let spacex = load_tles_from_file("tle_data/starlink.txt");
    let mut tles: Vec<TLE> = telesat.into_iter().chain(spacex).collect();
    println!("Loaded {} TLEs", tles.len());

    let time_steps = generate_time_steps(base_time, increment_us, duration_s);

    // Toggle progress bar here
    let tle_positions = propagate_tles_to_itrf(&mut tles, &time_steps, true);

    let (tx, rx) = bounded::<(Instant, FxHashMap<Arc<String>, SatelliteSnapshot>)>(2);
    let writer_handle = thread::spawn(move || {
        for (time, snapshot) in rx.iter() {
            if let Err(e) = write_visibility_to_json(&time, &snapshot, "results") {
                eprintln!("Failed to write JSON for {}: {}", time, e);
            }
        }
    });

    let vis_progress = Arc::new(ProgressBar::new(time_steps.len() as u64));
    vis_progress.set_style(
        ProgressStyle::with_template(
            "[{elapsed_precise}] {wide_bar:.cyan/blue} {pos}/{len} ({eta})",
        )?
        .progress_chars("##-"),
    );
    vis_progress.enable_steady_tick(StdDuration::from_millis(100));

    for (i, time) in time_steps.iter().enumerate() {
        let coords: Vec<_> = tle_positions
            .par_iter()
            .map(|(name, coord_list)| (name.clone(), coord_list[i]))
            .collect();

        let visibility = build_snapshot_with_neighbors(&coords);

        //tx.send((*time, visibility))
        //    .expect("Failed to send snapshot to writer thread");
        vis_progress.inc(1);
    }
    vis_progress.finish_with_message("Done computing pairwise visibility");

    drop(tx);
    writer_handle.join().expect("Writer thread panicked");

    Ok(())
}
