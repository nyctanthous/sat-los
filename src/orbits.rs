use std::sync::Arc;

use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;

use rustc_hash::FxHashMap;
use satkit::{frametransform, Duration};
use satkit::sgp4::{SGP4Error, sgp4};
use satkit::{ITRFCoord, Instant, TLE};

use crate::visibility_algorithm::{compute_all_pairwise_matrix, compute_distance_projection};
use serde::Serialize;

#[derive(Serialize)]
pub struct SatelliteSnapshot {
    itrf_coord_xyz: [f32; 3],
    line_of_sight_km: FxHashMap<Arc<String>, f32>,
}

pub fn propagate_tles_to_itrf(
    tles: &mut [TLE],
    time_steps: &[Instant],
    show_progress: bool,
) -> FxHashMap<Arc<String>, Vec<ITRFCoord>> {
    let total = tles.len() * time_steps.len();
    let sgp_progress = if show_progress {
        let pb = Arc::new(ProgressBar::new(total as u64));
        pb.set_style(
            ProgressStyle::with_template(
                "[{elapsed_precise}] {wide_bar:.cyan/blue} {pos}/{len} ({eta})",
            )
            .unwrap()
            .progress_chars("##-"),
        );
        pb.enable_steady_tick(std::time::Duration::from_micros(1));
        Some(pb)
    } else {
        None
    };

    let result: FxHashMap<Arc<String>, Vec<ITRFCoord>> = tles
        .par_iter_mut()
        .map(|tle| {
            let (p_teme, _, errors) = sgp4(tle, time_steps);
            let coords = p_teme
                .column_iter()
                .zip(&errors)
                .enumerate()
                .map(|(i, (col, err))| {
                    if col.iter().any(|x| !x.is_finite()) || *err != SGP4Error::SGP4Success {
                        panic!(
                            "SGP4 error at time {} for {}: {:?}",
                            time_steps[i], tle.name, err
                        );
                    }
                    let itrf = frametransform::qteme2itrf(&time_steps[i]) * col;
                    if let Some(ref pb) = sgp_progress {
                        pb.inc(1);
                    }
                    ITRFCoord::from_slice(itrf.as_slice()).expect("Failed to convert to ITRFCoord")
                })
                .collect();
            (Arc::new(tle.name.clone()), coords)
        })
        .collect();

    if let Some(pb) = sgp_progress {
        pb.finish_with_message("Done computing ITRF coordinates.");
    }
    result
}

/// Generate a sequence of simulation timestamps from `base_time`, spaced by `increment_us`,
/// spanning `duration_s` seconds total.
pub fn generate_time_steps(base_time: Instant, increment_us: i64, duration_s: u64) -> Vec<Instant> {
    let total_steps = (duration_s * 1_000_000) / (increment_us as u64);
    (0..total_steps)
        .map(|step| base_time + Duration::from_microseconds(step as i64 * increment_us))
        .collect()
}

/// Compute a visibility snapshot between all satellites, excluding pairs blocked by Earth.
/// The result is a mapping from satellite name to its coordinates and visible neighbors.
pub fn build_snapshot_with_neighbors(
    coords: &[(Arc<String>, ITRFCoord)],
) -> FxHashMap<Arc<String>, SatelliteSnapshot> {
    let n = coords.len();
    if n == 0 {
        return FxHashMap::default();
    }

    // Extract coordinates once for pairwise computation
    let coord_vec: Vec<ITRFCoord> = coords.iter().map(|(_, c)| *c).collect();
    
    // Compute pairwise distances using the optimized function
    let pairwise = compute_all_pairwise_matrix(&coord_vec);

    (0..n)
        .into_par_iter()
        .map(|i| {
                let (name, coord) = &coords[i];
                
                // Build line-of-sight map for this satellite
                let line_of_sight_km: FxHashMap<Arc<String>, f32> = (0..n)
                    .filter_map(|j| {
                        if i != j {
                            pairwise[i][j].map(|dist| (coords[j].0.clone(), (dist as f32) / 1000.0))
                        } else {
                            None
                        }
                    })
                    .collect();

                (
                    name.clone(),
                    SatelliteSnapshot {
                        itrf_coord_xyz: [coord.itrf.x as f32, coord.itrf.y as f32, coord.itrf.z as f32],
                        line_of_sight_km: line_of_sight_km
                    },
                )
            })
        .collect()
}