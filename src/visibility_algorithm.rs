use nalgebra::{Matrix3xX, Vector3};
use rayon::prelude::*;
use satkit::consts::EARTH_RADIUS;
use satkit::itrfcoord::ITRFCoord;

const EARTH_RADIUS_SQUARED: f64 = EARTH_RADIUS * EARTH_RADIUS;

#[inline(always)]
pub fn compute_distance_quadratic(a: &ITRFCoord, b: &ITRFCoord) -> Option<f64> {
    let a_vec = a.itrf;
    let d = b.itrf - a_vec;

    let a_dot = d.dot(&d); // |d|^2
    if a_dot == 0.0 {
        return Some(0.0);
    }

    let b_dot = 2.0 * a_vec.dot(&d);
    let c = a_vec.dot(&a_vec) - EARTH_RADIUS_SQUARED;

    // Discriminant of a*t^2 + b*t + c = 0
    let disc = b_dot * b_dot - 4.0 * a_dot * c;
    if disc < 0.0 {
        return Some(a_dot.sqrt());
    }

    let sqrt_disc = disc.sqrt();
    let inv_2a = 0.5 / a_dot;

    // First root
    let t1 = (-b_dot - sqrt_disc) * inv_2a;
    if (0.0..=1.0).contains(&t1) {
        return None;
    }

    // Second root
    let t2 = (-b_dot + sqrt_disc) * inv_2a;
    if (0.0..=1.0).contains(&t2) {
        return None;
    }

    Some(a_dot.sqrt())
}

pub fn compute_distance_projection(a: &ITRFCoord, b: &ITRFCoord) -> Option<f64> {
    let a_vec = &a.itrf;
    let b_vec = &b.itrf;

    let ab = b_vec - a_vec;
    let ab_len_sq = ab.norm_squared();

    if ab_len_sq == 0.0 {
        return Some(0.0);
    }

    let mut t = -a_vec.dot(&ab) / ab_len_sq;
    t = t.clamp(0.0, 1.0);

    // closest point on segment
    let closest = a_vec + ab * t;

    if closest.norm_squared() < EARTH_RADIUS_SQUARED {
        None
    } else {
        Some(ab_len_sq.sqrt()) // Meters
    }
}

pub fn compute_heron(a: &ITRFCoord, b: &ITRFCoord) -> Option<f64> {
    let va = a.itrf;
    let vb = b.itrf;

    let ab = vb - va;
    let ab_len = ab.norm();
    if ab_len == 0.0 {
        return None;
    }

    // Project Earth center (origin) onto AB
    let t = -va.dot(&ab) / ab.norm_squared();
    if !(0.0..=1.0).contains(&t) {
        return Some(ab_len); // Earth isn't between them
    }

    // Now compute triangle OAB area via Heron's formula
    let side_c = ab_len;
    let side_a = va.norm(); // OA
    let side_b = vb.norm(); // OB

    let s = 0.5 * (side_a + side_b + side_c);
    let area2 = s * (s - side_a) * (s - side_b) * (s - side_c);

    if area2 <= 0.0 {
        return Some(side_c);
    }

    let height = (2.0 * area2.sqrt()) / side_c;
    if height > EARTH_RADIUS {
        Some(side_c)
    } else {
        None
    }
}

pub fn compute_all_pairwise_matrix(coords: &[ITRFCoord]) -> Vec<Vec<Option<f64>>> {
    let n = coords.len();
    if n == 0 {
        return vec![];
    }

    (0..n)
        .into_par_iter()
        .map(|i| {
            (0..n)
                .map(|j| {
                    if i == j {
                        None
                    } else {
                        compute_distance_projection(&coords[i], &coords[j])
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect()
}
