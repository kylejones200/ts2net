//! Embedding-dimension selection from a scalar series.

use ndarray::{s, Array1, Array2};
use rayon::prelude::*;

use crate::distance::{Metric, Tree};

/// Delay-embed `v` into `dim` columns of length `l` with lag `tau`.
fn delay_embed(v: &Array1<f64>, dim: usize, tau: usize, l: usize) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((l, dim));
    for i in 0..dim {
        out.slice_mut(s![.., i])
            .assign(&v.slice(s![i * tau..i * tau + l]));
    }
    out
}

fn require_finite(v: &Array1<f64>) -> Result<(), String> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err("series must be finite; drop or fill missing values first".to_string())
    }
}

/// Euclidean nearest neighbour of every row, as `(distance, index)`.
fn nearest_neighbors(points: &Array2<f64>) -> Vec<(f64, usize)> {
    let tree = Tree::new(points, Metric::Euclidean);
    (0..points.nrows())
        .into_par_iter()
        .map(|i| {
            let near = tree.nearest(&points.row(i).to_vec(), 1, i)[0];
            (tree.expand(near.0), near.1)
        })
        .collect()
}

/// Separations below this fraction of the standard deviation are rounding error.
const SAME: f64 = 1e-12;

/// Nearest neighbour of every row in the maximum norm that is farther away than
/// `same`, as `(distance, index)`. None where every other row coincides.
fn nearest_distinct(points: &Array2<f64>, same: f64) -> Vec<Option<(f64, usize)>> {
    let tree = Tree::new(points, Metric::Chebyshev);
    let others = points.nrows() - 1;
    (0..points.nrows())
        .into_par_iter()
        .map(|i| {
            let row = points.row(i).to_vec();
            let mut k = 1;
            loop {
                let near = tree.nearest(&row, k, i);
                if let Some(hit) = near.iter().find(|hit| tree.expand(hit.0) > same) {
                    return Some((tree.expand(hit.0), hit.1));
                }
                if k >= others {
                    return None;
                }
                k = (8 * k).min(others);
            }
        })
        .collect()
}

/// False-nearest-neighbour fraction for embedding dimensions `1..m_max`.
///
/// Kennel, Brown & Abarbanel (1992). With `d` the distance to the nearest
/// neighbour and `a` the separation the next coordinate adds, the neighbour is
/// false if `a / d > rtol`, or if `sqrt(d^2 + a^2) / s > atol` where `s` is the
/// standard deviation of the series. Neither depends on the units. A coinciding
/// neighbour is false if the next coordinate separates it at all. Dimensions
/// with fewer than two embedded points score 1.0.
pub fn false_nearest_neighbors(
    v: &Array1<f64>,
    m_max: usize,
    tau: usize,
    rtol: f64,
    atol: f64,
) -> Result<Vec<f64>, String> {
    let n = v.len();
    if m_max < 2 {
        return Err("m_max >= 2".to_string());
    }
    require_finite(v)?;
    let size = v.std(0.0);
    let mut out = Vec::<f64>::with_capacity(m_max - 1);
    for m in 1..m_max {
        // `n - m * tau` underflows once the embedding outruns the series.
        let l = match n.checked_sub(m * tau) {
            Some(l) if l >= 2 => l,
            _ => {
                out.push(1.0);
                continue;
            }
        };
        let nearest = nearest_neighbors(&delay_embed(v, m, tau, l));
        let mut fnn = 0usize;
        for (i, &(d, j)) in nearest.iter().enumerate() {
            let added = (v[i + m * tau] - v[j + m * tau]).abs();
            if added > (rtol * d).max(SAME * size) || (d * d + added * added).sqrt() > atol * size {
                fnn += 1;
            }
        }
        out.push(fnn as f64 / l as f64);
    }
    Ok(out)
}

/// Cao's E1 and E2 for embedding dimensions `1..m_max`.
///
/// Cao (1997). `E(m)` is the mean factor by which one more coordinate stretches
/// the distance to the nearest neighbour, in the maximum norm, and
/// `E1(m) = E(m + 1) / E(m)`. `E*(m)` is the mean separation that coordinate
/// adds, and `E2(m) = E*(m + 1) / E*(m)`. E1 levels off near 1 once `m` is
/// sufficient. E2 is near 1 at every `m` for independent noise and departs from
/// it at some `m` for a deterministic series. Both are free of units. Each has
/// `m_max - 1` entries, NaN where the series is too short.
pub fn cao_e1_e2(v: &Array1<f64>, m_max: usize, tau: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = v.len();
    if m_max < 2 {
        return Err("m_max >= 2".to_string());
    }
    require_finite(v)?;
    let same = SAME * v.std(0.0);
    let means: Vec<(f64, f64)> = (1..=m_max)
        .map(|m| {
            let l = match n.checked_sub(m * tau) {
                Some(l) if l >= 2 => l,
                _ => return (f64::NAN, f64::NAN),
            };
            let (mut stretch, mut gap, mut count) = (0.0, 0.0, 0.0);
            let nearest = nearest_distinct(&delay_embed(v, m, tau, l), same);
            for (i, hit) in nearest.iter().enumerate() {
                let Some((d, j)) = *hit else { continue };
                let added = (v[i + m * tau] - v[j + m * tau]).abs();
                stretch += added.max(d) / d;
                gap += added;
                count += 1.0;
            }
            // 0 / 0 is NaN, the right answer if every state coincides.
            (stretch / count, gap / count)
        })
        .collect();
    Ok(means
        .windows(2)
        .map(|w| (w[1].0 / w[0].0, w[1].1 / w[0].1))
        .unzip())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn sine(n: usize) -> Array1<f64> {
        Array1::from_iter((0..n).map(|i| (i as f64 * 0.3).sin()))
    }

    #[test]
    fn m_max_below_two_is_rejected_rather_than_panicking() {
        let v = sine(64);
        assert!(false_nearest_neighbors(&v, 1, 1, 10.0, 2.0).is_err());
        assert!(cao_e1_e2(&v, 1, 1).is_err());
        assert!(cao_e1_e2(&v, 0, 1).is_err());
    }

    #[test]
    fn output_lengths_follow_m_max() {
        let v = sine(200);
        let fnn = false_nearest_neighbors(&v, 5, 3, 10.0, 2.0).unwrap();
        assert_eq!(fnn.len(), 4);
        let (e1, e2) = cao_e1_e2(&v, 5, 3).unwrap();
        assert_eq!(e1.len(), 4);
        assert_eq!(e2.len(), 4);
    }

    #[test]
    fn fnn_fractions_stay_in_the_unit_interval() {
        let v = sine(200);
        for f in false_nearest_neighbors(&v, 5, 3, 10.0, 2.0).unwrap() {
            assert!((0.0..=1.0).contains(&f), "fraction out of range: {f}");
        }
    }

    #[test]
    fn a_sine_unfolds_by_dimension_two() {
        // A clean sine is a closed curve in 2-D, so almost no neighbour at
        // m = 2 is false.
        let v = sine(300);
        let fnn = false_nearest_neighbors(&v, 4, 5, 10.0, 2.0).unwrap();
        assert!(fnn[1] < 0.1, "expected few false neighbours, got {}", fnn[1]);
    }

    #[test]
    fn an_embedding_longer_than_the_series_degrades_instead_of_overflowing() {
        let v = array![1.0, 2.0, 3.0, 4.0];
        let fnn = false_nearest_neighbors(&v, 4, 10, 10.0, 2.0).unwrap();
        assert_eq!(fnn, vec![1.0, 1.0, 1.0]);
        let (e1, e2) = cao_e1_e2(&v, 4, 10).unwrap();
        assert!(e1.iter().all(|x| x.is_nan()));
        assert!(e2.iter().all(|x| x.is_nan()));
    }

    #[test]
    fn neither_criterion_depends_on_units() {
        let v = Array1::from_iter((0..400).map(|i| {
            let t = i as f64;
            (t * 0.3).sin() + 0.4 * (t * 0.71).cos()
        }));
        let scaled = v.mapv(|x| 1024.0 * x);
        assert_eq!(
            false_nearest_neighbors(&v, 5, 3, 10.0, 2.0).unwrap(),
            false_nearest_neighbors(&scaled, 5, 3, 10.0, 2.0).unwrap()
        );
        assert_eq!(cao_e1_e2(&v, 5, 3).unwrap(), cao_e1_e2(&scaled, 5, 3).unwrap());
    }

    #[test]
    fn coinciding_states_are_true_neighbours_if_they_stay_together() {
        let v = Array1::from_iter((0..60).map(|i| [0.0, 1.0, 3.0, 1.0][i % 4]));
        let fnn = false_nearest_neighbors(&v, 4, 1, 10.0, 2.0).unwrap();
        assert!(fnn[0] > 0.0);
        assert_eq!(fnn[1..], [0.0, 0.0]);
    }
}
