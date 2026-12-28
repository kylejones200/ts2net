//! Horizontal, natural and cross visibility graphs.
//!
//! Both univariate builders come in two forms: an edge-list form, and a degree
//! form that never materialises the edge list and so stays O(n) in memory on
//! long series.
//!
//! # Ties
//!
//! Visibility is strict in both graphs: an intermediate sample blocks when it
//! reaches the line of sight, not only when it crosses it. Two samples with an
//! equal sample between them are therefore not connected in the HVG, and the
//! ends of a straight run are not connected in the NVG. This is the published
//! definition of each (Luque et al. 2009, Lacasa et al. 2008).

use ndarray::{Array1, Array2};
use rayon::prelude::*;

/// True when `i` and `j` are within `limit` samples of each other.
///
/// `None` means no horizon, so every pair qualifies.
#[inline]
pub fn within_horizon(i: usize, j: usize, limit: Option<usize>) -> bool {
    match limit {
        Some(l) => j.abs_diff(i) <= l,
        None => true,
    }
}

/// Call `emit(i, j)` for every HVG edge, `i < j`, in ascending order of `j`.
///
/// A monotonic stack holds the samples still visible from the right. Each
/// sample is pushed and popped once, so the scan is O(n) on any input.
#[inline]
pub(crate) fn hvg_scan(
    y: &[f64],
    limit: Option<usize>,
    stack: &mut Vec<usize>,
    mut emit: impl FnMut(usize, usize),
) {
    stack.clear();
    for (j, &yj) in y.iter().enumerate() {
        while let Some(&i) = stack.last() {
            // An equal sample is visible but hides everything behind it, and
            // `j` hides it from everything ahead: pop it, then stop.
            if within_horizon(i, j, limit) {
                emit(i, j);
            }
            if y[i] <= yj {
                stack.pop();
            }
            if !(y[i] < yj) {
                break;
            }
        }
        stack.push(j);
    }
}

/// Samples per block in [`NvgScan`].
const BLOCK: usize = 64;

/// Natural visibility, found from the higher end of each edge.
///
/// Every sample strictly between two connected samples lies below the higher
/// of them, so all edges are found by looking outwards from each sample only
/// as far as the first one that is taller. On irregular series that reach is
/// short, which is what makes the total far smaller than the n^2 / 2 of a
/// sweep that always runs to the end.
///
/// A long trend still leaves some samples with nothing taller for thousands of
/// steps. There the scan skips whole blocks: if the block's maximum placed at
/// the block's far end would not clear the current line of sight, nothing
/// inside it does.
pub(crate) struct NvgScan<'a> {
    y: &'a [f64],
    block_max: Vec<f64>,
    limit: usize,
}

impl<'a> NvgScan<'a> {
    pub(crate) fn new(y: &'a [f64], limit: Option<usize>) -> Self {
        let block_max = y
            .chunks(BLOCK)
            .map(|b| b.iter().copied().fold(f64::NEG_INFINITY, f64::max))
            .collect();
        NvgScan { y, block_max, limit: limit.unwrap_or(y.len()) }
    }

    /// Call `emit(i, j)`, `i < j`, for every edge whose higher end is `p`.
    /// Equal ends belong to the later sample.
    #[inline]
    pub(crate) fn from(&self, p: usize, mut emit: impl FnMut(usize, usize)) {
        let y = self.y;
        let yp = y[p];

        let end = p.saturating_add(self.limit).saturating_add(1).min(y.len());
        let mut steepest = f64::NEG_INFINITY;
        let mut j = p + 1;
        while j < end {
            if j % BLOCK == 0 {
                let far = j + BLOCK - 1;
                let top = self.block_max[j / BLOCK];
                if top < yp && (top - yp) / ((far - p) as f64) <= steepest {
                    j += BLOCK;
                    continue;
                }
            }
            if y[j] >= yp {
                break;
            }
            let slope = (y[j] - yp) / ((j - p) as f64);
            if slope > steepest {
                emit(p, j);
                steepest = slope;
            }
            j += 1;
        }

        let start = p.saturating_sub(self.limit);
        steepest = f64::NEG_INFINITY;
        let mut i = p;
        while i > start {
            if i % BLOCK == 0 {
                let far = i - BLOCK;
                let top = self.block_max[far / BLOCK];
                if top < yp && (top - yp) / ((p - far) as f64) <= steepest {
                    i -= BLOCK;
                    continue;
                }
            }
            i -= 1;
            if y[i] > yp {
                break;
            }
            let slope = (y[i] - yp) / ((p - i) as f64);
            if slope > steepest {
                emit(i, p);
                steepest = slope;
            }
            if y[i] == yp {
                break;
            }
        }
    }
}

/// Series shorter than this are not worth handing to other threads.
const PARALLEL_FROM: usize = 4096;

fn as_vec(y: &Array1<f64>) -> std::borrow::Cow<'_, [f64]> {
    match y.as_slice() {
        Some(s) => s.into(),
        None => y.to_vec().into(),
    }
}

fn pairs_to_array(pairs: Vec<(usize, usize)>) -> Array2<i64> {
    let flat: Vec<i64> = pairs
        .into_iter()
        .flat_map(|(i, j)| [i as i64, j as i64])
        .collect();
    Array2::from_shape_vec((flat.len() / 2, 2), flat).expect("two columns per pair")
}

/// Edge list of the horizontal visibility graph of `y`, shaped `[m, 2]` and
/// sorted.
///
/// Two samples are connected when every sample strictly between them lies
/// below both. Runs in O(n) via a monotonic stack.
pub fn hvg_edges(y: &Array1<f64>) -> Array2<i64> {
    hvg_edges_within(y, None)
}

/// [`hvg_edges`] restricted to edges spanning at most `limit` samples.
pub fn hvg_edges_within(y: &Array1<f64>, limit: Option<usize>) -> Array2<i64> {
    let y = as_vec(y);
    let n = y.len();
    let mut found = Vec::with_capacity(2 * n);
    let mut next = vec![0usize; n + 1];
    hvg_scan(&y, limit, &mut Vec::new(), |i, j| {
        found.push((i, j));
        next[i + 1] += 1;
    });
    // Edges arrive in order of `j`, so a stable counting sort on `i` is enough.
    for i in 0..n {
        next[i + 1] += next[i];
    }
    let mut sorted = vec![(0, 0); found.len()];
    for (i, j) in found {
        sorted[next[i]] = (i, j);
        next[i] += 1;
    }
    pairs_to_array(sorted)
}

/// Edge list of the natural visibility graph of `y`, shaped `[m, 2]` and
/// sorted.
///
/// Two samples are connected when the straight line between them passes above
/// every sample in between. See [`nvg_edges_within`] for the cost.
pub fn nvg_edges_sweepline(y: &Array1<f64>) -> Array2<i64> {
    nvg_edges_within(y, None)
}

/// [`nvg_edges_sweepline`] restricted to edges spanning at most `limit`
/// samples.
///
/// Expected O(n log n) on irregular series. The worst case, a long smooth
/// trend, is quadratic with a small constant; a convex one has a quadratic
/// number of edges, so nothing can do better there without a `limit`.
pub fn nvg_edges_within(y: &Array1<f64>, limit: Option<usize>) -> Array2<i64> {
    let y = as_vec(y);
    let scan = NvgScan::new(&y, limit);
    let mut pairs: Vec<(usize, usize)> = if y.len() < PARALLEL_FROM {
        let mut out = Vec::with_capacity(4 * y.len());
        for p in 0..y.len() {
            scan.from(p, |i, j| out.push((i, j)));
        }
        out
    } else {
        (0..y.len())
            .into_par_iter()
            .fold(Vec::new, |mut out, p| {
                scan.from(p, |i, j| out.push((i, j)));
                out
            })
            .reduce(Vec::new, |mut a, mut b| {
                a.append(&mut b);
                a
            })
    };
    pairs.par_sort_unstable();
    pairs_to_array(pairs)
}

/// The first edges of the natural visibility graph, up to a budget.
///
/// Edges are taken in order of their earlier end and then their later one, at
/// most `per_node` from each earlier end and at most `total` overall. Returns
/// the edges and whether `total` cut the graph short. Memory is bounded by the
/// budget, not by the graph.
pub fn nvg_edges_capped(
    y: &Array1<f64>,
    limit: Option<usize>,
    total: Option<usize>,
    per_node: Option<usize>,
) -> (Array2<i64>, bool) {
    let y = as_vec(y);
    let n = y.len();
    let total = total.unwrap_or(usize::MAX);
    let per_node = per_node.unwrap_or(usize::MAX);
    let mut pairs = Vec::new();
    for i in 0..n {
        let end = i.saturating_add(limit.unwrap_or(n)).saturating_add(1).min(n);
        let mut steepest = f64::NEG_INFINITY;
        let mut taken = 0;
        for j in i + 1..end {
            if taken == per_node {
                break;
            }
            let slope = (y[j] - y[i]) / ((j - i) as f64);
            if slope > steepest {
                if pairs.len() == total {
                    return (pairs_to_array(pairs), true);
                }
                pairs.push((i, j));
                taken += 1;
                steepest = slope;
            }
        }
    }
    (pairs_to_array(pairs), false)
}

/// Edge list of the cross-visibility graph of `x` through `y`, shaped `[m, 2]`
/// and sorted.
///
/// The nodes are the samples of `x`; the samples of `y`, shifted to start at
/// `x[i]`, are the obstacles. Samples `i < j` are connected when every
/// intermediate obstacle lies on or below the line from `x[i]` to `x[j]`, or
/// every one lies on or above it (Mehraban et al. 2013, equations 2 and 3).
/// The graph of `x` through `y` differs from that of `y` through `x`, and that
/// difference is what the method reads as direction.
///
/// Both series must already be on a common scale. O(n * limit) time.
pub fn cross_visibility_edges(
    x: &Array1<f64>,
    y: &Array1<f64>,
    limit: Option<usize>,
) -> Result<Array2<i64>, String> {
    if x.len() != y.len() {
        return Err(format!(
            "series must have the same length, got {} and {}",
            x.len(),
            y.len()
        ));
    }
    let (x, y) = (as_vec(x), as_vec(y));
    let n = x.len();
    let rows: Vec<Vec<(usize, usize)>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let end = i.saturating_add(limit.unwrap_or(n)).saturating_add(1).min(n);
            let (mut above, mut below) = (f64::NEG_INFINITY, f64::INFINITY);
            let mut out = Vec::new();
            for j in i + 1..end {
                let step = (j - i) as f64;
                let sight = (x[j] - x[i]) / step;
                if above <= sight || below >= sight {
                    out.push((i, j));
                }
                let obstacle = (y[j] - y[i]) / step;
                above = above.max(obstacle);
                below = below.min(obstacle);
            }
            out
        })
        .collect();
    Ok(pairs_to_array(rows.concat()))
}

/// HVG degree sequences and edge count without materialising the edge list.
///
/// Returns `(in_degree, out_degree, n_edges)`. When `directed` is false the
/// undirected degree is accumulated into the second element and the first is
/// left at zero. `limit` optionally restricts edges to a horizon in samples.
pub fn hvg_degrees(
    y: &Array1<f64>,
    directed: bool,
    limit: Option<usize>,
) -> (Array1<usize>, Array1<usize>, usize) {
    let y = as_vec(y);
    let mut in_deg = vec![0usize; y.len()];
    let mut out_deg = vec![0usize; y.len()];
    let mut n_edges = 0usize;
    hvg_scan(&y, limit, &mut Vec::new(), |i, j| {
        out_deg[i] += 1;
        if directed {
            in_deg[j] += 1;
        } else {
            out_deg[j] += 1;
        }
        n_edges += 1;
    });
    (in_deg.into(), out_deg.into(), n_edges)
}

/// NVG degrees and edge count with an optional horizon limit (undirected).
pub fn nvg_degrees(y: &Array1<f64>, limit: Option<usize>) -> (Array1<usize>, usize) {
    let y = as_vec(y);
    let n = y.len();
    let scan = NvgScan::new(&y, limit);
    let count = |mut deg: Vec<usize>, p: usize| {
        scan.from(p, |i, j| {
            deg[i] += 1;
            deg[j] += 1;
        });
        deg
    };
    let degrees = if n < PARALLEL_FROM {
        (0..n).fold(vec![0; n], count)
    } else {
        (0..n)
            .into_par_iter()
            .with_min_len(n / (4 * rayon::current_num_threads()).max(1))
            .fold(|| vec![0; n], count)
            .reduce(
                || vec![0; n],
                |mut a, b| {
                    a.iter_mut().zip(&b).for_each(|(a, b)| *a += b);
                    a
                },
            )
    };
    let n_edges = degrees.iter().sum::<usize>() / 2;
    (degrees.into(), n_edges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn pairs(edges: &Array2<i64>) -> Vec<(i64, i64)> {
        (0..edges.nrows())
            .map(|r| (edges[[r, 0]], edges[[r, 1]]))
            .collect()
    }

    #[test]
    fn hvg_on_a_zigzag() {
        // For [1, 2, 1, 2] the sample at index 2 (y=1) sits below both peaks,
        // so 1 and 3 see each other horizontally as well.
        let y = array![1.0, 2.0, 1.0, 2.0];
        let mut got = pairs(&hvg_edges(&y));
        got.sort_unstable();
        assert_eq!(got, vec![(0, 1), (1, 2), (1, 3), (2, 3)]);
    }

    #[test]
    fn nvg_on_a_zigzag() {
        let y = array![1.0, 2.0, 1.0, 2.0];
        let mut got = pairs(&nvg_edges_sweepline(&y));
        got.sort_unstable();
        assert_eq!(got, vec![(0, 1), (1, 2), (1, 3), (2, 3)]);
    }

    #[test]
    fn a_monotone_series_is_a_path_under_hvg_and_complete_under_nvg() {
        let y = array![1.0, 2.0, 3.0, 4.0];
        let mut hvg = pairs(&hvg_edges(&y));
        hvg.sort_unstable();
        assert_eq!(hvg, vec![(0, 1), (1, 2), (2, 3)]);

        // A convex increasing ramp leaves every later point visible.
        let convex = array![1.0, 2.0, 4.0, 8.0];
        let mut nvg = pairs(&nvg_edges_sweepline(&convex));
        nvg.sort_unstable();
        assert_eq!(nvg, vec![(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]);
    }

    #[test]
    fn short_series_do_not_panic() {
        for y in [array![], array![1.0]] {
            assert_eq!(hvg_edges(&y).nrows(), 0);
            assert_eq!(nvg_edges_sweepline(&y).nrows(), 0);
            assert_eq!(nvg_degrees(&y, None).1, 0);
        }
    }

    #[test]
    fn degrees_agree_with_the_edge_list() {
        let y = array![1.0, 2.0, 1.0, 2.0, 0.5, 3.0];
        let edges = hvg_edges(&y);
        let (in_deg, out_deg, n_edges) = hvg_degrees(&y, false, None);
        assert_eq!(n_edges, edges.nrows());
        let mut expected = vec![0usize; y.len()];
        for (u, v) in pairs(&edges) {
            expected[u as usize] += 1;
            expected[v as usize] += 1;
        }
        assert_eq!(out_deg.to_vec(), expected);
        assert!(in_deg.iter().all(|&d| d == 0));

        let nvg = nvg_edges_sweepline(&y);
        let (deg, n) = nvg_degrees(&y, None);
        assert_eq!(n, nvg.nrows());
        let mut expected = vec![0usize; y.len()];
        for (u, v) in pairs(&nvg) {
            expected[u as usize] += 1;
            expected[v as usize] += 1;
        }
        assert_eq!(deg.to_vec(), expected);
    }

    #[test]
    fn directed_hvg_splits_in_and_out_degree() {
        let y = array![1.0, 2.0, 1.0, 2.0];
        let (in_deg, out_deg, n_edges) = hvg_degrees(&y, true, None);
        assert_eq!(n_edges, 4);
        assert_eq!(in_deg.sum(), 4);
        assert_eq!(out_deg.sum(), 4);
    }

    #[test]
    fn a_horizon_drops_long_range_edges() {
        let y = array![1.0, 2.0, 1.0, 2.0];
        let (_, _, unlimited) = hvg_degrees(&y, false, None);
        let (_, _, limited) = hvg_degrees(&y, false, Some(1));
        assert_eq!(unlimited, 4);
        // The (1, 3) edge spans two samples and is excluded.
        assert_eq!(limited, 3);
    }

    /// Small integers over a small range: ties, plateaus and collinear runs
    /// everywhere, and slopes whose comparison is exact in floating point.
    fn tied(n: usize, levels: usize, seed: usize) -> Array1<f64> {
        let mut state = seed as u64 * 2 + 1;
        Array1::from_iter((0..n).map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as usize % levels) as f64
        }))
    }

    fn brute(y: &Array1<f64>, limit: Option<usize>, sees: impl Fn(usize, usize, usize) -> bool) -> Vec<(i64, i64)> {
        let mut out = Vec::new();
        for i in 0..y.len() {
            for j in i + 1..y.len() {
                if within_horizon(i, j, limit) && (i + 1..j).all(|k| sees(i, j, k)) {
                    out.push((i as i64, j as i64));
                }
            }
        }
        out
    }

    #[test]
    fn every_builder_matches_the_definition_on_tied_series() {
        for seed in 0..60 {
            for (n, levels) in [(12, 2), (40, 3), (90, 5), (200, 50)] {
                let y = tied(n, levels, seed);
                for limit in [None, Some(1), Some(7), Some(70)] {
                    let hvg = brute(&y, limit, |i, j, k| y[k] < y[i].min(y[j]));
                    assert_eq!(pairs(&hvg_edges_within(&y, limit)), hvg);
                    assert_eq!(hvg_degrees(&y, true, limit).2, hvg.len());

                    let nvg = brute(&y, limit, |i, j, k| {
                        (y[k] - y[i]) * ((j - i) as f64) < (y[j] - y[i]) * ((k - i) as f64)
                    });
                    assert_eq!(pairs(&nvg_edges_within(&y, limit)), nvg);
                    assert_eq!(pairs(&nvg_edges_capped(&y, limit, None, None).0), nvg);
                    assert_eq!(nvg_degrees(&y, limit).1, nvg.len());
                }
            }
        }
    }

    #[test]
    fn block_skipping_loses_nothing_on_long_trends() {
        // Trends are where blocks are skipped, and long enough series take the
        // parallel path. The capped builder is the plain sweep.
        let n = PARALLEL_FROM + 500;
        let noise = tied(n, 1000, 3);
        for slope in [-3.0, -0.25, 0.0, 0.25, 3.0] {
            let y = Array1::from_iter((0..n).map(|i| slope * i as f64 + noise[i]));
            for limit in [None, Some(700)] {
                let (want, cut) = nvg_edges_capped(&y, limit, None, None);
                assert!(!cut);
                assert_eq!(nvg_edges_within(&y, limit), want);
                let mut deg = vec![0usize; n];
                want.iter().for_each(|&v| deg[v as usize] += 1);
                assert_eq!(nvg_degrees(&y, limit).0.to_vec(), deg);
            }
        }
    }

    #[test]
    fn caps_bound_the_graph_and_report_when_they_bite() {
        let y = tied(200, 50, 1);
        let all = pairs(&nvg_edges_sweepline(&y));
        let (cut, hit) = nvg_edges_capped(&y, None, Some(10), None);
        assert!(hit);
        assert_eq!(pairs(&cut), all[..10]);
        let (exact, hit) = nvg_edges_capped(&y, None, Some(all.len()), None);
        assert!(!hit);
        assert_eq!(exact.nrows(), all.len());
        let (thin, _) = nvg_edges_capped(&y, None, None, Some(1));
        assert_eq!(thin.nrows(), y.len() - 1);
    }

    #[test]
    fn cross_visibility_matches_the_definition() {
        for seed in 0..40 {
            let x = tied(40, 6, seed);
            let y = tied(40, 6, seed + 1000);
            for limit in [None, Some(5)] {
                let gap = |i: usize, j: usize, k: usize| {
                    (y[k] - y[i]) * ((j - i) as f64) - (x[j] - x[i]) * ((k - i) as f64)
                };
                let mut want = brute(&x, limit, |i, j, k| gap(i, j, k) <= 0.0);
                want.extend(brute(&x, limit, |i, j, k| gap(i, j, k) >= 0.0));
                want.sort_unstable();
                want.dedup();
                assert_eq!(pairs(&cross_visibility_edges(&x, &y, limit).unwrap()), want);
            }
        }
        assert!(cross_visibility_edges(&array![1.0], &array![1.0, 2.0], None).is_err());
    }
}
