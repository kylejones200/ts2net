//! Visibility-graph features over sliding windows.

use ndarray::Array1;
use rand::prelude::*;
use rand::seq::SliceRandom;
use rayon::prelude::*;

use super::visibility::{hvg_scan, NvgScan};
use crate::utils::{iaaft, surrogate_phase};

/// Which visibility graph to build in each window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Visibility {
    /// Horizontal visibility.
    Horizontal,
    /// Natural visibility.
    Natural,
}

/// Names of the values [`window_features`] returns, in column order.
///
/// * `n_edges`, `avg_degree`, `std_degree`, `min_degree`, `max_degree` and
///   `density` describe the undirected graph.
/// * `degree_entropy` is the Shannon entropy of the degree distribution, in
///   nats.
/// * `irreversibility` is the Jensen-Shannon divergence, in nats, between the
///   in-degree and out-degree distributions with every edge pointing forward
///   in time. Playing the window backwards swaps the two, so the value says how
///   far the window can be told from its own reverse: 0 when it cannot, `ln 2`
///   at most. It is the bounded form of the Kullback-Leibler divergence of
///   Lacasa et al. 2012, which is infinite when a degree occurs in only one of
///   the two. Sampling noise alone keeps it above 0 on a short window.
/// * `avg_clustering` averages over every node, counting nodes of degree below
///   two as zero, as `networkx.average_clustering` does.
/// * `avg_path_length` averages over connected pairs.
pub const WINDOW_FEATURES: [&str; 10] = [
    "n_edges",
    "avg_degree",
    "std_degree",
    "min_degree",
    "max_degree",
    "density",
    "degree_entropy",
    "irreversibility",
    "avg_clustering",
    "avg_path_length",
];

/// Buffers one thread reuses from window to window.
#[derive(Default)]
struct Scratch {
    stack: Vec<usize>,
    edges: Vec<(usize, usize)>,
    in_deg: Vec<usize>,
    /// CSR row offsets.
    start: Vec<usize>,
    /// CSR column indices, ascending within a row.
    adj: Vec<usize>,
    cursor: Vec<usize>,
    counts: Vec<usize>,
    /// Nodes with each in-degree, and with each out-degree.
    flow: Vec<(usize, usize)>,
    dist: Vec<u32>,
    queue: Vec<usize>,
}

/// Number of windows of `window` samples taken every `step` samples.
pub fn window_count(n: usize, window: usize, step: usize) -> usize {
    if window == 0 || step == 0 || n < window {
        0
    } else {
        (n - window) / step + 1
    }
}

/// Graph features of every window of `y`, row-major with one row per window
/// and one column per entry of [`WINDOW_FEATURES`].
///
/// Windows run in parallel. A window containing a non-finite sample yields a
/// row of NaN: closing the gap would join samples that were not adjacent, and
/// reading through it would invent a graph. `limit` caps how many samples an
/// edge may span. Path length costs O(window^2) per window against O(window)
/// for the rest of an HVG, so it is computed only on request and is NaN
/// otherwise.
pub fn window_features(
    y: &[f64],
    window: usize,
    step: usize,
    method: Visibility,
    limit: Option<usize>,
    path_length: bool,
) -> Result<Vec<f64>, String> {
    if window < 2 {
        return Err(format!("window must be at least 2, got {window}"));
    }
    if step == 0 {
        return Err("step must be at least 1".to_string());
    }
    if y.len() < window {
        return Err(format!(
            "window ({window}) cannot exceed series length ({})",
            y.len()
        ));
    }
    let width = WINDOW_FEATURES.len();
    let mut out = vec![f64::NAN; window_count(y.len(), window, step) * width];
    out.par_chunks_mut(width)
        .enumerate()
        .for_each_init(Scratch::default, |s, (w, row)| {
            let part = &y[w * step..w * step + window];
            if part.iter().all(|v| v.is_finite()) {
                s.features(part, method, limit, path_length, row);
            }
        });
    Ok(out)
}

/// Jensen-Shannon divergence between two histograms of the same total, times
/// that total.
fn divergence(counts: &[(usize, usize)]) -> f64 {
    let term = |a: usize, b: usize| {
        if a == 0 {
            0.0
        } else {
            a as f64 * (2.0 * a as f64 / (a + b) as f64).ln()
        }
    };
    counts
        .iter()
        .map(|&(a, b)| 0.5 * (term(a, b) + term(b, a)))
        .sum::<f64>()
        .max(0.0)
}

/// How [`surrogate_features`] randomises a series.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Surrogate {
    /// Random order: nothing survives but the values.
    Shuffle,
    /// Phase randomisation: the spectrum survives, the values do not.
    Phase,
    /// Iterative amplitude adjustment: both survive, after this many steps.
    Iaaft(usize),
}

/// [`WINDOW_FEATURES`] of `count` surrogates of `x`, one row each, followed by
/// the lag-1 autocorrelation of the surrogate.
///
/// With `values`, sorted ascending, each surrogate is mapped by rank onto
/// them. That lets the randomisation run on one scale, such as normal scores,
/// and the graph be built on another. Surrogate `i` depends only on `seed` and
/// `i`, so the result does not depend on the number of threads.
#[allow(clippy::too_many_arguments)]
pub fn surrogate_features(
    x: &[f64],
    values: Option<&[f64]>,
    kind: Surrogate,
    count: usize,
    seed: u64,
    method: Visibility,
    limit: Option<usize>,
    path_length: bool,
) -> Result<Vec<f64>, String> {
    if x.len() < 2 {
        return Err("series must have at least 2 samples".to_string());
    }
    if values.is_some_and(|v| v.len() != x.len()) {
        return Err("values must be as long as the series".to_string());
    }
    if x.iter().chain(values.unwrap_or(&[])).any(|v| !v.is_finite()) {
        return Err("series must be finite; drop or fill missing values first".to_string());
    }
    let source = Array1::from(x.to_vec());
    let width = WINDOW_FEATURES.len() + 1;
    let mut out = vec![f64::NAN; count * width];
    out.par_chunks_mut(width)
        .enumerate()
        .for_each_init(Scratch::default, |scratch, (i, row)| {
            let seed = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut y = match kind {
                Surrogate::Shuffle => {
                    let mut y = x.to_vec();
                    y.shuffle(&mut StdRng::seed_from_u64(seed));
                    y
                }
                Surrogate::Phase => surrogate_phase(&source, seed),
                Surrogate::Iaaft(steps) => iaaft(&source, steps, seed),
            };
            if let Some(values) = values {
                let mut order: Vec<usize> = (0..y.len()).collect();
                order.sort_by(|&a, &b| y[a].total_cmp(&y[b]));
                for (&at, &v) in order.iter().zip(values) {
                    y[at] = v;
                }
            }
            scratch.features(&y, method, limit, path_length, row);
            row[width - 1] = lag1(&y);
        });
    Ok(out)
}

fn lag1(y: &[f64]) -> f64 {
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let power: f64 = y.iter().map(|v| (v - mean) * (v - mean)).sum();
    let lagged: f64 = y.windows(2).map(|w| (w[0] - mean) * (w[1] - mean)).sum();
    lagged / power
}

impl Scratch {
    fn features(
        &mut self,
        y: &[f64],
        method: Visibility,
        limit: Option<usize>,
        path_length: bool,
        row: &mut [f64],
    ) {
        self.build(y, method, limit);
        let n = y.len();
        let nf = n as f64;
        let m = self.edges.len() as f64;

        let (mut lo, mut hi, mut squares) = (usize::MAX, 0, 0.0);
        self.counts.clear();
        self.flow.clear();
        for v in 0..n {
            let deg = self.start[v + 1] - self.start[v];
            lo = lo.min(deg);
            hi = hi.max(deg);
            squares += (deg * deg) as f64;
            if self.counts.len() <= deg {
                self.counts.resize(deg + 1, 0);
                self.flow.resize(deg + 1, (0, 0));
            }
            self.counts[deg] += 1;
            self.flow[self.in_deg[v]].0 += 1;
            self.flow[deg - self.in_deg[v]].1 += 1;
        }
        let mean = 2.0 * m / nf;
        let entropy: f64 = self
            .counts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| c as f64 / nf)
            .map(|p| -p * p.ln())
            .sum();

        row[0] = m;
        row[1] = mean;
        row[2] = (squares / nf - mean * mean).max(0.0).sqrt();
        row[3] = lo as f64;
        row[4] = hi as f64;
        row[5] = m / (nf * (nf - 1.0) / 2.0);
        // `+ 0.0` turns the -0.0 of a regular graph into 0.0.
        row[6] = entropy + 0.0;
        row[7] = divergence(&self.flow) / nf + 0.0;
        row[8] = self.clustering(n);
        if path_length {
            row[9] = self.path_length(n);
        }
    }

    fn build(&mut self, y: &[f64], method: Visibility, limit: Option<usize>) {
        let n = y.len();
        let Scratch { stack, edges, in_deg, start, adj, cursor, .. } = self;
        edges.clear();
        match method {
            Visibility::Horizontal => hvg_scan(y, limit, stack, |i, j| edges.push((i, j))),
            Visibility::Natural => {
                let scan = NvgScan::new(y, limit);
                for p in 0..n {
                    scan.from(p, |i, j| edges.push((i, j)));
                }
            }
        }
        in_deg.clear();
        in_deg.resize(n, 0);
        start.clear();
        start.resize(n + 1, 0);
        for &(i, j) in edges.iter() {
            in_deg[j] += 1;
            start[i + 1] += 1;
            start[j + 1] += 1;
        }
        for v in 0..n {
            start[v + 1] += start[v];
        }
        cursor.clear();
        cursor.extend_from_slice(&start[..n]);
        adj.clear();
        adj.resize(2 * edges.len(), 0);
        for &(i, j) in edges.iter() {
            adj[cursor[i]] = j;
            cursor[i] += 1;
            adj[cursor[j]] = i;
            cursor[j] += 1;
        }
        for v in 0..n {
            adj[start[v]..start[v + 1]].sort_unstable();
        }
    }

    fn neighbours(&self, v: usize) -> &[usize] {
        &self.adj[self.start[v]..self.start[v + 1]]
    }

    fn clustering(&mut self, n: usize) -> f64 {
        // Triangles at each node, each found once from its lowest edge.
        let mut tri = std::mem::take(&mut self.cursor);
        tri.clear();
        tri.resize(n, 0);
        for &(u, v) in &self.edges {
            let (a, b) = (self.neighbours(u), self.neighbours(v));
            let (mut i, mut j) = (
                a.partition_point(|&w| w <= v),
                b.partition_point(|&w| w <= v),
            );
            while i < a.len() && j < b.len() {
                match a[i].cmp(&b[j]) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => {
                        tri[u] += 1;
                        tri[v] += 1;
                        tri[a[i]] += 1;
                        i += 1;
                        j += 1;
                    }
                }
            }
        }
        let total: f64 = (0..n)
            .map(|v| {
                let k = self.neighbours(v).len();
                if k < 2 {
                    0.0
                } else {
                    2.0 * tri[v] as f64 / (k * (k - 1)) as f64
                }
            })
            .sum();
        self.cursor = tri;
        total / n as f64
    }

    fn path_length(&mut self, n: usize) -> f64 {
        let Scratch { start, adj, dist, queue, .. } = self;
        let (mut total, mut pairs) = (0u64, 0u64);
        for src in 0..n {
            dist.clear();
            dist.resize(n, u32::MAX);
            dist[src] = 0;
            queue.clear();
            queue.push(src);
            let mut head = 0;
            while head < queue.len() {
                let u = queue[head];
                head += 1;
                for &v in &adj[start[u]..start[u + 1]] {
                    if dist[v] == u32::MAX {
                        dist[v] = dist[u] + 1;
                        total += u64::from(dist[v]);
                        pairs += 1;
                        queue.push(v);
                    }
                }
            }
        }
        if pairs == 0 {
            f64::NAN
        } else {
            total as f64 / pairs as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphs::{hvg_edges, mean_shortest_path, triangles_per_node};
    use approx::assert_relative_eq;

    fn wave(n: usize) -> Vec<f64> {
        (0..n).map(|i| ((i * i) as f64 * 0.37).sin()).collect()
    }

    #[test]
    fn windows_agree_with_the_whole_series_builders() {
        let y = wave(500);
        let (window, step) = (64, 17);
        let f = WINDOW_FEATURES.len();
        let got = window_features(&y, window, step, Visibility::Horizontal, None, true).unwrap();
        assert_eq!(got.len(), window_count(y.len(), window, step) * f);
        for (w, row) in got.chunks(f).enumerate() {
            let part = Array1::from(y[w * step..w * step + window].to_vec());
            let e = hvg_edges(&part);
            let pairs: Vec<(usize, usize)> = e
                .outer_iter()
                .map(|r| (r[0] as usize, r[1] as usize))
                .collect();
            assert_eq!(row[0] as usize, pairs.len());
            assert_relative_eq!(row[9], mean_shortest_path(window, &pairs), epsilon = 1e-12);
            let mut deg = vec![0usize; window];
            for &(i, j) in &pairs {
                deg[i] += 1;
                deg[j] += 1;
            }
            let clustering: f64 = triangles_per_node(window, &pairs)
                .iter()
                .zip(&deg)
                .filter(|(_, &k)| k > 1)
                .map(|(&t, &k)| 2.0 * t as f64 / (k * (k - 1)) as f64)
                .sum::<f64>()
                / window as f64;
            assert_relative_eq!(row[8], clustering, epsilon = 1e-12);
        }
    }

    #[test]
    fn a_gap_blanks_only_the_windows_that_contain_it() {
        let mut y = wave(100);
        y[50] = f64::NAN;
        let f = WINDOW_FEATURES.len();
        let got = window_features(&y, 10, 10, Visibility::Natural, None, true).unwrap();
        for (w, row) in got.chunks(f).enumerate() {
            assert_eq!(row.iter().all(|v| v.is_nan()), w == 5, "window {w}");
        }
    }

    #[test]
    fn irreversibility_separates_a_sawtooth_from_a_palindrome() {
        let saw: Vec<f64> = (0..200).map(|i| (i % 10) as f64 + 0.001 * i as f64).collect();
        let palindrome: Vec<f64> = wave(100).into_iter().chain(wave(100).into_iter().rev()).collect();
        let score = |y: &[f64]| {
            window_features(y, 200, 1, Visibility::Horizontal, None, false).unwrap()[7]
        };
        assert!(score(&saw) > 0.1);
        assert_eq!(score(&palindrome), 0.0);
        let reversed: Vec<f64> = saw.iter().rev().copied().collect();
        assert_relative_eq!(score(&saw), score(&reversed), epsilon = 1e-12);
    }

    #[test]
    fn path_length_is_nan_unless_asked_for() {
        let got = window_features(&wave(32), 32, 1, Visibility::Horizontal, None, false).unwrap();
        assert!(got[9].is_nan() && got[8].is_finite());
    }

    #[test]
    fn impossible_windows_are_errors() {
        let y = wave(10);
        for (window, step) in [(1, 1), (11, 1), (5, 0)] {
            assert!(window_features(&y, window, step, Visibility::Horizontal, None, false).is_err());
        }
    }
}
