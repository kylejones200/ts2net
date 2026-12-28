//! k-d tree neighbour queries over embedded points.
//!
//! Written here rather than taken from a crate because of repeated values.
//! Bucketed k-d trees split a bucket on one axis and cannot do so when more
//! points than the bucket holds share a coordinate, which a quantized sensor,
//! a flat-lining meter or a constant series produces routinely. This tree
//! splits by rank instead of by value, so ties never prevent a split.

use ndarray::{Array2, Axis};
use rayon::prelude::*;

/// Largest dimension [`knn`] and [`radius`] accept.
///
/// A policy limit, not a structural one: pruning stops paying for itself well
/// before this width and a query becomes a scan of every point. It covers the
/// reconstructions this library produces.
pub const MAX_KDTREE_DIM: usize = 16;

const LEAF: usize = 16;

enum Node {
    Leaf {
        lo: usize,
        hi: usize,
        /// Every point in the leaf is the same point.
        uniform: bool,
    },
    Split {
        axis: usize,
        value: f64,
        left: usize,
        right: usize,
    },
}

/// A static k-d tree over the rows of a matrix.
pub(crate) struct Tree {
    dim: usize,
    /// Point coordinates in leaf order, row-major.
    coords: Vec<f64>,
    /// Original row of each point, in leaf order.
    rows: Vec<usize>,
    nodes: Vec<Node>,
    root: usize,
}

impl Tree {
    /// Build over the rows of `pts`, which must all be finite.
    pub(crate) fn new(pts: &Array2<f64>) -> Self {
        let (n, dim) = pts.dim();
        let mut rows: Vec<usize> = (0..n).collect();
        let mut nodes = Vec::with_capacity(2 * n / LEAF + 1);
        let root = Self::split(pts, &mut rows, 0, &mut nodes);
        let coords = rows.iter().flat_map(|&r| pts.row(r).to_vec()).collect();
        Tree { dim, coords, rows, nodes, root }
    }

    fn split(
        pts: &Array2<f64>,
        rows: &mut [usize],
        offset: usize,
        nodes: &mut Vec<Node>,
    ) -> usize {
        let n = rows.len();
        // Split the widest axis.
        let (mut axis, mut spread) = (0, 0.0);
        for d in 0..pts.ncols() {
            let (lo, hi) = rows
                .iter()
                .map(|&r| pts[[r, d]])
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                    (a.min(v), b.max(v))
                });
            if hi - lo > spread {
                axis = d;
                spread = hi - lo;
            }
        }
        let uniform = spread == 0.0;
        if n <= LEAF || uniform {
            // Ascending rows let a uniform leaf stop at the first rejection.
            rows.sort_unstable();
            nodes.push(Node::Leaf { lo: offset, hi: offset + n, uniform });
            return nodes.len() - 1;
        }
        let mid = n / 2;
        rows.select_nth_unstable_by(mid, |&a, &b| pts[[a, axis]].total_cmp(&pts[[b, axis]]));
        let value = pts[[rows[mid], axis]];
        let (l, r) = rows.split_at_mut(mid);
        let left = Self::split(pts, l, offset, nodes);
        let right = Self::split(pts, r, offset + mid, nodes);
        nodes.push(Node::Split { axis, value, left, right });
        nodes.len() - 1
    }

    #[inline]
    fn dist2(&self, slot: usize, q: &[f64]) -> f64 {
        self.coords[slot * self.dim..(slot + 1) * self.dim]
            .iter()
            .zip(q)
            .map(|(a, b)| (a - b) * (a - b))
            .sum()
    }

    /// The `k` nearest rows to `q` as `(squared distance, row)`, excluding row
    /// `skip`. Equal distances are ordered by row, so the answer is unique.
    pub(crate) fn nearest(&self, q: &[f64], k: usize, skip: usize) -> Vec<(f64, usize)> {
        let mut best = Vec::with_capacity(k + 1);
        if k > 0 {
            self.nearest_in(self.root, q, k, skip, &mut best);
        }
        best
    }

    fn nearest_in(
        &self,
        node: usize,
        q: &[f64],
        k: usize,
        skip: usize,
        best: &mut Vec<(f64, usize)>,
    ) {
        match self.nodes[node] {
            Node::Leaf { lo, hi, uniform } => {
                for slot in lo..hi {
                    let row = self.rows[slot];
                    if row == skip {
                        continue;
                    }
                    let cand = (self.dist2(slot, q), row);
                    if best.len() == k && cand >= best[k - 1] {
                        if uniform {
                            break;
                        }
                        continue;
                    }
                    let at = best.partition_point(|b| *b < cand);
                    best.insert(at, cand);
                    best.truncate(k);
                }
            }
            Node::Split { axis, value, left, right } => {
                let gap = q[axis] - value;
                let (near, far) = if gap < 0.0 { (left, right) } else { (right, left) };
                self.nearest_in(near, q, k, skip, best);
                // `<=` keeps equidistant points with a smaller row reachable.
                if best.len() < k || gap * gap <= best[k - 1].0 {
                    self.nearest_in(far, q, k, skip, best);
                }
            }
        }
    }

    fn within(&self, node: usize, q: &[f64], r2: f64, skip: usize, out: &mut Vec<usize>) {
        match self.nodes[node] {
            Node::Leaf { lo, hi, .. } => out.extend(
                (lo..hi)
                    .filter(|&s| self.rows[s] != skip && self.dist2(s, q) <= r2)
                    .map(|s| self.rows[s]),
            ),
            Node::Split { axis, value, left, right } => {
                let gap = q[axis] - value;
                let (near, far) = if gap < 0.0 { (left, right) } else { (right, left) };
                self.within(near, q, r2, skip, out);
                if gap * gap <= r2 {
                    self.within(far, q, r2, skip, out);
                }
            }
        }
    }
}

fn check(pts: &Array2<f64>) -> Result<(), String> {
    let dim = pts.len_of(Axis(1));
    if dim == 0 || dim > MAX_KDTREE_DIM {
        return Err(format!(
            "dimension up to {MAX_KDTREE_DIM} is supported, got {dim}"
        ));
    }
    if pts.iter().any(|v| !v.is_finite()) {
        return Err("points must be finite; drop or fill missing values first".to_string());
    }
    Ok(())
}

/// `k` nearest neighbours of every row of `pts`, excluding the point itself.
///
/// Returns `(indices, distances)`, both shaped `[n, k]`, nearest first with
/// equal distances ordered by row. Errors when `k` is not below the number of
/// points, when a coordinate is not finite, or when the column count exceeds
/// [`MAX_KDTREE_DIM`].
pub fn knn(pts: &Array2<f64>, k: usize) -> Result<(Array2<usize>, Array2<f64>), String> {
    check(pts)?;
    let n = pts.nrows();
    if n > 0 && k >= n {
        return Err(format!("k must be below the number of points ({n}), got {k}"));
    }
    if n == 0 {
        return Ok((Array2::zeros((0, k)), Array2::zeros((0, k))));
    }
    let tree = Tree::new(pts);
    let found: Vec<Vec<(f64, usize)>> = (0..n)
        .into_par_iter()
        .map(|i| tree.nearest(&pts.row(i).to_vec(), k, i))
        .collect();
    Ok((
        Array2::from_shape_fn((n, k), |(i, t)| found[i][t].1),
        Array2::from_shape_fn((n, k), |(i, t)| found[i][t].0.sqrt()),
    ))
}

/// Indices of all neighbours within `eps` of each row of `pts`, self excluded,
/// in ascending order.
///
/// Errors when a coordinate is not finite or when the column count exceeds
/// [`MAX_KDTREE_DIM`].
pub fn radius(pts: &Array2<f64>, eps: f64) -> Result<Vec<Vec<usize>>, String> {
    check(pts)?;
    if pts.nrows() == 0 {
        return Ok(Vec::new());
    }
    let tree = Tree::new(pts);
    Ok((0..pts.nrows())
        .into_par_iter()
        .map(|i| {
            let mut out = Vec::new();
            tree.within(tree.root, &pts.row(i).to_vec(), eps * eps, i, &mut out);
            out.sort_unstable();
            out
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn knn_finds_the_adjacent_point_on_a_line() {
        let pts = array![[0.0], [1.0], [10.0]];
        let (idx, dst) = knn(&pts, 1).unwrap();
        assert_eq!(idx[[0, 0]], 1);
        assert_eq!(idx[[1, 0]], 0);
        assert_eq!(idx[[2, 0]], 1);
        assert!((dst[[0, 0]] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn radius_excludes_self_and_respects_eps() {
        let pts = array![[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]];
        let n = radius(&pts, 2.0).unwrap();
        assert_eq!(n[0], vec![1]);
        assert_eq!(n[1], vec![0]);
        assert!(n[2].is_empty());
    }

    #[test]
    fn dimensions_above_the_limit_are_rejected() {
        let pts = Array2::<f64>::zeros((3, MAX_KDTREE_DIM + 1));
        assert!(knn(&pts, 1).is_err());
        assert!(radius(&pts, 1.0).is_err());
    }

    #[test]
    fn every_supported_dimension_is_actually_dispatched() {
        // The ceiling and the dispatch table must agree. A mismatch would
        // reject a width the constant advertises, or advertise one the table
        // cannot serve.
        for dim in 1..=MAX_KDTREE_DIM {
            let pts = Array2::<f64>::from_shape_fn((5, dim), |(i, j)| {
                (i * dim + j) as f64
            });
            assert!(knn(&pts, 2).is_ok(), "knn failed at dimension {dim}");
            assert!(radius(&pts, 1e6).is_ok(), "radius failed at dimension {dim}");
        }
    }

    #[test]
    fn the_ceiling_covers_a_typical_reconstruction() {
        // Lorenz needs 3, but real signals reconstruct higher; 6 was below
        // what this library's own embedding routines can produce.
        assert!(MAX_KDTREE_DIM >= 10);
    }

    /// Every pairwise distance, sorted the way [`knn`] promises.
    fn brute(pts: &Array2<f64>, i: usize) -> Vec<(f64, usize)> {
        let mut all: Vec<(f64, usize)> = (0..pts.nrows())
            .filter(|&j| j != i)
            .map(|j| {
                let d: f64 = (0..pts.ncols())
                    .map(|c| (pts[[i, c]] - pts[[j, c]]).powi(2))
                    .sum();
                (d, j)
            })
            .collect();
        all.sort_by(|a, b| a.partial_cmp(b).unwrap());
        all
    }

    #[test]
    fn heavily_tied_points_match_brute_force() {
        // Hundreds of points on a handful of coordinates: what a quantized
        // sensor embeds to, and what used to abort the process.
        for levels in [1usize, 2, 3, 7] {
            let pts = Array2::from_shape_fn((400, 3), |(i, c)| {
                (((i * 7919 + c * 104_729) >> 3) % levels) as f64
            });
            let (idx, dst) = knn(&pts, 5).unwrap();
            let near = radius(&pts, 1.0).unwrap();
            for i in 0..pts.nrows() {
                let want = brute(&pts, i);
                for t in 0..5 {
                    assert_eq!(idx[[i, t]], want[t].1);
                    assert_eq!(dst[[i, t]], want[t].0.sqrt());
                }
                let mut r: Vec<usize> =
                    want.iter().filter(|w| w.0 <= 1.0).map(|w| w.1).collect();
                r.sort_unstable();
                assert_eq!(near[i], r);
            }
        }
    }

    #[test]
    fn unanswerable_queries_are_errors_not_padding() {
        let pts = array![[0.0], [1.0], [2.0]];
        assert!(knn(&pts, 3).is_err());
        assert!(knn(&array![[0.0], [f64::NAN], [1.0]], 1).is_err());
        assert!(radius(&array![[0.0], [f64::INFINITY]], 1.0).is_err());
    }
}
