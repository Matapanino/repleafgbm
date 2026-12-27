//! Rust split-search kernels for RepLeafGBM.
//!
//! Implements the two functions of the `BaseSplitBackend` contract
//! (docs/backend_strategy.md, Axis 1). Semantics mirror the NumPy reference
//! kernel in `backends/numpy_backend.py`, including tie-breaking (first
//! maximum in feature-major, bin-minor order; stable category sort) and
//! floating-point accumulation order where it is observable (per-bin
//! accumulation in row order; cumulative sums with the missing block added
//! per candidate), so the two backends agree to numerical noise.
//!
//! `build_histograms` is parallelized across *features* (rayon): each feature
//! owns a disjoint output slice and accumulates its bins in row order, so every
//! `(feature, bin)` cell sees the exact same summation order as the serial scan
//! — the histograms stay **bitwise-identical** to the NumPy reference regardless
//! of thread count (`test_rust_backend.py::test_histogram_parity_*`). Row-wise
//! parallelism would reorder the per-cell sums and break that, so it is avoided.
//! The `binned` matrix is passed **feature-major** (`(n_features, n_rows)`, the
//! `RustSplitBackend` caches the transpose), so each feature's bins are a
//! contiguous slice and the (sorted) row gather reads them near-sequentially —
//! without that the per-feature stride across a row-major matrix is memory-bound
//! and barely scales.

use ndarray::{Array2, Array3, ArrayView1, ArrayView3};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadwriteArray2,
};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Minimum `rows * features` work before histogram construction goes parallel.
/// Below this rayon's dispatch overhead dominates; both branches are
/// bitwise-identical, so the threshold only trades latency, never numerics.
const PARALLEL_MIN_CELLS: usize = 1 << 17;

/// Minimum `rows * d` work before the per-leaf statistics loop goes parallel.
/// Leaf-parallelism writes disjoint per-leaf output chunks and accumulates each
/// leaf's rows in order, so it is bitwise-identical to the serial branch — the
/// threshold only trades latency, never numerics. Below it rayon's dispatch
/// overhead dominates (small trees / tiny datasets take the serial branch).
const LEAF_PARALLEL_MIN_CELLS: usize = 1 << 16;

/// Accumulate one feature's `(n_bins_max, 3)` histogram block in row order.
///
/// `hf` is the disjoint output slice for this feature (grad/hess/count
/// interleaved per bin) and `bin_row` is the feature's contiguous bins for all
/// rows. Iterating `rows` in order preserves the per-`(feature, bin)` summation
/// order shared with the NumPy backend, so the serial and parallel callers stay
/// bitwise-identical.
#[inline]
fn accumulate_feature(
    hf: &mut [f64],
    bin_row: &[u16],
    rows: &ArrayView1<'_, i64>,
    grad: &ArrayView1<'_, f64>,
    hess: &ArrayView1<'_, f64>,
) {
    for &r in rows.iter() {
        let r = r as usize;
        let b = bin_row[r] as usize;
        hf[b * 3] += grad[r];
        hf[b * 3 + 1] += hess[r];
        hf[b * 3 + 2] += 1.0;
    }
}

#[pyfunction]
fn build_histograms<'py>(
    py: Python<'py>,
    binned: PyReadonlyArray2<'py, u16>,
    rows: PyReadonlyArray1<'py, i64>,
    grad: PyReadonlyArray1<'py, f64>,
    hess: PyReadonlyArray1<'py, f64>,
    n_bins_max: usize,
) -> Bound<'py, PyArray3<f64>> {
    let binned = binned.as_array(); // feature-major: (n_features, n_rows)
    let rows = rows.as_array();
    let grad = grad.as_array();
    let hess = hess.as_array();
    let n_features = binned.shape()[0];
    let n_rows = binned.shape()[1];
    let binned_s = binned
        .as_slice()
        .expect("feature-major binned must be C-contiguous");

    let mut hist = Array3::<f64>::zeros((n_features, n_bins_max, 3));
    let h = hist
        .as_slice_mut()
        .expect("freshly allocated array is contiguous");
    let chunk = n_bins_max * 3; // one feature's (n_bins_max, 3) output block

    // Feature-parallel scatter-add: output chunk f is paired with feature f's
    // contiguous bin row and accumulated in (sorted) row order. The per-feature
    // summation order matches the serial scan and NumPy, so the histogram stays
    // bitwise-identical regardless of thread count. Small nodes take the serial
    // branch to dodge rayon's dispatch overhead.
    if rows.len() * n_features < PARALLEL_MIN_CELLS {
        h.chunks_mut(chunk)
            .zip(binned_s.chunks(n_rows))
            .for_each(|(hf, bin_row)| accumulate_feature(hf, bin_row, &rows, &grad, &hess));
    } else {
        h.par_chunks_mut(chunk)
            .zip(binned_s.par_chunks(n_rows))
            .for_each(|(hf, bin_row)| accumulate_feature(hf, bin_row, &rows, &grad, &hess));
    }
    hist.into_pyarray(py)
}

/// Route a node's rows into `(left, right)` children by one split rule.
///
/// `binned` is the cached **feature-major** `(n_features, n_rows)` matrix; only
/// feature `feature`'s contiguous bin row is read (the sorted row indices then
/// gather it near-sequentially). Missing values (`bin == missing_bin`) always
/// go left (v0 convention). Numeric splits send bins `<= bin` left; categorical
/// subset splits send bins listed in `left_categories` left, via a boolean
/// lookup table that reproduces NumPy's `np.isin` exactly. `bin` is `i64` (never
/// narrowed) because symmetric/multi-output trees route categoricals through
/// this numeric branch as an ordinal-code threshold (`code <= bin`).
///
/// Rows are emitted in input order in both children, so the result is
/// **index-identical** to the NumPy reference `Splitter.partition` and the
/// downstream per-row histogram accumulation stays bitwise-parity-able. Kept
/// single-threaded on purpose: partition is a memory-bound gather and the fused
/// single pass already replaces NumPy's multi-pass boolean index — any future
/// rayon parallelism MUST preserve global row order (gate it behind a
/// parallel-branch parity test, like `build_histograms`).
#[pyfunction]
#[pyo3(signature = (binned, rows, feature, bin, left_categories, missing_bin))]
fn partition_rows<'py>(
    py: Python<'py>,
    binned: PyReadonlyArray2<'py, u16>,
    rows: PyReadonlyArray1<'py, i64>,
    feature: usize,
    bin: i64,
    left_categories: Option<PyReadonlyArray1<'py, i64>>,
    missing_bin: u16,
) -> (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>) {
    let binned = binned.as_array(); // feature-major: (n_features, n_rows)
    let n_rows = binned.shape()[1];
    let binned_s = binned
        .as_slice()
        .expect("feature-major binned must be C-contiguous");
    let col = &binned_s[feature * n_rows..(feature + 1) * n_rows];
    let rows = rows.as_array();

    let mut left: Vec<i64> = Vec::with_capacity(rows.len());
    let mut right: Vec<i64> = Vec::with_capacity(rows.len());

    match left_categories {
        Some(cats) => {
            // Membership table over bin codes (all `< missing_bin`), reproducing
            // `np.isin(b, left_categories)`; missing is OR-ed in separately.
            let cats = cats.as_array();
            let mut in_left = vec![false; missing_bin as usize + 1];
            for &c in cats.iter() {
                if (0..in_left.len() as i64).contains(&c) {
                    in_left[c as usize] = true;
                }
            }
            for &r in rows.iter() {
                let b = col[r as usize];
                if in_left[b as usize] || b == missing_bin {
                    left.push(r);
                } else {
                    right.push(r);
                }
            }
        }
        None => {
            for &r in rows.iter() {
                let b = col[r as usize];
                if (b as i64) <= bin || b == missing_bin {
                    left.push(r);
                } else {
                    right.push(r);
                }
            }
        }
    }

    (left.into_pyarray(py), right.into_pyarray(py))
}

#[inline]
fn leaf_score(g: f64, h: f64, l2: f64) -> f64 {
    g * g / (h + l2)
}

type Totals = (f64, f64, f64, f64);

fn node_totals(row: ArrayView1<'_, f64>) -> Totals {
    (row[0], row[1], row[2], row[3])
}

/// Accumulate the non-missing prefix in bin order. Adding the missing bin
/// to the running sum itself would change the rounding of later candidates.
#[inline]
fn prefix_gain(
    prefix: &mut [f64; 3],
    cell: [f64; 3],
    missing: [f64; 3],
    (g, h, n, parent): Totals,
    minimum: f64,
    l2: f64,
    invalid: f64,
) -> f64 {
    for j in 0..3 {
        prefix[j] += cell[j];
    }
    let count = prefix[2] + missing[2];
    if count >= minimum && n - count >= minimum {
        let gl = prefix[0] + missing[0];
        let hl = prefix[1] + missing[1];
        let gain = leaf_score(gl, hl, l2) + leaf_score(g - gl, h - hl, l2) - parent;
        if gain.is_finite() {
            return gain;
        }
    }
    invalid
}

/// Parallelize over features only. Each bin sees the nodes in input order,
/// including negative gains and the veto of an invalid node in strict mode.
#[pyfunction]
fn level_gains<'py>(
    py: Python<'py>,
    hists: Vec<PyReadonlyArray3<'py, f64>>,
    bins: PyReadonlyArray1<'py, i64>,
    totals: PyReadonlyArray2<'py, f64>,
    minimum: f64,
    l2: f64,
    require_all: bool,
) -> Bound<'py, PyArray2<f64>> {
    let hists: Vec<_> = hists.iter().map(|h| h.as_array()).collect();
    let bins = bins.as_array();
    let width = hists[0].shape()[1];
    let totals = totals.as_array();
    let invalid = if require_all { f64::NEG_INFINITY } else { 0.0 };
    let mut sums = Array2::from_elem((bins.len(), width), invalid);
    let scan = |(f, scores): (usize, &mut [f64])| {
        let k = bins[f] as usize;
        if k < 2 {
            return;
        }
        let scores = &mut scores[..k - 1];
        for (node, hist) in hists.iter().enumerate() {
            let total = node_totals(totals.row(node));
            let cell = |b: usize| [hist[[f, b, 0]], hist[[f, b, 1]], hist[[f, b, 2]]];
            let missing = cell(k);
            let mut prefix = [0.0; 3];
            for (b, score) in scores.iter_mut().enumerate() {
                let gain = prefix_gain(&mut prefix, cell(b), missing, total, minimum, l2, invalid);
                *score = if node == 0 { gain } else { *score + gain };
            }
        }
    };
    let out = sums.as_slice_mut().unwrap();
    if out.len() * hists.len() < PARALLEL_MIN_CELLS {
        out.chunks_mut(width).enumerate().for_each(scan);
    } else {
        out.par_chunks_mut(width).enumerate().for_each(scan);
    }
    sums.into_pyarray(py)
}

/// Leave stable category ordering and pairwise reduction over nodes to NumPy.
#[pyfunction]
fn level_set_gains<'py>(
    py: Python<'py>,
    cells: PyReadonlyArray3<'py, f64>,
    codes: PyReadonlyArray1<'py, i64>,
    totals: PyReadonlyArray2<'py, f64>,
    minimum: f64,
    l2: f64,
    require_all: bool,
) -> Bound<'py, PyArray2<f64>> {
    let cells = cells.as_array();
    let codes = codes.as_array();
    let totals = totals.as_array();
    let invalid = if require_all { f64::NEG_INFINITY } else { 0.0 };
    // Keep nodes contiguous for NumPy's sum(axis=0), as in _level_set_gains.
    let mut gains = Array2::zeros((codes.len(), totals.nrows()));
    for (i, row) in totals.rows().into_iter().enumerate() {
        let total = node_totals(row);
        let cell = |b: usize| [cells[[i, b, 0]], cells[[i, b, 1]], cells[[i, b, 2]]];
        let missing = cell(cells.shape()[1] - 1);
        let mut prefix = [0.0; 3];
        for (c, &b) in codes.iter().enumerate() {
            gains[[c, i]] = prefix_gain(
                &mut prefix,
                cell(b as usize),
                missing,
                total,
                minimum,
                l2,
                invalid,
            );
        }
    }
    gains.reversed_axes().into_pyarray(py)
}

// NumPy's float64 add.reduce on a single axis, including strided bin
// channels. The split at a multiple of eight and the tail order both matter.
fn pairwise(n: usize, value: impl Fn(usize) -> f64 + Copy) -> f64 {
    fn sum(n: usize, start: usize, at: impl Fn(usize) -> f64 + Copy) -> f64 {
        if n > 128 {
            let half = (n / 2) & !7;
            return sum(half, start, at) + sum(n - half, start + half, at);
        }
        let mut s = -0.0;
        let mut i = 0;
        if n >= 8 {
            let mut a: [f64; 8] = std::array::from_fn(|j| at(start + j));
            i = 8;
            while i + 8 <= n {
                for (j, slot) in a.iter_mut().enumerate() {
                    *slot += at(start + i + j);
                }
                i += 8;
            }
            s = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
        }
        for j in i..n {
            s += at(start + j);
        }
        s
    }
    0.0 + sum(n, 0, value)
}

// The reductions below are over contiguous bin tables. Python supplies the
// row reductions, which can exceed NumPy's iterator buffer.
type Line = (usize, f64, f64);

struct Candidate {
    center: f64,
    size: f64,
    product: f64,
    gain: f64,
    cross: Vec<f64>,
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn linear_steps(
    py: Python<'_>,
    codes: PyReadonlyArray2<'_, u16>,
    scores: PyReadonlyArray2<'_, f64>,
    groups: PyReadonlyArray2<'_, i64>,
    grad: PyReadonlyArray1<'_, f64>,
    hess: PyReadonlyArray1<'_, f64>,
    rows: PyReadonlyArray1<'_, i64>,
    inside: PyReadonlyArray1<'_, bool>,
    g_sum: f64,
    h_sum: f64,
    noise: f64,
    l2: f64,
    rate: f64,
    steps: usize,
    max_live: usize,
    straight_share: f64,
    n_groups: usize,
) -> PyResult<Option<Vec<Line>>> {
    let (m, n) = codes.as_array().dim();
    let width = scores.as_array().ncols();
    let codes = codes.as_slice()?;
    let scores = scores.as_slice()?;
    let groups = groups.as_slice()?;
    let grad = grad.as_slice()?;
    let hess = hess.as_slice()?;
    let rows = rows.as_slice()?;
    let inside = inside.as_slice()?;
    Ok(py.allow_threads(|| {
        let column = |j: usize| &codes[j * n..][..n];
        let score = |c: usize| &scores[c * width..][..width];
        let outside: Vec<_> = (0..n).filter(|&i| !inside[i]).collect();
        let mut hist = vec![[0.0; 4]; m * width];
        let build = |(j, bins): (usize, &mut [[f64; 4]])| {
            let col = column(j);
            for &r in rows {
                let i = r as usize;
                let bin = &mut bins[col[i] as usize];
                bin[0] += grad[i];
                bin[1] += hess[i];
            }
            for &i in &outside {
                let bin = &mut bins[col[i] as usize];
                bin[2] += grad[i];
                bin[3] += hess[i];
            }
        };
        if n * m < PARALLEL_MIN_CELLS || rayon::current_num_threads() == 1 {
            hist.chunks_mut(width).enumerate().for_each(build);
        } else {
            hist.par_chunks_mut(width).enumerate().for_each(build);
        }
        let bins = |j: usize| &hist[j * width..][..width];
        let mut candidates = Vec::with_capacity(2 * m);
        let mut live: Vec<_> = (0..2 * m).collect();
        for c in 0..2 * m {
            let b = bins(c % m);
            let s = score(c);
            let center = pairwise(width, |i| b[i][1] * s[i]) / h_sum;
            let spread = pairwise(width, |i| b[i][1] * s[i] * s[i]) - center * center * h_sum;
            let product = pairwise(width, |i| b[i][0] * s[i]) - g_sum * center;
            candidates.push(Candidate {
                center,
                // Inactive candidates still participate in zero-gain ties
                // at the first truncation, exactly as in np.argsort.
                size: if spread > 1e-6 * h_sum {
                    spread + l2
                } else {
                    0.
                },
                product,
                gain: 0.,
                cross: Vec::new(),
            });
        }

        let mut lines = Vec::new();
        let mut moved = vec![0.; n];
        let mut sums = vec![[0.; 2]; width];
        let mut grouped = vec![[0.; 2]; n_groups + 1];
        let mut weights = vec![0.; n];
        let mut per_bin = vec![0.; width];
        let mut first = true;
        while lines.len() < steps && !live.is_empty() {
            for &c in &live {
                let a = &mut candidates[c];
                a.gain = if a.size > 0. {
                    a.product * a.product / a.size
                } else {
                    0.
                };
                if !a.gain.is_finite() {
                    return None;
                }
            }
            // Stable truncation once, then first maximum in that same order.
            if first && 2 * m > max_live {
                live.sort_by(|&a, &b| candidates[b].gain.total_cmp(&candidates[a].gain));
                live.truncate(max_live);
            }
            first = false;
            let mut best = 0;
            for k in 1..live.len() {
                if candidates[live[k]].gain > candidates[live[best]].gain {
                    best = k;
                }
            }
            let c = live[best];
            let a = &candidates[c];
            if a.gain <= 0. {
                break;
            }
            let j = c % m;
            let col = column(j);
            let b = bins(j);
            let s = score(c);
            if !lines.is_empty() {
                sums.fill([0.; 2]);
                for i in 0..n {
                    sums[col[i] as usize][inside[i] as usize] += moved[i];
                }
            }
            let center = a.center;
            let slope = -a.product / a.size;
            let change = pairwise(width, |i| {
                let effect = slope * (s[i] - center);
                (b[i][2] + sums[i][0]) * effect + 0.5 * b[i][3] * effect * effect
            });
            grouped.fill([0.; 2]);
            for i in 0..width {
                let group = &mut grouped[groups[j * width + i] as usize];
                group[0] += b[i][0] + sums[i][1];
                group[1] += b[i][1];
            }
            let held: Vec<_> = grouped.iter().filter(|v| v[1] > 1e-9).collect();
            let explained = pairwise(held.len(), |i| held[i][0] * held[i][0] / held[i][1])
                - g_sum * g_sum / h_sum;
            let straight =
                a.gain - noise >= straight_share * (explained - (held.len() as f64 - 1.) * noise);
            if !(straight && change < 0.) {
                candidates[c].size = 0.;
                continue;
            }

            let slope = slope * rate;
            lines.push((c, slope, center));
            if lines.len() == steps {
                break;
            }
            for i in 0..n {
                let line = hess[i] * (s[col[i] as usize] - center);
                moved[i] += slope * line;
                weights[i] = if inside[i] { line } else { 0. };
            }
            // The order of live is fixed after the first truncation.
            if candidates[c].cross.is_empty() {
                let mut cross = Vec::with_capacity(live.len());
                for &q in &live {
                    per_bin.fill(0.);
                    for (&code, &w) in column(q % m).iter().zip(&weights) {
                        per_bin[code as usize] += w;
                    }
                    let other = score(q);
                    cross.push(pairwise(width, |i| per_bin[i] * other[i]));
                }
                candidates[c].cross = cross;
            }
            for (k, &q) in live.iter().enumerate() {
                candidates[q].product += slope * candidates[c].cross[k];
            }
        }
        Some(lines)
    }))
}

type Cell = [f64; 3];
type Histogram = Vec<Cell>;

struct LevelGrowth<'a> {
    columns: Vec<&'a [u16]>,
    features: &'a [i64],
    bins: &'a [i64],
    subsets: &'a [bool],
    grad: ArrayView1<'a, f64>,
    hess: ArrayView1<'a, f64>,
    width: usize,
    minimum: f64,
    l2: f64,
    smooth: f64,
    group: f64,
    limit: usize,
    strict: bool,
}

struct Rule {
    feature: usize,
    cut: usize,
    codes: Vec<usize>,
    score: f64,
}

fn totals(cells: &[Cell], l2: f64) -> Totals {
    let g = pairwise(cells.len(), |i| cells[i][0]);
    let h = pairwise(cells.len(), |i| cells[i][1]);
    let n = cells.iter().map(|c| c[2]).sum();
    (g, h, n, leaf_score(g, h, l2))
}

// Same layout and node numbering as _NodeStore, with bin indices in
// place of thresholds. An unsplit node still owns its rows.
struct TreeNode {
    split: Option<(usize, usize, Vec<usize>, f64, usize)>,
    rows: Vec<i64>,
}

impl LevelGrowth<'_> {
    fn histogram(&self, rows: &[i64]) -> Histogram {
        let mut h = vec![[0.0; 3]; self.columns.len() * self.width];
        let rows = ArrayView1::from(rows);
        let build = |(f, block): (usize, &mut [Cell])| {
            accumulate_feature(
                block.as_flattened_mut(),
                self.columns[f],
                &rows,
                &self.grad,
                &self.hess,
            );
        };
        if rows.len() * self.columns.len() < PARALLEL_MIN_CELLS || rayon::current_num_threads() == 1
        {
            h.chunks_mut(self.width).enumerate().for_each(build);
        } else {
            h.par_chunks_mut(self.width).enumerate().for_each(build);
        }
        h
    }

    // A sum of finite gains can overflow before a strict veto adds -inf.
    // Defer NaN argmax semantics to the Python loop in that case.
    fn scan(
        &self,
        level: &[(usize, Histogram)],
        totals: &[Totals],
        f: usize,
    ) -> Result<Option<Rule>, ()> {
        let k = self.bins[f] as usize;
        if k < 2 {
            return Ok(None);
        }
        let cells = |i: usize| &level[i].1[f * self.width..][..=k];
        let invalid = if self.strict { f64::NEG_INFINITY } else { 0.0 };
        let mut best = None;
        let mut score = 1e-12;
        if !self.subsets[f] {
            let mut sums = vec![0.0; k - 1];
            for (i, &total) in totals.iter().enumerate() {
                let row = cells(i);
                let mut prefix = [0.0; 3];
                for (b, sum) in sums.iter_mut().enumerate() {
                    *sum += prefix_gain(
                        &mut prefix,
                        row[b],
                        row[k],
                        total,
                        self.minimum,
                        self.l2,
                        invalid,
                    );
                }
            }
            for (cut, gain) in sums.into_iter().enumerate() {
                if gain.is_nan() {
                    return Err(());
                }
                if gain > score {
                    score = gain;
                    best = Some(Rule {
                        feature: f,
                        cut,
                        codes: Vec::new(),
                        score,
                    });
                }
            }
            return Ok(best);
        }

        // cells.sum(axis=0) pools in node order. Unlike the gains below,
        // the nodes are not the innermost dimension here.
        let mut pooled = vec![[0.0; 3]; k];
        for i in 0..level.len() {
            for (pool, cell) in pooled.iter_mut().zip(cells(i)) {
                for j in 0..3 {
                    pool[j] += cell[j];
                }
            }
        }
        let mut order: Vec<_> = (0..k).filter(|&b| pooled[b][2] >= self.group).collect();
        let limit = self.limit.min(order.len().saturating_sub(1));
        if limit == 0 {
            return Ok(None);
        }
        let ratio = |b: usize| pooled[b][0] / (pooled[b][1] + self.smooth);
        order.sort_by(|&a, &b| {
            let (a, b) = (ratio(a), ratio(b));
            a.partial_cmp(&b)
                .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
        });
        let mut prefixes = vec![[0.0; 3]; level.len()];
        let mut gains = vec![0.0; level.len()];
        for _ in 0..2 {
            prefixes.fill([0.0; 3]);
            for (cut, &b) in order[..limit].iter().enumerate() {
                for (i, &total) in totals.iter().enumerate() {
                    let row = cells(i);
                    gains[i] = prefix_gain(
                        &mut prefixes[i],
                        row[b],
                        row[k],
                        total,
                        self.minimum,
                        self.l2,
                        invalid,
                    );
                }
                let gain = pairwise(gains.len(), |i| gains[i]);
                if gain.is_nan() {
                    return Err(());
                }
                if gain > score {
                    score = gain;
                    best = Some(Rule {
                        feature: f,
                        cut,
                        codes: order[..=cut].to_vec(),
                        score,
                    });
                }
            }
            order.reverse();
        }
        Ok(best)
    }

    fn choose(&self, level: &[(usize, Histogram)], totals: &[Totals]) -> Result<Option<Rule>, ()> {
        let count = self.columns.len();
        let scan = |f| self.scan(level, totals, f);
        let choices: Result<Vec<_>, _> = if count * self.width * level.len() < PARALLEL_MIN_CELLS
            || rayon::current_num_threads() == 1
        {
            (0..count).map(scan).collect()
        } else {
            (0..count).into_par_iter().map(scan).collect()
        };
        // First maximum in active-feature order, numeric before sets.
        let mut best: Option<Rule> = None;
        for rule in choices?.into_iter().flatten() {
            if best.as_ref().is_none_or(|prev| {
                rule.score > prev.score
                    || (rule.score == prev.score && rule.codes.is_empty() && !prev.codes.is_empty())
            }) {
                best = Some(rule);
            }
        }
        if let Some(rule) = &mut best {
            rule.codes.sort_unstable();
        }
        Ok(best)
    }

    // split_at recomputes both sides on the winning feature, in sorted
    // bin order. Neither the scan totals nor the prefix gain can be reused.
    fn split_at(&self, hist: &[Cell], rule: &Rule) -> (f64, f64, f64) {
        let f = rule.feature;
        let cells = &hist[f * self.width..][..self.width];
        let (g, h, n, parent) = totals(cells, self.l2);
        let left = |j: usize| {
            let sum = if rule.codes.is_empty() {
                pairwise(rule.cut + 1, |b| cells[b][j])
            } else {
                pairwise(rule.codes.len(), |i| cells[rule.codes[i]][j])
            };
            sum + cells[self.bins[f] as usize][j]
        };
        let (gl, hl, nl) = (left(0), left(1), left(2));
        let gain = if hl.min(h - hl) + self.l2 > 0.0 {
            leaf_score(gl, hl, self.l2) + leaf_score(g - gl, h - hl, self.l2) - parent
        } else {
            f64::NEG_INFINITY
        };
        (gain, nl, n - nl)
    }

    fn grow(&self, root: &[i64], depth: usize, buffer: usize) -> Option<Vec<TreeNode>> {
        let mut nodes = vec![TreeNode {
            rows: root.to_vec(),
            split: None,
        }];
        let mut level = vec![(0, self.histogram(root))];
        let can_split = |n: usize| n as f64 >= 2.0 * self.minimum;
        for d in 0..depth {
            if level.is_empty() || level.iter().any(|(i, _)| !can_split(nodes[*i].rows.len())) {
                break;
            }
            if level.len() > buffer {
                return None;
            }
            let stats: Vec<_> = level
                .iter()
                .map(|(_, h)| totals(&h[..self.width], self.l2))
                .collect();
            if stats.iter().any(|t| !t.3.is_finite()) {
                return None;
            }
            let Some(rule) = self.choose(&level, &stats).ok()? else {
                break;
            };
            let f = rule.feature;
            let mut left = vec![false; self.bins[f] as usize + 1];
            if rule.codes.is_empty() {
                left[..=rule.cut].fill(true);
            } else {
                for &b in &rule.codes {
                    left[b] = true;
                }
            }
            left[self.bins[f] as usize] = true;
            let mut next = Vec::new();
            for (i, mut hist) in level {
                let (gain, nl, nr) = self.split_at(&hist, &rule);
                if !self.strict && (nl.min(nr) < self.minimum || gain == f64::NEG_INFINITY) {
                    next.push((i, hist));
                    continue;
                }
                let li = nodes.len();
                let mut l = Vec::with_capacity(nl as usize);
                let mut r = Vec::with_capacity(nr as usize);
                for row in std::mem::take(&mut nodes[i].rows) {
                    if left[self.columns[f][row as usize] as usize] {
                        l.push(row);
                    } else {
                        r.push(row);
                    }
                }
                nodes[i].split = Some((
                    self.features[f] as usize,
                    rule.cut,
                    rule.codes.clone(),
                    gain,
                    li,
                ));
                let can_l = self.strict || can_split(l.len());
                let can_r = self.strict || can_split(r.len());
                if d + 1 < depth && (can_l || can_r) {
                    let smaller_left = l.len() <= r.len();
                    let small = self.histogram(if smaller_left { &l } else { &r });
                    let need_sibling = if smaller_left { can_r } else { can_l };
                    if need_sibling {
                        for (parent, child) in hist.iter_mut().zip(&small) {
                            for j in 0..3 {
                                parent[j] -= child[j];
                            }
                        }
                    }
                    let (hl, hr) = if smaller_left {
                        (small, hist)
                    } else {
                        (hist, small)
                    };
                    if can_l {
                        next.push((li, hl));
                    }
                    if can_r {
                        next.push((li + 1, hr));
                    }
                }
                nodes.push(TreeNode {
                    rows: l,
                    split: None,
                });
                nodes.push(TreeNode {
                    rows: r,
                    split: None,
                });
            }
            level = next;
        }
        Some(nodes)
    }
}

type GrownTree<'py> = (
    Vec<(usize, usize, usize, Vec<usize>, f64, usize)>,
    Vec<(usize, Bound<'py, PyArray1<i64>>)>,
);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn grow_symmetric<'py>(
    py: Python<'py>,
    binned: PyReadonlyArray2<'py, u16>,
    grad: PyReadonlyArray1<'py, f64>,
    hess: PyReadonlyArray1<'py, f64>,
    rows: PyReadonlyArray1<'py, i64>,
    features: PyReadonlyArray1<'py, i64>,
    bins: PyReadonlyArray1<'py, i64>,
    subsets: PyReadonlyArray1<'py, bool>,
    width: usize,
    minimum: f64,
    l2: f64,
    smooth: f64,
    group: f64,
    limit: usize,
    strict: bool,
    depth: usize,
    buffer: usize,
) -> PyResult<Option<GrownTree<'py>>> {
    let matrix = binned.as_array();
    let features = features.as_slice()?;
    let data = binned.as_slice()?;
    if features.is_empty() || features.iter().any(|&f| f as usize >= matrix.nrows()) {
        return Ok(None);
    }
    let columns = features
        .iter()
        .map(|&f| &data[f as usize * matrix.ncols()..][..matrix.ncols()])
        .collect();
    let growth = LevelGrowth {
        columns,
        features,
        bins: bins.as_slice()?,
        subsets: subsets.as_slice()?,
        grad: grad.as_array(),
        hess: hess.as_array(),
        width,
        minimum,
        l2,
        smooth,
        group,
        limit,
        strict,
    };
    let rows = rows.as_slice()?;
    let Some(nodes) = py.allow_threads(|| growth.grow(rows, depth, buffer)) else {
        return Ok(None);
    };
    let mut splits = Vec::new();
    let mut leaves = Vec::new();
    for (i, node) in nodes.into_iter().enumerate() {
        if let Some((f, cut, codes, gain, left)) = node.split {
            splits.push((i, f, cut, codes, gain, left));
        } else {
            leaves.push((i, node.rows.into_pyarray(py)));
        }
    }
    Ok(Some((splits, leaves)))
}

/// Map IEEE bits to signed integer sort keys and back. Negative values
/// have reversed magnitude order, so flip their non-sign bits.
fn flip_negative(bits: i64) -> i64 {
    bits ^ ((bits >> 63) & i64::MAX)
}

fn thresholds(n: usize, value: impl Fn(usize) -> f64, qs: &[f64]) -> Option<Vec<f64>> {
    let mut cuts = Vec::new();
    for i in 1..n {
        if value(i) == value(i - 1) {
            continue;
        }
        if cuts.len() == qs.len() {
            // More than max_bins distinct values: use the same linspace
            // grid and the same two interpolation directions as _sorted_quantile.
            cuts.clear();
            for &q in qs {
                let at = (n - 1) as f64 * q;
                let j = at.floor() as usize;
                let t = at - j as f64;
                let a = value(j);
                let b = value(j + 1);
                let step = b - a;
                let cut = if t >= 0.5 {
                    b - step * (1.0 - t)
                } else {
                    a + step * t
                };
                if !cut.is_finite() || cut.to_bits() == (-0.0_f64).to_bits() {
                    return None;
                }
                cuts.push(cut);
            }
            cuts.sort_unstable_by(f64::total_cmp);
            cuts.dedup();
            break;
        }
        let midpoint = (value(i - 1) + value(i)) / 2.0;
        if !midpoint.is_finite() {
            return None;
        }
        cuts.push(midpoint);
    }
    cuts.shrink_to_fit();
    Some(cuts)
}

/// Mirror compute_bin_thresholds on the original NumPy linspace grid.
/// Non-finite arithmetic and ties between opposite signed zeros go back to
/// NumPy: its unstable sort determines which zero survives deduplication.
fn bin_column(col: ArrayView1<'_, f64>, qs: &[f64], out: &mut [u16]) -> Option<Vec<f64>> {
    let mut values = Vec::with_capacity(col.len());
    let mut zeros = 0;
    let indexed = col.len() <= u16::MAX as usize + 1;
    for (row, &x) in col.iter().enumerate() {
        if x.is_nan() {
            continue;
        }
        if x.is_infinite() {
            return None;
        }
        if x == 0.0 {
            zeros |= if x.is_sign_negative() { 1 } else { 2 };
        }
        let key = flip_negative(x.to_bits() as i64);
        values.push(if indexed {
            (key & !i64::from(u16::MAX)) | row as i64
        } else {
            key
        });
    }
    if zeros == 3 {
        return None;
    }
    values.sort_unstable();
    if indexed {
        // Keep the row in the low bits of each key, using the same scratch
        // as a plain sort. Check the full values: nearby floats can collide.
        let row = |i: usize| values[i] as u16 as usize;
        let value = |i: usize| col[row(i)];
        if (1..values.len()).all(|i| value(i - 1) <= value(i)) {
            let cuts = thresholds(values.len(), value, qs)?;
            if values.len() != col.len() {
                out.fill((cuts.len() + 1) as u16);
            }
            let mut bin = 0;
            for i in 0..values.len() {
                while bin < cuts.len() && cuts[bin] < value(i) {
                    bin += 1;
                }
                out[row(i)] = bin as u16;
            }
            return Some(cuts);
        }
        // A collision changed the order. Restore the full keys in place
        // and use the same search as columns too long for packed indices.
        for key in &mut values {
            *key = flip_negative(col[*key as u16 as usize].to_bits() as i64);
        }
        values.sort_unstable();
    }
    let cuts = thresholds(
        values.len(),
        |i| f64::from_bits(flip_negative(values[i]) as u64),
        qs,
    )?;
    for (&x, b) in col.iter().zip(out) {
        *b = if x.is_nan() {
            (cuts.len() + 1) as u16
        } else {
            cuts.partition_point(|&t| t < x) as u16
        };
    }
    Some(cuts)
}

#[pyfunction]
fn bin_extra_columns<'py>(
    py: Python<'py>,
    columns: PyReadonlyArray2<'py, f64>,
    qs: PyReadonlyArray1<'py, f64>,
    mut output: PyReadwriteArray2<'py, u16>,
) -> PyResult<Option<Vec<Bound<'py, PyArray1<f64>>>>> {
    let columns = columns.as_array();
    let qs = qs.as_slice()?;
    let n = columns.nrows();
    // Four u16 output columns pay for one f64 sort buffer. Bound scratch
    // space by the separate pair-bin matrix that this fused path avoids.
    let output = output.as_slice_mut()?;
    let cuts: Option<Vec<_>> = py.allow_threads(|| {
        output
            .par_chunks_mut(n)
            .with_min_len(4)
            .enumerate()
            .map(|(f, out)| bin_column(columns.column(f), qs, out))
            .collect()
    });
    Ok(cuts.map(|v| v.into_iter().map(|c| c.into_pyarray(py)).collect()))
}

type Split = (i64, i64, f64, i64, i64, Option<Vec<i64>>);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn find_best_split(
    hist: PyReadonlyArray3<'_, f64>,
    n_bins_per_feature: PyReadonlyArray1<'_, i64>,
    min_samples_leaf: i64,
    l2: f64,
    categorical_mask: PyReadonlyArray1<'_, bool>,
    cat_smooth: f64,
    min_data_per_group: i64,
    max_cat_threshold: i64,
) -> Option<Split> {
    let hist = hist.as_array();
    let n_bins = n_bins_per_feature.as_array();
    let cat_mask = categorical_mask.as_array();
    let n_features = hist.shape()[0];
    let n_bins_max = hist.shape()[1];

    // Node totals: every feature's bins partition the same rows.
    let mut g_total = 0.0;
    let mut h_total = 0.0;
    let mut n_total = 0.0;
    for b in 0..n_bins_max {
        g_total += hist[[0, b, 0]];
        h_total += hist[[0, b, 1]];
        n_total += hist[[0, b, 2]];
    }
    let parent_score = leaf_score(g_total, h_total, l2);
    let msl = min_samples_leaf as f64;

    let mut best: Option<Split> = None;
    let mut best_gain = 1e-12; // a split must strictly beat this

    // Numerical features: ordered-threshold scan, feature-major then
    // bin-minor — the same order as np.argmax over the (F, B) grid, so
    // tie-breaking matches the NumPy backend.
    for f in 0..n_features {
        if cat_mask[f] {
            continue;
        }
        let k = n_bins[f] as usize; // non-missing bins; missing bin sits at k
        if k < 2 {
            continue;
        }
        let miss_g = hist[[f, k, 0]];
        let miss_h = hist[[f, k, 1]];
        let miss_n = hist[[f, k, 2]];
        let mut cum_g = 0.0;
        let mut cum_h = 0.0;
        let mut cum_n = 0.0;
        for c in 0..(k - 1) {
            cum_g += hist[[f, c, 0]];
            cum_h += hist[[f, c, 1]];
            cum_n += hist[[f, c, 2]];
            let left_g = cum_g + miss_g;
            let left_h = cum_h + miss_h;
            let left_n = cum_n + miss_n;
            let right_n = n_total - left_n;
            if left_n < msl || right_n < msl {
                continue;
            }
            let gain = leaf_score(left_g, left_h, l2)
                + leaf_score(g_total - left_g, h_total - left_h, l2)
                - parent_score;
            if gain.is_finite() && gain > best_gain {
                best_gain = gain;
                best = Some((
                    f as i64,
                    c as i64,
                    gain,
                    left_n as i64,
                    right_n as i64,
                    None,
                ));
            }
        }
    }

    // Categorical features: gradient-sorted subset scan with the
    // high-cardinality guards (see the NumPy backend for the rationale).
    for f in 0..n_features {
        if !cat_mask[f] {
            continue;
        }
        if let Some(cand) = best_categorical_split(
            &hist,
            f,
            n_bins[f] as usize,
            g_total,
            h_total,
            n_total,
            parent_score,
            msl,
            l2,
            cat_smooth,
            min_data_per_group,
            max_cat_threshold,
            best_gain,
        ) {
            best_gain = cand.2;
            best = Some(cand);
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
fn best_categorical_split(
    hist: &ArrayView3<f64>,
    f: usize,
    k: usize,
    g_total: f64,
    h_total: f64,
    n_total: f64,
    parent_score: f64,
    msl: f64,
    l2: f64,
    cat_smooth: f64,
    min_data_per_group: i64,
    max_cat_threshold: i64,
    best_gain: f64,
) -> Option<Split> {
    let min_group = min_data_per_group.max(1) as f64;
    let mut present: Vec<usize> = (0..k).filter(|&b| hist[[f, b, 2]] >= min_group).collect();
    if present.len() < 2 {
        return None;
    }
    // Stable sort by smoothed Newton direction (ratios are finite since
    // hessian sums are non-negative and cat_smooth > 0).
    present.sort_by(|&a, &b| {
        let ra = hist[[f, a, 0]] / (hist[[f, a, 1]] + cat_smooth);
        let rb = hist[[f, b, 0]] / (hist[[f, b, 1]] + cat_smooth);
        ra.partial_cmp(&rb).expect("finite sort ratios")
    });

    let miss_g = hist[[f, k, 0]];
    let miss_h = hist[[f, k, 1]];
    let miss_n = hist[[f, k, 2]];
    let mut best: Option<Split> = None;
    let mut best_gain = best_gain;

    let reversed: Vec<usize> = present.iter().rev().cloned().collect();
    for order in [&present, &reversed] {
        let limit = (order.len() - 1).min(max_cat_threshold.max(0) as usize);
        let mut cum_g = 0.0;
        let mut cum_h = 0.0;
        let mut cum_n = 0.0;
        for (c, &bin) in order.iter().take(limit).enumerate() {
            cum_g += hist[[f, bin, 0]];
            cum_h += hist[[f, bin, 1]];
            cum_n += hist[[f, bin, 2]];
            let left_g = cum_g + miss_g;
            let left_h = cum_h + miss_h;
            let left_n = cum_n + miss_n;
            let right_n = n_total - left_n;
            if left_n < msl || right_n < msl {
                continue;
            }
            let gain = leaf_score(left_g, left_h, l2)
                + leaf_score(g_total - left_g, h_total - left_h, l2)
                - parent_score;
            if gain.is_finite() && gain > best_gain {
                best_gain = gain;
                let mut cats: Vec<i64> = order[..=c].iter().map(|&b| b as i64).collect();
                cats.sort_unstable();
                best = Some((
                    f as i64,
                    -1,
                    gain,
                    left_n as i64,
                    right_n as i64,
                    Some(cats),
                ));
            }
        }
    }
    best
}

/// Accumulate one leaf's fused statistics into its disjoint output chunks.
///
/// `gram_j`/`s_hz_j`/`gz_j`/`zmin_j`/`zmax_j` are this leaf's `(d*d)` / `d`
/// output slices (already zeroed / set to ±inf by the caller); the shared
/// `grad`/`hess`/`order`/`offsets`/`z_s` are read-only. Rows are visited in
/// leaf order, so the per-leaf accumulation order is identical whether this is
/// called serially or from a rayon worker — the parallel and serial branches
/// stay bitwise-identical.
#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_leaf(
    gram_j: &mut [f64],
    s_hz_j: &mut [f64],
    gz_j: &mut [f64],
    zmin_j: &mut [f64],
    zmax_j: &mut [f64],
    li: i64,
    d: usize,
    offsets: &ArrayView1<'_, i64>,
    order: &ArrayView1<'_, i64>,
    grad: &ArrayView1<'_, f64>,
    hess: &ArrayView1<'_, f64>,
    z_s: &[f64],
) {
    let l = li as usize;
    for idx in offsets[l]..offsets[l + 1] {
        let r = order[idx as usize] as usize;
        let g = grad[r];
        let h = hess[r];
        let row = &z_s[r * d..(r + 1) * d];
        for a in 0..d {
            let za = row[a];
            s_hz_j[a] += h * za;
            gz_j[a] += g * za;
            if za < zmin_j[a] {
                zmin_j[a] = za;
            }
            if za > zmax_j[a] {
                zmax_j[a] = za;
            }
            let hza = h * za;
            let grow = a * d;
            for b in a..d {
                gram_j[grow + b] += hza * row[b];
            }
        }
    }
    // Mirror the upper triangle.
    for a in 1..d {
        for b in 0..a {
            gram_j[a * d + b] = gram_j[b * d + a];
        }
    }
}

/// Pooled-multiclass variant of `accumulate_leaf`: the grad/hess for this leaf
/// come from column `c` of the row-major `(n_rows, n_classes)` matrices
/// (`g_s`/`h_s`), stride `kcls`. Identical per-leaf math and row order as the
/// scalar `accumulate_leaf`, so a pooled leaf's stats are bitwise-identical to
/// fitting that class on its own.
#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_leaf_mc(
    gram_j: &mut [f64],
    s_hz_j: &mut [f64],
    gz_j: &mut [f64],
    zmin_j: &mut [f64],
    zmax_j: &mut [f64],
    li: i64,
    c: usize,
    kcls: usize,
    d: usize,
    offsets: &ArrayView1<'_, i64>,
    order: &ArrayView1<'_, i64>,
    g_s: &[f64],
    h_s: &[f64],
    z_s: &[f64],
) {
    let l = li as usize;
    for idx in offsets[l]..offsets[l + 1] {
        let r = order[idx as usize] as usize;
        let g = g_s[r * kcls + c];
        let h = h_s[r * kcls + c];
        let row = &z_s[r * d..(r + 1) * d];
        for a in 0..d {
            let za = row[a];
            s_hz_j[a] += h * za;
            gz_j[a] += g * za;
            if za < zmin_j[a] {
                zmin_j[a] = za;
            }
            if za > zmax_j[a] {
                zmax_j[a] = za;
            }
            let hza = h * za;
            let grow = a * d;
            for b in a..d {
                gram_j[grow + b] += hza * row[b];
            }
        }
    }
    for a in 1..d {
        for b in 0..a {
            gram_j[a * d + b] = gram_j[b * d + a];
        }
    }
}

/// Fused per-leaf statistics for embedded-linear leaf fitting (Phase 11).
///
/// One pass over the rows (in leaf order) computes, per linear-eligible
/// leaf, everything the batched normal equations need except the LAPACK
/// solve: weighted Gram matrix, gradient projection, weighted embedding
/// sums, and the extrapolation-guard min/max. The per-leaf loop is rayon
/// leaf-parallel — each leaf writes disjoint output chunks and accumulates
/// its own rows in order, so results are bitwise-identical to a serial scan
/// regardless of thread count. Parallelizing across leaves (rather than
/// threading each small per-leaf BLAS Gram, which scales poorly) is the right
/// axis, so the Python caller routes embeddings up to `_NATIVE_STATS_MAX_DIM`
/// here and only falls back to BLAS for very wide ones.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn leaf_linear_stats<'py>(
    py: Python<'py>,
    z: PyReadonlyArray2<'py, f64>,
    grad: PyReadonlyArray1<'py, f64>,
    hess: PyReadonlyArray1<'py, f64>,
    order: PyReadonlyArray1<'py, i64>,
    offsets: PyReadonlyArray1<'py, i64>,
    linear: PyReadonlyArray1<'py, i64>,
) -> (
    Bound<'py, numpy::PyArray1<f64>>, // g_sum (n_leaves,)
    Bound<'py, numpy::PyArray1<f64>>, // h_sum (n_leaves,)
    Bound<'py, numpy::PyArray2<f64>>, // s_hz  (k, d)
    Bound<'py, PyArray3<f64>>,        // gram  (k, d, d)
    Bound<'py, numpy::PyArray2<f64>>, // gz    (k, d)
    Bound<'py, numpy::PyArray2<f64>>, // z_min (k, d)
    Bound<'py, numpy::PyArray2<f64>>, // z_max (k, d)
) {
    let z = z.as_array();
    let z_s = z.as_slice().expect("Z must be C-contiguous");
    let grad = grad.as_array();
    let hess = hess.as_array();
    let order = order.as_array();
    let offsets = offsets.as_array();
    let linear = linear.as_array();
    let d = z.shape()[1];
    let n_leaves = offsets.len() - 1;
    let k = linear.len();

    let mut g_sum = ndarray::Array1::<f64>::zeros(n_leaves);
    let mut h_sum = ndarray::Array1::<f64>::zeros(n_leaves);
    for l in 0..n_leaves {
        let (mut gs, mut hs) = (0.0, 0.0);
        for idx in offsets[l]..offsets[l + 1] {
            let r = order[idx as usize] as usize;
            gs += grad[r];
            hs += hess[r];
        }
        g_sum[l] = gs;
        h_sum[l] = hs;
    }

    let mut s_hz = ndarray::Array2::<f64>::zeros((k, d));
    let mut gram = Array3::<f64>::zeros((k, d, d));
    let mut gz = ndarray::Array2::<f64>::zeros((k, d));
    let mut z_min = ndarray::Array2::<f64>::from_elem((k, d), f64::INFINITY);
    let mut z_max = ndarray::Array2::<f64>::from_elem((k, d), f64::NEG_INFINITY);
    if d > 0 {
        let s_hz = s_hz.as_slice_mut().unwrap();
        let gram = gram.as_slice_mut().unwrap();
        let gz = gz.as_slice_mut().unwrap();
        let z_min = z_min.as_slice_mut().unwrap();
        let z_max = z_max.as_slice_mut().unwrap();
        let linear_s = linear
            .as_slice()
            .expect("linear indices must be C-contiguous");

        // Leaf-parallel: each leaf owns disjoint (d*d)/(d) output chunks and
        // reads the shared, immutable grad/hess/order/offsets/Z, so the rayon
        // and serial branches produce bitwise-identical per-leaf stats. Small
        // batches take the serial branch to dodge rayon's dispatch overhead
        // (same shape as build_histograms above). `order.len()` is the total
        // routed-row count (all leaves), a coarse proxy for per-leaf work.
        if k < 2 || order.len() * d < LEAF_PARALLEL_MIN_CELLS {
            gram.chunks_mut(d * d)
                .zip(s_hz.chunks_mut(d))
                .zip(gz.chunks_mut(d))
                .zip(z_min.chunks_mut(d))
                .zip(z_max.chunks_mut(d))
                .zip(linear_s.iter())
                .for_each(|(((((gram_j, s_hz_j), gz_j), zmin_j), zmax_j), &li)| {
                    accumulate_leaf(
                        gram_j, s_hz_j, gz_j, zmin_j, zmax_j, li, d, &offsets, &order, &grad,
                        &hess, z_s,
                    );
                });
        } else {
            gram.par_chunks_mut(d * d)
                .zip(s_hz.par_chunks_mut(d))
                .zip(gz.par_chunks_mut(d))
                .zip(z_min.par_chunks_mut(d))
                .zip(z_max.par_chunks_mut(d))
                .zip(linear_s.par_iter())
                .for_each(|(((((gram_j, s_hz_j), gz_j), zmin_j), zmax_j), &li)| {
                    accumulate_leaf(
                        gram_j, s_hz_j, gz_j, zmin_j, zmax_j, li, d, &offsets, &order, &grad,
                        &hess, z_s,
                    );
                });
        }
    }
    (
        g_sum.into_pyarray(py),
        h_sum.into_pyarray(py),
        s_hz.into_pyarray(py),
        gram.into_pyarray(py),
        gz.into_pyarray(py),
        z_min.into_pyarray(py),
        z_max.into_pyarray(py),
    )
}

/// Pooled fused per-leaf statistics across all K multiclass trees (Session 4).
///
/// Multiclass grows one tree per class per round; fitting each class's leaves
/// in a separate `leaf_linear_stats` call caps rayon at that tree's largest
/// leaf — and real softmax trees routinely put >50% of a class's rows in one
/// leaf, so per-class parallelism stalls near ~2x (one thread does the giant
/// leaf while the rest idle). Pooling every class's leaves into a single
/// parallel pass dilutes any one giant leaf to a small fraction of the total
/// work, keeping all cores busy. `grad`/`hess` are the `(n_rows, n_classes)`
/// matrices; `leaf_class[l]` selects leaf `l`'s column. Each leaf still
/// accumulates its own rows in order, so per-leaf output is bitwise-identical
/// to the per-class `leaf_linear_stats` — only the schedule changes. Outputs
/// are pooled (indexed by global leaf / global linear-leaf order); the Python
/// caller splits them back per class.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn leaf_linear_stats_mc<'py>(
    py: Python<'py>,
    z: PyReadonlyArray2<'py, f64>,
    grad: PyReadonlyArray2<'py, f64>,
    hess: PyReadonlyArray2<'py, f64>,
    order: PyReadonlyArray1<'py, i64>,
    offsets: PyReadonlyArray1<'py, i64>,
    linear: PyReadonlyArray1<'py, i64>,
    leaf_class: PyReadonlyArray1<'py, i64>,
) -> (
    Bound<'py, numpy::PyArray1<f64>>, // g_sum (n_leaves,)
    Bound<'py, numpy::PyArray1<f64>>, // h_sum (n_leaves,)
    Bound<'py, numpy::PyArray2<f64>>, // s_hz  (k, d)
    Bound<'py, PyArray3<f64>>,        // gram  (k, d, d)
    Bound<'py, numpy::PyArray2<f64>>, // gz    (k, d)
    Bound<'py, numpy::PyArray2<f64>>, // z_min (k, d)
    Bound<'py, numpy::PyArray2<f64>>, // z_max (k, d)
) {
    let z = z.as_array();
    let z_s = z.as_slice().expect("Z must be C-contiguous");
    let grad = grad.as_array();
    let g_s = grad.as_slice().expect("grad must be C-contiguous");
    let hess = hess.as_array();
    let h_s = hess.as_slice().expect("hess must be C-contiguous");
    let order = order.as_array();
    let offsets = offsets.as_array();
    let linear = linear.as_array();
    let leaf_class = leaf_class.as_array();
    let d = z.shape()[1];
    let kcls = grad.shape()[1]; // number of classes (row stride of grad/hess)
    let n_leaves = offsets.len() - 1;
    let k = linear.len();

    // Per-leaf g/h sums for every pooled leaf (cheap serial pass over routed rows).
    let mut g_sum = ndarray::Array1::<f64>::zeros(n_leaves);
    let mut h_sum = ndarray::Array1::<f64>::zeros(n_leaves);
    for l in 0..n_leaves {
        let c = leaf_class[l] as usize;
        let (mut gs, mut hs) = (0.0, 0.0);
        for idx in offsets[l]..offsets[l + 1] {
            let r = order[idx as usize] as usize;
            gs += g_s[r * kcls + c];
            hs += h_s[r * kcls + c];
        }
        g_sum[l] = gs;
        h_sum[l] = hs;
    }

    let mut s_hz = ndarray::Array2::<f64>::zeros((k, d));
    let mut gram = Array3::<f64>::zeros((k, d, d));
    let mut gz = ndarray::Array2::<f64>::zeros((k, d));
    let mut z_min = ndarray::Array2::<f64>::from_elem((k, d), f64::INFINITY);
    let mut z_max = ndarray::Array2::<f64>::from_elem((k, d), f64::NEG_INFINITY);
    if d > 0 && k > 0 {
        let s_hz = s_hz.as_slice_mut().unwrap();
        let gram = gram.as_slice_mut().unwrap();
        let gz = gz.as_slice_mut().unwrap();
        let z_min = z_min.as_slice_mut().unwrap();
        let z_max = z_max.as_slice_mut().unwrap();
        let linear_s = linear.as_slice().expect("linear indices C-contiguous");
        let lc_s = leaf_class.as_slice().expect("leaf_class C-contiguous");

        // Leaf-parallel across the *pooled* linear leaves (all classes at once),
        // so a single class's giant leaf no longer bounds the whole pass. Output
        // chunks are disjoint and each leaf reads only shared immutable inputs, so
        // the rayon and serial branches are bitwise-identical. `order.len()` is the
        // total routed-row count across all classes — a coarse work proxy.
        if k < 2 || order.len() * d < LEAF_PARALLEL_MIN_CELLS {
            gram.chunks_mut(d * d)
                .zip(s_hz.chunks_mut(d))
                .zip(gz.chunks_mut(d))
                .zip(z_min.chunks_mut(d))
                .zip(z_max.chunks_mut(d))
                .zip(linear_s.iter())
                .for_each(|(((((gram_j, s_hz_j), gz_j), zmin_j), zmax_j), &li)| {
                    let c = lc_s[li as usize] as usize;
                    accumulate_leaf_mc(
                        gram_j, s_hz_j, gz_j, zmin_j, zmax_j, li, c, kcls, d, &offsets, &order,
                        g_s, h_s, z_s,
                    );
                });
        } else {
            gram.par_chunks_mut(d * d)
                .zip(s_hz.par_chunks_mut(d))
                .zip(gz.par_chunks_mut(d))
                .zip(z_min.par_chunks_mut(d))
                .zip(z_max.par_chunks_mut(d))
                .zip(linear_s.par_iter())
                .for_each(|(((((gram_j, s_hz_j), gz_j), zmin_j), zmax_j), &li)| {
                    let c = lc_s[li as usize] as usize;
                    accumulate_leaf_mc(
                        gram_j, s_hz_j, gz_j, zmin_j, zmax_j, li, c, kcls, d, &offsets, &order,
                        g_s, h_s, z_s,
                    );
                });
        }
    }
    (
        g_sum.into_pyarray(py),
        h_sum.into_pyarray(py),
        s_hz.into_pyarray(py),
        gram.into_pyarray(py),
        gz.into_pyarray(py),
        z_min.into_pyarray(py),
        z_max.into_pyarray(py),
    )
}

/// Minimum `n_rows * d` work before fused leaf prediction goes parallel.
const PREDICT_PARALLEL_MIN: usize = 1 << 16;
/// Row block per rayon task in `predict_linear` (coarse enough to amortize
/// dispatch, fine enough to balance across cores).
const PREDICT_CHUNK: usize = 8192;

/// One row's scalar embedded-linear leaf output:
/// `bias[l] + sum_j z'[i,j] * weights[l,j]`, with `z'` the row optionally
/// clamped to the leaf's `[z_min, z_max]` extrapolation guard. Rows are
/// independent, so callers stay bitwise-identical serial vs parallel.
#[inline]
#[allow(clippy::too_many_arguments)]
fn predict_row(
    i: usize,
    d: usize,
    clip: bool,
    li_s: &[i64],
    z_s: &[f64],
    w_s: &[f64],
    b_s: &[f64],
    zmin_s: &[f64],
    zmax_s: &[f64],
) -> f64 {
    let l = li_s[i] as usize;
    let zr = &z_s[i * d..(i + 1) * d];
    let wr = &w_s[l * d..(l + 1) * d];
    let mut acc = b_s[l];
    if clip {
        let lo = &zmin_s[l * d..(l + 1) * d];
        let hi = &zmax_s[l * d..(l + 1) * d];
        for j in 0..d {
            acc += zr[j].clamp(lo[j], hi[j]) * wr[j];
        }
    } else {
        for j in 0..d {
            acc += zr[j] * wr[j];
        }
    }
    acc
}

/// Fused scalar embedded-linear leaf prediction (Session 4).
///
/// Replaces the NumPy `bias[leaf_idx] + einsum("ij,ij->i", Z, weights[leaf_idx])`
/// — whose `weights[leaf_idx]` materializes an `(n_rows, d)` gather — with one
/// rayon pass over rows that reads the small per-leaf weight/bias tables
/// (L1-resident) directly. This is the dominant cost of the multiclass training
/// `eval` F-update (and of prediction). `clip` applies the per-leaf
/// extrapolation guard (predict path); the training update passes `clip=false`.
/// Each output row is computed independently, so the serial and parallel
/// branches are bitwise-identical; results match the einsum to float noise
/// (per-row dot-product order), the project's leaf-predict allclose contract.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn predict_linear<'py>(
    py: Python<'py>,
    leaf_idx: PyReadonlyArray1<'py, i64>,
    z: PyReadonlyArray2<'py, f64>,
    bias: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray2<'py, f64>,
    z_min: PyReadonlyArray2<'py, f64>,
    z_max: PyReadonlyArray2<'py, f64>,
    clip: bool,
) -> Bound<'py, numpy::PyArray1<f64>> {
    let leaf_idx = leaf_idx.as_array();
    let li_s = leaf_idx.as_slice().expect("leaf_idx must be C-contiguous");
    let z = z.as_array();
    let z_s = z.as_slice().expect("Z must be C-contiguous");
    let bias = bias.as_array();
    let b_s = bias.as_slice().expect("bias must be C-contiguous");
    let weights = weights.as_array();
    let w_s = weights.as_slice().expect("weights must be C-contiguous");
    let zmin = z_min.as_array();
    let zmin_s = zmin.as_slice().expect("z_min must be C-contiguous");
    let zmax = z_max.as_array();
    let zmax_s = zmax.as_slice().expect("z_max must be C-contiguous");
    let n = leaf_idx.len();
    let d = z.shape()[1];

    let mut out = ndarray::Array1::<f64>::zeros(n);
    let out_s = out.as_slice_mut().unwrap();
    if n * d < PREDICT_PARALLEL_MIN {
        for (i, o) in out_s.iter_mut().enumerate() {
            *o = predict_row(i, d, clip, li_s, z_s, w_s, b_s, zmin_s, zmax_s);
        }
    } else {
        out_s
            .par_chunks_mut(PREDICT_CHUNK)
            .enumerate()
            .for_each(|(ci, oc)| {
                let base = ci * PREDICT_CHUNK;
                for (off, o) in oc.iter_mut().enumerate() {
                    *o = predict_row(base + off, d, clip, li_s, z_s, w_s, b_s, zmin_s, zmax_s);
                }
            });
    }
    out.into_pyarray(py)
}

/// Minimum row count before forest/tree routing goes parallel. Each row's
/// descent is independent and writes only its own output slot, so the rayon and
/// serial branches are bitwise-identical (integer leaf ids); the threshold only
/// trades dispatch latency. Below it the serial branch avoids rayon overhead.
const APPLY_PARALLEL_MIN: usize = 1 << 14;

/// Route one row from the root to its leaf and return the leaf id.
///
/// Mirrors `core/tree.py::Tree.apply` semantics exactly, including the override
/// precedence: a missing value (NaN) follows `missing_left` regardless of the
/// node kind; otherwise a categorical node (one with a non-empty
/// `cat_offsets` slice) routes left iff the raw code is in its left-category
/// set (`np.isin`, exact code equality), and a numeric node routes left iff
/// `x <= threshold`. The tree's flat arrays are the same ones `Tree` stores, so
/// `feature`/`left`/`right`/`leaf_id` are `i32` and `missing_left` is `bool`.
/// Leaves (`leaf_id >= 0`) terminate the descent and are never tested, so a
/// root-only tree returns `leaf_id[0]` immediately.
#[inline]
#[allow(clippy::too_many_arguments)]
fn route_row(
    i: usize,
    n_features: usize,
    x_s: &[f64],
    feature: &[i32],
    threshold: &[f64],
    left: &[i32],
    right: &[i32],
    leaf_id: &[i32],
    missing_left: &[bool],
    cat_offsets: &[i64],
    cat_values: &[f64],
) -> i64 {
    let mut node = 0usize;
    while leaf_id[node] < 0 {
        let f = feature[node] as usize;
        let x = x_s[i * n_features + f];
        let go_left = if x.is_nan() {
            missing_left[node]
        } else {
            let lo = cat_offsets[node] as usize;
            let hi = cat_offsets[node + 1] as usize;
            if hi > lo {
                // Categorical subset membership: exact code equality reproduces
                // NumPy's `np.isin(x, left_categories)` (codes are whole numbers
                // stored as f64; the subsets are small, so a linear scan wins).
                // `x` is never NaN here (the is_nan branch above handles it).
                cat_values[lo..hi].contains(&x)
            } else {
                x <= threshold[node]
            }
        };
        node = if go_left {
            left[node] as usize
        } else {
            right[node] as usize
        };
    }
    leaf_id[node] as i64
}

/// Native single-tree routing: leaf id per row over the raw feature matrix.
///
/// Replaces the NumPy level-synchronous router in `Tree.apply` (a Python loop
/// over tree depth, plus a per-level `np.unique` loop over categorical nodes)
/// with one rayon pass of independent per-row root-to-leaf descents over the
/// flat tree arrays. The post-PR #30 prediction-traversal benchmark
/// (`experiments/results/2026-06-24-prediction-traversal-bench.md`) showed this
/// routing is 60-100% of predict and the part that scales worst, so it is the
/// compiled target; leaf-output computation stays in NumPy/`predict_linear`.
///
/// Categorical nodes are described as a CSR over node order:
/// `cat_offsets` is `(n_nodes + 1)` and `cat_values[cat_offsets[i]..cat_offsets[i+1]]`
/// is node `i`'s left-category codes (empty for numeric nodes and leaves). The
/// result is **index-exact** with the NumPy path (integer leaf ids), so the two
/// are asserted equal in `tests/test_tree_routing_native.py`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn apply_tree<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    feature: PyReadonlyArray1<'py, i32>,
    threshold: PyReadonlyArray1<'py, f64>,
    left: PyReadonlyArray1<'py, i32>,
    right: PyReadonlyArray1<'py, i32>,
    leaf_id: PyReadonlyArray1<'py, i32>,
    missing_left: PyReadonlyArray1<'py, bool>,
    cat_offsets: PyReadonlyArray1<'py, i64>,
    cat_values: PyReadonlyArray1<'py, f64>,
) -> Bound<'py, PyArray1<i64>> {
    let x = x.as_array();
    let x_s = x.as_slice().expect("X must be C-contiguous");
    let n = x.shape()[0];
    let n_features = x.shape()[1];
    let feature = feature.as_array();
    let feature = feature.as_slice().expect("feature must be C-contiguous");
    let threshold = threshold.as_array();
    let threshold = threshold
        .as_slice()
        .expect("threshold must be C-contiguous");
    let left = left.as_array();
    let left = left.as_slice().expect("left must be C-contiguous");
    let right = right.as_array();
    let right = right.as_slice().expect("right must be C-contiguous");
    let leaf_id = leaf_id.as_array();
    let leaf_id = leaf_id.as_slice().expect("leaf_id must be C-contiguous");
    let missing_left = missing_left.as_array();
    let missing_left = missing_left
        .as_slice()
        .expect("missing_left must be C-contiguous");
    let cat_offsets = cat_offsets.as_array();
    let cat_offsets = cat_offsets
        .as_slice()
        .expect("cat_offsets must be C-contiguous");
    let cat_values = cat_values.as_array();
    let cat_values = cat_values
        .as_slice()
        .expect("cat_values must be C-contiguous");

    let mut out = ndarray::Array1::<i64>::zeros(n);
    let out_s = out.as_slice_mut().unwrap();
    if n < APPLY_PARALLEL_MIN {
        for (i, o) in out_s.iter_mut().enumerate() {
            *o = route_row(
                i,
                n_features,
                x_s,
                feature,
                threshold,
                left,
                right,
                leaf_id,
                missing_left,
                cat_offsets,
                cat_values,
            );
        }
    } else {
        out_s
            .par_chunks_mut(PREDICT_CHUNK)
            .enumerate()
            .for_each(|(ci, oc)| {
                let base = ci * PREDICT_CHUNK;
                for (off, o) in oc.iter_mut().enumerate() {
                    *o = route_row(
                        base + off,
                        n_features,
                        x_s,
                        feature,
                        threshold,
                        left,
                        right,
                        leaf_id,
                        missing_left,
                        cat_offsets,
                        cat_values,
                    );
                }
            });
    }
    out.into_pyarray(py)
}

#[pymodule]
fn repleafgbm_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(linear_steps, m)?)?;
    m.add_function(wrap_pyfunction!(grow_symmetric, m)?)?;
    m.add_function(wrap_pyfunction!(level_gains, m)?)?;
    m.add_function(wrap_pyfunction!(level_set_gains, m)?)?;
    m.add_function(wrap_pyfunction!(bin_extra_columns, m)?)?;
    m.add_function(wrap_pyfunction!(build_histograms, m)?)?;
    m.add_function(wrap_pyfunction!(partition_rows, m)?)?;
    m.add_function(wrap_pyfunction!(find_best_split, m)?)?;
    m.add_function(wrap_pyfunction!(leaf_linear_stats, m)?)?;
    m.add_function(wrap_pyfunction!(leaf_linear_stats_mc, m)?)?;
    m.add_function(wrap_pyfunction!(predict_linear, m)?)?;
    m.add_function(wrap_pyfunction!(apply_tree, m)?)?;
    Ok(())
}
