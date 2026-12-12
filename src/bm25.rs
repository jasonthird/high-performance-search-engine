//! BM25 scoring implemented from scratch.
//!
//! score(D, Q) = sum over query terms q of:
//!     idf(q) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))

pub const K1: f32 = 1.2;
pub const B: f32 = 0.75;

/// idf = ln(1 + (N - df + 0.5) / (df + 0.5))
///
/// Always positive, even when a term appears in every document. `df` is
/// clamped to `N`: segmented indexes count tombstoned postings in `df` but
/// only live documents in `N`, and an unclamped `df > N` would drive the
/// formula negative, breaking the positive-score upper bounds that
/// Block-Max WAND and MaxScore pruning rely on.
pub fn idf(num_docs: usize, df: usize) -> f32 {
    let n = num_docs as f32;
    let df = df.min(num_docs) as f32;
    (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
}

/// BM25 contribution of a single term occurrence profile within one document.
///
/// Contract: `idf` is finite and non-negative, `avg_doc_len` is finite and
/// strictly positive. Degenerate inputs (`tf == 0`, non-positive/non-finite
/// `idf` or `avg_doc_len`) return `0.0` instead of `NaN`/`inf`.
///
/// Written with `tf` and `doc_len` each appearing once in `f64` (`1 + norm / tf`)
/// so every IEEE-754 step is monotone: `tf1 <= tf2` and `doc_len1 >= doc_len2`
/// provably imply `term_contribution(..., tf1, doc_len1, ...) <= term_contribution(..., tf2, doc_len2, ...)`,
/// eliminating `f32` rounding inversions where a lower `tf` could otherwise
/// exceed the `max_tf` block/list upper bound.
pub fn term_contribution(idf: f32, tf: u32, doc_len: u32, avg_doc_len: f32) -> f32 {
    if tf == 0 || !idf.is_finite() || idf <= 0.0 || !avg_doc_len.is_finite() || avg_doc_len <= 0.0 {
        return 0.0;
    }
    let idf = idf as f64;
    let tf = tf as f64;
    let k1 = K1 as f64;
    let b = B as f64;
    let norm = k1 * (1.0 - b + b * doc_len as f64 / avg_doc_len as f64);
    (idf * (k1 + 1.0) / (1.0 + norm / tf)) as f32
}

/// Safe `f32` upper bound on [`term_contribution`] for any posting with
/// `tf <= max_tf` and `doc_len >= min_doc_len`.
pub fn term_contribution_upper_bound(
    idf: f32,
    max_tf: u32,
    min_doc_len: u32,
    avg_doc_len: f32,
) -> f32 {
    let raw = term_contribution(idf, max_tf, min_doc_len, avg_doc_len);
    if raw.is_finite() && raw > 0.0 {
        raw.next_up()
    } else {
        raw
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idf_matches_formula() {
        // N = 100, df = 10 -> ln(1 + 90.5 / 10.5)
        let expected = (1.0f32 + 90.5 / 10.5).ln();
        assert!((idf(100, 10) - expected).abs() < 1e-6);
    }

    #[test]
    fn idf_positive_even_for_ubiquitous_terms() {
        assert!(idf(100, 100) > 0.0);
        assert!(idf(1, 1) > 0.0);
    }

    #[test]
    fn idf_stays_positive_when_df_exceeds_live_docs() {
        // Segmented indexes count tombstoned postings in df but only live
        // docs in N; a doc updated three times gives df=4 against N=1.
        assert!(idf(1, 4) > 0.0);
        assert!(idf(0, 7) > 0.0);
    }

    #[test]
    fn idf_decreases_with_document_frequency() {
        assert!(idf(1000, 1) > idf(1000, 10));
        assert!(idf(1000, 10) > idf(1000, 500));
    }

    #[test]
    fn term_contribution_matches_formula() {
        let idf = 2.0;
        let tf = 3u32;
        let doc_len = 120u32;
        let avg = 100.0f32;
        let expected = idf * (3.0 * (K1 + 1.0)) / (3.0 + K1 * (1.0 - B + B * 120.0 / 100.0));
        assert!((term_contribution(idf, tf, doc_len, avg) - expected).abs() < 1e-6);
    }

    #[test]
    fn term_contribution_increases_with_tf_and_saturates() {
        let c1 = term_contribution(1.5, 1, 100, 100.0);
        let c2 = term_contribution(1.5, 2, 100, 100.0);
        let c100 = term_contribution(1.5, 100, 100, 100.0);
        assert!(c2 > c1);
        // Saturation: contribution is bounded by idf * (k1 + 1).
        assert!(c100 < 1.5 * (K1 + 1.0));
    }

    #[test]
    fn term_contribution_penalizes_long_docs() {
        let short = term_contribution(1.5, 2, 50, 100.0);
        let long = term_contribution(1.5, 2, 400, 100.0);
        assert!(short > long);
    }

    #[test]
    fn term_contribution_is_monotone_at_high_tf() {
        // High-tf sweep covering adversarial pairs (including 3733/3734 under
        // K1=1.2, B=0.75 and 3321/3322 under K1=0.9, B=0.4) that could invert
        // in naive f32 `tf*(k1+1)/(tf+norm)`.
        let idf_val = idf(2, 2);
        let mut prev = 0.0f32;
        for tf in [
            1u32, 10, 100, 1000, 3321, 3322, 3733, 3734, 5000, 100_000, u32::MAX,
        ] {
            let cur = term_contribution(idf_val, tf, 5000, 5000.0);
            assert!(cur >= prev, "tf={tf}: cur={cur} < prev={prev}");
            let bound = term_contribution_upper_bound(idf_val, tf, 5000, 5000.0);
            assert!(bound >= cur, "tf={tf}: bound={bound} < cur={cur}");
            prev = cur;
        }
        // Degenerate inputs never return NaN/inf.
        assert_eq!(term_contribution(idf_val, 0, 0, 0.0), 0.0);
        assert_eq!(term_contribution(idf_val, 5, 0, 0.0), 0.0);
        assert_eq!(term_contribution(0.0, 5, 10, 10.0), 0.0);
        assert_eq!(term_contribution_upper_bound(idf_val, 5, 0, f32::NAN), 0.0);
    }
}
