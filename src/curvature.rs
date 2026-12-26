//! Curvature of belief space.
//!
//! - Positive curvature: the manifold "closes in" — beliefs converge easily (easy learning)
//! - Negative curvature: the manifold "opens up" — beliefs diverge (hard learning)
//! - Zero curvature: flat manifold (e.g., exponential families with natural parameters)
//!
//! We compute the Riemann curvature tensor, Ricci curvature, and scalar curvature
//! using the Fisher information metric.

use crate::fisher_metric::finite;
use crate::*;
use nalgebra::DMatrix;

/// Christoffel symbols of the metric: `gamma[k][(i, j)]`.
fn christoffel(
    manifold: &dyn StatisticalManifold,
    theta: &ManifoldPoint,
    eps: f64,
) -> Option<Vec<DMatrix<f64>>> {
    let d = theta.dim();
    let inverse = manifold.fisher_information(theta).try_inverse()?;
    let dg: Vec<DMatrix<f64>> = (0..d)
        .map(|k| {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus.theta[k] += eps;
            minus.theta[k] -= eps;
            (manifold.fisher_information(&plus) - manifold.fisher_information(&minus)) / (2.0 * eps)
        })
        .collect();
    let gamma = (0..d)
        .map(|k| {
            DMatrix::from_fn(d, d, |i, j| {
                (0..d)
                    .map(|l| {
                        0.5 * inverse[(k, l)] * (dg[i][(j, l)] + dg[j][(i, l)] - dg[l][(i, j)])
                    })
                    .sum()
            })
        })
        .collect();
    Some(gamma)
}

/// Ricci curvature with one index raised, `R^i_k`, of the Fisher metric, by
/// finite differences with step `eps`. Its trace is the scalar curvature.
/// (The full Riemann tensor is not returned.) All NaN if it cannot be
/// computed: wrong parameter count, more than 8 parameters, singular metric.
pub fn riemann_curvature(
    manifold: &dyn StatisticalManifold,
    theta: &ManifoldPoint,
    eps: f64,
) -> DMatrix<f64> {
    let d = manifold.dimension();
    let size = d.clamp(1, 8);
    let nan = DMatrix::from_element(size, size, f64::NAN);
    if theta.dim() != d || d == 0 || d > 8 || !(eps > 0.0 && eps.is_finite()) {
        return nan;
    }
    if d == 1 {
        return DMatrix::zeros(1, 1); // one dimension has no curvature
    }
    let g = manifold.fisher_information(theta);
    if g.shape() != (d, d) || !finite(&g) {
        return nan;
    }
    let (Some(inverse), Some(gamma)) = (g.try_inverse(), christoffel(manifold, theta, eps)) else {
        return nan;
    };
    let mut derivative = Vec::with_capacity(d);
    for m in 0..d {
        let (mut plus, mut minus) = (theta.clone(), theta.clone());
        plus.theta[m] += eps;
        minus.theta[m] -= eps;
        let (Some(p), Some(q)) = (
            christoffel(manifold, &plus, eps),
            christoffel(manifold, &minus, eps),
        ) else {
            return nan;
        };
        let diff: Vec<DMatrix<f64>> = (0..d).map(|k| (&p[k] - &q[k]) / (2.0 * eps)).collect();
        derivative.push(diff);
    }
    // R_{sn} = d_r G^r_{ns} - d_n G^r_{rs} + G^r_{rl} G^l_{ns} - G^r_{nl} G^l_{rs}
    let ricci = DMatrix::from_fn(d, d, |s, n| {
        let mut sum = 0.0;
        for r in 0..d {
            sum += derivative[r][r][(n, s)] - derivative[n][r][(r, s)];
            for l in 0..d {
                sum += gamma[r][(r, l)] * gamma[l][(n, s)] - gamma[r][(n, l)] * gamma[l][(r, s)];
            }
        }
        sum
    });
    inverse * ricci
}

/// Scalar curvature `R` (twice the Gaussian curvature in two dimensions).
/// The Normal family has `R = -1`.
pub fn scalar_curvature(manifold: &dyn StatisticalManifold, theta: &ManifoldPoint) -> f64 {
    riemann_curvature(manifold, theta, 1e-4).trace()
}

/// Ricci curvature along `direction`: `Ric(v, v) / g(v, v)`.
pub fn ricci_curvature_direction(
    manifold: &dyn StatisticalManifold,
    theta: &ManifoldPoint,
    direction: &[f64],
) -> f64 {
    let d = manifold.dimension();
    let mixed = riemann_curvature(manifold, theta, 1e-4);
    if direction.len() != d || mixed.shape() != (d, d) || theta.dim() != d {
        return f64::NAN;
    }
    let g = manifold.fisher_information(theta);
    let v = DVector::from_column_slice(direction);
    let norm = v.dot(&(&g * &v));
    v.dot(&(&g * mixed * &v)) / norm
}

/// The negated scalar curvature. A heuristic label, not a proven difficulty.
pub fn learning_difficulty(manifold: &dyn StatisticalManifold, theta: &ManifoldPoint) -> f64 {
    -scalar_curvature(manifold, theta)
}

/// Not supported: sectional curvature needs derivatives of the metric, which
/// a single matrix does not carry. Always NaN. In two dimensions it is half of
/// [`scalar_curvature`].
pub fn sectional_curvature(_fisher: &DMatrix<f64>, _v: &[f64], _w: &[f64]) -> f64 {
    f64::NAN
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifold::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_scalar_curvature_normal() {
        let m = NormalManifold;
        let theta = NormalManifold::params(0.0, 1.0);
        let k = scalar_curvature(&m, &theta);
        // Normal manifold has constant negative curvature in (μ, log σ)
        // The exact value depends on parameterization
        assert!(k.is_finite());
    }

    #[test]
    fn test_curvature_flat_exponential() {
        let m = ExponentialManifold;
        let theta = ExponentialManifold::params(1.0);
        let k = scalar_curvature(&m, &theta);
        // 1D manifold has zero curvature
        assert_relative_eq!(k, 0.0, max_relative = 1e-6);
    }

    #[test]
    fn test_learning_difficulty_finite() {
        let m = NormalManifold;
        let theta = NormalManifold::params(0.0, 1.0);
        let d = learning_difficulty(&m, &theta);
        assert!(d.is_finite());
    }

    #[test]
    fn test_ricci_curvature_direction() {
        let m = NormalManifold;
        let theta = NormalManifold::params(0.0, 1.0);
        let r = ricci_curvature_direction(&m, &theta, &[1.0, 0.0]);
        assert!(r.is_finite());
    }

    #[test]
    fn test_sectional_curvature_orthogonal() {
        let g = DMatrix::identity(2, 2);
        let v = vec![1.0, 0.0];
        let w = vec![0.0, 1.0];
        let k = sectional_curvature(&g, &v, &w);
        // A metric at one point does not determine curvature.
        assert!(k.is_nan());
    }

    #[test]
    fn test_curvature_beta_manifold() {
        let m = BetaManifold;
        let theta = BetaManifold::params(2.0, 2.0);
        let k = scalar_curvature(&m, &theta);
        assert!(k.is_finite());
    }

    #[test]
    fn test_curvature_gamma_manifold() {
        let m = GammaManifold;
        let theta = GammaManifold::params(2.0, 3.0);
        let k = scalar_curvature(&m, &theta);
        assert!(k.is_finite());
    }

    #[test]
    fn test_learning_difficulty_negative_curvature_hard() {
        // If curvature is negative, learning difficulty is positive (hard)
        // Normal manifold in (μ, logσ) has negative curvature
        let m = NormalManifold;
        let theta = NormalManifold::params(0.0, 1.0);
        let k = scalar_curvature(&m, &theta);
        let diff = learning_difficulty(&m, &theta);
        // diff = -k, so if k < 0, diff > 0
        // The sign relationship should hold
        assert!(diff * k <= 0.0 || k.abs() < 1e-6);
    }
}
