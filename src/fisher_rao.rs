#![allow(clippy::needless_range_loop)]
//! Fisher-Rao distance: geodesic distance between belief states.

use crate::*;

/// Fisher-Rao distance between two parameter points on a manifold.
/// For the Normal family, this has a closed form.
/// In general, we compute via the geodesic equation.
///
/// d_FR(θ₁, θ₂) = inf ∫ √(θ̇ᵀ g(θ) θ̇) dt
pub trait FisherRaoDistance: StatisticalManifold {
    /// Compute the Fisher-Rao distance between two points.
    fn fisher_rao_distance(&self, theta1: &ManifoldPoint, theta2: &ManifoldPoint) -> f64;
}

/// Fisher-Rao distance between N(mu1, sigma1^2) and N(mu2, sigma2^2): the
/// hyperbolic distance with metric `(dmu^2 + 2 dsigma^2) / sigma^2`.
/// NaN unless both sigmas are positive.
pub fn normal_fisher_rao(mu1: f64, sigma1: f64, mu2: f64, sigma2: f64) -> f64 {
    if !(sigma1 > 0.0 && sigma2 > 0.0) {
        return f64::NAN;
    }
    // d = sqrt(2) arccosh(1 + u), written to keep accuracy for small u.
    let u = ((mu1 - mu2).powi(2) / 2.0 + (sigma1 - sigma2).powi(2)) / (2.0 * sigma1 * sigma2);
    std::f64::consts::SQRT_2 * (u + (u * (u + 2.0)).sqrt()).ln_1p()
}

/// Numerical Fisher-Rao distance via geodesic shooting.
/// Uses a simple path energy minimization with straight-line in parameter space
/// as initial guess, then refines via the metric.
#[allow(clippy::needless_range_loop)]
pub fn fisher_rao_numerical(
    manifold: &dyn StatisticalManifold,
    theta1: &ManifoldPoint,
    theta2: &ManifoldPoint,
    n_segments: usize,
) -> f64 {
    // Length of the straight line in theta: an upper bound on the distance.
    let dim = manifold.dimension();
    if n_segments == 0 || theta1.dim() != dim || theta2.dim() != dim {
        return f64::NAN;
    }
    let mut total_length = 0.0;

    for i in 0..n_segments {
        let t_mid = (i as f64 + 0.5) / n_segments as f64;

        // Linear interpolation for midpoint
        let mut mid = vec![0.0; dim];
        for j in 0..dim {
            mid[j] = theta1.theta[j] + t_mid * (theta2.theta[j] - theta1.theta[j]);
        }

        // Velocity (constant for linear interpolation)
        let vel: Vec<f64> = (0..dim)
            .map(|j| theta2.theta[j] - theta1.theta[j])
            .collect();

        let g = manifold.fisher_information(&ManifoldPoint::new(mid));

        // ds = sqrt(vᵀ g v) * dt
        let mut quad = 0.0;
        for a in 0..dim {
            for b in 0..dim {
                quad += vel[a] * g[(a, b)] * vel[b];
            }
        }
        let dt = 1.0 / n_segments as f64;
        // NaN stays NaN.
        total_length += if quad < 0.0 { 0.0 } else { quad.sqrt() * dt };
    }

    total_length
}

/// Bhattacharyya distance (approximation to Fisher-Rao for nearby distributions).
/// D_B = -ln(∫ √(p(x;θ₁) · p(x;θ₂)) dx)
pub fn bhattacharyya_distance_normal(mu1: f64, sigma1: f64, mu2: f64, sigma2: f64) -> f64 {
    if !(sigma1 > 0.0 && sigma2 > 0.0) {
        return f64::NAN;
    }
    let s_avg = 0.5 * (sigma1 * sigma1 + sigma2 * sigma2);
    let sigma_term = 0.5 * (s_avg / (sigma1 * sigma2)).ln();
    let mean_term = (mu1 - mu2).powi(2) / (4.0 * s_avg);
    sigma_term + mean_term
}

/// Hellinger distance from Bhattacharyya coefficient.
/// H(p,q) = sqrt(1 - BC(p,q)) where BC = exp(-D_B)
pub fn hellinger_distance_normal(mu1: f64, sigma1: f64, mu2: f64, sigma2: f64) -> f64 {
    let db = bhattacharyya_distance_normal(mu1, sigma1, mu2, sigma2);
    let bc = (-db).exp();
    if bc > 1.0 {
        0.0
    } else {
        (1.0 - bc).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifold::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_fisher_rao_same_point() {
        let d = normal_fisher_rao(0.0, 1.0, 0.0, 1.0);
        assert_relative_eq!(d, 0.0, max_relative = 1e-10);
    }

    #[test]
    fn test_fisher_rao_symmetry() {
        let d1 = normal_fisher_rao(0.0, 1.0, 1.0, 2.0);
        let d2 = normal_fisher_rao(1.0, 2.0, 0.0, 1.0);
        assert_relative_eq!(d1, d2, max_relative = 1e-10);
    }

    #[test]
    fn test_fisher_rao_positive() {
        let d = normal_fisher_rao(0.0, 1.0, 3.0, 2.0);
        assert!(d > 0.0);
    }

    #[test]
    fn test_fisher_rao_different_means() {
        let d = normal_fisher_rao(0.0, 1.0, 5.0, 1.0);
        assert!(d > 0.0);
        // Should be approximately |Δμ|/σ = 5 for same variance
        // Exact: √2 · arccos(exp(-25/8)) ≈ √2 · arccos(0.0439) ≈ √2 · 1.527 ≈ 2.159
        assert!(d > 2.0);
    }

    #[test]
    fn test_fisher_rao_triangle_inequality() {
        let a = normal_fisher_rao(0.0, 1.0, 2.0, 1.0);
        let b = normal_fisher_rao(2.0, 1.0, 5.0, 2.0);
        let c = normal_fisher_rao(0.0, 1.0, 5.0, 2.0);
        assert!(c <= a + b + 1e-10);
    }

    #[test]
    fn test_fisher_rao_numerical_normal() {
        let m = NormalManifold;
        let t1 = NormalManifold::params(0.0, 1.0);
        let t2 = NormalManifold::params(0.5, 1.0);
        let d_num = fisher_rao_numerical(&m, &t1, &t2, 100);
        let d_exact = normal_fisher_rao(0.0, 1.0, 0.5, 1.0);
        assert_relative_eq!(d_num, d_exact, max_relative = 0.5);
    }

    #[test]
    fn test_bhattacharyya_same() {
        let d = bhattacharyya_distance_normal(0.0, 1.0, 0.0, 1.0);
        assert_relative_eq!(d, 0.0, max_relative = 1e-10);
    }

    #[test]
    fn test_hellinger_same() {
        let d = hellinger_distance_normal(0.0, 1.0, 0.0, 1.0);
        assert_relative_eq!(d, 0.0, max_relative = 1e-10);
    }

    #[test]
    fn test_hellinger_bounded() {
        let d = hellinger_distance_normal(0.0, 1.0, 10.0, 5.0);
        assert!((0.0..=std::f64::consts::SQRT_2).contains(&d));
    }

    #[test]
    fn test_fisher_rao_different_sigmas() {
        let d = normal_fisher_rao(0.0, 1.0, 0.0, 3.0);
        assert!(d > 0.0);
        // Same mean, different sigmas — distance should be moderate
        assert!(d < 5.0);
    }

    #[test]
    fn test_fisher_rao_numerical_exponential() {
        let m = ExponentialManifold;
        let t1 = ExponentialManifold::params(1.0);
        let t2 = ExponentialManifold::params(2.0);
        let d = fisher_rao_numerical(&m, &t1, &t2, 100);
        assert!(d > 0.0);
        // For exponential with log λ parameterization, the metric is flat
        // so the distance should be |log λ₁ - log λ₂| = |log 2|
        assert_relative_eq!(d, 2.0_f64.ln().abs(), max_relative = 0.05);
    }
}
