#![allow(clippy::needless_range_loop)]
//! Amari's α-connections: a one-parameter family of affine connections on statistical manifolds.
//!
//! The α-connection generalizes the Levi-Civita connection (α=0):
//! - α = +1: exponential (e-) connection
//! - α = -1: mixture (m-) connection
//! - α = 0: Levi-Civita (metric) connection
//!
//! The α-connection coefficients are:
//! Γ^α_{ij,k} = E[(∂ᵢ∂ⱼ l + (1-α)/2 · ∂ᵢl · ∂ⱼl) · ∂ₖl]
//! where l = log p(x;θ)

use crate::*;
use nalgebra::DMatrix;

/// Christoffel symbols of the first kind, `Gamma_{ij,k} = out[k][(i, j)]`, by
/// midpoint integration over `[x_min, x_max]`. All NaN for no samples or more
/// than 16 parameters.
pub fn alpha_christoffel_first_kind(
    manifold: &dyn StatisticalManifold,
    theta: &ManifoldPoint,
    alpha: f64,
    x_min: f64,
    x_max: f64,
    n_samples: usize,
) -> Vec<DMatrix<f64>> {
    let dim = manifold.dimension().min(16);
    if theta.dim() != manifold.dimension()
        || n_samples == 0
        || (x_max - x_min).is_nan()
        || x_max <= x_min
    {
        return vec![DMatrix::from_element(dim, dim, f64::NAN); dim];
    }
    let dx = (x_max - x_min) / n_samples as f64;
    let mut gamma = vec![DMatrix::zeros(dim, dim); dim];
    let c = (1.0 - alpha) / 2.0;
    let eps = 1e-5;
    for i in 0..n_samples {
        let x = x_min + (i as f64 + 0.5) * dx;
        let p = manifold.pdf(x, theta);
        if p <= 1e-300 {
            continue;
        }
        let score = manifold.score(x, theta);
        for a in 0..dim {
            let (mut plus, mut minus) = (theta.clone(), theta.clone());
            plus.theta[a] += eps;
            minus.theta[a] -= eps;
            let (up, down) = (manifold.score(x, &plus), manifold.score(x, &minus));
            for b in 0..dim {
                // d_a d_b log p + (1 - alpha)/2 d_a log p d_b log p
                let conn = (up[b] - down[b]) / (2.0 * eps) + c * score[a] * score[b];
                for k in 0..dim {
                    gamma[k][(a, b)] += conn * score[k] * p * dx;
                }
            }
        }
    }
    gamma
}

/// Raise the last index: `Gamma^k_{ij} = sum_l g^{kl} Gamma_{ij,l}`.
/// All NaN if the metric is singular or the shapes differ.
pub fn alpha_christoffel_second_kind(
    fisher: &DMatrix<f64>,
    gamma_first: &[DMatrix<f64>],
) -> Vec<DMatrix<f64>> {
    let d = gamma_first.len();
    let nan = vec![DMatrix::from_element(d.min(16), d.min(16), f64::NAN); d.min(16)];
    if d > 16 || fisher.shape() != (d, d) || gamma_first.iter().any(|g| g.shape() != (d, d)) {
        return nan;
    }
    let Some(inverse) = fisher.clone().try_inverse() else {
        return nan;
    };
    (0..d)
        .map(|k| {
            (0..d).fold(DMatrix::zeros(d, d), |sum, l| {
                sum + &gamma_first[l] * inverse[(k, l)]
            })
        })
        .collect()
}

/// One Euler step of parallel transport: `V^k - dt Gamma^k_{ij} v^i V^j`.
pub fn parallel_transport_alpha(
    gamma_second: &[DMatrix<f64>],
    velocity: &[f64],
    vector: &[f64],
    dt: f64,
) -> Vec<f64> {
    let d = vector.len();
    if velocity.len() != d
        || gamma_second.len() != d
        || gamma_second.iter().any(|g| g.shape() != (d, d))
    {
        return vec![f64::NAN; d];
    }
    (0..d)
        .map(|k| {
            let mut correction = 0.0;
            for i in 0..d {
                for j in 0..d {
                    correction += gamma_second[k][(i, j)] * velocity[i] * vector[j];
                }
            }
            vector[k] - correction * dt
        })
        .collect()
}

/// The alpha-geodesic where it is a straight line in `theta`: `alpha = 1`
/// (e-geodesic) with `theta` the natural parameter, as for the categorical and
/// Poisson families here. Other `alpha` are not supported and give NaN between
/// the end points.
pub fn alpha_geodesic(
    theta1: &ManifoldPoint,
    theta2: &ManifoldPoint,
    alpha: f64,
    t: f64,
) -> ManifoldPoint {
    if t == 0.0 {
        theta1.clone()
    } else if t == 1.0 {
        theta2.clone()
    } else if (alpha - 1.0).abs() < 1e-10 {
        crate::dual_connections::e_geodesic(theta1, theta2, t)
    } else {
        ManifoldPoint::new(vec![f64::NAN; theta1.dim()])
    }
}

/// Compute the α-divergence between two distributions:
/// D_α(p||q) = 4/(1-α²) [1 - ∫ p^{(1+α)/2} q^{(1-α)/2} dx]
pub fn alpha_divergence(
    manifold: &dyn StatisticalManifold,
    theta_p: &ManifoldPoint,
    theta_q: &ManifoldPoint,
    alpha: f64,
    x_min: f64,
    x_max: f64,
    n_samples: usize,
) -> f64 {
    if (alpha - 1.0).abs() < 1e-10 || (alpha + 1.0).abs() < 1e-10 {
        return f64::NAN; // limit case
    }

    let dx = (x_max - x_min) / n_samples as f64;
    // Amari and Nagaoka: 4/(1-a^2) (1 - int p^((1-a)/2) q^((1+a)/2)),
    // so a -> -1 tends to KL(p || q).
    let a = (1.0 - alpha) / 2.0;
    let b = (1.0 + alpha) / 2.0;
    if n_samples == 0 {
        return f64::NAN;
    }

    let mut integral = 0.0;
    for i in 0..n_samples {
        let x = x_min + (i as f64 + 0.5) * dx;
        let p = manifold.pdf(x, theta_p);
        let q = manifold.pdf(x, theta_q);
        if p > 0.0 && q > 0.0 {
            integral += p.powf(a) * q.powf(b) * dx;
        }
    }

    4.0 / (1.0 - alpha * alpha) * (1.0 - integral)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifold::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_alpha_geodesic_endpoints() {
        let t1 = ManifoldPoint::new(vec![0.0, 0.0]);
        let t2 = ManifoldPoint::new(vec![1.0, 2.0]);

        let at_0 = alpha_geodesic(&t1, &t2, 0.0, 0.0);
        assert_relative_eq!(at_0.theta[0], 0.0, max_relative = 1e-10);
        assert_relative_eq!(at_0.theta[1], 0.0, max_relative = 1e-10);

        let at_1 = alpha_geodesic(&t1, &t2, 0.0, 1.0);
        assert_relative_eq!(at_1.theta[0], 1.0, max_relative = 1e-10);
        assert_relative_eq!(at_1.theta[1], 2.0, max_relative = 1e-10);
    }

    #[test]
    fn test_alpha_geodesic_midpoint() {
        let t1 = ManifoldPoint::new(vec![0.0]);
        let t2 = ManifoldPoint::new(vec![2.0]);
        // The alpha = 0 geodesic is not a straight line in theta.
        let mid = alpha_geodesic(&t1, &t2, 0.0, 0.5);
        assert!(mid.theta[0].is_nan());
    }

    #[test]
    fn test_e_geodesic() {
        let t1 = ManifoldPoint::new(vec![0.0, 0.0]);
        let t2 = ManifoldPoint::new(vec![2.0, 4.0]);
        let mid = alpha_geodesic(&t1, &t2, 1.0, 0.5);
        assert_relative_eq!(mid.theta[0], 1.0, max_relative = 1e-10);
        assert_relative_eq!(mid.theta[1], 2.0, max_relative = 1e-10);
    }

    #[test]
    fn test_m_geodesic() {
        let t1 = ManifoldPoint::new(vec![0.0, 0.0]);
        let t2 = ManifoldPoint::new(vec![2.0, 4.0]);
        // Not the straight line in theta, and not supported.
        let mid = alpha_geodesic(&t1, &t2, -1.0, 0.5);
        assert!(mid.theta[0].is_nan());
    }

    #[test]
    fn test_alpha_divergence_same_distribution() {
        let m = NormalManifold;
        let theta = NormalManifold::params(0.0, 1.0);
        let d = alpha_divergence(&m, &theta, &theta, 0.5, -10.0, 10.0, 1000);
        assert_relative_eq!(d, 0.0, max_relative = 0.05);
    }

    #[test]
    fn test_alpha_divergence_positive() {
        let m = NormalManifold;
        let t1 = NormalManifold::params(0.0, 1.0);
        let t2 = NormalManifold::params(1.0, 1.0);
        let d = alpha_divergence(&m, &t1, &t2, 0.5, -10.0, 10.0, 1000);
        assert!(d > 0.0);
    }

    #[test]
    fn test_christoffel_flat_manifold() {
        // Exponential with log λ has flat Fisher metric (g = 1)
        let m = ExponentialManifold;
        let theta = ExponentialManifold::params(1.0);
        let gamma = alpha_christoffel_first_kind(&m, &theta, 0.0, 0.01, 20.0, 500);
        // For flat metric, Christoffel symbols should be ~0
        assert!(gamma[0][(0, 0)].abs() < 0.1);
    }

    #[test]
    fn test_parallel_transport_preserves_norm_approx() {
        let gamma = vec![DMatrix::zeros(2, 2); 2]; // flat space
        let vel = vec![1.0, 0.0];
        let v = vec![0.0, 1.0];
        let transported = parallel_transport_alpha(&gamma, &vel, &v, 0.1);
        assert_relative_eq!(transported[0], 0.0, max_relative = 1e-10);
        assert_relative_eq!(transported[1], 1.0, max_relative = 1e-10);
    }

    #[test]
    fn test_alpha_divergence_symmetry_alpha0() {
        // D_0 should satisfy D_0(p||q) = D_0(q||p) for Hellinger-like symmetry
        let m = NormalManifold;
        let t1 = NormalManifold::params(0.0, 1.0);
        let t2 = NormalManifold::params(1.0, 2.0);
        let d_pq = alpha_divergence(&m, &t1, &t2, 0.0, -10.0, 10.0, 2000);
        let d_qp = alpha_divergence(&m, &t2, &t1, 0.0, -10.0, 10.0, 2000);
        // α=0 divergence is symmetric
        assert_relative_eq!(d_pq, d_qp, max_relative = 0.05);
    }
}
