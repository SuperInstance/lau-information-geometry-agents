//! # lau-information-geometry-agents
//!
//! Information geometry treats agent belief spaces as statistical manifolds equipped
//! with the Fisher information metric. Learning is geodesic motion, and the curvature
//! of the belief manifold determines how hard learning is.
//!
//! ## Core Concepts
//!
//! - **Fisher Information Metric**: The natural Riemannian metric on probability distributions
//! - **Fisher-Rao Distance**: Geodesic distance between belief states
//! - **Natural Gradient**: Steepest descent in the Fisher metric (not Euclidean)
//! - **Amari's α-connections**: Family of affine connections generalizing Levi-Civita
//! - **Dual Connections**: e-connection (exponential) and m-connection (mixture) are dual
//! - **Curvature of Belief Space**: Positive = easy learning, negative = hard learning
//! - **Jeffreys Prior**: Uniform measure in the Fisher metric
//! - **Chentsov's Theorem**: Fisher metric is the unique invariant metric on the probability simplex
//!
//! # Example
//!
//! ```
//! //! Basic example for `lau-information-geometry-agents`, from the README quick-start (verified as a doctest where the crate includes it).
//! #![allow(unused_variables, unused_mut)]
//!
//! use lau_information_geometry_agents::*;
//!
//! fn main() {
//!     // Create a Normal distribution manifold N(μ, σ²) parameterized by (μ, log σ)
//!     let manifold = NormalManifold::new();
//!     let theta = NormalManifold::params(0.0, 1.0); // N(0, 1)
//!
//!     // Fisher information matrix at this point
//!     let fisher = manifold.fisher_information(&theta);
//!     // g_μμ = 1, g_{logσ, logσ} = 2, off-diagonal = 0
//!
//!     // Fisher-Rao distance between two Normal distributions
//!     let d = normal_fisher_rao(0.0, 1.0, 1.0, 1.0);
//!     // Distance between N(0,1) and N(1,1)
//!
//!     // Natural gradient descent step
//!     let theta = NormalManifold::params(2.0, 0.5); // current belief
//!     let grad = vec![1.0, -0.5]; // Euclidean gradient
//!     let new_theta = natural_gradient_step(&manifold, &theta, &grad, 0.1);
//!
//!     // Curvature of belief space: the Normal family has R = -1
//!     let k = scalar_curvature(&manifold, &theta);
//!     assert!((k + 1.0).abs() < 1e-4);
//!
//!     // Jeffreys prior (uniform in Fisher metric): π(θ) ∝ √det(g)
//!     let log_prior = JeffreysPrior::log_unnormalized(&manifold, &theta);
//!
//!     // Is a candidate metric a multiple of the Fisher metric?
//!     let candidate = 2.0 * fisher.clone(); // scaled Fisher
//!     assert!(verify_chentsov(&fisher, &candidate, 1e-10)); // proportional → passes
//!
//!     // Create an agent and train with natural gradient
//!     let mut agent = BeliefAgent::new(theta, 0.1).with_adaptive_lr();
//!     agent.natural_gradient_update(&manifold, &grad);
//!     println!("lau-information-geometry-agents basic example ok");
//! }
//! ```
//!

pub mod agent_learning;
pub mod alpha_connections;
pub mod chentsov;
pub mod curvature;
pub mod dual_connections;
pub mod fisher_metric;
pub mod fisher_rao;
pub mod jeffreys_prior;
pub mod manifold;
pub mod monotonicity;
pub mod natural_gradient;

pub use agent_learning::*;
pub use alpha_connections::*;
pub use chentsov::*;
pub use curvature::*;
pub use dual_connections::*;
pub use fisher_metric::*;
pub use fisher_rao::*;
pub use jeffreys_prior::*;
pub use manifold::*;
pub use monotonicity::*;
pub use natural_gradient::*;

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// A point on a statistical manifold, parameterized by θ ∈ ℝⁿ
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifoldPoint {
    /// Parameter vector θ
    pub theta: Vec<f64>,
}

impl ManifoldPoint {
    pub fn new(theta: Vec<f64>) -> Self {
        Self { theta }
    }

    pub fn dim(&self) -> usize {
        self.theta.len()
    }

    pub fn to_dvector(&self) -> DVector<f64> {
        DVector::from_vec(self.theta.clone())
    }
}

impl From<Vec<f64>> for ManifoldPoint {
    fn from(theta: Vec<f64>) -> Self {
        Self::new(theta)
    }
}

/// A parametric family of probability distributions forming a statistical manifold
pub trait StatisticalManifold: Send + Sync {
    /// Dimension of the parameter space
    fn dimension(&self) -> usize;

    /// Probability density p(x; θ)
    fn pdf(&self, x: f64, theta: &ManifoldPoint) -> f64;

    /// Log-probability log p(x; θ)
    fn log_pdf(&self, x: f64, theta: &ManifoldPoint) -> f64 {
        self.pdf(x, theta).ln()
    }

    /// Score function: ∂/∂θᵢ log p(x; θ)
    fn score(&self, x: f64, theta: &ManifoldPoint) -> Vec<f64>;

    /// Fisher information matrix g_ij(θ) = E[∂ᵢ log p · ∂ⱼ log p]
    fn fisher_information(&self, theta: &ManifoldPoint) -> DMatrix<f64>;

    /// Sample from p(x; θ) — optional, default panics
    fn sample(&self, _theta: &ManifoldPoint, _rng: &mut dyn rand::RngCore) -> f64 {
        f64::NAN // sampling is not implemented
    }

    /// Check if parameters are valid
    fn valid_params(&self, theta: &ManifoldPoint) -> bool;
}

/// Convert Fisher info to nalgebra matrix
pub fn fisher_to_nalgebra(fisher: &[Vec<f64>]) -> DMatrix<f64> {
    let n = fisher.len();
    // A missing entry is NaN, not a panic.
    DMatrix::from_fn(n, n, |i, j| fisher[i].get(j).copied().unwrap_or(f64::NAN))
}

#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctests;
