# lau-information-geometry-agents

**Information geometry for agent belief spaces: Fisher metric, geodesics, natural gradient, Amari's dual connections, and Chentsov's uniqueness theorem.**

[![Rust](https://img.shields.io/badge/rust-2021-orange.svg)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A small special case: a handful of parametric families (Normal, categorical, Poisson, exponential, Beta, Gamma) with finite-difference or midpoint numerics. Nothing here proves Chentsov's theorem, computes general geodesics, or returns the full Riemann tensor. Unsupported cases give NaN.

## What This Does

This crate treats agent belief spaces as **statistical manifolds** — Riemannian manifolds where the metric is the Fisher information matrix. Learning can then be studied as motion on this manifold.

The crate provides:

- **Fisher information metric** — the natural distance between probability distributions
- **Fisher-Rao geodesic distance** — the "true" distance between beliefs (not KL divergence)
- **Natural gradient descent** — steepest descent that respects the geometry of belief space
- **Amari's α-connections** — a family of connections that includes the exponential (e-) and mixture (m-) connections
- **Chentsov's theorem** — the Fisher metric is the *unique* invariant metric on the probability simplex
- **Curvature-aware learning rates** — a heuristic: take smaller steps where the space is more curved

## Key Idea

Standard gradient descent treats all parameter directions equally. But on the probability simplex, moving 0.01 in probability mass from a low-probability event to a high-probability event is *not* the same as the reverse. The **Fisher information metric** captures this asymmetry:

```text
g_ij(θ) = E[∂ᵢ log p(x;θ) · ∂ⱼ log p(x;θ)]
```

The **natural gradient** `G⁻¹∇L` respects this geometry, giving the true steepest descent direction. And by **Chentsov's theorem**, the Fisher metric is the *only* metric on the probability simplex that is invariant under sufficient statistics (Markov morphisms). There is no other consistent choice.

## Install

Add to your `Cargo.toml`:

```toml
[dependencies]
lau-information-geometry-agents = { git = "https://github.com/SuperInstance/lau-information-geometry-agents" }
```

### Dependencies

- `nalgebra` — linear algebra (matrices, Cholesky, eigenvalues)
- `serde` / `serde_json` — serialization
- `rand` — random number generation

## Quick Start

```rust
use lau_information_geometry_agents::*;

// Create a Normal distribution manifold N(μ, σ²) parameterized by (μ, log σ)
let manifold = NormalManifold::new();
let theta = NormalManifold::params(0.0, 1.0);  // N(0, 1)

// Fisher information matrix at this point
let fisher = manifold.fisher_information(&theta);
// g_μμ = 1, g_{logσ, logσ} = 2, off-diagonal = 0

// Fisher-Rao distance between two Normal distributions
let d = normal_fisher_rao(0.0, 1.0, 1.0, 1.0);
// Distance between N(0,1) and N(1,1)

// Natural gradient descent step
let theta = NormalManifold::params(2.0, 0.5);  // current belief
let grad = vec![1.0, -0.5];                      // Euclidean gradient
let new_theta = natural_gradient_step(&manifold, &theta, &grad, 0.1);

// Curvature of belief space: the Normal family has R = -1
let k = scalar_curvature(&manifold, &theta);
assert!((k + 1.0).abs() < 1e-4);

// Jeffreys prior (uniform in Fisher metric): π(θ) ∝ √det(g)
let log_prior = JeffreysPrior::log_unnormalized(&manifold, &theta);

// Is a candidate metric a multiple of the Fisher metric?
let candidate = 2.0 * fisher.clone();  // scaled Fisher
assert!(verify_chentsov(&fisher, &candidate, 1e-10));  // proportional → passes

// Create an agent and train with natural gradient
let mut agent = BeliefAgent::new(theta, 0.1).with_adaptive_lr();
agent.natural_gradient_update(&manifold, &grad);
```

## API Reference

### Core Types

| Type | Description |
|------|-------------|
| `ManifoldPoint` | A point θ ∈ ℝⁿ on a statistical manifold (parameter vector) |
| `StatisticalManifold` | Trait: defines pdf, log_pdf, score, Fisher info, valid params |

### `manifold` — Concrete Statistical Manifolds

| Manifold | Parameterization | Dimension |
|----------|-----------------|-----------|
| `NormalManifold` | θ = (μ, log σ) | 2 |
| `DiagonalNormalManifold` | means, then log σ (density only for k = 1) | 2k |
| `CategoricalManifold` | logits, last class fixed at 0 | k - 1 |
| `ExponentialManifold`, `PoissonManifold` | log λ | 1 |
| `BetaManifold`, `GammaManifold` | (log α, log β) | 2 |
| More can be added by implementing `StatisticalManifold` | | |

```text
pub trait StatisticalManifold: Send + Sync {
    fn dimension(&self) -> usize;
    fn pdf(&self, x: f64, theta: &ManifoldPoint) -> f64;
    fn log_pdf(&self, x: f64, theta: &ManifoldPoint) -> f64;
    fn score(&self, x: f64, theta: &ManifoldPoint) -> Vec<f64>;  // ∂ log p / ∂θ
    fn fisher_information(&self, theta: &ManifoldPoint) -> DMatrix<f64>;
    fn valid_params(&self, theta: &ManifoldPoint) -> bool;
}
```

### `fisher_metric` — Fisher Information Metric

| Function | Description |
|----------|-------------|
| `fisher_metric_numerical(manifold, θ, x_min, x_max, n)` | Numerical integration of score outer product |
| `is_positive_definite(g)` | Check via Cholesky decomposition |
| `volume_element(g)` | √det(g) — Riemannian volume density |
| `fisher_trace(g)` | Total Fisher information content |
| `fisher_condition_number(g)` | Condition number of the metric tensor |

### `fisher_rao` — Fisher-Rao Geodesic Distance

The Fisher-Rao distance is the geodesic distance under the Fisher metric:

```text
d_FR(θ₁, θ₂) = inf ∫ √(θ̇ᵀ g(θ) θ̇) dt
```

| Function | Description |
|----------|-------------|
| `normal_fisher_rao(μ₁, σ₁, μ₂, σ₂)` | **Closed form** for Normal distributions: `√2 · arccosh(1 + (Δμ²/2 + Δσ²)/(2σ₁σ₂))` |
| `fisher_rao_numerical(manifold, θ₁, θ₂, n_segments)` | Length of the straight line in θ: an upper bound |

### `natural_gradient` — Natural Gradient Descent

The natural gradient is the steepest descent direction in the Fisher metric:

```text
∇̃L = G⁻¹ ∇L
```

| Function | Description |
|----------|-------------|
| `natural_gradient(fisher, euclidean_grad)` | Compute G⁻¹∇L (NaN if G is singular) |
| `natural_gradient_step(manifold, θ, grad, lr)` | Single descent step: `θ' = θ - η·G⁻¹∇L` |
| `riemannian_gradient_norm(fisher, grad)` | √(gᵀ G g) — true gradient magnitude |

### `alpha_connections` — Amari's α-Connections

A one-parameter family of affine connections on the statistical manifold:

```text
Γ^α_{ij,k} = E[(∂ᵢ∂ⱼ l + (1-α)/2 · ∂ᵢl · ∂ⱼl) · ∂ₖl]
```

| α | Connection | Name |
|---|-----------|------|
| +1 | Exponential (e-) | Dually flat for exponential families |
| 0 | Levi-Civita | Riemannian (metric) connection |
| -1 | Mixture (m-) | Dually flat for mixture families |

| Function | Description |
|----------|-------------|
| `alpha_christoffel_first_kind(manifold, θ, α, ...)` | Γ_{ij,k} as `out[k][(i, j)]` |
| `alpha_christoffel_second_kind(fisher, first_kind)` | Raised-index symbols Γ^k_{ij} |

### `dual_connections` — e-connection / m-connection Duality

The e-connection and m-connection are **dual** with respect to the Fisher metric:

```text
∂_k g_{ij} = Γ^{(e)}_{ki,j} + Γ^{(m)}_{kj,i}
```

| Type/Method | Description |
|-------------|-------------|
| `DualConnections::compute(manifold, θ, ...)` | Compute both e- and m-connection Christoffel symbols |
| `.verify_duality(manifold, θ, eps)` | Numerically verify the duality relation |
| `.e_christoffel` / `.m_christoffel` | The two connection tensors |

### `curvature` — Riemann Curvature of Belief Space

| Function | Description |
|----------|-------------|
| `riemann_curvature(manifold, θ, eps)` | Ricci tensor with one index raised, R^i_k (numerical; despite the name) |
| `scalar_curvature(manifold, θ)` | Scalar curvature R |
| `ricci_curvature_direction(manifold, θ, v)` | Ric(v,v) / g(v,v) |
| `sectional_curvature(..)` | Not supported: always NaN |

Sign convention: a sphere is positive. The Normal family has R = −1. The categorical simplex with 3 classes is part of a sphere of radius 2, with R = 1/2.

### `jeffreys_prior` — Jeffreys Prior

The unique reparameterization-invariant prior:

```text
π(θ) ∝ √det(g(θ))
```

| Method | Description |
|--------|-------------|
| `JeffreysPrior::unnormalized(manifold, θ)` | √det(g(θ)) |
| `JeffreysPrior::log_unnormalized(manifold, θ)` | ½ log det(g(θ)) |
| `JeffreysPrior::normalize_1d(...)` / `.normalize_2d(...)` | Estimate normalization constant |

### `chentsov` — Chentsov's Uniqueness Theorem

The Fisher information metric is the **unique** Riemannian metric on the statistical manifold that is invariant under all Markov morphisms (stochastic maps / sufficient statistics).

| Function | Description |
|----------|-------------|
| `verify_chentsov(fisher, candidate, tol)` | Check if a candidate metric is proportional to Fisher |
| `MarkovMorphism` | A column-stochastic matrix acting on probability vectors |
| `MarkovMorphism::merge_categories(n, i, j)` | Merge two categories into one |
| `.verify_fisher_invariance(fisher)` | True only for permutations; other maps are not tested |

### `monotonicity` — Information Monotonicity

Coarse-graining (data processing) can only reduce Fisher information:

```text
g_coarse ≤ g_full  (in Loewner order)
```

| Function | Description |
|----------|-------------|
| `verify_monotonicity(g_full, g_coarse)` | Compare traces, and Loewner order when sizes match |
| `coarse_grain_categorical(n, groups, probs)` | Aggregate categories |
| `fisher_coarse_grained(n, groups, probs)` | Fisher info after coarse-graining |

### `agent_learning` — Agents with Geometric Learning

| Type/Method | Description |
|-------------|-------------|
| `BeliefAgent::new(belief, lr)` | Create agent at a belief state with learning rate |
| `.with_adaptive_lr()` | Enable curvature-adaptive learning rates |
| `.natural_gradient_update(manifold, grad)` | Single natural gradient step |
| `.trajectory` | History of belief states |
| `.distance_traveled` | Sum of step lengths in the local Fisher metric |

Curvature-adaptive learning divides the rate by 1 + |R|. It is a heuristic.

## How It Works

### 1. Parameterize the Belief Space

Agent beliefs are probability distributions `p(x; θ)` parameterized by θ ∈ ℝⁿ. Different parameterizations give different geometries — the Fisher metric ensures the geometry is **intrinsic** (independent of parameterization, by Chentsov's theorem).

### 2. Compute the Fisher Metric

```text
g_ij(θ) = E[∂ᵢ log p(x;θ) · ∂ⱼ log p(x;θ)]
```

For Normal(μ, σ²) with θ = (μ, log σ):
```text
g = [1/σ²  0]
    [0      2]
```

### 3. Measure Belief Distances with Fisher-Rao

The geodesic distance between two beliefs is:
```text
d_FR = √2 · arccosh(1 + (Δμ²/2 + Δσ²) / (2σ₁σ₂))     (Normal family)
```

This is **not** KL divergence (which is not symmetric and not a true metric).

### 4. Optimize with Natural Gradient

Standard gradient descent treats all directions equally. Natural gradient:
```text
θ_{t+1} = θ_t - η · G⁻¹(θ_t) · ∇L(θ_t)
```
respects the geometry, giving faster and more stable convergence on curved manifolds.

### 5. Analyze Curvature

Scalar curvature of the belief manifold:
- R > 0: nearby geodesics close in (sphere-like)
- R < 0: nearby geodesics spread (saddle-like)
- R = 0: flat. A family that is flat for the e- or m-connection can still be curved in the Fisher metric

### 6. Use Jeffreys Prior for Bayesian Agents

The Jeffreys prior `π(θ) ∝ √det(g(θ))` is the unique prior that doesn't depend on how you parameterize the beliefs. It assigns more mass to regions with more "information resolution."

## The Math

### The Fisher Information Metric

For a parametric family {p(x;θ) : θ ∈ Θ ⊂ ℝⁿ}, the Fisher information matrix is:

```text
g_ij(θ) = ∫ ∂ᵢ log p(x;θ) · ∂ⱼ log p(x;θ) · p(x;θ) dx
         = -E[∂ᵢ∂ⱼ log p(x;θ)]
```

Properties:
- Symmetric positive definite
- Invariant under reparameterization (pullback)
- Determines the Cramér-Rao bound: Var(θ̂) ≥ G⁻¹

### Chentsov's Theorem (1972)

**Theorem**: The Fisher information metric is the unique Riemannian metric on the simplex Δₙ₋₁ = {p ∈ ℝⁿ : pᵢ ≥ 0, Σpᵢ = 1} that is invariant under all Markov morphisms (stochastic maps that coarse-grain the categories).

This is a profound uniqueness result: there is literally no other consistent choice of metric for probability distributions.

### Amari's α-Connections

The α-connection interpolates between three fundamental connections:

```text
Γ^α_{ij,k} = E[(∂ᵢ∂ⱼl + (1-α)/2 · ∂ᵢl · ∂ⱼl) · ∂ₖl]
```

- α = +1 (e-connection): flat for exponential families; natural parameters are affine coordinates
- α = -1 (m-connection): flat for mixture families; mixture parameters are affine coordinates
- α = 0 (Levi-Civita): the unique metric-compatible, torsion-free connection

The e-connection and m-connection are **dual**: `∂_k g_{ij} = Γ^{(e)}_{ki,j} + Γ^{(m)}_{kj,i}`.

### Natural Gradient (Amari, 1998)

The steepest descent direction on a Riemannian manifold (M, g) is:

```text
∇̃f = G⁻¹∇f
```

This follows from minimizing `df(v) = ∇f · v` subject to `||v||_g = 1`, i.e., `vᵀ G v = 1`.

### Jeffreys Prior

```text
π(θ) ∝ √det(g(θ))
```

This is the volume density of the Fisher metric. It is:
- Reparameterization-invariant
- Uniform in the intrinsic geometry
- The "uninformative" prior that doesn't favor any parameterization

### Information Monotonicity

If T is a coarse-graining map (Markov kernel), then:

```text
Fisher(Tθ) ≤ Fisher(θ)  (in Loewner order)
```

You cannot create information by processing data. This is the geometric version of the data processing inequality.

## Project Structure

```text
src/
├── lib.rs              # Crate root: ManifoldPoint, StatisticalManifold trait, re-exports
├── manifold.rs         # Concrete manifolds
├── fisher_metric.rs    # Fisher information matrix computation and properties
├── fisher_rao.rs       # Fisher-Rao geodesic distance (closed form + numerical)
├── natural_gradient.rs # Natural gradient descent: G⁻¹∇L
├── alpha_connections.rs # Amari's α-connections (Christoffel symbols)
├── dual_connections.rs # e-/m-connection duality
├── curvature.rs        # Ricci and scalar curvature
├── jeffreys_prior.rs   # Jeffreys prior: √det(g)
├── chentsov.rs         # Proportionality and Markov maps
├── monotonicity.rs     # Information monotonicity under coarse-graining
└── agent_learning.rs   # BeliefAgent with natural gradient + adaptive learning rates
```

## Version history

See CHANGELOG.md and crates.io.

## Limitations

This is a 0.x research-grade crate: the API may change between minor versions, and it has not been independently audited. Where results are numerical, they are computed in floating point with tolerances, so validate against your own references before relying on them in production.

## Links

- API docs: https://docs.rs/lau-information-geometry-agents
- crates.io: https://crates.io/crates/lau-information-geometry-agents
- Sibling crate: [lau-hodge-theory](https://crates.io/crates/lau-hodge-theory)
- Sibling crate: [lau-algebraic-geometry](https://crates.io/crates/lau-algebraic-geometry)
- Sibling crate: [lau-category-theory](https://crates.io/crates/lau-category-theory)
- Sibling crate: [lau-dg-algebra](https://crates.io/crates/lau-dg-algebra)

## License

MIT
