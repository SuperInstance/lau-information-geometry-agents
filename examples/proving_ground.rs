//! Proving-ground harness for `lau-information-geometry-agents`: runs the README quick-start workload
//! 10 times, asserting its checks every iteration, and prints a deterministic
//! iteration count plus measured wall time. Same count on every machine;
//! elapsed time is the measured part. See docs/THOR-PROVING-GROUND.md.
#![allow(unused_variables, unused_mut)]

use lau_information_geometry_agents::*;

fn main() {
    let iterations: u64 = 10;
    let start = std::time::Instant::now();
    let mut count_checksum: u64 = 0;
    for i in 0..iterations {
        count_checksum += i + 1;
        // Create a Normal distribution manifold N(μ, σ²) parameterized by (μ, log σ)
        let manifold = NormalManifold::new();
        let theta = NormalManifold::params(0.0, 1.0); // N(0, 1)

        // Fisher information matrix at this point
        let fisher = manifold.fisher_information(&theta);
        // g_μμ = 1, g_{logσ, logσ} = 2, off-diagonal = 0

        // Fisher-Rao distance between two Normal distributions
        let d = normal_fisher_rao(0.0, 1.0, 1.0, 1.0);
        // Distance between N(0,1) and N(1,1)

        // Natural gradient descent step
        let theta = NormalManifold::params(2.0, 0.5); // current belief
        let grad = vec![1.0, -0.5]; // Euclidean gradient
        let new_theta = natural_gradient_step(&manifold, &theta, &grad, 0.1);

        // Curvature of belief space: the Normal family has R = -1
        let k = scalar_curvature(&manifold, &theta);
        assert!((k + 1.0).abs() < 1e-4);

        // Jeffreys prior (uniform in Fisher metric): π(θ) ∝ √det(g)
        let log_prior = JeffreysPrior::log_unnormalized(&manifold, &theta);

        // Is a candidate metric a multiple of the Fisher metric?
        let candidate = 2.0 * fisher.clone(); // scaled Fisher
        assert!(verify_chentsov(&fisher, &candidate, 1e-10)); // proportional → passes

        // Create an agent and train with natural gradient
        let mut agent = BeliefAgent::new(theta, 0.1).with_adaptive_lr();
        agent.natural_gradient_update(&manifold, &grad);
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "proving_ground crate=lau-information-geometry-agents iterations={iterations} count_checksum={count_checksum} elapsed_ms={elapsed_ms:.3}"
    );
}
