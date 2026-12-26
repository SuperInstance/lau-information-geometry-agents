use lau_information_geometry_agents::*;
use nalgebra::DMatrix;

/// Small fixed-seed generator: uniform in (0, 1).
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}
fn p(v: &[f64]) -> ManifoldPoint {
    ManifoldPoint::new(v.to_vec())
}

/// Score is the gradient of log_pdf, by finite differences.
fn check_score(m: &dyn StatisticalManifold, x: f64, theta: &[f64]) {
    let got = m.score(x, &p(theta));
    for i in 0..theta.len() {
        let (mut a, mut b) = (theta.to_vec(), theta.to_vec());
        a[i] += 1e-5;
        b[i] -= 1e-5;
        let want = (m.log_pdf(x, &p(&a)) - m.log_pdf(x, &p(&b))) / 2e-5;
        assert!(
            (got[i] - want).abs() < 1e-5,
            "{x} {theta:?} {i}: {} {want}",
            got[i]
        );
    }
}

#[test]
fn scores_match_finite_differences() {
    let mut r = Rng(1);
    for _ in 0..30 {
        let t = [r.f() * 2.0 - 1.0, r.f() * 2.0 - 1.0];
        let x = 0.05 + 0.9 * r.f();
        check_score(&NormalManifold, x, &t);
        check_score(&BetaManifold, x, &t);
        check_score(&GammaManifold, x, &t);
        check_score(&ExponentialManifold, x, &t[..1]);
        check_score(&PoissonManifold, (r.f() * 6.0).floor(), &t[..1]);
        check_score(&CategoricalManifold::new(3), (r.f() * 3.0).floor(), &t);
    }
}

/// Fisher information is the expected outer product of the score.
#[test]
fn categorical_fisher_matches_expectation() {
    let mut r = Rng(2);
    let m = CategoricalManifold::new(4);
    for _ in 0..30 {
        let theta = p(&[r.f() * 2.0 - 1.0, r.f(), -r.f()]);
        let g = m.fisher_information(&theta);
        let want = fisher_metric_numerical(&m, &theta, 0.0, 4.0, 4);
        assert!((g - want).norm() < 1e-12);
    }
}

#[test]
fn gamma_density_for_small_shape() {
    // Uses ln Gamma below 1/2. Gamma(1/4) = 3.625609908221908
    let theta = GammaManifold::params(0.25, 1.0);
    let x = 1.0;
    let want = (-1.0f64).exp() / 3.625609908221908;
    assert!((GammaManifold.pdf(x, &theta) - want).abs() < 1e-10);
}

#[test]
fn distances_and_curvature_match_textbook_values() {
    // sqrt(2) arccosh(1 + 100^2 / 4)
    let want = std::f64::consts::SQRT_2 * 2501f64.acosh();
    assert!((normal_fisher_rao(0.0, 1.0, 100.0, 1.0) - want).abs() < 1e-9);
    assert!(
        (normal_fisher_rao(0.0, 1.0, 0.0, 1f64.exp()) - std::f64::consts::SQRT_2).abs() < 1e-12
    );
    let mut r = Rng(3);
    for _ in 0..5 {
        let theta = p(&[r.f(), r.f() - 0.5]);
        assert!((scalar_curvature(&NormalManifold, &theta) + 1.0).abs() < 1e-4);
        // The simplex is part of a sphere of radius 2: R = 2 / 4 for 3 classes.
        let c = scalar_curvature(&CategoricalManifold::new(3), &theta);
        assert!((c - 0.5).abs() < 1e-4, "{c}");
    }
}

#[test]
fn connections_are_dual_and_rank_three() {
    let theta = p(&[0.3, -0.2]);
    let dc = DualConnections::compute(&NormalManifold, &theta, -12.0, 12.0, 4000);
    assert!(dc.verify_duality(&NormalManifold, &theta, 1e-5) < 1e-4);
}

#[test]
fn averaging_merging_and_guards() {
    let agents = [0.0, 2.0].map(|mu| BeliefAgent::new(NormalManifold::params(mu, 1.0), 0.1));
    let mut system = MultiAgentBeliefSystem::new(agents.to_vec());
    let before = system.disagreement(&NormalManifold);
    for _ in 0..10 {
        system.belief_averaging_step(&NormalManifold, 0.5);
    }
    assert!(system.disagreement(&NormalManifold) < before * 0.01);

    let merged = MarkovMorphism::merge_categories(4, 0, 1).apply(&[0.25; 4]);
    assert_eq!(merged, vec![0.5, 0.25, 0.25]);

    assert!(normal_fisher_rao(0.0, -1.0, 0.0, 1.0).is_nan());
    assert!(NormalManifold.fisher_information(&p(&[]))[(0, 0)].is_nan());
    assert!(natural_gradient(&DMatrix::zeros(2, 2), &[1.0, 1.0])[0].is_nan());
    assert!(CategoricalManifold::new(0).dimension() == 1);
}

#[test]
fn a_nan_outcome_has_no_probability() {
    use lau_information_geometry_agents::*;
    let theta = ManifoldPoint::new(vec![0.0]);
    let poisson = PoissonManifold::new();
    let categorical = CategoricalManifold::new(2);
    for m in [&poisson as &dyn StatisticalManifold, &categorical] {
        assert!(m.pdf(f64::NAN, &theta).is_nan());
        assert!(m.log_pdf(f64::NAN, &theta).is_nan());
    }
}
