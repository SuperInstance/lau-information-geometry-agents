# Changelog

## 0.2.0

Breaking: several answers and three signatures change.

- Categorical and Poisson `pdf` and `log_pdf` are NaN for a NaN outcome.
- Christoffel symbols are rank three (`Vec<DMatrix>`), not summed into a matrix;
  parallel transport uses the indices.
- Normal Fisher-Rao distance is the hyperbolic distance.
- Scalar curvature is computed from the Riemann tensor (Normal: -1).
- Categorical Fisher information is in logit coordinates; Poisson information is
  `lambda`; Beta and Gamma scores had the wrong sign; `ln Gamma` below 1/2 was wrong.
- `alpha_divergence` follows Amari's argument order.
- Belief averaging moves toward consensus by `weight`.
- `merge_categories` keeps total probability.
- Unsupported geodesics and sectional curvature give NaN.
- Shape mismatches and invalid input give NaN or `false` instead of a panic.
