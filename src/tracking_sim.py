import numpy as np
from nonlinear_filters import f_ct, h_radar, wrap_angle


def simulate_polar_tracking(
    n_steps: int = 80,
    dt: float = 0.5,
    omega: float = 0.08,
    process_std: float = 0.15,
    range_std: float = 1.6,
    bearing_std_deg: float = 5.0,
    seed: int = 42,
) -> dict:
  """Simula un objetivo 2D con giro coordinado y mediciones ruidosas de radar polar."""
  rng = np.random.default_rng(seed)
  bearing_std = np.deg2rad(bearing_std_deg)

  Q = np.diag([
      0.25 * (process_std**2) * (dt**2),
      0.25 * (process_std**2) * (dt**2),
      (process_std**2),
      (process_std**2),
  ])
  R = np.diag([range_std**2, bearing_std**2])

  x_true = np.array([18.0, 6.0, 2.2, 1.4], dtype=float)
  true_states = np.zeros((n_steps, 4), dtype=float)
  measurements = np.zeros((n_steps, 2), dtype=float)

  for k in range(n_steps):
    q_noise = rng.multivariate_normal(np.zeros(4), Q)
    x_true = f_ct(x_true, dt, omega) + q_noise
    z_clean = h_radar(x_true)
    z_noisy = z_clean + rng.multivariate_normal(np.zeros(2), R)
    z_noisy[1] = float(wrap_angle(z_noisy[1]))

    true_states[k] = x_true
    measurements[k] = z_noisy

  # Cartesian projection of raw radar measurements for plotting
  meas_xy = np.column_stack([
      measurements[:, 0] * np.cos(measurements[:, 1]),
      measurements[:, 0] * np.sin(measurements[:, 1]),
  ])

  x0 = np.array([18.0, 6.0, 2.0, 1.2], dtype=float) + rng.normal(0.0, [2.0, 2.0, 0.4, 0.4])
  P0 = np.diag([9.0, 9.0, 2.5, 2.5])

  return {
      "true_states": true_states,
      "measurements": measurements,
      "meas_xy": meas_xy,
      "x0": x0,
      "P0": P0,
      "Q": Q,
      "R": R,
  }


def compute_errors(true_states: np.ndarray, est_states: np.ndarray) -> dict:
  """Calcula error instantáneo y RMSE global de posición y velocidad."""
  pos_err = np.linalg.norm(true_states[:, :2] - est_states[:, :2], axis=1)
  vel_err = np.linalg.norm(true_states[:, 2:] - est_states[:, 2:], axis=1)
  return {
      "pos_err": pos_err,
      "vel_err": vel_err,
      "pos_rmse": float(np.sqrt(np.mean(pos_err**2))),
      "vel_rmse": float(np.sqrt(np.mean(vel_err**2))),
  }


def covariance_ellipse_points(
    mean_xy: np.ndarray,
    cov_xy: np.ndarray,
    n_std: float = 2.0,
    n_pts: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
  """Calcula las coordenadas (x, y) de la elipse de covarianza a n_std desviaciones."""
  cov_sym = 0.5 * (cov_xy + cov_xy.T)
  eigvals, eigvecs = np.linalg.eigh(cov_sym)
  eigvals = np.maximum(eigvals, 1e-8)

  theta = np.linspace(0.0, 2.0 * np.pi, n_pts)
  circle = np.vstack([np.cos(theta), np.sin(theta)])
  radii = n_std * np.sqrt(eigvals)
  ellipse = (eigvecs @ np.diag(radii) @ circle).T + mean_xy[None, :]
  return ellipse[:, 0], ellipse[:, 1]
