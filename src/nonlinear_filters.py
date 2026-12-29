import time
import numpy as np


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
  """Envuelve ángulos al intervalo [-pi, pi]."""
  return (angle + np.pi) % (2.0 * np.pi) - np.pi


def f_ct(x: np.ndarray, dt: float, omega: float) -> np.ndarray:
  """Modelo de transición Coordinated Turn (CT) 2D: [px, py, vx, vy]."""
  px, py, vx, vy = x
  if abs(omega) < 1e-6:
    return np.array([px + vx * dt, py + vy * dt, vx, vy], dtype=float)

  s = np.sin(omega * dt)
  c = np.cos(omega * dt)
  px_n = px + (s / omega) * vx - ((1.0 - c) / omega) * vy
  py_n = py + ((1.0 - c) / omega) * vx + (s / omega) * vy
  vx_n = c * vx - s * vy
  vy_n = s * vx + c * vy
  return np.array([px_n, py_n, vx_n, vy_n], dtype=float)


def jacobian_F_ct(dt: float, omega: float) -> np.ndarray:
  """Jacobiano analítico del modelo de transición Coordinated Turn."""
  if abs(omega) < 1e-6:
    return np.array([
        [1.0, 0.0, dt, 0.0],
        [0.0, 1.0, 0.0, dt],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=float)

  s = np.sin(omega * dt)
  c = np.cos(omega * dt)
  return np.array([
      [1.0, 0.0, s / omega, -(1.0 - c) / omega],
      [0.0, 1.0, (1.0 - c) / omega, s / omega],
      [0.0, 0.0, c, -s],
      [0.0, 0.0, s, c],
  ], dtype=float)


def h_radar(x: np.ndarray) -> np.ndarray:
  """Modelo de medición polar (radar): [rango r, ángulo theta]."""
  px, py = x[0], x[1]
  r = np.sqrt(px * px + py * py)
  theta = np.arctan2(py, px)
  return np.array([r, theta], dtype=float)


def jacobian_H_radar(x: np.ndarray) -> np.ndarray:
  """Jacobiano analítico de la medición polar h(x) respecto a [px, py, vx, vy]."""
  px, py = x[0], x[1]
  r2 = max(px * px + py * py, 1e-6)
  r = np.sqrt(r2)
  return np.array([
      [px / r, py / r, 0.0, 0.0],
      [-py / r2, px / r2, 0.0, 0.0],
  ], dtype=float)


def run_ekf(
    measurements: np.ndarray,
    x0: np.ndarray,
    P0: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    dt: float,
    omega: float,
) -> dict:
  """Filtro de Kalman Extendido (EKF) para rastreo polar 2D."""
  t0 = time.perf_counter()
  T = len(measurements)
  n = len(x0)

  x = x0.copy().astype(float)
  P = P0.copy().astype(float)
  F = jacobian_F_ct(dt, omega)

  est_states = np.zeros((T, n), dtype=float)
  est_covs = np.zeros((T, n, n), dtype=float)

  for k in range(T):
    # Predicción
    x = f_ct(x, dt, omega)
    P = F @ P @ F.T + Q

    # Actualización con Jacobiano H
    z_pred = h_radar(x)
    H = jacobian_H_radar(x)
    y = measurements[k] - z_pred
    y[1] = float(wrap_angle(y[1]))

    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)

    x = x + K @ y
    I_KH = np.eye(n) - K @ H
    # Forma de Joseph para mayor estabilidad numérica
    P = I_KH @ P @ I_KH.T + K @ R @ K.T
    P = 0.5 * (P + P.T)

    est_states[k] = x
    est_covs[k] = P

  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  return {
      "states": est_states,
      "covs": est_covs,
      "runtime_ms": float(elapsed_ms),
  }


def _sigma_points(
    x: np.ndarray,
    P: np.ndarray,
    alpha: float,
    beta: float,
    kappa: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Genera 2n+1 puntos sigma y sus pesos (mean y covariance)."""
  n = len(x)
  lam = alpha**2 * (n + kappa) - n
  scale = n + lam

  P_reg = 0.5 * (P + P.T) + np.eye(n) * 1e-7
  try:
    L = np.linalg.cholesky(scale * P_reg)
  except np.linalg.LinAlgError:
    eigvals, eigvecs = np.linalg.eigh(P_reg)
    eigvals = np.maximum(eigvals, 1e-7)
    L = eigvecs @ np.diag(np.sqrt(scale * eigvals))

  sigmas = np.zeros((2 * n + 1, n), dtype=float)
  sigmas[0] = x
  for i in range(n):
    sigmas[i + 1] = x + L[:, i]
    sigmas[n + i + 1] = x - L[:, i]

  w_m = np.full(2 * n + 1, 0.5 / scale, dtype=float)
  w_c = np.full(2 * n + 1, 0.5 / scale, dtype=float)
  w_m[0] = lam / scale
  w_c[0] = lam / scale + (1.0 - alpha**2 + beta)
  return sigmas, w_m, w_c


def _circular_mean_angle(angles: np.ndarray, weights: np.ndarray) -> float:
  """Media circular ponderada para ángulos en [-pi, pi]."""
  sin_sum = float(np.sum(weights * np.sin(angles)))
  cos_sum = float(np.sum(weights * np.cos(angles)))
  return float(np.arctan2(sin_sum, cos_sum))


def run_ukf(
    measurements: np.ndarray,
    x0: np.ndarray,
    P0: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    dt: float,
    omega: float,
    alpha: float = 0.35,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> dict:
  """Filtro de Kalman Sin Aroma (UKF) con transformada unscented."""
  t0 = time.perf_counter()
  T = len(measurements)
  n = len(x0)

  x = x0.copy().astype(float)
  P = P0.copy().astype(float)

  est_states = np.zeros((T, n), dtype=float)
  est_covs = np.zeros((T, n, n), dtype=float)

  for k in range(T):
    # 1. Puntos sigma y predicción no lineal
    sigmas, w_m, w_c = _sigma_points(x, P, alpha=alpha, beta=beta, kappa=kappa)
    sigmas_pred = np.array([f_ct(s, dt, omega) for s in sigmas], dtype=float)

    x_pred = np.sum(w_m[:, None] * sigmas_pred, axis=0)
    dx = sigmas_pred - x_pred[None, :]
    P_pred = (dx.T * w_c[None, :]) @ dx + Q
    P_pred = 0.5 * (P_pred + P_pred.T)

    # 2. Propagación de puntos sigma al espacio polar de medición
    Z_sig = np.array([h_radar(s) for s in sigmas_pred], dtype=float)
    z_mean = np.array([
        float(np.sum(w_m * Z_sig[:, 0])),
        _circular_mean_angle(Z_sig[:, 1], w_m),
    ], dtype=float)

    dz = Z_sig - z_mean[None, :]
    dz[:, 1] = wrap_angle(dz[:, 1])

    S = (dz.T * w_c[None, :]) @ dz + R
    S = 0.5 * (S + S.T)
    P_xz = (dx.T * w_c[None, :]) @ dz

    # 3. Actualización UKF
    K = P_xz @ np.linalg.inv(S)
    innov = measurements[k] - z_mean
    innov[1] = float(wrap_angle(innov[1]))

    x = x_pred + K @ innov
    P = P_pred - K @ S @ K.T
    P = 0.5 * (P + P.T)

    est_states[k] = x
    est_covs[k] = P

  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  return {
      "states": est_states,
      "covs": est_covs,
      "runtime_ms": float(elapsed_ms),
  }
