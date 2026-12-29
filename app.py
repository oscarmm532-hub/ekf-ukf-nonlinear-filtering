import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from nonlinear_filters import run_ekf, run_ukf
from tracking_sim import (
    compute_errors,
    covariance_ellipse_points,
    simulate_polar_tracking,
)

st.set_page_config(
    page_title="EKF vs. UKF Nonlinear Filtering Lab",
    page_icon="📡",
    layout="wide",
)

st.title("📡 Nonlinear State Estimation: EKF vs. UKF (Polar Radar Tracking)")
st.markdown(
    "From-scratch **Extended Kalman Filter (EKF)** and **Unscented Kalman Filter (UKF)** built"
    " with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit** to track a 2D"
    " coordinated-turn target from noisy polar radar measurements $(r, \\theta)$."
)

with st.sidebar:
  st.header("Radar & Filter Controls")
  n_steps = st.slider("Time Steps (T)", 40, 140, 80, 10)
  omega = st.slider("Turn Rate ω (rad/s)", -0.18, 0.18, 0.09, 0.01)
  range_std = st.slider("Radar Range Noise σ_r (m)", 0.4, 4.0, 1.8, 0.2)
  bearing_std_deg = st.slider("Radar Bearing Noise σ_θ (deg)", 1.0, 15.0, 6.5, 0.5)
  process_std = st.slider("Process Noise σ_q", 0.05, 0.50, 0.15, 0.05)
  ukf_alpha = st.slider("UKF Sigma Spread (α)", 0.05, 1.00, 0.35, 0.05)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

dt = 0.5
sim = simulate_polar_tracking(
    n_steps=n_steps,
    dt=dt,
    omega=omega,
    process_std=process_std,
    range_std=range_std,
    bearing_std_deg=bearing_std_deg,
    seed=int(seed),
)

ekf_res = run_ekf(sim["measurements"], sim["x0"], sim["P0"], sim["Q"], sim["R"], dt=dt, omega=omega)
ukf_res = run_ukf(
    sim["measurements"],
    sim["x0"],
    sim["P0"],
    sim["Q"],
    sim["R"],
    dt=dt,
    omega=omega,
    alpha=ukf_alpha,
)

err_ekf = compute_errors(sim["true_states"], ekf_res["states"])
err_ukf = compute_errors(sim["true_states"], ukf_res["states"])

m1, m2, m3, m4 = st.columns(4)
m1.metric("EKF Position RMSE", f"{err_ekf['pos_rmse']:.2f} m", delta=f"{ekf_res['runtime_ms']:.2f} ms")
m2.metric("UKF Position RMSE", f"{err_ukf['pos_rmse']:.2f} m", delta=f"{err_ukf['pos_rmse'] - err_ekf['pos_rmse']:+.2f} m vs EKF")
m3.metric("EKF Velocity RMSE", f"{err_ekf['vel_rmse']:.2f} m/s")
m4.metric("UKF Velocity RMSE", f"{err_ukf['vel_rmse']:.2f} m/s", delta=f"{ukf_res['runtime_ms']:.2f} ms")

col_traj, col_err = st.columns([1.22, 1.0])

with col_traj:
  st.subheader("1. 2D Trajectory & ±2σ Covariance Ellipses")
  fig1, ax1 = plt.subplots(figsize=(6.8, 4.6), dpi=120)
  true_s = sim["true_states"]
  ax1.scatter(sim["meas_xy"][:, 0], sim["meas_xy"][:, 1], s=14, alpha=0.32, color="#64748b", label="Radar Meas. (x, y)")
  ax1.plot(true_s[:, 0], true_s[:, 1], color="#111827", linewidth=2.4, label="Ground Truth")
  ax1.plot(ekf_res["states"][:, 0], ekf_res["states"][:, 1], color="#dc2626", linestyle="--", linewidth=1.8, label="EKF Estimate")
  ax1.plot(ukf_res["states"][:, 0], ukf_res["states"][:, 1], color="#2563eb", linewidth=2.0, alpha=0.9, label="UKF Estimate")

  # Dibujar elipses de covarianza 2-sigma cada 15 pasos
  ell_steps = list(range(10, n_steps, 15))
  for idx, s in enumerate(ell_steps):
    ex, ey = covariance_ellipse_points(ekf_res["states"][s, :2], ekf_res["covs"][s, :2, :2], n_std=2.0)
    ux, uy = covariance_ellipse_points(ukf_res["states"][s, :2], ukf_res["covs"][s, :2, :2], n_std=2.0)
    ax1.plot(ex, ey, color="#dc2626", alpha=0.45, linewidth=1.0, label="EKF 2σ Ellipse" if idx == 0 else None)
    ax1.plot(ux, uy, color="#2563eb", alpha=0.45, linewidth=1.0, label="UKF 2σ Ellipse" if idx == 0 else None)

  ax1.scatter([0.0], [0.0], marker="^", s=90, color="#10b981", zorder=5, label="Radar Origin (0,0)")
  ax1.set_xlabel("X Position (m)")
  ax1.set_ylabel("Y Position (m)")
  ax1.set_title("Coordinated-Turn Tracking with Polar Radar", fontsize=10.1, fontweight="bold")
  ax1.legend(fontsize=7.4, loc="best", ncol=2)
  ax1.grid(True, linestyle="--", alpha=0.35)
  fig1.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.12)
  st.pyplot(fig1)
  plt.close(fig1)

with col_err:
  st.subheader("2. Position & Velocity Error Over Time")
  fig2, (ax_p, ax_v) = plt.subplots(2, 1, figsize=(5.8, 4.6), dpi=120, sharex=True)
  t_axis = np.arange(n_steps) * dt

  ax_p.plot(t_axis, err_ekf["pos_err"], color="#dc2626", linewidth=1.7, label=f"EKF (RMSE={err_ekf['pos_rmse']:.2f})")
  ax_p.plot(t_axis, err_ukf["pos_err"], color="#2563eb", linewidth=1.9, label=f"UKF (RMSE={err_ukf['pos_rmse']:.2f})")
  ax_p.set_ylabel("Position Error (m)")
  ax_p.legend(fontsize=7.8, loc="upper right")
  ax_p.grid(True, linestyle="--", alpha=0.35)

  ax_v.plot(t_axis, err_ekf["vel_err"], color="#dc2626", linewidth=1.7, label=f"EKF (RMSE={err_ekf['vel_rmse']:.2f})")
  ax_v.plot(t_axis, err_ukf["vel_err"], color="#2563eb", linewidth=1.9, label=f"UKF (RMSE={err_ukf['vel_rmse']:.2f})")
  ax_v.set_xlabel("Time (s)")
  ax_v.set_ylabel("Velocity Error (m/s)")
  ax_v.legend(fontsize=7.8, loc="upper right")
  ax_v.grid(True, linestyle="--", alpha=0.35)

  fig2.subplots_adjust(left=0.14, right=0.97, top=0.93, bottom=0.13, hspace=0.22)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Filter Comparison Summary")
summary_df = pd.DataFrame([
    {
        "Filter": "Extended Kalman Filter (EKF)",
        "Linearization": "Analytical Jacobians (F, H)",
        "Position RMSE (m)": round(err_ekf["pos_rmse"], 3),
        "Velocity RMSE (m/s)": round(err_ekf["vel_rmse"], 3),
        "Runtime (ms)": round(ekf_res["runtime_ms"], 2),
    },
    {
        "Filter": "Unscented Kalman Filter (UKF)",
        "Linearization": f"Sigma Points (α={ukf_alpha})",
        "Position RMSE (m)": round(err_ukf["pos_rmse"], 3),
        "Velocity RMSE (m/s)": round(err_ukf["vel_rmse"], 3),
        "Runtime (ms)": round(ukf_res["runtime_ms"], 2),
    },
])
st.dataframe(summary_df, use_container_width=True, hide_index=True)
