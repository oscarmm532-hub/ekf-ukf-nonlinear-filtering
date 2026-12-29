# Nonlinear State Estimation: EKF vs. UKF (Polar Radar Tracking)

A from-scratch **Extended Kalman Filter (EKF)** and **Unscented Kalman Filter (UKF)** workstation built with **Python**, **NumPy**, **Pandas**, **Matplotlib**, and **Streamlit** to track a 2D coordinated-turn target from noisy polar radar measurements $(r, \theta)$, comparing position/velocity **RMSE**, runtime, and $\pm 2\sigma$ covariance ellipses.

🚀 **Live Demo:** [Try the EKF vs. UKF Radar Tracking Lab Here](https://oscar-ekf-ukf-radar.streamlit.app/)

## Modular Nonlinear Filtering Architecture
```mermaid
flowchart LR
    A["Coordinated-Turn Simulation<br/>Noisy Polar Radar (r, θ)"] --> B["EKF Engine<br/>Analytical Jacobians (F, H)"]
    A --> C["UKF Engine<br/>Cholesky Sigma Points (α, β, κ)"]
    B --> D["Joseph-Form Update<br/>Angle Wrapping [-π, π]"]
    C --> D
    D --> E["Tracking Diagnostics<br/>RMSE • Runtime • 2σ Ellipses"]
```

## Project Structure
* `src/nonlinear_filters.py` — Implements the 2D coordinated-turn transition model (`f_ct`), polar radar observation model (`h_radar`), angle wrapping, **EKF** with analytical Jacobians and Joseph-form covariance updates, and **UKF** with Cholesky-based sigma-point propagation and circular mean angle estimation.
* `src/tracking_sim.py` — Simulates nonlinear target trajectories with configurable process and measurement noise, computes instantaneous and global position/velocity **RMSE**, and extracts $2\sigma$ covariance ellipse coordinates.
* `app.py` — Interactive Streamlit workstation with controls for time steps ($T$), turn rate ($\omega$), range/bearing noise ($\sigma_r, \sigma_\theta$), process noise ($\sigma_q$), and UKF sigma spread ($\alpha$), plotting 2D trajectories with $2\sigma$ ellipses, error curves, and a comparison table.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Analytical Jacobians vs. Unscented Transform:** Contrasts first-order EKF linearization against UKF sigma-point propagation to evaluate accuracy under strong bearing nonlinearity and rapid turns.
* **Angular Stability:** Applies angle wrapping to $[- \pi, \pi]$ inside both filter innovations and uses a weighted circular mean for UKF bearing updates to prevent discontinuity artifacts.
* **Numerical Covariance Robustness:** Uses Joseph-form covariance updates in EKF and eigenvalue-clipped Cholesky fallback in UKF to keep covariance matrices symmetric positive-definite.
<img width="928" height="401" alt="image" src="https://github.com/user-attachments/assets/d083b2bf-27d9-42a6-889b-6158a593168a" />

