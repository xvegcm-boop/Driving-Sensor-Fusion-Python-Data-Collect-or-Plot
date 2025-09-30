import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.spatial.transform import Rotation as R

base_path = r"H:\CPP\Sensor Fusion 3D\main"

# 與圖上臨界值一致的自由度設定：
#  - chi2(0.95,2)=5.99, chi2(0.95,3)=7.81, chi2(0.95,1)=3.84
dof_map = {
    "nis_pos_xy": 2,
    "nis_pos_z": 1,
    "nis_vel": 2,
    "nis_accel": 3,
    "nis_quat": 1,
    "nis_bgs": 1,
}

try:
    from scipy.stats import chi2
except Exception as e:
    raise ImportError("This script needs SciPy. Install with: pip install scipy") from e

def _rmse_from_aligned(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    m = (~a.isna()) & (~b.isna())
    if not m.any():
        return np.nan
    d = (a[m] - b[m]).astype(float).to_numpy()
    return float(np.sqrt(np.mean(d**2)))

def _angle_wrap(x):
    return (x + np.pi) % (2*np.pi) - np.pi

def _angle_rmse_from_aligned(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    m = (~a.isna()) & (~b.isna())
    if not m.any():
        return np.nan
    d = _angle_wrap(a[m] - b[m]).astype(float).to_numpy()
    return float(np.sqrt(np.mean(d**2)))

def _nearest_align(
    df_est: pd.DataFrame, df_meas: pd.DataFrame,
    cols: list, ts_col: str = "timestamp", tolerance_s: float = 0.05
) -> pd.DataFrame:
    def _to_tsec(s: pd.Series) -> pd.Series:
        if np.issubdtype(s.dtype, np.datetime64):
            return (pd.to_datetime(s) - pd.to_datetime(s).iloc[0]).dt.total_seconds()
        return pd.to_numeric(s, errors="coerce").astype(float)

    e = df_est.copy()
    m = df_meas.copy()
    e["_tsec_"] = _to_tsec(e[ts_col])
    m["_tsec_"] = _to_tsec(m[ts_col])

    e = e.sort_values("_tsec_")
    m = m.sort_values("_tsec_")

    aligned = pd.merge_asof(
        e[[ts_col, "_tsec_"] + cols],
        m[[ts_col, "_tsec_"] + cols],
        on="_tsec_", direction="nearest", tolerance=tolerance_s
    )

    out = pd.DataFrame({ts_col: aligned[ts_col + "_x"]})
    for c in cols:
        out[f"{c}_est"] = aligned[c + "_x"]
        out[f"{c}_meas"] = aligned[c + "_y"]
    return out

def nis_coverage_percent(nis_df: pd.DataFrame, dof_map: dict,
                         low: float = 0.05, high: float = 0.95) -> dict:
    out = {}
    for col, dof in dof_map.items():
        if col not in nis_df.columns:
            out[col] = np.nan
            continue
        vals = pd.to_numeric(nis_df[col], errors="coerce").dropna()
        if vals.empty:
            out[col] = np.nan
            continue
        lo = chi2.ppf(low, dof)
        hi = chi2.ppf(high, dof)
        pct = 100.0 * ((vals >= lo) & (vals <= hi)).mean()
        out[col] = float(pct)
    return out

def safe_cols(df: pd.DataFrame, candidates: list) -> list:
    """回傳 df 中存在的欄位交集，並保持 candidates 順序。"""
    return [c for c in candidates if c in df.columns]

def plot_sensor_fusion_logs(base_path: str, file_name: str):
    # === Load data ===
    ukf_file   = os.path.join(base_path, f"ukf_output_{file_name}.csv")
    meas_file  = os.path.join(base_path, f"raw_sensor_values_{file_name}.csv")
    nis_file   = os.path.join(base_path, f"nis_log_{file_name}.csv")
    theta_file = os.path.join(base_path, f"theta_comparison_{file_name}.csv")
    accel_file = os.path.join(base_path, f"accel_output_{file_name}.csv")

    ukf   = pd.read_csv(ukf_file)
    meas  = pd.read_csv(meas_file)
    nis   = pd.read_csv(nis_file)
    theta = pd.read_csv(theta_file)
    accel = pd.read_csv(accel_file)

    # theta from quaternion
    quat = ukf[safe_cols(ukf, ['qx','qy','qz','qw'])].values
    if quat.shape[1] == 4:
        r = R.from_quat(quat)  # expects [x,y,z,w] ; 我們給的是 [qx,qy,qz,qw] → 正確
        ukf['theta'] = r.as_euler('zyx', degrees=False)[:, 0]
        ukf['q_norm'] = np.sqrt(ukf['qw']**2 + ukf['qx']**2 + ukf['qy']**2 + ukf['qz']**2)

    # === Plot position/velocity/accel/heading ===
    fig, axs = plt.subplots(5, 2, figsize=(20, 10))
    axs = axs.flatten()

    # X
    if {'x','timestamp'}.issubset(ukf.columns):
        axs[0].plot(ukf['timestamp'], ukf['x'], label='x_est', linestyle='--', alpha=0.5)
    if {'x','timestamp'}.issubset(meas.columns):
        mask = ~meas['x'].isna()
        axs[0].plot(meas['timestamp'][mask], meas['x'][mask], label='x_meas', linestyle='--', alpha=0.5)
    axs[0].set_title("X Position"); axs[0].legend(); axs[0].grid(True)
    axs[0].set_xlabel("Timestamp (sec)")
    axs[0].set_ylabel("X (meter)")

    # Y
    if {'y','timestamp'}.issubset(ukf.columns):
        axs[1].plot(ukf['timestamp'], ukf['y'], label='y_est', linestyle='--', alpha=0.5)
    if {'y','timestamp'}.issubset(meas.columns):
        mask = ~meas['y'].isna()
        axs[1].plot(meas['timestamp'][mask], meas['y'][mask], label='y_meas', linestyle='--', alpha=0.5)
    axs[1].set_title("Y Position"); axs[1].legend(); axs[1].grid(True)
    axs[1].set_xlabel("Timestamp (sec)")
    axs[1].set_ylabel("Y (meter)")

    # Z
    if {'z','timestamp'}.issubset(ukf.columns):
        axs[2].plot(ukf['timestamp'], ukf['z'], label='z_est', linestyle='--', alpha=0.5)
    if {'z','timestamp'}.issubset(meas.columns):
        mask = ~meas['z'].isna()
        axs[2].plot(meas['timestamp'][mask], meas['z'][mask], label='z_meas', linestyle='--', alpha=0.5)
    axs[2].set_title("Z Position"); axs[2].legend(); axs[2].grid(True)
    axs[2].set_xlabel("Timestamp (sec)")
    axs[2].set_ylabel("Z (meter)")

    # VX
    if {'vx','timestamp'}.issubset(ukf.columns):
        axs[3].plot(ukf['timestamp'], ukf['vx'], label='vx_est', linestyle='--', alpha=0.5)
    if {'vx','timestamp'}.issubset(meas.columns):
        mask = ~meas['vx'].isna()
        axs[3].plot(meas['timestamp'][mask], meas['vx'][mask], label='vx_meas', linestyle='--', alpha=0.5)
    axs[3].set_title("X Velocity"); axs[3].legend(); axs[3].grid(True)
    axs[3].set_xlabel("Timestamp (sec)")
    axs[3].set_ylabel("Vx (meter/s)")

    # VY
    if {'vy','timestamp'}.issubset(ukf.columns):
        axs[4].plot(ukf['timestamp'], ukf['vy'], label='vy_est', linestyle='--', alpha=0.5)
    if {'vy','timestamp'}.issubset(meas.columns):
        mask = ~meas['vy'].isna()
        axs[4].plot(meas['timestamp'][mask], meas['vy'][mask], label='vy_meas', linestyle='--', alpha=0.5)
    axs[4].set_title("Y Velocity"); axs[4].legend(); axs[4].grid(True)
    axs[4].set_xlabel("Timestamp (sec)")
    axs[4].set_ylabel("Vy (meter/s)")

    # AX
    if {'ax','timestamp'}.issubset(ukf.columns):
        axs[5].plot(ukf['timestamp'], ukf['ax'], label='ax_est', linestyle='--', alpha=0.5)
    if {'ax','timestamp'}.issubset(meas.columns):
        axs[5].plot(meas['timestamp'], meas['ax'], label='ax_meas', linestyle='--', alpha=0.5)
    axs[5].set_title("X Acceleration"); axs[5].legend(); axs[5].grid(True)
    axs[5].set_xlabel("Timestamp (sec)")
    axs[5].set_ylabel("Ax (meter/s^2)")

    # AY
    if {'ay','timestamp'}.issubset(ukf.columns):
        axs[6].plot(ukf['timestamp'], ukf['ay'], label='ay_est', linestyle='--', alpha=0.5)
    if {'ay','timestamp'}.issubset(meas.columns):
        axs[6].plot(meas['timestamp'], meas['ay'], label='ay_meas', linestyle='--', alpha=0.5)
    axs[6].set_title("Y Acceleration"); axs[6].legend(); axs[6].grid(True)
    axs[6].set_xlabel("Timestamp (sec)")
    axs[6].set_ylabel("Ay (meter/s^2)")

    # AZ
    if {'az','timestamp'}.issubset(ukf.columns):
        axs[7].plot(ukf['timestamp'], ukf['az'], label='az_est', linestyle='--', alpha=0.5)
    if {'az','timestamp'}.issubset(meas.columns):
        axs[7].plot(meas['timestamp'], meas['az'], label='az_meas', linestyle='--', alpha=0.5)
    axs[7].set_title("Z Acceleration"); axs[7].legend(); axs[7].grid(True)
    axs[7].set_xlabel("Timestamp (sec)")
    axs[7].set_ylabel("Az (meter/s^2)")

    # Yaw
    if {'timestamp','predicted_theta','measured_theta'}.issubset(theta.columns):
        axs[8].plot(theta['timestamp'], theta['predicted_theta'], label='theta_est', linestyle='--',alpha=0.5)
        axs[8].plot(theta['timestamp'], theta['measured_theta'], label='theta_meas', linestyle='--', alpha=0.5)
    axs[8].set_title("Yaw"); axs[8].legend(); axs[8].grid(True)
    axs[8].set_xlabel("Timestamp (sec)")
    axs[8].set_ylabel("Yaw (radius)")

    plt.suptitle("Estimated vs. Measurement " + file_name)
    plt.tight_layout()
    out_path = f"{file_name}_Estimated_vs_Measurement.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()

    # === Plot vx vy vz ====
    plt.figure(figsize=(14, 6))
    plt.subplot(2,1,1)
    plt.plot(ukf['timestamp'], ukf['x'], label='x_est', linestyle='--', alpha=0.5)
    plt.plot(ukf['timestamp'], ukf['y'], label='y_est', linestyle='--', alpha=0.5)
    plt.plot(ukf['timestamp'], ukf['z'], label='z_est', linestyle='--', alpha=0.5)
    plt.xlabel('timestamp')
    plt.ylabel('meter')
    plt.legend()
    plt.subplot(2,1,2)
    plt.plot(ukf['timestamp'], ukf['vx'], label='vx_est', linestyle='--', alpha=0.5)
    plt.plot(ukf['timestamp'], ukf['vy'], label='vy_est', linestyle='--', alpha=0.5)
    plt.plot(ukf['timestamp'], ukf['vz'], label='vz_est', linestyle='--', alpha=0.5)
    plt.xlabel('timestamp')
    plt.ylabel('meter/s')
    plt.legend()
    plt.tight_layout()
    out_path = f"{file_name}_Pos_and_Vel.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()

    # === Gyro bias ===
    if set(['bgx','bgy','bgz','timestamp']).issubset(ukf.columns):
        plt.figure(figsize=(14, 8))
        for i, k in enumerate(['bgx','bgy','bgz'], start=1):
            plt.subplot(3,1,i)
            plt.plot(ukf['timestamp'], ukf[k]); plt.ylabel(k); plt.xlabel("Timestamp"); plt.grid(True, alpha=0.3); plt.ylim([-2.0,2.0]) 
        plt.suptitle("Gyro Biases " + file_name)
        plt.tight_layout()
        plt.savefig(f"{file_name}_Gyro_Bias.png", dpi=150, bbox_inches='tight')
        plt.show()

    # === NIS 統計 ===
    nis_cols_means = ['nis_pos_xy','nis_pos_z','nis_vel','nis_accel','nis_quat','nis_bgs']
    nis_means = {}
    for k in nis_cols_means:
        if k in nis.columns:
            nis_means[k] = pd.to_numeric(nis[k], errors='coerce').dropna().mean()
        else:
            nis_means[k] = np.nan

    nis_covs = nis_coverage_percent(nis, dof_map, low=0.05, high=0.95)

    # 印出簡表
    for k in nis_cols_means:
        print(f"Mean {k} = {nis_means[k]:.3f} | coverage(5%-95%) = {nis_covs.get(k, np.nan):.3f}%")

    # === RMSE (最近鄰對齊) ===
    cols_rmse = safe_cols(ukf, ['x','y','z','vx','vy','ax','ay','az'])
    aligned_est = _nearest_align(
        ukf[['timestamp'] + cols_rmse],
        meas[['timestamp'] + cols_rmse],
        cols=cols_rmse, ts_col='timestamp', tolerance_s=0.05
    )

    rmse_dict = {}
    for c in cols_rmse:
        rmse_dict[f'RMSE_{c}'] = _rmse_from_aligned(aligned_est[f'{c}_est'], aligned_est[f'{c}_meas'])

    # theta RMSE
    if {'timestamp','theta'}.issubset(ukf.columns) and {'timestamp','measured_theta'}.issubset(theta.columns):
        aligned_theta = _nearest_align(
            pd.DataFrame({'timestamp': theta['timestamp'], 'theta': theta['predicted_theta']}),
            pd.DataFrame({'timestamp': theta['timestamp'], 'theta': theta['measured_theta']}),
            cols=['theta'], ts_col='timestamp', tolerance_s=0.05
        )
        rmse_theta = _angle_rmse_from_aligned(aligned_theta['theta_est'], aligned_theta['theta_meas'])
        rmse_dict['RMSE_theta'] = rmse_theta

    # --- 輸出（console + txt）---
    lines = [f"=== Metrics (est vs meas) — {file_name} ===", ">> RMSE"]
    wanted_keys = [f'RMSE_{c}' for c in ['x','y','z','vx','vy','ax','ay','az']] + ['RMSE_theta']
    for key in wanted_keys:
        v = rmse_dict.get(key, np.nan)
        lines.append(f"{key}: {v:.6f}" if pd.notna(v) else f"{key}: NaN")

    lines.append("\n>> NIS Means")
    for k in nis_cols_means:
        v = nis_means.get(k, np.nan)
        lines.append(f"{k:>10s}: {v:.6f}" if pd.notna(v) else f"{k:>10s}: NaN")

    lines.append("\n>> NIS Coverage within [5%, 95%] (chi2)")
    for k in nis_cols_means:
        v = nis_covs.get(k, np.nan)
        lines.append(f"{k:>10s}: {v:.3f}%" if pd.notna(v) else f"{k:>10s}: NaN")

    text = "\n".join(lines)
    print("\n" + text + "\n")
    txt_path = f"{file_name}_rmse.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"[Saved Metrics TXT] {txt_path}")

    # === NIS over time（第一組 5 圖）===
    plt.figure(figsize=(14, 8))
    plt.suptitle("NIS over Time "  + file_name)

    # pos_xy
    if 'nis_pos_xy' in nis.columns:
        plt.subplot(6, 1, 1)
        plt.plot(nis['timestamp'], nis['nis_pos_xy'], label='NIS - Pos_xy')
        plt.axhline(y=5.99, linestyle='--', label='chi2 95% (dof=2)')
        plt.ylabel('NIS_pos_xy'); plt.xlabel("Timestamp"); plt.yscale('log'); plt.legend()

    # pos_z
    if 'nis_pos_z' in nis.columns:
        plt.subplot(6, 1, 2)
        plt.plot(nis['timestamp'], nis['nis_pos_z'], label='NIS - Pos_z')
        plt.axhline(y=5.99, linestyle='--', label='chi2 95% (dof=2)')
        plt.ylabel('NIS_pos_z'); plt.xlabel("Timestamp"); plt.yscale('log'); plt.legend()

    # vel
    if 'nis_vel' in nis.columns:
        plt.subplot(6, 1, 3)
        plt.plot(nis['timestamp'], nis['nis_vel'], label='NIS - Vel')
        plt.axhline(y=5.99, linestyle='--', label='chi2 95% (dof=2)')
        plt.ylabel('NIS_vel'); plt.xlabel("Timestamp"); plt.yscale('log'); plt.legend()

    # accel
    if 'nis_accel' in nis.columns:
        plt.subplot(6, 1, 4)
        plt.plot(nis['timestamp'], nis['nis_accel'], label='NIS - Accel')
        plt.axhline(y=7.81, linestyle='--', label='chi2 95% (dof=3)')
        plt.ylabel('NIS_accel'); plt.xlabel("Timestamp"); plt.yscale('log'); plt.legend()

    # quat
    if 'nis_quat' in nis.columns:
        plt.subplot(6, 1, 5)
        plt.plot(nis['timestamp'], nis['nis_quat'], label='NIS - Quat')
        plt.axhline(y=3.84, linestyle='--', label='chi2 95% (dof=1)')
        plt.ylabel('NIS_quat'); plt.xlabel("Timestamp"); plt.yscale('log'); plt.legend()

    # bgs
    if 'nis_bgs' in nis.columns:
        plt.subplot(6, 1, 6)
        plt.plot(nis['timestamp'], nis['nis_bgs'], label='NIS - bgs')
        plt.axhline(y=3.84, linestyle='--', label='chi2 95% (dof=1)')
        plt.ylabel('NIS_bgs'); plt.xlabel("Timestamp"); plt.yscale('log'); plt.legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f"{file_name}_NIS.png", dpi=150, bbox_inches='tight')
    plt.show()

    # === NIS with chi-square bounds（自動依 dof_map）===
    plt.figure(figsize=(14, 10))
    plt.suptitle(f"NIS with 5% and 95% chi-square bounds\n{file_name}")
    keys = list(dof_map.keys())
    for i, col in enumerate(keys, start=1):
        ax = plt.subplot(len(keys), 1, i)
        if col not in nis.columns:
            ax.text(0.5, 0.5, f'{col} missing', ha='center', va='center', transform=ax.transAxes)
            continue
        dof = dof_map[col]
        lo = chi2.ppf(0.05, dof); hi = chi2.ppf(0.95, dof)
        t = nis['timestamp']; v = pd.to_numeric(nis[col], errors='coerce')
        ax.plot(t, v, label=col, linewidth=1.0)
        ax.axhline(y=lo, linestyle='--', label=f'chi2 5% (dof={dof})',color='g')
        ax.axhline(y=hi, linestyle='--', label=f'chi2 95% (dof={dof})',color='r')
        inside = (v >= lo) & (v <= hi)
        ax.scatter(t[~inside], v[~inside], s=8, alpha=0.7, label='outside')
        ax.set_ylabel(col); ax.grid(True, alpha=0.3)
        if i == len(keys): ax.set_xlabel("Timestamp")
        ax.legend(loc='best', fontsize=8)
    plt.tight_layout(rect=[0, 0.05, 1, 0.97])
    plt.savefig(f"{file_name}_NIS_with_bounds.png", dpi=150, bbox_inches='tight')
    plt.show()

    # === 殘差 y ===
    plt.figure(figsize=(14, 10))
    plt.suptitle("Measurement Residuals (y) Over Time "  + file_name)

    def _plot_if(cols, row):
        present = [c for c in cols if c in nis.columns]
        if not present: return
        plt.subplot(5,1,row)
        for c in present:
            plt.plot(nis['timestamp'], nis[c], label=c, linestyle='--', alpha=0.5)
        plt.xlabel("Timestamp"); plt.legend(); plt.grid(True)

    _plot_if(['y_pos[0]','y_pos[1]','y_pos[2]'], 1)
    _plot_if(['y_vel[0]','y_vel[1]'], 2)
    _plot_if(['y_accel[0]','y_accel[1]','y_accel[2]'], 3)
    _plot_if(['y_quat'], 4)
    _plot_if(['y_bgs'], 5)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f"{file_name}_Innovation_vs_Timestamp.png", dpi=150, bbox_inches='tight')
    plt.show()

    # === Adaptive Q & R ===
    plt.figure(figsize=(14, 14))
    plt.suptitle("Adaptive Q and R Over Time "  + file_name)

    def _plot_qr(cols, idx, title):
        present = [c for c in cols if c in nis.columns]
        if not present: return
        plt.subplot(10,1,idx)
        for c in present:
            plt.plot(nis['timestamp'], nis[c], label=c, linestyle='--', alpha=0.5)
        plt.ylabel(title); plt.xlabel("Timestamp"); plt.legend()

    _plot_qr(['Q_pos_x','Q_pos_y','Q_pos_z'], 1, "Q (Position)")
    _plot_qr(['Q_vel_x','Q_vel_y','Q_vel_z'], 2, "Q (Velocity)")
    _plot_qr(['Q_accel_x','Q_accel_y','Q_accel_z'], 3, "Q (Acceleration)")
    _plot_qr(['Q_quat_qw','Q_quat_qx','Q_quat_qy','Q_quat_qz'], 4, "Q (Quaternion)")
    _plot_qr(['Q_bgs_x','Q_bgs_y','Q_bgs_z'], 5, "Q (Bgs)")
    _plot_qr(['R_pos_x','R_pos_y','R_pos_z'], 6, "R (Position)")
    _plot_qr(['R_vel_x','R_vel_y'], 7, "R (Velocity)")
    _plot_qr(['R_accel_x','R_accel_y','R_accel_z'], 8, "R (Acceleration)")
    _plot_qr(['R_quat'], 9, "R (Quat)")
    _plot_qr(['R_bgs'], 10, "R (bgs)")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f"{file_name}_Q_R_over_timestamp.png", dpi=150, bbox_inches='tight')
    plt.show()

    # === XY 走軌 ===
    if {'x','y'}.issubset(ukf.columns):
        plt.figure(figsize=(10,10))
        plt.plot(ukf['x'], ukf['y'], label='trace_est', marker='o', linewidth=1)
        if {'x','y'}.issubset(meas.columns):
            mask = ~meas['x'].isna() & ~meas['y'].isna()
            plt.plot(meas['x'][mask], meas['y'][mask], label='trace_meas', linewidth=1)
        plt.legend(); plt.grid(True)
        plt.xlabel('x (m)'); plt.ylabel('y (m)')
        plt.axis('equal'); #plt.ylim([-1000,3000])
        plt.title("Trajectory " + file_name)
        plt.savefig(f"{file_name}_Trajectory.png", dpi=150, bbox_inches='tight')
        plt.show()

    # === Theta ===
    if {'predicted_theta','measured_theta','timestamp'}.issubset(theta.columns):
        plt.figure(figsize=(15,5))
        plt.plot(theta['timestamp'], theta['predicted_theta'], label='predicted_theta',marker='x')
        plt.plot(theta['timestamp'], theta['measured_theta'], label='measured_theta')
        plt.legend(); plt.xlabel('timestamp'); plt.ylabel('theta')
        plt.ylim([-3.5,3.5]); plt.title("Theta " + file_name); plt.grid(True)
        plt.savefig(f"{file_name}_Theta.png", dpi=150, bbox_inches='tight')
        plt.show()

    # === Theta and Z ===
    
    if {'predicted_theta','measured_theta','timestamp'}.issubset(theta.columns):
        plt.figure(figsize=(15,5))

        # theta 曲線
        plt.plot(theta['timestamp'], theta['predicted_theta'], label='predicted_theta', marker='x')
        plt.plot(theta['timestamp'], theta['measured_theta'], label='measured_theta')
        plt.xlabel('timestamp')
        plt.ylabel('theta')
        plt.ylim([-3.5,3.5])
        plt.title("Theta " + file_name)
        plt.grid(True)

        # 新增 jitter 計算
        jitter = theta['timestamp'].diff().fillna(0)

        # twin y-axis
        ax2 = plt.gca().twinx()
        ax2.plot(theta['timestamp'], jitter, color='orange', alpha=0.6, label='timestamp jitter')
        ax2.set_ylabel('timestamp jitter')

        # 合併 legend
        lines, labels = plt.gca().get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        plt.legend(lines + lines2, labels + labels2, loc='upper right')

        plt.savefig(f"{file_name}_Theta.png", dpi=150, bbox_inches='tight')
        plt.show()
    
    # ===== z ====
    plt.figure(figsize=(15,5))
    if {'z','timestamp'}.issubset(ukf.columns):
        plt.plot(ukf['timestamp'], ukf['z'], label='z_est', linestyle='--', alpha=0.5)
    if {'z','timestamp'}.issubset(meas.columns):
        mask = ~meas['z'].isna()
        plt.plot(meas['timestamp'][mask], meas['z'][mask], label='z_meas', linestyle='--', alpha=0.5)
        plt.xlabel('timestamp')
        plt.ylabel('Z')
        #plt.ylim([-3.5,3.5])
        plt.title("Z " + file_name)
        plt.grid(True)
        # 新增 jitter 計算
        jitter = ukf['timestamp'].diff().fillna(0)

        # twin y-axis
        ax2 = plt.gca().twinx()
        ax2.plot(ukf['timestamp'], jitter, color='orange', alpha=0.6, label='timestamp jitter')
        ax2.set_ylabel('timestamp jitter')
        # 合併 legend
        lines, labels = plt.gca().get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        plt.legend(lines + lines2, labels + labels2, loc='upper right')
        plt.savefig(f"{file_name}_Z.png", dpi=150, bbox_inches='tight')
        plt.show()

    # === Euler from quaternion ===
    if all(c in ukf.columns for c in ['qx','qy','qz','qw']):
        r = R.from_quat(ukf[['qx','qy','qz','qw']].values)
        eulers = r.as_euler('zyx', degrees=False)
        plt.figure(figsize=(12, 4))
        plt.plot(ukf['timestamp'], eulers[:,0], label='yaw (theta)', linestyle='-', alpha=0.7); plt.grid(True)
        plt.plot(ukf['timestamp'], eulers[:,1], label='pitch', linestyle='--', alpha=0.7)
        plt.plot(ukf['timestamp'], eulers[:,2], label='roll', linestyle=':', alpha=0.7)
        plt.title("Euler Angles from Quaternion (ZYX) — " + file_name)
        plt.xlabel("timestamp"); plt.ylabel("radians"); plt.legend()
        plt.tight_layout()
        plt.savefig(f"{file_name}_Euler.png", dpi=150, bbox_inches='tight')
        plt.show()

    # === Quaternion traces ===
    if all(c in ukf.columns for c in ['qw','qx','qy','qz']):
        plt.figure(figsize=(12, 6))
        plt.suptitle("Quaternion " + file_name)
        for i, comp in enumerate(['qw','qx','qy','qz'], start=1):
            plt.subplot(4,1,i)
            plt.plot(ukf['timestamp'], ukf[comp], label=comp); plt.grid(True)
            plt.xlabel("timestamp"); plt.ylabel(comp)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(f"{file_name}_Quaternion.png", dpi=150, bbox_inches='tight')
        plt.show()

    # === Δpos/Δvel/Δacc vs timestamp（自動偵測存在欄位）===
    t = ukf['timestamp']
    if np.issubdtype(t.dtype, np.datetime64):
        t_sec = (pd.to_datetime(t) - pd.to_datetime(t).iloc[0]).dt.total_seconds()
    else:
        t_sec = pd.to_numeric(t, errors='coerce')

    candidate_cols = ['x','y','z','vx','vy','vz','ax','ay','az']
    cols_diff = safe_cols(ukf, candidate_cols)
    if cols_diff:
        dt = pd.Series(np.diff(t_sec, prepend=t_sec.iloc[0]))
        nplots = min(len(cols_diff), 6)  # 只畫前 6 個避免版面太擠
        fig, axs = plt.subplots(nplots, 1, figsize=(14, 2.5*nplots), sharex=True)
        if nplots == 1: axs = [axs]
        for ax, col in zip(axs, cols_diff[:nplots]):
            d = ukf[col].diff()
            ax.plot(t_sec, d)
            ax.set_ylabel(f"Δ{col}"); ax.grid(True, alpha=0.3)
        axs[-1].set_xlabel('timestamp [s]')
        fig.suptitle('Step-to-step changes vs timestamp', y=0.98)
        fig.tight_layout()
        plt.savefig(f"{file_name}_diff_vs_timestamp.png", dpi=150, bbox_inches='tight')
        plt.show()

    # === accel world/body/raw 對照 ===
    accel_cols = ['a_raw_x','a_world_x','a_body_x','a_raw_y','a_world_y','a_body_y','a_raw_z','a_world_z','a_body_z']
    if set(accel_cols).intersection(accel.columns):
        plt.figure(figsize=(12, 10))
        for i, axis in enumerate(['x','y','z'], start=1):
            plt.subplot(4,1,i)
            for prefix in ['a_raw_','a_world_','a_body_']:
                col = f"{prefix}{axis}"
                if col in accel.columns:
                    plt.plot(accel['timestamp'], accel[col], label=col)
            plt.legend()
        plt.subplot(4,1,4)
        if {'a_world_x','a_world_y'}.issubset(accel.columns):
            plt.plot(accel['timestamp'], np.sqrt(accel['a_world_x']**2 + accel['a_world_y']**2),
                     label='a_world_norm(x,y)', marker='x', alpha=0.5)
        plt.axhline(y=3, linestyle='--', label='xy norm = 3')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{file_name}_accel_compare.png", dpi=150, bbox_inches='tight')
        plt.show()

def find_latest_file_name(base_path: str, prefix: str = "ukf_output_", suffix: str = ".csv") -> str:
    files = [f for f in os.listdir(base_path) if f.startswith(prefix) and f.endswith(suffix)]
    if not files:
        raise FileNotFoundError(f"No files matching {prefix}*{suffix} found in {base_path}")
    time_keys = [f[len(prefix):-len(suffix)] for f in files]
    latest = max(time_keys)  # YYYY-MM-DD_HH-MM-SS 的字串可直接用字典序比較
    return latest

file_name = find_latest_file_name(base_path)
#file_name = "2025-09-10_00-07-10IMU2"
plot_sensor_fusion_logs(base_path, file_name)
