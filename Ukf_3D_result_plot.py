import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.spatial.transform import Rotation as R
import folium
from pyproj import Transformer

#file_name = "2025-08-18_23-03-48"
base_path = r"H:\CPP\Sensor Fusion 3D\main"

dof_map = {
    "nis_pos_xy": 2,    # e.g., [x, y]
    "nis_pos_z": 1,    # e.g., [z]
    "nis_vel": 2,    # e.g., [vx, vy]
    "nis_accel": 2,  # e.g., [ax, ay] (or 3 if you use 3D)
    "nis_quat": 1,   # e.g., orientation measurement dim
    "nis_bgs": 1,    # e.g., [bgx, bgy, bgz]
}

try:
    from scipy.stats import chi2
except Exception as e:
    raise ImportError("This script needs SciPy. Install with: pip install scipy") from e

def _rmse(series_est: pd.Series, series_meas: pd.Series) -> float:
    """RMSE over non-NaN overlaps."""
    # align & drop NaNs
    a = pd.to_numeric(series_est, errors="coerce")
    b = pd.to_numeric(series_meas, errors="coerce")
    m = (~a.isna()) & (~b.isna())
    if not m.any():
        return np.nan
    d = (a[m] - b[m]).to_numpy(dtype=float)
    return float(np.sqrt(np.mean(d**2)))

def _angle_wrap(x):
    """wrap angle to [-pi, pi]."""
    return (x + np.pi) % (2*np.pi) - np.pi

def _rmse_from_aligned(a: pd.Series, b: pd.Series) -> float:
    """RMSE over aligned numeric Series (NaN 忽略)."""
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce")
    m = (~a.isna()) & (~b.isna())
    if not m.any():
        return np.nan
    d = (a[m] - b[m]).astype(float).to_numpy()
    return float(np.sqrt(np.mean(d**2)))

def _angle_rmse_from_aligned(a: pd.Series, b: pd.Series) -> float:
    """RMSE for angles; use wrapped difference."""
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
    """
    以 timestamp 最近鄰對齊；tolerance_s 為最大允許時間差（秒）。
    回傳欄位：{col}_est, {col}_meas 與 {ts_col}
    """
    # 轉數值時間（若已是秒就直接轉 float）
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

    # 最近鄰對齊（左連結：以估計為基準找最近測量）
    aligned = pd.merge_asof(
        e[[ts_col, "_tsec_"] + cols],
        m[[ts_col, "_tsec_"] + cols],
        on="_tsec_", direction="nearest", tolerance=tolerance_s
    )
    # 重新命名欄位
    out = pd.DataFrame({ts_col: aligned[ts_col + "_x"]})
    for c in cols:
        out[f"{c}_est"] = aligned[c + "_x"]
        out[f"{c}_meas"] = aligned[c + "_y"]
    return out


def nis_coverage_percent(nis_df: pd.DataFrame, dof_map: dict,
                         low: float = 0.05, high: float = 0.95) -> dict:
    """
    Return percentage (0~100) of samples within [chi2_ppf(low,dof), chi2_ppf(high,dof)]
    for each NIS column specified in dof_map.
    """
    out = {}
    for col, dof in dof_map.items():
        if col not in nis_df.columns:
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

def plot_sensor_fusion_logs(base_path: str, file_name: str):
    # === Load data ===
    ukf_file = os.path.join(base_path, f"ukf_output_{file_name}.csv")
    meas_file = os.path.join(base_path, f"raw_sensor_values_{file_name}.csv")
    nis_file = os.path.join(base_path, f"nis_log_{file_name}.csv")
    theta_file = os.path.join(base_path, f"theta_comparison_{file_name}.csv")
    accel_file = os.path.join(base_path, f"accel_output_{file_name}.csv")

    ukf = pd.read_csv(ukf_file)
    meas = pd.read_csv(meas_file)
    nis = pd.read_csv(nis_file)
    theta = pd.read_csv(theta_file)
    accel = pd.read_csv(accel_file)

    quat = ukf[['qx', 'qy', 'qz', 'qw']].values
    r = R.from_quat(quat)
    ukf['theta'] = r.as_euler('zyx', degrees=False)[:, 0]
    ukf['q_norm'] = np.sqrt(ukf['qw']**2 + ukf['qx']**2 + ukf['qy']**2 + ukf['qz']**2)
    # 找出 norm > 1 的時間點
    anomalies = ukf[ukf['q_norm'] > 1.0+1e-3]
    # 顯示異常時間與 norm
    #print(anomalies[['timestamp', 'qw', 'qx', 'qy', 'qz', 'q_norm']])

    # === Plot position, velocity, accel, heading ===
    fig, axs = plt.subplots(5, 2, figsize=(20, 10))
    axs = axs.flatten()
    axs[0].plot(ukf['timestamp'], ukf['x'], label='x_est', linestyle='--', alpha=0.5)
    mask = ~meas['x'].isna()
    axs[0].plot(meas['timestamp'][mask], meas['x'][mask], label='x_meas', linestyle='--', alpha=0.5)
    axs[0].set_title("X Position"); axs[0].legend(); axs[0].grid(True)

    axs[1].plot(ukf['timestamp'], ukf['y'], label='y_est', linestyle='--', alpha=0.5)
    mask = ~meas['y'].isna()
    axs[1].plot(meas['timestamp'][mask], meas['y'][mask], label='y_meast', linestyle='--', alpha=0.5)
    axs[1].set_title("Y Position"); axs[1].legend(); axs[1].grid(True)

    axs[2].plot(ukf['timestamp'], ukf['z'], label='z_est', linestyle='--', alpha=0.5)
    mask = ~meas['z'].isna()
    axs[2].plot(meas['timestamp'][mask], meas['z'][mask], label='z_meast', linestyle='--', alpha=0.5)
    axs[2].set_title("z Position"); axs[2].legend(); axs[2].grid(True)

    axs[3].plot(ukf['timestamp'], ukf['vx'], label='vx_est', linestyle='--', alpha=0.5)
    mask = ~meas['vx'].isna()
    axs[3].plot(meas['timestamp'][mask], meas['vx'][mask], label='vx_meas', linestyle='--', alpha=0.5)
    axs[3].set_title("X Velocity"); axs[3].legend(); axs[3].grid(True)

    axs[4].plot(ukf['timestamp'], ukf['vy'], label='vy_est', linestyle='--', alpha=0.5)
    mask = ~meas['y'].isna()
    axs[4].plot(meas['timestamp'][mask], meas['vy'][mask], label='vy_meas', linestyle='--', alpha=0.5)
    axs[4].set_title("Y Velocity"); axs[4].legend(); axs[4].grid(True)

    axs[5].plot(ukf['timestamp'], ukf['ax'], label='ax_est', linestyle='--', alpha=0.5)
    axs[5].plot(meas['timestamp'], meas['ax'], label='ax_meas', linestyle='--', alpha=0.5)
    axs[5].set_title("X Acceleration"); axs[5].legend(); axs[5].grid(True)

    axs[6].plot(ukf['timestamp'], ukf['ay'], label='ay_est', linestyle='--', alpha=0.5)
    axs[6].plot(meas['timestamp'], meas['ay'], label='ay_meas_tilt', linestyle='--', alpha=0.5)
    axs[6].set_title("Y Acceleration"); axs[6].legend(); axs[6].grid(True)

    axs[7].plot(ukf['timestamp'], ukf['az'], label='az_est', linestyle='--', alpha=0.5)
    axs[7].plot(meas['timestamp'], meas['az'], label='az_meas_tilt', linestyle='--', alpha=0.5)
    axs[7].set_title("Z Acceleration"); axs[7].legend(); axs[7].grid(True)

    axs[8].plot(theta['timestamp'], theta['predicted_theta'], label='theta_est', linestyle='--', alpha=0.5)
    axs[8].plot(theta['timestamp'], theta['measured_theta'], label='theta_meas', linestyle='--', alpha=0.5)
    axs[8].set_title("Yaw"); axs[8].legend(); axs[8].grid(True)

    plt.suptitle("Estimated vs. Meaurement " + file_name)
    plt.tight_layout()
    plt.savefig(file_name + "Estimated vs. Meaurement.png")
    plt.show()

    # === Plot gyro bias ===
    plt.figure(figsize=(14, 8))    
    plt.subplot(3,1,1)
    plt.plot(ukf['timestamp'], ukf['bgx'])
    plt.ylabel("bgx")
    plt.xlabel("timestamp")    
    plt.subplot(3,1,2)
    plt.plot(ukf['timestamp'], ukf['bgy'])
    plt.ylabel("bgy")
    plt.xlabel("timestamp") 
    plt.subplot(3,1,3)
    plt.plot(ukf['timestamp'], ukf['bgz'])
    plt.ylabel("bgz")
    plt.xlabel("Timestamp")   
    plt.suptitle("Gyro Biases " + file_name)
    plt.tight_layout()
    plt.savefig(file_name + "Gyro Bias.png")
    plt.show()

    # === Plot NIS ===
    result = nis_coverage_percent(nis,dof_map)    
    print(f"Mean NIS_pos_xy={nis['nis_pos_xy'].mean():.3f} and within chi2_ppf is {result['nis_pos_xy']:.3f}%")
    print(f"Mean NIS_pos_z={nis['nis_pos_z'].mean():.3f} and within chi2_ppf is {result['nis_pos_z']:.3f}%")
    print(f"Mean NIS_vel={nis['nis_vel'].mean():.3f} and within chi2_ppf is {result['nis_vel']:.3f}%")
    print(f"Mean NIS_accel={nis['nis_accel'].mean():.3f} and within chi2_ppf is {result['nis_accel']:.3f}%")
    print(f"Mean NIS_quat={nis['nis_quat'].mean():.3f} and within chi2_ppf is {result['nis_quat']:.3f}%")
    print(f"Mean NIS_bgs={nis['nis_bgs'].mean():.3f} and within chi2_ppf is {result['nis_bgs']:.3f}%")
    
    
    # === RMSE comparison for both ESTIMATE and PREDICT (nearest-time alignment) ===
    cols_rmse = ['x', 'y', 'z', 'vx', 'vy', 'ax', 'ay', 'az']
    pred_cols = [f"{c}_pred" for c in cols_rmse]  # 期待 ukf CSV 內若有 *_pred 欄位

    # 對齊：Estimate vs Measurement
    aligned_est = _nearest_align(
        ukf[['timestamp'] + cols_rmse],
        meas[['timestamp'] + cols_rmse],
        cols=cols_rmse, ts_col='timestamp', tolerance_s=0.05
    )

    # 對齊：Predict vs Measurement（若無 *_pred 欄位，結果會是 NaN）
    if set(pred_cols).issubset(ukf.columns):
        ukf_pred = ukf[['timestamp'] + pred_cols].copy()
        # 先把 *_pred 欄位改名成原名，方便複用同一流程
        for c in cols_rmse:
            ukf_pred.rename(columns={f"{c}_pred": c}, inplace=True)
        aligned_pred = _nearest_align(
            ukf_pred[['timestamp'] + cols_rmse],
            meas[['timestamp'] + cols_rmse],
            cols=cols_rmse, ts_col='timestamp', tolerance_s=0.05
        )
    else:
        aligned_pred = None
        missing = [c for c in pred_cols if c not in ukf.columns]
        print(f"[WARN] Predict columns not found in ukf CSV, skip PRED RMSE. Missing: {missing}")

    def _summary_rows(aligned_df, label_prefix):
        rows = []
        for c in cols_rmse:
            est_or_pred = pd.to_numeric(aligned_df[f"{c}_est"], errors="coerce")
            meas_c = pd.to_numeric(aligned_df[f"{c}_meas"], errors="coerce")
            m = (~est_or_pred.isna()) & (~meas_c.isna())
            n_valid = int(m.sum())
            rmse_v = _rmse_from_aligned(est_or_pred, meas_c)
            mean_a = float(est_or_pred[m].mean()) if n_valid > 0 else np.nan
            mean_m = float(meas_c[m].mean()) if n_valid > 0 else np.nan
            rows.append({
                "signal": c,
                f"RMSE_{label_prefix}": rmse_v,
                f"N_{label_prefix}": n_valid,
                f"mean_{label_prefix}": mean_a,
                "mean_meas": mean_m  # 測量均值共用一欄即可（以最後一次覆蓋，值相同）
            })
        return rows

    # 先做 EST
    rows_est = _summary_rows(aligned_est, "est")

    # 再做 PRED（若存在）
    if aligned_pred is not None:
        rows_pred = _summary_rows(aligned_pred, "pred")
        # 合併同一 signal 的兩組結果
        merged_rows = []
        by_sig = {r["signal"]: r for r in rows_est}
        for r in rows_pred:
            sig = r["signal"]
            base = by_sig.get(sig, {"signal": sig})
            base.update(r)  # 把 pred 欄位加上去
            merged_rows.append(base)
        # 把純 est 但 pred 缺席的補上
        for sig, r in by_sig.items():
            if not any(rr["signal"] == sig for rr in merged_rows):
                merged_rows.append(r)
    else:
        merged_rows = rows_est

    rmse_table = pd.DataFrame(merged_rows)

    # === theta RMSE ===
    # === RMSE (estimate vs measurement) — concise, single value per signal ===
    cols_rmse = ['x', 'y', 'z', 'vx', 'vy', 'ax', 'ay', 'az']

    # 以最近鄰對齊，確保 timestamp 不一致時仍能計算（輸出仍是簡潔的一行一個 RMSE）
    aligned = _nearest_align(
        ukf[['timestamp'] + cols_rmse],
        meas[['timestamp'] + cols_rmse],
        cols=cols_rmse, ts_col='timestamp', tolerance_s=0.05
    )

    rmse_dict = {}
    for c in cols_rmse:
        rmse_dict[f'RMSE_{c}'] = _rmse_from_aligned(aligned[f'{c}_est'], aligned[f'{c}_meas'])

    '''
    # theta（yaw）：用 ukf 四元數轉的 theta 對 theta_comparison 的 measured_theta 計算
    if 'measured_theta' in theta.columns:
        aligned_theta = _nearest_align(
            pd.DataFrame({'timestamp': ukf['timestamp'], 'theta': ukf['theta']}),
            pd.DataFrame({'timestamp': theta['timestamp'], 'theta': theta['measured_theta']}),
            cols=['theta'], ts_col='timestamp', tolerance_s=0.05
        )
        rmse_theta = _angle_rmse_from_aligned(aligned_theta['theta_est'], aligned_theta['theta_meas'])
    else:
        rmse_theta = np.nan
    rmse_dict['RMSE_theta'] = rmse_theta
    '''
        # === theta RMSE ===
    # 改成直接從 theta.csv 的 predicted_theta vs measured_theta 計算
    if {'predicted_theta', 'measured_theta'}.issubset(theta.columns):
        # 直接以 theta.csv 內的 timestamp 做最近鄰對齊，避免與 ukf['theta'] 混用
        aligned_theta = _nearest_align(
            theta[['timestamp', 'predicted_theta']].rename(columns={'predicted_theta': 'theta'}),
            theta[['timestamp', 'measured_theta']].rename(columns={'measured_theta': 'theta'}),
            cols=['theta'], ts_col='timestamp', tolerance_s=0.05
        )
        rmse_theta = _angle_rmse_from_aligned(
            aligned_theta['theta_est'],  # 對齊後的 predicted_theta
            aligned_theta['theta_meas']  # 對齊後的 measured_theta
        )
    else:
        rmse_theta = np.nan
    rmse_dict['RMSE_theta'] = rmse_theta

    # --- 輸出（console + txt）---
    lines = [f"=== RMSE (est vs meas), {file_name} ==="]
    for key in ['RMSE_x','RMSE_y','RMSE_z','RMSE_vx','RMSE_vy','RMSE_ax','RMSE_ay','RMSE_az','RMSE_theta']:
        v = rmse_dict.get(key, np.nan)
        lines.append(f"{key}: {v:.6f}" if pd.notna(v) else f"{key}: NaN")

    text = "\n".join(lines)
    print("\n" + text + "\n")

        # --- 輸出（console + txt）---
    lines = [f"=== Metrics (est vs meas) — {file_name} ===",
             ">> RMSE"]
    for key in ['RMSE_x','RMSE_y','RMSE_z','RMSE_vx','RMSE_vy','RMSE_ax','RMSE_ay','RMSE_az','RMSE_theta']:
        v = rmse_dict.get(key, np.nan)
        lines.append(f"{key}: {v:.6f}" if pd.notna(v) else f"{key}: NaN")

    # NIS 平均與 coverage（5%~95%）
    nis_cols = ['nis_pos_xy','nis_pos_z','nis_vel','nis_accel','nis_quat','nis_bgs']
    nis_means = {}
    for k in nis_cols:
        if k in nis.columns:
            nis_means[k] = pd.to_numeric(nis[k], errors='coerce').dropna().mean()
        else:
            nis_means[k] = np.nan
    nis_covs = nis_coverage_percent(nis, dof_map, low=0.05, high=0.95)

    lines.append("\n>> NIS Means")
    for k in nis_cols:
        v = nis_means.get(k, np.nan)
        lines.append(f"{k:>10s}: {v:.6f}" if pd.notna(v) else f"{k:>10s}: NaN")

    lines.append("\n>> NIS Coverage within [5%, 95%] (chi2)")
    for k in nis_cols:
        v = nis_covs.get(k, np.nan)
        lines.append(f"{k:>10s}: {v:.3f}%" if pd.notna(v) else f"{k:>10s}: NaN")

    text = "\n".join(lines)
    print("\n" + text + "\n")

    # 存成 TXT（放在 base_path）
    txt_path = f"{file_name}_rmse.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"[Saved Metrics TXT] {txt_path}")
    #########################################################
    plt.figure(figsize=(14, 8))
    plt.suptitle("NIS over Time "  + file_name)
    plt.subplot(5, 1, 1)
    plt.plot(nis['timestamp'], nis['nis_pos_xy'], label='NIS - Pos_xy')
    plt.axhline(y=5.99, color='r', linestyle='--')
    plt.ylabel('NIS_pos_xy'); plt.xlabel("Timestamp"); plt.yscale('log'); plt.legend()

    plt.subplot(5, 1, 1)
    plt.plot(nis['timestamp'], nis['nis_pos_xy'], label='NIS - Pos_xy')
    plt.axhline(y=5.99, color='r', linestyle='--')
    plt.ylabel('NIS_pos_xy'); plt.xlabel("Timestamp"); plt.yscale('log'); plt.legend()

    plt.subplot(5, 1, 2)
    plt.plot(nis['timestamp'], nis['nis_vel'], label='NIS - Vel')
    plt.axhline(y=5.99, color='r', linestyle='--')
    plt.ylabel('NIS_vel'); plt.xlabel("Timestamp"); plt.yscale('log'); plt.legend()

    plt.subplot(5, 1, 3)
    plt.plot(nis['timestamp'], nis['nis_accel'], label='NIS - Accel')
    plt.axhline(y=7.81, color='r', linestyle='--')
    plt.ylabel('NIS_accel'); plt.xlabel("Timestamp"); plt.yscale('log'); plt.legend()

    plt.subplot(5, 1, 4)
    plt.plot(nis['timestamp'], nis['nis_quat'], label='NIS - Quat')
    plt.axhline(y=3.84, color='r', linestyle='--')
    plt.ylabel('NIS_Quat'); plt.xlabel("Timestamp"); plt.yscale('log'); plt.legend()

    plt.subplot(5, 1, 5)
    plt.plot(nis['timestamp'], nis['nis_bgs'], label='NIS - bgs')
    plt.axhline(y=3.84, color='r', linestyle='--')
    plt.ylabel('NIS_bgs'); plt.xlabel("Timestamp"); plt.yscale('log'); plt.legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.98])
    plt.savefig(file_name + "NIS.png")
    plt.show()

    # === NIS with chi-square bounds (no window) ===
    nis_cols = ['nis_pos_xy','nis_pos_z','nis_vel','nis_accel','nis_quat','nis_bgs']

    plt.figure(figsize=(14, 10))
    plt.suptitle(f"NIS with 5% and 95% chi-square bounds\n{file_name}")
    for i, col in enumerate(nis_cols, start=1):
        ax = plt.subplot(len(nis_cols), 1, i)
        if col not in nis.columns or col not in dof_map:
            ax.text(0.5, 0.5, f'{col} missing',
                    ha='center', va='center', transform=ax.transAxes)
            continue

        dof = dof_map[col]
        lo = chi2.ppf(0.05, dof)
        hi = chi2.ppf(0.95, dof)

        t = nis['timestamp']
        v = pd.to_numeric(nis[col], errors='coerce')

        ax.plot(t, v, label=col, linewidth=1.0)
        ax.axhline(y=lo, color='g', linestyle='--', label='chi2 5%')
        ax.axhline(y=hi, color='r', linestyle='--', label='chi2 95%')

        # 顯示超出區間的點
        inside = (v >= lo) & (v <= hi)
        ax.scatter(t[~inside], v[~inside], color='orange', s=8, alpha=0.7, label='outside')

        #ax.set_yscale('log')
        ax.set_ylabel(col)
        ax.grid(True, alpha=0.3)
        if i == len(nis_cols):
            ax.set_xlabel("Timestamp")
        ax.legend(loc='best', fontsize=8)

    plt.tight_layout(rect=[0, 0.05, 1, 0.97])
    plt.savefig(f"{file_name}_NIS_with_bounds.png", dpi=150, bbox_inches='tight')
    plt.show()


    # === Plot residuals y ===
    plt.figure(figsize=(14, 10))
    plt.suptitle("Measurement Residuals (y) Over Time "  + file_name)

    plt.subplot(5, 1, 1)
    plt.plot(nis['timestamp'], nis['y_pos[0]'], label='y_pos[0] (x)', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['y_pos[1]'], label='y_pos[1] (y)', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['y_pos[2]'], label='y_pos[2] (y)', linestyle='--', alpha=0.5)
    plt.ylabel('Pos Residual'); plt.xlabel("Timestamp"); plt.legend(); plt.grid(True)

    plt.subplot(5, 1, 2)
    plt.plot(nis['timestamp'], nis['y_vel[0]'], label='y_vel[0] (x)', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['y_vel[1]'], label='y_vel[1] (y)', linestyle='--', alpha=0.5)
    plt.ylabel('Vel Residual'); plt.xlabel("Timestamp"); plt.legend(); plt.grid(True)

    plt.subplot(5, 1, 3)
    plt.plot(nis['timestamp'], nis['y_accel[0]'], label='y_accel[0] (x)', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['y_accel[1]'], label='y_accel[1] (y)', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['y_accel[2]'], label='y_accel[2] (z)', linestyle='--', alpha=0.5)
    plt.ylabel('Accel Residual'); plt.xlabel("Timestamp"); plt.legend(); plt.grid(True)

    plt.subplot(5, 1, 4)
    plt.plot(nis['timestamp'], nis['y_quat'], label='y_quat', linestyle='--', alpha=0.5)
    plt.ylabel("Quat Residual"); plt.xlabel("Timestamp"); plt.legend(); plt.grid(True)

    plt.subplot(5, 1, 5)
    plt.plot(nis['timestamp'], nis['y_bgs'], label='y_bgs', linestyle='--', alpha=0.5)
    plt.ylabel("BGS Residual"); plt.xlabel("Timestamp"); plt.legend(); plt.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.98])
    plt.savefig(file_name + "Innovation vs Timestamp.png")
    plt.show()

    # === Plot Q and R over time ===
    plt.figure(figsize=(14, 14))
    plt.suptitle("Adaptive Q and R Over Time "  + file_name)

    plt.subplot(10, 1, 1)
    plt.plot(nis['timestamp'], nis['Q_pos_x'], label='Q_pos_x', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['Q_pos_y'], label='Q_pos_y', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['Q_pos_z'], label='Q_pos_z', linestyle='--', alpha=0.5)
    plt.ylabel("Q (Position)"); plt.xlabel("Timestamp"); plt.legend()

    plt.subplot(10, 1, 2)
    plt.plot(nis['timestamp'], nis['Q_vel_x'], label='Q_vel_x', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['Q_vel_y'], label='Q_vel_y', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['Q_vel_z'], label='Q_vel_z', linestyle='--', alpha=0.5)
    plt.ylabel("Q (Velocity)"); plt.xlabel("Timestamp"); plt.legend()

    plt.subplot(10, 1, 3)
    plt.plot(nis['timestamp'], nis['Q_accel_x'], label='Q_accel_x', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['Q_accel_y'], label='Q_accel_y', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['Q_accel_z'], label='Q_accel_z', linestyle='--', alpha=0.5)
    plt.ylabel("Q (Acceleration)"); plt.xlabel("Timestamp"); plt.legend()

    plt.subplot(10, 1, 4)
    plt.plot(nis['timestamp'], nis['Q_quat_qw'], label='Q_quat_qw', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['Q_quat_qx'], label='Q_quat_qx', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['Q_quat_qy'], label='Q_quat_qy', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['Q_quat_qz'], label='Q_quat_qz', linestyle='--', alpha=0.5)
    plt.ylabel("Q (Quaternion)"); plt.xlabel("Timestamp"); plt.legend()

    plt.subplot(10, 1, 5)
    plt.plot(nis['timestamp'], nis['Q_bgs_x'], label='Q_bgs_x', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['Q_bgs_y'], label='Q_bgs_y', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['Q_bgs_z'], label='Q_bgs_z', linestyle='--', alpha=0.5)
    plt.ylabel("Q (Bgs)"); plt.xlabel("Timestamp"); plt.legend()

    plt.subplot(10, 1,6)
    plt.plot(nis['timestamp'], nis['R_pos_x'], label='R_pos_x', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['R_pos_y'], label='R_pos_y', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['R_pos_z'], label='R_pos_z', linestyle='--', alpha=0.5)
    plt.ylabel("R (Position)"); plt.xlabel("Timestamp"); plt.legend()

    plt.subplot(10, 1, 7)
    plt.plot(nis['timestamp'], nis['R_vel_x'], label='R_vel_x', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['R_vel_y'], label='R_vel_y', linestyle='--', alpha=0.5)
    plt.ylabel("R (Velocity)"); plt.xlabel("Timestamp"); plt.legend()

    plt.subplot(10, 1, 8)
    plt.plot(nis['timestamp'], nis['R_accel_x'], label='R_accel_x', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['R_accel_y'], label='R_accel_y', linestyle='--', alpha=0.5)
    plt.plot(nis['timestamp'], nis['R_accel_z'], label='R_accel_z', linestyle='--', alpha=0.5)
    plt.ylabel("R (Acceleration)"); plt.xlabel("Timestamp"); plt.legend()

    plt.subplot(10, 1, 9)
    plt.plot(nis['timestamp'], nis['R_quat'], label='R_quat', linestyle='--', alpha=0.5)
    plt.ylabel("R (Quat)"); plt.xlabel("Timestamp"); plt.legend()

    plt.subplot(10, 1, 10)
    plt.plot(nis['timestamp'], nis['R_bgs'], label='R_bgs', linestyle='--', alpha=0.5)
    plt.ylabel("R (bgs)"); plt.xlabel("Timestamp"); plt.legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.98])
    plt.savefig(file_name + "Q R over timestamp.png")
    plt.show()

    # === Plot x and y over time ===
    plt.figure(figsize=(10,10))
    mask = ~meas['x'].isna()
    plt.plot(ukf['x'], ukf['y'], label='trace_est',marker='o')
    plt.plot(meas['x'][mask], meas['y'][mask], label='trace_meas')
    plt.legend()
    plt.grid(axis='both')
    plt.xlabel('x (meter)')
    plt.ylabel('y (meter)')    
    plt.axis('equal')
    plt.ylim([-1000,3000])
    plt.title("Trajectory " + file_name)
    plt.savefig(file_name + "Trajectory.png")
    plt.show()

    # === Plot theta over time ===
    plt.figure(figsize=(15,5))
    plt.plot(theta['timestamp'], theta['predicted_theta'], label='predicted_theta',marker="x")
    plt.plot(theta['timestamp'], theta['measured_theta'], label='measured_theta')
    plt.legend()
    plt.xlabel('timestamp')
    plt.ylabel('theta')
    plt.ylim([-3.5,3.5])
    plt.title("Theta " + file_name)
    plt.grid(axis='both')
    plt.savefig(file_name + "Theta.png")
    plt.show()

    # === Plot theta over time ===
    '''
    # 複製一份避免修改原始 DataFrame
    theta_plot = theta.copy()
    # 將 measured_theta < π/2 的值加上 π
    theta_plot.loc[theta_plot['predicted_theta'] < np.pi/2, 'predicted_theta'] += np.pi
    plt.figure(figsize=(15,5))
    plt.plot(theta_plot['timestamp'], theta_plot['predicted_theta'], label='predicted_theta')
    plt.plot(theta_plot['timestamp'], theta_plot['measured_theta'], label='measured_theta')
    plt.legend()
    plt.xlabel('timestamp')
    plt.ylim([-4.0,4.0])
    plt.ylabel('theta')
    plt.title("Theta " + file_name)
    plt.grid(axis='both')
    plt.savefig(file_name + "Theta_new.png")
    plt.show()
    '''

    # === Plot theta over time ===
    r = R.from_quat(ukf[['qx', 'qy', 'qz', 'qw']].values)
    eulers = r.as_euler('zyx', degrees=False) 
    plt.figure(figsize=(12, 4))
    plt.title("Euler " + file_name)
    plt.plot(ukf['timestamp'], eulers[:, 0], label='yaw (theta)', linestyle='-', alpha=0.7); plt.grid(True)
    plt.plot(ukf['timestamp'], eulers[:, 1], label='pitch', linestyle='--', alpha=0.7); plt.grid(True)
    plt.plot(ukf['timestamp'], eulers[:, 2], label='roll', linestyle=':', alpha=0.7); plt.grid(True)
    #plt.plot(ukf['timestamp'], abs(eulers[:, 0]), label='abs(yaw) (theta)', linewidth=1.5); plt.grid(True)
    plt.title("Euler Angles from Quaternion (ZYX)")
    plt.xlabel("timestamp")
    plt.ylabel("radians")
    plt.legend()    
    plt.tight_layout()
    plt.savefig(file_name + " Euler.png")
    plt.show()

    # === Plot quaternion over time ===
    plt.figure(figsize=(12, 6))
    plt.suptitle("Quaternion " + file_name)
    plt.subplot(4,1,1)
    plt.plot(ukf['timestamp'], ukf['qw'], label='qw'); plt.grid(True)
    plt.xlabel("timestamp")
    plt.ylabel("qw")
    plt.subplot(4,1,2)
    plt.plot(ukf['timestamp'], ukf['qx'], label='qx'); plt.grid(True)
    plt.xlabel("timestamp")
    plt.ylabel("qx")
    plt.subplot(4,1,3)
    plt.plot(ukf['timestamp'], ukf['qy'], label='qy'); plt.grid(True)
    plt.xlabel("timestamp")
    plt.ylabel("qy")
    plt.subplot(4,1,4)
    plt.plot(ukf['timestamp'], ukf['qz'], label='qz'); plt.grid(True)
    plt.title("Quaternion")
    plt.xlabel("timestamp")
    plt.ylabel("qz")
    plt.legend()    
    plt.tight_layout()
    plt.savefig(file_name + " Quaternion.png")
    plt.show()

    # === Plot position and R/Q ===
    '''
    fig, axs = plt.subplots(4, 2, figsize=(24, 10))
    axs = axs.flatten()
    axs[0].plot(ukf['timestamp'], ukf['x'], label='x_est', linestyle='--', alpha=0.5)
    mask = ~meas['x'].isna()
    axs[0].plot(meas['timestamp'][mask], meas['x'][mask], label='x_meas_tilt', linestyle='--', alpha=0.5)
    axs[0].set_title("X Position"); axs[0].legend()

    axs[1].plot(ukf['timestamp'], ukf['y'], label='y_est', linestyle='--', alpha=0.5)
    mask = ~meas['y'].isna()
    axs[1].plot(meas['timestamp'][mask], meas['y'][mask], label='y_meas_tilt', linestyle='--', alpha=0.5)
    axs[1].set_title("Y Position"); axs[1].legend()

    axs[2].plot(ukf['timestamp'], ukf['z'], label='z_est', linestyle='--', alpha=0.5)
    mask = ~meas['z'].isna()
    axs[2].plot(meas['timestamp'][mask], meas['z'][mask], label='z_meas_tilt', linestyle='--', alpha=0.5)
    axs[2].set_title("Z Position"); axs[2].legend()

    axs[2].plot(nis['timestamp'], nis['Q_pos_x']/nis['R_pos_x'], label='Q/R_pos_x', linestyle='--', alpha=0.5)
    axs[2].set_title("Q/R Pos X"); axs[2].legend()

    axs[3].plot(nis['timestamp'], nis['Q_pos_y']/nis['R_pos_y'], label='Q/R_pos_y', linestyle='--', alpha=0.5)
    axs[3].set_title("Q/R Pos Y"); axs[3].legend()

    axs[4].plot(nis['timestamp'], nis['Q_vel_x']/nis['R_vel_x'], label='Q/R_vel_x', linestyle='--', alpha=0.5)
    axs[4].set_title("Q/R vel X"); axs[4].legend()

    axs[5].plot(nis['timestamp'], nis['Q_vel_y']/nis['R_vel_y'], label='Q/R_vel_y', linestyle='--', alpha=0.5)
    axs[5].set_title("Q/R vel Y"); axs[5].legend()

    axs[6].plot(nis['timestamp'], nis['Q_accel_x']/nis['R_accel_x'], label='Q/R_accel_x', linestyle='--', alpha=0.5)
    axs[6].set_title("Q/R accel X"); axs[6].legend()

    axs[7].plot(nis['timestamp'], nis['Q_accel_y']/nis['R_accel_y'], label='Q/R_accel_y', linestyle='--', alpha=0.5)
    axs[7].set_title("Q/R accel Y"); axs[7].legend()
    plt.tight_layout()

    #plt.savefig(file_name + " QR Ratio and Trajectory.png")
    plt.show()
    '''

    # === Plot Δpos, Δvel, Δacc vs timestamp (optionally per Δt)
    # 若 timestamp 是 datetime，轉成秒；若已是秒就直接用
    t = ukf['timestamp']
    if np.issubdtype(t.dtype, np.datetime64):
        t_sec = (pd.to_datetime(t) - pd.to_datetime(t).iloc[0]).dt.total_seconds()
    else:
        t_sec = t.astype(float)

    # 是否要看「變化量/Δt」（近似導數）；若只想看差分就設 False
    per_dt = False
    dt = pd.Series(np.diff(t_sec, prepend=t_sec.iloc[0]))

    fig, axs = plt.subplots(3, 2, figsize=(18, 10), sharex=True)
    axes = axs.ravel()

    cols = ['x', 'y', 'z','vx', 'vy','vz' ,'ax', 'ay','az']
    titles = [r'$\Delta x$', r'$\Delta y$',r'$\Delta z$',  r'$\Delta v_x$', r'$\Delta v_y$',  r'$\Delta v_z$', r'$\Delta a_x$', r'$\Delta a_y$', r'$\Delta a_z$']

    for ax, col, title in zip(axes, cols, titles):
        d = ukf[col].diff()
        y = d / dt if per_dt else d
        ax.plot(t_sec, y)
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)

    axes[-2].set_xlabel('timestamp [s]')
    axes[-1].set_xlabel('timestamp [s]')
    fig.suptitle('Step-to-step changes vs timestamp', y=0.98)
    fig.tight_layout()

    plt.savefig(f"{file_name}_diff_vs_timestamp.png", dpi=150, bbox_inches='tight')
    plt.show()

    ######################
    plt.figure()
    plt.subplot(4,1,1)
    plt.plot(accel['timestamp'],accel['a_raw_x'],label='a_raw_x')
    plt.plot(accel['timestamp'],accel['a_world_x'],label='a_world_x', marker='x', alpha=0.5)
    plt.plot(accel['timestamp'],accel['a_body_x'],label='a_body_x')
    plt.legend()
    plt.subplot(4,1,2)
    plt.plot(accel['timestamp'],accel['a_raw_y'],label='a_raw_y')
    plt.plot(accel['timestamp'],accel['a_world_y'],label='a_world_y', marker='x', alpha=0.5)
    plt.plot(accel['timestamp'],accel['a_body_y'],label='a_body_y')
    plt.legend()
    plt.subplot(4,1,3)
    plt.plot(accel['timestamp'],accel['a_raw_z'],label='a_raw_z')
    plt.plot(accel['timestamp'],accel['a_world_z'],label='a_world_z', marker='x', alpha=0.5)
    plt.plot(accel['timestamp'],accel['a_body_z'],label='a_body_z')
    plt.legend()
    plt.subplot(4,1,4)
    plt.plot(accel['timestamp'],np.sqrt(accel['a_world_x']**2 + accel['a_world_y']**2),label='a_world_norm for x y', marker='x', alpha=0.5)
    plt.axhline(y=3, color='r', linestyle='--', label='x y norm at 3')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{file_name}_accel_compare.png", dpi=150, bbox_inches='tight')
    plt.show()
    plt.show()
    


def find_latest_file_name(base_path: str, prefix: str = "ukf_output_", suffix: str = ".csv") -> str:
    files = [f for f in os.listdir(base_path) if f.startswith(prefix) and f.endswith(suffix)]
    if not files:
        raise FileNotFoundError(f"No files matching {prefix}*{suffix} found in {base_path}")
    # 擷取中間的時間字串
    time_keys = [f[len(prefix):-len(suffix)] for f in files]
    latest = max(time_keys)
    return latest


file_name = find_latest_file_name(base_path)  # 自動取得最新檔案時間字串
#print(file_name)
#file_name =  "2025-09-20_01-38-21_IMU1"

plot_sensor_fusion_logs(base_path, file_name)