import io
import json
import urllib.request
from datetime import datetime, timezone

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from pyproj import Geod
from scipy.interpolate import PchipInterpolator

OPENMETEO_PRESSURE_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100]
ALL_PHASES = ["Cruise", "Climb", "Descent", "Ground / Taxi", "Transition / Level-off"]
KTS_TO_MS = 1852.0 / 3600.0
FT_TO_M = 0.3048


def bada_isa_pressure_hpa(alt_ft: np.ndarray) -> np.ndarray:
    """คำนวณความดันบรรยากาศมาตรฐาน BADA 3.8 (hPa) รองรับทั้งใต้และเหนือ Tropopause (11,000 m)"""
    h_m = np.asarray(alt_ft, dtype=float) * FT_TO_M
    T0 = 288.15
    p0 = 1013.25  # hPa
    R = 287.05287
    g0 = 9.80665
    beta = -0.0065
    h_trop = 11000.0
    exp_p = -g0 / (beta * R)  # ~5.25583

    T_trop = T0 + beta * h_trop
    p_trop = p0 * (T_trop / T0) ** exp_p

    p_below = p0 * (np.maximum(T0 + beta * h_m, 1.0) / T0) ** exp_p
    p_above = p_trop * np.exp(-g0 / (R * T_trop) * (h_m - h_trop))
    return np.where(h_m <= h_trop, p_below, p_above)


def load_and_clean_fr24(file_obj):
    df_raw = pd.read_csv(file_obj)
    raw_count = len(df_raw)

    required_cols = {"Timestamp", "Position", "Altitude", "Speed", "Direction"}
    missing = required_cols - set(df_raw.columns)
    if missing:
        raise ValueError(f"ไม่พบคอลัมน์ที่จำเป็นในไฟล์ CSV: {sorted(missing)}")

    df = df_raw.copy()
    df[["Lat", "Lon"]] = df["Position"].astype(str).str.split(",", expand=True).astype(float)
    df = df.dropna(subset=["Timestamp", "Lat", "Lon", "Altitude", "Speed", "Direction"])
    df = df.sort_values("Timestamp").drop_duplicates(subset="Timestamp").reset_index(drop=True)
    after_basic = len(df)

    # 1. De-spike Altitude: ตัดจุดที่ความสูงกระโดดผิดปกติ (> 10,000 ft/min)
    dt = df["Timestamp"].diff()
    rocd = (df["Altitude"].diff() / dt) * 60.0
    valid_alt = (rocd.abs() <= 10000.0) | rocd.isna()
    alt_removed = int((~valid_alt).sum())
    df = df[valid_alt].reset_index(drop=True)

    # 2. De-spike Speed: ตัด Glitch ความเร็วตกวูบกลางอากาศ, กระโดดจากมัธยฐาน > 120 kt, หรือ dGS/dt > 15 kt/s
    med_spd = df["Speed"].rolling(window=5, center=True, min_periods=1).median()
    dt_spd = df["Timestamp"].diff()
    gs_accel_kts = (df["Speed"].diff() / dt_spd).abs()
    valid_spd = (
        ((df["Speed"] - med_spd).abs() <= 120.0)
        & ~((df["Altitude"] > 10000.0) & (df["Speed"] < 150.0))
        & ((gs_accel_kts <= 15.0) | gs_accel_kts.isna())
    )
    spd_removed = int((~valid_spd).sum())
    df = df[valid_spd].reset_index(drop=True)

    if len(df) < 2:
        raise ValueError("ข้อมูลหลังคลีนเหลือน้อยกว่า 2 จุด กรุณาตรวจสอบไฟล์ CSV ต้นฉบับ")

    return df, {
        "raw_rows": raw_count,
        "dropped_na_dup": raw_count - after_basic,
        "alt_spikes_removed": alt_removed,
        "spd_spikes_removed": spd_removed,
        "clean_rows": len(df),
        "removed_rows": raw_count - len(df),
    }


def resample_1hz(df: pd.DataFrame) -> pd.DataFrame:
    t_raw = df["Timestamp"].to_numpy(dtype=float)
    t_1hz = np.arange(int(t_raw[0]), int(t_raw[-1]) + 1, 1, dtype=float)

    lat_1hz = PchipInterpolator(t_raw, df["Lat"].to_numpy(dtype=float))(t_1hz)
    lon_1hz = PchipInterpolator(t_raw, df["Lon"].to_numpy(dtype=float))(t_1hz)
    alt_1hz = np.interp(t_1hz, t_raw, df["Altitude"].to_numpy(dtype=float))
    spd_1hz = np.interp(t_1hz, t_raw, df["Speed"].to_numpy(dtype=float))

    rad_unwrapped = np.unwrap(np.deg2rad(df["Direction"].to_numpy(dtype=float)))
    dir_1hz = np.rad2deg(np.interp(t_1hz, t_raw, rad_unwrapped)) % 360.0

    out = pd.DataFrame({
        "Timestamp": t_1hz.astype(int),
        "UTC": pd.to_datetime(t_1hz, unit="s", utc=True),
        "Lat": lat_1hz,
        "Lon": lon_1hz,
        "Altitude_ft": alt_1hz,
        "GS_kt": spd_1hz,
        "Track_deg": dir_1hz,
    })
    out["ROCD_fpm"] = out["Altitude_ft"].diff() * 60.0
    out["ROCD_smooth_fpm"] = out["ROCD_fpm"].rolling(window=15, center=True, min_periods=1).mean()
    out["Pressure_hPa"] = bada_isa_pressure_hpa(out["Altitude_ft"].to_numpy())
    return out


def auto_tune_parameters(df_1hz: pd.DataFrame) -> dict:
    max_alt = float(df_1hz["Altitude_ft"].max())
    auto_min_alt = max(5000, int(round((0.70 * max_alt) / 500.0) * 500))

    top_band = df_1hz[(df_1hz["Altitude_ft"] >= 0.90 * max_alt) & (df_1hz["ROCD_smooth_fpm"].abs() < 400)]
    if len(top_band) >= 20:
        rocd_std = float(top_band["ROCD_smooth_fpm"].std())
        raw_limit = max(80.0, min(150.0, 65.0 + 1.5 * rocd_std))
        auto_rocd = int(round(raw_limit / 10.0) * 10)
    else:
        auto_rocd = 100

    airborne_s = int((df_1hz["Altitude_ft"] > 100.0).sum())
    auto_dur = max(60, min(300, int(round((0.03 * airborne_s) / 15.0) * 15)))

    flight_utc = df_1hz["UTC"].iloc[0].to_pydatetime()
    flight_age_days = (datetime.now(timezone.utc) - flight_utc).days
    auto_wind = "gfs_seamless" if flight_age_days <= 7 else "ecmwf_ifs025"

    return {
        "rocd_thresh": auto_rocd,
        "min_alt": auto_min_alt,
        "min_dur": auto_dur,
        "wind_model": auto_wind,
        "max_alt": round(max_alt, 0),
        "airborne_min": round(airborne_s / 60.0, 1),
        "flight_age_days": flight_age_days,
    }


def classify_phases(df_1hz: pd.DataFrame, rocd_thresh_fpm: float = 100.0,
                    min_alt_ft: float = 10000.0, min_cruise_dur_s: int = 60) -> pd.DataFrame:
    df = df_1hz.copy()
    is_level_high = (df["ROCD_smooth_fpm"].abs() <= rocd_thresh_fpm) & (df["Altitude_ft"] >= min_alt_ft)
    seg_id = (is_level_high != is_level_high.shift()).cumsum()
    seg_lengths = is_level_high.groupby(seg_id).transform("sum")
    is_cruise = is_level_high & (seg_lengths >= min_cruise_dur_s)

    conditions = [
        is_cruise,
        (df["Altitude_ft"] < 100.0) & (df["GS_kt"] < 45.0),
        df["ROCD_smooth_fpm"] > rocd_thresh_fpm,
        df["ROCD_smooth_fpm"] < -rocd_thresh_fpm,
    ]
    choices = ["Cruise", "Ground / Taxi", "Climb", "Descent"]
    df["Phase"] = np.select(conditions, choices, default="Transition / Level-off")
    return df


def compute_geodesic_km(df_seg: pd.DataFrame) -> float:
    if len(df_seg) < 2:
        return 0.0
    geod = Geod(ellps="WGS84")
    _, _, dist_m = geod.inv(
        df_seg["Lon"].to_numpy()[:-1], df_seg["Lat"].to_numpy()[:-1],
        df_seg["Lon"].to_numpy()[1:], df_seg["Lat"].to_numpy()[1:],
    )
    return float(np.sum(dist_m) / 1000.0)


def compute_cumulative_dist_nm(df_seg: pd.DataFrame) -> np.ndarray:
    n = len(df_seg)
    if n < 2:
        return np.zeros(n, dtype=float)
    geod = Geod(ellps="WGS84")
    _, _, dist_m = geod.inv(
        df_seg["Lon"].to_numpy()[:-1], df_seg["Lat"].to_numpy()[:-1],
        df_seg["Lon"].to_numpy()[1:], df_seg["Lat"].to_numpy()[1:],
    )
    return np.concatenate([[0.0], np.cumsum(dist_m) / 1852.0])


def fetch_wind_and_compute_tas(df_1hz: pd.DataFrame, model: str = "gfs_seamless") -> tuple:
    out = df_1hz.copy()
    if model == "none":
        out["Wind_u_kt"] = np.nan
        out["Wind_v_kt"] = np.nan
        out["Temp_C"] = np.nan
        out["TAS_kt"] = np.nan
        out["TAS_ms"] = np.nan
        out["Mach"] = np.nan
        return out, "none"

    air_df = out[out["Altitude_ft"] > 1000].reset_index(drop=True)
    if len(air_df) == 0:
        air_df = out

    n_air = len(air_df)
    n_pts = max(2, min(20, int(np.ceil(n_air / 1800.0)) + 1))
    wp_idx = np.unique(np.linspace(0, n_air - 1, n_pts, dtype=int))
    wps = air_df.iloc[wp_idx].copy()

    wp_levels = sorted({min(OPENMETEO_PRESSURE_LEVELS, key=lambda x: abs(x - p)) for p in wps["Pressure_hPa"]})
    hourly_vars = []
    for p in wp_levels:
        hourly_vars.extend([f"wind_speed_{p}hPa", f"wind_direction_{p}hPa", f"temperature_{p}hPa"])

    lat_str = ",".join(f"{x:.4f}" for x in wps["Lat"])
    lon_str = ",".join(f"{x:.4f}" for x in wps["Lon"])
    start_date = out["UTC"].iloc[0].strftime("%Y-%m-%d")
    end_date = out["UTC"].iloc[-1].strftime("%Y-%m-%d")

    url = (
        f"https://historical-forecast-api.open-meteo.com/v1/forecast"
        f"?latitude={lat_str}&longitude={lon_str}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&hourly={','.join(hourly_vars)}"
        f"&wind_speed_unit=kn&models={model}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        raw_json = json.loads(resp.read().decode())

    items = raw_json if isinstance(raw_json, list) else [raw_json]

    wp_u, wp_v, wp_t = [], [], []
    for (_, wp_row), item in zip(wps.iterrows(), items):
        h = item["hourly"]
        t_hourly = (pd.to_datetime(h["time"], utc=True).astype("int64") // 10**9).to_numpy(dtype=float)
        p_near = min(wp_levels, key=lambda x: abs(x - wp_row["Pressure_hPa"]))

        wspd = np.array(h[f"wind_speed_{p_near}hPa"], dtype=float)
        wdir_rad = np.deg2rad(np.array(h[f"wind_direction_{p_near}hPa"], dtype=float))
        temp_c = np.array(h[f"temperature_{p_near}hPa"], dtype=float)

        u_arr = -wspd * np.sin(wdir_rad)
        v_arr = -wspd * np.cos(wdir_rad)

        t_wp = float(wp_row["Timestamp"])
        wp_u.append(float(np.interp(t_wp, t_hourly, u_arr)))
        wp_v.append(float(np.interp(t_wp, t_hourly, v_arr)))
        wp_t.append(float(np.interp(t_wp, t_hourly, temp_c)))

    t_all = out["Timestamp"].to_numpy(dtype=float)
    t_wps = wps["Timestamp"].to_numpy(dtype=float)
    out["Wind_u_kt"] = np.interp(t_all, t_wps, np.array(wp_u))
    out["Wind_v_kt"] = np.interp(t_all, t_wps, np.array(wp_v))
    out["Temp_C"] = np.interp(t_all, t_wps, np.array(wp_t))

    theta = np.deg2rad(out["Track_deg"])
    v_gs_e = out["GS_kt"] * np.sin(theta)
    v_gs_n = out["GS_kt"] * np.cos(theta)
    out["TAS_kt"] = np.sqrt((v_gs_e - out["Wind_u_kt"]) ** 2 + (v_gs_n - out["Wind_v_kt"]) ** 2)
    out["TAS_ms"] = out["TAS_kt"] * KTS_TO_MS

    a_ms = np.sqrt(1.4 * 287.05287 * (out["Temp_C"] + 273.15))
    out["Mach"] = out["TAS_ms"] / a_ms

    p_summary = f"{len(wps)} waypoints @ {','.join(str(p) for p in wp_levels)} hPa"
    return out, p_summary


def smooth_cruise_signals(df_1hz: pd.DataFrame, median_win: int = 5, smooth_win: int = 11) -> tuple:
    out = df_1hz.copy()
    mask = out["Phase"] == "Cruise"

    out["GS_kt_raw"] = out["GS_kt"]
    out["TAS_kt_raw"] = out["TAS_kt"] if "TAS_kt" in out.columns else np.nan

    val_stats = {
        "cruise_pts_smoothed": int(mask.sum()),
        "alt_max_adj_ft": 0.0,
        "gs_max_adj_kt": 0.0,
        "tas_max_adj_kt": 0.0,
        "tas_mae_kt": 0.0,
    }
    if not mask.any():
        return out, val_stats

    cols_to_smooth = ["Altitude_ft", "GS_kt"]
    has_tas = "TAS_kt" in out.columns and out.loc[mask, "TAS_kt"].notna().any()
    if has_tas:
        cols_to_smooth.append("TAS_kt")

    alt_before = out.loc[mask, "Altitude_ft"].copy()
    gs_before = out.loc[mask, "GS_kt"].copy()
    tas_before = out.loc[mask, "TAS_kt"].copy() if has_tas else None

    seg_ids = (mask != mask.shift()).cumsum()
    for _, grp in out[mask].groupby(seg_ids[mask]):
        idx = grp.index
        for col in cols_to_smooth:
            s = grp[col].astype(float)
            s = s.rolling(window=median_win, center=True, min_periods=1).median()
            s = s.rolling(window=smooth_win, center=True, min_periods=1).mean()
            out.loc[idx, col] = s

    if has_tas:
        out["TAS_ms"] = out["TAS_kt"] * KTS_TO_MS
        if "Temp_C" in out.columns and out.loc[mask, "Temp_C"].notna().any():
            a_ms = np.sqrt(1.4 * 287.05287 * (out.loc[mask, "Temp_C"] + 273.15))
            out.loc[mask, "Mach"] = out.loc[mask, "TAS_ms"] / a_ms
        tas_diff = (out.loc[mask, "TAS_kt"] - tas_before).abs()
        val_stats["tas_max_adj_kt"] = round(float(tas_diff.max()), 3)
        val_stats["tas_mae_kt"] = round(float(tas_diff.mean()), 3)
    else:
        out["TAS_ms"] = np.nan

    val_stats["alt_max_adj_ft"] = round(float((out.loc[mask, "Altitude_ft"] - alt_before).abs().max()), 2)
    val_stats["gs_max_adj_kt"] = round(float((out.loc[mask, "GS_kt"] - gs_before).abs().max()), 3)
    return out, val_stats


def resample_cruise_for_paper(
    df_1hz: pd.DataFrame,
    mode: str = "equal_distance",
    n_steps: int = 40,
    step_sec: int = 60,
    wind_model: str = "none",
    max_accel_ms2: float = 0.5,
) -> pd.DataFrame:
    mask = df_1hz["Phase"] == "Cruise"
    if not mask.any():
        return pd.DataFrame()

    seg_ids = (mask != mask.shift()).cumsum()
    cruise_segs = [grp for _, grp in df_1hz[mask].groupby(seg_ids[mask])]
    c_df = max(cruise_segs, key=len).copy().reset_index(drop=True)

    c_df["time_s"] = c_df["Timestamp"].to_numpy(dtype=float) - float(c_df["Timestamp"].iloc[0])
    c_df["dist_NM"] = compute_cumulative_dist_nm(c_df)

    t_vals = c_df["time_s"].to_numpy(dtype=float)
    x_vals = c_df["dist_NM"].to_numpy(dtype=float)

    if len(c_df) < 2 or x_vals[-1] <= 0 or t_vals[-1] <= 0:
        return pd.DataFrame()

    if mode == "equal_distance":
        x_grid = np.linspace(0.0, x_vals[-1], max(2, int(n_steps)) + 1)
        t_grid = np.interp(x_grid, x_vals, t_vals)
    elif mode == "equal_time":
        t_grid = np.arange(0.0, t_vals[-1] + 1e-6, max(1, int(step_sec)), dtype=float)
        if t_grid[-1] < t_vals[-1]:
            t_grid = np.append(t_grid, t_vals[-1])
        x_grid = np.interp(t_grid, t_vals, x_vals)
    else:
        raise ValueError("mode ต้องเป็น 'equal_distance' หรือ 'equal_time'")

    ref_src = x_vals if mode == "equal_distance" else t_vals
    ref_grid = x_grid if mode == "equal_distance" else t_grid

    def interp_col(col_name):
        if col_name not in c_df.columns or c_df[col_name].isna().all():
            return np.full_like(ref_grid, np.nan, dtype=float)
        return np.interp(ref_grid, ref_src, c_df[col_name].to_numpy(dtype=float))

    alt_grid = interp_col("Altitude_ft")
    gs_grid = interp_col("GS_kt")
    tas_kt_grid = interp_col("TAS_kt")
    tas_ms_grid = tas_kt_grid * KTS_TO_MS
    mach_grid = interp_col("Mach")
    temp_c_grid = interp_col("Temp_C")
    press_grid = interp_col("Pressure_hPa")

    dt_grid = np.diff(t_grid, prepend=t_grid[0])
    dx_grid = np.diff(x_grid, prepend=x_grid[0])

    spd_for_accel = tas_ms_grid if np.isfinite(tas_ms_grid).any() else gs_grid * KTS_TO_MS
    dv_grid = np.diff(spd_for_accel, prepend=spd_for_accel[0])
    accel_ms2 = np.divide(dv_grid, dt_grid, out=np.zeros_like(dv_grid), where=dt_grid > 0)
    accel_flag = np.where(np.abs(accel_ms2) > max_accel_ms2, "CHECK", "OK")

    return pd.DataFrame({
        "Step": np.arange(len(t_grid)),
        "time_s": np.round(t_grid, 2),
        "dt_s": np.round(dt_grid, 2),
        "dist_NM": np.round(x_grid, 4),
        "dx_NM": np.round(dx_grid, 4),
        "Lat": interp_col("Lat"),
        "Lon": interp_col("Lon"),
        "Altitude_ft": np.round(alt_grid, 1),
        "GS_kt": np.round(gs_grid, 2),
        "TAS_kt": np.round(tas_kt_grid, 2),
        "TAS_ms": np.round(tas_ms_grid, 3),
        "accel_ms2": np.round(accel_ms2, 4),
        "accel_flag": accel_flag,
        "Mach": np.round(mach_grid, 4),
        "Temp_C": np.round(temp_c_grid, 2),
        "Pressure_hPa": np.round(press_grid, 2),
        "Wind_model": wind_model,
    })


def summarize_phases(df_1hz: pd.DataFrame, wind_model: str = "none") -> pd.DataFrame:
    rows = []
    for phase, grp in df_1hz.groupby("Phase", sort=False):
        sub_id = (df_1hz["Phase"] != df_1hz["Phase"].shift()).cumsum().loc[grp.index]
        dist_km = sum(compute_geodesic_km(sub) for _, sub in grp.groupby(sub_id))
        dur_s = len(grp)
        mean_tas = round(grp["TAS_kt"].mean(), 2) if "TAS_kt" in grp and grp["TAS_kt"].notna().any() else np.nan
        mean_mach = round(grp["Mach"].mean(), 3) if "Mach" in grp and grp["Mach"].notna().any() else np.nan
        rows.append({
            "Phase": phase,
            "Duration_s": dur_s,
            "Duration_min": round(dur_s / 60.0, 2),
            "Distance_km": round(dist_km, 3),
            "Distance_NM": round(dist_km / 1.852, 3),
            "Mean_Alt_ft": round(grp["Altitude_ft"].mean(), 1),
            "Mean_GS_kt": round(grp["GS_kt"].mean(), 2),
            "Mean_TAS_kt": mean_tas,
            "Mean_Mach": mean_mach,
            "Wind_model": wind_model,
        })
    return pd.DataFrame(rows)


def build_excel_bytes(
    df_1hz: pd.DataFrame,
    summary_df: pd.DataFrame,
    cruise_resampled_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    selected_phases: list,
    split_sheets: bool = True,
) -> bytes:
    export_df = df_1hz.copy()
    export_df["UTC"] = export_df["UTC"].dt.tz_localize(None)
    export_df = export_df[export_df["Phase"].isin(selected_phases)].copy()

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        validation_df.to_excel(writer, sheet_name="Validation_Log", index=False)
        if len(cruise_resampled_df) > 0:
            cruise_resampled_df.to_excel(writer, sheet_name="Cruise_Resampled", index=False)
        if split_sheets:
            for phase, grp in export_df.groupby("Phase", sort=False):
                safe_name = phase.replace("/", "-").replace(" ", "_")[:31]
                grp.to_excel(writer, sheet_name=safe_name, index=False)
        else:
            export_df.to_excel(writer, sheet_name="Filtered_Data", index=False)
    buffer.seek(0)
    return buffer.getvalue()


def make_flight_profile_fig(df_1hz: pd.DataFrame, title_name: str, wind_model: str):
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.4, 1.2]}
    )
    air_df = df_1hz[df_1hz["Altitude_ft"] > 50]
    plot_df = air_df if len(air_df) > 10 else df_1hz
    c_plot = plot_df[plot_df["Phase"] == "Cruise"]

    ax1.plot(plot_df["UTC"], plot_df["Altitude_ft"], color="#2b5c8f", lw=1.8, label="Altitude (ft)")
    if len(c_plot) > 0:
        ax1.fill_between(c_plot["UTC"], 0, c_plot["Altitude_ft"], color="#f59e0b", alpha=0.25, label="Cruise Phase")
    ax1.set_ylabel("Altitude (ft)")
    ax1.set_title(f"Flight Profile & Cruise Quality Check: {title_name}")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    ax2.plot(plot_df["UTC"], plot_df["GS_kt_raw"], color="#6ee7b7", lw=1.0, alpha=0.7, label="GS raw (kt)")
    ax2.plot(plot_df["UTC"], plot_df["GS_kt"], color="#059669", lw=1.6, label="GS smoothed (kt)")
    if wind_model != "none" and len(c_plot) > 0:
        ax2.plot(c_plot["UTC"], c_plot["TAS_kt_raw"], color="#fca5a5", lw=1.0, alpha=0.75, label="Cruise TAS raw (kt)")
        ax2.plot(c_plot["UTC"], c_plot["TAS_kt"], color="#dc2626", lw=2.0, label="Cruise TAS smoothed (kt)")
    ax2.set_ylabel("Speed (kt)")
    ax2.set_xlabel("UTC Time")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", ncol=2, fontsize=9)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.tight_layout()
    return fig


# =====================================================================
# Streamlit Web UI
# =====================================================================
st.set_page_config(page_title="FR24 Easy Panel 2.1", page_icon="✈️", layout="wide")
st.title("✈️ FR24 Easy Panel 2.1 — Cruise Filter, Validation & Resampler")
st.caption("อัปโหลดไฟล์ CSV จาก Flightradar24 เพื่อกรองช่วง Cruise, ดึงข้อมูลลมแปลงเป็น TAS, ตัด Spike/Smooth และ Resample พร้อมดาวน์โหลดเป็น Excel/CSV")

with st.sidebar:
    st.header("⚙️ ตั้งค่าการประมวลผล")
    auto_mode = st.checkbox("🤖 Auto Mode (ปรับค่าอัตโนมัติ)", value=True)
    rocd_limit = st.number_input("ROCD Limit (ft/min)", min_value=20, max_value=500, value=100, step=10, disabled=auto_mode)
    min_alt = st.number_input("Min Cruise Alt (ft)", min_value=1000, max_value=45000, value=10000, step=500, disabled=auto_mode)
    min_dur = st.number_input("Min Duration (s)", min_value=15, max_value=1200, value=60, step=15, disabled=auto_mode)
    wind_choice = st.selectbox(
        "โมเดลลม (TAS)",
        options=["gfs_seamless", "ecmwf_ifs025", "none"],
        index=0,
        disabled=auto_mode,
    )

    st.divider()
    st.subheader("🧽 Smoothing & Resample")
    do_smooth = st.checkbox("Smooth ช่วง Cruise (Median + Moving Avg)", value=True)
    med_win = st.number_input("Median Win (s)", min_value=1, max_value=31, value=5, step=2, disabled=not do_smooth)
    smooth_win = st.number_input("Smooth Win (s)", min_value=1, max_value=61, value=11, step=2, disabled=not do_smooth)
    resample_mode = st.selectbox("โหมด Resample", options=["equal_distance", "equal_time"], index=0)
    n_steps = st.number_input("จำนวนช่วง (n_steps)", min_value=5, max_value=200, value=40, step=5, disabled=(resample_mode != "equal_distance"))
    step_sec = st.number_input("ทุกกี่วินาที (step_sec)", min_value=5, max_value=300, value=60, step=5, disabled=(resample_mode != "equal_time"))

    st.divider()
    st.subheader("📦 ตั้งค่าการส่งออก")
    selected_phases = st.multiselect(
        "เลือกเฟสที่ต้องการส่งออก Excel",
        options=ALL_PHASES,
        default=["Cruise", "Climb", "Descent"],
    )
    split_sheets = st.checkbox("แยก Sheet ตามเฟส", value=True)

uploaded_file = st.file_uploader("📄 เลือกไฟล์ข้อมูล Flightradar24 (.csv)", type=["csv"])

if uploaded_file is not None:
    if st.button("🚀 Run Filter & Analyze", type="primary", use_container_width=True):
        if not selected_phases:
            st.error("กรุณาเลือกอย่างน้อย 1 เฟสในแถบด้านซ้ายก่อนกดรันครับ")
            st.stop()

        with st.spinner("กำลังอ่านข้อมูล คลีน และประมวลผลช่วง Cruise ..."):
            try:
                uploaded_file.seek(0)
                df_clean, c_stats = load_and_clean_fr24(uploaded_file)
                df_1hz = resample_1hz(df_clean)

                if auto_mode:
                    tuned = auto_tune_parameters(df_1hz)
                    use_rocd = tuned["rocd_thresh"]
                    use_alt = tuned["min_alt"]
                    use_dur = tuned["min_dur"]
                    use_wind = tuned["wind_model"]
                    st.info(
                        f"🤖 **Auto Mode:** Max Alt={tuned['max_alt']:.0f} ft | Airborne={tuned['airborne_min']} min | "
                        f"Flight Age={tuned['flight_age_days']} วัน → ตั้งค่า: ROCD={use_rocd} fpm, "
                        f"Min Alt={use_alt} ft, Min Dur={use_dur} s, Wind={use_wind}"
                    )
                else:
                    use_rocd, use_alt, use_dur, use_wind = int(rocd_limit), int(min_alt), int(min_dur), wind_choice

                df_1hz = classify_phases(df_1hz, use_rocd, use_alt, use_dur)

                wind_info = "none"
                if use_wind != "none":
                    try:
                        df_1hz, wind_info = fetch_wind_and_compute_tas(df_1hz, model=use_wind)
                    except Exception as wind_err:
                        st.warning(f"ดึงข้อมูลลมไม่สำเร็จ ({wind_err}) → ข้ามไปใช้เฉพาะ GS แทน")
                        use_wind = "none"
                        df_1hz, wind_info = fetch_wind_and_compute_tas(df_1hz, model="none")
                else:
                    df_1hz, wind_info = fetch_wind_and_compute_tas(df_1hz, model="none")

                val_stats = {
                    "cruise_pts_smoothed": 0,
                    "alt_max_adj_ft": 0.0,
                    "gs_max_adj_kt": 0.0,
                    "tas_max_adj_kt": 0.0,
                    "tas_mae_kt": 0.0,
                }
                if do_smooth:
                    df_1hz, val_stats = smooth_cruise_signals(
                        df_1hz, median_win=int(med_win), smooth_win=int(smooth_win)
                    )
                else:
                    df_1hz["GS_kt_raw"] = df_1hz["GS_kt"]
                    df_1hz["TAS_kt_raw"] = df_1hz["TAS_kt"] if "TAS_kt" in df_1hz.columns else np.nan

                cruise_resampled_df = resample_cruise_for_paper(
                    df_1hz,
                    mode=resample_mode,
                    n_steps=int(n_steps),
                    step_sec=int(step_sec),
                    wind_model=use_wind,
                )
                accel_check_pts = (
                    int((cruise_resampled_df["accel_flag"] == "CHECK").sum())
                    if len(cruise_resampled_df) > 0
                    else 0
                )
                summary_df = summarize_phases(df_1hz, wind_model=use_wind)

                validation_df = pd.DataFrame([{
                    "File": uploaded_file.name,
                    "Raw_rows": c_stats["raw_rows"],
                    "Dropped_NA_Dup": c_stats["dropped_na_dup"],
                    "Alt_spikes_removed": c_stats["alt_spikes_removed"],
                    "Spd_spikes_removed": c_stats["spd_spikes_removed"],
                    "Clean_rows": c_stats["clean_rows"],
                    "Wind_model": use_wind,
                    "Wind_info": wind_info,
                    "Smooth_enabled": bool(do_smooth),
                    "Median_win_s": int(med_win),
                    "Smooth_win_s": int(smooth_win),
                    "Cruise_Alt_max_adj_ft": val_stats["alt_max_adj_ft"],
                    "Cruise_GS_max_adj_kt": val_stats["gs_max_adj_kt"],
                    "Cruise_TAS_max_adj_kt": val_stats["tas_max_adj_kt"],
                    "Cruise_TAS_MAE_kt": val_stats["tas_mae_kt"],
                    "Resample_mode": resample_mode,
                    "Resampled_points": len(cruise_resampled_df),
                    "Accel_CHECK_points": accel_check_pts,
                }])

                base_name = uploaded_file.name.rsplit(".", 1)[0]
                xlsx_bytes = build_excel_bytes(
                    df_1hz, summary_df, cruise_resampled_df, validation_df, selected_phases, split_sheets
                )
                csv_bytes = (
                    cruise_resampled_df.to_csv(index=False).encode("utf-8-sig")
                    if len(cruise_resampled_df) > 0
                    else None
                )

                # แสดง Metrics หลัก
                cruise_row = summary_df[summary_df["Phase"] == "Cruise"]
                c1, c2, c3, c4 = st.columns(4)
                if len(cruise_row) > 0:
                    cr = cruise_row.iloc[0]
                    c1.metric("Cruise Time", f"{cr['Duration_min']:.2f} min")
                    c2.metric("Cruise Distance", f"{cr['Distance_NM']:.2f} NM")
                    mean_speed_label = "Mean TAS" if use_wind != "none" else "Mean GS"
                    mean_speed_val = f"{cr['Mean_TAS_kt']:.2f} kt" if use_wind != "none" else f"{cr['Mean_GS_kt']:.2f} kt"
                    c3.metric(mean_speed_label, mean_speed_val)
                    c4.metric("accel_flag (CHECK)", f"{accel_check_pts} จุด")
                else:
                    st.warning("ไม่พบช่วง Cruise ตามเกณฑ์ที่กำหนด ลองปิด Auto Mode แล้วลด Min Cruise Alt / Min Duration")

                # แท็บผลลัพธ์
                tab_plot, tab_summary, tab_val, tab_cruise = st.tabs(
                    ["📈 Flight Profile", "📊 Summary", "🧹 Validation Log", "📐 Cruise Resampled"]
                )
                with tab_plot:
                    fig = make_flight_profile_fig(df_1hz, uploaded_file.name, use_wind)
                    st.pyplot(fig)
                    plt.close(fig)
                with tab_summary:
                    st.dataframe(summary_df, use_container_width=True)
                with tab_val:
                    st.dataframe(validation_df, use_container_width=True)
                with tab_cruise:
                    if len(cruise_resampled_df) > 0:
                        st.dataframe(cruise_resampled_df, use_container_width=True)
                    else:
                        st.info("ไม่มีข้อมูล Cruise ที่ resample ได้")

                # ปุ่มดาวน์โหลด
                st.divider()
                d1, d2 = st.columns(2)
                d1.download_button(
                    label="💾 ดาวน์โหลด Excel (_analysis.xlsx)",
                    data=xlsx_bytes,
                    file_name=f"{base_name}_analysis.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
                if csv_bytes is not None:
                    d2.download_button(
                        label="📄 ดาวน์โหลด Cruise CSV (_cruise_resampled.csv)",
                        data=csv_bytes,
                        file_name=f"{base_name}_cruise_resampled.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

            except Exception as exc:
                st.error(f"เกิดข้อผิดพลาด: {exc}")
else:
    st.info("กรุณาอัปโหลดไฟล์ CSV จาก Flightradar24 เพื่อเริ่มต้นครับ")
