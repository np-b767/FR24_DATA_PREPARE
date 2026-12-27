# ==============================================================================
# app_v4.py - FR24 DATA PREPARE (v4)
# รัน: streamlit run app_v4.py
#
# สิ่งที่เปลี่ยนจาก v3 (วิธีคลีนและตัวเลขเหมือนเดิม)
#   - อัปโหลด CSV ได้หลายเที่ยวบินพร้อมกัน ได้ไฟล์ _analysis.xlsx แยกรายเที่ยว และโหลดรวมเป็น ZIP
#   - เที่ยวไหนมีปัญหา จะข้ามเฉพาะเที่ยวนั้น เที่ยวอื่นทำต่อ
#   - เว็บอากาศจำกัดจำนวนครั้งต่อนาที: รอแล้วลองใหม่ให้เอง กดรันซ้ำจะไม่ดึงเที่ยวที่เสร็จแล้วใหม่
#
# สิ่งที่เปลี่ยนจาก v2 (แก้เรื่องเดียว: Cruise_Resampled เก็บ Cruise ไม่ครบ)
#   - ความสูงแกว่งเล็กน้อยที่ระดับเดิม (ไม่เกิน 300 ft): นับเป็น Cruise ต่อเนื่อง
#   - เปลี่ยนระดับกลางทาง (ไม่เกิน 4,000 ft ต่อครั้ง): เก็บทุกระดับ รวมช่วงไต่/ลดระดับระหว่างกลาง
#   - Validation_Log บอกระยะที่ใช้ ระยะช่วงเปลี่ยนระดับ และระยะที่ไม่ได้ใช้
#
# สิ่งที่เปลี่ยนจากเวอร์ชันแรก
#   1. อากาศ: ดึงทุกระดับความดันที่ครอบช่วงบิน ทุกราว 5 นาที แล้วเฉลี่ยตามความดันก่อน
#      จึงค่อยเฉลี่ยตามเวลา (เดิมใช้ 4 จุดต่อเที่ยวบิน จุดละระดับเดียว)
#   2. เวลา: แปลงเวลาของข้อมูลอากาศให้ถูกทั้ง pandas 2 และ pandas 3
#   3. ตัวเช็ก: เทียบอุณหภูมิกับบรรยากาศมาตรฐาน (ISA) และเตือนเมื่อผิดปกติ
#   4. ความเร็ว: ตัดค่า GS ที่ขัดกับระยะทางจากตำแหน่งจริง โดยไม่ทิ้งตำแหน่งและความสูง
#   5. ไฟล์ผลลัพธ์: เพิ่ม Headwind_kt และ ISA_dev_C ให้โค้ด CI ใช้
#   6. จำนวนช่วงเริ่มต้นเป็น 20
# ==============================================================================
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
import zipfile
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
WEATHER_STEP_S = 300        # ระยะห่างระหว่างจุดดึงอากาศ [s]
WEATHER_TRIES = 3           # ลองดึงอากาศไม่เกินกี่ครั้งต่อเที่ยว
WEATHER_WAIT_S = 61         # รอเมื่อเกินโควตารายนาทีของเว็บอากาศ [s]
MAX_WEATHER_POINTS = 60     # จำกัดจำนวนจุดต่อเที่ยวบิน (เที่ยวบินยาวจะเว้นห่างขึ้นเอง)
ISA_DEV_WARN_C = 20.0       # เตือนเมื่ออุณหภูมิช่วง Cruise ต่างจาก ISA เกินค่านี้
GS_POSITION_TOL_KT = 60.0   # GS ต่างจากความเร็วที่คิดจากตำแหน่งได้ไม่เกินเท่านี้
FT_TO_M = 0.3048
LEVEL_TOL_FT = 300.0        # ความสูงแกว่งไม่เกินเท่านี้ ถือว่ายังอยู่ระดับเดิม
MAX_STEP_FT = 4000.0        # เปลี่ยนระดับไม่เกินเท่านี้ต่อครั้ง ถือว่ายังอยู่ใน Cruise เดียวกัน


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


def isa_temperature_c(alt_ft: np.ndarray) -> np.ndarray:
    """อุณหภูมิบรรยากาศมาตรฐาน ISA [deg C]"""
    h_m = np.asarray(alt_ft, dtype=float) * FT_TO_M
    return np.maximum(288.15 - 0.0065 * h_m, 216.65) - 273.15


def position_speed_kt(df: pd.DataFrame, half_window_s: float = 15.0) -> np.ndarray:
    """ความเร็วเหนือพื้นที่คิดจากตำแหน่ง Lat/Lon ในหน้าต่างราว +/- 15 วินาที [kt]"""
    t = df["Timestamp"].to_numpy(dtype=float)
    geod = Geod(ellps="WGS84")
    lon, lat = df["Lon"].to_numpy(), df["Lat"].to_numpy()
    _, _, d = geod.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])
    cum = np.concatenate([[0.0], np.cumsum(d)])
    lo = np.maximum(np.searchsorted(t, t - half_window_s, side="left"), 0)
    hi = np.minimum(np.searchsorted(t, t + half_window_s, side="right") - 1, len(t) - 1)
    # ช่วงที่ข้อมูลห่าง ให้ใช้จุดก่อนหน้าและจุดถัดไป
    idx = np.arange(len(t))
    lo = np.where(lo == idx, np.maximum(idx - 1, 0), lo)
    hi = np.where(hi == idx, np.minimum(idx + 1, len(t) - 1), hi)
    dt = t[hi] - t[lo]
    return np.divide((cum[hi] - cum[lo]) / KTS_TO_MS, dt, out=np.full(len(t), np.nan), where=dt > 0)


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

    if len(df) < 2:
        raise ValueError("ข้อมูลหลังคลีนเหลือน้อยกว่า 2 จุด กรุณาตรวจสอบไฟล์ CSV ต้นฉบับ")

    # 2. De-spike Speed: ลบเฉพาะค่า GS ที่ผิด แล้วเฉลี่ยจากจุดข้างเคียง ตำแหน่งและความสูงยังเก็บไว้
    airborne = df["Altitude"] > 1000.0
    pos_kt = position_speed_kt(df)
    bad = airborne & np.isfinite(pos_kt) & ((df["Speed"] - pos_kt).abs() > GS_POSITION_TOL_KT)
    bad |= (df["Altitude"] > 10000.0) & (df["Speed"] < 150.0)
    good = df.loc[~bad, "Speed"]
    med = good.rolling(window=5, center=True, min_periods=1).median()
    bad.loc[good.index] |= (good - med).abs() > 120.0
    if (~bad).sum() < 2:
        raise ValueError("ค่า Speed ที่ใช้ได้เหลือน้อยกว่า 2 จุด กรุณาตรวจสอบไฟล์ CSV ต้นฉบับ")
    spd_removed = int(bad.sum())
    t_s = df["Timestamp"].to_numpy(dtype=float)
    ok = (~bad).to_numpy()
    df["Speed"] = np.interp(t_s, t_s[ok], df["Speed"].to_numpy(dtype=float)[ok])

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
    return fill_level_gaps(df)


def cruise_runs(df: pd.DataFrame) -> list:
    """ตำแหน่ง (แถวแรก, แถวสุดท้าย) ของ Cruise แต่ละท่อน เรียงตามเวลา"""
    m = np.concatenate([[False], (df["Phase"] == "Cruise").to_numpy(), [False]]).astype(int)
    edge = np.diff(m)
    return list(zip(np.where(edge == 1)[0], np.where(edge == -1)[0] - 1))


def fill_level_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """ช่องว่างระหว่าง Cruise สองท่อนที่ความสูงแกว่งไม่เกิน LEVEL_TOL_FT ให้นับเป็น Cruise ด้วย"""
    alt = df["Altitude_ft"].to_numpy(dtype=float)
    runs = cruise_runs(df)
    for (_, end), (start, _) in zip(runs[:-1], runs[1:]):
        if np.ptp(alt[end:start + 1]) <= LEVEL_TOL_FT:
            df.iloc[end:start + 1, df.columns.get_loc("Phase")] = "Cruise"
    return df


def cruise_range(df: pd.DataFrame):
    """ขอบเขต Cruise ที่ใช้คำนวณ: เริ่มจากท่อนยาวสุด แล้วต่อท่อนข้างเคียงที่เป็นการเปลี่ยนระดับกลางทาง"""
    runs = cruise_runs(df)
    if not runs:
        return None
    alt = df["Altitude_ft"].to_numpy(dtype=float)

    def same_cruise(a, b):
        gap = alt[a[1]:b[0] + 1]
        low, high = min(gap[0], gap[-1]), max(gap[0], gap[-1])
        return (high - low <= MAX_STEP_FT + LEVEL_TOL_FT
                and gap.min() >= low - LEVEL_TOL_FT and gap.max() <= high + LEVEL_TOL_FT)

    first = last = max(range(len(runs)), key=lambda i: runs[i][1] - runs[i][0])
    while first > 0 and same_cruise(runs[first - 1], runs[first]):
        first -= 1
    while last < len(runs) - 1 and same_cruise(runs[last], runs[last + 1]):
        last += 1
    return runs[first][0], runs[last][1]


def cruise_coverage(df: pd.DataFrame) -> dict:
    """ระยะที่ใช้ใน Cruise_Resampled / ช่วงเปลี่ยนระดับที่รวมอยู่ / Cruise ที่ไม่ได้ใช้ [NM]"""
    rng = cruise_range(df)
    if rng is None:
        return {"used": 0.0, "step": 0.0, "left_out": 0.0}
    dist = lambda a, b: compute_geodesic_km(df.iloc[a:b + 1]) / 1.852
    runs = cruise_runs(df)
    inside = sum(dist(a, b) for a, b in runs if rng[0] <= a and b <= rng[1])
    used = dist(*rng)
    return {"used": round(used, 2), "step": round(used - inside, 2),
            "left_out": round(sum(dist(a, b) for a, b in runs) - inside, 2)}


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


def _epoch_seconds(times) -> np.ndarray:
    """แปลงเวลาเป็นวินาที โดยไม่ขึ้นกับหน่วยเวลาภายในของ pandas (ns หรือ us)"""
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    return ((t - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)


def _levels_covering(p_min: float, p_max: float) -> list:
    """ระดับความดันทั้งหมดที่ครอบช่วง p_min ถึง p_max รวมระดับที่อยู่นอกช่วงด้านละหนึ่งระดับ"""
    lv = sorted(OPENMETEO_PRESSURE_LEVELS)
    lo = max([i for i, p in enumerate(lv) if p <= p_min], default=0)
    hi = min([i for i, p in enumerate(lv) if p >= p_max], default=len(lv) - 1)
    return lv[lo:hi + 1]


def _download_weather(lats, lons, start_date, end_date, levels, model) -> list:
    hourly = [f"{v}_{p}hPa" for p in levels for v in ("wind_speed", "wind_direction", "temperature")]
    url = (
        "https://historical-forecast-api.open-meteo.com/v1/forecast"
        f"?latitude={','.join(f'{x:.4f}' for x in lats)}"
        f"&longitude={','.join(f'{x:.4f}' for x in lons)}"
        f"&start_date={start_date}&end_date={end_date}"
        f"&hourly={','.join(hourly)}"
        f"&wind_speed_unit=kn&models={model}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(WEATHER_TRIES):
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                raw = json.loads(resp.read().decode())
            break
        except urllib.error.HTTPError as err:
            # 429 = เรียกถี่เกินกำหนด ถ้าเป็นโควตารายนาทีให้รอแล้วลองใหม่ (รายชั่วโมง/รายวันรอไม่ไหว)
            reason = err.read().decode(errors="replace")
            long_limit = "hourly" in reason.lower() or "daily" in reason.lower()
            if err.code != 429 or long_limit or attempt == WEATHER_TRIES - 1:
                raise ValueError(f"เว็บอากาศตอบ {err.code}: {reason[:200]}") from err
            time.sleep(WEATHER_WAIT_S)
    items = raw if isinstance(raw, list) else [raw]
    if len(items) != len(lats):
        raise ValueError(f"ได้ข้อมูลอากาศ {len(items)} จุด จากที่ขอ {len(lats)} จุด")
    return items


def _profile_at_time(item, t_wp, levels):
    """ลม u, v และอุณหภูมิ ณ เวลาที่บินผ่าน ของทุกระดับความดันที่มีข้อมูล"""
    h = item["hourly"]
    t_h = _epoch_seconds(h["time"])
    rows = []
    for p in levels:
        cols = [np.array(h.get(f"{v}_{p}hPa", []), dtype=float)
                for v in ("wind_speed", "wind_direction", "temperature")]
        if any(len(c) != len(t_h) for c in cols):
            continue
        wspd, wdir, temp = cols
        ok = np.isfinite(wspd) & np.isfinite(wdir) & np.isfinite(temp)
        # ต้องมีข้อมูลก่อนและหลังเวลาบิน ห่างกันไม่เกิน 6 ชั่วโมง
        th = t_h[ok]
        if len(th) == 0 or t_wp < th[0] - 3600 or t_wp > th[-1] + 3600:
            continue
        if np.abs(th - t_wp).min() > 3 * 3600:
            continue
        rad = np.deg2rad(wdir[ok])
        rows.append((p,
                     np.interp(t_wp, th, -wspd[ok] * np.sin(rad)),
                     np.interp(t_wp, th, -wspd[ok] * np.cos(rad)),
                     np.interp(t_wp, th, temp[ok])))
    return np.array(rows, dtype=float).reshape(-1, 4)


def fetch_wind_and_compute_tas(df_1hz: pd.DataFrame, model: str = "gfs_seamless") -> tuple:
    out = df_1hz.copy()
    if model == "none":
        for col in ("Wind_u_kt", "Wind_v_kt", "Temp_C", "ISA_dev_C", "Headwind_kt",
                    "TAS_kt", "TAS_ms", "Mach"):
            out[col] = np.nan
        return out, "none"

    air_df = out[out["Altitude_ft"] > 1000].reset_index(drop=True)
    if len(air_df) < 2:
        air_df = out.reset_index(drop=True)

    # จุดดึงอากาศตามเส้นทาง ทุกราว 5 นาที
    n_air = len(air_df)
    n_pts = max(2, min(MAX_WEATHER_POINTS, int(np.ceil(n_air / WEATHER_STEP_S)) + 1))
    wps = air_df.iloc[np.unique(np.linspace(0, n_air - 1, n_pts, dtype=int))]
    t_wps = wps["Timestamp"].to_numpy(dtype=float)
    levels = _levels_covering(float(air_df["Pressure_hPa"].min()), float(air_df["Pressure_hPa"].max()))

    # ถ้าบินคาบเกี่ยวชั่วโมงสุดท้ายของวัน ต้องใช้ข้อมูล 00:00 ของวันถัดไปด้วย
    start_date = out["UTC"].iloc[0].strftime("%Y-%m-%d")
    end_date = (out["UTC"].iloc[-1] + pd.Timedelta(hours=1)).strftime("%Y-%m-%d")
    items = _download_weather(wps["Lat"], wps["Lon"], start_date, end_date, levels, model)

    # 1) เฉลี่ยตามความดัน (log p) ที่แต่ละจุด  2) เฉลี่ยตามเวลาระหว่างจุดที่ติดกัน
    t_all = out["Timestamp"].to_numpy(dtype=float)
    log_p = np.log(out["Pressure_hPa"].to_numpy(dtype=float))
    k = np.clip(np.searchsorted(t_wps, t_all, side="right") - 1, 0, len(t_wps) - 2)
    frac = np.clip((t_all - t_wps[k]) / (t_wps[k + 1] - t_wps[k]), 0.0, 1.0)
    acc = np.zeros((3, len(out)))
    p_need = air_df["Pressure_hPa"].to_numpy(dtype=float)
    for j, item in enumerate(items):
        prof = _profile_at_time(item, t_wps[j], levels)
        near = air_df["Timestamp"].between(t_wps[max(j - 1, 0)], t_wps[min(j + 1, len(t_wps) - 1)]).to_numpy()
        # ต้องมีระดับความดันครอบช่วงที่บินจริง ไม่เดาค่านอกช่วง (ใกล้พื้นยอมให้ใช้ระดับล่างสุด)
        if len(prof) < 2 or prof[0, 0] > p_need[near].min() + 1.0:
            raise ValueError(f"ข้อมูลอากาศจุดที่ {j + 1} มีระดับความดันไม่ครอบช่วงบิน")
        weight = np.where(k == j, 1.0 - frac, 0.0) + np.where(k + 1 == j, frac, 0.0)
        use = weight > 0
        for c in range(3):
            acc[c, use] += weight[use] * np.interp(log_p[use], np.log(prof[:, 0]), prof[:, c + 1])
    out["Wind_u_kt"], out["Wind_v_kt"], out["Temp_C"] = acc
    out["ISA_dev_C"] = out["Temp_C"] - isa_temperature_c(out["Altitude_ft"].to_numpy())

    theta = np.deg2rad(out["Track_deg"])
    v_gs_e = out["GS_kt"] * np.sin(theta)
    v_gs_n = out["GS_kt"] * np.cos(theta)
    out["TAS_kt"] = np.sqrt((v_gs_e - out["Wind_u_kt"]) ** 2 + (v_gs_n - out["Wind_v_kt"]) ** 2)
    out["Headwind_kt"] = out["TAS_kt"] - out["GS_kt"]   # + = ลมต้าน, - = ลมส่ง (รวมผลลมขวาง)
    out["TAS_ms"] = out["TAS_kt"] * KTS_TO_MS
    out["Mach"] = out["TAS_ms"] / np.sqrt(1.4 * 287.05287 * (out["Temp_C"] + 273.15))
    return out, f"{len(wps)} waypoints @ {','.join(str(p) for p in reversed(levels))} hPa"


def weather_quality(df_1hz: pd.DataFrame) -> dict:
    """ตรวจอุณหภูมิช่วง Cruise เทียบ ISA และตรวจว่าไม่ไล่ขึ้นลงผิดปกติที่ความสูงคงที่"""
    c = df_1hz[df_1hz["Phase"] == "Cruise"]
    if len(c) == 0 or "ISA_dev_C" not in c or c["ISA_dev_C"].isna().all():
        return {"status": "NO_WEATHER", "mean": np.nan, "min": np.nan, "max": np.nan}
    dev = c["ISA_dev_C"]
    bad = dev.abs().max() > ISA_DEV_WARN_C
    return {"status": "CHECK" if bad else "OK", "mean": round(float(dev.mean()), 2),
            "min": round(float(dev.min()), 2), "max": round(float(dev.max()), 2)}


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
        if "Headwind_kt" in out.columns:
            out["Headwind_kt"] = out["TAS_kt"] - out["GS_kt"]
        if "ISA_dev_C" in out.columns:
            out["ISA_dev_C"] = out["Temp_C"] - isa_temperature_c(out["Altitude_ft"].to_numpy())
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
    rng = cruise_range(df_1hz)
    if rng is None:
        return pd.DataFrame()
    c_df = df_1hz.iloc[rng[0]:rng[1] + 1].copy().reset_index(drop=True)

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
        "Headwind_kt": np.round(interp_col("Headwind_kt"), 2),
        "ISA_dev_C": np.round(interp_col("ISA_dev_C"), 2),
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
st.set_page_config(page_title="FR24 DATA PREPARE", page_icon="✈️", layout="wide")
st.title("✈️ FR24 DATA PREPARE v4 — Cruise Filter, Validation & Resampler")
st.caption("อัปโหลดไฟล์ CSV จาก Flightradar24 ได้หลายเที่ยวบินพร้อมกัน เพื่อกรองช่วง Cruise, ดึงข้อมูลลมแปลงเป็น TAS, ตัด Spike/Smooth และ Resample พร้อมดาวน์โหลดเป็น Excel/CSV")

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
    n_steps = st.number_input("จำนวนช่วง (n_steps)", min_value=5, max_value=200, value=20, step=5, disabled=(resample_mode != "equal_distance"))
    step_sec = st.number_input("ทุกกี่วินาที (step_sec)", min_value=5, max_value=300, value=60, step=5, disabled=(resample_mode != "equal_time"))

    st.divider()
    st.subheader("📦 ตั้งค่าการส่งออก")
    selected_phases = st.multiselect(
        "เลือกเฟสที่ต้องการส่งออก Excel",
        options=ALL_PHASES,
        default=["Cruise", "Climb", "Descent"],
    )
    split_sheets = st.checkbox("แยก Sheet ตามเฟส", value=True)

def process_flight(file_name: str, data: bytes) -> dict:
    """คลีนหนึ่งเที่ยวบินด้วยค่าที่ตั้งในแถบด้านซ้าย แล้วคืนตาราง กราฟ ไฟล์ และข้อความแจ้งเตือน"""
    messages = []

    def say(kind, text):
        messages.append((kind, text))

    df_clean, c_stats = load_and_clean_fr24(io.BytesIO(data))
    df_1hz = resample_1hz(df_clean)

    if auto_mode:
        tuned = auto_tune_parameters(df_1hz)
        use_rocd = tuned["rocd_thresh"]
        use_alt = tuned["min_alt"]
        use_dur = tuned["min_dur"]
        use_wind = tuned["wind_model"]
        say("info",
            f"🤖 **Auto Mode:** Max Alt={tuned['max_alt']:.0f} ft | Airborne={tuned['airborne_min']} min | "
            f"Flight Age={tuned['flight_age_days']} วัน → ตั้งค่า: ROCD={use_rocd} fpm, "
            f"Min Alt={use_alt} ft, Min Dur={use_dur} s, Wind={use_wind}"
        )
    else:
        use_rocd, use_alt, use_dur, use_wind = int(rocd_limit), int(min_alt), int(min_dur), wind_choice

    df_1hz = classify_phases(df_1hz, use_rocd, use_alt, use_dur)

    wind_info = "none"
    weather_failed = False
    if use_wind != "none":
        try:
            df_1hz, wind_info = fetch_wind_and_compute_tas(df_1hz, model=use_wind)
        except Exception as wind_err:
            say("warning", f"ดึงข้อมูลลมไม่สำเร็จ ({wind_err}) → เที่ยวนี้มีเฉพาะ GS ยังใช้หา CI ไม่ได้ กดรันอีกครั้งภายหลัง")
            weather_failed = True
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
    wq = weather_quality(df_1hz)
    if wq["status"] == "CHECK":
        say("warning",
            f"⚠️ อุณหภูมิช่วง Cruise ต่างจาก ISA {wq['min']:+.1f} ถึง {wq['max']:+.1f} °C ซึ่งผิดปกติ "
            "ค่า Mach และ TAS อาจเชื่อถือไม่ได้ กรุณาตรวจข้อมูลอากาศก่อนนำไปใช้"
        )
    elif wq["status"] == "OK":
        say("success", f"✅ อุณหภูมิช่วง Cruise = ISA {wq['mean']:+.1f} °C ({wind_info})")
    cover = cruise_coverage(df_1hz)
    if cover["step"] > 0:
        say("info",
            f"เที่ยวนี้เปลี่ยนระดับกลางทาง Cruise_Resampled รวมช่วงไต่/ลดระดับ {cover['step']:.1f} NM ไว้ด้วย "
            "แต่โมเดลไม่คิดน้ำมันส่วนเพิ่มจากการไต่"
        )
    if cover["left_out"] > 0:
        say("warning",
            f"มีช่วงบินระดับ {cover['left_out']:.1f} NM ที่ไม่ได้ใช้ใน Cruise_Resampled "
            f"เพราะความสูงห่างจาก Cruise หลักเกิน {MAX_STEP_FT:,.0f} ft หรือไม่ต่อเนื่องกัน"
        )

    validation_df = pd.DataFrame([{
        "File": file_name,
        "Raw_rows": c_stats["raw_rows"],
        "Dropped_NA_Dup": c_stats["dropped_na_dup"],
        "Alt_spikes_removed": c_stats["alt_spikes_removed"],
        "Spd_spikes_removed": c_stats["spd_spikes_removed"],
        "Clean_rows": c_stats["clean_rows"],
        "Wind_model": use_wind,
        "Wind_info": wind_info,
        "Weather_check": wq["status"],
        "Cruise_ISA_dev_mean_C": wq["mean"],
        "Cruise_ISA_dev_min_C": wq["min"],
        "Cruise_ISA_dev_max_C": wq["max"],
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
        "Cruise_used_NM": cover["used"],
        "Cruise_step_NM": cover["step"],
        "Cruise_left_out_NM": cover["left_out"],
    }])

    xlsx_bytes = build_excel_bytes(
        df_1hz, summary_df, cruise_resampled_df, validation_df, selected_phases, split_sheets
    )
    csv_bytes = (
        cruise_resampled_df.to_csv(index=False).encode("utf-8-sig")
        if len(cruise_resampled_df) > 0
        else None
    )

    fig = make_flight_profile_fig(df_1hz, file_name, use_wind)
    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return {
        "messages": messages, "weather_failed": weather_failed, "wind": use_wind, "cover": cover,
        "summary": summary_df, "validation": validation_df, "cruise": cruise_resampled_df,
        "accel_check": accel_check_pts, "xlsx": xlsx_bytes, "csv": csv_bytes, "png": png.getvalue(),
    }


def show_flight(base_name: str, res: dict):
    """แสดงผลของหนึ่งเที่ยวบิน"""
    for kind, text in res["messages"]:
        getattr(st, kind)(text)

    # แสดง Metrics หลัก
    cruise_row = res["summary"][res["summary"]["Phase"] == "Cruise"]
    c1, c2, c3, c4 = st.columns(4)
    if len(cruise_row) > 0:
        cr = cruise_row.iloc[0]
        c1.metric("Cruise Time", f"{cr['Duration_min']:.2f} min")
        c2.metric("Cruise Distance", f"{cr['Distance_NM']:.2f} NM")
        mean_speed_label = "Mean TAS" if res["wind"] != "none" else "Mean GS"
        mean_speed_val = f"{cr['Mean_TAS_kt']:.2f} kt" if res["wind"] != "none" else f"{cr['Mean_GS_kt']:.2f} kt"
        c3.metric(mean_speed_label, mean_speed_val)
        c4.metric("accel_flag (CHECK)", f"{res['accel_check']} จุด")
    else:
        st.warning("ไม่พบช่วง Cruise ตามเกณฑ์ที่กำหนด ลองปิด Auto Mode แล้วลด Min Cruise Alt / Min Duration")

    # แท็บผลลัพธ์
    tab_plot, tab_summary, tab_val, tab_cruise = st.tabs(
        ["📈 Flight Profile", "📊 Summary", "🧹 Validation Log", "📐 Cruise Resampled"]
    )
    with tab_plot:
        st.image(res["png"])
    with tab_summary:
        st.dataframe(res["summary"], use_container_width=True)
    with tab_val:
        st.dataframe(res["validation"], use_container_width=True)
    with tab_cruise:
        if len(res["cruise"]) > 0:
            st.dataframe(res["cruise"], use_container_width=True)
        else:
            st.info("ไม่มีข้อมูล Cruise ที่ resample ได้")

    # ปุ่มดาวน์โหลด
    st.divider()
    d1, d2 = st.columns(2)
    d1.download_button(
        label="💾 ดาวน์โหลด Excel (_analysis.xlsx)",
        data=res["xlsx"],
        file_name=f"{base_name}_analysis.xlsx",
        key=f"xlsx_{base_name}",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
    if res["csv"] is not None:
        d2.download_button(
            label="📄 ดาวน์โหลด Cruise CSV (_cruise_resampled.csv)",
            data=res["csv"],
            file_name=f"{base_name}_cruise_resampled.csv",
            key=f"csv_{base_name}",
            mime="text/csv",
            use_container_width=True,
        )


def overview_row(base_name: str, res: dict) -> dict:
    """หนึ่งแถวในตารางรวมทุกเที่ยว"""
    if "error" in res:
        return {"เที่ยวบิน": base_name, "สถานะ": f"❌ {res['error']}"}
    if len(res["cruise"]) == 0:
        return {"เที่ยวบิน": base_name, "สถานะ": "❌ ไม่พบช่วง Cruise"}
    status = "✅ พร้อมใช้"
    if res["weather_failed"]:
        status = "⚠️ ไม่มีข้อมูลลม กดรันอีกครั้งภายหลัง"
    elif res["validation"]["Weather_check"].iloc[0] == "CHECK" or res["cover"]["left_out"] > 0 or res["accel_check"] > 0:
        status = "⚠️ เปิดดูคำเตือนของเที่ยวนี้"
    c = res["cruise"]
    return {
        "เที่ยวบิน": base_name, "สถานะ": status,
        "Cruise (NM)": round(float(c["dist_NM"].iloc[-1]), 2),
        "เวลา (นาที)": round(float(c["time_s"].iloc[-1]) / 60.0, 2),
        "ความสูงกลาง (ft)": round(float(c["Altitude_ft"].median())),
        "Mach เฉลี่ย": round(float(c["Mach"].mean()), 4),
    }


uploaded_files = st.file_uploader(
    "📄 เลือกไฟล์ข้อมูล Flightradar24 (.csv) เลือกได้หลายไฟล์", type=["csv"], accept_multiple_files=True
)
if not uploaded_files:
    st.info("กรุณาอัปโหลดไฟล์ CSV จาก Flightradar24 เพื่อเริ่มต้นครับ")

if uploaded_files and st.button("🚀 Run Filter & Analyze", type="primary", use_container_width=True):
    if not selected_phases:
        st.error("กรุณาเลือกอย่างน้อย 1 เฟสในแถบด้านซ้ายก่อนกดรันครับ")
        st.stop()

    settings = repr((auto_mode, rocd_limit, min_alt, min_dur, wind_choice, do_smooth, med_win, smooth_win,
                     resample_mode, n_steps, step_sec, selected_phases, split_sheets))
    done = st.session_state.get("done", {})     # เที่ยวที่เสร็จแล้วด้วยไฟล์และค่าตั้งเดิม ไม่ต้องทำซ้ำ
    results, new_done = {}, {}
    bar = st.progress(0.0)
    for i, up in enumerate(uploaded_files):
        bar.progress(i / len(uploaded_files), text=f"กำลังทำ {up.name} ({i + 1}/{len(uploaded_files)}) "
                                                   "ถ้าเว็บอากาศจำกัดจำนวนครั้ง จะรอราว 1 นาทีแล้วลองใหม่")
        data = up.getvalue()
        key = hashlib.sha256(data + up.name.encode() + settings.encode()).hexdigest()
        base = up.name.rsplit(".", 1)[0]
        name, n = base, 2
        while name in results:                  # ชื่อไฟล์ซ้ำ: เติม _2, _3 ไม่ให้ทับกัน
            name, n = f"{base}_{n}", n + 1
        try:
            res = done.get(key) or process_flight(up.name, data)
            if not res["weather_failed"]:
                new_done[key] = res
        except Exception as exc:
            res = {"error": str(exc)}
        results[name] = res
    bar.empty()
    st.session_state["done"], st.session_state["results"] = new_done, results

# ผลล่าสุดเก็บไว้ใน session จึงไม่หายเมื่อกดดาวน์โหลด
results = st.session_state.get("results", {}) if uploaded_files else {}
if results:
    st.subheader(f"ผลรวม {len(results)} เที่ยวบิน")
    st.dataframe(pd.DataFrame([overview_row(k, v) for k, v in results.items()]), use_container_width=True, hide_index=True)

    ready = {k: v for k, v in results.items() if "error" not in v and not v["weather_failed"] and len(v["cruise"]) > 0}
    if len(results) > 1 and ready:
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for k, v in ready.items():
                zf.writestr(f"{k}_analysis.xlsx", v["xlsx"])
        st.download_button(
            label=f"📦 ดาวน์โหลด Excel ทั้งหมด {len(ready)} เที่ยว (.zip)",
            data=zip_buf.getvalue(), file_name="analysis_all.zip", mime="application/zip",
            key="zip_all", type="primary", use_container_width=True,
        )
        if len(ready) < len(results):
            st.caption("ZIP มีเฉพาะเที่ยวที่ข้อมูลครบ เที่ยวที่ไม่สำเร็จหรือไม่มีข้อมูลลมไม่ได้รวมไว้")

    for k, v in results.items():
        with st.expander(f"✈️ {k}", expanded=len(results) == 1):
            if "error" in v:
                st.error(f"เกิดข้อผิดพลาด: {v['error']}")
            else:
                show_flight(k, v)
