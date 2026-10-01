#!/usr/bin/env python3
"""
fetch_real_data.py
==================
Tải dữ liệu thực tế cho dự án Recoiling SMBH / Repeating TDE:
  1. ASASSN-14ko (Payne+ 2021, 2022, 2023) - Chuẩn vàng repeating TDE (>30 bùng sáng, P~115d, Pdot ~ -0.0026)
  2. AT2020vdq (ZTF20acaazkt) - Repeating TDE 2 bùng sáng cách nhau ~947d (ALeRCE ZTF detections + non-detections)
  3. AT2024tvd (ZTF22aaigqsr) - Off-nuclear TDE lệch tâm ~0.808 kpc (ALeRCE ZTF detections + non-detections)
  4. AT2022dbl (ZTF18aabdajx) - Repeating TDE (ALeRCE ZTF detections + non-detections)
  5. AT2018fyk (ASASSN-18ul) - Repeating TDE (thông số timing & ephemeris)
  6. Hammerstein+ 2023 - Mẫu 30 ZTF TDEs thực tế với phân loại quang phổ và redshift (cho RQ3)
  7. QPE Timing Priors (eRO-QPE1 & eRO-QPE2) - Neo phân phối jitter thực tế (sigma/T0)

Dùng:
    python fetch_real_data.py
    python fetch_real_data.py ASASSN-14ko
    python fetch_real_data.py AT2020vdq AT2024tvd
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# CATALOG CÁC MỤC TIÊU THỰC TẾ
# ---------------------------------------------------------------------------
TARGETS_METADATA = [
    {
        "target": "ASASSN-14ko",
        "category": "Repeating TDE (Gold Standard)",
        "host": "ESO 253-G003",
        "ra_deg": 81.32524,
        "dec_deg": -46.00565,
        "redshift": 0.0422,
        "M_BH_msun": 1.0e7,
        "period_days": 115.2,
        "period_dot": -0.0026,
        "jitter_rel": 0.019,
        "n_flares_observed": 30,
        "offset_kpc": 0.0,
        "survey": "ASAS-SN / Swift UVOT / TESS",
        "reference": "Payne et al. 2021, 2022, 2023",
        "doi_url": "https://doi.org/10.3847/1538-4357/abf2bf",
        "notes": "Chu kỳ suy giảm đều đặn Pdot = -0.0026, sườn lên/xuống biến thiên ngẫu nhiên."
    },
    {
        "target": "AT2020vdq",
        "category": "Repeating TDE (2 flares)",
        "host": "WISEA J100853.44+424300.2",
        "ra_deg": 152.22274,
        "dec_deg": 42.71676,
        "redshift": 0.045,
        "M_BH_msun": 3.0e6,
        "period_days": 947.0,
        "period_dot": 0.0,
        "jitter_rel": 0.05,
        "n_flares_observed": 2,
        "offset_kpc": 0.0,
        "survey": "ZTF (ZTF20acaazkt) / Swift",
        "reference": "Somalwar et al. 2023; Hinkle et al. 2026",
        "doi_url": "https://arxiv.org/abs/2310.03782",
        "notes": "Bùng sáng 2 sáng gấp ~5 lần bùng sáng 1. Bùng sáng 3 không xuất hiện (Hinkle+ 2026)."
    },
    {
        "target": "AT2024tvd",
        "category": "Off-nuclear TDE (Offset Recoil / Wandering SMBH)",
        "host": "SDSS J171042.53+285014.2",
        "ra_deg": 257.67740,
        "dec_deg": 28.83749,
        "redshift": 0.045,
        "M_BH_msun": 1.0e6,
        "period_days": np.nan,
        "period_dot": np.nan,
        "jitter_rel": np.nan,
        "n_flares_observed": 1,
        "offset_kpc": 0.808,
        "survey": "ZTF (ZTF22aaigqsr) / HST / Chandra",
        "reference": "Yao et al. 2025",
        "doi_url": "https://arxiv.org/abs/2502.17661",
        "notes": "Lệch tâm 0.914\" = 0.808 kpc. M_BH ~ 10^6 M_sun (nhỏ hơn 10x so với tâm thiên hà). Khớp hoàn toàn bài toán kick SMBH."
    },
    {
        "target": "AT2022dbl",
        "category": "Repeating TDE (2 flares)",
        "host": "WISEA J122045.05+493304.7",
        "ra_deg": 185.18790,
        "dec_deg": 49.55135,
        "redshift": 0.0284,
        "M_BH_msun": 2.0e6,
        "period_days": 700.0,
        "period_dot": 0.0,
        "jitter_rel": 0.04,
        "n_flares_observed": 2,
        "offset_kpc": 0.0,
        "survey": "ZTF (ZTF18aabdajx) / ASAS-SN (ASASSN-22ci)",
        "reference": "Arcavi et al. 2024; Hinkle et al. 2026",
        "doi_url": "https://arxiv.org/abs/2412.15326",
        "notes": "2 bùng sáng tương đương. Đợt thứ 3 đầu năm 2026 không xuất hiện (giới hạn mờ hơn 30 lần)."
    },
    {
        "target": "AT2018fyk",
        "category": "Repeating TDE (2 flares)",
        "host": "LCRS B210850.5-441517",
        "ra_deg": 342.56723,
        "dec_deg": -44.86457,
        "redshift": 0.059,
        "M_BH_msun": 5.0e6,
        "period_days": 1216.0,
        "period_dot": 0.0,
        "jitter_rel": 0.06,
        "n_flares_observed": 2,
        "offset_kpc": 0.0,
        "survey": "ASAS-SN (ASASSN-18ul) / Swift / Gaia18cyc",
        "reference": "Wevers et al. 2019, 2023",
        "doi_url": "https://arxiv.org/abs/2212.10552",
        "notes": "Bùng sáng 2 xuất hiện sau 1216 ngày, yếu hơn ~7 lần so với lần 1."
    }
]

# ---------------------------------------------------------------------------
# BENCHMARK JITTER TỪ THỰC TẾ (eRO-QPE1, eRO-QPE2, ASASSN-14ko)
# ---------------------------------------------------------------------------
def save_qpe_jitter_priors():
    """Lưu bảng thông số jitter thực tế để neo mô hình Monte Carlo"""
    priors = [
        {
            "system": "eRO-QPE1",
            "type": "QPE (X-ray, Chaotic)",
            "mean_period": 18.5,  # hours
            "period_unit": "hours",
            "jitter_std": 3.3,    # hours
            "jitter_ratio": 0.178, # sigma/T0
            "p_dot": 0.0,
            "n_events": 92,
            "regime": "Chaotic / High Jitter",
            "reference": "Arcodia+ 2021; Chakraborty+ 2024 (ApJ 965, 12)"
        },
        {
            "system": "eRO-QPE2",
            "type": "QPE (X-ray, Clockwork)",
            "mean_period": 2.45,  # hours
            "period_unit": "hours",
            "jitter_std": 0.04,   # hours
            "jitter_ratio": 0.016, # sigma/T0
            "p_dot": 0.0,
            "n_events": 45,
            "regime": "Stable / Clockwork",
            "reference": "Arcodia+ 2021; Arcodia+ 2024"
        },
        {
            "system": "ASASSN-14ko",
            "type": "Repeating TDE (Optical/UV)",
            "mean_period": 115.2, # days
            "period_unit": "days",
            "jitter_std": 2.2,    # days
            "jitter_ratio": 0.019, # sigma/T0
            "p_dot": -0.0026,
            "n_events": 30,
            "regime": "Quasi-periodic with Orbital Decay (Pdot)",
            "reference": "Payne+ 2021, 2022, 2023"
        }
    ]
    df = pd.DataFrame(priors)
    path = RAW_DIR / "qpe_jitter_priors.csv"
    df.to_csv(path, index=False)
    print(f"  + Đã lưu priors jitter thực tế -> {path}")
    return df

# ---------------------------------------------------------------------------
# TẢI DỮ LIỆU TỪ ALERCE (ZTF Detections & Non-Detections)
# ---------------------------------------------------------------------------
def fetch_alerce_target(oid, name, force=False):
    det_path = RAW_DIR / f"{name}_alerce_detections.csv"
    nondet_path = RAW_DIR / f"{name}_alerce_non_detections.csv"
    
    if not force and det_path.exists() and det_path.stat().st_size > 100:
        print(f"  * {name}: Đã có sẵn file ({det_path.stat().st_size} bytes). Bỏ qua (thêm --force để tải lại).")
        return pd.read_csv(det_path), None

    from alerce.core import Alerce
    print(f"--> Đang tải ALeRCE cho {name} ({oid})...")
    a = Alerce()
    try:
        dets = a.query_detections(oid, format="pandas")
        non_dets = a.query_non_detections(oid, format="pandas")
        
        dets.to_csv(det_path, index=False)
        non_dets.to_csv(nondet_path, index=False)
        print(f"  + {name}: {len(dets)} detections -> {det_path}")
        print(f"  + {name}: {len(non_dets)} non-detections -> {nondet_path}")
        return dets, non_dets
    except Exception as e:
        print(f"  ! Lỗi tải ALeRCE {name}: {e}")
        return None, None

# ---------------------------------------------------------------------------
# TẢI DỮ LIỆU TỪ VIZIER (ASASSN-14ko & Mẫu 30 ZTF TDEs)
# ---------------------------------------------------------------------------
def fetch_vizier_asassn14ko(force=False):
    p23 = RAW_DIR / "ASASSN-14ko_payne2023_swift_optical.csv"
    p21 = RAW_DIR / "ASASSN-14ko_payne2021_asassn_photometry.csv"
    if not force and p23.exists() and p23.stat().st_size > 1000 and p21.exists() and p21.stat().st_size > 1000:
        print("  * ASASSN-14ko: Đã có sẵn dữ liệu đầy đủ từ Payne+ 2021/2022/2023. Bỏ qua.")
        return

    from astroquery.vizier import Vizier
    print("--> Đang tải ASASSN-14ko từ VizieR (Harvard Mirror)...")
    v = Vizier(vizier_server="vizier.cfa.harvard.edu", columns=["*"], row_limit=-1)
    
    # Payne+ 2021 (J/ApJ/910/125)
    try:
        t21 = v.get_catalogs("J/ApJ/910/125")[0].to_pandas()
        t21.to_csv(p21, index=False)
        print(f"  + Payne+ 2021 (ASAS-SN): {len(t21)} dòng -> {p21}")
    except Exception as e:
        print(f"  ! Lỗi Payne 2021: {e}")

    # Payne+ 2022 (J/ApJ/926/142)
    try:
        cats22 = v.get_catalogs("J/ApJ/926/142")
        for k in cats22.keys():
            t = cats22[k].to_pandas()
            tbl = k.split("/")[-1]
            p = RAW_DIR / f"ASASSN-14ko_payne2022_{tbl}.csv"
            t.to_csv(p, index=False)
            print(f"  + Payne+ 2022 ({tbl}): {len(t)} dòng -> {p}")
    except Exception as e:
        print(f"  ! Lỗi Payne 2022: {e}")

    # Payne+ 2023 (J/ApJ/951/134)
    try:
        t23 = v.get_catalogs("J/ApJ/951/134")[0].to_pandas()
        t23.to_csv(p23, index=False)
        print(f"  + Payne+ 2023 (Swift UV/Opt): {len(t23)} dòng -> {p23}")
    except Exception as e:
        print(f"  ! Lỗi Payne 2023: {e}")

def fetch_hammerstein_ztf_sample(force=False):
    p = RAW_DIR / "ztf_30_tdes_hammerstein2023.csv"
    if not force and p.exists() and p.stat().st_size > 500:
        print(f"  * Hammerstein+ 2023: Đã có sẵn ({p.name}). Bỏ qua.")
        return

    from astroquery.vizier import Vizier
    print("--> Đang tải mẫu 30 ZTF TDEs từ Hammerstein+ 2023 (J/ApJ/942/9)...")
    try:
        v = Vizier(vizier_server="vizier.cfa.harvard.edu", columns=["*"], row_limit=-1)
        t = v.get_catalogs("J/ApJ/942/9")["J/ApJ/942/9/table1"].to_pandas()
        t.to_csv(p, index=False)
        print(f"  + Hammerstein+ 2023: {len(t)} TDEs -> {p}")
    except Exception as e:
        print(f"  ! Lỗi tải Hammerstein sample: {e}")

# ---------------------------------------------------------------------------
# MAIN WORKFLOW
# ---------------------------------------------------------------------------
def main():
    print("================================================================")
    print("   BẮT ĐẦU TẢI VÀ TỔNG HỢP DỮ LIỆU THẬT CHO DỰ ÁN RECOILING SMBH")
    print("================================================================")
    
    # 1. Bảng metadata tổng hợp
    df_meta = pd.DataFrame(TARGETS_METADATA)
    meta_path = RAW_DIR / "targets_master_catalog.csv"
    df_meta.to_csv(meta_path, index=False)
    print(f"  + Đã lưu master catalog ({len(df_meta)} mục tiêu) -> {meta_path}")
    
    # 2. Bảng priors QPE
    save_qpe_jitter_priors()
    
    # 3. ZTF objects qua ALeRCE
    alerce_map = {
        "AT2020vdq": "ZTF20acaazkt",
        "AT2024tvd": "ZTF22aaigqsr",
        "AT2022dbl": "ZTF18aabdajx"
    }
    
    force = "--force" in sys.argv
    clean_argv = [a for a in sys.argv[1:] if a != "--force"]
    targets_to_run = clean_argv if len(clean_argv) > 0 else ["ALL"]
    
    if "ALL" in targets_to_run or any(t in targets_to_run for t in alerce_map):
        for name, oid in alerce_map.items():
            if "ALL" in targets_to_run or name in targets_to_run:
                fetch_alerce_target(oid, name, force=force)
                
    if "ALL" in targets_to_run or "ASASSN-14ko" in targets_to_run:
        fetch_vizier_asassn14ko(force=force)
        
    if "ALL" in targets_to_run or "hammerstein" in [t.lower() for t in targets_to_run]:
        fetch_hammerstein_ztf_sample(force=force)
        
    print("\n================================================================")
    print("   HOÀN THÀNH TẢI DỮ LIỆU! CÁC TẬP TIN TRONG data/raw/:")
    print("================================================================")
    for f in sorted(RAW_DIR.glob("*.csv")):
        lines = sum(1 for _ in open(f, 'rb'))
        size_kb = f.stat().st_size / 1024.0
        print(f"  - {f.name:45s} | {lines:6d} dòng | {size_kb:8.1f} KB")

if __name__ == "__main__":
    main()
