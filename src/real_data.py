"""
real_data.py – Module G: Tải và xử lý dữ liệu quan sát thật

Bao gồm:
  - Tải light curve ZTF qua astroquery / ALeRCE
  - Tính offset vị trí transient so với nhân thiên hà [kpc]
  - So sánh vận tốc vạch phổ với thiên hà chủ

QUAN TRỌNG: Cú pháp API thay đổi theo phiên bản.
Luôn chạy thử trên 1 object trước khi vòng lặp hàng loạt.
Kiểm tra docs chính thức: https://alerce.science/docs
"""

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.cosmology import Planck18
import astropy.units as u
from pathlib import Path
from typing import Optional

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR  = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

# ── Danh sách vật thể mẫu ───────────────────────────────────────────────────
BENCHMARK_OBJECTS = {
    # Repeating partial TDE
    "ASASSN-14ko": dict(
        ra=83.1853, dec=-29.8769,
        z=0.0794,
        ra_host=83.1853, dec_host=-29.8769,   # cùng tọa độ → nuclear
        type="repeating_TDE",
        notes="Chu kỳ ~114.2 ngày, 17+ bùng sáng"
    ),
    "AT2018fyk": dict(
        ra=344.9278, dec=-35.5453,
        z=0.059,
        ra_host=344.9278, dec_host=-35.5453,
        type="repeating_TDE",
        notes="Tắt rồi bùng sáng lại, ứng viên BH đôi"
    ),
    # Off-nuclear TDE (kiểm tra lại tọa độ trên ADS)
    "AT2024tvd": dict(
        ra=None, dec=None,    # ← TRA LẠI trên ADS / TNS
        z=None,
        ra_host=None, dec_host=None,
        type="off_nuclear_TDE",
        notes="Off-nuclear TDE gần đây từ ZTF; tra tọa độ chính xác"
    ),
    # Đối chứng
    "SN2009ip": dict(
        ra=213.0403, dec=-28.9736,
        z=0.006,
        ra_host=213.0403, dec_host=-28.9736,
        type="SN_IIn",
        notes="SN IIn / LBV giả SN; đối chứng phân loại sai"
    ),
}


# ── Tải light curve từ ALeRCE ────────────────────────────────────────────────

def get_ztf_lightcurve_alerce(
    ztf_id: str,
    band: str = "g",
    save: bool = True,
) -> Optional[pd.DataFrame]:
    """
    Tải light curve ZTF từ ALeRCE.

    Parameters
    ----------
    ztf_id : ZTF object ID (ví dụ: "ZTF18aajupnt" cho ASASSN-14ko)
    band   : "g" hoặc "r"
    save   : lưu CSV vào data/raw/

    Returns
    -------
    DataFrame với cột: mjd, magpsf, sigmapsf, fid
    (None nếu không tải được)

    Ghi chú: cần `pip install alerce`; API có thể thay đổi.
    """
    try:
        from alerce.core import Alerce
        client = Alerce()
        detections = client.query_detections(ztf_id, format="pandas")
        lc = detections[detections["fid"] == (1 if band == "g" else 2)].copy()
        lc = lc.sort_values("mjd").reset_index(drop=True)

        if save:
            out = RAW_DIR / f"{ztf_id}_{band}.csv"
            lc.to_csv(out, index=False)
            print(f"Đã lưu: {out}")

        return lc
    except ImportError:
        print("Cần cài: pip install alerce")
        return None
    except Exception as e:
        print(f"Lỗi khi tải {ztf_id}: {e}")
        return None


def get_ztf_lightcurve_irsa(
    ra: float,
    dec: float,
    radius_arcsec: float = 3.0,
    band: str = "zg",
) -> Optional[pd.DataFrame]:
    """
    Tải light curve ZTF từ IRSA qua astroquery.

    Yêu cầu: astroquery >= 0.4.7
    Tài liệu: https://astroquery.readthedocs.io/en/latest/ipac/irsa/
    """
    try:
        from astroquery.ipac.irsa import Irsa
        coord = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs")
        result = Irsa.query_region(
            coord,
            catalog="ztf_objects_dr21",
            spatial="Cone",
            radius=radius_arcsec * u.arcsec,
        )
        df = result.to_pandas()
        df = df[df["filtercode"] == band].copy()
        df = df.sort_values("mjd").reset_index(drop=True)
        return df
    except Exception as e:
        print(f"Lỗi IRSA: {e}")
        return None


# ── Tính offset không gian [kpc] ────────────────────────────────────────────

def offset_kpc(
    ra_transient: float, dec_transient: float,
    ra_host: float, dec_host: float,
    z: float,
) -> dict:
    """
    Tính khoảng cách góc và vật lý giữa transient và nhân thiên hà chủ.

    Parameters
    ----------
    ra_transient, dec_transient : tọa độ transient [deg]
    ra_host, dec_host           : tọa độ nhân thiên hà [deg]
    z                           : redshift thiên hà chủ

    Returns
    -------
    dict với: sep_arcsec, sep_kpc, kpc_per_arcsec

    ⚠️ Sai số vị trí ZTF cỡ 0.2–0.5 arcsec.
    Chỉ tin kết quả offset lớn hơn 3× sai số vị trí.
    """
    c_transient = SkyCoord(ra_transient * u.deg, dec_transient * u.deg)
    c_host      = SkyCoord(ra_host * u.deg,      dec_host * u.deg)
    sep_arcsec  = c_transient.separation(c_host).to(u.arcsec).value

    kpc_per_arcmin = Planck18.kpc_proper_per_arcmin(z).value
    kpc_per_arcsec = kpc_per_arcmin / 60.0
    sep_kpc = sep_arcsec * kpc_per_arcsec

    return dict(
        sep_arcsec  = round(sep_arcsec, 4),
        sep_kpc     = round(sep_kpc, 4),
        kpc_per_arcsec = round(kpc_per_arcsec, 4),
        z           = z,
    )


# ── Phân tích đơn giản light curve đã tải ─────────────────────────────────

def prep_lightcurve(
    df: pd.DataFrame,
    mjd_col: str = "mjd",
    mag_col: str = "magpsf",
    err_col: str = "sigmapsf",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Chuẩn bị light curve cho detect.py.

    Chuyển magnitude → flux (đảo ngược, bình thường hoá),
    lọc điểm ngoại lệ.

    Returns
    -------
    t, flux, flux_e  (các mảng numpy, t tính từ 0)
    """
    df = df.dropna(subset=[mjd_col, mag_col, err_col]).copy()
    df = df[(df[err_col] > 0) & (df[err_col] < 1.0)]  # loại điểm xấu

    t = df[mjd_col].values
    t = t - t[0]

    # Chuyển mag → flux tuyến tính (dấu âm vì mag lớn = tối hơn)
    flux = 10 ** (-0.4 * df[mag_col].values)
    flux_e = np.abs(flux * 0.4 * np.log(10) * df[err_col].values)

    # Bình thường hoá về median = 1
    med = np.median(flux)
    if med > 0:
        flux   /= med
        flux_e /= med

    return t, flux, flux_e


# ── Bảng tóm tắt kết quả ─────────────────────────────────────────────────────

def summary_table(results: list[dict]) -> pd.DataFrame:
    """Tạo bảng tóm tắt các object đã phân tích."""
    return pd.DataFrame(results)


# ── Script test nhanh ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Tính offset cho các vật thể mẫu ===")
    for name, obj in BENCHMARK_OBJECTS.items():
        if obj["ra"] is not None and obj["ra_host"] is not None:
            off = offset_kpc(obj["ra"], obj["dec"],
                             obj["ra_host"], obj["dec_host"], obj["z"])
            print(f"{name:15s}: offset = {off['sep_arcsec']:.4f}\" = {off['sep_kpc']:.4f} kpc")
        else:
            print(f"{name:15s}: tọa độ chưa có – tra lại trên ADS/TNS")

    print("\n=== Thử tải light curve ASASSN-14ko qua ALeRCE ===")
    print("ZTF ID của ASASSN-14ko: cần tra lại trên https://alerce.science/")
    print("Ví dụ: get_ztf_lightcurve_alerce('ZTF18aajupnt', band='g')")
