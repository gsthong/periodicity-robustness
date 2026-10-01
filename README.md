# Recoiling SMBH – Repeating TDE Explorer

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![Astropy](https://img.shields.io/badge/Astropy-6.x-orange?logo=python)](https://astropy.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?logo=streamlit)](https://streamlit.io)
[![NASA Space Apps 2026](https://img.shields.io/badge/NASA_Space_Apps-2026-blueviolet)](https://www.spaceappschallenge.org)

> **⚠️ Tuyên bố giới hạn:** Đây là một **khung mô phỏng và kiểm tra pipeline (simulation-and-detection framework)**, không phải xác nhận quan sát. Kịch bản kết hợp ba hiện tượng (recoiling SMBH + repeating partial TDE + stream self-intersection) là **giả thuyết chưa được quan sát xác nhận**. Từng thành phần riêng lẻ có cơ sở khoa học; việc ghép cả ba lại là đề xuất của dự án này.

---

## 🎯 Câu hỏi nghiên cứu

**RQ1 (ưu tiên):** Nếu một hố đen siêu nặng bị đá văng đang xé từng phần một ngôi sao theo chu kỳ có nhiễu ("chaos"), thì các phương pháp phát hiện chu kỳ thông dụng (Lomb-Scargle, peak-finding) mất khả năng phát hiện ở ngưỡng nhiễu nào?

**RQ2:** Phổ với vận tốc lệch tịnh tiến + thành phần dao động có bị lẫn với hệ hố đen đôi không, và ở điều kiện nào?

**RQ3 (mở rộng):** Light curve lệch tâm có bị gán nhãn sai (SN IIn, FBOT) trong các thuật toán phân loại không?

---

## 🚀 Chạy nhanh

```bash
# 1. Tạo môi trường
conda env create -f environment.yml
conda activate recoil-tde

# 2. Kiểm tra vật lý cơ bản
python src/physics.py

# 3. Chạy thí nghiệm Monte Carlo (kết quả chính, ~10 phút)
python src/experiments.py

# 4. Khởi động dashboard
streamlit run app/dashboard.py

# 5. Mở Jupyter notebooks
jupyter lab
```

---

## 📁 Cấu trúc dự án

```
recoil-tde/
├── README.md
├── environment.yml
├── data/
│   ├── raw/            # dữ liệu tải về (không commit file lớn)
│   └── processed/      # kết quả đã xử lý, hình
├── src/
│   ├── physics.py      # r_t, tuế sai GR, bán kính tự giao dòng khí
│   ├── simulate.py     # light curve giả + cadence ZTF
│   ├── detect.py       # Lomb-Scargle, O-C, PDM, peak-finding
│   ├── spectra.py      # phổ giả, fit Gauss, "ảo ảnh" hố đen đôi
│   ├── real_data.py    # tải ZTF/ALeRCE, tính offset [kpc]
│   └── experiments.py  # Monte Carlo: tỉ lệ phát hiện vs độ hỗn loạn
├── notebooks/
│   ├── 01_physics_check.ipynb
│   ├── 02_simulate.ipynb
│   ├── 03_detection_limits.ipynb
│   └── 04_real_candidates.ipynb
├── app/
│   └── dashboard.py    # Streamlit demo
└── docs/
    ├── references.md
    └── slides.pdf      # (sẽ tạo sau)
```

---

## 🧪 Kết quả chính

Sau khi chạy `experiments.py`, file `data/processed/detection_rate_vs_jitter.png` là **hình kết quả chính** của dự án:

| Phương pháp | Mất khả năng khi | Ghi chú |
|-------------|-----------------|---------|
| Lomb-Scargle | σ_jitter / T₀ ≳ ? | (điền sau khi chạy) |
| Theo đỉnh | σ_jitter / T₀ ≳ ? | (điền sau khi chạy) |

> Kết quả thực tế từ mô phỏng sẽ được điền vào đây. Nếu kết quả khác dự đoán, vẫn là kết quả hợp lệ – báo cáo trung thực.

---

## 📊 Vật thể mẫu được kiểm tra

| Object | Loại | Offset [kpc] | LS detected? |
|--------|------|-------------|-------------|
| ASASSN-14ko | Repeating partial TDE | ~0 (nuclear) | (điền sau) |
| AT2018fyk | Repeating partial TDE | ~0 | (điền sau) |
| AT2024tvd | Off-nuclear TDE | ~? | (điền sau) |

---

## ⚠️ Giới hạn (bắt buộc đọc)

1. **Mô hình bùng sáng là đồ chơi (toy model):** Không phải mô phỏng thuỷ động lực học. Hàm rise-decay Gaussian+mũ chỉ là xấp xỉ.
2. **Cadence ZTF:** Mô hình hoá đơn giản (nhiều band, sai số thay đổi, dead time thực tế phức tạp hơn).
3. **Chưa có object xác nhận:** Không có vật thể quan sát nào được xác nhận khớp kịch bản kết hợp cả ba hiện tượng.
4. **Tham số v_osc ±500-2000 km/s là giả định mô hình**, không phải số đo thực tế.
5. **Công thức r_si (bán kính tự giao):** Cần kiểm tra lại với bài gốc (Dai 2015 / Bonnerot 2020) trước khi dùng trong báo cáo.

---

## 📚 Tài liệu tham khảo

Xem [docs/references.md](docs/references.md) để tra cứu bài báo.  
Từ khoá ADS: `recoiling supermassive black hole tidal disruption`, `repeating partial TDE`, `quasi-periodic eruptions EMRI`.

---

## 🗓️ Mốc thời gian

| Ngày | Mốc |
|------|-----|
| 01/10/2026 | Khởi động dự án |
| Tuần 1 | Đọc tài liệu, chốt RQ, cài môi trường |
| Tuần 2 | physics.py, simulate.py hoàn chỉnh |
| Tuần 3 | experiments.py + hình kết quả chính |
| Tuần 4 | spectra.py + tải dữ liệu thật |
| Tuần 5 | Dashboard + dọn code |
| Tuần 6 | Slide, video 3 phút, kiểm tra trích dẫn |
| 28/10/2026 | Đề Space Apps đầy đủ ra |
| 14-15/11/2026 | Hackathon Space Apps 2026 |

---

## 🏆 Nếu tham gia Space Apps 2026

- Chờ danh sách challenge đầy đủ (28/10/2026)
- Tìm challenge liên quan: thiên văn học / phát hiện bất thường / chuỗi thời gian
- **Đóng khung** dự án như lời giải cho challenge đó
- Đọc Rules/FAQ về việc có được nộp đề tự chọn không
- Phương án 48h: chỉ Module C+D+G (mô phỏng + phát hiện + dashboard)

---

*Ngày soạn README: 01/10/2026*
