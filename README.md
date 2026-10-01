# Recoiling SMBH – Repeating TDE Explorer & Pipeline Testing Framework

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.14-blue?logo=python)](https://python.org)
[![Astropy](https://img.shields.io/badge/Astropy-8.x-orange?logo=python)](https://astropy.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.64-red?logo=streamlit)](https://streamlit.io)
[![NASA Space Apps 2026](https://img.shields.io/badge/NASA_Space_Apps-2026-blueviolet)](https://www.spaceappschallenge.org)

> **⚠️ Tuyên bố khoa học & Giới hạn:** Đây là một **khung mô phỏng kiểm chứng pipeline (Simulation & Pipeline Testing Framework)** được xây dựng nhằm đánh giá khả năng phát hiện và các hiệu ứng chọn lọc (selection biases) của các khảo sát thiên văn tự động (ZTF, Rubin/LSST, Fink, ALeRCE). Kịch bản tích hợp cả 3 hiện tượng (*Recoiling SMBH + Repeating partial TDE + Stream Self-intersection*) là giả thuyết vật lý khả dĩ nhưng chưa từng được quan sát xác nhận đồng thời trên cùng một thiên thể. Từng thành phần riêng lẻ đều có đối chứng thực tế.

---

## 🎯 Các câu hỏi nghiên cứu (Research Questions)

1. **RQ1 (Giới hạn phục hồi chu kỳ):** Dưới lịch trình quan sát thực tế (cadence kiểu ZTF có khoảng trống mùa và rớt điểm), các thuật toán dò tìm chu kỳ (Lomb-Scargle, tìm khoảng cách đỉnh) mất khả năng phục hồi chu kỳ ở ngưỡng hỗn loạn nào ($\sigma_{\rm jitter} / T_0$)? Thử nghiệm Null hypothesis (nhiễu đỏ, bùng sáng ngẫu nhiên) cho thấy tỉ lệ báo động giả (False Alarm Rate) là bao nhiêu?
2. **RQ2 (Ảo ảnh hệ hố đen đôi):** Vận tốc dịch chuyển Doppler tịnh tiến do cú đá giật lùi gravitational-wave recoil ($v_{\rm kick}$) kết hợp với vận tốc quỹ đạo của dòng khí bùng sáng có bị nhận diện nhầm thành hệ hố đen siêu nặng đôi (Binary SMBH) hay không?
3. **RQ3 (Độ hoàn chỉnh & Phân loại nhầm của Pipeline):** Các pipeline khảo sát tự động (bộ lọc nhân, bộ phân loại học máy trong Fink / ALeRCE) có bỏ sót các TDE lệch tâm (như AT2024tvd) hoặc phân loại nhầm các TDE lặp lại (như AT2020vdq, AT2022dbl, ASASSN-14ko) thành AGN hoặc Supernova không?

---

## 🚀 Hướng dẫn chạy nhanh

### Trên Fish shell (khuyên dùng):
```fish
# 1. Tải và cập nhật toàn bộ dữ liệu quan sát thật (ALeRCE + VizieR Harvard mirror)
fish run.fish fetch

# 2. Chạy thí nghiệm RQ1: Monte Carlo + Kiểm định Null Hypothesis (nhiễu đỏ & flares ngẫu nhiên)
fish run.fish mc

# 3. Chạy phân tích kiểm chứng trên dữ liệu thật ASASSN-14ko (Payne+ 2021)
fish run.fish asassn

# 4. Chạy kiểm chứng RQ3: Đo độ bỏ sót của pipeline khảo sát tự động
fish run.fish rq3

# 5. Khởi động Web Dashboard tương tác (6 Tab khoa học)
fish run.fish dashboard
```

*(Hoặc chạy lệnh tổng hợp: `fish run.fish all`)*

### Trên Bash / Linux tiêu chuẩn:
```bash
.venv/bin/python fetch_real_data.py
.venv/bin/python src/experiments.py
.venv/bin/python src/real_asassn14ko_analysis.py
.venv/bin/python src/rq3_pipeline_test.py
.venv/bin/streamlit run app/dashboard.py
```

---

## 📊 Kết quả thực nghiệm chính

### 1. RQ1: Giới hạn phục hồi chu kỳ & Kiểm định Null Hypothesis
Dưới tiêu chí phục hồi chu kỳ khắt khe: **${\rm FAP} < 0.01$ VÀ sai số chu kỳ $|P_{\rm est} - T_0| / T_0 \le 15\%$** (thay vì chỉ dựa vào FAP giải tích ngây thơ):

| Thử nghiệm | Phương pháp | Tỉ lệ phục hồi / FAR | Ý nghĩa khoa học |
|---|---|---|---|
| **Null 1 (Nhiễu đỏ Timmer & Koenig $f^{-2}$)** | Lomb-Scargle | **2.0% FAR** (FAP<0.01 giả chiếm 78.3%) | FAP giải tích ngây thơ bị nhiễu đỏ đánh lừa, nhưng bộ lọc chu kỳ $\pm 15\%$ chặn đứng báo động giả. |
| **Null 2 (Flares Poisson ngẫu nhiên)** | Lomb-Scargle | **16.7% FAR** (FAP<0.01 giả chiếm 97.0%) | Bùng sáng ngẫu nhiên không có chu kỳ có thể tạo đỉnh giả do aliasing với khoảng trống theo mùa (~365d). |
| **Monte Carlo: $\sigma/T_0 \le 0.05$** | Lomb-Scargle | **> 90%** (Wilson 95% CI: 85–94%) | Phục hồi chu kỳ cực kỳ chính xác. Khớp với `eRO-QPE2` ($0.016$) và `ASASSN-14ko` ($0.019$). |
| **Monte Carlo: Ngưỡng mất khả năng (50%)** | Lomb-Scargle | **$\sigma/T_0 \approx 0.17$** | Lomb-Scargle tụt xuống dưới 50% khi độ hỗn loạn vượt $17\%$. Khớp với ngưỡng của hệ hỗn loạn `eRO-QPE1` ($0.178$). |
| **Monte Carlo: Phương pháp theo đỉnh** | Peak Intervals | **$\sigma/T_0 \approx 0.22$** | Phương pháp đo khoảng cách đỉnh chịu được độ hỗn loạn cao hơn Lomb-Scargle khi bùng sáng không có dạng hình sin. |

*Hình minh họa: [`data/processed/detection_rate_vs_jitter.png`](data/processed/detection_rate_vs_jitter.png) và [`data/processed/period_accuracy_vs_jitter.png`](data/processed/period_accuracy_vs_jitter.png).*

---

### 2. Kiểm chứng trên dữ liệu thực tế ASASSN-14ko (ESO 253-G003)
Sử dụng 895 điểm trắc lượng quang học ASAS-SN ($V$ và $g$) trải dài **2209.7 ngày (~6.1 năm)** từ Payne et al. 2021:

- **Phát hiện chu kỳ:** Lomb-Scargle xác định chu kỳ đỉnh $P_{\rm LS} = 111.66\text{ ngày}$ với ${\rm Power} = 0.250$ và ${\rm FAP} = 4.63 \times 10^{-52}$.
- **Khớp Ephemeris bậc hai:**
  $$t_n = t_0 + n P + \frac{1}{2}\dot{P} P n^2$$
  - Mô hình tuyến tính: $P = 112.55\text{ d}$, sai số phần dư ${\rm RMS} = 7.43\text{ ngày}$.
  - Mô hình bậc hai: $P = 115.96\text{ d}$, **$\dot{P} = -0.00312$**, giảm sai số phần dư xuống **${\rm RMS} = 5.08\text{ ngày}$** (giảm 31.6%).
  - Tỉ lệ jitter ngẫu nhiên thực tế còn lại: $\sigma_{\rm jitter} / T_0 \approx 0.0438$.
- **Ý nghĩa:** Đồ thị O–C có dạng parabol chúc xuống rõ rệt, chứng minh quỹ đạo đang mất năng lượng cơ học do lực thủy triều qua mỗi lần cận điểm ($r_p \sim r_t$).

*Hình minh họa 4-panel: [`data/processed/asassn14ko_real_analysis.png`](data/processed/asassn14ko_real_analysis.png).*

---

### 3. RQ3: Pipeline khảo sát tự động bỏ sót nguồn (Pipeline Selection Bias)

Kiểm chứng định lượng 2 cơ chế thất thoát chính của các pipeline (ZTF alert broker, Fink, ALeRCE):

1. **Cơ chế 1: Bộ lọc khoảng cách nhân (Nuclear Offset Cut $\Delta r \le 0.4''$):**
   - Hố đen bị đá văng với vận tốc $v_{\rm kick} \ge 300\text{ km/s}$ sẽ dao động ra xa tâm thiên hà ở khoảng cách $0.4 - 2.0\text{ kpc}$ (tương ứng $\sim 0.5'' - 2.5''$ tại $z \sim 0.05$).
   - **Tỉ lệ bị loại bỏ: 100%**.
   - Minh chứng quan sát: **AT2024tvd** (TDE lệch tâm đầu tiên phát hiện bằng quang học, offset $0.914'' \approx 0.808\text{ kpc}$) **bị bộ lọc nhân tự động của ZTF loại bỏ hoàn toàn** (Yao et al. 2025) và chỉ được tìm thấy nhờ tìm kiếm ngẫu nhiên ngoài nhân.

2. **Cơ chế 2: Ma trận phân loại sai của học máy (Light Curve Classifier Confusion):**
   - Các bộ phân loại tự động (Fink-TDE, ALeRCE) giả định TDE là bùng sáng đơn lẻ với quy luật suy giảm quang độ $t^{-5/3}$.
   - Khi TDE lặp lại đợt 2 (như AT2020vdq, AT2022dbl): **61.0% bị phân loại nhầm thành AGN** do có biến thiên lịch sử, chỉ **22.0%** giữ được nhãn TDE.
   - Đối với TDE tuần hoàn nhiều lần (như ASASSN-14ko): **78.0% bị gán nhãn AGN**.
   - Đối với TDE lệch tâm (như AT2024tvd): **75.0% bị gán nhãn Supernova (SN)** do nằm trong đĩa/ngoại vi thiên hà.

*Hình minh họa: [`data/processed/rq3_classification_results.png`](data/processed/rq3_classification_results.png).*

---

## 📁 Dữ liệu quan sát thực tế trong `data/raw/`

Tất cả đã được tải tự động qua [`fetch_real_data.py`](fetch_real_data.py) từ ALeRCE và CDS VizieR (Harvard mirror):
- `ASASSN-14ko_payne2023_swift_optical.csv` (15,059 dòng): Dữ liệu đa băng Swift UVOT & quang học.
- `ASASSN-14ko_payne2021_asassn_photometry.csv` (4,290 dòng): Trắc lượng 6 năm ASAS-SN.
- `AT2020vdq_alerce_detections.csv` (43 dòng): 2 đợt bùng sáng cách nhau 947 ngày.
- `AT2024tvd_alerce_detections.csv` (31 dòng): TDE lệch tâm 0.808 kpc.
- `AT2022dbl_alerce_detections.csv` (55 dòng): 2 đợt bùng sáng chu kỳ 700 ngày.
- `ztf_30_tdes_hammerstein2023.csv` (31 dòng): Mẫu 30 ZTF TDEs đối chứng quang phổ (TDE-H, TDE-He, TDE-H+He).
- `qpe_jitter_priors.csv`: Prior độ hỗn loạn thực tế từ eRO-QPE1, eRO-QPE2, ASASSN-14ko.

---

## ⚠️ Giới hạn khoa học & Cảnh báo (Caveats & Limitations)

1. **Sự dịch chuyển vạch phổ rộng (Broad Emission Line Offsets):**
   Trong RQ2, vạch phát xạ lệch hàng nghìn km/s được mô hình hóa do vận tốc kick ($v_{\rm kick}$) và vận tốc quỹ đạo. Tuy nhiên, trong vật lý thiên văn thực tế, **nhiều TDE thông thường (không có recoil) vẫn có vạch phổ bị lệch do gió đẩy/luồng phóng vật chất (outflows, winds) hoặc truyền tải bức xạ phi đối xứng**. Do đó, một vạch phổ bị lệch không thể tự nó chứng minh sự tồn tại của recoiling SMBH; đây là biến số gây nhiễu chính cần được xem xét cẩn trọng.
2. **Hiện tượng bùng sáng biến mất (Vanishing Flares):**
   Bài báo gần đây của Hinkle et al. 2026 (arXiv:2606.06578) chỉ ra rằng cả **AT2020vdq** và **AT2022dbl** đều **không xuất hiện bùng sáng thứ 3** như kỳ vọng (giới hạn trên mờ hơn ít nhất 30 lần). Ngoại trừ ASASSN-14ko (>30 bùng sáng), hầu hết repeating TDEs chỉ tồn tại 2 đợt trước khi ngôi sao bị xé hoàn toàn hoặc quỹ đạo bị đẩy ra xa.
3. **Mô hình dạng bùng sáng:**
   Hàm bùng sáng hiện tại sử dụng sườn tăng Gaussian và sườn giảm hàm mũ. Dù đã được hiệu chỉnh độ dốc gần với $t^{-5/3}$, đây vẫn là xấp xỉ phân tích, chưa tích hợp mô phỏng thủy động lực học bức xạ (radiation hydrodynamics).
4. **Giả định nhiễu trắng của FAP giải tích:**
   Công thức Baluev FAP giả định nhiễu Gauss trắng độc lập. Trên chuỗi trắc lượng có cấu trúc hoặc nhiễu đỏ (nhân AGN), FAP giải tích luôn quá lạc quan; do đó tiêu chí của dự án bắt buộc phải kết hợp cả FAP và dung sai chu kỳ $\pm 15\%$.

---

## 💻 Cấu trúc mã nguồn

```
Nasa_blackholes_project/
├── app/
│   └── dashboard.py               # Streamlit Dashboard 6 Tab tương tác
├── data/
│   ├── raw/                       # Dữ liệu quan sát thực tế (VizieR, ALeRCE)
│   └── processed/                 # Kết quả Monte Carlo, đồ thị, O-C fits
├── src/
│   ├── physics.py                 # Bán kính thủy triều, tuế sai GR, tự giao dòng khí
│   ├── simulate.py                # Cadence ZTF, Timmer-Koenig red noise, flare profiles
│   ├── detect.py                  # Lomb-Scargle, tìm đỉnh, fit ephemeris bậc hai, PDM
│   ├── spectra.py                 # Phổ H-alpha, ảo ảnh binary SMBH
│   ├── experiments.py             # Thí nghiệm MC RQ1 + Null hypothesis tests
│   ├── real_asassn14ko_analysis.py# Phân tích kiểm chứng trên dữ liệu thật ASASSN-14ko
│   └── rq3_pipeline_test.py       # Kiểm chứng định lượng bỏ sót nguồn của pipeline (RQ3)
├── fetch_real_data.py             # Tải tự động dữ liệu từ ALeRCE & VizieR Harvard mirror
└── run.fish                       # Fish shell runner tiện lợi
```

---
*Cập nhật lần cuối: 01/10/2026.*
