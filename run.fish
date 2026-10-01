#!/usr/bin/env fish
# run.fish – Script chạy dự án trên fish shell (không cần activate)
# Dùng: fish run.fish [lệnh]
#   fish run.fish physics       → kiểm tra vật lý
#   fish run.fish simulate      → vẽ light curve mẫu
#   fish run.fish mc            → Monte Carlo (~10 phút)
#   fish run.fish dashboard     → Streamlit app
#   fish run.fish install       → cài thêm gói còn thiếu
#   fish run.fish pip <gói>     → cài gói tuỳ ý

set VENV /home/hexx/Nasa_blackholes_project/.venv
set PY   $VENV/bin/python
set PIP  $VENV/bin/pip

switch $argv[1]
    case physics
        $PY src/physics.py
    case simulate
        $PY notebooks/02_simulate.py
    case mc
        echo "=== Chạy Monte Carlo (~10 phút) ==="
        $PY src/experiments.py
    case dashboard
        echo "=== Khởi động Streamlit dashboard ==="
        echo "    Mở trình duyệt tại: http://localhost:8501"
        $VENV/bin/streamlit run app/dashboard.py
    case install
        $PIP install streamlit plotly lmfit astroquery tqdm --quiet
        echo "Cài xong."
    case pip
        $PIP install $argv[2..]
    case fetch
        echo "=== Tải và cập nhật dữ liệu thật (ALeRCE + VizieR) ==="
        $PY fetch_real_data.py $argv[2..]
    case asassn
        echo "=== Chạy phân tích dữ liệu thật ASASSN-14ko ==="
        $PY src/real_asassn14ko_analysis.py
    case rq3
        echo "=== Chạy kiểm chứng RQ3 (Pipeline tự động bỏ sót TDE) ==="
        $PY src/rq3_pipeline_test.py
    case all
        echo "=== Chạy toàn bộ pipeline khoa học (RQ1, ASASSN-14ko, RQ3) ==="
        $PY src/experiments.py
        $PY src/real_asassn14ko_analysis.py
        $PY src/rq3_pipeline_test.py
    case '*'
        echo "Dùng: fish run.fish [physics|simulate|mc|asassn|rq3|all|dashboard|fetch|install]"
end
