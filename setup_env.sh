"""
setup_env.sh – Script cài môi trường KHÔNG cần sudo / conda

Chạy:  bash setup_env.sh
"""

#!/usr/bin/env bash
set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$PROJECT_DIR/.venv"

echo "=== Tạo virtualenv tại $VENV ==="
python3 -m venv "$VENV"

echo "=== Cài pip packages ==="
"$VENV/bin/pip" install --upgrade pip --quiet
"$VENV/bin/pip" install \
    numpy scipy pandas matplotlib \
    astropy astroquery \
    tqdm lmfit \
    streamlit plotly \
    --quiet

echo ""
echo "✅  Xong! Kích hoạt môi trường:"
echo "   source $VENV/bin/activate"
echo ""
echo "Rồi chạy:"
echo "   python src/physics.py"
echo "   python src/experiments.py"
echo "   streamlit run app/dashboard.py"
