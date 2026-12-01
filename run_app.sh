#!/usr/bin/env bash
# ============================================================================
# AgroVision AI - Universal Cross-Platform Launcher (macOS / Linux / WSL)
# Supports all Python versions (3.8 - 3.12+)
# Automated Dependency Verification & Auto-Installation
# ============================================================================

set -e

echo ""
echo "============================================================================"
echo "                    AGROVISION AI - PRECISION AGRICULTURE"
echo "      Intelligent Pest Detection, Fertilizer & Crop Recommendation"
echo "============================================================================"
echo ""

# Find Python executable
PY_CMD=""
for cmd in python3 python py; do
    if command -v "$cmd" &>/dev/null; then
        PY_CMD="$cmd"
        break
    fi
done

if [ -z "$PY_CMD" ]; then
    echo "[ERROR] Python is not installed or not in PATH!"
    echo "Please install Python 3.8 - 3.12+ from https://www.python.org/"
    exit 1
fi

PY_VER=$("$PY_CMD" --version 2>&1)
echo " [SYSTEM] Python Environment : $PY_VER ($PY_CMD)"
echo " [SYSTEM] Compatibility       : Python 3.8, 3.9, 3.10, 3.11, 3.12+ Supported"

# Check dependencies
echo " [SYSTEM] Checking required packages..."
if ! "$PY_CMD" -c "import sys; pkgs = [('torch', 'torch'), ('torchvision', 'torchvision'), ('open_clip_torch', 'open_clip'), ('ultralytics', 'ultralytics'), ('Flask', 'flask'), ('opencv-python', 'cv2'), ('xgboost', 'xgboost'), ('joblib', 'joblib'), ('pandas', 'pandas'), ('numpy', 'numpy'), ('scikit-learn', 'sklearn'), ('Pillow', 'PIL'), ('PyYAML', 'yaml'), ('requests', 'requests')]; missing = [name for name, mod in pkgs if not __import__('importlib.util').util.find_spec(mod)]; (print('  [MISSING] ' + ', '.join(missing)) or sys.exit(1)) if missing else sys.exit(0)" 2>/dev/null; then
    echo ""
    echo "============================================================================"
    echo " [DEPENDENCY CHECK] Required packages are missing in your environment."
    echo " Automatically installing dependencies from requirements.txt..."
    echo "============================================================================"
    echo ""
    "$PY_CMD" -m pip install -r requirements.txt
    echo " [SUCCESS] All dependencies installed and verified successfully!"
else
    echo " [SYSTEM] All required dependencies verified [OK]"
fi

echo ""
echo "Starting multi-device application server (Localhost & Wi-Fi LAN)..."
echo " - Computer Access : http://localhost:5000"
echo " - Mobile / Tablets: Your Wi-Fi network URL will display below"
echo ""

exec "$PY_CMD" app.py
