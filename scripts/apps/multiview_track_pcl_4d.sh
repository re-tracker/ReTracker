#!/bin/bash
# /multiview_tracker/ 
# : scripts/apps/multiview_track_pcl_4d.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    cat <<'EOF'
Usage:
  bash scripts/apps/multiview_track_pcl_4d.sh

Description:
  Batch-run multi-view tracking + triangulation on every scene under the data root.

Defaults (edit in script or override via env vars):
  DATA_ROOT   data/multiview_tracker
  DEVICES     "cuda:0 cuda:1"
  NUM_POINTS  1200
  LOG_DIR     outputs/logs/multiview_track

Tip:
  This script expects training/app dependencies to be installed and OpenCV usable.
  If you see NumPy/OpenCV import errors, install `numpy<2` or upgrade opencv-python.
EOF
    exit 0
fi

# 
DATA_ROOT="data/multiview_tracker"
DEVICES="cuda:0 cuda:1"
NUM_POINTS=1200
PYTHON_CMD="${PYTHON_CMD:-python -m retracker.apps.multiview_triangulation --views 01 07 13 19 25 31 37 43}"

#  nullglob,
shopt -s nullglob

# 
LOG_DIR="${LOG_DIR:-outputs/logs/multiview_track}"
mkdir -p "$LOG_DIR"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="$LOG_DIR/multiview_track_${TIMESTAMP}.log"

echo "========================================"
echo ""
echo ": $DATA_ROOT"
echo ": $(pwd)"
echo ": $LOG_FILE"
echo "========================================"
echo ""

# 
if [ ! -d "$DATA_ROOT" ]; then
    echo ":  $DATA_ROOT  (: $(pwd))"
    exit 1
fi

# ()
SCENES=("$DATA_ROOT"/*/)
TOTAL=${#SCENES[@]}

if [ $TOTAL -eq 0 ]; then
    echo ":  $DATA_ROOT "
    echo ":"
    echo "  : $(ls -la "$DATA_ROOT" 2>&1)"
    echo "  : $DATA_ROOT/*/"
    exit 1
fi

echo " $TOTAL ,..."
echo ""

# 
COUNT=0
for scene_path in "${SCENES[@]}"; do
    COUNT=$((COUNT + 1))
    
    # 
    scene_name=$(basename "$scene_path")
    
    #  images ()
    image_path="$scene_path/images"

    # , image (,)
    if [ ! -d "$image_path" ]; then
        image_path="$scene_path/image"
    fi
    
    echo "[$COUNT/$TOTAL] : $scene_name"
    echo "  : $image_path"
    
    #  image 
    if [ ! -d "$image_path" ]; then
        echo "  ⚠️  :  images  image "
        echo "[$COUNT/$TOTAL] $scene_name: SKIPPED (no image dir)" >> "$LOG_FILE"
        continue
    fi
    
    # 
    if $PYTHON_CMD \
        --force_rerun \
        --devices $DEVICES \
        --num_points $NUM_POINTS \
        --data_root "$image_path" 2>&1 | tee -a "$LOG_FILE"; then
        
        echo "  ✓ : $scene_name"
        echo "[$COUNT/$TOTAL] $scene_name: SUCCESS" >> "$LOG_FILE"
    else
        echo "  ✗ : $scene_name (: $?)"
        echo "[$COUNT/$TOTAL] $scene_name: FAILED" >> "$LOG_FILE"
        # ,
        # exit 1
    fi
    
    echo ""
done

echo "========================================"
echo ""
echo ": $TOTAL, : $COUNT"
echo ": $LOG_FILE"
echo "========================================"
