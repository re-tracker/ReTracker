#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

VIDEO_PATH="data/demo_large_view/demo_uav_car_tophalf_from250.mp4"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/samv2_joint_uav_car}"
CKPT_PATH="${CKPT_PATH:-weights/retracker_light_b1.7_wo_dinov3.ckpt}"
SAM2_CKPT_PATH="${SAM2_CKPT_PATH:-weights/sam2/sam2.1_hiera_small.pt}"
SAM2_MODEL_CFG="${SAM2_MODEL_CFG:-configs/sam2.1/sam2.1_hiera_s.yaml}"
NUM_QUERY_POINTS="${NUM_QUERY_POINTS:-800}"
RESIZE_W="${RESIZE_W:-960}"
RESIZE_H="${RESIZE_H:-540}"
FPS="${FPS:-10}"
DEVICE="${DEVICE:-cuda:0}"
SAM2_DEVICE="${SAM2_DEVICE:-$DEVICE}"

python -m retracker apps samv2_joint \
    --video_path "$VIDEO_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --ckpt_path "$CKPT_PATH" \
    --sam2_ckpt_path "$SAM2_CKPT_PATH" \
    --sam2_model_cfg "$SAM2_MODEL_CFG" \
    --num_query_points "$NUM_QUERY_POINTS" \
    --resized_wh "$RESIZE_W" "$RESIZE_H" \
    --device "$DEVICE" \
    --sam2_device "$SAM2_DEVICE" \
    --fps "$FPS"

echo "Outputs:"
echo "  ${OUTPUT_DIR}/$(basename "$VIDEO_PATH" .mp4)/joint_overlay.mp4"
echo "  ${OUTPUT_DIR}/$(basename "$VIDEO_PATH" .mp4)/baseline_overlay.mp4"
