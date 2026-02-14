# VIPE + ReTracker 3D (Monocular Video)

 `retracker apps vipe3d`: **VIPE** //, **ReTracker**  2D  3D.

## 1)  VIPE( + )

VIPE ; `retracker_env`, VIPE  **CUDA  PyTorch + NVCC**.

(:):

```bash
git clone https://github.com/nv-tlabs/vipe third_party/vipe
conda env create -f third_party/vipe/envs/base.yml
conda activate vipe
pip install -r third_party/vipe/envs/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install --no-build-isolation -e third_party/vipe

vipe infer YOUR_VIDEO.mp4 --output vipe_results --pipeline dav3
```

 `vipe_results/` :
- `rgb/<seq>.mp4`
- `pose/<seq>.npz`(camera-to-world)
- `intrinsics/<seq>.npz`(fx, fy, cx, cy)
- `depth/<seq>.zip`( EXR )

## 2)  ReTracker  2D, 3D

```bash
pip install -e ".[dev]"  #  retracker
pip install OpenEXR       #  VIPE depth/*.zip 

retracker apps vipe3d \
  --vipe_results vipe_results \
  --sequence <seq> \
  --ckpt_path weights/retracker_b1.7_wo_dinov3.ckpt \
  --grid_size 20 \
  --output_dir outputs/vipe3d \
  --benchmark
```

:
- `outputs/vipe3d/<seq>_retracker_vipe3d.npz`:`tracks_xy`,`xyz_world`,`xyz_world_smooth` 
- `outputs/vipe3d/<seq>_keypoints_world.json`: 3D (initial / median)
- `outputs/vipe3d/<seq>_benchmark_metrics.json`:()

## 3) Benchmark()

`--benchmark`  VIPE  `(pose + intrinsics + depth)`  ** 3D **  GT 2D ,
 ReTracker  `err2d_px`  `err3d_m`( 2D  3D ).

