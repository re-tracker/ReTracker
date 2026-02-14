# Demo dependency profiles

These requirement files let you install dependencies **on demand**.

## Profiles

- `common.txt`: most runnable demos
  - tracking / streaming / interactive_streaming / multiview / pair_matching
- `eval.txt`: evaluation CLI (`retracker.evaluation.cli`)
- `train.txt`: training (`retracker train` / Lightning)
- `interactive_ui.txt`: optional UI add-ons (e.g. Gradio-based tools)
- `vipe3d.txt`: VIPE 3D pipeline extras (OpenEXR)

## Usage

```bash
# Most demos
python -m pip install -r requirements/demos/common.txt

# Add evaluation
python -m pip install -r requirements/demos/eval.txt

# Add training
python -m pip install -r requirements/demos/train.txt

# Add VIPE 3D extras
python -m pip install -r requirements/demos/vipe3d.txt
```

## Notes

- Install PyTorch separately first (CPU/CUDA), then install these profiles.
- SAMv2 integration remains optional and uses its own setup scripts under
  `third_party/extensions/samv2/`.
