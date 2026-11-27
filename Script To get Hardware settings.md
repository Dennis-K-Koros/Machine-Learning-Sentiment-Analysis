parent:: [[001 Fleeting MOC]]

## How to Do Item #3 Quickly

### 1. Run a One-Command Hardware & Environment Logger

Create a small helper or run a quick script from your repo root (`Machine-Learning-Sentiment-Analysis`) that writes your machine's details into `configs/env_specs.json`:

```bash
python -c "import json, platform, torch, transformers, datasets; from pathlib import Path; Path('configs').mkdir(exist_ok=True); cuda = torch.cuda.is_available(); info = {'seed': 42, 'os': platform.platform(), 'python': platform.python_version(), 'cpu': platform.processor(), 'torch': torch.__version__, 'transformers': transformers.__version__, 'datasets': datasets.__version__, 'cuda_available': cuda, 'cuda_version': torch.version.cuda if cuda else None, 'gpu_name': torch.cuda.get_device_name(0) if cuda else None, 'gpu_vram_gb': round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if cuda else None}; Path('configs/env_specs.json').write_text(json.dumps(info, indent=2)); print(Path('configs/env_specs.json').read_text())"
```

### 2. Commit `configs/env_specs.json` to Git

- Sharing this file in `configs/` means Members B and C don't have to guess what seed or library versions you used.
- When you run your **final controlled benchmark** on the designated GPU machine, run that same snippet on that machine (e.g., saving `configs/benchmark_env_specs.json`) so you have the exact GPU name, VRAM, and CUDA version to cite in your paper.

### 3. Make Sure Every Training Script Calls `set_seed(42)`

Since `set_seed(seed=42)` is already in `src/data_loader.py`, make sure your training scripts (and Members B & C's scripts) call `set_seed(42)` right at the top of `main()` before creating models or DataLoaders.
