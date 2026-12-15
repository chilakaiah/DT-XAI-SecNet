# DT-XAI-SecNet

**A Digital Twin-Integrated Multi-Model Explainable AI Framework for Cyber-Physical Attack Detection and Classification**

Offline Python implementation based on the supplied paper through §4.10 and supplementary tables S1–S8. It trains four classifiers, calibrates their outputs, combines them using validation reliability and sample entropy, and checks uncertain predictions against a fitted state model. It writes recommendations to files and has no control-system interface.

## First run

Extract the ZIP and open a terminal in the folder containing this README. Use a fresh Python 3.11 or 3.12 environment. On Windows use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1` in PowerShell. On Linux or macOS use the first two commands below.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_demo.py
python -m pytest -q
```

For Colab, open **notebooks/DT-XAI-SecNet.ipynb** and upload the ZIP when prompted. For a CPU-only environment you can install a compatible CPU build of PyTorch first. A matching CUDA-enabled installation is detected automatically. Use `--device cpu` to override. The optional requirements-paper.txt targets the older Python 3.10 manuscript environment. The included checks used the environment recorded in docs/tested.txt.

**No benchmark data are bundled.** Without `--data`, all commands use deterministic synthetic data. The four demo profiles exercise the class counts, thresholds, time scales and code paths with seven artificial channels. Their scores have no scientific interpretation. A missing real dataset raises an error. There is no automatic fallback.

## Run experiments

| Goal | Command |
|---|---|
| Four small multi-class runs | `python run_demo.py --dataset all --task multi` |
| CPU demonstration of all seven baselines, ablations, corruption tests, timing and local explanations | `python run_experiments.py --quick --explain 4 --repeats 2` |
| Refit on actual SWaT | `python main.py --dataset swat --data data/raw --task binary` |
| Real multi-class HAI | `python main.py --dataset hai --task multi --data data/raw` |
| Full comparison over ten seeds | `python run_experiments.py --dataset wadi --data data/raw --all-seeds` |
| Validation search | `python main.py --dataset swat --data data/raw --tune` |
| Full explanation study | `python main.py --dataset edge --data data/raw --explain 2000 --repeats 10` |
| Binary transfer study with all source combinations | `python transfer.py --data data/raw` |
| Harmonized process-domain transfer | `python transfer.py --task shared --source swat+wadi --target hai --data data/raw` |
| Short synthetic transfer example | `python transfer.py --quick --source swat --target wadi` |

Read [the data guide](docs/data.md) before using real data. Start with a single dataset and inspect its class counts. Use `--out` to choose an output root. A repeated main run uses a timestamped subdirectory. Give transfer runs distinct output folders when changing settings.

- `run_demo.py` activates `--quick` (three epochs, 16 trees, smaller neural widths and fewer explanation samples). `main.py` defaults to the S5 model sizes, up to 100 epochs, one seed, no tuning. `--epochs N` overrides the limit.
- Select any combination of `--baselines --ablation --robustness --latency` with main.py. The run_experiments.py wrapper selects all four.
- `--reference` uses the S4 temperatures, reliability scores, sharpness and binary thresholds while fitting tree calibrators. Otherwise calibration and fusion parameters are estimated on validation data. `--tune` executes the neural and tree searches. Quick tuning is only a smoke test.
- `--no-xai` disables explanation reports. `--no-plots` skips plotting. By default each window receives TreeSHAP, attention, branch and twin evidence. Add `--alerts` to run the slower fused KernelSHAP and LIME pass for every positive decision. This offline pass is separate from timed prediction. `--explain N` requests a balanced sample, capped by the smaller class. Use even N. Large KernelSHAP and RBF-SVM runs can be expensive. Plan disk space for per-window JSON and separate checkpoints.
- To inspect all available flags run `python main.py --help` or `python transfer.py --help`.

## Read the outputs

For the initial demo open **results/synthetic/swat/binary/42/**. Real inputs go under **benchmark/**. The included **example/** folder contains a previously executed quick suite. The archive excludes generated model binaries. A run creates its own checkpoint.

| File | What to inspect |
|---|---|
| config.json, loss.csv | Data provenance, class counts, fitted scaling, tuning, validation and training |
| metrics.csv, classes.csv | Final and pre-twin scores, individual branches, requested variants, class support |
| predictions.csv, events.csv | Per-window decisions, risk, confidence, branch weights, event delays and misses |
| threats.jsonl, evidence.npz | Explanations, state contributions and temporal weights |
| local.csv, explanations.csv | Optional fused raw-channel attribution, agreement and fidelity |
| audit.json, latency.csv | Paired false-alarm changes, runtime and memory, optional streaming timings |
| figures/ | 600 dpi PNG and vector PDF plots |
| pipeline.joblib | Saved preprocessing, feature extractor, classifiers, calibrators and twin |
| Parent folder | runs.csv, summary.csv and, for repeated comparisons, paired.csv and attention_consistency.csv |

## Score an unlabelled stream

```bash
python predict.py results/synthetic/swat/binary/42/pipeline.joblib stream.csv --out scored
```

Supply one contiguous CSV with ISO timestamp column `time` and the same raw feature names and categorical inputs as training. The demo uses a, b, c, d, e, f and mode. Use only trusted checkpoints created in your own compatible environment. Joblib deserialization can execute arbitrary code.

See [implementation notes](docs/methods.md) for equation mapping, interpretation and reproduction limits. Real-data claims require independently verified labels, mappings and runs.
