# LLM Rule World Model

This repository contains several related physics-aware world-model experiments.
The current active branch of work is the **official SlotFormer architecture +
GT semantic injection** experiment on **CLEVRER**. Older code for VLM/LLM
attribute-rule extraction and a lightweight custom SlotWorldModel is kept for
comparison, but the active SlotFormer path does not need VLM extraction.

## What Is In This Repo

| Area | Main files | Purpose |
| --- | --- | --- |
| VLM/LLM world model | `main_rollout.py`, `modules/m1_*` through `modules/m6_*` | Original rollout pipeline: VLM attributes, rule extraction, scene graph evolution, generation. |
| Lightweight SlotWorldModel | `modules/slot_world_model/`, `scripts/train_slot_world_model.py`, `scripts/test_slot_world_small.py` | Custom semantic slot dynamics prototype. |
| Official SlotFormer adaptation | `external/slotformer/source/`, `external/nerv/`, `scripts/submit_semantic_slotformer_clevrer*.sh` | Current experiment: official SlotFormer/SAVi code with GT attribute/rule injection. |
| Dataset preprocessors | `scripts/preprocess_clevrer.py`, `scripts/preprocess_cophy.py`, `scripts/preprocess_sokoban.py` | Convert raw datasets into this repo's unified sample format for older pipelines. |
| Small metadata | `data/schemas/`, `data/rule_templates/`, `prompts/`, `configs/` | Schemas, templates, prompts, and model config. |

Large data, checkpoints, generated outputs, logs, virtual environments, and
downloaded pretrained weights are intentionally **not** versioned.

## Repository Layout

```text
llm-rule-world-model/
  configs/                         # VLM/LLM config for original pipeline
  data/
    schemas/                       # committed small schemas
    rule_templates/                # committed small rule templates
    raw_clevrer/                   # NOT committed: CLEVRER videos/annotations/slots
    processed/                     # NOT committed: extracted frames/sample JSON
  evaluation/                      # metric and visualization utilities
  external/
    nerv/                          # patched local copy of Wuziyi616/nerv
    slotformer/
      README.md                    # notes for local pretrained bundle
      pretrained/                  # NOT committed: downloaded SlotFormer weights
      source/                      # patched local copy of pairlab/SlotFormer
  modules/                         # original and lightweight model modules
  outputs/                         # NOT committed: runs, caches, generated artifacts
  checkpoints/                     # NOT committed: model checkpoints
  scripts/                         # preprocessing, training, Slurm jobs
  README.md
  requirements.txt
```

## Environment Setup

The project has two dependency groups:

1. Base project dependencies from `requirements.txt`.
2. Local editable copies of official SlotFormer and `nerv`.

Recommended setup on the cluster:

```bash
cd /mnt/rds/VipinRDS/VipinRDS/users/yxs1432/llm-rule-world-model
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e external/nerv
pip install -e external/slotformer/source
```

The local `external/nerv` copy is patched for newer `torchmetrics`/DDP
compatibility. The local `external/slotformer/source` copy is patched to add
`SemanticSlotFormer`, GT semantic loading, held-out validation, and safer DDP
startup.

## Data Policy

Do not commit these directories or files:

- `data/raw*/`
- `data/processed/`
- `external/slotformer/pretrained/`
- `checkpoints/`
- `outputs/`
- `venv/`
- `*.pth`, `*.pt`, `*.pkl`, `*.mp4`, `*.png`, `*.log`

Only code, configs, schemas, prompts, and README-style documentation should go
to Git. If another agent needs to reproduce a run, they should download data and
weights again using the instructions below.

## Experiment Versions And Data Flow

### Version A: Original VLM/LLM Rollout Pipeline

Use this path when testing the original design with VLM attributes, rule
extraction, scene graphs, and ControlNet/SVD generation.

Relevant code:

- `main_rollout.py`
- `configs/model_config.yaml`
- `modules/m1_attribute_estimator.py`
- `modules/m2_rule_extractor.py`
- `modules/m3_scene_graph_extractor.py`
- `modules/m4_event_detector.py`
- `modules/m5_llm_evolver.py`
- `modules/m6_controlnet_generator.py`

Data flow:

1. Prepare a video or directory of frames.
2. Configure VLM/LLM backends in `configs/model_config.yaml`.
3. Run:

```bash
python main_rollout.py \
  --config configs/model_config.yaml \
  --video_dir /path/to/frames \
  --num_steps 20 \
  --re_anchor_k 5 \
  --save_dir outputs/my_run
```

API keys are read from environment variables such as `VLM_API_KEY` and
`LLM_API_KEY`; never write actual keys into config files.

### Version B: Lightweight SlotWorldModel Prototype

Use this path for the custom slot dynamics prototype under
`modules/slot_world_model/`.

Relevant code:

- `modules/slot_world_model/`
- `scripts/train_slot_world_model.py`
- `scripts/test_slot_world_small.py`
- `scripts/submit_slot_world_small.sh`
- `scripts/submit_slot_world_small_debug.sh`
- `scripts/submit_slot_world_overfit.sh`

Data flow:

1. Preprocess a dataset into frames plus JSON bundles. For CoPhy:

```bash
python scripts/preprocess_cophy.py \
  --raw_root /path/to/cophy \
  --output_root data/processed/cophy \
  --scenarios ballsCF collisionCF \
  --sample_every 1
```

2. Cache rule text embeddings when needed:

```bash
python scripts/cache_rule_text_embeddings.py
```

3. Run a dry run or small Slurm job:

```bash
python scripts/train_slot_world_model.py --dry-run
sbatch scripts/submit_slot_world_small.sh
```

This version may use CoPhy/CLEVRER-style processed frames plus attribute, rule,
and scene-graph JSON bundles. It is not the current official SlotFormer path.

### Version C: Official SlotFormer + GT Semantics On CLEVRER

This is the current active experiment. It uses the official `pairlab/SlotFormer`
architecture and injects **GT attributes/rules from CLEVRER annotations**:

- Attributes: color, material, shape. They are aligned to slots by Hungarian
  matching inside `SemanticSlotFormer`.
- Rules: global rule vectors parsed from annotations and injected with
  zero-initialized residual rule adapters in the SlotFormer rollouter.

This version does **not** need VLM-based attribute/rule extraction. It only needs
CLEVRER raw data, official SlotFormer pretrained weights, and extracted SAVi
slots.

Relevant code:

- `external/slotformer/source/slotformer/video_prediction/models/semantic_slotformer.py`
- `external/slotformer/source/slotformer/base_slots/datasets/clevrer.py`
- `external/slotformer/source/slotformer/video_prediction/configs/semantic_slotformer_clevrer_params.py`
- `external/slotformer/source/slotformer/base_slots/configs/stosavi_clevrer_local_params.py`
- `scripts/init_semantic_slotformer_ckpt.py`
- `scripts/submit_slotformer_clevrer_extract_slots.sh`
- `scripts/submit_semantic_slotformer_clevrer_smoke.sh`
- `scripts/submit_semantic_slotformer_clevrer.sh`

Expected local data layout:

```text
data/raw_clevrer/
  videos/
    train/
      video_00000-01000/
      ...
  annotations/
    train/
      annotation_00000-01000/
      ...
  clevrer_slots.pkl                # generated by SAVi slot extraction
```

Download CLEVRER from the official CLEVRER distribution and place videos and
annotations under `data/raw_clevrer/` following the layout above.

Download the official SlotFormer pretrained bundle from the Google Drive folder
linked by `pairlab/SlotFormer`, unzip it locally, and place it here:

```text
external/slotformer/pretrained/
  stosavi_clevrer_params/model_12.pth
  slotformer_clevrer_params/model_80.pth
  ...
```

Then extract SAVi slots:

```bash
sbatch scripts/submit_slotformer_clevrer_extract_slots.sh
```

This writes:

```text
data/raw_clevrer/clevrer_slots.pkl
```

Initialize semantic SlotFormer from the official SlotFormer checkpoint if the
init checkpoint does not already exist:

```bash
python scripts/init_semantic_slotformer_ckpt.py \
  --source-root external/slotformer/source \
  --params external/slotformer/source/slotformer/video_prediction/configs/semantic_slotformer_clevrer_params.py \
  --pretrained external/slotformer/pretrained/slotformer_clevrer_params/model_80.pth \
  --out checkpoints/slotformer/semantic_slotformer_clevrer_init.pth
```

Run a 2-GPU DDP smoke test first:

```bash
sbatch scripts/submit_semantic_slotformer_clevrer_smoke.sh
```

If the smoke test prints `[smoke] success`, submit the real training job:

```bash
sbatch scripts/submit_semantic_slotformer_clevrer.sh
```

The current config reserves CLEVRER video IDs `9000..9999` as held-out
validation:

```python
train_video_id_range = (0, 9000)
val_video_id_range = (9000, 10000)
```

Training logs print periodic train losses and held-out validation metrics.
Checkpoint output goes to `outputs/slotformer_checkpoints/` and should not be
committed.

## Dataset Preprocessing Scripts

### CLEVRER Unified Format

For older non-SlotFormer experiments, `scripts/preprocess_clevrer.py` converts
raw CLEVRER videos and annotations into extracted frames plus `sample.json`:

```bash
python scripts/preprocess_clevrer.py \
  --raw_root data/raw_clevrer \
  --output_root data/processed/clevrer \
  --split train \
  --sample_every 5
```

The official SlotFormer experiment does not use this processed format; it reads
`data/raw_clevrer` and `clevrer_slots.pkl` through SlotFormer's dataset code.

### CoPhy

```bash
python scripts/preprocess_cophy.py \
  --raw_root /path/to/cophy \
  --output_root data/processed/cophy \
  --scenarios ballsCF collisionCF \
  --sample_every 1
```

### Sokoban / Boxoban

```bash
python scripts/preprocess_sokoban.py \
  --boxoban_root data/raw/boxoban/boxoban-levels/medium \
  --output_dir data/processed/sokoban \
  --split train \
  --max_levels 500 \
  --max_steps 120
```

## Slurm Notes

The SlotFormer DDP scripts intentionally isolate runtime caches to node-local
temporary directories:

- `MPLCONFIGDIR`
- `XDG_CACHE_HOME`
- `WANDB_DIR`
- `TORCH_HOME`

They also set `PYTHONDONTWRITEBYTECODE=1` to avoid `.pyc` writes on the shared
filesystem. The current scripts exclude `aisct01` because a previous DDP launch
entered uninterruptible I/O wait on that node before reaching user code. Remove
that exclusion only if the node issue is resolved.

## Quick Status Checklist For Future Agents

1. Confirm `data/raw_clevrer/clevrer_slots.pkl` exists before training
   SemanticSlotFormer.
2. Confirm `external/slotformer/pretrained/slotformer_clevrer_params/model_80.pth`
   and `external/slotformer/pretrained/stosavi_clevrer_params/model_12.pth`
   exist locally.
3. Run `scripts/submit_semantic_slotformer_clevrer_smoke.sh` before a long DDP
   run.
4. Do not push data, checkpoints, logs, virtualenvs, or pretrained weights to
   GitHub.
