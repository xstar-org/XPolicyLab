# OpenWAM

**Contributor:** OpenWAM Contributors | **Paper:** An Open, Modular Exploration Towards Systematic World–Action Model Pretraining | **arXiv:** [2609.07398](https://arxiv.org/abs/2609.07398) | **Original code:** https://github.com/OpenWAM-Official/OpenWAM

`OpenWAM` adapts the OpenWAM world-action model to XPolicyLab/RoboDojo (`arx_x5`, absolute EE control, batched inference). Integration scripts live at this directory level; the vendored upstream implementation lives in `OpenWAM/`. Official OpenWAM does not expose batch inference; the vendored tree adds `generate_batch` for `eval_batch: true`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Create a Python >= 3.10 environment, then install the official PyTorch CUDA wheel before the adapter packages:

```bash
conda create -n openwam python=3.10
conda activate openwam
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128

cd XPolicyLab/policy/OpenWAM
bash install.sh
```

`install.sh` editable-installs XPolicyLab and the vendored `OpenWAM/` package. Cosmos-Predict2.5 extras are not required for the RoboDojo Wan checkpoint.

## Data Processing

OpenWAM consumes native RoboDojo HDF5 (`<dataset_dir>/<task>/<embodiment>/data/episode_*.hdf5`). There is no LeRobot conversion.

```bash
cd XPolicyLab/policy/OpenWAM
bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type>

# Example
export OPENWAM_DATASET_DIR=/path/to/robodojo_data
bash process_data.sh RoboDojo cotrain arx_x5 ee
```

If `OPENWAM_DATASET_DIR` (or `policy/OpenWAM/data/<bench>-<ckpt>-<env>-<action>/`) already exists, the script exits. Otherwise it launches the official interactive downloader `OpenWAM/scripts/download_assets/download_benchmark_data.py` — select RoboDojo.

## Model Assets

Released RoboDojo SFT checkpoints are self-contained (`config.yaml`, `checkpoint_step_*.safetensors`, `normalization_stats.npy`). Download from [Hugging Face OpenWAM](https://huggingface.co/OpenWAM) or with the official helper:

```bash
cd XPolicyLab/policy/OpenWAM/OpenWAM
python scripts/download_assets/download_openwam_checkpoints.py
```

Place or symlink the checkpoint directory where eval can resolve it:

```bash
cd XPolicyLab/policy/OpenWAM
mkdir -p checkpoints
ln -sfn /path/to/New_OpenWAM_RoboDojo_SFT_60k checkpoints/New_OpenWAM_RoboDojo_SFT_60k
```

Training from scratch also needs the Wan video backbone (`python scripts/download_assets/download_video_backbone.py` inside `OpenWAM/`). Fine-tuning a released checkpoint uses `OPENWAM_FINETUNE_CKPT_PATH`.

## Training

```bash
cd XPolicyLab/policy/OpenWAM
export OPENWAM_DATASET_DIR=/path/to/robodojo_data

bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id>

# Example: RoboDojo SFT on GPU 0 (comma-separated gpu_id for multi-GPU)
bash train.sh RoboDojo cotrain arx_x5 ee 0 0
```

This wraps official `OpenWAM/scripts/train.sh` with `dataloader=robodojo`. Checkpoints land in `checkpoints/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>-<seed>/`. Extra Hydra overrides go in `OPENWAM_TRAIN_OVERRIDES`.

## Evaluation

```bash
cd XPolicyLab/policy/OpenWAM
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>

# Example: offline wiring check (no simulator, no checkpoint load)
EVAL_ENV_TYPE=debug OPENWAM_ALLOW_DUMMY_POLICY=true \
  bash eval.sh RoboDojo stack_bowls dummy arx_x5 ee 0 0 0 <policy_conda_env> <eval_env_conda_env>

# Example: evaluate a released checkpoint on stack_bowls
bash eval.sh RoboDojo stack_bowls New_OpenWAM_RoboDojo_SFT_60k arx_x5 ee 0 0 0 \
  <policy_conda_env> <eval_env_conda_env>
```

`EVAL_ENV_TYPE=debug` runs the offline wiring check (no simulator); leave it unset or set `EVAL_ENV_TYPE=sim` for RoboDojo simulation. `ckpt_name` may be the short directory name, the full 5-tuple run directory, or an absolute path. Override with `OPENWAM_CKPT_DIR`. For split-machine deployment via `setup_eval_policy_server.sh` / `setup_eval_env_client.sh`, follow the [Deployment Flow](../../README.md#-deployment-flow).

### WALL variable-history checkpoint

This opt-in path evaluates the WALL-selected OpenWAM checkpoint on dual-arm
`arx_x5` with `action_type=ee`. Use an external OpenWAM checkout containing
[OpenWAM PR #41](https://github.com/xstar-org/OpenWAM/pull/41)
(tested revision `1a78b5e249f55e81f05134856694117ec4ed65ea`); the bundled OpenWAM
copy does not contain the variable-history implementation. Keep the checkpoint's
`config.yaml`, normalization statistics and referenced backbone/tokenizer assets
available on the policy host. Both `model.architecture.fixed_history_prefix` and
`variable_history_prefix` must be true in that checkpoint.

Install WALL in its own environment using its upstream installation instructions:

- Source: [StarrickLiu/wall-x](https://github.com/StarrickLiu/wall-x), commit
  `39fa65b9c9e95b0316db0fc9dbe41211e3a0d4cc`.
- Model: [x-square-robot/wall-oss-1.0-lite-robodojo](https://huggingface.co/x-square-robot/wall-oss-1.0-lite-robodojo),
  revision `9b20e7051e60d9a9cf9da085a93874ea5f55f9e0` (the directory containing `checkpoint/`).
- The verified selector loader requires `flash-attn==2.8.1`; install `msgpack`
  and `msgpack-numpy` in the WALL environment for the private transport.

The adapter starts and owns one WALL subprocess using that environment. It
inherits the policy server's `CUDA_VISIBLE_DEVICES` and runs on its first visible
GPU alongside OpenWAM; reserve enough GPU memory for both models. The two
processes communicate over a private local socket pair, with no additional
network listener. Source/config mismatches, missing frames, worker failures and
timeouts fail the evaluation instead of substituting another sampling strategy.

```bash
cd XPolicyLab/policy/OpenWAM
export OPENWAM_ROOT=/path/to/OpenWAM-with-PR41
export OPENWAM_CKPT_DIR=/path/to/WALL-OpenWAM-60k
export OPENWAM_WALL_HISTORY=true
export OPENWAM_WALL_PYTHON=/path/to/wall-env/bin/python
export OPENWAM_WALL_SOURCE_ROOT=/path/to/pinned-wall-x
export OPENWAM_WALL_MODEL_DIR=/path/to/wall-oss-robodojo

bash eval.sh RoboDojo press_by_number wall60k arx_x5 ee 42 0 1 \
  /path/to/openwam-env /path/to/robodojo-env
```

For split-machine evaluation, update this adapter's `deploy.py` on the simulation
host as well as the policy host. The client sends **every control observation**,
including those between action requests, with stable `env_idx` and consecutive
`openwam_frame_index` starting at zero. Reset at each episode boundary clears both
the WALL bank and the OpenWAM RGB cache for all environments. This protocol
supports the existing synchronized episode batches; an environment must not
start a new episode inside an unreset batch.

The worker imports the **same `CausalWallHistory` used by training**, with 16-step
requests and the native 48-step selector cadence. Each environment keeps its own
bank (up to 22 keyframes). OpenWAM receives all retained keyframes, episode frame
0 and recent offsets `[75, 50, 25, 0]`, deduplicated and ordered, then repeats the
current frame to the next `4n+1` length (5–29 frames). If WALL writes no keyframes,
this remains the trained 5-frame recipe. Do not add the baseline's longer recent
window just for evaluation.

WALL sees the head camera; OpenWAM retains the full multiview RGB composition
using the checkpoint's camera layout. Each selected clip is passed through
OpenWAM's history VAE path. Environments with equal clip lengths are batched
together and actions are returned in the requested environment order. No padding
is added across groups. This can take multiple forwards per action request.

CPU wiring tests (no checkpoints or GPU needed):

```bash
cd XPolicyLab
python -m unittest discover -s tests -p 'test_openwam_wall.py' -v
# Also exercise actual OpenWAM preprocessing and pose conversion, using its env:
TEST_OPENWAM_ROOT=/path/to/OpenWAM-with-PR41 \
  TEST_WALL_ROOT=/path/to/pinned-wall-x \
  python -m unittest discover -s tests -p 'test_openwam_wall.py' -v
```

The optional tests also compare the training adapter with native WALL memory
state after verifying the pinned source. They use real WebSockets, plain/encoded RGB, single/batched clients,
early-finishing environments and episode resets. Neural outputs are fixtures;
CPU checks do not establish real-weight GPU memory fit, latency or task success.
`allow_dummy_policy=true` is rejected when WALL is enabled.

## Configuration

`deploy.yml` keys to check before evaluation: `eval_batch`, `action_type`, `device`, `ckpt_dir`, `openwam_root`, `openwam_deploy_config`, `replan_steps`, `allow_dummy_policy`.

| Variable | Notes |
|---|---|
| `OPENWAM_DATASET_DIR` | Native RoboDojo HDF5 root for `process_data.sh` / `train.sh`. |
| `OPENWAM_CKPT_DIR` | Explicit eval checkpoint directory (`config.yaml` + safetensors). |
| `OPENWAM_ROOT` | Optional OpenWAM source override; defaults to the vendored `OpenWAM/`. |
| `OPENWAM_DEPLOY_CONFIG` | Optional deploy yaml override; defaults to `OpenWAM/configs/deploy.yaml`. |
| `OPENWAM_TRAIN_OVERRIDES` | Extra Hydra overrides forwarded to official `scripts/train.sh`. |
| `OPENWAM_FINETUNE_CKPT_PATH` | Warm-start directory for official `training.finetune_ckpt_path`. |
| `OPENWAM_RESUME_CKPT_PATH` | Resume directory for official `training.resume_ckpt_path`. |
| `OPENWAM_ALLOW_DUMMY_POLICY` | Debug-only: skip checkpoint load and return hold-position chunks. |
| `OPENWAM_WALL_HISTORY` | `wall_history`, defaults to `false`; opt into the trained WALL history path. |
| `OPENWAM_WALL_PYTHON` | `wall_python`: absolute executable path in the separate WALL environment. |
| `OPENWAM_WALL_SOURCE_ROOT` | `wall_source_root`: pinned source tree containing `wall_x/`. |
| `OPENWAM_WALL_MODEL_DIR` | `wall_model_dir`: released model directory containing `checkpoint/`. |
| `OPENWAM_WALL_STARTUP_TIMEOUT_S` | `wall_startup_timeout_s`: selector load timeout, default 180 seconds. |
| `OPENWAM_WALL_REQUEST_TIMEOUT_S` | `wall_request_timeout_s`: per-message timeout, default 120 seconds. |

`eval_batch: true` stacks every running env into one `engine.generate_batch` forward (one per history length with WALL enabled). `model.py` re-forces `dit_cache` / `compile` / `decode_video` off and `inference_mode=sync`. `device: cuda` loads Wan, UMT5-XXL, and ActionDiT on GPU, matching official OpenWAM deploy.
