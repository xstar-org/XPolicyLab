# Ora

**Contributor:** XPolicyLab adapter contributors | **Paper:** [Ora](https://ora-omni.github.io) | **arXiv:** unavailable | **Original code:** [amazon-far/Ora](https://github.com/amazon-far/Ora)

This adapter runs the BF16 policy for RoboDojo simulation with `arx_x5` and `ee`. Each environment keeps a separate Qwen3.5 attention and recurrent cache. The local training recipe learns an action-only LoRA from demonstrations.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Use a Python 3.11 policy environment with a CUDA build of PyTorch suitable for the GPU. The installer checks out the pinned upstream FSQ package in `.upstream/Ora`. The scripts add its parent to PYTHONPATH.

```bash
cd XPolicyLab/policy/Ora
bash install.sh
bash download.sh
```

## Data Processing

Use the official simulation training HDF5 release. The indexer reads measured end-effector poses, grippers, three RGB streams and instructions. It needs neither a LeRobot conversion nor evaluation trajectories. Point the root at a training split only. The optional fifth argument limits the number of episodes in sorted order.

```bash
export ORA_TRAIN_ROOT=/datasets/data/RoboDojo/stack_bowls/arx_x5/data
bash process_data.sh RoboDojo bowls arx_x5 ee 32
```

## Training

Each rank uses one GPU. A sample contains consecutive turns from one episode. Each predicts five FSQ tokens for the next five measured poses, relative to the observation at that turn. Cross-entropy is restricted to the action vocabulary. The vision tower and codec stay frozen.

```bash
export ORA_BASE="$PWD/checkpoints/Ora-BF16"
bash train.sh RoboDojo bowls arx_x5 ee 1 0,1,2,3 --steps 500 --turns 3 --lr 0.0001 --rank 8
```

Multi-GPU training defaults to NCCL. Append `--backend gloo` to use Gloo on a host where NCCL initialization fails.

This writes the adapter and recipe under `checkpoints/RoboDojo-bowls-arx_x5-ee-1/`. Keep the base model available. Set `ORA_BASE` if its location changes.

## Evaluation

```bash
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls Ora-BF16 arx_x5 ee 1 0 1 ora sim
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls Ora-BF16 arx_x5 ee 1 0 1 ora sim
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls bowls arx_x5 ee 1 0 1 ora sim
```

## Configuration

- The base checkpoint directory must include the processor, tokenizer, action_config.json, norm_stats.json, action_tokenizer.pt and model.safetensors from [Ora-BF16](https://huggingface.co/Amazon-FAR/Ora-BF16).
- `device` defaults to cuda:0 inside the selected visible GPU set. `adapter_path` or `ORA_ADAPTER` loads a PEFT adapter on an explicitly selected base. Leave both unset when selecting a trained run by name.
- `context_tokens` defaults to 65,536 per active environment. The adapter starts a fresh segment with the instruction when a complete turn would exceed the limit. Reset clears all streams. Run one server per simulator client. Use a small environment count because cache memory grows with every active turn.
- `eval_batch` enables the active-environment interface. Predictions run serially on independent caches. A client can set `request_timeout_s` to 600 for longer batches.

## Notes

This is greedy direct-action inference using Transformers. It preserves image, proprioception and action history, with no free-form reasoning, speculative decoding or upstream million-token eviction runtime. One chunk runs for five native simulator steps. ARX at 25 Hz differs from YAM at 30 Hz. The mapping aligns base midpoints and tool axes with a 145 mm X5 grasp offset. Camera geometry and gripper mechanics still differ across robots. Evaluate in simulation only.

To verify cached predictions against full replay on CPU, run the following from this directory after installation. It uses the real tokenizer and a small randomly initialized backbone.

```bash
OMP_NUM_THREADS=2 PYTHONPATH="$PWD/../..:$PWD/.upstream/Ora/ora/models/tokenizers" python -m XPolicyLab.policy.Ora.check_cache checkpoints/Ora-BF16
```

## Full fine-tuning and four-GPU evaluation

The action-only LoRA example above is independent of the [full-parameter OpenWAM recipe](https://github.com/xstar-org/OpenWAM/pull/60).
For a BF16 export, use the prepared RoboDojo image and shared suite. Set these absolute paths in the job environment:

- `ORA_ROOT` is the deployment root containing `mf-eval/suite`, including the pinned `tools/tune.py`, GPU mapping helper, Isaac Lab dependencies, graphics assets and simulation client.
- `ORA_WEIGHTS` is a complete Ora model directory with model.safetensors and tokenizer assets. Set `ORA_NAME` to the checkpoint label.
- `ORA_DEPS` contains the policy environment's `compat` and `deps` directories. The XPolicyLab checkout must be next to the matching env_cfg.
- For memory only, `MEMROOT` points to the prepared training-layout pack with `private/runtime/RoboDojo` and `inputs/memory-layout-repro`. This copy must enable all 100 layouts per task and the conveyor velocity fix. The pack is not distributed in this repository.

Run one command per four-GPU job from the repository root. Use an unused absolute `ORA_OUTPUT` if the scheduler does not supply SLURM_JOB_ID.

```bash
bash policy/Ora/robodojo/run.sh standard
bash policy/Ora/robodojo/run.sh memory
```

GPU 0 serves six local sockets. Each of three simulation GPUs hosts two workers with five environments each. KV pages and recurrent state are keyed by worker and environment. The standard plan requests 2,100 episodes at seed 1. The memory plan requests 600 reconstructed training layouts at seed 1515. Compare only shared, scored layout IDs. PARTIAL is cumulative per task and attempt. DONE replaces that count. REPORT is the final aggregate. Do not sum successive PARTIAL lines.

### Pinned opening and replay

For checkpoints evaluated with a zero-turn KV tail, pass `pin_opening=True` and
`context_tokens=105000`. Finish each chunk including its delimiter before
eviction. Only the first turn stays in attention KV. Recurrent state and rotary
positions advance across turns. The default keeps the original context mode.
Use one client per server. The native deploy loop records predicted end-effector
poses and gripper targets at each observed frame when the environment exposes
`record_forward`. The table contains predictions, including any unused suffix.

### Ora replay

When the evaluator exposes `record_forward`, the Ora client requests decoder metadata with the action batch. Use matching Ora client and server revisions. Plain action requests keep their original response. Each observation gets a static HTML fragment and structured data, including the task instruction, per-camera token counts, quantized state, local FSQ IDs, decoded displacement in mm from the measured anchor, model gripper targets before the robot convention conversion, and absolute commands. Cache length and rotary position are sampled after the turn. Latency covers one environment’s preprocessing, inference and decoding on the server, excluding network and scheduling.

For a portable interactive review, run from this directory with the recording's actual FPS and cameras in head, left wrist, right wrist order.

```sh
python replay.py episode_0000000.trace.json episode_0000000_cam_{head,left_wrist,right_wrist}_success.mp4 --fps 25 --output review.html
```

The HTML embeds the recordings. Share it only with users authorized to see the source data. A single mosaic MP4 is also supported. Reference captures with `turns_meta` and a transcript use `--stride 1` for evaluation and `--stride 5` for the training sample. The training view shows distances to ground truth when available. Action-only recordings cannot recover original token IDs.

### RoboDojo deployment

The `robodojo` section in [deploy.yml](deploy.yml) declares GPU requirements and sample parameters. Supply an explicit checkpoint path. The example enables pinned opening context.
