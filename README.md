# priml✴️

[![PyPI version](https://img.shields.io/pypi/v/priml.svg)](https://pypi.org/project/priml/)
[![CI](https://github.com/rekursiv-ai/priml/actions/workflows/package-validation.yml/badge.svg?branch=main)](https://github.com/rekursiv-ai/priml/actions/workflows/package-validation.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Discord](https://img.shields.io/discord/1530237005311639592?logo=discord&logoColor=white&label=Discord&color=5865F2)](https://discord.gg/2GZFPPvCqn)

ML building blocks for training experiments.

## Quick Start

```bash
uv add priml
```

See [Install](#install) for additional details.

## What's inside

- **model** -- composable model definitions and building blocks.
- **optimizers** -- optimizer implementations for training.
- **loss** -- loss functions.
- **metrics** -- evaluation metrics.
- **math** -- numerical and math utilities.
- **train** -- the training loop and experiment scaffolding.
- **data** -- the data pipeline and dataset utilities.
- **inference** -- inference helpers.

Modules and metrics pass open keyword arguments down the tree; see
[the keyword bus](docs/kwargs_bus.md) for the rule and why it is sound.

### Training Loops

```python
from priml.baselines.nanochat import experiments as nanochat

nanochat.exp000().pprint(indent=3)
```

```
NanoChatLoop.Config(
      study_name='nanochat',
      experiment_name='exp000',
      working_dir=PosixPath('/opt/scratch/runs/nanochat/exp000'),
      step=NanoChatTrainStep.Config(
      │  model=NanoChatLM.Config(
      │  │  block=[
      │  │  │  TransformerBlock.Config(
      │  │  │     channels_in=512,
      │  │  │     channels_out=512,
      │  │  │     attn=ValueGatedAttention.Config(
      │  │  │        channels_in=512,
      │  │  │        channels_out=512,
      │  │  │        num_heads=4,
      │  │  │        norm_qk=RMSNorm.Config(
      │  │  │           channels_in=128,
      │  │  │           channels_out=128,
      │  │  │           eps=1.1920928955078125e-07
      │  │  │        ),
      │  │  │        kernel=Flash4Attention.Config(),
      │  │  │        window=1_024,
      │  │  │        max_seq_len=2_048,
      │  │  │        gated=False,
      │  │  │        depth_index=((0, 8),)
      │  │  │     ),
      │  │  │     ffn=SwiGLUReluSquared.Config(
      │  │  │        channels_in=512,
      │  │  │        channels_out=512,
      │  │  │        channels_hidden=2_048,
      │  │  │        expansion=4.0,
      │  │  │        round_to=1,
      │  │  │        depth_index=((0, 8),),
      │  │  │        shard='colwise'
      │  │  │     ),
      │  │  │     norm1=RMSNorm.Config(
      │  │  │        channels_in=512,
      │  │  │        channels_out=512,
      │  │  │        eps=1.1920928955078125e-07
      │  │  │     ),
      │  │  │     norm2=RMSNorm.Config(
      │  │  │        channels_in=512,
      │  │  │        channels_out=512,
      │  │  │        eps=1.1920928955078125e-07
      │  │  │     ),
      │  │  │     depth_index=((0, 8),)
      │  │  │  ),
        ...
      │  │  │  TransformerBlock.Config(
      │  │  │     channels_in=512,
      │  │  │     channels_out=512,
      │  │  │     attn=ValueGatedAttention.Config(
      │  │  │        channels_in=512,
      │  │  │        channels_out=512,
      │  │  │        num_heads=4,
      │  │  │        norm_qk=RMSNorm.Config(
      │  │  │           channels_in=128,
      │  │  │           channels_out=128,
      │  │  │           eps=1.1920928955078125e-07
      │  │  │        ),
      │  │  │        kernel=Flash4Attention.Config(),
      │  │  │        window=2_048,
      │  │  │        max_seq_len=2_048,
      │  │  │        depth_index=((7, 8),)
      │  │  │     ),
      │  │  │     ffn=SwiGLUReluSquared.Config(
      │  │  │        channels_in=512,
      │  │  │        channels_out=512,
      │  │  │        channels_hidden=2_048,
      │  │  │        expansion=4.0,
      │  │  │        round_to=1,
      │  │  │        depth_index=((7, 8),),
      │  │  │        shard='colwise'
      │  │  │     ),
      │  │  │     norm1=RMSNorm.Config(
      │  │  │        channels_in=512,
      │  │  │        channels_out=512,
      │  │  │        eps=1.1920928955078125e-07
      │  │  │     ),
      │  │  │     norm2=RMSNorm.Config(
      │  │  │        channels_in=512,
      │  │  │        channels_out=512,
      │  │  │        eps=1.1920928955078125e-07
      │  │  │     ),
      │  │  │     depth_index=((7, 8),)
      │  │  │  )
      │  │  ],
      │  │  value_embedding_stride=2,
      │  │  embedding=NarrowEmbedding.Config(
      │  │     channels_in=8_192,
      │  │     channels_out=512,
      │  │     dtype=torch.bfloat16,
      │  │     inner=Embedding.Config(
      │  │        channels_in=8_192,
      │  │        channels_out=512,
      │  │        init_weight=functools.partial(<function priml.model.init.normal at 0xdefacedeface>, std=1.0)
      │  │     )
      │  │  ),
      │  │  norm=RMSNorm.Config(
      │  │     channels_in=512,
      │  │     channels_out=512,
      │  │     eps=None
      │  │  ),
      │  │  lm_head=SoftCap.Config(
      │  │     channels_in=512,
      │  │     channels_out=8_192,
      │  │     inner=Linear.Config(
      │  │        channels_in=512,
      │  │        channels_out=8_192,
      │  │        init_weight=functools.partial(<function priml.model.init.normal at 0xdefacedeface>, std=0.001)
      │  │     )
      │  │  ),
      │  │  rope=RoPE.Config(
      │  │     channels_head=128,
      │  │     frequencies=HuggingFaceFrequencies.Config(base=10000.0),
      │  │     dtype=torch.bfloat16
      │  │  ),
      │  │  mix=ResidualMix.Config(
      │  │     num_layers=8,
      │  │     channels_in=512
      │  │  )
      │  ),
      │  optimizer=CompositeOptimizer.Config(
      │     optimizers=[
      │        PartialConfig(<class 'functools.partial'>, <class 'priml.optimizers.fused_adamw.FusedAdamW'>, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0, compile=True, lr=0.004898979485566357),
      │        PartialConfig(<class 'functools.partial'>, <class 'priml.optimizers.fused_adamw.FusedAdamW'>, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0, compile=True, lr=0.7348469228349535),
      │        PartialConfig(<class 'functools.partial'>, <class 'priml.optimizers.fused_adamw.FusedAdamW'>, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0, compile=True, lr=0.7348469228349535),
      │        PartialConfig(<class 'functools.partial'>, <class 'priml.optimizers.fused_adamw.FusedAdamW'>, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0, compile=True, lr=0.005),
      │        PartialConfig(<class 'functools.partial'>, <class 'priml.optimizers.fused_adamw.FusedAdamW'>, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0, compile=True, lr=0.5),
      │        NorMuon.Config()
      │     ],
      │     select=[
      │        matching('lm_head'),
      │        excluding(matching('embed'), 'value_embeds'),
      │        matching('value_embeds'),
      │        matching('mix.running'),
      │        matching('mix.original'),
      │        excluding(NorMuon.eligible_tensor, 'embed', 'lm_head')
      │     ],
      │     drop_empty=True
      │  ),
      │  loss=TokenCrossEntropy.Config(ignore_index=-1),
      │  lr_schedule=PartialConfig(<class 'functools.partial'>, <function priml.math.schedules.constant at 0xdefacedeface>),
      │  parallelism=NoParallel.Config(device='cuda'),
      │  model_quantization=NoModelQuantization.Config(),
      │  activation_memoization=DefaultActivationStorage.Config(),
      │  compile=PartialConfig(<class 'functools.partial'>, <function torch.compile at 0xdefacedeface>),
      │  ema=NoEMA.Config(),
      │  schedule=PartialConfig(<class 'functools.partial'>, <function priml.math.schedules.trapezoidal at 0xdefacedeface>, flat=0.5),
      │  adam_lr_tuned_at_channels=512
      ),
      dataset=NanoChatData.Config(
         base_dir='/opt/scratch',
         working_dir=PosixPath('/opt/scratch/datasets/nanochat'),
         tokenizer_dir=PosixPath('/opt/scratch/datasets/nanochat/tokenizer'),
         device='cuda',
         vocab_size=8_192
      ),
      metrics_train={},
      metrics_eval={'val': BitsPerByte.Config()},
      checkpointer=Checkpointer.Config(
         base_dir=PosixPath('/opt/scratch/runs/nanochat/exp000'),
         working_dir=PosixPath('/opt/scratch/runs/nanochat/exp000/checkpoints'),
         storer=SyncLocalStateDictStorer.Config(),
         resume=False
      ),
      phase_timer=PhaseTimer.Config(
         base_dir=PosixPath('/opt/scratch/runs/nanochat/exp000'),
         working_dir=PosixPath('/opt/scratch/runs/nanochat/exp000/profiling')
      ),
      tracker=TrackerList.Config(
         trackers={  'metrics': FileTracker.Config(
               base_dir=PosixPath('/opt/scratch/runs/nanochat/exp000'),
               working_dir=PosixPath('/opt/scratch/runs/nanochat/exp000/metrics.json')
            ),
            'wandb': AsyncTracker.Config(
               tracker=WandbTracker.Config(
                  project='nanochat',
                  base_dir=PosixPath('/opt/scratch/runs/nanochat/exp000'),
                  working_dir=PosixPath('/opt/scratch/runs/nanochat/exp000/wandb'),
                  ingestion=WandbIngestion(),
                  metric_step_metrics={},
                  run_config={}
               )
            )},
         base_dir=PosixPath('/opt/scratch/runs/nanochat/exp000'),
         working_dir=PosixPath('/opt/scratch/runs/nanochat/exp000')
      ),
      max_time=300.0,
      max_time_kind='train',
      num_steps_eval=-1,
      num_steps_log=1,
      early_train_log_steps=0,
      eval_every_epoch=False,
      seed=42,
      runtime=SingleProcess.Config(
         device='cuda',
         float32_matmul_precision='high'
      )
   )
```


### Computational Cost

Priml counts where compute is spent by tracing the model: `cost` builds it on
fake tensors, runs one forward and one backward, and counts what torch
dispatches, so no cost is written by hand.

The same trace checks device placement. Host inputs are faked on `cpu:1`, so
a forward or backward that makes a tensor on the host instead of its input's
device raises `MixedDeviceError`, naming the model line. A test that calls
`cost` needs no separate placement check for the forward it traces.

For example,

```python
from priml import cost as theoretical
from priml.baselines.cifar10 import experiments as cifar10

model = cifar10.exp000().finalize().step.model
theoretical.cost(model, torch.zeros(64, 3, 32, 32), dtype=torch.bfloat16)

theoretical.peak()["rtx5090", torch.bfloat16]
theoretical.peak()["h100", torch.bfloat16]
```

prints,

```
Cost(params=2776906, params_active=2776906, bytes_state=0)
                     flops  bytes  bytes bytes intensity
                      bf16   bf16    f32 int64      bf16
primal  matmul      53.91G   157M      -     -     343.5
primal  elementwise 81.79M 356.5M  29.7K   208    0.2294
primal  reduction   1.049M  2.13M      -     -    0.4923
primal  copy             -  5.94M 11.88M     -         -
adjoint matmul      107.6G 240.1M      -     -     448.1
adjoint elementwise 85.98M 513.8M 37.12K     -    0.1673
adjoint reduction      640   1.3K      -     -    0.4923
adjoint copy             - 5.546M 11.09M     -         -
total               161.7G 1.281G 23.04M   208     126.2


                flops  bytes intensity capacity
matmul         209.5T 1.792T     116.9   34.36G
elementwise    104.8T 1.792T     58.48   34.36G
reduction      104.8T 1.792T     58.48   34.36G
selection      104.8T 1.792T     58.48   34.36G
sort           104.8T 1.792T     58.48   34.36G
copy           104.8T 1.792T     58.48   34.36G
all_reduce          -    64G         -   34.36G
all_gather          -    64G         -   34.36G
reduce_scatter      -    64G         -   34.36G


               flops bytes intensity capacity
matmul          989T 3.35T     295.2    85.9G
elementwise      67T 3.35T        20    85.9G
reduction        67T 3.35T        20    85.9G
selection        67T 3.35T        20    85.9G
sort             67T 3.35T        20    85.9G
copy             67T 3.35T        20    85.9G
all_reduce         -  450G         -    85.9G
all_gather         -  450G         -    85.9G
reduce_scatter     -  450G         -    85.9G
```

`capacity` is the device's memory in bytes. A collective's `bytes` is its
one-way link bandwidth to peers: NVLink on SXM parts, PCIe on the rest.

The H100's BF16 matmul roofline knee is `295.2` FLOPs/byte. The ResNet's
forward matmul intensity is about 16% above this knee
(`343.5 / 295.2 - 1 = 0.1636`). The knee is the crossover from memory-bound
to compute-bound operation.

Given `dynamic`, `cost` returns a formula in the named input sizes instead:
one symbolic trace, then each call is plain integer arithmetic.

```python
formula = theoretical.cost(
    model, torch.zeros(64, 3, 32, 32), dtype=torch.bfloat16, dynamic={"batch": (0, 0)}
)
formula(batch=256)
```

Without a duration, `utilization` returns intensity divided by the device's
roofline knee for each cell. With `duration_sec`, it returns achieved FLOP/s
divided by `min(peak FLOP/s, intensity * peak bytes/s)`. For a compute-bound
matmul cell this equals MFU; for a memory-bound cell the denominator is lower
than peak compute. The `device` argument accepts a name such as `"h100"`
or a single-device report such as `theoretical.peak()["h100"]`.

```python
theoretical.utilization(
    theoretical.cost(model, torch.zeros(64, 3, 32, 32), dtype=torch.bfloat16),
    device="h100",
)
```

prints,

```
                        bf16
primal  matmul         1.163
primal  elementwise  0.01147
primal  reduction    0.02462
adjoint matmul         1.518
adjoint elementwise 0.008367
adjoint reduction    0.02462
total                   2.75
```

The displayed utilization `total` sums per-cell ratios; it is not a
whole-model utilization and should not be interpreted as one.

These bytes are the operands of the ops torch dispatches. They are not
measured HBM traffic: fusion and cache reuse can change physical memory
transfers. The roofline comparisons above use that traffic model; they do not
establish achieved hardware utilization.

Three opt-in arguments cost a whole training step, so `cost` can decide
placement. Plain `cost(model, x)` is unchanged.

- `optimizer` takes a train step's optimizer slot and counts one step of it
  in phase `step`, after a warm-up step that allocates its state.
- `memory=True` records the bytes live at the step's peak, by what holds them,
  through torch's `MemTracker` on the same fake run.
- `parallelism` and `mesh` add the collectives a strategy implies per step
  and turn the memory into one rank's.

```python
experiment = cifar10.exp000().finalize()
adamw = experiment.step.optimizer
step = theoretical.cost(
    model,
    torch.zeros(64, 3, 32, 32),
    dtype=torch.bfloat16,
    optimizer=adamw,
    memory=True,
)
step
```

prints,

```
Cost(params=2776906, params_active=2776906, bytes_state=0)
                     flops  flops  bytes  bytes bytes intensity intensity
                      bf16    f32   bf16    f32 int64      bf16       f32
primal  matmul      53.91G      -   157M      -     -     343.5         -
primal  elementwise 81.79M      - 356.5M  29.7K   208    0.2294         -
primal  reduction   1.049M      -  2.13M      -     -    0.4923         -
primal  copy             -      -  5.94M 11.88M     -         -         -
adjoint matmul      107.6G      - 240.1M      -     -     448.1         -
adjoint elementwise 85.98M      - 513.8M 37.12K     -    0.1673         -
adjoint reduction      640      -   1.3K      -     -    0.4923         -
adjoint copy             -      - 5.546M 11.09M     -         -         -
step    elementwise      - 22.22M      - 233.3M     -         -   0.09524
total               161.7G 22.22M 1.281G 256.3M   208     126.2   0.08668
           memory
parameter  11.11M
buffer     14.95K
gradient   10.28K
optimizer  22.22M
activation 140.2M
input      786.4K
temporary  4.194M
total      178.5M
```

The AdamW step is float32 elementwise work: 8 FLOPs per parameter. Only
10.28K of gradient is live at the peak, so it falls early in the backward,
while the activations are still held; `input` is the batch.

`occupancy` divides that peak by each device's capacity: below one, it fits.

```python
theoretical.occupancy(step)
```

prints,

```
              memory capacity occupancy
a100          178.5M    85.9G  0.002078
a100-40g      178.5M   42.95G  0.004156
a100-80g-pcie 178.5M    85.9G  0.002078
b200          178.5M   193.3G 0.0009235
h100          178.5M    85.9G  0.002078
h100-pcie     178.5M    85.9G  0.002078
h200          178.5M   151.4G  0.001179
rtx5050       178.5M    8.59G   0.02078
rtx5070       178.5M   12.88G   0.01385
rtx5090       178.5M   34.36G  0.005195
rtxpro6000    178.5M   103.1G  0.001732
```

A strategy's class prices its own placement: `collectives` gives the bytes
each rank sends per step, `rank_memory` one rank's peak, and `shards` how many
ranks split each parameter, so each rank steps only its shard. Bytes follow
the ring bound, `2 (n - 1) / n` of the array for an all-reduce and
`(n - 1) / n` for an all-gather or reduce-scatter. `duration` divides each
cell by its ceiling: FLOPs by compute, bytes by HBM, collective bytes by the
peer link. It omits each collective's per-step latency, which dominates
only small messages. Here FSDP over 8 GPUs, one rank's batch of 64:

```python
from priml.train.parallelism import FullySharded

sharded = theoretical.cost(
    model,
    torch.zeros(64, 3, 32, 32),
    dtype=torch.bfloat16,
    optimizer=adamw,
    memory=True,
    parallelism=FullySharded.Config(),
    mesh={"dp": 8},
)
sharded
theoretical.duration(sharded, device="h100")
```

prints,

```
Cost(params=2776906, params_active=2776906, bytes_state=0)
                        flops  flops  bytes  bytes bytes intensity intensity
                         bf16    f32   bf16    f32 int64      bf16       f32
primal  matmul         53.91G      -   157M      -     -     343.5         -
primal  elementwise    81.79M      - 356.5M  29.7K   208    0.2294         -
primal  reduction      1.049M      -  2.13M      -     -    0.4923         -
primal  copy                -      -  5.94M 11.88M     -         -         -
primal  all_gather          -      -      - 9.719M     -         -         -
adjoint matmul         107.6G      - 240.1M      -     -     448.1         -
adjoint elementwise    85.98M      - 513.8M 37.12K     -    0.1673         -
adjoint reduction         640      -   1.3K      -     -    0.4923         -
adjoint copy                -      - 5.546M 11.09M     -         -         -
adjoint all_gather          -      -      - 9.719M     -         -         -
adjoint reduce_scatter      -      -      - 9.719M     -         -         -
step    elementwise         - 2.777M      - 29.16M     -         -   0.09524
total                  161.7G 2.777M 1.281G 81.35M   208     126.2   0.03413
           memory
parameter   12.5M
buffer     14.95K
gradient   11.11M
optimizer  2.777M
activation 140.2M
input      786.4K
temporary  4.194M
total      171.5M


                            bf16       f32     int64
primal  matmul         5.451e-05         -         -
primal  elementwise    0.0001064 8.864e-09 6.209e-11
primal  reduction      6.358e-07         -         -
primal  copy           1.773e-06 3.546e-06         -
primal  all_gather             -  2.16e-05         -
adjoint matmul         0.0001088         -         -
adjoint elementwise    0.0001534 1.108e-08         -
adjoint reduction      3.881e-10         -         -
adjoint copy           1.656e-06 3.311e-06         -
adjoint all_gather             -  2.16e-05         -
adjoint reduce_scatter         -  2.16e-05         -
step    elementwise            - 8.704e-06         -
total                  0.0004272 8.038e-05 6.209e-11
```

The model is one FSDP unit, so each rank gathers it whole: 12.5M parameter
bytes is an eighth of 11.11M plus all of it. The AdamW moments and step
divide by 8. Each collective moves `7/8` of the 11.11M float32 parameters.

`DataParallel`, `FullySharded`, `HybridSharded` and `RecursiveSharded` are
priced; `TensorParallel` and `ManualDataParallel` are not, and `cost` refuses
them. `duration`'s `total` sums bounds; overlap decides the step time.


## Install

```bash
uv add priml
```

If you're missing `uv`,
- Mac
  ```bash
  brew install uv
  ```
- Linux
  ```bash
  sudo apt install -y curl
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

Or with pip,
```bash
python -m pip install priml
```

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for local validation and the public
contribution flow.

## See also

Sibling projects in the [rekursiv-ai](https://github.com/rekursiv-ai) family:

- [sagent](https://github.com/rekursiv-ai/sagent) — The self-mutating multi-provider coding-agent CLI and typed Python library.
- [trackinizer](https://github.com/rekursiv-ai/trackinizer) — Centralized agent database for tracking inquiries, work, and the evidence behind conclusions.
- [wesearch](https://github.com/rekursiv-ai/wesearch) — Web search, resilient page fetch, and scholarly-paper lookup without a browser stack.
- [madcatter](https://github.com/rekursiv-ai/madcatter) — Rich-based Markdown renderer for the terminal; ships the `mdcat` CLI.
- [configgle](https://github.com/rekursiv-ai/configgle) — Hierarchical experiment configuration in typed pure-Python dataclasses instead of YAML.
- [copybarista](https://github.com/rekursiv-ai/copybarista) — Bidirectional source sync for publishing OSS-ready trees from a monorepo.

## Citing

If you find our work useful, please consider citing:

```bibtex
@misc{rekursivai2026priml,
      title={Priml - Strongly typed configurable building blocks for A/B testing ML research.}
      author={Joshua V. Dillon and Dan Kondratyuk},
      year={2026},
      howpublished={Github},
      url={https://github.com/rekursiv-ai/priml},
}
```
