---
name: priml
description: ALWAYS invoke this skill when using or editing priml -- adding a model/optimizer/loss/metric, writing a baseline, designing an expNNN chain, or deciding which priml layer code belongs in. Do not write priml code without invoking first.
---

# priml

ML building blocks for training experiments. Read the `configgle` skill for the
Config mechanics (`Fig`, `make()`, `finalize()`, `pprint`); this skill covers
what priml's Configs MEAN and where new code belongs.

## 0. Principles

An experiment's entire state is one config tree. Every rule below follows from
one of four properties.

1. **Hierarchical** -- a reader holds one node at a time. A slot's contents stay
   unread until opened, so complexity stays bounded however large the tree
   grows.
2. **Injectable** -- leaves own churn, not ancestors. Adding an optimizer must
   not edit the train step; the root holds a slot and no knowledge of what
   fills it.
3. **Hermetic** -- the tree is the whole input. No environment read, no global,
   no staging at build time, so the same tree gives the same run anywhere.
4. **Printable** -- the whole run is inspectable without running it. A value
   affecting the result that is not in the print makes the run unreproducible
   from its config, and the config outlives the process.

```python
exp001().pprint()  # Only fields differing from the Config class defaults.
exp001().pprint(hide_default_values=False)  # Every field.
```

Both `copy_tree().finalize()`, so you see the tree after propagation. Eg,
`working_dir` resolved beneath `base_dir`, `channels_in` pushed into each block,
sentinels filled in. That is why it is the debugging tool -- it shows what
`make()` will use, not what you typed. Pass `finalize=False` for raw input.

Compare experiments with `udiff`; never hand-roll `difflib` over `pformat`:

```python
print(exp000().udiff(exp001()))  # Unified diff, defaults included.
print(exp000().udiff(exp001(), mode="fields"))  # One row per changed path.
print(exp000().udiff(exp001(), exp002(), mode="sxs"))  # Side by side.
```

`exp().pprint()` is the single best way to debug an experiment!

Experiments should be entirely defined by their `Config`. NEVER USE: a
module-level constant holding a tunable, an `os.environ` read, etc.

Since `finalize()` is for config inspection, it should be lightweight. NEVER use
it for durable side-effects, staging data, monkeypatching, etc.

Validate in `__init__` by default: a value or range check (`dropout` in
`[0, 1)`, a positive batch size) belongs there, so a malformed config still
prints with its derived values filled in. A `finalize()` may raise only to
guard a value it is itself computing -- lengths it zips, a width it divides, an
index it reads -- since that derivation would fail anyway; the raise just
names why.

Future-proof `Config`s by injecting likely-to-change components. Eg, assign the
field `torch.relu` rather than `"relu"`. An `Enum` or `Literal` puts the next
variant upstream, in code its author does not own.

## 1. What a tree looks like

Construct, then mutate. Every line names its full path, so the file reads as a
config and _what changed_ reads linearly, without parsing indents to place a
value.

Every docstring names "Hypothesis", "References", and "Results" (the last filled
in after the fact). Grid sweeps may drop the first two.

The canonical example is `priml.baselines.cifar10.experiments`; excerpt:

```python
NUM_TRAIN_SAMPLES: Final = 50_000


def exp000() -> Cifar10TrainLoop:
    """Pre-activation ResNet trained with AdamW and cosine decay.

    trax experiment 42

    Hypothesis:
      A residual network with AdamW and cosine decay is the strongest recipe
      using nothing exotic -- the bar any addition must clear.

    References:
      https://arxiv.org/abs/1603.05027

    Results:
      TBD.
    """
    cfg = Cifar10TrainLoop()
    cfg.study_name = "cifar10"
    cfg.experiment_name = "exp000"

    cfg.step.model = ResNet.Config()
    cfg.step.model.channels_hidden = (64, 128, 256)
    cfg.step.model.blocks_per_stage = 2
    cfg.step.model.block = ResidualBlock.Config()

    adamw = PartialConfig(torch.optim.AdamW)
    adamw.lr = 1e-3
    adamw.weight_decay = 5e-2
    cfg.step.optimizer = CompositeOptimizer.Config()
    cfg.step.optimizer.optimizers = [adamw]
    cfg.step.schedule = PartialConfig(cosine)

    cfg.dataset.batch_size = 512
    cfg.dataset.working_dir = "/datasets/cifar10"

    topk = cfg.metrics["accuracy"] = TopK.Config()
    topk.k_values = [1]

    cfg.num_steps_eval = NUM_TRAIN_SAMPLES // cfg.dataset.batch_size
    cfg.max_steps = cfg.step.total_train_steps = 30 * cfg.num_steps_eval
    return cfg


def exp001() -> Cifar10TrainLoop:
    """exp000 + Muon on the convolution weights, SGD on the rest.

    trax experiment 43

    Hypothesis:
      Muon orthogonalizes each update, making the step scale-invariant in the
      weight matrix, which should suit convolution kernels. Its recipe anneals
      polynomially, so the two travel together.

    References:
      https://kellerjordan.github.io/posts/muon/

    Results:
      TBD.
    """
    cfg = exp000()
    cfg.experiment_name = "exp001"

    sgd, muon = cfg.step.optimizer.optimizers = [
        PartialConfig(torch.optim.SGD),
        Muon.Config(),
    ]
    sgd.lr = 0.67
    muon.lr = 0.24
    on_muon = excluding(Muon.eligible_tensor, "head")
    cfg.step.optimizer.select = [complement(on_muon), on_muon]

    cfg.step.schedule = PartialConfig(polynomial)
    cfg.step.schedule.power = 1.2
    return cfg
```

`exp001` reads as a diff: call the named parent, change one thing, return. The
swap touches no other node, because `optimizer` is a slot rather than a
`Literal` the train step branches on. Nothing here is a mode string: `model`,
`block`, `optimizer`, and `schedule` hold a config or a function, so a variant
is a different VALUE.

`Cifar10TrainLoop` pre-narrows the `step` and `dataset` slots (section 6), so no
line needs `isinstance`. This NARROWS the `configgle` skill's guidance rather
than contradicting it: that skill's per-factory `assert isinstance(...)` is
correct wherever a slot's type varies between experiments. In a baseline it does
not -- every experiment in the directory shares one step and one dataset -- so
the assert belongs once, on the class.

`CompositeOptimizer` is the adapter even for one member: the slot is called with
the MODEL, so something must route parameters to optimizers -- a bare
`PartialConfig` raises `'ResNet' object is not iterable`. `max_steps` and the
step's schedule horizon move together because a schedule whose horizon differs
from the budget anneals past the end of training or short of it.

A schedule reads `step.progress_learning_schedule` -- one fraction in `[0, 1]`
-- and never learns WHAT was counted to produce it. That is what lets one curve
serve a run bounded by steps (`train_budget_steps`), by seconds
(`train_budget_sec`), or by passes over the data (`train_budget_epochs`); a
learnable anneals against whichever binds first. An epoch budget additionally
needs the loader's own count, which the loop hands over via `bind_epoch_timer`
-- only the loader knows when the data ran out.

Bind a local only to shorten a long path (`adamw`, `topk`), never to rename a
short one. Set only what differs from the default: `cfg.x = <default>` is noise
and pollutes the `pprint` diff section 0 relies on.

## 2. Where does this change go?

```
                 │ study-local                   │ priml-major
─────────────────┼───────────────────────────────┼─────────────────────────────
add an attribute │ Subclass the Config, add the  │ An essential arm of a core
                 │ field. RARE -- classes should │ concept and/or error prone.
                 │ be dependency injectable.     │
─────────────────┼───────────────────────────────┼─────────────────────────────
new class        │ DEFAULT. A small Config in    │ A defensible ML primitive
                 │ your study dir into an        │ absent from priml but likely
                 │ existing slot.                │ needed by others.
```

Bias toward the bottom-left. A new injected Config is local and prints; a new
attribute on a shared Config is permanent and every other user carries it.

Which column: state what the code does without naming your dataset, your model's
layer names, or your experiment. If you cannot, it is not library code. Which
row: a scalar parameter, or a behavior with state of its own? A field meaningful
only when ANOTHER field has a particular value is the second --
`conv_momentum` is noise on every AdamW run.

**Write it local, promote it later.** New code starts in the baseline that needs
it, where a wrong guess reaches one directory. Two triggers move it into priml;
nothing else does:

- **A second caller needs it.** Two baselines reaching for the same thing is
  evidence; one baseline and an intention is not. The second caller reveals
  which parts were general.
- **It is a fundamental operation** -- a definition rather than a choice. A
  careful numeric transform, an eigendecomposition, a routing protocol: right
  independent of any experiment, so waiting only means the first caller wrote
  it worse.

Promote on a guess and the code carries its origin's assumptions in a default,
which its position in `priml/` presents as general.

**Check the slots before reaching for a new module.** Three cases, and only the
third is a promotion:

| The new caller differs in | It gets |
|---|---|
| VALUES | the existing slots, filled differently |
| BEHAVIOR | a new piece supplied to a slot |
| something no slot can express | a promotion candidate |

Two baselines are the same layer, so one may import another whenever it is in
the first case: the borrowed piece stays where it lives and the borrower writes
only what names its own problem. A second baseline reusing a solver at a
different grid size has nothing to promote -- the difference was already
values.

What gets promoted is a CONFIGGLEABLE CLASS, never a function carrying keyword
arguments.

```python
# priml/optimizers/partition.py
# Bad -- the kwarg is invisible to pprint, --override, a fork, and a diff.
def muon_and_sgd(model, *, matrix_excludes=("head",)): ...


class MuonAndSgd:  # Good -- the same value is a node
    class Config(Fig["MuonAndSgd"]):
        matrix_excludes: list[str] = field(default_factory=list)
        """Parameter-name substrings routed to SGD instead of Muon."""
```

A function's keyword arguments are not nodes in the tree. They do not print, so
`matrix_excludes=("head",)` never appears in `pprint` and the run stops being
reproducible from its config; they cannot be reached by `--override`, mutated by
a fork, or diffed against a parent. The default also asserts that every model
names its classifier `head`.

A `Config` fixes both: its fields are nodes, so they print and diff, and each is
a slot a caller can fill. Promotion then also cuts THROUGH the original
function: routing is general (`parameter_filter.py`'s `ParameterFilter`, `excluding`,
`complement`), `ndim >= 2` is Muon's own claim (`Muon.eligible_tensor`), and
`excluding(Muon.eligible_tensor, "head")` names a layer, so it stays put.

**`math/` is the one deliberately anti-configgle layer**, so the rule inverts
there. Keyword arguments are expected (`dim=-1`, `eps=5e-4`, `whiten=True`):
they are arguments to a computation, not hidden experiment state, and a caller
either passes them at the call site or binds them in a `PartialConfig`, which
puts them back IN the tree. `stablemax_cross_entropy` lives in `math/loss.py`;
the `SimpleLoss` that wraps it, with its `ignore_index` and reduction, lives in
`loss/`. So a `Config` inside `math/` is wrong, and so is a kwarg-carrying
function anywhere else.

## 3. The layers

One axis: how much state does this hold, and who owns it.

| Dir | Holds | Why separate |
|---|---|---|
| `math/` | pure functions, `Tensor`/`Tensorable` in and always `Tensor`(s) out | No state, Config, or I/O -- testable without a model, device, or config. |
| `model/` | `nn.Module` + `Config` | Parameters are state. Calls `math/`; keeps only what must persist. |
| `optimizers/` | `Optimizer` + `Config` | Update state belongs to the algorithm, not the model it updates. |
| `loss/` | configgleable losses | Math is in `math/loss.py`; these carry configuration only. |
| `metrics/` | configgleable metrics | Accumulate across batches, so they hold state. |
| `data/` | datasets, input pipelines | The only layer touching disk or network -- so a config BUILDS without either. |
| `train/` | `TrainLoop`, `TrainStep`, schedules | Owns the run: steps, RNG, checkpoints. Everything above is a slot it fills. |
| `inference/` | generation, serving | Read-only use of a trained model. |
| `testing/` | goldens, fixtures | Test-only; production never imports it. |
| `baselines/` | one dataset end to end | The only place a dataset name, layer name, or recipe may appear. |

Two directions of one rule: a pure function outside `math/` should move down; a
stateful one inside it makes the floor unreliable for everyone above.
Dependencies point down, never up -- `math/` imports nothing from priml, and a
`model/` module reaching into `train/` is a layering error even when it
type-checks.

Triton code goes in `<op>_kernel.py` beside its caller, which keeps the torch version.

Import from the module that DEFINES a symbol
(`from priml.model.init import kaiming_uniform`), never a re-exporter. Before writing
anything, grep priml: ~40 exports in `model/`, 15 in `optimizers/`, ten `math/`
modules.

## 4. Writing a Config field

Most errors happen here. Could someone reasonably want a value not in your list?
Then it is an injection point, not an enumeration.

### An enum makes ancestors own churn; injection leaves it with the leaf

```python
optimizer_kind: Literal["adamw", "muon"] = "adamw"  # Bad -- closed set
conv_momentum: float = 0.6  # Bad -- noise on every adamw run
ns_steps: int = 3  # Bad -- noise on every adamw run

optimizer: Makeable[Callable[..., Optimizer]] = field(  # Good -- one slot
    default_factory=CompositeOptimizer.Config
)
```

Under the enum, every option's parameters pile onto the shared node and adding
Lion edits the train step -- an ANCESTOR -- to teach it a name; the print shows
`"muon"`, a label, not what Muon does. Under the slot the root holds no
knowledge of what fills it, Muon's parameters live on Muon where they are always
meaningful, and Lion is added without editing any node above it.

### A flag is a closed set of two

```python
dirac_init: bool = False  # Bad -- a closed set of two
init_conv: InitFn | None = None  # Good -- None keeps torch's


def whiten_algorithm(device: torch.device) -> str:  # Bad -- impl behind a string
    return "power" if device.type == "mps" else "eigh"


whiten_decompose: PcaDecompose = pca_eigh  # Good -- pass pca_power on MPS
```

### A sentinel is a policy with no owner

```python
logit_scale: float = 0.0
"""Output multiplier; 0 means 1 / fan_in."""  # Bad -- unowned policy

proj_out: Makeable[nn.Module] = field(default_factory=ScaledLinear.Config)
"""Output projection; owns its own scaling."""  # Good
```

The sentinel's rule lives in the parent's `forward` as an `if scale > 0` branch,
so a caller cannot turn it off without knowing the sentinel. `ScaledLinear`
carries the `1 / fan_in` rule with the weights it divides: the branch disappears
and a plain `nn.Linear` drops in. Same shape as `Transformer.Config.proj_out`.

Two more of the same shape: a field meaningful only when another field has a
given value belongs on the injected piece; a count beside an EXPLICIT list is
redundant, since the list's length IS the count. (A count is right when the slot
holds one template to broadcast -- `blocks_per_stage` beside a single `block`.)
Declare what a slot must DO, not what it must BE.

### A scalar configuring a child's internals is a MISSING SLOT

The rename is a symptom; check what the parent builds before renaming anything.

```python
# Bad -- the field exists only to reach inside a norm the caller cannot see.
rms_norm_eps: float = 1e-6
...
self.kv_a_layernorm = RMSNorm.Config(  # hardcoded in __init__
    channels_in=config.kv_lora_rank, eps=config.rms_norm_eps, elementwise_affine=True
).make()

# Good -- the norm is the node. The scalar disappears with it.
norm_kv_lora: Makeable[nn.Module] = field(default_factory=RMSNorm.Config)
```

Renaming `rms_norm_eps` to `eps` fixes the word and keeps the defect: the norm
is still unswappable, and a caller wanting `CenteredRMSNorm`, a different
epsilon, or no norm at all still cannot say so. Deleting the field is only
possible once the child is a slot -- there is otherwise no child to set.

The blessed nouns reserve the names for this (`norm`, `norm_qk`, `norm_out`:
"normalization slots, named for their position"), and every peer already
complies -- `TransformerBlock.norm1/norm2`, `Attention.norm_qk/norm_out`,
`MLPMixerBlock.norm_token/norm_channel`, `SwiGLU.norm`. A module that builds a
child while exposing NO `Makeable` slot has flattened its own subtree.

### A field the parent only forwards belongs to the child

```python
# Bad -- KimiK2.Config redeclares what Router.Config already owns, then
# copies each value down when it builds the router.
scoring_func: Literal["softmax", "sigmoid"] = "sigmoid"
routed_scaling_factor: float = 1.0
n_group: int = 1

# Good -- the slot carries them, and the router owns its own vocabulary.
router: Makeable[TokenRouter] = field(default_factory=Router.Config)
```

Not merely duplication. A `finalize` that REBUILDS the child from these fields
discards whatever a caller set on the child, so the idiomatic edit --
`cfg.block[1].ffn.router.routed_scaling_factor = 2.5` -- silently does nothing
and the `pprint` shows the parent's value. The parent has taken ownership of a
field it does not implement.

The test is not "does it reach a child" -- almost every field does. It is
whether the parent RENAMES one quantity or DERIVES a different one:

| Forward | Verdict |
|---|---|
| `rms_norm_eps` -> `RMSNorm.eps` | Violation: same number, second name. |
| `num_key_value_heads` -> `Attention.num_heads_kv` | Violation: priml disagreeing with itself. |
| `vocab_size` -> `Embedding.channels_in`, `Linear.channels_out` | Fine: one value, two ROLES. |
| `q_lora_rank` -> `Linear.channels_in`, `RMSNorm.channels_in` | Fine: a rank sizes several tensors. |

A derivation earns the parent field: the value means something the children's
names do not say, and it appears in more than one child under more than one
role. A rename earns nothing -- delete it and set the child.

A SECOND READER also earns it. A weight remapper reading `num_attention_heads`
to reshape an HF checkpoint has a real claim: digging the value back out of the
built block tree would make the remapper depend on block STRUCTURE rather than
on stated architecture. Check for one before deleting.

Porting a foreign schema is not by itself an exception. `from_hf` parses the
foreign names into the CHILD configs; it does not mirror them onto the parent.

Constants that are facts, not tunables, take `Final`:
`NUM_TRAIN_SAMPLES: Final = 50_000` is a property of the dataset; a batch size
is a tunable and belongs on the config, as `check-globals` enforces.

### Prefer mutable containers

A config is EDITED, not rebuilt, so a collection field should be mutable:

```python
optimizers: tuple[Makeable[Optimizer], ...] = ()  # Bad -- a fork rebuilds it
optimizers: list[Makeable[Optimizer]] = field(default_factory=list)  # Good
```

With a tuple, changing one member means restating all of them, and which element
the fork meant to change is buried in a rewritten literal. With a list, a fork
writes `cfg.step.optimizer.optimizers[1] = Muon.Config()` or appends, and both
the diff and the `pprint` show exactly the one thing that moved. Same for `dict`
over a frozen mapping: `cfg.metrics["accuracy"] = TopK.Config()` adds a metric
without touching the others.

`default_factory` is required for any mutable default -- a bare
`optimizers: list = []` shares one list across every instance, which
`dataclasses` rejects outright. Use the class itself where the default is a
Config (`default_factory=Topping.Config`), and a `lambda` only when the default
needs constructor arguments.

Immutable is right for a tuple-of-scalars whose length is part of the shape --
`channels_hidden: tuple[int, ...] = (64, 128, 256)` is one value describing the
stage widths, and a fork that changes the width count changes the architecture,
so restating the whole tuple states the change.

### Blessed nouns

A field is reusable only if a stranger's config can be talked about in the same
words. Use these; do not invent a synonym.

| Noun | Means |
|---|---|
| `channels_in` / `channels_out` | Feature widths at the boundary. `-1` infers from the other. |
| `channels_hidden` | Internal width -- an `int`, or a `tuple` per stage. |
| `channels_head` / `heads` | Per-head width and head count. |
| `depth` | The block's INDEX in the stack, for depth-scaled init. Never a count. |
| `num_layers` / `blocks_per_stage` | Counts. Omit when a block LIST already implies one. |
| `block` | The injected sub-module: one template, or a list. |
| `proj_out` / `lm_head` | Output projection slot; owns its own scaling and init. |
| `norm` / `norm_qk` / `norm_out` | Normalization slots, named for their position. |
| `init_weight` / `init_bias` | `InitFn` slots. |
| `activation` | `TensorFn`; `Makeable[nn.Module]` only where an experiment supplies a built module. |
| `eps` / `bias` / `dropout` / `stride` / `kernel_size` | Torch's own spellings; do not rename. |
| `device` / `dtype` / `dtype_autocast` | Placement and precision. |
| `base_dir` / `working_dir` | Resource root and the logical path resolved beneath it. |
| `study_name` / `experiment_name` | Run identity; they build `working_dir`. |
| `max_steps` / `num_steps_eval` | Loop stop condition, eval period. |
| `train_budget_steps` / `train_budget_sec` / `train_budget_epochs` | Schedule horizons: the axis progress is measured against. |
| `seed` | `None` unless the experiment is about seed variance. |
| `shard` | Tensor-parallel style for a block. |

Batches are keyed `media` and `label`; a train step returns `loss` and `model`
(`TrainStepOutput`). A name ending `_fn` is a callable slot; `_dir` is a path;
`num_*` is a count; `*_kind` or `*_algorithm` is the enum smell above.

Read the table in BOTH directions. Picking a name is the easy one; the one that
gets missed is checking an existing field against it, because a rename reads as
a normal field until compared. `rms_norm_eps` is `eps` with an owner prefix;
`head_dim` is `channels_head`; `num_key_value_heads` is a `heads` count. A
qualified spelling of a blessed noun is the previous rule's symptom -- the
prefix names the CHILD the field belongs to.

## 5. Writing a module

A parent pushes the shape nouns down with `propagate_attr`
(`model/custom_types.py`), gated on a runtime-checkable Protocol:

```python
propagate_attr(self.block, "channels_in", channels, protocol=ChannelsIn)
propagate_attr(self.block, "depth", self.depth)  # protocol=None: best effort
```

The Protocol is load-bearing: a child implementing `ChannelsIn` MUST accept the
value, so a typo raises instead of building with the `-1` sentinel, while a
child that does not implement it opts out. Never `getattr(cfg, "f", None)` --
it bypasses the checker and hides the contract.

A repeated sub-module is a template or a list (`model/transformer/transformer.py`,
`model/sequential.py`, `baselines/cifar10/model.py`):

```python
block: Makeable[nn.Module] | list[Makeable[nn.Module]] = field(
    default_factory=TransformerBlock.Config
)
"""Block template (broadcast num_layers times) or explicit per-layer list."""
```

One entry stays simple; a list gives per-layer control and its length is the
count. Copy the template per slot (`copy_tree`) or every block carries the last
stage's width.

A function-shaped slot takes a named type, not a bare `Callable`: read
`math/custom_types.py` and `model/custom_types.py` first, since their docstrings
carry the distinctions (including why a `TensorableFn` is not a `TensorFn`).
Never alias one; annotate with `from torch import Tensor`.

Anything a caller might inject or subclass is public -- `ResidualBlock`,
`ConvBlock`, `ScaledLinear` carry no underscore. Reserve `_` for implementation
a caller can never reach, placed after its public caller.

An optimizer's `Config.make()` yields a deferred CONSTRUCTOR, since parameters
do not exist at config time. Annotate that slot
`Makeable[Callable[..., Optimizer]]`, never `Makeable[partial[Optimizer]]`:
`partial` is invariant, so `partial[Muon]` is not a `partial[Optimizer]`.
Selectors must be comparable objects, never closures -- a closure's `repr`
carries an address, so a config holding one never equals its parent.

### Numerics: work in the log domain

`log_stablemax` normalizes the surrogate `s(x) = 1/(1-x)` if `x < 0` else
`1 + x`. Four passes over the same expression:

```python
# Bad -- NaN gradient
s_x = torch.where(x < 0, 1.0 / (1.0 - x + 1e-30), x + 1.0)
torch.log(s_x / s_x.sum(dim, keepdim=True))

# Good -- the DOUBLE-WHERE trick: an outer `where` picks the branch, an inner
# one sanitizes each branch's ARGUMENT so neither is evaluated off its domain.
negative = x < 0
torch.where(
    negative,
    -torch.log1p(-torch.where(negative, x, 0.0)),
    torch.log1p(torch.where(negative, 0.0, x)),
)

# Better -- no `where` at all
sign = torch.where(x < 0, -one, one)
sign * torch.log1p(sign * x)

# Best -- it has a name, and the whole function collapses
torch.log_softmax(log_modulus(x), dim=dim)
```

The first form NaNs because `where` evaluates BOTH branches and the dead one's
gradient still flows: at `x=1.0` the unused branch reaches `1e30`, squared in
backward to `inf`, and `inf * 0` is `NaN` (measured
`grad=[nan, -0.053, 0.347]`). The double-where is the general fix -- mask the
ARGUMENT, not the result.

The remaining three forms all came from moving to the log domain, which is
worth trying before optimizing a branch:

1. **Sub-structure becomes recognizable.** `log(s(x))` is `sign(x) log1p(|x|)`,
   the log-modulus transform of John & Draper (1980).
2. **Fusion opportunities appear.** Once each term is a log, normalizing is
   `logsumexp` -- so the whole thing is `log_softmax`, one fused primitive
   replacing a divide and a sum.
3. **Numerics improve for free.** `log1p` is accurate near zero where `log(1+z)`
   cancels, and `log_softmax` subtracts the row max exactly where the
   `s`-then-divide form overflowed.
4. **The branch disappears.** In logs the halves differ only by sign. `where`
   does not short-circuit on vector hardware, so both branches execute.

When an expression survives three rounds of tuning, search for its published
name: that brings a citation, a stated domain, and the edge cases its authors
already found. Put it in `math/numeric.py` beside its relatives. Any
implementation that is not the literal definition carries a `Derivation:` block.

Never auto-cast:

```python
logits = logits.to(torch.float64)  # Bad -- the caller cannot decline
```

That upcast protected the CALLER's reduction: ~900 bf16 terms summed in bf16
cost `1.16e-2` against bf16's own `5.8e-5` representation error. The
accumulation is the caller's, so the decision is too -- state it in `Returns:`.
Removing an implicit cast is a contract change: every call site, or none.

Test the gradient, not just the value: a finite-gradient assertion passes for
every wrong variant. Pin both to closed forms, then confirm a wrong spelling
goes red.

Write a comment only when the reason is invisible from the code AND its absence
invites a plausible wrong edit. Then state the consequence.

```python
cfg.num_steps_eval = steps_per_epoch  # evaluate once per epoch  # Bad
steps_per_epoch = NUM_TRAIN_SAMPLES // cfg.dataset.batch_size
# Good -- Floors: a short final batch is not a whole step.
```

## 6. Writing an experiment

Directories are named after the dataset -- `mnist`, `cifar10`, `arcagi`;
`nanochat` and `sudoku` are exceptions, better known than their datasets. Layout
mirrors priml: `data.py`, `model.py`, `train_step.py`, `experiments.py`, each
with a `*_test.py`, plus `testdata/` and `scripts/prepare_data.py`. Data staging
lives in that script, never in a config -- `finalize()` declares, it never does
I/O. Assume `/opt/scratch` exists.

`exp000` is the best NAIVE recipe -- what a strong first-year graduate student
writes without exotica. Not a toy, not the state of the art. It is never edited
after it lands -- improvements are forks -- so a number measured against it
stays comparable across releases. Every later experiment forks a NAMED parent
and applies ONE change, as `exp001` does in section 1:

- Names are `expNNN`, sequential and never adorned: `exp007`, not `exp007_muon`,
  `exp007b`, or `exp_muon_v2`. The number is an identity, not a description -- a
  slug goes stale when the experiment is revised, collides when two people pick
  the same word, and breaks sorting. `exp_smoke` is the one exception.
- The summary names the parent; the chain reconstructs without running anything.
- Hypothesis, References, and Results are all three required. `Results: TBD.`
  until measured on reference hardware -- never a number from a dev laptop.
- One delta. Two fields are one change only when inseparable (an optimizer and
  the schedule its recipe prescribes); say so in the Hypothesis.
- Leave `seed` at its default (`None`) unless studying seed variance.

Narrow the loop's slots once, so no factory needs an `isinstance` to reach a
field it is about to set:

```python
class Cifar10TrainLoop(Makes["TrainLoop"], TrainLoop.Config):
    step: Cifar10TrainStep.Config = field(default_factory=Cifar10TrainStep.Config)
    dataset: Cifar10Data.Config = field(default_factory=Cifar10Data.Config)
```

`exp_smoke` answers one question -- is the data prepared and does the loop run
-- so cut every axis that adds time without bearing on it: one epoch AND a
network narrow enough to finish in seconds. Shrinking only the step count still
builds the full-width model.

```bash
uv --quiet run --frozen python -m priml priml.baselines.cifar10.experiments.exp000
--override step.learning_rate=3e-4          # Bad -- a config that exists nowhere
--override dataset.working_dir=/datasets/x  # Rare -- environment (as needed); uncommon.
```

The launcher applies either: `PATH=VALUE` is repeatable, dotted, JSON-parsed,
cast to the field's type, and reaches any node. Use that reach for DIRECTORIES
-- where data lives is a property of the machine, so one config stays runnable
everywhere. Overriding a hyperparameter instead produces a result whose config
exists in no file: it cannot be rerun, diffed, or identified afterward. Write a
fork, and never show an override in documentation; examples get copied.

Every Python invocation -- code, docs, your own shell -- goes through
`uv --quiet run --frozen`; never `python -c` or a heredoc. Commands in
docstrings stay on ONE line for copy-paste, with `# noqa: E501` naming why.

## 7. Tests and goldens

CPU only; CI has no GPU. **No test exceeds 100 ms**, and that is always
reachable: depth, width, batch, and step count are the only things making a test
slow, and shrinking all four preserves coverage. A 2-layer, 8-channel net run
for 3 steps exercises the same paths as the real one -- wiring, shapes,
optimizer arithmetic -- because the recipe is unchanged. A test needing 100 steps
to watch a schedule is testing a pure function the hard way: sample it.

A `cost()` test checks placement too: host inputs trace on `cpu:1`, so a host
tensor in forward or backward raises `MixedDeviceError`; add no
`assert_forward_placed` for the forward it traces.

Shrink by mutating the config. It is configgle; there is no framework to build:

```python
config.model.channels_hidden = (4, 8)  # Good -- size
config.model.blocks_per_stage = 1
config.device = "cpu"

config.optimizer = plain_sgd  # Bad -- recipe, not size
```

Touching the recipe (optimizer, schedule, loss, init) means the test no longer
covers the experiment. Changing size never does that.

### Test shapes: distinct, never 1, smallest

Two axes of the same size hide a transposed axis; a 1 broadcasts against
anything. So every test tensor dim is at least 2, dims that meet differ
(`torch.randn(2, 3, 4)`, never `(2, 2, 4)` or `(1, 4)`), and each is the
smallest value that keeps it distinct: `(64, 64)` becomes `(2, 3)`, never
`(64, 128)` or `(32, 33)`. Watch the fixed dims: batch 3 ties RGB 3.

A 1 or a tie stays only with a comment naming one of: the production
function that forces it (not the test's own helper or a docstring), a
`pytest.raises` degenerate input, or a golden recorded from a reference
implementation (check `git log` -- one we minted is re-minted).

A shape change is a coupled edit. In the same change, update the cost call's
`batch_size`/`seq_len`, any capacity the new size must fit (cache `max_seq`,
pooling floors), labels that must stay in range, and expected values -- as
arithmetic from the shape, never a pasted float. Re-mint goldens we minted.
A test that goes red after a shape change needs its dependents fixed; going
back to the square or the 1 is never the fix.

### Module constants

Every module-level constant is `UPPER_CASE` and `Final`
(`WIDTH: Final = 4`). Shape constants shared across a module's tests stay
globals. Inline a constant only when a config field already labels its one or
two uses (`ffn.round_to = 1`). Mirror a production value by importing it,
never by copying the number.

### Pprint golden tests

Use priml's pprint harness when a config's defaults and finalized propagation
are part of its tested contract:

```python
from priml.testing.golden import assert_pprint_golden


def test_sandwich_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="sandwich",
        config=Sandwich.Config(),
    )
```

The harness finalizes the config and forces `hide_default_values=False`, so the
golden catches inherited-default changes as well as explicit overrides. It
stores `testdata/<name>.txt` beside the test. After an intentional change, read
the diff, regenerate, inspect the file, then rerun without regeneration:

```bash
uv --quiet run --frozen pytest <test_file>::<test_nodeid> --regenerate-golden
uv --quiet run --frozen pytest <test_file>::<test_nodeid>
```

Tensor goldens regenerate with `--regenerate-b4b` instead. The fixtures
`regenerate_golden` and `regenerate_b4b` carry the two flags; pass the one a
golden reads as `regenerate=`, and `regenerate=False` inside
`expect_golden_mismatch`. Do not call
`pformat` manually at the callsite; the harness owns the full finalized
rendering policy.

### Bit-for-bit goldens

Goldens (`priml/testing/bfb.py`) make `exp000` frozen in practice rather than by
convention: one per model (`state_dict` after init, plus the forward output) and
one per optimizer stack (a few train steps, so loss, augmentation draws,
schedule, and optimizer all reach the compared post-state). Mint and replay
inside `host_agnostic_numerics()`, and return `.float()` from the runner: it
computes in fp64 and the round BACK to fp32 is what makes the bits
host-independent, since an fp64 kernel is itself approximate. Compare stored
bits exactly, never with `allclose`. Verify a golden BITES before trusting it:
perturb a constant and confirm the failure. Regenerating one means the recipe
changed.

Pprint goldens freeze configuration structure, defaults, and propagation. BFB
goldens freeze initialized state and numerical outputs. A module commonly needs
both; neither substitutes for the other.

Experiment tests assert the DELTA -- exactly which fields each fork changes --
which is what enforces "one change per experiment". That construction reads no
files: a config must build with neither the dataset nor a GPU.

Not every experiment needs one. A fork is a composition: if the parent and the
injected piece are both tested, the fork adds no untested code, only an untested
COMBINATION. Judgement call -- write a test when the fork wires two things
together in a way neither covers (a new selector routing parameters, a schedule
interacting with the budget); skip it when the fork swaps a value into a slot
both sides already exercise. `exp000` carries goldens regardless, being the
control.

## 8. When you are corrected

- Apply the rule everywhere it holds, not where it was pointed. One `Literal`
  named means auditing every `Literal`. Grep for the shape.
- A contract change takes every consumer, all or none. A dtype or signature
  change with 26 call sites and 24 updated is worse than not starting.
- Inline the one-line helper; drop the pass-through local. Readability outranks
  DRY: the reader must see WHAT CHANGED without opening anything else.
- Moving or renaming code the request did not name is a separate change. Ask in
  one sentence first; "add X" never implies restructuring what X builds on.
- Run gates: `uv --quiet run --frozen --group pre-commit pre-commit run --files ...`
