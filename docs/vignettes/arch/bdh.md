# BDH ("Dragon Hatchling")

Kosowski, Uznański, Chorowski, Stamirowska & Bartoszkiewicz, "The Dragon
Hatchling: The Missing Link between the Transformer and Models of the Brain",
arXiv:2509.26507v1, §2–4, §6, §7.2. Code: [pathwaycom/bdh](https://github.com/pathwaycom/bdh)
`bdh.py`.

BDH-GPU is linear attention over a fast-weight state the size of the model,
run in a huge sparse positive neuron dimension, with every layer sharing one
set of weights.

```
linear attention  Sₜ = Sₜ₋₁ + kₜ vₜᵀ;  yₜ = Sₜᵀ qₜ        # d-dim keys, any sign (gla.md)
BDH-GPU           ρₜ = (ρₜ₋₁ + vₜ xₜᵀ) U;  aₜ = ρₜ₋₁ xₜ  # n-dim keys, positive, ~5% nonzero; L tied passes
```

## Notation

```
t                    ∈ 1..∞                    # token; no context window
l                    ∈ 1..L                    # layer; L ≈ 6–10, all layers share weights
n                                              # neurons, e.g. 32768 at 25M params (p.23)
d                                              # low-rank ("synaptic") dim, 256 in practice
xₜ,ₗ                 ∈ (ℝ⁺)ⁿ                   # neuron activity, sparse
yₜ,ₗ                 ∈ (ℝ⁺)ⁿ                   # gated neuron activity, ~5% nonzero (p.24)
ρₜ,ₗ                 ∈ ℝᵈˣⁿ                    # synaptic state, per layer; ρ₀ = 0
(z)⁺ = max(0, z)                               # elementwise ReLU
LN(z*)                                         # parameter-free LayerNorm over d
U                    ∈ ℝⁿˣⁿ                    # diagonal/block-diagonal: RoPE rotation, ALiBi damping
⊙                                              # elementwise product
```

## BDH-GPU (eq. 8, p.19)

```
E                    ∈ ℝᵈˣⁿ                    # encoder: neurons → d
Dx, Dy               ∈ ℝⁿˣᵈ                    # decoders: d → neurons
                                               # parameters: (3 + o(1)) n d; shared across all l

ρₜ,ₗ  = (ρₜ₋₁,ₗ + LN(E yₜ,ₗ₋₁) xₜ,ₗᵀ) U         ∈ ℝᵈˣⁿ   # write: Hebbian outer product, then rotate/damp
xₜ,ₗ  = xₜ,ₗ₋₁ + (Dx LN(E yₜ,ₗ₋₁))⁺             ∈ (ℝ⁺)ⁿ  # "ReLU-lowrank" feed-forward, residual
yₜ,ₗ  = (Dy LN(ρₜ₋₁,ₗ xₜ,ₗ))⁺ ⊙ xₜ,ₗ             ∈ (ℝ⁺)ⁿ  # read: linear attention with query xₜ,ₗ, gated by x
```

- Input at layer 0 is the token embedding; logits read from the last layer.
- `ρ` is read at `t − 1`, written at `t`: the current token never attends to itself.
- Query and key are the same vector `xₜ,ₗ` (`assert K is Q` in `bdh.py`); values
  are `LN(E y)` in dimension `d`.

Expanded, the read is ordinary causal linear attention in dimension `n`
(eq. 4, 5):

```
aₜ,ₗ  = Σ_{τ<t} vτ,ₗ (xτ,ₗᵀ U^{t−τ} xₜ,ₗ)        ∈ ℝᵈ    # vτ = LN(E yτ,ₗ₋₁); no softmax
```

In `bdh.py` this is `scores = (QR @ KR.mT).tril(diagonal=-1); scores @ V`,
with `QR = KR = rope(x_sparse)`.

## Neuron view: BDH (eq. 6)

The same dynamics with state on synapses, `σ ∈ ℝⁿˣⁿ`, and sparse graphs
`Gx, Gy, Gs` in place of the low-rank products (`ρ = E σ`):

```
σₜ,ₗ  = (σₜ₋₁,ₗ + (yₜ,ₗ₋₁ xₜ,ₗᵀ) ⊙ Gs) U          ∈ ℝⁿˣⁿ   # synapse (i,j) strengthens when y(i) then x(j) fire
xₜ,ₗ  = xₜ,ₗ₋₁ + ((Gxᵉ − Gxⁱ) yₜ,ₗ₋₁)⁺            ∈ (ℝ⁺)ⁿ  # excitatory minus inhibitory, thresholded
yₜ,ₗ  = ((Gyᵉ − Gyⁱ) σₜ₋₁,ₗ xₜ,ₗ)⁺ ⊙ xₜ,ₗ          ∈ (ℝ⁺)ⁿ
```

- Every rule is local: a neuron, or a synapse and its two neurons (Table 1).
- Working memory is entirely the Hebbian synapse state `σ`, at a time scale
  of "minutes" (hundreds of tokens).

Linear attention ([gla.md](gla.md)), but:

1. keys live in the neuron dimension `n ≫ d`, positive and sparse, not in `d`.
2. queries equal keys; values are `d`-dimensional.
3. state `ρ` is `d × n`, the same size as each weight matrix: a 1:1 ratio of
   state to parameters, versus `O(n)` state for an LSTM (p.6).
4. one weight set for all `L` layers, as in a Universal Transformer.
5. `U` (RoPE + ALiBi) damps old entries; no learned forget gate.

## Why linear attention works here (§6.1)

- Capacity: `ρ` can hold `O(n)` values; linear attention distinguishes up to
  `t = Õ(n)` key–value pairs under weak key correlation, and `Ω̃(√n)` without
  that assumption (Claim 7).
- Positive keys act like locality-sensitive hashing with `n` buckets
  (Observation 7): two keys close in L1 can have near-zero dot product
  (Observation 8), so writes interfere little.
- Damping is still needed at long context: "RoPE combined with ALiBi provide a
  sufficient remedy" (p.37).

## Results

| claim | number | where |
|---|---|---|
| matches GPT-style Transformer (GPTXL) | BDH-GPU' equal at 25M–800M; BDH-GPU 0.457 vs 0.425 at 25M, 0.365 vs 0.362 at 800M | translation, Fig. 7 |
| sparse activity | `y` ≈ 5% nonzero | p.24 |
| emergent graph | heavy-tailed in/out degree in `Dx E`, `Dy E` and `σ` | §5.5, Fig. 10, 11 |
| monosemantic synapses | one `σ` entry tracks "currency" in English and French; Mann–Whitney p < 10⁻¹⁴ | §6.3 |
| activity tracks surprise | higher layers go quiet on repeated, predictable input | §6.4, Fig. 14 |
| no BPTT (detach K, V) | English loss 0.65 → 0.75–1.05; cross-language matching lost | §7.2 |

Training uses truncated BPTT on 2048-character sequences, carrying `ρ` between
minibatches (Fig. 7 caption).

## Not addressed

- Long-term memory: transfer from synaptic state `ρ` into weights is left
  open; they estimate the time between synapse writes at `1/ρ_y ≈ 20` tokens
  (pp.8, 44).
- Local learning of `E, Dx, Dy`: trained by backpropagation.
- The sparse-graph BDH (eq. 6) is not trained; experiments use BDH-GPU.

This vignette omits heads (one parameter-free LayerNorm per head, §4.1), the
oscillator toy model (§2.4), model merging (§7.1), and the appendix proofs.
