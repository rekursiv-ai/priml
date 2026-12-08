# Test-time training memory

The memory is a small network `Mₜ`, trained online: one gradient step per
token on how badly it maps `kₜ` to `vₜ`. GLA's `Sₜ` is the case where the network
is linear and the step is plain addition ([memory.md](memory.md)).

## Notation (one head)

```
xₜ                                 ∈ ℝᶜ        # input
d                                              # head dim
Q,K,V                              ∈ ℝᵈˣᶜ      # Linear operators
qₜ    = Q xₜ                       ∈ ℝᵈ        # query
kₜ    = K xₜ                       ∈ ℝᵈ        # key
vₜ    = V xₜ                       ∈ ℝᵈ        # value
Mₜ    : ℝᵈ → ℝᵈ                                # memory: a network with weights Wₜ
ℓₜ(W) = ‖M(kₜ; W) − vₜ‖₂²          ∈ ℝ≥0       # associative loss at step t
```

## TTT

Sun et al., "Learning to (Learn at Test Time): RNNs with Expressive Hidden States", arXiv:2407.04620.

```
θₜ                                 ∈ ℝ>0       # inner learning rate, from xₜ
Wₜ    = Wₜ₋₁ − θₜ ∇ℓₜ(Wₜ₋₁)                     # one SGD step per token
yₜ    = M(qₜ; Wₜ)                  ∈ ℝᵈ        # read: run the memory on qₜ
```

- TTT-Linear: `M(k; W) = W k`. The step is the delta rule ([deltanet.md](deltanet.md)).
- TTT-MLP: `M` is a two-layer MLP; holds more than `d` pairs, costs more I/O.
- Trained in chunks: one gradient per chunk, taken at the chunk's start weights.

## Titans

Behrouz, Zhong, Mirrokni, "Titans: Learning to Memorize at Test Time", arXiv:2501.00663, §3.1.

```
Sₜ    = ηₜ Sₜ₋₁ − θₜ ∇ℓₜ(Mₜ₋₁)                  # surprise with momentum
Mₜ    = (1 − αₜ) Mₜ₋₁ + Sₜ                      # fade, then write
ηₜ, θₜ, αₜ                         ∈ (0,1)     # from xₜ: carry, step, forget
yₜ    = Mₜ(qₜ)                     ∈ ℝᵈ
```

TTT, but:

1. add momentum `ηₜ Sₜ₋₁`: a surprising event keeps writing for a while ("past surprise").
2. add forget `αₜ`: weight decay on the memory, as GLA's `αₜ` fades `Sₜ`.
3. used beside attention: as context (MAC), as a gate (MAG), or as a layer (MAL).

`M` is an MLP with `L_M ≥ 2` layers ("deep memory", §3.1, §5.5). `kₜ, vₜ, qₜ`
use SiLU, ℓ₂-normalized `q, k`, and a depthwise 1D convolution after each
projection (§4.4). Training is chunked: within a chunk of `b` tokens every
gradient is taken at the chunk's start weights, so the writes become matmuls
and the momentum a parallel scan (§3.2, eq. 16–18).

### Three ways to combine it with attention (§4)

```
P = [p₁ … p_Nₚ]                    ∈ ℝᴺᵖˣᶜ     # persistent memory: learned, data-independent tokens

MAC  hₜ  = Mₜ₋₁*(qₜ)                            # read memory for segment S⁽ᵗ⁾ (no update)
     yₜ  = Attn([P ‖ hₜ ‖ S⁽ᵗ⁾])                # full attention within the segment
     Mₜ  = Mₜ₋₁(yₜ);  oₜ = yₜ ⊗ Mₜ*(yₜ)          # attention's output is what gets written

MAG  y   = SW-Attn*([P ‖ x]);  o = y ⊗ M([P ‖ x])   # sliding-window attention, gated with memory

MAL  y   = M([P ‖ x]);  o = SW-Attn(y)          # memory as a layer before attention
LMM  o   = M(x)                                 # memory alone, no attention
```

### Results (Table 1, 15B / 30B FineWeb-Edu tokens)

| model | 340M Wiki ppl | 760M Wiki ppl | 760M avg acc |
|---|---|---|---|
| Transformer++ | 31.52 | 25.21 | 48.69 |
| Gated DeltaNet | 27.01 | 21.18 | 49.69 |
| TTT | 27.44 | 24.17 | 47.32 |
| Titans (LMM, no attention) | 26.18 | 20.04 | 51.56 |
| Titans (MAG) | 25.07 | 18.61 | 52.50 |
| Titans (MAC) | 25.43 | 19.93 | 52.51 |

- Claims effective context above 2M tokens on needle-in-a-haystack (abstract, §5.3).
- Claims expressiveness beyond TC⁰, unlike Transformers and diagonal linear
  RNNs (Theorem 4.1).

## Against the operator memories

| memory | `M` | write | file |
|--------|-----|-------|------|
| linear attention | `S k`, linear | add `k vᵀ` | [gla.md](gla.md) |
| DeltaNet | `S k`, linear | one SGD step | [deltanet.md](deltanet.md) |
| TTT-Linear | `W k`, linear | one SGD step | |
| TTT-MLP | 2-layer MLP | one SGD step | |
| Titans | MLP | SGD + momentum + decay | |

Same family as [memory.md](memory.md), with the operator replaced by a network.
Capacity is no longer bounded by `d` pairs; what it holds depends on the network.
