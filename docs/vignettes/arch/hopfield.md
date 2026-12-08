# Modern Hopfield network

Ramsauer et al., "Hopfield Networks is All You Need", arXiv:2008.02217v3,
§2–4. Code: [ml-jku/hopfield-layers](https://github.com/ml-jku/hopfield-layers).

Classic Hopfield, modern Hopfield, linear and softmax attention, and the MLP
are each one majorization-minimization (MM) step on one energy; they differ in
the score function `Φ`, the domain `𝔽`, and what the slots hold.

The energy is the dense associative memory's `−Σᵢ F(ξ xᵢᵀ)`, for an
interaction function `F : ℝ → ℝ` (Krotov & Hopfield 2016), with a norm
penalty for continuous states (Ramsauer et al. eq. 2) and `Φ` any convex
score (Hu et al. 2023, eq. 2.1; Santos et al. 2024, eq. 8).

## Definitions

Vectors are rows; row `i` of a matrix is slot `i`.

```
L, k, v                                  ∈ ℕ           # slots; key channels, value channels
c            = k + v                     ∈ ℕ           # channels: key + value
X            = [x₁; …; x_L]              ∈ ℝᴸˣᶜ        # stored patterns
𝔽                                        ∈ {{±1}, ℝ}   # domain of each entry of ξ
ξ                                        ∈ 𝔽ᶜ          # state
[X_k, X_v]   = split(X; [k, v])                        # columns: keys, values
[ξ_k, ξ_v]   = split(ξ; [k, v])                        # key half (cue), value half (answer)
Φ                                        : ℝᴸ → ℝ      # score function (SwiGLU: ℝᴸ × ℝᴸ → ℝ)
β                                        ∈ ℝ₊          # inverse temperature
ℙᴸ           = {p ∈ ℝᴸ : p ≥ 0, Σⱼ pⱼ = 1}             # probability simplex
lse(z; β)    = β⁻¹ log Σⱼ exp(β zⱼ)      ∈ ℝ           # z ∈ ℝᴸ
softmax(z)   = exp(z − lse(z; 1))        ∈ ℙᴸ          # = ∇_z lse(z; 1)
sparsemax(z) = argmin_{p ∈ ℙᴸ} ‖p − z‖²  ∈ ℙᴸ          # Euclidean projection onto ℙᴸ
f                                        : ℝ → ℝ       # MLP activation, elementwise
Δᵢ           = xᵢxᵢᵀ − max_{j≠i} xᵢxⱼᵀ   ∈ ℝ           # separation of slot i (eq. 5)
```

Softmax and sparsemax are one regularized argmax over the simplex, for a
concave regularizer `Ω`; its max is a score function `Φ`, whose gradient is
the argmax by Danskin's theorem ([danskin.md](../math/danskin.md)).
`ℍ[p] = −Σⱼ pⱼ log pⱼ` is the Shannon entropy:

```
Φ(z)  = max_{p ∈ ℙᴸ} p zᵀ + Ω(p)    ∇_z Φ(z) = argmax_{p ∈ ℙᴸ} p zᵀ + Ω(p)   # Danskin
Ω(p)  = ℍ[p]                     ⇒  Φ(z) = lse(z; 1),   ∇_z Φ(z) = softmax(z)
Ω(p)  = −½ ‖p‖²                  ⇒  ∇_z Φ(z) = sparsemax(z)
```

Both are cases of α-entmax, the Tsallis α-entropy: `α → 1` is softmax,
`α = 2` sparsemax (Peters, Niculae & Martins 2019). Entropy's slope is
infinite at `pⱼ = 0`, so softmax keeps every weight positive; the
quadratic's is finite, so sparsemax can land on the simplex's boundary, with
exact zeros.
Martins & Astudillo (2016) took the Euclidean projection for sparse
attention.

Sparsemax's gradient follows from its definition: on a fixed support the
projection is affine in `z` (Martins & Astudillo 2016, Prop. 2):

```
a(z)             = 1[sparsemax(z) > 0]                 ∈ {0,1}ᴸ   # support
∇_z sparsemax(z) = diag(a(z)) − a(z) a(z)ᵀ / 1ᵀa(z)    ∈ ℝᴸˣᴸ     # off a measure-zero set
```

Transformer rows build slots from token states, which the value half adds
to, so tokens have width `v`:

```
Y     = [y₁; …; y_L]   ∈ ℝᴸˣᵛ   # every token's state
y                      ∈ ℝᵛ     # the query token's state
K, Q                   ∈ ℝᵛˣᵏ   # Linear operators: key, query
V                      ∈ ℝᵛˣᵛ   # Linear operator: value
U, G                   ∈ ℝᵛˣᴸ   # MLP keys, gate keys (SwiGLU)
W                      ∈ ℝᴸˣᵛ   # MLP values
```

## 1. Problem

```
min_{ξ ∈ 𝔽ᶜ} E(ξ)
E(ξ)  = −Φ(s) + ½ ‖ξ‖²
s     = ξ Xᵀ = ξ_k X_kᵀ + ξ_v X_vᵀ
```

## 2. Convexity

`Φ` convex, so it lies above its tangent at the current iterate `ξᵗ`:

```
Φ(ξ Xᵀ)  ≥ Φ(ξᵗ Xᵀ) + ∇_sΦ(ξᵗ Xᵀ) X (ξ − ξᵗ)ᵀ
```

## 3. MM

Negate the tangent bound to get a majorizer of `E`, then minimize it
(Hunter & Lange 2004):

```
E(ξ)     ≤ U(ξ)
U(ξ)     = −Φ(ξᵗ Xᵀ) − ∇_sΦ(ξᵗ Xᵀ) X (ξ − ξᵗ)ᵀ + ½ ‖ξ‖²
U(ξᵗ)    = E(ξᵗ)
ξᵗ⁺¹     = argmin_{ξ ∈ 𝔽ᶜ} U(ξ)
         = sgn(∇_sΦ(ξᵗ Xᵀ) X)                     # 𝔽 = {±1}: ‖ξ‖² = c; sgn elementwise
         = ∇_sΦ(ξᵗ Xᵀ) X                          # 𝔽 = ℝ: ∇_ξ U = ξ − ∇_sΦ(ξᵗ Xᵀ) X = 0
E(ξᵗ⁺¹)  ≤ U(ξᵗ⁺¹) ≤ U(ξᵗ) = E(ξᵗ)
```

The first `≤` is the tangent bound; the second holds because `ξᵗ⁺¹`
minimizes `U`. This is the concave–convex procedure (Yuille & Rangarajan
2003) and Ramsauer et al. Thm 1; Thm 2: `ξᵗ` converges to a stationary point
of `E`, or to a compact connected set of them.

Non-convex `Φ` with `∇²_sΦ ⪰ −ℓ I`, `ℓ ≥ 0`, adds a quadratic to the bound
(De Leeuw & Lange 2009):

```
−Φ(ξ Xᵀ)  ≤ −Φ(ξᵗ Xᵀ) − ∇_sΦ(ξᵗ Xᵀ) X (ξ − ξᵗ)ᵀ + (Λ/2) ‖ξ − ξᵗ‖²
Λ         = ℓ ‖X‖₂²                               # ‖·‖₂: spectral norm
ξᵗ⁺¹      = (1 − η) ξᵗ + η ∇_sΦ(ξᵗ Xᵀ) X          # a residual update
η         = 1/(1 + Λ)                             # η = 1 when Φ is convex
```

## 4. Key half and value half

Section 3's `𝔽 = ℝ` step, split by halves:

```
ξ_k⁺  = ∇_sΦ(s) X_k   ∈ ℝᵏ   # key half: retrieval
ξ_v⁺  = ∇_sΦ(s) X_v   ∈ ℝᵛ   # value half: the same slot weights on the values
```

- First step, `ξ_v = 0`: the keys alone set the slot weights, and the value
  half reads the values at them. One step settles a separated key: its
  error falls as `exp(−βΔᵢ)` (Ramsauer et al. Thm 4–5).
- The value half has no dynamics of its own, so it settles when the slot
  weights do. Slot `i` holds both halves, so one weight multiplies its key
  and its value (Krotov & Hopfield 2020: key and value neurons coupled
  through memory neurons).
- Later steps, `ξ_v ≠ 0`: slots whose values agree with `ξ_v` gain weight,
  so values break ties that keys leave.
- `v = 0` is the classic, autoassociative case: `X = X_k`, `ξ = ξ_k`.

The MLP is this step with hidden units as slots (`L` = hidden width), keys
`X_k = Uᵀ`, values `X_v = W`, and cue `ξ_k = y`, `ξ_v = 0`:

```
s     = y U                ∈ ℝᴸ
Φ(s)  = Σᵢ F(sᵢ)           ∈ ℝ    # F′ = f, so ∂Φ/∂sᵢ = f(sᵢ) and ∇_sΦ = f(s)
ξ_v⁺  = f(y U) W           ∈ ℝᵛ
```

SwiGLU gives each slot a gate key, column `i` of `G`, and scores it with the
value half (Shazeer 2020); `silu(t) = t σ(t)`, `σ(t) = (1 + e⁻ᵗ)⁻¹`, `⊙`
elementwise:

```
s_g        = y G + ξ_v Wᵀ           ∈ ℝᴸ
s          = y U                    ∈ ℝᴸ
Φ          = Σᵢ F(s_g,ᵢ) sᵢ         ∈ ℝ    # F′ = silu
∇_{ξ_v} Φ  = (silu(s_g) ⊙ s) W      ∈ ℝᵛ   # chain rule through s_g
ξ_v⁺       = η (silu(y G) ⊙ y U) W  ∈ ℝᵛ   # damped step: F(s_g) s is not convex; η absorbs into W
```

## 5. EBM

Every row is section 3 or 4 with a choice of slots, `Φ`, `𝔽`; `ξ⁺ = ξᵗ⁺¹`.
Transformer rows cue with `ξ_k` from the query token and `ξ_v = 0`.

| slots `X_k`, `X_v` | cue `ξ_k` | `Φ(s)` | `∇_sΦ(s)` | `𝔽` | update | model | capacity |
|---|---|---|---|---|---|---|---|
| `X`, — | `ξ` | `½ ‖s‖²` | `s` | `{±1}` | `ξ⁺ = sgn(ξ Xᵀ X)` | classic Hopfield (Hopfield 1982) | `c / (4 log c)` all exact (McEliece et al. 1987); `≈ 0.138 c` with small errors (Amit et al. 1985) |
| `X`, — | `ξ` | `½ ‖s‖²` | `s` | `ℝ` | `ξ⁺ = ξ Xᵀ X` | power iteration | `≤ 1` (a) |
| `X`, — | `ξ` | `lse(s; β)` | `softmax(β s)` | `{±1}` | `ξ⁺ = sgn(softmax(β ξ Xᵀ) X)` | binary modern Hopfield | `2^(c/2)` (Demircigil et al. 2017; b) |
| `X`, — | `ξ` | `lse(s; β)` | `softmax(β s)` | `ℝ` | `ξ⁺ = softmax(β ξ Xᵀ) X` | modern Hopfield (Ramsauer et al. 2020, eq. 2–3) | `≥ √δ · γ^((c−1)/4)`, approximate retrieval (Ramsauer et al. Thm 3) |
| `X`, — | `ξ` | `max_{p ∈ ℙᴸ} p sᵀ − (1/2β) ‖p‖²` | `sparsemax(β s)` | `ℝ` | `ξ⁺ = sparsemax(β ξ Xᵀ) X` | sparse modern Hopfield (Hu et al. 2023) | `O(√δ · ζ^((c−1)/2))`, exact in one step (Santos et al. 2024, Prop. 3) |
| `Y K`, `Y V` | `y Q` | `½ ‖s‖²` | `s` | `ℝ` | `ξ_v⁺ = y Q Kᵀ Yᵀ Y V` | linear attention (Katharopoulos et al. 2020; [gla.md](gla.md)) | `≈ k` pairs ([memory.md](memory.md)); `E` bounded only as in (a) |
| `Y K`, `Y V` | `y Q` | `lse(s; β)` | `softmax(β s)` | `ℝ` | `ξ_v⁺ = softmax(β y Q Kᵀ Yᵀ) Y V` | attention (Vaswani et al. 2017) | as modern Hopfield, width `k` |
| `Uᵀ`, `W` | `y` | `Σᵢ F(sᵢ)` | `f(s)` | `ℝ` | `ξ_v⁺ = f(y U) W` | MLP (Geva et al. 2021; section 4) | `∝ vⁿ⁻¹` for `F(t) = tⁿ` (Krotov & Hopfield 2016) |
| `Uᵀ`, `W`; gate `Gᵀ` | `y` | `Σᵢ F(s_g,ᵢ) sᵢ` | section 4 | `ℝ` | `ξ_v⁺ = η (silu(y G) ⊙ y U) W` | SwiGLU MLP (Shazeer 2020; section 4) | — |

Capacity: random patterns on a sphere stored with probability `1 − δ` unless
stated; `γ`, `ζ` are constants from each proof.

a. `ξᵗ = ξ⁰ (Xᵀ X)ᵗ` turns toward the top eigenvector of `Xᵀ X` from any
   start: one attractor. `E` is bounded below only if `λ_max ≤ 1`, `λ_max`
   the largest eigenvalue of `Xᵀ X`.
b. Proved for one-bit-at-a-time updates, not the synchronous `sgn`.

- Linear attention: `Q Kᵀ Yᵀ Y V = Q S`, `S = Σᵢ (yᵢ K)ᵀ (yᵢ V)`, the state
  of [gla.md](gla.md).
- Attention is Ramsauer et al. eq. 10 with their `W_K W_V` collapsed into
  `V` (p. 5); `V = K Qᵀ` with the query token's state as the whole state
  gives their tied layer. Their theorems govern the key half; attention's
  `1/√k` is `β`.
- MLP: hidden units fire independently, where attention's slots compete.
  Convex when `f` is non-decreasing (ReLU).
- `sparsemax` gives wrong slots exactly zero weight, so retrieval is exact
  once `Δᵢ ≥ 1/β` (Santos et al. 2024, Prop. 2). Its gradient (Definitions)
  is exact except where the support changes, so training needs no
  straight-through estimator.

## 6. Stack

A transformer layer takes one step of each sublayer and adds the value half
to the query token's state, each layer with its own weights:

```
y  ← y + softmax(β y Q Kᵀ Yᵀ) Y V   ∈ ℝᵛ   # attention; slots from every token's state
y  ← y + f(y U) W                   ∈ ℝᵛ   # MLP; learned slots
```

- Per-layer weights make the stack the step unrolled: deep unfolding
  (Hershey, Le Roux & Weninger 2014). No single energy covers it.
- What the additions descend is the training loss ([resnet.md](resnet.md)).
- Energy Transformer (Hoover et al. 2023) gets one energy by tying `V` to
  `K, Q` and the MLP's values to its keys.

## Fixed points

For the modern Hopfield row, `Δᵢ` decides which fixed point is reached;
`x*ᵢ` is the fixed point nearest `xᵢ` (Ramsauer et al. §2, Lemmas A7, A12):

| case | `softmax(β ξ Xᵀ)` | fixed point |
|---|---|---|
| no slot separated | `≈ 1/L` | global mean of all `xᵢ` |
| a cluster separated | spread over the cluster | metastable: cluster mean |
| `xᵢ` separated (large `βΔᵢ`) | all weight on slot `i` | `x*ᵢ ≈ xᵢ` |

Larger `β` makes metastable states smaller.

## Claims

For the modern Hopfield row, `T(ξ) = softmax(β ξ Xᵀ) X` (Ramsauer et al.
§2).

- Capacity (Thm 3): `L ≥ √δ · γ^((c−1)/4)` random patterns on a sphere of
  radius `ρ√(c−1)`, with probability `1 − δ`.
  - `γ ≥ 3.1546` at `β = 1, ρ = 3, c = 20, δ = 0.001`.
  - `γ ≥ 1.3718` at `β = 1, ρ = 1, c = 75, δ = 0.001`.
- One update (Thm 4):
  `‖T(ξ) − x*ᵢ‖ ≤ 2βL(maxⱼ ‖xⱼ‖)²(L−1) exp(−β(Δᵢ − 2 max{‖ξ − xᵢ‖, ‖x*ᵢ − xᵢ‖} maxⱼ ‖xⱼ‖)) ‖ξ − x*ᵢ‖`.
- Retrieval error (Thm 5): `‖xᵢ − x*ᵢ‖ ≤ 2e(L−1) maxⱼ ‖xⱼ‖ exp(−βΔᵢ)`.

## Three layers (§3)

| layer | slots | cue | computes | stands in for |
|---|---|---|---|---|
| `Hopfield` | input or previous layer | input or previous layer | attention row | self/cross attention |
| `HopfieldPooling` | input set | learned | attention row | pooling, MIL, LSTM summary |
| `HopfieldLayer` | learned | input | `softmax(β ξ_k X_kᵀ) X_v` | fully connected layer, kNN, SVM, LVQ |

`HopfieldLayer` with inputs as keys and labels as values is a soft kNN.

## Results (§4)

| task | layer | result |
|---|---|---|
| BERT head analysis | `Hopfield` | low layers: global averaging; middle: large and small metastable; last: medium |
| MIL Tiger / Elephant / UCSB (AUC) | `HopfieldPooling` | 91.3 / 94.9 / 89.5, SOTA (Table 1) |
| MIL Fox (AUC) | `HopfieldPooling` | 64.05; MILES 73.8 wins |
| immune repertoire, ~300k instances | `HopfieldPooling` (DeepRC) | AUC 0.832; SVM 0.825 |
| UCI, 75 small datasets | `HopfieldLayer` | avg rank diff −3.92; SVM −3.23 (Table 2) |
| drug design SIDER / BACE | `HopfieldLayer` | 0.672 / 0.902, SOTA |

A head's metastable size is the fewest softmax weights summing to 0.90; the
classes split its median at `L/2`, `L/8`, `L/32`.

## Place in the memory family

```
classic Hopfield   ξ⁺  = sgn(ξ Xᵀ X)                  # memory.md operator row: keys = values = xᵢ
modern Hopfield    ξ⁺  = softmax(β ξ Xᵀ) X            # memory.md "everything, exact" cell
```

Classic capacity `≈ 0.138 c` is memory.md's linear-operator limit of about
`c` pairs ([memory.md](memory.md)); `lse` escapes it at the price of an
`L · c` cache in place of a `c × c` state.

This vignette omits the appendix proofs (A1–A12) and the per-dataset tables.

## References

- Hopfield 1982. "Neural networks and physical systems with emergent
  collective computational abilities." PNAS.
  [doi:10.1073/pnas.79.8.2554](https://doi.org/10.1073/pnas.79.8.2554)
- Amit, Gutfreund & Sompolinsky 1985. "Storing infinite numbers of patterns
  in a spin-glass model of neural networks." PRL.
  [doi:10.1103/PhysRevLett.55.1530](https://doi.org/10.1103/PhysRevLett.55.1530)
- McEliece, Posner, Rodemich & Venkatesh 1987. "The capacity of the
  Hopfield associative memory." IEEE Trans. Inf. Theory.
  [doi:10.1109/TIT.1987.1057328](https://doi.org/10.1109/TIT.1987.1057328)
- Yuille & Rangarajan 2003. "The Concave-Convex Procedure." Neural
  Computation. [doi:10.1162/08997660360581958](https://doi.org/10.1162/08997660360581958)
- Hunter & Lange 2004. "A Tutorial on MM Algorithms." The American
  Statistician. [doi:10.1198/0003130042836](https://doi.org/10.1198/0003130042836)
- De Leeuw & Lange 2009. "Sharp Quadratic Majorization in One Dimension."
  Computational Statistics & Data Analysis.
  [doi:10.1016/j.csda.2009.01.002](https://doi.org/10.1016/j.csda.2009.01.002)
- Hershey, Le Roux & Weninger 2014. "Deep Unfolding: Model-Based Inspiration
  of Novel Deep Architectures." [arXiv:1409.2574](https://arxiv.org/abs/1409.2574)
- Martins & Astudillo 2016. "From Softmax to Sparsemax: A Sparse Model of
  Attention and Multi-Label Classification." ICML.
  [arXiv:1602.02068](https://arxiv.org/abs/1602.02068)
- Krotov & Hopfield 2016. "Dense Associative Memory for Pattern
  Recognition." NeurIPS. [arXiv:1606.01164](https://arxiv.org/abs/1606.01164)
- Demircigil, Heusel, Löwe, Upgang & Vermet 2017. "On a Model of
  Associative Memory with Huge Storage Capacity." J. Stat. Phys.
  [arXiv:1702.01929](https://arxiv.org/abs/1702.01929)
- Vaswani et al. 2017. "Attention Is All You Need." NeurIPS.
  [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Peters, Niculae & Martins 2019. "Sparse Sequence-to-Sequence Models."
  ACL. [doi:10.18653/v1/P19-1146](https://doi.org/10.18653/v1/P19-1146)
- Katharopoulos, Vyas, Pappas & Fleuret 2020. "Transformers are RNNs: Fast
  Autoregressive Transformers with Linear Attention." ICML.
  [arXiv:2006.16236](https://arxiv.org/abs/2006.16236)
- Shazeer 2020. "GLU Variants Improve Transformer."
  [arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
- Ramsauer et al. 2020. "Hopfield Networks is All You Need." ICLR 2021.
  [arXiv:2008.02217](https://arxiv.org/abs/2008.02217)
- Krotov & Hopfield 2020. "Large Associative Memory Problem in Neurobiology
  and Machine Learning." ICLR 2021. [arXiv:2008.06996](https://arxiv.org/abs/2008.06996)
- Geva, Schuster, Berant & Levy 2021. "Transformer Feed-Forward Layers Are
  Key-Value Memories." EMNLP. [arXiv:2012.14913](https://arxiv.org/abs/2012.14913)
- Hoover et al. 2023. "Energy Transformer." NeurIPS.
  [arXiv:2302.07253](https://arxiv.org/abs/2302.07253)
- Hu, Yang, Wu, Xu, Chen & Liu 2023. "On Sparse Modern Hopfield Model."
  NeurIPS. [arXiv:2309.12673](https://arxiv.org/abs/2309.12673)
- Santos, Niculae, McNamee & Martins 2024. "Sparse and Structured Hopfield
  Networks." ICML. [arXiv:2402.13725](https://arxiv.org/abs/2402.13725)
