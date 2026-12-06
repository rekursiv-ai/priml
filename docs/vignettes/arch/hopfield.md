# Modern Hopfield network

Ramsauer et al., "Hopfield Networks is All You Need", arXiv:2008.02217v3,
§2–4. Code: [ml-jku/hopfield-layers](https://github.com/ml-jku/hopfield-layers).

Classic Hopfield, modern Hopfield, and attention are one majorization-
minimization (MM) step on `E(ξ) = −Φ(Xᵀξ) + (1/2β) ‖ξ‖²`. They differ in the
score function `Φ`, the domain `𝔽` of `ξ`, and the readout. Attention frees
the readout, and with it leaves the energy.

```
classic Hopfield   ξᵗ⁺¹ = sgn(X Xᵀ ξᵗ)                        # Φ = ½ ‖·‖², 𝔽 = {±1}ᶜ
modern Hopfield    ξᵗ⁺¹ = β X softmax(Xᵀ ξᵗ)                  # Φ = lse, 𝔽 = ℝᶜ
attention          ξᵗ⁺¹ = V X softmax(Xᵀ Kᵀ Q ξᵗ)             # free V: no E
```

## Notation

`X` holds stored patterns, not the layer input of [attention.md](attention.md).
State and stored patterns share width `c` (self-attention).

```
X = [x₁, …, x_L]     ∈ ℝᶜˣᴸ      # stored patterns (keys); L = sequence length
ξ                    ∈ ℝᶜ        # state (query); the only thing that changes
s = Xᵀξ              ∈ ℝᴸ        # score of each stored pattern
Φ                    : ℝᴸ → ℝ    # convex function of the scores
𝔽                    ⊆ ℝᶜ        # domain of ξ
β                    ∈ (0,∞)     # inverse weight on the norm penalty
lse(z) = log 1ᵀ exp(z)           # z ∈ ℝᴸ; exp elementwise
K, Q                 ∈ ℝᵏˣᶜ      # Linear operators; paper: W_Kᵀ, W_Qᵀ
V                    ∈ ℝᶜˣᶜ      # Linear operator; paper: W_K W_V, transposed
M = maxᵢ ‖xᵢ‖        ∈ ℝ         # largest pattern norm
```

## 1. Problem

```
ξ* = argmin_{ξ ∈ 𝔽}  E(ξ),     E(ξ) = −Φ(Xᵀξ) + (1/2β) ‖ξ‖²,     e.g. 𝔽 = {±1}ᶜ  or  𝔽 = ℝᶜ
```

## 2. Convexity

`Φ` convex, so it lies above its tangent at `ξᵗ`:

```
Φ(Xᵀξ)  ≥ Φ(Xᵀξᵗ) + (ξ − ξᵗ)ᵀ X ∇Φ(Xᵀξᵗ)
```

## 3. MM

Negate the tangent bound to get a majorizer of `E`, then minimize it
(Hunter & Lange 2004):

```
E(ξ)  ≤ U(ξ) = −Φ(Xᵀξᵗ) − (ξ − ξᵗ)ᵀ X ∇Φ(Xᵀξᵗ) + (1/2β) ‖ξ‖²,    U(ξᵗ) = E(ξᵗ)
ξᵗ⁺¹  = argmin_{ξ ∈ 𝔽} U(ξ) = argmin_{ξ ∈ 𝔽} (1/2β) ‖ξ‖² − ξᵀ X ∇Φ(Xᵀξᵗ)
      = sgn(X ∇Φ(Xᵀξᵗ))     if 𝔽 = {±1}ᶜ       # ‖ξ‖² = c is constant on the cube
      = β X ∇Φ(Xᵀξᵗ)        if 𝔽 = ℝᶜ          # ∇_ξ U = ξ/β − X ∇Φ(Xᵀξᵗ) = 0
E(ξᵗ⁺¹) ≤ U(ξᵗ⁺¹) ≤ U(ξᵗ) = E(ξᵗ)
```

- First `≤`: `U` majorizes `E`. Second: `ξᵗ⁺¹` minimizes `U`.

In terms of `∇_ξ E`, the update is a projected gradient step with step size `β`:

```
∇_ξ E(ξ)          = −X ∇Φ(Xᵀξ) + ξ/β
ξᵗ − β ∇_ξ E(ξᵗ)  = β X ∇Φ(Xᵀξᵗ)
ξᵗ⁺¹              = sgn(ξᵗ − β ∇_ξ E(ξᵗ))     if 𝔽 = {±1}ᶜ       # sgn = nearest corner
                  =     ξᵗ − β ∇_ξ E(ξᵗ)      if 𝔽 = ℝᶜ
```

- This sandwich is the concave–convex procedure (CCCP; Yuille & Rangarajan
  2003) and is Ramsauer et al. Thm 1. Thm 2: `ξᵗ` converges to a stationary
  point of `E`, or its limit set is a compact connected set of them.

## 4. EBM

Section 3 gives every update from `Φ` and `∇Φ` alone:

| `s` | `Φ(s)` | `∇Φ(s)` | `𝔽` | `ξᵗ⁺¹` | model | capacity |
|---|---|---|---|---|---|---|
| `Xᵀξ` | `½ sᵀs` | `s` | `{±1}ᶜ` | `sgn(X Xᵀ ξᵗ)` | classic Hopfield (Hopfield 1982) | `c / (4 log c)` all exact (McEliece et al. 1987); `≈ 0.138 c` with small errors (Amit et al. 1985) |
| `Xᵀ Kᵀ Q ξ` | `½ sᵀs` | `s` | `{±1}ᶜ` | `sgn(Qᵀ K X Xᵀ Kᵀ Q ξᵗ)` | classic Hopfield, parameterized | `≥` row 1 (proof a) |
| `Xᵀξ` | `½ sᵀs` | `s` | `ℝᶜ` | `β X Xᵀ ξᵗ` | power iteration | `≤ 1` (proof b) |
| `Xᵀξ` | `lse(s)` | `softmax(s)` | `{±1}ᶜ` | `sgn(X softmax(Xᵀ ξᵗ))` | binary modern Hopfield | `2^(c/2)` (Demircigil et al. 2017; note c) |
| `Xᵀξ` | `lse(s)` | `softmax(s)` | `ℝᶜ` | `β X softmax(Xᵀ ξᵗ)` | modern Hopfield (Ramsauer et al. 2020) | `≥ √p · γ^((c−1)/4)`, `ε`-retrieval (Ramsauer et al. Thm 3) |
| `Xᵀ Kᵀ Q ξ` | `lse(s)` | `softmax(s)` | `ℝᶜ` | `β Qᵀ K X softmax(Xᵀ Kᵀ Q ξᵗ)` | modern Hopfield, parameterized | `≥` row 5 (proof a) |
| `Xᵀξ` | `max_{p ∈ Δᴸ} pᵀs − ½ ‖p‖²` | `sparsemax(s)` | `ℝᶜ` | `β X sparsemax(Xᵀ ξᵗ)` | sparse modern Hopfield (Hu et al. 2023) | `O(√p · ζ^((c−1)/2))`, exact retrieval in one step (Santos et al. 2024, Prop. 3) |

Capacity is the number of random patterns on a sphere stored with
probability `1 − p` unless stated; `γ`, `ζ` are constants from each proof.

a. Parameterized `≥` unparameterized: with `k = c`, `K = Q = I` gives
   `s = Xᵀξ` and readout `X`, the unparameterized row. The max over `K, Q`
   is at least its value at `I`.
b. Power iteration `≤ 1`: `ξᵗ = βᵗ (X Xᵀ)ᵗ ξ⁰`. Write `ξ⁰` in the
   eigenbasis `u₁, u₂, …` of `X Xᵀ`, `λ₁ > λ₂ ≥ …`. Then
   `ξᵗ / ‖ξᵗ‖ → ±u₁` for every `ξ⁰` with `u₁ᵀξ⁰ ≠ 0`. One attracting
   direction, so at most one pattern is retrieved, and only if `xᵢ ∥ u₁`.
c. Demircigil et al. prove `2^(c/2)` for their dynamics, which flips one bit
   at a time by comparing energies; the synchronous `sgn` row is not
   covered by their proof.

- `sparsemax(s) = argmin_{p ∈ Δᴸ} ‖p − s‖²`, the Euclidean projection onto
  the simplex `Δᴸ` (Martins & Astudillo 2016); `Φ` is the convex conjugate
  of `½ ‖p‖²` on `Δᴸ`, so section 3 applies. Wrong patterns get exactly
  zero weight, so retrieval is exact, not `ε`-close; exact one-step
  retrieval holds when `Δᵢ ≥ 1/β` (Santos et al. 2024, Prop. 2, paper form).
- Parameterized rows: `X → Qᵀ K X` in section 3, so `s = Xᵀ Kᵀ Q ξ` and
  the readout is `Qᵀ K X`.
- On `{±1}ᶜ`, `‖ξ‖² = c`, so `β` drops out; `Φ = ½ sᵀs` gives the classic
  energy `−½ ξᵀ X Xᵀ ξ`, shifted.
- `½ sᵀs` on `ℝᶜ`: `E = −½ ξᵀ (X Xᵀ − β⁻¹ I) ξ` is bounded below only if
  `β ≤ 1/λ_max(X Xᵀ)`.
- `lse` on `{±1}ᶜ`: the log of the energy `−1ᵀ exp(Xᵀξ)` of Demircigil et
  al. (2017), which ends the polynomial line `−1ᵀ (Xᵀξ)ⁿ` of Krotov &
  Hopfield (2016).
- `lse` on `ℝᶜ`: bounded below for every `β`, since
  `lse(Xᵀξ) ≤ log L + maxᵢ xᵢᵀξ` grows linearly, the penalty quadratically.
- Larger `β`, weaker penalty: `ξ` grows, scores `Xᵀξ` grow, softmax
  sharpens, from averaging patterns toward retrieving one.
- `lse` over `½ ‖·‖²`: the quadratic sums every pattern, so wrong patterns
  add crosstalk; capacity `≈ 0.138 c` (Amit, Gutfreund & Sompolinsky 1985;
  McEliece et al. 1987). `lse` is a smooth max, so the best match dominates;
  capacity `2^(c/2)` binary (Demircigil et al. 2017), exponential in `c`
  continuous (Thm 3).
- Paper form: with `ξ = β ξ'`,
  `E(ξ) = β (−β⁻¹ log 1ᵀ exp(β Xᵀξ') + ½ ‖ξ'‖²)` and
  `ξ'ᵗ⁺¹ = X softmax(β Xᵀ ξ'ᵗ)` (eq. 2, 3). Sections below use this form.

## 5. Attn

Replace the readout `β Qᵀ` with a free `V`:

```
classic:  ξᵗ⁺¹ = sgn(V X Xᵀ Kᵀ Q ξᵗ)
modern:   ξᵗ⁺¹ = V X softmax(Xᵀ Kᵀ Q ξᵗ)            # attention (Vaswani et al. 2017)
```

- With `Qᵀ` or `β Qᵀ` (section 4) each update is the MM step of an `E`: an
  EBM.
- Free `V` is one extra degree of freedom; no `E` has this update as its MM
  step, so the energy does not explain it.
- `β` is absorbed into `V`; attention's `1/√k` is a scale on `Q`.
- Replacing `Qᵀ` in the tied readout `Qᵀ K X` gives `V K X`; with `V` free,
  `V K` is one matrix, written `V` (Ramsauer et al., p. 5: `W_K W_V`
  replaced by `W_V`). Paper eq. 10 maps with `X = Yᵀ`, `ξ = r`,
  `K = W_Kᵀ`, `Q = W_Qᵀ`, `V = W_Vᵀ`.
- Not causal; self-attention is the case `ξ = xⱼ` for each `j`.

Iterating the layer repeats the update with the same `X`:

- Tied: one `K, Q` for every step; Thm 1–2 apply.
- Untied: a stack with its own `K⁽ˡ⁾, Q⁽ˡ⁾, V⁽ˡ⁾` per layer `l` is the
  update unrolled with per-step weights: deep unfolding (Hershey, Le Roux &
  Weninger 2014). Thm 1–2 do not cover it.
- The link to unfolding is ours; Ramsauer et al. do not draw it.

## Fixed points

Paper form. Separation of pattern `i` from the rest decides which fixed point
is reached:

```
Δᵢ = xᵢᵀxᵢ − max_{j≠i} xᵢᵀxⱼ        ∈ ℝ         # eq. 5
```

| case | `softmax(β Xᵀξ')` | fixed point |
|---|---|---|
| no pattern separated | `≈ 1/L` | global mean of all `xᵢ` |
| a cluster separated from the rest | spread over the cluster | metastable: cluster mean |
| `xᵢ` well separated (large `βΔᵢ`) | `≈ onehot(i)` | `x*ᵢ ≈ xᵢ`: single-pattern retrieval |

Larger `β` makes metastable states smaller.

## Claims

Paper form; `f(ξ') = X softmax(β Xᵀξ')`.

- Capacity (Thm 3): `L ≥ √p · γ^((c−1)/4)` random patterns on a sphere of
  radius `K√(c−1)`, with probability `1 − p` (paper: `N`, `d`, and `c` for
  `γ`).
  - `γ ≥ 3.1546` at `β = 1, K = 3, c = 20, p = 0.001`.
  - `γ ≥ 1.3718` at `β = 1, K = 1, c = 75, p = 0.001`.
- One update (Thm 4):
  `‖f(ξ') − x*ᵢ‖ ≤ 2βLM²(L−1) exp(−β(Δᵢ − 2 max{‖ξ' − xᵢ‖, ‖x*ᵢ − xᵢ‖} M)) ‖ξ' − x*ᵢ‖`.
- Retrieval error (Thm 5): `‖xᵢ − x*ᵢ‖ ≤ 2e(L−1) M exp(−βΔᵢ)`.

Error falls exponentially in `βΔᵢ`, so one layer does the work of a
converged iteration.

## Three layers (§3)

| layer | stored `X` | state `ξ` | computes | stands in for |
|---|---|---|---|---|
| `Hopfield` | input or previous layer | input or previous layer | section 5 | self/cross attention |
| `HopfieldPooling` | input set | learned static query | section 5, `Q ξ` a weight | pooling, MIL, LSTM summary |
| `HopfieldLayer` | learned `X` (paper: `W_Kᵀ`) | input | `W softmax(β Xᵀ ξ)`, learned `W` (paper: `W_Vᵀ`) | fully connected layer, kNN, SVM, LVQ |

- `HopfieldPooling` emits one vector per learned query, so a variable-size
  set becomes a fixed-size one.
- `HopfieldLayer` holds `X` as weights: `L` hidden units with a softmax
  activation (Krotov & Hopfield 2020). `W` is free, not tied to `X`, so
  values can be targets: `xᵢ = (inputᵢ, labelᵢ)` gives a soft kNN.
- Extra knobs (§A.6): iterate the update, learn `β`, size `c` for
  capacity, normalize patterns.

## Results (§4)

| task | layer | result |
|---|---|---|
| BERT head analysis | `Hopfield` | low layers: global averaging; middle: large and small metastable; last: medium |
| MIL Tiger / Elephant / UCSB (AUC) | `HopfieldPooling` | 91.3 / 94.9 / 89.5, SOTA (Table 1) |
| MIL Fox (AUC) | `HopfieldPooling` | 64.05; MILES 73.8 wins |
| immune repertoire, ~300k instances | `HopfieldPooling` (DeepRC) | AUC 0.832; SVM 0.825 |
| UCI, 75 small datasets | `HopfieldLayer` | avg rank diff −3.92; SVM −3.23 (Table 2) |
| drug design SIDER / BACE | `HopfieldLayer` | 0.672 / 0.902, SOTA |

A BERT head's metastable size is `k`, the fewest softmax weights summing to
0.90; classes split `k̄` at `L/2`, `L/8`, `L/32`.

## Place in the memory family

```
classic Hopfield   S = X Xᵀ; read sgn(S ξ)               # operator row of memory.md: additive write, kᵢ = vᵢ = xᵢ
modern Hopfield    keep X; read β X softmax(Xᵀ ξ)        # "everything, exact" cell of memory.md: attention
```

- Classic capacity `≈ 0.138 c` is memory.md's limit: a linear operator
  holds about `c` pairs ([memory.md](memory.md)).
- The exponential interaction escapes that limit; the price is an `L · c`
  cache in place of a `c × c` state.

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
- Ramsauer et al. 2020. "Hopfield Networks is All You Need." ICLR 2021.
  [arXiv:2008.02217](https://arxiv.org/abs/2008.02217)
- Krotov & Hopfield 2020. "Large Associative Memory Problem in Neurobiology
  and Machine Learning." ICLR 2021. [arXiv:2008.06996](https://arxiv.org/abs/2008.06996)
- Hu, Yang, Wu, Xu, Chen & Liu 2023. "On Sparse Modern Hopfield Model."
  NeurIPS. [arXiv:2309.12673](https://arxiv.org/abs/2309.12673)
- Santos, Niculae, McNamee & Martins 2024. "Sparse and Structured Hopfield
  Networks." ICML. [arXiv:2402.13725](https://arxiv.org/abs/2402.13725)
