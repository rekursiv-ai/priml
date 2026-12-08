# Highway connections

Srivastava, Greff, Schmidhuber, "Highway Networks", arXiv:1505.00387.
He et al., "Deep Residual Learning for Image Recognition", arXiv:1512.03385.

## Notation

```
x                    ∈ ℝᵇ                      # layer input
f(x)                 ∈ ℝᵇ                      # layer transform, e.g. Linear → nonlinearity
σ(s)  = (1 + e⁻ˢ)⁻¹  ∈ (0,1)                   # elementwise
⊙                                              # elementwise product
```

## Highway

```
K                                  ∈ ℝᵇˣᵇ      # Linear operator
k     = σ(K x)                     ∈ (0,1)ᵇ    # transform gate
y     = k ⊙ f(x) + (1 − k) ⊙ x     ∈ ℝᵇ        # per channel: transform or carry
```

- `k → 0` copies `x` through, so gradients reach early layers.
- Bias `K` toward carry at init (paper: gate bias −1 to −3).

## ResNet

```
y     = f(x) + x                   ∈ ℝᵇ        # no gate
```

Highway, but:

1. del `K`; transform and carry weights both fixed at 1, not `k` and `1 − k`.
2. so `y` is not a convex mix: `‖y‖₂` can grow with depth.

He et al., arXiv:1603.05027 §3.1: gating the shortcut trained worse
than plain identity.

## Why the residual stream works

Stack `x_{l+1} = x_l + f_l(x_l)`, `l = 1..L`, with loss `L(x_L)`.

```
∂L/∂x_l       = ∂L/∂x_L · Π_{j≥l} (I + ∂f_j/∂x_j)
              ≈ ∂L/∂x_L                                    # when each ∂f_j/∂x_j is small
L(x_l + f_l)  ≈ L(x_l) + f_lᵀ ∂L/∂x_l                      # first order in the write
```

Every block sees about the final gradient, so training pushes each write
toward `f_l ∝ −∂L/∂x_L`: each block is one step of descent on the loss,
taken in the residual stream.

- Iterative refinement: blocks move features "along the negative gradient
  of loss as we go from one block to the next"; earlier blocks also learn
  representations (Jastrzębski et al., arXiv:1710.04773).
- Short paths: expanding the product gives `2ᴸ` paths; in a 110-layer
  ResNet most of the gradient comes from paths 10–34 blocks deep (Veit,
  Wilber, Belongie, arXiv:1605.06431). Residual nets avoid vanishing
  gradients by ensembling short paths, not by carrying the gradient through
  every layer.
- Consequence for attention: a transformer block's write is pushed toward
  `−∂L/∂x`, not toward descent on the head's own Hopfield energy
  ([hopfield.md](hopfield.md)).

## Related

| model                        | gate `k`        | transform `f(x)` | carry `x` |
|------------------------------|-----------------|------------------|-----------|
| ResNet                       | none (`1`, `1`) | `f(x)`           | `x`       |
| Highway                      | `σ(K x)`        | `f(x)`           | `x`       |
| GRU / minGRU, over time      | `uₜ`            | `h̃ₜ`             | `hₜ₋₁`    |
| Puffer minGRU, across layers | `kₜ = σ(K xₜ)`  | `hₜ`             | `xₜ`      |

GRU's update is a highway along time; Puffer adds one along depth
([mingru.md](mingru.md), Puffer).
