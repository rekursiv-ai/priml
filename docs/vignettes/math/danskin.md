# Danskin's theorem

Danskin's theorem says a max over a fixed set differentiates as if the
maximizer were frozen. It follows from two one-sided bounds:

1. freezing the old maximizer bounds the change from below, and,
2. freezing the new maximizer bounds it from above.

Danskin, "The Theory of Max-Min, with Applications", SIAM J. Appl. Math. 14
(1966), [doi:10.1137/0114053](https://doi.org/10.1137/0114053).

Let,

  ```
  P                               compact set
  g : P × ℝⁿ → ℝ                  continuous; g(p, ·) differentiable, ∇_z g continuous on P × ℝⁿ
  Φ(z)  ≝ max_{p ∈ P} g(p, z)
  p*(z) ≝ argmax_{p ∈ P} g(p, z)  assumed unique
  ```

and fix a direction `d ∈ ℝⁿ` and `t > 0`.

First, freeze the old maximizer `p*(z)`. It is feasible at `z + t d`, so

  ```
  Φ(z + t d) − Φ(z) ≥ g(p*(z), z + t d) − g(p*(z), z)
                    = t ∇_z g(p*(z), z)ᵀ d + o(t)
  ```

where the second step is the derivative of `g(p*(z), ·)` at `z`.

Second, freeze the new maximizer `pₜ ≝ p*(z + t d)`. It is feasible at `z`,
so `Φ(z) ≥ g(pₜ, z)`, and by the mean value theorem, for some `τ ∈ (0, t)`,

  ```
  Φ(z + t d) − Φ(z) ≤ g(pₜ, z + t d) − g(pₜ, z)
                    = t ∇_z g(pₜ, z + τ d)ᵀ d
  ```

As `t → 0`, `pₜ → p*(z)`: every limit point of `pₜ` maximizes `g(·, z)` by
continuity, and the maximizer is unique. With `∇_z g` continuous,
`∇_z g(pₜ, z + τ d) → ∇_z g(p*(z), z)`.

Hence, dividing both bounds by `t` and letting `t → 0`,

  ```
  lim_{t→0⁺} (Φ(z + t d) − Φ(z)) / t = ∇_z g(p*(z), z)ᵀ d
  ```

The directional derivative is linear in `d`, so

  ```
  ∇_z Φ(z) = ∇_z g(p*(z), z)
  ```

In words: differentiate `g` in `z` only, at the maximizer, and ignore how the
maximizer moves.

For example, let `P = ℙᴸ = {p ∈ ℝᴸ : p ≥ 0, Σⱼ pⱼ = 1}` and
`g(p, z) = p zᵀ + Ω(p)` with `Ω` strictly concave, so the maximizer is unique.
Then `∇_z g(p, z) = p` and

  ```
  ∇_z Φ(z) = argmax_{p ∈ ℙᴸ} p zᵀ + Ω(p)
  ```

With `Ω(p) = −Σⱼ pⱼ log pⱼ` this is `∇_z lse(z) = softmax(z)`; with
`Ω(p) = −½ ‖p‖²` it is `sparsemax(z)` (arch/hopfield.md).

Without uniqueness the same two bounds give the one-sided derivative
`max_{p ∈ P*(z)} ∇_z g(p, z)ᵀ d` over the set `P*(z)` of maximizers, which is
not linear in `d`. For example, `Ω = 0` gives `Φ(z) = maxⱼ zⱼ`: at a tie the
maximizers are the tied vertices, and `Φ` has a kink.

Regularity: the proof needs `P` compact (so maxima exist and `pₜ` has limit
points), `g` continuous (so limit points of `pₜ` are maximizers), `∇_z g`
continuous on `P × ℝⁿ` (for the mean value step and its limit), and a unique
maximizer at `z` (for linearity in `d`). Concavity is not needed.
