# Assignment 5 — Theory Answers

## 1. State values

The vocabulary is `{I, like, pizza}`. A state of length `k` has `3^k`
possible word sequences.

### 1.1 One-word and two-word states

One-word states:

`[I]`, `[like]`, `[pizza]`

Two-word states:

`[I,I]`, `[I,like]`, `[I,pizza]`, `[like,I]`, `[like,like]`,
`[like,pizza]`, `[pizza,I]`, `[pizza,like]`, `[pizza,pizza]`

### 1.2 Terminal states and non-zero rewards

There are `3^3 = 27` terminal three-word sequences. Exactly one sequence,
`[I,like,pizza]`, receives the reward `+10`; the other 26 receive `0`.

### 1.3 Values under the uniform policy

With `gamma = 1`, the value is the expected terminal reward. From a state that
matches the target prefix, each remaining required word is selected with
probability `1/3`:

- `V([]) = 10 × (1/3)^3 = 10/27 ≈ 0.3704`.
- `V([I]) = 10 × (1/3)^2 = 10/9 ≈ 1.1111`.
- `V([I,like]) = 10 × (1/3) = 10/3 ≈ 3.3333`.
- `V([I,pizza]) = 0`, because the final one-word action cannot complete
  `[I,like,pizza]`.

## 2. Q-learning update

The Q-learning update is

`Q(s,a) ← Q(s,a) + α [r + γ max_a′ Q(s′,a′) − Q(s,a)]`.

Here, `s = [I]`, `a = like`, `s′ = [I,like]`, `r = 0`, `α = 0.5`,
`γ = 1`, `Q(s,a) = 1.0`, and `max_a′ Q(s′,a′) = 2.0`.

`Q_new([I], like) = 1.0 + 0.5 × [0 + 1 × 2.0 − 1.0] = 1.5`.
