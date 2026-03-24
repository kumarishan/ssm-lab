# Chapter 3: Mamba-2

Mamba-2 is a simpler selective state space architecture that keeps the main
Mamba idea, token-dependent recurrent updates, in a form that is relatively easy
to read and reason about.

It is a good architecture to study because it already contains the essential
ingredients of a practical Mamba-family block:

- a learned recurrent state
- token-dependent read and write parameters
- a positive step size controlling decay
- local convolutional mixing
- gating and residual integration

Compared with later variants, the update rule is still compact enough to follow
line by line without losing sight of the recurrence.

## What The Block Is Trying To Do

At a high level, the block needs to do five things:

1. take in the current hidden representation
2. mix a little short-range local context
3. decide how to update recurrent memory
4. read useful information back from that memory
5. return a residual output to the language model stack

In this repository, those five steps happen inside
[`Mamba2Block`](../ssmlab/mamba/model.py). At the model level,
[`TinyMambaLM`](../ssmlab/mamba/model.py) stacks these blocks when
[`MambaConfig`](../ssmlab/mamba/model.py) sets `architecture == "mamba2"`.

The key point is that the memory update is selective. The model does not use the
same fixed write and read rule at every token. Instead, the current token helps
define the write vector, read vector, gate, and step size.

In code, all of those per-token quantities are produced by the `in_proj` layer
inside [`Mamba2Block`](../ssmlab/mamba/model.py).

## Shared Symbols

Notation used in this chapter:

- `x_t` is the token representation entering the block
- `u_t` is the content stream that enters the state update
- `B_t` is the write vector
- `C_t` is the read vector
- `dt_t` is the positive step size
- `z_t` is the output gate
- `S_t` is the recurrent state

## Step 1: Normalize The Residual Stream

The block begins by applying `RMSNorm`.

Conceptually:

$$
x_t^{\mathrm{norm}} = \operatorname{RMSNorm}(x_t)
$$

This keeps the magnitude of the hidden activations controlled before the larger
projection into the SSM parameters.

Code reference:

- [`RMSNorm`](../ssmlab/mamba/model.py)
- `self.norm` inside [`Mamba2Block`](../ssmlab/mamba/model.py)

## Step 2: Project Into SSM Parameters

The input projection computes:

$$
(z_t, u_t, B_t, C_t, dt_t) = \operatorname{in\_proj}(x_t^{\mathrm{norm}})
$$

Each part has a clear role:

- `u_t` is the content to be written into memory
- `B_t` decides how that content writes into the state
- `C_t` decides how the state is read back out
- `dt_t` controls the strength of decay
- `z_t` gates the final output

This is the point where the block becomes selective. The current token is not
just data flowing through a fixed recurrence. It is also producing the
parameters that control the recurrence.

Code reference:

- `self.in_proj` in [`Mamba2Block`](../ssmlab/mamba/model.py)
- the `torch.split(...)` call that unpacks `z`, `x_branch`, `b_branch`,
  `c_branch`, and `dt`

## Step 3: Add Local Mixing With Depthwise Convolution

Before entering the recurrent scan, the content stream goes through a depthwise
convolution followed by `SiLU`.

Conceptually:

$$
u_t \leftarrow \operatorname{SiLU}\!\left(\operatorname{DepthwiseConv}(u_{1:t})\right)
$$

Why this matters:

- the convolution handles short-range local patterns
- the recurrent state handles carried sequential memory

This combination is part of what makes Mamba-style blocks effective for language
without relying on attention.

Code reference:

- `self.conv1d` in [`Mamba2Block`](../ssmlab/mamba/model.py)
- the `F.silu(...)` activation applied to `x_branch`

## Step 4: Organize The State Per Head

For one head, the recurrent state is:

$$
S_t \in \mathbb{R}^{\text{head\_dim} \times \text{state\_dim}}
$$

So the state is a small matrix, not a single vector.

That choice matters because the update writes a rank-1 matrix:

$$
u_t B_t^\top
$$

This is more expressive than adding just one vector to memory.

The dimensions involved here come from
[`MambaConfig`](../ssmlab/mamba/model.py), especially `head_dim` and
`state_dim`.

Code reference:

- `self.num_heads`, `self.head_dim`, and `self.state_dim` in
  [`Mamba2Block`](../ssmlab/mamba/model.py)
- `state = x.new_zeros(...)` inside [`Mamba2Block`](../ssmlab/mamba/model.py)

## Step 5: Compute Decay

The block forces the step size to be positive:

$$
dt_t = \operatorname{softplus}(dt_t^{\mathrm{raw}} + b_{dt})
$$

and uses learned decay rates `A` to form:

$$
\mathrm{decay}_t = \exp(-dt_t A)
$$

Interpretation:

- larger $dt_t$ means more aggressive forgetting
- larger $A$ means faster decay for that state channel

This is the discrete-time form of the continuous-time intuition from Chapter 1.

Code reference:

- `self.A_log` and `self.dt_bias` in [`Mamba2Block`](../ssmlab/mamba/model.py)
- `dt = F.softplus(...)`
- `decay_rates = torch.exp(self.A_log)`

## Step 6: Update The State

The Mamba-2-style state update is:

$$
S_t = S_{t-1} \odot \mathrm{decay}_t + u_t B_t^\top
$$

This has two parts:

- $S_{t-1} \odot \mathrm{decay}_t$
  carries old memory forward while gradually forgetting it
- $u_t B_t^\top$
  writes the current token into memory as a structured rank-1 update

This is the core recurrence of the block.

Code reference:

- the recurrent `for timestep in range(seq_len)` loop in
  [`Mamba2Block`](../ssmlab/mamba/model.py)
- `state = state * decay.unsqueeze(2) + b_t.unsqueeze(2) * u_t.unsqueeze(-1)`

## Step 7: Read The State Back Out

After updating the memory, the block computes:

$$
\begin{aligned}
y_t &= \sum_{\text{state}} (S_t \odot C_t) + D \odot u_t \\
\mathrm{out}_t &= y_t \odot z_t
\end{aligned}
$$

Interpretation:

- $\sum_{\text{state}} (S_t \odot C_t)$ is the recurrent readout
- $D \odot u_t$ is a direct path from input content to output
- $z_t$ decides how much of the result should pass through

This direct path is important. Not every useful feature should have to travel
through long-lived memory first.

Code reference:

- `self.D` in [`Mamba2Block`](../ssmlab/mamba/model.py)
- `y_t = (state * c_t.unsqueeze(2)).sum(dim=-1) + self.D.unsqueeze(0) * u_t`
- `outputs.append(y_t * z_heads[:, timestep])`

## Why Mamba-2 Is A Good Learning Architecture

This block already contains the most important ideas:

- token-dependent write parameters
- token-dependent read parameters
- token-dependent step size
- local convolution plus recurrent memory
- residual integration into a language model stack

But it is still compact enough to read from top to bottom without losing the
thread of the recurrence.

Implementation summary:

- one projection
- one local convolution path
- one per-head state matrix
- one simple selective update rule

## What It Leaves Out Compared With Mamba-3

A Mamba-2-style block does not include:

- BC normalization
- rotary or complex state mixing
- exponential-trapezoidal integration
- rank-expanded MIMO channels

That is why the next chapter exists. `Mamba3Block` is not just "more of the same". It
changes the structure of the update rule itself.

Compare with:

- [`Mamba3Block`](../ssmlab/mamba/model.py)

## When To Use `mamba2`

Use the `mamba2` path when you want:

- the clearest baseline for understanding the code
- a simpler recurrence to modify
- a sanity-check architecture before adding more complexity
- a cleaner comparison point for `mamba3`

Code reference:

- architecture selection in [`MambaConfig`](../ssmlab/mamba/model.py)
- block construction in [`TinyMambaLM`](../ssmlab/mamba/model.py)

## Good Experiments

Once you understand the block, useful experiments are:

- vary `state_dim`
- vary `head_dim`
- vary the convolution kernel width
- compare `mamba2` with matched-size `mamba3`

The point of these experiments is not only benchmark score. It is to develop
architectural intuition for how the recurrent memory behaves.
