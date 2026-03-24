# Chapter 2: Mamba

Mamba is a family of selective state space architectures for sequence modeling.
It takes the efficiency and long-context friendliness of state space models and
makes them more suitable for practical neural sequence tasks, especially
language modeling.

The central idea is simple: older SSMs already offered recurrent memory and
scan-friendly computation, but their dynamics were often too fixed and too rigid
for language. Mamba keeps the SSM view of learned state evolution while making
the update selective, content-dependent, and easier to use inside a modern
neural block.

Historically, Mamba is the point where SSM ideas become much more usable as
general neural sequence blocks rather than remaining mostly a structured
recurrent modeling technique.

## Where Mamba Fits In The Story

The rough progression is:

1. classical state space models
2. structured SSMs adapted for long sequences
3. Mamba and selective state spaces
4. later Mamba-family variants such as Mamba-2 and Mamba-3

The key step is number 3.

## What Mamba Is Trying To Solve

Before Mamba, there was a clear tradeoff:

- classical and structured SSMs gave efficient recurrent memory
- Transformers gave highly expressive token-dependent interactions

The problem was that older SSM-style sequence models were often not flexible
enough for language, while Transformers were much more expensive because they
rely on attention over the sequence.

Mamba aims to close that gap. Broadly, the Mamba family tries to get:

- the recurrent efficiency of SSMs
- the content sensitivity needed for language
- strong long-context behavior
- a sequence computation that stays scan-friendly rather than attention-heavy

So the ambition is not merely "an SSM that works." It is an SSM-like neural
sequence block that is expressive enough to compete on practical language
modeling tasks.

Older SSMs already gave:

- recurrent memory
- long-range sequence modeling
- efficient scan-style computation

But they were still too rigid for many language tasks. Mamba's importance was
showing how to keep the SSM flavor while making the update content-aware enough
to behave much more like a useful neural sequence block.

## The Main Mamba Idea: Selective State Spaces

The central idea behind Mamba is selectivity.

Instead of using one fixed write, read, and step rule for every token, the model
lets the current token influence parts of the recurrence.

In this codebase, that idea shows up concretely in the per-token projections
inside [`Mamba2Block`](../ssmlab/mamba/model.py) and
[`Mamba3Block`](../ssmlab/mamba/model.py), where the current hidden state is
split into content, read, write, gate, and scalar control terms.

Conceptually, instead of:

$$
\begin{aligned}
h_t &= \bar{A} h_{t-1} + \bar{B} x_t \\
y_t &= \bar{C} h_t + D x_t
\end{aligned}
$$

you move toward something more like:

$$
\begin{aligned}
h_t &= \operatorname{update}(h_{t-1}, x_t; B_t, C_t, dt_t, \ldots) \\
y_t &= \operatorname{readout}(h_t, x_t)
\end{aligned}
$$

where some of the update parameters are now token-dependent.

This selective, token-dependent recurrence is the key conceptual jump from
generic SSM thinking to Mamba-style sequence modeling.

## Why Selectivity Matters

Language is not a stationary signal. Different tokens should affect memory in
different ways.

Examples:

- a name might need to be remembered for several steps
- punctuation might need only local impact
- some words should strongly update memory
- some words should mostly pass through

A fixed recurrence treats all steps too similarly. A selective recurrence lets
the model decide, token by token:

- how much to write
- how much to forget
- how much to read
- how much to pass through directly

That shift is one of the main reasons Mamba became a useful sequence modeling
architecture rather than just an interesting dynamical system.

## Core Ingredients Associated With Mamba

There are a few ideas people usually mean when they talk about Mamba-style
blocks.

## 1. Input-Dependent Parameters

Some of the recurrence parameters come from the current token representation.

In practice this often means the block projects the current hidden state into:

- content streams
- write vectors
- read vectors
- step sizes
- gates

Implementation reference:

- [`Mamba2Block`](../ssmlab/mamba/model.py): `in_proj` produces `z`, `x_branch`,
  `b_branch`, `c_branch`, and `dt`.
- [`Mamba3Block`](../ssmlab/mamba/model.py): `in_proj` produces `z_base`,
  `x_base`, `b_shared`, `c_shared`, `dt_raw`, `lambda_raw`, `a_raw`, and
  `theta_raw`.

## 2. Local Mixing Plus Recurrent Memory

Mamba blocks usually combine:

- a short convolutional path for local context
- a recurrent state update for long-range memory

This split is useful because not all sequence structure needs the same kind of
computation.

Short-range patterns:

- punctuation
- local syntax
- short token combinations

Long-range patterns:

- entities that need to be remembered
- structure that spans many steps
- information reused later in the sequence

Implementation reference:

- [`Mamba2Block`](../ssmlab/mamba/model.py) uses a depthwise convolution
  (`conv1d`) before the recurrent scan.
- [`Mamba3Block`](../ssmlab/mamba/model.py) focuses more on the recurrent update
  itself and does not have the same explicit local conv path in this educational
  implementation.

## 3. Gating

Mamba-style blocks typically include a gate that controls how much of the
recurrent readout should reach the output.

This matters because recurrent memory is useful, but not every token should
force that memory to dominate the residual stream.

Implementation reference:

- [`Mamba2Block`](../ssmlab/mamba/model.py) gates the readout with `z`.
- [`Mamba3Block`](../ssmlab/mamba/model.py) gates the rank-space readout with
  `z_rank`.

## 4. Scan-Friendly Computation

One of Mamba's attractions is that it keeps a scan-style sequence computation
instead of full attention.

That means:

- memory use can be more favorable than full attention
- the block remains fundamentally recurrent
- the architecture is still compatible with efficient sequential or scan-based
  implementations

In teaching implementations like this one, the scan may be written as an
explicit Python loop, but the conceptual shape is still that of a scan-friendly
recurrent block.

Implementation reference:

- both [`Mamba2Block`](../ssmlab/mamba/model.py) and
  [`Mamba3Block`](../ssmlab/mamba/model.py) perform the recurrent update in an
  explicit `for timestep in range(seq_len)` loop.

## Mamba As A Bridge

A useful way to think about Mamba is:

- it is not a Transformer
- it is not just a plain RNN
- it is not just a classical fixed linear SSM

It combines:

- SSM-style recurrent memory
- neural-network-style gating and projection
- token-dependent selectivity
- local convolutional mixing

That combination is why it became such an important sequence architecture.

## What The Later Variants Change

Once the basic Mamba idea is in place, later variants can change:

- how the state is parameterized
- how the update is discretized
- how read and write vectors are normalized
- whether extra rank or MIMO dimensions are introduced
- whether complex or rotary mixing is used

That is exactly what happens in the later chapters:

- Chapter 3 explains the simpler `Mamba-2` path
- Chapter 4 explains the richer `Mamba-3` path

Implementation reference:

- [`Mamba2Block`](../ssmlab/mamba/model.py) is the simpler selective update path.
- [`Mamba3Block`](../ssmlab/mamba/model.py) adds BC normalization, pair rotation,
  and trapezoidal state updates.

## What A Teaching Implementation Keeps And Simplifies

A teaching implementation like this one keeps the conceptual ingredients of
Mamba-family models:

- selective updates
- per-token projected recurrence parameters
- local mixing
- recurrent memory
- gating

But it simplifies the implementation for readability:

- explicit Python loops
- no fused kernels
- no optimized parallel scan implementation
- small CPU-friendly model sizes

So you should think of this as a teaching implementation of Mamba-family
ideas, not a full-performance reproduction of the original architecture stack.

Implementation reference:

- the stacked model wrapper is [`TinyMambaLM`](../ssmlab/mamba/model.py)
- generation is implemented in [`TinyMambaLM.generate`](../ssmlab/mamba/model.py)
- architecture selection happens through `MambaConfig.architecture` in
  [`MambaConfig`](../ssmlab/mamba/model.py)

## How To Read The Next Chapters

After this chapter, the reading path is:

1. Chapter 3 for the simpler `Mamba-2` path
2. Chapter 4 for the richer `Mamba-3` path
3. Chapters 5 and 6 for how the repository is organized and used

At that point the architecture progression becomes:

$$
\text{SSM foundations} \rightarrow \text{Mamba} \rightarrow \text{Mamba-2} \rightarrow \text{Mamba-3}
$$
