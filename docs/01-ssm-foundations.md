# Chapter 1: SSM Foundations

A state space model, or SSM, is a sequence model that carries a hidden state
forward over time and updates that state with a structured dynamical rule.
At each step, the current input changes the state, and the model reads from the
state to produce an output.

For language modeling, the useful intuition is that an SSM keeps a compact
memory of the past instead of storing the whole sequence explicitly. What makes
it different from a generic recurrent model is that the memory update is
organized into parts: one part controls how old state evolves, one part writes
new information into memory, and one part reads useful information back out.

## Why Sequence Models Need Memory

A sequence model processes tokens one after another. To predict the next token,
it needs some summary of what it has already seen.

Different families of models build that summary in different ways:

- RNNs keep a hidden state vector and update it every step.
- Transformers use attention to look back across the full history.
- State space models keep a recurrent hidden state, but they structure the
update so it behaves like a learned dynamical system.

You can think of an SSM as a model that carries forward a compact memory and
updates that memory with mathematically structured dynamics.

## Continuous-Time View

A classical linear state space model is often written as:

$$
\begin{aligned}
\frac{d h(t)}{d t} &= A h(t) + B x(t) 
y(t) &= C h(t) + D x(t)
\end{aligned}
$$

where:

- `x(t)` is the input
- `h(t)` is the hidden state
- `y(t)` is the output
- `A` controls how the state evolves on its own
- `B` injects the input into the state
- `C` reads the state back out
- `D` gives a direct input-to-output path

This viewpoint comes from dynamical systems and control theory.

## Discrete-Time View

Language models operate on discrete tokens, so the practical form is closer to:

$$
\begin{aligned}
h_t &= \bar{A} h_{t-1} + \bar{B} x_t 
y_t &= C_t h_t + D_t x_t
\end{aligned}
$$

The important part is that the model has a recurrence:

- it carries `h_{t-1}` forward
- it updates it with the current token `x_t`
- it produces an output `y_t`

In a plain linear SSM, these matrices may be fixed. In modern selective SSMs,
they can depend on the current token.

## How SSMs Differ From RNNs And Transformers

At a high level:

- an RNN keeps updating one hidden state with a generic neural recurrence
- a Transformer keeps the past activations around and uses attention to read
from them directly
- an SSM keeps a recurrent state too, but it gives that state a more explicit
dynamical structure

That makes SSMs feel like a middle ground between classical recurrent models
and attention-heavy models.

## SSMs vs Plain RNNs

A plain RNN is often written as:

$$
h_t = f(W_h h_{t-1} + W_x x_t + b)
$$

where one nonlinear update mixes the old state and current input together.

An SSM instead separates the update into clearer roles:

$$
h_t = \bar{A}*t h*{t-1} + \bar{B}_t x_t,\qquad y_t = C_t h_t + D_t x_t
$$

The difference is not only notation. It changes what kind of memory the model
can express and how we reason about it.

### 1. The memory update is more structured

In a plain RNN, one hidden-to-hidden matrix `W_h` does many jobs at once:

- it preserves old information
- it mixes hidden channels together
- it decides how quickly old information fades

In an SSM, those roles are pulled apart more explicitly:

- `A` controls how old state persists or decays
- `B` controls how the current token writes into memory
- `C` controls how memory is read back out
- `D` gives a direct path that bypasses long-term memory

So an SSM is still recurrent, but it is a more organized kind of recurrence.

### 2. Time scales are more explicit

Plain RNNs can remember or forget, but the mechanism is usually buried inside
repeated nonlinear hidden-state updates.

In SSMs, the carry term often looks like a decay:

$$
h_t \approx \exp(-dt_t A_t) h_{t-1} + \text{write}(x_t)
$$

This makes it natural to talk about short-lived and long-lived memory modes.
That is one reason SSMs are attractive for long sequences: they encode memory
as evolving state dynamics rather than only as generic hidden activations.

### 3. Stability is easier to reason about

Plain RNNs are notorious for exploding or vanishing behavior because they apply
a generic recurrence many times. LSTMs and GRUs improve that with gates, but
the underlying recurrence is still fairly unconstrained.

SSMs often build stability into the parameterization itself:

- decay terms are forced to contract rather than grow
- step sizes such as `dt` are forced positive
- the recurrence is designed around controlled state evolution

That does not make optimization trivial, but it gives the model a cleaner
numerical story than a plain recurrent matrix multiply.

### 4. SSMs are still compressed-memory models

This is an important limit.

Like RNNs, SSMs summarize the past into a finite hidden state. They do not keep
all previous token representations available for exact lookup.

So compared with a plain RNN:

- SSMs usually have a better inductive bias for long-range sequential memory
- SSMs are more interpretable in terms of writes, reads, and decay
- SSMs are still lossy summaries of history rather than perfect storage

## SSMs vs Transformers

A causal Transformer layer is built around attention:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right)V
$$

This means the current token can compare itself against many earlier tokens and
build an output by mixing their stored representations.

An SSM does not do that. It does not revisit the raw history token by token.
Instead, it updates one recurrent state and reads from that compressed state.

### 1. Transformers use explicit pairwise interactions

In a Transformer, token `t` can directly interact with token `j` through an
attention weight. That gives a very flexible form of content-based retrieval.

This is powerful because the model can learn behaviors like:

- "look back for the subject of this verb"
- "find the matching opening bracket"
- "copy a token from far earlier in the sequence"

In an SSM, those interactions are indirect. Earlier tokens first change the
state, then the current token reads from that state. So the past is available
only through the compressed recurrent memory, not through a direct token-token
lookup table.

### 2. Transformers store history differently

During training, a Transformer effectively materializes interactions across the
sequence. During autoregressive inference, it typically stores key/value caches
for previous tokens.

That means its memory footprint grows with context length.

An SSM instead carries a fixed-size recurrent state per layer or head. Once a
token has been absorbed into the state, the model no longer needs to keep the
full token representation around.

So the memory tradeoff is:

- Transformer: richer direct access to the past, but memory grows with sequence length
- SSM: compressed recurrent memory, so memory can stay much more constant with length

### 3. The compute pattern is different

For sequence length `L`:

- full attention has an `L x L` interaction pattern
- a recurrent SSM update is conceptually one state update per step

This usually leads to:

- Transformers being very flexible but expensive for long contexts
- SSMs being more scan-like and often more favorable for long rolling sequences

One subtle point matters here: a plain RNN is also sequential, but many modern
SSMs have enough linear structure that specialized scan kernels can accelerate
training. That is different from a generic nonlinear RNN recurrence.

In this repository, the scan is written explicitly in Python for clarity, so
you will not see those optimized kernels here. The conceptual distinction still
matters.

### 4. The inductive bias is different

Transformers treat sequence modeling as repeated content-based routing between
tokens. SSMs treat it more like a learned dynamical system with controlled
state evolution.

That means SSMs often have a stronger built-in bias toward:

- streaming updates
- continuous or decaying memory
- compact state carried across long contexts

Transformers often have a stronger built-in bias toward:

- direct retrieval from specific prior tokens
- rich pairwise comparisons
- flexible token-token interaction patterns

Neither bias is universally better. They are different tools.

## A Practical Summary

If you want the shortest mental model:

- an RNN says "keep a hidden vector and update it"
- a Transformer says "store the sequence and attend over it"
- an SSM says "carry forward a state that evolves with structured dynamics"

In practice, that means:

- SSMs are closer to RNNs in that they use recurrent compressed memory
- SSMs are closer to Transformers in that modern versions add gating,
token-dependent parameters, and stronger sequence modeling capacity
- Mamba-like models try to keep recurrent efficiency while becoming expressive
enough for language tasks where older SSMs and plain RNNs struggled

## The Core SSM Ingredients

When reading Mamba code, the same symbols come up repeatedly.

## `A`

`A` controls how existing memory evolves between steps.

Intuition:

- large negative values forget quickly
- smaller negative values remember longer

In discrete updates, `A` usually appears inside an exponential decay term.

## `B`

`B` controls how the current token writes into the state.

If `B` is large in some direction, that part of the current token affects memory
more strongly.

## `C`

`C` controls how the hidden state is read back out into an output.

You can think of it as asking: which parts of the state matter for the current
output?

## `D`

`D` provides a direct path from input to output. This helps because not all
information needs to go through long-lived memory.

## `dt`

`dt` is the step size. In continuous-time intuition, it controls how far the
system moves forward between observations.

In practice, it affects the strength of decay and update terms. Mamba-style
implementations usually force it to be positive with `softplus`.

## Selectivity

The classical SSM view uses fixed `A`, `B`, and `C`. Mamba-style models make the
update more expressive by letting some of these quantities depend on the
current token.

That means the model is not just applying the same recurrence every step. It is
changing its memory behavior depending on content.

This is one of the main conceptual jumps from older structured SSMs to
Mamba-like language models.

## From Vector State To Matrix State

In this repository, the recurrent state is not just a single vector per head.
It is a small matrix.

For the Mamba-2-style block, one head stores:

$$
S_t \in \mathbb{R}^{\text{headdim} \times \text{statedim}}
$$

This lets the model write a rank-1 update:

$$
u_t B_t^\top
$$

So instead of only adding one vector to memory, the model writes a small matrix
that couples token channels with state channels.

## Why Convolution Shows Up

Mamba-style blocks typically include a short convolutional path before the
recurrent update.

Why:

- the SSM handles long-range sequential memory
- the convolution handles short-range local mixing

That gives the model both local pattern extraction and recurrent memory.

## Why Gating Shows Up

The blocks in this repo also compute gating tensors such as `z_t`.

Gates help the model control when a recurrent readout should matter and when it
should be suppressed. This is part of what makes modern SSM blocks much more
usable for language modeling than a plain linear recurrence.

## What This Repository Simplifies

This repo is deliberately educational, so it leaves out many implementation
optimizations found in serious Mamba systems.

Important simplifications:

- the recurrent scan is written explicitly in Python
- there are no fused kernels
- there is no fast parallel scan kernel
- generation re-runs the full forward pass on the growing sequence
- the code prioritizes readability over throughput

That means the repo is well suited for learning, debugging, and small
experiments, but it is not a benchmark-quality implementation.

## How To Read The Code After This

Once these ideas feel familiar, move to:

1. `ssmlab/mamba/model.py` for the actual block implementation
2. `docs/02-mamba.md` for the conceptual jump from SSMs to Mamba
3. `docs/03-mamba-2.md` for the simpler selective state update path
4. `docs/04-mamba-3.md` for the richer Mamba-3-style recurrence
5. `docs/06-project-workflows.md` for how the repo is used in practice

