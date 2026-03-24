# Chapter 4: Mamba-3

Mamba-3 adds more structure to the selective SSM update and makes the recurrent
block more expressive.

The main additions are:

- rank-expanded channels
- BC normalization
- rotary or complex state mixing
- exponential-trapezoidal integration

This is not just a larger Mamba-2-style block. It changes both the recurrence
and the geometry of the state update.

## What Mamba-3 Is Trying To Do

Mamba-3 still wants to do the same broad job as a simpler Mamba-2-style block:

1. process the current token representation
2. update recurrent memory
3. read from that memory
4. return a residual output

In this repository, that full update lives inside
[`Mamba3Block`](../ssmlab/mamba/model.py). At the model level,
[`TinyMambaLM`](../ssmlab/mamba/model.py) stacks these blocks when
[`MambaConfig`](../ssmlab/mamba/model.py) sets `architecture == "mamba3"`.

What changes is how rich the update becomes.

The `mamba3` path tries to make the recurrent dynamics more expressive while
keeping the model in an SSM-style recurrent framework.

In code, this richer update shows up through extra projected terms, BC
normalization, rotary mixing, cached previous-sample state, and the
exponential-trapezoidal update loop inside
[`Mamba3Block`](../ssmlab/mamba/model.py).

## Shared Symbols

Notation used in this chapter:

- `x_t` for the token content entering the state update
- `z_t` for the gate or modulation stream
- `B_t` for write parameters
- `C_t` for read parameters
- `S_t` for the recurrent state
- `dt_t` for the positive step size
- `phi_t` for the accumulated phase
- `r` for the MIMO rank dimension

These names correspond directly to the shapes and comments inside
[`Mamba3Block`](../ssmlab/mamba/model.py).

## Step 1: Produce More Than One Kind Of Parameter

The block's input projection creates:

- content streams
- read and write vectors
- scalar recurrence controls
- rotation parameters

In the code this is the split into:

$$
(z_{\mathrm{base}}, x_{\mathrm{base}}, b_{\mathrm{shared}}, c_{\mathrm{shared}}, dt_{\mathrm{raw}}, \lambda_{\mathrm{raw}}, a_{\mathrm{raw}}, \theta_{\mathrm{raw}})
$$

Compared with `mamba2`, the block now has extra scalar controls:

- $\lambda_t^{\mathrm{raw}}$ for mixing between previous and current sample
- $a_t^{\mathrm{raw}}$ for the decay coefficient inside the exponential
- $\theta_t^{\mathrm{raw}}$ for rotary or complex state mixing

Code reference:

- `self.in_proj` in [`Mamba3Block`](../ssmlab/mamba/model.py)
- the `torch.split(...)` call that unpacks `z_base`, `x_base`, `b_shared`,
  `c_shared`, `dt_raw`, `lambda_raw`, `a_raw`, and `theta_raw`

## Step 2: Expand Into A Rank Dimension

The first major architectural addition is the MIMO rank axis.

The code builds:

$$
\begin{aligned}
x_{\mathrm{rank}}[b,t,h,p,r] &= x_{\mathrm{base}}[b,t,h,p] \, W_x[h,p,r] \\
z_{\mathrm{rank}}[b,t,h,p,r] &= z_{\mathrm{base}}[b,t,h,p] \, W_z[h,p,r]
\end{aligned}
$$

Interpretation:

- each hidden channel is expanded into `r` parallel subchannels
- those subchannels can participate differently in the recurrent update
- the output later collapses the rank axis back down

This is one source of extra expressiveness in the `mamba3` path.

Code reference:

- `self.x_rank_scale`, `self.z_rank_scale`, and `self.mimo_out` in
  [`Mamba3Block`](../ssmlab/mamba/model.py)
- the `x_rank = ...` and `z_rank = ...` constructions inside
  [`Mamba3Block`](../ssmlab/mamba/model.py)

## Step 3: Normalize B And C

The next major difference is BC normalization:

$$
\begin{aligned}
B_t &\leftarrow \frac{B_t}{\sqrt{\operatorname{mean}(B_t^2) + \varepsilon}} \\
C_t &\leftarrow \frac{C_t}{\sqrt{\operatorname{mean}(C_t^2) + \varepsilon}}
\end{aligned}
$$

Then the block adds head-specific learned biases.

Why this helps:

- it keeps read and write magnitudes more stable
- it reduces scale drift in the state update
- it lets heads specialize after normalization

This is a meaningful architectural choice, not just a numerical trick.

Code reference:

- [`rms_normalize`](../ssmlab/mamba/model.py)
- `self.b_bias` and `self.c_bias` in [`Mamba3Block`](../ssmlab/mamba/model.py)
- the `b = ...` and `c = ...` broadcasted per-head construction

## Step 4: Build Stable Scalar Controls

The block transforms raw scalar parameters into stable ranges:

$$
\begin{aligned}
dt_t &= \operatorname{softplus}(dt_t^{\mathrm{raw}} + b_{dt}) > 0 \\
\mathrm{blend}_t &= \sigma(\lambda_t^{\mathrm{raw}} + b_{\lambda}) \in (0, 1) \\
a_t &= -\operatorname{softplus}(a_t^{\mathrm{raw}} + b_a) < 0 \\
\theta_t &= \tanh(\theta_t^{\mathrm{raw}})
\end{aligned}
$$

These constraints matter:

- $dt_t > 0$ makes the time-step interpretation meaningful
- $\mathrm{blend}_t$ becomes a convex-style mixing coefficient
- $a_t < 0$ keeps the state-carry term contracting
- bounded $\theta_t$ keeps rotary updates under control

Code reference:

- `self.dt_bias`, `self.lambda_bias`, and `self.a_bias` in
  [`Mamba3Block`](../ssmlab/mamba/model.py)
- the `dt = ...`, `blend = ...`, `a = ...`, and `theta = ...` lines

## Step 5: Rotate The Read And Write Vectors

The `mamba3` path accumulates a phase:

$$
\phi_t = \phi_{t-1} + dt_t \theta_t
$$

and rotates adjacent channel pairs with:

$$
\begin{bmatrix}
x_{\mathrm{even}}' \\
x_{\mathrm{odd}}'
\end{bmatrix}
=
\begin{bmatrix}
\cos(\phi_t) & -\sin(\phi_t) \\
\sin(\phi_t) & \cos(\phi_t)
\end{bmatrix}
\begin{bmatrix}
x_{\mathrm{even}} \\
x_{\mathrm{odd}}
\end{bmatrix}
$$

In the code, this rotation is applied to the B and C vectors.

The best intuition is:

- adjacent channels are treated like real and imaginary parts of a complex value
- the rotation changes the orientation of the write and read directions over time
- this gives the recurrence a structured oscillatory or complex-valued flavor

This is a major conceptual difference from the simpler `mamba2` update.

Code reference:

- [`rotate_pairs`](../ssmlab/mamba/model.py)
- `cumulative_angles = ...`
- `rotated_b = rotate_pairs(...)`
- `rotated_c = rotate_pairs(...)`

## Step 6: Build The Exponential-Trapezoidal Coefficients

The block computes:

$$
\begin{aligned}
\alpha_t &= \exp(dt_t a_t) \\
\beta_t &= (1 - \mathrm{blend}_t) \, dt_t \, \alpha_t \\
\gamma_t &= \mathrm{blend}_t \, dt_t
\end{aligned}
$$

Interpretation:

- $\alpha_t$ controls how much old state survives
- $\beta_t$ weights the previous sample contribution
- $\gamma_t$ weights the current sample contribution

Because $a_t < 0$, the carry term $\alpha_t$ is contracting rather than
explosive.

Code reference:

- `alpha = torch.exp(...)`
- `beta = ...`
- `gamma = ...`
  inside [`Mamba3Block`](../ssmlab/mamba/model.py)

## Step 7: Use A Two-Sample State Update

The `mamba3` state update is:

$$
S_t
=
\alpha_t S_{t-1}
+ \beta_t \, \operatorname{outer}(B_{t-1}^{\mathrm{rot}}, x_{t-1})
+ \gamma_t \, \operatorname{outer}(B_t^{\mathrm{rot}}, x_t)
$$

This is the central idea of the block.

Compared with the Mamba-2 update:

- `mamba2` writes only the current sample into the state
- `mamba3` mixes previous and current samples in one update

That is why the code stores both `previous_x` and `previous_b`.

This is called exponential-trapezoidal because it combines:

- an exponentially carried old state
- a previous-sample term
- a current-sample term

So the update rule behaves more like a structured integration step than a
single one-point write.

Code reference:

- `previous_x` and `previous_b` state buffers in
  [`Mamba3Block`](../ssmlab/mamba/model.py)
- the two `torch.einsum(...)` calls that build the previous-sample and
  current-sample outer products

## Step 8: Read The State And Collapse Rank

After updating the state, the block reads it with the rotated `C_t` vectors:

$$
y_t^{\mathrm{rank}} = \langle S_t, C_t^{\mathrm{rot}} \rangle_{\mathrm{state}}
$$

Then it gates the result and collapses the rank axis:

$$
y_t[h,p] = \sum_r y_t^{\mathrm{rank}}[h,p,r] \, W_{\mathrm{out}}[h,p,r]
$$

So the full pattern is:

1. expand token content into a rank space
2. rotate the write and read directions
3. update the recurrent state with the trapezoidal rule
4. read the state back out
5. collapse rank into the normal hidden space

Code reference:

- `y_rank = torch.einsum(...)`
- `d_skip = torch.einsum(...)`
- `y_rank = y_rank * F.silu(z_rank[:, timestep])`
- `y_t = (y_rank * self.mimo_out.unsqueeze(0)).sum(dim=-1)`

## Why `mamba3` Deserves Its Own Chapter

The extra ideas in this path all interact:

- the rank dimension changes token expressiveness
- BC normalization changes state write and read behavior
- rotary mixing changes the geometry of the state update
- trapezoidal integration changes how information enters memory over time

Trying to treat all of that as a small extension of `mamba2` hides the most
important part of the design.

Compare with:

- [`Mamba2Block`](../ssmlab/mamba/model.py)

## When To Use `mamba3`

Use the `mamba3` path when you want:

- the richer architecture under study
- experiments with `mimo_rank`
- experiments with BC normalization and rotary mixing
- a more advanced recurrent block for pretraining and transfer experiments

Code reference:

- architecture selection in [`MambaConfig`](../ssmlab/mamba/model.py)
- block construction in [`TinyMambaLM`](../ssmlab/mamba/model.py)

## Good Experiments

Useful architecture experiments include:

- vary `mimo_rank`
- vary `state_dim`
- compare `mamba3` against matched `mamba2`
- pretrain with `mamba3` and fine-tune on the downstream demo

The important question is not just whether `mamba3` scores better. It is which
piece of the added structure actually changes the model's behavior.
