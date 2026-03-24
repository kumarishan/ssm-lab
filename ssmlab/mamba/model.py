"""Educational Mamba-style language model blocks used for SPO extraction."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MambaConfig:
    """Hyperparameters shared by both the Mamba-2 and Mamba-3 variants."""

    vocab_size: int
    architecture: str = "mamba3"
    d_model: int = 128
    n_layers: int = 4
    expand: int = 2
    head_dim: int = 16
    state_dim: int = 16
    conv_kernel: int = 4
    dropout: float = 0.1
    mimo_rank: int = 1
    bc_norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.architecture not in {"mamba2", "mamba3"}:
            raise ValueError("architecture must be 'mamba2' or 'mamba3'")
        if self.mimo_rank < 1:
            raise ValueError("mimo_rank must be at least 1")

    def to_dict(self) -> dict[str, int | float | str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, state: dict[str, int | float | str]) -> "MambaConfig":
        payload = dict(state)
        payload.setdefault("architecture", "mamba2")
        payload.setdefault("mimo_rank", 1)
        payload.setdefault("bc_norm_eps", 1e-5)
        return cls(**payload)


class RMSNorm(nn.Module):
    """A lightweight normalization layer that rescales by RMS magnitude only."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight
        # Unlike LayerNorm, this does not subtract the mean; it only rescales
        # the vector magnitude and then applies a learned per-channel gain.
        scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * scale * self.weight


def rms_normalize(x: torch.Tensor, dim: int, eps: float) -> torch.Tensor:
    """Functional RMS normalization for tensors that do not need learnable weights."""

    # rms_normalize(x) = x / sqrt(mean(x^2, dim=dim) + eps)
    return x * torch.rsqrt(x.pow(2).mean(dim=dim, keepdim=True) + eps)


def rotate_pairs(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Apply a 2D rotation to each adjacent channel pair."""

    squeeze_rank = False
    if x.dim() == angles.dim():
        x = x.unsqueeze(-1)
        squeeze_rank = True

    pair_dim = x.size(-2) // 2
    x_pairs = x.reshape(*x.shape[:-2], pair_dim, 2, x.shape[-1])
    even = x_pairs[..., 0, :]
    odd = x_pairs[..., 1, :]
    cos = torch.cos(angles).unsqueeze(-1)
    sin = torch.sin(angles).unsqueeze(-1)
    # For each adjacent pair (x_even, x_odd), apply the 2x2 rotation matrix
    #
    # [x_even']   [ cos(theta)  -sin(theta)] [x_even]
    # [x_odd' ] = [ sin(theta)   cos(theta)] [x_odd ]
    #
    # This is the real-valued equivalent of multiplying a complex number by
    # exp(i * theta), which is why it is useful for the Mamba-3 recurrence.
    rot_even = even * cos - odd * sin
    rot_odd = even * sin + odd * cos
    rotated = torch.stack((rot_even, rot_odd), dim=-2).reshape_as(x)

    if squeeze_rank:
        rotated = rotated.squeeze(-1)
    return rotated


class Mamba2Block(nn.Module):
    """Small, readable approximation of a Mamba-2 residual block."""

    def __init__(
        self,
        d_model: int,
        expand: int,
        head_dim: int,
        state_dim: int,
        conv_kernel: int,
        dropout: float,
    ) -> None:
        super().__init__()
        hidden_dim = d_model * expand
        if hidden_dim % head_dim != 0:
            raise ValueError("d_model * expand must be divisible by head_dim")

        self.hidden_dim = hidden_dim
        self.num_heads = hidden_dim // head_dim
        self.head_dim = head_dim
        self.state_dim = state_dim

        self.norm = RMSNorm(d_model)
        self.in_proj = nn.Linear(
            d_model,
            hidden_dim + (hidden_dim + 2 * self.num_heads * state_dim) + self.num_heads,
        )
        # Conv covers x, B, and C together (the "xBC" tensor), matching the
        # reference implementation where all three share the same local context
        # mixing before the recurrent scan.
        xbc_dim = hidden_dim + 2 * self.num_heads * state_dim
        self.conv1d = nn.Conv1d(
            xbc_dim,
            xbc_dim,
            kernel_size=conv_kernel,
            padding=conv_kernel - 1,
            groups=xbc_dim,
        )
        self.out_proj = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)

        # Mamba-2 constrains A to scalar-times-identity: one scalar per head,
        # not one per (head, state) slot.  Shape: (num_heads,).
        base = torch.arange(1, self.num_heads + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(base))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_heads))
        self.D = nn.Parameter(torch.ones(self.num_heads, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        residual = x
        x = self.norm(x)

        # One projection produces all per-token quantities needed by the block.
        # z gates the final output; xBC is the concatenated x/B/C tensor that
        # goes through the shared depthwise conv; dt controls the state decay.
        projected = self.in_proj(x)
        xbc_dim = self.hidden_dim + 2 * self.num_heads * self.state_dim
        z, xbc, dt = torch.split(
            projected,
            [self.hidden_dim, xbc_dim, self.num_heads],
            dim=-1,
        )

        # Depthwise convolution mixes local context for x, B, and C together,
        # then SiLU is applied to the whole xBC block before splitting.
        xbc = self.conv1d(xbc.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        xbc = F.silu(xbc)
        z = F.silu(z)

        x_branch, b_branch, c_branch = torch.split(
            xbc,
            [self.hidden_dim, self.num_heads * self.state_dim, self.num_heads * self.state_dim],
            dim=-1,
        )

        x_heads = x_branch.view(batch_size, seq_len, self.num_heads, self.head_dim)
        z_heads = z.view(batch_size, seq_len, self.num_heads, self.head_dim)
        b_branch = b_branch.view(batch_size, seq_len, self.num_heads, self.state_dim)
        c_branch = c_branch.view(batch_size, seq_len, self.num_heads, self.state_dim)
        # dt_t = softplus(raw_dt_t + bias) > 0
        # A_log stores log(A) for a scalar per head; actual decay rate is exp(A_log).
        # The per-step state decay is: decay_t = exp(-dt_t * A)  (scalar, broadcast
        # over all state_dim slots — Mamba-2's scalar-times-identity constraint).
        dt = F.softplus(dt + self.dt_bias) + 1e-4
        decay_rates = torch.exp(self.A_log) + 1e-4  # shape: (num_heads,)
        decay = torch.exp(-dt * decay_rates)

        state = x.new_zeros(batch_size, self.num_heads, self.head_dim, self.state_dim)
        outputs = x.new_empty(batch_size, seq_len, self.num_heads, self.head_dim)

        for timestep in range(seq_len):
            # For one head, the state is a matrix S_t in R^(head_dim x state_dim).
            # The update is the standard selective SSM write/read pattern:
            #
            # S_t = S_{t-1} * decay_t + u_t outer B_t
            # y_t = sum_state(S_t * C_t) + D * u_t
            # out_t = y_t * z_t
            #
            # decay_t is a scalar per head (alpha_t = exp(-dt_t * A)), broadcast
            # across both head_dim and state_dim axes of S_t.
            u_t = x_heads[:, timestep]
            b_t = b_branch[:, timestep]
            c_t = c_branch[:, timestep]

            state = state * decay[:, timestep].unsqueeze(-1).unsqueeze(-1) + b_t.unsqueeze(2) * u_t.unsqueeze(-1)
            y_t = (state * c_t.unsqueeze(2)).sum(dim=-1) + self.D.unsqueeze(0) * u_t
            outputs[:, timestep] = y_t * z_heads[:, timestep]

        y = outputs.reshape(batch_size, seq_len, self.hidden_dim)
        y = self.out_proj(y)
        return residual + self.dropout(y)


class Mamba3Block(nn.Module):
    """Educational Mamba-3-style block with rotary state mixing and optional MIMO rank."""

    def __init__(
        self,
        d_model: int,
        expand: int,
        head_dim: int,
        state_dim: int,
        dropout: float,
        mimo_rank: int,
        bc_norm_eps: float,
    ) -> None:
        super().__init__()
        # hidden_dim is the expanded channel count processed inside the block
        # before projecting back down to d_model.
        hidden_dim = d_model * expand
        if hidden_dim % head_dim != 0:
            raise ValueError("d_model * expand must be divisible by head_dim")
        if state_dim % 2 != 0:
            raise ValueError("Mamba-3 requires an even state_dim for paired rotary channels")

        self.hidden_dim = hidden_dim
        self.num_heads = hidden_dim // head_dim
        self.head_dim = head_dim
        self.state_dim = state_dim
        self.mimo_rank = mimo_rank
        self.bc_norm_eps = bc_norm_eps
        # Rotary mixing treats each adjacent channel pair as one complex number,
        # so only half of state_dim independent angles are needed.
        self.rotary_dim = state_dim // 2

        self.norm = RMSNorm(d_model)
        # The input projection packs all per-token quantities into one matrix multiply:
        #
        # 2 * hidden_dim         -> z_base, x_base
        # 2 * state_dim * rank   -> shared B_t, shared C_t
        # 3 * num_heads          -> dt_t, lambda_t, a_t
        # num_heads * rotary_dim -> theta_t
        self.in_proj = nn.Linear(
            d_model,
            (2 * hidden_dim) + (2 * state_dim * mimo_rank) + (3 * self.num_heads) + (self.num_heads * self.rotary_dim),
        )
        self.out_proj = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)

        # Scale rank-space parameters by 1 / sqrt(rank) so the summed rank channels
        # do not grow with mimo_rank at initialization time.
        scale = 1.0 / (mimo_rank**0.5)
        # W_x and W_z lift one hidden channel into `mimo_rank` parallel channels.
        self.x_rank_scale = nn.Parameter(torch.randn(self.num_heads, head_dim, mimo_rank) * scale)
        self.z_rank_scale = nn.Parameter(torch.randn(self.num_heads, head_dim, mimo_rank) * scale)
        # W_out collapses the rank axis back into the normal hidden representation.
        self.mimo_out = nn.Parameter(torch.randn(self.num_heads, head_dim, mimo_rank) * scale)

        # Head-specific biases let each head specialize its B/C vectors and scalar
        # recurrence parameters even though some raw values are shared across heads.
        self.b_bias = nn.Parameter(torch.zeros(self.num_heads, state_dim, 1))
        self.c_bias = nn.Parameter(torch.zeros(self.num_heads, state_dim, 1))
        self.dt_bias = nn.Parameter(torch.zeros(self.num_heads))
        self.lambda_bias = nn.Parameter(torch.zeros(self.num_heads))
        self.a_bias = nn.Parameter(torch.ones(self.num_heads))
        # State-independent skip path. In the MIMO view this maps the rank-space
        # input X_t[p, :] directly into the rank-space output Y_t[p, :].
        d_init = torch.eye(self.mimo_rank).unsqueeze(0).repeat(self.num_heads, 1, 1)
        self.D = nn.Parameter(d_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Shape legend used below:
        # b = batch, t = sequence position, h = head, p = head_dim position,
        # n = state dimension, r = mimo rank
        batch_size, seq_len, _ = x.shape
        residual = x
        x = self.norm(x)

        # Split the projection into token content, state write/read parameters, and
        # recurrence controls (step size, blending, decay, and rotary angles).
        projected = self.in_proj(x)
        z_base, x_base, b_shared, c_shared, dt_raw, lambda_raw, a_raw, theta_raw = torch.split(
            projected,
            [
                self.hidden_dim,
                self.hidden_dim,
                self.state_dim * self.mimo_rank,
                self.state_dim * self.mimo_rank,
                self.num_heads,
                self.num_heads,
                self.num_heads,
                self.num_heads * self.rotary_dim,
            ],
            dim=-1,
        )
        # Shapes after splitting:
        # z_base, x_base    : [b, t, h * p]
        # b_shared, c_shared: [b, t, n * r]
        # dt_raw, lambda_raw, a_raw: [b, t, h]
        # theta_raw         : [b, t, h * (n / 2)]

        # Lift each hidden channel into an extra rank dimension. With mimo_rank = r,
        # each token now carries r parallel channels per head position instead of 1.
        #
        # x_rank[b,t,h,p,r] = x_base[b,t,h,p] * W_x[h,p,r]
        # z_rank[b,t,h,p,r] = z_base[b,t,h,p] * W_z[h,p,r]
        x_rank = x_base.view(batch_size, seq_len, self.num_heads, self.head_dim, 1) * self.x_rank_scale.unsqueeze(0).unsqueeze(0)
        z_rank = z_base.view(batch_size, seq_len, self.num_heads, self.head_dim, 1) * self.z_rank_scale.unsqueeze(0).unsqueeze(0)
        z_rank = F.silu(z_rank)

        # Reshape the shared B/C tensors into explicit [state_dim, rank] form.
        b_shared = b_shared.view(batch_size, seq_len, self.state_dim, self.mimo_rank)
        c_shared = c_shared.view(batch_size, seq_len, self.state_dim, self.mimo_rank)
        # BC normalization keeps the read/write vectors at roughly unit RMS:
        #
        # B_t <- B_t / sqrt(mean(B_t^2) + eps)
        # C_t <- C_t / sqrt(mean(C_t^2) + eps)
        #
        # The learned biases then let each head shift these normalized vectors.
        b_shared = rms_normalize(b_shared, dim=-2, eps=self.bc_norm_eps)
        c_shared = rms_normalize(c_shared, dim=-2, eps=self.bc_norm_eps)
        # Broadcast from shared [b,t,n,r] to per-head [b,t,h,n,r].
        b = b_shared.unsqueeze(2) + self.b_bias.unsqueeze(0).unsqueeze(0)
        c = c_shared.unsqueeze(2) + self.c_bias.unsqueeze(0).unsqueeze(0)

        # dt_t     = softplus(raw_dt_t + bias)       > 0
        # blend_t  = sigmoid(raw_lambda_t + bias)    in (0, 1)
        # a_t      = -softplus(raw_a_t + bias)       < 0
        # theta_t  = tanh(raw_theta_t)               bounded rotation speed
        #
        # Keeping a_t negative ensures exp(dt_t * a_t) stays in (0, 1], which makes
        # the carried-over state contract instead of exploding.
        dt = F.softplus(dt_raw + self.dt_bias) + 1e-4
        blend = torch.sigmoid(lambda_raw + self.lambda_bias)
        a = -F.softplus(a_raw + self.a_bias) - 1e-4
        theta = torch.tanh(theta_raw.view(batch_size, seq_len, self.num_heads, self.rotary_dim))
        alpha = torch.exp(dt * a)
        beta = (1.0 - blend) * dt * alpha
        gamma = blend * dt
        cumulative_angles = torch.cumsum(dt.unsqueeze(-1) * theta, dim=1)
        rotated_b = rotate_pairs(b, -cumulative_angles)
        rotated_c = rotate_pairs(c, -cumulative_angles)

        # state[b,h,n,p] stores the running SSM memory matrix S_t.
        # previous_x[b,h,p,r] and previous_b[b,h,n,r] are cached because the
        # trapezoidal update uses both the previous and current sample.
        state = x.new_zeros(batch_size, self.num_heads, self.state_dim, self.head_dim)
        previous_x = x.new_zeros(batch_size, self.num_heads, self.head_dim, self.mimo_rank)
        previous_b = x.new_zeros(batch_size, self.num_heads, self.state_dim, self.mimo_rank)
        outputs = x.new_empty(batch_size, seq_len, self.num_heads, self.head_dim)

        for timestep in range(seq_len):
            # Mamba-3's complex transition can be rewritten in real coordinates by
            # accumulating a phase angle and rotating each adjacent pair of channels:
            #
            # phi_t    = phi_{t-1} + dt_t * theta_t
            # B_t_rot  = R(-phi_t) B_t
            # C_t_rot  = R(-phi_t) C_t
            rotated_b_t = rotated_b[:, timestep]
            rotated_c_t = rotated_c[:, timestep]

            # S_t = alpha_t * S_{t-1}
            #     + beta_t  * (B_{t-1}^rot outer x_{t-1})
            #     + gamma_t * (B_t^rot     outer x_t)
            #
            # The two `einsum` calls build those outer products over the rank
            # dimension r:
            #   einsum("bhnr,bhpr->bhnp", B, x)
            # which yields a [state_dim, head_dim] matrix per batch/head.
            state = state * alpha[:, timestep].unsqueeze(-1).unsqueeze(-1)
            state = state + beta[:, timestep].unsqueeze(-1).unsqueeze(-1) * torch.matmul(previous_b, previous_x.transpose(-1, -2))
            current_x = x_rank[:, timestep]
            state = state + gamma[:, timestep].unsqueeze(-1).unsqueeze(-1) * torch.matmul(
                rotated_b_t,
                current_x.transpose(-1, -2),
            )

            # Read the state back with C_t^rot:
            #
            # y_rank_t = <S_t, C_t^rot> over the state_dim axis
            #
            # einsum("bhnp,bhnr->bhpr", state, rotated_c) contracts the `n`
            # dimension, leaving one output vector per head position and rank.
            y_rank = torch.matmul(state.transpose(-1, -2), rotated_c_t)
            # Retain the predecessor block layout by adding the state-independent
            # D skip on the projected SSM input before the z gate:
            #
            # y_rank_t <- y_rank_t + X_t D
            #
            # With mimo_rank = 1 this reduces to the usual scalar D skip.
            d_skip = torch.einsum("bhpr,hrq->bhpq", current_x, self.D)
            y_rank = y_rank + d_skip
            # The z branch is a multiplicative gate applied after the readout.
            y_rank = y_rank * z_rank[:, timestep]
            # Finally collapse the rank dimension back into the normal hidden space:
            #
            # y_t[h,p] = sum_r y_rank_t[h,p,r] * W_out[h,p,r]
            y_t = (y_rank * self.mimo_out.unsqueeze(0)).sum(dim=-1)
            outputs[:, timestep] = y_t

            # Cache the current sample so it becomes the "previous" sample at t + 1.
            previous_x = current_x
            previous_b = rotated_b_t

        # Merge heads back into the expanded hidden axis [b, t, h * p].
        y = outputs.reshape(batch_size, seq_len, self.hidden_dim)
        # Standard residual block finish: project back to d_model, apply dropout,
        # and add the residual stream.
        y = self.out_proj(y)
        return residual + self.dropout(y)


class TinyMambaLM(nn.Module):
    """Character-level causal LM built from stacked Mamba blocks."""

    def __init__(self, config: MambaConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)

        if config.architecture == "mamba2":
            block_factory = lambda: Mamba2Block(
                d_model=config.d_model,
                expand=config.expand,
                head_dim=config.head_dim,
                state_dim=config.state_dim,
                conv_kernel=config.conv_kernel,
                dropout=config.dropout,
            )
        else:
            block_factory = lambda: Mamba3Block(
                d_model=config.d_model,
                expand=config.expand,
                head_dim=config.head_dim,
                state_dim=config.state_dim,
                dropout=config.dropout,
                mimo_rank=config.mimo_rank,
                bc_norm_eps=config.bc_norm_eps,
            )

        self.blocks = nn.ModuleList([block_factory() for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Tie input and output embeddings, which is common in small language models.
        self.lm_head.weight = self.token_emb.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run a full causal LM forward pass over a token sequence."""

        # Standard language model pipeline:
        # token ids -> embeddings -> stacked residual blocks -> norm -> vocab logits
        x = self.token_emb(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        eos_id: int,
        max_new_tokens: int = 160,
        temperature: float = 0.0,
    ) -> torch.Tensor:
        """Autoregressively append tokens until EOS or the length limit is reached."""

        generated = input_ids
        for _ in range(max_new_tokens):
            logits = self(generated)
            # `logits[:, -1, :]` is p(next_token | tokens_so_far) in unnormalized
            # log-space for the final position in the current sequence.
            next_token_logits = logits[:, -1, :]
            if temperature > 0:
                probs = torch.softmax(next_token_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = next_token_logits.argmax(dim=-1, keepdim=True)

            generated = torch.cat([generated, next_token], dim=1)
            if bool((next_token == eos_id).all()):
                break
        return generated


# Backward-compatible aliases for older imports and checkpoints.
Mamba2Config = MambaConfig
TinyMamba2LM = TinyMambaLM


def load_state_dict_compat(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Load checkpoints while tolerating the newly added Mamba-3 D skip."""

    result = model.load_state_dict(state_dict, strict=False)
    missing = set(result.missing_keys)
    unexpected = set(result.unexpected_keys)
    allowed_missing = {name for name in model.state_dict() if name.endswith(".D")}

    if unexpected:
        raise ValueError(f"unexpected checkpoint keys: {sorted(unexpected)}")
    if not missing.issubset(allowed_missing):
        raise ValueError(f"missing checkpoint keys: {sorted(missing)}")
