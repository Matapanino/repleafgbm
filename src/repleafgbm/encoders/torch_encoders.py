"""Learned encoders (optional PyTorch extra) — Phases 13 and 16.

Motivated by two experiments: frozen random frequencies do not deliver
PBLD's benefit (experiments/results/encoder_variants.md), and binary
embedded-leaf gains route through better representations rather than
reweighting (experiments/results/binary_leaf_gain.md). Phase 16 adds the
interaction-aware ``torch_mlp`` after Phases 14/14b showed the *per-feature*
learned encoders find nothing on real data that the router doesn't.

Design contract:

* PyTorch is needed **only during fit**: training learns parameters, which
  are then frozen into the NumPy arrays of the frozen base classes. The
  ``transform`` path, ``get_state``/``set_state``, and serialization are the
  inherited NumPy implementations — saved models load and predict without
  torch installed.
* Pretraining is supervised: the model wrapper passes the Newton residual at
  the initial score as ``y`` -- 1-D for regression/binary, or an ``(n, K)``
  matrix for multiclass/multi-output (the throwaway head then has K outputs)
  -- and the encoder is fit -> frozen before boosting, so the v0
  frozen-encoder rule and the stage-wise analysis in docs/math.md hold
  unchanged.
* The native path never imports this module's heavy dependency: torch is
  imported lazily inside ``fit`` with an actionable error message.
"""

from __future__ import annotations

import numpy as np

from repleafgbm.encoders.base import BaseEncoder
from repleafgbm.encoders.periodic import PeriodicEncoder
from repleafgbm.encoders.plr import SimplePLREncoder


def _require_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "This encoder needs PyTorch for its pretraining step. Install it "
            'with: pip install torch  (or pip install "repleafgbm[torch]"). '
            "Already-fitted/saved models predict without torch."
        ) from exc
    return torch


def _resolve_device(torch, device: str):
    """Resolve a ``device`` string to a ``torch.device``.

    ``"cpu"`` (the default) and ``"cuda"`` are passed through; ``"auto"`` picks
    CUDA when available, else CPU. GPU pretraining is opt-in and only validated
    on the Colab T4 loop (scripts/colab_gpu_test.sh); like ``split_backend=
    "cuda"`` it is **allclose, not bitwise** reproducible (GPU reductions
    reorder), so CPU stays the deterministic default (docs/cuda.md).
    """
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _pretrain(torch, params: list, embed_fn, X: np.ndarray, target: np.ndarray,
              out_dim: int, n_epochs: int, lr: float, batch_size: int,
              seed: int, weight_decay: float = 0.0, val_fraction: float = 0.0,
              patience: int = 0, weight: np.ndarray | None = None,
              device: str = "cpu") -> int:
    """Shared loop: regress a linear head on the embedding onto the target.

    Trains ``params`` (encoder parameters) jointly with a throwaway linear
    head by minimizing MSE (AdamW). All random draws (head init, batch
    permutations) use a CPU :class:`torch.Generator` seeded by ``seed`` and are
    only moved onto ``device`` afterwards, so the *random stream* is
    device-independent and ``device="cpu"`` reproduces the prior pretraining
    byte-for-byte. ``device`` selects where the matmuls run (``"cpu"`` default,
    ``"cuda"``, or ``"auto"``); GPU is allclose-only (see
    :func:`_resolve_device`). When ``weight`` is given the MSE is per-row
    weighted so encoder pretraining honors ``sample_weight``/``class_weight``;
    ``weight`` of ``None`` reproduces the unweighted computation exactly.

    ``target`` is either a 1-D ``(n,)`` Newton residual (regression / binary)
    or a 2-D ``(n, K)`` residual matrix (multiclass / multi-output). The 2-D
    case sizes the throwaway head to K outputs, standardizes per output, and
    averages the loss over rows and outputs; the 1-D case is the original
    scalar path, byte-for-byte unchanged (so K=1 / ``weight=None`` reproduces
    the prior pretraining exactly).

    Phase 14b regularization: a ``val_fraction`` split of the pretraining
    data is held out, training stops once its loss has not improved for
    ``patience`` epochs, and the best-epoch encoder parameters are restored
    — the guard against the real-data overfitting documented in
    experiments/results/real_data_validation.md (Phase 14). Returns the
    number of epochs actually run.
    """
    gen = torch.Generator().manual_seed(seed)  # CPU generator (device-independent)
    dev = _resolve_device(torch, device)
    # Train the caller's encoder parameters on the chosen device (the embed_fn
    # closures hold these same objects, and the caller freezes them afterwards).
    for p in params:
        p.data = p.data.to(dev)
    # ``.to(dev)`` is a no-op for CPU tensors (returns self), so the device="cpu"
    # path stays byte-identical to the pre-device implementation.
    X_t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(dev)
    t_t = torch.from_numpy(np.ascontiguousarray(target, dtype=np.float32)).to(dev)
    # A 2-D ``(n, K)`` target is the multiclass/multi-output Newton residual:
    # the throwaway head emits K outputs, standardization is per-output, and the
    # loss averages over rows and outputs. A 1-D target keeps the scalar path
    # byte-identical (out_features == 1, the statements below are unchanged), so
    # K=1 / weight=None reproduces the regression/binary pretraining exactly.
    vector = t_t.ndim == 2
    out_features = t_t.shape[1] if vector else 1
    if weight is None:
        if vector:
            t_t = (t_t - t_t.mean(0)) / (t_t.std(0) + 1e-12)
        else:
            t_t = (t_t - t_t.mean()) / (t_t.std() + 1e-12)
        w_t = None
    else:  # weighted target standardization (population weighted mean/std)
        w_t = torch.from_numpy(np.ascontiguousarray(weight, dtype=np.float32)).to(dev)
        w_sum = w_t.sum()
        if vector:
            wc = w_t.unsqueeze(-1)
            w_mean = (wc * t_t).sum(0) / w_sum
            w_var = (wc * (t_t - w_mean) ** 2).sum(0) / w_sum
            t_t = (t_t - w_mean) / (torch.sqrt(w_var) + 1e-12)
        else:
            w_mean = (w_t * t_t).sum() / w_sum
            w_var = (w_t * (t_t - w_mean) ** 2).sum() / w_sum
            t_t = (t_t - w_mean) / (torch.sqrt(w_var) + 1e-12)

    def _mse(pred, idx):  # weighted MSE; w_t is None -> plain mean (unchanged path)
        err2 = (pred - t_t[idx]) ** 2
        if w_t is None:
            return torch.mean(err2)  # mean over rows (and outputs when vector)
        wi = w_t[idx]
        if vector:  # average over the K outputs to match the unweighted mean
            return (wi.unsqueeze(-1) * err2).sum() / (wi.sum() * err2.shape[1])
        return (wi * err2).sum() / wi.sum()

    n = X_t.shape[0]
    perm0 = torch.randperm(n, generator=gen).to(dev)
    n_val = int(n * val_fraction) if patience > 0 else 0
    use_es = n_val >= 16
    val_idx = perm0[:n_val] if use_es else None
    train_idx = perm0[n_val:] if use_es else perm0

    head = torch.nn.Linear(out_dim, out_features)
    with torch.no_grad():
        torch.nn.init.normal_(head.weight, std=0.01, generator=gen)
        torch.nn.init.zeros_(head.bias)
    head = head.to(dev)  # init on CPU with ``gen``, then move (keeps RNG stream)
    opt = torch.optim.AdamW(list(params) + list(head.parameters()), lr=lr,
                            weight_decay=weight_decay)

    best_val = float("inf")
    best_state: list | None = None
    rounds_since_best = 0
    epochs_used = 0
    n_train = train_idx.shape[0]
    for _ in range(n_epochs):
        order = train_idx[torch.randperm(n_train, generator=gen).to(dev)]
        for start in range(0, n_train, batch_size):
            idx = order[start:start + batch_size]
            pred = head(embed_fn(X_t[idx]))
            if not vector:
                pred = pred.squeeze(-1)
            loss = _mse(pred, idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
        epochs_used += 1
        if use_es:
            with torch.no_grad():
                val_pred = head(embed_fn(X_t[val_idx]))
                if not vector:
                    val_pred = val_pred.squeeze(-1)
                val_loss = float(_mse(val_pred, val_idx))
            if val_loss < best_val - 1e-7:
                best_val = val_loss
                rounds_since_best = 0
                best_state = [p.detach().clone() for p in params]
            else:
                rounds_since_best += 1
                if rounds_since_best >= patience:
                    break
    if use_es and best_state is not None:
        with torch.no_grad():
            for p, b in zip(params, best_state):
                p.copy_(b)
    return epochs_used


class TorchPeriodicEncoder(PeriodicEncoder):
    """PBLD-style periodic encoder with *learned* frequencies and phases.

    Identical output structure to :class:`PeriodicEncoder` (sinusoidal
    components plus a linear term per feature), but ``fit`` initializes
    frequencies/phases exactly like the frozen version and then trains them
    on the supervised pretraining target before freezing. Falls back to the
    frozen initialization when no target is provided.

    Extra args over PeriodicEncoder: n_epochs, lr, batch_size, plus the
    Phase 14b pretraining-regularization knobs weight_decay (AdamW),
    val_fraction, and patience (validation early stopping with best-epoch
    restore; conservative defaults on).
    """

    name = "torch_periodic"

    def __init__(
        self,
        n_frequencies: int = 4,
        frequency_scale: float = 1.0,
        add_linear: bool = True,
        n_epochs: int = 30,
        lr: float = 0.01,
        batch_size: int = 256,
        weight_decay: float = 1e-3,
        val_fraction: float = 0.15,
        patience: int = 5,
        random_state: int | None = 0,
        device: str = "cpu",
    ) -> None:
        super().__init__(n_frequencies=n_frequencies, frequency_scale=frequency_scale,
                         add_linear=add_linear, random_state=random_state)
        self.device = device
        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.val_fraction = val_fraction
        self.patience = patience
        #: Epochs actually run by the last fit (early stopping diagnostic).
        self.pretrain_epochs_used_: int | None = None

    def fit(
        self,
        X_num: np.ndarray,
        y: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> TorchPeriodicEncoder:
        super().fit(X_num)  # frozen-random initialization + standardization
        if y is None:
            return self
        torch = _require_torch()
        torch.manual_seed(self.random_state or 0)

        x_std = (np.where(np.isnan(X_num), self.mean_, X_num) - self.mean_) / self.scale_
        freq = torch.nn.Parameter(torch.from_numpy(self.frequencies_.astype(np.float32)))
        phase = torch.nn.Parameter(torch.from_numpy(self.phases_.astype(np.float32)))
        n_features = self.frequencies_.shape[0]

        def embed(xb):  # (b, F) -> (b, F * (k + add_linear)), matching transform
            sines = torch.sin(2.0 * np.pi * (xb.unsqueeze(-1) * freq + phase))
            parts = [sines]
            if self.add_linear:
                parts.append(xb.unsqueeze(-1))
            return torch.cat(parts, dim=-1).reshape(xb.shape[0], -1)

        self.pretrain_epochs_used_ = _pretrain(
            torch, [freq, phase], embed, x_std, y,
            out_dim=n_features * (self.n_frequencies + int(self.add_linear)),
            n_epochs=self.n_epochs, lr=self.lr, batch_size=self.batch_size,
            seed=self.random_state or 0, weight_decay=self.weight_decay,
            val_fraction=self.val_fraction, patience=self.patience,
            weight=sample_weight, device=self.device)

        self.frequencies_ = freq.detach().cpu().numpy().astype(np.float64)
        self.phases_ = phase.detach().cpu().numpy().astype(np.float64)
        return self

    def get_config(self) -> dict:
        return {
            **super().get_config(),
            "n_epochs": self.n_epochs,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "weight_decay": self.weight_decay,
            "val_fraction": self.val_fraction,
            "patience": self.patience,
            "device": self.device,
        }


class TorchMLPEncoder(BaseEncoder):
    """Interaction-aware learned encoder: a small MLP over all numericals.

    Phase 16. Unlike ``torch_periodic`` / ``torch_plr`` (independent
    per-feature transforms), the MLP mixes features, so the representation
    can carry cross-feature structure into the linear leaves — the one
    encoder hypothesis Phases 14/14b left open. Architecture:

        z = [x_std, relu(W2 @ relu(W1 @ x_std + b1) + b2)]

    with the standardized features appended (``add_linear``) so a leaf is
    never worse-equipped than with ``identity``. Pretrained on the supervised
    target with the Phase 14b regularization (AdamW weight decay, validation
    early stopping with best-epoch restore), then frozen to NumPy arrays:
    transform and serialization never need torch. Without a target the
    seeded random initialization is frozen as-is.
    """

    name = "torch_mlp"

    def __init__(
        self,
        hidden_dim: int = 64,
        out_dim: int = 16,
        add_linear: bool = True,
        n_epochs: int = 30,
        lr: float = 0.01,
        batch_size: int = 256,
        weight_decay: float = 1e-3,
        val_fraction: float = 0.15,
        patience: int = 5,
        random_state: int | None = 0,
        device: str = "cpu",
    ) -> None:
        if hidden_dim < 1 or out_dim < 1:
            raise ValueError(
                f"hidden_dim and out_dim must be >= 1, got {hidden_dim}, {out_dim}"
            )
        self.device = device
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.add_linear = add_linear
        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.val_fraction = val_fraction
        self.patience = patience
        self.random_state = random_state
        #: Epochs actually run by the last fit (early stopping diagnostic).
        self.pretrain_epochs_used_: int | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.w1_: np.ndarray | None = None  # (F, hidden_dim)
        self.b1_: np.ndarray | None = None  # (hidden_dim,)
        self.w2_: np.ndarray | None = None  # (hidden_dim, out_dim)
        self.b2_: np.ndarray | None = None  # (out_dim,)

    def fit(
        self,
        X_num: np.ndarray,
        y: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> TorchMLPEncoder:
        from repleafgbm.utils.random import check_random_state

        X_num = np.asarray(X_num, dtype=np.float64)
        self.mean_ = np.nan_to_num(np.nanmean(X_num, axis=0), nan=0.0)
        std = np.nanstd(X_num, axis=0)
        self.scale_ = np.where(std > 0, std, 1.0)

        n_features = X_num.shape[1]
        rng = check_random_state(self.random_state)
        self.w1_ = rng.normal(0.0, 1.0 / np.sqrt(n_features), (n_features, self.hidden_dim))
        self.b1_ = np.zeros(self.hidden_dim)
        self.w2_ = rng.normal(0.0, 1.0 / np.sqrt(self.hidden_dim), (self.hidden_dim, self.out_dim))
        self.b2_ = np.zeros(self.out_dim)
        if y is None:
            return self

        torch = _require_torch()
        torch.manual_seed(self.random_state or 0)
        x_std = self._standardize(X_num)
        params = [
            torch.nn.Parameter(torch.from_numpy(a.astype(np.float32)))
            for a in (self.w1_, self.b1_, self.w2_, self.b2_)
        ]
        w1, b1, w2, b2 = params

        def embed(xb):  # (b, F) -> (b, F * add_linear + out_dim), = transform
            h = torch.relu(xb @ w1 + b1)
            z = torch.relu(h @ w2 + b2)
            return torch.cat([xb, z], dim=1) if self.add_linear else z

        self.pretrain_epochs_used_ = _pretrain(
            torch, params, embed, x_std, y,
            out_dim=n_features * int(self.add_linear) + self.out_dim,
            n_epochs=self.n_epochs, lr=self.lr, batch_size=self.batch_size,
            seed=self.random_state or 0, weight_decay=self.weight_decay,
            val_fraction=self.val_fraction, patience=self.patience,
            weight=sample_weight, device=self.device)
        self.w1_, self.b1_, self.w2_, self.b2_ = (
            p.detach().cpu().numpy().astype(np.float64) for p in params
        )
        return self

    def _standardize(self, X_num: np.ndarray) -> np.ndarray:
        Z = np.where(np.isnan(X_num), self.mean_, X_num)
        return (Z - self.mean_) / self.scale_

    def transform(self, X_num: np.ndarray) -> np.ndarray:
        self._check_fitted("w1_")
        X_num = np.asarray(X_num, dtype=np.float64)
        x_std = self._standardize(X_num)
        h = np.maximum(x_std @ self.w1_ + self.b1_, 0.0)
        z = np.maximum(h @ self.w2_ + self.b2_, 0.0)
        return np.concatenate([x_std, z], axis=1) if self.add_linear else z

    @property
    def output_dim(self) -> int:
        self._check_fitted("w1_")
        return int(self.w1_.shape[0] * int(self.add_linear) + self.out_dim)

    def get_config(self) -> dict:
        return {
            "hidden_dim": self.hidden_dim,
            "out_dim": self.out_dim,
            "add_linear": self.add_linear,
            "n_epochs": self.n_epochs,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "weight_decay": self.weight_decay,
            "val_fraction": self.val_fraction,
            "patience": self.patience,
            "random_state": self.random_state,
            "device": self.device,
        }

    def get_state(self) -> dict[str, np.ndarray]:
        self._check_fitted("w1_")
        return {
            "mean": self.mean_,
            "scale": self.scale_,
            "w1": self.w1_,
            "b1": self.b1_,
            "w2": self.w2_,
            "b2": self.b2_,
        }

    def set_state(self, state: dict[str, np.ndarray]) -> None:
        self.mean_ = np.asarray(state["mean"], dtype=np.float64)
        self.scale_ = np.asarray(state["scale"], dtype=np.float64)
        self.w1_ = np.asarray(state["w1"], dtype=np.float64)
        self.b1_ = np.asarray(state["b1"], dtype=np.float64)
        self.w2_ = np.asarray(state["w2"], dtype=np.float64)
        self.b2_ = np.asarray(state["b2"], dtype=np.float64)


class TorchPLREncoder(SimplePLREncoder):
    """PLR with a learned per-feature projection (Gorishniy et al. 2022).

    The quantile piecewise-linear basis (plus linear slot) of
    :class:`SimplePLREncoder` is followed by a learned per-feature linear
    map to ``n_outputs`` dims and a ReLU — the "LR" part of PLR, trained on
    the supervised pretraining target and then frozen. Output dimension:
    ``n_features * n_outputs``. Without a target the projection stays at its
    random initialization.
    """

    name = "torch_plr"

    def __init__(
        self,
        n_bins: int = 4,
        n_outputs: int = 4,
        n_epochs: int = 30,
        lr: float = 0.01,
        batch_size: int = 256,
        weight_decay: float = 1e-3,
        val_fraction: float = 0.15,
        patience: int = 5,
        random_state: int | None = 0,
        device: str = "cpu",
    ) -> None:
        super().__init__(n_bins=n_bins, add_linear=True)
        if n_outputs < 1:
            raise ValueError(f"n_outputs must be >= 1, got {n_outputs}")
        self.device = device
        self.n_outputs = n_outputs
        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.val_fraction = val_fraction
        self.patience = patience
        self.random_state = random_state
        #: Epochs actually run by the last fit (early stopping diagnostic).
        self.pretrain_epochs_used_: int | None = None
        self.proj_weight_: np.ndarray | None = None  # (F, n_bins+1, n_outputs)
        self.proj_bias_: np.ndarray | None = None  # (F, n_outputs)

    def _basis(self, X_num: np.ndarray) -> np.ndarray:
        """(n, F, n_bins + 1) piecewise-linear basis with linear slot."""
        flat = super().transform(X_num)
        n_features = self.edges_.shape[0]
        return flat.reshape(X_num.shape[0], n_features, self.n_bins + 1)

    def fit(
        self,
        X_num: np.ndarray,
        y: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> TorchPLREncoder:
        super().fit(X_num)  # quantile edges + standardization stats
        from repleafgbm.utils.random import check_random_state

        n_features = self.edges_.shape[0]
        d_in = self.n_bins + 1
        rng = check_random_state(self.random_state)
        self.proj_weight_ = rng.normal(
            0.0, 1.0 / np.sqrt(d_in), size=(n_features, d_in, self.n_outputs)
        )
        self.proj_bias_ = np.zeros((n_features, self.n_outputs))
        if y is None:
            return self

        torch = _require_torch()
        torch.manual_seed(self.random_state or 0)
        basis = self._basis(X_num).astype(np.float32)  # (n, F, d_in)
        proj_w = torch.nn.Parameter(torch.from_numpy(self.proj_weight_.astype(np.float32)))
        bias_p = torch.nn.Parameter(torch.from_numpy(self.proj_bias_.astype(np.float32)))

        def embed(bb):  # (b, F, d_in) -> (b, F * n_outputs)
            out = torch.relu(torch.einsum("bfi,fio->bfo", bb, proj_w) + bias_p)
            return out.reshape(bb.shape[0], -1)

        self.pretrain_epochs_used_ = _pretrain(
            torch, [proj_w, bias_p], embed, basis, y,
            out_dim=n_features * self.n_outputs,
            n_epochs=self.n_epochs, lr=self.lr, batch_size=self.batch_size,
            seed=self.random_state or 0, weight_decay=self.weight_decay,
            val_fraction=self.val_fraction, patience=self.patience,
            weight=sample_weight, device=self.device)
        self.proj_weight_ = proj_w.detach().cpu().numpy().astype(np.float64)
        self.proj_bias_ = bias_p.detach().cpu().numpy().astype(np.float64)
        return self

    def transform(self, X_num: np.ndarray) -> np.ndarray:
        self._check_fitted("proj_weight_")
        basis = self._basis(X_num)  # NumPy only
        out = np.einsum("bfi,fio->bfo", basis, self.proj_weight_) + self.proj_bias_
        np.maximum(out, 0.0, out=out)
        return out.reshape(X_num.shape[0], -1)

    @property
    def output_dim(self) -> int:
        self._check_fitted("proj_weight_")
        return int(self.proj_weight_.shape[0] * self.n_outputs)

    def get_config(self) -> dict:
        return {
            "n_bins": self.n_bins,
            "n_outputs": self.n_outputs,
            "n_epochs": self.n_epochs,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "weight_decay": self.weight_decay,
            "val_fraction": self.val_fraction,
            "patience": self.patience,
            "random_state": self.random_state,
            "device": self.device,
        }

    def get_state(self) -> dict[str, np.ndarray]:
        self._check_fitted("proj_weight_")
        return {
            **super().get_state(),
            "proj_weight": self.proj_weight_,
            "proj_bias": self.proj_bias_,
        }

    def set_state(self, state: dict[str, np.ndarray]) -> None:
        super().set_state(state)
        self.proj_weight_ = np.asarray(state["proj_weight"], dtype=np.float64)
        self.proj_bias_ = np.asarray(state["proj_bias"], dtype=np.float64)


class TorchPeriodicPLREncoder(PeriodicEncoder):
    """Full rtdl *PeriodicEmbeddings*: learned periodic features followed by a
    learned per-feature Linear+ReLU projection (Gorishniy et al. 2022).

    Where ``torch_periodic`` learns only frequencies/phases (the *lite*
    PeriodicEmbeddings), this adds the projection head on top — the periodic
    counterpart of ``torch_plr``. The periodic basis (sinusoids plus an optional
    standardized linear slot) of :class:`PeriodicEncoder` is mapped per feature
    to ``n_outputs`` dims by a learned linear layer + ReLU, trained jointly with
    the frequencies/phases on the supervised pretraining target and then frozen.
    Output dimension: ``n_features * n_outputs``. Without a target the
    frequencies/phases and projection stay at their seeded initialization.

    Like the other torch encoders this is pretrained-then-frozen: torch is
    needed only at fit time, while ``transform``/``get_state``/``set_state`` and
    serialization are the NumPy implementations here. Extra args over
    PeriodicEncoder: n_outputs, n_epochs, lr, batch_size, and the Phase 14b
    pretraining-regularization knobs weight_decay, val_fraction, patience.
    """

    name = "torch_periodic_plr"

    def __init__(
        self,
        n_frequencies: int = 4,
        frequency_scale: float = 1.0,
        add_linear: bool = True,
        n_outputs: int = 4,
        n_epochs: int = 30,
        lr: float = 0.01,
        batch_size: int = 256,
        weight_decay: float = 1e-3,
        val_fraction: float = 0.15,
        patience: int = 5,
        random_state: int | None = 0,
        device: str = "cpu",
    ) -> None:
        super().__init__(n_frequencies=n_frequencies, frequency_scale=frequency_scale,
                         add_linear=add_linear, random_state=random_state)
        if n_outputs < 1:
            raise ValueError(f"n_outputs must be >= 1, got {n_outputs}")
        self.device = device
        self.n_outputs = n_outputs
        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.val_fraction = val_fraction
        self.patience = patience
        #: Epochs actually run by the last fit (early stopping diagnostic).
        self.pretrain_epochs_used_: int | None = None
        self.proj_weight_: np.ndarray | None = None  # (F, basis_dim, n_outputs)
        self.proj_bias_: np.ndarray | None = None  # (F, n_outputs)

    @property
    def _basis_dim(self) -> int:
        return self.n_frequencies + int(self.add_linear)

    def fit(
        self,
        X_num: np.ndarray,
        y: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> TorchPeriodicPLREncoder:
        super().fit(X_num)  # frozen-random freq/phase init + standardization
        from repleafgbm.utils.random import check_random_state

        n_features = self.frequencies_.shape[0]
        basis_dim = self._basis_dim
        rng = check_random_state(self.random_state)
        self.proj_weight_ = rng.normal(
            0.0, 1.0 / np.sqrt(basis_dim), size=(n_features, basis_dim, self.n_outputs)
        )
        self.proj_bias_ = np.zeros((n_features, self.n_outputs))
        if y is None:
            return self

        torch = _require_torch()
        torch.manual_seed(self.random_state or 0)
        x_std = (np.where(np.isnan(X_num), self.mean_, X_num) - self.mean_) / self.scale_
        freq = torch.nn.Parameter(torch.from_numpy(self.frequencies_.astype(np.float32)))
        phase = torch.nn.Parameter(torch.from_numpy(self.phases_.astype(np.float32)))
        proj_w = torch.nn.Parameter(torch.from_numpy(self.proj_weight_.astype(np.float32)))
        bias_p = torch.nn.Parameter(torch.from_numpy(self.proj_bias_.astype(np.float32)))

        def embed(xb):  # (b, F) -> (b, F * n_outputs), matches transform
            sines = torch.sin(2.0 * np.pi * (xb.unsqueeze(-1) * freq + phase))
            parts = [sines]
            if self.add_linear:
                parts.append(xb.unsqueeze(-1))
            basis = torch.cat(parts, dim=-1)  # (b, F, basis_dim)
            out = torch.relu(torch.einsum("bfi,fio->bfo", basis, proj_w) + bias_p)
            return out.reshape(xb.shape[0], -1)

        self.pretrain_epochs_used_ = _pretrain(
            torch, [freq, phase, proj_w, bias_p], embed, x_std, y,
            out_dim=n_features * self.n_outputs,
            n_epochs=self.n_epochs, lr=self.lr, batch_size=self.batch_size,
            seed=self.random_state or 0, weight_decay=self.weight_decay,
            val_fraction=self.val_fraction, patience=self.patience,
            weight=sample_weight, device=self.device)
        self.frequencies_ = freq.detach().cpu().numpy().astype(np.float64)
        self.phases_ = phase.detach().cpu().numpy().astype(np.float64)
        self.proj_weight_ = proj_w.detach().cpu().numpy().astype(np.float64)
        self.proj_bias_ = bias_p.detach().cpu().numpy().astype(np.float64)
        return self

    def _basis(self, X_num: np.ndarray) -> np.ndarray:
        """(n, F, basis_dim) periodic basis (sinusoids + optional linear slot)."""
        flat = super().transform(X_num)
        n_features = self.frequencies_.shape[0]
        return flat.reshape(X_num.shape[0], n_features, self._basis_dim)

    def transform(self, X_num: np.ndarray) -> np.ndarray:
        self._check_fitted("proj_weight_")
        basis = self._basis(X_num)  # NumPy only
        out = np.einsum("bfi,fio->bfo", basis, self.proj_weight_) + self.proj_bias_
        np.maximum(out, 0.0, out=out)
        return out.reshape(X_num.shape[0], -1)

    @property
    def output_dim(self) -> int:
        self._check_fitted("proj_weight_")
        return int(self.proj_weight_.shape[0] * self.n_outputs)

    def get_config(self) -> dict:
        return {
            **super().get_config(),
            "n_outputs": self.n_outputs,
            "n_epochs": self.n_epochs,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "weight_decay": self.weight_decay,
            "val_fraction": self.val_fraction,
            "patience": self.patience,
            "device": self.device,
        }

    def get_state(self) -> dict[str, np.ndarray]:
        self._check_fitted("proj_weight_")
        return {
            **super().get_state(),
            "proj_weight": self.proj_weight_,
            "proj_bias": self.proj_bias_,
        }

    def set_state(self, state: dict[str, np.ndarray]) -> None:
        super().set_state(state)
        self.proj_weight_ = np.asarray(state["proj_weight"], dtype=np.float64)
        self.proj_bias_ = np.asarray(state["proj_bias"], dtype=np.float64)
