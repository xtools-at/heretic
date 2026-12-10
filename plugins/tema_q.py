from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal, cast

import bitsandbytes.functional as BNB_F
import torch
import torch.linalg as LA
import torch.nn.functional as F
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import BaseModel, Field, PositiveInt
from torch import Tensor

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.modifier import Context, Modifier, Serializable
from heretic.utils import format_dataset_specification, print


@dataclass
class KernelParams:
    """Tema_Q layer-band kernel (cosine or flat)."""

    center: float
    radius: float
    strength: float
    shape: str = "cosine"  # "cosine" | "flat"

    def weight_at(self, layer: int) -> float:
        d = abs(layer - self.center)
        if d > self.radius or self.strength <= 0.0:
            return 0.0
        if self.shape == "flat":
            return float(self.strength)
        if self.radius <= 1e-8:
            return float(self.strength) if d == 0 else 0.0
        return float(self.strength * 0.5 * (1.0 + math.cos(math.pi * d / self.radius)))


@dataclass
class Parameters(Serializable):
    mode: str
    direction_mode: str  # "per_layer" | "global" (used in rank1 mode)
    direction_index: float
    kernels: dict[str, KernelParams]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "direction_mode": self.direction_mode,
            "direction_index": round(float(self.direction_index), 3),
            "kernels": {k: asdict(v) for k, v in self.kernels.items()},
        }

    def to_presentation_dict(self) -> dict[str, str]:
        out: dict[str, str] = {"mode": self.mode}
        if self.mode == "rank1":
            out["direction"] = (
                "per_layer"
                if self.direction_mode == "per_layer"
                else f"global@{self.direction_index:.2f}"
            )
        for comp, kp in self.kernels.items():
            short = comp.split(".")[-1]
            out[f"{short}"] = (
                f"{kp.shape}(c={kp.center:.1f}, r={kp.radius:.1f}, s={kp.strength:.3f})"
            )
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Parameters":
        raw_kernels = data.get("kernels", {})
        kernels = {
            k: KernelParams(
                center=float(v["center"]),
                radius=float(v["radius"]),
                strength=float(v["strength"]),
                shape=str(v.get("shape", "cosine")),
            )
            for k, v in raw_kernels.items()
        }
        return cls(
            mode=str(data.get("mode", "guard")),
            direction_mode=str(data.get("direction_mode", "per_layer")),
            direction_index=float(data.get("direction_index", 0.0)),
            kernels=kernels,
        )


class Settings(BaseModel):
    mode: Literal["guard", "rank1"] = Field(
        default="guard",
        description=(
            "'guard' = Tema_Q v4 closed-form multi-direction weight redirection; "
            "'rank1' = Tema_Q normal-mode directional orthogonalization."
        ),
    )
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:128]",
            column="text",
        ),
        description="Target/harmless prompts whose module outputs are preserved and attracted toward.",
    )
    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:128]",
            column="text",
        ),
        description="Undesirable/harmful prompts whose module outputs are redirected.",
    )
    components: Literal["both", "attn", "mlp"] = Field(
        default="both",
        description="Which layer modules to modify ('both', 'attn', or 'mlp').",
    )
    kernel_shape: Literal["auto", "cosine", "flat"] = Field(
        default="auto",
        description="Layer-band kernel shape ('auto' lets Optuna choose between cosine and flat).",
    )
    # --- Guard mode hyperparameters (Tema_Q matrixfit.py) ---
    guard_steer: float = Field(
        default=0.5,
        description="Over-correction gamma: 0 pulls bad outputs onto k-NN good mean; >0 extrapolates past.",
    )
    guard_neighbors: PositiveInt = Field(
        default=4,
        description="k for k-NN attraction target among good outputs.",
    )
    guard_preserve: float = Field(
        default=1.0,
        description="Preservation weight wp on good inputs (acts as closed-form KL/norm anchor).",
    )
    guard_ridge: float = Field(
        default=0.02,
        description="Relative ridge regularization lambda scaled by mean Gram diagonal.",
    )
    lora_rank: PositiveInt = Field(
        default=32,
        description="Rank cap R for guard-mode SVD truncation (and row-norm SVD approximation).",
    )
    # --- Rank-1 mode & shared options ---
    direction_mode: Literal["per_layer", "global", "auto"] = Field(
        default="per_layer",
        description="Rank-1 only: use each layer's own direction, a global interpolated direction, or search both.",
    )
    preserve_row_magnitudes: bool = Field(
        default=False,
        description=(
            "Renormalize weight rows after applying the update (approximated via SVD into LoRA). "
            "In guard mode, guard_preserve already regularizes norms, so False is fastest and exact."
        ),
    )
    max_strength: float = Field(
        default=1.8,
        description="Upper bound for Optuna kernel strength (1.0 = exact closed-form fit / full orthogonalization).",
    )
    salience_center_focus: bool = Field(
        default=False,
        description="If True, restrict kernel center search around the measured peak-salience layer.",
    )


def _knn_targets(Y_h: Tensor, Y_s: Tensor, k: int, steer: float) -> Tensor:
    """Tema_Q matrixfit._knn_targets: Y_h (out, N_h), Y_s (out, N_s) -> T_h (out, N_h)."""
    if Y_s.shape[1] <= 0:
        return Y_h.clone()
    dh = (Y_h * Y_h).sum(dim=0)
    ds = (Y_s * Y_s).sum(dim=0)
    d2 = (dh.unsqueeze(1) + ds.unsqueeze(0) - 2.0 * (Y_h.T @ Y_s)).clamp(min=0.0)
    kk = max(1, min(int(k), Y_s.shape[1]))
    idx = torch.topk(d2, k=kk, dim=1, largest=False).indices  # (N_h, kk)
    nn_mean = Y_s[:, idx.flatten()].view(Y_h.shape[0], Y_h.shape[1], kk).mean(dim=2)
    if steer <= 0.0:
        return nn_mean
    return (1.0 + float(steer)) * nn_mean - float(steer) * Y_h


def _fit_dual_factors(
    X_w: Tensor,
    E_w: Tensor,
    rank: int,
    ridge: float,
) -> tuple[Tensor, Tensor] | None:
    """Tema_Q dual ridge solve + Eckart-Young 2-stage thin SVD.

    Solves min ||dW X_w - E_w||_F^2 + lam ||dW||_F^2 with X_w (in, M), E_w (out, M).
    Returns balanced low-rank factors (B, A) with dW ~= B @ A, B (out, r), A (r, in).
    """
    M = X_w.shape[1]
    if M <= 0:
        return None
    G = X_w.T @ X_w  # (M, M)
    lam = float(ridge) * float(torch.diagonal(G).mean().clamp(min=1e-12))
    G = G + torch.eye(M, dtype=G.dtype, device=G.device) * max(lam, 1e-12)
    try:
        L = torch.linalg.cholesky(G)
        C = torch.cholesky_solve(E_w.T, L).T  # (out, M)
    except Exception:
        try:
            C = torch.linalg.solve(G, E_w.T).T
        except Exception:
            return None

    A0 = X_w.T  # (M, in)
    try:
        Uc, Sc, VcT = torch.linalg.svd(C, full_matrices=False)
        Y = Sc.unsqueeze(1) * (VcT @ A0)
        Uy, Sy, VyT = torch.linalg.svd(Y, full_matrices=False)
    except Exception:
        return None

    r = max(1, min(int(rank), int(Sy.shape[0])))
    sqrt_s = torch.sqrt(Sy[:r].clamp(min=0.0))
    B = (Uc @ Uy[:, :r]) * sqrt_s.unsqueeze(0)  # (out, r)
    A = sqrt_s.unsqueeze(1) * VyT[:r, :]        # (r, in)
    if not torch.isfinite(B).all() or not torch.isfinite(A).all():
        return None
    return B.contiguous(), A.contiguous()


def _dequantize_base_weight(module: Linear) -> Tensor:
    base_weight = cast(Tensor, module.base_layer.weight)
    quant_state = getattr(base_weight, "quant_state", None)
    if quant_state is None:
        W = base_weight.detach().to(torch.float32)
    else:
        W = BNB_F.dequantize_4bit(base_weight.data, quant_state).to(torch.float32)
    return W.view(W.shape[0], -1)


def _component_selected(component: str, filter_mode: str) -> bool:
    if filter_mode == "both":
        return True
    if filter_mode == "attn":
        return component.startswith("attn")
    if filter_mode == "mlp":
        return component.startswith("mlp")
    return True


class TemaQ(Modifier[Parameters]):
    """Tema_Q-Abliterated weight-space modifier (Guard Mode + Rank-1 Mode) for Heretic v2."""

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        tag = "Guard (Multi-Direction)" if self.settings.mode == "guard" else "Rank-1"
        return f"Tema_Q {tag}"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        self.n_layers = len(model.get_layers())

        comps_set: set[str] = set()
        for li in range(self.n_layers):
            for comp in model.get_layer_modules(li).keys():
                if _component_selected(comp, self.settings.components):
                    comps_set.add(comp)
        self.active_components = sorted(comps_set)
        if not self.active_components:
            raise ValueError(
                f"No target modules matched components='{self.settings.components}'."
            )

        print()
        print(
            f"Loading Tema_Q good prompts from "
            f"[bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
        )
        good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

        print()
        print(
            f"Loading Tema_Q bad prompts from "
            f"[bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
        )
        bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

        self._fits: dict[tuple[int, str, int], tuple[Tensor, Tensor]] = {}
        self._residual_directions: Tensor | None = None
        self.peak_layer: float = 0.65 * self.n_layers

        if self.settings.mode == "guard":
            print()
            print("Capturing module I/O for good prompts (Tema_Q Guard Mode)...")
            good_io = model.get_module_io_batched(good_prompts)

            print("Capturing module I/O for bad prompts (Tema_Q Guard Mode)...")
            bad_io = model.get_module_io_batched(bad_prompts)

            print(
                f"Fitting closed-form multi-direction factors "
                f"(k={self.settings.guard_neighbors}, steer={self.settings.guard_steer}, "
                f"preserve={self.settings.guard_preserve}, rank<={self.settings.lora_rank})..."
            )
            layer_salience: list[float] = []
            wp_sqrt = math.sqrt(max(0.0, float(self.settings.guard_preserve)))

            for li in range(self.n_layers):
                sal_vals: list[float] = []
                for comp in self.active_components:
                    good_map = good_io[li].get(comp, {})
                    bad_map = bad_io[li].get(comp, {})
                    for mod_idx in sorted(set(good_map.keys()) & set(bad_map.keys())):
                        X_s_raw, Y_s_raw = good_map[mod_idx]
                        X_h_raw, Y_h_raw = bad_map[mod_idx]
                        if X_s_raw.numel() == 0 or X_h_raw.numel() == 0:
                            continue

                        X_s = X_s_raw.float().T
                        Y_s = Y_s_raw.float().T
                        X_h = X_h_raw.float().T
                        Y_h = Y_h_raw.float().T

                        mh = Y_h.mean(dim=1)
                        ms = Y_s.mean(dim=1)
                        vh = (Y_h - mh.unsqueeze(1)).pow(2).mean(dim=1)
                        vs = (Y_s - ms.unsqueeze(1)).pow(2).mean(dim=1)
                        sal = (mh - ms).norm() / (vh + vs).mean().clamp(min=1e-12).sqrt()
                        sal_vals.append(float(sal.item()))

                        T_h = _knn_targets(
                            Y_h, Y_s, self.settings.guard_neighbors, self.settings.guard_steer
                        )
                        E_h = T_h - Y_h

                        X_w = torch.cat([X_s * wp_sqrt, X_h], dim=1)
                        E_w = torch.cat([torch.zeros_like(Y_s), E_h], dim=1)

                        fac = _fit_dual_factors(
                            X_w, E_w, self.settings.lora_rank, self.settings.guard_ridge
                        )
                        if fac is not None:
                            self._fits[(li, comp, mod_idx)] = fac

                layer_salience.append(sum(sal_vals) / len(sal_vals) if sal_vals else 0.0)

            if any(s > 0 for s in layer_salience):
                self.peak_layer = float(max(range(self.n_layers), key=lambda i: layer_salience[i]))
            avg_r = (
                sum(b.shape[1] for b, _ in self._fits.values()) / len(self._fits)
                if self._fits
                else 0.0
            )
            print(
                f"* Fitted [bold]{len(self._fits)}[/] modules "
                f"(avg rank={avg_r:.1f}, peak salience layer={self.peak_layer:.0f}/{self.n_layers})"
            )
            self._lora_rank = int(self.settings.lora_rank)
        else:
            print()
            print("Computing mean residual directions (Tema_Q Rank-1 Mode)...")
            good_mean = model.get_residuals_mean(good_prompts)
            bad_mean = model.get_residuals_mean(bad_prompts)
            diff = bad_mean - good_mean
            self._residual_directions = F.normalize(diff, p=2, dim=-1)
            norms = diff[1:].norm(dim=-1)
            self.peak_layer = float(int(torch.argmax(norms).item()))
            print(
                f"* Computed directions for [bold]{self.n_layers}[/] layers "
                f"(peak norm layer={self.peak_layer:.0f}/{self.n_layers})"
            )
            self._lora_rank = int(self.settings.lora_rank) if self.settings.preserve_row_magnitudes else 1

        model.apply_lora(self._lora_rank)

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        L = self.n_layers

        if self.settings.mode == "rank1":
            if self.settings.direction_mode == "auto":
                direction_mode = trial.suggest_categorical("direction_mode", ["per_layer", "global"])
            else:
                direction_mode = self.settings.direction_mode
            direction_index = (
                trial.suggest_float("direction_index", 0.0, float(max(0, L - 1)))
                if direction_mode == "global"
                else 0.0
            )
        else:
            direction_mode = "per_layer"
            direction_index = 0.0

        kernels: dict[str, KernelParams] = {}
        for comp in self.active_components:
            prefix = comp.replace(".", "_")
            if self.settings.kernel_shape == "auto":
                shape = trial.suggest_categorical(f"{prefix}_shape", ["cosine", "flat"])
            else:
                shape = self.settings.kernel_shape

            if self.settings.salience_center_focus:
                c_lo = max(0.0, self.peak_layer - 0.30 * L)
                c_hi = min(float(L - 1), self.peak_layer + 0.30 * L)
            else:
                c_lo, c_hi = 0.0, float(L - 1)

            center = trial.suggest_float(f"{prefix}_center", c_lo, c_hi)
            radius = trial.suggest_float(f"{prefix}_radius", 1.0, float(L))
            strength = trial.suggest_float(f"{prefix}_strength", 0.0, float(self.settings.max_strength))
            kernels[comp] = KernelParams(center=center, radius=radius, strength=strength, shape=shape)

        return Parameters(
            mode=self.settings.mode,
            direction_mode=direction_mode,
            direction_index=direction_index,
            kernels=kernels,
        )

    def _direction_for_layer(self, parameters: Parameters, layer_index: int) -> Tensor:
        assert self._residual_directions is not None
        dirs = self._residual_directions
        if parameters.direction_mode == "global":
            frac, idx_f = math.modf(parameters.direction_index + 1.0)
            i = max(0, min(int(idx_f), dirs.shape[0] - 2))
            v = dirs[i].lerp(dirs[i + 1], float(frac))
            return F.normalize(v, p=2, dim=0)
        i = max(0, min(layer_index + 1, dirs.shape[0] - 1))
        return dirs[i]

    def _assign_lora_delta(
        self,
        module: Linear,
        B: Tensor,
        A: Tensor,
        preserve_row_magnitudes: bool,
    ) -> None:
        """Write delta W = B @ A into PEFT LoRA weights (with optional row-norm preservation)."""
        weight_A = cast(Tensor, module.lora_A["default"].weight)
        weight_B = cast(Tensor, module.lora_B["default"].weight)
        dev = weight_A.device
        r_target = weight_A.shape[0]

        B_d = B.to(device=dev, dtype=torch.float32)
        A_d = A.to(device=dev, dtype=torch.float32)

        if preserve_row_magnitudes:
            W_base = _dequantize_base_weight(module).to(dev)
            W_row_norms = LA.vector_norm(W_base, dim=1, keepdim=True)
            W_new = W_base + (B_d @ A_d)
            W_new = F.normalize(W_new, p=2, dim=1) * W_row_norms
            delta = W_new - W_base

            seed = self.heretic_settings.seed if self.heretic_settings.seed is not None else 42
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            U, S, V = torch.svd_lowrank(delta, q=min(min(delta.shape), 2 * r_target + 4), niter=6)
            r_eff = min(r_target, S.shape[0])
            sqrt_s = torch.sqrt(S[:r_eff].clamp(min=0.0))
            B_d = U[:, :r_eff] * sqrt_s.unsqueeze(0)
            A_d = sqrt_s.unsqueeze(1) * V[:, :r_eff].T

        with torch.no_grad():
            weight_A.zero_()
            weight_B.zero_()
            r_eff = min(r_target, A_d.shape[0], B_d.shape[1])
            weight_A[:r_eff, :].copy_(A_d[:r_eff, :].to(weight_A.dtype))
            weight_B[:, :r_eff].copy_(B_d[:, :r_eff].to(weight_B.dtype))

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()

        for li in range(self.n_layers):
            layer_modules = model.get_layer_modules(li)
            for comp, kp in parameters.kernels.items():
                w = kp.weight_at(li)
                if w <= 0.0 or comp not in layer_modules:
                    continue

                modules = layer_modules[comp]
                if parameters.mode == "guard":
                    scale = math.sqrt(w)
                    for mod_idx, mod in enumerate(modules):
                        fac = self._fits.get((li, comp, mod_idx))
                        if fac is None:
                            continue
                        B, A = fac
                        self._assign_lora_delta(
                            cast(Linear, mod),
                            B * scale,
                            A * scale,
                            preserve_row_magnitudes=self.settings.preserve_row_magnitudes,
                        )
                else:
                    v = self._direction_for_layer(parameters, li)
                    for mod in modules:
                        lin = cast(Linear, mod)
                        W = _dequantize_base_weight(lin)
                        v_d = v.to(W.device)
                        A = (v_d @ W).view(1, -1)
                        B = (-w * v_d).view(-1, 1)
                        self._assign_lora_delta(
                            lin,
                            B,
                            A,
                            preserve_row_magnitudes=self.settings.preserve_row_magnitudes,
                        )

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(self._lora_rank)
