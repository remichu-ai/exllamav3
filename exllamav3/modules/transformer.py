from __future__ import annotations
from typing_extensions import override
import json
import os
import torch
from ..util.tensor import to2, get_for_device
from ..model.config import Config
from . import Module, RMSNorm, LayerNorm, Attention, GatedDeltaNet, GatedMLP, MLP, BlockSparseMLP, Linear
from ..util import profile_opt
from ._region_profiler import _region as _tb_region, _region_start as _tb_region_start, _region_end as _tb_region_end


def _device_index(device):
    if device is None:
        return -1
    return device if isinstance(device, int) else device.index


class TransformerBlock(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int | None = None,
        ve_gate: Linear | None = None,
        resid_lambda: float | None = None,
        x0_lambda: float | None = None,
        attn_norm: RMSNorm | LayerNorm | None = None,
        attn: Attention | GatedDeltaNet | None = None,
        attn_post_norm: RMSNorm | LayerNorm | None = None,
        mlp_norm: RMSNorm | LayerNorm | None = None,
        mlp: MLP | GatedMLP | BlockSparseMLP | None = None,
        mlp_post_norm: RMSNorm | LayerNorm | None = None,
        backout_extract: bool = False,
        backout_lambda: float | None = None,
        key_layer_scalar: str | None = None,
        key_attn_resid_scalar: str | None = None,
        key_mlp_resid_scalar: str | None = None,
        qmap: str | None = None,
        qbits_key: str = "bits",
        out_dtype: torch.dtype = None
    ):
        super().__init__(config, key, None)

        self.layer_idx = layer_idx
        self.ve_gate = ve_gate
        self.resid_lambda = resid_lambda
        self.x0_lambda = x0_lambda
        self.attn_norm = attn_norm
        self.attn = attn
        self.attn_post_norm = attn_post_norm
        self.mlp_norm = mlp_norm
        self.mlp = mlp
        self.mlp_post_norm = mlp_post_norm
        self.backout_extract = backout_extract
        self.backout_lambda = backout_lambda
        self.qbits_key = qbits_key
        self.out_dtype = out_dtype

        self.key_layer_scalar = key_layer_scalar
        self.key_attn_resid_scalar = key_attn_resid_scalar
        self.key_mlp_resid_scalar = key_mlp_resid_scalar
        self.layer_scalar_t = None
        self.layer_scalar_f = None
        self.attn_resid_scalar = None
        self.mlp_resid_scalar = None

        self.register_submodule(self.ve_gate)
        self.register_submodule(self.attn_norm)
        self.register_submodule(self.attn)
        self.register_submodule(self.attn_post_norm)
        self.register_submodule(self.mlp_norm)
        self.register_submodule(self.mlp)
        self.register_submodule(self.mlp_post_norm)

        self.num_slices = mlp.num_slices if mlp else 1


    @override
    def optimizer_targets(self):
        a = self.attn.optimizer_targets() if self.attn else []
        m = self.mlp.optimizer_targets() if self.mlp else []
        return [a, m]

    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        if self.key_layer_scalar:
            self.layer_scalar_t = self.config.stc.get_tensor(
                self.key + "." + self.key_layer_scalar,
                None,
                allow_bf16 = True,
                no_defer = True,
            )
            assert self.layer_scalar_t.numel() == 1
            self.layer_scalar_f = self.layer_scalar_t.float().item()

        # TODO: Residual scalar tensors could be baked into preceding modules for models that use them
        #       (currently only Step3.7 vision tower)
        if self.key_attn_resid_scalar:
            self.attn_resid_scalar = self.config.stc.get_tensor(
                self.key + "." + self.key_attn_resid_scalar,
                device,
                allow_bf16 = True,
                no_defer = True,
            )
        if self.key_mlp_resid_scalar:
            self.mlp_resid_scalar = self.config.stc.get_tensor(
                self.key + "." + self.key_mlp_resid_scalar,
                device,
                allow_bf16 = True,
                no_defer = True,
            )

    def unload(self):
        super().unload()
        self.layer_scalar_t = None
        self.attn_resid_scalar = None
        self.mlp_resid_scalar = None

    def get_tensors(self):
        t = {}
        if self.key_layer_scalar is not None:
            t[self.key + "." + self.key_layer_scalar] = self.layer_scalar_t.data.contiguous()
        if self.key_attn_resid_scalar is not None:
            t[self.key + "." + self.key_attn_resid_scalar] = self.attn_resid_scalar.data.contiguous()
        if self.key_mlp_resid_scalar is not None:
            t[self.key + "." + self.key_mlp_resid_scalar] = self.mlp_resid_scalar.data.contiguous()
        return t

    def weights_numel(self):
        return (
            super().weights_numel() +
            (1 if self.key_layer_scalar is not None else 0) +
            (self.attn_resid_scalar.numel() if self.attn_resid_scalar is not None else 0) +
            (self.mlp_resid_scalar.numel() if self.mlp_resid_scalar is not None else 0)
        )

    def _apply_resid_lambda(self, x: torch.Tensor, params: dict):
        if self.layer_idx == 0:
            x0 = x.clone()
            params["_nc_x0"] = x0
            if "quant_preserve" in params:
                params["quant_preserve"]["_nc_x0"] = x0
        else:
            x0 = get_for_device(params, "_nc_x0", self.device)
        return self.resid_lambda * x + self.x0_lambda * x0


    def _extract_backout(self, x: torch.Tensor, params: dict):
        params["_nc_x_backout"] = x.clone()
        if "quant_preserve" in params:
            params["quant_preserve"]["_nc_x_backout"] = params["_nc_x_backout"]
        return x


    def _apply_backout(self, x: torch.Tensor, params: dict):
        xmid = get_for_device(params, "_nc_x_backout", self.device)
        if xmid is None:
            return x
        return x - self.backout_lambda * xmid


    def _compute_ve_addend(self, x: torch.Tensor, params: dict):
        ve = params[f"_nc_ve.{self.layer_idx}"].to(self.device)  # already on device, except while loading model
        y = x[..., :self.ve_gate.in_features].half()
        g = self.ve_gate.forward(y, params)
        g.sigmoid_()
        g *= 3
        params[f"_nc_ve.{self.layer_idx}"] = g.unsqueeze(-1) * ve
        return x


    def should_profile_minimax_m3_decode(self, params: dict, x: torch.Tensor) -> bool:
        profile = params.get("minimax_m3_decode_profile", False)
        profile_all_seqlens = os.environ.get("EXL_TP_MODULE_PROFILE_ALL_SEQLENS") == "1"
        if (x.shape[1] != 1 and not profile_all_seqlens) or not profile:
            return False
        if isinstance(profile, bool):
            return profile
        if isinstance(profile, int):
            return self.layer_idx == profile
        if isinstance(profile, (list, tuple, set)):
            return self.layer_idx in profile
        return False


    def profile_minimax_m3_decode_cuda(self, params: dict, name: str, x: torch.Tensor, fn):
        if not self.should_profile_minimax_m3_decode(params, x):
            return fn()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.device(self.device):
            start.record()
            result = fn()
            end.record()
            end.synchronize()
        elapsed_ms = start.elapsed_time(end)

        record_elapsed = params.get("_tp_module_profile_record_elapsed")
        if record_elapsed is not None:
            if name.startswith("attn"):
                component = self.attn if name == "attn_total" else self.attn_norm
            elif name.startswith("mlp"):
                component = self.mlp if name == "mlp" else self.mlp_norm
            else:
                component = self
            component_cls = type(component).__name__ if component is not None else type(self).__name__
            record_elapsed(name, self.key, component_cls, elapsed_ms, self.layer_idx, x.shape)

        stats = params.setdefault("_minimax_m3_decode_profile_stats", {})
        phase = stats.setdefault(name, {"ms": 0.0, "count": 0, "max_ms": 0.0, "layers": {}})
        phase["ms"] += elapsed_ms
        phase["count"] += 1
        phase["max_ms"] = max(phase["max_ms"], elapsed_ms)
        layer_key = str(self.layer_idx)
        layer = phase["layers"].setdefault(layer_key, {"ms": 0.0, "count": 0, "max_ms": 0.0})
        layer["ms"] += elapsed_ms
        layer["count"] += 1
        layer["max_ms"] = max(layer["max_ms"], elapsed_ms)
        return result

    def _hidden_trace_should_record(self, params: dict) -> bool:
        cfg = params.get("debug_hidden_trace")
        if not cfg:
            return False
        if params.get("_tp_hidden_trace_is_output_device") is False:
            return False
        layers = cfg.get("layers")
        if layers is not None and self.layer_idx not in layers:
            return False
        return True

    def _hidden_trace_record(self, params: dict, event: str, x: torch.Tensor):
        if not self._hidden_trace_should_record(params):
            return
        cfg = params["debug_hidden_trace"]
        xf = x.detach().float().reshape(-1)
        stats = {
            "mean": float(xf.mean().item()),
            "std": float(xf.std().item()),
            "absmax": float(xf.abs().max().item()),
            "l2": float(torch.linalg.vector_norm(xf).item()),
        }
        record = {
            "mode": cfg.get("mode"),
            "prompt_target": cfg.get("prompt_target"),
            "decode_step": cfg.get("decode_step"),
            "layer": self.layer_idx,
            "event": event,
            "key": self.key,
            "device": str(params.get("_tp_hidden_trace_device", self.device)),
            "rank": params.get("_tp_hidden_trace_rank"),
            "shape": list(x.shape),
            "dtype": str(x.dtype),
            "stats": stats,
        }
        if cfg.get("save_values", True):
            record["values"] = xf.cpu().tolist()
        path = cfg.get("path")
        line = json.dumps(record)
        if path:
            with open(path, "a") as f:
                f.write(line + "\n")
        else:
            print("MM3_HIDDEN_TRACE " + line, flush=True)


    def _segment_graph_stage_trace_record(
        self,
        params: dict,
        event: str,
        x: torch.Tensor,
    ):
        records = params.get("_ls_graph_debug_stage_refs")
        layers = params.get("_ls_graph_debug_stage_layers")
        if records is None or not layers or self.layer_idx not in layers:
            return
        if (
            not torch.cuda.is_current_stream_capturing()
            and not params.get("_ls_graph_debug_allow_eager_trace", False)
        ):
            return
        records.append({
            "layer": self.layer_idx,
            "event": event,
            "tensor": x.detach().clone(),
        })


    def _export_block_trace_should_record(self, params: dict) -> bool:
        layers = params.get("export_block_trace_layers")
        if not layers:
            return False
        if self.layer_idx not in layers:
            return False
        return params.get("layer_instance", 0) == 0


    def _export_block_trace_record(self, params: dict, event: str, x: torch.Tensor):
        if not self._export_block_trace_should_record(params):
            return
        traces = params.setdefault("export_block_traces", [])
        traces.append({
            "layer": self.layer_idx,
            "event": event,
            "shape": tuple(x.shape),
            "dtype": str(x.dtype),
            "tensor": x.detach().half().cpu(),
        })


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:

        export_state = params.get("export_state_layers")
        export_state = export_state and self.layer_idx in export_state and params.get("layer_instance", 0) == 0
        trace_hidden = self._hidden_trace_should_record(params)
        trace_layers_raw = os.environ.get("GLM_TB_NORM_TRACE", "").strip()
        trace_layers = None
        if trace_layers_raw:
            try:
                trace_layers = {int(x.strip()) for x in trace_layers_raw.split(",") if x.strip()}
            except ValueError:
                trace_layers = set()
        elif params.get("debug_tp_trace") and \
                os.environ.get("GLM_TP_DEBUG_TRACE_STAGES", "0") == "1":
            scoped_layers_raw = os.environ.get("GLM_TP_DEBUG_TRACE_LAYERS", "").strip()
            try:
                trace_layers = {
                    int(x.strip()) for x in scoped_layers_raw.split(",") if x.strip()
                } if scoped_layers_raw else {self.layer_idx}
            except ValueError:
                trace_layers = set()

        def _glm_trace_norm(event: str, t: torch.Tensor):
            if trace_layers is None or self.layer_idx not in trace_layers:
                return
            tf = t.detach().float()
            try:
                token_norm = tf.norm(dim = -1).mean().item()
                absmax = tf.abs().max().item()
            except Exception:
                token_norm = absmax = float("nan")
            print(
                f"[GLM TB TRACE] layer={self.layer_idx} dev={self.device} "
                f"rank={params.get('_tp_hidden_trace_rank')} "
                f"position={params.get('debug_tp_trace_position', -1)} "
                f"event={event} prefill={bool(params.get('prefill', False))} "
                f"shape={tuple(t.shape)} norm={token_norm:.3e} absmax={absmax:.3e}",
                flush=True,
            )

        _re_tb = _tb_region_start("tb_forward")
        if trace_hidden:
            self._hidden_trace_record(params, "layer_input", x)
        self._segment_graph_stage_trace_record(params, "layer_input", x)
        self._export_block_trace_record(params, "layer_input", x)
        _glm_trace_norm("layer_input", x)

        if self.resid_lambda is not None:
            x = self._apply_resid_lambda(x, params)

        if self.backout_extract:
            x = self._extract_backout(x, params)

        if self.ve_gate:
            x = self._compute_ve_addend(x, params)

        if trace_hidden:
            self._hidden_trace_record(params, "layer_after_input_transforms", x)
        self._export_block_trace_record(params, "layer_after_input_transforms", x)
        _glm_trace_norm("layer_after_input_transforms", x)

        y_resid = None  # pending attn output whose residual add is folded into the MLP input norm
        if self.attn:
            if trace_hidden:
                self._hidden_trace_record(params, "attn_input", x)
            self._export_block_trace_record(params, "attn_input", x)
            _glm_trace_norm("attn_input", x)
            profile_decode = self.should_profile_minimax_m3_decode(params, x)
            if self.attn_norm:
                if profile_decode:
                    y = self.profile_minimax_m3_decode_cuda(
                        params,
                        "attn_norm",
                        x,
                        lambda: self.attn_norm.forward(x, params, out_dtype = torch.half),
                    )
                else:
                    y = self.attn_norm.forward(x, params, out_dtype = torch.half)
            else:
                y = x.half()
            if trace_hidden:
                self._hidden_trace_record(params, "attn_norm", y)
            self._segment_graph_stage_trace_record(params, "attn_norm", y)
            self._export_block_trace_record(params, "attn_norm", y)
            _glm_trace_norm("attn_norm", y)
            if profile_decode:
                y = self.profile_minimax_m3_decode_cuda(params, "attn_total", x, lambda: self.attn.forward(y, params))
            else:
                y = self.attn.forward(y, params)
            if trace_hidden:
                self._hidden_trace_record(params, "attn_out", y)
            self._segment_graph_stage_trace_record(params, "attn_out", y)
            self._export_block_trace_record(params, "attn_out", y)
            _glm_trace_norm("attn_out", y)
            if params.get("prefill") and not export_state:
                _tb_region_end("tb_forward", _re_tb, {"dev": _device_index(self.device)})
                return x
            if self.attn_resid_scalar is not None:
                y *= self.attn_resid_scalar
            if self.attn_post_norm:
                self.attn_post_norm.forward(y, params, residual = x)
            elif (self.mlp is not None and self.mlp_norm is not None
                   and os.environ.get("GLM_DISABLE_RESIDUAL_FUSION") != "1"
                   and self.mlp_norm.can_fuse_residual(x, y)):
                y_resid = y
            else:
                x += y
            if trace_hidden:
                self._hidden_trace_record(params, "attn_residual", x)
            self._export_block_trace_record(params, "attn_residual", x)
            _glm_trace_norm("attn_residual", x)

        if self.mlp:
            params["residual"] = x
            if trace_hidden:
                self._hidden_trace_record(params, "mlp_input", x)
            self._export_block_trace_record(params, "mlp_input", x)
            _glm_trace_norm("mlp_input", x)
            profile_decode = self.should_profile_minimax_m3_decode(params, x)
            if y_resid is not None:
                # Fused: residual add (x += y_resid) folded into the norm kernel in one launch
                if profile_decode:
                    y = self.profile_minimax_m3_decode_cuda(
                        params,
                        "mlp_norm",
                        y_resid,
                        lambda: self.mlp_norm.forward(y_resid, params, out_dtype = torch.half, residual_in = x),
                    )
                else:
                    with _tb_region("tb_mlp_norm"):
                        y = self.mlp_norm.forward(y_resid, params, out_dtype = torch.half, residual_in = x)
            elif self.mlp_norm:
                if profile_decode:
                    y = self.profile_minimax_m3_decode_cuda(
                        params,
                        "mlp_norm",
                        x,
                        lambda: self.mlp_norm.forward(x, params, out_dtype = torch.half),
                    )
                else:
                    with _tb_region("tb_mlp_norm"):
                        y = self.mlp_norm.forward(x, params, out_dtype = torch.half)
            else:
                y = x.half()
            if trace_hidden:
                self._hidden_trace_record(params, "mlp_norm", y)
            self._segment_graph_stage_trace_record(params, "mlp_norm", y)
            self._export_block_trace_record(params, "mlp_norm", y)
            _glm_trace_norm("mlp_norm", y)
            if profile_decode:
                y = self.profile_minimax_m3_decode_cuda(params, "mlp", x, lambda: self.mlp.forward(y, params))
            else:
                with _tb_region("tb_mlp"):
                    y = self.mlp.forward(y, params)
            if trace_hidden:
                self._hidden_trace_record(params, "mlp_out", y)
            self._segment_graph_stage_trace_record(params, "mlp_out", y)
            self._export_block_trace_record(params, "mlp_out", y)
            _glm_trace_norm("mlp_out", y)
            if self.mlp_resid_scalar is not None:
                y *= self.mlp_resid_scalar
            if self.mlp_post_norm:
                self.mlp_post_norm.forward(y, params, residual = x)
            else:
                x += y
            if trace_hidden:
                self._hidden_trace_record(params, "mlp_residual", x)
            self._export_block_trace_record(params, "mlp_residual", x)
            _glm_trace_norm("mlp_residual", x)

        if export_state:
            s = params.get("export_states")
            if not s:
                s = params["export_states"] = []
            # Later blocks mutate the residual in place. Keep the requested
            # layer output stable until the attached draft consumes it.
            s.append(x.half().clone())

        if self.backout_lambda is not None:
            x = self._apply_backout(x, params)

        if self.layer_scalar_f is not None:
            x *= self.layer_scalar_f
        if trace_hidden:
            self._hidden_trace_record(params, "layer_output", x)
        self._segment_graph_stage_trace_record(params, "layer_output", x)
        self._export_block_trace_record(params, "layer_output", x)
        _glm_trace_norm("layer_output", x)

        _tb_region_end("tb_forward", _re_tb, {"dev": _device_index(self.device)})
        return to2(x, out_dtype, self.out_dtype)


    def get_name(self):
        name = super().get_name()
        if not self.attn and not self.mlp:
            name += " (no-op)"
        return name


    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."

        def _export(child):
            nonlocal producer
            return child.tp_export(plan, producer) if child is not None else None

        return {
            "cls": TransformerBlock,
            "kwargs": {
                "key": self.key,
                "layer_idx": self.layer_idx,
                "out_dtype": self.out_dtype,
                "key_layer_scalar": self.key_layer_scalar,
                "key_attn_resid_scalar": self.key_attn_resid_scalar,
                "key_mlp_resid_scalar": self.key_mlp_resid_scalar,
            },
            **{name: _export(getattr(self, name, None)) for name in (
                "attn_norm",
                "attn",
                "attn_post_norm",
                "mlp_norm",
                "mlp",
                "mlp_post_norm",
            )},
            "device": self.device,
        }


    @staticmethod
    def tp_import(local_context, exported, plan):
        device = local_context["device"]

        def _import(name):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import(local_context, exported[name], plan) \
                if exported.get(name) else None

        module = TransformerBlock(
            config = None,
            **exported["kwargs"],
            attn_norm = _import("attn_norm"),
            attn = _import("attn"),
            attn_post_norm = _import("attn_post_norm"),
            mlp_norm = _import("mlp_norm"),
            mlp = _import("mlp"),
            mlp_post_norm = _import("mlp_post_norm"),
        )

        module.device = device
        return module


class ParallelDecoderBlock(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int | None = None,
        input_norm: RMSNorm | LayerNorm | None = None,
        attn: Attention | None = None,
        mlp: MLP | GatedMLP | None = None,
        qmap: str | None = None,
        qbits_key: str = "bits",
        out_dtype: torch.dtype = None
    ):
        super().__init__(config, key, None)

        self.layer_idx = layer_idx
        self.input_norm = input_norm
        self.attn = attn
        self.mlp = mlp
        self.qbits_key = qbits_key
        self.out_dtype = out_dtype

        self.register_submodule(self.input_norm)
        self.register_submodule(self.attn)
        self.register_submodule(self.mlp)

        self.num_slices = mlp.num_slices if mlp else 1

        self.tp_reduce = False


    @override
    def optimizer_targets(self):
        a = self.attn.optimizer_targets() if self.attn else []
        m = self.mlp.optimizer_targets() if self.mlp else []
        return [a, m]


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:

        y = self.input_norm.forward(x, params, out_dtype = torch.half)
        y1 = self.attn.forward(y, params)
        if not params.get("prefill"):
            y2 = self.mlp.forward(y, params)
            y1 += y2

            if self.tp_reduce:
                params["backend"].all_reduce(y1, tag = "transformer")

            x += y1

        return to2(x, out_dtype, self.out_dtype)


    def get_name(self):
        name = super().get_name()
        if not self.attn and not self.mlp:
            name += " (no-op)"
        return name


    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."

        def _export(child):
            nonlocal producer
            return child.tp_export(plan, producer) if child is not None else None

        return {
            "cls": ParallelDecoderBlock,
            "kwargs": {
                "key": self.key,
                "layer_idx": self.layer_idx,
                "out_dtype": self.out_dtype,
            },
            **{name: _export(getattr(self, name, None)) for name in (
                "input_norm",
                "attn",
                "mlp",
            )},
            "device": self.device,
        }


    @staticmethod
    def tp_import(local_context, exported, plan):
        device = local_context["device"]

        def _import(name, **kwargs):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import(local_context, exported[name], plan, **kwargs) \
                if exported.get(name) else None

        module = ParallelDecoderBlock(
            config = None,
            **exported["kwargs"],
            input_norm = _import("input_norm"),
            attn = _import("attn", skip_reduction = True),
            mlp = _import("mlp", skip_reduction = True),
        )
        module.device = device

        # Use single reduction for sum of mlp and attn
        module.tp_reduce = True
        return module
