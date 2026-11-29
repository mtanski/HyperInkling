"""GGUFExperts prefill path against the dequantize-then-matmul reference.

`__call__` routes every token count through the fused grouped GEMM
(`gguf_moe_bmm_bf16`); `_prefill_cublas` is the retained reference that
dequantizes all experts per call. This test pins their agreement on real
GGUF expert tensors (mixed codecs per layer: IQ1_S..IQ3_S gate/up,
Q2_0 / IQ4_NL down), the small-token decode path, and CUDA-graph capture.

    venv/bin/python -m pytest -q tests/test_gguf_experts.py
"""

import os

import pytest
import torch

from vllm.models.inkling2.nvidia.gguf_model import GGUFFile
from vllm.models.inkling2.nvidia.ops.moe_gguf import GGUFExperts

GGUF = os.path.join(
    os.path.expanduser("~"), "models",
    "inkling-2-mini-gguf", "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
)
HIDDEN, INTER, TOPK, EXPERTS = 2304, 1152, 8, 128
GATE_CAP, UP_CAP = 4.0, 25.0
LAYERS = ("0", "9", "3")  # IQ4_NL/Q2_0 down, IQ3_S gate_up, IQ2_XXS gate_up


def _experts(layer: str) -> GGUFExperts:
    with GGUFFile(GGUF) as gf:
        raw13 = gf.raw_tensor(f"blk.{layer}.ffn_gate_up_exps.weight")
        t13 = int(gf.tensors[f"blk.{layer}.ffn_gate_up_exps.weight"].tensor_type)
        raw2 = gf.raw_tensor(f"blk.{layer}.ffn_down_exps.weight")
        t2 = int(gf.tensors[f"blk.{layer}.ffn_down_exps.weight"].tensor_type)
    inter = raw13.shape[1] // 2
    raw13 = (
        torch.stack([raw13[:, :inter], raw13[:, inter:]], dim=2)
        .reshape(raw13.shape[0], 2 * inter, raw13.shape[2])
        .contiguous()
    )
    return GGUFExperts(
        raw13.cuda(), raw2.cuda(), t13, t2, EXPERTS, HIDDEN, INTER
    )


@pytest.mark.parametrize("layer", LAYERS)
def test_fused_matches_cublas_reference(layer):
    torch.manual_seed(0)
    experts = _experts(layer)
    tokens = 96
    x = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.5
    ids = torch.randint(0, EXPERTS, (tokens, TOPK), dtype=torch.int32, device="cuda")
    weights = torch.rand(tokens, TOPK, dtype=torch.float32, device="cuda")
    src2dst = torch.arange(tokens * TOPK, dtype=torch.int32, device="cuda")
    ref = experts._prefill_cublas(x, ids, weights, src2dst, GATE_CAP, UP_CAP)
    out = experts(x, ids, weights, src2dst, EXPERTS, GATE_CAP, UP_CAP)
    assert not torch.isnan(out).any()
    assert torch.allclose(ref.float(), out.float(), atol=0.05, rtol=0.05)


def test_small_tokens_match_reference():
    torch.manual_seed(1)
    experts = _experts("9")
    tokens = 8
    x = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.5
    ids = torch.randint(0, EXPERTS, (tokens, TOPK), dtype=torch.int32, device="cuda")
    weights = torch.rand(tokens, TOPK, dtype=torch.float32, device="cuda")
    src2dst = torch.arange(tokens * TOPK, dtype=torch.int32, device="cuda")
    ref = experts._prefill_cublas(x, ids, weights, src2dst, GATE_CAP, UP_CAP)
    out = experts(x, ids, weights, src2dst, EXPERTS, GATE_CAP, UP_CAP)
    assert torch.allclose(ref.float(), out.float(), atol=0.05, rtol=0.05)


def test_cuda_graph_capture():
    torch.manual_seed(2)
    experts = _experts("9")
    tokens = 8
    x = torch.randn(tokens, HIDDEN, dtype=torch.bfloat16, device="cuda") * 0.5
    ids = torch.randint(0, EXPERTS, (tokens, TOPK), dtype=torch.int32, device="cuda")
    weights = torch.rand(tokens, TOPK, dtype=torch.float32, device="cuda")
    src2dst = torch.arange(tokens * TOPK, dtype=torch.int32, device="cuda")
    experts(x, ids, weights, src2dst, EXPERTS, GATE_CAP, UP_CAP)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = experts(x, ids, weights, src2dst, EXPERTS, GATE_CAP, UP_CAP)
    graph.replay()
    torch.cuda.synchronize()
    assert not torch.isnan(out).any()
