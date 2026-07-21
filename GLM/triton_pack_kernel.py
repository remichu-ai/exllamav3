"""
Fused Triton FP8 pack kernel for MLA latent decode.

Replaces _pack_mla_kv() + _b12x_cache copy_ with ONE Triton kernel that:
  1. Loads c_kv half [t, kv_lora] -> float32
  2. Per-group (GROUP=128) absmax -> scales [ng] float32
  3. Quantizes c_kv to fp8e4m3nv, bitcasts to uint8 bytes
  4. Bitcasts scales float32 -> 4 uint8 bytes each
  5. Loads k_rope half [t, rope_dim] -> bf16, bitcasts to 2 uint8 bytes each
  6. Writes all packed bytes directly to the uint8 b12x cache

Output layout per token: [kv_lora fp8 bytes | ng*4 scale bytes | rope_dim*2 bf16 bytes]
For GLM-5.2 (kv_lora=512, rope_dim=64): 512 + 16 + 128 = 656 bytes.

Gated by GLM_TRITON_PACK=1. Default off until validated.
"""
import torch
import triton
import triton.language as tl

FP8_E4M3_MAX: float = 448.0
FP8_E4M3_MIN: float = -448.0
GROUP = tl.constexpr(128)


@triton.jit
def _fused_pack_kernel(
    c_kv_ptr,        # [t, kv_lora] float16
    k_rope_ptr,      # [t, rope_dim] float16
    cache_ptr,       # [max_tokens, 1, packed_width] uint8
    cs_val,           # int64: start offset in cache
    kv_lora: tl.constexpr,
    rope_dim: tl.constexpr,
    t: tl.constexpr,
    ng: tl.constexpr,
    packed_width: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """
    One program per token. Processes all groups sequentially.
    """
    pid = tl.program_id(0)
    if pid >= t:
        return

    cs = tl.load(cs_val)
    row_off = (cs + pid) * packed_width  # per-row offset

    # Process each group of c_kv
    for g in range(ng):
        # --- Absmax over this group ---
        amax = 0.0  # scalar accumulator
        for start in range(0, GROUP, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < GROUP
            val = tl.load(c_kv_ptr + pid * kv_lora + g * GROUP + offs,
                          mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(val)))

        scale = amax / FP8_E4M3_MAX
        scale = tl.where(scale > 0.0, scale, 1.0)

        # --- Store scale as 4 uint8 bytes (float32 bitcast) ---
        scale_bits = scale.to(tl.uint32, bitcast=True)
        scale_b0 = scale_bits & 0xFF
        scale_b1 = (scale_bits >> 8) & 0xFF
        scale_b2 = (scale_bits >> 16) & 0xFF
        scale_b3 = (scale_bits >> 24) & 0xFF
        so = row_off + kv_lora + g * 4
        tl.store(cache_ptr + so + 0, scale_b0.to(tl.uint8))
        tl.store(cache_ptr + so + 1, scale_b1.to(tl.uint8))
        tl.store(cache_ptr + so + 2, scale_b2.to(tl.uint8))
        tl.store(cache_ptr + so + 3, scale_b3.to(tl.uint8))

        # --- Quantize + store fp8 bytes for this group ---
        for start in range(0, GROUP, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            mask = offs < GROUP
            val = tl.load(c_kv_ptr + pid * kv_lora + g * GROUP + offs,
                          mask=mask, other=0.0).to(tl.float32)
            val = val / scale
            val = tl.clamp(val, FP8_E4M3_MIN, FP8_E4M3_MAX)
            fp8_val = val.to(tl.float8e4nv)
            fp8_byte = fp8_val.to(tl.uint8, bitcast=True)
            qo = row_off + g * GROUP + offs
            tl.store(cache_ptr + qo, fp8_byte, mask=mask)

    # --- Store k_rope as bf16 -> 2 uint8 bytes each ---
    rope_base = kv_lora + ng * 4
    for start in range(0, rope_dim, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < rope_dim
        val = tl.load(k_rope_ptr + pid * rope_dim + offs, mask=mask, other=0.0)
        bf16_val = val.to(tl.bfloat16)
        bits16 = bf16_val.to(tl.uint16, bitcast=True)
        b0 = bits16 & 0xFF
        b1 = (bits16 >> 8) & 0xFF
        ro = row_off + rope_base + offs * 2
        tl.store(cache_ptr + ro + 0, b0.to(tl.uint8), mask=mask)
        tl.store(cache_ptr + ro + 1, b1.to(tl.uint8), mask=mask)


def fused_pack_b12x(
    c_kv: torch.Tensor,       # [t, kv_lora] float16
    k_rope: torch.Tensor,     # [t, rope_dim] float16
    cache: torch.Tensor,      # [max_tokens, 1, packed_width] uint8
    cs: int,                   # start offset
) -> None:
    """
    Fused FP8 pack + direct uint8 cache write.

    Drop-in replacement for _b12x_pack_new() in MLA:
        self._b12x_cache[cs:cs+seqlen, 0, :] = _pack_mla_kv(...)
    becomes:
        fused_pack_b12x(c_kv.squeeze(0), k_rope.squeeze(0), self._b12x_cache, cs)
    """
    t, kv_lora = c_kv.shape
    rope_dim = k_rope.shape[1]
    ng = kv_lora // GROUP
    packed_width = kv_lora + ng * 4 + rope_dim * 2

    cs_dev = torch.tensor(cs, dtype=torch.int64, device=c_kv.device)

    BLOCK = 128
    grid = (t,)

    _fused_pack_kernel[grid](
        c_kv, k_rope, cache, cs_dev,
        kv_lora=kv_lora, rope_dim=rope_dim, t=t, ng=ng,
        packed_width=packed_width, BLOCK=BLOCK,
    )
