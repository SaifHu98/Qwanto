# Q8_0 AVX-VNNI kernel contract

Status: **opt-in**. The default Q8_0 path is AVX2 with fp32 activations; VNNI is
not selected automatically.

## Selection

- `qwn_select_cpu_kernel("vnni")`, `qwnrun --kernel vnni`, or
  `QWN_FORCE_VNNI=1` select it explicitly.
- `qwn_q8_0_kernel_name()` reports `"vnni"` only when VNNI was requested and the
  host and build support it. `auto` reports `"avx2"` on an AVX2 host.
- Use `--kernel avx2` to return to the exact fp32-activation path.
- If the VNNI kernel was not compiled, or the CPU lacks AVX-VNNI, the selection
  is rejected rather than silently running a different Q8_0 kernel.

## Numerical contract

The weight payload is unchanged: 32 signed int8 values and one fp16 block scale
per Q8_0 block. The activation row is quantized once, per 32-value block:

```text
s_b = max_i |x_bi| / 127
q_bi = round(x_bi / s_b), clamped to [-127, 127]
```

For a non-zero block this gives `|x_bi - s_b*q_bi| <= s_b/2`. A zero block uses
`q = 0` and contributes no error. VNNI's unsigned-byte input is obtained by
biasing the signed weights with `+128`; the `128 * sum(q_activation)` term is
removed exactly before the per-block float scale is applied.

Against the AVX2 fp32-activation result, for each output value:

```text
E = |y_vnni - y_avx2|
D = sum_b (w_scale_b * amax_b * sum_i |w_bi|)

E <= D / 254 + fp32_accumulation_error
E / D <= 0.5 / 127 = 0.003937...   (0.394%)
```

`w_scale_b` is the fp16 block scale, `w_bi` the signed int8 weights, and
`amax_b = max_i |x_bi|`. The `/254` follows from `s_b/2 = amax_b/254`. The
implementation test allows `2e-5 * (|y_avx2| + 1)` for float accumulation
order in addition to the quantized bound.

This bound assumes block-aligned `K` (`K % 32 == 0`) and `K <= 16384`. A
non-block `K` uses the existing scalar tail path. A larger block-aligned `K`
falls back to AVX2 because the bounded VNNI activation workspace is exceeded;
those outputs use the AVX2 contract, not this VNNI bound. The VNNI batch entry
point reuses the per-token path, so it does not claim bit-identical AVX2 batch
output.

## Top-k is a separate claim

The error bound does **not** imply that top-k indices are preserved. Two logits
can be closer than the error bound and swap order. Top-k stability is asserted
only for checked fixtures:

- `c/tests/test_q8_0_gemv.c`: per-output contract plus top-4 equality between
  AVX2 and VNNI on deterministic matrix fixtures.
- `c/tests/test_moe_prefill_parity.py`: the synthetic Q8_0 routed-MoE fixture
  runs `--kernel avx2` and `--kernel vnni`; it compares the FNV hash of selected
  experts and the top-1/top-4 output logits. The hash is emitted as
  `moe_hash=` in `PREFILL_DONE`.

These fixture checks are not evidence that every model's routing is unchanged.
Before VNNI could become a default, real-model routing/logit stability and a
measured performance benefit must be established separately.

## Observed test result

On the local AVX-VNNI host, the C fixture's worst input-L1-normalized error was
`0.000418`, below the `0.5/127` contract ceiling. The routed-MoE fixture's
selected-expert hash and top-4 logits matched AVX2. The fixture is synthetic and
does not constitute a model-quality or speed claim.
