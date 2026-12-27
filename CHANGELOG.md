# Changelog

## Unreleased

- Tests: integer `Shl` and `Shr` boundary vectors in the E16 device test (count taken modulo the width, OpenCL C 6.5.10; arithmetic `Shr`); no emitter change.

## 0.6.1 - 2026-12-27 (allocated by pm-assist; lock-only, not breaking)

- Deps: lock-only update (cc 1.15.0, libc 0.2.192, thiserror 2.0.24).

## 0.6.0 - 2026-12-24 (allocated by pm-assist; BREAKING: unpopped 0.157.1 and a new emitter form)

- Deps: unpopped, unpopped-vocab and unpopped-convert 0.143.12 -> 0.157.1. Read against 0.143.12: five new `Stmt` variants (`AtomicRmwL2`, `ImageQuery`, `LaneFact`, `MarkedMaskedLoad`, `SurfaceStore`); none belongs to a declined family, so they fall to the generic refusal like the other statements this emitter has not been taught.
- Emitter: `lower_kernel` spells an `F64`-to-`F32` `Cast` that rounds ties away (`NearestAway`): the nearest-even result, then the far neighbour when the value is exactly halfway to it, as Unpopped's reference does; 18 device checks (6 casts x 3 laptop devices) bit for bit. Any other float-to-float `NearestAway` cast stays declined.

## 0.5.2 - 2026-12-23 (allocated by pm-assist; additive: correctly rounded divide/sqrt device query and OpenClC division)

- Emitter: `lower_kernel` spells an integer-to-float `Cast` that rounds ties away (`NearestAway`; `I32`, `U32`, `I64`, `U64` to `F32` and `F64`) by choosing between the two neighbours by exact integer distance, ties away from zero; 180 device checks bit for bit on 3 laptop devices, and the tie rule flipped to `<` fails the test. A float-to-float `NearestAway` stays declined.
- Emitter: `OpenClC::with_correct_division` spells `F32` `Div`, `Recip`, `Rsqrt`, `Rem`, `Sigmoid` and `Silu` with the device's division, for a device whose new `Device::correctly_rounded_divide_sqrt` is true, built with `OpenClC::CORRECT_DIVISION_BUILD_OPTION` (`-cl-fp32-correctly-rounded-divide-sqrt`); the emitted source cannot carry the option, so the caller must pass it. On the RTX 4070 Laptop and the gfx1036, 16 checks (plain and `with_fp64`) came back 0 ULP from the oracle; the Intel CPU does not report the capability. Without the setting these stay declined by name. The `probe` example prints the capability.
- API (additive): `Device::single_fp_config` and `Device::correctly_rounded_divide_sqrt`.

## 0.5.1 - 2026-12-19 (allocated by pm-assist; additive: float Nextafter lowers)

- Emitter: `lower_kernel` spells a float `Nextafter` with the device built-in at `F64` and at `F32` without `with_fp64` (0 ULP against the oracle on 3 laptop devices); an `F32` `Nextafter` evaluated at `double` stays declined by name, as it would step the double lattice.
- Docs: ROADMAP X2 no longer lists narrow-integer reductions as scheduled (they lower since 0.0.38; an integer `Mean` stays declined because the oracle rejects it); H1 names its blocker (a per-OS runner on the rig, board 329).

## 0.5.0 - 2026-12-17 (allocated by pm-assist; **Breaking**: Unpopped repin 0.66 to 0.143)

- Docs, no behaviour change: the declined-by-name refusals now carry the statement name only (the helper is `declined_by_name`), and an obsolete doc under `docs/` is removed.
- Deps: unpopped, unpopped-vocab and unpopped-convert 0.66.4 -> 0.143.12 (`ScalarExpr::ConstInt` now holds an `i128`, so the tests convert and the emitter drops a redundant `i128::from`), opencl-sys 0.6.5 -> 0.6.7 (manifest floor raised), tree-sitter 0.27.2 -> 0.27.3. Read against 0.66.4: 69 new `Stmt` variants and no new `UnaryOp`, `BinaryOp` or `IntOp` variants, so no X2 decline lifts from new operations. The mbarrier, bulk-copy-on-an-mbarrier, async-copy-arrive and masked-collective variants (13) are declined by name like their families; `Wgmma*`, `Tcgen05Mma`, `Tcgen05Ld` and the other new variants fall to the generic refusal as before (left to the generic refusal).
- Tests: the Unix ICD file path (`vendor_dir_icds`, split out of `registered_icds`) is tested over a temp-dir fixture on every host, so Linux CI runs it.

## 0.4.2 - 2026-12-17 (allocated by pm-assist)

- CI: the `deny` job runs cargo-deny from the checksummed release binary of CodeRipper's composite action (no Docker Hub pull).

## 0.4.1 - 2026-11-29 (allocated by pm-assist; dependency currency: Unpopped 0.66.0 -> 0.66.4, zerocopy 0.8.66, lock refresh; no source change)

- Dependency currency: Unpopped 0.66.0 -> 0.66.4 (no new `Stmt`, `ScheduleHint`, `UnaryOp` or `BinaryOp` variants; read against 0.66.0), `zerocopy` 0.8.63 -> 0.8.66, and the rest of the lock to current. No source change.

## 0.4.0 - 2026-11-28 (allocated by pm-assist; **Breaking**: the Unpopped 0.64.0 -> 0.66.0 take)

- `openclownfish-clc` repins Unpopped 0.64.0 -> 0.66.0 (`OpenClC` implements `unpopped::backend::Backend`, so the pin is API).
- `Stmt::ScheduleHint` (a non-semantic scheduling hint) lowers to nothing; no AMD-lowering read exists, so it is ignored, and a test shows the text is byte-equal with and without it (also now for `Stmt::Assume`).
- The 22 libm ops new in 0.66.0 (15 `UnaryOp`: Cospi, CylBesselI0/I1, Erfcinv, Erfcx, Erfinv, J0, J1, Normcdf, Normcdfinv, RoundAway, Sinpi, Tgamma, Y0, Y1; 7 `BinaryOp`: Fdim, Hypot, Jn, Ldexp, RemIeee, Rhypot, Yn) are refused by name with a typed `UnsupportedKernel`, never spelled.

## 0.3.0 - 2026-11-28 (allocated by pm-assist; **Breaking**: the Unpopped 0.56.5 -> 0.64.0 take)

- `openclownfish-clc` repins Unpopped 0.56.5 -> 0.64.0 and lowers the new `Stmt::Assume` (a value fact) to nothing. `OpenClC` implements `unpopped::backend::Backend`, so the pin is part of its API: Breaking by the portfolio rule (pm-assist allocates the number).

## 0.2.7 - 2026-11-25 (allocated by pm-assist)

- CI only: the advisory `portfolio` job pins coderipper `467fd259` (CodeRipper 0.48.1), openclownfish#67.

## 0.2.6 - 2026-11-23 (allocated by pm-assist)

- Emitter: `lower_kernel` spells `F64` `Rsqrt` (`1.0 / sqrt(x)`, bit for bit), `Sigmoid` and `Silu` (`1.0 / (1.0 + exp(-x))`, limit 4 ULP) with the oracle's own formulas. `F32` stays declined (the device's float division). `Gelu` stays declined at both widths: `1 + erf(x / sqrt 2)` cancels for negative x, so the device's erf error is magnified without bound (7906 ULP measured on NVIDIA at F64).

## 0.2.4 - 2026-11-22 (allocated by pm-assist)
- Dependencies: Unpopped, `unpopped-vocab` and `unpopped-convert` 0.56.2 -> 0.56.5 (pm-kernels TASK 2026-11-21).
- Emitter: an `F64` `Atanh` is spelled again (`atanh`). Unpopped's oracle fix for it is in 0.56.5; measured against the Unpopped 0.56.5 oracle on the 3 laptop devices (NVIDIA RTX 4070 Laptop, AMD gfx1036, Intel OpenCL on a Ryzen 9 7940HX) it is within a 5 ULP limit, the same limit `Atanh` already had at F32 and the largest of the built-in limits (2 to 5) of the other lifted transcendentals; pass/fail against that limit only, not a tighter measurement (`tests/device_agrees_float_transcendental.rs`, no `F64` skip any more); the decline of 0.2.2 is lifted and its by-name test removed.

## 0.2.5 - 2026-11-22 (allocated by pm-assist)

- Emitter: `lower_kernel` spells an `F64` `Recip` as `1.0 / x`, bit for bit (F64 division is correctly rounded on the device and in the oracle). An `F32` `Recip` stays declined with `F32` `Div`. Test: `e_recip` in `tests/device_agrees_float_transcendental.rs` (267 to 270 checks on 3 devices).
- Emitter: `lower_kernel` spells float `Erf` and `Erfc` through the device built-ins (declined by name before). Stated limit 16 ULP (OpenCL's maximum for both); measured worst 3 ULP on the 3 laptop devices (NVIDIA RTX 4070 Laptop, AMD gfx1036, Intel OpenCL on a Ryzen 9 7940HX), F32, F32 under `with_fp64` (0 ULP) and F64. `Lgamma` stays declined by name: Unpopped's oracle returns NaN at `+inf` where the device (and C `lgamma`) return `inf`; reported to pm-kernels. `Gelu` and the division ops are unchanged. Tests: `tests/device_agrees_float_transcendental.rs` now 267 checks; a mutant spelling `Erf` as `erfc` fails it (2139095040 ULP against the limit 16).

## 0.2.3 - 2026-11-21 (allocated by pm-assist)

- Emitter: `lower_kernel` spells more float unary ops, all declined by name before. Exact (bit for bit, no rounding): `Floor`, `Ceil`, `Trunc`, `Round` (ties to even, `rint`), `Relu` (NaN-propagating, -0 kept), `Sign`, `Step`. Through the device built-ins with stated OpenCL ULP limits: `Exp2`, `Expm1`, `Log2`, `Log10`, `Log1p`, `Sinh`, `Cosh`, `Tan`, `Asin`, `Acos`, `Atan`, `Asinh`, `Acosh`, `Atanh`, `Cbrt` (limits 2 to 5; with `with_fp64` an F32 kernel is within 1 ULP of f32). Still declined by name: `Recip`, `Rsqrt`, `Sigmoid`, `Silu`, `Erf`, `Erfc`, `Gelu`, `Lgamma`, and an F64 `Atanh` (the oracle's `f64::atanh` is 1172 ULP off libm near -1, measured, so no device can agree with it to a bound).
- Tests: `tests/device_agrees_float_transcendental.rs` now 249 checks on the 3 laptop devices over two input ranges (one inside the domain of `asin`, `acos`, `atanh`); a mutant spelling `Floor` as `ceil` fails it.
- Docs: ROADMAP X2 records the kernel-IR float ops.

## 0.2.2 - 2026-11-20

- Emitter: `lower_kernel` spells the float binary ops `Copysign` and `RemTrunc` (`fmod`) bit for bit (the sign of a zero included), `Pow` and `Atan2` through the device built-ins within OpenCL's ULP maxima (`pow` 16, `atan2` 6; 1 ULP of f32 when an F32 kernel computes at `double` under `with_fp64`; measured worst 2 ULP on the 3 laptop devices), and the floored `Rem` (`a - floor(a / b) * b`) for F64 only. Declined by name: a float `Nextafter` (it steps the compute type's own lattice) and an F32 `Rem` (it divides, and the device's float division is not correctly rounded).
- Emitter: `lower_kernel` spells a float-to-integer `Cast` (`Clamp`, every rounding mode, NaN to 0, to `I32`, `U32`, `I64`, `U64`): the mode's built-in (`rint`, `trunc`, `floor`, `ceil`, `round`) then a clamping helper, so no out-of-range float-to-integer conversion is executed. Test: `tests/device_agrees_float_cast.rs`, 180 checks bit for bit on the 3 laptop devices (every tie, both zeros, NaN, both infinities, values past each destination's range); a mutant spelling `NearestEven` as `round` fails it. A float cast that is not `Clamp` is already ill-formed in Unpopped.
- Emitter: `lower_kernel` spells an integer-to-float `Cast` (`Wrap`; from `I32`, `U32`, `I64`, `U64` to `F32` and `F64`; `NearestEven`, `TowardZero`, `TowardNegInf`, `TowardPosInf`) as `convert_float_*` / `convert_double_*` with the mode's suffix. `NearestAway` has no OpenCL conversion and is declined by name; a float-to-float cast is declined. Test: `tests/device_agrees_int_to_float_cast.rs`, 144 checks bit for bit on the 3 laptop devices (values around 2^24 and 2^53 with exact ties, both extremes of each source); a mutant spelling `rte` as `rtz` fails it.
- Emitter: `lower_kernel` spells an `F64`-to-`F32` `Cast` (four rounding modes, `convert_float_*`) and an exact `F32`-to-`F64` one. Test: `tests/device_agrees_float_to_float_cast.rs`, 15 checks bit for bit (NaN equals NaN) on the 3 laptop devices (f32 ties, overflow, subnormals, both zeros, infinities); a mutant spelling nearest-even as toward-zero fails it. `NearestAway` into `F32` stays declined by name.
- Tests: `tests/device_agrees_float_binary.rs`, 39 checks on the 3 laptop devices over two input ranges with NaN, both infinities and both zeros; a mutant spelling `Copysign` as `hypot` fails it. The exact ops in this file and in `device_agrees_float_transcendental.rs` are now compared bit for bit including the sign of zero (the ULP distance cannot tell `-0` from `+0`); all still pass.

## 0.2.1

- Emitter: `lower_kernel` spells float `Max`, `Min`, `FmaxIeee` and `FminIeee` (helper functions that follow Unpopped's rules, not OpenCL's `fmax`/`fmin`: `Max`/`Min` move a NaN through, the `Ieee` pair suppress it, and a tie takes the first operand), float `Abs` and `Sqr`, and `Select` (condition tested `!= 0`: NaN true, -0 false). Before, a float `Max`/`Min` and `Select` were declined by name. Float `Sqrt`, `Exp`, `Log`, `Tanh`, `Sin` and `Cos` are spelled through the device's built-ins (before, declined by name): not bit-exact, so the test states OpenCL's per-op ULP maxima (F32: sqrt/exp/log 3, tanh 5, sin/cos 4; with `with_fp64`, computed at `double` and rounded once, 1 ULP; F64: sqrt 0, exp/log 3, tanh 5, sin/cos 4); measured worst on the 3 laptop devices was 2 ULP. `Recip`, `Rsqrt`, `Sigmoid`, `Silu` (a float division) and `Erf`, `Gelu` stay declined by name. Test: `tests/device_agrees_float_transcendental.rs`, 54 checks; a mutant spelling `Sin` as `cos` fails it.
- Tests: `tests/device_agrees_float_ops.rs`, 90 checks bit for bit against the launch interpreter on the 3 laptop devices, with NaN in either operand, both infinities and both zeros including `(-0, +0)` ties; two mutants (a tie rule changed from `>=` to `>`, `Select` tested `> 0` instead of `!= 0`) each fail it. The oracle's `FmaxIeee`/`FminIeee` is Rust's `f64::max`/`min`, whose sign for `(+0, -0)` is unspecified, so those kernels accept either zero there.
## 0.2.0

- **Breaking**: dependencies `unpopped`, `unpopped-vocab` and `unpopped-convert` 0.47.0 to 0.56.2 (0.48 to 0.56.0 were never published; the repin goes straight to 0.56.2). Who is affected: anyone who builds `openclownfish-clc` with the `parse` feature alongside their own `unpopped` (the `parse` feature pulls `unpopped-convert`, which moves with it).
- Emitter: `CopyAsync`, `AsyncCommit`, `AsyncWait`, `Collective` and `CollectiveTuple` are now declined by name in a typed `UnsupportedKernel` (CireSnave 2026-11-13), through `declined_by_name`; they no longer fall to the generic refusal. Tests: one per name (unit), and each but `CollectiveTuple` nested end to end in `If`, `While` and `For` inside `If`; mutation-checked per name.
- Tests: new `tests/declined_nested.rs` lowers kernels with a declined statement bare and nested in `If` (then and else), `For`, `While` and two deep, and checks the by-name error; mutation-checked (disabling the match fails all 4; swallowing the `If` then-block error fails the 2 `If` cases).
- Emitter: the by-name declines (`MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`, `Tcgen05Commit`, `WgmmaWait`) are now a `match` over the real `Stmt` variants, replacing the temporary `Debug`-name matcher; tests build real statements. `Stmt::For` carries an `unroll` hint, which is non-semantic and not lowered.

## 0.1.7

- Emitter: `lower_kernel` declines the mbarrier statements `MbarInit`, `MbarArrive`, `MbarCompleteTx`, `MbarWait`, `CopyBulk`, `Tcgen05Commit` and `WgmmaWait` by name, with a typed `UnsupportedKernel` error (CireSnave 2026-11-16: do not lower them to hardware operations from a vendor-neutral emitter). Tests: the matcher accepts each declined name and does not sweep up similar names or `CopyAsync`.
- Docs: `ROADMAP.md` C2 symbol count corrected to 41 (was 46).

## 0.1.6

- Docs only: a survey note on the two ideas the published crates rest on (a safe wrapper over a vendor OpenCL runtime; reading ICD and registry registrations and loading the library at run time with each entry point an `Option`). No code change.

## 0.1.5

- Docs and manifests for the first real publish of `openclownfish` and `openclownfish-sys`: a README in each crate (`readme =` set, so it is packaged) stating where they were tested and where not (Windows 11 laptop, 3 devices named; macOS runner reports no devices, -30; Linux and the desktop rig unverified; Windows and Linux only), the root README replaced to match, `rust-version = "1.88"` (measured: `libloading` 0.9.0 requires 1.88, and both crates check on 1.88.0 and 1.98.0, not on 1.87.0), and a `CHANGELOG.md` in each crate. The `openclownfish` README example is compiled as a doctest. No code change.

## 0.1.4

- Governance, no behaviour change: SPDX header on every `.rs` file and a reason on each `allow()` (GOV-010).

## 0.1.3

- CI: the portfolio workflow pin moves to coderipper `c72a6e0` (CodeRipper 0.47.5). No `.coderipper.toml` and no rule names in this repo, so there is nothing to migrate (the rename tool finds no config; a grep for the 14 old names finds 0 hits, and the same grep finds `skip-rule` nowhere because none is used).

## 0.1.2

- Emitter: `Backend::lower_kernel` now spells `F32` and `F64` kernels: float buffers, scalars, locals and `Shared` arrays; `Const`, `Add`, `Sub`, `Mul`, `Neg`, `Fma`, the six comparisons, and `Div` on `F64`. `F64` needs `OpenClC::with_fp64`. `#pragma OPENCL FP_CONTRACT OFF` is written. An `F32` statement follows the oracle (evaluated at `f64`, rounded once per statement): with `with_fp64` the leaves are widened to `double`; without it a statement may hold one rounding operation and a constant that is exactly an `f32`, and anything else is declined by name. Declined by name: float atomics (unchanged), float `Max`/`Min`, a cast from a float, the transcendental unary ops, `Select`, `F16`/`Bf16`, and `F32` `Div` (NVIDIA's float division is 1 ULP off the oracle, also when written at `double`; recorded in `docs/device-reports.md`).
- Tests: `device_agrees_float.rs` runs 27 kernels on 3 devices (a Horner loop, a branch with `Div`, `Neg`, `Fma` and a `Const`, a `While`; inputs with NaN, both infinities and both zeros) bit for bit against the interpreter. Evaluating `F32` at `float` instead of `double` fails the Horner kernel on NVIDIA (it was the first version, observed).
-

## 0.1.1

- Emitter: `Backend::lower_kernel` now spells `Stmt::For` (integer counter and bounds, `I32`, `U32`, `I64`, `U64`). It matches the oracle: bounds read once, the direction from the sign of the step, and a stop instead of a wrap when the next counter would leave the type; the advance is in the `for` header so `Continue` takes it, done in the unsigned type so signed counters never overflow in C. A zero step is a caller precondition. 0.47.0's `Stmt::For` carries no unroll hint, so no `#pragma unroll` is written.
- Tests: `device_agrees_for.rs` runs 36 kernels on 3 devices (plain, `Continue` and `Break`, nested; four integer types; ordinary, empty, negative-step, large-step and near-limit ranges) against the interpreter. A mutant that drops the limit stop hangs the device instead of failing.

## 0.1.0

- **Breaking**: dependencies `unpopped` and `unpopped-vocab` 0.45.17 to 0.47.0. Who is affected: anyone who builds `openclownfish-clc` with the `parse` feature alongside their own `unpopped` (the Unpopped types it exposes are 0.47.0 now), and anyone who stores `structure_key` tokens (the schema is sk8; sk7 tokens decline; nothing in this repository stores one). The `convert` feature of `unpopped` is now the separate crate `unpopped-convert` 0.47.0, which the `parse` feature depends on. Migration: pin `unpopped`, `unpopped-vocab` and `unpopped-convert` to 0.47.0, replace `unpopped::convert::` with `unpopped_convert::`, regenerate any stored `structure_key`. 0.46 made `Stmt::For` carry an unroll hint; the kernel-IR emitter still declines `For`. No emitter change.
- Tests: the whole device suite (32 suites, 78 tests) passes on 3 devices against the 0.47.0 oracle.

## 0.0.50

- Emitter: `Backend::lower_kernel` for the statement IR, a small subset. Integer kernels (`I32`, `U32`, `I64`, `U64`) with a launch shape, rank-1 buffers, scalar arguments, `Shared` arrays of static extent, `Let`/`Assign`/`Load`/`Store`, `If`/`While`/`Break`/`Continue`/`Return`, a block barrier, and `AtomicRmw` (`Add`, `Max`, `Min`, `And`, `Or`, `Xor`, `Exchange`) and `AtomicCas`, spelled as the OpenCL C 2.0 `atomic_fetch_*_explicit`, `atomic_exchange_explicit` and `atomic_compare_exchange_strong_explicit` (scope `Block` is `memory_scope_work_group`, `Device` is `memory_scope_device`). The atomics are opt-in with `OpenClC::with_c20_atomics(true)` and need `-cl-std=CL2.0` on a device that reports OpenCL C 2.0. Declined by name: float and 16-bit elements, the cluster-peer, peer and multicast places, subgroup, cluster and system scopes, `For`, collectives, async copies, MMA, calls, and everything else not listed. Out-of-bounds accesses are not trapped (a precondition).
- Tests: `device_agrees_atomics.rs` runs 68 kernels on the 2 OpenCL C 2.0 devices here (AMD GPU and CPU; NVIDIA reports C 1.2 and is skipped): each op on four integer types from 128 threads against the interpreter, an add whose returned old values are a permutation, a block-scope counter in `Shared` memory with barriers, and a compare-exchange loop reaching the maximum. A mutant that spells `Max` as a minimum is caught. Declines are checked in source.

## 0.0.49

- Emitter: an opt-in native `f16` path for devices that list `cl_khr_fp16`: `OpenClC::with_native_half(true)` (and `OpenClC::lists_native_half(extensions)` to read the device's list) swaps the integer decode and encode helpers for `(float)as_half(h)` and `as_ushort((half)x)` and adds the extension pragma. Storage stays a `ushort` pattern and arithmetic stays in `float`, rounded once to nearest even at the store, so results are the codec's; the serial and block kernels both use it. It is off by default, `for_extensions` does not turn it on, `bf16` has no native type and keeps its codec, and without it nothing changes.
- Tests: `device_agrees_native_half.rs` sends all 65536 f16 patterns through `x*1`, `x*0.5`, `x*0.25`, `x*2`, and `x*y` and `x+y` over a bijective pairing, on every device that lists the extension (the AMD GPU and the CPU here), and requires the oracle's bits and the codec's (two NaNs agree whatever their payload). It also runs a serial and a block `Sum` and `Max` reduction natively, checks the source gate (opt-in, f16 only, `ushort` storage), and on the device without the extension (NVIDIA) checks the codec path instead. A mutant that drops the encode's last mantissa bit is caught.

## 0.0.48

- Emitter: the block-reduce variant now serves `ArgMax` and `ArgMin`, so every reduction the serial emitter serves also has a work-group variant. Each work item folds a contiguous chunk of the row-major reduced extent, keeping the best value, its position and whether it saw any element; a neighbour-pair tree then takes the later chunk only when it is strictly better. That is the serial rule (ties keep the lower index, NaN is the greatest value, all NaN gives 0) and a total order, so the variant is `BitIdentical`. The "strictly better" test is one function shared by the serial and block kernels.
- Tests: `device_agrees_arg_reduce_block.rs` runs 594 cases on 3 devices (11 dtypes, both ops, three axis sets, block sizes 4, 16 and 64) where the kernel, the oracle and a host fold written from the rule agree. A mutant that takes the later chunk on a tie is caught. The earlier test that pinned the arg variant as declined is removed.

## 0.0.47

- Dependencies: `unpopped` and `unpopped-vocab` 0.45.12 to 0.45.17 (the oracle now covers the integer Max/Min cases and the new U33 rule). No emitter change; the whole device suite is re-run against the new oracle.

## 0.0.46

- Emitter: the block-reduce variant now serves `And`, `Or`, `Xor` (integer) and `MaxNum`, `MinNum`. `And` starts the tree from all ones and an empty extent still gives 0, as the serial fold does. A float `MaxNum` or `MinNum` starts from a NaN identity so a row of only NaN stays NaN, and reports `DeterministicallyDivergent` because such a row can return another NaN payload than the serial fold's last NaN; every other new case is `BitIdentical`. `ArgMax` and `ArgMin` still have no block variant.
- Tests: `device_agrees_reduce_ops_block.rs` runs 840 cases per device against the oracle (eight integer dtypes, f32, f64, bf16, f16, five axis shapes, block sizes 4, 16 and 64). A mutant giving `And` an identity of 0 is caught.

## 0.0.45

- Emitter: the block-scan and block-reduce variants (`lower_variants`) now serve bf16 and f16. The work-group tree folds in `float` over the decoded values, the result is rounded to the format once at the store, and the arguments are the stored `ushort` patterns. `Sum`, `Mean` and `Prod` report `DeterministicallyDivergent` (the tree reassociates), `Max` and `Min` `BitIdentical`. A fused post-expression over a half is still declined, for the variant as for the serial kernel, and the variants still keep to `Sum`, `Mean`, `Prod`, `Max` and `Min`.
- Tests: `device_agrees_half_block.rs` runs 630 cases on 3 devices against the oracle (both formats, five reduction ops over four axis shapes, scans forward, reverse, inclusive and exclusive over rows longer than the block, block sizes 4, 16 and 64). A mutant that drops the re-encode at the block-scan store is caught.

## 0.0.44

- Emitter: serial `ArgMax` and `ArgMin` over every dtype served (floats, halves and all eight integers), giving an `I64` index in the row-major order of the reduced axes. This is the first kernel whose output dtype differs from the compute dtype: `lower` now admits that only for an arg reduction with `out_dtype = Some(I64)`, which the plan gate requires. NaN orders as the greatest value, ties keep the lower index, and a row of only NaN gives 0 (KISS-OPS-6.11-0007, the oracle's `arg_fold`). The block-reduce variant still declines them.
- Tests: `device_agrees_arg_reduce.rs` runs 198 cases on 3 devices (11 dtypes, both ops, three axis shapes) where the kernel, the oracle and a host fold written from the rule all agree, on a corpus with ties, NaNs, an all-negative row, equal zeros and an all-NaN row. Letting ties go to the last index and letting `ArgMin` take a NaN each fail it.

## 0.0.43

- Emitter: serial `And`, `Or` and `Xor` reductions over every integer dtype (seeded by the first element, as the oracle does; a float bit fold is declined by name), and `MaxNum` and `MinNum` over floats, halves and integers (a NaN element is skipped and a NaN accumulator replaced, so a row of only NaN stays NaN, where `Max` and `Min` keep a NaN once seen). The block-reduce variant stays on Sum, Mean, Prod, Max and Min. `ArgMax` and `ArgMin` are still declined by name.
- Tests: `device_agrees_reduce_ops.rs` runs 840 reduction cases on 3 devices against the oracle (eight integer dtypes, f32, f64, bf16, f16, five axis shapes), with a control that the data separates the `Max` and `MaxNum` NaN rules. Disabling the NaN skip and turning the `And` fold into an `Or` each fail it.

## 0.0.42

- Emitter: bf16 and f16 serial reductions (`Sum`, `Prod`, `Max`, `Min`, `Mean`) and scans (forward, reverse, inclusive, exclusive). The fold runs in `float` over the decoded values and each stored result is rounded once to the format, to nearest even, which is what the oracle's `f64` fold plus one encode gives on exactly representable data. A fused post-expression over a half is declined by name (only the plain fold is checked), and the block-scan and block-reduce variants decline halves.
- Tests: `device_agrees_half_reduce.rs` runs 234 reduction and scan cases on 3 devices against the oracle (`Mean` within one step of the format, the rest bit for bit). Doubling the stored reduction and the stored scan value are each caught. The old by-name refusal of half reductions is replaced by a check that they lower and that a fused post is declined.

## 0.0.41

- Emitter: u32 and u64 kernels (elementwise, serial reductions and scans). Wrapping `+ - *` and `<<` go through the same unsigned type, `>>` is logical, a shift count is masked by OpenCL C, and integer `Div` is guarded by the zero-divisor rule only (no `MIN / -1` case); integer constants at the unsigned types check `0..2^bits-1` (u8 and u16 constants used the 64-bit signed range before).
- Tests: `device_agrees_unsigned.rs` runs 108 elementwise cases (the oracle, a host formula and the device all agree) and 48 reduction and scan cases on 3 devices. A zero-divisor mutant and an integer `Prod` mutant each fail it. The old by-name refusal of unsigned division is replaced by a refusal of an unserved dtype (`F32Strict`).

## 0.0.40

- Deps: unpopped and unpopped-vocab 0.45.12 (from 0.43.2), per the PM's repin notice. Unpopped now declines four async and collective statements by name at its own plan gate; this emitter lowers none of them.

## 0.0.39

- Docs: ROADMAP row PS1 notes that this crate lowers no async-copy or collective statement, and that the parser refuses OpenCL's `async_work_group_copy`, `wait_group_events`, `work_group_` and `sub_group_` names. No code change.

## 0.0.38

- Emitter: i8, u8, i16 and u16 `Sum`, `Prod`, `Max` and `Min` reductions now lower (ROADMAP E19). Unpopped's oracle covers them from 0.40.16, so the by-name decline is gone; integer `Mean` stays declined by name.
- Tests: `device_agrees_narrow_reduce.rs` runs 240 narrow reductions on 3 devices bit for bit against the oracle (wrapping included). Turning the integer `Sum`'s `+` into `-` makes it fail.

## 0.0.37

- Tests: ROADMAP E18 idioms proved through this crate's `OPENCL_C` front end. A `Mean` post, exclusive, reverse and reverse-exclusive scans lift, emit and agree bit for bit with the source kernel on every device (11 cases per device); the N-D `get_global_id` elementwise form and the 2-D row loop lift, and near-miss spellings are refused.
- Flipping `exclusive` or `reverse` in the serial scan emitter makes the test fail.

## 0.0.36

- Tests: the bf16 and f16 device differential (`device_agrees_half.rs`) now covers `FmaxIeee`, `FminIeee` and `Pow`, which were emitted but unchecked since 0.0.33 and 0.0.34. 288 case runs agree on all 3 laptop devices (NVIDIA RTX 4070 Laptop, AMD gfx1036, Intel CPU; Windows booted), 36 of them new. `Pow` is held to one step of the format, as the other float-computed operations are. No emitter change.
- The first run found one disagreement, and it is not a kernel defect: for `FmaxIeee(-0, +0)` the device returned `-0` and the oracle `+0`. IEEE 754 maxNum/minNum, OpenCL `fmax` and Rust's `f64::max` leave the sign of a zero tie unspecified, and the f32 differential already treats it as open. The half test now does the same, but only when both inputs are zero (`Check::ZeroTie`); every other result is byte for byte, except that two NaNs agree.
- Removing the NaN handling from `ocl_fmax` (so a NaN operand propagates) makes the test fail on a NaN input.

## 0.0.35

- Deps: unpopped and unpopped-vocab 0.43.2 (from 0.40.0). `ReduceOp` gained `And`, `Or`, `Xor`, `MaxNum`, `MinNum`, `ArgMax` and `ArgMin`; the emitter declines each by name in `reduction_facts` (an unreachable arm backs the match), so no emitted kernel changes.
- Emitter: integer `Div`, and the integer `Rem` composition over it, by the total rule of Unpopped `docs/int-div-shift-semantics.md` (ROADMAP E16): a zero divisor gives the dividend and `MIN / -1` gives `MIN`, through an `ocl_idiv` helper that evaluates each operand once (OpenCL C 6.5.1 leaves both unspecified). Integer comparisons (1 or 0 in the element type), `Select` and `ConstInt` are spelled too, so the `Rem` composition plans. `OpenClC` now returns `true` from `Backend::total_integer_ops`, which opens Unpopped's plan gate for it at I32 and I64. U32 and U64 stay refused as unsupported dtypes (the emitter has no unsigned type), and 8- and 16-bit `Div` is not admitted by the gate.
- Tests: `device_agrees_int_div.rs` runs `Div`, `Rem`, comparison with `Select`, and `ConstInt` (including `MIN`) at I32 and I64 on all 3 laptop devices (NVIDIA RTX 4070 Laptop, AMD gfx1036, Intel CPU; Windows booted): 60 case runs, each against a host function written from the document and against Unpopped's plan oracle. The inputs hold every pairing of `MIN`, `MAX`, `-1`, `0`, `1` and large values. Removing the guard from `ocl_idiv` makes the test fail on the first device.
- Not covered: the Intel CPU runtime issue in `docs/device-reports.md` is unchanged; rig results are UNVERIFIED (the PM has no read of the rig's boot state).

## 0.0.34

- Emitter: f16 elementwise kernels, contiguous and strided (X2 PR3), the same way as bf16: stored as its 16-bit pattern in a `ushort`, computed in `float`, through an integer decode/encode in the kernel. It needs no `cl_khr_fp16`, so it runs on NVIDIA too, which has no such extension; native `half` arithmetic was not used because it would round after every operation where the oracle rounds once at the store. A store rounds to nearest even; an f16 NaN created by an operation is the canonical quiet NaN with its sign (the oracle's rule); `Neg`, `Abs`, `Max`, `Min` and `Select` move bits as for bf16. A constant must be exactly representable in f16.
- Tests: `device_agrees_bf16.rs` became `device_agrees_half.rs` and covers both formats: 252 elementwise case runs and the strided cases agree with the oracle on all 3 laptop devices (NVIDIA included), and every one of the 65536 patterns of each format goes through decode, an exact scaling (x1, x0.5, x2) and encode, which exercises subnormal rounding and overflow. A planted tie-to-even bug in the f16 encoder fails it.
- f16 reductions and scans are declined by name, as for bf16.

## 0.0.33

- Emitter: bf16 elementwise kernels, contiguous and strided (X2 PR2). bf16 is stored as its 16-bit pattern in a `ushort` and computed in `float`: a load is a shift, a store rounds to nearest even and keeps a NaN quiet with its payload's top bits. As in Unpopped's oracle, `Neg`, `Abs`, `Max`, `Min` and `Select` on stored values move bits (a NaN payload, a signalling NaN and the sign of a zero survive); every other operation computes in float and rounds once at the store. `+ - * /`, the comparisons, `Select`, `Max`/`Min`, `Neg`/`Abs`, `sqr recip sqrt rsqrt exp log` are served; a constant must be exactly representable in bf16. 126 elementwise case runs plus the strided cases agree with the oracle on all 3 laptop devices: bit moves, comparisons and `+ - *` byte for byte (two NaNs agree where an operation creates one), `/ sqrt exp log` within one bf16 step.
- bf16 reductions and scans are declined by name (elementwise only so far); f16 is the next PR.

## 0.0.32

- Emitter: i8, u8, i16 and u16 elementwise kernels and scans (serial and block-scan variants). `+ - *` and `<<` compute in `uint` and convert back, so they wrap at the element width (a 16-bit product overflows `int`); shifts promote to `int` and take the count modulo 32, Unpopped's rule for every type narrower than 32 bits. 192 elementwise case runs plus the extended scan cases agree bit for bit with the oracle on all 3 laptop devices; the oracle also agrees with the ruled shift formula (X2).
- Narrow-integer reductions are declined with a named reason: Unpopped's oracle scopes integer reductions to i32 and i64 and panics on a narrower dtype, so they would have no referee. bf16 and f16 are not started.
- Internal: the emitter's integer limits (the Max and Min identities) come from the type, not a per-dtype match.

## 0.0.31

- Deps: unpopped and unpopped-vocab 0.40.0 (Breaking upstream: `Stmt::AtomicRmw` in the kernel IR). The emitter lowers `KernelPlan` and never consumes the kernel-layer `Stmt` IR, so no arm is needed and no emitted kernel changes; a kernel-IR emitter (atomic add/max/min on integers) is not started. Every device differential passes unchanged on all 3 laptop devices.

## 0.0.30

- Deps: unpopped and unpopped-vocab 0.39.1 (0.39 is Breaking upstream: windows with no in-bounds tap are declined, and the oracle takes integer shift counts modulo the width). The emitter serves only elementwise, reduction and scan accesses, so it has no windowed op that the tap rule could reach; the integer shift differential (negative and over-wide counts) and every other device differential pass unchanged on all 3 laptop devices.

## 0.0.29

- Emitter: reductions over several inputs are served (dot product, weighted Max/Min, a dot with a fused post), by the serial kernel and the `blockreduce` variant. Kernel arguments: the input pointers, `out`, `shape{d}`, then `s{k}_{d}` for every input `k` in turn, `so_{j}`, `n_out`; each input is read through its own strides, so a broadcast input (stride 0) needs only its smaller buffer. A single-input reduction takes the same arguments as before. The cases (f32/f64/i32/i64, two shapes, four axis sets, dense and broadcast second input, serial and block sizes 8 and 32) agree bit for bit with the oracle on all 3 laptop devices (X2).

## 0.0.28

- Emitter: reductions with a fused post-expression are served, by the serial kernel and the `blockreduce` variant alike. The post reads the finalized fold (after `Mean`'s division) as `Reduced(0)`, may use constants, and is spelled in the element type (`norm2 = sqrt(sum(x*x))`, scale-and-offset, integer `red*red`). An input in a post is refused (Unpopped's plan gate rejects it first). 144 cases per device (serial and block sizes 8 and 32, f32/f64/i32/i64, two shapes, four axis sets) agree with the oracle on all 3 laptop devices; posts that round (`sqrt`, `Mean`) are compared within 4 ulp, the rest bit for bit (X2).

## 0.0.27

- Emitter: `OpenClC::lower_variants` also offers a `blockreduce` variant of every reduction the serial emitter serves: one work-group per output element (global = `n_out * B`, local = `B`, `-D OCF_BLOCK=n`, default 64). Each work item folds a contiguous chunk of the row-major reduced extent, then a neighbour-pair tree in `__local` memory combines the chunks in order, so Max/Min keep the serial fold's tie and NaN rule. Float Sum/Mean/Prod are `DeterministicallyDivergent`; Max/Min and integer reductions are `BitIdentical`. An empty reduced extent returns the serial seed. 170 oracle cases per device at block sizes 8 and 32, a NaN/signed-zero Max/Min bit-comparison against the serial kernel, and the empty-extent case agree on all 3 laptop devices (X2).
- Internal: the reduction emitter's parameter list and addressing are shared between the serial and block kernels; the serial kernel's output is unchanged.

## 0.0.26

- Deps: unpopped and unpopped-vocab 0.38.4. Workspace tests, including every device differential on the 3 laptop devices, pass unchanged.

## 0.0.25

- Deps: unpopped and unpopped-vocab 0.38.3.
- Test: integer `<<` and `>>` with negative and over-wide counts (-bits..2*bits) are bit-exact against the ruled total semantics (count unsigned, modulo the width) on every device; no emitter change was needed because OpenCL C masks the count. Integer division remains refused.

## 0.0.24

- Emitter: `OpenClC::lower_variants` offers a `blockscan` variant of every scan the serial emitter serves: one work-group per row, a local-memory Hillis-Steele scan per chunk of `OCF_BLOCK` elements (default 64, set with `-D OCF_BLOCK=n`), a carry across chunks for longer rows. Float Sum/Prod are `DeterministicallyDivergent`; Max/Min and integer scans are `BitIdentical`. 260 cases at block sizes 8 and 32 agree with the oracle on all 3 laptop devices (X2).

## 0.0.23

- Test: no tracked text file may contain a raw NUL byte (scans the git index; population control; seen red on an injected NUL).

## 0.0.22

- Emitter: strided offsets and the coordinate unravel come from unpopped::cfamily (strided_offset_expr, unravel_decomp) instead of local copies; emitted kernels are unchanged and every device differential still passes.
- Deps: unpopped and unpopped-vocab 0.38.1.

## 0.0.21

- Loader: `icd` module lists the drivers the system registers (Windows: Khronos registry key and display-adapter `OpenCLDriverName`, read through the `winreg` crate, no program is run; Unix: `.icd` files) and whether each loads; the probe prints them before the platform list (C2).
- Deps: unpopped and unpopped-vocab 0.38.0.

## 0.0.20

- Parser: naive OpenCL C accumulator-loop reductions (sum, prod, max, min, with a pre-map) and scans (cumsum, cummax) lift through the OPENCL_C frontend; the emitted kernel matches the source kernel run as written, bit-exact on every device (X1).

## 0.0.19

- Emitter: serial per-row scans (Sum, Prod, Max, Min; f32, f64, i32, i64; forward or reverse; inclusive or exclusive; per-element pre-map) in Baracuda's argument convention; 132 cases bit-exact on every device (X2).

## 0.0.18

- Deps: unpopped and unpopped-vocab 0.37.0.
- Tests: f64 reductions have a device differential, bit-exact on every cl_khr_fp64 device (36 more cases per device) (X2).

## 0.0.17

- Emitter: serial per-output reductions (Sum, Mean, Prod, Max, Min; f32, i32, i64) over any axis set, with or without keepdim, in Baracuda's argument convention; 100 cases bit-exact (Mean within 1 ULP) on every device (X2).

## 0.0.16

- Docs: HANDOFF rewritten for the next session.

## 0.0.15

- Emitter: i32/i64 wrapping + - *, bitwise and shift operators, bit-exact on every device (X2).

## 0.0.14

- Emitter: strided schedule (transposed, broadcast, rank-3, Coord) in Baracuda's argument convention, bit-exact on every device (X2).

## 0.0.13

- Emitter: f64 behind cl_khr_fp64 (OpenClC::for_extensions); OpenClC is now a struct, use OpenClC::new() (X2).

## 0.0.12

- Emitter: six comparisons and Select, bit-exact over the NaN/inf/zero grid on every device (X2).

## 0.0.11

- Device limits and extensions (compute units, work-group size, memory, fp64/fp16); probe prints host OS and limits; docs/device-reports.md (H1).

## 0.0.10

- Emitter: Max, Min, FmaxIeee, FminIeee, Pow; parser lifts OpenCL math names via Unpopped 0.35.3 Frontend tables (X1/X2).

## 0.0.9

- Emitter: abs, sqr, recip, sqrt, rsqrt, exp, log with device differential tests (X2).

## 0.0.8

- X1 v1: OPENCL_C frontend lifts elementwise OpenCL C kernels to the IR (feature parse); emitter accepts Vectorized plans.

## 0.0.7

- Added openclownfish-clc: v1 OpenCL C emitter (f32 contiguous elementwise) with a device-vs-oracle differential test (X2).

## 0.0.6

- Safe layer part 2: Program (build log surfaced), Kernel, unsafe launch, Event with profiling (C4).

## 0.0.5

- Safe layer part 1: Context, Queue, Buffer with bounds-checked blocking read/write (C3). Design note records the Unpopped lane's answers.

## 0.0.4

- Docs: OpenCL C parser/emitter design note (X1/X2); ROADMAP rows updated.

## 0.0.3

- Loader resolves 46 OpenCL entry points; Runtime::missing_entry_points() and probe report what a driver lacks (C2).

## 0.0.2

- Docs: ROADMAP row M1 (macOS), no macOS support claimed.
