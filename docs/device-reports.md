# Device reports

Output of `cargo run --example probe`, one section per machine **and per boot**. The desktop rig
dual-boots, so a result is only valid for the OS it was taken on; the other OS stays UNVERIFIED until it
boots (PM ruling, board 329, 2026-10-31).

## Laptop, Windows 11 (booted), openclownfish 0.0.11, 2026-10-31

```
host: windows x86_64
library: OpenCL.dll
missing entry points: []
platform: NVIDIA CUDA | NVIDIA Corporation | OpenCL 3.0 CUDA 13.4.96
  device: NVIDIA GeForce RTX 4070 Laptop GPU | Gpu | OpenCL 3.0 CUDA | C OpenCL C 1.2
    units 36 | work-group 1024 | global 8187 MiB | max alloc 2046 MiB | local 48 KiB | fp64 yes | fp16 no | 26 extensions
platform: AMD Accelerated Parallel Processing | Advanced Micro Devices, Inc. | OpenCL 2.1 AMD-APP (3652.0)
  device: gfx1036 | Gpu | OpenCL 2.0 AMD-APP (3652.0) | C OpenCL C 2.0
    units 1 | work-group 256 | global 36769 MiB | max alloc 30818 MiB | local 64 KiB | fp64 yes | fp16 yes | 25 extensions
platform: Intel(R) OpenCL | Intel(R) Corporation | OpenCL 3.0 WINDOWS
  device: AMD Ryzen 9 7940HX with Radeon Graphics | Cpu | OpenCL 3.0 (Build 0) | C OpenCL C 3.0
    units 32 | work-group 8192 | global 64727 MiB | max alloc 32363 MiB | local 256 KiB | fp64 yes | fp16 yes | 46 extensions
```

Notes: the NVIDIA stack reports OpenCL C 1.2 on an OpenCL 3.0 platform (3.0 allows that), so a
kernel needing 2.0 features cannot be assumed there. `cl_khr_fp16` is absent on the NVIDIA device,
which gates any half-precision emission.

## Finding: Intel CPU runtime, masked local-memory scan step (laptop, Windows, 2026-10-31)

A Hillis-Steele step written as `if (lid >= off) left = buf[lid - off];` barrier `if (lid >= off) buf[lid] = comb(left, buf[lid]);` barrier gave wrong f32 Prod results from the Intel CPU runtime at work-group size 32 (row of 19, wrong from element 16, the `off = 16` step); the same kernel was right on the NVIDIA and AMD devices, and the Intel CPU was right at size 8. Written branch-free (`left = buf[lid >= off ? lid - off : lid]`, barrier, `buf[lid] = lid >= off ? comb(left, mine) : mine`, barrier) it agrees everywhere. I read the masked form as valid OpenCL C, but I did not isolate the cause (driver fault or an error of mine): treat it as unconfirmed. The emitter uses the branch-free form.

## Finding: NVIDIA float division is not correctly rounded (laptop, Windows, 2026-11-15)

An `F32` `x / y` kernel on the RTX 4070 Laptop (OpenCL C 1.2 stack) came back 1 ULP from Unpopped's oracle in 1 of 128 lanes (bits `..e3` against `..e2`); `x * y` agreed on all lanes and all three devices. This is within what OpenCL C allows (float division is bounded at 2.5 ULP; correct rounding is optional), so it is not a fault. Dividing at `double` and rounding once did not help: the compiler narrows `(float)((double)a / (double)b)` back to its float division (same wrong lane). The kernel emitter therefore declines `F32` `Div` by name unless `OpenClC::with_correct_division` is set (2026-12-19: the RTX 4070 Laptop and the gfx1036 report `CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT`, and with `-cl-fp32-correctly-rounded-divide-sqrt` the division agrees with the oracle bit for bit; the Intel CPU does not report it); `F64` `Div` (correctly rounded by the OpenCL C rules) agrees on all three devices.

A second difference, in the oracle and not a device fault: Unpopped evaluates an `F32` expression at `f64` and rounds once per statement, so `acc * x + y` is one rounding where C on `float` operands is two. The emitter matches the oracle by evaluating `F32` statements at `double` (needs `cl_khr_fp64`); without it only a statement of one rounding operation is accepted.

## Desktop rig (RTX 4060, Radeon VII, Arc A770, Tesla P40)

- Windows: UNVERIFIED (not booted for this project yet).
- Linux (PoCL, Mesa rusticl): UNVERIFIED (not booted for this project yet).
