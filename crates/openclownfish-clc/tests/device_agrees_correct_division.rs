// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Backend::lower_kernel` for `F32` `Div`, `Recip`, `Rsqrt`, `Rem`, `Sigmoid` and `Silu` under
//! `OpenClC::with_correct_division`, on every OpenCL device that reports
//! `CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT`, built with `-cl-fp32-correctly-rounded-divide-sqrt`,
//! against Unpopped's launch interpreter. `Div`, `Recip`, `Rsqrt` and `Rem` must match bit for
//! bit (two NaNs agree); `Sigmoid` and `Silu` go through the device's `exp`, so they are held
//! to 4 ULP. A device that does not report the capability is skipped, and without the setting
//! the statements stay declined.

use openclownfish::{Context, Program, Runtime};
use openclownfish_clc::OpenClC;
use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const BLOCK: u32 = 32;
const GRID: u32 = 4;
const T: usize = (BLOCK * GRID) as usize;

fn width(e: ElementKind) -> usize {
    if e == ElementKind::F32 { 4 } else { 8 }
}

fn bx(e: ScalarExpr) -> Box<ScalarExpr> {
    Box::new(e)
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(bx(a), bx(b))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(bx(a), bx(b))
}

fn local(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn gtid() -> ScalarExpr {
    add(
        mul(
            ScalarExpr::Exec(ExecId::BlockIdx(0)),
            ScalarExpr::Exec(ExecId::BlockDim(0)),
        ),
        ScalarExpr::Exec(ExecId::ThreadIdx(0)),
    )
}

fn at(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![gtid()],
    }
}

fn launch(mut k: KernelFn) -> KernelFn {
    k.launch = Some(LaunchShape::new([BLOCK, 1, 1], [GRID, 1, 1]));
    k
}

/// Locals: 0 x, 1 y, 2 result.
fn kernel(name: &str, e: ElementKind, body: Vec<Stmt>) -> KernelFn {
    let mut stmts = vec![
        Stmt::Load {
            local: 0,
            place: at(0),
        },
        Stmt::Load {
            local: 1,
            place: at(1),
        },
        Stmt::Let {
            local: 2,
            init: ScalarExpr::Const(0.0),
        },
    ];
    stmts.extend(body);
    stmts.push(Stmt::Store {
        place: at(2),
        value: local(2),
    });
    launch(KernelFn::new(
        name,
        e,
        vec![
            Param::buffer("x", e, BufferRole::Read, Some(1)),
            Param::buffer("y", e, BufferRole::Read, Some(1)),
            Param::buffer("out", e, BufferRole::ReadWrite, Some(1)),
        ],
        vec![
            LocalDecl::scalar(e),
            LocalDecl::scalar(e),
            LocalDecl::scalar(e),
            LocalDecl::scalar(ElementKind::I32),
        ],
        Block(stmts),
    ))
}

/// A deterministic value in `[0, 1)`.
fn unit(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

fn bytes(v: f64, e: ElementKind) -> Vec<u8> {
    if e == ElementKind::F32 {
        (v as f32).to_le_bytes().to_vec()
    } else {
        v.to_le_bytes().to_vec()
    }
}

/// `(x, y)` buffers. With `specials`, lanes of `x` carry NaN, the infinities and the zeros;
/// without, `x` is in `[0.5, 2)` so a `While` on its square ends.
fn inputs(e: ElementKind, specials: bool) -> Vec<Vec<u8>> {
    let mut s = 0x1234_5678_9abc_def0u64;
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for t in 0..T {
        let mut x = if specials {
            (unit(&mut s) - 0.5) * 8.0
        } else {
            0.5 + unit(&mut s) * 1.5
        };
        if specials {
            x = match t % 16 {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 => f64::NEG_INFINITY,
                3 => -0.0,
                4 => 0.0,
                _ => x,
            };
        }
        let mut y = (unit(&mut s) - 0.5) * 8.0;
        if y == 0.0 {
            y = 1.0;
        }
        xs.extend(bytes(x, e));
        ys.extend(bytes(y, e));
    }
    vec![xs, ys, vec![0u8; T * width(e)]]
}

fn oracle(k: &KernelFn, init: &[Vec<u8>], e: ElementKind) -> Vec<u8> {
    let mut args: Vec<KernelArg> = init
        .iter()
        .map(|b| KernelArg::Buffer(TypedBuffer::new(e, vec![T as i64], vec![1], b.clone())))
        .collect();
    run_launch(k, &mut args).expect("the interpreter runs the kernel");
    match args.pop() {
        Some(KernelArg::Buffer(b)) => b.bytes,
        _ => unreachable!(),
    }
}

fn device(
    ctx: &Context,
    queue: &openclownfish::Queue,
    backend: &OpenClC,
    k: &KernelFn,
    init: &[Vec<u8>],
) -> Result<Vec<u8>, String> {
    let g = backend.lower_kernel(k).expect("lowers");
    let prog = Program::build(ctx, &g.source, OpenClC::CORRECT_DIVISION_BUILD_OPTION)
        .map_err(|e| format!("{e}\n{}", g.source))?;
    let mut kern = prog.kernel(&g.name).unwrap();
    // The buffers must outlive the launch.
    let mut held = Vec::new();
    for (i, b) in init.iter().enumerate() {
        let buf = ctx.create_buffer(b.len()).unwrap();
        queue.write_buffer(&buf, 0, b).unwrap();
        kern.set_arg_buffer(i as u32, &buf).unwrap();
        held.push(buf);
    }
    // SAFETY: every access is by construction inside its buffer; `held` outlives the launch.
    unsafe { queue.launch(&kern, &[T], Some(&[BLOCK as usize])) }
        .unwrap()
        .wait()
        .unwrap();
    let last = init.len() - 1;
    let mut raw = vec![0u8; init[last].len()];
    queue.read_buffer(&held[last], 0, &mut raw).unwrap();
    Ok(raw)
}

/// Distance in ULPs of two f32 values given as little-endian bytes; any two NaNs are 0 apart.
fn ulps(x: &[u8], y: &[u8]) -> u64 {
    let (a, b) = (
        f32::from_le_bytes(x.try_into().unwrap()),
        f32::from_le_bytes(y.try_into().unwrap()),
    );
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    if a == b {
        return 0;
    }
    let key = |v: f32| {
        let i = v.to_bits() as i32;
        i64::from(if i < 0 { i32::MIN.wrapping_sub(i) } else { i })
    };
    key(a).abs_diff(key(b))
}

#[test]
fn f32_division_family_agrees_with_the_oracle_when_correctly_rounded() {
    let Ok(rt) = Runtime::load() else { return };
    let Ok(platforms) = rt.platforms() else {
        return;
    };
    let e = ElementKind::F32;
    let un = |op| ScalarExpr::Unary(op, bx(local(0)));
    // (name, value, wide only, tolerance in ULPs)
    let cases: Vec<(&str, ScalarExpr, bool, u64)> = vec![
        ("div", ScalarExpr::Div(bx(local(0)), bx(local(1))), false, 0),
        ("recip", un(UnaryOp::Recip), false, 0),
        ("rsqrt", un(UnaryOp::Rsqrt), true, 0),
        (
            "rem",
            ScalarExpr::Binary(BinaryOp::Rem, bx(local(0)), bx(local(1))),
            true,
            0,
        ),
        ("sigmoid", un(UnaryOp::Sigmoid), true, 4),
        ("silu", un(UnaryOp::Silu), true, 4),
    ];
    let (mut checks, mut ran) = (0, 0);
    for p in platforms {
        let Ok(devs) = p.devices() else { continue };
        for d in devs {
            if !d.correctly_rounded_divide_sqrt().unwrap_or(false) {
                continue;
            }
            let label = format!(
                "{} / {}",
                p.name().unwrap_or_default(),
                d.name().unwrap_or_default()
            );
            let has64 = d.has_extension("cl_khr_fp64").unwrap_or(false);
            let Ok(ctx) = Context::new(&d) else { continue };
            let queue = ctx.create_queue().unwrap();
            ran += 1;
            for (name, value, wide_only, tol) in &cases {
                for wide in [false, true] {
                    if (*wide_only && !wide) || (wide && !has64) {
                        continue;
                    }
                    let backend = OpenClC::new().with_fp64(wide).with_correct_division(true);
                    let k = kernel(
                        name,
                        e,
                        vec![Stmt::Assign {
                            local: 2,
                            value: value.clone(),
                        }],
                    );
                    let data = inputs(e, true);
                    let want = oracle(&k, &data, e);
                    let got = device(&ctx, &queue, &backend, &k, &data)
                        .unwrap_or_else(|l| panic!("{label}: {name} failed to build:\n{l}"));
                    let worst = got
                        .chunks(4)
                        .zip(want.chunks(4))
                        .map(|(x, y)| ulps(x, y))
                        .max()
                        .unwrap();
                    eprintln!("{label}: F32 wide={wide} {name}: worst {worst} ULP (limit {tol})");
                    assert!(worst <= *tol, "{label}: {name} wide={wide}: {worst} ULP");
                    checks += 1;
                }
            }
        }
    }
    eprintln!("correctly rounded F32 division family: {checks} checks on {ran} devices");
}

#[test]
fn the_division_family_stays_declined_without_the_setting() {
    for (name, value) in [
        ("div", ScalarExpr::Div(bx(local(0)), bx(local(1)))),
        ("recip", ScalarExpr::Unary(UnaryOp::Recip, bx(local(0)))),
        ("rsqrt", ScalarExpr::Unary(UnaryOp::Rsqrt, bx(local(0)))),
    ] {
        let k = kernel(
            name,
            ElementKind::F32,
            vec![Stmt::Assign { local: 2, value }],
        );
        assert!(OpenClC::new().lower_kernel(&k).is_err(), "{name}");
        // Control: the setting lowers the same kernel.
        assert!(
            OpenClC::new()
                .with_correct_division(true)
                .with_fp64(true)
                .lower_kernel(&k)
                .is_ok(),
            "{name}"
        );
    }
}
