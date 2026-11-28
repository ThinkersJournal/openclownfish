// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unpopped 0.66.0 and 0.64.0 surface: `Stmt::ScheduleHint` and `Stmt::Assume` lower to nothing
//! (the text is byte-equal with and without them); the 22 libm ops new in 0.66.0 are refused by
//! name with a typed error. Needs no OpenCL device: lowering is text.

use openclownfish_clc::OpenClC;
use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::{BinaryOp, ScalarExpr, UnaryOp};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, ScheduleHint, Stmt};
use unpopped_vocab::ElementKind;

fn f(v: f64) -> Box<ScalarExpr> {
    Box::new(ScalarExpr::Const(v))
}

fn kernel(body: Vec<Stmt>) -> KernelFn {
    let e = ElementKind::F64;
    let mut k = KernelFn::new(
        "unpopped_066",
        e,
        vec![Param::buffer("out", e, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(e)],
        Block(body),
    );
    k.launch = Some(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    k
}

fn store(value: ScalarExpr) -> Stmt {
    Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::ConstInt(0, ElementKind::U32)],
        },
        value,
    }
}

fn lower(body: Vec<Stmt>) -> Result<String, String> {
    OpenClC::new()
        .with_fp64(true)
        .lower_kernel(&kernel(body))
        .map(|g| format!("{g:?}"))
        .map_err(|e| e.to_string())
}

#[test]
fn schedule_hint_and_assume_lower_to_nothing() {
    let base = vec![store(ScalarExpr::Const(1.0))];
    let want = lower(base.clone()).expect("control lowers");
    let hints = [
        Stmt::ScheduleHint {
            hint: ScheduleHint::Barrier { mask: 0 },
        },
        Stmt::ScheduleHint {
            hint: ScheduleHint::Barrier { mask: 0x7f },
        },
        Stmt::ScheduleHint {
            hint: ScheduleHint::GroupBarrier {
                mask: 2,
                size: 4,
                id: 1,
            },
        },
        Stmt::Assume {
            cond: ScalarExpr::ConstInt(1, ElementKind::U32),
        },
    ];
    for h in hints {
        for body in [
            vec![h.clone(), base[0].clone()],
            vec![base[0].clone(), h.clone()],
        ] {
            assert_eq!(lower(body).expect("lowers"), want, "{h:?}");
        }
    }
    // Control: the comparison can tell a different body apart.
    assert_ne!(lower(vec![store(ScalarExpr::Const(2.0))]).unwrap(), want);
}

#[test]
fn the_22_new_libm_ops_are_refused_by_name() {
    let un = [
        ("Cospi", UnaryOp::Cospi),
        ("CylBesselI0", UnaryOp::CylBesselI0),
        ("CylBesselI1", UnaryOp::CylBesselI1),
        ("Erfcinv", UnaryOp::Erfcinv),
        ("Erfcx", UnaryOp::Erfcx),
        ("Erfinv", UnaryOp::Erfinv),
        ("J0", UnaryOp::J0),
        ("J1", UnaryOp::J1),
        ("Normcdf", UnaryOp::Normcdf),
        ("Normcdfinv", UnaryOp::Normcdfinv),
        ("RoundAway", UnaryOp::RoundAway),
        ("Sinpi", UnaryOp::Sinpi),
        ("Tgamma", UnaryOp::Tgamma),
        ("Y0", UnaryOp::Y0),
        ("Y1", UnaryOp::Y1),
    ];
    let bin = [
        ("Fdim", BinaryOp::Fdim),
        ("Hypot", BinaryOp::Hypot),
        ("Jn", BinaryOp::Jn),
        ("Ldexp", BinaryOp::Ldexp),
        ("RemIeee", BinaryOp::RemIeee),
        ("Rhypot", BinaryOp::Rhypot),
        ("Yn", BinaryOp::Yn),
    ];
    assert_eq!(un.len() + bin.len(), 22);
    let mut cases: Vec<(&str, ScalarExpr)> = Vec::new();
    for (n, op) in un {
        cases.push((n, ScalarExpr::Unary(op, f(0.5))));
    }
    for (n, op) in bin {
        cases.push((n, ScalarExpr::Binary(op, f(0.5), f(2.0))));
    }
    let mut by_emitter = 0;
    for (name, e) in cases {
        let msg = lower(vec![store(e)]).expect_err(name);
        // Unpopped's own checker runs first and rejects some of these in a kernel of this shape
        // (`OpNotComputed`); it names the op too. Either way the refusal is typed and names it.
        let ours = msg.contains(&format!("the op {name} (new in Unpopped 0.66.0"));
        let checker = msg.contains("is ill-formed") && msg.contains(&format!("\"{name}\""));
        assert!(ours || checker, "{name}: {msg}");
        by_emitter += usize::from(ours);
    }
    assert!(
        by_emitter > 0,
        "the emitter's own by-name arm is never reached"
    );
    println!("refused by the emitter's arm: {by_emitter} of 22");
    // Control: a libm op this emitter does spell still lowers through the same path.
    lower(vec![store(ScalarExpr::Unary(UnaryOp::Sqrt, f(0.5)))]).expect("Sqrt lowers");
}
