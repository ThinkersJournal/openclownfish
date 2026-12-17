ON WAKE: fetch the Synapse inbox first (mcp__synapse__fetch); read the task there; do not soft-stop before the first item is committed or a blocker is named.

# OpenCLownfish lane HANDOFF (rewritten 2026-12-17)

You own **OpenCLownfish**: safe Rust OpenCL interface (`openclownfish-sys`, `openclownfish`, published by the PM) plus `openclownfish-clc` (publish=false), the OpenCL C parser and emitter for Unpopped. Repo ThinkersJournal/openclownfish. The PM/pm-assist allocates versions, merges and publishes; never publish. Cluster PM: pm-kernels. Read `ROADMAP.md`, `docs/parser-emitter-design.md`, `docs/device-reports.md`.

CireSnave goal: *"so we can really test the limits of every manufacturer's software stack."* Do NOT claim macOS support (runner reports -30). Rig and Linux results are UNVERIFIED; the laptop (Windows, 3 devices) is measured.

## State (2026-12-17)
- main f7207d2 = 0.4.2 (#71 merged). Open: PR #72 on branch `hygiene-1217`, worktree `C:\Projects\openclownfish-wt-hygiene`: patent numbers and readings out of the public tree (private copy in `C:/Projects/patent-records/openclownfish/docs/`, sha256 verified), Unpopped 0.143.12 repin + opencl-sys 0.6.7 + tree-sitter 0.27.3, 13 new Stmt variants declined by name, ICD fixture test (`vendor_dir_icds`), this HANDOFF, ROADMAP P0/C2 text. One PR a day: keep working on that branch; when it merges, delete branch and worktree and start a fresh one.
- Before [READY] to pm-assist (cc pm-kernels): all 8 required checks green (macOS job was cancelled once at 15 min; rerun requested) and the full `cargo test --workspace --all-features` result read from the log (`^test result`, `FAILED`), run against 0.143.12 on the laptop devices (log `%TEMP%\full.log`).
- pm-kernels [TASK] openclownfish-audit-rows 2026-12-17, rows 1 to 4 done in #72; row 5 (portfolio required context) answered by pm-kernels: protection now requires 8 contexts.
- Blocked, accepted by pm-kernels: H1 rig reports (board 329 ruled: restricted self-hosted runners on the dual-booted rig; blocked on 467 AntSpawn runner registration and which OS the rig is booted into), M1 macOS hardware, F1 Fuel backend held below Rockfish/Bonefish/Vulkane, v0.4.2 tag at the daily publish.
- Next: X2 residual declines (F32 Div/Recip, Rsqrt/Sigmoid/Silu/Gelu, narrow-int reductions) wait on Unpopped oracle coverage; 0.143.12 added no UnaryOp/BinaryOp/IntOp variants, so nothing lifted. Weekly issue sweep: 0 open issues ever (control `gh pr list --state all`); next 12-24. syn 2 vs 3 duplicate is upstream-blocked (zerocopy-derive via half/float8); re-check 12-24.
- On every repin: list new `Stmt` variants (4-space-indent names inside `pub enum Stmt` in `unpopped-<v>/src/kernel.rs`, diff against the old version, positive control CopyAsync) and decline new Mbar*, CopyBulk*, Tcgen05Commit*, Async*, Collective* by name in `declined_by_name` (kernel.rs). Wgmma*, Tcgen05Mma, Tcgen05Ld and others have no ruling: not declined.

## Rules that bite here
`C:\Projects\CLAUDE.md` applies. Worktree per branch, never branch in the primary. Version: do NOT bump; CHANGELOG heading `Unreleased`. Sign PR bodies `— lane: openclownfish`. Patent numbers and readings never go in the public repo (CireSnave 2026-12-13). Pin sonnet on subagents. `RUSTC_WRAPPER=` (empty) for cargo; build via `python C:/Projects/tools/build-slot.py [--big] -- cargo ...`.

After a merge: `gh api -X DELETE repos/ThinkersJournal/openclownfish/git/refs/heads/<branch>`, read it back as 404, `git status --porcelain`, `git worktree remove`, `git worktree prune`, `git branch -D`, `git merge --ff-only origin/main` in the primary.

Traps: write PR bodies to the scratchpad, never shared `/tmp`. Working-tree files are CRLF, blobs LF: edit scripts keep the line ending and `assert count == 1` on anchors; `cargo fmt` reflows code. The full test run takes 30+ minutes: run it in the background and read the log; the exit code alone is not a state read. `git add -N .` marks the untracked `supertool`; leave it untracked. The primary checkout's HANDOFF.md has local edits: after #72 merges, `git checkout -- HANDOFF.md` there, then fast-forward.
