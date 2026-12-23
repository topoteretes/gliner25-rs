# FORK.md — `gliner25-rs`, cognee prototype fork

This tree is a fork of **`gliner25-rs`**, kept for the Rust cognee GLiNER
graph-extraction prototype. It is not a redistribution target: it exists so
cognee can carry two small changes upstream has no reason to make.

| | |
|---|---|
| Upstream repo | <https://github.com/dariofinardi/gliner25-rs> |
| Upstream commit | `580c57b2a33e1f70a72204db82ef95a44707ec3a` ("feat: grouped Hub layout - one self-contained folder per precision", 2026-08-26) |
| Upstream crate version | `gliner25-rs` 0.5.6 |
| Upstream licence | Apache-2.0 |
| Fork branch | `cognee-prototype` |
| Vendored from | `~/dev/cognee/gliner-candidates/gliner25-rs/repo` (a working checkout of that commit) |

`target/` and upstream's `.git/` were not copied. Everything else was copied
byte for byte, including the two Apache-2.0 artifacts that must travel with the
code:

- `LICENSE` and `crates/gliner25-rs/LICENSE` — `sha256 bb28c48e3e078166e91cfc2b6db7ffebb8a0973b9e23b3df060561292d8d69ec`
- `NOTICE` and `crates/gliner25-rs/NOTICE` — `sha256 c942c11984900f9ab0237982be0537ecbadc471fb82d5a4111ed24dd3f2a2808`

Apache-2.0 §4(d) requires the `NOTICE` text to be propagated to any derivative
distribution. Any cognee crate that ships this code must carry that `NOTICE`
content too — the closed `cognee-gliner` crate does so in its own `NOTICE`.

To reproduce the full set of local changes:

```bash
git -C <an upstream clone> checkout 580c57b2a33e1f70a72204db82ef95a44707ec3a
diff -ru --exclude=.git --exclude=target <that clone> .
```

---

## Delta 1 — schema descriptions reach `BoundaryEngine`

**Files:** `crates/gliner25-rs/src/boundary.rs` (marked `COGNEE-EVAL PATCH`).
**Status:** written before this fork existed; it is part of the initial vendor
commit rather than a separate diff.

- `BoundaryParams` gains `descriptions: Vec<Vec<(String, String)>>` — per-group
  `label -> description` pairs, empty by default.
- `BoundaryEngine::extract_once` calls
  `SchemaTransformer::transform_with_descriptions(text, tasks, &params.descriptions)`
  where it used to call `transform(text, tasks)`.

**Why.** Python `gliner2`'s `SchemaTransformer._transform_schema` folds a
label's description into that group's single `prompt_str` token (schema index 2).
`transform_with_descriptions` already existed in the crate and implemented
exactly that, but nothing could reach it: `extract_once` hard-coded an empty
description list, so the method was dead code and `BoundaryEngine` could not
reproduce Python's prompt. cognee's ontology-driven schemas carry descriptions,
and dropping them changes the prompt and therefore the model's output. With an
empty `descriptions` vec the behaviour is byte-identical to upstream, so this is
additive.

---

## Delta 2 — `load-dynamic` and the execution providers are opt-in

**Files:** `Cargo.toml` (workspace `ort` entry),
`crates/gliner25-rs/Cargo.toml` (`[features]`),
`crates/gliner25-rs/src/runtime.rs` (marked `COGNEE FORK DELTA`).

Upstream's workspace `ort` entry was:

```toml
ort = { version = "2.0.0-rc.13", default-features = false, features = [
    "std", "ndarray", "load-dynamic",
    "cuda", "rocm", "coreml", "openvino", "directml", "tensorrt", "xnnpack", "qnn", "half",
] }
```

It is now:

```toml
ort = { version = "2.0.0-rc.13", default-features = false, features = [
    "std", "ndarray", "half", "download-binaries", "tls-rustls",
] }
```

and `gliner25-rs` grew nine features, **all off by default**, forwarding to the
`ort` features that were removed:

```toml
load-dynamic = ["ort/load-dynamic"]
cuda     = ["ort/cuda"]
rocm     = ["ort/rocm"]
coreml   = ["ort/coreml"]
openvino = ["ort/openvino"]
directml = ["ort/directml"]
xnnpack  = ["ort/xnnpack"]
qnn      = ["ort/qnn"]
tensorrt = ["ort/tensorrt", "cuda"]
```

### Why `load-dynamic` had to move

Cargo features are additive across a whole build graph, not per crate. A
library that turns one on turns it on for every other crate in the same
artifact, and there is no way for a downstream consumer to turn it back off.

`ort/load-dynamic` implies `ort-sys/disable-linking`, and `ort-sys`'s build
script returns immediately when that is set — nothing is downloaded and nothing
is linked. ONNX Runtime is then expected to be found as a shared library at run
time via `ORT_DYLIB_PATH`.

cognee has a second `ort` consumer: `cognee-embedding`'s `onnx` backend, whose
`ort::init().commit()` sits behind an `.expect(...)`, ahead of any error
handling. Six closed crates reach it, including the only real closed binary
(`cognee-cli-cloud`, via OSS `crates/lib`'s defaults). Had the fork kept
`load-dynamic` on by default, every artifact that linked both — the Python
wheel, the Neon `.node`, the C staticlib, the CLI, the HTTP server image —
would have shipped without an ONNX Runtime and **panicked at startup**. A build
flag is the wrong thing to decide on a library's behalf; it is now the
top-level binary's choice.

### Why `download-binaries` + `tls-rustls` were added

These are not a preference; they are what `load-dynamic` was silently
providing. With `load-dynamic` gone and nothing in its place, `ort-sys` neither
downloads nor links ONNX Runtime and every binary fails with
`undefined symbol: OrtGetApiBase`. `download-binaries` restores a linkable
runtime, and it is also the mode `cognee-embedding`'s `onnx` backend already
builds in (OSS takes `ort`'s default features), so the two consumers now agree
on link mode by construction instead of conflicting.

`tls-rustls` rather than `ort`'s default `tls-native`, for the reason upstream
already gives for the `hf-hub` entry directly below it: `native-tls` drags in
`openssl`, a C library and its CVE stream, for no gain here.

### Why `runtime.rs` needed changes

`ort` gates the provider types themselves — `ort::ep::CUDA`, `ep::ROCm`,
`ep::CoreML`, `ep::DirectML`, `ep::OpenVINO`, `ep::TensorRT`, `ep::XNNPACK` all
live behind `#[cfg(feature = ...)]` in `ort/src/ep/mod.rs`. Upstream could name
them unconditionally because it always enabled every one. Three functions had
to become feature-aware:

1. **`execution_providers()`** — one `#[cfg]` per match arm. With every provider
   feature on, the arms are upstream's, unchanged. With one off, that
   `GLINER2_DEVICE` value falls through to the catch-all and runs on CPU, which
   is the same outcome as asking for a provider whose shared library is absent —
   a case upstream's own doc comment already describes. `"auto"` gets an extra
   `#[cfg(not(feature = "cuda"))]` arm returning no providers, because `auto` is
   what an *unset* `GLINER2_DEVICE` resolves to and it must not print a warning
   on every default run.

2. **`provider_has_device_memory()`** — this decides whether
   `ExecutionMode::Auto` resolves to `IoBinding` (`chain.rs:56`). Upstream could
   answer from the device string alone; here the answer must also depend on
   whether that provider was compiled in, or a CPU-only build would pick
   `IoBinding` for a session that has no device memory.

3. **`allocation_device()`** — same reasoning, so it stays consistent with what
   `execution_providers()` actually registered.

All three reduce to upstream's behaviour exactly when every provider feature is
enabled.

`tensorrt` forwards to `cuda` deliberately: `GLINER2_DEVICE=tensorrt` registers
TensorRT *and* CUDA behind it, because TensorRT falls back to CUDA. Enabling
`tensorrt` alone would leave that arm unable to build its own fallback.

`qnn` has no `GLINER2_DEVICE` arm — upstream had none either. The feature exists
only so a caller can still compile the bindings in.

### Linking caveat when an execution provider is enabled

Inherited from `ort`, not introduced here. With `download-binaries`, `ort-sys`
must find a prebuilt distribution matching the *exact* requested provider set
for the target triple. On `x86_64-unknown-linux-gnu`, `cuda` and `tensorrt`
resolve; `rocm`, `coreml`, `openvino`, `directml`, `xnnpack` and `qnn` have no
dist and fail at link time with `undefined symbol: OrtGetApiBase`. Upstream
never met this because `load-dynamic` skipped dist resolution entirely.

So: enable a provider together with `load-dynamic`, or point `ORT_LIB_LOCATION`
at an ONNX Runtime build that has it.

```bash
# default — CPU, prebuilt runtime downloaded and linked
cargo test -p gliner25-rs

# upstream's exact build
cargo test -p gliner25-rs --features \
  load-dynamic,cuda,rocm,coreml,openvino,directml,tensorrt,xnnpack,qnn
```

---

## Delta 3 — the cognee parity harness is a test, not an example

**Files:** `crates/gliner25-rs/tests/cognee_contract.rs` (new),
`crates/gliner25-rs/tests/fixtures/{cognee_parity_scenarios.json,py_reference.json,README.md}`
(new), `crates/gliner25-rs/examples/cognee_parity.rs` (removed).

`examples/cognee_parity.rs` was a cognee addition (`COGNEE-EVAL`), never
upstream code: an ad-hoc runner that built the Python-`gliner2` prompt layout,
extracted over four scenarios and wrote the candidate-evaluation contract JSON
for a separate Python scorer to grade by hand. Everything that rests on this
backend rests on one measurement it produced, and an example that nobody runs
cannot defend a measurement.

It is now `tests/cognee_contract.rs`: the same prompt construction — group 0
`SchemaTask::Entities` with the descriptions folded into
`BoundaryParams.descriptions[0]`, one `SchemaTask::Relations("<name>: <desc>",
["head","tail"])` per relation, insertion-ordered label parsing — plus a Rust
port of `compare_rust_python.py`'s set arithmetic, so `cargo test` scores itself
and needs no `python3` and no path outside this tree. The two `_shared/`
fixtures are copied in byte for byte and pulled in with `include_str!`;
`tests/fixtures/README.md` carries their provenance and sha256s.

Removing the example rather than keeping both avoids ~200 lines of
prompt-construction logic duplicated across two targets that would have to stay
bit-identical. Its command-line switches survive as env overrides on the test
(`GLINER25_MODELS`, `COGNEE_PARITY_SCENARIOS`, `COGNEE_PARITY_OUT`,
`COGNEE_PARITY_NO_DESCRIPTIONS`); `--model-label` was only ever cosmetic and is
dropped.

The test needs no features, no `--release` and no `ORT_DYLIB_PATH`: the output
is byte-identical under the fork's default static `download-binaries` link mode,
under `--features load-dynamic`, and at either precision. With no export on disk
it skips with a `⚠️` line, so it is inert in a checkout that has no model.

```bash
ln -s <export> models/gliner2.5-base-v1-onnx   # models/ is gitignored
cargo test -p gliner25-rs --test cognee_contract -- --nocapture
```

---

## Delta 4 — `BoundaryOutput` carries relations through chunking

**Files:** `crates/gliner25-rs/src/boundary.rs`,
`crates/gliner25-rs/src/chunker.rs`, `crates/gliner25-rs/src/families.rs`,
`crates/gliner25-rs/src/lib.rs`.

Upstream decodes relations *after* merging the windows, from merged mention
text alone (`boundary::pair_relations`, a type-compatible cartesian product).
That is wrong for a document: it manufactures edges spanning hundreds of words.
`gliner2` instead scores relations **inside each window** and merges the decoded
edges (`inference/chunking.py::_merge_relation_maps`), and it has no choice —
the model's relation scorer indexes both endpoints against one padded length, so
a pair whose ends live in different windows has no shared frame at all.

This delta is the plumbing for that ordering; the scorer itself is a later
change. Added:

- `boundary::RelationEndpoint` and `boundary::RelationEdge` — self-contained
  span + surface text for each end, plus the relation's `prompt_str` and a
  score.
- `BoundaryOutput.relations: Vec<RelationEdge>`. The struct already derives
  `Default`, and `boundary.rs`'s own construction site already spread it, so
  only the six literal sites needed touching: five in `chunker.rs` (one in
  `merge`, four in its tests) and one in `families.rs` — where the merge body
  was split out of `run_families` into a model-free `merge_family_outputs`, so
  that the fold is reachable from a test without a model behind it.
- `chunker::remap` shifts both endpoints of every edge by `chunk.byte_start` /
  `chunk.word_start` and re-slices their surface text, mirroring what it
  already does for mentions.
- `chunker::merge_relations` + `chunker::RelationKeyMode`, a port of the
  non-span branch of `_dedupe_items` (`chunking.py`): a canonical key with the
  score stripped, first-seen insertion order, and replacement only on a
  **strictly** greater score. `RelationKeyMode::SpanAndText` is the default
  because the checked-in Python reference (`tests/fixtures/py_reference.json`)
  was produced with `include_spans=True`; `TextOnly` reproduces the bare
  `(head, tail)` shape for a caller that asks for neither spans nor confidence.
  The survivor rule is mode-dependent, because Python's is: a tuple is neither a
  `dict` nor a `list`, so `_representative_confidence` scores every `TextOnly`
  item `0.0` and the incumbent is **never** replaced, whatever the scores.
- Families run every pass over the *same* text, so their outputs share one
  coordinate frame and `merge_family_outputs` folds their relations with
  `merge_relations` too, rather than discarding them.

**One behaviour worth naming, because it looks like a bug.** `merge`'s seam
pass deletes mentions, so it can delete a mention that a relation from another
window points at. Those relations are kept anyway — `_merge_relation_maps`
never consults the entity set either, and an edge carries its own spans and
text. A referential-integrity filter here would be a divergence invented by the
fork that no parity test could catch. `merge`'s doc comment says so, and
`chunker::tests::relation_outlives_its_endpoint_mention` pins it.

Nothing produces relations yet, so `BoundaryOutput.relations` is empty on every
path today and no existing behaviour changes. `pair_relations` is untouched.

---

## Delta 5 — a local export no longer runs the FP16 I/O graphs on a CPU chain

**File:** `crates/gliner25-rs/src/boundary.rs`, `BoundaryConfig::new` (marked
`COGNEE FORK DELTA`).

`BoundaryConfig::new` took `Precision::autodetect(&models_dir, "encoder")` as
final. `autodetect` answers only "which variants are on disk", and a full export
ships all three, so off macOS it always returned `Fp16IoBinding`.
`ExecutionMode::preferred_precision` is upstream's own correction for that — the
`_fp16_iobinding` graphs keep FP16 *at the graph boundaries* so a bound chain can
pass a fragment's output to the next untouched, and a `Standard` chain gains
nothing from it — but upstream calls it in exactly one place
(`BoundaryEngine::new`, inside `#[cfg(feature = "hub")]`, and only when the
manifest is absent). With the export already on disk it never ran, so a CPU
`Standard` chain loaded the FP16 I/O graphs.

`BoundaryConfig::new` now applies the same correction: an explicit pin
(`with_precision` / `GLINER2_PRECISION`) still wins, `Fp16IoBinding` is kept
whenever the transport really is bound, and otherwise the choice falls back to
FP32 — but only if the FP32 fragments are on disk, so a half-populated export
still loads. Nothing else is touched, and on a device build with an I/O-binding
transport the resolved precision is unchanged.

**Why cognee needs it.** The cost is accuracy, not just speed, and it is
ISA-dependent. The x86 CPU EP has no native FP16 kernels, so it casts up: entity
sets were identical and fp16 was ~23% *slower* (105.7 s vs 98.2 s wall on the
parity corpus). ARMv8.2 has native FP16, so ORT genuinely runs the graph in half
precision — on a Galaxy S24 Ultra the same document gave **329 entities / 198
edges** under the old default against **576 / 377** under FP32, a silent 43%
entity loss, with FP32 also the faster of the two (272 s vs 318 s). cognee ships
on Android, so the old default was a data-loss bug there.

**Effect on this crate's own gates.** `tests/cognee_contract.rs` builds its
config with `BoundaryConfig::new`, so it now reports `precision=Fp32` where it
reported `precision=Fp16IoBinding`. Its numbers are unchanged
(`ent_R=1.000 ent_P=1.000 rel_R=1.000 rel_P=1.000`, entity sets still exactly
equal to the Python reference per scenario) — as the file's own header already
recorded, the two precisions agreed exactly on x86.

---

## Delta 6 — a missing relation scorer is named, not silently skipped

**File:** `crates/gliner25-rs/src/boundary.rs`, `BoundaryEngine::new` and
`BoundaryEngine::extract_once` (both marked `COGNEE FORK DELTA 6`).

`BoundaryManifest::enable_relation_scorer` is `#[serde(default)]`, and the
relation block in `extract_once` was gated on it:

```rust
if params.decode_relations && self.manifest.enable_relation_scorer {
```

With the key absent the whole block was skipped — **no error, no warning**. The
engine returned a `BoundaryOutput` with mentions and an empty `relations` vec,
which is indistinguishable from "this text has no relations". Two changes:

1. **At load.** `BoundaryEngine::new` prints one `[gliner25] warning:` line
   naming the directory when the manifest does not declare
   `enable_relation_scorer`, stating that no relations will be decoded from it
   whatever the schema asks for. `eprintln!` rather than a log macro because
   this crate has no logging dependency (`runtime.rs:114` and `hub.rs:98`
   already warn the same way).
2. **At extract.** `extract_once` now computes
   `wants_relations = params.decode_relations && any(task.task_type ==
   TaskType::Relations)` and returns `GlinerError::IncompleteModelDir` when that
   is true and the manifest declares no scorer. A relation group in the schema
   *is* the explicit request, which is why it — and not
   `decode_relations` alone, which defaults to `true` — is the trigger.

**Why cognee needs it.** `cognee-gliner`'s `GlinerGraphBackend` derives every
edge from `iter_relations`, so on an export without a scorer the knowledge graph
came out with nodes and no edges and nothing said why. Measured on one sentence,
one schema, one binary: the certified `gliner2.5-base-v1` export gives
**4 entities / 2 relations**; `jugaadsrl/gliner2.5-multi-v1-onnx`, which was
`cognee-gliner`'s default download until the certified export was published as
a GitHub release, gives **3 entities / 0 relations**. For a feature whose pitch
is LLM-free *graph* extraction, an empty edge set is not a degraded answer.

**Behaviour preserved.** An export without a scorer still loads, and still
serves an entity-only schema unchanged — the error fires only when relation
groups are actually in the schema. A caller that wants entities out of such an
export sets `BoundaryParams::decode_relations = false`; cognee additionally
exposes `COGNEE_GLINER_ALLOW_MISSING_RELATION_SCORER=1`, which downgrades its
own equivalent check to a warning.

**Not sent upstream.** Deliberately, for now: it is a behaviour change to a
published API and upstream may prefer a warning to an error. It is recorded here
so the decision is visible rather than lost.

---

## Delta 7 — `ort` 2.0.0-rc.15 and a caller-supplied ONNX Runtime environment

**Files:** `Cargo.toml` (workspace `ort` requirement, `rust-version`),
`crates/gliner25-rs/src/{lib,runtime,boundary}.rs`, the examples, the tests
that build an engine, the READMEs.

cognee moved to `ort` 2.0.0-rc.15 (ONNX Runtime 1.31). Since rc.14 every
`Session::builder` takes an explicit `ort::environment::Environment`, and `ort`
allows **one per process, for the life of the process**: the first is recorded
in a `OnceLock` that is never reset, so a second `ort::init().build()` fails
with "only one environment is allowed per process", even after the first is
dropped. rc.13's "a second `ort::init().commit()` is silently ignored" is gone.

cognee binaries link two `ort` consumers (this crate and `cognee-embedding`'s
`onnx` engine), so the environment cannot belong to either. cognee keeps it in
`cognee-ort-env` (`cognee_ort_env::ort_environment()`), and this crate takes it
from the caller:

- `BoundaryEngine::new(environment: &Environment, config)`. The engine keeps a
  clone (an `Arc` handle) for the heads and the relation scorer it loads
  lazily.
- `runtime::build_session(environment, path, intra_threads)`.
- `gliner25_rs::init(name)` now returns `ort::Result<Environment>` instead of
  `bool`. It is for programs where this crate is the only `ort` consumer: call
  it once and keep the result.
- `pub use ort::environment::Environment` at the crate root.
- `runtime::allocation_device()` returns `AllocationDevice<'static>` (rc.15
  gave the type a lifetime).

The `ort` floor moves from rc.13 to rc.15 (still a caret requirement), and the
MSRV from 1.88 to rc.15's 1.92. The cognee parity gate
(`tests/cognee_contract.rs`) still reports `ent_R=1.000 ent_P=1.000
rel_R=1.000 rel_P=1.000` on ONNX Runtime 1.31.

**Not sent upstream** yet: it is a breaking API change, and upstream may prefer
another shape for it.

---

## Delta 8 — no memory pattern on the CPU

**File:** `crates/gliner25-rs/src/runtime.rs`, `build_session` (marked
`COGNEE FORK DELTA 8`).

ONNX Runtime's memory pattern (on by default) plans one block for a whole run
from an earlier run's shapes. It allocates that block on top of the arena that
served the earlier run and keeps both for the life of the session. A session
with no execution provider now switches it off.

Measured with the fp32 base export, one process per run (the full label set
once, then 10 chunks on x86-64 Linux and 4 on an arm64 phone):

| | Peak RSS before | after | Time before | after |
|---|---|---|---|---|
| x86-64 | 1951 MB | 1573 MB | 26.5 s | 25.5 s |
| arm64 (Galaxy S24 Ultra), 3 runs each | 1936 MB | 1400 MB | 38.1 s | 39.1 s |

The phone runs alternated and it warmed up as they went, which accounts for the
last difference. The option moves buffers, not arithmetic: `tests/cognee_contract.rs` still
reports 1.000 on all four measures.
Device providers keep the default, because it was not measured there.

**Not sent upstream** yet.

---

## Deliberately not changed

- **Formatting.** Upstream's tree is not `cargo fmt`-clean under default
  rustfmt settings (16 files differ, and there is no `rustfmt.toml`). Running
  `cargo fmt` would bury the deltas in thousands of unrelated lines. The fork
  leaves formatting exactly as upstream has it; the *same* 16 files differ here
  as upstream, and no more. (This note said 17 until Delta 3: the seventeenth
  was the cognee-authored `examples/cognee_parity.rs`, which that delta
  removed. Files the fork *adds* are rustfmt-clean —
  `tests/cognee_contract.rs` is.)
- **Upstream's clippy findings.** `cargo clippy -p gliner25-rs --all-targets
  -- -D warnings` fails on two lints in code the fork did not write, both of
  them lints that post-date the upstream commit: `clippy::collapsible_if` at
  `src/boundary.rs:292` and `clippy::manual_is_multiple_of` at
  `examples/long_document.rs:25` (Rust 1.93.0). Fixing them would touch
  upstream lines for no cognee reason, so they stay; a clean run is
  `-A clippy::collapsible_if -A clippy::manual_is_multiple_of`, under which the
  whole crate, `tests/cognee_contract.rs` included, is warning-free.
- **`ort`'s `api-NN` features.** Upstream set none (it passes
  `default-features = false`), so neither does the fork. Inside cognee, OSS's
  own `ort` entry uses default features and contributes `api-27` through
  unification.
