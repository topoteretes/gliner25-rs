// Copyright 2026 Dario Finardi. Published by Jugaad s.r.l. — Apache-2.0

//! GLiNER2.5 **boundary**-architecture inference on ONNX Runtime.
//!
//! The boundary architecture enumerates nothing. It proposes a pool of
//! `(start, end)` candidates **shared across all queries**, of constant size
//! (`pool_size`, typically 192), and scores each query/candidate pair. Two
//! auxiliary heads give per-query abstention and an expected mention count.
//!
//! Its spans are **half-open** `[start, end)`, unlike the inclusive ranges of
//! the span architecture in
//! [gliner2-rs](https://github.com/dariofinardi/gliner2-rs). Mixing the two
//! conventions is a silent off-by-one.
//!
//! Schema families live in [`families`], behind a default-on feature.

//! ## Layout
//!
//! | module | what it holds |
//! |---|---|
//! | [`processor`] | prompt construction and tokenization |
//! | [`runtime`] | `ort` helpers, precision selection, export-layout resolution |
//! | [`overlap`] | span overlap policies |
//! | [`boundary`] | the inference engine |
//! | [`relation_decode`] | relation logits -> de-duplicated edges |
//! | [`error`] | diagnosable engine errors |
//!
//! The first four are architecture-agnostic — identical to what the span engine
//! in [gliner2-rs](https://github.com/dariofinardi/gliner2-rs) needs, because
//! gliner2 itself shares them. They live here rather than in a crate of their
//! own: one shared crate would have to be published under a single name and
//! would tie the two repositories' release cadences together, for four modules
//! that change rarely. The cost is that a fix to them lands in two places; the
//! alternative was worse.
//!
//! Note that [`overlap`] works on half-open intervals, which is what this
//! architecture produces natively — the span engine converts its inclusive
//! ranges on the way in.

pub mod boundary;
pub mod chain;
pub mod chunker;
pub mod error;
/// Fetching a published export from the Hub when it is not on disk.
#[cfg(feature = "hub")]
pub mod hub;
pub mod overlap;
pub mod processor;
/// Typed, capped relation-pair proposal — the port of `gliner2`'s
/// `TypedRelationPairGenerator`, whose stable sorts torch cannot export.
/// Decoding relation-scorer logits into edges, and the four-stage
/// de-duplication `gliner2` applies before emitting them.
pub mod relation_decode;
pub mod relations;
pub mod runtime;

/// Schema families: splitting a wide schema into groups of related labels and
/// merging the results, the documented remedy for labels interfering with each
/// other when many are passed at once.
#[cfg(feature = "families")]
pub mod families;

pub use boundary::{
    BoundaryConfig, BoundaryEngine, BoundaryManifest, BoundaryOutput, BoundaryParams,
    Classification, Mention, RelationEdge, RelationEndpoint, RelationScoreInputs, pair_relations,
};
pub use chain::{Carrier, ExecutionMode};
pub use chunker::{Chunker, RelationKeyMode};
pub use error::GlinerError;
pub use overlap::{OverlapPolicy, Spanned, resolve_overlaps};
pub use processor::{ProcessedRecord, SchemaTask, SchemaTransformer, TaskMapping, TaskType};
pub use relation_decode::{
    EdgeDecoder, canonicalise_containment, collapse_semantic_duplicates,
    deduplicate_relation_edges, drop_dominated_by_token_superset, sort_edges,
};
pub use relations::{
    ArgumentSlot, CandidateView, ProposedPair, RelationProposal, RelationProposalSettings,
    RelationTypeSpec, generate_pairs, generate_pairs_detailed,
};
pub use runtime::Precision;

pub use ort::environment::Environment;

/// Creates the process's ONNX Runtime [`Environment`], to pass to
/// [`BoundaryEngine::new`].
///
/// `ort` allows one environment per process, for the life of the process:
/// once one has been created, every later call fails with "only one
/// environment is allowed per process", even after it is dropped. Call this
/// once and keep the result. When the binary links another `ort` consumer,
/// do not call it at all: pass that consumer's environment to
/// [`BoundaryEngine::new`] instead, so both share the one ONNX Runtime allows.
pub fn init(name: &str) -> ort::Result<Environment> {
    ort::init().with_name(name.to_string()).build()
}

#[cfg(feature = "test-support")]
pub mod test_support {
    use std::path::PathBuf;

    /// Locates a gliner2 `tokenizer.json` for tests.
    ///
    /// Model directories are gitignored, so a test that cannot find one should
    /// skip rather than fail. All GLiNER2 checkpoints share the mDeBERTa-v3
    /// vocabulary plus the same added markers, so any of them pins the prompt
    /// layout equally well.
    pub fn find_tokenizer() -> Option<PathBuf> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()?
            .parent()?
            .to_path_buf();
        [
            "models/tokenizer.json",
            "models/pii-onnx/tokenizer.json",
            "models/pii-legacy/fp16_v2/tokenizer.json",
            "models/guardrails-pii-multi-onnx/tokenizer.json",
            "models/gliner2.5-multi-v1-onnx/tokenizer.json",
        ]
        .iter()
        .map(|p| root.join(p))
        .find(|p| p.exists())
    }
}

