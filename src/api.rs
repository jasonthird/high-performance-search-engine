//! Concurrent HTTP search API.
//!
//! The index is loaded once, wrapped in an `Arc`, and shared read-only across
//! all request handlers; searches never mutate it, so any number of queries
//! can run concurrently.

use std::net::SocketAddr;
use std::sync::Arc;
#[cfg(feature = "semantic")]
use std::sync::{mpsc, OnceLock, RwLock};

use anyhow::Context;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::routing::get;
use axum::{Json, Router};
use serde::{Deserialize, Serialize};

use crate::query::RankMode;
#[cfg(feature = "semantic")]
use crate::query::SearchOpts;
use crate::searcher::{AnyIndex, IndexKind};

struct AppState {
    index: AnyIndex,
    #[cfg(feature = "semantic")]
    embedder: OnceLock<EmbedWorker>,
}

#[cfg(feature = "semantic")]
struct EmbedRequest {
    query: String,
    reply: mpsc::SyncSender<Result<Vec<f32>, String>>,
}

/// Dedicated OS thread holding [`crate::embedder::Embedder`] (which is `!Send`
/// on macOS due to CoreML `OnceCell<Retained<MLModel>>`), keeping Metal/CoreML
/// inference pinned to the thread that initialized it.
#[cfg(feature = "semantic")]
struct EmbedWorker {
    tx: mpsc::SyncSender<EmbedRequest>,
    cached_queries: RwLock<std::collections::HashSet<String>>,
}

#[cfg(feature = "semantic")]
impl EmbedWorker {
    fn start() -> Self {
        let preload = std::env::var_os("HIPS_PRELOAD").is_some_and(|v| v == "1");
        let (tx, rx) = mpsc::sync_channel::<EmbedRequest>(64);
        std::thread::Builder::new()
            .name("hips-http-embed".into())
            .spawn(move || {
                let mut embedder: Option<crate::embedder::Embedder> = if preload {
                    crate::embedder::Embedder::load().ok()
                } else {
                    None
                };
                while let Ok(req) = rx.recv() {
                    let res = match embedder.as_ref() {
                        Some(e) => e.embed_query(&req.query).map_err(|err| format!("{err:#}")),
                        None => match crate::embedder::Embedder::load() {
                            Ok(e) => {
                                let out = e.embed_query(&req.query).map_err(|err| format!("{err:#}"));
                                embedder = Some(e);
                                out
                            }
                            Err(err) => Err(format!("{err:#}")),
                        },
                    };
                    let _ = req.reply.send(res);
                }
            })
            .expect("spawn hips-http-embed thread");
        Self {
            tx,
            cached_queries: RwLock::new(std::collections::HashSet::new()),
        }
    }
}

#[cfg(feature = "semantic")]
impl crate::query::QueryEncoder for &EmbedWorker {
    fn embed_query(&self, query: &str) -> anyhow::Result<Vec<f32>> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.tx
            .send(EmbedRequest {
                query: query.to_owned(),
                reply: reply_tx,
            })
            .map_err(|_| anyhow::anyhow!("embedding worker thread stopped"))?;
        let vec = reply_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("embedding worker dropped reply"))?
            .map_err(anyhow::Error::msg)?;
        if let Ok(mut cache) = self.cached_queries.write() {
            if cache.len() >= 256 && !cache.contains(query) {
                cache.clear();
            }
            cache.insert(query.to_owned());
        }
        Ok(vec)
    }

    fn query_cached(&self, query: &str) -> bool {
        self.cached_queries
            .read()
            .map(|c| c.contains(query))
            .unwrap_or(false)
    }
}

#[derive(Deserialize)]
struct SearchParams {
    q: String,
    k: Option<usize>,
    mode: Option<String>,
    glob: Option<String>,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

#[derive(Serialize)]
struct SearchResponse {
    query: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    corrected: Option<String>,
    took_ms: f64,
    num_docs_total: usize,
    num_query_terms: usize,
    num_postings_visited: usize,
    num_docs_scored: usize,
    num_blocks_visited: usize,
    num_blocks_skipped: usize,
    results: Vec<ResultEntry>,
}

#[derive(Serialize)]
struct ResultEntry {
    id: String,
    score: f32,
    title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    bm25: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    semantic: Option<f32>,
}

#[derive(Serialize)]
struct StatsResponse {
    num_docs: usize,
    num_terms: usize,
    avg_doc_len: f32,
    index_size_bytes: u64,
}

fn parse_rank_mode(raw: Option<&str>) -> Result<RankMode, String> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(RankMode::Bm25);
    };
    match raw.to_ascii_lowercase().as_str() {
        "bm25" | "lexical" => Ok(RankMode::Bm25),
        "hybrid" => Ok(RankMode::Hybrid),
        "semantic" => Ok(RankMode::Semantic),
        _ => Err(format!(
            "unknown mode {raw:?}; expected bm25, hybrid, or semantic"
        )),
    }
}

fn lexical_response(
    index: &AnyIndex,
    query: String,
    k: usize,
    glob: Option<&str>,
) -> SearchResponse {
    let outcome = match glob {
        Some(g) => {
            let (scope, _) = index.scope_for_glob(g);
            index.search_scoped(&query, k, Some(scope.as_ref()))
        }
        None => index.search(&query, k),
    };
    SearchResponse {
        query,
        corrected: outcome.corrected,
        took_ms: outcome.took_ms,
        num_docs_total: outcome.stats.num_docs_total,
        num_query_terms: outcome.stats.num_query_terms,
        num_postings_visited: outcome.stats.num_postings_visited,
        num_docs_scored: outcome.stats.num_docs_scored,
        num_blocks_visited: outcome.stats.num_blocks_visited,
        num_blocks_skipped: outcome.stats.num_blocks_skipped,
        results: outcome
            .results
            .into_iter()
            .map(|r| ResultEntry {
                id: r.id,
                score: r.score,
                title: r.title,
                bm25: None,
                semantic: None,
            })
            .collect(),
    }
}

async fn search_handler(
    State(state): State<Arc<AppState>>,
    Query(params): Query<SearchParams>,
) -> Result<Json<SearchResponse>, (StatusCode, Json<ErrorResponse>)> {
    // Cap user-controlled k: an unbounded value forces every matching doc
    // into the top-k heap and amplifies the response arbitrarily (and
    // usize::MAX would overflow the heap's k + 1 capacity).
    let k = params.k.unwrap_or(15).min(1000);
    let mut mode = parse_rank_mode(params.mode.as_deref())
        .map_err(|error| (StatusCode::BAD_REQUEST, Json(ErrorResponse { error })))?;
    let glob = params
        .glob
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let query = params.q;

    if mode != RankMode::Bm25 && (!cfg!(feature = "semantic") || !state.index.has_vectors()) {
        let (status, reason) = if cfg!(feature = "semantic") {
            (StatusCode::BAD_REQUEST, "index has no embeddings")
        } else {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "binary was built without --features semantic",
            )
        };
        if mode == RankMode::Hybrid {
            mode = RankMode::Bm25;
        } else {
            return Err((
                status,
                Json(ErrorResponse {
                    error: format!("requested {mode:?} search cannot proceed: {reason}"),
                }),
            ));
        }
    }

    // Searching is CPU-bound; run it on the blocking pool so it does not
    // stall the async executor under concurrent load.
    let resp = tokio::task::spawn_blocking(move || -> Result<SearchResponse, (StatusCode, String)> {
        if mode == RankMode::Bm25 {
            return Ok(lexical_response(&state.index, query, k, glob.as_deref()));
        }
        #[cfg(feature = "semantic")]
        {
            let scope = glob.as_deref().map(|g| state.index.scope_for_glob(g).0);
            let worker = state.embedder.get_or_init(EmbedWorker::start);
            let opts = SearchOpts {
                mode,
                ..SearchOpts::default()
            };
            match crate::query::run_ranked_scoped(
                &state.index,
                &worker,
                &query,
                k,
                &opts,
                scope.as_deref(),
            ) {
                Ok(run) => Ok(SearchResponse {
                    query,
                    corrected: None,
                    took_ms: run.total_ms,
                    num_docs_total: run.stats.num_docs_total,
                    num_query_terms: run.stats.num_query_terms,
                    num_postings_visited: run.stats.num_postings_visited,
                    num_docs_scored: run.stats.num_docs_scored,
                    num_blocks_visited: run.stats.num_blocks_visited,
                    num_blocks_skipped: run.stats.num_blocks_skipped,
                    results: run
                        .results
                        .into_iter()
                        .map(|r| ResultEntry {
                            id: r.id,
                            score: r.score,
                            title: r.title,
                            bm25: Some(r.bm25),
                            semantic: Some(r.semantic),
                        })
                        .collect(),
                }),
                Err(err) if mode == RankMode::Hybrid => {
                    let _ = err;
                    Ok(lexical_response(&state.index, query, k, glob.as_deref()))
                }
                Err(err) => Err((StatusCode::SERVICE_UNAVAILABLE, format!("{err:#}"))),
            }
        }
        #[cfg(not(feature = "semantic"))]
        {
            let _ = (&state, &query, k, glob);
            unreachable!("non-semantic builds return or degrade above")
        }
    })
    .await
    .expect("search task panicked")
    .map_err(|(status, error)| (status, Json(ErrorResponse { error })))?;

    Ok(Json(resp))
}

async fn stats_handler(State(state): State<Arc<AppState>>) -> Json<StatsResponse> {
    let (num_terms, avg_doc_len) = match state.index.kind() {
        IndexKind::Single(index) => {
            use crate::indexer::SearchableIndex as _;
            (index.num_terms(), index.avg_doc_len())
        }
        IndexKind::Segmented(_) => (0, 0.0),
    };
    Json(StatsResponse {
        num_docs: state.index.num_docs() as usize,
        num_terms,
        avg_doc_len,
        index_size_bytes: state.index.size_bytes(),
    })
}

pub(crate) fn router(index: AnyIndex) -> Router {
    let state = Arc::new(AppState {
        index,
        #[cfg(feature = "semantic")]
        embedder: OnceLock::new(),
    });
    if cfg!(feature = "semantic") && std::env::var_os("HIPS_PRELOAD").is_some_and(|v| v == "1") {
        #[cfg(feature = "semantic")]
        {
            state.embedder.get_or_init(EmbedWorker::start);
        }
    }
    Router::new()
        .route("/search", get(search_handler))
        .route("/stats", get(stats_handler))
        .with_state(state)
}

/// Serve the search API until interrupted.
pub async fn serve(index: AnyIndex, addr: SocketAddr) -> anyhow::Result<()> {
    let app = router(index);

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;
    println!("listening on http://{addr}");
    println!("  GET /search?q=cheap+pizza&k=10");
    println!("  GET /stats");
    axum::serve(listener, app).await.context("server error")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indexer::{build_index_weighted_ex, InputDoc};
    use crate::postings::DEFAULT_BLOCK_SIZE;
    use crate::reorder::ReorderStrategy;
    use crate::storage::save_index;
    use std::io::{Read, Write};

    async fn http_get(addr: SocketAddr, path_and_query: &str) -> (u16, serde_json::Value) {
        let req = format!(
            "GET {path_and_query} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        );
        tokio::task::spawn_blocking(move || {
            let mut stream = std::net::TcpStream::connect(addr).unwrap();
            stream.write_all(req.as_bytes()).unwrap();
            let mut raw = Vec::new();
            stream.read_to_end(&mut raw).unwrap();
            let text = String::from_utf8(raw).unwrap();
            let (head, body) = text.split_once("\r\n\r\n").unwrap();
            let status: u16 = head
                .lines()
                .next()
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse()
                .unwrap();
            let json: serde_json::Value = serde_json::from_str(body).unwrap();
            (status, json)
        })
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn search_glob_and_mode_contracts() {
        let dir = tempfile::tempdir().unwrap();
        let docs = vec![
            InputDoc {
                id: "src/router.rs:1-20".into(),
                title: "src/router.rs::dispatch".into(),
                body: "pub fn dispatch_request() { route_lookup(); }".into(),
            },
            InputDoc {
                id: "docs/router.md:1-20".into(),
                title: "docs/router.md::Routing".into(),
                body: "Documentation for dispatch_request and route_lookup.".into(),
            },
        ];
        let mem = build_index_weighted_ex(
            &docs,
            false,
            2,
            DEFAULT_BLOCK_SIZE,
            ReorderStrategy::None,
            true,
        );
        save_index(&mem, dir.path()).unwrap();
        let index = AnyIndex::open(dir.path()).unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = router(index);
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let (status, stats) = http_get(addr, "/stats").await;
        assert_eq!(status, 200);
        assert_eq!(stats["num_docs"], 2);

        let (status, body) = http_get(addr, "/search?q=dispatch_request&k=5").await;
        assert_eq!(status, 200);
        assert_eq!(body["results"].as_array().unwrap().len(), 2);
        assert!(body["results"][0].get("bm25").is_none());

        let (status, scoped) = http_get(addr, "/search?q=dispatch_request&k=5&glob=src/**&mode=bm25").await;
        assert_eq!(status, 200);
        let hits = scoped["results"].as_array().unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0]["id"], "src/router.rs:1-20");

        // Hybrid degrades to lexical BM25 on an unembedded index.
        let (status, hybrid_fb) = http_get(addr, "/search?q=dispatch_request&mode=hybrid").await;
        assert_eq!(status, 200);
        assert_eq!(hybrid_fb["results"].as_array().unwrap().len(), 2);

        // Explicit semantic/lambdamart on an unembedded index returns 400/503 JSON error.
        let (status, sem_err) = http_get(addr, "/search?q=dispatch_request&mode=semantic").await;
        assert!(status == 400 || status == 503, "unexpected status {status}");
        assert!(sem_err["error"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains("semantic"));

        let (status, bad_mode) = http_get(addr, "/search?q=dispatch_request&mode=bogus").await;
        assert_eq!(status, 400);
        assert!(bad_mode["error"].as_str().unwrap().contains("unknown mode"));

        server.abort();
    }
}
