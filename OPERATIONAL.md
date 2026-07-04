# Operational Guide for agentmemory

This guide covers production deployment considerations, failure-mode recovery, and performance tuning for agentmemory. The README covers benchmarks and quickstart — this document picks up where that leaves off.

---

## Production Considerations

### Memory Store Failures

**SQLite lock contention**
When multiple processes write to the same `MemoryStore` concurrently, you may encounter `database is locked`. agentmemory does not implement internal write serialization.

*Mitigation*: Use a single writer process. If you must use concurrent writers, wrap write calls in retry logic with exponential backoff:

```python
import time, sqlite3

def write_with_retry(mem, content, retries=3, backoff=0.2):
    for attempt in range(retries):
        try:
            mem.add(content)
            return
        except sqlite3.OperationalError as e:
            if "locked" in str(e) and attempt < retries - 1:
                time.sleep(backoff * (2 ** attempt))
            else:
                raise
```

**HNSW index inconsistency**
If the process exits mid-write, the ANN index may be in an inconsistent state. Symptoms: `hnsw.load()` raises, or search returns empty results despite a non-empty store.

*Recovery*:
```bash
# Delete the index file and trigger a rebuild on next startup
rm /path/to/memory_store/*.index
```

Or programmatically:
```python
await mem.async_rebuild_index()
```

**High memory usage**
At ~100k+ nodes, the in-process HNSW index becomes memory-intensive (often 500MB–2GB depending on vector dimensions). Options:

- Reduce `hnsw_ef_construction` in store config to trade recall for memory
- Use `ExactKNNIndex` for smaller corpora where brute-force search is fast enough
- Periodically prune low-relevance nodes using `mem.async_forget(node_id)`

---

### Knowledge Graph Staleness

**Entity drift**
Facts ingested months ago may conflict with newer updates. agentmemory has no automatic garbage collection.

*Workaround*: Call `mem.async_forget(node_id)` on stale entries, or enforce a TTL policy in your ingestion layer before calling `mem.add()`.

**Temporal anchoring**
Without explicit session timestamps, temporal queries ("what did we discuss last week?") degrade significantly.

*Best practice*: Always inject a session date marker during ingestion:
```python
await mem.async_add(f"[Session: {date.today()}] {user_message}")
```

Without this, the system can only rank memories by recency of insertion, not by the logical time of the underlying event.

---

### MCP Server Mode

**Transport selection**
agentmemory MCP uses stdio transport by default. For HTTP transport, verify the target port is not in use before starting:

```bash
lsof -i :<port> | grep LISTEN
```

**Latency at scale**
`async_build_context()` runs six retrieval signals in parallel. At 50k+ nodes, expect 200–400ms per call. For latency-sensitive paths:

- Reduce the `limit` parameter (default varies; try 5–10)
- Pre-warm the index on startup rather than deferring to first call
- Cache context for repeated queries within a session window

---

## Benchmark vs. Production Gap

The published LongMemEval score (96.2%) is measured with fresh in-memory SQLite per test case — zero cross-case contamination and no accumulated noise.

Production workloads accumulate sessions over time. Expect:

| Session volume | Approximate accuracy vs. benchmark |
|---|---|
| < 100 sessions | ~95–98% of benchmark |
| 100–1k sessions | ~85–92% of benchmark |
| 1k–10k sessions | ~75–85% of benchmark |
| 10k+ sessions | Degrades further; periodic pruning recommended |

These are rough estimates based on typical HNSW drift and entity collision rates. Your mileage will vary based on session diversity and overlap.

*Mitigation*: Implement a regular pruning pass to remove low-signal nodes. The benchmark evaluation in `run_longmemeval_full.py` is a useful reference for building your own accuracy regression tests in CI.

---

## Checklist: Before You Go to Production

- [ ] Single writer process per MemoryStore, or write-retry logic in place
- [ ] Session timestamps injected at ingestion (`[Session: YYYY-MM-DD]`)
- [ ] Index backup strategy defined (`.index` file backup before major migrations)
- [ ] Memory pruning cadence decided (weekly / monthly based on ingestion volume)
- [ ] `async_rebuild_index()` path tested and documented in your runbook
- [ ] MCP transport and port confirmed non-conflicting
- [ ] Latency baseline measured in your environment (not just benchmark numbers)
