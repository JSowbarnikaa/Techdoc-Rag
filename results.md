# Retrieval Evaluation Results

## How to Read This
This offline benchmark measures retrieval quality without calling any LLM. For each question in `eval/questions.json`, a **hit** means the `expected_keyword` appears (case-insensitively, with whitespace/newlines collapsed) in at least one of the top-`k` retrieved chunks. Higher hit rates mean the generator receives the right evidence more often. **Corpus:** 3 documents, 49 chunks.

| k | Vector-Only Hit Rate | Hybrid Hit Rate |
|---|---|---|
| k = 1 | 17/25 (68.0%) | 20/25 (80.0%) |
| k = 2 | 21/25 (84.0%) | 23/25 (92.0%) |
| k = 4 | 24/25 (96.0%) | 24/25 (96.0%) |

## Missed Questions (k = 1 and k = 4)

### Vector-Only missed at k = 1 (8)
- What is the default session timeout? *(expected: `15000`)*
- Which port do clients use to connect to the broker? *(expected: `5870`)*
- What error is returned when free disk space is too low? *(expected: `ERR_DISK_FULL_507`)*
- How much clock drift breaks token validation? *(expected: `20 seconds`)*
- What is the worst-case recovery point with snapshots? *(expected: `six hours`)*
- What is the dead-letter queue called? *(expected: `.dlq`)*
- What error is raised when a replica lags too far behind? *(expected: `ERR_REPLICA_LAG_409`)*
- How long before a consumer is considered dead? *(expected: `15000`)*

### Hybrid missed at k = 1 (5)
- How long is an authentication token valid by default? *(expected: `1800`)*
- How much clock drift breaks token validation? *(expected: `20 seconds`)*
- What is the worst-case recovery point with snapshots? *(expected: `six hours`)*
- What error is raised when a replica lags too far behind? *(expected: `ERR_REPLICA_LAG_409`)*
- How long before a consumer is considered dead? *(expected: `15000`)*

### Vector-Only missed at k = 4 (1)
- How long before a consumer is considered dead? *(expected: `15000`)*

### Hybrid missed at k = 4 (1)
- How long before a consumer is considered dead? *(expected: `15000`)*
