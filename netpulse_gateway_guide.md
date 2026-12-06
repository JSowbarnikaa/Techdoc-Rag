# NetPulse Gateway Troubleshooting Guide

NetPulse Gateway v3.4 routes API traffic between client microservices and
internal data stores. Use this guide to diagnose common runtime failures,
configuration mismatches, and sync timeouts in production deployments.

## 1. Authentication and Token Failures (`ERR_AUTH_TOKEN_401`)

When client requests fail with status code `ERR_AUTH_TOKEN_401`, the bearer
token presented to the edge proxy is either expired or signed with an old key.
By default, session tokens expire after `TOKEN_TTL_SEC=3600` seconds.

To recover without restarting the gateway service:
1. Call `refresh_session_token()` from the client SDK to fetch a new JWT.
2. Verify that the system clock on the host is synced via NTP, because a drift
   larger than 30 seconds causes signature validation to reject valid tokens.
3. Confirm `GATEWAY_SIGNING_SECRET` matches across all active worker nodes.

## 2. Connection Pool Exhaustion (`ERR_POOL_EXHAUSTED_503`)

Error `ERR_POOL_EXHAUSTED_503` appears when every socket in the upstream
pool is busy waiting for slow database replies. The default pool cap is
`MAX_POOL_CONNECTIONS=64` per worker process.

Recommended mitigation steps:
- Inspect long-running queries before increasing `MAX_POOL_CONNECTIONS`.
- Call `reset_connection_pool()` during maintenance windows to close leaked
  idle sockets that were never returned by crashed workers.
- Enable `POOL_WAIT_TIMEOUT_MS=2500` so callers fail fast instead of queuing
  indefinitely and triggering cascading latency across downstream services.

## 3. Gateway Sync Timeouts (`ERR_SYNC_TIMEOUT_504`)

Nodes exchange metadata snapshots every `HEARTBEAT_INTERVAL_SEC=15` seconds.
If a secondary node misses three heartbeats in a row, the primary raises
`ERR_SYNC_TIMEOUT_504` and temporarily marks the peer as degraded.

To restore cluster synchronization:
1. Run `verify_gateway_checksum()` on both the primary and secondary nodes to
   confirm the routing table snapshot is not corrupted.
2. Check firewall rules for TCP port `8443`, which carries cluster heartbeats.
3. If packet loss exceeds 2%, lower `SYNC_BATCH_SIZE` from `500` to `100` so
   smaller frames complete before the 15-second heartbeat deadline expires.

## 4. Diagnostics and Escalation

Always collect a bundle before escalating a ticket to Tier-2 infrastructure
support. Run `netpulse-cli --diagnose` on the affected node to export recent
metrics and configuration flags into a single archive.

Standard diagnostic log locations:
- Gateway service logs: `/var/log/netpulse/gateway.log`
- Pool telemetry metrics: `/var/log/netpulse/pool_metrics.csv`

If `ERR_POOL_EXHAUSTED_503` persists after calling `reset_connection_pool()`
twice within ten minutes, drain traffic from the node and escalate to the
on-call platform team with the diagnostic archive attached.
