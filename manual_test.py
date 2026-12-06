import generator

QUESTIONS = [
    # should be answered
    "what should I do when the cluster cannot elect a leader?",
    "what port do clients connect to?",
    "how long before a consumer is considered dead?",
    "flush_wal_to_disk",
    # should be refused (either by the guard or by the LLM)
    "how do I set up RabbitMQ clustering?",
    "how do I tune PostgreSQL indexes?",
    "ERR_DISK_CORRUPT_999",
    "what is the capital of France?",
]

for q in QUESTIONS:
    r = generator.ask(q)
    best = max((s.get("vector_similarity", 0) for s in r["sources"]), default=0)
    print("=" * 70)
    print("Q:", q)
    print(f"guard refused: {r['refused']} | best v_sim: {best:.3f} | error: {r['error']}")
    print("A:", r["answer"][:400])
    print("sources:", [(s["filename"], s["page"]) for s in r["sources"][:3]])