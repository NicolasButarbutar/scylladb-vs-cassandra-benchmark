import os
import uuid
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone

NUM_RECORDS = 100_000
EMBEDDING_DIM = 64
OUTPUT_PATH = os.path.join("data", "ai_dataset_100k.parquet")

DOMAINS = [
    "healthcare", "finance", "legal", "software_engineering", "cybersecurity",
    "education", "ecommerce", "scientific_research", "customer_support", "iot_telemetry"
]
MODELS = ["text-embedding-3-small", "bge-large-en-v1.5", "e5-mistral-7b"]

def generate():
    print(f"Memulai pembuatan {NUM_RECORDS:,} record dataset AI (dimensi vektor={EMBEDDING_DIM})...")
    start_time = time.time()
    
    rng = np.random.default_rng(seed=42)
    
    domains = rng.choice(DOMAINS, size=NUM_RECORDS)
    doc_ids = [str(uuid.UUID(bytes=rng.bytes(16), version=4)) for _ in range(NUM_RECORDS)]
    chunk_indices = rng.integers(0, 20, size=NUM_RECORDS, dtype=np.int32)
    model_names = rng.choice(MODELS, size=NUM_RECORDS, p=[0.5, 0.3, 0.2])
    token_counts = rng.integers(64, 1024, size=NUM_RECORDS, dtype=np.int32)
    confidence_scores = np.round(rng.uniform(0.70, 0.999, size=NUM_RECORDS).astype(np.float32), 4)
    
    base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
    offsets = rng.integers(0, 365 * 24 * 3600, size=NUM_RECORDS)
    created_ats = [base_time + timedelta(seconds=int(sec)) for sec in offsets]
    
    snippets = [
        f"AI knowledge chunk #{i} for domain {domains[i]} processed by {model_names[i]}."
        for i in range(NUM_RECORDS)
    ]
    
    # Generate vektor float32 normalisasi L2
    vectors = rng.standard_normal((NUM_RECORDS, EMBEDDING_DIM), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = (vectors / norms).tolist()
    
    df = pd.DataFrame({
        "domain": domains,
        "doc_id": doc_ids,
        "chunk_index": chunk_indices,
        "model_name": model_names,
        "token_count": token_counts,
        "confidence_score": confidence_scores,
        "created_at": created_ats,
        "content_snippet": snippets,
        "embedding": vectors
    })
    
    os.makedirs("data", exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)
    
    elapsed = time.time() - start_time
    file_size_mb = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)
    print(f"Selesai dalam {elapsed:.2f} detik!")
    print(f"File tersimpan di: {OUTPUT_PATH} ({file_size_mb:.2f} MB)")

if __name__ == "__main__":
    generate()