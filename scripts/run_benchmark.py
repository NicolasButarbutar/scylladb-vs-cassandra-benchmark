import os
import sys
import uuid
import time
import json
import argparse
import subprocess
import numpy as np
import pandas as pd
from datetime import datetime
from cassandra.cluster import Cluster
from cassandra.concurrent import execute_concurrent_with_args

DATA_PATH = os.path.join("data", "ai_dataset_100k.parquet")
SCHEMA_PATH = os.path.join("schemas", "schema.cql")
RESULTS_DIR = "results"

def get_docker_stats(container_name):
    """Mengambil penggunaan RAM dan ukuran disk volume/container dari Docker."""
    try:
        mem_out = subprocess.check_output(
            ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container_name],
            text=True
        ).strip()
        # Cek ukuran direktori data di dalam container
        disk_path = "/var/lib/scylla/data" if "scylla" in container_name else "/var/lib/cassandra/data"
        disk_out = subprocess.check_output(
            ["docker", "exec", container_name, "du", "-sm", disk_path],
            text=True
        ).strip().split()[0]
        return {"memory_usage": mem_out, "disk_size_mb": float(disk_out)}
    except Exception as e:
        return {"memory_usage": f"Error: {e}", "disk_size_mb": -1}

def reset_table(container_name):
    """Mereset keyspace dan tabel agar setiap run dimulai dalam kondisi bersih."""
    subprocess.run(["docker", "cp", SCHEMA_PATH, f"{container_name}:/schema.cql"], check=True)
    subprocess.run(["docker", "exec", container_name, "cqlsh", "-f", "/schema.cql"], check=True)
    time.sleep(3)

def compute_latency_metrics(latencies_ms, total_elapsed_sec):
    arr = np.array(latencies_ms)
    ops = len(arr)
    return {
        "total_ops": ops,
        "elapsed_sec": round(total_elapsed_sec, 4),
        "throughput_ops_sec": round(ops / total_elapsed_sec, 2),
        "latency_avg_ms": round(float(np.mean(arr)), 4),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 4),
        "latency_p99_ms": round(float(np.percentile(arr, 99)), 4),
    }

def run_benchmark(db_name, run_number, concurrency=64):
    container_name = "scylladb-bench" if db_name == "scylladb" else "cassandra-bench"
    print(f"\n{'='*60}")
    print(f"MEMULAI BENCHMARK: {db_name.upper()} | RUN #{run_number}")
    print(f"{'='*60}")

    print("[0/4] Mereset tabel database agar kondisi awal bersih...")
    reset_table(container_name)

    print(f"Membaca dataset dari {DATA_PATH}...")
    df = pd.read_parquet(DATA_PATH)
    records = [
        (
            row.domain,
            uuid.UUID(row.doc_id),
            int(row.chunk_index),
            row.model_name,
            int(row.token_count),
            float(row.confidence_score),
            row.created_at.to_pydatetime(),
            row.content_snippet,
            list(row.embedding)
        )
        for row in df.itertuples(index=False)
    ]

    cluster = Cluster(["127.0.0.1"], port=9042)
    session = cluster.connect("ai_benchmark")

    # 1. BULK INSERT (100.000 RECORD)
    print(f"[1/4] Menguji Bulk Insert ({len(records):,} record, concurrency={concurrency})...")
    insert_stmt = session.prepare("""
        INSERT INTO document_embeddings (
            domain, doc_id, chunk_index, model_name, token_count,
            confidence_score, created_at, content_snippet, embedding
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """)

    # Ukur latensi per batch/operasi menggunakan wrapper waktu
    insert_latencies = []
    def timed_insert(args):
        t0 = time.perf_counter()
        res = session.execute(insert_stmt, args)
        insert_latencies.append((time.perf_counter() - t0) * 1000.0)
        return res

    # Eksekusi concurrent menggunakan thread pool bawaan Python agar latensi per query tercatat presisi
    from concurrent.futures import ThreadPoolExecutor
    t_start_insert = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        list(executor.map(timed_insert, records))
    t_elapsed_insert = time.perf_counter() - t_start_insert
    insert_metrics = compute_latency_metrics(insert_latencies, t_elapsed_insert)
    print(f"      -> Selesai: {insert_metrics['throughput_ops_sec']} ops/detik | Avg: {insert_metrics['latency_avg_ms']} ms | p99: {insert_metrics['latency_p99_ms']} ms")

    # Tunggu sebentar agar flush memtable ke SSTable stabil sebelum ukur disk & read
    time.sleep(3)
    stats_after_insert = get_docker_stats(container_name)

    # 2. READ BY KEY (10.000 SAMPLE RANDOM)
    sample_size = 10_000
    print(f"[2/4] Menguji Read by Key ({sample_size:,} query acak)...")
    rng = np.random.default_rng(seed=100 + run_number)
    sample_indices = rng.choice(len(records), size=sample_size, replace=False)
    read_keys = [(records[i][0], records[i][1], records[i][2]) for i in sample_indices]

    read_stmt = session.prepare("""
        SELECT domain, doc_id, chunk_index, model_name, token_count, confidence_score
        FROM document_embeddings
        WHERE domain = ? AND doc_id = ? AND chunk_index = ?
    """)

    read_latencies = []
    def timed_read(key_args):
        t0 = time.perf_counter()
        rows = list(session.execute(read_stmt, key_args))
        read_latencies.append((time.perf_counter() - t0) * 1000.0)
        return rows

    t_start_read = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        list(executor.map(timed_read, read_keys))
    t_elapsed_read = time.perf_counter() - t_start_read
    read_metrics = compute_latency_metrics(read_latencies, t_elapsed_read)
    print(f"      -> Selesai: {read_metrics['throughput_ops_sec']} ops/detik | Avg: {read_metrics['latency_avg_ms']} ms | p99: {read_metrics['latency_p99_ms']} ms")

    # 3. QUERY DENGAN FILTER & AGREGASI (200 QUERY)
    filter_runs = 200
    print(f"[3/4] Menguji Query Filter & Agregasi ({filter_runs} query)...")
    domains = ["healthcare", "finance", "legal", "software_engineering", "cybersecurity",
               "education", "ecommerce", "scientific_research", "customer_support", "iot_telemetry"]
    models = ["text-embedding-3-small", "bge-large-en-v1.5", "e5-mistral-7b"]

    filter_stmt = session.prepare("""
        SELECT COUNT(*) AS total_docs, AVG(token_count) AS avg_tokens, AVG(confidence_score) AS avg_conf
        FROM document_embeddings
        WHERE domain = ? AND model_name = ?
        ALLOW FILTERING
    """)

    filter_latencies = []
    t_start_filter = time.perf_counter()
    for i in range(filter_runs):
        d = domains[i % len(domains)]
        m = models[i % len(models)]
        t0 = time.perf_counter()
        _ = list(session.execute(filter_stmt, (d, m)))
        filter_latencies.append((time.perf_counter() - t0) * 1000.0)
    t_elapsed_filter = time.perf_counter() - t_start_filter
    filter_metrics = compute_latency_metrics(filter_latencies, t_elapsed_filter)
    print(f"      -> Selesai: {filter_metrics['throughput_ops_sec']} ops/detik | Avg: {filter_metrics['latency_avg_ms']} ms | p99: {filter_metrics['latency_p99_ms']} ms")

    # 4. UPDATE (10.000 RECORD)
    print(f"[4/4] Menguji Update ({sample_size:,} record)...")
    update_stmt = session.prepare("""
        UPDATE document_embeddings
        SET confidence_score = ?, token_count = ?
        WHERE domain = ? AND doc_id = ? AND chunk_index = ?
    """)
    update_args = [(0.9999, 512, k[0], k[1], k[2]) for k in read_keys]

    update_latencies = []
    def timed_update(u_args):
        t0 = time.perf_counter()
        res = session.execute(update_stmt, u_args)
        update_latencies.append((time.perf_counter() - t0) * 1000.0)
        return res

    t_start_update = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        list(executor.map(timed_update, update_args))
    t_elapsed_update = time.perf_counter() - t_start_update
    update_metrics = compute_latency_metrics(update_latencies, t_elapsed_update)
    print(f"      -> Selesai: {update_metrics['throughput_ops_sec']} ops/detik | Avg: {update_metrics['latency_avg_ms']} ms | p99: {update_metrics['latency_p99_ms']} ms")

    stats_final = get_docker_stats(container_name)
    cluster.shutdown()

    result_payload = {
        "database": db_name,
        "run_number": run_number,
        "timestamp": datetime.now().isoformat(),
        "concurrency": concurrency,
        "metrics": {
            "insert_100k": insert_metrics,
            "read_by_key_10k": read_metrics,
            "filter_aggregation_200": filter_metrics,
            "update_10k": update_metrics,
        },
        "resource_usage": {
            "after_insert": stats_after_insert,
            "final": stats_final
        }
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_file = os.path.join(RESULTS_DIR, f"{db_name}_run{run_number}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)
    print(f"\nHasil Run #{run_number} tersimpan di: {out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark ScyllaDB vs Cassandra")
    parser.add_argument("--db", choices=["scylladb", "cassandra"], required=True, help="Target database")
    parser.add_argument("--run", type=int, required=True, help="Nomor pengulangan (1, 2, atau 3)")
    parser.add_argument("--concurrency", type=int, default=64, help="Jumlah thread worker")
    args = parser.parse_args()
    run_benchmark(args.db, args.run, args.concurrency)