"""
Benchmark semantic cache latency (hit vs miss).

Results are printed to standard output.
Assumes the API is running locally on port 8000.
"""

import time
import requests
import statistics

API_URL = "http://localhost:8001/query"

QUERIES = [
    "encryption algorithms in computer science",
    "space exploration and NASA missions",
    "christianity and religion",
    "middle east politics",
    "graphics cards and hardware",
]

def benchmark():
    print("=" * 60)
    print("  Semantic Cache Latency Benchmark")
    print("=" * 60)
    
    # 1. Warm-up and populate cache (cache misses)
    print("\n[Status] Populating cache (Misses)...")
    miss_latencies = []
    
    for q in QUERIES:
        start_time = time.time()
        res = requests.post(API_URL, json={"query": q})
        end_time = time.time()
        
        if res.status_code == 200:
            latency = (end_time - start_time) * 1000
            miss_latencies.append(latency)
            data = res.json()
            assert data["cache_hit"] is False
            print(f"  Query: {q[:30]:<32} | MISS | Latency: {latency:.2f} ms")
        else:
            print(f"  Error on query: {q}")

    # 2. Re-query (cache hits)
    print("\n[Status] Re-querying (Hits)...")
    hit_latencies = []
    
    for q in QUERIES:
        # Slight variation to test semantic similarity (vs exact match)
        variation = q + " " 
        
        start_time = time.time()
        res = requests.post(API_URL, json={"query": variation})
        end_time = time.time()
        
        if res.status_code == 200:
            latency = (end_time - start_time) * 1000
            hit_latencies.append(latency)
            data = res.json()
            assert data["cache_hit"] is True
            print(f"  Query: {variation[:30]:<32} | HIT  | Latency: {latency:.2f} ms | Sim: {data['similarity_score']}")
        else:
            print(f"  Error on query: {variation}")
            
    # Print stats
    if miss_latencies and hit_latencies:
        avg_miss = statistics.mean(miss_latencies)
        avg_hit = statistics.mean(hit_latencies)
        speedup = avg_miss / avg_hit if avg_hit > 0 else 0
        
        print("\n" + "=" * 60)
        print("  Summary Statistics:")
        print("=" * 60)
        print(f"  Average Cache Miss Latency : {avg_miss:.2f} ms")
        print(f"  Average Cache Hit Latency  : {avg_hit:.2f} ms")
        print(f"  Speedup                    : {speedup:.1f}x")
        print("=" * 60)

if __name__ == "__main__":
    benchmark()
