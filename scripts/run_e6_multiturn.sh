#!/usr/bin/env bash
# E6 server test: multi-turn chat on the PRIVATE patched FLM server, GDN on GPU (Q4M_GPU_GDN=1) vs off, temperature 0.
# Turn 1 -> turn 2 (history, prefix continues: state flush path) -> idle > Q4M_GPU_IDLE_S (VRAM release flushes the GDN state) -> turn 3 (re-init).
# Output: measurements/E6/multiturn-<gdn>.json with the three answers. Usage: scripts/run_e6_multiturn.sh
set -u
LAB="$(cd "$(dirname "$0")/.." && pwd)"; cd "$LAB"; mkdir -p measurements/E6
PORT=52701; M=qwen4-lowmem:35b-a3b
for gdn in 0 1; do
  echo "== GDN=$gdn $(date +%T)"
  Q4M_GPU_GDN=$gdn Q4M_GPU_LIB=$LAB/build/gpu/libq4m_cuda_moe.so Q4M_GPU_BATCH_MIN=512 Q4M_GPU_CACHE_MB=3000 Q4M_GPU_IDLE_S=20 Q4M_GPU_HC=1 \
  LD_LIBRARY_PATH=$LAB/build/gpu/ggml/src:$LAB/build/gpu/ggml/src/ggml-cuda \
  build/flm-private/flm-run.sh serve --host 127.0.0.1 --port $PORT --ctx-len 8192 > /tmp/e6_serve_$gdn.log 2>&1 &
  SP=$!
  python3 - "$PORT" "$M" "$gdn" <<'PY'
import json, sys, time, urllib.request
port, model, gdn = sys.argv[1], sys.argv[2], sys.argv[3]
def up():
    for _ in range(120):
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2); return True
        except Exception: time.sleep(2)
    return False
if not up(): print("server did not come up"); sys.exit(1)
def chat(msgs):
    body = json.dumps({"model": model, "messages": msgs, "temperature": 0, "max_tokens": 260, "stream": False}).encode()
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=600)
    j = json.load(r); m = j["choices"][0]["message"]; return json.dumps(m, ensure_ascii=False, sort_keys=True), j.get("usage")
msgs = [{"role": "user", "content": "Spiegami in tre frasi cos'è una NPU e perché è utile per un LLM."}]
out = []
t0 = time.time(); a1, u1 = chat(msgs); out.append({"turn": 1, "answer": a1, "usage": {k: u1.get(k) for k in ("completion_tokens","decoding_speed_tps")}, "cache": (u1.get("flm_prefix_cache") or {}).get("lookup"), "s": round(time.time() - t0, 1)})
msgs += [{"role": "assistant", "content": json.loads(a1).get("content") or "ok"}, {"role": "user", "content": "Ora riassumilo in una sola frase, poi dammi un esempio in Python di dot product."}]
t0 = time.time(); a2, u2 = chat(msgs); out.append({"turn": 2, "answer": a2, "usage": {k: u2.get(k) for k in ("completion_tokens","decoding_speed_tps")}, "cache": (u2.get("flm_prefix_cache") or {}).get("lookup"), "s": round(time.time() - t0, 1)})
time.sleep(35)   # > Q4M_GPU_IDLE_S: the GPU releases its VRAM (and flushes the GDN state to the host)
msgs += [{"role": "assistant", "content": json.loads(a2).get("content") or "ok"}, {"role": "user", "content": "Perfetto. Quale dei due concetti che hai citato è più importante per la latenza?"}]
t0 = time.time(); a3, u3 = chat(msgs); out.append({"turn": 3, "answer": a3, "usage": {k: u3.get(k) for k in ("completion_tokens","decoding_speed_tps")}, "cache": (u3.get("flm_prefix_cache") or {}).get("lookup"), "s": round(time.time() - t0, 1)})
json.dump(out, open(f"measurements/E6/multiturn-{gdn}.json", "w"), ensure_ascii=False, indent=1)
print("ok", [o["s"] for o in out])
PY
  kill $SP 2>/dev/null; sleep 5; pkill -f "flm.*serve.*--port $PORT" 2>/dev/null; sleep 3
  grep -E "q4m_gpu:|released|re-init|rror" /tmp/e6_serve_$gdn.log | head -8 | cut -c1-200
done
python3 - <<'PY'
import json
a = json.load(open("measurements/E6/multiturn-0.json")); b = json.load(open("measurements/E6/multiturn-1.json"))
for x, y in zip(a, b): print("turn", x["turn"], "identical" if x["answer"] == y["answer"] else "DIFFERENT", "| len", len(x["answer"]), len(y["answer"]), "| cache", x.get("cache"), y.get("cache"), "| tps", x["usage"]["decoding_speed_tps"], y["usage"]["decoding_speed_tps"])
PY
echo "done $(date +%T)"
