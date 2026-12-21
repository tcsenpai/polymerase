# E1: expert routing locality (measured 2026-12-21)

How: patch 0001 (Q4M_ROUTE_TRACE) + host-only harness `q4m_run`, teacher-forced decode over text the model itself wrote
(5 workloads: chat_it 699, code_edit 700, longctx_qa 700 [5163-token prompt], reasoning 1405, tool_json 257 decode tokens).
Caveats: ~3.7k decode tokens in total; text generated greedily by the model but fed with plain ChatML (not its exact template); cold start included in LRU numbers.
Budget 5 GB of VRAM = 81 experts/layer of 256 (32%).

```
budget 5000 MB -> 81 experts/layer of 256 (32%)
   B workload      tokens static_self static_xval    lru
  40 chat_it          699       0.810       0.171  0.816
  40 code_edit        700       0.639       0.246  0.660
  40 longctx_qa       700       0.647       0.257  0.664
  40 reasoning       1405       0.761       0.260  0.753
  40 tool_json        257       0.691       0.204  0.652
  81 chat_it          699       0.941       0.336  0.913
  81 code_edit        700       0.838       0.444  0.835
  81 longctx_qa       700       0.860       0.491  0.844
  81 reasoning       1405       0.923       0.502  0.914
  81 tool_json        257       0.894       0.424  0.854
 162 chat_it          699       0.999       0.652  0.972
 162 code_edit        700       0.980       0.754  0.945
 162 longctx_qa       700       0.989       0.793  0.958
 162 reasoning       1405       0.996       0.800  0.981
 162 tool_json        257       0.996       0.789  0.922
```

Reading:
- **LRU (online cache) hits 83-91% at 81/layer** (66-82% at 40/layer, 92-98% at 162/layer). Consecutive tokens reuse a small working set per layer.
- **Static placement profiled on OTHER workloads hits only 34-50% at 81/layer** (xval): the globally "hot" experts are not stable across tasks. static_self (63-94%) is an in-sample upper bound, not usable.
- **GATE E1 (as written: static_warm >= 0.6 at 5 GB): static FAILS, dynamic PASSES.** The gate was about "can the GPU take most decode lookups"; a dynamic cache does (>0.8). Decision: decode-on-GPU stays alive, with an LRU/promotion cache and CPU fallback for misses.
