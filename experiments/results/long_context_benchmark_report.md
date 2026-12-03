# Qwanto Long-Context & Paged KV Cache Scaling Report

Generated at: 2026-11-09 14:22:32
Model: **1.5B_q4_0.qwn** | Backend: **CPU**

### Context Length vs. TTFT, Decode Throughput, and KV DRAM

| Context Size | Output Tokens | TTFT (ms) | Decode Speed (tok/s) | KV Cache Memory (MB) | Wall Time (s) |
|---|---|---|---|---|---|
| **512** | 16 | 9992.09 | **0.93** | **14.00 MB** | 20.08s |
| **1,024** | 16 | 10015.74 | **0.93** | **28.00 MB** | 19.99s |
| **2,048** | 16 | 9967.80 | **0.93** | **56.00 MB** | 19.97s |
| **4,096** | 16 | 10106.89 | **0.92** | **112.00 MB** | 20.17s |
| **8,192** | 16 | 10133.66 | **0.91** | **224.00 MB** | 20.45s |
| **16,384** | 16 | 10199.88 | **0.92** | **448.00 MB** | 20.40s |
