# Runtime benchmark

Config: batch=1, heads=4, head_dim=64, float32, CPU only, 4 threads for the C kernels and PyTorch (`torch.set_num_threads(4)`). Best of 3-10 timed runs (interleaved across implementations) after one warm-up; outputs checked against SDPA.

- cpu: `Apple M4`
- os: `Darwin 25.6.0 (arm64)`
- logical_cpus: `10`
- python: `3.12.14`
- numpy: `2.5.5`
- torch: `2.15.0`
- torch_threads: `4`
- low_power_mode: `on`
- load_average_at_start: `6.64 15.31 9.26`
- date: `2026-12-08 21:38`
- **macOS Low Power Mode was ON during this run: absolute times are slower than the machine's normal performance; compare columns, not absolutes.**
- load average after run: `9.67 14.04 9.54`

### Forward runtime, non-causal

| N | naive C (ms) | tiled C (ms) | PyTorch naive (ms) | PyTorch SDPA (ms) | naive C / tiled C |
|---:|---:|---:|---:|---:|---:|
| 256 | 2.00 | 1.08 | 0.57 | 0.38 | 1.85x |
| 512 | 12.77 | 6.15 | 4.32 | 2.07 | 2.08x |
| 1024 | 48.72 | 27.94 | 19.16 | 8.86 | 1.74x |
| 2048 | 226.63 | 145.71 | 82.87 | 36.44 | 1.56x |
| 4096 | 893.81 | 410.97 | 246.46 | 145.43 | 2.17x |
| 8192 | 4180.45 | 2077.33 | 1159.42 | 563.16 | 2.01x |

### Forward runtime, causal

| N | naive C (ms) | tiled C (ms) | PyTorch naive (ms) | PyTorch SDPA (ms) | naive C / tiled C |
|---:|---:|---:|---:|---:|---:|
| 256 | 2.07 | 1.02 | 1.69 | 0.64 | 2.02x |
| 512 | 5.52 | 3.26 | 5.29 | 2.30 | 1.69x |
| 1024 | 26.99 | 12.44 | 19.82 | 7.56 | 2.17x |
| 2048 | 106.43 | 61.02 | 77.74 | 24.94 | 1.74x |
| 4096 | 487.89 | 234.71 | 346.58 | 74.08 | 2.08x |
| 8192 | 2028.21 | 1100.58 | 1459.71 | 310.44 | 1.84x |

### Tiled C thread scaling (N=4096, non-causal)

| threads | time (ms) | speed-up vs 1 thread |
|---:|---:|---:|
| 1 | 1210.7 | 1.00x |
| 2 | 705.1 | 1.72x |
| 4 | 607.5 | 1.99x |
| 10 | 490.4 | 2.47x |
