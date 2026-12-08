# Runtime benchmark

Config: batch=1, heads=4, head_dim=64, float32, CPU only, 4 threads for the C kernels and PyTorch (`torch.set_num_threads(4)`). Best of 3-10 timed runs (interleaved across implementations) after one warm-up; outputs checked against SDPA.

- cpu: `Apple M4`
- os: `Darwin 25.6.0 (arm64)`
- logical_cpus: `10`
- python: `3.12.14`
- numpy: `2.5.5`
- torch: `2.15.0`
- torch_threads: `4`
- low_power_mode: `off`
- load_average_at_start: `1.66 2.95 4.69`
- date: `2026-12-08 22:43`
- load average after run: `3.25 3.21 4.74`

### Forward runtime, non-causal

| N | naive C (ms) | tiled C (ms) | PyTorch naive (ms) | PyTorch SDPA (ms) | naive C / tiled C |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.76 | 0.44 | 0.17 | 0.11 | 1.73x |
| 512 | 2.38 | 1.58 | 0.58 | 0.33 | 1.51x |
| 1024 | 11.51 | 6.21 | 2.93 | 1.23 | 1.86x |
| 2048 | 45.01 | 29.66 | 11.64 | 4.44 | 1.52x |
| 4096 | 159.84 | 107.58 | 48.17 | 17.07 | 1.49x |
| 8192 | 642.51 | 413.01 | 180.38 | 69.70 | 1.56x |

### Forward runtime, causal

| N | naive C (ms) | tiled C (ms) | PyTorch naive (ms) | PyTorch SDPA (ms) | naive C / tiled C |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.65 | 0.30 | 0.27 | 0.13 | 2.20x |
| 512 | 1.64 | 0.95 | 0.82 | 0.44 | 1.73x |
| 1024 | 6.30 | 3.38 | 3.86 | 1.09 | 1.86x |
| 2048 | 25.59 | 15.48 | 15.06 | 3.16 | 1.65x |
| 4096 | 100.66 | 53.90 | 58.03 | 10.64 | 1.87x |
| 8192 | 392.05 | 228.59 | 232.91 | 41.67 | 1.72x |

### Tiled C thread scaling (N=4096, non-causal)

| threads | time (ms) | speed-up vs 1 thread |
|---:|---:|---:|
| 1 | 368.5 | 1.00x |
| 2 | 185.5 | 1.99x |
| 4 | 104.4 | 3.53x |
| 10 | 60.6 | 6.08x |
