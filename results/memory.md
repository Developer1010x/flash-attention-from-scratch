# Memory benchmark

- cpu: `Apple M4`
- os: `Darwin 25.6.0 (arm64)`
- logical_cpus: `10`
- python: `3.12.14`
- numpy: `2.5.5`
- torch: `2.15.0`
- torch_threads: `4`
- low_power_mode: `on`
- load_average_at_start: `9.67 14.04 9.54`
- date: `2026-12-08 21:43`
- **macOS Low Power Mode was ON during this run: absolute times are slower than the machine's normal performance; compare columns, not absolutes.**

### 1. Analytic extra memory (excluding Q, K, V, O)

heads=4, head_dim=64, float32, tiled C with Br=Bc=64 and 4 threads.

| N | PyTorch naive: 2·H·N²·4 | naive C: N²·4 | tiled C: T·(BrBc+Br·d+2Br)·4 + H·N·4 |
|---:|---:|---:|---:|
| 256 | 2.0 MiB | 256.0 KiB | 134.0 KiB |
| 512 | 8.0 MiB | 1.0 MiB | 138.0 KiB |
| 1024 | 32.0 MiB | 4.0 MiB | 146.0 KiB |
| 2048 | 128.0 MiB | 16.0 MiB | 162.0 KiB |
| 4096 | 512.0 MiB | 64.0 MiB | 194.0 KiB |
| 8192 | 2.0 GiB | 256.0 MiB | 258.0 KiB |

### 2a. C kernels: workspace bytes reported by the library

| N | naive C | tiled C | ratio |
|---:|---:|---:|---:|
| 256 | 256.0 KiB | 130.0 KiB | 2x |
| 512 | 1.0 MiB | 130.0 KiB | 8x |
| 1024 | 4.0 MiB | 130.0 KiB | 32x |
| 2048 | 16.0 MiB | 130.0 KiB | 126x |
| 4096 | 64.0 MiB | 130.0 KiB | 504x |
| 8192 | 256.0 MiB | 130.0 KiB | 2016x |

### 2b. NumPy implementations: tracemalloc peak during one call (1 head)

Includes the output O and logsumexp each function allocates (N·d + N floats).

| N | NumPy naive | NumPy FlashAttention-2 | ratio |
|---:|---:|---:|---:|
| 256 | 835.9 KiB | 164.9 KiB | 5.1x |
| 512 | 3.1 MiB | 229.7 KiB | 14.0x |
| 1024 | 12.3 MiB | 359.7 KiB | 34.9x |
| 2048 | 48.5 MiB | 619.7 KiB | 80.2x |
| 4096 | 193.0 MiB | 1.1 MiB | 173.4x |
| 8192 | 770.1 MiB | 2.1 MiB | 361.8x |

### 3. Measured peak-RSS growth during one call (fresh process each)

heads=4, head_dim=64; includes the output O (H·N·d·4 bytes) where the call allocates it. Values of a few MiB or less are at the measurement noise floor.

| N | naive C | tiled C | PyTorch naive | PyTorch SDPA |
|---:|---:|---:|---:|---:|
| 256 | 96.0 KiB | 496.0 KiB | 2.0 MiB | 112.0 KiB |
| 512 | 1.6 MiB | 752.0 KiB | 8.7 MiB | 1.3 MiB |
| 1024 | 5.1 MiB | 1.2 MiB | 33.2 MiB | 3.5 MiB |
| 2048 | 18.1 MiB | 2.1 MiB | 130.8 MiB | 5.1 MiB |
| 4096 | 68.1 MiB | 4.1 MiB | 516.9 MiB | 6.9 MiB |
| 8192 | 264.1 MiB | 8.1 MiB | 2.0 GiB | 10.9 MiB |
