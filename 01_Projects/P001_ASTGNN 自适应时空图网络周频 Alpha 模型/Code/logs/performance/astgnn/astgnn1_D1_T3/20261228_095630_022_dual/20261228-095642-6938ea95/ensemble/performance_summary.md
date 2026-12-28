# Performance session: ensemble

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

- Peak pid 12612 RSS bytes: 1.28134e+09
- Peak GPU 0 sampled memory MiB: 3965
- Peak pid 31924 RSS bytes: 4.88801e+09
- Peak pid 15372 RSS bytes: 5.16438e+09
Training updates: 4784
Training updates per end-to-end second: 4.513

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ensemble_merge_save | 0 | 0 | 1 | 1115.871 | 1115.871 | 1115.871 | 1115.871 | 0.11 | 0 | — | — | — | — |
| input_fingerprints | 0 | 0 | 1 | 20569.424 | 20569.424 | 20569.424 | 20569.424 | 1.94 | 0 | — | — | — | — |
| parallel_seed_jobs | 0 | 0 | 1 | 1038351.741 | 1038351.741 | 1038351.741 | 1038351.741 | 97.95 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 1060102.384 | 1060102.384 | 1060102.384 | 1060102.384 | 100.00 | 0 | — | — | — | — |
| seed_execution_wall | 0 | 0 | 1 | 1038352.315 | 1038352.315 | 1038352.315 | 1038352.315 | 97.95 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
