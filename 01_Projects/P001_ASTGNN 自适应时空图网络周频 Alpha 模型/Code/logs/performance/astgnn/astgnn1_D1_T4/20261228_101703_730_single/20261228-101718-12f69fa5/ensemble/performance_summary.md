# Performance session: ensemble

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

- Peak pid 2196 RSS bytes: 6.02506e+09
- Peak GPU 0 sampled memory MiB: 3970
Training updates: 2392
Training updates per end-to-end second: 5.775

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ensemble_merge_save | 0 | 0 | 1 | 2132.811 | 2132.811 | 2132.811 | 2132.811 | 0.51 | 0 | — | — | — | — |
| input_fingerprints | 0 | 0 | 1 | 22161.830 | 22161.830 | 22161.830 | 22161.830 | 5.35 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 414187.842 | 414187.842 | 414187.842 | 414187.842 | 100.00 | 0 | — | — | — | — |
| seed_execution_wall | 0 | 0 | 1 | 389847.299 | 389847.299 | 389847.299 | 389847.299 | 94.12 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
