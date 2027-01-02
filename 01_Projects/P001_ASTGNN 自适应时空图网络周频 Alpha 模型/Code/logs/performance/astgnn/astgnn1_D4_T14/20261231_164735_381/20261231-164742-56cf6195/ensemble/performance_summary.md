# Performance session: ensemble

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

- Peak pid 45380 RSS bytes: 5.50601e+09
- Peak GPU 0 sampled memory MiB: 3970
Training updates: 2392
Training updates per end-to-end second: 11.320

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ensemble_merge_save | 0 | 0 | 1 | 2192.021 | 2192.021 | 2192.021 | 2192.021 | 1.04 | 0 | — | — | — | — |
| input_fingerprints | 0 | 0 | 1 | 7892.086 | 7892.086 | 7892.086 | 7892.086 | 3.73 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 211314.124 | 211314.124 | 211314.124 | 211314.124 | 100.00 | 0 | — | — | — | — |
| seed_execution_wall | 0 | 0 | 1 | 201175.214 | 201175.214 | 201175.214 | 201175.214 | 95.20 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
