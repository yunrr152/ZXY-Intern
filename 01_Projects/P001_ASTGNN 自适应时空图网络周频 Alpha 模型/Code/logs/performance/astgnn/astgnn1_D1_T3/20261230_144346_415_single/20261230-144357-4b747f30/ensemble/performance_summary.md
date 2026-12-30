# Performance session: ensemble

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

- Peak pid 41896 RSS bytes: 5.97785e+09
- Peak GPU 0 sampled memory MiB: 3970
Training updates: 2392
Training updates per end-to-end second: 5.991

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ensemble_merge_save | 0 | 0 | 1 | 2337.470 | 2337.470 | 2337.470 | 2337.470 | 0.59 | 0 | — | — | — | — |
| input_fingerprints | 0 | 0 | 1 | 70216.020 | 70216.020 | 70216.020 | 70216.020 | 17.59 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 399242.439 | 399242.439 | 399242.439 | 399242.439 | 100.00 | 0 | — | — | — | — |
| seed_execution_wall | 0 | 0 | 1 | 326613.821 | 326613.821 | 326613.821 | 326613.821 | 81.81 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
