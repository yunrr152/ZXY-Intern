# Performance session: ensemble

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

- Peak pid 1608 RSS bytes: 5.91505e+09
- Peak GPU 0 sampled memory MiB: 3970
Training updates: 2392
Training updates per end-to-end second: 9.959

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ensemble_merge_save | 0 | 0 | 1 | 645.996 | 645.996 | 645.996 | 645.996 | 0.27 | 0 | — | — | — | — |
| input_fingerprints | 0 | 0 | 1 | 9132.654 | 9132.654 | 9132.654 | 9132.654 | 3.80 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 240178.726 | 240178.726 | 240178.726 | 240178.726 | 100.00 | 0 | — | — | — | — |
| seed_execution_wall | 0 | 0 | 1 | 230372.589 | 230372.589 | 230372.589 | 230372.589 | 95.92 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
