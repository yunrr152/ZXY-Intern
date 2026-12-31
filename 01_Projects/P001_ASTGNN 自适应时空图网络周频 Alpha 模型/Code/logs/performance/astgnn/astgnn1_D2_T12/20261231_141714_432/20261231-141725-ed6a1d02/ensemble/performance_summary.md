# Performance session: ensemble

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

- Peak pid 33568 RSS bytes: 5.91908e+09
- Peak GPU 0 sampled memory MiB: 3970
Training updates: 2392
Training updates per end-to-end second: 6.303

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ensemble_merge_save | 0 | 0 | 1 | 971.076 | 971.076 | 971.076 | 971.076 | 0.26 | 0 | — | — | — | — |
| input_fingerprints | 0 | 0 | 1 | 29500.919 | 29500.919 | 29500.919 | 29500.919 | 7.77 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 379489.430 | 379489.430 | 379489.430 | 379489.430 | 100.00 | 0 | — | — | — | — |
| seed_execution_wall | 0 | 0 | 1 | 348978.377 | 348978.377 | 348978.377 | 348978.377 | 91.96 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
