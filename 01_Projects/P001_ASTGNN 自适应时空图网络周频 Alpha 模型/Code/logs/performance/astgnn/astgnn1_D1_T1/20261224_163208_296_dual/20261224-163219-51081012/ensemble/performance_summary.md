# Performance session: ensemble

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

- Peak pid 44424 RSS bytes: 1.46869e+09
- Peak GPU 0 sampled memory MiB: 3969
- Peak pid 30856 RSS bytes: 4.24343e+09
- Peak pid 46040 RSS bytes: 4.33068e+09
Training updates: 4784
Training updates per end-to-end second: 4.232

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ensemble_merge_save | 0 | 0 | 1 | 1435.349 | 1435.349 | 1435.349 | 1435.349 | 0.13 | 0 | — | — | — | — |
| input_fingerprints | 0 | 0 | 1 | 7661.231 | 7661.231 | 7661.231 | 7661.231 | 0.68 | 0 | — | — | — | — |
| parallel_seed_jobs | 0 | 0 | 1 | 1121430.338 | 1121430.338 | 1121430.338 | 1121430.338 | 99.19 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 1130555.653 | 1130555.653 | 1130555.653 | 1130555.653 | 100.00 | 0 | — | — | — | — |
| seed_execution_wall | 0 | 0 | 1 | 1121430.864 | 1121430.864 | 1121430.864 | 1121430.864 | 99.19 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
