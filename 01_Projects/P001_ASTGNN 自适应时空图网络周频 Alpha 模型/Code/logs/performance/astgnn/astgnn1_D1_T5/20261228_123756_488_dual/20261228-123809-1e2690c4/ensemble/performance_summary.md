# Performance session: ensemble

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

- Peak pid 33388 RSS bytes: 1.26417e+09
- Peak GPU 0 sampled memory MiB: 3953
- Peak pid 8344 RSS bytes: 4.38626e+09
- Peak pid 37964 RSS bytes: 4.44324e+09
Training updates: 4784
Training updates per end-to-end second: 3.917

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ensemble_merge_save | 0 | 0 | 1 | 1696.138 | 1696.138 | 1696.138 | 1696.138 | 0.14 | 0 | — | — | — | — |
| input_fingerprints | 0 | 0 | 1 | 8396.868 | 8396.868 | 8396.868 | 8396.868 | 0.69 | 0 | — | — | — | — |
| parallel_seed_jobs | 0 | 0 | 1 | 1211171.793 | 1211171.793 | 1211171.793 | 1211171.793 | 99.17 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 1221300.971 | 1221300.971 | 1221300.971 | 1221300.971 | 100.00 | 0 | — | — | — | — |
| seed_execution_wall | 0 | 0 | 1 | 1211172.354 | 1211172.354 | 1211172.354 | 1211172.354 | 99.17 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
