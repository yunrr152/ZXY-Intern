# Performance session: ensemble

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

- Peak pid 61120 RSS bytes: 1.48089e+09
- Peak GPU 0 sampled memory MiB: 3951
- Peak pid 61156 RSS bytes: 4.05215e+09
- Peak pid 53008 RSS bytes: 3.99872e+09
Training updates: 4784
Training updates per end-to-end second: 5.009

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ensemble_merge_save | 0 | 0 | 1 | 1655.907 | 1655.907 | 1655.907 | 1655.907 | 0.17 | 0 | — | — | — | — |
| input_fingerprints | 0 | 0 | 1 | 52427.832 | 52427.832 | 52427.832 | 52427.832 | 5.49 | 0 | — | — | — | — |
| parallel_seed_jobs | 0 | 0 | 1 | 900946.631 | 900946.631 | 900946.631 | 900946.631 | 94.33 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 955084.535 | 955084.535 | 955084.535 | 955084.535 | 100.00 | 0 | — | — | — | — |
| seed_execution_wall | 0 | 0 | 1 | 900949.104 | 900949.104 | 900949.104 | 900949.104 | 94.33 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
