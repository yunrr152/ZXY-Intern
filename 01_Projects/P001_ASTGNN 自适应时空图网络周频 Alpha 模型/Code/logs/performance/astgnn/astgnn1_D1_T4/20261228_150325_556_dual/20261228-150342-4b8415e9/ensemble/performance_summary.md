# Performance session: ensemble

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

- Peak pid 36892 RSS bytes: 1.41124e+09
- Peak GPU 0 sampled memory MiB: 3951
- Peak pid 26880 RSS bytes: 5.20661e+09
- Peak pid 40428 RSS bytes: 5.1894e+09
Training updates: 4784
Training updates per end-to-end second: 4.772

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ensemble_merge_save | 0 | 0 | 1 | 3791.395 | 3791.395 | 3791.395 | 3791.395 | 0.38 | 0 | — | — | — | — |
| input_fingerprints | 0 | 0 | 1 | 70988.248 | 70988.248 | 70988.248 | 70988.248 | 7.08 | 0 | — | — | — | — |
| parallel_seed_jobs | 0 | 0 | 1 | 927658.537 | 927658.537 | 927658.537 | 927658.537 | 92.53 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 1002573.068 | 1002573.068 | 1002573.068 | 1002573.068 | 100.00 | 0 | — | — | — | — |
| seed_execution_wall | 0 | 0 | 1 | 927660.040 | 927660.040 | 927660.040 | 927660.040 | 92.53 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
