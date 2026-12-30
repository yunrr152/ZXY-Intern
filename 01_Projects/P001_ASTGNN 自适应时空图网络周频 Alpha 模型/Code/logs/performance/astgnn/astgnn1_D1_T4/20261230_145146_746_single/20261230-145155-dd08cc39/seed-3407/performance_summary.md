# Performance session: seed-3407

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

Training updates: 2392
Training updates per end-to-end second: 10.386
- PyTorch peak allocated bytes: 794569728

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| annual_cache_release | 2018 | 0 | 1 | 0.007 | 0.007 | 0.007 | 0.007 | 0.00 | 0 | — | — | — | — |
| annual_total_including_output_consumer | 2018 | 0 | 1 | 229391.049 | 229391.049 | 229391.049 | 229391.049 | 99.60 | 0 | — | — | — | — |
| best_model_restore | 2018 | 0 | 1 | 3.993 | 3.993 | 3.993 | 3.993 | 0.00 | 0 | — | — | — | — |
| best_model_snapshot | 2018 | 1 | 1 | 1.012 | 1.012 | 1.012 | 1.012 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_epoch_end | 2018 | 1 | 1 | 20.643 | 20.643 | 20.643 | 20.643 | 0.01 | 0 | — | — | — | — |
| checkpoint_save_in_loop | 2018 | 1 | 23 | 538.575 | 23.416 | 18.367 | 58.125 | 0.23 | 0 | — | — | — | — |
| industry_prior_init | 2018 | 0 | 1 | 0.001 | 0.001 | 0.001 | 0.001 | 0.00 | 0 | — | — | — | — |
| prediction_compute_day | 2018 | 0 | 243 | 18469.701 | 76.007 | 72.102 | 103.584 | 8.02 | 0 | — | — | — | — |
| prepared_year_init | 2018 | 0 | 1 | 0.027 | 0.027 | 0.027 | 0.027 | 0.00 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 230311.737 | 230311.737 | 230311.737 | 230311.737 | 100.00 | 0 | — | — | — | — |
| seed_prediction_materialize | 2018 | 0 | 1 | 902.311 | 902.311 | 902.311 | 902.311 | 0.39 | 0 | — | — | — | — |
| seed_workflow_wall | 0 | 0 | 1 | 230302.976 | 230302.976 | 230302.976 | 230302.976 | 100.00 | 0 | — | — | — | — |
| validation_prediction | 2018 | 1 | 1 | 12917.672 | 12917.672 | 12917.672 | 12917.672 | 5.61 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training_loop | 2018 | 1 | 1 | 190322.781 | 190322.781 | 190322.781 | 190322.781 | 82.64 | 0 | — | — | — | — |

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FactorPredictor | 2018 | 1 | 360 | 218.088 | 0.606 | 0.438 | 1.749 | — | 360 | 75.627 | 0.210 | 0.156 | 0.413 |
| GRU | 2018 | 1 | 360 | 3153.332 | 8.759 | 0.698 | 2.126 | — | 360 | 4827.377 | 13.409 | 3.354 | 6.157 |
| IFGSM | 2018 | 1 | 120 | 1158.238 | 9.652 | 7.982 | 18.233 | — | 120 | 1434.017 | 11.950 | 10.713 | 19.504 |
| TGC | 2018 | 1 | 360 | 639.616 | 1.777 | 0.434 | 1.867 | — | 360 | 735.967 | 2.044 | 1.137 | 1.597 |
| adversarial_forward_loss | 2018 | 1 | 120 | 883.347 | 7.361 | 6.874 | 9.835 | — | 120 | 639.422 | 5.329 | 5.059 | 8.250 |
| backward | 2018 | 1 | 120 | 1689.473 | 14.079 | 12.805 | 23.240 | — | 120 | 2227.983 | 18.567 | 18.254 | 27.773 |
| clean_forward | 2018 | 1 | 120 | 3640.099 | 30.334 | 2.797 | 8.114 | — | 120 | 4466.616 | 37.222 | 5.472 | 12.726 |
| clean_loss | 2018 | 1 | 120 | 976.005 | 8.133 | 3.103 | 8.826 | — | 120 | 168.099 | 1.401 | 1.021 | 3.025 |
| eligibility | 2018 | 1 | 120 | 8.008 | 0.067 | 0.056 | 0.137 | — | 0 | — | — | — | — |
| finite_check | 2018 | 1 | 120 | 37.811 | 0.315 | 0.248 | 0.775 | — | 120 | 47.414 | 0.395 | 0.306 | 0.998 |
| host_to_device | 2018 | 1 | 120 | 65.807 | 0.548 | 0.504 | 0.935 | — | 120 | 68.472 | 0.571 | 0.479 | 1.206 |
| labels_to_device | 2018 | 1 | 120 | 32.442 | 0.270 | 0.199 | 0.768 | — | 120 | 40.423 | 0.337 | 0.237 | 0.963 |
| loss_item | 2018 | 1 | 120 | 385.077 | 3.209 | 2.856 | 6.504 | — | 120 | 28.074 | 0.234 | 0.185 | 0.526 |
| optimizer | 2018 | 1 | 120 | 213.688 | 1.781 | 1.081 | 3.062 | — | 120 | 87.875 | 0.732 | 0.179 | 2.239 |
| progress_metrics | 2018 | 1 | 120 | 9.819 | 0.082 | 0.073 | 0.137 | — | 0 | — | — | — | — |
| sample_labels | 2018 | 1 | 120 | 1624.570 | 13.538 | 11.658 | 25.158 | — | 0 | — | — | — | — |
| sample_window | 2018 | 1 | 120 | 2474.490 | 20.621 | 17.718 | 40.364 | — | 0 | — | — | — | — |
| zero_grad | 2018 | 1 | 120 | 39.714 | 0.331 | 0.266 | 0.679 | — | 0 | — | — | — | — |

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| window_fill_missing | 2018 | 1 | 120 | 872.984 | 7.275 | 5.535 | 16.574 | — | 0 | — | — | — | — |
