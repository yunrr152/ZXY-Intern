# Performance session: seed-3407

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

Training updates: 2392
Training updates per end-to-end second: 7.328
- PyTorch peak allocated bytes: 798148096

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| annual_cache_release | 2018 | 0 | 1 | 0.019 | 0.019 | 0.019 | 0.019 | 0.00 | 0 | — | — | — | — |
| annual_total_including_output_consumer | 2018 | 0 | 1 | 323652.410 | 323652.410 | 323652.410 | 323652.410 | 99.16 | 0 | — | — | — | — |
| best_model_restore | 2018 | 0 | 1 | 6.279 | 6.279 | 6.279 | 6.279 | 0.00 | 0 | — | — | — | — |
| best_model_snapshot | 2018 | 1 | 1 | 4.803 | 4.803 | 4.803 | 4.803 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_epoch_end | 2018 | 1 | 1 | 46.386 | 46.386 | 46.386 | 46.386 | 0.01 | 0 | — | — | — | — |
| checkpoint_save_in_loop | 2018 | 1 | 23 | 587.125 | 25.527 | 22.406 | 52.439 | 0.18 | 0 | — | — | — | — |
| industry_prior_init | 2018 | 0 | 1 | 0.002 | 0.002 | 0.002 | 0.002 | 0.00 | 0 | — | — | — | — |
| prediction_compute_day | 2018 | 0 | 243 | 25683.754 | 105.694 | 92.109 | 141.814 | 7.87 | 0 | — | — | — | — |
| prepared_year_init | 2018 | 0 | 1 | 0.013 | 0.013 | 0.013 | 0.013 | 0.00 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 326407.591 | 326407.591 | 326407.591 | 326407.591 | 100.00 | 0 | — | — | — | — |
| seed_prediction_materialize | 2018 | 0 | 1 | 2701.582 | 2701.582 | 2701.582 | 2701.582 | 0.83 | 0 | — | — | — | — |
| seed_workflow_wall | 0 | 0 | 1 | 326388.562 | 326388.562 | 326388.562 | 326388.562 | 99.99 | 0 | — | — | — | — |
| validation_prediction | 2018 | 1 | 1 | 19235.996 | 19235.996 | 19235.996 | 19235.996 | 5.89 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training_loop | 2018 | 1 | 1 | 263888.609 | 263888.609 | 263888.609 | 263888.609 | 80.85 | 0 | — | — | — | — |

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FactorPredictor | 2018 | 1 | 600 | 562.594 | 0.938 | 0.636 | 2.493 | — | 600 | 250.825 | 0.418 | 0.153 | 1.855 |
| GRU | 2018 | 1 | 600 | 7099.585 | 11.833 | 1.153 | 2.638 | — | 600 | 9250.064 | 15.417 | 3.328 | 5.959 |
| IFGSM | 2018 | 1 | 120 | 4428.911 | 36.908 | 32.977 | 56.818 | — | 120 | 4657.606 | 38.813 | 35.088 | 58.222 |
| TGC | 2018 | 1 | 600 | 1734.927 | 2.892 | 0.665 | 2.220 | — | 600 | 1833.588 | 3.056 | 1.041 | 1.625 |
| adversarial_forward_loss | 2018 | 1 | 120 | 883.519 | 7.363 | 7.152 | 10.157 | — | 120 | 695.016 | 5.792 | 5.511 | 9.242 |
| backward | 2018 | 1 | 120 | 2005.317 | 16.711 | 13.484 | 29.383 | — | 120 | 2435.199 | 20.293 | 18.145 | 32.276 |
| clean_forward | 2018 | 1 | 120 | 8193.834 | 68.282 | 4.034 | 14.069 | — | 120 | 8998.591 | 74.988 | 5.833 | 16.839 |
| clean_loss | 2018 | 1 | 120 | 1059.978 | 8.833 | 3.005 | 11.739 | — | 120 | 281.953 | 2.350 | 1.760 | 5.219 |
| eligibility | 2018 | 1 | 120 | 26.390 | 0.220 | 0.073 | 0.176 | — | 0 | — | — | — | — |
| finite_check | 2018 | 1 | 120 | 60.685 | 0.506 | 0.379 | 1.048 | — | 120 | 75.528 | 0.629 | 0.470 | 1.339 |
| host_to_device | 2018 | 1 | 120 | 91.958 | 0.766 | 0.686 | 1.550 | — | 120 | 101.594 | 0.847 | 0.720 | 1.702 |
| labels_to_device | 2018 | 1 | 120 | 51.774 | 0.431 | 0.346 | 1.036 | — | 120 | 67.051 | 0.559 | 0.436 | 1.330 |
| loss_item | 2018 | 1 | 120 | 238.847 | 1.990 | 1.698 | 4.828 | — | 120 | 31.629 | 0.264 | 0.216 | 0.623 |
| optimizer | 2018 | 1 | 120 | 236.011 | 1.967 | 1.550 | 3.743 | — | 120 | 82.354 | 0.686 | 0.206 | 2.908 |
| progress_metrics | 2018 | 1 | 120 | 11.842 | 0.099 | 0.094 | 0.178 | — | 0 | — | — | — | — |
| sample_labels | 2018 | 1 | 120 | 2228.626 | 18.572 | 14.620 | 37.096 | — | 0 | — | — | — | — |
| sample_window | 2018 | 1 | 120 | 1439.149 | 11.993 | 11.062 | 21.282 | — | 0 | — | — | — | — |
| zero_grad | 2018 | 1 | 120 | 61.046 | 0.509 | 0.433 | 0.969 | — | 0 | — | — | — | — |

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| window_fill_missing | 2018 | 1 | 120 | 135.224 | 1.127 | 1.089 | 1.787 | — | 0 | — | — | — | — |
