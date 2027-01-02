# Performance session: seed-3407

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

Training updates: 2392
Training updates per end-to-end second: 11.900
- PyTorch peak allocated bytes: 781350912

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| annual_cache_release | 2018 | 0 | 1 | 0.430 | 0.430 | 0.430 | 0.430 | 0.00 | 0 | — | — | — | — |
| annual_total_including_output_consumer | 2018 | 0 | 1 | 198711.749 | 198711.749 | 198711.749 | 198711.749 | 98.86 | 0 | — | — | — | — |
| best_model_restore | 2018 | 0 | 1 | 4.000 | 4.000 | 4.000 | 4.000 | 0.00 | 0 | — | — | — | — |
| best_model_snapshot | 2018 | 1 | 1 | 1.197 | 1.197 | 1.197 | 1.197 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_epoch_end | 2018 | 1 | 1 | 20.084 | 20.084 | 20.084 | 20.084 | 0.01 | 0 | — | — | — | — |
| checkpoint_save_in_loop | 2018 | 1 | 23 | 347.175 | 15.095 | 12.137 | 31.233 | 0.17 | 0 | — | — | — | — |
| industry_prior_init | 2018 | 0 | 1 | 0.001 | 0.001 | 0.001 | 0.001 | 0.00 | 0 | — | — | — | — |
| prediction_compute_day | 2018 | 0 | 243 | 9518.808 | 39.172 | 30.261 | 75.881 | 4.74 | 0 | — | — | — | — |
| prepared_year_init | 2018 | 0 | 1 | 0.014 | 0.014 | 0.014 | 0.014 | 0.00 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 201006.993 | 201006.993 | 201006.993 | 201006.993 | 100.00 | 0 | — | — | — | — |
| seed_prediction_materialize | 2018 | 0 | 1 | 2247.156 | 2247.156 | 2247.156 | 2247.156 | 1.12 | 0 | — | — | — | — |
| seed_workflow_wall | 0 | 0 | 1 | 200992.820 | 200992.820 | 200992.820 | 200992.820 | 99.99 | 0 | — | — | — | — |
| validation_prediction | 2018 | 1 | 1 | 6991.146 | 6991.146 | 6991.146 | 6991.146 | 3.48 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training_loop | 2018 | 1 | 1 | 174894.707 | 174894.707 | 174894.707 | 174894.707 | 87.01 | 0 | — | — | — | — |

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FactorPredictor | 2018 | 1 | 600 | 301.753 | 0.503 | 0.377 | 1.384 | — | 600 | 134.810 | 0.225 | 0.126 | 0.568 |
| GRU | 2018 | 1 | 600 | 2455.710 | 4.093 | 0.653 | 1.937 | — | 600 | 3929.798 | 6.550 | 3.139 | 4.481 |
| IFGSM | 2018 | 1 | 120 | 3176.921 | 26.474 | 27.461 | 37.118 | — | 120 | 3408.110 | 28.401 | 29.699 | 39.315 |
| TGC | 2018 | 1 | 600 | 556.732 | 0.928 | 0.376 | 1.434 | — | 600 | 833.235 | 1.389 | 0.989 | 1.528 |
| adversarial_forward_loss | 2018 | 1 | 120 | 841.886 | 7.016 | 6.680 | 10.021 | — | 120 | 635.348 | 5.295 | 4.851 | 7.365 |
| backward | 2018 | 1 | 120 | 1421.822 | 11.849 | 11.779 | 16.056 | — | 120 | 1979.512 | 16.496 | 16.786 | 22.520 |
| clean_forward | 2018 | 1 | 120 | 2592.859 | 21.607 | 2.660 | 7.406 | — | 120 | 2887.898 | 24.066 | 5.121 | 12.739 |
| clean_loss | 2018 | 1 | 120 | 428.308 | 3.569 | 2.971 | 10.381 | — | 120 | 148.436 | 1.237 | 1.109 | 2.433 |
| eligibility | 2018 | 1 | 120 | 4.349 | 0.036 | 0.027 | 0.069 | — | 0 | — | — | — | — |
| finite_check | 2018 | 1 | 120 | 34.246 | 0.285 | 0.212 | 0.684 | — | 120 | 42.222 | 0.352 | 0.255 | 0.879 |
| host_to_device | 2018 | 1 | 120 | 57.537 | 0.479 | 0.463 | 0.727 | — | 120 | 61.046 | 0.509 | 0.482 | 0.841 |
| labels_to_device | 2018 | 1 | 120 | 27.066 | 0.226 | 0.185 | 0.519 | — | 120 | 34.114 | 0.284 | 0.231 | 0.663 |
| loss_item | 2018 | 1 | 120 | 436.308 | 3.636 | 3.287 | 6.766 | — | 120 | 22.341 | 0.186 | 0.137 | 0.414 |
| optimizer | 2018 | 1 | 120 | 146.185 | 1.218 | 0.981 | 3.093 | — | 120 | 48.844 | 0.407 | 0.170 | 2.077 |
| progress_metrics | 2018 | 1 | 120 | 8.089 | 0.067 | 0.062 | 0.112 | — | 0 | — | — | — | — |
| sample_labels | 2018 | 1 | 120 | 1467.405 | 12.228 | 10.903 | 20.418 | — | 0 | — | — | — | — |
| sample_window | 2018 | 1 | 120 | 1.933 | 0.016 | 0.013 | 0.033 | — | 0 | — | — | — | — |
| zero_grad | 2018 | 1 | 120 | 33.167 | 0.276 | 0.238 | 0.522 | — | 0 | — | — | — | — |

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
