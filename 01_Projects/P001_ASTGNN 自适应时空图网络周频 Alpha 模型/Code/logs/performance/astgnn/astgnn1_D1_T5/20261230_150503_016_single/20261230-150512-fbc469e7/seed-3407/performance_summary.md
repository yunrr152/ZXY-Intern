# Performance session: seed-3407

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

Training updates: 2392
Training updates per end-to-end second: 4.807
- PyTorch peak allocated bytes: 798148096

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| annual_cache_release | 2018 | 0 | 1 | 0.019 | 0.019 | 0.019 | 0.019 | 0.00 | 0 | — | — | — | — |
| annual_total_including_output_consumer | 2018 | 0 | 1 | 494575.123 | 494575.123 | 494575.123 | 494575.123 | 99.39 | 0 | — | — | — | — |
| best_model_restore | 2018 | 0 | 1 | 6.712 | 6.712 | 6.712 | 6.712 | 0.00 | 0 | — | — | — | — |
| best_model_snapshot | 2018 | 1 | 1 | 1.772 | 1.772 | 1.772 | 1.772 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_epoch_end | 2018 | 1 | 1 | 54.779 | 54.779 | 54.779 | 54.779 | 0.01 | 0 | — | — | — | — |
| checkpoint_save_in_loop | 2018 | 1 | 23 | 674.687 | 29.334 | 30.967 | 44.790 | 0.14 | 0 | — | — | — | — |
| industry_prior_init | 2018 | 0 | 1 | 0.001 | 0.001 | 0.001 | 0.001 | 0.00 | 0 | — | — | — | — |
| prediction_compute_day | 2018 | 0 | 243 | 42531.155 | 175.025 | 156.848 | 285.653 | 8.55 | 0 | — | — | — | — |
| prepared_year_init | 2018 | 0 | 1 | 0.073 | 0.073 | 0.073 | 0.073 | 0.00 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 497624.846 | 497624.846 | 497624.846 | 497624.846 | 100.00 | 0 | — | — | — | — |
| seed_prediction_materialize | 2018 | 0 | 1 | 2992.584 | 2992.584 | 2992.584 | 2992.584 | 0.60 | 0 | — | — | — | — |
| seed_workflow_wall | 0 | 0 | 1 | 497607.089 | 497607.089 | 497607.089 | 497607.089 | 100.00 | 0 | — | — | — | — |
| validation_prediction | 2018 | 1 | 1 | 29465.322 | 29465.322 | 29465.322 | 29465.322 | 5.92 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training_loop | 2018 | 1 | 1 | 409208.976 | 409208.976 | 409208.976 | 409208.976 | 82.23 | 0 | — | — | — | — |

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FactorPredictor | 2018 | 1 | 840 | 913.336 | 1.087 | 0.889 | 2.457 | — | 840 | 315.878 | 0.376 | 0.171 | 1.737 |
| GRU | 2018 | 1 | 840 | 8383.175 | 9.980 | 1.492 | 2.672 | — | 840 | 11322.690 | 13.479 | 3.812 | 5.767 |
| IFGSM | 2018 | 1 | 120 | 8102.656 | 67.522 | 72.224 | 94.868 | — | 120 | 8277.685 | 68.981 | 73.532 | 95.999 |
| TGC | 2018 | 1 | 840 | 2026.125 | 2.412 | 0.921 | 2.377 | — | 840 | 2020.801 | 2.406 | 1.159 | 1.712 |
| adversarial_forward_loss | 2018 | 1 | 120 | 884.312 | 7.369 | 7.580 | 10.423 | — | 120 | 762.107 | 6.351 | 6.593 | 9.140 |
| backward | 2018 | 1 | 120 | 2454.690 | 20.456 | 20.337 | 34.591 | — | 120 | 2816.914 | 23.474 | 23.583 | 38.428 |
| clean_forward | 2018 | 1 | 120 | 8956.430 | 74.637 | 5.865 | 12.952 | — | 120 | 9960.921 | 83.008 | 6.717 | 19.546 |
| clean_loss | 2018 | 1 | 120 | 1333.505 | 11.113 | 3.211 | 12.276 | — | 120 | 363.749 | 3.031 | 2.649 | 5.118 |
| eligibility | 2018 | 1 | 120 | 11.337 | 0.094 | 0.093 | 0.143 | — | 0 | — | — | — | — |
| finite_check | 2018 | 1 | 120 | 62.902 | 0.524 | 0.428 | 1.061 | — | 120 | 80.003 | 0.667 | 0.538 | 1.385 |
| host_to_device | 2018 | 1 | 120 | 87.046 | 0.725 | 0.719 | 1.284 | — | 120 | 93.045 | 0.775 | 0.758 | 1.391 |
| labels_to_device | 2018 | 1 | 120 | 57.245 | 0.477 | 0.441 | 0.946 | — | 120 | 72.706 | 0.606 | 0.534 | 1.276 |
| loss_item | 2018 | 1 | 120 | 160.604 | 1.338 | 0.634 | 4.560 | — | 120 | 41.712 | 0.348 | 0.313 | 0.774 |
| optimizer | 2018 | 1 | 120 | 278.168 | 2.318 | 2.286 | 4.182 | — | 120 | 105.879 | 0.882 | 0.251 | 2.932 |
| progress_metrics | 2018 | 1 | 120 | 14.438 | 0.120 | 0.117 | 0.196 | — | 0 | — | — | — | — |
| sample_labels | 2018 | 1 | 120 | 2946.162 | 24.551 | 25.769 | 41.359 | — | 0 | — | — | — | — |
| sample_window | 2018 | 1 | 120 | 3543.318 | 29.528 | 31.402 | 45.120 | — | 0 | — | — | — | — |
| zero_grad | 2018 | 1 | 120 | 59.882 | 0.499 | 0.479 | 0.846 | — | 0 | — | — | — | — |

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| window_fill_missing | 2018 | 1 | 120 | 1490.606 | 12.422 | 12.931 | 21.275 | — | 0 | — | — | — | — |
