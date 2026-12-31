# Performance session: seed-3407

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

Training updates: 2392
Training updates per end-to-end second: 7.759
- PyTorch peak allocated bytes: 781350912

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| annual_cache_release | 2018 | 0 | 1 | 0.016 | 0.016 | 0.016 | 0.016 | 0.00 | 0 | — | — | — | — |
| annual_total_including_output_consumer | 2018 | 0 | 1 | 305844.935 | 305844.935 | 305844.935 | 305844.935 | 99.20 | 0 | — | — | — | — |
| best_model_restore | 2018 | 0 | 1 | 5.413 | 5.413 | 5.413 | 5.413 | 0.00 | 0 | — | — | — | — |
| best_model_snapshot | 2018 | 1 | 1 | 1.518 | 1.518 | 1.518 | 1.518 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_epoch_end | 2018 | 1 | 1 | 50.022 | 50.022 | 50.022 | 50.022 | 0.02 | 0 | — | — | — | — |
| checkpoint_save_in_loop | 2018 | 1 | 23 | 840.190 | 36.530 | 26.615 | 41.212 | 0.27 | 0 | — | — | — | — |
| industry_prior_init | 2018 | 0 | 1 | 0.004 | 0.004 | 0.004 | 0.004 | 0.00 | 0 | — | — | — | — |
| prediction_compute_day | 2018 | 0 | 243 | 19762.592 | 81.328 | 71.708 | 113.901 | 6.41 | 0 | — | — | — | — |
| prepared_year_init | 2018 | 0 | 1 | 0.039 | 0.039 | 0.039 | 0.039 | 0.00 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 308296.184 | 308296.184 | 308296.184 | 308296.184 | 100.00 | 0 | — | — | — | — |
| seed_prediction_materialize | 2018 | 0 | 1 | 2401.353 | 2401.353 | 2401.353 | 2401.353 | 0.78 | 0 | — | — | — | — |
| seed_workflow_wall | 0 | 0 | 1 | 308275.740 | 308275.740 | 308275.740 | 308275.740 | 99.99 | 0 | — | — | — | — |
| validation_prediction | 2018 | 1 | 1 | 13022.147 | 13022.147 | 13022.147 | 13022.147 | 4.22 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training_loop | 2018 | 1 | 1 | 254533.344 | 254533.344 | 254533.344 | 254533.344 | 82.56 | 0 | — | — | — | — |

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FactorPredictor | 2018 | 1 | 600 | 709.395 | 1.182 | 0.876 | 2.286 | — | 600 | 306.826 | 0.511 | 0.172 | 2.160 |
| GRU | 2018 | 1 | 600 | 8210.363 | 13.684 | 1.399 | 2.805 | — | 600 | 9684.023 | 16.140 | 3.369 | 5.841 |
| IFGSM | 2018 | 1 | 120 | 4765.624 | 39.714 | 36.031 | 52.499 | — | 120 | 4946.186 | 41.218 | 37.445 | 52.995 |
| TGC | 2018 | 1 | 600 | 1773.755 | 2.956 | 0.859 | 2.555 | — | 600 | 1714.864 | 2.858 | 1.014 | 1.616 |
| adversarial_forward_loss | 2018 | 1 | 120 | 853.411 | 7.112 | 6.755 | 9.412 | — | 120 | 724.546 | 6.038 | 5.786 | 8.968 |
| backward | 2018 | 1 | 120 | 2312.245 | 19.269 | 17.986 | 27.675 | — | 120 | 2635.995 | 21.967 | 20.583 | 31.969 |
| clean_forward | 2018 | 1 | 120 | 9116.058 | 75.967 | 5.057 | 14.437 | — | 120 | 9269.225 | 77.244 | 6.142 | 15.802 |
| clean_loss | 2018 | 1 | 120 | 438.514 | 3.654 | 2.990 | 9.883 | — | 120 | 319.815 | 2.665 | 2.344 | 4.686 |
| eligibility | 2018 | 1 | 120 | 9.044 | 0.075 | 0.064 | 0.181 | — | 0 | — | — | — | — |
| finite_check | 2018 | 1 | 120 | 67.006 | 0.558 | 0.445 | 1.042 | — | 120 | 84.628 | 0.705 | 0.575 | 1.312 |
| host_to_device | 2018 | 1 | 120 | 88.052 | 0.734 | 0.655 | 1.172 | — | 120 | 95.522 | 0.796 | 0.714 | 1.443 |
| labels_to_device | 2018 | 1 | 120 | 57.158 | 0.476 | 0.398 | 0.991 | — | 120 | 72.695 | 0.606 | 0.480 | 1.209 |
| loss_item | 2018 | 1 | 120 | 120.576 | 1.005 | 0.313 | 3.248 | — | 120 | 41.215 | 0.343 | 0.302 | 0.632 |
| optimizer | 2018 | 1 | 120 | 296.979 | 2.475 | 2.091 | 3.493 | — | 120 | 138.683 | 1.156 | 0.528 | 3.276 |
| progress_metrics | 2018 | 1 | 120 | 14.193 | 0.118 | 0.105 | 0.195 | — | 0 | — | — | — | — |
| sample_labels | 2018 | 1 | 120 | 2652.924 | 22.108 | 22.440 | 31.421 | — | 0 | — | — | — | — |
| sample_window | 2018 | 1 | 120 | 3.673 | 0.031 | 0.028 | 0.047 | — | 0 | — | — | — | — |
| zero_grad | 2018 | 1 | 120 | 55.977 | 0.466 | 0.423 | 0.770 | — | 0 | — | — | — | — |

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
