# Performance session: seed-3407

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

Training updates: 2392
Training updates per end-to-end second: 9.825
- PyTorch peak allocated bytes: 781350912

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| annual_cache_release | 2018 | 0 | 1 | 0.012 | 0.012 | 0.012 | 0.012 | 0.00 | 0 | — | — | — | — |
| annual_total_including_output_consumer | 2018 | 0 | 1 | 242543.227 | 242543.227 | 242543.227 | 242543.227 | 99.62 | 0 | — | — | — | — |
| best_model_restore | 2018 | 0 | 1 | 2.046 | 2.046 | 2.046 | 2.046 | 0.00 | 0 | — | — | — | — |
| best_model_snapshot | 2018 | 1 | 1 | 1.103 | 1.103 | 1.103 | 1.103 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_epoch_end | 2018 | 1 | 1 | 18.368 | 18.368 | 18.368 | 18.368 | 0.01 | 0 | — | — | — | — |
| checkpoint_save_in_loop | 2018 | 1 | 23 | 657.991 | 28.608 | 11.923 | 44.836 | 0.27 | 0 | — | — | — | — |
| industry_prior_init | 2018 | 0 | 1 | 0.001 | 0.001 | 0.001 | 0.001 | 0.00 | 0 | — | — | — | — |
| prediction_compute_day | 2018 | 0 | 243 | 13534.164 | 55.696 | 44.582 | 132.658 | 5.56 | 0 | — | — | — | — |
| prepared_year_init | 2018 | 0 | 1 | 0.021 | 0.021 | 0.021 | 0.021 | 0.00 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 243463.826 | 243463.826 | 243463.826 | 243463.826 | 100.00 | 0 | — | — | — | — |
| seed_prediction_materialize | 2018 | 0 | 1 | 901.832 | 901.832 | 901.832 | 901.832 | 0.37 | 0 | — | — | — | — |
| seed_workflow_wall | 0 | 0 | 1 | 243454.691 | 243454.691 | 243454.691 | 243454.691 | 100.00 | 0 | — | — | — | — |
| validation_prediction | 2018 | 1 | 1 | 9836.311 | 9836.311 | 9836.311 | 9836.311 | 4.04 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training_loop | 2018 | 1 | 1 | 211139.345 | 211139.345 | 211139.345 | 211139.345 | 86.72 | 0 | — | — | — | — |

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FactorPredictor | 2018 | 1 | 600 | 272.560 | 0.454 | 0.371 | 0.943 | — | 600 | 106.276 | 0.177 | 0.121 | 0.275 |
| GRU | 2018 | 1 | 600 | 3022.173 | 5.037 | 0.585 | 1.490 | — | 600 | 4824.142 | 8.040 | 3.115 | 6.167 |
| IFGSM | 2018 | 1 | 120 | 3866.602 | 32.222 | 26.991 | 66.834 | — | 120 | 4164.328 | 34.703 | 28.775 | 66.967 |
| TGC | 2018 | 1 | 600 | 904.069 | 1.507 | 0.380 | 1.115 | — | 600 | 1245.459 | 2.076 | 1.007 | 2.107 |
| adversarial_forward_loss | 2018 | 1 | 120 | 897.837 | 7.482 | 6.759 | 13.524 | — | 120 | 621.650 | 5.180 | 4.806 | 8.911 |
| backward | 2018 | 1 | 120 | 1478.795 | 12.323 | 11.726 | 16.859 | — | 120 | 2121.790 | 17.682 | 17.471 | 26.893 |
| clean_forward | 2018 | 1 | 120 | 3535.921 | 29.466 | 2.662 | 7.393 | — | 120 | 3976.084 | 33.134 | 5.249 | 16.456 |
| clean_loss | 2018 | 1 | 120 | 568.523 | 4.738 | 3.223 | 11.488 | — | 120 | 143.339 | 1.194 | 1.057 | 2.154 |
| eligibility | 2018 | 1 | 120 | 4.151 | 0.035 | 0.027 | 0.058 | — | 0 | — | — | — | — |
| finite_check | 2018 | 1 | 120 | 29.237 | 0.244 | 0.200 | 0.465 | — | 120 | 35.548 | 0.296 | 0.241 | 0.615 |
| host_to_device | 2018 | 1 | 120 | 59.515 | 0.496 | 0.475 | 0.742 | — | 120 | 62.575 | 0.521 | 0.495 | 0.780 |
| labels_to_device | 2018 | 1 | 120 | 25.984 | 0.217 | 0.197 | 0.422 | — | 120 | 32.391 | 0.270 | 0.242 | 0.540 |
| loss_item | 2018 | 1 | 120 | 545.115 | 4.543 | 3.640 | 9.404 | — | 120 | 31.329 | 0.261 | 0.142 | 0.349 |
| optimizer | 2018 | 1 | 120 | 122.408 | 1.020 | 0.893 | 1.684 | — | 120 | 31.884 | 0.266 | 0.183 | 0.339 |
| progress_metrics | 2018 | 1 | 120 | 8.102 | 0.068 | 0.060 | 0.114 | — | 0 | — | — | — | — |
| sample_labels | 2018 | 1 | 120 | 1405.621 | 11.714 | 9.423 | 20.307 | — | 0 | — | — | — | — |
| sample_window | 2018 | 1 | 120 | 757.432 | 6.312 | 5.330 | 11.517 | — | 0 | — | — | — | — |
| zero_grad | 2018 | 1 | 120 | 33.830 | 0.282 | 0.257 | 0.468 | — | 0 | — | — | — | — |

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
