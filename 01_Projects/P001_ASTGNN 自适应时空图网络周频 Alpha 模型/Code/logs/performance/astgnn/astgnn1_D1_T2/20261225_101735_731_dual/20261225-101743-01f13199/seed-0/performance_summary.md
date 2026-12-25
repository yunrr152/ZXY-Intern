# Performance session: seed-0

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

Training updates: 2392
Training updates per end-to-end second: 2.680
- PyTorch peak allocated bytes: 798148096

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| annual_cache_release | 2018 | 0 | 1 | 0.087 | 0.087 | 0.087 | 0.087 | 0.00 | 0 | — | — | — | — |
| annual_total_including_output_consumer | 2018 | 0 | 1 | 889847.387 | 889847.387 | 889847.387 | 889847.387 | 99.70 | 0 | — | — | — | — |
| best_model_restore | 2018 | 0 | 1 | 6.929 | 6.929 | 6.929 | 6.929 | 0.00 | 0 | — | — | — | — |
| best_model_snapshot | 2018 | 1 | 1 | 2.150 | 2.150 | 2.150 | 2.150 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_epoch_end | 2018 | 1 | 1 | 18.166 | 18.166 | 18.166 | 18.166 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_in_loop | 2018 | 1 | 23 | 1382.461 | 60.107 | 19.970 | 273.608 | 0.15 | 0 | — | — | — | — |
| industry_prior_init | 2018 | 0 | 1 | 0.001 | 0.001 | 0.001 | 0.001 | 0.00 | 0 | — | — | — | — |
| prediction_compute_day | 2018 | 0 | 243 | 44163.582 | 181.743 | 53.901 | 841.458 | 4.95 | 0 | — | — | — | — |
| prepared_year_init | 2018 | 0 | 1 | 0.014 | 0.014 | 0.014 | 0.014 | 0.00 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 892558.971 | 892558.971 | 892558.971 | 892558.971 | 100.00 | 0 | — | — | — | — |
| seed_prediction_materialize | 2018 | 0 | 1 | 2307.040 | 2307.040 | 2307.040 | 2307.040 | 0.26 | 0 | — | — | — | — |
| seed_workflow_wall | 0 | 0 | 1 | 892174.143 | 892174.143 | 892174.143 | 892174.143 | 99.96 | 0 | — | — | — | — |
| validation_prediction | 2018 | 1 | 1 | 19008.676 | 19008.676 | 19008.676 | 19008.676 | 2.13 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training_loop | 2018 | 1 | 1 | 820383.332 | 820383.332 | 820383.332 | 820383.332 | 91.91 | 0 | — | — | — | — |

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FactorPredictor | 2018 | 1 | 600 | 579.708 | 0.966 | 0.534 | 1.877 | — | 600 | 330.406 | 0.551 | 0.164 | 0.910 |
| GRU | 2018 | 1 | 600 | 845.558 | 1.409 | 0.754 | 2.333 | — | 600 | 8434.902 | 14.058 | 4.691 | 18.774 |
| IFGSM | 2018 | 1 | 120 | 8833.102 | 73.609 | 44.462 | 125.435 | — | 120 | 9306.533 | 77.554 | 46.998 | 135.512 |
| TGC | 2018 | 1 | 600 | 1021.217 | 1.702 | 0.546 | 1.797 | — | 600 | 1530.109 | 2.550 | 1.382 | 5.271 |
| adversarial_forward_loss | 2018 | 1 | 120 | 5977.276 | 49.811 | 9.709 | 47.601 | — | 120 | 5538.812 | 46.157 | 7.502 | 32.959 |
| backward | 2018 | 1 | 120 | 2537.147 | 21.143 | 17.420 | 53.165 | — | 120 | 8746.363 | 72.886 | 24.032 | 81.435 |
| clean_forward | 2018 | 1 | 120 | 1214.852 | 10.124 | 3.014 | 13.128 | — | 120 | 2152.548 | 17.938 | 7.178 | 54.927 |
| clean_loss | 2018 | 1 | 120 | 1394.962 | 11.625 | 4.586 | 32.600 | — | 120 | 472.882 | 3.941 | 1.519 | 4.646 |
| eligibility | 2018 | 1 | 120 | 8.241 | 0.069 | 0.054 | 0.139 | — | 0 | — | — | — | — |
| finite_check | 2018 | 1 | 120 | 95.078 | 0.792 | 0.400 | 1.058 | — | 120 | 96.434 | 0.804 | 0.377 | 1.060 |
| host_to_device | 2018 | 1 | 120 | 9514.227 | 79.285 | 0.472 | 1.490 | — | 120 | 70.841 | 0.590 | 0.488 | 1.146 |
| labels_to_device | 2018 | 1 | 120 | 157.540 | 1.313 | 0.340 | 1.837 | — | 120 | 180.232 | 1.502 | 0.443 | 2.501 |
| loss_item | 2018 | 1 | 120 | 6047.747 | 50.398 | 5.912 | 29.917 | — | 120 | 32.615 | 0.272 | 0.208 | 0.595 |
| optimizer | 2018 | 1 | 120 | 283.789 | 2.365 | 1.197 | 3.286 | — | 120 | 150.834 | 1.257 | 0.248 | 1.823 |
| progress_metrics | 2018 | 1 | 120 | 9.808 | 0.082 | 0.072 | 0.150 | — | 0 | — | — | — | — |
| sample_labels | 2018 | 1 | 120 | 1903.945 | 15.866 | 10.967 | 36.860 | — | 0 | — | — | — | — |
| sample_window | 2018 | 1 | 120 | 3015.806 | 25.132 | 16.013 | 68.238 | — | 0 | — | — | — | — |
| zero_grad | 2018 | 1 | 120 | 43.743 | 0.365 | 0.303 | 0.845 | — | 0 | — | — | — | — |

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| window_fill_missing | 2018 | 1 | 120 | 1309.034 | 10.909 | 6.168 | 25.062 | — | 0 | — | — | — | — |
