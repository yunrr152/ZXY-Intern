# Performance session: seed-3407

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

Training updates: 2392
Training updates per end-to-end second: 4.606
- PyTorch peak allocated bytes: 798139904

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| annual_cache_release | 2018 | 0 | 1 | 0.009 | 0.009 | 0.009 | 0.009 | 0.00 | 0 | — | — | — | — |
| annual_total_including_output_consumer | 2018 | 0 | 1 | 516359.974 | 516359.974 | 516359.974 | 516359.974 | 99.43 | 0 | — | — | — | — |
| best_model_restore | 2018 | 0 | 1 | 3.434 | 3.434 | 3.434 | 3.434 | 0.00 | 0 | — | — | — | — |
| best_model_snapshot | 2018 | 1 | 1 | 3.901 | 3.901 | 3.901 | 3.901 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_epoch_end | 2018 | 1 | 1 | 46.200 | 46.200 | 46.200 | 46.200 | 0.01 | 0 | — | — | — | — |
| checkpoint_save_in_loop | 2018 | 1 | 23 | 904.664 | 39.333 | 35.667 | 51.466 | 0.17 | 0 | — | — | — | — |
| industry_prior_init | 2018 | 0 | 1 | 0.007 | 0.007 | 0.007 | 0.007 | 0.00 | 0 | — | — | — | — |
| prediction_compute_day | 2018 | 0 | 243 | 33604.581 | 138.290 | 125.762 | 199.608 | 6.47 | 0 | — | — | — | — |
| prepared_year_init | 2018 | 0 | 1 | 0.038 | 0.038 | 0.038 | 0.038 | 0.00 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 519332.996 | 519332.996 | 519332.996 | 519332.996 | 100.00 | 0 | — | — | — | — |
| seed_prediction_materialize | 2018 | 0 | 1 | 2894.556 | 2894.556 | 2894.556 | 2894.556 | 0.56 | 0 | — | — | — | — |
| seed_workflow_wall | 0 | 0 | 1 | 519301.048 | 519301.048 | 519301.048 | 519301.048 | 99.99 | 0 | — | — | — | — |
| validation_prediction | 2018 | 1 | 1 | 25438.194 | 25438.194 | 25438.194 | 25438.194 | 4.90 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training_loop | 2018 | 1 | 1 | 435406.710 | 435406.710 | 435406.710 | 435406.710 | 83.84 | 0 | — | — | — | — |

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FactorPredictor | 2018 | 1 | 600 | 797.499 | 1.329 | 1.203 | 2.594 | — | 600 | 201.192 | 0.335 | 0.171 | 1.118 |
| GRU | 2018 | 1 | 600 | 7745.958 | 12.910 | 1.693 | 3.008 | — | 600 | 10571.507 | 17.619 | 4.891 | 7.280 |
| IFGSM | 2018 | 1 | 120 | 7067.240 | 58.894 | 56.118 | 74.055 | — | 120 | 7291.660 | 60.764 | 57.524 | 75.812 |
| TGC | 2018 | 1 | 600 | 2034.734 | 3.391 | 1.215 | 2.676 | — | 600 | 2083.468 | 3.472 | 1.447 | 2.115 |
| adversarial_forward_loss | 2018 | 1 | 120 | 1266.024 | 10.550 | 9.838 | 12.761 | — | 120 | 1106.341 | 9.220 | 8.386 | 11.241 |
| backward | 2018 | 1 | 120 | 3200.103 | 26.668 | 25.271 | 37.757 | — | 120 | 3683.763 | 30.698 | 29.210 | 43.651 |
| clean_forward | 2018 | 1 | 120 | 8699.530 | 72.496 | 6.025 | 14.472 | — | 120 | 9676.453 | 80.637 | 8.143 | 21.246 |
| clean_loss | 2018 | 1 | 120 | 1545.419 | 12.878 | 5.242 | 19.040 | — | 120 | 614.339 | 5.119 | 4.338 | 7.556 |
| eligibility | 2018 | 1 | 120 | 54.850 | 0.457 | 0.288 | 0.529 | — | 0 | — | — | — | — |
| finite_check | 2018 | 1 | 120 | 84.108 | 0.701 | 0.626 | 1.328 | — | 120 | 106.519 | 0.888 | 0.809 | 1.630 |
| host_to_device | 2018 | 1 | 120 | 98.626 | 0.822 | 0.786 | 1.241 | — | 120 | 112.967 | 0.941 | 0.873 | 1.538 |
| labels_to_device | 2018 | 1 | 120 | 81.558 | 0.680 | 0.671 | 0.998 | — | 120 | 99.605 | 0.830 | 0.813 | 1.249 |
| loss_item | 2018 | 1 | 120 | 230.735 | 1.923 | 1.046 | 5.941 | — | 120 | 68.469 | 0.571 | 0.385 | 0.647 |
| optimizer | 2018 | 1 | 120 | 372.783 | 3.107 | 2.700 | 4.174 | — | 120 | 149.783 | 1.248 | 0.285 | 2.881 |
| progress_metrics | 2018 | 1 | 120 | 15.666 | 0.131 | 0.126 | 0.192 | — | 0 | — | — | — | — |
| sample_labels | 2018 | 1 | 120 | 2824.337 | 23.536 | 23.788 | 35.943 | — | 0 | — | — | — | — |
| sample_window | 2018 | 1 | 120 | 3986.128 | 33.218 | 32.186 | 45.685 | — | 0 | — | — | — | — |
| zero_grad | 2018 | 1 | 120 | 69.886 | 0.582 | 0.557 | 0.939 | — | 0 | — | — | — | — |

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| window_fill_missing | 2018 | 1 | 120 | 1785.771 | 14.881 | 14.952 | 22.566 | — | 0 | — | — | — | — |
