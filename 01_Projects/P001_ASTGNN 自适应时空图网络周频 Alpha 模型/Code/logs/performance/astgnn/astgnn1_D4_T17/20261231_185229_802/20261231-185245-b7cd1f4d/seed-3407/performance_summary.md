# Performance session: seed-3407

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

Training updates: 2392
Training updates per end-to-end second: 10.601
- PyTorch peak allocated bytes: 781350912

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| annual_cache_release | 2018 | 0 | 1 | 0.005 | 0.005 | 0.005 | 0.005 | 0.00 | 0 | — | — | — | — |
| annual_total_including_output_consumer | 2018 | 0 | 1 | 225106.899 | 225106.899 | 225106.899 | 225106.899 | 99.76 | 0 | — | — | — | — |
| best_model_restore | 2018 | 0 | 1 | 1.773 | 1.773 | 1.773 | 1.773 | 0.00 | 0 | — | — | — | — |
| best_model_snapshot | 2018 | 1 | 1 | 1.119 | 1.119 | 1.119 | 1.119 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_epoch_end | 2018 | 1 | 1 | 21.141 | 21.141 | 21.141 | 21.141 | 0.01 | 0 | — | — | — | — |
| checkpoint_save_in_loop | 2018 | 1 | 23 | 344.545 | 14.980 | 15.173 | 22.330 | 0.15 | 0 | — | — | — | — |
| factor_extraction | 2018 | 0 | 2 | 13099.392 | 6549.696 | 6444.505 | 6654.886 | 5.81 | 0 | — | — | — | — |
| industry_prior_init | 2018 | 0 | 1 | 0.002 | 0.002 | 0.002 | 0.002 | 0.00 | 0 | — | — | — | — |
| lightgbm_fit_validation | 2018 | 0 | 1 | 5517.090 | 5517.090 | 5517.090 | 5517.090 | 2.44 | 0 | — | — | — | — |
| lightgbm_predict_day | 2018 | 0 | 243 | 437.987 | 1.802 | 1.482 | 3.544 | 0.19 | 0 | — | — | — | — |
| prediction_compute_day | 2018 | 0 | 243 | 7314.903 | 30.102 | 23.956 | 47.681 | 3.24 | 0 | — | — | — | — |
| prepared_year_init | 2018 | 0 | 1 | 0.022 | 0.022 | 0.022 | 0.022 | 0.00 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 225648.361 | 225648.361 | 225648.361 | 225648.361 | 100.00 | 0 | — | — | — | — |
| seed_prediction_materialize | 2018 | 0 | 1 | 523.018 | 523.018 | 523.018 | 523.018 | 0.23 | 0 | — | — | — | — |
| seed_workflow_wall | 0 | 0 | 1 | 225638.380 | 225638.380 | 225638.380 | 225638.380 | 100.00 | 0 | — | — | — | — |
| validation_prediction | 2018 | 1 | 1 | 5155.218 | 5155.218 | 5155.218 | 5155.218 | 2.28 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training_loop | 2018 | 1 | 1 | 185484.154 | 185484.154 | 185484.154 | 185484.154 | 82.20 | 0 | — | — | — | — |

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FactorPredictor | 2018 | 1 | 600 | 328.913 | 0.548 | 0.451 | 1.197 | — | 600 | 115.386 | 0.192 | 0.124 | 0.276 |
| GRU | 2018 | 1 | 600 | 8050.815 | 13.418 | 0.773 | 1.661 | — | 600 | 9639.973 | 16.067 | 3.005 | 4.640 |
| IFGSM | 2018 | 1 | 120 | 3532.008 | 29.433 | 27.097 | 37.841 | — | 120 | 3755.507 | 31.296 | 29.066 | 40.281 |
| TGC | 2018 | 1 | 600 | 1620.584 | 2.701 | 0.479 | 1.254 | — | 600 | 1853.702 | 3.090 | 0.993 | 1.551 |
| adversarial_forward_loss | 2018 | 1 | 120 | 773.315 | 6.444 | 6.375 | 8.835 | — | 120 | 577.348 | 4.811 | 4.603 | 6.342 |
| backward | 2018 | 1 | 120 | 1462.133 | 12.184 | 11.352 | 17.271 | — | 120 | 1977.229 | 16.477 | 16.529 | 23.280 |
| clean_forward | 2018 | 1 | 120 | 9197.586 | 76.647 | 2.691 | 9.280 | — | 120 | 9554.124 | 79.618 | 5.018 | 15.402 |
| clean_loss | 2018 | 1 | 120 | 515.291 | 4.294 | 2.990 | 12.218 | — | 120 | 177.391 | 1.478 | 1.209 | 2.599 |
| eligibility | 2018 | 1 | 120 | 4.818 | 0.040 | 0.037 | 0.080 | — | 0 | — | — | — | — |
| finite_check | 2018 | 1 | 120 | 47.070 | 0.392 | 0.271 | 0.635 | — | 120 | 54.581 | 0.455 | 0.326 | 0.775 |
| host_to_device | 2018 | 1 | 120 | 60.021 | 0.500 | 0.450 | 0.751 | — | 120 | 57.745 | 0.481 | 0.429 | 0.808 |
| labels_to_device | 2018 | 1 | 120 | 27.917 | 0.233 | 0.219 | 0.438 | — | 120 | 34.629 | 0.289 | 0.269 | 0.544 |
| loss_item | 2018 | 1 | 120 | 369.779 | 3.081 | 2.912 | 6.302 | — | 120 | 20.516 | 0.171 | 0.138 | 0.356 |
| optimizer | 2018 | 1 | 120 | 161.675 | 1.347 | 1.118 | 2.136 | — | 120 | 44.952 | 0.375 | 0.185 | 0.261 |
| progress_metrics | 2018 | 1 | 120 | 8.787 | 0.073 | 0.070 | 0.112 | — | 0 | — | — | — | — |
| sample_labels | 2018 | 1 | 120 | 1680.310 | 14.003 | 11.475 | 22.078 | — | 0 | — | — | — | — |
| sample_window | 2018 | 1 | 120 | 5.184 | 0.043 | 0.018 | 0.030 | — | 0 | — | — | — | — |
| zero_grad | 2018 | 1 | 120 | 37.634 | 0.314 | 0.278 | 0.427 | — | 0 | — | — | — | — |

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
