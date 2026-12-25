# Performance session: seed-47

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

Training updates: 2392
Training updates per end-to-end second: 2.702
- PyTorch peak allocated bytes: 798148096

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| annual_cache_release | 2018 | 0 | 1 | 0.695 | 0.695 | 0.695 | 0.695 | 0.00 | 0 | — | — | — | — |
| annual_total_including_output_consumer | 2018 | 0 | 1 | 882883.054 | 882883.054 | 882883.054 | 882883.054 | 99.71 | 0 | — | — | — | — |
| best_model_restore | 2018 | 0 | 1 | 6.361 | 6.361 | 6.361 | 6.361 | 0.00 | 0 | — | — | — | — |
| best_model_snapshot | 2018 | 1 | 1 | 0.605 | 0.605 | 0.605 | 0.605 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_epoch_end | 2018 | 1 | 1 | 11.100 | 11.100 | 11.100 | 11.100 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_in_loop | 2018 | 1 | 23 | 1041.489 | 45.282 | 23.377 | 139.877 | 0.12 | 0 | — | — | — | — |
| industry_prior_init | 2018 | 0 | 1 | 0.001 | 0.001 | 0.001 | 0.001 | 0.00 | 0 | — | — | — | — |
| prediction_compute_day | 2018 | 0 | 243 | 48264.308 | 198.619 | 50.283 | 1496.342 | 5.45 | 0 | — | — | — | — |
| prepared_year_init | 2018 | 0 | 1 | 0.014 | 0.014 | 0.014 | 0.014 | 0.00 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 885428.277 | 885428.277 | 885428.277 | 885428.277 | 100.00 | 0 | — | — | — | — |
| seed_prediction_materialize | 2018 | 0 | 1 | 2149.348 | 2149.348 | 2149.348 | 2149.348 | 0.24 | 0 | — | — | — | — |
| seed_workflow_wall | 0 | 0 | 1 | 885071.647 | 885071.647 | 885071.647 | 885071.647 | 99.96 | 0 | — | — | — | — |
| validation_prediction | 2018 | 1 | 1 | 12937.398 | 12937.398 | 12937.398 | 12937.398 | 1.46 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training_loop | 2018 | 1 | 1 | 815906.334 | 815906.334 | 815906.334 | 815906.334 | 92.15 | 0 | — | — | — | — |

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FactorPredictor | 2018 | 1 | 600 | 459.160 | 0.765 | 0.520 | 1.845 | — | 600 | 223.313 | 0.372 | 0.182 | 0.928 |
| GRU | 2018 | 1 | 600 | 726.014 | 1.210 | 0.739 | 2.238 | — | 600 | 9789.330 | 16.316 | 4.637 | 18.673 |
| IFGSM | 2018 | 1 | 120 | 16413.367 | 136.778 | 41.240 | 154.079 | — | 120 | 16900.593 | 140.838 | 44.444 | 168.710 |
| TGC | 2018 | 1 | 600 | 943.544 | 1.573 | 0.536 | 1.762 | — | 600 | 4091.457 | 6.819 | 1.376 | 5.392 |
| adversarial_forward_loss | 2018 | 1 | 120 | 4324.732 | 36.039 | 9.832 | 40.938 | — | 120 | 3873.110 | 32.276 | 7.631 | 26.477 |
| backward | 2018 | 1 | 120 | 2460.372 | 20.503 | 18.109 | 45.157 | — | 120 | 3497.492 | 29.146 | 24.434 | 72.450 |
| clean_forward | 2018 | 1 | 120 | 1139.946 | 9.500 | 3.134 | 14.609 | — | 120 | 2465.588 | 20.547 | 7.199 | 41.659 |
| clean_loss | 2018 | 1 | 120 | 4411.762 | 36.765 | 4.559 | 80.713 | — | 120 | 542.227 | 4.519 | 1.572 | 4.673 |
| eligibility | 2018 | 1 | 120 | 7.667 | 0.064 | 0.053 | 0.128 | — | 0 | — | — | — | — |
| finite_check | 2018 | 1 | 120 | 90.454 | 0.754 | 0.377 | 0.937 | — | 120 | 90.521 | 0.754 | 0.371 | 0.983 |
| host_to_device | 2018 | 1 | 120 | 17106.549 | 142.555 | 0.446 | 2034.020 | — | 120 | 68.171 | 0.568 | 0.486 | 1.054 |
| labels_to_device | 2018 | 1 | 120 | 76.077 | 0.634 | 0.340 | 1.914 | — | 120 | 99.623 | 0.830 | 0.464 | 2.487 |
| loss_item | 2018 | 1 | 120 | 937.016 | 7.808 | 4.918 | 33.316 | — | 120 | 87.832 | 0.732 | 0.207 | 0.547 |
| optimizer | 2018 | 1 | 120 | 234.599 | 1.955 | 1.169 | 2.984 | — | 120 | 107.335 | 0.894 | 0.227 | 1.197 |
| progress_metrics | 2018 | 1 | 120 | 11.042 | 0.092 | 0.071 | 0.182 | — | 0 | — | — | — | — |
| sample_labels | 2018 | 1 | 120 | 2212.461 | 18.437 | 12.194 | 58.641 | — | 0 | — | — | — | — |
| sample_window | 2018 | 1 | 120 | 3120.674 | 26.006 | 15.908 | 72.620 | — | 0 | — | — | — | — |
| zero_grad | 2018 | 1 | 120 | 41.267 | 0.344 | 0.275 | 0.699 | — | 0 | — | — | — | — |

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| window_fill_missing | 2018 | 1 | 120 | 1124.507 | 9.371 | 5.896 | 23.118 | — | 0 | — | — | — | — |
