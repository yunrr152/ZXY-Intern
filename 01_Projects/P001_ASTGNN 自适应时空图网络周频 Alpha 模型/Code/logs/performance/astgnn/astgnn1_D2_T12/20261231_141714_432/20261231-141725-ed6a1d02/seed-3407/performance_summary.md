# Performance session: seed-3407

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

Training updates: 2392
Training updates per end-to-end second: 6.857
- PyTorch peak allocated bytes: 781350912

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| annual_cache_release | 2018 | 0 | 1 | 0.005 | 0.005 | 0.005 | 0.005 | 0.00 | 0 | — | — | — | — |
| annual_total_including_output_consumer | 2018 | 0 | 1 | 348048.904 | 348048.904 | 348048.904 | 348048.904 | 99.77 | 0 | — | — | — | — |
| best_model_restore | 2018 | 0 | 1 | 5.660 | 5.660 | 5.660 | 5.660 | 0.00 | 0 | — | — | — | — |
| best_model_snapshot | 2018 | 1 | 1 | 1.770 | 1.770 | 1.770 | 1.770 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_epoch_end | 2018 | 1 | 1 | 41.225 | 41.225 | 41.225 | 41.225 | 0.01 | 0 | — | — | — | — |
| checkpoint_save_in_loop | 2018 | 1 | 23 | 683.631 | 29.723 | 33.233 | 39.483 | 0.20 | 0 | — | — | — | — |
| industry_prior_init | 2018 | 0 | 1 | 0.006 | 0.006 | 0.006 | 0.006 | 0.00 | 0 | — | — | — | — |
| prediction_compute_day | 2018 | 0 | 243 | 20430.545 | 84.076 | 78.551 | 116.756 | 5.86 | 0 | — | — | — | — |
| prepared_year_init | 2018 | 0 | 1 | 0.044 | 0.044 | 0.044 | 0.044 | 0.00 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 348859.311 | 348859.311 | 348859.311 | 348859.311 | 100.00 | 0 | — | — | — | — |
| seed_prediction_materialize | 2018 | 0 | 1 | 778.640 | 778.640 | 778.640 | 778.640 | 0.22 | 0 | — | — | — | — |
| seed_workflow_wall | 0 | 0 | 1 | 348840.395 | 348840.395 | 348840.395 | 348840.395 | 99.99 | 0 | — | — | — | — |
| validation_prediction | 2018 | 1 | 1 | 17398.674 | 17398.674 | 17398.674 | 17398.674 | 4.99 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training_loop | 2018 | 1 | 1 | 291704.923 | 291704.923 | 291704.923 | 291704.923 | 83.62 | 0 | — | — | — | — |

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FactorPredictor | 2018 | 1 | 600 | 892.435 | 1.487 | 1.078 | 2.519 | — | 600 | 463.770 | 0.773 | 0.163 | 2.372 |
| GRU | 2018 | 1 | 600 | 10707.738 | 17.846 | 1.493 | 2.863 | — | 600 | 12372.806 | 20.621 | 3.701 | 5.979 |
| IFGSM | 2018 | 1 | 120 | 5059.852 | 42.165 | 39.225 | 56.426 | — | 120 | 5263.248 | 43.860 | 40.198 | 56.792 |
| TGC | 2018 | 1 | 600 | 2605.530 | 4.343 | 1.039 | 2.502 | — | 600 | 2557.231 | 4.262 | 1.031 | 1.627 |
| adversarial_forward_loss | 2018 | 1 | 120 | 1088.441 | 9.070 | 7.086 | 9.750 | — | 120 | 936.601 | 7.805 | 6.063 | 8.674 |
| backward | 2018 | 1 | 120 | 2443.204 | 20.360 | 19.875 | 29.747 | — | 120 | 2802.768 | 23.356 | 21.986 | 33.001 |
| clean_forward | 2018 | 1 | 120 | 12423.459 | 103.529 | 5.383 | 14.010 | — | 120 | 12613.627 | 105.114 | 6.192 | 17.409 |
| clean_loss | 2018 | 1 | 120 | 503.107 | 4.193 | 3.355 | 12.424 | — | 120 | 345.511 | 2.879 | 2.503 | 5.037 |
| eligibility | 2018 | 1 | 120 | 9.631 | 0.080 | 0.072 | 0.135 | — | 0 | — | — | — | — |
| finite_check | 2018 | 1 | 120 | 81.368 | 0.678 | 0.478 | 1.064 | — | 120 | 97.996 | 0.817 | 0.577 | 1.313 |
| host_to_device | 2018 | 1 | 120 | 93.008 | 0.775 | 0.719 | 1.242 | — | 120 | 102.486 | 0.854 | 0.769 | 1.470 |
| labels_to_device | 2018 | 1 | 120 | 61.368 | 0.511 | 0.493 | 0.950 | — | 120 | 78.212 | 0.652 | 0.622 | 1.166 |
| loss_item | 2018 | 1 | 120 | 163.287 | 1.361 | 0.270 | 5.597 | — | 120 | 36.687 | 0.306 | 0.291 | 0.583 |
| optimizer | 2018 | 1 | 120 | 308.348 | 2.570 | 2.150 | 3.770 | — | 120 | 156.380 | 1.303 | 0.276 | 3.450 |
| progress_metrics | 2018 | 1 | 120 | 13.670 | 0.114 | 0.110 | 0.197 | — | 0 | — | — | — | — |
| sample_labels | 2018 | 1 | 120 | 2571.851 | 21.432 | 20.406 | 34.168 | — | 0 | — | — | — | — |
| sample_window | 2018 | 1 | 120 | 1334.065 | 11.117 | 10.622 | 18.625 | — | 0 | — | — | — | — |
| zero_grad | 2018 | 1 | 120 | 71.106 | 0.593 | 0.514 | 0.906 | — | 0 | — | — | — | — |

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
