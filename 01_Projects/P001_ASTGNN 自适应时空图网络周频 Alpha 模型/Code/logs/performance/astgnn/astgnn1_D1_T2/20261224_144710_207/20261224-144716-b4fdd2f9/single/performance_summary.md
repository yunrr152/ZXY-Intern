# Performance session: single

- Status: completed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

- Peak pid 14504 RSS bytes: 3.49929e+09
- Peak GPU 0 sampled memory MiB: 3971
Training updates: 2392
Training updates per end-to-end second: 7.160
- PyTorch peak allocated bytes: 798148096

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| annual_cache_release | 2018 | 0 | 1 | 0.013 | 0.013 | 0.013 | 0.013 | 0.00 | 0 | — | — | — | — |
| annual_total_including_output_consumer | 0 | 0 | 1 | 323113.162 | 323113.162 | 323113.162 | 323113.162 | 96.71 | 0 | — | — | — | — |
| best_model_restore | 2018 | 0 | 1 | 5.882 | 5.882 | 5.882 | 5.882 | 0.00 | 0 | — | — | — | — |
| best_model_snapshot | 2018 | 1 | 1 | 5.575 | 5.575 | 5.575 | 5.575 | 0.00 | 0 | — | — | — | — |
| checkpoint_save_epoch_end | 2018 | 1 | 1 | 48.502 | 48.502 | 48.502 | 48.502 | 0.01 | 0 | — | — | — | — |
| checkpoint_save_in_loop | 2018 | 1 | 23 | 504.818 | 21.949 | 14.635 | 42.413 | 0.15 | 0 | — | — | — | — |
| industry_prior_init | 2018 | 0 | 1 | 0.002 | 0.002 | 0.002 | 0.002 | 0.00 | 0 | — | — | — | — |
| input_fingerprints | 0 | 0 | 1 | 8813.315 | 8813.315 | 8813.315 | 8813.315 | 2.64 | 0 | — | — | — | — |
| prediction_compute_day | 2018 | 0 | 243 | 29516.091 | 121.465 | 112.722 | 177.734 | 8.83 | 0 | — | — | — | — |
| prediction_parquet_write | 2018 | 0 | 12 | 1583.732 | 131.978 | 137.185 | 188.796 | 0.47 | 0 | — | — | — | — |
| prepared_year_init | 2018 | 0 | 1 | 0.154 | 0.154 | 0.154 | 0.154 | 0.00 | 0 | — | — | — | — |
| rolling_pipeline_and_output | 0 | 0 | 1 | 323187.517 | 323187.517 | 323187.517 | 323187.517 | 96.73 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 334097.951 | 334097.951 | 334097.951 | 334097.951 | 100.00 | 0 | — | — | — | — |
| validation_prediction | 2018 | 1 | 1 | 24993.911 | 24993.911 | 24993.911 | 24993.911 | 7.48 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training_loop | 2018 | 1 | 1 | 256637.857 | 256637.857 | 256637.857 | 256637.857 | 76.82 | 0 | — | — | — | — |

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FactorPredictor | 2018 | 1 | 600 | 465.513 | 0.776 | 0.542 | 2.065 | — | 600 | 170.753 | 0.285 | 0.131 | 1.074 |
| GRU | 2018 | 1 | 600 | 7100.301 | 11.834 | 0.865 | 2.413 | — | 600 | 9249.842 | 15.416 | 3.271 | 5.652 |
| IFGSM | 2018 | 1 | 120 | 4151.625 | 34.597 | 30.647 | 50.620 | — | 120 | 4363.764 | 36.365 | 32.397 | 53.664 |
| TGC | 2018 | 1 | 600 | 1650.130 | 2.750 | 0.578 | 2.123 | — | 600 | 1777.486 | 2.962 | 1.057 | 1.700 |
| adversarial_forward_loss | 2018 | 1 | 120 | 873.514 | 7.279 | 7.404 | 11.464 | — | 120 | 697.347 | 5.811 | 5.405 | 9.835 |
| backward | 2018 | 1 | 120 | 1787.552 | 14.896 | 13.060 | 26.344 | — | 120 | 2271.899 | 18.932 | 18.356 | 30.389 |
| clean_forward | 2018 | 1 | 120 | 8131.669 | 67.764 | 3.276 | 10.455 | — | 120 | 8900.468 | 74.171 | 5.566 | 18.195 |
| clean_loss | 2018 | 1 | 120 | 990.734 | 8.256 | 2.860 | 10.695 | — | 120 | 244.606 | 2.038 | 1.606 | 4.871 |
| eligibility | 2018 | 1 | 120 | 8.864 | 0.074 | 0.060 | 0.127 | — | 0 | — | — | — | — |
| finite_check | 2018 | 1 | 120 | 49.882 | 0.416 | 0.285 | 0.821 | — | 120 | 60.838 | 0.507 | 0.346 | 1.076 |
| host_to_device | 2018 | 1 | 120 | 72.430 | 0.604 | 0.507 | 1.093 | — | 120 | 77.547 | 0.646 | 0.519 | 1.344 |
| labels_to_device | 2018 | 1 | 120 | 37.447 | 0.312 | 0.245 | 0.735 | — | 120 | 48.139 | 0.401 | 0.296 | 0.939 |
| loss_item | 2018 | 1 | 120 | 312.988 | 2.608 | 2.142 | 5.972 | — | 120 | 26.816 | 0.223 | 0.185 | 0.495 |
| optimizer | 2018 | 1 | 120 | 190.561 | 1.588 | 1.038 | 3.307 | — | 120 | 54.179 | 0.451 | 0.181 | 1.809 |
| progress_metrics | 2018 | 1 | 120 | 10.561 | 0.088 | 0.073 | 0.163 | — | 0 | — | — | — | — |
| sample_labels | 2018 | 1 | 120 | 1890.944 | 15.758 | 11.632 | 33.839 | — | 0 | — | — | — | — |
| sample_window | 2018 | 1 | 120 | 2409.782 | 20.082 | 17.361 | 37.551 | — | 0 | — | — | — | — |
| zero_grad | 2018 | 1 | 120 | 45.193 | 0.377 | 0.329 | 0.667 | — | 0 | — | — | — | — |

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| window_fill_missing | 2018 | 1 | 120 | 1069.598 | 8.913 | 7.045 | 19.646 | — | 0 | — | — | — | — |
