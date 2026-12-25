# Performance session: seed-47

- Status: interrupted_or_failed
- Incomplete CUDA event pairs: 0
- Trace captured: False

Host wall time includes CPU dispatch and any existing blocking. CUDA events measure
stream intervals. Nested regions and overlapping measurements must not be summed.

Training updates: 1315
Training updates per end-to-end second: 0.792
- PyTorch peak allocated bytes: 660165632

## stage

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| annual_total_including_output_consumer | 2018 | 0 | 1 | 1659517.484 | 1659517.484 | 1659517.484 | 1659517.484 | 99.98 | 0 | — | — | — | — |
| checkpoint_save_in_loop | 2018 | 1 | 13 | 463.676 | 35.667 | 35.077 | 51.552 | 0.03 | 0 | — | — | — | — |
| industry_prior_init | 2018 | 0 | 1 | 0.001 | 0.001 | 0.001 | 0.001 | 0.00 | 0 | — | — | — | — |
| prepared_year_init | 2018 | 0 | 1 | 0.014 | 0.014 | 0.014 | 0.014 | 0.00 | 0 | — | — | — | — |
| run_wall | 0 | 0 | 1 | 1659877.422 | 1659877.422 | 1659877.422 | 1659877.422 | 100.00 | 0 | — | — | — | — |
| seed_workflow_wall | 0 | 0 | 1 | 1659519.364 | 1659519.364 | 1659519.364 | 1659519.364 | 99.98 | 0 | — | — | — | — |

## epoch

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| training_loop | 2018 | 1 | 1 | 1656574.985 | 1656574.985 | 1656574.985 | 1656574.985 | 99.80 | 0 | — | — | — | — |

## module

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FactorPredictor | 2018 | 1 | 330 | 401.619 | 1.217 | 1.163 | 1.971 | — | 330 | 229.402 | 0.695 | 0.369 | 2.050 |
| GRU | 2018 | 1 | 330 | 551.901 | 1.672 | 1.440 | 2.510 | — | 330 | 1892.613 | 5.735 | 3.833 | 11.362 |
| IFGSM | 2018 | 1 | 66 | 3162.914 | 47.923 | 44.564 | 72.450 | — | 66 | 3294.963 | 49.924 | 45.162 | 81.694 |
| TGC | 2018 | 1 | 330 | 712.698 | 2.160 | 1.125 | 1.926 | — | 330 | 713.609 | 2.162 | 0.882 | 3.269 |
| adversarial_forward_loss | 2018 | 1 | 66 | 3888.233 | 58.913 | 7.356 | 21.677 | — | 66 | 3781.753 | 57.299 | 6.856 | 12.117 |
| backward | 2018 | 1 | 66 | 1398.292 | 21.186 | 20.566 | 32.456 | — | 66 | 1729.650 | 26.207 | 23.888 | 44.747 |
| clean_forward | 2018 | 1 | 66 | 795.169 | 12.048 | 5.726 | 11.640 | — | 66 | 1183.844 | 17.937 | 7.543 | 49.216 |
| clean_loss | 2018 | 1 | 66 | 632.104 | 9.577 | 4.685 | 46.745 | — | 66 | 265.270 | 4.019 | 2.774 | 5.029 |
| eligibility | 2018 | 1 | 66 | 6.464 | 0.098 | 0.089 | 0.177 | — | 0 | — | — | — | — |
| finite_check | 2018 | 1 | 66 | 62.020 | 0.940 | 0.533 | 1.404 | — | 66 | 67.280 | 1.019 | 0.662 | 1.527 |
| host_to_device | 2018 | 1 | 66 | 9417.420 | 142.688 | 0.670 | 1.164 | — | 66 | 52.741 | 0.799 | 0.789 | 1.286 |
| labels_to_device | 2018 | 1 | 66 | 48.967 | 0.742 | 0.569 | 1.748 | — | 66 | 65.732 | 0.996 | 0.740 | 2.391 |
| loss_item | 2018 | 1 | 66 | 219.971 | 3.333 | 0.405 | 17.123 | — | 66 | 23.181 | 0.351 | 0.305 | 0.703 |
| optimizer | 2018 | 1 | 66 | 215.132 | 3.260 | 2.517 | 3.605 | — | 66 | 129.602 | 1.964 | 0.765 | 3.573 |
| progress_metrics | 2018 | 1 | 66 | 8.061 | 0.122 | 0.111 | 0.184 | — | 0 | — | — | — | — |
| sample_labels | 2018 | 1 | 66 | 1136.362 | 17.218 | 15.256 | 28.443 | — | 0 | — | — | — | — |
| sample_window | 2018 | 1 | 66 | 1763.359 | 26.718 | 27.254 | 37.459 | — | 0 | — | — | — | — |
| zero_grad | 2018 | 1 | 66 | 35.168 | 0.533 | 0.499 | 0.935 | — | 0 | — | — | — | — |

## sample

| Region | Year | Epoch | Calls | Wall total ms | Mean | P50 | P95 | Run wall % | CUDA calls | CUDA total ms | CUDA mean | CUDA P50 | CUDA P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| window_fill_missing | 2018 | 1 | 66 | 806.737 | 12.223 | 12.045 | 17.593 | — | 0 | — | — | — | — |
