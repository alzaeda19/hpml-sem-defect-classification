| px | tokens | config | max batch (pow2) | timed batch | step ms | img/s | peak MB |
|---|---|---|---|---|---|---|---|
| 224 | 257 | FP32, standard attention | 256 | 32 | 308.024 | 103.89 | 7568.7 |
| 224 | 257 | BF16, standard attention | 256 | 32 | 98.174 | 325.95 | 5853.2 |
| 224 | 257 | BF16 + FlashAttention | 256 | 32 | 49.551 | 645.8 | 4236.1 |
| 224 | 257 | BF16 + Flash + grad ckpt | 256 | 32 | 63.46 | 504.25 | 1691.1 |
| 518 | 1370 | FP32, standard attention | 32 | 32 | 2200.892 | 14.54 | 68602.4 |
| 518 | 1370 | BF16, standard attention | 32 | 32 | 1121.096 | 28.54 | 59564.0 |
| 518 | 1370 | BF16 + FlashAttention | 128 | 32 | 248.694 | 128.67 | 17282.1 |
| 518 | 1370 | BF16 + Flash + grad ckpt | 256 | 32 | 313.736 | 102.0 | 4277.9 |
| 1022 | 5330 | FP32, standard attention | 2 | 2 | 1174.909 | 1.7 | 46486.3 |
| 1022 | 5330 | BF16, standard attention | 2 | 2 | 930.798 | 2.15 | 44411.4 |
| 1022 | 5330 | BF16 + FlashAttention | 32 | 2 | 105.551 | 18.95 | 5178.0 |
| 1022 | 5330 | BF16 + Flash + grad ckpt | 128 | 2 | 133.175 | 15.02 | 1888.8 |
