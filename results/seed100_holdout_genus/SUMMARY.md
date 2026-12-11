# `seed100` (`holdout=genus`) Benchmark Summary

Evaluated on `seed100` (`holdout=genus`):
- **Reference:** 34,457 sequences / 14,311 genera
- **Internal Val:** 4,708 sequences
- **Query:** 5,740 sequences

## Scoreboard

| Model | flag AUC | Known Exact (`@0.5 / @0.8 / @0.95`) | Known Misclass (`@0.5 / @0.8 / @0.95`) | Novel Exact (`@0.5 / @0.8 / @0.95`) | Novel Overcall (`@0.5 / @0.8 / @0.95`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`blend_rinalmo_ens3_p2_modelA_ens5`** | **`0.783`** | `0.505 / 0.251 / 0.014` | **`0.056 / 0.024 / 0.011`** | `0.634 / 0.652 / 0.535` | `0.123 /` **`0.024 / 0.000`** |
| **`modelA_reg_ens5`** *(5-model baseline)* | `0.781` | `0.487 / 0.256 / 0.047` | `0.068 / 0.026 / 0.012` | **`0.666 / 0.662`** `/ 0.505` | **`0.120`** `/ 0.028 / 0.004` |
| **`blend_rinalmo_p2_modelA_reg`** *(1+1)* | `0.779` | `0.502 / 0.235 / 0.004` | `0.056 / 0.025 /` **`0.010`** | `0.606 / 0.638 / 0.509` | `0.124 / 0.022 / 0.000` |
| **`blend_rinalmo_ens3_p1_modelA_ens5`** | `0.778` | `0.544 / 0.295 / 0.036` | `0.062 / 0.024 / 0.011` | `0.603 / 0.644 / 0.534` | `0.164 / 0.035 / 0.002` |
| **`rinalmo_v2_ens3_knn_p2.0`** *(pure RiNALMo)* | `0.764` | `0.526 / 0.279 / 0.041` | `0.098 / 0.043 / 0.023` | `0.596 / 0.660 /` **`0.606`** | `0.190 / 0.040 / 0.002` |
| **`rinalmo_v2_knn_p2.0`** *(1 model)* | `0.761` | `0.535 / 0.292 / 0.047` | `0.121 / 0.055 / 0.031` | `0.555 /` **`0.668 / 0.624`** | `0.224 / 0.045 / 0.002` |
| **`rinalmo_v2_ens3_knn_p1.0`** *(pure RiNALMo)* | `0.760` | `0.583 / 0.391 / 0.117` | `0.119 / 0.049 / 0.023` | `0.521 / 0.625 / 0.603` | `0.284 / 0.081 / 0.006` |
| **`nb_k7`** *(Naive Bayes baseline)* | `0.748` | **`0.733 / 0.636 / 0.536`** | `0.159 / 0.084 / 0.049` | `0.235 / 0.422 / 0.481` | `0.618 / 0.335 / 0.194` |
| **`rinalmo_hier_attn`** *(Run 1)* | `0.730` | `0.624 / 0.528 / 0.413` | `0.181 / 0.084 / 0.033` | `0.188 / 0.175 / 0.084` | `0.495 / 0.255 / 0.115` |

## Key Ablations (Run 1 vs. Run 2)
1. **FAMO vs. Kendall Uncertainty Weighting:** Kendall misread Genus's higher starting CE ($\ln(14311) \approx 9.57$) as noise and suppressed Genus weight to `0.18`. Replacing it with FAMO lifted Val O/F/G from `0.9450 / 0.9055 / 0.5338` to `0.9463 / 0.9061 / 0.5554`.
2. **3-Head PR2 Tree Decoding vs. Bottom-Up Marginalization:** Leveraging the 94.6% Order and 90.6% Family heads top-down jumped `@0.8` Novel Exact from `0.175` to `0.504` (before 1-NN gating).
3. **Supervised `z_genus` 1-NN vs. Raw `1280-d` 1-NN:** Frozen raw `1280-d` max-pooled RiNALMo 1-NN scored only `0.576` AUC due to pretrained transformer anisotropy, whereas supervised `512-d` `z_genus` 1-NN lifted pure-RiNALMo `flag AUC` to `0.764` (`ens3`, `p=2.0`) and `0.783` when blended with `modelA_reg_ens5`.
