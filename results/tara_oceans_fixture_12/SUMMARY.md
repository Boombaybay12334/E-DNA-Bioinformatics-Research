# Tara Oceans 18S V4 Real-World Validation (`fixture_12`)

- **Dataset:** Tara Oceans 18S V4 DADA2 (`nf-core/ampliseq 2.13`, Zenodo `17431325`)
- **Fixture:** 12 real ocean samples ($\ge 5{,}000$ reads each) and **601 ASVs** ($\ge 10$ total reads)
- **Model:** `RiNALMo-HierAttn-Ens3` (`prod_full_pr2`, $\tau = 0.55$, `cluster_dist = 0.18`)
- **End-to-End Runtime:** **44 seconds** on a single 8 GB RTX 4060 (`27s` RiNALMo extraction + `17s` 3-seed inference, 46k similarity search, OOD clustering, and biodiversity analytics)

## Novelty Gate Validation vs. `pr2_vsearch_similarity`
- **438 Known ASVs (72.9%)** assigned to named PR2 genera; **163 Novel ASVs (27.1%)** clustered into **157 Putative Novel Genera** (`Parent__NovelGen_###`).
- **19 / 19 (100%)** extreme dark-taxa ASVs with zero PR2 VSEARCH hits were flagged as `Novel`.

| Model Status | Count (with VSEARCH hit) | Mean Identity | Median Identity | Min Identity | Max Identity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Known** | `438 / 438` | **`98.86%`** | **`99.5%`** | `90.7%` | `100.0%` |
| **Novel** | `144 / 163` | **`94.63%`** | **`95.5%`** | `81.2%` | `100.0%` |

## Agreement vs. Published Tara Oceans Baselines

| Tara Baseline Classifier | Subset | Order Exact Match | Family Exact Match | Genus Exact Match |
| :--- | :--- | :---: | :---: | :---: |
| **`pr2_dada2_taxonomy`** | All 601 ASVs | `85.3%` (443 named) | `83.8%` (426 named) | `61.4%` (223 named) |
| **`pr2_dada2_taxonomy`** | **Our 438 Known** | **`89.8%`** (352 named) | **`88.6%`** (343 named) | **`66.1%`** (171 named) |
| **`pr2_vsearch_taxonomy`** | All 601 ASVs | `81.1%` (449 named) | `77.3%` (454 named) | `47.7%` (260 named) |
| **`pr2_vsearch_taxonomy`** | **Our 438 Known** | **`87.1%`** (342 named) | **`84.3%`** (345 named) | **`56.2%`** (178 named) |
| **`pr2_idtaxa_taxonomy`** | All 601 ASVs | `74.3%` (389 named) | `75.8%` (327 named) | `58.7%` (184 named) |
| **`pr2_idtaxa_taxonomy`** | **Our 438 Known** | **`78.5%`** (331 named) | **`78.5%`** (288 named) | **`60.3%`** (156 named) |
