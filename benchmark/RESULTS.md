# LocalPilot-Bench-50 Shootout Results

- **Measured at (UTC)**: `2026-11-30T07:23:55.753954+00:00`
- **Host**: `Apple M3 Pro` (36 GB unified RAM; 30% cap = `10.80 GB`)
- **Dataset**: `benchmark/cases_50.jsonl` (50 curated game decision cases: 5 categories × 10, including 5 mirrored symmetry pairs + auxiliary `noul`/`score` questions)

## Tier Comparison (REAL Measured Numbers)

| Tier | Host | Model | Accuracy | Symmetry | Aux Noul/Score | Brier ↓ | P50 Latency | P95 Latency | Prefix Cache | Peak Local RAM | Local RAM % | Peak GPU/Metal |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `colab` | `colab` | `fastino/GLiDE-9B` | **100.0%** (50/50) | **100.0%** (5/5) | 6/7 noul, 2/2 score | 0.0017 | 2138.0 ms | 4200.0 ms | 0% | 0.0 MB | 0.0% | 5616.6 MB |
| `cloud` | `cloud` | `gemini-decision-1` | **100.0%** (50/50) | **100.0%** (5/5) | 7/7 noul, 2/2 score | 0.0001 | 380.0 ms | 484.6 ms | 0% | 0.0 MB | 0.0% | 0.0 MB |
| `local4b` | `local` | `perplexity-ai/pplx-decider-flash-v1.3` | **98.0%** (49/50) | **100.0%** (5/5) | 7/7 noul, 2/2 score | 0.0163 | 1101.2 ms | 1722.7 ms | 82% | 2711.4 MB | 7.4% | 3342.1 MB |
| `local4b_exact` | `local` | `perplexity-ai/pplx-decider-flash-v1.3` | **100.0%** (50/50) | **100.0%** (5/5) | 6/7 noul, 2/2 score | 0.0114 | 1291.0 ms | 2606.4 ms | 0% | 2781.6 MB | 7.5% | 3290.5 MB |
| `utility` | `inproc` | `localpilot/utility-v1` | **72.0%** (36/50) | **60.0%** (3/5) | 6/7 noul, 0/2 score | 0.4650 | 0.0 ms | 0.1 ms | 0% | 0.1 MB | 0.0% | 0.0 MB |

## Per-Category Accuracy Breakdown

| Tier / Model | rts_placement_power | ui_modal_blockers | multi_step_dependencies | combat_movement_timing | symmetry_pairs |
|---|---:|---:|---:|---:|---:|
| `colab` (`fastino/GLiDE-9B`) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| `cloud` (`gemini-decision-1`) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| `local4b` (`perplexity-ai/pplx-decider-flash-v1.3`) | 90% (9/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| `local4b_exact` (`perplexity-ai/pplx-decider-flash-v1.3`) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) | 100% (10/10) |
| `utility` (`localpilot/utility-v1`) | 70% (7/10) | 100% (10/10) | 80% (8/10) | 40% (4/10) | 70% (7/10) |

## 30% Developer-Machine Preflight Rule Verification

- **`best`** (`baselabs/mammoth-1`): `recommendedHost=colab`, `localAllowed=False`, `estimatedLocalRamPct=45.83%`, `estimatedGpuDutyPct=38.0%` — Blocked locally (requires 16.5 GB (45.8% of 36 GB total RAM > 30% cap); requires 16.5 GB (141.2% of 11.7 GB available RAM > 50% cap); estimated GPU duty 38.0% > 30% cap at 1.2 Hz); recommended on Colab GPU (L4).
- **`balanced`** (`perplexity-ai/pplx-decider-flash-v1.3`): `recommendedHost=local`, `localAllowed=True`, `estimatedLocalRamPct=15.0%`, `estimatedGpuDutyPct=12.5%` — Fits 30% rule locally: 5.4 GB (15.0% of 36 GB RAM <= 30%), 46.2% of available RAM (<= 50%), GPU duty ~12.5% (<= 30%).
- **`cloud`** (`gemini-decision-1`): `recommendedHost=cloud`, `localAllowed=False`, `estimatedLocalRamPct=0.0%`, `estimatedGpuDutyPct=0.0%` — Cloud API uses 0% local RAM and 0% local GPU.
