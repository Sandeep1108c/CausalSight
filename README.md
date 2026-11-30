# CausalSight — Programmatic Counterfactual & Metamorphic Triad Visual Task Factory

Built for **InnoData AI Hackathon 2026 — Challenge 02: Visual Task Factory**.

`CausalSight` compiles parametric scene graphs across orthogonal multimodal failure domains into **balanced 3-image Causal Triads** (`Anchor I`, `Counterfactual Twin I_cf`, `Metamorphic Style Twin I_inv`) with **4-layer independent verification**, a **Blind Human Audit console**, **CLI + FastAPI + Google Stitch Web UI**, and **live + reproducible held-out evaluation curves**.

---

## Verified Empirical Leaderboard (`eval_suite_v1`)

Generated **72 / 72** stratified held-out triads (`216` PNGs) with **`100%` 4-layer gate pass rate** (`median = 130.9 ms`, `mean = 144.2 ms` per 3-image triad on CPU) and **zero paid LLM keys required for task minting**. Evaluated **24 balanced triads (`72` isolated images, `0` API errors)** on live Google Gemini vision models alongside the full **72-triad** offline deterministic suite:

| Model | Provider | Single-Img Acc | Pair Acc (`I & I_cf`) | Triad Acc (All 3) | Sticky Rate | Kappa |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`gemini-3.1-flash-lite`** | Live `google-genai` (24 triads) | `79.2%` | `62.5%` | `45.8%` | `33.3%` | `0.787` |
| **`gemini-3.5-flash-lite`** | Live `google-genai` (24 triads) | `58.3%` | `37.5%` | `37.5%` | `33.3%` | `0.470` |
| `coarse-patch-vlm-sim` | Offline 128×128 Pixel Sim (72 triads) | `72.2%` | `48.6%` | `48.6%` | `51.4%` | `0.593` |
| `palette-brittle-vlm-sim` | Offline 512×512 RGB Sim (72 triads) | `76.9%` | `100.0%` | `30.6%` | `0.0%` | `1.000` |
| `constant-prior-baseline` | Offline Modal Prior (72 triads) | `44.0%` | `0.0%` | `0.0%` | `100.0%` | `0.274` |

**Blind Human Audit (`validation/human_audit_100.csv`):** 20 stratified triads (60 blind-audited images across all 3 families and `L1–L4`) achieved **95.0% full-triad agreement** (19/20; single mismatch was a human input-type slip on `n017`) and **0.0% render defect rate** (0/20).

See [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) for detailed design decisions, prior-art positioning, and findings, plus [validation/mutation_test_report.md](validation/mutation_test_report.md), [validation/failure_cases_and_manual_fixes.md](validation/failure_cases_and_manual_fixes.md), and [validation/pytest_verification_log.txt](validation/pytest_verification_log.txt).

---

## Quickstart (CLI, Web UI, Tests & Docker)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run automated pytest verification suite (8/8 tests including 6 broken-render mutations)
pytest -v

# 3. Verify all 72 held-out triads via CLI
python -m causalsight.cli verify --limit 72

# 4. Generate a single triad or export an RLVR-ready ZIP + JSONL bundle
python -m causalsight.cli generate --family schematics --difficulty L3 --clutter high --seed demo-01 --out data/cli_output
python -m causalsight.cli export --limit 12 --out causalsight_bundle.zip

# 5. Launch the FastAPI + Google Stitch minimalist web UI
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000`:
- `#studio` — Generate 3-image Causal Triads, inspect 4-layer gate proofs & test live Gemini/OpenRouter models
- `#arena` — Compare evaluated models across chance-corrected Pair & Triad Accuracy and failure buckets
- `#curves` — Inspect `L1–L4` accuracy degradation curves & run the disjoint Diagnostic Failure Prober
- `#audit` — Log blind human ground-truth checks (`validation/human_audit_100.csv`)

### Docker Execution
```bash
docker build -t causalsight .
docker run -p 8000:8000 causalsight
```
