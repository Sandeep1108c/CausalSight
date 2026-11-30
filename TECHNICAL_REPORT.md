# CausalSight — Technical Explanation & Evaluation Report (InnoData AI Hackathon 2026)

**Track:** Challenge 02 — Visual Task Factory  
**Author:** Tutika Sandeep (Solo)

---

## 1. Design Decisions & Core Assumptions

Single-image VQA accuracy rewards statistical priors and memorized chart/layout tropes rather than visual perception (`VQA v2.0`, Goyal et al., CVPR 2017; `MMVP`, Tong et al., CVPR 2024; `NaturalBench`, Li et al., NeurIPS 2024). Meanwhile, generative diffusion counterfactuals (`CounterCurate`, ACL 2024 Findings) introduce count and position drift that corrupts reference answers.

**`CausalSight`** avoids both failure modes by compiling **parametric Scene Intermediate Representations (`SceneIR`)** directly into **balanced 3-image Causal Triads**:
1. **Anchor (`I`):** Base topological/geometric/chart scene $\implies$ exact answer $A$.
2. **Counterfactual Twin (`I_cf`):** Minimal surgical intervention inside a tracked Region of Interest (`ROI`) $\implies$ flipped answer $A_{\text{cf}} \neq A$.
3. **Metamorphic Style Twin (`I_inv`):** Identical causal topology rendered under an Okabe-Ito colorblind palette, Serif typography, shifted grid density, and reversed legend order $\implies$ invariant answer $A_{\text{inv}} = A$.

**Core Operational Assumptions:**
- Every task must be mintable **100% locally with zero paid LLM API calls** (`130.9 ms` median per 3-image triad on CPU).
- Model predictions must be collected in **stateless single-image context isolation** (Anchor, Counterfactual, and Style Twin never share chat history) and parsed deterministically via closed-form extraction (`causalsight/eval/normalizer.py`).

---

## 2. Reused Open-Source Components & Infrastructure

- **`NumPy` (`2.4.2`) & `NetworkX` (`3.6.1`):** Independent exact 2D segment-determinant intersection solver and graph-reachability oracle (`Solver B`).
- **`PyMuPDF (fitz)` & `Pillow` (`12.1.0`):** Deterministic `1024×1024` vector-to-PNG rasterization, bundled `DejaVu` `.ttf` glyph bounding-box measurements (`assets/fonts/`), `512×512` ROI pixel diffs, and pixel BFS connectivity checks (`Solver C` / `Gate 3`).
- **`google-genai` & `httpx`:** Live stateless single-image evaluators for Gemini (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-4-hydrogen`) and OpenRouter/OpenAI-compatible vision endpoints.
- **`FastAPI` + `Uvicorn` + `Pydantic v2` + `pytest`:** Typed backend APIs, Google Stitch editorial UI, CLI (`python -m causalsight.cli`), and containerized Render Docker deployment.

---

## 3. Task Variation Strategy (Continuous Difficulty & Clutter Axes)

Variation spans **3 orthogonal visual domains × 4 difficulty tiers (`L1–L4`) × 2 clutter levels (`low`, `high`)**, strictly class-balanced (`50/50` boolean parity and uniform `1..4` integer stratification):
- **Topological Wire-Routing & Bridge-Hop Schematics (`schematics.py`):** Scales from `0` decoy crossings (`L1`) to `3` extra insulated bridge hops + orthogonal Omega bus jogs (`L4`), toggling one critical junction between a filled solder dot (`True`) and an insulated semicircular bridge hop (`False`).
- **Fine-Grained Geometric Intersections (`geometry.py`):** Scales Reference Segments (`3 -> 6`), exact crossing counts (`1 -> 4`), and explicit dashed decoy circles (`high` clutter / `L3–L4`), shifting one pivot segment past the Target endpoint to flip count (`k -> k ± 1`).
- **Unambiguous Dual-Axis Charts (`charts.py`):** Plots `Series Alpha` and `Series Beta` on the named **LEFT Y-axis** (`Revenue in USD Millions`), introduces a non-zero baseline (`[20..100]`) at `L3–L4` and a dashed distractor `Series Gamma` on the **RIGHT Y-axis** (`Latency (ms)`) at `L2–L4` / `High` clutter—keeping all queries strictly bound to the Left axis.

---

## 4. Model Choices, Rate-Limit Engineering & Empirical Strengths/Weaknesses

To test genuine frontier behavior under free-tier limits (`20 RPD` cap observed on `gemini-4-hydrogen`; `15 RPM` cap observed on `3.5`/`3.1`), `GeminiAdapter` enforces an async lock (`min_interval_s = 4.4s`, `~13.6 RPM`) and `35,000 ms` HTTP timeout. Both **`gemini-3.5-flash-lite`** and **`gemini-3.1-flash-lite`** completed a **24-triad (72-image) balanced stratified live subset** with **`0 / 72` API errors**, alongside all **3 deterministic offline baselines** on the full **72-triad (`eval_suite_v1`)** suite:

| Model | Provider (Suite) | Single-Img Acc | Pair Acc (`I & I_cf`) | Triad Acc (All 3) | Sticky Rate | Cohen's $\kappa$ | Key Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`gemini-3.1-flash-lite`** | Live `google-genai` (24 triads) | **79.2%** | **62.5%** | **45.8%** | 33.3% | 0.787 | Strong on clean `L1` (`83.3%` Triad, `100%` Pair), collapses to **`16.7%` Triad at `L4`** (`83.3%` sticky); suffers `STYLE_FRAGILITY` on Okabe-Ito charts & `VISUAL_INSENSITIVITY` on L4 hops/crossings. |
| **`gemini-3.5-flash-lite`** | Live `google-genai` (24 triads) | **58.3%** | **37.5%** | **37.5%** | 33.3% | 0.470 | Reasonable on `Charts` (`62.5%` Triad), struggles severely on topological `Schematics` (**`12.5%` Triad**, **`62.5%` sticky**). |
| `coarse-patch-vlm-sim` | Offline 128×128 Pixel Sim (72 triads) | 72.2% | 48.6% | 48.6% | 51.4% | 0.593 | Reads `Charts` cleanly (`100%`), misses dense `Geometry` (`45.8%`) and `Schematics` bridge gaps (`0.0%`). |
| `palette-brittle-vlm-sim` | Offline 512×512 RGB Sim (72 triads) | 76.9% | 100.0% | 30.6% | 0.0% | 1.000 | Perfect Counterfactual sensitivity (`100%` Pair) destroyed by `69.4%` `STYLE_FRAGILITY` on Okabe-Ito shifts. |
| `constant-prior-baseline` | Offline Modal Prior (72 triads) | 44.0% | 0.0% | 0.0% | 100.0% | 0.274 | Exposes blind statistical priors immediately (`0.0%` Pair Acc, `constant_collapse_flag=true`). |

**Where Live VLMs Succeed vs. Struggle:**
- **Succeeds:** On sparse `L1` scenes and same-axis bar/line readouts under default contrast (`gemini-3.1-flash-lite` hits `100%` `L1` Pair Accuracy and `87.5%` Chart Pair Accuracy).
- **Struggles:** Adding just 2–3 extra insulated bridge hops (`Schematics`), dense segment clutter (`Geometry L4`), or switching to an Okabe-Ito colorblind palette causes `gemini-3.1-flash-lite`'s accuracy to drop **from `79.2%` Single-Image down to `45.8%` Triad Accuracy** (`16.7%` at `L4`).
- **Blind Human Audit Verification (`validation/human_audit_100.csv`):** 20 stratified triads (60 images) across all 3 families and `L1–L4` achieved **95.0% full-triad agreement** (19/20; the single mismatch on `charts-l2-high-417272da` was a human input-type slip typing integers on a boolean comparison) with **0.0% render defect rate** (0/20).

---

## 5. Hack2Skill Submission Form Copy (Programmatically Verified `<= 1024 Chars`)

- **Prototype Brief (`945 chars`):**
  > CausalSight is an automated Visual Task Factory for Challenge 02. It compiles parametric scene graphs across three orthogonal VLM blindspots—topological bridge-hop schematics, 2D geometric intersections, and dual-axis analytical charts—into balanced 3-image Causal Triads: Anchor, Counterfactual Twin (surgical edit flipping the ground truth), and Okabe-Ito Style Twin (preserving ground truth). Ground truth is verified across four layers (Dual NetworkX/NumPy Solvers, emitted SVG DOM Parse-Back, 512x512 effective-margin + IoU=0 bundled-font checks across all 3 images, and 512px PNG pixel BFS), with 72/72 held-out triads verified at 130.9ms median and 6/6 injected render mutations caught. Stateless evaluation of live Gemini 3.1/3.5 Flash-Lite models exposed sharp Single-Image (79.2%) vs. Triad (45.8%) and L1 (83.3%) vs. L4 (16.7%) drops, paired with a 95% blind human agreement audit (20 triads, 0% render defects) and CLI/Docker runner.

- **Technology Stack (`477 chars`):**
  > Python 3.12+, FastAPI, Uvicorn, Pydantic v2, CLI (causalsight.cli); NumPy 2.4 & NetworkX 3.6 (dual exact geometric & graph solvers); pure-SVG compiler + PyMuPDF (fitz), Pillow 12.1 & bundled DejaVu TTF fonts (SVG DOM Parse-Back, 512px margin/collision gates & PNG pixel BFS); Google GenAI SDK (gemini-3.5-flash-lite, gemini-3.1-flash-lite, gemini-4-hydrogen) & async httpx OpenRouter vision adapter; Google Stitch editorial frontend; pytest (8/8 + 6 mutations) & Render Docker.
