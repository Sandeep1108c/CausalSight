# Failure Cases, Diagnostics & Documented Manual Fixes

This validation artifact documents **(A)** real pipeline, renderer, and API defects caught and fixed by `CausalSight`'s verification pipeline during engineering, and **(B)** empirical live multimodal model failure cases uncovered on the held-out benchmark suite (`eval_suite_v1`).

---

## Section A — Engine, Renderer & Runtime Defects Caught & Fixed

| # | Defect Observed | How Caught | Exact Manual Engineering Fix |
| :-: | :--- | :--- | :--- |
| **1** | **PyMuPDF `<pattern fill="url(#...)">` Black Canvas Fallback** | Gate 3B (`raster_wire_connectivity_check`) flagged `253,737 / 262,144` dark pixels on rendered PNGs despite valid XML. | Replaced SVG `<pattern>` elements in `schematics.py` with explicit crisp SVG `<line>` grid elements compatible across all SVG rasterizers. |
| **2** | **Arch Halo White Notch Severing Incoming Horizontal Wire** | Visual PNG inspection (`debug_l3.png`) + `512px pixel BFS reached=False, expected=True` on L3 schematics. | Removed oversized `#FAF9F6` `stroke-linecap="round"` halo behind bridge arch legs in `schematics.py` so horizontal wires join cleanly at `cx ± 34 px` while preserving the crisp `26 px` underpass gap centered at `cy - 34`. |
| **3** | **Decoy Vertical Wire Crossing Main Omega Rail Unintentionally** | Visual inspection of `schematics_anchor.png` (`L2 High`). | Bounded `alpha_y <= 360` and `omega_y >= 650`, and clamped decoy vertical segments strictly `>= 75 px` above `omega_y`. |
| **4** | **PyMuPDF `stroke-dasharray` Solid-Line Rendering Quirk** | Visual inspection of `geometry_anchor.png` & `charts_anchor.png` showed `stroke-dasharray` lines rendering solid. | Subdivided decoy circles (`geometry.py`) and right-axis distractor Gamma curves (`charts.py`) into explicit geometric arc/line dash segments in SVG. |
| **5** | **Gemini 4 Hydrogen Thinking-Token Budget Truncation** | Single-image vision test returned empty string `''` at `max_output_tokens=128`. | Increased `max_output_tokens=1024`, added `response_mime_type="application/json"`, and configured `ThinkingConfig(thinking_level="LOW")` for `gemini-4-*` models. |
| **6** | **Google AI Free Tier Quota Discovery (`20 RPD` / `15 RPM`) & Client Pool Deadlock** | Live benchmark probe returned HTTP `429 RESOURCE_EXHAUSTED` (`20 RPD` on `gemini-4-hydrogen`; `15 RPM` on Flash-Lite) and `HttpOptions.timeout` uses milliseconds (`35000`), not seconds. | Added per-model `asyncio.Lock` RPM pacing (`min_interval_s = 4.4s`, `<= 13.6 RPM`), thread-local `genai.Client` with `timeout=35000` ms, smart `429` `PerDay` vs `PerMinute` handling, and evaluated a `24`-triad (`72`-image) balanced live subset with **`0 / 72` API errors**. |
| **7** | **Mobile Viewport (`390 px`) Top Header Overlap** | Headless Edge screenshot audit (`studio_mobile.png`). | Switched `<header>` to `min-h-14 flex-wrap` and wrapped `#family-selector` pills cleanly (`app/static/index.html`). |

---

## Section B — Empirical Live Multimodal VLM Failure Cases (`eval_suite_v1`, 0 API Errors)

All predictions below were captured in strictly stateless single-image API calls (`data/benchmarks/live_vlm_failure_cases.json`):

1. **Counterfactual Visual Insensitivity on L4 Schematics (`gemini-3.1-flash-lite`):**
   - **Triad:** `schematics-l4-low-3a28fb6c` (`seed=heldout-v1-schematics-L4-low-r0-p0`)
   - **Ground Truth:** `Anchor=true` (solder dot), `Counterfactual=false` (1 bridge hop introduced), `Style Twin=true`
   - **Model Output:** `Anchor=true (✓)`, **`Counterfactual=true (✕)`**, `Style Twin=true (✓)` -> **`VISUAL_INSENSITIVITY`** (`same_answer_sticky=true`)
   - **Diagnosis:** Model ignored the surgical replacement of the critical solder junction with an insulated semicircular bridge hop.

2. **Style Fragility on Dual-Axis Charts (`gemini-3.1-flash-lite`):**
   - **Triads:** `charts-l1-low-db18a889` (`GT: 1, 2, 1`) and `charts-l2-low-9578819b` (`GT: 4, 3, 4`)
   - **Model Output:** Passed both `Anchor` & `Counterfactual` on Warm Paper palette (`1→2`, `4→3`), **but failed `Style Twin`** under Okabe-Ito Blue/Vermillion + Serif + reversed legend order (`predicted 2` on L1, `predicted 3` on L2) -> **`STYLE_FRAGILITY`**.

3. **Counterfactual Insensitivity on Geometric Crossings (`gemini-3.1-flash-lite`):**
   - **Triad:** `geometry-l4-low-b997c354` (`seed=heldout-v1-geometry-L4-low-r0-p0`)
   - **Ground Truth:** `Anchor=2`, `Counterfactual=1` (pivot translated past target endpoint), `Style Twin=2`
   - **Model Output:** `Anchor=2 (✓)`, **`Counterfactual=2 (✕)`**, `Style Twin=2 (✓)` -> **`VISUAL_INSENSITIVITY`** (`same_answer_sticky=true`).

4. **Asymmetric Sticky Bias & Topological Collapse on `gemini-3.5-flash-lite`:**
   - **Triads:** `schematics-l1-low-8c1491cc` (`GT: true, false, true` -> `Pred: false, false, true` -> `ASYMMETRIC_FLIP`), `schematics-l3-low-e3be8864` (`GT: true, false, true` -> `Pred: true, true, false` -> `VISUAL_INSENSITIVITY`). Across all 8 Schematic triads, `gemini-3.5-flash-lite` had **`62.5%` sticky predictions** and only **`12.5%` Triad Accuracy**.
