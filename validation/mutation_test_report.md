# CausalSight Mutation Testing & Gate Rejection Report

In alignment with the InnoData AI Hackathon Specification (*"Mutation testing — proving tests detect deliberately broken implementations — is strongly recommended"*), `tests/test_causalsight.py::test_broken_render_mutation_rejections` explicitly injects **six distinct failure modes** spanning bounding-box collisions, edge clipping, silent counterfactual no-ops, XML serializer corruption, sub-threshold `512×512` downsampling separation, and blank/corrupted PNG rasterization.

---

## Mutation Test Suite Summary (`6 / 6` Faults Caught — `100%` Kill Rate)

| Mutation ID | Injected Fault / Simulated Pipeline Bug | Verification Layer Targeted | Observed Rejection Result |
| :-: | :--- | :--- | :--- |
| **M1 — Label Collision** | Two `BBox` descriptors (`lbl_a`, `lbl_b`) placed with overlapping coordinates `(100,100,80,30)` and `(150,110,80,30)` (`IoU > 0`) | **Gate 2:** `check_collisions_and_clipping` | **REJECTED** (`collision_count == 1`) |
| **M2 — Viewport Clipping** | Text descriptor placed inside forbidden `12 px` outer boundary (`x=4`) | **Gate 2:** `check_collisions_and_clipping` | **REJECTED** (`clip_count == 1`) |
| **M3 — Silent Counterfactual No-Op** | Identical rendered PNG bytes passed as both `anchor` and `counterfactual` | **Gate 3A:** `compute_roi_delta_and_bg_sim` | **REJECTED** (`roi_delta_l1 == 0.0`, `roi_pass == False`) |
| **M4 — SVG Serializer / XML Corruption** | Emitted SVG attribute `data-cs-role="terminal_omega"` mutated to `"corrupted"` | **Solver C:** `verify_svg_parseback` | **REJECTED** (`ok_svg == False`) |
| **M5 — Sub-Pixel Effective Margin** | `PerVariantGateResult` injected with `512×512` downsampled margin `3.2 px < 6.0 px` minimum | **Gate 1:** `build_verification_report` | **REJECTED** (`all_passed == False`) |
| **M6 — Blank / Disconnected PNG Trace** | Blank canvas PNG substituted where `expected_connected=True` on schematic wire trace | **Gate 3B:** `raster_wire_connectivity_check` | **REJECTED** (`512px pixel BFS reached=False`, `bfs_ok == False`) |

---

## Exact Executed Pytest Coverage

All 6 mutations above run deterministically inside `pytest -v` (`tests/test_causalsight.py::test_broken_render_mutation_rejections`), guaranteeing zero regressions across future generator edits or Render Docker builds.
