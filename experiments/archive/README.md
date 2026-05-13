# Archive — superseded and exploratory experiments

This directory preserves earlier or exploratory experiment scripts that are not the canonical pipeline cited in the final thesis. They are kept for reproducibility of intermediate results and to document the development trajectory.

Each script may rely on data layouts, model variants, or helper functions that have since been replaced. They are not actively maintained and may require adjustments before re-running. Refer to the corresponding successors in the parent `experiments/` directory when in doubt.

Notable supersessions:

- `14_inter_intra_category_similarity_matrix_v2.py`, `18_inter_intra_category_similarity_matrix_v3.py` — superseded by the v1 matrix script (`04_*`) and the dedicated retrieval suite.
- `35_anomaly_detection.py` — superseded by `57_anomaly_detection_v2.py`, which evaluates on Anomaly-ShapeNet v2 with the current metric/model stack.
- `34_retrieval_task.py`, `37_retrieval_task_semantic_cos.py` and their plotting siblings — superseded by `47_classical_retrieval_strict.py` and the `40`–`42` retrieval scripts with measured normals.
- `38_compute_normals_for_fps_clouds.py` — superseded by `48_compute_measured_normals.py`.
- `43_retrieval_pointtransformer.py`, `54_robustness_pointtransformer.py` — Point Transformer is no longer a canonical model in the final chapters; the scripts are retained for completeness.
