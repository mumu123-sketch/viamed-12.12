# Frozen v3 matched four-arm closeout

The preserved common Qwen3-4B SFT checkpoint1356 is the SFT arm and the sole RL initialization.
Reuse the completed ViaMed v3 final update128 checkpoint; do not initialize a new arm from ViaMed.
Train Terminal128 and Boundary128 from common SFT on the exact v3 schedule/states/reference distributions.
Seed20261091, G8, H24, lr1e-6, weight_decay0.01, clip1, KL0.02, FP32 parameters and CPU AdamW with BF16 forward are shared.
Terminal: outcome-only trajectory credit plus shared KL.
Boundary: Terminal credit plus original binary boundary credit and shared KL; no graph-pair credit.
ViaMed: original v3 outcome/boundary terms, shared KL, graph-pair weight0.1 and its frozen prefix selection.
Method-specific process supervision and extra computation are method components; report observed queries/forwards/tokens/time separately.
Do not describe total FLOPs or wall time as matched.
Final checkpoints after128 updates are selected without score-based early stopping.
Evaluate controller-off over the identical ordinary300 and single900 development tasks, catalog sequence+EOS scoring, H24.
Historical 32-step Terminal and historical128 Boundary remain archived and are not substituted for the new matched arms.
Report all single-recovery branches, premature terminal, unmet evidence obligations, truncation and unavailable actions.
All-zero composite results remain archived; they are not a main endpoint.
Task-rule safety does not establish clinical effectiveness. Locked test remains disabled.
GPU workers use shared locks and actual CUDA health checks. GPU0 and6 are allowed; known faulty1 and5 are excluded.
Allow at most two arm pipelines; start a feasible arm immediately and queue the other. On worker failure preserve artifacts; no performance-driven retries.
