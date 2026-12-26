# V17 individual feedback patch

Warm-up uses each DNN's supervised ground truth. Joint cycles enable optional frozen, externally attributed counterfactual feedback. This is loss reweighting, not automatic backpropagation through Function RL or MARL.

For F1, explicitly declare target_semantics=signed_direction and use normalized labels -1, 0, +1. Directional hinge loss is differentiable and penalizes wrong sign or insufficient margin. For F2-F7 retain regression loss unless their targets are independently defined as signed_direction. Do not infer signed semantics from function names. All seven models accept optional attributed feedback.

Feedback score = clip((observed utility - verified counterfactual utility)/utility_scale,-1,1). Negative scores increase the supervised loss by at most max_feedback_multiplier. Positive scores never suppress ground truth. Set feedback_strength only after independent attribution is validated. No attribution is fabricated from trade P&L. Existing simulator does not generate counterfactuals automatically.

Each training DNN row needs unique sample_id when feedback is used. Supply models.F1.attributed_feedback and models.F1.feedback_cutoff_ms, etc. Cutoff must be no later than validation start. Feedback end must be after the sample label horizon and strictly before cutoff. Evidence must be from frozen policy and a causally valid matched counterfactual, with version and evidence ID. The converter validates declared provenance but cannot verify the underlying counterfactual experiment.

Example converter:
python -m g1.feedback_v17 --evidence evidence_F1.jsonl --function F1 --cutoff-ms 1700000000000 --utility-scale 1 --output feedback_F1.jsonl

Backend configuration example (replace paths and cutoff):
"target_semantics": "signed_direction",
"individual_loss": {"direction_weight": 1.0, "direction_margin": 1.0, "neutral_band": 0.1, "feedback_strength": 0.25, "max_feedback_multiplier": 2.0},
"attributed_feedback": "datasets/F1/feedback_F1.jsonl",
"feedback_cutoff_ms": 1700000000000

Evidence example:
{"sample_id":"s1","function":"F1","method":"verified_counterfactual","source_level":"marl","policy_version":"frozen_v1","evidence_id":"experiment_1","feedback_end_ms":1699999999000,"observed_utility":-0.5,"counterfactual_utility":0.2}

Known blockers: no real training, no automatic counterfactual generator, no verified F1 RHS-only feature registry, no human approval UI. This patch does not correct those unrelated architectural gaps. Existing F1 registry still contains LHS features and must be corrected before production. No model accuracy or profitability claim.
