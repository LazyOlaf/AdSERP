# Project Context

This file is a consolidated project memory for the AdSERP work as of 2026-03-26. It is meant to be the single place to recover the intent, status, decisions, and recommended next steps without reconstructing prior chat history.

## 1. Core Goal

The project goal is not generic GUI understanding. The intended research problem is:

- predict visual load / psychomotor friction from static screenshots,
- using behavior-grounded supervision derived from AdSERP,
- with emphasis on high-resolution, text-rich web pages,
- and ideally produce patch-level heatmaps plus a global friction score.

The stronger long-term claim is:

- screenshot-only inference,
- trained from gaze, mouse, fixation, and pupil signals,
- with generalization across unseen template families.

## 2. Current Dataset and Why It Was Chosen

The main dataset in the repo is AdSERP. It includes:

- screenshots,
- continuous gaze traces,
- mouse movement data,
- fixation data,
- pupil data,
- ad boundary metadata,
- SERP task context.

AdSERP is still the best currently available public fit for:

- screenshot + continuous gaze + mouse + fixation + pupil in one place.

Its limitation is that it is a SERP dataset. That means it may be weaker for strong split-attention claims than more complex multi-panel or dashboard-like interfaces.

Practical conclusion:

- keep AdSERP as the main grounding dataset,
- but do not overclaim split-attention strength from SERP alone,
- and if split-attention becomes the central paper contribution, add a second domain later.

## 3. Current Evaluation Protocol

The current split protocol is template-family holdout, not random split.

This is the correct protocol for the paper because it evaluates generalization across unseen layouts/templates. The code now supports:

- `--split-mode template`
- `--split-mode pid`

The default and recommended mode is `template`.

Current recorded split summary:

- 60 template families total
- 39 train families
- 13 val families
- 8 test families
- zero family leakage across splits

This is one of the strongest parts of the current setup and should be preserved.

## 4. What Has Already Been Built

The repo already contains a full feature/label/training/evaluation pipeline:

- patch extraction tables from AdSERP
- engineered patch-level behavior features
- behavior-derived heatmap targets
- equal-weight and learned-linear baselines
- neural screenshot predictor
- batch inference
- unified evaluation
- explanation utilities
- Colab helper scripts

Important project files:

- [README_PIPELINE.md](/home/faria-ahmed/BadUI/AdSERP/README_PIPELINE.md)
- [PREDICTIVE_UI_FRICTION_FRAMEWORK.md](/home/faria-ahmed/BadUI/AdSERP/PREDICTIVE_UI_FRICTION_FRAMEWORK.md)
- [CORE_LOAD_PATTERNS.md](/home/faria-ahmed/BadUI/AdSERP/CORE_LOAD_PATTERNS.md)
- [EVIDENCE_FIRST_VALIDATION_PROTOCOL.md](/home/faria-ahmed/BadUI/AdSERP/EVIDENCE_FIRST_VALIDATION_PROTOCOL.md)
- [REPRODUCE.md](/home/faria-ahmed/BadUI/AdSERP/REPRODUCE.md)
- [FREE_CLOUD_GPU.md](/home/faria-ahmed/BadUI/AdSERP/FREE_CLOUD_GPU.md)

## 5. Current Baselines and Performance Status

The main baselines include:

- `equal_weight`
- `learned_linear`
- `saliency_only`
- `click_density_only`
- `split_attention_only`
- `pupil_only`
- `mouse_only`

Best observed test performance so far:

- `equal_weight`: patch Spearman about `0.475045`
- `learned_linear`: patch Spearman about `0.412457`

Best neural result so far:

- `cogagent_vit_trackA_blend7030`: patch Spearman about `0.308651`

Interpretation:

- the current neural model is not competitive yet,
- `equal_weight` is the strongest baseline,
- `learned_linear` is the second-best practical benchmark,
- any new model must first beat `learned_linear`, then target `equal_weight`.

This is the current hard gate for claiming progress.

## 6. Current Neural Model Setup

The current training pipeline is not using a full multimodal VLM in the strong sense. The current standard Track A run uses a pretrained vision backbone and a custom prediction head.

Key points:

- one run used `google/vit-base-patch16-224-in21k`
- that model is vision-only, not a VLM
- a later run path was added for CLIP-style VLM-pretrained backbones
- but when used through the current pipeline, those models mostly act as vision encoders unless text tokens are actually passed

Important implication:

- using a VLM backbone without text input does not give full text-image relational reasoning
- if on-screen text understanding is the goal, the pipeline must explicitly use OCR or multimodal prompting

## 7. Why the Current Neural Model Is Not Enough

The main reasons it is underperforming are likely:

- generic image pretraining is not enough for high-resolution webpage semantics
- the target is still a proxy target, not a direct ground-truth cognitive load variable
- the model is heavy relative to available free GPU resources
- full multimodal advantages are not currently being used
- baselines are robust because they directly encode behavioral priors

This means:

- more epochs alone are unlikely to close the full gap,
- better model alignment is needed,
- and hybrid or OCR-aware approaches are more realistic than naive fine-tuning.

## 8. Evolution of the Feature Definitions

The engineered patch-level feature families were originally:

- split-attention transition load
- gaze regression/revisit pressure
- pupil workload elevation
- mouse hesitation/submovement density
- local path inefficiency
- fixation dwell outlier load
- transition entropy
- early distractor capture

Over time, the main concern became overlap between feature meanings, especially between split-attention and revisit pressure.

### 8.1 Revisit Pressure vs Split Attention

The initial revisit definition counted any return to a previously seen patch.

This was judged too entangled with split-attention shuttling.

The code was then changed so revisit pressure excludes certain looped revisits, and the logic evolved through three stages:

1. exclude long-jump revisits
2. then reject that and instead exclude short loops
3. finally refine it so only looped revisits over related patches are excluded

The current intended conceptual separation is:

- `split_attention_transition_load`: shuttle-like cross-patch integration burden
- `gaze_regression_revisit_pressure`: non-shuttle revisit/backtracking burden

### 8.2 Relatedness Definition

Initially, relatedness was defined behaviorally:

- two patches were related if bidirectional transitions were observed between them in the same record

This was then criticized as circular because the relation should come from the content, not from the gaze dynamics being explained.

The pipeline was extended to support content-derived patch relations instead.

## 9. OCR and Content-Based Relation Work

The repo now supports content-derived relation filtering for revisit loops.

Relevant files:

- [scripts/build_training_labels_patch_load.py](/home/faria-ahmed/BadUI/AdSERP/scripts/build_training_labels_patch_load.py)
- [scripts/build_content_patch_relations.py](/home/faria-ahmed/BadUI/AdSERP/scripts/build_content_patch_relations.py)

The relation builder now supports:

- visual similarity between screenshot patches
- OCR text extraction per patch
- text embedding similarity
- combined visual + text similarity thresholding

The current relation-source options are:

- `behavior`
- `content`

The intended usage is:

1. build content patch relations
2. rebuild labels with `--relation-source content`
3. regenerate baselines and model targets

This is an important correction because it moves the split-attention/revisit separation closer to content semantics.

## 10. Current Equations and Their Status

The project asked a critical question repeatedly:

- are these equations borrowed from prior work,
- or are they custom?

The correct answer is:

- most exact equations in the repo are custom operationalizations,
- but many component signal families are literature-grounded.

This means the method is acceptable only if written correctly.

### 10.1 What Is Acceptable

It is acceptable to say:

- these are literature-grounded operational proxies of known attention/load phenomena,
- defined at patch level for the current task,
- and validated empirically.

It is not acceptable to say:

- these exact equations come from prior work,
- or that there is a canonical webpage-load formula in the literature.

### 10.2 Stronger Literature-Backed Individual Metric Families

The strongest individual literature-backed metric families currently identified are:

- transition entropy
- dwell/fixation duration
- pupil baseline-corrected workload
- path efficiency/inefficiency style measures
- revisit/refixation counts
- split-attention style transition counts between semantically linked regions

The exact patch-level versions in the repo remain custom.

## 11. Publishability Assessment

The current state is not yet strong enough for a top-tier acceptance claim.

Main reasons:

- the main neural model does not beat the strongest baseline
- feature equations are not yet validated strongly enough
- the contribution can currently look like heuristic engineering rather than a clear method advance
- split-attention evidence on SERP alone is not maximally strong

Current honest assessment:

- promising direction
- likely not ready for CHI main / WWW main / SIGIR main / top A* in current form
- potentially strong if upgraded through better modeling and much stronger validation

Likely acceptable venues if improved:

- ETRA
- IUI
- applied or specialized HCI / IR / eye-tracking venues

## 12. Best Research Framing So Far

The cleanest current framing is:

- behavior-grounded screenshot-based UI load prediction
- under strict template-family holdout
- with interpretable patch-level signals
- and evidence-grounded feature design

If the project keeps drifting into too many custom feature claims, it becomes weaker. The stronger version is:

- a reproducible evidence-first protocol,
- with validated behavior axes,
- and a model that predicts them from screenshots.

## 13. Better Conceptual Axes Than Raw Drivers

A major conceptual refinement was reached:

- many UI drivers overlap too much
- therefore the cleaner abstraction is not a large set of design drivers
- instead, use a smaller set of behavior axes

Recommended behavior axes:

- search dispersion
- integration shuttle
- decision hesitation
- route inefficiency

Then treat visual design choices as upstream causes of those axes.

This is cleaner for a paper than directly mixing many partially overlapping drivers.

## 14. Best Model Direction for the Project

A key distinction was established:

- if you want webpage text understanding, a vision-only backbone is not enough
- a VLM backbone without text input still behaves mostly like a vision encoder

So the project needs one of:

- OCR + text embeddings + lightweight fusion
- or a true multimodal screenshot + text pipeline

### 14.1 Models Considered

These model families were discussed:

- CogAgent
- ScreenAI
- Pix2Struct
- ShowUI
- UIX-Qwen2 / MultiUI
- Qwen2-VL

### 14.2 Current Best-Fit Conclusion

The best conceptual/practical distinction reached was:

- `UIX-Qwen2` is likely the best fit among public models for webpage/UI text-rich understanding
- plain `Qwen2-VL` is the best generic base family
- `CogAgent` is stronger when the problem becomes GUI grounding or agent-like reasoning
- `ScreenAI` is conceptually excellent but less practical because official public checkpoint usability is unclear compared with other options

### 14.3 Colab Free Constraint

Important conclusion:

- models like `UIX-Qwen2` are not realistic training targets on Colab free
- they may be usable for limited inference or teacher-label generation on larger GPU
- they are not realistic as the main fine-tuning target under free Colab constraints

## 15. Practical Recommendation Under Free Colab

The most practical path under current hardware constraints is still:

1. keep AdSERP as the base dataset
2. use OCR + text embeddings + lightweight content relations
3. preserve strong baselines
4. add a small screenshot model or hybrid model rather than trying to fully fine-tune a large VLM

High-probability next-stage ideas:

- OCR + vision fusion
- hybrid prediction: `alpha * learned_linear + (1 - alpha) * neural`
- stronger validation instead of only larger model chasing

## 16. Recommended Immediate Benchmark Hierarchy

The project now has two hard targets:

1. beat `learned_linear` first
2. then beat `equal_weight`

Use these as explicit progress gates:

- Stage 1 target: patch Spearman > `0.412457`
- Stage 2 target: patch Spearman > `0.475045`

Without that, the neural contribution is not defensible.

## 17. Stronger Validation Requirements

To make the work publishable, the minimum additional evidence needed is:

- feature ablation
- sensitivity analysis of thresholds/equations
- bootstrap confidence intervals
- significance testing against baselines
- per-template-family breakdown
- clear failure-case analysis

This is not optional. Because the equations are custom operationalizations, the paper must win on rigor.

## 18. Current Best-Fit Feature Subset Idea

A more defensible initial subset was identified:

- `transition_entropy`
- `fixation_dwell_outlier_load`
- `pupil_workload_elevation`
- `local_path_inefficiency`

Reason:

- these have stronger literature support both for the phenomenon and for the general form of the metric family

Features that are useful but less cleanly grounded in exact metric form:

- split-attention transition load
- gaze regression/revisit pressure
- mouse hesitation/submovement density
- early distractor capture

This does not mean the latter are wrong. It means they need more careful justification and ablation.

## 19. Current View on Split Attention in This Project

Split attention remains a possible claim, but it should be handled carefully.

Safe claim:

- the system includes a split-attention-inspired behavior axis and proxy metric

Unsafe claim without stronger evidence:

- the system directly measures split attention as a settled construct from SERP alone

If split attention becomes the centerpiece, the project should eventually include:

- stronger content relations,
- a domain with heavier cross-region integration burden,
- and qualitative examples where the shuttle patterns clearly match the semantics.

## 20. Colab and Cloud Guidance Already Established

Operational lessons from previous work:

- Colab free is unstable and should be treated as disposable compute
- copy run artifacts to Drive frequently
- do not rely on SSH tunneling in free Colab
- use helper scripts from the repo but preserve distinct output directories for each run
- large VLM fine-tuning is not the right target for free Colab

## 21. Current Repo Additions From This Work

The following kinds of changes were already added over the course of the work:

- template-family split support
- stronger baseline generation
- multiple training improvements
- CLIP-compatible backbone routing through `vision_model`
- OCR/text-embedding content relations for revisit-loop filtering
- Colab helper scripts and docs

This means the repo already contains most of the infrastructure needed for the next phase. The limiting factor is now method choice and validation discipline, not basic plumbing.

## 22. Best Recommended Next Steps

If continuing under current constraints, the recommended order is:

1. rebuild labels using `--relation-source content`
2. regenerate baselines and confirm baseline table again
3. run a stronger lightweight model or OCR+vision fusion model
4. add a hybrid prediction with `learned_linear`
5. evaluate only on template-family holdout
6. run ablations and sensitivity checks before trying bigger models again

If larger GPU becomes available later:

1. use `UIX-Qwen2` or a related UI-specialized VLM as a teacher or multimodal encoder
2. do not jump directly into full end-to-end free-form fine-tuning without a clearer target

## 23. Short Decision Summary

If a quick restart is needed, the current project position is:

- keep AdSERP
- keep template-family split
- keep `equal_weight` and `learned_linear` as hard baselines
- do not pretend current neural results are enough
- use OCR/content semantics as the next real upgrade
- under Colab free, avoid trying to fine-tune large VLMs directly
- focus on evidence and rigor over model size

## 24. Most Important Files to Read Next

If restarting the work, read these in order:

1. [PROJECT_CONTEXT_2026-03-26.md](/home/faria-ahmed/BadUI/AdSERP/PROJECT_CONTEXT_2026-03-26.md)
2. [REPRODUCE.md](/home/faria-ahmed/BadUI/AdSERP/REPRODUCE.md)
3. [README_PIPELINE.md](/home/faria-ahmed/BadUI/AdSERP/README_PIPELINE.md)
4. [EVIDENCE_FIRST_VALIDATION_PROTOCOL.md](/home/faria-ahmed/BadUI/AdSERP/EVIDENCE_FIRST_VALIDATION_PROTOCOL.md)
5. [scripts/build_training_labels_patch_load.py](/home/faria-ahmed/BadUI/AdSERP/scripts/build_training_labels_patch_load.py)
6. [scripts/build_content_patch_relations.py](/home/faria-ahmed/BadUI/AdSERP/scripts/build_content_patch_relations.py)

## 25. Final Bottom Line

The project is still alive and worth continuing, but only if it is handled as:

- a rigor-first, evidence-grounded load prediction study,
- not as a vague search for a bigger model.

The most realistic way forward is not "find the largest VLM." It is:

- sharpen the construct,
- cleanly separate the behavior axes,
- use content-aware relations,
- preserve the protocol,
- and beat the baselines honestly.
