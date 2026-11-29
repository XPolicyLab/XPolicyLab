# PhysBrain-1.5-VLA-3B (integration review draft)

Evaluation-only integration for arx_x5 joint actions. This draft is not runnable yet:
model.py and the standalone checkpoint loader are still being extracted.
Disclosure of the necessary inference modules has been approved by the owner.
Do not submit this directory as a completed adapter.

The model implementation belongs in DeepCybo-PhysAI/PhysBrain-1.5-VLA-3B,
not in a second copy here. Current deploy.py and history.py preserve the baseline
native parallel environment stepping and episode history. No reward or success logic is modified.

Baseline contract: 32 predicted actions, execute 16, 10 denoising steps,
one fixed Gaussian trajectory per episode; 250 historical states plus current state;
initial head/current head/two wrists, absolute joint actions and continuous grippers.

Before release: add ModelTemplate adapter backed by the approved inference package,
installation and launch scripts from demo_policy, minimal deploy.yml, checkpoint assets,
and complete raw/encoded observation debug loops plus paired numerical validation.
Training is not included in this adapter. Evaluation-only acceptance must be confirmed with maintainers.
