"""VPP2 training and inference code adapted for Logic-S0.5.

Logic-S0.5 starts from a pretrained VPP2 checkpoint and uses Sandbox rollouts
for failure-guided recursive self-distillation during post-training.

Upstream: https://github.com/roboterax/video-prediction-policy-2
See LICENSE and THIRD_PARTY_NOTICES.md in model_code for source notices.
"""
