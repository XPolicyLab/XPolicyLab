# Logic-S0.5 training and inference

This package adapts [VPP2](https://github.com/roboterax/video-prediction-policy-2) for RoboDojo. The [RoboDojo joint training recipe](configs/robodojo/train_100k.yaml) and the [Logic-S0.5 Sandbox self-distillation recipe](configs/logic_s0_5/self_distill.yaml) share the trainer and use independent configurations. Both use a 36-step action horizon and a 24-step execution prefix. The [policy README](../README.md) documents data preparation, training, checkpoint export and evaluation.

[Code license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
