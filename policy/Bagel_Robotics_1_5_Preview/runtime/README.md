# Bagel-Robotics-1.5-Preview inference

This package provides the model loader, checkpoint processors and single-client RoboDojo policy. The adapter and wheel pin the same model files and Wan encoders. Follow the [adapter instructions](../README.md) to download and verify them.

XPolicyLab reads the server settings from [deploy.yml](../deploy.yml).

Use the client and server from the same revision. For separate deployments, update the server first. It also accepts packets from earlier clients.

The loader honors `BAGEL_TORCH_LOAD_MMAP`, `BAGEL_LOAD_ASSIGN` and `BAGEL_LOAD_META`. Earlier settings remain valid when the corresponding Bagel variable is unset. With `BAGEL_LOAD_ASSIGN=0`, the loader copies weights into existing storage. It always assigns weights to meta tensors because they have no storage.
