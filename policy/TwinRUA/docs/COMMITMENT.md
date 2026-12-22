# TwinRUA open-source release commitment

For the RoboDojo Agent Track v1 submission, the TwinRUA contributors commit to publishing the evaluated submission within **72 hours** of its official results appearing on the [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

The release will include the XPolicyLab WebSocket adapter, embedded evaluation runtime, system and user prompt templates, tool schemas, all 19 skill and reference files, installation and asset scripts, [API disclosure](submission_compliance.md) and [development and evaluation log](development_log.md). We will preserve the code and configuration used in the official run, including its prompts, skills, model settings and motion primitives. Credentials are excluded. TwinRUA has no policy-training pipeline or trained action checkpoint to publish.

## Scope and licenses

| Component | Applicable terms |
| --- | --- |
| XPolicyLab adapter code in `policy/TwinRUA/` outside `runtime/` | Apache-2.0 under [XPolicyLab/LICENSE](../../../LICENSE) |
| Embedded `policy/TwinRUA/runtime/` based on `twin-rua 0.2.0` at `25d8b5e` | MIT under [runtime/LICENSE](../runtime/LICENSE). The [upstream attribution](../runtime/twin_rua/integrations/robodojo/UPSTREAM_LICENSE) is retained. |
| Gated [facebook/sam3](https://huggingface.co/facebook/sam3) weights | Obtained separately under the upstream license and access terms |
| ARX-X5 URDF, collision configuration and meshes | Supplied through RoboDojo under the applicable upstream licenses |

The submission provides download and staging instructions for the external assets. It does not redistribute the gated weights, generated calibration directory or third-party model service.
