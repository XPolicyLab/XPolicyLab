# TwinRUA open-source release commitment

For the RoboDojo Agent Track v1 submission, the TwinRUA contributors commit to publishing the evaluated submission within **72 hours** of the entry first appearing on the [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard). A pending-verification listing starts this release window.

The release will include the native XPolicyLab evaluator adapter, WebSocket debug loop, embedded evaluation runtime, system and user prompt templates, tool schemas, all 19 skill and reference files, installation and asset scripts, [API disclosure](submission_compliance.md) and [development and evaluation log](development_log.md). We will preserve the code and configuration used in the official run, including its prompts, skills, model settings and motion primitives. Credentials are excluded. TwinRUA has no policy-training pipeline or trained action checkpoint to publish.

## Scope and licenses

| Component | Applicable terms |
| --- | --- |
| XPolicyLab adapter code in `policy/TwinRUA/` outside `runtime/` | Apache-2.0 under [XPolicyLab/LICENSE](../../../LICENSE) |
| Embedded `twin-rua 0.2.0` in [policy/TwinRUA/runtime/](../runtime/) | MIT under [runtime/LICENSE](../runtime/LICENSE). The [upstream attribution](../runtime/twin_rua/integrations/robodojo/UPSTREAM_LICENSE) is retained. |
| Gated [facebook/sam3](https://huggingface.co/facebook/sam3) weights | Obtained separately under the upstream license and access terms |
| ARX-X5 URDF, collision configuration and meshes | Supplied through RoboDojo under the applicable upstream licenses |

The [installation guide](../INSTALLATION.md) covers ARX-X5 asset verification and SAM3 downloads. The release excludes gated weights, robot assets and the third-party model service.
