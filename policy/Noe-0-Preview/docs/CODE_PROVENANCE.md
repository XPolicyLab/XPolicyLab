# Code provenance

This file-level index identifies the retained source lineage without publishing private
checkout paths or machine-specific snapshot names. An internal extraction is **not**
attributed to public FastWAM or VPP2 solely because its implementation is similar.
The original extraction ledger, including symbol-level comparisons, original file
hashes and exact internal paths, is retained by the maintainers outside this
release. Source SHA256 values in module headers identify those original snapshots,
not the current formatted files. Existing copyright and SPDX headers take precedence.

Public comparison revisions: FastWAM `7faa71108368fbb3b6885649f112af607427a2d4`;
VPP2 `a103a1e1784d3e45014549a82238894d3ed85959`. These are
comparison revisions, not proven import commits. See
[third-party notices](../THIRD_PARTY_NOTICES.md) for upstream licenses and
redistribution boundaries.

Audit IDs remain stable; migration-only tools omitted from this release are
recorded in the private extraction ledger.

| Audit ID | Current file | Provenance classification |
| --- | --- | --- |
| F001 | `__init__.py` | FastWAM-related adaptation or reimplementation |
| F002 | `deploy.py` | FastWAM-related adaptation or reimplementation |
| F003 | `model.py` | FastWAM-related adaptation or reimplementation |
| F004 | `noe_robotwin/__init__.py` | FastWAM-related adaptation or reimplementation |
| F005 | `noe_robotwin/config.py` | FastWAM-related adaptation or reimplementation |
| F006 | `noe_robotwin/contracts.py` | FastWAM-related adaptation or reimplementation |
| F007 | `noe_robotwin/inference.py` | Noe evaluation adapter |
| F008 | `noe_robotwin/native16_data.py` | Noe RoboTwin post-training wrapper |
| F009 | `noe_robotwin/native16_engine.py` | Noe RoboTwin post-training wrapper |
| F010 | `noe_robotwin/native16_train.py` | Noe RoboTwin post-training wrapper |
| F011 | `noe_robotwin/preprocess.py` | Noe evaluation adapter |
| F013 | `noe_robotwin/train.py` | FastWAM-related adaptation or reimplementation |
| F014 | `tests/__init__.py` | FastWAM-related adaptation or reimplementation |
| F015 | `tests/test_contracts_unittest.py` | FastWAM-related adaptation or reimplementation |
| F016 | `tests/test_native_data.py` | FastWAM-related adaptation or reimplementation |
| F017 | `tests/test_portability.py` | FastWAM-related adaptation or reimplementation |
| F018 | `tests/test_preprocess_unittest.py` | FastWAM-related adaptation or reimplementation |
| F019 | `tests/test_prompt.py` | FastWAM-related adaptation or reimplementation |
| F020 | `tests/test_pruned_runtime.py` | FastWAM-related adaptation or reimplementation |
| F021 | `tests/test_training_contract.py` | FastWAM-related adaptation or reimplementation |
| F022 | `tests/test_xpl_adapter.py` | FastWAM-related adaptation or reimplementation |
| F023 | `tests/test_xpl_contract.py` | FastWAM-related adaptation or reimplementation |
| F025 | `tools/download_assets.py` | FastWAM-related adaptation or reimplementation |
| F026 | `tools/preflight.py` | FastWAM-related adaptation or reimplementation |
| F027 | `tools/prepare_local_config.py` | FastWAM-related adaptation or reimplementation |
| F028 | `tools/validate_runtime.py` | FastWAM-related adaptation or reimplementation |
| F029 | `vendor/noe_wam/dataloader/__init__.py` | Package initialization; no algorithm authorship inferred |
| F030 | `vendor/noe_wam/dataloader/lingbot_va_datasets/__init__.py` | Package description for the Noe RoboTwin action helpers |
| F031 | `vendor/noe_wam/dataloader/lingbot_va_datasets/lerobot_action_processing.py` | LingBot-VA pose-relative action processing with Noe extensions |
| F032 | `vendor/noe_wam/dataloader/wam_datasets/__init__.py` | Package initialization; no algorithm authorship inferred |
| F033 | `vendor/noe_wam/dataloader/wam_datasets/model_eef.py` | Internal Noe data integration |
| F034 | `vendor/noe_wam/dataloader/wam_datasets/text_cache.py` | Internal Noe data integration |
| F035 | `vendor/noe_wam/dataloader/wam_datasets/wam_action_transform.py` | Internal Noe data integration |
| F036 | `vendor/noe_wam/dataloader/wam_datasets/wam_processor.py` | FastWAM-related adaptation or reimplementation |
| F037 | `vendor/noe_wam/dataloader/wam_datasets/wam_video_augmentation.py` | Internal Noe data integration |
| F038 | `vendor/noe_wam/dataloader/wam_datasets/wam_video_c2r.py` | Internal Noe data integration |
| F039 | `vendor/noe_wam/dataloader/wam_datasets/wam_video_dataset.py` | Internal Noe data integration |
| F040 | `vendor/noe_wam/dataloader/wam_datasets/wam_video_geometry.py` | Internal Noe data integration |
| F041 | `vendor/noe_wam/model/modules/wam/__init__.py` | Package initialization; no algorithm authorship inferred |
| F042 | `vendor/noe_wam/model/modules/wam/action_dit.py` | FastWAM-related adaptation or reimplementation |
| F043 | `vendor/noe_wam/model/modules/wam/domain_projection.py` | X-VLA adaptation via Noe integration |
| F044 | `vendor/noe_wam/model/modules/wam/helpers/__init__.py` | Package initialization; no algorithm authorship inferred |
| F045 | `vendor/noe_wam/model/modules/wam/helpers/gradient.py` | FastWAM-related adaptation or reimplementation |
| F046 | `vendor/noe_wam/model/modules/wam/helpers/state_dict_converters.py` | FastWAM-related adaptation or reimplementation |
| F047 | `vendor/noe_wam/model/modules/wam/mot.py` | FastWAM-related adaptation or reimplementation |
| F048 | `vendor/noe_wam/model/modules/wam/schedulers/__init__.py` | Package initialization; no algorithm authorship inferred |
| F049 | `vendor/noe_wam/model/modules/wam/schedulers/scheduler_continuous.py` | FastWAM-related adaptation or reimplementation |
| F050 | `vendor/noe_wam/model/modules/wam/wan_video_dit.py` | FastWAM-related adaptation or reimplementation |
| F051 | `vendor/noe_wam/model/modules/wam/wan_video_text_encoder.py` | FastWAM-related adaptation or reimplementation |
| F052 | `vendor/noe_wam/model/modules/wam/wan_video_vae.py` | FastWAM-related adaptation or reimplementation |
| F053 | `vendor/noe_wam/noe/__init__.py` | Internal Noe integration; not public VPP2 authorship |
| F054 | `vendor/noe_wam/noe/action_path.py` | Internal Noe integration; not public VPP2 authorship |
| F055 | `vendor/noe_wam/noe/action_projection.py` | Internal Noe integration; not public VPP2 authorship |
| F056 | `vendor/noe_wam/noe/actions.py` | Internal Noe integration; not public VPP2 authorship |
| F057 | `vendor/noe_wam/noe/appearance.py` | PatchWAM and internal integration |
| F058 | `vendor/noe_wam/noe/artifacts.py` | Internal Noe integration; not public VPP2 authorship |
| F059 | `vendor/noe_wam/noe/attention.py` | Internal Noe integration; not public VPP2 authorship |
| F060 | `vendor/noe_wam/noe/augmentation.py` | Internal Noe integration; not public VPP2 authorship |
| F061 | `vendor/noe_wam/noe/checkpoint.py` | Internal Noe integration; not public VPP2 authorship |
| F062 | `vendor/noe_wam/noe/compile.py` | Noe evaluation adapter |
| F063 | `vendor/noe_wam/noe/configuration.py` | Internal Noe integration; not public VPP2 authorship |
| F064 | `vendor/noe_wam/noe/denoising_paths.py` | Internal Noe integration; not public VPP2 authorship |
| F065 | `vendor/noe_wam/noe/reference_text.py` | Internal Noe integration; not public VPP2 authorship |
| F066 | `vendor/noe_wam/noe/encoders.py` | Internal Noe integration; not public VPP2 authorship |
| F067 | `vendor/noe_wam/noe/encoding.py` | Internal Noe integration; not public VPP2 authorship |
| F068 | `vendor/noe_wam/noe/i2v.py` | Internal Noe integration; not public VPP2 authorship |
| F069 | `vendor/noe_wam/noe/identity.py` | Internal Noe integration; not public VPP2 authorship |
| F070 | `vendor/noe_wam/noe/joint.py` | Internal Noe integration; not public VPP2 authorship |
| F071 | `vendor/noe_wam/noe/model.py` | Internal Noe integration; not public VPP2 authorship |
| F072 | `vendor/noe_wam/noe/multiview.py` | Internal Noe integration; not public VPP2 authorship |
| F073 | `vendor/noe_wam/noe/normalization_recipes.py` | Internal Noe integration; not public VPP2 authorship |
| F074 | `vendor/noe_wam/noe/objective.py` | Internal Noe integration; not public VPP2 authorship |
| F075 | `vendor/noe_wam/noe/optimization.py` | Internal Noe integration; not public VPP2 authorship |
| F076 | `vendor/noe_wam/noe/prompts.py` | Internal Noe integration; not public VPP2 authorship |
| F077 | `vendor/noe_wam/noe/runtime.py` | Internal Noe integration; not public VPP2 authorship |
| F078 | `vendor/noe_wam/noe/sampling.py` | Internal Noe integration; not public VPP2 authorship |
| F079 | `vendor/noe_wam/noe/shared.py` | Internal Noe integration; not public VPP2 authorship |
| F080 | `vendor/noe_wam/noe/ti2v.py` | Internal Noe integration; not public VPP2 authorship |
| F081 | `vendor/noe_wam/noe/training.py` | Internal Noe integration; not public VPP2 authorship |
| F082 | `vendor/noe_wam/noe/video.py` | Internal Noe integration; not public VPP2 authorship |
| F083 | `vendor/noe_wam/noe/video_prediction.py` | Internal Noe integration; not public VPP2 authorship |
| F084 | `vendor/noe_wam/noe/view_fusion.py` | Internal Noe integration; not public VPP2 authorship |
| F085 | `vendor/noe_wam/training/__init__.py` | Package initialization; no algorithm authorship inferred |
| F086 | `vendor/noe_wam/training/train_wam.py` | Internal Noe data integration |
| F087 | `vendor/noe_wam/utils/__init__.py` | Package initialization; no algorithm authorship inferred |
| F088 | `vendor/noe_wam/utils/configs/config_tools.py` | Internal Noe data integration |
| F089 | `vendor/noe_wam/utils/lingbot_va_chunking.py` | Chunk-grouping utilities developed by Noe for LingBot-VA |
| F090 | `vendor/noe_wam/utils/logger.py` | Internal Noe data integration |

The frozen train/validation split retains its episode membership and sample counts.
The original absolute-root manifest SHA256 was
`5fa21a1688119d459fe2597f3e233dfc3d9a0c1fd8278eee52e36a1ad351a0e7`;
this release stores task-relative roots and relocates only the root prefix at
runtime. Numeric normalization JSON bytes remain unchanged.

The default training recipe uses the online text encoder; offline embedding
caches are not part of its frozen training or evaluation contract. Older
cache manifests and optional prompt-encoding switches from internal runs are
not supported by this release.
