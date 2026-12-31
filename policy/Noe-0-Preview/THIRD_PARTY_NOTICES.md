# Third-party notices

Noe-0-Preview combines locally developed integration code with extracted,
adapted, reimplemented, and shared implementations from multiple sources.
The file-level relationships are indexed in
[`docs/CODE_PROVENANCE.md`](docs/CODE_PROVENANCE.md). Detailed symbol-level
extraction records and private source paths remain in the maintainer audit archive.
Comparison revisions document the reviewed code; they are not claims about the
historical import commit or the direction of transfer.

## FastWAM and VPP2

- Portions of the action expert, mixture-of-transformers, Wan modules,
  scheduler, checkpoint converters, and WAM processor derive from or
  reimplement FastWAM. The reviewed public revision is
  `7faa71108368fbb3b6885649f112af607427a2d4`. Its MIT notice is retained in
  [`licenses/FastWAM-MIT.txt`](licenses/FastWAM-MIT.txt).
- Some helper and Wan implementations are shared with Video Prediction Policy
  2 (VPP2). The reviewed public revision is
  `a103a1e1784d3e45014549a82238894d3ed85959`. Its project license is retained
  in [`licenses/VPP2-MIT.txt`](licenses/VPP2-MIT.txt). Public VPP2 itself
  records FastWAM and Wan/DiffSynth lineage. An AST match is not treated as
  evidence that VPP2 is the exclusive or direct source.
- Internal source snapshots are not represented as the public VPP2 project.

## Other retained sources

- Wan and DiffSynth-derived model components retain their Apache-2.0 terms in
  [`licenses/Wan-DiffSynth-Apache-2.0.txt`](licenses/Wan-DiffSynth-Apache-2.0.txt).
- `DomainAwareLinear` is adapted from X-VLA. Its copyright/SPDX header remains
  in the source and the Apache-2.0 text is retained in
  [`licenses/X-VLA-Apache-2.0.txt`](licenses/X-VLA-Apache-2.0.txt).
- The appearance augmentation module retains its PatchWAM copyright and MIT
  notice in
  [`vendor/noe_wam/noe/licenses/PATCHWAM_DATA_MIT.txt`](vendor/noe_wam/noe/licenses/PATCHWAM_DATA_MIT.txt).
- The XPolicyLab interface license is retained in
  [`licenses/XPolicyLab.txt`](licenses/XPolicyLab.txt).
- `vendor/noe_wam/dataloader/lingbot_va_datasets/lerobot_action_processing.py`
  retains the Robbyant Team copyright and Wendi Chen's integration credit.
  The upstream pose-relative action code is covered by
  [Apache-2.0](licenses/LingBot-VA-Apache-2.0.txt). See
  [LingBot-VA's `get_relative_pose` implementation](https://github.com/Robbyant/lingbot-va/blob/7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb/wan_va/dataset/lerobot_latent_dataset.py#L55).
  Noematrix distributes its extensions to the action processor and its
  `vendor/noe_wam/utils/lingbot_va_chunking.py` helpers under the
  [PolyForm Noncommercial License 1.0.0](./LICENSE).

## Project and artifact licensing boundaries

- The [PolyForm Noncommercial License 1.0.0](./LICENSE) covers the portions
  of this repository that Noematrix owns. Third-party code retains its
  applicable licenses and notices.
- Model weights, Wan assets, datasets, simulator assets, and evaluation outputs
  are separate artifacts. A code license does not grant redistribution rights
  for those artifacts.
- Existing copyright, SPDX, and license notices in individual files take
  precedence over abbreviated provenance summaries.
