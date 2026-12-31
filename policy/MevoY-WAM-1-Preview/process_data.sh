#!/usr/bin/env bash
set -euo pipefail
root=${MEVOY_WAM_ROOT:?Set MEVOY_WAM_ROOT to the released MevoY-WAM checkout}
test "$(git -C "$root" rev-parse HEAD)" = 53aa835d601110776dad9e80e8aadd112f057b57
stage=${1:?Choose archives, native, anchors, reviews, sam2, pack, bank, or audit}
shift
case "$stage" in
  archives) script=verify_preview_archives.py ;;
  native) script=prepare_preview_data.py ;;
  anchors) script=preview_rgb_anchors.py ;;
  reviews) script=prepare_preview_reviews.py ;;
  sam2) script=generate_preview_sam2_batch.py ;;
  pack) script=pack_preview_targets.py ;;
  bank) script=build_preview_grounding_bank.py ;;
  audit) script=audit_preview_targets.py ;;
  *) echo "Unknown data-preparation stage: $stage" >&2; exit 2 ;;
esac
exec python "$root/posttrain/robotwin/$script" "$@"
