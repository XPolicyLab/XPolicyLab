# Shared by the installer and the policy launcher. No network access at launch.
UNI_MAPX_REV=a5d34a1daf86a85975b7449585536c23645b7920
export UNI_MAPX_ROOT="${UNI_MAPX_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/uni-mapx/$UNI_MAPX_REV}"

check_uni_mapx_runtime() {
    if [[ "$(git -C "$UNI_MAPX_ROOT" rev-parse HEAD 2>/dev/null)" != "$UNI_MAPX_REV" ]]; then
        echo "Expected Uni-MapX $UNI_MAPX_REV at $UNI_MAPX_ROOT. Run install.sh first." >&2
        return 1
    fi
    git -C "$UNI_MAPX_ROOT" diff --quiet HEAD -- policy/uni_mapx services SHA256SUMS || {
        echo "The pinned Uni-MapX runtime has local changes." >&2
        return 1
    }
    (cd "$UNI_MAPX_ROOT" && sha256sum --quiet -c SHA256SUMS)
}
