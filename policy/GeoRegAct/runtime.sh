#!/usr/bin/env bash
# Source this file once in the shell that launches eval, preprocessing or training.
: "${SLA_ROOT:?Set an absolute SLA_ROOT first}"
if [[ "$SLA_ROOT" != /* || ! -d "$SLA_ROOT/src/openpi" ]]; then
    echo "SLA_ROOT must name the GeoRegAct SLA source directory" >&2
    return 1
fi
_geo_site="$SLA_ROOT/.venv/lib/python3.11/site-packages"
export PYTHONPATH="$SLA_ROOT/src:$SLA_ROOT/packages/openpi-client/src:$_geo_site:$_geo_site/cmeel.prefix/lib/python3.11/site-packages${PYTHONPATH:+:$PYTHONPATH}"
unset _geo_site
export PYTHONNOUSERSITE=1
