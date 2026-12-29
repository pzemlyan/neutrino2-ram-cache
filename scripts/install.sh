#!/bin/sh
# Install the Neutrino-2 RAM/disk prefix cache patch into an existing
# fermion-research 0.3.42 installation (e.g. inside fermion-neutrino2:latest).
# Usage: ./scripts/install.sh [TARGET_DIR]
#   TARGET_DIR defaults to /opt/fermion/lib/python3.12/site-packages/fermion/_neutrino2
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
TARGET=${1:-/opt/fermion/lib/python3.12/site-packages/fermion/_neutrino2}

if [ ! -f "$TARGET/server.py" ]; then
    echo "ERROR: $TARGET/server.py not found (wrong target or fermion version)" >&2
    exit 1
fi

# 1. Copy additive Python modules (never overwrite upstream files).
for f in batch_prefix_cache.py eviction_policies.py real_views_codec.py \
         n2rmkv1.py prefix_snap_codec.py prefix_snap_sections.py; do
    cp -p "$ROOT/fermion/_neutrino2/$f" "$TARGET/$f"
    echo "[install] $TARGET/$f"
done

# 2. Apply the 11-line diff to upstream server.py (idempotent).
if grep -q 'FERMION_BATCH_PREFIX_CACHE' "$TARGET/server.py"; then
    echo "[install] server.py already patched"
else
    patch -p1 -d "$(dirname -- "$(dirname -- "$TARGET")")" \
        < "$ROOT/patches/server_prefix_cache.diff"
    echo "[install] patched $TARGET/server.py"
fi

echo "[install] done. Enable with FERMION_BATCH_PREFIX_CACHE=1 and"
echo "[install] FERMION_BATCH_PREFIX_CODEC=fermion._neutrino2.real_views_codec:RealViewsCodec"
