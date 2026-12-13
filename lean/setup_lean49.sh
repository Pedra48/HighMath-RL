#!/usr/bin/env bash
# Setup official Lean 4 v4.9.0 + Mathlib4 v4.9.0 + REPL v4.9.0 verification project.
set -euo pipefail

WORK_DIR="${1:-/content/lean49_env}"
PROJ_DIR="${LEAN49_PROJ_DIR:-$WORK_DIR/project}"
mkdir -p "$PROJ_DIR"

echo "[1/4] Installing elan (Lean 4 toolchain manager)..."
if ! command -v "$HOME/.elan/bin/lake" >/dev/null 2>&1; then
  if [ -f /content/lean_work/elan-linux.tar.gz ]; then
    echo "Installing elan from pre-uploaded tarball..."
    mkdir -p /tmp/elan_pkg
    tar -xzf /content/lean_work/elan-linux.tar.gz -C /tmp/elan_pkg
    /tmp/elan_pkg/elan-init -y --default-toolchain none
  else
    OS_NAME="$(uname -s)"
    ARCH_NAME="$(uname -m)"
    ELAN_TAR="elan-x86_64-unknown-linux-gnu.tar.gz"
    if [ "$OS_NAME" = "Linux" ] && [ "$ARCH_NAME" = "aarch64" ]; then
      ELAN_TAR="elan-aarch64-unknown-linux-gnu.tar.gz"
    elif [ "$OS_NAME" = "Darwin" ] && [ "$ARCH_NAME" = "arm64" ]; then
      ELAN_TAR="elan-aarch64-apple-darwin.tar.gz"
    elif [ "$OS_NAME" = "Darwin" ]; then
      ELAN_TAR="elan-x86_64-apple-darwin.tar.gz"
    fi

    for attempt in 1 2 3 4 5; do
      if curl -sSfL --retry 3 --retry-delay 3 \
        "https://github.com/leanprover/elan/releases/download/v4.5.0/${ELAN_TAR}" \
        -o /tmp/elan-pkg.tar.gz; then
        mkdir -p /tmp/elan_pkg
        tar -xzf /tmp/elan-pkg.tar.gz -C /tmp/elan_pkg
        /tmp/elan_pkg/elan-init -y --default-toolchain none
        break
      fi
      echo "[warn] elan download attempt $attempt failed, retrying in 5s..."
      sleep 5
    done
  fi
fi

export PATH="$HOME/.elan/bin:$PATH"
which lake

echo "[2/4] Setting up official upstream mathlib4 @ v4.9.0 + REPL @ v4.9.0 project..."
cd "$PROJ_DIR"
cat > lean-toolchain <<'EOF'
leanprover/lean4:v4.9.0
EOF

cat > lakefile.lean <<'EOF'
import Lake
open Lake DSL

package lean_verify where
  moreLeanArgs := #["-Dpp.unicode.fun=true"]

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.9.0"

require REPL from git
  "https://github.com/leanprover-community/repl.git" @ "v4.9.0"
EOF

# Provide convenience alias symlink $WORK_DIR/mathlib4 -> $PROJ_DIR if distinct
if [ "$PROJ_DIR" != "$WORK_DIR/mathlib4" ] && [ ! -e "$WORK_DIR/mathlib4" ]; then
  ln -s "$PROJ_DIR" "$WORK_DIR/mathlib4"
fi

echo "[3/4] Fetching official prebuilt Mathlib4 v4.9.0 .olean cache & building repl..."
lake update
lake exe cache get
lake build repl

echo "[4/4] Smoke-testing lake exe repl with import Mathlib..."
python3 - <<'PY'
import json
import os
import subprocess

env = os.environ.copy()
p = subprocess.Popen(
    ["lake", "exe", "repl"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    env=env,
)
cmd = json.dumps({"cmd": "import Mathlib\ntheorem _smoke (n : Nat) : n + 0 = n := by omega"}) + "\n\n"
out, err = p.communicate(cmd, timeout=180)
print("REPL smoke out:", out.strip()[:400])
if err.strip():
    print("REPL smoke err:", err.strip()[:300])
data = json.loads(out.strip().split("\n\n")[0])
errs = [m for m in data.get("messages", []) if m.get("severity") == "error"]
assert "env" in data and not errs, f"REPL smoke failed: {data}"
print("[OK] Smoke test passed cleanly with env =", data["env"])
PY

echo "[OK] Lean 4 v4.9.0 + Mathlib4 + REPL ready at $PROJ_DIR"
