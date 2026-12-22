#!/bin/bash
# Fetches stanford_alpaca (pinned to the commit used in the paper) and applies our modifications to its train.py
# (simplified prompting, no EOS token, LoRA option, one checkpoint per epoch - see third_party/patches/stanford_alpaca_train.patch).
set -e
cd "$(dirname "$0")"
git submodule update --init third_party/stanford_alpaca
if git -C third_party/stanford_alpaca apply --reverse --check ../patches/stanford_alpaca_train.patch 2>/dev/null; then
    echo "stanford_alpaca/train.py is already patched"
else
    git -C third_party/stanford_alpaca apply ../patches/stanford_alpaca_train.patch
    echo "Patched third_party/stanford_alpaca/train.py"
fi
