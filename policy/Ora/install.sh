#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python -c "import sys; assert sys.version_info >= (3,11), 'Ora FSQ requires Python 3.11 or newer'"
python -m pip install -e ../.. 'torch>=2.7' torchvision scipy pillow 'transformers==5.16.1' 'peft>=0.21.3,<0.23' accelerate
src=.upstream/Ora
rev=851ec44c128d8507c576c1036290cf78af5b2fad
if [[ ! -d "$src/.git" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/amazon-far/Ora.git "$src"
  git -C "$src" sparse-checkout set ora/models/tokenizers/fsq
  git -C "$src" checkout --detach "$rev"
fi
test "$(git -C "$src" rev-parse HEAD)" = "$rev"
test -f "$src/ora/models/tokenizers/fsq/loader.py"
