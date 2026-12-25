#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
hf download Amazon-FAR/Ora-BF16 --revision 88b958391af7f29bcbbd166727d104d45391b713 --local-dir checkpoints/Ora-BF16
echo '0e2b03e6a19cdfa0ba7eb0df8831ab181622934b37a345f7688bdf3a9bad6884  checkpoints/Ora-BF16/model.safetensors' | sha256sum -c -
