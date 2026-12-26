#!/bin/bash
# Runs when a Claude Code cloud session starts: installs the locked environment
# and prints what the machine offers. Does nothing on a laptop.
[ "$CLAUDE_CODE_REMOTE" = "true" ] || exit 0
cd "$(dirname "$0")/.." || exit 1

if uv sync --locked --quiet; then
  uv run --no-sync python -c "import torch; print('torch', torch.__version__, 'ready')"
else
  echo "uv sync FAILED. Most likely cause: download.pytorch.org is not in the"
  echo "environment's Allowed domains (see CLAUDE.md, Cloud machine)."
fi
echo "cores: $(nproc), memory free: $(free -g | awk '/Mem/ {print $7 " of " $2 " GB"}'), disk free: $(df -h . | awk 'NR==2 {print $4}')"
for url in https://huggingface.co https://export.arxiv.org; do
  curl -sf -o /dev/null -m 10 "$url" && echo "reachable: $url" || echo "BLOCKED: $url"
done
exit 0
