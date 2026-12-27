#!/usr/bin/env bash
# mtp-bench.sh - measure llama-server generation speed and MTP draft acceptance (V100 build).
#
#   bash mtp-bench.sh                 # benchmark the server as it runs now
#   bash mtp-bench.sh --sweep 1 2 3 4 # try each MTP draft count, then restore the service file
#   bash mtp-bench.sh --off           # benchmark with MTP off, then restore
#
# Sends a code, a JSON and a prose prompt and prints tokens/s and accepted/drafted tokens.
# Benchmarks whichever model is running: switch first with  llm-switch qwen38  or  llm-switch qwen4.
# Each restart reloads the model, about 2 minutes.
set -euo pipefail

URL="http://127.0.0.1:${LLAMA_PORT:-8090}"
KEY=$(sudo grep -oP '(?<=^LLAMA_API_KEY=).*' /etc/llama-server.env)
UNIT=$(systemctl show -p FragmentPath --value llama-server)

wait_up() {
  for _ in $(seq 1 60); do curl -sf "$URL/health" >/dev/null && return 0; sleep 5; done
  return 1
}

run() {
  local body
  body=$(python3 -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":400,"temperature":0.2,"chat_template_kwargs":{"enable_thinking":False}}))' "$1")
  curl -s "$URL/v1/chat/completions" -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d "$body" \
  | python3 -c 'import sys,json
t=json.load(sys.stdin)["timings"]; d=t.get("draft_n",0); a=t.get("draft_n_accepted",0)
pct=f"{100*a/d:3.0f}%" if d else "  -"
print(f"  {sys.argv[1]:6s} gen {t[\"predicted_per_second\"]:5.1f} t/s  prompt {t[\"prompt_per_second\"]:6.1f} t/s  accepted {a}/{d} {pct}")' "$2"
}

bench() {
  wait_up || { echo "== $1: server did not start"; sudo journalctl -u llama-server -n 15 --no-pager | grep -iE 'error|memory' | tail -3; return; }
  echo "== $1"
  run "hi" warmup >/dev/null
  run "Write a Python function that parses a KiCad .kicad_sym file and lists every pin number and name." code
  run "Return a JSON object for an 8-pin SOIC op amp: each pin with number, name and electrical type." json
  run "Explain in plain prose how a buck converter works and what limits its efficiency." prose
  nvidia-smi --query-gpu=memory.used --format=csv,noheader | paste -sd' ' - | sed 's/^/  vram: /'
}

restart() { sudo systemctl daemon-reload && sudo systemctl restart llama-server; }

# set_spec N : start from the saved service file; N=0 removes the MTP flags, otherwise set the draft count
# (only the count changes, so --spec-draft-p-min and the draft cache flags stay as they were)
set_spec() {
  sudo cp "$BACKUP" "$UNIT"
  if [ "$1" = 0 ]; then
    sudo sed -i -E 's/ --spec-type draft-mtp --spec-draft-n-max [0-9]+( --spec-draft-p-min [0-9.]+)?//' "$UNIT"
  elif grep -q -- '--spec-draft-n-max' "$UNIT"; then
    sudo sed -i -E "s/--spec-draft-n-max [0-9]+/--spec-draft-n-max $1/" "$UNIT"
  else
    sudo sed -i -E "s/(--api-key \\\$\{LLAMA_API_KEY\})/\1 --spec-type draft-mtp --spec-draft-n-max $1/" "$UNIT"
  fi
  restart
}

case "${1:-}" in
  --sweep|--off)
    BACKUP=$(mktemp); sudo cp "$UNIT" "$BACKUP"
    trap 'sudo cp "$BACKUP" "$UNIT"; restart; echo "service file restored"' EXIT
    if [ "$1" = --off ]; then set_spec 0; bench "MTP off"
    else shift; [ $# -gt 0 ] || set -- 1 2 3 4; for N in "$@"; do set_spec "$N"; bench "MTP draft $N"; done; fi
    ;;
  -h|--help) sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) bench "current: $(grep -oE -- '--spec-draft-n-max [0-9]+' "$UNIT" || echo 'MTP off')" ;;
esac
