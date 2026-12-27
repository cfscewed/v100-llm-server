#!/usr/bin/env bash
# v100-llm-setup.sh - set up a dual Tesla V100 local LLM server on Ubuntu 24.04.
#
# Installs, in order: NVIDIA 580 driver + CUDA 12.9 (held), the v100-power service, llama.cpp
# built for the V100 (sm_70, Volta tensor cores), two models (Qwen 3.8 27B dense and
# Qwen4 35B-A3B MoE) with vision projectors, llama-server as a service with llm-switch to
# swap models, SearXNG and Open WebUI. MTP (multi-token prediction) is on by default.
# Optional: the built-in dashboard and ARCTIC fan control.
#
# Works with 16 GB and 32 GB cards, PCIe or SXM2 (on an adapter board). The script reads the
# VRAM per card and picks the quants and KV cache to match (131,072-token context):
#   2x 16 GB  -> Qwen 3.8 Q6_K,  Qwen4 UD-Q4_K_XL, q4_0 KV cache
#   2x 32 GB  -> Qwen 3.8 Q8_0,  Qwen4 UD-Q6_K_XL, q8_0 KV cache
#
# Usage (as a normal user with sudo, NOT as root):
#   bash v100-llm-setup.sh                      # core setup (Steps 1-6), both models
#   bash v100-llm-setup.sh --models qwen4       # only Qwen4
#   bash v100-llm-setup.sh --dashboard --fans   # also Steps 7 and 8
#   bash v100-llm-setup.sh --help
#
# Safe to run again: every step checks whether it is already done. After the driver is first
# installed the script asks you to reboot; run it again afterwards and it carries on.
# Moving cards over from a P100 build? Run it on the same install: it rebuilds llama.cpp for
# sm_70 and replaces the old p100-power service.
#
# The dashboard (Step 7) ships in this repo's dashboard/ folder. Fan control (Step 8) uses
#   https://github.com/cfscewed/arctic-fan-control
set -euo pipefail

# ---------------------------------------------------------------- settings (override with flags or env)
POWER_LIMIT="${POWER_LIMIT:-}"                          # watts per card; empty = the card's default (250 PCIe, 300 SXM2)
MODEL_DIR="${MODEL_DIR:-$HOME/models}"
MODEL_REPO="${MODEL_REPO:-bartowski/Qwen3.8-27B-GGUF}"
MODEL_FILE="${MODEL_FILE:-}"                            # empty = picked from VRAM (Q6_K or Q8_0)
MMPROJ_REPO="${MMPROJ_REPO:-bowmanslayer/Qwen3.8-27B-GGUF}"
MMPROJ_FILE="${MMPROJ_FILE:-mmproj-Qwen3.8-27B-f16.gguf}"   # f16, not bf16: Volta has no native bf16
MODELS="${MODELS:-both}"                                # qwen38, qwen4 or both
DEFAULT_MODEL="${DEFAULT_MODEL:-}"                      # which one runs after setup; empty = qwen38 if installed
Q4_REPO="${Q4_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
Q4_QUANT="${Q4_QUANT:-}"                                # empty = picked from VRAM (UD-Q4_K_XL or UD-Q6_K_XL)
Q4_DIR="${Q4_DIR:-$HOME/models/Qwen4-35B-A3B}"
Q4_MMPROJ="${Q4_MMPROJ:-mmproj-F16.gguf}"
Q4_MTP_DRAFT="${Q4_MTP_DRAFT:-2}"                       # best on the P100 build was 2 for Qwen4
KV_TYPE="${KV_TYPE:-}"                                  # empty = picked from VRAM (q4_0 or q8_0)
CTX="${CTX:-131072}"
SPLIT_MODE="${SPLIT_MODE:-layer}"                       # layer (default), tensor (experimental, f16 KV only) or row (deprecated)
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp}"
CUDA_ARCH=70                                            # Volta. Do not add 60: a P100 in the same box slows every token
LLAMA_PORT=8090
WEBUI_PORT=3000
SEARXNG_PORT=8888
SERVER_REPO="${SERVER_REPO:-https://github.com/cfscewed/v100-llm-server}"   # this repo, for the dashboard files
SERVER_BRANCH="${SERVER_BRANCH:-main}"
SERVER_DIR="${SERVER_DIR:-$HOME/v100-llm-server}"
FANS_REPO="https://github.com/cfscewed/arctic-fan-control"
MTP_DRAFT="${MTP_DRAFT:-3}"                             # tokens drafted per step; 0 turns MTP off
WITH_DASHBOARD=0
WITH_FANS=0

usage() {
  sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'
  cat <<EOF

Options:
  --dashboard          also install llm-dashboard on port 8080 (Step 7)
  --fans               also install the ARCTIC fan controller driver and fanctl (Step 8)
  --power WATTS        GPU power limit per card (default: the card's own default limit)
  --models WHICH       qwen38, qwen4 or both (default $MODELS)
  --default MODEL      model that runs after setup: qwen38 or qwen4 (switch any time with llm-switch)
  --model-repo REPO    Hugging Face repo for Qwen 3.8 (default $MODEL_REPO)
  --model-file FILE    Qwen 3.8 file in that repo (default: Q6_K on 16 GB cards, Q8_0 on 32 GB)
  --qwen4-repo REPO    Hugging Face repo for Qwen4 (default $Q4_REPO)
  --qwen4-quant QUANT  Qwen4 quant (default: UD-Q4_K_XL on 16 GB cards, UD-Q6_K_XL on 32 GB)
  --qwen4-mtp-draft N  MTP tokens drafted per step for Qwen4 (default $Q4_MTP_DRAFT)
  --kv-type TYPE       KV cache type: q4_0, q8_0 or f16 (default: q4_0 on 16 GB, q8_0 on 32 GB)
  --ctx N              context length (default $CTX)
  --split MODE         split across the cards: layer, tensor (experimental, needs f16 KV) or row (default $SPLIT_MODE)
  --mtp-draft N        MTP tokens drafted per step for Qwen 3.8 (default $MTP_DRAFT; tune with mtp-bench.sh --sweep)
  --no-mtp             run both models without MTP speculative decoding
  -h, --help           show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dashboard) WITH_DASHBOARD=1 ;;
    --fans) WITH_FANS=1 ;;
    --power) POWER_LIMIT="$2"; shift ;;
    --models) MODELS="$2"; shift ;;
    --default) DEFAULT_MODEL="$2"; shift ;;
    --qwen4-repo) Q4_REPO="$2"; shift ;;
    --qwen4-quant) Q4_QUANT="$2"; shift ;;
    --qwen4-mtp-draft) Q4_MTP_DRAFT="$2"; shift ;;
    --model-repo) MODEL_REPO="$2"; shift ;;
    --model-file) MODEL_FILE="$2"; shift ;;
    --kv-type) KV_TYPE="$2"; shift ;;
    --ctx) CTX="$2"; shift ;;
    --split) SPLIT_MODE="$2"; shift ;;
    --mtp-draft) MTP_DRAFT="$2"; shift ;;
    --no-mtp) MTP_DRAFT=0; Q4_MTP_DRAFT=0 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 2 ;;
  esac
  shift
done

# ---------------------------------------------------------------- helpers
step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[32mok\033[0m  %s\n' "$*"; }
warn() { printf '    \033[33m!!\033[0m  %s\n' "$*"; }
die()  { printf '\n\033[31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" -ne 0 ] || die "Run this as your normal user (it uses sudo where needed), not as root."
. /etc/os-release
[ "${ID:-}" = ubuntu ] && [ "${VERSION_ID:-}" = "24.04" ] || warn "Written for Ubuntu 24.04; this is ${PRETTY_NAME:-unknown}. Continuing."
sudo -v || die "sudo is needed."
case "$POWER_LIMIT" in *[!0-9]*) die "--power must be a whole number of watts" ;; esac
case "$CTX" in ''|*[!0-9]*) die "--ctx must be a whole number" ;; esac
case "$KV_TYPE" in ''|q4_0|q8_0|f16) ;; *) die "--kv-type must be q4_0, q8_0 or f16" ;; esac
case "$SPLIT_MODE" in layer|row|tensor) ;; *) die "--split must be layer, row or tensor" ;; esac
case "$MODELS" in qwen38|qwen4|both) ;; *) die "--models must be qwen38, qwen4 or both" ;; esac
want() { [ "$MODELS" = both ] || [ "$MODELS" = "$1" ]; }
if [ -z "$DEFAULT_MODEL" ]; then if want qwen38; then DEFAULT_MODEL=qwen38; else DEFAULT_MODEL=qwen4; fi; fi
want "$DEFAULT_MODEL" || die "--default $DEFAULT_MODEL is not in --models $MODELS"
# upstream llama.cpp refuses a quantised KV cache in tensor mode
if [ "$SPLIT_MODE" = tensor ]; then
  case "$KV_TYPE" in ''|f16) ;; *) die "--split tensor needs an unquantised KV cache: use --kv-type f16 or leave --kv-type out" ;; esac
fi

# ---------------------------------------------------------------- preflight
step "Checking the hardware"
GPUS=$(lspci | grep -ci 'nvidia' || true)
# Tesla V100 / V100S: PCIe 16/32 GB, SXM2 16/32 GB, SXM3, DGXS, FHHL
V100S=$(lspci -nn | grep -ciE '10de:1d(b[0-8]|f[56])' || true)
P100S=$(lspci -nn | grep -ci '10de:15f[789]' || true)
[ "$GPUS" -gt 0 ] || die "No NVIDIA device on the PCIe bus. Check the cards are seated and powered."
ok "$GPUS NVIDIA PCI function(s), $V100S Tesla V100"
[ "$V100S" -ge 2 ] || warn "Expected two Tesla V100 cards. The script continues, but the settings assume two."
[ "$P100S" -eq 0 ] || warn "$P100S Tesla P100 also found. This build is sm_70 only; take the P100s out or use p100-llm-setup.sh from the p100-llm-server repo."

# ---------------------------------------------------------------- Step 1: driver and CUDA
# 580 is the last driver branch that supports Volta, and CUDA 12.x the last toolkit that
# builds for it (CUDA 13 dropped sm_70). Both get held so apt can't move past them.
step "Step 1: packages, NVIDIA 580 driver and CUDA 12.9"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  build-essential cmake git curl wget python3-pip python3-venv pipx jq >/dev/null
ok "base packages"

if ! nvidia-smi -L >/dev/null 2>&1; then
  if dpkg -l | grep '^ii  nvidia-driver-580-server' >/dev/null; then
    die "The driver is installed but nvidia-smi fails. Reboot first. If it still fails, check that Above 4G Decoding is enabled in the BIOS."
  fi
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nvidia-driver-580-server >/dev/null
  echo
  echo "NVIDIA driver installed. Reboot, then run this script again to continue:"
  echo "  sudo reboot"
  exit 0
fi
CARDS=$(nvidia-smi -L | grep -c 'GPU ' || true)
ok "driver loaded: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1), $CARDS GPU(s)"
[ "$CARDS" -ge 2 ] || warn "nvidia-smi shows $CARDS card(s). Check Above 4G Decoding in the BIOS and the power cables."

if [ ! -x /usr/local/cuda-12.9/bin/nvcc ]; then
  tmp=$(mktemp -d)
  wget -q -O "$tmp/cuda-keyring.deb" https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i "$tmp/cuda-keyring.deb" >/dev/null
  rm -rf "$tmp"
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cuda-toolkit-12-9 >/dev/null
fi
export PATH=/usr/local/cuda-12.9/bin:$PATH
grep -q 'cuda-12.9/bin' ~/.bashrc || echo 'export PATH=/usr/local/cuda-12.9/bin:$PATH' >> ~/.bashrc
ok "CUDA $(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"

# keep apt from replacing the driver or CUDA during later upgrades
mapfile -t HOLD < <(dpkg -l | awk '/^ii/ && /nvidia|cuda/ {print $2}')
[ "${#HOLD[@]}" -eq 0 ] || sudo apt-mark hold "${HOLD[@]}" >/dev/null
ok "${#HOLD[@]} NVIDIA/CUDA packages held (CUDA 13 cannot build for the V100)"

# ---------------------------------------------------------------- VRAM profile
MIN_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | head -1 | tr -d ' ')
if [ "${MIN_MIB:-0}" -ge 30000 ]; then
  PROFILE="32 GB cards"; : "${MODEL_FILE:=Qwen3.8-27B-Q8_0.gguf}"; : "${Q4_QUANT:=UD-Q6_K_XL}"; [ "$SPLIT_MODE" = tensor ] && KV_TYPE=""; : "${KV_TYPE:=q8_0}"
else
  PROFILE="16 GB cards"; : "${MODEL_FILE:=Qwen3.8-27B-Q6_K.gguf}"; : "${Q4_QUANT:=UD-Q4_K_XL}"; [ "$SPLIT_MODE" = tensor ] && KV_TYPE=""; : "${KV_TYPE:=q4_0}"
fi
PROFILE_KV=$KV_TYPE                                     # used again if tensor split has to fall back to layer
if [ "$SPLIT_MODE" = tensor ]; then
  KV_TYPE=f16
  [ "$PROFILE" = "32 GB cards" ] || warn "tensor split needs an f16 KV cache, about 4x the size of q4_0: add --ctx 32768 if a model runs out of memory"
fi
ok "profile: $PROFILE (smallest card ${MIN_MIB} MiB), KV $KV_TYPE, context $CTX"
want qwen38 && ok "  Qwen 3.8: $MODEL_FILE"
want qwen4 && ok "  Qwen4:    $Q4_QUANT from $Q4_REPO"
ok "  running after setup: $DEFAULT_MODEL"

# NVLink (SXM2 boards) or PCIe peer-to-peer between the two cards
if nvidia-smi nvlink -s 2>/dev/null | grep 'GB/s' >/dev/null; then
  ok "NVLink active between the cards: tensor split (--split tensor, experimental) is worth a try"
else
  ok "no NVLink: cards talk over PCIe (fine with the default layer split)"
fi

# ---------------------------------------------------------------- Step 2: power service
DEF_LIMIT=$(nvidia-smi --query-gpu=power.default_limit --format=csv,noheader,nounits | head -1 | cut -d. -f1 | tr -d ' ')
MAX_LIMIT=$(nvidia-smi --query-gpu=power.max_limit --format=csv,noheader,nounits | head -1 | cut -d. -f1 | tr -d ' ')
case "$DEF_LIMIT" in ''|*[!0-9]*) DEF_LIMIT=250 ;; esac
: "${POWER_LIMIT:=$DEF_LIMIT}"
case "$MAX_LIMIT" in ''|*[!0-9]*) ;; *)
  [ "$POWER_LIMIT" -le "$MAX_LIMIT" ] || { warn "$POWER_LIMIT W is above this card's maximum; using $MAX_LIMIT W"; POWER_LIMIT=$MAX_LIMIT; } ;;
esac
step "Step 2: GPU power limit (${POWER_LIMIT} W) and persistence mode"
if [ -f /etc/systemd/system/p100-power.service ]; then
  sudo systemctl disable --now p100-power >/dev/null 2>&1 || true
  sudo rm -f /etc/systemd/system/p100-power.service
  ok "removed the old p100-power service"
fi
sudo tee /etc/systemd/system/v100-power.service >/dev/null <<EOF
[Unit]
Description=V100 persistence mode and power limit
After=multi-user.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/bin/nvidia-smi -pm 1
ExecStart=/usr/bin/nvidia-smi -pl ${POWER_LIMIT}

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable v100-power >/dev/null 2>&1
sudo systemctl restart v100-power
ok "$(nvidia-smi --query-gpu=persistence_mode,power.limit --format=csv,noheader | paste -sd ';' -)"

# ---------------------------------------------------------------- Step 3: llama.cpp
step "Step 3: build llama.cpp for the V100 (sm_${CUDA_ARCH})"
if [ ! -d "$LLAMA_DIR/.git" ]; then
  git clone -q "$LLAMA_REPO" "$LLAMA_DIR"
fi
built_arch() { sed -n 's/^CMAKE_CUDA_ARCHITECTURES:[A-Z]*=//p' "$LLAMA_DIR/build/CMakeCache.txt" 2>/dev/null; }
if [ -x "$LLAMA_DIR/build/bin/llama-server" ] && [ "$(built_arch)" != "$CUDA_ARCH" ]; then
  warn "existing build is for sm_$(built_arch), not sm_${CUDA_ARCH} (a P100 build?); rebuilding (about 15 minutes)"
  mv "$LLAMA_DIR/build" "$LLAMA_DIR/build.sm$(built_arch).bak.$(date +%s)"
fi
build_llama() {
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} \
    -DCMAKE_BUILD_TYPE=Release >"$LLAMA_DIR/build.log" 2>&1 || die "cmake failed. See $LLAMA_DIR/build.log"
  # -j 4: a bare -j starts too many compilers and runs out of memory
  if ! cmake --build "$LLAMA_DIR/build" --config Release -j 4 >>"$LLAMA_DIR/build.log" 2>&1; then
    warn "build failed; removing empty object files from an interrupted build and retrying"
    find "$LLAMA_DIR/build" -name '*.o' -size 0 -delete
    cmake --build "$LLAMA_DIR/build" --config Release -j 4 >>"$LLAMA_DIR/build.log" 2>&1 \
      || die "llama.cpp build failed. See $LLAMA_DIR/build.log"
  fi
}
[ -x "$LLAMA_DIR/build/bin/llama-server" ] || build_llama
# read the whole help text first: "| grep -q" closes the pipe early, which pipefail reports as "not found"
has_flag() { local h; h=$("$LLAMA_DIR/build/bin/llama-server" --help 2>/dev/null || true); grep -q -- "$1" <<<"$h"; }
has_mtp() { has_flag draft-mtp; }
if [ "$MTP_DRAFT" != 0 ] && ! has_mtp; then
  warn "this llama.cpp build has no MTP support; updating and rebuilding (about 15 minutes)"
  git -C "$LLAMA_DIR" pull -q
  build_llama
  has_mtp || { warn "still no MTP support in this llama.cpp; continuing without it"; MTP_DRAFT=0; }
fi
ok "llama-server built at $LLAMA_DIR/build/bin/llama-server (sm_$(built_arch))"

# ---------------------------------------------------------------- Step 4: model
step "Step 4: download the models ($MODELS)"
pipx ensurepath >/dev/null 2>&1 || true
export PATH="$HOME/.local/bin:$PATH"
command -v hf >/dev/null || pipx install -q 'huggingface_hub[cli]' >/dev/null
mkdir -p "$MODEL_DIR" "$Q4_DIR"
# Every Qwen4 quant is two files: part 1 the weights, part 2 the n-gram (engram) table. llama.cpp
# is given part 1 and finds part 2 beside it, so a half-finished download must not count as done.
q4_find() { find "$Q4_DIR" -name "*-${1}[-.]*gguf" ! -name 'mmproj*' 2>/dev/null | sort | head -1; }
q4_complete() {
  local f n; f=$(q4_find "$1"); [ -n "$f" ] || return 1
  case "$f" in *-00001-of-*.gguf) ;; *-of-*.gguf) return 1 ;; *) return 0 ;; esac
  n=${f##*-of-}; n=$((10#${n%.gguf}))
  [ "$(find "$(dirname "$f")" -maxdepth 1 -name "$(basename "${f%-00001-of-*}")-*-of-*.gguf" | wc -l)" -eq "$n" ]
}
# room for what is still to be downloaded (GB, with the vision projectors)
NEED=0
if want qwen38 && [ ! -s "$MODEL_DIR/$MODEL_FILE" ]; then case "$MODEL_FILE" in *Q8_0*) NEED=$((NEED+31)) ;; *) NEED=$((NEED+25)) ;; esac; fi
if want qwen4 && ! q4_complete "$Q4_QUANT"; then case "$Q4_QUANT" in *Q6_K*) NEED=$((NEED+54)) ;; *Q8_*) NEED=$((NEED+64)) ;; *) NEED=$((NEED+38)) ;; esac; fi
FREE=$(df -BG --output=avail "$MODEL_DIR" | tail -1 | tr -dc 0-9)
[ "$NEED" -eq 0 ] || [ "$FREE" -ge $((NEED+5)) ] || die "The models need about $NEED GB and $MODEL_DIR has $FREE GB free. Free some space, or install one model with --models."
[ "$NEED" -eq 0 ] || ok "about $NEED GB to download, $FREE GB free"
if want qwen38; then
  [ -s "$MODEL_DIR/$MODEL_FILE" ] || hf download "$MODEL_REPO" --include "$MODEL_FILE" --local-dir "$MODEL_DIR"
  [ -s "$MODEL_DIR/$MMPROJ_FILE" ] || hf download "$MMPROJ_REPO" "$MMPROJ_FILE" --local-dir "$MODEL_DIR"
  [ -s "$MODEL_DIR/$MODEL_FILE" ] || die "$MODEL_FILE was not downloaded. Check the name in $MODEL_REPO on Hugging Face (--model-file)."
  ok "Qwen 3.8: $(du -h "$MODEL_DIR/$MODEL_FILE" | cut -f1)  $MODEL_FILE"
  ok "Qwen 3.8: $(du -h "$MODEL_DIR/$MMPROJ_FILE" | cut -f1)  $MMPROJ_FILE"
fi
Q4_FILE=""
if want qwen4; then
  q4_complete "$Q4_QUANT" || hf download "$Q4_REPO" --include "*-${Q4_QUANT}[-.]*" --local-dir "$Q4_DIR" || true
  if ! q4_complete "$Q4_QUANT" && [ -z "$(q4_find "$Q4_QUANT")" ] && [ "$Q4_QUANT" != UD-Q4_K_XL ]; then
    warn "$Q4_QUANT not found in $Q4_REPO; falling back to UD-Q4_K_XL"
    Q4_QUANT=UD-Q4_K_XL
    q4_complete "$Q4_QUANT" || hf download "$Q4_REPO" --include "*-${Q4_QUANT}[-.]*" --local-dir "$Q4_DIR" || true
  fi
  Q4_FILE=$(q4_find "$Q4_QUANT")
  [ -n "$Q4_FILE" ] || die "No $Q4_QUANT file came down from $Q4_REPO. Check the repo and quant names on Hugging Face (--qwen4-repo, --qwen4-quant)."
  q4_complete "$Q4_QUANT" || die "The $Q4_QUANT download is incomplete (Qwen4 needs every part). Run this script again to carry on."
  [ -s "$Q4_DIR/$Q4_MMPROJ" ] || hf download "$Q4_REPO" "$Q4_MMPROJ" --local-dir "$Q4_DIR" \
    || warn "no $Q4_MMPROJ in $Q4_REPO: Qwen4 will run without image input"
  ok "Qwen4: $(du -ch "$(dirname "$Q4_FILE")"/*"-${Q4_QUANT}"[-.]*gguf | tail -1 | cut -f1)  ${Q4_FILE#"$MODEL_DIR"/}"
fi

# ---------------------------------------------------------------- Step 5: llama-server service
# Each model's full command lives in /etc/llm-models/<name>.service. The live
# llama-server.service is a copy of one of them; llm-switch swaps it.
step "Step 5: llama-server service on 127.0.0.1:${LLAMA_PORT}"
if ! sudo test -s /etc/llama-server.env; then
  echo "LLAMA_API_KEY=$(openssl rand -hex 32)" | sudo tee /etc/llama-server.env >/dev/null
  ok "new API key written to /etc/llama-server.env (root-only; never share it)"
fi
sudo chmod 600 /etc/llama-server.env
sudo mkdir -p /etc/llm-models
# keep the unit files from an earlier install (they may have been tuned by hand)
if compgen -G '/etc/llm-models/*.service' >/dev/null || [ -f /etc/systemd/system/llama-server.service ]; then
  BK="/etc/llm-models/backup-$(date +%Y%m%d-%H%M%S)"
  sudo mkdir -p "$BK"
  for f in /etc/llm-models/*.service /etc/systemd/system/llama-server.service; do [ ! -f "$f" ] || sudo cp -p "$f" "$BK/"; done
  ok "earlier unit files saved in $BK"
fi
# a drop-in with its own ExecStart wins over the unit file, so every "switch" would run the same model
for f in /etc/systemd/system/llama-server.service.d/*.conf; do
  if [ -f "$f" ] && sudo grep -qE '^ExecStart=.' "$f"; then
    sudo mv "$f" "$f.disabled"
    warn "$f overrode the model command; renamed it to $(basename "$f").disabled"
  fi
done
MTP_qwen38=$MTP_DRAFT
MTP_qwen4=$Q4_MTP_DRAFT
model_args() {   # the model-specific part of the command line
  local spec="" mtp mm="" ot=""
  if [ "$1" = qwen38 ]; then
    mtp=$MTP_qwen38
    [ "$mtp" != 0 ] && spec=" --spec-type draft-mtp --spec-draft-n-max ${mtp}"
    printf '%s' "-m ${MODEL_DIR}/${MODEL_FILE} \\
  --mmproj ${MODEL_DIR}/${MMPROJ_FILE} \\
  -ngl 99 -sm ${SPLIT_MODE} -fa 1 -ctk ${KV_TYPE} -ctv ${KV_TYPE} \\
  -c ${CTX} -b 32768 -ub 2048 -np 1 --metrics \\
  --host 127.0.0.1 --port ${LLAMA_PORT} --api-key \${LLAMA_API_KEY}${spec}"
  else
    mtp=$MTP_qwen4
    if [ "$mtp" != 0 ]; then
      spec=" --spec-type draft-mtp --spec-draft-n-max ${mtp}"
      if has_flag --spec-draft-p-min; then spec="$spec --spec-draft-p-min 0.2"; fi
    fi
    if [ -s "$Q4_DIR/$Q4_MMPROJ" ]; then mm="
  --mmproj ${Q4_DIR}/${Q4_MMPROJ} \\"; fi
    # keep the big n-gram table (part 2 of the download) off the cards; its rows are read from disk as needed
    ot=" -ot per_layer_token_embd=CPU"
    printf '%s' "-m ${Q4_FILE} \\${mm}
  -ngl 99 -sm ${SPLIT_MODE}${ot} -fa 1 -ctk ${KV_TYPE} -ctv ${KV_TYPE} \\
  -c ${CTX} -b 32768 -ub 2048 -np 1 --metrics \\
  --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \\
  --host 127.0.0.1 --port ${LLAMA_PORT} --api-key \${LLAMA_API_KEY}${spec}"
  fi
}
model_title() { if [ "$1" = qwen38 ]; then echo "${MODEL_FILE%.gguf}"; else echo "Qwen4-35B-A3B ${Q4_QUANT}"; fi; }
write_model_unit() {
  sudo tee "/etc/llm-models/$1.service" >/dev/null <<UNIT
[Unit]
Description=llama.cpp server ($(model_title "$1"))
After=network-online.target v100-power.service

[Service]
User=${USER}
EnvironmentFile=/etc/llama-server.env
ExecStart=${LLAMA_DIR}/build/bin/llama-server \\
  $(model_args "$1")
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
UNIT
}
start_model() {
  write_model_unit "$1"
  sudo cp "/etc/llm-models/$1.service" /etc/systemd/system/llama-server.service
  echo "$1" | sudo tee /etc/llm-models/active >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl enable llama-server >/dev/null 2>&1
  sudo systemctl restart llama-server
  printf '    waiting for %s to load (about 2 minutes) ' "$1"
  for _ in $(seq 1 60); do
    code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $KEY" "http://127.0.0.1:${LLAMA_PORT}/v1/models" || true)
    [ "$code" = 200 ] && break
    printf '.'; sleep 5
  done
  echo
  [ "${code:-}" = 200 ]
}
bring_up() {   # start one model, falling back step by step until it answers
  local m=$1 mv="MTP_$1"
  start_model "$m" && return 0
  if [ "$m" = qwen4 ] && sudo journalctl -u llama-server -n 80 --no-pager 2>/dev/null | grep -iE 'unknown (model )?architecture|unknown pre-tokenizer' >/dev/null; then
    warn "this llama.cpp is too old for Qwen4; updating and rebuilding (about 15 minutes)"
    git -C "$LLAMA_DIR" pull -q
    build_llama
    start_model "$m" && return 0
  fi
  if [ "$SPLIT_MODE" != layer ]; then
    warn "$m did not start with -sm $SPLIT_MODE; trying the default layer split"
    SPLIT_MODE=layer; KV_TYPE=$PROFILE_KV
    start_model "$m" && return 0
  fi
  [ "${!mv}" != 0 ] || die "$m did not come up. Look at: journalctl -u llama-server -n 50"
  warn "$m did not start with MTP (the model file may lack the nextn heads); trying without it"
  printf -v "$mv" '%s' 0
  start_model "$m" || die "$m did not come up. Look at: journalctl -u llama-server -n 50"
}
KEY=$(sudo grep -oP '^LLAMA_API_KEY=\K.*' /etc/llama-server.env)
# load-test every installed model once, ending on the default so that is what keeps running
for m in qwen38 qwen4; do
  want "$m" || continue
  [ "$m" = "$DEFAULT_MODEL" ] && continue
  bring_up "$m"
  mv="MTP_$m"; ok "$m answers (-sm $SPLIT_MODE, MTP draft ${!mv})"
done
bring_up "$DEFAULT_MODEL"
mv="MTP_$DEFAULT_MODEL"; ok "$DEFAULT_MODEL answers and stays running (-sm $SPLIT_MODE, MTP draft ${!mv})"
# rewrite every unit with the settings that worked (a split fallback applies to all)
for m in qwen38 qwen4; do if want "$m"; then write_model_unit "$m"; fi; done
sudo cp "/etc/llm-models/$DEFAULT_MODEL.service" /etc/systemd/system/llama-server.service
sudo systemctl daemon-reload

# llm-switch: swap the live model
sudo tee /usr/local/sbin/llm-switch >/dev/null <<'SWITCH'
#!/usr/bin/env bash
# llm-switch [MODEL] - switch llama-server to another installed model (qwen38, qwen4).
# With no argument, lists the installed models and the active one.
set -euo pipefail
M=/etc/llm-models
if [ $# -eq 0 ]; then
  echo "installed: $(find "$M" -maxdepth 1 -name '*.service' -printf '%f\n' | sed 's/\.service$//' | sort | paste -sd' ')"
  echo "active:    $(cat "$M/active" 2>/dev/null || echo unknown)"
  exit 0
fi
[ -f "$M/$1.service" ] || { echo "no such model: $1 (run llm-switch to list them)"; exit 1; }
[ "$(id -u)" -eq 0 ] || exec sudo "$0" "$@"
over=$(grep -lE '^ExecStart=.' /etc/systemd/system/llama-server.service.d/*.conf 2>/dev/null || true)
[ -z "$over" ] || { echo "not switching: $over sets its own ExecStart, which overrides every model. Remove that line first."; exit 1; }
cp "$M/$1.service" /etc/systemd/system/llama-server.service
echo "$1" > "$M/active"
if [ -f /etc/llm-dashboard.env ]; then
  name=$(sed -n 's/^Description=llama.cpp server (\(.*\))$/\1/p' "$M/$1.service")
  sed -i "s|^MODEL_NAME=.*|MODEL_NAME=${name}|" /etc/llm-dashboard.env
fi
systemctl daemon-reload
systemctl restart llama-server
echo "switched to $1; the model takes about 2 minutes to load (journalctl -u llama-server -f)"
SWITCH
sudo chmod 755 /usr/local/sbin/llm-switch
ok "llm-switch installed: 'llm-switch' lists the models, 'llm-switch qwen4' switches"

# ---------------------------------------------------------------- Step 6: SearXNG and Open WebUI
step "Step 6: Docker, SearXNG and Open WebUI"
command -v docker >/dev/null || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io >/dev/null
sudo systemctl enable --now docker >/dev/null 2>&1
id -nG "$USER" | grep -qw docker || { sudo usermod -aG docker "$USER"; warn "added you to the docker group (takes effect at next login)"; }

mkdir -p "$HOME/searxng"
if ! sudo docker ps -a --format '{{.Names}}' | grep -qx searxng; then
  sudo docker run -d --name searxng --restart always -p 127.0.0.1:${SEARXNG_PORT}:8080 \
    -v "$HOME/searxng:/etc/searxng" searxng/searxng >/dev/null
fi
for _ in $(seq 1 30); do [ -s "$HOME/searxng/settings.yml" ] && break; sleep 2; done
[ -s "$HOME/searxng/settings.yml" ] || die "SearXNG did not create settings.yml. Look at: sudo docker logs searxng"
sudo chown -R "$USER:$USER" "$HOME/searxng"
S="$HOME/searxng/settings.yml"
grep -q 'ultrasecretkey' "$S" && sed -i "s/ultrasecretkey/$(openssl rand -hex 32)/" "$S"
if ! grep -qE '^\s+- json\s*$' "$S"; then
  sed -i -E '/^\s+formats:/,/^\s*[a-z_]+:/ s/^(\s+)- html\s*$/\1- html\n\1- json/' "$S"
fi
sudo docker restart searxng >/dev/null
sleep 5
if curl -s "http://127.0.0.1:${SEARXNG_PORT}/search?q=test&format=json" | jq -e .results >/dev/null 2>&1; then
  ok "SearXNG answering JSON on 127.0.0.1:${SEARXNG_PORT}"
else
  warn "SearXNG is not returning JSON. Under search: in $S set  formats: [html, json]  then: sudo docker restart searxng"
fi

# Open WebUI reads these on first start: llama-server as an OpenAI connection, SearXNG for web search.
sudo tee /etc/open-webui.env >/dev/null <<EOF
OPENAI_API_BASE_URL=http://127.0.0.1:${LLAMA_PORT}/v1
OPENAI_API_KEY=${KEY}
ENABLE_OLLAMA_API=False
ENABLE_WEB_SEARCH=True
ENABLE_RAG_WEB_SEARCH=True
WEB_SEARCH_ENGINE=searxng
RAG_WEB_SEARCH_ENGINE=searxng
SEARXNG_QUERY_URL=http://127.0.0.1:${SEARXNG_PORT}/search?q=<query>
PORT=${WEBUI_PORT}
EOF
sudo chmod 600 /etc/open-webui.env
if ! sudo docker ps -a --format '{{.Names}}' | grep -qx open-webui; then
  sudo docker run -d --name open-webui --network host --restart always --env-file /etc/open-webui.env \
    -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main >/dev/null
fi
ok "Open WebUI on port ${WEBUI_PORT}"

# ---------------------------------------------------------------- Step 7 (optional): llm-dashboard
if [ "$WITH_DASHBOARD" = 1 ]; then
  step "Step 7: llm-dashboard on port 8080"
  D="$HOME/llm-dashboard"
  # dashboard files come from this repo: next to the script, or a fresh clone if it was downloaded alone
  SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/dashboard"
  if [ ! -f "$SRC/app.py" ]; then
    if [ -d "$SERVER_DIR/.git" ]; then git -C "$SERVER_DIR" pull -q || true
    else git clone -q -b "$SERVER_BRANCH" "$SERVER_REPO" "$SERVER_DIR"; fi
    SRC="$SERVER_DIR/dashboard"
  fi
  [ -f "$SRC/app.py" ] || die "dashboard files not found in $SRC"
  mkdir -p "$D"
  for f in app.py index.html llm-dashboard.sudoers; do
    # keep a copy of any edited file from an older install
    if [ -f "$D/$f" ] && ! cmp -s "$SRC/$f" "$D/$f"; then cp "$D/$f" "$D/$f.bak.$(date +%Y%m%d-%H%M%S)"; fi
    cp "$SRC/$f" "$D/$f"
  done
  ok "dashboard files copied from $SRC to $D (chats and settings kept)"
  [ -x "$D/.venv/bin/uvicorn" ] || { python3 -m venv "$D/.venv"; "$D/.venv/bin/pip" install -q fastapi uvicorn httpx psutil pypdf python-multipart; }
  if ! sudo test -s /etc/llm-dashboard.env; then
    UNITS="llama-server,llm-dashboard,v100-power"; [ "$WITH_FANS" = 1 ] && UNITS="$UNITS,fanctl"
    sudo tee /etc/llm-dashboard.env >/dev/null <<EOF
LLAMA_API_KEY=${KEY}
LLAMA_URL=http://127.0.0.1:${LLAMA_PORT}
SEARXNG_URL=http://127.0.0.1:${SEARXNG_PORT}
MODEL_NAME=$(model_title "$DEFAULT_MODEL")
SERVICE_UNITS=${UNITS}
# optional energy plug (also: ${D}/.venv/bin/pip install python-kasa) and price per kWh:
# PLUG_IP=<plug-ip>
# TAPO_EMAIL=<your-tapo-login>
# TAPO_PASSWORD=<your-tapo-password>
# ENERGY_RATE=0.12
EOF
  else
    # an env file from a P100 install still lists p100-power
    sudo sed -i 's/\bp100-power\b/v100-power/' /etc/llm-dashboard.env
  fi
  sudo chmod 600 /etc/llm-dashboard.env
  sudo tee /etc/systemd/system/llm-dashboard.service >/dev/null <<EOF
[Unit]
Description=LLM dashboard
After=llama-server.service

[Service]
User=${USER}
WorkingDirectory=${D}
EnvironmentFile=/etc/llm-dashboard.env
ExecStart=${D}/.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8080
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF
  echo "${USER} ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff, /usr/bin/systemctl reboot, /usr/local/bin/llm-fans, /usr/local/bin/fanctl, /usr/local/sbin/llm-switch" \
    | sudo tee /etc/sudoers.d/llm-dashboard >/dev/null
  sudo chmod 440 /etc/sudoers.d/llm-dashboard
  sudo visudo -cq || { sudo rm -f /etc/sudoers.d/llm-dashboard; die "sudoers rule failed validation and was removed."; }
  sudo systemctl daemon-reload
  sudo systemctl enable llm-dashboard >/dev/null 2>&1
  sudo systemctl restart llm-dashboard
  ok "llm-dashboard running (access key = your LLAMA_API_KEY)"
fi

# ---------------------------------------------------------------- Step 8 (optional): ARCTIC fan control
if [ "$WITH_FANS" = 1 ]; then
  step "Step 8: ARCTIC fan controller driver and fanctl"
  F="$HOME/arctic-fan-control"
  if [ -d "$F/.git" ]; then git -C "$F" pull -q; else git clone -q "$FANS_REPO" "$F"; fi
  if ! modinfo arctic_fan_controller >/dev/null 2>&1; then
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq dkms "linux-headers-$(uname -r)" >/dev/null
    sudo rm -rf /usr/src/arctic-fan-controller-1.0
    sudo cp -r "$F/arctic-driver" /usr/src/arctic-fan-controller-1.0
    sudo dkms add -m arctic-fan-controller -v 1.0 >/dev/null 2>&1 || true
    sudo dkms install -m arctic-fan-controller -v 1.0 >/dev/null
  fi
  sudo modprobe arctic_fan_controller
  echo arctic_fan_controller | sudo tee /etc/modules-load.d/arctic.conf >/dev/null
  sudo install -m 755 "$F/fanctl" "$F/llm-fans" /usr/local/bin/
  sudo cp "$F/fanctl.service" /etc/systemd/system/
  sudo systemctl daemon-reload
  sudo systemctl enable fanctl >/dev/null 2>&1
  sudo systemctl restart fanctl
  fanctl detect || warn "controller not found: check its USB cable"
  ok "fanctl running. Name channels with: sudo fanctl name 1 \"GPU intake\"  (name unused ones Unused)"
fi

# ---------------------------------------------------------------- check it works
step "Checking everything"
UNITS=(v100-power llama-server docker)
[ "$WITH_DASHBOARD" = 1 ] && UNITS+=(llm-dashboard)
[ "$WITH_FANS" = 1 ] && UNITS+=(fanctl)
for u in "${UNITS[@]}"; do
  s=$(systemctl is-active "$u" || true)
  if [ "$s" = active ]; then ok "$u active"; else warn "$u is $s (journalctl -u $u -n 50)"; fi
done
nvidia-smi --query-gpu=index,name,temperature.gpu,power.limit,memory.used,memory.total --format=csv,noheader | sed 's/^/    gpu  /'
reply=$(curl -s "http://127.0.0.1:${LLAMA_PORT}/v1/chat/completions" -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":40}' \
  | jq -r '.choices[0].message.content // empty' 2>/dev/null || true)
if [ -n "$reply" ]; then ok "test chat: $reply"; else warn "test chat returned nothing (journalctl -u llama-server -n 50)"; fi

IP=$(hostname -I | awk '{print $1}')
cat <<EOF

Done.
  Open WebUI:   http://${IP}:${WEBUI_PORT}   (create the admin account on first visit)
EOF
[ "$WITH_DASHBOARD" = 1 ] && echo "  Dashboard:    http://${IP}:8080"
cat <<EOF
  API key:      sudo cat /etc/llama-server.env   (keep it private)
  Models:       llm-switch   (list)   llm-switch qwen4 / llm-switch qwen38   (switch)
  Speed test:   bash mtp-bench.sh --sweep 2 3 4   (in this repo; finds the best MTP draft on your cards)

If Open WebUI has no model listed: Admin Panel > Settings > Connections, add
http://127.0.0.1:${LLAMA_PORT}/v1 with the API key. Log out and back in once so
'docker' works without sudo.
EOF
