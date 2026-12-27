# Dual Tesla V100 Local LLM Server: Setup Guide

A step-by-step guide to running Qwen 3.8 27B and Qwen4 35B-A3B on two Tesla V100 cards (16 GB or 32 GB) with llama.cpp, Open WebUI, local web search and a live dashboard, on Ubuntu 24.04. `v100-llm-setup.sh` does all of this for you; this guide explains each step and lets you do it by hand.

This is the V100 port of the original dual-P100 guide in [p100-llm-server](https://github.com/cfscewed/p100-llm-server). Speed figures quoted below were measured on the P100 build; expect V100s to be faster (900 vs 732 GB/s memory bandwidth, plus tensor cores for prompt processing) and measure your own with `mtp-bench.sh`.

## What you end up with

One Ubuntu box that runs a 27B model fully on GPU, with a 131,072-token context, image input, web search and a ChatGPT-style web UI on your LAN. The P100 build generated about 34 to 44 tokens/s with MTP turned on (about 20 without it); V100s should beat that.

| Service | Port | What it does |
| --- | --- | --- |
| `llama-server` (llama.cpp) | 8090 (localhost only) | Runs the model; OpenAI-compatible API protected by an API key |
| Open WebUI | 3000 | Chat UI for everyone on the LAN |
| SearXNG | 8888 (localhost only) | Private meta search engine used for web answers |
| Dashboard (optional) | 8080 | Chat plus live GPU, system, power and fan stats, with ARCTIC fan control |
| `v100-power` | none | Sets the GPU power limit and persistence mode at boot |

Replace `<server-ip>` in the commands below with your machine's LAN address, and run everything as a normal user with sudo.

## Get the files

This repository holds the setup script, `mtp-bench.sh` and the dashboard (`dashboard/`, Step 7). Fan control (Step 8) lives in its own repository; clone it only if you have the ARCTIC controller.

| Repository | What it holds | Clone to | Step |
| --- | --- | --- | --- |
| this repo | `v100-llm-setup.sh`, `mtp-bench.sh`, `dashboard/` (`app.py`, `index.html`, sudoers example) | `~/v100-llm-server` | all, 7 |
| [arctic-fan-control](https://github.com/cfscewed/arctic-fan-control) | ARCTIC driver with DKMS config, `fanctl`, `fanctl.service`, `llm-fans` | `~/arctic-fan-control` | 8 |

```bash
sudo apt install -y git
git clone https://github.com/cfscewed/v100-llm-server ~/v100-llm-server
git clone https://github.com/cfscewed/arctic-fan-control ~/arctic-fan-control
```

## Hardware

The key requirement is two PCIe slots that can each run at x8 or better; the CPU barely matters because the GPUs do the generating.

### Suggested build

| Part | Suggested | Notes |
| --- | --- | --- |
| GPUs | 2x NVIDIA Tesla V100, 16 GB or 32 GB | PCIe cards, or SXM2 modules on SXM2-to-PCIe adapter boards; passive datacenter cards |
| Motherboard | e.g. ASUS ROG Strix Z390-E Gaming (the P100 reference board) | Two x16 slots that split to x8/x8. Avoid boards whose second slot runs at x4 |
| CPU | Any 4-thread CPU | Any supported chip works |
| RAM | 16 GB plus 4 GB swap; 32 GB for the Q8_0 model | The model sits in VRAM, so RAM has little effect on speed once loaded |
| Disk | 250 GB SSD | Both models take 62 GB (16 GB cards) or 83 GB (32 GB cards) |
| PSU | 750 W 80+ Gold; 850 W for SXM2 at 300 W | Two cards at 250 W plus the system |
| Power adapters | V100 PCIe: 2x PCIe 8-pin to EPS 8-pin | Like the P100, the V100 PCIe takes a CPU-style 8-pin EPS plug. SXM2 adapter boards vary: use the plug the board asks for |
| Cooling | Case fans driven by a PWM fan hub | The cards have no fans of their own (see Step 8) |

**Which VRAM size?** With 2x 16 GB the script uses the same files as the P100 build: Q6_K weights and a 4-bit KV cache. With 2x 32 GB (64 GB) the script switches to Q8_0 weights and an 8-bit KV cache, which is close to the full-precision model, and still leaves room.

**PCIe or SXM2?** PCIe cards drop straight in and talk over PCIe Gen3 x8 through the CPU, which is fine with the default layer split. SXM2 modules on a dual adapter board can be linked with NVLink (about 300 GB/s between the cards instead of about 8 GB/s); then tensor split can pay off (see Speed, at the end). Check with `nvidia-smi nvlink -s` and `nvidia-smi topo -m` (`NV1`/`NV2` between GPU0 and GPU1 means NVLink).

A third, slower card (for example a GTX 1050, or a leftover P100) would drag every token down to its memory speed, so don't mix one in.

### BIOS settings

- **Above 4G Decoding: Enabled.** Each V100 needs a 16 or 32 GB memory window (BAR1); without this the cards do not show up properly.
- Re-Size BAR: leave as is. Volta cards don't use it.
- After boot, `sudo lspci -vv | grep -i 'region 1'` should show `[size=16G]` or `[size=32G]` for each card.

### Power

- The V100 PCIe defaults to 250 W and accepts limits from 100 W up; SXM2 modules default to 300 W.
- Generation is limited by memory bandwidth, so a cap of about 200 W per card costs little on chat speed and mostly slows long prompts. Measure with `mtp-bench.sh` before and after.

## Step 1: Ubuntu, NVIDIA driver and CUDA

Install Ubuntu 24.04, then the NVIDIA 580 server driver and the CUDA 12.9 toolkit, and pin them. For the V100 the pinning is not optional: **580 is the last driver branch that supports Volta, and CUDA 13 dropped `sm_70`**, so an unpinned upgrade leaves you with a driver that can't see the cards or a compiler that can't build for them.

```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y build-essential cmake git curl python3-pip python3-venv

# NVIDIA driver (reference build: 580.178.04)
sudo apt install -y nvidia-driver-580-server
sudo reboot
```

After the reboot, `nvidia-smi` should list both Tesla V100 cards. Then add NVIDIA's CUDA repository and the 12.9 toolkit:

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit-12-9
echo 'export PATH=/usr/local/cuda-12.9/bin:$PATH' >> ~/.bashrc && source ~/.bashrc
nvcc --version     # should report release 12.9

# stop apt from swapping the driver or CUDA underneath you
sudo apt-mark hold $(dpkg -l | awk '/^ii/ && /nvidia|cuda/ {print $2}')
```

The CUDA version printed by `nvidia-smi` follows the driver, not the toolkit; that's normal.

## Step 2: GPU power limit and persistence

A small boot-time service turns on persistence mode (so the cards don't drop to idle clocks between requests) and sets the power limit per card. 250 W is the V100 PCIe default; use 300 for SXM2, or lower to save power.

```bash
# coming from a P100 build? remove the old service first
sudo systemctl disable --now p100-power 2>/dev/null; sudo rm -f /etc/systemd/system/p100-power.service

sudo tee /etc/systemd/system/v100-power.service >/dev/null <<'EOF'
[Unit]
Description=V100 persistence mode and power limit
After=multi-user.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/bin/nvidia-smi -pm 1
ExecStart=/usr/bin/nvidia-smi -pl 250

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now v100-power
nvidia-smi --query-gpu=index,persistence_mode,power.limit --format=csv
```

You should see both cards with persistence `Enabled` and a 250 W limit. Generation speed is limited by memory bandwidth, not power, so a lower cap mostly slows long prompts.

## Step 3: Build llama.cpp for the V100

Build upstream llama.cpp with CUDA for compute capability 7.0 (Volta). That turns on the tensor-core (MMA) kernels for FP16 matrix maths and flash attention that the P100 never had. Use `-j 4`: a bare `-j` starts too many compilers and runs out of memory.

```bash
cd ~
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 4
ls build/bin/llama-server && echo built
grep CMAKE_CUDA_ARCHITECTURES build/CMakeCache.txt    # should say 70
```

Build for `70` only. Adding `60` as well makes a bigger, slower build and doesn't help, because a P100 in the same box would slow every token anyway.

**Coming from a P100 build?** The old `sm_60` binary only runs on a V100 by JIT-compiling at startup, and it skips the Volta tensor-core kernels. Move it aside and build again: `mv ~/llama.cpp/build ~/llama.cpp/build.sm60.bak`, then the two `cmake` lines above. The P100-optimised fork used on the P100 reference build (branch `p100-optimizations`) is tuned for Pascal; use upstream llama.cpp on the V100.

**If linking fails** with undefined `ggml_vec_dot_*` symbols, an interrupted build left empty object files behind. Delete them and build again:

```bash
find build -name '*.o' -size 0 -delete
cmake --build build --config Release -j 4
```

## Step 4: Download the model

You need two files in `~/models`: a quant of Qwen 3.8 27B and its vision projector (under 1 GB), which lets the model read images. Pick the quant by VRAM:

| Cards | File | Size | KV cache (Step 5) |
| --- | --- | --- | --- |
| 2x 16 GB | `Qwen3.8-27B-Q6_K.gguf` | 23.9 GB | `q4_0` |
| 2x 32 GB | `Qwen3.8-27B-Q8_0.gguf` | about 29 GB | `q8_0` |

| File | Hugging Face source |
| --- | --- |
| the model quant above | `bartowski/Qwen3.8-27B-GGUF` |
| `mmproj-Qwen3.8-27B-f16.gguf` | `bowmanslayer/Qwen3.8-27B-GGUF` |

Use the **f16** projector, not a bf16 one: Volta has no native bf16 support.

```bash
sudo apt install -y pipx && pipx ensurepath && source ~/.bashrc
pipx install 'huggingface_hub[cli]'
mkdir -p ~/models

hf download bartowski/Qwen3.8-27B-GGUF Qwen3.8-27B-Q6_K.gguf --local-dir ~/models     # 32 GB cards: Qwen3.8-27B-Q8_0.gguf
hf download bowmanslayer/Qwen3.8-27B-GGUF mmproj-Qwen3.8-27B-f16.gguf --local-dir ~/models
ls -lh ~/models
```

On 2x 16 GB, Q6_K fits with room for the full context once the KV cache is quantised (Step 5); a larger quant will not fit in 32 GB with a long context. On 2x 32 GB, Q8_0 with an 8-bit KV cache uses well under half of the 64 GB.

## Step 5: Run llama-server as a service

llama-server listens only on localhost with an API key, and systemd starts it at boot. Make the key on the server and keep it there; never paste it into Discord.

```bash
# 1. API key, readable by root only
echo "LLAMA_API_KEY=$(openssl rand -hex 32)" | sudo tee /etc/llama-server.env >/dev/null
sudo chmod 600 /etc/llama-server.env

# 2. service (runs as you; paths use your home folder)
sudo tee /etc/systemd/system/llama-server.service >/dev/null <<EOF
[Unit]
Description=llama.cpp server (Qwen3.8-27B)
After=network-online.target v100-power.service

[Service]
User=$USER
EnvironmentFile=/etc/llama-server.env
ExecStart=$HOME/llama.cpp/build/bin/llama-server \\
  -m $HOME/models/Qwen3.8-27B-Q6_K.gguf \\
  --mmproj $HOME/models/mmproj-Qwen3.8-27B-f16.gguf \\
  -ngl 99 -sm layer -fa 1 -ctk q4_0 -ctv q4_0 \\
  -c 131072 -b 32768 -ub 2048 -np 1 --metrics \\
  --host 127.0.0.1 --port 8090 --api-key \${LLAMA_API_KEY} \\
  --spec-type draft-mtp --spec-draft-n-max 3
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now llama-server
journalctl -u llama-server -f     # wait for the model to finish loading, then Ctrl+C
```

| Flag | Why |
| --- | --- |
| `-ngl 99` | Put every layer on the GPUs |
| `-sm layer` | Split the model across both cards by layer |
| `-fa 1` | Flash attention, needed for the quantised KV cache; runs on the tensor cores on Volta |
| `-ctk q4_0 -ctv q4_0` | 4-bit KV cache, so the full 131,072-token context fits on 2x 16 GB. On 2x 32 GB use `q8_0` (and the Q8_0 model in `-m`) |
| `-c 131072 -b 32768 -ub 2048` | Context size and prompt batch sizes |
| `-np 1` | One request at a time, so the whole context goes to it |
| `--metrics` | Lets the dashboard count tokens and speed per model |
| `--mmproj` | Vision projector, so the model can read images |
| `--spec-type draft-mtp --spec-draft-n-max 3` | MTP: the model's built-in heads draft 3 tokens ahead (see below) |

The model takes about 1 min 45 s to load. Until then the API answers 503 "Loading model". If the service won't start, check that your llama.cpp build knows MTP (next section); to run without it, delete the `--spec-type …` line.

## Faster generation with MTP

Qwen 3.8 was trained with **multi-token prediction (MTP)** heads, and the GGUF keeps them: they are the `nextn` tensors in the load log. Without the MTP flags llama-server loads them and ignores them; with the flags above it uses them. If the server says the file is missing, change the `-m` line to the quant you downloaded. No extra download, and nothing changes in Open WebUI, the dashboard or anything else that calls the API.

**How it works:** every token normally takes one full pass over all 27B weights, and that pass is limited by memory bandwidth. With MTP the small heads guess the next few tokens and the full model checks all the guesses in one pass, which costs about the same as generating one token. Every correct guess is a free token. A wrong guess is thrown away, so the answers are the same as without MTP.

**Check your build supports it.** MTP needs a recent llama.cpp. You want `draft-mtp` in the first command's output and a non-zero count from the second:

```bash
~/llama.cpp/build/bin/llama-server --help | grep -o 'draft-mtp'
sudo journalctl -u llama-server -b | grep -ci nextn
```

If `draft-mtp` is missing, update and rebuild, then restart:

```bash
git -C ~/llama.cpp pull
cmake --build ~/llama.cpp/build --config Release -j 4
sudo systemctl restart llama-server
```

**Results on the P100 reference build** (Qwen 3.8, layer split, tokens/s, 400-token answers), as a baseline to compare your V100s against:

| Prompt | MTP off | Draft 2 | **Draft 3** | Draft 4 | Accepted at 3 |
| --- | --- | --- | --- | --- | --- |
| Code | 20.0 | 35.6 | **37.2** | 35.4 | 71% |
| JSON | 20.0 | 40.8 | **44.4** | 49.0 | 88% |
| Prose | 20.0 | 34.4 | **33.8** | 30.8 | 62% |

On the P100, draft 3 was the best all-round value and draft 4 won only on JSON. The V100's tensor cores make the verify pass cheaper, so a higher draft count may win on your cards: sweep 2 3 4 and keep the best. Prompt processing drops about 5%, and VRAM barely moves (about 14.8 and 15.1 GB used of 16 GB at the full context). MTP only pays off for one request at a time, which is another reason for `-np 1`.

**Measure it yourself** with `mtp-bench.sh` from this repo:

```bash
cd ~/v100-llm-server
bash mtp-bench.sh                 # speed and acceptance as it runs now
bash mtp-bench.sh --off           # compare with MTP off
bash mtp-bench.sh --sweep 2 3 4   # try several draft counts
```

It prints a line per prompt like `json gen 44.4 t/s  prompt 43.1 t/s  accepted 253/288 88%`. `--off` and `--sweep` put the service file back when they finish. To keep a different draft count:

```bash
sudo sed -i -E 's/--spec-draft-n-max [0-9]+/--spec-draft-n-max 4/' /etc/systemd/system/llama-server.service
sudo systemctl daemon-reload && sudo systemctl restart llama-server
```

If the server runs out of memory at start, change `-c 131072` to `-c 65536` in the same file and restart.

## Step 5b: Add Qwen4 and switch between models

Qwen4 35B-A3B is a mixture-of-experts model: 35B weights, but only about 3B are used per token, so it generates faster than the dense Qwen 3.8 27B (on the P100 build, with its P100-only fork: 46 t/s prose and 58 t/s code, against 38 t/s prose). Both run on port 8090, one at a time.

**Download** Unsloth's dynamic quant: `UD-Q4_K_XL` on 2x 16 GB, `UD-Q6_K_XL` on 2x 32 GB. It comes in two files, and both are needed: part 1 holds the weights and part 2 an n-gram lookup table. Together they are 36.2 GB (UD-Q4_K_XL) or 52.2 GB (UD-Q6_K_XL). Give llama.cpp the path of part 1; it finds part 2 beside it.

```bash
mkdir -p ~/models/Qwen4-35B-A3B
hf download unsloth/Qwen4-35B-A3B-GGUF --include '*-UD-Q4_K_XL-*' --local-dir ~/models/Qwen4-35B-A3B
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf --local-dir ~/models/Qwen4-35B-A3B
ls ~/models/Qwen4-35B-A3B/UD-Q4_K_XL/
```

Qwen4 needs a llama.cpp new enough to know its architecture. If the server log says `unknown model architecture`, run `git -C ~/llama.cpp pull` and rebuild (Step 3).

**One unit file per model.** Keep each model's full command in `/etc/llm-models`, and copy the one you want over `llama-server.service`:

```bash
sudo mkdir -p /etc/llm-models
sudo cp /etc/systemd/system/llama-server.service /etc/llm-models/qwen38.service

Q4=$(ls ~/models/Qwen4-35B-A3B/UD-Q4_K_XL/*-00001-of-*.gguf)
sudo tee /etc/llm-models/qwen4.service >/dev/null <<EOF
[Unit]
Description=llama.cpp server (Qwen4-35B-A3B UD-Q4_K_XL)
After=network-online.target v100-power.service

[Service]
User=$USER
EnvironmentFile=/etc/llama-server.env
ExecStart=$HOME/llama.cpp/build/bin/llama-server \\
  -m $Q4 \\
  --mmproj $HOME/models/Qwen4-35B-A3B/mmproj-F16.gguf \\
  -ngl 99 -sm layer -ot per_layer_token_embd=CPU -fa 1 -ctk q4_0 -ctv q4_0 \\
  -c 131072 -b 32768 -ub 2048 -np 1 --metrics \\
  --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \\
  --host 127.0.0.1 --port 8090 --api-key \${LLAMA_API_KEY} \\
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.2
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
```

| Flag | Why |
| --- | --- |
| `-ot per_layer_token_embd=CPU` | Keeps Qwen4's n-gram table off the cards. llama.cpp reads its rows from disk as they are needed, so it doesn't have to fit in RAM either |
| `--jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0` | Qwen4's chat template and its recommended sampling for thinking mode |
| `--spec-draft-n-max 2 --spec-draft-p-min 0.2` | Best MTP draft for Qwen4 on the P100 build; `p-min` stops drafting when the model is unsure |

On 32 GB cards use the `UD-Q6_K_XL` folder and `-ctk q8_0 -ctv q8_0`.

**Switch** with `llm-switch`, which the setup script installs to `/usr/local/sbin`. By hand it is just:

```bash
echo qwen4 | sudo tee /etc/llm-models/active
sudo cp /etc/llm-models/qwen4.service /etc/systemd/system/llama-server.service
sudo systemctl daemon-reload && sudo systemctl restart llama-server
```

If the same model keeps running after a switch, look in `/etc/systemd/system/llama-server.service.d/`: a drop-in there with its own `ExecStart` overrides whatever you copy.

Open WebUI needs no change: it talks to port 8090 whichever model is behind it. The dashboard (Step 7) reads `/etc/llm-models` and shows a model picker next to Send; picking one runs `sudo -n /usr/local/sbin/llm-switch <model>`, which is why `llm-switch` is in the dashboard's sudoers rule.

## Step 6: Web search (SearXNG) and Open WebUI

Both run in Docker. SearXNG stays on localhost; Open WebUI uses the host network so it can reach llama-server and SearXNG on 127.0.0.1, and serves the chat UI on port 3000.

**Docker**

```bash
sudo apt install -y docker.io
sudo usermod -aG docker $USER     # log out and back in after this
```

**SearXNG**

```bash
mkdir -p ~/searxng
docker run -d --name searxng --restart always -p 127.0.0.1:8888:8080 \
  -v ~/searxng:/etc/searxng searxng/searxng
sleep 10 && sudo chown -R $USER:$USER ~/searxng    # the container creates settings.yml as root
sed -i "s/ultrasecretkey/$(openssl rand -hex 32)/" ~/searxng/settings.yml
nano ~/searxng/settings.yml       # under search:, set   formats: [html, json]
docker restart searxng
curl -s 'http://127.0.0.1:8888/search?q=test&format=json' | head -c 200; echo
```

The last command should print JSON. A 403 means the `json` format isn't enabled yet.

**Open WebUI**

```bash
docker run -d --name open-webui --network host --restart always -e PORT=3000 \
  -v open-webui:/app/backend/data ghcr.io/open-webui/open-webui:main
```

Open `http://<server-ip>:3000`, create the admin account, then in **Admin Panel → Settings**:

1. **Connections:** add an OpenAI API connection with URL `http://127.0.0.1:8090/v1` and the key from `sudo cat /etc/llama-server.env`. Turn the Ollama connection off; otherwise it logs harmless connection errors.
2. **Web Search:** enable it, engine `searxng`, query URL `http://127.0.0.1:8888/search?q=<query>`.
3. **Models:** open the Qwen model and turn on Web Search as a default feature if you want it on for every chat.

## Step 7 (optional): Custom dashboard

A small dashboard on port 8080: a chat page plus a live status panel. It is two files, `app.py` (FastAPI) and `index.html`, in this repository's `dashboard/` folder. `v100-llm-setup.sh --dashboard` does everything below. Open WebUI alone is enough if you don't want it.

| Feature | Detail |
| --- | --- |
| Chat | Server-side chat history, Markdown answers, live tokens/s while it writes, file and image attachments (PDF text extracted on the server) |
| Web search | The model decides per message whether it needs the web, then searches SearXNG and reads the top pages; sources shown under each answer |
| GPU and system | Temperature, power and VRAM per card; CPU, RAM, disk, uptime and how the last shutdown happened; model status and context in use |
| Services | `systemctl` state of the units you list in `SERVICE_UNITS` |
| Fans | ARCTIC controller channels (name, Auto or a fixed %) when `fanctl` is running (Step 8), motherboard fan speeds, Max/Auto for all fans |
| Power and cost | Optional: wall power from a TP-Link Tapo/Kasa energy plug, priced at your `ENERGY_RATE` per kWh |
| Model switch | Model picker next to Send (runs `llm-switch`), plus tokens and speed per model |
| Controls | Restart and shutdown buttons |

Copy the files out of the repository into `~/llm-dashboard` (chats are saved there), then set it up:

```bash
mkdir -p ~/llm-dashboard
cp ~/v100-llm-server/dashboard/{app.py,index.html,llm-dashboard.sudoers} ~/llm-dashboard/
cd ~/llm-dashboard
python3 -m venv .venv
.venv/bin/pip install fastapi uvicorn httpx psutil pypdf python-multipart
# only for an energy plug:  .venv/bin/pip install python-kasa

KEY=$(sudo grep -oP '^LLAMA_API_KEY=\K.*' /etc/llama-server.env)
sudo tee /etc/llm-dashboard.env >/dev/null <<EOF
LLAMA_API_KEY=$KEY
LLAMA_URL=http://127.0.0.1:8090
MODEL_NAME=Qwen3.8-27B Q6_K
SERVICE_UNITS=llama-server,llm-dashboard,v100-power,fanctl
# optional energy plug and price per kWh:
# PLUG_IP=<plug-ip>
# TAPO_EMAIL=<your-tapo-login>
# TAPO_PASSWORD=<your-tapo-password>
# ENERGY_RATE=0.12
EOF
sudo chmod 600 /etc/llm-dashboard.env

sudo tee /etc/systemd/system/llm-dashboard.service >/dev/null <<EOF
[Unit]
Description=LLM dashboard
After=llama-server.service

[Service]
User=$USER
WorkingDirectory=$HOME/llm-dashboard
EnvironmentFile=/etc/llm-dashboard.env
ExecStart=$HOME/llm-dashboard/.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8080
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload && sudo systemctl enable --now llm-dashboard
```

Open `http://<server-ip>:8080`; the page asks once for an access key, which is your `LLAMA_API_KEY` (set `DASH_KEY` in the env file to use a different one).

The restart, shutdown, fan and model buttons run commands with `sudo`, so they need a rule that allows exactly those commands without a password:

```bash
echo "$USER ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff, /usr/bin/systemctl reboot, /usr/local/bin/llm-fans, /usr/local/bin/fanctl, /usr/local/sbin/llm-switch" \
  | sudo tee /etc/sudoers.d/llm-dashboard
sudo chmod 440 /etc/sudoers.d/llm-dashboard && sudo visudo -c
```

## Step 8 (optional): Fan control with an ARCTIC controller

V100s have no fans and are built for server airflow, so a desktop case needs fans pushing air straight through the cards' heatsinks. The reference build drives them from an ARCTIC 10-port PWM fan controller (USB ID `3904:f001`), which speeds the fans up as the hottest GPU warms. The files are in the `arctic-fan-control` repository (see Get the files).

| File | What it is |
| --- | --- |
| `arctic-driver/` (`arctic_fan_controller.c`, `Makefile`, `dkms.conf`) | Linux driver: exposes each channel's RPM and PWM under `/sys/class/hwmon` |
| `fanctl` | Control script and daemon: GPU temperature curve, channel names, manual speeds |
| `fanctl.service` | Runs `fanctl daemon` at boot |
| `llm-fans` | Sets the motherboard fans to Max or Auto (skips the ARCTIC controller) |

No ARCTIC controller? Run case fans at a fixed high speed and skip to the temperature check at the end.

**1. Install the driver with DKMS** (rebuilt automatically on every kernel update). If `modinfo arctic_fan_controller` already finds a driver, skip this.

```bash
sudo apt install -y dkms linux-headers-$(uname -r)
sudo cp -r ~/arctic-fan-control/arctic-driver /usr/src/arctic-fan-controller-1.0
sudo dkms add -m arctic-fan-controller -v 1.0
sudo dkms install -m arctic-fan-controller -v 1.0
sudo modprobe arctic_fan_controller
echo arctic_fan_controller | sudo tee /etc/modules-load.d/arctic.conf
```

**2. Install `fanctl`, `llm-fans` and the service.**

```bash
sudo install -m 755 ~/arctic-fan-control/fanctl ~/arctic-fan-control/llm-fans /usr/local/bin/
sudo cp ~/arctic-fan-control/fanctl.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now fanctl
fanctl detect                     # lists the 10 channels and their RPM
```

**3. Name your channels** so the dashboard shows them; channels named `Unused` are hidden.

```bash
sudo fanctl name 1 "GPU intake"
sudo fanctl name 2 "GPU exhaust"
sudo fanctl name 3 Unused
sudo fanctl set 2 80             # hold channel 2 at 80 %;  sudo fanctl set 2 auto  to undo
```

**How auto works:** every 2 s `fanctl` reads the hottest GPU and sets every Auto channel from 25 % at 45 °C or below up to 100 % at 75 °C, ramping up fast and down slowly. With no GPU reading it runs the fans at 100 %. Change the curve in `/etc/fanctl.json`; the daemon reloads it on its own:

```json
{"min_pct": 25, "max_pct": 100, "temp_low": 45, "temp_high": 75}
```

**Check the temperatures** during a long answer; keeping the cards under about 80 °C is a good target:

```bash
watch -n 2 nvidia-smi --query-gpu=index,temperature.gpu,power.draw,utilization.gpu --format=csv
```

## Check it works

Run these after setup and after every reboot or update.

```bash
systemctl is-active v100-power llama-server docker
nvidia-smi --query-gpu=index,name,power.limit,pcie.link.gen.current,pcie.link.width.current --format=csv
KEY=$(sudo grep -oP '^LLAMA_API_KEY=\K.*' /etc/llama-server.env)
curl -s http://127.0.0.1:8090/v1/models -H "Authorization: Bearer $KEY" | head -c 300; echo
curl -s http://127.0.0.1:8090/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":40}' | head -c 400; echo
docker ps --format '{{.Names}}  {{.Status}}'
```

| Check | Healthy result |
| --- | --- |
| Services | three lines of `active` (four with the dashboard) |
| GPUs | two Tesla V100 rows at your power limit; PCIe gen 3 under load (idle cards drop lower), width 8 or 16 |
| Models | JSON listing the running model file (a 503 means it is still loading); `llm-switch` shows which is active |
| Chat | JSON with a short reply in `choices` |
| Containers | `searxng` and `open-webui` both `Up` |

Then open `http://<server-ip>:3000`, ask a question that needs the web (for example today's weather), and check that sources appear under the answer.

## Tips and known issues

| Symptom | Cause and fix |
| --- | --- |
| A card is missing or `nvidia-smi` errors at boot | Above 4G Decoding is off in the BIOS; turn it on |
| Card won't power on | It was given a PCIe 8-pin plug; the V100 PCIe needs EPS 8-pin through an adapter |
| `nvcc fatal: Unsupported gpu architecture 'compute_70'` | CUDA 13 is installed; it dropped Volta. Install `cuda-toolkit-12-9` and hold it (Step 1) |
| No GPUs after a driver update | A driver newer than the 580 branch has no Volta support. Reinstall `nvidia-driver-580-server`, reboot, and hold it |
| Build killed partway | `-j` without a number; use `-j 4` |
| Undefined `ggml_vec_dot_*` at link time | Empty object files from an interrupted build; delete them (Step 3) and rebuild |
| API returns 503 | The model is still loading; wait about 2 minutes after a restart |
| Qwen4 fails with `unknown model architecture` | llama.cpp is too old for Qwen4; pull and rebuild (Step 3) |
| Service fails with an unknown `--spec-type` option | llama.cpp is too old for MTP; pull and rebuild (see MTP section) |
| `mtp-bench.sh` shows `accepted 0/0` | The MTP flags aren't in the service file, or the model has no `nextn` heads |
| Server won't start with `-sm tensor` | It needs `-ctk f16 -ctv f16`. Otherwise go back to `-sm layer` (the script does this for you) |
| Generation slow after moving from P100 | llama.cpp is still the `sm_60` build: check `grep CMAKE_CUDA_ARCHITECTURES ~/llama.cpp/build/CMakeCache.txt` says 70 (Step 3) |
| Open WebUI log full of Ollama errors | Its default Ollama connection; turn it off in Connections |
| SearXNG returns 403 | `json` missing from `search.formats` in `settings.yml` |
| Dashboard chat returns 404 | `LLAMA_URL` not set in `/etc/llm-dashboard.env` |
| Driver or CUDA changed after an update | Packages weren't held; re-run the `apt-mark hold` line from Step 1 |

**Speed:** MTP is the biggest gain (20 to 34-44 tokens/s on the P100 build). Beyond that, with the default layer split the two cards take turns, so each pass runs at one card's memory bandwidth (900 GB/s on the V100). Tensor split lets both cards work on every layer at once, which needs a fast link between them: worth trying on NVLink SXM2 boards with 32 GB cards (`--split tensor` in the script). It is experimental in llama.cpp and only works with an unquantised KV cache (`f16`, about 4x the size of `q4_0`), so check the answers and lower `--ctx` if it runs out of memory. The older `row` split is deprecated. Check `nvidia-smi topo -p2p r` shows `OK` between the cards. Calling llama-server directly is also faster than going through Open WebUI.

**Security:** keep llama-server and SearXNG on `127.0.0.1`, keep the API key in the root-only env files, and don't port-forward these services to the internet.
