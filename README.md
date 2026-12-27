# v100-llm-server

Run two local models on two used **NVIDIA Tesla V100** cards (16 GB or 32 GB, PCIe or SXM2): **Qwen 3.8 27B** (dense) and **Qwen4 35B-A3B** (mixture of experts), fully on GPU with a 131,072-token context, image input, private web search, a ChatGPT-style web UI and a live dashboard on your LAN. One script sets it all up on Ubuntu 24.04.

> This is the V100 port of the original dual-P100 build, [p100-llm-server](https://github.com/cfscewed/p100-llm-server).

![Setup flow](LLM-Setup-Flowchart.png)

## Quick start

On a fresh Ubuntu 24.04 install, as your normal user (not root):

```bash
sudo apt install -y git
git clone https://github.com/cfscewed/v100-llm-server ~/v100-llm-server
bash ~/v100-llm-server/v100-llm-setup.sh --dashboard
```

The first run installs the NVIDIA driver and asks you to reboot. Run the same command again afterwards and it carries on. Both models together are about 62 GB to download on 16 GB cards, or 83 GB with the bigger quants on 32 GB cards, and a model takes about 2 minutes to load each time it starts. The script load-tests both, then leaves Qwen 3.8 running.

When it finishes, open `http://<server-ip>:3000` for Open WebUI and `http://<server-ip>:8080` for the dashboard.

## What changed from the P100 build

| | P100 build | V100 build |
| --- | --- | --- |
| llama.cpp target | `sm_60` (Pascal) | `sm_70` (Volta: tensor cores for FP16 matrix maths and flash attention) |
| Driver / CUDA | 580 / 12.9 | Same, and now **required**: 580 is the last driver branch for Volta, and CUDA 13 can't build for `sm_70`. Both are held against upgrades |
| Memory bandwidth | 732 GB/s per card | 900 GB/s per card, so generation should be faster at the same settings (not measured yet) |
| VRAM | 2x 16 GB | 2x 16 GB or 2x 32 GB; the script reads it and picks the model and KV cache |
| Model (2x 16 GB) | Q6_K, q4_0 KV | Q6_K, q4_0 KV (unchanged) |
| Model (2x 32 GB) | n/a | **Q8_0, q8_0 KV**: near-lossless weights and cache with room to spare |
| Power limit | 175 W fixed | The card's own default (250 W PCIe, 300 W SXM2), or `--power` |
| Power service | `p100-power` | `v100-power` (the script removes `p100-power` if it finds it) |
| Card interconnect | PCIe only | PCIe, or NVLink on SXM2 adapter boards: `--split tensor` (experimental) is worth trying there |
| Dashboard | separate `llm-dashboard` repo | built in: `dashboard/` folder, installed by `--dashboard` |
| llama.cpp source | A fork tuned for P100s, tensor split | Plain llama.cpp, layer split: the fork's tuning is for Pascal cards only |
| Models | Qwen 3.8 27B and Qwen4 35B-A3B, swapped with `llm-switch` | The same two |

Speed figures in this README come from the P100 build. Run `bash mtp-bench.sh --sweep 2 3 4` on your V100s to get your own numbers and the best MTP draft count; please share them so the tables can be updated.

## Two models: Qwen 3.8 and Qwen4

| | Qwen 3.8 27B | Qwen4 35B-A3B |
| --- | --- | --- |
| Type | Dense: all 27B weights used for every token | Mixture of experts: about 3B of its 35B weights active per token |
| Strength | Steadier on hard reasoning and long answers | Much faster generation; good for chat and code |
| Quant, 2x 16 GB | Q6_K, 23.9 GB (`bartowski/Qwen3.8-27B-GGUF`) | UD-Q4_K_XL, 36.2 GB (`unsloth/Qwen4-35B-A3B-GGUF`) |
| Quant, 2x 32 GB | Q8_0, 29.1 GB | UD-Q6_K_XL, 52.2 GB |
| MTP draft | 3 | 2 |
| Speed on two **P100s** (not V100s) | 38 t/s prose with the P100 fork; 34 to 44 with layer split | 46 t/s prose, 58 t/s code with the P100 fork |

Only one runs at a time; both use port 8090, so Open WebUI and the dashboard follow whichever is live.

**From the dashboard:** pick the model in the drop-down next to Send (the same switch as on the original P100 dashboard). Confirm, and the dot turns amber until the new model has loaded. The Tokens card also shows tokens and last speed per model.

**From a terminal:**

```bash
llm-switch            # list installed models and the active one
llm-switch qwen4      # switch to Qwen4 (about 2 minutes to load)
llm-switch qwen38     # back to Qwen 3.8
```

Each model's full command line is kept in `/etc/llm-models/qwen38.service` and `/etc/llm-models/qwen4.service`; `llm-switch` copies one over `llama-server.service`, restarts it, and updates the dashboard's model name. Install just one with `--models qwen38` or `--models qwen4`, and pick the one that runs after setup with `--default`.

Each Qwen4 quant comes in two files, and both are needed. The second is an n-gram lookup table (11.5 GB with UD-Q4_K_XL, 21.8 GB with UD-Q6_K_XL). It stays off the cards, and llama.cpp reads its rows from disk as they are needed, so keep the models on an SSD.

**Already installed from an earlier version?** Pull this repo and run the script again. It saves your current service files in `/etc/llm-models/backup-*` first.

## Options

```bash
bash v100-llm-setup.sh --dashboard --fans
```

| Option | What it does |
| --- | --- |
| `--dashboard` | Also installs the built-in dashboard (`dashboard/`) on port 8080: chat plus live GPU, power and fan stats |
| `--fans` | Also installs [arctic-fan-control](https://github.com/cfscewed/arctic-fan-control): driver and daemon for an ARCTIC 10-port PWM fan controller |
| `--power WATTS` | GPU power limit per card (default: the card's own default) |
| `--models WHICH` | `qwen38`, `qwen4` or `both` (default `both`) |
| `--default MODEL` | Model that runs after setup: `qwen38` (default) or `qwen4` |
| `--model-repo REPO` | Hugging Face repo for Qwen 3.8 (default `bartowski/Qwen3.8-27B-GGUF`) |
| `--model-file FILE` | Qwen 3.8 file in that repo (default `Qwen3.8-27B-Q6_K.gguf` on 16 GB cards, `Qwen3.8-27B-Q8_0.gguf` on 32 GB) |
| `--qwen4-repo REPO` | Hugging Face repo for Qwen4 (default `unsloth/Qwen4-35B-A3B-GGUF`) |
| `--qwen4-quant QUANT` | Qwen4 quant (default `UD-Q4_K_XL` on 16 GB cards, `UD-Q6_K_XL` on 32 GB) |
| `--qwen4-mtp-draft N` | MTP tokens drafted per step for Qwen4 (default `2`) |
| `--kv-type TYPE` | KV cache type `q4_0`, `q8_0` or `f16` (default `q4_0` on 16 GB, `q8_0` on 32 GB) |
| `--ctx N` | Context length (default `131072`) |
| `--split MODE` | How the model is split across the cards: `layer` (default), `tensor` or `row`. Tensor split is experimental and needs an unquantised KV cache, so the script switches to `f16`; that takes about 4x the space of `q4_0`, so add `--ctx 32768` on 16 GB cards. `row` is deprecated in llama.cpp. Falls back to `layer` if the server won't start |
| `--mtp-draft N` | MTP tokens drafted per step for Qwen 3.8 (default `3`) |
| `--no-mtp` | Run both models without MTP |
| `-h`, `--help` | Show help |

The script is safe to run again: each step checks whether it is already done, so it also works for adding `--dashboard` or `--fans` later, or for changing the model or split.

**Moving from a P100 build?** Swap the cards and run the script on the same install. It moves the old `sm_60` build aside to `~/llama.cpp/build.sm60.bak.*`, rebuilds for `sm_70`, replaces `p100-power` with `v100-power`, and keeps your API key, chats and Open WebUI data. With `--dashboard` it overwrites `~/llm-dashboard/app.py` and `index.html` with the built-in copy and keeps a timestamped `.bak` of any file you had changed.

## What it installs

| Step | What | Where |
| --- | --- | --- |
| 1 | NVIDIA 580 server driver and CUDA 12.9, held against upgrades | system |
| 2 | `v100-power` service: persistence mode and power limit at boot | systemd |
| 3 | llama.cpp built with CUDA for the V100 (`sm_70`) | `~/llama.cpp` |
| 4 | Qwen 3.8 27B (Q6_K or Q8_0) and Qwen4 35B-A3B (UD-Q4_K_XL or UD-Q6_K_XL), each with its vision projector | `~/models`, `~/models/Qwen4-35B-A3B` |
| 5 | `llama-server` service with an API key and MTP, a unit per model, and `llm-switch` | `127.0.0.1:8090`, `/etc/llm-models` |
| 6 | SearXNG (web search) and Open WebUI (chat), in Docker | `127.0.0.1:8888`, port `3000` |
| 7 | Dashboard from `dashboard/` (with `--dashboard`) | `~/llm-dashboard`, port `8080` |
| 8 | ARCTIC fan driver via DKMS, `fanctl`, `llm-fans` (with `--fans`) | `/usr/local/bin` |

## Faster generation with MTP

Qwen 3.8 and Qwen4 were both trained with built-in **multi-token prediction (MTP)** heads, and the GGUFs keep them (the `nextn` tensors in the load log). The script turns them on with `--spec-type draft-mtp --spec-draft-n-max 3` for Qwen 3.8 and `2` for Qwen4. No extra model download, and no change needed in Open WebUI, the dashboard or anything else that calls the API.

**How it works:** each token normally needs one full pass over all 27B weights, limited by memory bandwidth. With MTP, the small heads guess the next few tokens and the full model checks all the guesses in a single pass. Every correct guess is a token for free; a wrong one is thrown away, so the answers are exactly what you'd get without MTP. The V100's tensor cores make that checking pass cheaper than on the P100, so a draft of 4 may beat 3 on your cards: sweep it.

Reference numbers for Qwen 3.8 from the **P100** build (tokens/s, 400-token answers), for comparison:

| Prompt | MTP off | Draft 2 | Draft 3 | Draft 4 |
| --- | --- | --- | --- | --- |
| Code | 20.0 | 35.6 | 37.2 | 35.4 |
| JSON | 20.0 | 40.8 | 44.4 | 49.0 |
| Prose | 20.0 | 34.4 | 33.8 | 30.8 |

MTP helps only one request at a time, which is why the service runs `-np 1`.

```bash
bash mtp-bench.sh                  # speed and acceptance as it runs now
bash mtp-bench.sh --off            # compare with MTP off
bash mtp-bench.sh --sweep 2 3 4    # try several draft counts
```

`mtp-bench.sh` measures whichever model is running, so run `llm-switch qwen4` first to tune Qwen4. `--off` and `--sweep` restore the service file when they finish. To change the draft count for good, re-run the setup script with `--mtp-draft N` or `--qwen4-mtp-draft N`.

## Hardware

| Part | Suggested | Notes |
| --- | --- | --- |
| GPUs | 2x Tesla V100 16 GB or 32 GB | PCIe cards, or SXM2 modules on SXM2-to-PCIe adapter boards. Passive cooling |
| Motherboard | Two slots that run at x8/x8 or better | e.g. a Z390 board that splits x16 to x8/x8 |
| CPU | Any 4-thread CPU | The GPUs do the work |
| RAM | 16 GB + 4 GB swap (32 GB for Q8_0) | Loading a 29 GB model with 16 GB RAM works but is slower |
| Disk | 250 GB SSD | Both models take 62 GB (16 GB cards) or 83 GB (32 GB cards). Qwen4 reads its n-gram table from here while it runs |
| PSU | 750 W 80+ Gold (850 W for SXM2 at 300 W) | Two cards at 250 W plus the system |
| Power adapters | V100 PCIe: PCIe 8-pin to **EPS** 8-pin, like the P100 | SXM2 adapter boards vary: check the board's own plug |
| Cooling | Case fans through the cards' heatsinks | Same as the P100; SXM2 heatsinks need strong, ducted airflow |

**BIOS:** turn on **Above 4G Decoding**. Each card needs a large memory window (16 or 32 GB); without it the cards don't show up.

## After installing

| | |
| --- | --- |
| Open WebUI | `http://<server-ip>:3000` |
| Dashboard (if installed) | `http://<server-ip>:8080`, access key = your API key |
| API key | `sudo cat /etc/llama-server.env` |
| OpenAI-compatible API | `http://127.0.0.1:8090/v1` on the server |
| Logs | `journalctl -u llama-server -f` |
| Fan channels (if installed) | `sudo fanctl name 1 "GPU intake"`, `sudo fanctl set 1 auto` |

Log out and back in once so `docker` works without `sudo`.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| A card is missing in `nvidia-smi` | Turn on Above 4G Decoding in the BIOS; check the power adapters |
| `nvcc fatal: Unsupported gpu architecture 'compute_70'` | CUDA 13 got installed. Remove it, install `cuda-toolkit-12-9`, re-run the script (it holds the packages) |
| Driver newer than 580 installed and no GPU found | Volta support ended after the 580 branch: `sudo apt install nvidia-driver-580-server`, reboot |
| API answers 503 | The model is still loading; wait about 2 minutes |
| `mtp-bench.sh` shows `accepted 0/0` | MTP is off: check `grep -o -- '--spec[^$]*' /etc/systemd/system/llama-server.service`, then re-run the setup script |
| Out of memory at start | Re-run with `--ctx 65536`, or on 32 GB cards `--kv-type q4_0` |
| Qwen4 fails with `unknown model architecture` | llama.cpp is too old for Qwen4. The script pulls and rebuilds once on its own; otherwise `git -C ~/llama.cpp pull` and re-run the script |
| `llm-switch` refuses, or always runs the same model | A file in `/etc/systemd/system/llama-server.service.d/` sets its own `ExecStart`, which wins over every model. Remove that line |
| `simultaneous use of SPLIT_MODE_TENSOR and KV cache quantization` | Tensor split needs `--kv-type f16`, or go back to `--split layer` |
| `llm-switch` model never finishes loading | `journalctl -u llama-server -n 50`; switch back with `llm-switch qwen38` |
| Build fails with undefined `ggml_vec_dot_*` | The script retries after deleting empty object files; if it still fails, see `~/llama.cpp/build.log` |
| No model in Open WebUI | Admin Panel → Settings → Connections: add `http://127.0.0.1:8090/v1` with the API key |
| SearXNG returns 403 | Set `formats: [html, json]` under `search:` in `~/searxng/settings.yml`, then `sudo docker restart searxng` |
| Dashboard Services card shows `p100-power` missing | Edit `SERVICE_UNITS` in `/etc/llm-dashboard.env` to `v100-power`, `sudo systemctl restart llm-dashboard` |

More detail, every command explained, and checks to run after a reboot: [GUIDE.md](GUIDE.md).

## Security

- llama-server and SearXNG listen on `127.0.0.1` only; Open WebUI and the dashboard are on your LAN.
- The API key lives in root-only files (`/etc/llama-server.env`, `/etc/open-webui.env`, `/etc/llm-dashboard.env`). Never post it.
- Don't port-forward these services to the internet.

## Related repositories

- [arctic-fan-control](https://github.com/cfscewed/arctic-fan-control): ARCTIC fan controller driver and daemon
- [llm-dashboard](https://github.com/cfscewed/llm-dashboard): the stand-alone dashboard repo (a copy is built into `dashboard/` here)
