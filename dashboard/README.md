# llm-dashboard

A small web dashboard for a local llama.cpp server: chat with web search, plus a live status panel.
Built for a dual Tesla V100 server running Qwen 3.8 27B, but works with any `llama-server`.
This copy ships inside the V100 server repo and `v100-llm-setup.sh --dashboard` installs it for you;
the steps below are only for installing it by hand.

- Chat with server-side history, Markdown answers, live tokens/s, file and image attachments (PDF text extracted on the server)
- Web search through SearXNG: the model decides per message whether it needs the web; sources listed under each answer
- GPU temperature, power and VRAM; CPU, RAM, disk, uptime; model status and context in use; systemd service states
- Fans: ARCTIC 10-port controller channels when [arctic-fan-control](https://github.com/cfscewed/arctic-fan-control) is installed, plus motherboard fans with Max/Auto
- Optional TP-Link Tapo/Kasa energy plug: wall power and cost at your price per kWh
- Model switch: a model picker next to Send (Qwen 3.8 / Qwen4, with a status dot), using `llm-switch` from the setup script, plus tokens and last speed per model on the Tokens card (needs llama-server `--metrics`)
- Restart and shutdown buttons

## Install

```bash
mkdir -p ~/llm-dashboard
cp ~/v100-llm-server/dashboard/{app.py,index.html,llm-dashboard.sudoers} ~/llm-dashboard/
cd ~/llm-dashboard
python3 -m venv .venv
.venv/bin/pip install fastapi uvicorn httpx psutil pypdf python-multipart
# only for an energy plug:  .venv/bin/pip install python-kasa
```

Put the settings in `/etc/llm-dashboard.env` (root-only, `chmod 600`) and run
`.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8080` from a systemd service. The page asks once for an
access key: `DASH_KEY`, or your `LLAMA_API_KEY` if `DASH_KEY` isn't set. The restart, shutdown and fan buttons
need the sudoers rule in `llm-dashboard.sudoers` (instructions inside the file).

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLAMA_URL` | `http://127.0.0.1:8090` | llama-server address |
| `LLAMA_API_KEY` | none | llama-server `--api-key` |
| `DASH_KEY` | `LLAMA_API_KEY` | Key the page asks for |
| `MODEL_NAME` | `Local model` | Name on the Model card |
| `SEARXNG_URL` | `http://127.0.0.1:8888` | SearXNG for web search (enable the `json` format in its `settings.yml`) |
| `SERVICE_UNITS` | `llama-server,llm-dashboard,v100-power` | systemd units shown on the Services card |
| `CHAT_DIR` | `~/llm-dashboard/chats` | Where chats are saved |
| `PLUG_IP`, `TAPO_EMAIL`, `TAPO_PASSWORD` | none | Optional energy plug |
| `ENERGY_RATE` | `0.12` | Price per kWh for the cost figures |
| `FAN_SCRIPT` | `/usr/local/bin/llm-fans` if present | Motherboard fan command taking `max` or `auto` |
| `FANCTL` | `/usr/local/bin/fanctl` | ARCTIC fan command |
| `LLM_MODELS_DIR` | `/etc/llm-models` | One llama-server unit per model; the picker next to Send lists them |
| `TOKENS_BY_MODEL` | `tokens_by_model.json` next to `app.py` | Per-model token counts |
| `LLM_SWITCH` | `/usr/local/sbin/llm-switch` | Model switch command (needs the sudoers rule) |

Never commit your env file or API keys.
