# Local assistant

A private personal assistant that runs on your own computer: **Llama 3.1 8B** for answers, a small search model for your notes, and an optional QLoRA fine-tune that has to beat the base model on your own tests.

The commands below are for **Windows 11 (PowerShell)**, **Linux** and **macOS**. They follow the full step-by-step guide, which has the five scripts (`memory.py`, `chat.py`, `evaluate.py`, `train.py`, and `serve.ps1` or `serve.sh`).

> [!NOTE]
> The scripts and commands were written against the tools' current docs. Only `memory.py`, `chat.py` and `evaluate.py` have been run end to end, and those runs used stand-in models. The Windows and macOS commands and both serve scripts have **not** been run on a real machine yet. Treat step 1 and step 6 as the first real tests.

## What each system can do

| | Chat + memory (steps 1–5) | Fine-tune (steps 6–9) |
|---|---|---|
| Windows 11 + NVIDIA | ✅ CUDA | ✅ `train.py` as written |
| Linux + NVIDIA | ✅ CUDA | ✅ `train.py` as written |
| macOS, Apple Silicon | ✅ Metal | ⚠️ `train.py` won't run unchanged (see below) |
| macOS, Intel | ✅ CPU, slow | ❌ |

`train.py` loads a bitsandbytes 4-bit model and an 8-bit optimiser, and both need an NVIDIA GPU. Unsloth's docs say it supports MLX training on Apple Silicon (M1 or newer, macOS 14+), but that would mean changing `train.py`, and I haven't written or tested that version.

---

## 1. Check the hardware and get llama.cpp

**Windows 11 (PowerShell)**

```powershell
nvidia-smi        # should list the RTX 3050 and 8192MiB
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
# close and reopen PowerShell, then:
git clone https://github.com/ggml-org/llama.cpp $HOME\llama.cpp
```

Download two files from the [llama.cpp releases page](https://github.com/ggml-org/llama.cpp/releases): `llama-b…-bin-win-cuda-12.4-x64.zip` and `cudart-llama-bin-win-cuda-12.4-x64.zip`. Then unpack both:

```powershell
Expand-Archive $HOME\Downloads\llama-b*-bin-win-cuda-12.4-x64.zip $HOME\llama.cpp\bin
Expand-Archive $HOME\Downloads\cudart-llama-bin-win-cuda-12.4-x64.zip $HOME\llama.cpp\bin -Force
& $HOME\llama.cpp\bin\llama-server.exe --list-devices
```

**Linux**

```bash
nvidia-smi        # should list your GPU and its memory

# Arch / Omarchy
sudo pacman -Syu --needed base-devel cmake git cuda openssl uv
# Ubuntu / Debian: install the CUDA toolkit from NVIDIA's site, then
# sudo apt install build-essential cmake git libssl-dev
# curl -LsSf https://astral.sh/uv/install.sh | sh

# log out and back in so the CUDA tools are on your path, then:
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8 --target llama-server
./build/bin/llama-server --list-devices
```

**macOS** (needs [Homebrew](https://brew.sh))

```bash
brew install git uv llama.cpp       # Homebrew's llama.cpp uses Metal on Apple Silicon
llama-server --list-devices
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp   # only for the adapter converter
```

Move on when the last command lists your GPU (or Metal device on a Mac).

## 2. Create the project and start the models

**Windows 11 (PowerShell)**

```powershell
mkdir $HOME\assistant\memory\notes -Force; cd $HOME\assistant
git init
"data/","memory/","adapters/","runs/","checkpoints/","index.db","tests.jsonl",".venv*/" | Set-Content .gitignore
uv venv --python 3.12
uv pip install sqlite-vec
# save the five scripts here, then:
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   # once, lets your own scripts run
.\serve.ps1
```

**Linux and macOS**

```bash
mkdir -p ~/assistant/memory/notes && cd ~/assistant
git init
printf 'data/\nmemory/\nadapters/\nruns/\ncheckpoints/\nindex.db\ntests.jsonl\n.venv*/\n' > .gitignore
uv venv --python 3.12
uv pip install sqlite-vec
# save the five scripts here, then:
chmod +x serve.sh
./serve.sh
```

The first start downloads both models, a bit over 5 GB. After that, start with `.\serve.ps1 -Offline` (Windows) or `OFFLINE=1 ./serve.sh` (Linux and macOS) to block further downloads.

Move on when you can chat at `http://127.0.0.1:8080`.

## 3. Write your core profile

Same on every system. Create `memory/core.md` with your name, languages, where you live, what you work on and how you like answers, in under 200 words. Every other fact goes in `memory/notes`, one full sentence per file.

## 4. Chat with it for a week

With the server running in another terminal:

```bash
cd ~/assistant                     # Windows: cd ~\assistant
uv run --no-project python chat.py
```

Inside the chat: `/good` keeps the last answer as a training example, `/fix` lets you type a better one, and `/end` proposes memory changes for you to approve one by one.

## 5. Write 30 test questions and get a baseline

Put them in `tests.jsonl`, one JSON object per line, then:

```bash
uv run --no-project python evaluate.py run base
```

---

## 6. Test whether training fits (NVIDIA only)

**Windows 11 (PowerShell)**

```powershell
cd ~\assistant
uv venv .venv-train --python 3.12
.\.venv-train\Scripts\Activate.ps1
uv pip install unsloth --torch-backend=auto
```

Stop `serve.ps1` with Ctrl+C and close the browser. In NVIDIA Control Panel, go to **Manage 3D settings** and set **CUDA - Sysmem Fallback Policy** to **Prefer No Sysmem Fallback**. Otherwise the driver borrows system RAM when VRAM runs out, and training slows to a crawl instead of failing.

**Linux**

```bash
cd ~/assistant
uv venv .venv-train --python 3.12
source .venv-train/bin/activate
uv pip install unsloth --torch-backend=auto
```

Stop `serve.sh` and close the browser. If your CPU has integrated graphics, plug the monitor into the motherboard. Otherwise switch to a text console with Ctrl+Alt+F3.

**Then, on either system:**

```bash
python train.py --smoke
# out of memory? go down in this order
python train.py --smoke --len 768
python train.py --smoke --len 512
python train.py --smoke --model unsloth/Llama-3.2-3B-Instruct-bnb-4bit
```

Move on when five steps finish with a peak below 7.5 GB.

## 7. Collect training examples

Aim for 100 examples to start and 300 in the end. To count them:

**Windows 11 (PowerShell)**

```powershell
(Get-Content data\train.jsonl).Count
(Select-String -Path data\train.jsonl -Pattern '"kind": "memory"' -SimpleMatch).Count
```

**Linux and macOS**

```bash
wc -l data/train.jsonl
grep -c '"kind": "memory"' data/train.jsonl
```

## 8. Train the adapter

```powershell
# Windows
.\.venv-train\Scripts\Activate.ps1
python train.py --name v1 --len 1024     # the length that passed step 6
```

```bash
# Linux
source .venv-train/bin/activate
python train.py --name v1 --len 1024     # the length that passed step 6
```

## 9. Convert, compare, then decide

**Windows 11 (PowerShell)**

```powershell
uv venv .venv-convert --python 3.12
.\.venv-convert\Scripts\Activate.ps1
uv pip install --index-strategy unsafe-best-match `
  -r $HOME\llama.cpp\requirements\requirements-convert_lora_to_gguf.txt
python $HOME\llama.cpp\convert_lora_to_gguf.py adapters\v1 `
  --base-model-id unsloth/Meta-Llama-3.1-8B-Instruct `
  --outtype f16 --outfile adapters\v1.gguf
deactivate
```

**Linux**

```bash
uv venv .venv-convert --python 3.12
source .venv-convert/bin/activate
uv pip install --index-strategy unsafe-best-match \
  -r ~/llama.cpp/requirements/requirements-convert_lora_to_gguf.txt
python ~/llama.cpp/convert_lora_to_gguf.py adapters/v1 \
  --base-model-id unsloth/Meta-Llama-3.1-8B-Instruct \
  --outtype f16 --outfile adapters/v1.gguf
deactivate
```

Run both versions on the same day. Start the server in terminal 1 and run the tests in terminal 2:

```bash
# terminal 1: .\serve.ps1  or  ./serve.sh
uv run --no-project python evaluate.py run base
# terminal 1: stop it, then  .\serve.ps1 v1  or  ./serve.sh v1
uv run --no-project python evaluate.py run v1
uv run --no-project python evaluate.py compare base v1
```

Keep v1 only if it passes at least as many checks as base **and** wins your blind comparison.

---

## Serve scripts

<details>
<summary><code>serve.ps1</code> (Windows 11)</summary>

```powershell
# .\serve.ps1            base model
# .\serve.ps1 v1         base model + adapters\v1.gguf
# .\serve.ps1 -Offline   never touch the network (after the first download)
param([string]$Adapter = "", [switch]$Offline)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Server = "$HOME\llama.cpp\bin\llama-server.exe"
$Net = @(); if ($Offline) { $Net = @("--offline") }
$Lora = @(); if ($Adapter) { $Lora = @("--lora", "adapters\$Adapter.gguf") }

# Search model: CPU only, so the GPU belongs to Llama.
$SearchArgs = @("-hf", "Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0", "--embedding",
  "--pooling", "last", "--device", "none", "-c", "4096", "-ub", "4096",
  "--host", "127.0.0.1", "--port", "8081") + $Net
$Search = Start-Process $Server -ArgumentList $SearchArgs -NoNewWindow -PassThru

try {
  # Chat model: every layer on the GPU, or fail loudly.
  & $Server -hf bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M `
    -ngl all -c 8192 -np 1 --host 127.0.0.1 --port 8080 @Net @Lora
} finally {
  Stop-Process -Id $Search.Id -ErrorAction SilentlyContinue  # Ctrl+C stops both
}
```

</details>

<details>
<summary><code>serve.sh</code> (Linux and macOS)</summary>

```bash
#!/usr/bin/env bash
# ./serve.sh        base model
# ./serve.sh v1     base model + adapters/v1.gguf
# OFFLINE=1 ./serve.sh   never touch the network (after the first download)
set -euo pipefail
cd "$(dirname "$0")"
# Linux: your own build. macOS: Homebrew's llama-server, if it's on the PATH.
SERVER="$HOME/llama.cpp/build/bin/llama-server"
[[ -x "$SERVER" ]] || SERVER="$(command -v llama-server)"
NET=(); [[ -n "${OFFLINE:-}" ]] && NET=(--offline)
LORA=(); [[ -n "${1:-}" ]] && LORA=(--lora "adapters/$1.gguf")

# Search model: CPU only, so the GPU belongs to Llama.
"$SERVER" -hf Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0 --embedding --pooling last \
  --device none -c 4096 -ub 4096 --host 127.0.0.1 --port 8081 "${NET[@]}" &
trap 'kill %1' EXIT

# Chat model: every layer on the GPU, or fail loudly.
"$SERVER" -hf bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M \
  -ngl all -c 8192 -np 1 --host 127.0.0.1 --port 8080 "${NET[@]}" "${LORA[@]}"
```

</details>

## Privacy

- Both servers listen only on `127.0.0.1`. The internet is needed for installs, model downloads and the first adapter conversion.
- Notes, training data and test runs are plain text, so turn on disk encryption (BitLocker or Device encryption, LUKS, or FileVault).
- The `.gitignore` above keeps `memory/`, `data/`, `adapters/` and your tests out of git. Never push them, and never upload an adapter: it can memorise pieces of your training examples.

## Sources

- [llama.cpp build docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) and [server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)
- [Unsloth requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md) and [Windows installation](https://unsloth.ai/docs/get-started/install/windows-installation.md)
- [Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
