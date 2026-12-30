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
