# Member 4 local llama.cpp server for the final auditor runs (Windows laptop, RTX 4070 Laptop 8 GB, Vulkan).
# Same GGUF file, revision and SHA-256 as the team manifest, same served model id (alias), context 8192,
# all layers on GPU; temperature 0 is sent by the client. Backend differs from Colab (Vulkan instead of CUDA),
# which is why run_auditor_final.py --system p0r measures the decider's agreement with the team's P0 first.
#   powershell -File start_server_final.ps1 llama
param([Parameter(Mandatory = $true)][ValidateSet("qwen", "llama", "mistral")][string]$Model)
$Root = "C:\Users\Karar\Desktop\nlpproj\models"
$Files = @{
  qwen    = @("$Root\qwen2.5-7b-q4km\qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf", "Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M")
  llama   = @("$Root\llama\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", "meta-llama/Llama-3.1-8B-Instruct-GGUF:Q4_K_M")
  mistral = @("$Root\mistral\Mistral-7B-Instruct-v0.3-Q4_K_M.gguf", "mistralai/Mistral-7B-Instruct-v0.3-GGUF:Q4_K_M")
}
$Server = "C:\Users\Karar\.docker\bin\inference\llama-server.exe"
& $Server -m $Files[$Model][0] --alias $Files[$Model][1] --host 127.0.0.1 --port 8000 `
  -c 8192 -ngl 99 -dev Vulkan1 -np 1 --seed 0 --no-webui
