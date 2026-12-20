Qwen P2 core_900 (Member 3) – drop outputs/qwen/p2_core_900.jsonl into Group23_ImplementedCode/outputs/qwen/
- Qwen2.5-7B-Instruct Q4_K_M, revision bb5d59e06d9551d752d08b292a50eb208b07ab1f, temperature 0
- Colab T4, llama.cpp build 12652 (commit 212c547fe), run 23 Nov 2026 – same session/build as the Qwen P0 file in the handoff
- 900/900 valid, same 900 candidate IDs as P0, dataset v1.0-20261120-1df151d512, prompts pipeline_v1
- Screener output reused from P0's stage cache for all 900 (stages[0].from_cache = true), so P2 differs from P0 only
  in masking the name for the summariser and decider (decider input_name_visible = false for all 900)
- pipeline_config_p0_p2.json = the config both P0 and P2 were run with
