# DeepThinker

> **Archived** — This project is no longer actively maintained.

A Monte Carlo Tree Search (MCTS) reasoning system that enhances local LLM inference by exploring multiple response branches and selecting the highest-scoring path. Built on top of LLamaSharp for local GGUF model execution with CUDA 12 GPU acceleration.

## How it works

DeepThinker wraps a local DeepSeek-R1 distilled model (8B or 1.5B) with an MCTS layer that:

1. **Expands** text generation one sentence at a time (stopping at punctuation boundaries)
2. **Branches** each node into multiple candidate continuations using forked conversations
3. **Scores** branches via geometric mean of token probabilities, combined with heuristics for length, coherence, and mathematical content
4. **Selects** the next node to explore using UCB1 (Upper Confidence Bound) balancing exploration vs exploitation
5. **Reconstructs** the final response by following the highest-scoring path through the tree

The tree search is visualized in real-time using Spectre.Console.

## Tech stack

- **Runtime**: .NET 9.0 / C#
- **LLM inference**: [LLamaSharp](https://github.com/SciSharp/LLamaSharp) 0.20.0 (batched executor with conversation forking)
- **GPU**: CUDA 12 backend via LLamaSharp.Backend.Cuda12
- **Models**: DeepSeek-R1 distilled GGUF (Llama-8B or Qwen-1.5B, Q4_K_M quantization)
- **UI**: [Spectre.Console](https://spectreconsole.net/) for live tree rendering

## Project structure

```
DeepThinker/
  Program.cs           — Entry point, model loading, interactive prompt loop
  DeepSeekMCTS.cs      — MCTS engine: MCTSNode (expand/branch/score) + tree search
  DeepThinker.csproj   — .NET 9 project with NuGet dependencies
  Model/               — Place GGUF model files here (not tracked in git)
DeepThinker.sln        — Visual Studio solution
```

## Usage

1. Place a compatible GGUF model in `DeepThinker/Model/` (e.g., `DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf`)
2. `dotnet run` from the `DeepThinker/` directory
3. Enter a question at the prompt; the system will generate a response via MCTS tree search

## Configuration

MCTS parameters in `Program.cs`:

| Parameter | Default | Description |
|---|---|---|
| `maxBeams` | 5 | Maximum search width |
| `maxBranches` | 3 | Candidate branches per node |
| `maxIterations` | 50 | Total MCTS iterations |

Model parameters: 8192 context window, 35 GPU layers, batch size 512.

## License

MIT

---

*Originally built in November 2025.*
