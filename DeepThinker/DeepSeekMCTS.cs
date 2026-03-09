using LLama.Batched;
using LLama.Common;
using LLama.Native;
using LLama.Sampling;
using Spectre.Console;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace LLama.Examples
{
    public class DeepSeekMCTS
    {
        private readonly BatchedExecutor _executor;
        private readonly int _maxBeams;
        private readonly int _maxBranches;
        private readonly int _maxIterations;

        public DeepSeekMCTS(
            BatchedExecutor executor,
            int maxBeams = 4,
            int maxBranches = 3,
            int maxIterations = 100)
        {
            _executor = executor;
            _maxBeams = maxBeams;
            _maxBranches = maxBranches;
            _maxIterations = maxIterations;
        }

        private class MCTSNode : IDisposable
        {
            public Conversation Conversation { get; }
            public string CurrentText { get; private set; } = string.Empty;
            public double Score { get; private set; }
            public int Visits { get; private set; }
            public List<MCTSNode> Children { get; }
            public MCTSNode? Parent { get; set; }
            public bool IsComplete { get; private set; }
            public List<LLamaToken> TokenSequence { get; }
            public string BranchId { get; }
            public ConsoleColor Color { get; }

            private static readonly ConsoleColor[] Colors = {
                ConsoleColor.Green, ConsoleColor.Cyan, ConsoleColor.Yellow,
                ConsoleColor.Magenta, ConsoleColor.Red, ConsoleColor.Blue
            };
            private static int colorIndex = 0;

            private readonly StreamingTokenDecoder _decoder;
            private readonly DefaultSamplingPipeline _sampler;
            private readonly StringBuilder _responseBuffer;
            private readonly int _depth;
            private readonly string _treePrefix;
            private readonly List<float> _tokenScores = new();
            private bool _hasInferred;

            // Adapt this to your model's actual EOS token integer
            private const int EOS_TOKEN_ID = 128001;

            public MCTSNode(Conversation conversation, int depth = 0, string prefix = "")
            {
                Conversation = conversation;
                Children = new List<MCTSNode>();
                TokenSequence = new List<LLamaToken>();
                _decoder = new StreamingTokenDecoder(conversation.Executor.Context);
                _sampler = new DefaultSamplingPipeline();
                _responseBuffer = new StringBuilder();
                Color = Colors[colorIndex++ % Colors.Length];
                _depth = depth;
                _treePrefix = prefix;
                BranchId = Guid.NewGuid().ToString("n").Substring(0, 4);
            }

            public async Task EnsureInference()
            {
                if (!_hasInferred)
                {
                    await Conversation.Executor.Infer();
                    _hasInferred = true;
                }
            }

            /// <summary>
            /// Expand until punctuation or EOS.
            /// </summary>
            public async Task<string> ExpandUntilBreakpoint()
            {
                if (IsComplete)
                    return CurrentText;

                PrintTreeLine("Starting expansion...");
                await EnsureInference();

                StringBuilder currentLine = new();

                while (true)
                {
                    // Sample next token
                    var logits = Conversation.Sample();
                    var logitsArr = LLamaTokenDataArray.Create(logits);
                    logitsArr.Softmax();

                    var token = _sampler.Sample(
                        Conversation.Executor.Context.NativeHandle,
                        Conversation.GetSampleIndex());

                    // If your LLamaToken is an integer, compare directly
                    // If your LLamaToken is a struct/class with a property, adjust accordingly.
                    if (token == EOS_TOKEN_ID)
                    {
                        IsComplete = true;
                        PrintTreeLine("<EOS>");
                        break;
                    }

                    TokenSequence.Add(token);

                    // Get the probability
                    float tokenScore = 0f;
                    foreach (var data in logitsArr.Data.Span)
                    {
                        if (data.ID == token)
                        {
                            tokenScore = data.Probability;
                            break;
                        }
                    }
                    _tokenScores.Add(tokenScore);

                    // Decode text
                    _decoder.Add(token);
                    var text = _decoder.Read() ?? string.Empty;

                    if (text.Contains("<|User|>"))
                    {
                        PrintTreeLine("Detected <|User|> token. Stopping generation for this node.");
                        IsComplete = true;
                        break;
                    }

                    // Update conversation for next pass
                    Conversation.Prompt(token);
                    await Conversation.Executor.Infer();
                    _hasInferred = true;

                    _responseBuffer.Append(text);
                    currentLine.Append(text);

                    // Stop on punctuation or newline
                    if (text.EndsWith('.') || text.EndsWith('!') ||
                        text.EndsWith('?') || text.EndsWith('\n'))
                    {
                        break;
                    }

                    if (currentLine.Length > 0)
                    {
                        PrintTreeLine($"... {currentLine}");
                    }
                }

                CurrentText = currentLine.ToString().Trim();
                Score = CalculateScore();
                PrintTreeLine($"{CurrentText} (score: {Score:F3})");

                // If we ended up with no text, consider the node complete
                if (string.IsNullOrEmpty(CurrentText))
                {
                    IsComplete = true;
                }

                return CurrentText;
            }

            private double CalculateScore()
            {
                if (_tokenScores.Count == 0) return 0;

                // Geometric mean of probabilities:
                // Use fully qualified "System.Math" to avoid ambiguous calls
                double logSum = 0.0;
                foreach (float val in _tokenScores)
                {
                    logSum += System.Math.Log(val);
                }
                double avgLog = logSum / _tokenScores.Count;
                double geometricMean = System.Math.Exp(avgLog);

                // Some silly heuristics
                double lengthRatio = CurrentText.Length / 100.0;
                double lengthScore = System.Math.Exp(-(lengthRatio - 1.0) * (lengthRatio - 1.0));

                double coherenceScore = 0.0;
                if (CurrentText.Contains(".")) coherenceScore += 0.2;
                if (CurrentText.Contains(",")) coherenceScore += 0.1;

                double mathScore = 0.0;
                if (CurrentText.Contains("=") || CurrentText.Contains("+") || CurrentText.Contains("-"))
                    mathScore = 0.2;

                double finalScore = (geometricMean * 0.5)
                                  + (lengthScore * 0.2)
                                  + (coherenceScore * 0.2)
                                  + (mathScore * 0.1);

                return System.Math.Min(finalScore, 1.0);
            }

            public async Task<List<MCTSNode>> Branch(int count)
            {
                if (IsComplete) return new List<MCTSNode>();

                PrintTreeLine($"Creating {count} branches...");
                var branches = new List<MCTSNode>();

                for (var i = 0; i < count; i++)
                {
                    var forked = Conversation.Fork();

                    // If your fork() doesn't copy tokens, you might do:
                    // forked.Prompt(Conversation.GetRawTokens());

                    var node = new MCTSNode(forked, _depth + 1, _treePrefix + "  ")
                    {
                        Parent = this
                    };

                    try
                    {
                        await node.EnsureInference();
                        await node.ExpandUntilBreakpoint();
                        branches.Add(node);
                    }
                    catch (Exception ex)
                    {
                        PrintTreeLine($"Branch failed: {ex.Message}");
                        node.Dispose();
                    }
                }

                Children.AddRange(branches);
                return branches;
            }

            public void UpdateVisits()
            {
                Visits++;
                Parent?.UpdateVisits();
            }

            public double GetUCB1Score(double explorationConstant = 1.414)
            {
                if (Visits == 0) return double.MaxValue;
                var exploitation = Score;
                var exploration = System.Math.Sqrt(System.Math.Log(Parent?.Visits ?? 1) / Visits);
                return exploitation + explorationConstant * exploration;
            }

            public void Dispose()
            {
                Conversation.Dispose();
                foreach (var child in Children)
                {
                    child.Dispose();
                }
            }

            private void PrintTreeLine(string text)
            {
                var oldColor = Console.ForegroundColor;
                Console.ForegroundColor = Color;

                // Simple indentation
                var indent = new string(' ', _depth * 2);
                var marker = (_depth == 0) ? "└" : "├";

                Console.WriteLine($"{indent}{marker}─ [{BranchId}] {text}");
                Console.ForegroundColor = oldColor;
            }
        }

        public async Task<string> GenerateResponse(string prompt)
        {
            var basePrompt = $"<|User|> {prompt} <|Assistant|>";
            var root = new MCTSNode(_executor.Create());

            // tokenizing + initial prompt
            var tokens = _executor.Context.Tokenize(basePrompt, addBos: true, special: true);
            root.Conversation.Prompt(tokens);

            await root.EnsureInference();

            var tree = new Tree("Response Generation");

            await AnsiConsole.Live(tree)
                .StartAsync(async ctx =>
                {
                    for (int iteration = 0; iteration < _maxIterations; iteration++)
                    {
                        var current = root;

                        // Move down the tree picking the best UCB1 child, ignoring completed
                        while (current.Children.Any() && !current.IsComplete)
                        {
                            var candidates = current.Children.Where(c => !c.IsComplete).ToList();
                            if (!candidates.Any()) break;

                            current = candidates.MaxBy(c => c.GetUCB1Score());
                            if (current == null) break;
                        }

                        if (current == null) break;
                        if (current.IsComplete) continue;

                        // Expand
                        var branches = await current.Branch(_maxBranches);
                        foreach (var child in branches)
                        {
                            child.UpdateVisits();
                        }

                        UpdateTree(tree, root);
                        ctx.UpdateTarget(tree);

                        if (root.Children.Any() && root.Children.All(c => c.IsComplete))
                        {
                            break;
                        }
                    }
                });

            // Reconstruct best path
            var bestPath = new List<string>();
            var nodePtr = root;

            while (nodePtr != null)
            {
                if (!string.IsNullOrEmpty(nodePtr.CurrentText))
                    bestPath.Add(nodePtr.CurrentText);

                // pick next child with highest Score
                var next = nodePtr.Children.OrderByDescending(n => n.Score).FirstOrDefault();
                if (next == null || next.IsComplete)
                {
                    break;
                }
                nodePtr = next;
            }

            root.Dispose();

            return string.Join(" ", bestPath);
        }

        private void UpdateTree(Tree tree, MCTSNode node)
        {
            tree.Nodes.Clear();
            AddNodeToTree(tree, node);
        }

        private void AddNodeToTree(IHasTreeNodes parent, MCTSNode node)
        {
            var nodeText = $"[{ColorToMarkup(node.Color)}]Branch {node.BranchId}[/] " +
                           $"(Score: {node.Score:F3}, Visits: {node.Visits})";

            if (!string.IsNullOrEmpty(node.CurrentText))
            {
                nodeText += $"\n{node.CurrentText}";
            }

            var treeNode = parent.AddNode(nodeText);
            foreach (var child in node.Children)
            {
                AddNodeToTree(treeNode, child);
            }
        }

        private static string ColorToMarkup(ConsoleColor color) => color switch
        {
            ConsoleColor.Red => "red",
            ConsoleColor.Green => "green",
            ConsoleColor.Blue => "blue",
            ConsoleColor.Yellow => "yellow",
            ConsoleColor.Magenta => "purple",
            ConsoleColor.Cyan => "cyan",
            _ => "white"
        };
    }
}
