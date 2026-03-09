using LLama.Batched;
using LLama.Common;
using LLama.Native;
using Spectre.Console;
using System.Text;

namespace LLama.Examples;

public class Program
{
    public static async Task Main(string[] args)
    {
        try
        {
            // Cool title!
            AnsiConsole.Write(new FigletText("Deep").LeftJustified().Color(Color.Blue));
            AnsiConsole.Write(new FigletText("Seek").LeftJustified().Color(Color.Green));
            AnsiConsole.Write(new FigletText("MCTS").LeftJustified().Color(Color.Red));

            string projectDir = Directory.GetCurrentDirectory();
            projectDir = Path.GetFullPath(Path.Combine(projectDir, "../../.."));
            string modelPath = Path.Combine(projectDir, "Model", "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf");

            Console.WriteLine($"\nLooking for model in: {modelPath}");
            if (!File.Exists(modelPath))
            {
                throw new FileNotFoundException($"Model not found at {modelPath}");
            }

            // Basic model parameters with conservative settings
            var parameters = new ModelParams(modelPath)
            {
                ContextSize = 8192,
                GpuLayerCount = 35,
                MainGpu = 0,
                BatchSize = 512,
                Embeddings = false,
                Threads = 8,      // Added threads for better performance
                BatchThreads = 512 // Added thread batch size
            };

            // Load weights with explicit error handling
            Console.WriteLine("\nLoading model...");
            LLamaWeights? model = null;
            try
            {
                model = await LLamaWeights.LoadFromFileAsync(parameters);
                if (model == null) throw new Exception("Model failed to load");

                Console.WriteLine("Model loaded successfully!");
                var name = model.Metadata.GetValueOrDefault("general.name", "unknown model name");
                Console.WriteLine($"Model name: {name}");
            }
            catch (Exception ex)
            {
                throw new Exception("Failed to load model weights", ex);
            }

            // Try a simple inference test before attempting MCTS
            Console.WriteLine("\nTesting basic inference...");
            try
            {
                using var context = model.CreateContext(parameters);
                var testTokens = context.Tokenize("Hello!");

                Console.WriteLine("Basic inference successful!");
                Console.WriteLine("\nProceeding with MCTS initialization...");
            }
            catch (Exception ex)
            {
                throw new Exception("Basic inference test failed", ex);
            }

            // Create executor with additional error handling
            BatchedExecutor? executor = null;
            try
            {
                executor = new BatchedExecutor(model, parameters);
                Console.WriteLine("Executor created successfully!");
            }
            catch (Exception ex)
            {
                throw new Exception("Failed to create executor", ex);
            }

            if (executor == null)
            {
                throw new Exception("Executor creation failed");
            }

            var mcts = new DeepSeekMCTS(
                executor,
                maxBeams: 5,        // How wide to search
                maxBranches: 3,     // How many branches per node
                maxIterations: 50   // How many iterations to run
            );

            while (true)
            {
                Console.WriteLine("\nEnter your question (or type 'exit' to quit):");
                string? input = Console.ReadLine();

                if (string.IsNullOrWhiteSpace(input) || input.ToLower() == "exit")
                    break;

                Console.WriteLine($"\nGenerating response to: {input}");

                try
                {
                    var response = await mcts.GenerateResponse(input);
                    Console.WriteLine("\nFinal Response:");
                    Console.WriteLine(response);
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"\nError generating response: {ex.Message}");
                }
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"\nError: {ex.Message}");
            if (ex.InnerException != null)
            {
                Console.WriteLine($"Inner exception: {ex.InnerException.Message}");
            }
            Console.WriteLine("\nStack trace:");
            Console.WriteLine(ex.StackTrace);
        }

        Console.WriteLine("\nPress Enter to exit...");
        Console.ReadLine();
    }
}