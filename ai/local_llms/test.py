from . import LocalLLM
import time

llm = LocalLLM("qwen3-1.7b")

start = time.time()

response = llm.ask("Hi how to print hello world in python")
end = time.time()
print(f"Generation completed in {end - start:.2f} seconds")
print(response.code)