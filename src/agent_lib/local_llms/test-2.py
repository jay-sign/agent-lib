from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
# from huggingface_hub import login
# login(token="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")

model_path = r"models/.cache/huggingface/download/google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

text = "I'm building a local AI assistant that can search my documents, summarize PDFs, answer questions from my notes, generate code, remember previous conversations, and run completely offline on CPU. I need help choosing the right embedding model, vector database, and language model."

prompt = f"""
Write a natural, intuitive, and descriptive title (3-8 words) for the following text.

Text:
{text}

Title:
"""

inputs = tokenizer(prompt, return_tensors="pt")

outputs = model.generate(
    **inputs,
    max_new_tokens=32,
    do_sample=True,
    temperature=0.7
)

output = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(output)