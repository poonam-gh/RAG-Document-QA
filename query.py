"""Ask a question from the command line:  python query.py "What is backpropagation?" """
import sys

import rag

question = " ".join(sys.argv[1:]) or "What is backpropagation?"
result = rag.answer(question)

print("\nRetrieved context:")
for i, chunk in enumerate(result["sources"], 1):
    print(f"\n[{i}] {chunk['metadata']}\n{chunk['text']}")

print("\nAnswer:\n" + result["answer"])
