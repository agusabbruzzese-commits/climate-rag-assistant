
import ollama

response = ollama.chat(
    model="qwen2.5:3b",
    messages=[
        {
            "role": "user",
            "content": (
                "Explain what long-duration energy storage is "
                "and why it matters for renewable energy systems."
            )
        }
    ]
)

print(response.message.content)
