from openai import OpenAI

# Create client
client = OpenAI(api_key="key")

# Chain-of-Thought prompt
prompt = """
Solve the following problem step by step.

Question:
If a train travels 60 km in 1 hour, how far will it travel in 3.5 hours?

Think through the problem step-by-step and then give the final answer.
"""

response = client.responses.create(
    model="gpt-4.1-mini",
    input=prompt
)

# Print the model output
print(response.output[0].content[0].text)