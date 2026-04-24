from langchain_cohere import ChatCohere

def summarize_text(text):

    llm = ChatCohere(cohere_api_key="your cohere api key")

    response = llm.invoke(f"Summarize the following text:\n{text}")

    return response.content


text = """
Artificial Intelligence is transforming industries by automating tasks,
improving efficiency, and enabling better decision making. AI is used
in healthcare, finance, education, and transportation.
"""

summary = summarize_text(text)

print("Summarized Text:")
print(summary)