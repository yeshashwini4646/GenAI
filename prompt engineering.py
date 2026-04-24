
# Prompt Engineering Demo using Gemini API

from google import genai

# Create Gemini client
client = genai.Client(api_key="AIzaSyB-J8IeOPQzU22Oz_HUTcMr34W57GvinTU")


def zero_shot_prompt():
    print("\nZERO SHOT PROMPTING")

    prompt = """
Classify the sentiment as Positive or Negative.

Sentence: The product quality is amazing and I love it.
"""

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )

    print("Response:", response.text)


def one_shot_prompt():
    print("\nONE SHOT PROMPTING")

    prompt = """
Example:
Sentence: I love this phone
Sentiment: Positive

Now classify:
Sentence: This laptop is very slow
Sentiment:
"""

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )

    print("Response:", response.text)


def few_shot_prompt():
    print("\nFEW SHOT PROMPTING")

    prompt = """
Sentence: I love this product
Sentiment: Positive
Sentence: This service is terrible
Sentiment: Negative
Sentence: The experience was wonderful
Sentiment: Positive

Now classify:
Sentence: The food was awful
Sentiment:
"""

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )

    print("Response:", response.text)


def main():
    print("PROMPT ENGINEERING APPLICATION USING LLM")

    zero_shot_prompt()
    one_shot_prompt()
    few_shot_prompt()


main()
