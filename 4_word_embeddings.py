# Prompt Enrichment using Word Embeddings

import gensim.downloader as api
import random

# Load pre-trained GloVe word vectors
print("Loading GloVe word embeddings...")
word_vectors = api.load("glove-wiki-gigaword-50")

def get_similar_words(word, top_n=3):
    """
    Retrieve similar words using word embeddings
    """
    try:
        similar_words = word_vectors.most_similar(word, topn=top_n)
        return [w[0] for w in similar_words]
    except KeyError:
        return []


def enrich_prompt(prompt):
    """
    Replace important words in the prompt with similar words
    """
    words = prompt.split()
    enriched_words = []

    for word in words:
        # Only replace words longer than 3 characters
        if len(word) > 3:
            similar_words = get_similar_words(word)
        else:
            similar_words = []

        if similar_words:
            enriched_words.append(random.choice(similar_words))
        else:
            enriched_words.append(word)

    return " ".join(enriched_words)


# Example prompt
original_prompt = "Write a short story about a brave warrior fighting a dragon."

# Enrich the prompt
enriched_prompt = enrich_prompt(original_prompt)

# Print results
print("\nOriginal Prompt:")
print(original_prompt)

print("\nEnriched Prompt:")
print(enriched_prompt)


# Show similar words for demonstration
print("\nExample Similar Words:")
test_word = "warrior"
similar_words = get_similar_words(test_word)

print(f"Words similar to '{test_word}':")
for word in similar_words:
    print(word)