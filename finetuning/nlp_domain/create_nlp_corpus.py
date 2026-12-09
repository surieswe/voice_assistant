import json
from pathlib import Path

OUTPUT_FILE = Path(__file__).parent / "dataset" / "raw_nlp_corpus.jsonl"


NLP_TOPICS = {
    "tokenization": [
        "Tokenization is the process of breaking text into smaller units called tokens. "
        "Tokens may be words, subwords, characters, or other linguistic units.",

        "Word tokenization splits a sentence into individual words, while subword tokenization "
        "can split rare or unknown words into smaller meaningful pieces.",

        "Subword tokenization methods such as Byte Pair Encoding and WordPiece are widely used "
        "in modern transformer-based NLP models."
    ],

    "stemming": [
        "Stemming reduces words to a common root form by removing prefixes or suffixes. "
        "The resulting stem does not always have to be a valid dictionary word.",

        "Porter stemming is a classical stemming algorithm that applies a sequence of rules "
        "to reduce English words to their stems."
    ],

    "lemmatization": [
        "Lemmatization reduces a word to its dictionary base form, called a lemma. "
        "Unlike stemming, lemmatization generally considers the word's linguistic meaning.",

        "For example, the words running, ran, and runs may be mapped to the lemma run "
        "when sufficient grammatical information is available."
    ],

    "part_of_speech_tagging": [
        "Part-of-speech tagging assigns grammatical categories such as noun, verb, adjective, "
        "adverb, pronoun, and preposition to words in a sentence.",

        "POS tagging can provide useful linguistic information for downstream NLP tasks "
        "such as parsing, information extraction, and text analysis."
    ],

    "named_entity_recognition": [
        "Named Entity Recognition identifies entities in text and assigns categories such as "
        "person, organization, location, date, product, or monetary value.",

        "NER is commonly used in information extraction, search systems, question answering, "
        "document analysis, and knowledge graph construction."
    ],

    "tfidf": [
        "TF-IDF stands for Term Frequency-Inverse Document Frequency. It measures how important "
        "a word is to a document relative to a collection of documents.",

        "Term frequency measures how often a term occurs in a document, while inverse document "
        "frequency reduces the importance of terms that occur in many documents.",

        "TF-IDF is commonly used for document representation, keyword extraction, information "
        "retrieval, and classical text classification."
    ],

    "word_embeddings": [
        "Word embeddings represent words as dense numerical vectors in a continuous vector space. "
        "Words with similar meanings can have similar vector representations.",

        "Word embeddings allow machine learning models to represent semantic and syntactic "
        "relationships between words numerically."
    ],

    "word2vec": [
        "Word2Vec is a neural method for learning dense word representations from large text corpora. "
        "Its two common training approaches are Continuous Bag of Words and Skip-gram.",

        "In Word2Vec, words that occur in similar contexts tend to receive similar vector representations."
    ],

    "glove": [
        "GloVe, or Global Vectors for Word Representation, learns word embeddings using "
        "global word co-occurrence statistics from a corpus.",

        "GloVe embeddings encode information about relationships between words by learning "
        "from how frequently words occur together."
    ],

    "attention": [
        "The attention mechanism allows a neural network to assign different importance to "
        "different parts of an input sequence when producing an output.",

        "Self-attention allows each token in a sequence to interact with other tokens and "
        "compute context-dependent representations."
    ],

    "transformers": [
        "Transformers are neural network architectures based primarily on attention mechanisms. "
        "They process relationships between tokens efficiently and are widely used in modern NLP.",

        "A transformer commonly contains attention layers and feed-forward neural network layers, "
        "along with normalization and residual connections."
    ],

    "bert": [
        "BERT stands for Bidirectional Encoder Representations from Transformers. "
        "It is a transformer-based language representation model designed to learn contextual "
        "representations from text.",

        "BERT uses bidirectional self-attention so that representations can incorporate information "
        "from both the left and right context of a token.",

        "BERT can be fine-tuned for tasks such as text classification, question answering, "
        "named entity recognition, and sentiment analysis."
    ],

    "text_classification": [
        "Text classification assigns one or more predefined categories to a piece of text. "
        "Examples include spam detection, topic classification, and sentiment classification.",

        "A text classification pipeline typically converts text into numerical representations "
        "and uses a machine learning or neural model to predict the target category."
    ],

    "sentiment_analysis": [
        "Sentiment analysis determines the emotional or opinion-based polarity expressed in text. "
        "Common categories include positive, negative, and neutral.",

        "Sentiment analysis can be applied to customer reviews, social media posts, surveys, "
        "and other sources of opinionated language."
    ],

    "text_summarization": [
        "Text summarization produces a shorter representation of a document while preserving "
        "its important information.",

        "Extractive summarization selects important sentences or phrases from the source text, "
        "whereas abstractive summarization generates new text representing the main ideas."
    ],

    "question_answering": [
        "Question answering systems generate answers to questions using information from a given "
        "context, knowledge source, or learned model.",

        "Extractive question answering identifies an answer span within a supplied context, "
        "while generative question answering can produce an answer using a language model."
    ],

    "semantic_similarity": [
        "Semantic similarity measures how similar two pieces of text are in meaning rather than "
        "only comparing exact words.",

        "Sentence embeddings can be used to represent sentences as vectors and calculate their "
        "semantic similarity using measures such as cosine similarity."
    ],

    "machine_translation": [
        "Machine translation automatically converts text from one natural language into another. "
        "Modern systems commonly use neural networks and transformer architectures.",

        "Neural machine translation learns relationships between source and target languages "
        "from parallel training data."
    ],

    "language_models": [
        "A language model estimates the probability of sequences of tokens. "
        "It can learn patterns of syntax, semantics, and contextual relationships from text.",

        "Large language models are neural language models trained on large text collections "
        "and can perform a wide range of language-related tasks."
    ],

    "large_language_models": [
        "Large Language Models are neural networks trained on large collections of text. "
        "They can generate, transform, summarize, classify, and reason about natural language.",

        "Transformer architectures form the foundation of many modern large language models. "
        "Training typically involves learning to predict tokens from their context."
    ],

    "fine_tuning": [
        "Fine-tuning adapts a pretrained language model to a particular task or domain "
        "by continuing training on a specialized dataset.",

        "Domain-specific fine-tuning can improve a model's familiarity with terminology, "
        "writing patterns, concepts, and task formats associated with a particular domain."
    ],

    "parameter_efficient_fine_tuning": [
        "Parameter-efficient fine-tuning methods adapt large pretrained models without updating "
        "all model parameters.",

        "LoRA adds trainable low-rank matrices to selected model layers while keeping the original "
        "model weights frozen.",

        "QLoRA combines quantization with LoRA to reduce memory requirements during fine-tuning "
        "while preserving the pretrained model weights."
    ],

    "nlp_evaluation": [
        "NLP systems can be evaluated using task-specific metrics. Classification may use accuracy, "
        "precision, recall, and F1 score.",

        "Text generation tasks can use metrics such as ROUGE or BLEU, although human evaluation "
        "and task-specific evaluation can provide additional information about quality.",

        "Evaluation datasets should be separated from training data so that performance is measured "
        "on examples the model did not directly train on."
    ],
}


def create_corpus():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    records = []

    for topic, documents in NLP_TOPICS.items():
        for index, text in enumerate(documents, start=1):
            records.append(
                {
                    "id": f"{topic}_{index}",
                    "domain": "NLP",
                    "topic": topic,
                    "text": text,
                }
            )

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Created: {OUTPUT_FILE}")
    print(f"Total documents: {len(records)}")
    print(f"Topics: {len(NLP_TOPICS)}")


if __name__ == "__main__":
    create_corpus()