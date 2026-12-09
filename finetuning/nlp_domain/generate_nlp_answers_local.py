import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "dataset" / "nlp_domain_dataset.jsonl"
OUTPUT_FILE = BASE_DIR / "dataset" / "nlp_instruction_dataset.jsonl"


# Concept-specific knowledge used to build better NLP training answers.
KNOWLEDGE = {

    "Natural Language Processing": (
        "Natural Language Processing (NLP) is a field of artificial intelligence "
        "and computational linguistics that enables computers to process, understand, "
        "represent, and generate human language. Common NLP tasks include "
        "tokenization, text classification, named entity recognition, sentiment "
        "analysis, machine translation, question answering, and text generation."
    ),

    "NLP pipeline": (
        "An NLP pipeline is a sequence of processing stages used to transform raw "
        "language data into a form suitable for an NLP task. A typical pipeline can "
        "include text normalization, tokenization, preprocessing, feature or "
        "embedding generation, model inference, and post-processing. The exact "
        "stages depend on the application."
    ),

    "natural language": (
        "Natural language is human language as it is naturally spoken or written, "
        "such as English, Tamil, Hindi, or Spanish. Unlike formal programming "
        "languages, natural language contains ambiguity, variation, context, and "
        "implicit meaning, which makes computational processing challenging."
    ),

    "corpus": (
        "A corpus is a structured collection of language data used for NLP research "
        "and model development. A corpus may contain documents, sentences, "
        "conversations, or annotated examples. Corpora are used for training, "
        "evaluation, linguistic analysis, and studying language patterns."
    ),

    "document": (
        "In NLP, a document is a unit of text treated as a single item for analysis. "
        "It may be an article, email, web page, report, review, or other text. "
        "Documents can be represented using features such as word counts, TF-IDF "
        "vectors, or dense embeddings."
    ),

    "sentence": (
        "A sentence is a sequence of words expressing a linguistic statement, "
        "question, command, or other unit of meaning. In NLP, sentence boundaries "
        "are often identified during sentence tokenization before downstream tasks."
    ),

    "word": (
        "A word is a basic linguistic unit that can carry lexical meaning. In NLP, "
        "words may be represented as tokens, IDs, sparse features, or dense "
        "embeddings depending on the model and task."
    ),

    "token": (
        "A token is a unit produced when text is divided for NLP processing. A token "
        "may represent a whole word, part of a word, a character, punctuation, or "
        "another text unit. Modern transformer models commonly use subword tokens."
    ),

    "linguistics": (
        "Linguistics is the scientific study of human language. It covers areas such "
        "as phonetics, phonology, morphology, syntax, semantics, and pragmatics. "
        "NLP uses linguistic concepts to build computational methods for language."
    ),

    "computational linguistics": (
        "Computational linguistics applies computational methods to the analysis and "
        "processing of human language. It connects linguistics and computer science "
        "and provides foundations for many NLP systems and language technologies."
    ),

    "text normalization": (
        "Text normalization converts text into a more consistent representation "
        "before NLP processing. Depending on the task, it can include case "
        "normalization, Unicode normalization, whitespace handling, spelling "
        "normalization, or standardization of special forms."
    ),

    "tokenization": (
        "Tokenization divides text into smaller units called tokens. Depending on "
        "the NLP system, tokens can be words, subwords, characters, or punctuation. "
        "Tokenization is a fundamental preprocessing step for many NLP models."
    ),

    "word tokenization": (
        "Word tokenization divides text into word-level units. For example, "
        "'NLP is useful' can be divided into 'NLP', 'is', and 'useful'. "
        "The exact behavior depends on punctuation, language, and the tokenizer."
    ),

    "sentence tokenization": (
        "Sentence tokenization identifies sentence boundaries in a document. "
        "For example, 'NLP is useful. It processes text.' contains two sentences. "
        "Sentence boundaries can be identified using rules, statistical methods, "
        "or trained NLP models."
    ),

    "subword tokenization": (
        "Subword tokenization divides words into smaller frequently occurring units. "
        "Methods such as Byte Pair Encoding and WordPiece allow models to represent "
        "rare or unseen words by combining known subword units."
    ),

    "character tokenization": (
        "Character tokenization represents text as individual characters or "
        "character-level units. It can handle unknown words and spelling variation "
        "but usually produces longer sequences than word or subword tokenization."
    ),

    "stop word removal": (
        "Stop word removal eliminates selected frequent words such as 'the', 'is', "
        "or 'and' when they contribute little to a particular task. It can reduce "
        "feature size in classical NLP systems, although modern neural systems do "
        "not always benefit from removing stop words."
    ),

    "stemming": (
        "Stemming reduces words to a simpler stem by applying heuristic rules. "
        "For example, words such as 'connected' and 'connecting' may be reduced to "
        "a common stem. Stemming is usually less linguistically precise than "
        "lemmatization."
    ),

    "lemmatization": (
        "Lemmatization converts words to their canonical dictionary form, called a "
        "lemma, using linguistic information. For example, 'running' can be mapped "
        "to 'run'. It generally produces more meaningful results than simple "
        "stemming."
    ),

    "case normalization": (
        "Case normalization converts text to a consistent capitalization scheme, "
        "often lowercase. For example, 'Natural Language Processing' may become "
        "'natural language processing'. It can reduce vocabulary variation, although "
        "case information can be important for some NLP tasks."
    ),

    "punctuation removal": (
        "Punctuation removal eliminates punctuation marks from text when they are "
        "not useful for the target NLP task. It can simplify classical text "
        "representations, but punctuation may carry important information for "
        "sentiment, syntax, and modern language models."
    ),

    "spelling normalization": (
        "Spelling normalization maps spelling variants or common errors to a "
        "consistent representation. It can improve matching and downstream NLP "
        "processing when text contains inconsistent or noisy spelling."
    ),

    "contraction handling": (
        "Contraction handling processes shortened forms such as 'don't', 'can't', "
        "or 'I'm'. A preprocessing system may expand them into forms such as "
        "'do not', 'cannot', or 'I am', depending on the requirements of the NLP task."
    ),

    "unicode normalization": (
        "Unicode normalization converts equivalent Unicode representations into a "
        "consistent form. It is useful when processing multilingual text or text "
        "containing accented characters and special Unicode sequences."
    ),

    "Bag of Words": (
        "Bag of Words (BoW) represents a document using the words it contains and "
        "their frequencies while ignoring word order. A vocabulary is constructed "
        "and each document is represented as a vector of word counts or binary "
        "indicators. It is simple but does not capture semantics or word order."
    ),

    "n-grams": (
        "An n-gram is a sequence of n consecutive tokens. Unigrams contain one "
        "token, bigrams contain two, and trigrams contain three. N-grams capture "
        "local word patterns and are commonly used in classical NLP models."
    ),

    "unigrams": (
        "A unigram is an n-gram containing one token. In text classification, "
        "unigram features represent individual words and are often used with "
        "Bag-of-Words or TF-IDF representations."
    ),

    "bigrams": (
        "A bigram is a sequence of two consecutive tokens. For example, the sentence "
        "'natural language processing' contains the bigrams 'natural language' and "
        "'language processing'. Bigrams capture limited local word-order information."
    ),

    "trigrams": (
        "A trigram is a sequence of three consecutive tokens. For example, "
        "'natural language processing' forms one trigram. Trigrams can capture "
        "more contextual patterns than unigrams and bigrams but increase feature size."
    ),

    "TF-IDF": (
        "TF-IDF, or Term Frequency-Inverse Document Frequency, represents how "
        "important a term is to a document relative to a collection of documents. "
        "A term receives a higher weight when it is frequent in a document but "
        "relatively rare across the collection. TF-IDF is widely used in classical "
        "information retrieval and text classification."
    ),

    "term frequency": (
        "Term frequency measures how often a term occurs in a document. In TF-IDF, "
        "term frequency provides the document-specific component of a term's weight."
    ),

    "inverse document frequency": (
        "Inverse document frequency measures how uncommon a term is across a "
        "collection of documents. Rare terms receive higher IDF values, while terms "
        "appearing in many documents receive lower values."
    ),

    "feature selection": (
        "Feature selection chooses the most useful features from a larger set of "
        "candidate features. In NLP, it can reduce dimensionality, computational "
        "cost, and noise in representations such as Bag-of-Words or TF-IDF."
    ),

    "feature extraction": (
        "Feature extraction transforms raw text into numerical representations that "
        "an NLP model can process. Examples include TF-IDF vectors, n-gram features, "
        "word embeddings, and contextual embeddings."
    ),

    "one-hot encoding": (
        "One-hot encoding represents each vocabulary item as a binary vector in "
        "which one position is 1 and all other positions are 0. It is simple but "
        "creates high-dimensional sparse representations and does not capture "
        "semantic similarity between words."
    ),

    "word embeddings": (
        "Word embeddings represent words as dense numerical vectors in a continuous "
        "space. Words with related meanings can have similar vector representations. "
        "Word2Vec, GloVe, and FastText are examples of embedding methods."
    ),

    "distributed representations": (
        "Distributed representations encode linguistic information across multiple "
        "dimensions of a dense vector rather than assigning one independent feature "
        "to each word. Word embeddings are a common example."
    ),

    "Word2Vec": (
        "Word2Vec is a neural method for learning dense word embeddings from text. "
        "Its two main training approaches are CBOW, which predicts a target word "
        "from surrounding words, and Skip-gram, which predicts surrounding words "
        "from a target word."
    ),

    "CBOW": (
        "Continuous Bag of Words (CBOW) is a Word2Vec training method that predicts "
        "a target word from its surrounding context words. It learns word vectors "
        "based on distributional patterns in the training corpus."
    ),

    "Skip-gram": (
        "Skip-gram is a Word2Vec training method that predicts surrounding context "
        "words from a target word. It is particularly useful for learning useful "
        "representations of words from large text collections."
    ),

    "GloVe": (
        "GloVe, or Global Vectors for Word Representation, learns word embeddings "
        "from global word co-occurrence statistics. Its vectors encode relationships "
        "between words based on how frequently they occur together across a corpus."
    ),

    "FastText": (
        "FastText represents words using character n-grams in addition to word-level "
        "information. This allows it to construct representations for rare and "
        "unseen words and can make it useful for morphologically rich languages."
    ),

    "contextual embeddings": (
        "Contextual embeddings represent a word according to its surrounding context. "
        "Unlike traditional static embeddings, the same word can receive different "
        "representations in different sentences. Transformer-based models such as "
        "BERT produce contextual representations."
    ),

    "embedding similarity": (
        "Embedding similarity measures how close two vector representations are in "
        "embedding space. Cosine similarity is commonly used to compare text "
        "embeddings for semantic search, clustering, and similarity tasks."
    ),

    "part-of-speech tagging": (
        "Part-of-speech tagging assigns grammatical categories such as noun, verb, "
        "adjective, and adverb to tokens in a sentence. It provides linguistic "
        "information that can support parsing, information extraction, and other "
        "NLP tasks."
    ),

    "POS tagging": (
        "POS tagging, or part-of-speech tagging, assigns grammatical labels such as "
        "noun, verb, adjective, or preposition to tokens. For example, in 'NLP works', "
        "'NLP' may be tagged as a noun and 'works' as a verb."
    ),

    "morphology": (
        "Morphology studies the internal structure and formation of words. In NLP, "
        "morphological analysis can identify roots, prefixes, suffixes, inflections, "
        "and other word components."
    ),

    "syntax": (
        "Syntax describes how words combine to form grammatically structured phrases "
        "and sentences. NLP systems use syntactic information for tasks such as "
        "parsing, information extraction, and language understanding."
    ),

    "semantics": (
        "Semantics concerns the meaning expressed by words, phrases, and sentences. "
        "In NLP, semantic analysis helps systems represent and reason about meaning "
        "and relationships between pieces of text."
    ),

    "pragmatics": (
        "Pragmatics studies how context influences the interpretation of language. "
        "In NLP, pragmatic understanding can involve interpreting speaker intent, "
        "implicit meaning, and references that depend on conversational context."
    ),

    "constituency parsing": (
        "Constituency parsing represents a sentence as a hierarchy of nested phrases "
        "such as noun phrases and verb phrases. The resulting parse tree shows how "
        "words form larger grammatical constituents."
    ),

    "dependency parsing": (
        "Dependency parsing represents grammatical relationships between words in a "
        "sentence. A dependency tree connects words according to relationships such "
        "as subject, object, and modifier."
    ),

    "syntactic parsing": (
        "Syntactic parsing analyzes the grammatical structure of a sentence. It can "
        "produce constituency or dependency structures that represent relationships "
        "among words and phrases."
    ),

    "semantic parsing": (
        "Semantic parsing converts natural language into a structured representation "
        "of meaning. Depending on the application, the output may be a logical form, "
        "database query, intent representation, or other machine-readable structure."
    ),

    "named entity recognition": (
        "Named Entity Recognition (NER) identifies and classifies entities in text, "
        "such as people, organizations, locations, dates, and products. For example, "
        "NER can identify 'Google' as an organization and 'India' as a location."
    ),

    "NER": (
        "NER, or Named Entity Recognition, is an information extraction task that "
        "detects entity mentions and assigns categories such as person, organization, "
        "location, or date. It is commonly used in search, document analysis, and "
        "information extraction systems."
    ),

    "entity recognition": (
        "Entity recognition identifies mentions of meaningful entities in text and "
        "assigns labels to them. Typical labels include person, organization, "
        "location, date, and product."
    ),

    "entity linking": (
        "Entity linking connects a detected entity mention in text to a specific "
        "entity in a knowledge base. For example, the mention 'Apple' can be linked "
        "to the appropriate company entity when the context indicates Apple Inc."
    ),

    "relation extraction": (
        "Relation extraction identifies semantic relationships between entities in "
        "text. For example, from 'Tim Cook leads Apple', a system could extract a "
        "relationship between Tim Cook and Apple."
    ),

    "keyword extraction": (
        "Keyword extraction identifies important words or phrases that represent the "
        "main content of a document. It can be used for search, document indexing, "
        "summarization, and content analysis."
    ),

    "information extraction": (
        "Information extraction automatically identifies structured information from "
        "unstructured text. Common tasks include named entity recognition, relation "
        "extraction, event extraction, and attribute extraction."
    ),

    "event extraction": (
        "Event extraction identifies events and their associated participants, "
        "attributes, and time information from text. It converts descriptions of "
        "events into structured representations useful for information analysis."
    ),

    "text classification": (
        "Text classification assigns predefined categories to text. Examples include "
        "spam detection, sentiment analysis, topic classification, and intent "
        "classification. Models can use sparse features, embeddings, or transformer "
        "representations."
    ),

    "document classification": (
        "Document classification assigns an entire document to one or more predefined "
        "categories. Applications include news categorization, email filtering, and "
        "support-ticket routing."
    ),

    "topic classification": (
        "Topic classification determines the subject or topic represented by a text. "
        "For example, news articles can be classified into technology, sports, "
        "politics, or business categories."
    ),

    "spam detection": (
        "Spam detection classifies messages or documents as spam or legitimate. "
        "NLP systems can use lexical features, statistical models, or transformer "
        "representations to identify unwanted messages."
    ),

    "intent classification": (
        "Intent classification identifies the user's intended goal from an input "
        "utterance. In conversational systems, intents such as checking an order, "
        "requesting information, or resetting a password can be mapped to different "
        "actions."
    ),

    "sentiment analysis": (
        "Sentiment analysis determines the expressed polarity or opinion in text, "
        "often using categories such as positive, negative, or neutral. It is used "
        "for applications such as product-review and customer-feedback analysis."
    ),

    "emotion detection": (
        "Emotion detection identifies emotional states expressed or implied in text, "
        "such as joy, anger, sadness, or fear. It is related to sentiment analysis "
        "but generally uses a richer set of affective categories."
    ),

    "multi-class classification": (
        "Multi-class classification assigns an input to one class from more than two "
        "possible classes. For example, a news classifier might choose among sports, "
        "technology, business, and politics."
    ),

    "multi-label classification": (
        "Multi-label classification allows an input to receive multiple labels at "
        "the same time. For example, a document might simultaneously be labeled "
        "as both 'machine learning' and 'NLP'."
    ),

    "sequence labeling": (
        "Sequence labeling assigns a label to each token or position in a sequence. "
        "NLP examples include POS tagging, named entity recognition, and slot filling."
    ),

    "sequence tagging": (
        "Sequence tagging assigns labels to individual tokens in an ordered sequence. "
        "The labels depend on the task, such as grammatical categories for POS tagging "
        "or entity labels for NER."
    ),

    "BIO tagging": (
        "BIO tagging represents token-level entity boundaries using B for beginning "
        "of an entity, I for inside an entity, and O for tokens outside entities. "
        "It is commonly used for named entity recognition."
    ),

    "BIOES tagging": (
        "BIOES tagging extends BIO tagging with labels for the beginning, inside, "
        "end, and single-token entities. It can represent entity boundaries more "
        "explicitly than basic BIO tagging."
    ),

    "chunking": (
        "Chunking groups words into shallow syntactic phrases such as noun phrases "
        "or verb phrases without constructing a complete parse tree. It is also "
        "called shallow parsing."
    ),

    "slot filling": (
        "Slot filling identifies specific pieces of information required by an intent. "
        "For example, in a flight-booking request, slots could include destination, "
        "departure date, and travel class."
    ),

    "language modeling": (
        "Language modeling assigns probabilities to sequences of language or predicts "
        "tokens based on context. Language models support tasks such as text "
        "generation, completion, speech recognition, and machine translation."
    ),

    "unigram language model": (
        "A unigram language model estimates each token independently, ignoring the "
        "preceding tokens. It is simple but does not capture word-order dependencies."
    ),

    "bigram language model": (
        "A bigram language model predicts a token using the immediately preceding "
        "token. It models local two-token relationships and is a simple form of "
        "statistical language modeling."
    ),

    "trigram language model": (
        "A trigram language model predicts a token using the previous two tokens. "
        "It captures more local context than a unigram or bigram model but requires "
        "more parameters and data."
    ),

    "n-gram language model": (
        "An n-gram language model estimates the probability of a token using a fixed "
        "number of preceding tokens. It approximates language dependencies using "
        "local context rather than modeling the full sequence."
    ),

    "Markov assumption": (
        "The Markov assumption states that the next state or token depends primarily "
        "on a limited history rather than the complete past. N-gram language models "
        "use this assumption to restrict the amount of context considered."
    ),

    "smoothing": (
        "Smoothing assigns nonzero probability to events that were unseen in the "
        "training data of a statistical language model. It helps prevent zero "
        "probabilities and improves generalization."
    ),

    "Laplace smoothing": (
        "Laplace smoothing, also called add-one smoothing, adds one to observed "
        "counts before calculating probabilities. It prevents unseen n-grams from "
        "receiving zero probability, although it can over-adjust probabilities."
    ),

    "backoff": (
        "Backoff is a language-modeling strategy that uses a lower-order model when "
        "a higher-order n-gram has insufficient evidence. For example, a trigram "
        "model can back off to a bigram or unigram."
    ),

    "perplexity": (
        "Perplexity is a common evaluation measure for language models. It reflects "
        "how well a model predicts a sequence of tokens; lower perplexity generally "
        "indicates better predictive performance on the evaluation data."
    ),

    "neural language model": (
        "A neural language model uses a neural network to learn representations and "
        "predict language sequences. Neural models can capture more complex patterns "
        "than traditional count-based n-gram models."
    ),

    "feed-forward language model": (
        "A feed-forward language model predicts a target token from a fixed-size "
        "context using a feed-forward neural network. Unlike recurrent models, it "
        "does not maintain a recurrent hidden state across arbitrary sequence lengths."
    ),

    "recurrent language model": (
        "A recurrent language model processes tokens sequentially and maintains a "
        "hidden state that represents information from previous tokens. RNNs, LSTMs, "
        "and GRUs are examples of recurrent architectures."
    ),

    "RNN": (
        "A Recurrent Neural Network (RNN) processes sequential data while maintaining "
        "a hidden state that carries information from previous time steps. RNNs can "
        "model sequence dependencies but can struggle with long-range dependencies."
    ),

    "LSTM": (
        "Long Short-Term Memory (LSTM) is a recurrent neural architecture designed "
        "to handle longer dependencies using gated memory cells. Its input, forget, "
        "and output gates control how information is stored and propagated."
    ),

    "GRU": (
        "A Gated Recurrent Unit (GRU) is a gated recurrent architecture that uses "
        "update and reset gates to control information flow. GRUs are generally "
        "simpler than LSTMs while still helping with long-range dependencies."
    ),

    "sequence modeling": (
        "Sequence modeling learns patterns in ordered data where the position of "
        "elements matters. In NLP, sequence models can process words or tokens for "
        "tasks such as language modeling, tagging, translation, and generation."
    ),

    "contextual language modeling": (
        "Contextual language modeling predicts or represents language using surrounding "
        "context. Modern transformer models use contextual representations so that "
        "a token's representation can depend on the other tokens in its sequence."
    ),

    "attention mechanism": (
        "An attention mechanism allows a model to assign different importance to "
        "different parts of an input when producing a representation or output. "
        "It helps neural NLP systems focus on relevant contextual information."
    ),

    "self-attention": (
        "Self-attention allows tokens in the same sequence to attend to one another. "
        "Each token can use information from other tokens to build a context-aware "
        "representation. It is a core component of Transformer architectures."
    ),

    "cross-attention": (
        "Cross-attention allows one sequence or representation to attend to another "
        "sequence. It is commonly used in encoder-decoder architectures where the "
        "decoder attends to representations produced by the encoder."
    ),

    "multi-head attention": (
        "Multi-head attention runs several attention operations in parallel using "
        "different learned projections. The heads can capture different relationships "
        "or patterns in the input before their outputs are combined."
    ),

    "scaled dot-product attention": (
        "Scaled dot-product attention computes similarities between queries and keys, "
        "scales the scores by the square root of the key dimension, applies a "
        "softmax, and uses the resulting weights to combine values."
    ),

    "query key value": (
        "In attention, a query represents what a token is looking for, a key represents "
        "what each token offers for matching, and a value contains the information "
        "that is aggregated. Attention scores are calculated from queries and keys "
        "and used to weight values."
    ),

    "attention weights": (
        "Attention weights indicate how strongly one token or representation should "
        "focus on other tokens. They are derived from attention scores and normalized, "
        "commonly using softmax."
    ),

    "context vector": (
        "A context vector is a representation formed by combining information from "
        "relevant input elements. In attention mechanisms, it is typically computed "
        "as a weighted combination of value vectors."
    ),

    "Transformer": (
        "A Transformer is a neural architecture based primarily on attention rather "
        "than recurrence. It uses self-attention, feed-forward networks, residual "
        "connections, and normalization to process sequences efficiently and model "
        "long-range relationships."
    ),

    "transformer architecture": (
        "Transformer architecture is organized around attention-based processing. "
        "Typical components include attention layers, feed-forward networks, "
        "residual connections, normalization, and positional information. "
        "Transformers can be encoder-only, decoder-only, or encoder-decoder models."
    ),

    "encoder": (
        "A Transformer encoder converts an input sequence into contextualized "
        "representations. Encoder layers commonly contain self-attention and "
        "feed-forward sublayers with residual connections and normalization."
    ),

    "decoder": (
        "A Transformer decoder generates or processes output sequences. In an "
        "autoregressive decoder, masked self-attention prevents access to future "
        "tokens. Decoder architectures are widely used for text generation."
    ),

    "encoder-decoder": (
        "An encoder-decoder architecture uses an encoder to represent an input "
        "sequence and a decoder to produce an output sequence. It is commonly used "
        "for sequence-to-sequence tasks such as machine translation and summarization."
    ),

    "positional encoding": (
        "Positional encoding provides information about token order to Transformer "
        "models. Because self-attention does not inherently process tokens in a "
        "sequential order, positional information helps the model distinguish "
        "different token positions."
    ),

    "residual connection": (
        "A residual connection adds a layer's input to its transformed output. "
        "Transformers use residual connections around major sublayers to improve "
        "optimization and information flow through deep networks."
    ),

    "layer normalization": (
        "Layer normalization normalizes activations within a neural network layer "
        "for each example. It helps stabilize training and is a standard component "
        "of Transformer architectures."
    ),

    "feed-forward network": (
        "A Transformer feed-forward network applies learned nonlinear transformations "
        "independently to each token representation after attention. It typically "
        "contains two linear transformations with a nonlinear activation between them."
    ),

    "BERT": (
        "BERT, or Bidirectional Encoder Representations from Transformers, is an "
        "encoder-based pretrained language model. It learns contextual representations "
        "using bidirectional attention and can be fine-tuned for tasks such as "
        "classification, NER, and question answering."
    ),

    "RoBERTa": (
        "RoBERTa is a robustly optimized variant of BERT. It uses a modified "
        "pretraining approach, including training on more data and different training "
        "choices, to improve language representation learning."
    ),

    "ALBERT": (
        "ALBERT is a parameter-efficient variant of BERT that uses techniques such "
        "as parameter sharing and factorized embedding parameterization to reduce "
        "model size while retaining useful language representations."
    ),

    "DistilBERT": (
        "DistilBERT is a smaller Transformer model created through knowledge "
        "distillation from BERT. It aims to retain much of BERT's language "
        "understanding while reducing size and inference cost."
    ),

    "DeBERTa": (
        "DeBERTa is a Transformer-based pretrained language model that improves on "
        "BERT-style representations using disentangled attention and enhanced "
        "handling of positional information."
    ),

    "ELECTRA": (
        "ELECTRA is a pretrained Transformer approach that uses replaced-token "
        "detection rather than traditional masked-token prediction. A discriminator "
        "learns to distinguish original tokens from replaced tokens."
    ),

    "T5": (
        "T5, or Text-to-Text Transfer Transformer, frames many NLP tasks as "
        "text-to-text problems. Tasks such as translation, summarization, and "
        "question answering can therefore use the same general input-output format."
    ),

    "GPT": (
        "GPT refers to Generative Pre-trained Transformer models based on decoder "
        "Transformer architectures. They are pretrained to predict the next token "
        "and can be adapted for text generation, instruction following, and other "
        "language tasks."
    ),

    "GPT-style models": (
        "GPT-style models are decoder-only Transformer language models trained "
        "primarily with autoregressive next-token prediction. They generate text "
        "by repeatedly predicting the next token given previous context."
    ),

    "encoder-only models": (
        "Encoder-only models use Transformer encoder architectures to produce "
        "contextual representations of input text. They are commonly used for "
        "understanding tasks such as classification and named entity recognition."
    ),

    "decoder-only models": (
        "Decoder-only models use Transformer decoder blocks and typically generate "
        "text autoregressively. They are widely used for language generation and "
        "large language models."
    ),

    "encoder-decoder models": (
        "Encoder-decoder models contain separate encoder and decoder components. "
        "The encoder represents the input while the decoder generates an output, "
        "making the architecture useful for sequence-to-sequence tasks."
    ),

    "text generation": (
        "Text generation is the task of producing natural-language text using an "
        "NLP model. Autoregressive language models generate text by predicting tokens "
        "sequentially based on preceding context."
    ),

    "language generation": (
        "Language generation produces natural-language sequences from a model given "
        "an input prompt, context, or conditioning information. Applications include "
        "dialogue, summarization, translation, and text completion."
    ),

    "autoregressive generation": (
        "Autoregressive generation produces a sequence one token at a time, with each "
        "new token conditioned on previously generated tokens. Decoder-only language "
        "models commonly use this approach."
    ),

    "text completion": (
        "Text completion predicts or generates text that continues a given input. "
        "Autoregressive language models perform completion by repeatedly predicting "
        "the next token."
    ),

    "next-token prediction": (
        "Next-token prediction is the task of predicting the next token given the "
        "preceding context. It is the fundamental training objective for many "
        "autoregressive language models."
    ),

    "sampling": (
        "Sampling selects generated tokens according to a probability distribution "
        "rather than always choosing the highest-probability token. Sampling can "
        "increase diversity in generated text."
    ),

    "greedy decoding": (
        "Greedy decoding selects the highest-probability token at every generation "
        "step. It is simple and deterministic but can produce less diverse or "
        "globally suboptimal sequences."
    ),

    "beam search": (
        "Beam search keeps several high-probability candidate sequences during "
        "generation instead of retaining only one. It can improve sequence-level "
        "decoding for tasks such as translation, although it is more computationally "
        "expensive than greedy decoding."
    ),

    "temperature": (
        "Temperature controls the sharpness of the probability distribution used "
        "during sampling. Lower values make generation more deterministic, while "
        "higher values increase randomness and diversity."
    ),

    "top-k sampling": (
        "Top-k sampling restricts token selection to the k highest-probability "
        "tokens before sampling. It limits unlikely choices while retaining some "
        "generation diversity."
    ),

    "top-p sampling": (
        "Top-p sampling selects from the smallest set of tokens whose cumulative "
        "probability reaches a specified threshold p. It dynamically changes the "
        "candidate set according to the model's probability distribution."
    ),

    "text summarization": (
        "Text summarization generates a shorter representation of a source document "
        "while preserving important information. Summarization can be extractive, "
        "where source text is selected, or abstractive, where new wording is generated."
    ),

    "extractive summarization": (
        "Extractive summarization creates a summary by selecting important sentences "
        "or phrases from the source document. It does not normally generate new "
        "content beyond the selected source material."
    ),

    "abstractive summarization": (
        "Abstractive summarization generates a summary using new wording that "
        "captures the important information in the source. Modern neural sequence "
        "models and Transformers are commonly used for this task."
    ),

    "single-document summarization": (
        "Single-document summarization creates a summary from one source document. "
        "The goal is to preserve the most important information while reducing length."
    ),

    "multi-document summarization": (
        "Multi-document summarization creates a summary from multiple related "
        "documents. The system must identify important information across sources "
        "while reducing redundancy."
    ),

    "ROUGE": (
        "ROUGE is a family of automatic metrics commonly used to evaluate generated "
        "summaries by comparing them with reference summaries. ROUGE variants measure "
        "overlap such as n-grams or longest common subsequences."
    ),

    "summary evaluation": (
        "Summary evaluation measures the quality of generated summaries. Automatic "
        "metrics such as ROUGE can measure overlap with reference summaries, while "
        "human evaluation can assess factors such as relevance, coherence, and "
        "factuality."
    ),

    "question answering": (
        "Question answering (QA) is an NLP task in which a system produces an answer "
        "to a natural-language question. QA systems may retrieve information, extract "
        "answers from context, or generate answers."
    ),

    "QA systems": (
        "Question answering systems process natural-language questions and return "
        "answers. Depending on the design, they can operate over provided context, "
        "structured knowledge, retrieved documents, or open-domain information."
    ),

    "extractive question answering": (
        "Extractive question answering selects an answer span directly from a "
        "provided context. A model typically predicts the start and end positions "
        "of the answer within the context."
    ),

    "generative question answering": (
        "Generative question answering produces an answer as newly generated text "
        "rather than selecting an exact span from the source. Large language models "
        "are commonly used for generative QA."
    ),

    "open-domain question answering": (
        "Open-domain question answering answers questions without requiring a fixed "
        "provided context. Systems often retrieve relevant information from a large "
        "collection before producing an answer."
    ),

    "closed-domain question answering": (
        "Closed-domain question answering operates within a restricted knowledge "
        "domain or collection. Limiting the domain can improve retrieval and answer "
        "grounding for specialized applications."
    ),

    "context-based question answering": (
        "Context-based question answering answers a question using information "
        "provided in a specific context or passage. The system should base its "
        "answer on that context rather than unrelated knowledge."
    ),

    "reading comprehension": (
        "Reading comprehension in NLP evaluates whether a system can understand a "
        "passage well enough to answer questions about it. It is commonly studied "
        "using machine reading comprehension datasets."
    ),

    "machine translation": (
        "Machine translation automatically converts text from one natural language "
        "into another while attempting to preserve meaning. Modern systems commonly "
        "use neural sequence-to-sequence or Transformer architectures."
    ),

    "statistical machine translation": (
        "Statistical machine translation uses probabilistic models learned from "
        "parallel corpora to translate between languages. It was widely used before "
        "neural machine translation became dominant."
    ),

    "neural machine translation": (
        "Neural machine translation uses neural networks to learn mappings between "
        "source and target languages. Transformer-based architectures are now widely "
        "used because they model context effectively."
    ),

    "sequence-to-sequence translation": (
        "Sequence-to-sequence translation maps an input sequence in one language to "
        "an output sequence in another. Encoder-decoder neural architectures are "
        "commonly used for this task."
    ),

    "parallel corpus": (
        "A parallel corpus contains aligned text in two or more languages, where "
        "corresponding sentences or segments express similar content. It is an "
        "important resource for training and evaluating machine translation systems."
    ),

    "cross-lingual NLP": (
        "Cross-lingual NLP develops methods that transfer language-processing "
        "capabilities across different languages. Cross-lingual embeddings and "
        "multilingual language models are common approaches."
    ),

    "multilingual translation": (
        "Multilingual translation handles translation among multiple languages, "
        "often using a shared neural model. Such systems can learn common patterns "
        "across languages and reduce the need for separate models."
    ),

    "semantic similarity": (
        "Semantic similarity measures how similar two pieces of text are in meaning. "
        "Modern systems often use sentence or document embeddings and similarity "
        "functions such as cosine similarity."
    ),

    "sentence similarity": (
        "Sentence similarity measures the semantic relatedness of two sentences. "
        "It is useful for duplicate detection, semantic search, paraphrase detection, "
        "and information retrieval."
    ),

    "semantic search": (
        "Semantic search retrieves information based on meaning rather than relying "
        "only on exact keyword matches. Dense text embeddings can represent queries "
        "and documents so that semantically related content can be retrieved."
    ),

    "sentence embeddings": (
        "Sentence embeddings represent entire sentences as dense vectors that capture "
        "semantic information. They can be used for similarity comparison, clustering, "
        "semantic search, and retrieval."
    ),

    "paraphrase detection": (
        "Paraphrase detection determines whether two pieces of text express the same "
        "or substantially similar meaning using different wording. It is useful in "
        "duplicate detection and semantic similarity systems."
    ),

    "natural language inference": (
        "Natural Language Inference (NLI) determines the relationship between a "
        "premise and a hypothesis, commonly using labels such as entailment, "
        "contradiction, and neutral."
    ),

    "textual entailment": (
        "Textual entailment determines whether one text logically supports a claim "
        "expressed by another text. It is closely related to natural language "
        "inference and can be used for language understanding and verification."
    ),

    "semantic representation": (
        "Semantic representation encodes the meaning of language in a structured or "
        "vector form. It can support tasks such as semantic similarity, retrieval, "
        "inference, and question answering."
    ),

    "information retrieval": (
        "Information retrieval is the task of finding relevant information from a "
        "collection in response to a query. NLP-based retrieval systems use methods "
        "such as lexical matching, TF-IDF, BM25, dense embeddings, and hybrid search."
    ),

    "inverted index": (
        "An inverted index maps terms to the documents or positions in which they "
        "occur. Search engines use inverted indexes to efficiently retrieve documents "
        "containing query terms."
    ),

    "lexical search": (
        "Lexical search retrieves documents using exact or statistical relationships "
        "between query terms and document terms. BM25 is a widely used lexical ranking "
        "method."
    ),

    "TF-IDF retrieval": (
        "TF-IDF retrieval ranks documents using TF-IDF weights to measure the "
        "importance of query terms within documents and across the collection."
    ),

    "BM25": (
        "BM25 is a probabilistic lexical ranking function used in information "
        "retrieval. It considers term frequency, inverse document frequency, and "
        "document length normalization to rank documents for a query."
    ),

    "dense retrieval": (
        "Dense retrieval represents queries and documents as dense vectors and "
        "retrieves items using vector similarity. It can identify semantically related "
        "documents even when they do not share exact keywords."
    ),

    "sparse retrieval": (
        "Sparse retrieval represents text using high-dimensional sparse features, "
        "often based on token or term statistics. Traditional TF-IDF and BM25-based "
        "retrieval are examples."
    ),

    "vector search": (
        "Vector search retrieves items by comparing numerical vector representations "
        "using a similarity measure. In NLP, embeddings allow vector search to find "
        "semantically related text."
    ),

    "hybrid retrieval": (
        "Hybrid retrieval combines multiple retrieval approaches, commonly lexical "
        "and dense vector retrieval. Combining them can improve coverage because "
        "lexical methods capture exact terms while dense methods capture semantic "
        "similarity."
    ),

    "reranking": (
        "Reranking applies a more precise ranking model to an initial set of retrieved "
        "documents. For example, a cross-encoder can examine a query and candidate "
        "document together and reorder candidates by relevance."
    ),

    "chatbots": (
        "Chatbots are conversational systems that interact with users through natural "
        "language. Modern chatbots may combine intent detection, retrieval, dialogue "
        "management, language models, and response generation."
    ),

    "conversational AI": (
        "Conversational AI develops systems that communicate with users using natural "
        "language. It can involve speech or text processing, intent recognition, "
        "context tracking, retrieval, and response generation."
    ),

    "dialogue systems": (
        "Dialogue systems manage interactions between users and computational agents. "
        "They may contain components for understanding user input, tracking context, "
        "selecting actions, and generating responses."
    ),

    "intent detection": (
        "Intent detection identifies the user's goal in a conversational input. "
        "It is commonly implemented as a classification task and is used to determine "
        "what action a dialogue system should take."
    ),

    "dialogue management": (
        "Dialogue management controls the flow of a conversation. It tracks the "
        "current dialogue state, selects actions or responses, and determines what "
        "the system should do next."
    ),

    "context tracking": (
        "Context tracking maintains relevant information from previous turns in a "
        "conversation. It helps a dialogue system interpret references and follow-up "
        "questions consistently."
    ),

    "response generation": (
        "Response generation produces a natural-language reply from a conversational "
        "system. Responses can be generated using templates, retrieval, or neural "
        "language models."
    ),

    "multi-turn dialogue": (
        "Multi-turn dialogue involves conversations containing multiple exchanges "
        "between a user and a system. Maintaining context across turns is essential "
        "for interpreting follow-up requests."
    ),

    "large language models": (
        "Large Language Models (LLMs) are neural language models trained on large "
        "amounts of text to learn broad language patterns. They can perform tasks "
        "such as generation, question answering, summarization, and instruction "
        "following."
    ),

    "LLM": (
        "An LLM, or Large Language Model, is a neural language model trained on large "
        "text collections. Modern LLMs are commonly Transformer-based and can generate "
        "and understand natural-language text."
    ),

    "LLM pretraining": (
        "LLM pretraining is the initial training stage in which a language model learns "
        "general language patterns from a large corpus. Autoregressive next-token "
        "prediction is a common objective for decoder-based LLMs."
    ),

    "instruction tuning": (
        "Instruction tuning fine-tunes a pretrained language model on examples that "
        "pair instructions with desired responses. It helps the model follow natural "
        "language instructions more reliably."
    ),

    "supervised fine-tuning": (
        "Supervised fine-tuning adapts a pretrained model using labeled input-output "
        "examples. The model learns to produce desired outputs for the target task "
        "or domain."
    ),

    "domain adaptation": (
        "Domain adaptation adjusts a pretrained model so that it performs better on "
        "a particular domain whose language, terminology, or tasks differ from the "
        "general training distribution."
    ),

    "transfer learning": (
        "Transfer learning reuses knowledge learned from one task or dataset to "
        "improve performance on another task or domain. Pretrained language models "
        "are commonly adapted through transfer learning."
    ),

    "prompt engineering": (
        "Prompt engineering designs input instructions and context to guide a "
        "language model toward a desired output. It can specify the task, constraints, "
        "format, examples, or relevant context."
    ),

    "in-context learning": (
        "In-context learning occurs when a language model uses examples or instructions "
        "provided in the prompt to perform a task without updating its model parameters."
    ),

    "few-shot learning": (
        "Few-shot learning performs a task using only a small number of examples. "
        "For language models, few-shot examples can be included directly in the prompt "
        "to demonstrate the expected behavior."
    ),

    "zero-shot learning": (
        "Zero-shot learning performs a task without providing task-specific examples "
        "at inference time. A language model can use a natural-language instruction "
        "to infer the requested task."
    ),

    "context window": (
        "A context window is the maximum amount of tokenized input and relevant model "
        "context that a language model can process in a single interaction. Its size "
        "limits how much text can be considered at once."
    ),

    "fine-tuning": (
        "Fine-tuning adapts a pretrained model using additional training data for a "
        "specific task, behavior, or domain. It updates some or all trainable "
        "parameters depending on the method used."
    ),

    "domain-specific fine-tuning": (
        "Domain-specific fine-tuning adapts a pretrained language model using data "
        "from a particular domain. For NLP, domain data can teach specialized "
        "terminology, concepts, tasks, and response patterns."
    ),

    "PEFT": (
        "Parameter-Efficient Fine-Tuning (PEFT) adapts a pretrained model by training "
        "only a small number of additional or modified parameters instead of updating "
        "the entire model. It reduces memory and computational requirements."
    ),

    "LoRA": (
        "LoRA, or Low-Rank Adaptation, fine-tunes a model by adding trainable low-rank "
        "matrices to selected model layers while keeping the original weights frozen. "
        "It greatly reduces the number of trainable parameters."
    ),

    "QLoRA": (
        "QLoRA combines LoRA with quantization. The pretrained model is loaded using "
        "low-bit quantization, commonly 4-bit, while LoRA adapters are trained in "
        "higher precision. This reduces GPU memory requirements for fine-tuning."
    ),

    "adapter tuning": (
        "Adapter tuning inserts small trainable modules into a pretrained model while "
        "keeping most original model parameters frozen. The adapters learn task- or "
        "domain-specific behavior with relatively few trainable parameters."
    ),

    "parameter-efficient training": (
        "Parameter-efficient training adapts a pretrained model while updating only "
        "a small portion of its parameters or adding small trainable components. "
        "LoRA, adapters, and related PEFT methods are examples."
    ),

    "quantization": (
        "Quantization represents model weights or activations using lower numerical "
        "precision. It can reduce memory usage and accelerate inference or enable "
        "large models to fit on smaller hardware."
    ),

    "4-bit quantization": (
        "4-bit quantization stores model parameters using approximately four bits "
        "per value instead of standard higher precision. It substantially reduces "
        "memory usage and is commonly used with QLoRA."
    ),

    "low-rank adaptation": (
        "Low-rank adaptation represents parameter updates using small low-rank "
        "matrices rather than directly updating the full weight matrices. LoRA is "
        "the most common example."
    ),

    "RAG": (
        "RAG, or Retrieval-Augmented Generation, combines information retrieval with "
        "language generation. A retrieval system finds relevant external documents "
        "and the language model uses the retrieved context to generate a grounded answer."
    ),

    "Retrieval-Augmented Generation": (
        "Retrieval-Augmented Generation combines a retriever with a generative language "
        "model. Relevant information is retrieved from a knowledge source and supplied "
        "as context so the model can generate an answer grounded in that information."
    ),

    "document retrieval": (
        "Document retrieval finds documents or passages relevant to a user query. "
        "Retrieval can use lexical methods such as BM25, dense vector search, or a "
        "combination of multiple methods."
    ),

    "document chunking": (
        "Document chunking divides large documents into smaller passages before "
        "indexing or retrieval. Appropriate chunk sizes help retrieval systems return "
        "focused context while preserving enough information for downstream generation."
    ),

    "embeddings": (
        "Embeddings are dense numerical representations of text or other data. "
        "In NLP, embeddings encode useful semantic information and are commonly used "
        "for similarity search, clustering, classification, and retrieval."
    ),

    "vector database": (
        "A vector database stores and searches numerical vector representations. "
        "NLP applications use vector databases to efficiently retrieve documents or "
        "chunks whose embeddings are similar to a query embedding."
    ),

    "grounding": (
        "Grounding connects a generated response to reliable source information. "
        "In RAG systems, grounding is commonly achieved by providing retrieved "
        "documents as context and requiring the answer to be supported by them."
    ),

    "retrieval pipeline": (
        "A retrieval pipeline is a sequence of steps that converts a query into "
        "relevant retrieved information. It may include query processing, candidate "
        "retrieval, filtering, hybrid search, reranking, and context construction."
    ),

    "hallucination reduction": (
        "Hallucination reduction aims to reduce unsupported or fabricated model "
        "outputs. In NLP systems, techniques include retrieval grounding, constrained "
        "generation, better prompts, verification, and evaluation against reliable sources."
    ),

    "NLP evaluation": (
        "NLP evaluation measures how well an NLP system performs on a target task. "
        "Depending on the task, evaluation may use accuracy, precision, recall, F1, "
        "BLEU, ROUGE, BERTScore, or human judgments."
    ),

    "accuracy": (
        "Accuracy is the proportion of predictions that are correct among all "
        "evaluated examples. It is useful when class distributions and error costs "
        "make overall correctness an appropriate measure."
    ),

    "precision": (
        "Precision measures the proportion of predicted positive instances that are "
        "actually positive. It is calculated as true positives divided by predicted "
        "positives."
    ),

    "recall": (
        "Recall measures the proportion of actual positive instances that a system "
        "successfully identifies. It is calculated as true positives divided by all "
        "actual positives."
    ),

    "F1 score": (
        "F1 score is the harmonic mean of precision and recall. It provides a single "
        "measure that balances the two metrics and is commonly used for classification "
        "and sequence-labeling tasks."
    ),

    "BLEU": (
        "BLEU is an automatic metric commonly used for machine translation evaluation. "
        "It measures n-gram overlap between generated translations and reference "
        "translations, with a brevity penalty for excessively short outputs."
    ),

    "METEOR": (
        "METEOR is a text-generation evaluation metric that compares generated text "
        "with reference text using word-level alignment and considers factors such "
        "as stemming and synonym matching."
    ),

    "BERTScore": (
        "BERTScore evaluates generated text by comparing contextual token embeddings "
        "between a candidate and reference. It can capture semantic similarity more "
        "effectively than exact n-gram overlap alone."
    ),

    "human evaluation": (
        "Human evaluation uses people to assess the quality of NLP outputs. Depending "
        "on the task, evaluators may judge correctness, relevance, fluency, coherence, "
        "factuality, or usefulness."
    ),

    "multilingual NLP": (
        "Multilingual NLP develops methods and models that process multiple natural "
        "languages. It includes multilingual representation learning, translation, "
        "language identification, and cross-lingual transfer."
    ),

    "low-resource languages": (
        "Low-resource languages have relatively limited amounts of digitized text, "
        "annotated datasets, or computational resources available for NLP. Techniques "
        "such as transfer learning and multilingual models can help address this gap."
    ),

    "multilingual embeddings": (
        "Multilingual embeddings represent words or sentences from multiple languages "
        "in a shared or aligned vector space. This can support cross-lingual similarity "
        "and transfer of NLP capabilities between languages."
    ),

    "language identification": (
        "Language identification determines which language a piece of text belongs to. "
        "It is often used as an early processing step in multilingual NLP pipelines."
    ),

    "code-switching": (
        "Code-switching occurs when speakers alternate between two or more languages "
        "within a conversation or text. NLP systems must account for mixed-language "
        "vocabulary, grammar, and tokenization."
    ),

    "multilingual language models": (
        "Multilingual language models are trained on text from multiple languages "
        "and learn representations that can support several languages. They can "
        "enable cross-lingual transfer and multilingual NLP applications."
    ),

    "prompt learning": (
        "Prompt learning adapts a language model by designing or learning prompts "
        "that guide the model toward a target task. It can reduce the amount of "
        "parameter updating required compared with conventional fine-tuning."
    ),

    "instruction following": (
        "Instruction following is the ability of a language model to interpret a "
        "natural-language instruction and produce an output that satisfies the "
        "requested task, constraints, and format."
    ),

    "retrieval-augmented language models": (
        "Retrieval-augmented language models incorporate external retrieved information "
        "during generation. Retrieval provides additional knowledge or context that "
        "does not need to be stored entirely in the model parameters."
    ),

    "multimodal language models": (
        "Multimodal language models process or connect multiple data modalities, "
        "such as text and images. They can perform tasks that require reasoning over "
        "information from more than one modality."
    ),

    "agentic NLP": (
        "Agentic NLP systems use language models as part of workflows that can plan "
        "steps, select tools, retrieve information, execute actions, and evaluate "
        "results. The language model coordinates multiple operations rather than "
        "only producing a single response."
    ),

    "NLP agents": (
        "NLP agents are systems that use language understanding and generation to "
        "perform tasks through a sequence of actions. They may use tools, memory, "
        "retrieval, planning, and external systems to accomplish a goal."
    ),

    "language ambiguity": (
        "Language ambiguity occurs when the same linguistic input can have multiple "
        "possible interpretations. Ambiguity can arise from words, syntax, or context "
        "and is a major challenge in NLP."
    ),

    "lexical ambiguity": (
        "Lexical ambiguity occurs when a word or phrase has multiple possible meanings. "
        "For example, 'bank' can refer to a financial institution or the side of a river."
    ),

    "syntactic ambiguity": (
        "Syntactic ambiguity occurs when a sentence has more than one possible "
        "grammatical structure. Different parses can lead to different interpretations "
        "of the same words."
    ),

    "polysemy": (
        "Polysemy occurs when a single word has multiple related meanings. NLP systems "
        "often need contextual information to determine which meaning is intended."
    ),

    "synonymy": (
        "Synonymy describes a relationship between words or expressions with similar "
        "meanings. NLP systems use synonym information for semantic similarity, "
        "retrieval, and language understanding."
    ),

    "out-of-vocabulary words": (
        "Out-of-vocabulary words are words that are not present in a model's known "
        "vocabulary. Subword and character-based tokenization methods help models "
        "represent previously unseen words."
    ),

    "data sparsity": (
        "Data sparsity occurs when the available training data contains insufficient "
        "examples for many possible linguistic patterns. It is especially challenging "
        "for rare words, rare n-grams, and low-resource languages."
    ),

    "domain shift": (
        "Domain shift occurs when the distribution of data used during deployment "
        "differs from the distribution used for training. It can reduce model "
        "performance when terminology, writing style, or tasks change."
    ),

    "NLP bias": (
        "NLP bias occurs when a language dataset or model produces systematic behavior "
        "that disadvantages or misrepresents certain groups or perspectives. Bias "
        "can arise from training data, annotation, modeling choices, or deployment."
    ),

    "fairness": (
        "Fairness in NLP concerns whether language technologies behave appropriately "
        "and equitably across relevant groups. Evaluation can examine differences in "
        "errors or performance across demographic or linguistic groups."
    ),

    "hallucination": (
        "Hallucination occurs when a language model generates information that is "
        "unsupported, incorrect, or fabricated. Reducing hallucination is important "
        "for reliable NLP applications, especially systems that answer factual questions."
    ),

    "data quality": (
        "Data quality refers to the accuracy, consistency, completeness, relevance, "
        "and reliability of data used by an NLP system. High-quality training and "
        "evaluation data are important for learning useful and trustworthy behavior."
    ),

    "low-resource NLP": (
        "Low-resource NLP addresses language-processing tasks where labeled data, "
        "text corpora, tools, or computational resources are limited. Transfer "
        "learning, multilingual models, and efficient fine-tuning can help."
    ),

    "search engines": (
        "Search engines use NLP to understand queries, index text, retrieve relevant "
        "documents, rank results, and sometimes generate summaries or answers. "
        "Techniques include tokenization, embeddings, information retrieval, and "
        "semantic matching."
    ),

    "recommendation systems": (
        "Recommendation systems can use NLP to analyze textual descriptions, reviews, "
        "queries, and user preferences. NLP representations can help identify semantic "
        "relationships between users, content, and products."
    ),

    "virtual assistants": (
        "Virtual assistants use NLP to understand user requests and generate or "
        "retrieve appropriate responses. Components may include speech recognition, "
        "intent detection, dialogue management, retrieval, and language generation."
    ),

    "customer support": (
        "NLP supports customer service through intent classification, sentiment "
        "analysis, information retrieval, question answering, summarization, and "
        "chatbots. These systems can help route requests and provide automated responses."
    ),

    "document analysis": (
        "Document analysis applies NLP techniques to extract, classify, search, "
        "summarize, or interpret information in documents. Common methods include "
        "NER, classification, embeddings, retrieval, and summarization."
    ),

    "sentiment monitoring": (
        "Sentiment monitoring analyzes large collections of text over time to track "
        "changes in expressed opinions or sentiment. It can be used for customer "
        "feedback, product analysis, and monitoring public reactions."
    ),

    "text analytics": (
        "Text analytics applies computational methods to discover useful information "
        "and patterns in text collections. Tasks can include classification, entity "
        "extraction, sentiment analysis, topic analysis, and summarization."
    ),
}


def fallback_answer(concept, category):
    return (
        f"{concept} is a Natural Language Processing concept in the "
        f"{category} area. It is used to process, analyze, represent, "
        f"understand, or generate human language depending on the NLP task."
    )


def build_answer(record):
    concept = record["concept"]
    category = record["category"]
    question_type = record["type"]

    base = KNOWLEDGE.get(
        concept,
        fallback_answer(concept, category)
    )

    additions = {
        "definition": (
            f"\n\nIn simple terms, {concept} provides a specific way to "
            f"work with language data in an NLP system."
        ),
        "explanation": (
            f"\n\nThe key idea is that {base.split('.')[0].lower()} "
            f"and it is applied according to the requirements of the NLP task."
        ),
        "importance": (
            "\n\nIt is important because NLP systems need reliable methods "
            "to handle language data and solve specific language-processing tasks."
        ),
        "application": (
            "\n\nA practical application is a language-processing system "
            "that uses this concept as part of a larger NLP pipeline."
        ),
        "example": (
            f"\n\nFor example, an NLP application can use {concept} when "
            f"processing a user query, document, conversation, or other text input."
        ),
    }

    return base + additions.get(question_type, "")


def main():
    print("=" * 70)
    print("BUILDING NLP DOMAIN-SPECIFIC TRAINING DATA")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open("r", encoding="utf-8") as f:
        records = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    print("Input records:", len(records))
    print("Concept knowledge entries:", len(KNOWLEDGE))
    print()

    with OUTPUT_FILE.open("w", encoding="utf-8") as out:

        for index, record in enumerate(records, 1):

            result = {
                "id": record["id"],
                "domain": "NLP",
                "category": record["category"],
                "concept": record["concept"],
                "type": record["type"],
                "instruction": record["instruction"],
                "response": build_answer(record),
            }

            out.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

            if index % 100 == 0 or index == len(records):
                print(f"Processed {index}/{len(records)}")

    print()
    print("DONE")
    print("Output:", OUTPUT_FILE)
    print("Records:", len(records))


if __name__ == "__main__":
    main()