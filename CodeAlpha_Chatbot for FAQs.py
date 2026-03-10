import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

#nltk.download('punkt')

faq_questions = [
"What is Python?",
"What is Artificial Intelligence?",
"What is Machine Learning?",
"What is Data Science?",
"What is a Chatbot?",
"How do I install Python?",
"What is NLP?",
"What is a programming language?",
"What is an algorithm?",
"What is cosine similarity?",
"What is tokenization?",
"What is a dataset?",
"What is preprocessing in NLP?",
"What is a chatbot used for?"
]

faq_answers = [
"Python is a high-level programming language used for web development, data science, artificial intelligence, and automation.",
"Artificial Intelligence is the simulation of human intelligence by machines.",
"Machine Learning is a branch of AI where computers learn patterns from data.",
"Data Science is the process of extracting insights from data.",
"A chatbot is a program that interacts with users automatically.",
"You can install Python from the official Python website.",
"NLP stands for Natural Language Processing.",
"A programming language is used to write instructions for computers.",
"An algorithm is a step-by-step procedure to solve a problem.",
"Cosine similarity measures similarity between two sentences.",
"Tokenization splits text into words.",
"A dataset is a collection of data.",
"Preprocessing cleans and prepares text data.",
"Chatbots are used for customer support and automated communication."
]

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = nltk.word_tokenize(text)
    return " ".join(tokens)

processed_questions = [preprocess(q) for q in faq_questions]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(processed_questions)

print("FAQ Chatbot")
print("Type 'exit' to stop")

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    user_processed = preprocess(user_input)

    user_vector = vectorizer.transform([user_processed])

    similarity = cosine_similarity(user_vector, X)

    index = similarity.argmax()

    print("Chatbot:", faq_answers[index])
