import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

intents = {
    "greeting": ["hi", "hello", "hey there", "good morning", "good evening"],
    "python": ["what is python", "tell me about python", "explain python",
               "why learn python", "python language"],
    "ai": ["what is ai", "tell me about artificial intelligence",
           "explain ai", "what is machine learning", "how does ai learn"],
    "bye": ["bye", "goodbye", "see you", "see you later", "exit"],
    "name":["What is your name","Who are you?","What can I call you?","Who is this?","How people will call you?"]
}

replies = {
    "greeting": ["Hello! Ask me about Python or AI.", "Hi there!"],
    "python": ["Python is a beginner-friendly programming language."],
    "ai": ["AI lets computers do tasks like recognising images or text."],
    "bye": ["Goodbye! Happy learning."],
    "name":["I am not a human","I am an AI assistant","I don't have any name","I am an assistant","My name is AI assistant"]
}

texts = [t for examples in intents.values() for t in examples]
labels = [name for name, examples in intents.items() for _ in examples]

model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=10))
model.fit(texts, labels)

while True:
    message = input("You: ").strip()
    if not message:
        continue

    scores = model.predict_proba([message])[0]
    best = scores.argmax()
    intent = model.classes_[best]

    if scores[best] < 0.4:
        print("Bot: Sorry, I don't understand yet.")
        continue

    print("Bot:", random.choice(replies[intent]))
    if intent == "bye":
        break