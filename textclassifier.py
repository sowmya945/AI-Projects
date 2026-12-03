from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# 1. Training examples
'''texts = [
    "I love this class", "This is really fun", "Great lesson today",
    "I enjoyed the activity", "This is boring", "I did not like it",
    "The lesson was confusing", "I hate this activity",
]'''

data = {
    "positive": [
        "I love this class", "This is really fun", "Great lesson today",
        "I enjoyed the activity", "The teacher was awesome",
        "This was very funny", "I learned a lot", "Amazing project","Superb", "Superb class today", "The lesson was superb","This is good", "Very good lesson",
    ],
    "negative": [
        "This is boring", "I did not like it", "The lesson was confusing",
        "I hate this activity", "This is not fun", "Very bad class",
        "I could not understand", "The project was terrible","Awful", "Terrible class today", "The lesson was poor","This is not good", "Not a good class",

    ],
    "neutral": [
        "The class was ok", "It was an average lesson", "The class starts at five",
        "We used a computer today", "It was fine", "Nothing special",
        "Today we had a lesson", "The activity was okay","Okay", "A normal class today", "The lesson was average","The class was average", "It was an okay activity",
    ],
}

texts = [sentence for sentences in data.values() for sentence in sentences]
labels = [label for label, sentences in data.items() for _ in sentences]
#labels = ["positive"] * 4 + ["negative"] * 4

# 2. Train the model
#model = make_pipeline(TfidfVectorizer(), LogisticRegression())
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=5))
model.fit(texts, labels)

tests = [
    ("I really liked the lesson", "positive"),
    ("What a great activity", "positive"),
    ("Not bad at all", "positive"),
    ("I did not understand anything", "negative"),
    ("This class was awful", "negative"),
    ("That was not fun", "negative"),
    ("It was an ordinary day", "neutral"),
    ("The class was fine", "neutral"),
    ("We had a class on Monday", "neutral"),
]

correct = 0
for sentence, expected in tests:
    predicted = model.predict([sentence])[0]
    correct += predicted == expected
    print(f"{sentence!r}: expected {expected}, got {predicted}")

print(f"Accuracy: {correct}/{len(tests)}")

# 3. Test it with your own sentences
while True:
    sentence = input("Type a sentence (or quit): ").strip()
    if sentence.lower() == "quit":
        break
    if not sentence:
        continue

    prediction = model.predict([sentence])[0]
    confidence = model.predict_proba([sentence]).max()
    print(f"Prediction: {prediction} ({confidence:.0%} confidence)")