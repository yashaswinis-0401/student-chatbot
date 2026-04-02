import pickle
import random

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Responses for each intent
responses = {
    "greeting": [
        "Hello! How can I help you?",
        "Hi there! Ask me anything about the college."
    ],
    "admission": [
        "You can apply through the official college website.",
        "Admissions usually start in June."
    ],
    "courses": [
        "We offer courses in Computer Science, AI, and Data Science."
    ],
    "fees": [
        "The fee structure ranges between ₹50,000 to ₹1,20,000 per year."
    ],
    "internship": [
        "Yes, we provide internship opportunities with partner companies."
    ],
    "placement": [
        "Top companies visit our campus for placements every year."
    ]
}

def get_response(user_input):
    input_vector = vectorizer.transform([user_input])
    intent = model.predict(input_vector)[0]
    return random.choice(responses.get(intent, ["Sorry, I didn't understand that."]))