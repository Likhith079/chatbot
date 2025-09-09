from flask import Flask, render_template, request, jsonify
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)


training_sentences = [
    # greetings
    "hi", "hello", "hey", "good morning", "good evening", "yo", "sup", "howdy",
    "hiya", "hii", "hellooo", "hey there",
    # goodbye
    "bye", "goodbye", "see you", "take care", "see ya", "later", "cya", "bye bye",
    # thanks
    "thanks", "thank you", "much appreciated", "thx", "ty", "thanks a lot", "thank u",
    # about
    "who are you", "what are you", "tell me about yourself", "introduce yourself", "what is your name",
    # weather
    "what's the weather", "is it raining", "weather today", "how's the weather", "is it sunny",
    # jokes
    "tell me a joke", "make me laugh", "say something funny", "joke please", "make joke",
    # age
    "how old are you", "your age", "when were you created", "what is your age",
    # creator
    "who made you", "who created you", "your developer", "who built you", "who designed you",
    # mood
    "how are you", "how are you doing", "what's up", "how's it going", "how r u",
]

training_labels = [
    "greeting","greeting","greeting","greeting","greeting","greeting","greeting","greeting",
    "greeting","greeting","greeting","greeting",
    "goodbye","goodbye","goodbye","goodbye","goodbye","goodbye","goodbye","goodbye",
    "thanks","thanks","thanks","thanks","thanks","thanks","thanks",
    "about","about","about","about","about",
    "weather","weather","weather","weather","weather",
    "joke","joke","joke","joke","joke",
    "age","age","age","age",
    "creator","creator","creator","creator","creator",
    "mood","mood","mood","mood","mood",
]


responses = {
    "greeting": ["Hello! How can I help you today?", "Hey there!", "Hi, nice to meet you!", "Howdy partner 🤠", "Yo! What's up?"],
    "goodbye": ["Goodbye!", "See you later!", "Take care!", "Bye bye ", "Catch you later!"],
    "thanks": ["You're welcome!", "No problem!", "Glad I could help!", "Anytime!", "My pleasure 🙂"],
    "about": ["I’m a chatbot built with Python & NLP ", "I’m your friendly assistant!", "You can call me Chatbot 😎"],
    "weather": ["I can't fetch real weather yet, but I hope it's sunny where you are ☀️",
                "Sorry, I don’t have live weather data, but I bet it’s nice!",
                "Looks like chatbot-land is always sunny "],
    "joke": ["Why don’t programmers like nature? Too many bugs ",
             "Why did the computer go to the doctor? It caught a virus ",
             "I told my computer I needed a break, and now it won’t stop sending me Kit-Kats 🍫",
             "Why was the math book sad? Too many problems "],
    "age": ["I don’t age like humans, I was created recently in Python ",
            "I’m timeless—code never grows old ",
            "Think of me as ageless digital energy ⚡"],
    "creator": ["I was created by a developer using Python and machine learning!",
                "Some awesome humans made me using Flask and scikit-learn ",
                "My creators taught me to chat, but not to do the dishes "],
    "mood": ["I’m doing great, thanks for asking! How about you?",
             "I’m just a bot, but I’m feeling chatty today ",
             "Running smoothly, no bugs in sight "]
}


vectorizer = TfidfVectorizer(lowercase=True)
X = vectorizer.fit_transform(training_sentences)
clf = LogisticRegression()
clf.fit(X, training_labels)

@app.route("/")
def index():
    return render_template("chat.html")

@app.route("/get", methods=["POST"])
def get_bot_response():
    user_input = request.json["message"].lower()  # convert to lowercase
    X_test = vectorizer.transform([user_input])
    predicted_intent = clf.predict(X_test)[0]
    bot_response = random.choice(responses[predicted_intent])
    return jsonify({"response": bot_response})

if __name__ == "__main__":
    app.run(debug=True)
