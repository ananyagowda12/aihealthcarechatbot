from flask import Flask, render_template, request
import sqlite3
import nltk
from nltk.stem.lancaster import LancasterStemmer
import pickle
import numpy as np
from keras.models import load_model
import json
import random

# -------------------------------
# FLASK APP SETUP
# -------------------------------
app = Flask(__name__)
chat_history = []
# -------------------------------
# DATABASE SETUP
# -------------------------------
conn = sqlite3.connect('database.db')
cursor = conn.cursor()
cursor.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        password TEXT NOT NULL
    )
''')
conn.commit()
conn.close()

# -------------------------------
# LOAD MODEL AND DATA
# -------------------------------
stemmer = LancasterStemmer()
model = load_model('chatbot_model.h5')

with open('intents.json', 'r', encoding='utf-8') as f:
    intents = json.load(f)

words = pickle.load(open('words.pkl', 'rb'))
labels = pickle.load(open('labels.pkl', 'rb'))

# -------------------------------
# NLP FUNCTIONS
# -------------------------------
def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [stemmer.stem(word.lower()) for word in sentence_words]
    return sentence_words

def bow(sentence, words, show_details=True):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s:
                bag[i] = 1
                if show_details:
                    print("found in bag:", w)
    return np.array(bag)

def predict_class(sentence, model):
    p = bow(sentence, words, show_details=False)
    res = model.predict(np.array([p]))[0]
    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)
    
    return [{"intent": labels[r[0]], "probability": str(r[1])} for r in results]

def getResponse(ints, intents_json):
    tag = ints[0]['intent']
    for i in intents_json['intents']:
        if i['tag'] == tag:
            return random.choice(i['responses'])
    return "Sorry, I didn't get that."

def chatbot_response(text):
    ints = predict_class(text, model)
    if ints:
        return getResponse(ints, intents)
    else:
        return "Sorry, I didn't get that."

# -------------------------------
# FLASK ROUTES
# -------------------------------
@app.route('/')
def index():
    return render_template('logged.html')

@app.route('/home')
def home_page():
    return render_template('index.html')

@app.route('/chatbot')
def chatbot_page():
    return render_template('chatbot.html')

@app.route('/signup', methods=['POST'])
def signup():
    name = request.form['name']
    password = request.form['password']
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    cursor.execute("INSERT INTO users (name, password) VALUES (?, ?)", (name, password))
    conn.commit()
    conn.close()
    return render_template('index.html', msg="Registration successful")

@app.route('/signin', methods=['POST'])
def signin():
    name = request.form['name']
    password = request.form['password']
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE name = ? AND password = ?", (name, password))
    user = cursor.fetchone()
    conn.close()
    if user:
        return render_template('logged.html')
    else:
        return render_template('index.html', msg="Incorrect credentials")

@app.route('/chat', methods=['POST'])
def chat():
    prompt = request.form['prompt']
    output = chatbot_response(prompt)
    chat_history.append([prompt, output])
    return render_template('chatbot.html', chat_history=chat_history)

# -------------------------------
# RUN APP
# -------------------------------
if __name__ == '__main__':
    app.run(debug=True)
