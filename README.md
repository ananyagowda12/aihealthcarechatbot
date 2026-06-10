# AI Healthcare Chatbot

## Overview

AI Healthcare Chatbot is a web-based application developed using Python, HTML, CSS, and Machine Learning. The chatbot assists users by providing responses to healthcare-related queries based on a trained Natural Language Processing (NLP) model. The system aims to offer quick and accessible health information through an interactive chat interface.

## Features

* Interactive healthcare chatbot interface
* NLP-based intent recognition
* Trained machine learning model for response prediction
* Healthcare-related question and answer support
* User-friendly web interface
* Database integration for data management
* Fast and responsive chatbot interactions

## Technologies Used

* Python
* HTML
* CSS
* Flask
* TensorFlow / Keras
* NLTK
* SQLite
* Machine Learning
* Natural Language Processing (NLP)

## Project Structure

```text
AIHealthcareChatbot/
│
├── app.py
├── chatbot_train.py
├── Intents.json
├── cancer_intents.json
├── chatbot_model.h5
├── words.pkl
├── labels.pkl
├── database.db
│
├── templates/
│   ├── index.html
│   ├── chatbot.html
│   └── logged.html
│
├── static/
│   ├── ananya1.jpg
│   ├── bhargavi.jpg
│   ├── pushpa.jpg
│   └── shreya1.jpg
│
└── README.md
```

## Installation

### Clone the Repository

```bash
git clone https://github.com/ananyagowd12/aihealthcarechatbot.git
cd aihealthcarechatbot
```

### Install Dependencies

```bash
pip install flask tensorflow nltk numpy pandas
```

### Run the Application

```bash
python app.py
```

### Open in Browser

```text
http://127.0.0.1:5000
```

## Working

1. User enters a healthcare-related query.
2. The chatbot preprocesses the input using NLP techniques.
3. The trained model predicts the most relevant intent.
4. A suitable response is generated and displayed.
5. The user can continue interacting through the web interface.

## Applications

* Healthcare information assistance
* Patient guidance and awareness
* Educational healthcare support
* AI-powered conversational systems

## Future Enhancements

* Voice-based interaction
* Multi-language support
* Appointment booking integration
* Disease prediction modules
* Advanced AI models for improved accuracy
* Deployment on cloud platforms

## Authors

Ananya Gowda

## License

This project is developed for educational and academic purposes.
