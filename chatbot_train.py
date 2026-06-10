import json
import pickle
import numpy as np
import nltk
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt

from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# -------------------------------
# SETUP
# -------------------------------
nltk.download('punkt')
nltk.download('wordnet')
lemmatizer = WordNetLemmatizer()

# -------------------------------
# 1. LOAD AND MERGE INTENTS
# -------------------------------
with open("intents.json", encoding="utf-8") as f:
    data_main = json.load(f)
with open("cancer_intents.json", encoding="utf-8") as f:
    data_cancer = json.load(f)

data_main['intents'].extend(data_cancer['intents'])

# -------------------------------
# 2. DATA PREPROCESSING
# -------------------------------
words = []
labels = []
docs_x = []
docs_y = []

for intent in data_main["intents"]:
    for pattern in intent["patterns"]:
        tokens = nltk.word_tokenize(pattern)
        tokens = [lemmatizer.lemmatize(w.lower()) for w in tokens if w.isalpha()]
        words.extend(tokens)
        docs_x.append(tokens)
        docs_y.append(intent["tag"])
    if intent["tag"] not in labels:
        labels.append(intent["tag"])

words = sorted(list(set(words)))
labels = sorted(labels)

# Save for inference
pickle.dump(words, open("words.pkl", "wb"))
pickle.dump(labels, open("labels.pkl", "wb"))

# Bag of Words encoding
training = []
output = []
empty_label = [0] * len(labels)

for i, doc in enumerate(docs_x):
    bow = [1 if w in doc else 0 for w in words]
    output_row = empty_label[:]
    output_row[labels.index(docs_y[i])] = 1
    training.append(bow)
    output.append(output_row)

training = np.array(training)
output = np.array(output)

# -------------------------------
# 3. BUILD MODEL (ENHANCED)
# -------------------------------
model = Sequential()
model.add(Dense(512, input_shape=(len(training[0]),), activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.4))
model.add(Dense(256, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.3))
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(len(output[0]), activation='softmax'))

optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

model.compile(loss='categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])

# Callbacks
early_stop = EarlyStopping(monitor='loss', patience=30, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=10, min_lr=1e-6)

# -------------------------------
# 4. TRAIN MODEL
# -------------------------------
history = model.fit(
    training,
    output,
    epochs=1500,
    batch_size=8,
    verbose=1,
    callbacks=[early_stop, reduce_lr]
)

# Save model
model.save("chatbot_model.h5")
print("✅ Training complete — Model saved as chatbot_model.h5")

# -------------------------------
# 5. MODEL SUMMARY
# -------------------------------
summary_data = []
for layer in model.layers:
    try:
        output_shape = layer.output_shape
    except:
        output_shape = "Not Available"
    summary_data.append({
        "Layer Name": layer.name,
        "Layer Type": layer.__class__.__name__,
        "Output Shape": output_shape,
        "Parameters": layer.count_params()
    })

summary_df = pd.DataFrame(summary_data)
summary_df.to_csv("model_summary_table.csv", index=False)
print(summary_df)

# -------------------------------
# 6. TRAINING SUMMARY
# -------------------------------
history_df = pd.DataFrame({
    "epoch": list(range(1, len(history.history['accuracy']) + 1)),
    "accuracy": history.history['accuracy'],
    "loss": history.history['loss']
})
history_df.to_csv("training_summary.csv", index=False)
print(history_df)

# -------------------------------
# 7. PLOT ACCURACY & LOSS
# -------------------------------
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label="Accuracy")
plt.title('Training Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.grid(True)
plt.legend()
plt.savefig("accuracy_graph.png")
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label="Loss", color='red')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.legend()
plt.savefig("loss_graph.png")
plt.show()

print("✅ Graphs saved as accuracy_graph.png and loss_graph.png")
