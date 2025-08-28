from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.datasets import imdb

max_words = 10000
max_len = 200
word_index = imdb.get_word_index()
model = load_model("sentiment_lstm.h5")

def predict_sentiment(text):
    words = text.lower().split()
    seq = [word_index.get(w, 0) for w in words]
    seq = pad_sequences([seq], maxlen=max_len)
    pred = model.predict(seq, verbose=0)
    return "Positive" if pred[0][0] > 0.5 else "Negative"

print(predict_sentiment("This movie was excellent and full of surprises"))
print(predict_sentiment("The film was boring and disappointing"))
