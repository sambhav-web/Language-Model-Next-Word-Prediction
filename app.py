import streamlit as st
import pickle as pkl
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import pad_sequences

with open('tokenizer.pkl','rb') as file:
  tokenizer=pkl.load(file)
model=load_model('Nextword_model.keras')

reverse_index={idx:word for word,idx in tokenizer.word_index.items()}
maxlen=246
def generate_text(seed_text,num_words=10):
  text=seed_text
  for _ in range(num_words):
    seq=tokenizer.texts_to_sequences([text])[0]
    padded=pad_sequences([seq],maxlen=maxlen)
    pred=model.predict(padded,verbose=0)
    pred=np.argmax(pred)
    next_word=reverse_index[pred]
    text+=f" {next_word}"
  return text

st.title("Next Word Prediction")
text_msg=st.text_input("Enter the Starting text:","Hello")
word_count=st.select_slider("Select the number of next words to generate:",min_value=1,max_value=50,step=1)
st.divider()
if st.button("Generate"):
  result=generate_text(text_msg,num_words=word_count)
  st.success(result)