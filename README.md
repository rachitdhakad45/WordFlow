
# ✦ WordFlow – Next Word Prediction Using LSTM
## 🚀 Live Demo

Try WordFlow here: [https://wordfloww.streamlit.app/](https://wordfloww.streamlit.app/)


WordFlow is an interactive AI-powered next-word prediction application built using Deep Learning and Natural Language Processing (NLP). It uses a trained Long Short-Term Memory (LSTM) neural network to predict the next word based on user-provided text.

## 📌 Overview

WordFlow takes a sentence or a few starting words as input and predicts what word is most likely to come next.

The model is trained on a quotes dataset and learns word patterns and relationships from the text. Users can interact with the application through a simple and visually appealing Streamlit interface.

## ✨ Features

- **Next Word Prediction:** Predicts the most likely next word based on user input.
- **Text Generation:** Generates multiple words sequentially to continue a sentence.
- **Interactive Interface:** Easy-to-use interface developed with Streamlit.
- **Pre-trained LSTM Model:** Loads an already trained model without requiring retraining.
- **Real-time Predictions:** Generates predictions based on the text entered by the user.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Streamlit
- Natural Language Processing (NLP)
- Long Short-Term Memory (LSTM)

## 📂 Project Structure

```text
WordFlow/
│
├── app.py
├── tokenizer.pkl
├── max_len.pkl
├── lstm_model_final.h5
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

Follow these steps to run WordFlow on your local machine.

### 1. Clone the repository

```bash
git clone https://github.com/rachitdhakad45/WordFlow.git
```

### 2. Navigate to the project directory

```bash
cd WordFlow
```

### 3. Create a virtual environment

Python 3.12 is recommended.

```bash
py -3.12 -m venv venv
```

### 4. Activate the virtual environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install the required dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 🧠 Model Information

WordFlow uses a pre-trained LSTM neural network trained on a quotes dataset.

The application uses the following saved artifacts:

| File | Description |
|---|---|
| `lstm_model_final.h5` | Trained LSTM neural network |
| `tokenizer.pkl` | Fitted tokenizer used to convert text into numerical sequences |
| `max_len.pkl` | Stores the maximum input sequence length |

### How It Works

1. The user enters a starting sentence or phrase.
2. The tokenizer converts the input text into numerical tokens.
3. The sequence is pre-padded to match the model's expected input length.
4. The LSTM model processes the sequence and predicts the next word.
5. The predicted word is appended to the input to generate further text.

## 🚀 Future Improvements

- Display multiple alternative next-word predictions.
- Add prediction confidence visualization.
- Explore improved text generation strategies.

## 👨‍💻 Author

**Rachit Dhakad**

- GitHub: [@rachitdhakad45](https://github.com/rachitdhakad45)
- Project Repository: [WordFlow](https://github.com/rachitdhakad45/WordFlow)

---

⭐ If you find this project interesting, consider giving the repository a star!
