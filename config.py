import torch

#Yo'llar (Paths)
RAW_TEXT_PATH = "data/raw_text.txt"
VOCAB_PATH = "data/vocab.json"

MODEL_SAVE_PATH_RNN = "saved_models/vanilla_rnn.pt"
MODEL_SAVE_PATH_LSTM = "saved_models/lstm.pt"
MODEL_SAVE_PATH_RNN = "saved_models/gru.pt"

#Data parametrs
SEQ_LEN = 64
BATCH_SIZE = 64

EMBEDD_DIM = 32
HIDDEN_SIZE = 128
NUM_LAYERS = 2

# Train parametrs
LR = 0.003
EPOCHS = 5
GRAD_CLIP = 3  
DROPOUT = 0.2

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
