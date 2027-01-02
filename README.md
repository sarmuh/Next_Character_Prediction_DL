# 🇺🇿 Uzbek Char-RNN — Belgilar Darajasidagi O‘zbekcha Matn Generatori

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/HuggingFace-Digitaluz%2Fuzbek--language--corpus-yellow?logo=huggingface&logoColor=black)
![Models](https://img.shields.io/badge/Models-RNN%20%7C%20GRU%20%7C%20LSTM-brightgreen)

**Uzbek Char-RNN** — PyTorch yordamida **belgilar darajasida (character-level)** o‘zbekcha lotin matnini o‘rganadigan va generatsiya qiladigan Deep Learning loyihasi. Loyihada uchta klassik rekurrent arxitektura — **Vanilla RNN**, **GRU** va **LSTM** — yonma-yon amalga oshirilgan, o‘qitilgan va saqlangan.

---

## ✨ Asosiy imkoniyatlar

- **Oqimli ma’lumot yuklash (`streaming=True`)** — Hugging Face'dagi `Digitaluz/uzbek-language-corpus` korpusidan to‘g‘ridan-to‘g‘ri matn olish (katta faylni to‘liq yuklamasdan).
- **O‘zbek lotin alifbosiga mos tozalash** — barcha apostrof ko‘rinishlarini (`ʻ ʼ ’ ‘ ` ´`) yagona `'` ga keltirish, kirillcha matnlarni filtrlash, ortiqcha belgilar/raqamlarni tozalash.
- **3 xil arxitektura bitta loyihada** — `VnRNN`, `GRU` va `LSTM` modellari alohida modullarga ajratilgan.
- **Gradient clipping va Perplexity kuzatuvi** — portlovchi gradientlarning oldini olish (`clip_grad_norm_`) hamda har bir epochda `Avg Loss`, `Perplexity`, `Max Grad Norm` va sarflangan vaqtni chiqarish.
- **Temperature sampling** — generatsiya jarayonida ijodkorlik va aniqlikni (`temperature`: masalan, `0.5`, `0.8`, `1.2`) boshqarish.
- **Tayyor o‘qitilgan modellar** — `saved_models/` papkasida uchala modelning `.pt` checkpointlari mavjud.

---

## 🧠 Loyiha ishlash oqimi

```mermaid
flowchart LR
    A["Hugging Face Corpus\nDigitaluz/uzbek-language-corpus"] --> B["prepare_data.py\nTozalash va filtrlash"]
    B --> C["data/raw_text.txt\n(59,675 belgi)"]
    C --> D["dataset.py\nvocab.json + CharDataset"]
    D --> E1["RNN (VnRNN)\nvanilla_rnn.pt"]
    D --> E2["GRU\ngru.pt"]
    D --> E3["LSTM\nlstm.pt"]
    E1 --> F["generate.py\nTemperature Sampling"]
    E2 --> F
    E3 --> F
    F --> G["Yangi o'zbekcha matn"]
```

---

## 📂 Loyiha tuzilishi

```text
uzbek_char_rnn/
├── config.py               # Barcha giperparametrlar, yo'llar va device sozlamalari
├── prepare_data.py         # Hugging Face'dan ma'lumot yuklash va matnni tozalash
├── dataset.py              # Vocab tuzish/yuklash, encode/decode, CharDataset, DataLoader
├── main.py                 # Hozircha bo'sh (kirish nuqtasi uchun zaxira)
├── data/
│   ├── raw_text.txt        # Tozalangan o'zbekcha lotin korpusi (59,675 belgi)
│   └── vocab.json          # 33 ta noyob belgi uchun char2idx va idx2char lug'ati
├── RNN/
│   ├── model.py            # VnRNN (nn.RNN, tanh) arxitekturasi
│   ├── train.py            # Vanilla RNN o'qitish skripti
│   ├── generate.py         # Vanilla RNN matn generatsiya skripti
│   └── test.py             # Hozircha bo'sh
├── GRU/
│   ├── model.py            # GRU (nn.GRU + dropout) arxitekturasi
│   ├── train.py            # GRU o'qitish skripti
│   ├── generate.py         # GRU matn generatsiya skripti
│   └── test.py             # Hozircha bo'sh
├── LSTM/
│   ├── model.py            # LSTM (nn.LSTM + dropout) arxitekturasi
│   ├── train.py            # LSTM o'qitish skripti
│   ├── generate.py         # LSTM matn generatsiya skripti
│   └── test.py             # Hozircha bo'sh
├── saved_models/
│   ├── vanilla_rnn.pt      # O'qitilgan Vanilla RNN checkpointi
│   ├── gru.pt              # O'qitilgan GRU checkpointi
│   └── lstm.pt             # O'qitilgan LSTM checkpointi
└── .gitignore
```

---

## 📊 Ma’lumotlar to‘plami va lug‘at (Vocabulary)

- **Manba:** [`Digitaluz/uzbek-language-corpus`](https://huggingface.co/datasets/Digitaluz/uzbek-language-corpus) (`split='train'`, `streaming=True`).
- **Filtrlash shartlari (`prepare_data.py`):**
  - Uzunligi 300 belgidan qisqa qatorlar tashlab yuboriladi.
  - Tarkibida kirill harflari (`[а-яА-ЯёЁўЎқҚғҒҳҲ]`) bo‘lgan matnlar chiqarib tashlanadi.
  - Tozalashdan so‘ng ichida `.` (nuqta) bo‘lmagan yoki 200 belgidan qisqa hujjatlar olinmaydi.
- **Matn tozalash (`clean_text`):**
  - Apostroflar (`ʻ`, `ʼ`, `’`, `‘`, `` ` ``, `´`) → `'`
  - Barcha harflar kichik harfga (`.lower()`) o‘tkaziladi.
  - Faqat ruxsat etilgan belgilar qoldiriladi: `a–z`, `'`, bo‘shliq (` `), `.`, `,`, `!`, `?`, `\n`.
- **Joriy fayl:** `data/raw_text.txt` — **59,675 belgi** (~59.7 KB).
- **Lug‘at hajmi (`data/vocab.json`):** **33 ta noyob belgi**.

> **Izoh:** `prepare_data.py` da `max_len=300_000` ko‘rsatilgan — uni qayta ishga tushirsangiz, korpus hajmini 300 ming belgigacha kengaytirish mumkin.

---

## 🏗️ Modellar va saqlangan checkpointlar

Quyidagi jadvalda `saved_models/` papkasida mavjud bo‘lgan tayyor modellarning aniq parametrlari keltirilgan:

| Model | Fayl | Hajmi | `vocab_size` | `embed_dim` | `hidden_size` | `num_layers` | `dropout` | Jami parametrlar | Qo‘shimcha ma’lumot |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Vanilla RNN** (`VnRNN`) | `saved_models/vanilla_rnn.pt` | ~235 KB | 33 | 32 | 128 | 2 | — | **59,073** | `nonlinearity="tanh"` |
| **GRU** (`GRU`) | `saved_models/gru.pt` | ~654 KB | 33 | 32 | 128 | 2 | `0.0` (saqlanmagan) | **166,593** | Reset va Update gate |
| **LSTM** (`LSTM`) | `saved_models/lstm.pt` | ~20.6 MB | 33 | 64 | 512 | 3 | `0.25` | **5,405,281** | `epoch: 46`, `val_loss: 1.0036` |

> **Eslatma:** `LSTM` checkpointi kuchliroq konfiguratsiya (`embed_dim=64`, `hidden_size=512`, `num_layers=3`) bilan 46-epochda saqlangan (`val_loss ≈ 1.0036`). `generate.py` skripti checkpoint ichidagi giperparametrlarni avtomatik o‘qiydi, shuning uchun `config.py` dagi joriy qiymatlardan farq qilsa ham muammosiz yuklanadi.

---

## ⚙️ Giperparametrlar (`config.py`)

Yangi model o‘qitishda ishlatiladigan joriy sozlamalar:

| Parametr | Qiymat | Tavsif |
|---|---|---|
| `SEQ_LEN` | `64` | Kirish ketma-ketligining uzunligi (belgilar soni) |
| `BATCH_SIZE` | `256` | Bitta batchdagi namunalar soni |
| `EMBEDD_DIM` | `32` | Belgining embedding vektor o‘lchami |
| `HIDDEN_SIZE` | `128` | Rekurrent qatlamning yashirin holat o‘lchami |
| `NUM_LAYERS` | `2` | Qatlamlar soni |
| `LR` | `0.002` | Adam optimizer o‘rganish tezligi (learning rate) |
| `EPOCHS` | `3` | O‘qitish epochlari soni |
| `STEPS_PER_EPOCH` | `300` | Config'da belgilangan (hozirgi train siklida ishlatilmayapti) |
| `DROPOUT` | `0.25` | Qatlamlararo dropout (`num_layers > 1` bo‘lganda) |
| `GRAD_CLIP` | `3` | Gradient norm cheklovi (`clip_grad_norm_`) |
| `DEVICE` | `cuda` / `cpu` | GPU mavjud bo‘lsa avtomatik `cuda` tanlanadi |

---

## 🚀 O‘rnatish va ishga tushirish

### 1. Kerakli kutubxonalarni o‘rnatish

```bash
pip install -r requirements.txt
```

### 2. Ma’lumotlarni tayyorlash (ixtiyoriy — `data/raw_text.txt` allaqachon bor)

```bash
python prepare_data.py
```

`DataLoader` va `vocab.json` ishlashini tekshirish uchun:

```bash
python dataset.py
```

### 3. Modelni o‘qitish

Loyihaning ildiz papkasidan (`uzbek_char_rnn/`) `-m` orqali ishga tushiring:

```bash
# LSTM o'qitish
python -m LSTM.train

# GRU o'qitish
python -m GRU.train
```

> **Vanilla RNN (`RNN/train.py`) haqida muhim eslatma:**
> `RNN/train.py` da `from model import VnRNN` deb import qilingan hamda `config.MODEL_SAVE_PATH` ishlatilgan (to‘g‘risi `config.MODEL_SAVE_PATH_RNN`). Ishga tushirishdan oldin `RNN/train.py` da:
> - `from model import VnRNN` → `from RNN.model import VnRNN`
> - `config.MODEL_SAVE_PATH` → `config.MODEL_SAVE_PATH_RNN`
> - `if avg_loss < best_loss:` blokida `best_loss = avg_loss` qatorini qo‘shish tavsiya etiladi.
> Xuddi shu import o‘zgarishi `RNN/generate.py` uchun ham amal qiladi (`from RNN.model import VnRNN`).

### 4. Matn generatsiya qilish

```bash
# LSTM bilan generatsiya (prompt="salom", length=500, temp=[0.5, 0.8, 1.2])
python -m LSTM.generate

# GRU bilan generatsiya (prompt="salom", length=500, temp=[0.5, 0.8, 1.2])
python -m GRU.generate
```

---

## 🌡️ Temperature (harorat) qanday ishlaydi?

Generatsiyada har bir qadamda logits qiymatlari `temperature` ga bo‘linadi:

$$P(x_t) = \text{softmax}\!\left(\frac{z_t}{T}\right)$$

- **`T = 0.5` (past):** model eng ehtimolli harflarni tanlaydi — matn ravon va to‘g‘riroq, lekin takrorlanuvchi bo‘lishi mumkin.
- **`T = 0.8` (o‘rtacha):** aniqlik va xilma-xillik o‘rtasidagi yaxshi muvozanat.
- **`T = 1.2` (yuqori):** matn ijodkor va kutilmagan bo‘ladi, ammo imlo xatolari ko‘payishi mumkin.

---

## 🔮 Kelgusidagi rejalar

- [ ] `train` / `validation` split qo‘shish va barcha modellarda `val_loss` hamda `perplexity` bo‘yicha adolatli taqqoslash.
- [ ] `RNN/train.py` va `RNN/generate.py` import/saqlash yo‘llarini `GRU` va `LSTM` bilan bir xil standartga keltirish.
- [ ] `main.py` orqali model tanlash (`--model rnn|gru|lstm`), `prompt`, `length` va `temperature` beradigan CLI interfeys yaratish.
- [ ] Loss va perplexity grafiklarini chizish va modellarni vizual solishtirish.
- [ ] Korpus hajmini kengaytirish (`max_len = 1_000_000+`) va top-k / top-p (nucleus) sampling qo‘shish.
