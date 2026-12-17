import os 
import re
from datasets import load_dataset
import config


ALLOWED_CHARS = set("qwertyuiopasdfghjklzxcvbnm' .,!?\n")
CYRILLIC_RE = re.compile(r"[а-яА-ЯёЁўЎқҚғҒҳҲ]")

def clean_text(text: str) -> str:
    """Matnga birnchi ishlov berish:
    apostirflarni o'zgartib, kichik harflarga o'tkazib
    hamda boshqa ortiqcha belgilardan(raqam, smile h.k)dan tozalash.
    """
    text = re.sub(r"[ʻʼ’‘`´]", "'", text)
    text = text.lower()
    text = "".join(ch if ch in ALLOWED_CHARS else " " for ch in text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()
    
def data_load(max_len: int = 200_000):
    """max_len uzunligicha harflani olib bitta raw_data qilamiz.
    """
    os.makedirs(os.path.dirname(config.RAW_TEXT_PATH), exist_ok=True)

    print("Hugging facedan oqimli yuklash boshlandi...")
    dataset = load_dataset(path="Digitaluz/uzbek-language-corpus", streaming=True, split='train')

    collected = []
    total_chars = 0 
    text_col = None

    for row in dataset:
        if text_col is None:
            text_col = "text" if "text" in row else next(k for k,v in row.items() if isinstance(v, str))
            print(f"Ustun nomi: {text_col}")
            
        raw = row.get(text_col, "")
        
        if not raw or len(raw) < 300:
            continue

        # Kirillchani tekshirib bo'lsa tashlab ketamiz.
        if CYRILLIC_RE.search(raw):
            continue

        cleaned = clean_text(raw)

        if "." not in cleaned:
            continue

        if len(cleaned) < 200:
            continue

        collected.append(cleaned)
        total_chars += len(cleaned)

        if total_chars >= max_len:
            break

    final_text = "\n".join(collected)[:max_len]

    with open(config.RAW_TEXT_PATH, "w", encoding="utf-8") as file:
            file.write(final_text)

    unique_chars = sorted(set(final_text))
    print(f"Tayyor! {len(collected)} ta toza lotincha hujjatdan {len(final_text):,} ta belgi saqlandi.")
    print(f"Fayl: {config.RAW_TEXT_PATH}")
    print(f"Noyob belgilar soni (vocab_size): {len(unique_chars)} -> {''.join(unique_chars)!r}")
    print("\nNamuna:\n", final_text[:300])

if __name__ == "__main__":
    data_load(max_len=300_000)
        

        
    
    