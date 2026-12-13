import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForTokenClassification,
                          DataCollatorForTokenClassification)
from seqeval.metrics import classification_report, f1_score

MODEL = "dbmdz/bert-base-turkish-cased"
EGITIM_SAYISI, TEST_SAYISI = 5000, 1000
MAX_LEN, BATCH, LR, EPOCH = 128, 16, 3e-5, 2
torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Cihaz:", device)

# 1. Veri
ds = load_dataset("unimelb-nlp/wikiann", "tr")
etiket_adlari = ds["train"].features["ner_tags"].feature.names  # ['O','B-PER',...]
train = ds["train"].shuffle(seed=42).select(range(EGITIM_SAYISI))
test = ds["test"].shuffle(seed=42).select(range(TEST_SAYISI))

# 2. Tokenizer + etiket hizalama
tok = AutoTokenizer.from_pretrained(MODEL)

def hizala(ornek):
    enc = tok(ornek["tokens"], is_split_into_words=True,
              truncation=True, max_length=MAX_LEN)
    etiketler, onceki = [], None
    for w in enc.word_ids():
        if w is None or w == onceki:   # özel token ya da kelimenin devam parçası
            etiketler.append(-100)
        else:                          # kelimenin ilk parçası
            etiketler.append(ornek["ner_tags"][w])
        onceki = w
    enc["labels"] = etiketler
    return enc

train = train.map(hizala, remove_columns=train.column_names)
test = test.map(hizala, remove_columns=test.column_names)

collator = DataCollatorForTokenClassification(tok)  # input_ids'i 0, labels'ı -100 ile doldurur
train_loader = DataLoader(train, batch_size=BATCH, shuffle=True, collate_fn=collator)
test_loader = DataLoader(test, batch_size=BATCH, collate_fn=collator)

# 3. Model
model = AutoModelForTokenClassification.from_pretrained(
    MODEL, num_labels=len(etiket_adlari),
    id2label=dict(enumerate(etiket_adlari)),
    label2id={e: i for i, e in enumerate(etiket_adlari)},
).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

# 4. Eğitim
for epoch in range(EPOCH):
    model.train()
    toplam = 0
    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        toplam += loss.item()
    print(f"Epoch {epoch+1}, ortalama loss: {toplam / len(train_loader):.4f}")

# 5. Test (varlık seviyesinde, seqeval)
model.eval()
tahmin, gercek = [], []
with torch.no_grad():
    for batch in test_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits          # [batch, uzunluk, 7]
        preds = logits.argmax(dim=-1).tolist()   # her token için en olası etiket
        for p_satir, g_satir in zip(preds, batch["labels"].tolist()):
            tahmin.append([etiket_adlari[p] for p, g in zip(p_satir, g_satir) if g != -100])
            gercek.append([etiket_adlari[g] for g in g_satir if g != -100])

print("Varlık F1:", round(f1_score(gercek, tahmin), 4))
print(classification_report(gercek, tahmin))

# 6. Kaydet
model.save_pretrained("berturk_ner")
tok.save_pretrained("berturk_ner")
