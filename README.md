# BERTurk ile Türkçe Varlık Tanıma (NER)

Türkçe cümlelerdeki **kişi (PER), kurum (ORG) ve yer (LOC)** adlarını bulan bir model.
Önceden eğitilmiş BERTurk modelini (`dbmdz/bert-base-turkish-cased`) PyTorch ile fine-tune ettim.
Eğitim döngüsünü Hugging Face Trainer kullanmadan, elle yazdım.

## Veri
- WikiANN Türkçe (`unimelb-nlp/wikiann`, `tr`)
- 7 etiket, BIO formatında: `O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC`
- Hızlı deneme için 5000 eğitim, 1000 test cümlesi

## Yöntem
1. Cümleler kelime listesi olarak tokenizer'a verildi (`is_split_into_words=True`, max 128 token)
2. **Etiket hizalama:** BERT kelimeleri alt parçalara bölüyor (ör. `yendikleri` → `yendi ##k ##leri`).
   Etiket kelimenin ilk parçasına verildi, diğer parçalar ve `[CLS]`/`[SEP]` `-100` aldı, loss bunları saymıyor
3. `DataCollatorForTokenClassification` ile batch içinde dolgu (etiketler için -100)
4. BERTurk + token sınıflandırma katmanı (`Linear(768, 7)`)
5. AdamW, lr = 3e-5, batch = 16, 2 epoch
6. Test: `seqeval` ile **varlık seviyesinde** precision, recall, F1
   (çok kelimeli bir varlık ancak tüm kelimeleri doğruysa doğru sayılır)

## Sonuçlar
| Varlık | Precision | Recall | F1 |
|---|---|---|---|
| PER | 0.90 | 0.90 | 0.90 |
| LOC | 0.87 | 0.91 | 0.89 |
| ORG | 0.84 | 0.80 | 0.82 |
| **micro ortalama** | 0.87 | 0.87 | **0.872** |

**Gözlem:** En zayıf sınıf ORG (F1 0.82, recall 0.80). Kurum adları çoğunlukla birden fazla
kelimeden oluşuyor ve tek bir kelime hatası tüm varlığı yanlış yapıyor. Ayrıca bazı adlar bağlama
göre hem yer hem kurum olabiliyor (ör. "Slovenya" tek başına LOC, "Slovenya Millî Basketbol Takımı" içinde ORG).

## Çalıştırma
```bash
pip install -r requirements.txt
python BERTurk_ner.py
```

## Neler öğrendim
- Cümle sınıflandırma ile token sınıflandırma arasındaki fark (çıktı `[batch, 2]` yerine `[batch, uzunluk, 7]`)
- BIO etiketlemenin, yan yana duran varlıkları ayırmak için neden gerekli olduğu
- Alt kelime tokenization'ında etiket hizalama ve -100'ün loss'taki rolü
- NER'de token doğruluğu yerine varlık seviyesinde F1 kullanmanın nedeni