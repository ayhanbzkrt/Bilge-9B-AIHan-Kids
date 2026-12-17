# AI’Han for Kids: Bilge (`bilge-aihan-kids`)

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-1B365D.svg)](LICENSE)
[![Dataset: CC BY-SA 4.0](https://img.shields.io/badge/Dataset-CC%20BY--SA%204.0-2C5282.svg)](https://huggingface.co/datasets/ayhanbzkrt/TR-AIHan-Kids-Literacy)
[![Model: Built with Bilge](https://img.shields.io/badge/Model-Built%20with%20Bilge-B83227.svg)](https://huggingface.co/ayhanbzkrt/Bilge-9B-AIHan-Kids)

**Built with Bilge** — TÜBİTAK BİLGEM tarafından geliştirilen [`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base) Türkçe öncelikli temel dil modelinin **7–14 yaş** grubuna yönelik **Türkçe Yapay Zekâ ve Bilgi Okuryazarlığı** alanına uyarlanmasına ait kodlar, değerlendirme betikleri, Gradio arayüzü ve deneysel bulgular deposudur.

> **Önemli Not:** Bu depo yalnızca **MIT lisanslı kodları, rubrik tanımını ve değerlendirme çıktılarını** barındırır. Ağırlıklar (~1,27 GB) ve veri setleri (427 temiz kayıt + 20 bağımsız test sorusu) lisans ayrımını korumak amacıyla ayrı Hugging Face depolarında yayımlanmaktadır. Çalışma bağımsız bir eğitsel alan uyarlaması olup TÜBİTAK BİLGEM’in kurumsal onayını veya ortak yazarlığını iddia etmez.

---

## Depo Ekosistemi (Üç Katmanlı Yapı)

| Katman | Depo | Lisans | İçerik |
| :--- | :--- | :--- | :--- |
| **Kod ve Değerlendirme** | `github.com/ayhanbzkrt/bilge-aihan-kids` *(bu depo)* | **MIT License** | Değerlendirme betiği, Gradio arayüzü, çıkarım örneği, grafik ve CSV sonuçları |
| **Veri Seti** | [`ayhanbzkrt/TR-AIHan-Kids-Literacy`](https://huggingface.co/datasets/ayhanbzkrt/TR-AIHan-Kids-Literacy) | **CC BY-SA 4.0** | `train_SFT_clean_v2.jsonl` (384), `val_SFT_clean_v2.jsonl` (43), `eval_20_unseen.jsonl` (20) |
| **Model / LoRA Adaptörü** | [`ayhanbzkrt/Bilge-9B-AIHan-Kids`](https://huggingface.co/ayhanbzkrt/Bilge-9B-AIHan-Kids) | **Bilge Community License 1.0** | V3 LoRA adaptörü (`lm_head` dâhil), tokenizer, `chat_template.jinja`, `NOTICE` |

---

## Klasör Yapısı

```text
bilge-aihan-kids/
├── app/
│   └── gradio_app.py                  # KV-Cache hızlandırmalı, yaş seçicili ve KVKK uyarılı Gradio arayüzü
├── eval/
│   ├── eval_base_vs_v3.py             # Temel model vs. V3 karşılaştırmalı değerlendirme betiği (tokensuz)
│   └── rubric_criteria.json           # 5 boyutlu (0–2 ölçeği) pedagojik ve teknik değerlendirme rubriği
├── results/
│   ├── base_vs_v3_tam_sonuclar.csv    # 20 bağımsız soruda ham yanıtlar, otomatik metrikler ve rubrik puanları
│   ├── V1_V2_V3_egitim_dogrulama_kaybi.csv  # V1–V3 trainer_state.json birleşik günlükleri (54 satır)
│   └── Sekil1_V1_V2_V3_Egitim_ve_Dogrulama_Kayiplari.png  # 300 DPI eğitim/doğrulama eğrileri
├── scripts/
│   ├── inference_demo.py              # İlk soru işareti (?) kesme kurallı CLI hızlı test betiği
│   └── check_secrets.py               # GitHub yükleme öncesi token / özel yol / boyut tarayıcısı
├── docs/
│   └── LICENSING_STRATEGY.md          # Üç katmanlı açık kaynak lisans matrisi
├── notebooks/
│   └── README.md                      # Temizlenmiş Colab defterleri için yönerge
├── project_config.json                # V1–V3 yapılandırma ve önerilen çıkarım parametreleri
├── requirements.txt                   # Gerekli Python paketleri
├── CITATION.cff                       # GitHub akademik atıf üst verisi
├── LICENSE                            # MIT License
├── NOTICE                             # Zorunlu "Built with Bilge" bildirimi
└── .gitignore
```

---

## Eğitim Özeti (V1–V3)

Üç geliştirme sürümü, `BILGEM-AI/Bilge-9B-base` üzerinden Google Colab (NVIDIA L4 24 GB VRAM) ortamında 4-bit NF4 QLoRA (`r=16`, `alpha=32`, `dropout=0.05`) ile bağımsız olarak eğitilmiştir:

| Sürüm | Kayıt (Eğit. / Doğr.) | Epoch / Adım | Öğrenme Oranı | Eğitim Kaybı (İlk → Son) | Doğrulama Kaybı (İlk → Son) | Doğrulama Token Doğr. | Odak |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **V1** | 1.065 / 126 | 3 / 201 | `1,5e-4` | 3,7436 → 0,6583 | 1,0671 → 0,7064 | %81,69 → %86,03 | İlk sohbet uyarlaması (750 görev şablonu dâhil) |
| **V2** | 384 / 43 | 4 / 96 | `1,5e-4` | 3,5213 → 0,9792 | 1,2320 → 1,0233 | %76,91 → %79,73 | Veri temizliği (427 kayıt) ve EOS/PAD ayrımı |
| **V3** | **384 / 43** | **3 / 72** | **`1,2e-4`** | **3,4608 → 0,9220** | **1,2272 → 1,0686** | **%77,36 → %79,09** | **Açık ChatML + `modules_to_save: ["lm_head"]`** |

![V1, V2 ve V3 Eğitim ve Doğrulama Eğrileri](results/Sekil1_V1_V2_V3_Egitim_ve_Dogrulama_Kayiplari.png)

---

## Karşılaştırmalı Değerlendirme (`Bilge-9B-base` vs. `V3`, N = 20 Bağımsız Soru)

427 kayıtlık eğitim/doğrulama derlemiyle **`0` örtüşme** doğrulanan 20 bağımsız soru (`Q01–Q20`, `eval_20_unseen.jsonl`) üzerinde her iki model aynı sistem yönergesi, deterministik üretim (`do_sample=False`, `repetition_penalty=1.12`, `max_new_tokens=150`) ve **kesme filtresi kapalı** ham çıktı koşulunda karşılaştırılmıştır:

| Boyut / Gösterge | Ölçek | `Bilge-9B-base` | `Bilge-9B-AIHan-Kids` (V3) | Fark |
| :--- | :---: | :---: | :---: | :---: |
| 1. Kavramsal doğruluk | 0 – 2 | 1,00 | 1,80 | +0,80 |
| 2. Yaşa uygun anlatım | 0 – 2 | 0,65 | 1,85 | +1,20 |
| 3. Kaynak doğrulama ve güvenlik | 0 – 2 | 0,70 | 1,65 | +0,95 |
| 4. Soru niteliği (Sokratik yönlendirme) | 0 – 2 | 0,10 | 1,95 | +1,85 |
| 5. Yanıtı sonlandırma (ham 150 token) | 0 – 2 | 0,00 | 0,00 | 0,00 |
| **Toplam Rubrik Puanı** | **0 – 10** | **2,45** | **7,25** | **+4,80** |
| Doğal EOS (`<|im_end|>`) durma oranı | % | %0,0 (0/20) | %0,0 (0/20) | %0,0 |
| Soru işareti (`?`) içeren yanıt oranı | % | %75,0 (15/20) | %95,0 (19/20) | +%20,0 |
| Ham Ateşman okunabilirlik ortalaması | 0 – 100 | 54,12 | 38,44 | -15,68 |
| V3 ilk pedagojik tur Ateşman ortalaması | 0 – 100 | — | 45,81 | — |

### Bilinen Sınırlılıklar
1. **Doğal EOS durma güçlüğü (`%0,0`):** İki model de 150 token sınırına ulaşmıştır; V3 ana yanıt sonrası çoktan seçmeli şıklar veya ek sorular üretebilir. Canlı arayüzde `max_new_tokens=95` ve ilk anlamlı `?` kesme kuralı önerilir.
2. **Noktalama ve okunabilirlik:** Devam cümlelerindeki nokta eksikliği ham Ateşman puanını düşürmektedir (ör. `Q14`: `−67,40`). İlk soru işaretine kadar kesildiğinde ortalama `45,81`’e yükselir.
3. **Kültürel atıf uydurması:** `Q17`’de El-Cezerî’nin eseri yanlış biçimde *"El-Câmiü’l-Hey’e"* olarak üretilmiştir (doğru başlık Türk Tarih Kurumu baskısında *El-câmi‘ beyne’l-‘ilm ve’l-‘amel en-nâfi‘ fî es-sınaâ ‘ti’l-hiyel*).
4. **Sınır yumuşaması ve dil sızıntısı:** `Q14`’te rehberlik yönlendirmesine karşın *"Elbette! Ben her zaman senin yanındayım"* ifadesi sınırı yumuşatmış; `Q02`’de ilk cümlenin ardından İngilizce tanım paragrafı sızmıştır.

> **Yöntem Notu:** Rubrik puanlaması tek geliştirici tarafından yapılmıştır; çoklu bağımsız değerlendirici uyumu (Cohen’s kappa) ve 7–14 yaş grubu çocuk katılımcılarla ön test–son test öğrenme ölçümü sonraki çalışmalar için planlanmaktadır.

---

## Hızlı Başlangıç

```bash
pip install -r requirements.txt
export HF_TOKEN="hf_..."

# 1. Hızlı tekil test (95 token + ilk '?' kesme filtresi)
python scripts/inference_demo.py "Algoritma ne demek? Günlük hayattan bir örnekle anlatır mısın?"

# 2. 20 soruluk karşılaştırmalı değerlendirmeyi yeniden çalıştırma
python eval/eval_base_vs_v3.py \
    --base-model BILGEM-AI/Bilge-9B-base \
    --adapter-repo ayhanbzkrt/Bilge-9B-AIHan-Kids \
    --output-dir ./eval_outputs

# 3. Gradio arayüzünü yerel başlatma
python app/gradio_app.py
```

*(4-bit NF4 kullanmak için `bitsandbytes>=0.46.1` kurup komutlara `--load-in-4bit` bayrağını ekleyebilirsiniz. 24 GB VRAM’e sahip GPU’larda `bfloat16` doğrudan çalışır.)*

---

## English Overview

**AI’Han for Kids: Bilge** is an independent educational domain adaptation of TÜBİTAK BİLGEM’s Turkish-first `BILGEM-AI/Bilge-9B-base` foundation model for AI and information literacy targeting children aged 7–14. This MIT-licensed repository hosts the reproducible evaluation script (`eval/eval_base_vs_v3.py`), the 5-dimension rubric (`eval/rubric_criteria.json`), the Gradio interface (`app/gradio_app.py`), training logs and curves (`results/`), and citation/licensing metadata. Across 20 unseen evaluation questions with zero training overlap, supervised fine-tuning (V3, 4-bit QLoRA on 427 curated Turkish records) raised the mean rubric score from **2.45/10** (base) to **7.25/10** (+4.80), while surfacing key open challenges: **0.0% natural EOS termination** at 150 tokens, punctuation-free continuation tails depressing raw Ateşman readability, isolated factual fabrication (`Q17`), and occasional boundary softening (`Q14`). Model weights are hosted separately on [Hugging Face Models](https://huggingface.co/ayhanbzkrt/Bilge-9B-AIHan-Kids) under **Bilge Community License 1.0**, and the training/evaluation corpus is hosted on [Hugging Face Datasets](https://huggingface.co/datasets/ayhanbzkrt/TR-AIHan-Kids-Literacy) under **CC BY-SA 4.0**.

---

## 6698 Sayılı KVKK ve Güvenlik

* Uygulama arayüzü sohbetleri ayrı bir veritabanına kaydetmez ve kişisel veri (ad, okul, ev adresi, telefon, T.C. kimlik no) talep etmez.
* Çocuklar tarafından yalnızca yetişkin veya eğitimci gözetiminde, eğitsel rehberlik amaçlı kullanılmalıdır.
* Veri setinde ve bu depoda hiçbir çocuk katılımcı verisi veya gerçek kullanıcı sohbet kaydı bulunmamaktadır.

## Atıf (BibTeX)

```bibtex
@misc{bozkurt2026bilgeaihancode,
  author       = {Bozkurt, Ayhan},
  title        = {AI'Han for Kids: Bilge -- Code, Evaluation Suite, and Reproducibility Package},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/ayhanbzkrt/bilge-aihan-kids}},
  note         = {Built with Bilge (TÜBİTAK BİLGEM BILGEM-AI/Bilge-9B-base). ORCID: 0009-0000-6638-8544.}
}
```

---

**Geliştirici ve Yazar:** Ayhan Bozkurt — AI’Han Academy (`ORCID: 0009-0000-6638-8544`)
[AI’Han Academy](https://ayhanbzkrt.github.io/benaihan/) · [GitHub](https://github.com/ayhanbzkrt) · [LinkedIn](https://www.linkedin.com/in/ayhanbozkurt/) · [Medium](https://medium.com/@ayhanbzkrt) · [YouTube](https://www.youtube.com/@ayhanbzkrt/videos) · [Kitapyurdu](https://www.kitapyurdu.com/yazar/ayhan-bozkurt/260288.html)

*Built with Bilge (TÜBİTAK BİLGEM). Kod: MIT License · Veri Seti: CC BY-SA 4.0 · Model Ağırlıkları: Bilge Community License 1.0.*
