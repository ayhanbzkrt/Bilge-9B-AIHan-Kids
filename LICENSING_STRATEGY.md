# Açık Kaynak Lisans Stratejisi (Üç Katmanlı Model)

`BILGEM-AI/Bilge-9B-base` temel modeli ve türetilen kaynakların farklı kullanım koşullarına sahip olması nedeniyle **AI’Han for Kids: Bilge** ekosistemi tek bir depo yerine üç ayrı lisans katmanıyla yapılandırılmıştır:

| Proje Bileşeni | Konum | Lisans | Gerekçe ve Uyum Notu |
| :--- | :--- | :--- | :--- |
| **1. Kod, Değerlendirme Betikleri ve Arayüz** | GitHub (`bilge-aihan-kids`) | **MIT License** | Akademik ve topluluk yeniden kullanımını en üst düzeye çıkarır (`LICENSE`). |
| **2. Hibrit Pedagojik Veri Seti** | Hugging Face Datasets (`TR-AIHan-Kids-Literacy`) | **CC BY-SA 4.0** | OECD/AB (CC BY 4.0) ve UNESCO (CC BY-SA 3.0 IGO) uyarlama koşullarıyla uyumludur. |
| **3. İnce Ayarlı Model / LoRA Ağırlıkları** | Hugging Face Models (`Bilge-9B-AIHan-Kids`) | **Bilge Community License 1.0** | `BILGEM-AI/Bilge-9B-base` türevi ağırlıklar TÜBİTAK BİLGEM koşullarına tabidir (`Built with Bilge` ve `NOTICE` bildirimi zorunlu). |

## Zorunlu Atıf Bildirimi (`NOTICE`)

> Built with Bilge (TÜBİTAK BİLGEM `BILGEM-AI/Bilge-9B-base`).
> Model ağırlıkları ve LoRA adaptörü, TÜBİTAK BİLGEM Bilge Community License 1.0 ([bilge.gov.tr/license](https://bilge.gov.tr/license)) koşulları kapsamında geliştirilmiştir.

## Paylaşım Sınırları
* 13 kurumsal raporun tam metin PDF dosyaları telif koşulları nedeniyle depolarda paylaşılmaz; yalnızca yeniden yazılmış pedagojik JSONL uyarlamaları Hugging Face Datasets deposunda sunulur.
* V1 döneminde oluşturulan ve veri sızıntısı içerdiği saptanan eski `TR_AIHan_Kids_test_SFT.jsonl` (62 kayıt) dosyası değerlendirme amaçlı yayımlanmamaktadır.
