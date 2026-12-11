# CS 423 Proje — Commit ve uygulama planı (12-18 Aralık)

> **Proje:** Where Does Geometry Break? Classical vs. Learned Document Localization
> **Ekip:** Barlas (M3/M4, değerlendirme, repo sahibi) · Gürsel (altyapı, M1) · Cihangir (M2, hata analizi)
> **Teslim:** 18 Aralık, rapor PDF + kod ZIP'i LMS'e · **Sunum:** 18 Aralık (gönüllü), en geç 25 Aralık
> **Kaynak:** dört parça repo (`CS_423_Project_Gursel/_Cihangir/_Barlas`, `CS423_Project_MainRepo`).
> Kod, sonuçlar ve rapor bölümleri orada hazır. Bu plan onları **yeni bir teslim reposuna**,
> herkesin kendi hesabından, mantıklı bir sırayla taşımak için.

---

## 0. Genel akış

```
Aşama 0  Anlama oturumları (projeyi öğren)                         ← sonra konuşacağız
Aşama 1  Hazırlık: commit paketleri + kampüs setini kapsamdan çıkar
Aşama 2  Yeni repo + commit dalgaları A → G (kod, sonuçlar, analiz)
Aşama 3  Rapor commit'leri + Abstract + Acknowledgement (AI beyanı)
Aşama 4  Sunum
Aşama 5  Son birleştirme, ZIP, teslim
```

| Gün | Ne yapılır |
|---|---|
| **Cmt 12 Ara** | Aşama 0: genel resim oturumu · Aşama 1: paketler hazırlanır · yeni repo açılır (A) |
| **Paz 13 Ara** | Gürsel'in altyapı dalgası (B) · Gürsel/Cihangir/Barlas oturumları |
| **Pzt 14 Ara** | Yöntem dalgası (C), üçü paralel |
| **Sal 15 Ara** | Değerlendirme (D) + analiz (E) |
| **Çar 16 Ara** | Rapor commit'leri (F), PDF derlenir, sayfa kontrolü |
| **Per 17 Ara** | Abstract + Acknowledgement, README son hali, slaytlar, akşam **prova** |
| **Cum 18 Ara** | ZIP + rapor LMS'e (öğlene kadar), sunum |

Her kişi kendi dalgasına başlamadan önce **kendi kısmının anlama oturumunu bitirmiş olmalı**
(sunumda ve bireysel katkı değerlendirmesinde soruları kendisi cevaplayacak).

---

## 1. Aşama 0 — Anlama oturumları (başlıklar, içerik sonra)

| # | Kim | Konu |
|---|---|---|
| O1 | Hepimiz | Problem, araştırma sorusu, veri setleri, dört yöntem, sonuçların hikâyesi |
| O2 | Gürsel | Veri hazırlama, split, metrikler (JI, köşe hatası), düzleştirme, M1 |
| O3 | Cihangir | M2 (Hough dörtgen arama), eşik ayarı, duyarlılık, hata analizi |
| O4 | Barlas | M3 (U-Net), M4 (heatmap + soft-argmax), eğitim, tam değerlendirme, CPU süresi, demo |
| O5 | Hepimiz | Kampüs seti kararı ve rapordaki karşılığı · sunum provası öncesi soru-cevap |

---

## 2. Aşama 1 — Hazırlık (Barlas + Claude, 12 Aralık)

1. **Commit paketleri:** Parça repolardaki dosyalar, tek repo yapısına uyarlanmış son
   halleriyle commit numarasına göre klasörlenir (`paketler/<kişi>/<commit no>/`). Her klasörde
   kopyalanacak dosyalar ve hazır commit mesajı bulunur. Uyarlamalar:
   - `pyproject.toml`'daki `docloc-core @ git+https://...Gursel` bağımlılıkları kalkar (aynı repoda).
   - `report/sync_sections.sh` kalkar; bölümler doğrudan `report/sections/` altında.
   - Kampüs seti kapsamdan çıkarılmış haller (madde 2).
2. **Kampüs seti:** Fotoğraf çekilemiyor → kapsamdan çıkar. Kod, tablo ve rapordaki
   "üç test seti" ifadeleri iki test setine (SmartDoc test + MIDV-500) iner. Data ve Conclusion'da
   proposal'dan sapma tek cümleyle belirtilir (gelecek çalışma). Etkilenen dosyalar:
   - Gürsel: `data.py`, `api.py`, `evaluate.py`, `tools/label_campus.py`, `dataset_stats.py`,
     testler, `protocol.md`, rapor (introduction, data, protocol, method_m1)
   - Cihangir: `tables.py`, `gallery.py`, `test_analysis.py`, rapor (error_analysis, conclusion)
   - Barlas: `full_eval.py`, rapor (results)
3. **Ekip bilgisi:** Kapakta üç kişi, ad + öğrenci numarası (Cihangir ve Gürsel'den alınacak).

---

## 3. Aşama 2 — Yeni repo ve commit sırası

### Kurallar

- Repo: Barlas açar (ör. `CS423_DocLocalization`), Gürsel ve Cihangir'i collaborator ekler.
- Herkes kendi bilgisayarında, kendi hesabıyla: `git config user.name` / `user.email` kendi bilgisi.
- **Her commit'ten önce `git pull --rebase`**, sonra commit, hemen push. Aynı dosyaya iki kişi
  aynı anda dokunmaz; ortak dosyalar (`pyproject.toml`, `requirements.txt`, `README.md`) sırayla.
- Commit mesajları İngilizce, kısa, emir kipinde (parça repolardaki gibi).
- Veri setleri repoya girmez; yalnızca indirme betiği ve sonuç dosyaları.
- 🔒 = **senkron noktası:** listedeki commit push edilmeden sonraki dalga başlamaz.

### Yeni repo yapısı

```
README.md  pyproject.toml  requirements.txt  .gitignore
docloc_core/        Gürsel   (veri, metrikler, düzleştirme, değerlendirme, M1)
docloc_hough/       Cihangir (M2)
docloc_analysis/    Cihangir (duyarlılık, hata analizi, galeri)
docloc_learned/     Barlas   (M3, M4, eğitim)
scripts/  tests/  notebooks/  results/  docs/
report/             IEEE rapor (sections/, tables/, figures/)
slides/             sunum PDF'i
```

### Dalga A — İskelet (Barlas)

| # | Kim | Commit | Dosyalar |
|---|---|---|---|
| A1 | Barlas | Initialize repository with README and gitignore | `README.md` (başlık + ekip), `.gitignore` |
| A2 | Barlas | Add project proposal and task allocation | `docs/CS423_Proposal.pdf`, `docs/task_allocation.md` |

### Dalga B — Altyapı (Gürsel) · herkes bunu bekler

| # | Kim | Commit | Dosyalar |
|---|---|---|---|
| B1 | Gürsel | Add package setup and core dependencies | `pyproject.toml`, `requirements.txt`, `docloc_core/__init__.py` |
| B2 | Gürsel | Add dataset download script | `scripts/download_data.sh`, README "Data" bölümü |
| B3 | Gürsel | Add SmartDoc and MIDV-500 loaders with document-level split | `docloc_core/data.py`, `scripts/prepare_smartdoc.py`, `scripts/prepare_midv500.py`, `tests/test_data.py` |
| B4 | Gürsel | Add dataset statistics | `scripts/dataset_stats.py`, `results/data_counts.json` |
| B5 | Gürsel | Add JI and corner error metrics | `docloc_core/metrics.py`, `tests/test_metrics.py` |
| B6 | Gürsel | Add shared rectification step | `docloc_core/rectify.py` |
| B7 🔒 | Gürsel | Add method interface and evaluation runner | `docloc_core/api.py`, `docloc_core/evaluate.py`, `docloc_core/methods/__init__.py`, `tests/test_api.py`, `tests/test_evaluate.py` |
| B8 | Gürsel | Document the evaluation protocol | `docs/protocol.md` |

### Dalga C — Yöntemler (B7'den sonra, üçü paralel)

Ortak dosyalara (pyproject, requirements, README) ekleme yapan commit'ler sırayla: önce C4, sonra C7.

| # | Kim | Commit | Dosyalar |
|---|---|---|---|
| C1 | Gürsel | Add M1 contour baseline | `docloc_core/methods/m1_contour.py`, `tests/test_m1.py` |
| C2 | Gürsel | Tune M1 thresholds on validation | `scripts/tune_m1.py`, `scripts/plot_m1_grid.py`, `results/m1_tuning/` |
| C3 🔒 | Gürsel | Add M1 test results | `results/m1/` |
| C4 | Cihangir | Add M2 Hough quadrilateral search | `docloc_hough/`, `tests/test_m2.py`, `tests/test_imports.py`, pyproject'e paket |
| C5 | Cihangir | Tune M2 parameters on validation | `scripts/tune_m2.py`, `results/m2_tuning/` |
| C6 🔒 | Cihangir | Add M2 test results | `results/m2/` |
| C7 | Barlas | Add dataset and shared utilities for learned models | `docloc_learned/__init__.py`, `dataset.py`, `common.py`, `registry.py`, `tests/conftest.py`, `tests/test_dataset.py`, `tests/test_common.py`, torch bağımlılıkları |
| C8 | Barlas | Add M3 segmentation model with quadrilateral fitting | `docloc_learned/m3.py`, `tests/test_m3.py` |
| C9 | Barlas | Add M4 corner heatmap model with soft-argmax | `docloc_learned/m4.py`, `tests/test_m4.py` |
| C10 | Barlas | Add training script and Colab notebook | `docloc_learned/train.py`, `notebooks/train_colab.ipynb` |
| C11 🔒 | Barlas | Add training logs for three seeds | `results/train_logs/`, `scripts/training_log.py`, `results/training_log.csv` |

### Dalga D — Tam değerlendirme (Barlas · C3, C6, C11'den sonra)

| # | Kim | Commit | Dosyalar |
|---|---|---|---|
| D1 | Barlas | Add full evaluation over all methods and test sets | `scripts/full_eval.py`, `tests/test_tools.py` |
| D2 🔒 | Barlas | Add final test results and summary table | `results/final/`, `results/summary_*`, `results/summary_runs.json` |
| D3 | Barlas | Add CPU timing measurement | `scripts/cpu_timing.py`, `results/cpu_timing*` |
| D4 | Barlas | Add phone-photo-to-scan demo | `scripts/demo.py`, `results/demo/` |

### Dalga E — Analiz (Cihangir · D2'den sonra)

| # | Kim | Commit | Dosyalar |
|---|---|---|---|
| E1 | Cihangir | Add threshold sensitivity analysis for M1 and M2 | `docloc_analysis/__init__.py`, `sensitivity.py`, `scripts/sensitivity.py`, `tests/test_sensitivity.py`, `results/sensitivity/` |
| E2 | Cihangir | Add error breakdown by background and condition | `docloc_analysis/tables.py`, `scripts/error_analysis.py`, `tests/test_analysis.py`, `results/error_analysis/` tabloları |
| E3 | Cihangir | Add failure gallery | `docloc_analysis/gallery.py`, galeri görselleri |

### Dalga G — README (her dalganın sonunda, kendi bölümü)

| # | Kim | Commit |
|---|---|---|
| G1 | Gürsel | Document data preparation, evaluation and M1 in README |
| G2 | Cihangir | Document M2 and error analysis in README |
| G3 | Barlas | Document training, evaluation, timing and demo in README |

---

## 4. Aşama 3 — Rapor (16-17 Aralık)

| # | Kim | Commit | Dosyalar |
|---|---|---|---|
| F1 | Barlas | Add IEEE report skeleton | `report/main.tex`, `report/README.md`, boş `abstract.tex`, `acknowledgement.tex` |
| F2 | Gürsel | Add preamble, bibliography, introduction and related work | `report/preamble.tex`, `references.bib`, `sections/introduction.tex`, `sections/related_work.tex` |
| F3 | Gürsel | Add data, protocol and M1 sections | `sections/data.tex`, `protocol.tex`, `method_m1.tex`, `figures/m1_grid.png` |
| F4 | Cihangir | Add M2 section | `sections/method_m2.tex`, `figures/m2_sensitivity.png` |
| F5 | Barlas | Add learned methods and results sections | `sections/method_m3_m4.tex`, `results.tex`, `tables/summary_table.tex`, `tables/cpu_timing.tex` |
| F6 | Cihangir | Add error analysis and conclusion | `sections/error_analysis.tex`, `conclusion.tex`, `tables/breakdown.tex`, `midv500_condition_mean_ji.tex`, `prediction_shapes.tex`, `figures/gallery_overview.jpg` |
| F7 | Barlas | Add abstract | `abstract.tex` (birlikte yazılır, Barlas commit'ler) |
| F8 | Gürsel → Cihangir → Barlas | Add contribution and AI statement for <ad> | `acknowledgement.tex` (herkes kendi satırını, sırayla) |
| F9 | Barlas | Build report and fix layout | PDF derlenir, 6-10 sayfa kontrolü, taşan tablo/şekil düzeltmesi |

---

## 5. AI beyanı planı

Yaklaşım: bir öğrencinin bu projede takılıp AI'a soracağı yerler. Kavram açıklama, kütüphane
kullanımı, hata ayıklama, LaTeX ve dil düzeltme syllabus'ta serbest kategoride. **Herkes kendi
maddelerini anlama oturumunda tek tek görür ve sunumda sorulursa anlatabilir.**

| Kim | AI'a danışılan yerler |
|---|---|
| **Gürsel** | SmartDoc ground-truth dosya formatını okuma ve videodan kare çıkarma · JI'nın belge düzleminde hesaplanması (homografi + `shapely` poligon kesişimi) için yöntem açıklaması · IEEE LaTeX şablonu ve BibTeX girdileri · Introduction/Related Work dil düzeltmesi |
| **Cihangir** | `HoughLinesP` çıktısını yatay/dikey gruplara ayırma ve homojen koordinatla çizgi kesişimi · kadraj dışı köşede hata ayıklama · matplotlib ile galeri ızgarası düzeni · hata analizi bölümünün dil düzeltmesi |
| **Barlas** | `segmentation_models_pytorch` + MobileNetV3 encoder'ın Colab'da kurulumu · soft-argmax'ın türevlenebilir uygulaması · maskeden dörtgen çıkarma (`approxPolyDP` / `minAreaRect`) seçenekleri · CPU süre ölçümünde thread ayarı · sonuç tablolarının LaTeX biçimi |
| **Hepimiz** | Rapor genelinde İngilizce dil ve üslup düzeltmesi |

Beyan iskeleti (`acknowledgement.tex`, İngilizce):

> *Contributions.* Gürsel: …; Cihangir: …; Barlas: … (görev tablosundan, kişi başı bir satır).
> *Use of AI tools.* We used <araç> as allowed by the course guideline for concept explanations,
> library usage, debugging and language editing. Specifically: <kişi başı maddeler>. The method
> design, experiments, analysis and conclusions are the team's own; we checked every suggestion
> before using it.

---

## 6. Aşama 4 — Sunum (10-15 dk, 10-15 slayt, herkes konuşur)

| Sıra | Konuşan | Slaytlar | Süre |
|---|---|---|---|
| 1 | Gürsel | Başlık · problem ve araştırma sorusu · ilgili çalışma · veri ve split · metrikler · M1 | ~5 dk, 5 slayt |
| 2 | Cihangir | M2: Hough dörtgen arama, kadraj dışı köşe | ~2 dk, 2 slayt |
| 3 | Barlas | M3 ve M4 · genel sonuç tablosu · CPU süresi · demo | ~5 dk, 4 slayt |
| 4 | Cihangir | Nerede bozuluyor? (galeri, koşul tablosu) · sonuç | ~3 dk, 2 slayt |

- Herkes kendi slaytlarını 17 Aralık öğlene kadar hazırlar; Barlas tek dosyada birleştirir.
- Tek şablon, rapordaki şekil ve tablolar yeniden kullanılır.
- **Demo:** canlı çalıştırma + yedek olarak önceden kaydedilmiş çıktı (`results/demo/`).
- 17 Aralık akşamı prova: süre tutulur, her kişiye en olası 3 soru sorulur.
- Son PDF `slides/` altına commit'lenir (Barlas).

---

## 7. Aşama 5 — Son birleştirme ve teslim kontrol listesi

- [ ] Temiz klonda `pip install -e .[dev]` ve `pytest` geçiyor
- [ ] README: kurulum, veri indirme, değerlendirme, eğitim, demo komutları; ekip ve kim ne yaptı
- [ ] Raporda kampüs seti yalnızca kapsam dışı notu olarak geçiyor; tablolar iki test seti
- [ ] Rapor 6-10 sayfa, IEEE formatı, Acknowledgement dolu, kaynaklar tam
- [ ] Kapakta üç kişi, ad + numara
- [ ] ZIP: kod + README + `results/` (veri setleri ve ağırlık dosyaları hariç; ağırlıklar için link)
- [ ] Commit geçmişinde her üyenin kendi commit'leri görünüyor (`git shortlog -sn`)
- [ ] 18 Aralık öğlene kadar LMS'e yüklendi (geç teslim günlük %25, uzatma yok)
