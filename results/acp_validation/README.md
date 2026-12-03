# Ansys ACP doğrulama paketi

Bu klasördeki dosyalar, projedeki CLT çözücüsünü Ansys Composite PrepPost (ACP) ve
Mechanical ile bağımsız olarak doğrulamak için hazırlanmıştır. İçerdikleri:

- ACP'ye girilecek veriler
- Çözücünün beklenen sonuçları

Dosyalar şu komutla yeniden üretilir:

```powershell
.venv\Scripts\python scripts\acp_validation_package.py --config configs\thesis.yaml
```

Beklenen değerler şu koşullarda hesaplanmıştır:

- nominal malzeme (gizli numune saçılımı yok)
- 21 °C, kuru ortam
- çözücü: `analyze_laminate`

Vekil modelin (surrogate) tahmini yalnızca bilgi için verilmiştir. Asıl karşılaştırma
**ACP ile CLT çözücüsü** arasındadır.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `material_IM7-8552.csv` | Engineering Data malzeme kartı (alan adlarıyla) |
| `case_X_layup.csv` | Tabaka tablosu. Tabaka 1 en alttadır (z = −h/2), açılar x ekseninden +z normaline göre sağ el kuralıyla ölçülür |
| `case_X_plies.csv` | Tabaka ortasında beklenen değerler: σ1, σ2, τ12; 5 kriter için FI, R ve IRF = 1/R; artık (kürlenme) gerilmeler; toplam gerilmeler |
| `summary.csv` | Laminat düzeyindeki değerler: ε0, Ex/Ey/Gxy, A/D matrisleri, SF ve kritik tabaka, burkulma katsayısı, vekil model tahmini |
| `cases.json` | Yukarıdakilerin tamamı tek dosyada |
| `comparison_template.csv` | ACP sonuçlarını yazacağın boş karşılaştırma tablosu |

## Durumlar

Malzeme her durumda IM7/8552'dir.

| Durum | Layup | h [mm] | N = (Nx, Ny, Nxy) [N/mm] | Hashin SF (mekanik) | Kritik tabaka | Burkulma λcr | Neyi doğrular |
|---|---|---|---|---|---|---|---|
| A | [0/45/−45/90/0/45/−45/90]s | 2,096 | (600, 200, 100) | 1,673 | 4 (90°), matris | — | Yarı-izotropik referans; gerilmeler ve FPF |
| B | [0/45/0/45/0/0/45/0/0/45/0]s | 2,882 | (600, 200, 100) | 2,178 | 2 (45°), matris | — | Optimizasyondaki en hafif uygun Pareto tasarımı |
| C | [45/−45/0/0/90/0]s | 1,572 | (−12, −4, 3,2) | 66,6 | 2, fiber | 1,539 | Basma + kayma burkulması (D16, D26 ≠ 0) |

Kürlenme artık gerilmeleri de dahil edildiğinde Hashin SF değerleri şöyledir:

- A: 0,570
- B: 1,615
- C: 63,6

Bu değerler `hashin_SF_with_residual` sütunundadır. Veri setindeki `safety_factor` da bu
tanımı kullanır.

## Mechanical ve ACP kurulumu

### 1. Geometri

- 200 × 200 mm kare yüzey (surface body)
- Merkez (0, 0) noktasında
- Yaklaşık 20 × 20 kabuk eleman (SHELL181)

Gerilme durumu düzgün dağılımlı olduğu için ağ yoğunluğu sonucu etkilemez. Burkulmada
yakınsamayı görmek için ağı 40 × 40 yapıp karşılaştır.

### 2. Malzeme

`material_IM7-8552.csv` dosyasındaki değerleri Engineering Data'ya gir:

- Orthotropic Elasticity
- Orthotropic Stress Limits (basma değerleri negatif girilir)
- Orthotropic Secant CTE
- Zero-Thermal-Strain Reference Temperature = 180 °C

### 3. ACP

- **Fabric:** kalınlık 0,131 mm.
- **Rosette:** global x ekseni (0° = x).
- **Oriented Selection Set:** normal +z yönünde.
- **Modeling Ply:** her tabaka için bir tane oluştur. Sırayı `case_X_layup.csv` dosyasından,
  1. tabakadan (alttan) başlayarak gir.
- **Laminate offset:** orta yüzey (middle), çünkü CLT referans düzlemi orta düzlemdir.

### 4. Sınır koşulları

Rijit cisim hareketini engelleyen en az sayıda kısıt kullan. Fazladan kısıt koyarsan
gerilme durumu artık düzgün olmaz.

- Bütün kenarlarda UZ = 0 (basit mesnet).
- Köşe (−100, −100): UX = UY = 0.
- Köşe (−100, +100): UX = 0.

### 5. Yükler

Yükleri kenar kuvveti olarak uygula; N değeri N/mm, kenar uzunluğu 200 mm'dir.

- **x = ±100 kenarları:** dışa doğru normal kuvvet Nx·200 N (basmada içe doğru).
- **y = ±100 kenarları:** Ny·200 N.
- **Kayma:** dört kenarın hepsine teğetsel Nxy·200 N. Yönleri öyle seç ki x = +100
  kenarında +y, y = +100 kenarında +x yönünde olsun; karşı kenarlarda tersi.

Örnek: A durumunda x kenarlarına 120 000 N, y kenarlarına 40 000 N ve her kenara
20 000 N teğetsel kuvvet uygulanır.

### 6. İki analiz

1. **Mekanik (ana karşılaştırma):** Ortam sıcaklığı = referans sıcaklık (180 °C) ya da
   termal yük yok. Beklenen değerler `*_mech` sütunlarındadır.
2. **Kürlenme artık gerilmeleri:** Yalnızca termal yük uygula, mekanik yük yok. Sıcaklığı
   180 °C'den 21 °C'ye indir (ΔT = −159 K). Beklenen değerler `s*_residual_MPa`
   sütunlarındadır.

ACP'nin rezerv faktörü toplam yükü (termal + mekanik) ölçeklendirir. Bu projede ise
yalnızca mekanik yük ölçeklendirilir. Bu yüzden termal analizde SF değerini değil,
**yalnızca gerilmeleri** karşılaştır.

### 7. Burkulma (C durumu)

1. Static Structural analizini (mekanik yük) Eigenvalue Buckling analizine bağla.
2. İlk pozitif yük çarpanı λcr'dir; beklenen değer `buckling_load_factor` = 1,539.

Çözücü 7 × 7 terimli sinüs serisiyle Rayleigh-Ritz yöntemini kullanır. D16 ≠ 0 olduğunda
bu seri bir üst sınır verir, bu yüzden FE sonucunun birkaç yüzde **düşük** çıkması beklenir.

## Neler okunmalı ve kabul ölçütleri

Tabaka gerilmelerini **tabaka ortasında (Middle)** ve tabaka malzeme koordinatlarında
(1-2) oku. Bunun için ACP'de Ply-wise Stresses ve Middle seçilir. Sonucu plakanın ortasındaki
bir elemandan al.

| Büyüklük | Beklenen fark |
|---|---|
| ε0, Ex, Ey (Mechanical / ACP laminat özellikleri) | < %0,5 |
| Tabaka σ1, σ2, τ12 (mekanik ve artık) | < %1 |
| Maksimum gerilme ve Tsai-Wu IRF, kritik tabaka | < %1, aynı tabaka |
| Hashin IRF | < %1 (formül notuna bak) |
| Burkulma λcr | FE değeri %0–5 daha düşük |

### Kriter notları

- **Tsai-Wu:** Ansys'teki XY etkileşim katsayısı Cxy = −1 (varsayılan) seçilir. Bu, çözücüdeki
  F12 = −½·√(F11·F22) tanımına karşılık gelir.
- **Hashin:** Çözücü Hashin (1980) düzlem gerilme sürümünü kullanır:
  - fiber çekme: (σ1/Xt)² + (τ12/S12)²
  - fiber basma: (σ1/Xc)²
  - matris çekme: (σ2/Yt)² + (τ12/S12)²
  - matris basma: (σ2/2S23)² + [(Yc/2S23)² − 1]·σ2/Yc + (τ12/S12)²
  - Buradaki S23 = Yc / (2·tan 53°) = 75,36 MPa'dır ve malzeme kartında Shear YZ olarak verilmiştir.

  ACP'deki Hashin seçeneği (2D/3D, fiber çekmede kayma terimi) bu tanımdan farklıysa, A
  ve B durumlarında kritik mod matris çekmesi olduğu için sonuç değişmez. Farkı görürsen
  maksimum gerilme ve Tsai-Wu karşılaştırmasını esas al.
- **Delaminasyon:** Serbest kenar delaminasyonu (Kim-Soni) kabuk modelinde yoktur ve
  karşılaştırmanın dışındadır. Tezde bunu sınırlılık olarak belirt.
