# Tez Tabloları

Tüm değerler `results/` klasöründeki CSV dosyalarından `scripts/make_thesis_tables.py` ile otomatik üretilmiştir. Ondalık ayırıcı virgüldür. Test kümesi 5.916 örnektir (eğitimde görülmemiş istifleme dizileri), zorlama testi 4.278 örnektir. Derin öğrenme modelleri 3 üyeli topluluk (ensemble) ortalamasıdır.

## Tablo 1. Veri seti özeti

| Özellik | Değer |
|---|---|
| Toplam örnek | 54.171 |
| Eğitim / doğrulama / test | 40.077 / 8.178 / 5.916 |
| Zorlama testi (ayrı) | 4.278 |
| Kaynak: rastgele tasarım | 39.418 (%72,8) |
| Kaynak: uyarlamalı, optimizasyon (2. tur) | 3.739 (%6,9) |
| Kaynak: uyarlamalı, optimizasyon (1. tur) | 3.721 (%6,9) |
| Kaynak: uyarlamalı, kuplajlı (1. tur) | 2.165 (%4,0) |
| Kaynak: uyarlamalı, kuplajlı (2. tur) | 2.130 (%3,9) |
| Kaynak: hedefli, tasarım uzayından rastgele | 1.574 (%2,9) |
| Kaynak: hedefli, optimizasyon popülasyonları | 1.424 (%2,6) |
| Malzeme: IM7/8552 | 12.962 (%23,9) |
| Malzeme: T300/5208 | 10.544 (%19,5) |
| Malzeme: Kevlar49/epoxy | 10.435 (%19,3) |
| Malzeme: AS4/3501-6 | 10.357 (%19,1) |
| Malzeme: E-glass/epoxy | 9.873 (%18,2) |
| Yük tipi: iki eksenli | 8.827 (%16,3) |
| Yük tipi: birleşik | 8.807 (%16,3) |
| Yük tipi: tek eksenli x | 8.774 (%16,2) |
| Yük tipi: kayma | 8.662 (%16,0) |
| Yük tipi: tek eksenli y | 8.643 (%16,0) |
| Yük tipi: tasarım (optimizasyon) | 6.780 (%12,5) |
| Yük tipi: rastgele | 3.678 (%6,8) |
| Belirleyici mod: burkulma | 31.110 (%57,4) |
| Belirleyici mod: malzeme hasarı | 21.629 (%39,9) |
| Belirleyici mod: delaminasyon | 1.432 (%2,6) |
| Kritik hasar modu: matris | 36.650 (%67,7) |
| Kritik hasar modu: lif | 17.521 (%32,3) |

## Tablo 2. Test kümesi R² (fiziksel birimlerde)

| Çıktı | Doğrusal regresyon | Rastgele orman | Gradyan artırma | MLP | ResMLP | 1D-CNN | Fizik-bilgili hibrit |
|---|---|---|---|---|---|---|---|
| Yapısal emniyet katsayısı (SF) | 0,377 | 0,401 | 0,882 | 0,960 | 0,958 | 0,978 | 0,969 |
| Göçme SF (burkulma-sonrası izinli) | 0,561 | 0,557 | 0,883 | 0,963 | 0,969 | 0,981 | 0,972 |
| Malzeme SF (FPF) | 0,586 | 0,573 | 0,852 | 0,963 | 0,974 | 0,981 | 0,958 |
| FPF yükü [N/mm] | 0,503 | 0,595 | 0,861 | 0,951 | 0,966 | 0,977 | 0,947 |
| LPF yükü [N/mm] | 0,503 | 0,604 | 0,837 | 0,938 | 0,951 | 0,965 | 0,918 |
| Ters burkulma yükü 1/N_cr [mm/N] (tüm örnekler) | 0,284 | 0,565 | 0,975 | 0,952 | 0,977 | 0,985 | 0,971 |
| Burkulma yükü N_cr [N/mm] (yalnız burkulan) | -280,534 | 0,002 | -38,407 | -34,685 | -24,445 | -25,665 | -8,882 |
| Ters delaminasyon yükü 1/N_d [mm/N] (tüm örnekler) | 0,289 | -0,420 | 0,067 | 0,423 | 0,489 | 0,620 | 0,608 |
| Maks. hasar indeksi | 0,229 | 0,358 | 0,659 | 0,827 | 0,810 | 0,934 | 0,923 |
| Ex [MPa] | 0,832 | 0,747 | 0,970 | 0,990 | 0,993 | 0,995 | 0,993 |
| Gxy [MPa] | 0,748 | 0,572 | 0,855 | 0,986 | 0,991 | 0,994 | 0,992 |
| D11 [N·mm] | 0,964 | 0,845 | 0,991 | 0,981 | 0,990 | 0,992 | 0,990 |
| Maks. yer değiştirme [mm] | 0,615 | 0,670 | 0,884 | 0,887 | 0,971 | 0,987 | 0,987 |
| Maks. birim şekil değiştirme | 0,513 | 0,660 | 0,910 | 0,923 | 0,973 | 0,987 | 0,991 |

Not: Burkulma, ters burkulma yükü 1/N_cr ≥ 0 olarak öğrenilir; çekme gibi plağı burkutamayan yüklerde 1/N_cr = 0'dır (yapay tavan değeri yoktur). N_cr satırı yalnız gerçekte burkulabilen 4.301 test örneği üzerinden hesaplanır.

## Tablo 3. Burkulma: ters yük, burkulan örnekler ve burkulmanın belirleyici olduğu örnekler

| Model | R² 1/N_cr (tüm örnekler) | R² N_cr (burkulan) | R² log N_cr (burkulan) | Medyan bağıl hata N_cr [%] | R² N_cr (burkulma belirleyici) |
|---|---|---|---|---|---|
| Doğrusal regresyon | 0,284 | -280,534 | -0,021 | 58,2 | -669913,556 |
| Rastgele orman | 0,565 | 0,002 | 0,837 | 46,8 | 0,684 |
| Gradyan artırma | 0,975 | -38,407 | 0,918 | 10,2 | -3478,192 |
| MLP | 0,952 | -34,685 | 0,922 | 10,5 | -24,545 |
| ResMLP | 0,977 | -24,445 | 0,924 | 9,4 | -3484,019 |
| 1D-CNN | 0,985 | -25,665 | 0,951 | 8,8 | 0,956 |
| Fizik-bilgili hibrit | 0,971 | -8,882 | 0,973 | 8,8 | 0,946 |

Not: N_cr çok geniş bir aralığa yayılır (birkaç N/mm'den 10⁵ N/mm'nin üzerine). Tüm burkulan örneklerde fiziksel ölçekteki R², tasarımı etkilemeyen çok büyük N_cr değerlerindeki mutlak hatalarca belirlenir ve negatif çıkabilir. Tasarım açısından anlamlı olanlar log ölçekteki R², bağıl hata ve yapısal emniyet katsayısını burkulmanın belirlediği örneklerdeki R²'dir.

## Tablo 4. Ana çıktılar için hata metrikleri (test)

| Model | Çıktı | R² | MAE | RMSE | Medyan bağıl hata [%] | %95 bağıl hata [%] |
|---|---|---|---|---|---|---|
| Doğrusal regresyon | Yapısal emniyet katsayısı (SF) | 0,377 | 0,924 | 2,358 | 49,4 | 226,5 |
| Doğrusal regresyon | FPF yükü [N/mm] | 0,503 | 316,1 | 516,7 | 37,4 | 157,8 |
| Rastgele orman | Yapısal emniyet katsayısı (SF) | 0,401 | 0,840 | 2,311 | 46,0 | 150,3 |
| Rastgele orman | FPF yükü [N/mm] | 0,595 | 271,1 | 466,9 | 29,8 | 117,3 |
| Gradyan artırma | Yapısal emniyet katsayısı (SF) | 0,882 | 0,343 | 1,026 | 12,0 | 52,8 |
| Gradyan artırma | FPF yükü [N/mm] | 0,861 | 157,2 | 273,4 | 17,4 | 60,5 |
| MLP | Yapısal emniyet katsayısı (SF) | 0,960 | 0,215 | 0,596 | 9,7 | 36,4 |
| MLP | FPF yükü [N/mm] | 0,951 | 91,7 | 161,5 | 9,8 | 35,3 |
| ResMLP | Yapısal emniyet katsayısı (SF) | 0,958 | 0,196 | 0,613 | 8,5 | 32,2 |
| ResMLP | FPF yükü [N/mm] | 0,966 | 79,1 | 135,8 | 8,9 | 30,8 |
| 1D-CNN | Yapısal emniyet katsayısı (SF) | 0,978 | 0,166 | 0,445 | 7,7 | 31,1 |
| 1D-CNN | FPF yükü [N/mm] | 0,977 | 65,6 | 111,2 | 7,3 | 27,6 |
| Fizik-bilgili hibrit | Yapısal emniyet katsayısı (SF) | 0,969 | 0,187 | 0,525 | 8,3 | 32,7 |
| Fizik-bilgili hibrit | FPF yükü [N/mm] | 0,947 | 85,1 | 168,1 | 8,5 | 31,9 |

## Tablo 5. Medyan bağıl hata [%] (test)

| Çıktı | Doğrusal regresyon | Rastgele orman | Gradyan artırma | MLP | ResMLP | 1D-CNN | Fizik-bilgili hibrit |
|---|---|---|---|---|---|---|---|
| Yapısal emniyet katsayısı (SF) | 49,4 | 46,0 | 12,0 | 9,7 | 8,5 | 7,7 | 8,3 |
| Göçme SF (burkulma-sonrası izinli) | 32,8 | 26,2 | 13,3 | 8,5 | 7,5 | 6,4 | 7,2 |
| Malzeme SF (FPF) | 37,4 | 31,1 | 18,1 | 9,8 | 8,9 | 7,3 | 8,5 |
| FPF yükü [N/mm] | 37,4 | 29,8 | 17,4 | 9,8 | 8,9 | 7,3 | 8,5 |
| LPF yükü [N/mm] | 37,6 | 29,0 | 18,5 | 11,2 | 10,3 | 8,5 | 11,1 |
| Burkulma yükü N_cr [N/mm] (yalnız burkulan) | 58,2 | 46,8 | 10,2 | 10,5 | 9,4 | 8,8 | 8,8 |
| Ters delaminasyon yükü 1/N_d [mm/N] (tüm örnekler) | 49,4 | 37,0 | 34,5 | 26,4 | 26,7 | 21,4 | 25,1 |
| Maks. hasar indeksi | 73,9 | 56,9 | 35,1 | 22,6 | 21,8 | 15,8 | 18,2 |
| Ex [MPa] | 16,1 | 16,9 | 5,5 | 3,4 | 2,9 | 2,3 | 2,8 |
| Gxy [MPa] | 13,7 | 18,2 | 6,0 | 3,3 | 2,8 | 2,4 | 2,6 |
| D11 [N·mm] | 15,0 | 22,7 | 6,0 | 7,9 | 5,4 | 5,5 | 5,5 |
| Maks. yer değiştirme [mm] | 37,0 | 29,9 | 16,5 | 7,2 | 5,9 | 4,5 | 3,2 |
| Maks. birim şekil değiştirme | 46,4 | 33,2 | 15,2 | 6,5 | 5,5 | 4,7 | 3,5 |

## Tablo 6. Tabaka düzeyi gerilmeler ve kritik tabaka tahmini (test)

| Model | σ1 R² | σ1 MAE [MPa] | σ2 R² | τ12 R² | Kritik oryantasyon [%] | Kritik tabaka (tam) [%] | Kritik tabaka (%5 tolerans) [%] |
|---|---|---|---|---|---|---|---|
| MLP | 0,051 | 235,8 | 0,788 | 0,448 | 45,3 | 20,0 | 50,8 |
| ResMLP | -0,833 | 209,4 | 0,880 | 0,782 | 52,9 | 24,1 | 58,8 |
| 1D-CNN | 0,887 | 61,8 | 0,980 | 0,977 | 76,6 | 35,5 | 83,3 |
| Fizik-bilgili hibrit | 0,994 | 19,9 | 0,992 | 0,994 | 76,6 | 35,6 | 83,1 |

Not: Gizli üretim değişkenliği (numune saçılımı) nedeniyle tam kritik tabaka indeksi nominal girdilerden belirlenemez; açı bazında (oryantasyon) doğruluk asıl metriktir.

## Tablo 7. Tek model ve topluluk karşılaştırması

| Model | Tür | Parametre sayısı (üye başına) | Eğitim süresi [dk] | σ1 R² | Kritik oryantasyon [%] |
|---|---|---|---|---|---|
| MLP | Tek model | 1.054.088 | 14,8 | -0,467 | 43,2 |
| MLP | 3'lü topluluk | 1.054.088 | 42,8 | 0,051 | 45,3 |
| ResMLP | Tek model | 2.798.344 | 21,4 | -2,617 | 52,0 |
| ResMLP | 3'lü topluluk | 2.798.344 | 68,1 | -0,833 | 52,9 |
| 1D-CNN | Tek model | 783.541 | 57,7 | 0,850 | 75,2 |
| 1D-CNN | 3'lü topluluk | 783.541 | 167,7 | 0,887 | 76,6 |
| Fizik-bilgili hibrit | Tek model | 1.672.657 | 42,5 | 0,993 | 75,1 |
| Fizik-bilgili hibrit | 3'lü topluluk | 1.672.657 | 98,2 | 0,994 | 76,6 |

Not: Topluluk için eğitim süresi üyelerin sürelerinin toplamıdır (CPU süresi); üyeler paralel eğitilmiştir. Süre, ana eğitim ile kürlenme-çatlaklı satırlar çıkarıldıktan sonraki ince ayarı (en çok 20 epoch) kapsar; hedefli örnekleme ince ayarının (30 epoch) süresi ayrıca kaydedilmediği için dâhil değildir (tüm hedefli örnekleme turu, etiketleme dâhil 43 dk sürmüştür).

## Tablo 8. Fiziksel tutarlılık metrikleri (test)

| Model | Denge hatası [%] | z-simetri hatası [MPa] | LPF < FPF [%] | Voigt sınırı ihlali [%] | FI–SF çelişkisi [%] | Artık gerilme net kuvveti [MPa] | SF–FPF tutarsızlığı [%] | Yük ölçekleme sapması [%] |
|---|---|---|---|---|---|---|---|---|
| Referans (numune CLT) | 1,39 | 3,42 | 0,00 | 0,00 | 0,00 | – | – | – |
| Doğrusal regresyon | – | – | 16,65 | 11,17 | 2,33 | – | 0,0001 | 3,65 |
| Rastgele orman | – | – | 0,00 | 3,79 | 1,30 | – | 9,5870 | 4,43 |
| Gradyan artırma | – | – | 24,43 | 32,94 | 3,62 | – | 11,0080 | 3,89 |
| MLP | 56,67 | 20,78 | 0,00 | 32,49 | 0,00 | – | 0,0000 | 0,00 |
| ResMLP | 30,66 | 21,88 | 0,00 | 28,03 | 0,00 | – | 0,0000 | 0,00 |
| 1D-CNN | 11,47 | 4,93 | 0,00 | 25,14 | 0,00 | – | 0,0000 | 0,00 |
| Fizik-bilgili hibrit | 4,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,0000 | 0,0000 | 0,00 |

Tanımlar: *FI–SF çelişkisi*: modelin aynı örnekte hem “hasar var” (SF < 1) hem “hasar yok” (fi_max < 1) dediği ya da tersini söylediği örneklerin oranı. *Artık gerilme net kuvveti*: öğrenilen kürlenme artık gerilmelerinin kalınlık boyunca toplamı ‖Σ σ_res,k t_k‖ / h; kendi içinde dengeli bir alan için 0'dır. *Denge hatası*: ‖Σ σ_k t_k − N‖ / ‖N‖ (nominal kalınlıklarla).

Not: Klasik modeller tabaka gerilmesi üretmediği için denge, z-simetri ve artık gerilme metrikleri tanımsızdır (–). Referanstaki küçük denge hatası, gizli numune değişkenliğinden (nominal ile gerçek kalınlık farkı) kaynaklanır. Hibrit modelde denge hatası sıfır değildir; mekanik gerilmeler öğrenilen esneklik matrisinden kapalı formda hesaplanır, ancak bu matris verinin (gizli değişkenlikli) rijitliğine yaklaşık olarak uyar.

## Tablo 9. Zorlama testi (dağılım dışı tasarımlar, n = 4.278)

| Model | SF medyan hata [%] | SF %95 hata [%] | SF hatası >%10 olan [%] | Yapısal SF medyan hata [%] | FPF R² (log) | Kritik oryantasyon [%] |
|---|---|---|---|---|---|---|
| Doğrusal regresyon | 56,5 | 315,4 | 92,4 | 60,1 | 0,196 | – |
| Rastgele orman | 51,1 | 256,8 | 91,2 | 59,6 | 0,423 | – |
| Gradyan artırma | 28,2 | 99,2 | 80,7 | 15,3 | 0,786 | – |
| MLP | 14,1 | 51,3 | 62,9 | 11,7 | 0,904 | 64,4 |
| ResMLP | 11,5 | 40,5 | 55,5 | 10,0 | 0,935 | 71,6 |
| 1D-CNN | 10,1 | 37,6 | 50,7 | 9,0 | 0,942 | 84,4 |
| Fizik-bilgili hibrit | 10,2 | 33,8 | 51,1 | 8,9 | 0,950 | 83,7 |

## Tablo 10. Uyarlamalı örnekleme (fizik-bilgili hibrit, 3'lü topluluk)

| Aşama | Küme | Eğitim örneği | SF medyan hata [%] | Yapısal SF medyan hata [%] | SF %95 hata [%] | SF hatası >%10 [%] | FPF R² (log) |
|---|---|---|---|---|---|---|---|
| 0. tur (yalnız rastgele veri) | zorlama testi | 27.977 | 12,8 | 13,1 | 57,2 | 59,2 | 0,883 |
| 0. tur (yalnız rastgele veri) | test | 27.977 | 9,0 | 12,5 | 37,7 | 46,3 | 0,944 |
| 1. tur (ince ayar) | zorlama testi | 33.022 | 11,1 | 11,2 | 43,7 | 53,7 | 0,905 |
| 1. tur (ince ayar) | test | 33.022 | 9,1 | 9,3 | 35,2 | 46,3 | 0,945 |
| 2. tur (ince ayar) | zorlama testi | 38.116 | 10,4 | 10,4 | 41,0 | 51,5 | 0,908 |
| 2. tur (ince ayar) | test | 38.116 | 9,1 | 9,0 | 35,5 | 45,5 | 0,946 |

Not: Zayıf noktalar, nihai modellerle aynı yer gerçeğiyle (Hashin, kürlenme artık gerilmeleri, burkulma, gizli üretim değişkenliği) eğitilen model kullanılarak aranmış ve aday tasarımlar aynı çözücüyle etiketlenmiştir. Test ve zorlama testi tasarımları adaylardan çıkarılmıştır. Bu tablo, kürlenme sırasında çatlayan satırlar (%1,5) veriden çıkarılmadan önceki v5 koşusuna aittir; eğilimi göstermek içindir, sayılar nihai modellerinkiyle doğrudan karşılaştırılmamalıdır.

## Tablo 11. 1D-CNN alt grup başarımı (test)

| Gruplama | Değer | n | Yapısal SF medyan hata [%] | Yapısal SF R² | FPF R² | FI R² |
|---|---|---|---|---|---|---|
| Malzeme | AS4/3501-6 | 1.099 | 6,9 | 0,985 | 0,972 | 0,922 |
| Malzeme | E-glass/epoxy | 1.128 | 6,2 | 0,954 | 0,975 | 0,929 |
| Malzeme | IM7/8552 | 1.309 | 8,5 | 0,978 | 0,972 | 0,939 |
| Malzeme | Kevlar49/epoxy | 1.094 | 8,9 | 0,963 | 0,968 | 0,915 |
| Malzeme | T300/5208 | 1.286 | 8,3 | 0,979 | 0,978 | 0,966 |
| Tabaka sayısı | 4 | 372 | 10,4 | 0,981 | 0,898 | 0,923 |
| Tabaka sayısı | 6 | 620 | 8,7 | 0,970 | 0,955 | 0,976 |
| Tabaka sayısı | 8 | 551 | 8,6 | 0,963 | 0,967 | 0,933 |
| Tabaka sayısı | 10 | 481 | 9,1 | 0,960 | 0,951 | 0,932 |
| Tabaka sayısı | 12 | 603 | 7,9 | 0,975 | 0,970 | 0,942 |
| Tabaka sayısı | 14 | 567 | 7,3 | 0,979 | 0,968 | 0,932 |
| Tabaka sayısı | 16 | 592 | 7,0 | 0,989 | 0,973 | 0,915 |
| Tabaka sayısı | 18 | 514 | 6,8 | 0,972 | 0,970 | 0,936 |
| Tabaka sayısı | 20 | 535 | 7,1 | 0,985 | 0,969 | 0,945 |
| Tabaka sayısı | 22 | 536 | 6,9 | 0,977 | 0,972 | 0,944 |
| Tabaka sayısı | 24 | 545 | 7,0 | 0,980 | 0,971 | 0,892 |
| Yük tipi | iki eksenli | 1.168 | 8,2 | 0,976 | 0,975 | 0,950 |
| Yük tipi | birleşik | 1.209 | 8,8 | 0,966 | 0,968 | 0,919 |
| Yük tipi | kayma | 1.189 | 9,4 | 0,975 | 0,971 | 0,921 |
| Yük tipi | tek eksenli x | 1.185 | 6,5 | 0,978 | 0,976 | 0,936 |
| Yük tipi | tek eksenli y | 1.165 | 6,6 | 0,984 | 0,981 | 0,951 |

## Tablo 12. Hesaplama süresi

| Yöntem | Tasarım başına süre [ms] | Hızlanma (ilerlemeli CLT'ye göre) |
|---|---|---|
| CLT çözücü: FPF (5 kriter) + burkulma | 10,756 | 1,8× |
| CLT çözücü: FPF + ilerlemeli LPF | 19,610 | 1,0× |
| Vekil MLP (toplu, 10.000 tasarım) | 0,050 | 390,3× |
| Vekil MLP (tek tasarım) | 7,215 | 2,7× |
| Vekil ResMLP (toplu, 10.000 tasarım) | 0,121 | 162,2× |
| Vekil ResMLP (tek tasarım) | 8,359 | 2,3× |
| Vekil 1D-CNN (toplu, 10.000 tasarım) | 0,428 | 45,9× |
| Vekil 1D-CNN (tek tasarım) | 13,876 | 1,4× |
| Vekil Fizik-bilgili hibrit (toplu, 10.000 tasarım) | 0,173 | 113,7× |
| Vekil Fizik-bilgili hibrit (tek tasarım) | 15,463 | 1,3× |

## Tablo 13. NSGA-II optimizasyonu: vekil model (1D-CNN) ve CLT güdümlü

| Metrik | Vekil güdümlü (1D-CNN) | CLT güdümlü |
|---|---|---|
| Fonksiyon değerlendirmesi | 24.160 | – |
| Çalışma süresi [s] | 24,3 | 120,3 |
| Pareto çözüm sayısı | 54 | 37 |
| CLT ile doğrulanmış uygun çözüm | 36 / 54 | – |
| En hafif uygun tasarım [kg/m²] | 4,52 | 4,52 |

**Pareto çözümlerinde vekil–CLT ortalama mutlak bağıl hata [%]:** rijitlik 1,1, hasar yükü 20,6, hasar indeksi 22,0, emniyet katsayısı 20,6, yer değiştirme 3,8.

## Tablo 14. Doğrulama örnekleri (vekil model ve CLT)

| Durum | Malzeme | İstifleme | Yapısal SF (CLT) | Yapısal SF (vekil) | SF hata [%] | FPF (CLT) [N/mm] | FPF (vekil) [N/mm] | FPF hata [%] |
|---|---|---|---|---|---|---|---|---|
| Yarı-izotropik kaplama, tek eksenli çekme | IM7/8552 | [0/45/-45/90/0/45/-45/90]s | 0,384 | 0,372 | -2,9 | 345 | 335 | -2,9 |
| Çapraz katmanlı (0/90), iki eksenli yük | T300/5208 | [0/90/0/90/0/90]s | 0,207 | 0,243 | 17,5 | 98 | 115 | 17,5 |
| Burulma tüpü duvarı (±45), kayma | AS4/3501-6 | [45/-45/45/-45/45/-45]s | 0,129 | 0,140 | 8,6 | 254 | 258 | 1,5 |
| FS monokok yan paneli, birleşik yük | IM7/8552 | [0/0/45/-45/90/0/30/-30]s | 0,609 | 0,581 | -4,6 | 584 | 523 | -10,4 |
| E-camı kaporta, basma + kayma | E-glass/epoxy | [0/60/-60/90/60/-60]s | 0,043 | 0,045 | 5,8 | 325 | 277 | -14,8 |
| Kevlar darbe katmanı, çekme (21 °C, %1 nem) | Kevlar49/epoxy | [0/90/45/-45/0]s | 1,146 | 1,169 | 2,0 | 309 | 315 | 2,0 |

## Tablo 15. Serbest kenar delaminasyonu ve burkulma-sonrası göçme (test)

| Model | R² 1/N_d (tüm örnekler) | R² log N_d (oluşan) | Medyan bağıl hata N_d [%] | R² N_d (delaminasyon belirleyici) | R² göçme SF |
|---|---|---|---|---|---|
| Doğrusal regresyon | 0,289 | -1,931 | 46,3 | -26089,823 | 0,561 |
| Rastgele orman | -0,420 | 0,521 | 33,6 | 0,542 | 0,557 |
| Gradyan artırma | 0,067 | 0,570 | 32,5 | -0,761 | 0,883 |
| MLP | 0,423 | 0,691 | 25,8 | 0,440 | 0,963 |
| ResMLP | 0,489 | 0,363 | 26,8 | -0,268 | 0,969 |
| 1D-CNN | 0,620 | 0,783 | 21,1 | 0,784 | 0,981 |
| Fizik-bilgili hibrit | 0,608 | 0,736 | 24,8 | 0,381 | 0,972 |

N_d: serbest kenar delaminasyon başlangıç yükü (Kim-Soni ortalama gerilme, kuadratik kriter). Göçme SF: burkulma-sonrası taşıma kapasitesi (etkin genişlik) ile delaminasyonun küçüğü.

## Tablo 16. Yayımlanmış deneylerle karşılaştırma

| Deney | Büyüklük | Deney | Çözücü | Hata [%] | Vekil model | Hata [%] | Rol |
|---|---|---|---|---|---|---|---|
| O'Brien A [45/-45/0/90]s | Delaminasyon başlangıç birim şekil değiştirmesi | 0,0057 | 0,0058 | 2,3 | 0,0081 | 42,6 | kalibrasyon |
| O'Brien C [45/0/-45/90]s | Delaminasyon başlangıç birim şekil değiştirmesi | 0,0065 | 0,0062 | -4,7 | 0,0097 | 49,9 | doğrulama |
| O'Brien B [0/45/-45/90]s | Delaminasyon başlangıç birim şekil değiştirmesi | 0,0073 | 0,0066 | -10,3 | 0,0085 | 16,6 | doğrulama |
| Rail shear T300/976 [0_6/90_6]s | Son hasar Nxy [N/mm] | 117,0 | 95,0 | -18,8 | 125,7 | 7,4 | doğrulama |
| Starnes-Rouse C4 (compression) | Burkulma yükü |Nx| [N/mm] | 259,4 | 240,3 | -7,4 | – | – | doğrulama (deney değeri grafikten) |
| Starnes-Rouse C4 (compression) | Göçme yükü |Nx| [N/mm] | 568,4 | 653,7 | 15,0 | – | – | doğrulama |

Kaynaklar: O'Brien, NASA TM-84592 (1983); Sleight, Knight & Wang, AIAA-97-1187 (Shahid ray-kesme deneyi; Starnes & Rouse C4 paneli). Ayrıntılar `data/experimental/benchmarks.json` dosyasındadır. C4 panelinin boyutu eğitim verisinin dışında olduğundan vekil model için değerlendirilmemiştir.

## Tablo 17. Optimizasyon problemine hedefli örnekleme ve kontrol deneyi

| Vekil model | Test R² yapısal SF | Test medyan hata [%] | Stres testi SF p95 hata [%] | CLT-uygun Pareto | CLT-uygun son popülasyon | En hafif doğrulanmış tasarım [kg/m²] |
|---|---|---|---|---|---|---|
| hedefli örneklemeden önce | 0,961 | 8,4 | 44,3 | 3 / 31 | 17 / 160 | 4,936 |
| kontrol: aynı ek eğitim, hedefli veri yok | 0,978 | 7,7 | 38,3 | 0 / 1 | 0 / 160 | – |
| hedefli örneklemeden sonra | 0,978 | 7,7 | 37,6 | 36 / 54 | 105 / 160 | 4,525 |
| çözücü güdümlü NSGA-II (referans) | – | – | – | 37 / 37 | – | 4,525 |

IM7/8552, N = (600, 200, 100) N/mm, yapısal SF ≥ 1,5. Kontrol: aynı başlangıç modeli aynı epoch sayısıyla hedefli satırlar olmadan ince ayarlanmıştır. Test doğruluğu aynıdır; optimizasyondaki kazanç hedefli veriden gelir.
