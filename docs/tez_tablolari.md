# Tez Tabloları

Tüm değerler `results/` klasöründeki CSV dosyalarından `scripts/make_thesis_tables.py` ile otomatik üretilmiştir. Ondalık ayırıcı virgüldür. Test kümesi 5.999 örnektir (eğitimde görülmemiş istifleme dizileri), zorlama testi 4.330 örnektir. Derin öğrenme modelleri 3 üyeli topluluk (ensemble) ortalamasıdır.

## Tablo 1. Veri seti özeti

| Özellik | Değer |
|---|---|
| Toplam örnek | 51.979 |
| Eğitim / doğrulama / test | 38.116 / 7.864 / 5.999 |
| Zorlama testi (ayrı) | 4.330 |
| Kaynak: rastgele tasarım | 39.979 (%76,9) |
| Kaynak: uyarlamalı, optimizasyon (2. tur) | 3.860 (%7,4) |
| Kaynak: uyarlamalı, optimizasyon (1. tur) | 3.819 (%7,3) |
| Kaynak: uyarlamalı, kuplajlı (1. tur) | 2.181 (%4,2) |
| Kaynak: uyarlamalı, kuplajlı (2. tur) | 2.140 (%4,1) |
| Malzeme: Kevlar49/epoxy | 11.087 (%21,3) |
| Malzeme: T300/5208 | 10.642 (%20,5) |
| Malzeme: AS4/3501-6 | 10.391 (%20,0) |
| Malzeme: IM7/8552 | 9.986 (%19,2) |
| Malzeme: E-glass/epoxy | 9.873 (%19,0) |
| Yük tipi: iki eksenli | 8.941 (%17,2) |
| Yük tipi: birleşik | 8.940 (%17,2) |
| Yük tipi: tek eksenli x | 8.884 (%17,1) |
| Yük tipi: kayma | 8.768 (%16,9) |
| Yük tipi: tek eksenli y | 8.767 (%16,9) |
| Yük tipi: tasarım (optimizasyon) | 3.881 (%7,5) |
| Yük tipi: rastgele | 3.798 (%7,3) |
| Belirleyici mod: burkulma | 31.544 (%60,7) |
| Belirleyici mod: malzeme hasarı | 18.905 (%36,4) |
| Belirleyici mod: delaminasyon | 1.530 (%2,9) |
| Kritik hasar modu: matris | 33.886 (%65,2) |
| Kritik hasar modu: lif | 18.093 (%34,8) |

## Tablo 2. Test kümesi R² (fiziksel birimlerde)

| Çıktı | Doğrusal regresyon | Rastgele orman | Gradyan artırma | MLP | ResMLP | 1D-CNN | Fizik-bilgili hibrit |
|---|---|---|---|---|---|---|---|
| Yapısal emniyet katsayısı (SF) | 0,373 | 0,402 | 0,869 | 0,927 | 0,949 | 0,961 | 0,956 |
| Göçme SF (burkulma-sonrası izinli) | 0,557 | 0,556 | 0,871 | 0,938 | 0,955 | 0,966 | 0,960 |
| Malzeme SF (FPF) | 0,584 | 0,568 | 0,843 | 0,949 | 0,954 | 0,967 | 0,948 |
| FPF yükü [N/mm] | 0,498 | 0,584 | 0,843 | 0,920 | 0,929 | 0,953 | 0,924 |
| LPF yükü [N/mm] | 0,500 | 0,601 | 0,842 | 0,931 | 0,937 | 0,961 | 0,911 |
| Ters burkulma yükü 1/N_cr [mm/N] (tüm örnekler) | 0,248 | 0,566 | 0,967 | 0,962 | 0,959 | 0,976 | 0,961 |
| Burkulma yükü N_cr [N/mm] (yalnız burkulan) | -293,748 | 0,002 | -48,867 | -19,411 | -13,992 | -47,353 | -1,895 |
| Ters delaminasyon yükü 1/N_d [mm/N] (tüm örnekler) | 0,260 | -1,186 | 0,008 | 0,410 | 0,400 | 0,529 | 0,508 |
| Maks. hasar indeksi | 0,222 | 0,351 | 0,604 | 0,801 | 0,816 | 0,906 | 0,907 |
| Ex [MPa] | 0,828 | 0,747 | 0,967 | 0,985 | 0,989 | 0,990 | 0,992 |
| Gxy [MPa] | 0,747 | 0,572 | 0,825 | 0,980 | 0,984 | 0,991 | 0,990 |
| D11 [N·mm] | 0,961 | 0,841 | 0,991 | 0,971 | 0,986 | 0,989 | 0,984 |
| Maks. yer değiştirme [mm] | 0,502 | 0,549 | 0,721 | 0,777 | 0,787 | 0,810 | 0,819 |
| Maks. birim şekil değiştirme | 0,147 | 0,190 | 0,266 | 0,285 | 0,289 | 0,293 | 0,308 |

Not: Burkulma, ters burkulma yükü 1/N_cr ≥ 0 olarak öğrenilir; çekme gibi plağı burkutamayan yüklerde 1/N_cr = 0'dır (yapay tavan değeri yoktur). N_cr satırı yalnız gerçekte burkulabilen 4.367 test örneği üzerinden hesaplanır.

## Tablo 3. Burkulma: ters yük, burkulan örnekler ve burkulmanın belirleyici olduğu örnekler

| Model | R² 1/N_cr (tüm örnekler) | R² N_cr (burkulan) | R² log N_cr (burkulan) | Medyan bağıl hata N_cr [%] | R² N_cr (burkulma belirleyici) |
|---|---|---|---|---|---|
| Doğrusal regresyon | 0,248 | -293,748 | -0,054 | 58,5 | -693244,744 |
| Rastgele orman | 0,566 | 0,002 | 0,835 | 47,6 | 0,684 |
| Gradyan artırma | 0,967 | -48,867 | 0,901 | 10,6 | -3411,249 |
| MLP | 0,962 | -19,411 | 0,929 | 15,1 | 0,805 |
| ResMLP | 0,959 | -13,992 | 0,929 | 12,9 | -3409,968 |
| 1D-CNN | 0,976 | -47,353 | 0,914 | 9,7 | -3408,603 |
| Fizik-bilgili hibrit | 0,961 | -1,895 | 0,964 | 9,8 | 0,932 |

Not: N_cr çok geniş bir aralığa yayılır (birkaç N/mm'den 10⁵ N/mm'nin üzerine). Tüm burkulan örneklerde fiziksel ölçekteki R², tasarımı etkilemeyen çok büyük N_cr değerlerindeki mutlak hatalarca belirlenir ve negatif çıkabilir. Tasarım açısından anlamlı olanlar log ölçekteki R², bağıl hata ve yapısal emniyet katsayısını burkulmanın belirlediği örneklerdeki R²'dir.

## Tablo 4. Ana çıktılar için hata metrikleri (test)

| Model | Çıktı | R² | MAE | RMSE | Medyan bağıl hata [%] | %95 bağıl hata [%] |
|---|---|---|---|---|---|---|
| Doğrusal regresyon | Yapısal emniyet katsayısı (SF) | 0,373 | 0,930 | 2,366 | 49,6 | 230,6 |
| Doğrusal regresyon | FPF yükü [N/mm] | 0,498 | 316,6 | 521,8 | 37,6 | 158,5 |
| Rastgele orman | Yapısal emniyet katsayısı (SF) | 0,402 | 0,848 | 2,311 | 46,8 | 153,4 |
| Rastgele orman | FPF yükü [N/mm] | 0,584 | 274,6 | 474,9 | 30,0 | 120,7 |
| Gradyan artırma | Yapısal emniyet katsayısı (SF) | 0,869 | 0,357 | 1,080 | 12,1 | 57,1 |
| Gradyan artırma | FPF yükü [N/mm] | 0,843 | 161,6 | 291,9 | 17,5 | 63,9 |
| MLP | Yapısal emniyet katsayısı (SF) | 0,927 | 0,279 | 0,809 | 13,0 | 46,6 |
| MLP | FPF yükü [N/mm] | 0,920 | 104,6 | 208,2 | 11,0 | 38,7 |
| ResMLP | Yapısal emniyet katsayısı (SF) | 0,949 | 0,237 | 0,677 | 11,0 | 38,4 |
| ResMLP | FPF yükü [N/mm] | 0,929 | 98,3 | 196,7 | 10,4 | 35,0 |
| 1D-CNN | Yapısal emniyet katsayısı (SF) | 0,961 | 0,191 | 0,593 | 8,4 | 37,2 |
| 1D-CNN | FPF yükü [N/mm] | 0,953 | 77,7 | 159,1 | 8,1 | 30,9 |
| Fizik-bilgili hibrit | Yapısal emniyet katsayısı (SF) | 0,956 | 0,206 | 0,627 | 9,0 | 36,0 |
| Fizik-bilgili hibrit | FPF yükü [N/mm] | 0,924 | 92,0 | 202,8 | 8,9 | 34,9 |

## Tablo 5. Medyan bağıl hata [%] (test)

| Çıktı | Doğrusal regresyon | Rastgele orman | Gradyan artırma | MLP | ResMLP | 1D-CNN | Fizik-bilgili hibrit |
|---|---|---|---|---|---|---|---|
| Yapısal emniyet katsayısı (SF) | 49,6 | 46,8 | 12,1 | 13,0 | 11,0 | 8,4 | 9,0 |
| Göçme SF (burkulma-sonrası izinli) | 32,6 | 26,0 | 13,2 | 10,7 | 9,7 | 7,0 | 7,4 |
| Malzeme SF (FPF) | 37,6 | 31,2 | 18,4 | 11,0 | 10,4 | 8,1 | 8,9 |
| FPF yükü [N/mm] | 37,6 | 30,0 | 17,5 | 11,0 | 10,4 | 8,1 | 8,9 |
| LPF yükü [N/mm] | 37,2 | 29,0 | 18,0 | 11,9 | 11,4 | 9,0 | 11,8 |
| Burkulma yükü N_cr [N/mm] (yalnız burkulan) | 58,5 | 47,6 | 10,6 | 15,1 | 12,9 | 9,7 | 9,8 |
| Ters delaminasyon yükü 1/N_d [mm/N] (tüm örnekler) | 51,2 | 36,9 | 34,0 | 28,2 | 30,5 | 22,6 | 26,8 |
| Maks. hasar indeksi | 74,3 | 57,4 | 34,9 | 25,5 | 24,5 | 17,8 | 19,3 |
| Ex [MPa] | 16,4 | 17,1 | 5,8 | 4,1 | 3,8 | 3,1 | 3,0 |
| Gxy [MPa] | 13,7 | 18,4 | 6,5 | 3,8 | 3,7 | 2,9 | 2,9 |
| D11 [N·mm] | 15,2 | 22,8 | 6,2 | 9,7 | 6,5 | 6,8 | 6,3 |
| Maks. yer değiştirme [mm] | 36,8 | 29,7 | 16,0 | 8,2 | 10,0 | 5,3 | 3,4 |
| Maks. birim şekil değiştirme | 46,9 | 33,5 | 15,8 | 7,5 | 8,1 | 5,3 | 3,8 |

## Tablo 6. Tabaka düzeyi gerilmeler ve kritik tabaka tahmini (test)

| Model | σ1 R² | σ1 MAE [MPa] | σ2 R² | τ12 R² | Kritik oryantasyon [%] | Kritik tabaka (tam) [%] | Kritik tabaka (%5 tolerans) [%] |
|---|---|---|---|---|---|---|---|
| MLP | 0,207 | 238,7 | 0,766 | 0,421 | 44,9 | 19,5 | 49,6 |
| ResMLP | -0,147 | 198,9 | 0,864 | 0,737 | 51,4 | 23,6 | 57,5 |
| 1D-CNN | 0,905 | 62,7 | 0,972 | 0,967 | 75,7 | 35,2 | 82,3 |
| Fizik-bilgili hibrit | 0,990 | 23,0 | 0,981 | 0,982 | 76,3 | 35,3 | 82,6 |

Not: Gizli üretim değişkenliği (numune saçılımı) nedeniyle tam kritik tabaka indeksi nominal girdilerden belirlenemez; açı bazında (oryantasyon) doğruluk asıl metriktir.

## Tablo 7. Tek model ve topluluk karşılaştırması

| Model | Tür | Parametre sayısı (üye başına) | Eğitim süresi [dk] | σ1 R² | Kritik oryantasyon [%] |
|---|---|---|---|---|---|
| MLP | Tek model | 1.054.088 | 12,9 | -0,161 | 41,9 |
| MLP | 3'lü topluluk | 1.054.088 | 37,0 | 0,207 | 44,9 |
| ResMLP | Tek model | 2.798.344 | 16,9 | -11,230 | 48,8 |
| ResMLP | 3'lü topluluk | 2.798.344 | 54,6 | -0,147 | 51,4 |
| 1D-CNN | Tek model | 783.541 | 48,2 | 0,820 | 74,4 |
| 1D-CNN | 3'lü topluluk | 783.541 | 138,4 | 0,905 | 75,7 |
| Fizik-bilgili hibrit | Tek model | 1.672.657 | 37,5 | 0,987 | 74,2 |
| Fizik-bilgili hibrit | 3'lü topluluk | 1.672.657 | 82,7 | 0,990 | 76,3 |

Not: Topluluk için eğitim süresi üyelerin sürelerinin toplamıdır (CPU süresi); üyeler paralel eğitilmiştir.

## Tablo 8. Fiziksel tutarlılık metrikleri (test)

| Model | Denge hatası [%] | z-simetri hatası [MPa] | LPF < FPF [%] | Voigt sınırı ihlali [%] | FI–SF çelişkisi [%] | Artık gerilme net kuvveti [MPa] | SF–FPF tutarsızlığı [%] | Yük ölçekleme sapması [%] |
|---|---|---|---|---|---|---|---|---|
| Referans (numune CLT) | 1,39 | 3,43 | 0,00 | 0,00 | 0,00 | – | – | – |
| Doğrusal regresyon | – | – | 14,20 | 11,67 | 2,60 | – | 0,0001 | 3,35 |
| Rastgele orman | – | – | 0,00 | 3,92 | 1,00 | – | 9,5429 | 4,74 |
| Gradyan artırma | – | – | 23,75 | 34,12 | 3,92 | – | 10,8122 | 3,54 |
| MLP | 59,83 | 19,23 | 0,00 | 30,92 | 0,00 | – | 0,0000 | 0,00 |
| ResMLP | 35,65 | 19,42 | 0,00 | 29,62 | 0,00 | – | 0,0000 | 0,00 |
| 1D-CNN | 12,83 | 4,97 | 0,00 | 20,60 | 0,00 | – | 0,0000 | 0,00 |
| Fizik-bilgili hibrit | 4,68 | 0,00 | 0,00 | 0,00 | 0,00 | 0,0000 | 0,0000 | 0,00 |

Tanımlar: *FI–SF çelişkisi*: modelin aynı örnekte hem “hasar var” (SF < 1) hem “hasar yok” (fi_max < 1) dediği ya da tersini söylediği örneklerin oranı. *Artık gerilme net kuvveti*: öğrenilen kürlenme artık gerilmelerinin kalınlık boyunca toplamı ‖Σ σ_res,k t_k‖ / h; kendi içinde dengeli bir alan için 0'dır. *Denge hatası*: ‖Σ σ_k t_k − N‖ / ‖N‖ (nominal kalınlıklarla).

Not: Klasik modeller tabaka gerilmesi üretmediği için denge, z-simetri ve artık gerilme metrikleri tanımsızdır (–). Referanstaki küçük denge hatası, gizli numune değişkenliğinden (nominal ile gerçek kalınlık farkı) kaynaklanır. Hibrit modelde denge hatası sıfır değildir; mekanik gerilmeler öğrenilen esneklik matrisinden kapalı formda hesaplanır, ancak bu matris verinin (gizli değişkenlikli) rijitliğine yaklaşık olarak uyar.

## Tablo 9. Zorlama testi (dağılım dışı tasarımlar, n = 4.330)

| Model | SF medyan hata [%] | SF %95 hata [%] | SF hatası >%10 olan [%] | Yapısal SF medyan hata [%] | FPF R² (log) | Kritik oryantasyon [%] |
|---|---|---|---|---|---|---|
| Doğrusal regresyon | 57,0 | 319,6 | 91,8 | 61,0 | 0,195 | – |
| Rastgele orman | 52,4 | 254,9 | 91,1 | 59,7 | 0,405 | – |
| Gradyan artırma | 28,2 | 106,1 | 81,4 | 16,5 | 0,729 | – |
| MLP | 15,6 | 57,7 | 66,0 | 14,3 | 0,865 | 63,2 |
| ResMLP | 13,1 | 46,5 | 60,7 | 12,4 | 0,885 | 69,4 |
| 1D-CNN | 11,2 | 44,3 | 55,1 | 10,2 | 0,890 | 83,5 |
| Fizik-bilgili hibrit | 10,8 | 39,4 | 53,1 | 9,9 | 0,912 | 83,1 |

## Tablo 10. Uyarlamalı örnekleme (fizik-bilgili hibrit, 3'lü topluluk)

| Aşama | Küme | Eğitim örneği | SF medyan hata [%] | Yapısal SF medyan hata [%] | SF %95 hata [%] | SF hatası >%10 [%] | FPF R² (log) |
|---|---|---|---|---|---|---|---|
| 0. tur (yalnız rastgele veri) | zorlama testi | 27.977 | 12,8 | 13,1 | 57,2 | 59,2 | 0,883 |
| 0. tur (yalnız rastgele veri) | test | 27.977 | 9,0 | 12,5 | 37,7 | 46,3 | 0,944 |
| 1. tur (ince ayar) | zorlama testi | 33.022 | 11,1 | 11,2 | 43,7 | 53,7 | 0,905 |
| 1. tur (ince ayar) | test | 33.022 | 9,1 | 9,3 | 35,2 | 46,3 | 0,945 |
| 2. tur (ince ayar) | zorlama testi | 38.116 | 10,4 | 10,4 | 41,0 | 51,5 | 0,908 |
| 2. tur (ince ayar) | test | 38.116 | 9,1 | 9,0 | 35,5 | 45,5 | 0,946 |

Not: Zayıf noktalar, nihai modellerle aynı yer gerçeğiyle (Hashin, kürlenme artık gerilmeleri, burkulma, gizli üretim değişkenliği) eğitilen model kullanılarak aranmış ve aday tasarımlar aynı çözücüyle etiketlenmiştir. Test ve zorlama testi tasarımları adaylardan çıkarılmıştır.

## Tablo 11. 1D-CNN alt grup başarımı (test)

| Gruplama | Değer | n | Yapısal SF medyan hata [%] | Yapısal SF R² | FPF R² | FI R² |
|---|---|---|---|---|---|---|
| Malzeme | AS4/3501-6 | 1.104 | 7,8 | 0,967 | 0,942 | 0,913 |
| Malzeme | E-glass/epoxy | 1.128 | 6,9 | 0,951 | 0,972 | 0,918 |
| Malzeme | IM7/8552 | 1.312 | 9,1 | 0,962 | 0,967 | 0,868 |
| Malzeme | Kevlar49/epoxy | 1.159 | 9,9 | 0,918 | 0,832 | 0,874 |
| Malzeme | T300/5208 | 1.296 | 8,9 | 0,973 | 0,962 | 0,919 |
| Tabaka sayısı | 4 | 372 | 11,4 | 0,978 | 0,897 | 0,856 |
| Tabaka sayısı | 6 | 624 | 10,5 | 0,963 | 0,946 | 0,945 |
| Tabaka sayısı | 8 | 560 | 9,7 | 0,967 | 0,912 | 0,925 |
| Tabaka sayısı | 10 | 492 | 9,3 | 0,915 | 0,923 | 0,951 |
| Tabaka sayısı | 12 | 612 | 8,3 | 0,952 | 0,956 | 0,918 |
| Tabaka sayısı | 14 | 571 | 7,5 | 0,975 | 0,959 | 0,941 |
| Tabaka sayısı | 16 | 600 | 7,6 | 0,982 | 0,934 | 0,872 |
| Tabaka sayısı | 18 | 524 | 7,4 | 0,948 | 0,913 | 0,924 |
| Tabaka sayısı | 20 | 544 | 7,4 | 0,956 | 0,932 | 0,903 |
| Tabaka sayısı | 22 | 548 | 8,2 | 0,958 | 0,930 | 0,904 |
| Tabaka sayısı | 24 | 552 | 7,8 | 0,955 | 0,954 | 0,913 |
| Yük tipi | iki eksenli | 1.186 | 8,8 | 0,964 | 0,937 | 0,889 |
| Yük tipi | birleşik | 1.229 | 9,5 | 0,955 | 0,947 | 0,891 |
| Yük tipi | kayma | 1.211 | 10,1 | 0,929 | 0,941 | 0,894 |
| Yük tipi | tek eksenli x | 1.197 | 6,9 | 0,967 | 0,958 | 0,936 |
| Yük tipi | tek eksenli y | 1.176 | 7,1 | 0,960 | 0,965 | 0,927 |

## Tablo 12. Hesaplama süresi

| Yöntem | Tasarım başına süre [ms] | Hızlanma (ilerlemeli CLT'ye göre) |
|---|---|---|
| CLT çözücü: FPF (5 kriter) + burkulma | 9,328 | 1,9× |
| CLT çözücü: FPF + ilerlemeli LPF | 17,926 | 1,0× |
| Vekil MLP (toplu, 10.000 tasarım) | 0,045 | 401,4× |
| Vekil MLP (tek tasarım) | 5,687 | 3,2× |
| Vekil ResMLP (toplu, 10.000 tasarım) | 0,110 | 162,2× |
| Vekil ResMLP (tek tasarım) | 8,253 | 2,2× |
| Vekil 1D-CNN (toplu, 10.000 tasarım) | 0,398 | 45,1× |
| Vekil 1D-CNN (tek tasarım) | 14,833 | 1,2× |
| Vekil Fizik-bilgili hibrit (toplu, 10.000 tasarım) | 0,159 | 113,0× |
| Vekil Fizik-bilgili hibrit (tek tasarım) | 15,197 | 1,2× |

## Tablo 13. NSGA-II optimizasyonu: vekil model (1D-CNN) ve CLT güdümlü

| Metrik | Vekil güdümlü (1D-CNN) | CLT güdümlü |
|---|---|---|
| Fonksiyon değerlendirmesi | 24.160 | – |
| Çalışma süresi [s] | 16,8 | 116,7 |
| Pareto çözüm sayısı | 31 | 37 |
| CLT ile doğrulanmış uygun çözüm | 3 / 31 | – |
| En hafif uygun tasarım [kg/m²] | 4,94 | 4,52 |

**Pareto çözümlerinde vekil–CLT ortalama mutlak bağıl hata [%]:** rijitlik 2,3, hasar yükü 23,6, hasar indeksi 18,8, emniyet katsayısı 23,6, yer değiştirme 11,7.

## Tablo 14. Doğrulama örnekleri (vekil model ve CLT)

| Durum | Malzeme | İstifleme | Yapısal SF (CLT) | Yapısal SF (vekil) | SF hata [%] | FPF (CLT) [N/mm] | FPF (vekil) [N/mm] | FPF hata [%] |
|---|---|---|---|---|---|---|---|---|
| Yarı-izotropik kaplama, tek eksenli çekme | IM7/8552 | [0/45/-45/90/0/45/-45/90]s | 0,384 | 0,440 | 14,7 | 345 | 396 | 14,7 |
| Çapraz katmanlı (0/90), iki eksenli yük | T300/5208 | [0/90/0/90/0/90]s | 0,207 | 0,275 | 33,1 | 98 | 130 | 33,1 |
| Burulma tüpü duvarı (±45), kayma | AS4/3501-6 | [45/-45/45/-45/45/-45]s | 0,129 | 0,140 | 8,8 | 254 | 287 | 13,1 |
| FS monokok yan paneli, birleşik yük | IM7/8552 | [0/0/45/-45/90/0/30/-30]s | 0,609 | 0,575 | -5,7 | 584 | 575 | -1,5 |
| E-camı kaporta, basma + kayma | E-glass/epoxy | [0/60/-60/90/60/-60]s | 0,043 | 0,048 | 10,6 | 325 | 287 | -11,5 |
| Kevlar darbe katmanı, çekme | Kevlar49/epoxy | [0/90/45/-45/0]s | 1,968 | 0,272 | -86,2 | 1056 | 73 | -93,1 |

## Tablo 15. Serbest kenar delaminasyonu ve burkulma-sonrası göçme (test)

| Model | R² 1/N_d (tüm örnekler) | R² log N_d (oluşan) | Medyan bağıl hata N_d [%] | R² N_d (delaminasyon belirleyici) | R² göçme SF |
|---|---|---|---|---|---|
| Doğrusal regresyon | 0,260 | -2,128 | 46,8 | -35160,094 | 0,557 |
| Rastgele orman | -1,186 | 0,517 | 33,8 | 0,565 | 0,556 |
| Gradyan artırma | 0,008 | 0,550 | 32,0 | 0,651 | 0,871 |
| MLP | 0,410 | 0,673 | 27,4 | 0,126 | 0,938 |
| ResMLP | 0,400 | -0,059 | 31,3 | -111,690 | 0,955 |
| 1D-CNN | 0,529 | 0,745 | 22,3 | 0,788 | 0,966 |
| Fizik-bilgili hibrit | 0,508 | 0,637 | 26,1 | 0,445 | 0,960 |

N_d: serbest kenar delaminasyon başlangıç yükü (Kim-Soni ortalama gerilme, kuadratik kriter). Göçme SF: burkulma-sonrası taşıma kapasitesi (etkin genişlik) ile delaminasyonun küçüğü.

## Tablo 16. Yayımlanmış deneylerle karşılaştırma

| Deney | Büyüklük | Deney | Çözücü | Hata [%] | Vekil model | Hata [%] | Rol |
|---|---|---|---|---|---|---|---|
| O'Brien A [45/-45/0/90]s | Delaminasyon başlangıç birim şekil değiştirmesi | 0,0057 | 0,0058 | 2,3 | 0,0080 | 40,3 | kalibrasyon |
| O'Brien C [45/0/-45/90]s | Delaminasyon başlangıç birim şekil değiştirmesi | 0,0065 | 0,0062 | -4,7 | 0,0097 | 49,0 | doğrulama |
| O'Brien B [0/45/-45/90]s | Delaminasyon başlangıç birim şekil değiştirmesi | 0,0073 | 0,0066 | -10,3 | 0,0089 | 21,5 | doğrulama |
| Rail shear T300/976 [0_6/90_6]s | Son hasar Nxy [N/mm] | 117,0 | 95,0 | -18,8 | 127,7 | 9,1 | doğrulama |
| Starnes-Rouse C4 (compression) | Burkulma yükü |Nx| [N/mm] | 259,4 | 240,3 | -7,4 | – | – | doğrulama (deney değeri grafikten) |
| Starnes-Rouse C4 (compression) | Göçme yükü |Nx| [N/mm] | 568,4 | 653,7 | 15,0 | – | – | doğrulama |

Kaynaklar: O'Brien, NASA TM-84592 (1983); Sleight, Knight & Wang, AIAA-97-1187 (Shahid ray-kesme deneyi; Starnes & Rouse C4 paneli). Ayrıntılar `data/experimental/benchmarks.json` dosyasındadır. C4 panelinin boyutu eğitim verisinin dışında olduğundan vekil model için değerlendirilmemiştir.
