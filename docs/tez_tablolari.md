# Tez Tabloları

Tüm değerler `results/` klasöründeki CSV dosyalarından `scripts/make_thesis_tables.py` ile otomatik üretilmiştir. Ondalık ayırıcı virgüldür. Test kümesi 5.999 örnektir (eğitimde görülmemiş istifleme dizileri), zorlama testi 4.330 örnektir. Derin öğrenme modelleri 3 üyeli topluluk (ensemble) ortalamasıdır.

## Tablo 1. Veri seti özeti

| Özellik | Değer |
|---|---|
| Toplam örnek | 51.979 |
| Eğitim / doğrulama / test | 40.676 / 8.304 / 5.999 |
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
| Yapısal emniyet katsayısı (SF) | 0,375 | 0,399 | 0,865 | 0,948 | 0,937 | 0,968 | 0,958 |
| Göçme SF (burkulma-sonrası izinli) | 0,556 | 0,553 | 0,866 | 0,953 | 0,956 | 0,970 | 0,961 |
| Malzeme SF (FPF) | 0,581 | 0,571 | 0,840 | 0,956 | 0,967 | 0,973 | 0,949 |
| FPF yükü [N/mm] | 0,491 | 0,582 | 0,834 | 0,933 | 0,947 | 0,962 | 0,927 |
| LPF yükü [N/mm] | 0,501 | 0,602 | 0,833 | 0,938 | 0,951 | 0,964 | 0,916 |
| Ters burkulma yükü 1/N_cr [mm/N] (tüm örnekler) | 0,280 | 0,567 | 0,972 | 0,952 | 0,976 | 0,985 | 0,964 |
| Burkulma yükü N_cr [N/mm] (yalnız burkulan) | -285,664 | 0,003 | -47,524 | -22,456 | -78,225 | -28,754 | -8,331 |
| Ters delaminasyon yükü 1/N_d [mm/N] (tüm örnekler) | 0,261 | -0,188 | 0,099 | 0,330 | 0,425 | 0,555 | 0,535 |
| Maks. hasar indeksi | 0,219 | 0,348 | 0,698 | 0,838 | 0,831 | 0,929 | 0,920 |
| Ex [MPa] | 0,832 | 0,745 | 0,970 | 0,989 | 0,992 | 0,994 | 0,992 |
| Gxy [MPa] | 0,747 | 0,571 | 0,858 | 0,985 | 0,989 | 0,992 | 0,991 |
| D11 [N·mm] | 0,964 | 0,845 | 0,991 | 0,980 | 0,992 | 0,991 | 0,986 |
| Maks. yer değiştirme [mm] | 0,499 | 0,545 | 0,714 | 0,679 | 0,777 | 0,810 | 0,820 |
| Maks. birim şekil değiştirme | 0,144 | 0,188 | 0,264 | 0,266 | 0,287 | 0,295 | 0,312 |

Not: Burkulma, ters burkulma yükü 1/N_cr ≥ 0 olarak öğrenilir; çekme gibi plağı burkutamayan yüklerde 1/N_cr = 0'dır (yapay tavan değeri yoktur). N_cr satırı yalnız gerçekte burkulabilen 4.367 test örneği üzerinden hesaplanır.

## Tablo 3. Burkulma: ters yük, burkulan örnekler ve burkulmanın belirleyici olduğu örnekler

| Model | R² 1/N_cr (tüm örnekler) | R² N_cr (burkulan) | R² log N_cr (burkulan) | Medyan bağıl hata N_cr [%] | R² N_cr (burkulma belirleyici) |
|---|---|---|---|---|---|
| Doğrusal regresyon | 0,280 | -285,664 | -0,029 | 57,9 | -672619,687 |
| Rastgele orman | 0,567 | 0,003 | 0,838 | 46,9 | 0,682 |
| Gradyan artırma | 0,972 | -47,524 | 0,901 | 10,3 | -3440,101 |
| MLP | 0,952 | -22,456 | 0,937 | 11,0 | 0,751 |
| ResMLP | 0,976 | -78,225 | 0,795 | 10,0 | -17097,197 |
| 1D-CNN | 0,985 | -28,754 | 0,947 | 8,7 | 0,934 |
| Fizik-bilgili hibrit | 0,964 | -8,331 | 0,967 | 9,4 | 0,919 |

Not: N_cr çok geniş bir aralığa yayılır (birkaç N/mm'den 10⁵ N/mm'nin üzerine). Tüm burkulan örneklerde fiziksel ölçekteki R², tasarımı etkilemeyen çok büyük N_cr değerlerindeki mutlak hatalarca belirlenir ve negatif çıkabilir. Tasarım açısından anlamlı olanlar log ölçekteki R², bağıl hata ve yapısal emniyet katsayısını burkulmanın belirlediği örneklerdeki R²'dir.

## Tablo 4. Ana çıktılar için hata metrikleri (test)

| Model | Çıktı | R² | MAE | RMSE | Medyan bağıl hata [%] | %95 bağıl hata [%] |
|---|---|---|---|---|---|---|
| Doğrusal regresyon | Yapısal emniyet katsayısı (SF) | 0,375 | 0,927 | 2,363 | 49,6 | 230,8 |
| Doğrusal regresyon | FPF yükü [N/mm] | 0,491 | 319,0 | 525,7 | 37,6 | 159,8 |
| Rastgele orman | Yapısal emniyet katsayısı (SF) | 0,399 | 0,843 | 2,316 | 46,1 | 151,0 |
| Rastgele orman | FPF yükü [N/mm] | 0,582 | 275,0 | 476,2 | 29,9 | 120,6 |
| Gradyan artırma | Yapısal emniyet katsayısı (SF) | 0,865 | 0,358 | 1,097 | 12,0 | 56,9 |
| Gradyan artırma | FPF yükü [N/mm] | 0,834 | 166,6 | 299,9 | 18,3 | 67,5 |
| MLP | Yapısal emniyet katsayısı (SF) | 0,948 | 0,227 | 0,679 | 10,0 | 39,1 |
| MLP | FPF yükü [N/mm] | 0,933 | 96,3 | 190,0 | 10,0 | 37,8 |
| ResMLP | Yapısal emniyet katsayısı (SF) | 0,937 | 0,224 | 0,752 | 8,9 | 41,7 |
| ResMLP | FPF yükü [N/mm] | 0,947 | 84,3 | 169,6 | 9,3 | 35,0 |
| 1D-CNN | Yapısal emniyet katsayısı (SF) | 0,968 | 0,174 | 0,534 | 7,7 | 34,6 |
| 1D-CNN | FPF yükü [N/mm] | 0,962 | 70,6 | 142,8 | 7,4 | 30,0 |
| Fizik-bilgili hibrit | Yapısal emniyet katsayısı (SF) | 0,958 | 0,203 | 0,613 | 8,6 | 35,6 |
| Fizik-bilgili hibrit | FPF yükü [N/mm] | 0,927 | 91,8 | 199,1 | 8,9 | 33,2 |

## Tablo 5. Medyan bağıl hata [%] (test)

| Çıktı | Doğrusal regresyon | Rastgele orman | Gradyan artırma | MLP | ResMLP | 1D-CNN | Fizik-bilgili hibrit |
|---|---|---|---|---|---|---|---|
| Yapısal emniyet katsayısı (SF) | 49,6 | 46,1 | 12,0 | 10,0 | 8,9 | 7,7 | 8,6 |
| Göçme SF (burkulma-sonrası izinli) | 32,9 | 26,3 | 13,4 | 8,6 | 8,0 | 6,4 | 7,2 |
| Malzeme SF (FPF) | 37,6 | 31,3 | 18,7 | 10,0 | 9,3 | 7,4 | 8,9 |
| FPF yükü [N/mm] | 37,6 | 29,9 | 18,3 | 10,0 | 9,3 | 7,4 | 8,9 |
| LPF yükü [N/mm] | 37,7 | 29,1 | 18,9 | 11,7 | 11,1 | 8,5 | 11,0 |
| Burkulma yükü N_cr [N/mm] (yalnız burkulan) | 57,9 | 46,9 | 10,3 | 11,0 | 10,0 | 8,7 | 9,4 |
| Ters delaminasyon yükü 1/N_d [mm/N] (tüm örnekler) | 50,3 | 37,4 | 34,5 | 26,6 | 25,9 | 21,6 | 26,0 |
| Maks. hasar indeksi | 74,0 | 57,2 | 35,4 | 23,1 | 21,6 | 16,4 | 18,5 |
| Ex [MPa] | 16,1 | 17,0 | 5,8 | 3,6 | 3,0 | 2,4 | 2,9 |
| Gxy [MPa] | 13,8 | 18,4 | 6,4 | 3,5 | 2,9 | 2,5 | 2,8 |
| D11 [N·mm] | 15,0 | 22,8 | 6,0 | 7,9 | 5,5 | 5,9 | 5,8 |
| Maks. yer değiştirme [mm] | 37,1 | 29,8 | 16,5 | 7,0 | 6,0 | 4,6 | 3,3 |
| Maks. birim şekil değiştirme | 46,4 | 33,1 | 15,9 | 6,7 | 5,7 | 4,8 | 3,6 |

## Tablo 6. Tabaka düzeyi gerilmeler ve kritik tabaka tahmini (test)

| Model | σ1 R² | σ1 MAE [MPa] | σ2 R² | τ12 R² | Kritik oryantasyon [%] | Kritik tabaka (tam) [%] | Kritik tabaka (%5 tolerans) [%] |
|---|---|---|---|---|---|---|---|
| MLP | 0,141 | 236,8 | 0,782 | 0,442 | 44,9 | 19,6 | 50,3 |
| ResMLP | -0,831 | 209,9 | 0,877 | 0,780 | 53,1 | 23,8 | 58,5 |
| 1D-CNN | 0,882 | 63,2 | 0,976 | 0,974 | 76,7 | 35,8 | 82,9 |
| Fizik-bilgili hibrit | 0,991 | 21,4 | 0,981 | 0,982 | 76,4 | 35,5 | 82,8 |

Not: Gizli üretim değişkenliği (numune saçılımı) nedeniyle tam kritik tabaka indeksi nominal girdilerden belirlenemez; açı bazında (oryantasyon) doğruluk asıl metriktir.

## Tablo 7. Tek model ve topluluk karşılaştırması

| Model | Tür | Parametre sayısı (üye başına) | Eğitim süresi [dk] | σ1 R² | Kritik oryantasyon [%] |
|---|---|---|---|---|---|
| MLP | Tek model | 1.054.088 | 3,7 | -0,206 | 42,7 |
| MLP | 3'lü topluluk | 1.054.088 | 11,6 | 0,141 | 44,9 |
| ResMLP | Tek model | 2.798.344 | 6,8 | -3,650 | 51,3 |
| ResMLP | 3'lü topluluk | 2.798.344 | 20,3 | -0,831 | 53,1 |
| 1D-CNN | Tek model | 783.541 | 16,7 | 0,843 | 75,5 |
| 1D-CNN | 3'lü topluluk | 783.541 | 50,3 | 0,882 | 76,7 |
| Fizik-bilgili hibrit | Tek model | 1.672.657 | 5,9 | 0,989 | 75,1 |
| Fizik-bilgili hibrit | 3'lü topluluk | 1.672.657 | 17,8 | 0,991 | 76,4 |

Not: Topluluk için eğitim süresi üyelerin sürelerinin toplamıdır (CPU süresi); üyeler paralel eğitilmiştir.

## Tablo 8. Fiziksel tutarlılık metrikleri (test)

| Model | Denge hatası [%] | z-simetri hatası [MPa] | LPF < FPF [%] | Voigt sınırı ihlali [%] | FI–SF çelişkisi [%] | Artık gerilme net kuvveti [MPa] | SF–FPF tutarsızlığı [%] | Yük ölçekleme sapması [%] |
|---|---|---|---|---|---|---|---|---|
| Referans (numune CLT) | 1,39 | 3,43 | 0,00 | 0,00 | 0,00 | – | – | – |
| Doğrusal regresyon | – | – | 15,97 | 11,54 | 2,23 | – | 0,0001 | 3,58 |
| Rastgele orman | – | – | 0,00 | 3,50 | 1,30 | – | 9,5329 | 4,63 |
| Gradyan artırma | – | – | 24,22 | 33,94 | 3,78 | – | 11,1811 | 3,76 |
| MLP | 58,16 | 20,23 | 0,00 | 30,59 | 0,00 | – | 0,0000 | 0,00 |
| ResMLP | 30,48 | 21,10 | 0,00 | 25,92 | 0,00 | – | 0,0000 | 0,00 |
| 1D-CNN | 11,37 | 4,93 | 0,00 | 22,07 | 0,00 | – | 0,0000 | 0,00 |
| Fizik-bilgili hibrit | 4,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,0000 | 0,0000 | 0,00 |

Tanımlar: *FI–SF çelişkisi*: modelin aynı örnekte hem “hasar var” (SF < 1) hem “hasar yok” (fi_max < 1) dediği ya da tersini söylediği örneklerin oranı. *Artık gerilme net kuvveti*: öğrenilen kürlenme artık gerilmelerinin kalınlık boyunca toplamı ‖Σ σ_res,k t_k‖ / h; kendi içinde dengeli bir alan için 0'dır. *Denge hatası*: ‖Σ σ_k t_k − N‖ / ‖N‖ (nominal kalınlıklarla).

Not: Klasik modeller tabaka gerilmesi üretmediği için denge, z-simetri ve artık gerilme metrikleri tanımsızdır (–). Referanstaki küçük denge hatası, gizli numune değişkenliğinden (nominal ile gerçek kalınlık farkı) kaynaklanır. Hibrit modelde denge hatası sıfır değildir; mekanik gerilmeler öğrenilen esneklik matrisinden kapalı formda hesaplanır, ancak bu matris verinin (gizli değişkenlikli) rijitliğine yaklaşık olarak uyar.

## Tablo 9. Zorlama testi (dağılım dışı tasarımlar, n = 4.330)

| Model | SF medyan hata [%] | SF %95 hata [%] | SF hatası >%10 olan [%] | Yapısal SF medyan hata [%] | FPF R² (log) | Kritik oryantasyon [%] |
|---|---|---|---|---|---|---|
| Doğrusal regresyon | 56,8 | 322,5 | 92,3 | 60,2 | 0,200 | – |
| Rastgele orman | 51,7 | 257,7 | 91,5 | 60,6 | 0,406 | – |
| Gradyan artırma | 28,2 | 102,2 | 81,4 | 16,4 | 0,723 | – |
| MLP | 14,1 | 55,5 | 62,4 | 12,3 | 0,875 | 63,8 |
| ResMLP | 11,9 | 44,5 | 57,1 | 10,9 | 0,897 | 70,4 |
| 1D-CNN | 10,4 | 41,0 | 51,7 | 8,9 | 0,897 | 83,7 |
| Fizik-bilgili hibrit | 10,3 | 36,2 | 51,4 | 9,2 | 0,917 | 83,6 |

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
| Malzeme | AS4/3501-6 | 1.104 | 6,9 | 0,971 | 0,952 | 0,921 |
| Malzeme | E-glass/epoxy | 1.128 | 6,3 | 0,954 | 0,975 | 0,926 |
| Malzeme | IM7/8552 | 1.312 | 8,6 | 0,978 | 0,972 | 0,927 |
| Malzeme | Kevlar49/epoxy | 1.159 | 9,6 | 0,920 | 0,884 | 0,902 |
| Malzeme | T300/5208 | 1.296 | 7,3 | 0,976 | 0,967 | 0,969 |
| Tabaka sayısı | 4 | 372 | 10,4 | 0,981 | 0,900 | 0,921 |
| Tabaka sayısı | 6 | 624 | 9,3 | 0,969 | 0,952 | 0,982 |
| Tabaka sayısı | 8 | 560 | 9,1 | 0,963 | 0,923 | 0,927 |
| Tabaka sayısı | 10 | 492 | 9,0 | 0,917 | 0,940 | 0,913 |
| Tabaka sayısı | 12 | 612 | 7,3 | 0,968 | 0,964 | 0,933 |
| Tabaka sayısı | 14 | 571 | 6,9 | 0,981 | 0,963 | 0,934 |
| Tabaka sayısı | 16 | 600 | 6,5 | 0,987 | 0,951 | 0,915 |
| Tabaka sayısı | 18 | 524 | 6,7 | 0,948 | 0,920 | 0,926 |
| Tabaka sayısı | 20 | 544 | 7,0 | 0,959 | 0,946 | 0,924 |
| Tabaka sayısı | 22 | 548 | 7,1 | 0,982 | 0,952 | 0,920 |
| Tabaka sayısı | 24 | 552 | 6,7 | 0,973 | 0,962 | 0,900 |
| Yük tipi | iki eksenli | 1.186 | 8,1 | 0,964 | 0,954 | 0,947 |
| Yük tipi | birleşik | 1.229 | 8,7 | 0,958 | 0,955 | 0,898 |
| Yük tipi | kayma | 1.211 | 9,5 | 0,930 | 0,943 | 0,916 |
| Yük tipi | tek eksenli x | 1.197 | 6,3 | 0,977 | 0,965 | 0,940 |
| Yük tipi | tek eksenli y | 1.176 | 6,5 | 0,972 | 0,971 | 0,952 |

## Tablo 12. Hesaplama süresi

| Yöntem | Tasarım başına süre [ms] | Hızlanma (ilerlemeli CLT'ye göre) |
|---|---|---|
| CLT çözücü: FPF (5 kriter) + burkulma | 20,834 | 1,9× |
| CLT çözücü: FPF + ilerlemeli LPF | 39,072 | 1,0× |
| Vekil MLP (toplu, 10.000 tasarım) | 0,106 | 368,9× |
| Vekil MLP (tek tasarım) | 13,907 | 2,8× |
| Vekil ResMLP (toplu, 10.000 tasarım) | 0,241 | 161,8× |
| Vekil ResMLP (tek tasarım) | 16,028 | 2,4× |
| Vekil 1D-CNN (toplu, 10.000 tasarım) | 0,831 | 47,0× |
| Vekil 1D-CNN (tek tasarım) | 23,621 | 1,7× |
| Vekil Fizik-bilgili hibrit (toplu, 10.000 tasarım) | 0,331 | 118,2× |
| Vekil Fizik-bilgili hibrit (tek tasarım) | 26,124 | 1,5× |

## Tablo 13. NSGA-II optimizasyonu: vekil model (1D-CNN) ve CLT güdümlü

| Metrik | Vekil güdümlü (1D-CNN) | CLT güdümlü |
|---|---|---|
| Fonksiyon değerlendirmesi | 24.160 | – |
| Çalışma süresi [s] | 30,8 | 246,6 |
| Pareto çözüm sayısı | 23 | 37 |
| CLT ile doğrulanmış uygun çözüm | 23 / 23 | – |
| En hafif uygun tasarım [kg/m²] | 4,52 | 4,52 |

**Pareto çözümlerinde vekil–CLT ortalama mutlak bağıl hata [%]:** rijitlik 1,7, hasar yükü 4,7, hasar indeksi 4,5, emniyet katsayısı 4,7, yer değiştirme 4,2.

## Tablo 14. Doğrulama örnekleri (vekil model ve CLT)

| Durum | Malzeme | İstifleme | Yapısal SF (CLT) | Yapısal SF (vekil) | SF hata [%] | FPF (CLT) [N/mm] | FPF (vekil) [N/mm] | FPF hata [%] |
|---|---|---|---|---|---|---|---|---|
| Yarı-izotropik kaplama, tek eksenli çekme | IM7/8552 | [0/45/-45/90/0/45/-45/90]s | 0,384 | 0,367 | -4,3 | 345 | 330 | -4,3 |
| Çapraz katmanlı (0/90), iki eksenli yük | T300/5208 | [0/90/0/90/0/90]s | 0,207 | 0,240 | 16,0 | 98 | 113 | 16,0 |
| Burulma tüpü duvarı (±45), kayma | AS4/3501-6 | [45/-45/45/-45/45/-45]s | 0,129 | 0,150 | 16,6 | 254 | 256 | 0,7 |
| FS monokok yan paneli, birleşik yük | IM7/8552 | [0/0/45/-45/90/0/30/-30]s | 0,609 | 0,604 | -0,8 | 584 | 516 | -11,6 |
| E-camı kaporta, basma + kayma | E-glass/epoxy | [0/60/-60/90/60/-60]s | 0,043 | 0,047 | 9,6 | 325 | 276 | -15,0 |
| Kevlar darbe katmanı, çekme | Kevlar49/epoxy | [0/90/45/-45/0]s | 1,968 | 0,254 | -87,1 | 1056 | 69 | -93,5 |

## Tablo 15. Serbest kenar delaminasyonu ve burkulma-sonrası göçme (test)

| Model | R² 1/N_d (tüm örnekler) | R² log N_d (oluşan) | Medyan bağıl hata N_d [%] | R² N_d (delaminasyon belirleyici) | R² göçme SF |
|---|---|---|---|---|---|
| Doğrusal regresyon | 0,261 | -1,987 | 46,3 | -35160,061 | 0,556 |
| Rastgele orman | -0,188 | 0,519 | 34,0 | 0,557 | 0,553 |
| Gradyan artırma | 0,099 | 0,552 | 32,3 | 0,070 | 0,866 |
| MLP | 0,330 | 0,649 | 26,4 | -0,096 | 0,953 |
| ResMLP | 0,425 | 0,539 | 26,2 | -0,569 | 0,956 |
| 1D-CNN | 0,555 | 0,764 | 21,5 | 0,742 | 0,970 |
| Fizik-bilgili hibrit | 0,535 | 0,661 | 25,5 | 0,305 | 0,961 |

N_d: serbest kenar delaminasyon başlangıç yükü (Kim-Soni ortalama gerilme, kuadratik kriter). Göçme SF: burkulma-sonrası taşıma kapasitesi (etkin genişlik) ile delaminasyonun küçüğü.

## Tablo 16. Yayımlanmış deneylerle karşılaştırma

| Deney | Büyüklük | Deney | Çözücü | Hata [%] | Vekil model | Hata [%] | Rol |
|---|---|---|---|---|---|---|---|
| O'Brien A [45/-45/0/90]s | Delaminasyon başlangıç birim şekil değiştirmesi | 0,0057 | 0,0058 | 2,3 | 0,0075 | 31,7 | kalibrasyon |
| O'Brien C [45/0/-45/90]s | Delaminasyon başlangıç birim şekil değiştirmesi | 0,0065 | 0,0062 | -4,7 | 0,0094 | 44,2 | doğrulama |
| O'Brien B [0/45/-45/90]s | Delaminasyon başlangıç birim şekil değiştirmesi | 0,0073 | 0,0066 | -10,3 | 0,0083 | 13,7 | doğrulama |
| Rail shear T300/976 [0_6/90_6]s | Son hasar Nxy [N/mm] | 117,0 | 95,0 | -18,8 | 123,0 | 5,1 | doğrulama |
| Starnes-Rouse C4 (compression) | Burkulma yükü |Nx| [N/mm] | 259,4 | 240,3 | -7,4 | – | – | doğrulama (deney değeri grafikten) |
| Starnes-Rouse C4 (compression) | Göçme yükü |Nx| [N/mm] | 568,4 | 653,7 | 15,0 | – | – | doğrulama |

Kaynaklar: O'Brien, NASA TM-84592 (1983); Sleight, Knight & Wang, AIAA-97-1187 (Shahid ray-kesme deneyi; Starnes & Rouse C4 paneli). Ayrıntılar `data/experimental/benchmarks.json` dosyasındadır. C4 panelinin boyutu eğitim verisinin dışında olduğundan vekil model için değerlendirilmemiştir.
