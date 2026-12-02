# Tez Tabloları

Tüm değerler `results/` klasöründeki CSV dosyalarından `scripts/make_thesis_tables.py` ile otomatik üretilmiştir. Ondalık ayırıcı virgüldür. Test kümesi 6.000 örnektir (eğitimde görülmemiş istifleme dizileri), zorlama testi 4.333 örnektir. Derin öğrenme modelleri 3 üyeli topluluk (ensemble) ortalamasıdır.

## Tablo 1. Veri seti özeti

| Özellik | Değer |
|---|---|
| Toplam örnek | 51.985 |
| Eğitim / doğrulama / test | 38.112 / 7.873 / 6.000 |
| Zorlama testi (ayrı) | 4.333 |
| Kaynak: rastgele tasarım | 39.986 (%76,9) |
| Kaynak: uyarlamalı, optimizasyon (2. tur) | 3.928 (%7,6) |
| Kaynak: uyarlamalı, optimizasyon (1. tur) | 3.792 (%7,3) |
| Kaynak: uyarlamalı, kuplajlı (1. tur) | 2.208 (%4,2) |
| Kaynak: uyarlamalı, kuplajlı (2. tur) | 2.071 (%4,0) |
| Malzeme: Kevlar49/epoxy | 11.106 (%21,4) |
| Malzeme: T300/5208 | 10.623 (%20,4) |
| Malzeme: AS4/3501-6 | 10.288 (%19,8) |
| Malzeme: IM7/8552 | 10.021 (%19,3) |
| Malzeme: E-glass/epoxy | 9.947 (%19,1) |
| Yük tipi: birleşik | 8.940 (%17,2) |
| Yük tipi: iki eksenli | 8.928 (%17,2) |
| Yük tipi: tek eksenli x | 8.912 (%17,1) |
| Yük tipi: tek eksenli y | 8.750 (%16,8) |
| Yük tipi: kayma | 8.735 (%16,8) |
| Yük tipi: tasarım (optimizasyon) | 3.930 (%7,6) |
| Yük tipi: rastgele | 3.790 (%7,3) |
| Belirleyici mod: burkulma | 29.441 (%56,6) |
| Belirleyici mod: malzeme hasarı | 22.544 (%43,4) |
| Kritik hasar modu: matris | 41.770 (%80,4) |
| Kritik hasar modu: lif | 10.215 (%19,6) |

## Tablo 2. Test kümesi R² (fiziksel birimlerde)

| Çıktı | Doğrusal regresyon | Rastgele orman | Gradyan artırma | MLP | ResMLP | 1D-CNN | Fizik-bilgili hibrit |
|---|---|---|---|---|---|---|---|
| Yapısal emniyet katsayısı (SF) | 0,456 | 0,612 | 0,896 | 0,949 | 0,881 | 0,964 | 0,964 |
| Malzeme SF (FPF) | 0,510 | 0,584 | 0,870 | 0,952 | 0,962 | 0,976 | 0,945 |
| FPF yükü [N/mm] | 0,493 | 0,659 | 0,885 | 0,947 | 0,957 | 0,974 | 0,934 |
| LPF yükü [N/mm] | 0,504 | 0,630 | 0,854 | 0,933 | 0,945 | 0,963 | 0,918 |
| Ters burkulma yükü 1/N_cr [mm/N] (tüm örnekler) | 0,290 | 0,610 | 0,981 | 0,934 | 0,952 | 0,988 | 0,982 |
| Burkulma yükü N_cr [N/mm] (yalnız burkulan) | -339,324 | 0,006 | -36,767 | -39,101 | -116,093 | -7167,763 | -19,116 |
| Maks. hasar indeksi | 0,210 | 0,468 | 0,759 | 0,802 | 0,843 | 0,936 | 0,920 |
| Ex [MPa] | 0,831 | 0,751 | 0,971 | 0,986 | 0,990 | 0,993 | 0,991 |
| Gxy [MPa] | 0,749 | 0,571 | 0,857 | 0,985 | 0,991 | 0,992 | 0,992 |
| D11 [N·mm] | 0,963 | 0,849 | 0,992 | 0,974 | 0,992 | 0,992 | 0,988 |
| Maks. yer değiştirme [mm] | 0,627 | 0,701 | 0,897 | 0,974 | 0,980 | 0,989 | 0,993 |
| Maks. birim şekil değiştirme | 0,519 | 0,691 | 0,925 | 0,975 | 0,982 | 0,990 | 0,992 |

Not: Burkulma, ters burkulma yükü 1/N_cr ≥ 0 olarak öğrenilir; çekme gibi plağı burkutamayan yüklerde 1/N_cr = 0'dır (yapay tavan değeri yoktur). N_cr satırı yalnız gerçekte burkulabilen 4.367 test örneği üzerinden hesaplanır.

## Tablo 3. Burkulma: ters yük, burkulan örnekler ve burkulmanın belirleyici olduğu örnekler

| Model | R² 1/N_cr (tüm örnekler) | R² N_cr (burkulan) | R² log N_cr (burkulan) | Medyan bağıl hata N_cr [%] | R² N_cr (burkulma belirleyici) |
|---|---|---|---|---|---|
| Doğrusal regresyon | 0,290 | -339,324 | -0,058 | 59,0 | -1030792,590 |
| Rastgele orman | 0,610 | 0,006 | 0,870 | 33,7 | 0,873 |
| Gradyan artırma | 0,981 | -36,767 | 0,917 | 9,8 | -8675,105 |
| MLP | 0,934 | -39,101 | 0,921 | 12,6 | 0,873 |
| ResMLP | 0,952 | -116,093 | 0,728 | 10,9 | -17835,593 |
| 1D-CNN | 0,988 | -7167,763 | 0,889 | 9,3 | 0,607 |
| Fizik-bilgili hibrit | 0,982 | -19,116 | 0,954 | 8,7 | 0,962 |

Not: N_cr çok geniş bir aralığa yayılır (birkaç N/mm'den 10⁵ N/mm'nin üzerine). Tüm burkulan örneklerde fiziksel ölçekteki R², tasarımı etkilemeyen çok büyük N_cr değerlerindeki mutlak hatalarca belirlenir ve negatif çıkabilir. Tasarım açısından anlamlı olanlar log ölçekteki R², bağıl hata ve yapısal emniyet katsayısını burkulmanın belirlediği örneklerdeki R²'dir.

## Tablo 4. Ana çıktılar için hata metrikleri (test)

| Model | Çıktı | R² | MAE | RMSE | Medyan bağıl hata [%] | %95 bağıl hata [%] |
|---|---|---|---|---|---|---|
| Doğrusal regresyon | Yapısal emniyet katsayısı (SF) | 0,456 | 0,542 | 1,335 | 44,0 | 215,4 |
| Doğrusal regresyon | FPF yükü [N/mm] | 0,493 | 260,2 | 465,0 | 40,2 | 156,8 |
| Rastgele orman | Yapısal emniyet katsayısı (SF) | 0,612 | 0,396 | 1,127 | 31,5 | 127,5 |
| Rastgele orman | FPF yükü [N/mm] | 0,659 | 204,7 | 381,6 | 29,1 | 102,8 |
| Gradyan artırma | Yapısal emniyet katsayısı (SF) | 0,896 | 0,205 | 0,583 | 11,2 | 48,8 |
| Gradyan artırma | FPF yükü [N/mm] | 0,885 | 120,2 | 221,8 | 16,9 | 58,1 |
| MLP | Yapısal emniyet katsayısı (SF) | 0,949 | 0,162 | 0,411 | 11,2 | 43,0 |
| MLP | FPF yükü [N/mm] | 0,947 | 83,3 | 150,6 | 11,8 | 42,0 |
| ResMLP | Yapısal emniyet katsayısı (SF) | 0,881 | 0,184 | 0,625 | 10,4 | 36,6 |
| ResMLP | FPF yükü [N/mm] | 0,957 | 79,4 | 135,3 | 12,0 | 35,4 |
| 1D-CNN | Yapısal emniyet katsayısı (SF) | 0,964 | 0,131 | 0,345 | 8,8 | 34,0 |
| 1D-CNN | FPF yükü [N/mm] | 0,974 | 61,5 | 106,0 | 9,2 | 34,1 |
| Fizik-bilgili hibrit | Yapısal emniyet katsayısı (SF) | 0,964 | 0,135 | 0,344 | 9,1 | 31,7 |
| Fizik-bilgili hibrit | FPF yükü [N/mm] | 0,934 | 78,2 | 167,5 | 10,4 | 36,1 |

## Tablo 5. Medyan bağıl hata [%] (test)

| Çıktı | Doğrusal regresyon | Rastgele orman | Gradyan artırma | MLP | ResMLP | 1D-CNN | Fizik-bilgili hibrit |
|---|---|---|---|---|---|---|---|
| Yapısal emniyet katsayısı (SF) | 44,0 | 31,5 | 11,2 | 11,2 | 10,4 | 8,8 | 9,1 |
| Malzeme SF (FPF) | 40,2 | 30,8 | 17,8 | 11,8 | 12,0 | 9,2 | 10,4 |
| FPF yükü [N/mm] | 40,2 | 29,1 | 16,9 | 11,8 | 12,0 | 9,2 | 10,4 |
| LPF yükü [N/mm] | 38,5 | 29,0 | 18,5 | 13,2 | 12,3 | 9,4 | 11,8 |
| Burkulma yükü N_cr [N/mm] (yalnız burkulan) | 59,0 | 33,7 | 9,8 | 12,6 | 10,9 | 9,3 | 8,7 |
| Maks. hasar indeksi | 54,8 | 32,6 | 22,6 | 17,9 | 18,0 | 13,8 | 14,1 |
| Ex [MPa] | 16,5 | 16,3 | 5,6 | 4,1 | 3,2 | 2,6 | 3,2 |
| Gxy [MPa] | 13,8 | 18,1 | 6,3 | 3,7 | 3,0 | 2,7 | 2,8 |
| D11 [N·mm] | 14,7 | 23,1 | 6,2 | 10,3 | 6,0 | 6,1 | 5,8 |
| Maks. yer değiştirme [mm] | 36,9 | 28,7 | 15,7 | 7,6 | 6,9 | 4,9 | 3,5 |
| Maks. birim şekil değiştirme | 46,6 | 31,1 | 14,3 | 6,9 | 6,8 | 5,0 | 3,9 |

## Tablo 6. Tabaka düzeyi gerilmeler ve kritik tabaka tahmini (test)

| Model | σ1 R² | σ1 MAE [MPa] | σ2 R² | τ12 R² | Kritik oryantasyon [%] | Kritik tabaka (tam) [%] | Kritik tabaka (%5 tolerans) [%] |
|---|---|---|---|---|---|---|---|
| MLP | 0,279 | 223,3 | 0,758 | 0,422 | 54,7 | 24,0 | 58,3 |
| ResMLP | 0,350 | 178,1 | 0,852 | 0,710 | 63,1 | 27,8 | 66,8 |
| 1D-CNN | 0,881 | 63,8 | 0,975 | 0,972 | 82,0 | 38,1 | 84,7 |
| Fizik-bilgili hibrit | 0,994 | 22,2 | 0,989 | 0,994 | 82,4 | 38,3 | 84,7 |

Not: Gizli üretim değişkenliği (numune saçılımı) nedeniyle tam kritik tabaka indeksi nominal girdilerden belirlenemez; açı bazında (oryantasyon) doğruluk asıl metriktir.

## Tablo 7. Tek model ve topluluk karşılaştırması

| Model | Tür | Parametre sayısı (üye başına) | Eğitim süresi [dk] | σ1 R² | Kritik oryantasyon [%] |
|---|---|---|---|---|---|
| MLP | Tek model | 1.052.295 | 18,9 | -0,725 | 51,7 |
| MLP | 3'lü topluluk | 1.052.295 | 56,5 | 0,279 | 54,7 |
| ResMLP | Tek model | 2.796.807 | 32,6 | -0,446 | 59,3 |
| ResMLP | 3'lü topluluk | 2.796.807 | 116,6 | 0,350 | 63,1 |
| 1D-CNN | Tek model | 782.996 | 63,0 | 0,731 | 80,6 |
| 1D-CNN | 3'lü topluluk | 782.996 | 189,4 | 0,881 | 82,0 |
| Fizik-bilgili hibrit | Tek model | 1.671.120 | 55,5 | 0,991 | 80,5 |
| Fizik-bilgili hibrit | 3'lü topluluk | 1.671.120 | 132,5 | 0,994 | 82,4 |

Not: Topluluk için eğitim süresi üyelerin sürelerinin toplamıdır (CPU süresi); üyeler paralel eğitilmiştir.

## Tablo 8. Fiziksel tutarlılık metrikleri (test)

| Model | Denge hatası [%] | z-simetri hatası [MPa] | LPF < FPF [%] | Voigt sınırı ihlali [%] | FI–SF çelişkisi [%] | Artık gerilme net kuvveti [MPa] | SF–FPF tutarsızlığı [%] | Yük ölçekleme sapması [%] |
|---|---|---|---|---|---|---|---|---|
| Referans (numune CLT) | 1,38 | 3,41 | 0,00 | 0,00 | 0,00 | – | – | – |
| Doğrusal regresyon | – | – | 7,45 | 11,13 | 7,38 | – | 0,0115 | 7,17 |
| Rastgele orman | – | – | 0,00 | 4,13 | 1,35 | – | 9,0699 | 4,54 |
| Gradyan artırma | – | – | 15,48 | 31,95 | 3,38 | – | 10,1904 | 4,24 |
| MLP | 54,77 | 22,29 | 0,00 | 22,27 | 0,00 | – | 0,0000 | 0,00 |
| ResMLP | 31,94 | 21,30 | 0,00 | 34,87 | 0,00 | – | 0,0000 | 0,00 |
| 1D-CNN | 11,54 | 4,43 | 0,00 | 23,87 | 0,00 | – | 0,0000 | 0,00 |
| Fizik-bilgili hibrit | 4,92 | 0,00 | 0,00 | 0,00 | 0,00 | 0,0000 | 0,0000 | 0,00 |

Tanımlar: *FI–SF çelişkisi*: modelin aynı örnekte hem “hasar var” (SF < 1) hem “hasar yok” (fi_max < 1) dediği ya da tersini söylediği örneklerin oranı. *Artık gerilme net kuvveti*: öğrenilen kürlenme artık gerilmelerinin kalınlık boyunca toplamı ‖Σ σ_res,k t_k‖ / h; kendi içinde dengeli bir alan için 0'dır. *Denge hatası*: ‖Σ σ_k t_k − N‖ / ‖N‖ (nominal kalınlıklarla).

Not: Klasik modeller tabaka gerilmesi üretmediği için denge, z-simetri ve artık gerilme metrikleri tanımsızdır (–). Referanstaki küçük denge hatası, gizli numune değişkenliğinden (nominal ile gerçek kalınlık farkı) kaynaklanır. Hibrit modelde denge hatası sıfır değildir; mekanik gerilmeler öğrenilen esneklik matrisinden kapalı formda hesaplanır, ancak bu matris verinin (gizli değişkenlikli) rijitliğine yaklaşık olarak uyar.

## Tablo 9. Zorlama testi (dağılım dışı tasarımlar, n = 4.333)

| Model | SF medyan hata [%] | SF %95 hata [%] | SF hatası >%10 olan [%] | Yapısal SF medyan hata [%] | FPF R² (log) | Kritik oryantasyon [%] |
|---|---|---|---|---|---|---|
| Doğrusal regresyon | 53,6 | 221,4 | 90,2 | 52,4 | 0,282 | – |
| Rastgele orman | 46,7 | 161,0 | 88,5 | 42,0 | 0,593 | – |
| Gradyan artırma | 23,2 | 77,7 | 76,8 | 14,5 | 0,845 | – |
| MLP | 14,8 | 52,7 | 65,0 | 11,8 | 0,908 | 73,4 |
| ResMLP | 13,5 | 45,3 | 61,4 | 10,4 | 0,934 | 78,0 |
| 1D-CNN | 10,4 | 41,7 | 51,5 | 9,1 | 0,952 | 89,1 |
| Fizik-bilgili hibrit | 11,4 | 44,1 | 55,2 | 9,3 | 0,956 | 88,2 |

## Tablo 10. Uyarlamalı örnekleme (fizik-bilgili hibrit, 3'lü topluluk)

| Aşama | Küme | Eğitim örneği | SF medyan hata [%] | Yapısal SF medyan hata [%] | SF %95 hata [%] | SF hatası >%10 [%] | FPF R² (log) |
|---|---|---|---|---|---|---|---|
| 0. tur (yalnız rastgele veri) | zorlama testi | 27.982 | 13,7 | 11,5 | 58,5 | 61,5 | 0,933 |
| 0. tur (yalnız rastgele veri) | test | 27.982 | 11,0 | 10,3 | 38,5 | 53,8 | 0,961 |
| 1. tur (ince ayar) | zorlama testi | 33.018 | 12,2 | 10,0 | 49,9 | 57,9 | 0,945 |
| 1. tur (ince ayar) | test | 33.018 | 10,8 | 9,2 | 36,7 | 53,0 | 0,964 |
| 2. tur (ince ayar) | zorlama testi | 38.113 | 11,5 | 9,7 | 45,1 | 55,6 | 0,952 |
| 2. tur (ince ayar) | test | 38.113 | 10,7 | 9,6 | 36,5 | 52,6 | 0,964 |

Not: Zayıf noktalar, nihai modellerle aynı yer gerçeğiyle (Hashin, kürlenme artık gerilmeleri, burkulma, gizli üretim değişkenliği) eğitilen model kullanılarak aranmış ve aday tasarımlar aynı çözücüyle etiketlenmiştir. Test ve zorlama testi tasarımları adaylardan çıkarılmıştır.

## Tablo 11. Fizik-bilgili hibrit alt grup başarımı (test)

| Gruplama | Değer | n | Yapısal SF medyan hata [%] | Yapısal SF R² | FPF R² | FI R² |
|---|---|---|---|---|---|---|
| Malzeme | AS4/3501-6 | 1.104 | 9,0 | 0,968 | 0,910 | 0,896 |
| Malzeme | E-glass/epoxy | 1.128 | 6,7 | 0,982 | 0,977 | 0,932 |
| Malzeme | IM7/8552 | 1.312 | 10,0 | 0,963 | 0,923 | 0,826 |
| Malzeme | Kevlar49/epoxy | 1.160 | 10,9 | 0,920 | 0,911 | 0,906 |
| Malzeme | T300/5208 | 1.296 | 9,6 | 0,961 | 0,926 | 0,897 |
| Tabaka sayısı | 4 | 372 | 8,1 | 0,969 | 0,913 | 0,902 |
| Tabaka sayısı | 6 | 624 | 9,3 | 0,978 | 0,946 | 0,939 |
| Tabaka sayısı | 8 | 560 | 8,5 | 0,964 | 0,913 | 0,879 |
| Tabaka sayısı | 10 | 492 | 9,0 | 0,953 | 0,868 | 0,937 |
| Tabaka sayısı | 12 | 612 | 8,2 | 0,969 | 0,939 | 0,924 |
| Tabaka sayısı | 14 | 572 | 9,5 | 0,950 | 0,904 | 0,933 |
| Tabaka sayısı | 16 | 600 | 9,6 | 0,966 | 0,924 | 0,928 |
| Tabaka sayısı | 18 | 524 | 8,8 | 0,970 | 0,944 | 0,957 |
| Tabaka sayısı | 20 | 544 | 9,7 | 0,965 | 0,953 | 0,935 |
| Tabaka sayısı | 22 | 548 | 9,3 | 0,948 | 0,922 | 0,938 |
| Tabaka sayısı | 24 | 552 | 10,2 | 0,951 | 0,897 | 0,843 |
| Yük tipi | iki eksenli | 1.186 | 9,0 | 0,968 | 0,881 | 0,890 |
| Yük tipi | birleşik | 1.229 | 9,2 | 0,955 | 0,914 | 0,901 |
| Yük tipi | kayma | 1.211 | 9,1 | 0,966 | 0,937 | 0,907 |
| Yük tipi | tek eksenli x | 1.198 | 8,5 | 0,973 | 0,968 | 0,941 |
| Yük tipi | tek eksenli y | 1.176 | 9,5 | 0,952 | 0,971 | 0,953 |

## Tablo 12. Hesaplama süresi

| Yöntem | Tasarım başına süre [ms] | Hızlanma (ilerlemeli CLT'ye göre) |
|---|---|---|
| CLT çözücü: FPF (5 kriter) + burkulma | 14,137 | 2,2× |
| CLT çözücü: FPF + ilerlemeli LPF | 30,739 | 1,0× |
| Vekil MLP (toplu, 10.000 tasarım) | 0,080 | 382,8× |
| Vekil MLP (tek tasarım) | 8,612 | 3,6× |
| Vekil ResMLP (toplu, 10.000 tasarım) | 0,195 | 158,0× |
| Vekil ResMLP (tek tasarım) | 12,477 | 2,5× |
| Vekil 1D-CNN (toplu, 10.000 tasarım) | 0,654 | 47,0× |
| Vekil 1D-CNN (tek tasarım) | 18,644 | 1,6× |
| Vekil Fizik-bilgili hibrit (toplu, 10.000 tasarım) | 0,253 | 121,4× |
| Vekil Fizik-bilgili hibrit (tek tasarım) | 21,870 | 1,4× |

## Tablo 13. NSGA-II optimizasyonu: vekil model (Fizik-bilgili hibrit) ve CLT güdümlü

| Metrik | Vekil güdümlü (Fizik-bilgili hibrit) | CLT güdümlü |
|---|---|---|
| Fonksiyon değerlendirmesi | 24.160 | – |
| Çalışma süresi [s] | 16,1 | 91,1 |
| Pareto çözüm sayısı | 160 | 160 |
| CLT ile doğrulanmış uygun çözüm | 122 / 160 | – |
| En hafif uygun tasarım [kg/m²] | 3,70 | 3,29 |

**Pareto çözümlerinde vekil–CLT ortalama mutlak bağıl hata [%]:** rijitlik 2,1, hasar yükü 45,6, hasar indeksi 31,3, emniyet katsayısı 45,6, yer değiştirme 8,8.

## Tablo 14. Doğrulama örnekleri (vekil model ve CLT)

| Durum | Malzeme | İstifleme | Yapısal SF (CLT) | Yapısal SF (vekil) | SF hata [%] | FPF (CLT) [N/mm] | FPF (vekil) [N/mm] | FPF hata [%] |
|---|---|---|---|---|---|---|---|---|
| Yarı-izotropik kaplama, tek eksenli çekme | IM7/8552 | [0/45/-45/90/0/45/-45/90]s | 0,569 | 0,534 | -6,2 | 512 | 480 | -6,2 |
| Çapraz katmanlı (0/90), iki eksenli yük | T300/5208 | [0/90/0/90/0/90]s | 0,439 | 0,400 | -8,8 | 207 | 189 | -8,8 |
| Burulma tüpü duvarı (±45), kayma | AS4/3501-6 | [45/-45/45/-45/45/-45]s | 0,129 | 0,141 | 9,6 | 395 | 344 | -13,0 |
| FS monokok yan paneli, birleşik yük | IM7/8552 | [0/0/45/-45/90/0/30/-30]s | 0,609 | 0,527 | -13,5 | 841 | 655 | -22,1 |
| E-camı kaporta, basma + kayma | E-glass/epoxy | [0/60/-60/90/60/-60]s | 0,043 | 0,046 | 6,8 | 326 | 290 | -11,0 |
| Kevlar darbe katmanı, çekme | Kevlar49/epoxy | [0/90/45/-45/0]s | 0,325 | 0,320 | -1,7 | 88 | 86 | -1,7 |
