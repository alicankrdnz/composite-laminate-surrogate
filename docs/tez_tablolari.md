# Tez Tabloları
Tüm değerler `results/` klasöründeki CSV dosyalarından otomatik üretilmiştir. Ondalık ayırıcı virgüldür. Test kümesi 6000 örnek (eğitimde görülmemiş istifleme dizileri), zorlama (stress) testi 4333 örnektir. Derin öğrenme modelleri 3 üyeli topluluk (ensemble) ortalamasıdır.

## Tablo 1. Veri seti özeti
| Özellik | Değer |
|---|---|
| Toplam örnek | 51.983 |
| Eğitim / doğrulama / test | 38122 / 7861 / 6000 |
| Zorlama testi | 4333 |
| Malzeme: Kevlar49/epoxy | 11191 (%21,5) |
| Malzeme: T300/5208 | 10405 (%20,0) |
| Malzeme: AS4/3501-6 | 10350 (%19,9) |
| Malzeme: E-glass/epoxy | 10153 (%19,5) |
| Malzeme: IM7/8552 | 9884 (%19,0) |
| Yük tipi: birleşik | 8947 (%17,2) |
| Yük tipi: tek eksenli x | 8907 (%17,1) |
| Yük tipi: iki eksenli | 8857 (%17,0) |
| Yük tipi: kayma | 8834 (%17,0) |
| Yük tipi: tek eksenli y | 8719 (%16,8) |
| Yük tipi: rastgele | 3970 (%7,6) |
| Yük tipi: tasarım (optimizasyon) | 3749 (%7,2) |
| Belirleyici mod: burkulma | 29667 (%57,1) |
| Belirleyici mod: malzeme hasarı | 22316 (%42,9) |
| Kritik hasar modu: matris | 41572 (%80,0) |
| Kritik hasar modu: lif | 10411 (%20,0) |

## Tablo 2. Test kümesi R² (fiziksel birimlerde)
| Çıktı | Doğrusal regresyon | Rastgele orman | Gradyan artırma | MLP | ResMLP | 1D-CNN | Fizik-bilgili hibrit |
|---|---|---|---|---|---|---|---|
| Yapısal emniyet katsayısı (SF) | -0,233 | 0,675 | 0,902 | 0,938 | 0,959 | 0,965 | 0,956 |
| Malzeme SF (FPF) | 0,509 | 0,625 | 0,869 | 0,951 | 0,968 | 0,976 | 0,953 |
| FPF yükü [N/mm] | 0,491 | 0,716 | 0,887 | 0,939 | 0,961 | 0,974 | 0,944 |
| LPF yükü [N/mm] | 0,498 | 0,670 | 0,854 | 0,921 | 0,947 | 0,961 | 0,922 |
| Burkulma yükü [N/mm] | -185,765 | 0,226 | 0,937 | 0,627 | 0,851 | 0,918 | 0,948 |
| Maks. hasar indeksi | 0,210 | 0,520 | 0,802 | 0,873 | 0,813 | 0,946 | 0,942 |
| Ex [MPa] | 0,828 | 0,740 | 0,971 | 0,981 | 0,990 | 0,994 | 0,990 |
| Gxy [MPa] | 0,730 | 0,538 | 0,902 | 0,978 | 0,989 | 0,989 | 0,991 |
| D11 [N·mm] | 0,962 | 0,832 | 0,991 | 0,958 | 0,991 | 0,982 | 0,991 |
| Maks. yer değiştirme [mm] | 0,631 | 0,731 | 0,910 | 0,978 | 0,982 | 0,990 | 0,994 |
| Maks. birim şekil değiştirme | 0,526 | 0,747 | 0,921 | 0,980 | 0,987 | 0,990 | 0,994 |

## Tablo 3. Ana çıktılar için hata metrikleri (test)
| Model | Çıktı | R² | MAE | RMSE | Medyan bağıl hata [%] | %95 bağıl hata [%] |
|---|---|---|---|---|---|---|
| Doğrusal regresyon | Yapısal emniyet katsayısı (SF) | -0,233 | 1,123 | 2,011 | 91,1 | 1801,3 |
| Doğrusal regresyon | FPF yükü [N/mm] | 0,491 | 260,5 | 466,2 | 40,4 | 156,4 |
| Rastgele orman | Yapısal emniyet katsayısı (SF) | 0,675 | 0,438 | 1,032 | 38,4 | 370,4 |
| Rastgele orman | FPF yükü [N/mm] | 0,716 | 187,6 | 347,9 | 27,5 | 97,3 |
| Gradyan artırma | Yapısal emniyet katsayısı (SF) | 0,902 | 0,200 | 0,567 | 11,7 | 48,6 |
| Gradyan artırma | FPF yükü [N/mm] | 0,887 | 120,0 | 219,8 | 17,5 | 60,0 |
| MLP | Yapısal emniyet katsayısı (SF) | 0,938 | 0,170 | 0,451 | 12,4 | 42,5 |
| MLP | FPF yükü [N/mm] | 0,939 | 87,9 | 161,9 | 12,6 | 42,0 |
| ResMLP | Yapısal emniyet katsayısı (SF) | 0,959 | 0,141 | 0,367 | 10,8 | 39,8 |
| ResMLP | FPF yükü [N/mm] | 0,961 | 71,0 | 128,2 | 10,3 | 38,8 |
| 1D-CNN | Yapısal emniyet katsayısı (SF) | 0,965 | 0,132 | 0,339 | 9,8 | 36,3 |
| 1D-CNN | FPF yükü [N/mm] | 0,974 | 62,4 | 106,2 | 9,4 | 31,9 |
| Fizik-bilgili hibrit | Yapısal emniyet katsayısı (SF) | 0,956 | 0,144 | 0,381 | 11,1 | 42,5 |
| Fizik-bilgili hibrit | FPF yükü [N/mm] | 0,944 | 77,4 | 154,4 | 10,7 | 35,6 |

## Tablo 4. Medyan bağıl hata [%] (test)
| Çıktı | Doğrusal regresyon | Rastgele orman | Gradyan artırma | MLP | ResMLP | 1D-CNN | Fizik-bilgili hibrit |
|---|---|---|---|---|---|---|---|
| Yapısal emniyet katsayısı (SF) | 91,1 | 38,4 | 11,7 | 12,4 | 10,8 | 9,8 | 11,1 |
| Malzeme SF (FPF) | 40,4 | 28,3 | 17,5 | 12,6 | 10,3 | 9,4 | 10,7 |
| FPF yükü [N/mm] | 40,4 | 27,5 | 17,5 | 12,6 | 10,3 | 9,4 | 10,7 |
| LPF yükü [N/mm] | 38,6 | 26,8 | 18,6 | 13,1 | 11,2 | 9,3 | 11,6 |
| Burkulma yükü [N/mm] | 375,0 | 64,5 | 7,4 | 16,5 | 13,4 | 11,4 | 11,0 |
| Maks. hasar indeksi | 74,8 | 35,6 | 22,8 | 21,3 | 20,6 | 13,5 | 14,7 |
| Ex [MPa] | 16,5 | 17,0 | 5,5 | 4,5 | 3,5 | 2,8 | 3,2 |
| Gxy [MPa] | 14,8 | 19,1 | 6,0 | 4,3 | 3,1 | 3,1 | 2,9 |
| D11 [N·mm] | 14,9 | 24,3 | 6,0 | 10,4 | 5,8 | 6,4 | 6,1 |
| Maks. yer değiştirme [mm] | 37,2 | 28,5 | 15,1 | 7,8 | 6,9 | 5,0 | 3,8 |
| Maks. birim şekil değiştirme | 47,0 | 28,4 | 14,7 | 7,0 | 5,5 | 4,9 | 3,8 |

## Tablo 5. Tabaka düzeyi gerilmeler ve kritik tabaka tahmini (test)
| Model | σ1 R² | σ1 MAE [MPa] | σ2 R² | τ12 R² | Kritik oryantasyon [%] | Kritik tabaka (tam) [%] | Kritik tabaka (%5 tolerans) [%] |
|---|---|---|---|---|---|---|---|
| MLP | 0,299 | 220,9 | 0,758 | 0,441 | 55,2 | 24,9 | 58,5 |
| ResMLP | 0,259 | 181,5 | 0,850 | 0,719 | 63,0 | 28,4 | 66,7 |
| 1D-CNN | 0,839 | 67,5 | 0,977 | 0,973 | 82,2 | 37,6 | 84,7 |
| Fizik-bilgili hibrit | 0,993 | 23,7 | 0,989 | 0,993 | 81,6 | 38,1 | 84,4 |

Not: Gizli üretim değişkenliği (numune saçılımı) nedeniyle tam kritik tabaka indeksi nominal girdilerden belirlenemez; açı bazında (oryantasyon) doğruluk asıl metriktir.

## Tablo 6. Tek model ve topluluk karşılaştırması
| Model | Tür | Parametre sayısı | Eğitim süresi [dk] | σ1 R² | Kritik oryantasyon [%] |
|---|---|---|---|---|---|
| MLP | Tek model | 1.052.295 | 12,0 | 0,013 | 52,7 |
| MLP | 3'lü topluluk | 1.052.295 | 36,2 | 0,299 | 55,2 |
| ResMLP | Tek model | 2.796.807 | 16,8 | -1,315 | 58,0 |
| ResMLP | 3'lü topluluk | 2.796.807 | 56,3 | 0,259 | 63,0 |
| 1D-CNN | Tek model | 782.996 | 45,7 | 0,599 | 80,2 |
| 1D-CNN | 3'lü topluluk | 782.996 | 137,4 | 0,839 | 82,2 |
| Fizik-bilgili hibrit | Tek model | 1.671.120 | 29,0 | 0,990 | 80,7 |
| Fizik-bilgili hibrit | 3'lü topluluk | 1.671.120 | 67,8 | 0,993 | 81,6 |

Not: Topluluk üyeleri paralel eğitildiği için toplam süre, üye sürelerinin toplamıdır (CPU süresi).

## Tablo 7. Fiziksel tutarlılık metrikleri
| Model | Denge hatası [%] | z-simetri hatası [MPa] | LPF < FPF oranı [%] | Voigt sınırı ihlali [%] | SF–FPF tutarsızlığı [%] | Yük ölçekleme sapması [%] |
|---|---|---|---|---|---|---|
| Referans (numune CLT) | 1,38 | 3,41 | 0,00 | 0,00 | – | – |
| Doğrusal regresyon | – | – | 7,02 | 10,77 | 0,0001 | 7,17 |
| Rastgele orman | – | – | 0,00 | 4,40 | 9,5015 | 4,73 |
| Gradyan artırma | – | – | 15,55 | 32,87 | 10,1565 | 4,43 |
| MLP | 52,43 | 23,53 | 0,00 | 28,67 | 0,0000 | 0,00 |
| ResMLP | 33,15 | 21,48 | 0,00 | 32,93 | 0,0000 | 0,00 |
| 1D-CNN | 11,83 | 4,47 | 0,00 | 18,53 | 0,0000 | 0,00 |
| Fizik-bilgili hibrit | 6,88 | 0,00 | 0,00 | 0,00 | 0,0000 | 0,00 |

Not: Klasik modeller tabaka gerilmesi üretmediği için denge ve z-simetri metrikleri tanımsızdır (–). Referanstaki küçük denge hatası, gizli numune değişkenliğinden (nominal kalınlık ile gerçek kalınlık farkı) kaynaklanır.

## Tablo 8. Zorlama testi (dağılım dışı tasarımlar, n = 4333)
| Model | SF medyan hata [%] | SF %95 hata [%] | SF hatası >%10 olan [%] | FPF R² (log) | Kritik oryantasyon [%] |
|---|---|---|---|---|---|
| Doğrusal regresyon | 53,5 | 221,3 | 89,5 | 0,284 | – |
| Rastgele orman | 44,0 | 151,2 | 88,0 | 0,635 | – |
| Gradyan artırma | 23,9 | 77,8 | 77,8 | 0,839 | – |
| MLP | 14,8 | 53,2 | 64,3 | 0,920 | 72,0 |
| ResMLP | 11,9 | 47,7 | 56,5 | 0,944 | 77,5 |
| 1D-CNN | 10,7 | 39,6 | 53,4 | 0,955 | 89,0 |
| Fizik-bilgili hibrit | 11,0 | 45,0 | 53,7 | 0,954 | 87,4 |

## Tablo 9. Uyarlamalı örnekleme etkisi (zorlama testi, idealize veri)
| Aşama | Model | SF medyan hata [%] | SF %95 hata [%] | SF hatası >%10 [%] | FPF R² (log) |
|---|---|---|---|---|---|
| Başlangıç | MLP | 12,2 | 52,4 | 58,0 | 0,944 |
| Başlangıç | ResMLP | 10,4 | 40,7 | 51,5 | 0,956 |
| Başlangıç | 1D-CNN | 4,6 | 21,9 | 21,8 | 0,987 |
| Başlangıç | Fizik-bilgili hibrit | 4,1 | 19,0 | 17,8 | 0,993 |
| 1. tur (ince ayar) | Fizik-bilgili hibrit | 2,4 | 9,1 | 3,3 | 0,998 |
| 2. tur (ince ayar) | Fizik-bilgili hibrit | 2,4 | 8,8 | 3,0 | 0,998 |

Not: Bu tablo gizli değişkenlik eklenmeden önceki (idealize) veri setinde yapılan uyarlamalı örnekleme turlarını gösterir; eklenen örnekler nihai veri setine dahildir.

## Tablo 10. 1D-CNN alt grup başarımı (test)
| Gruplama | Değer | n | SF medyan hata [%] | SF R² | FPF R² | FI R² |
|---|---|---|---|---|---|---|
| Malzeme | AS4/3501-6 | 1104 | 8,6 | 0,971 | 0,972 | 0,943 |
| Malzeme | E-glass/epoxy | 1128 | 7,9 | 0,932 | 0,978 | 0,951 |
| Malzeme | IM7/8552 | 1312 | 9,9 | 0,966 | 0,965 | 0,909 |
| Malzeme | Kevlar49/epoxy | 1160 | 12,3 | 0,931 | 0,932 | 0,923 |
| Malzeme | T300/5208 | 1296 | 10,8 | 0,963 | 0,972 | 0,973 |
| Tabaka sayısı | 4 | 372 | 14,2 | 0,974 | 0,896 | 0,931 |
| Tabaka sayısı | 6 | 624 | 12,2 | 0,963 | 0,958 | 0,971 |
| Tabaka sayısı | 8 | 560 | 10,9 | 0,962 | 0,956 | 0,929 |
| Tabaka sayısı | 10 | 492 | 10,3 | 0,894 | 0,961 | 0,961 |
| Tabaka sayısı | 12 | 612 | 10,0 | 0,967 | 0,968 | 0,931 |
| Tabaka sayısı | 14 | 572 | 9,4 | 0,949 | 0,961 | 0,954 |
| Tabaka sayısı | 16 | 600 | 9,2 | 0,975 | 0,971 | 0,954 |
| Tabaka sayısı | 18 | 524 | 8,6 | 0,971 | 0,970 | 0,932 |
| Tabaka sayısı | 20 | 544 | 8,0 | 0,972 | 0,965 | 0,963 |
| Tabaka sayısı | 22 | 548 | 8,4 | 0,964 | 0,973 | 0,915 |
| Tabaka sayısı | 24 | 552 | 8,7 | 0,969 | 0,970 | 0,946 |
| Yük tipi | iki eksenli | 1186 | 10,0 | 0,954 | 0,972 | 0,919 |
| Yük tipi | birleşik | 1229 | 10,9 | 0,959 | 0,962 | 0,925 |
| Yük tipi | kayma | 1211 | 11,7 | 0,964 | 0,946 | 0,942 |
| Yük tipi | tek eksenli x | 1198 | 8,0 | 0,972 | 0,974 | 0,973 |
| Yük tipi | tek eksenli y | 1176 | 9,0 | 0,967 | 0,980 | 0,961 |

## Tablo 11. Hesaplama süresi
| Yöntem | Tasarım başına süre [ms] | Hızlanma (ilerlemeli CLT'ye göre) |
|---|---|---|
| CLT çözücü: FPF (5 kriter) + burkulma | 8,498 | 2,1× |
| CLT çözücü: FPF + ilerlemeli LPF | 17,926 | 1,0× |
| Vekil MLP (toplu, 10.000 tasarım) | 0,047 | 383,3× |
| Vekil MLP (tek tasarım) | 5,390 | 3,3× |
| Vekil ResMLP (toplu, 10.000 tasarım) | 0,117 | 153,1× |
| Vekil ResMLP (tek tasarım) | 7,205 | 2,5× |
| Vekil 1D-CNN (toplu, 10.000 tasarım) | 0,415 | 43,2× |
| Vekil 1D-CNN (tek tasarım) | 12,520 | 1,4× |
| Vekil Fizik-bilgili hibrit (toplu, 10.000 tasarım) | 0,165 | 108,6× |
| Vekil Fizik-bilgili hibrit (tek tasarım) | 15,346 | 1,2× |

## Tablo 12. NSGA-II optimizasyonu: vekil model ve CLT güdümlü
| Metrik | Vekil güdümlü (1D-CNN) | CLT güdümlü |
|---|---|---|
| Fonksiyon değerlendirmesi | 24.160 | – |
| Çalışma süresi [s] | 16,8 | 51,9 |
| Pareto çözüm sayısı | 160 | 160 |
| CLT ile doğrulanmış uygun çözüm | 129 / 160 | – |
| En hafif uygun tasarım [kg/m²] | 4,11 | 3,29 |

**Pareto çözümlerinde vekil–CLT ortalama mutlak bağıl hata [%]:** rijitlik 2,1, hasar yükü 7,7, hasar indeksi 14,1, emniyet katsayısı 7,7, yer değiştirme 19,1.

## Tablo 13. Doğrulama örnekleri (vekil model ve CLT)
| Durum | Malzeme | İstifleme | SF (CLT) | SF (vekil) | SF hata [%] | FPF (CLT) [N/mm] | FPF (vekil) [N/mm] | FPF hata [%] |
|---|---|---|---|---|---|---|---|---|
| Yarı-izotropik kaplama, tek eksenli çekme | IM7/8552 | [0/45/-45/90/0/45/-45/90]s | 0,569 | 0,540 | -5,0 | 512 | 486 | -5,0 |
| Çapraz katmanlı (0/90), iki eksenli yük | T300/5208 | [0/90/0/90/0/90]s | 0,439 | 0,433 | -1,4 | 207 | 204 | -1,4 |
| Burulma tüpü duvarı (±45), kayma | AS4/3501-6 | [45/-45/45/-45/45/-45]s | 0,129 | 0,137 | 6,0 | 395 | 390 | -1,3 |
| FS monokok yan paneli, birleşik yük | IM7/8552 | [0/0/45/-45/90/0/30/-30]s | 0,609 | 0,676 | 10,9 | 841 | 651 | -22,6 |
| E-camı kaporta, basma + kayma | E-glass/epoxy | [0/60/-60/90/60/-60]s | 0,043 | 0,044 | 2,3 | 326 | 285 | -12,5 |
| Kevlar darbe katmanı, çekme | Kevlar49/epoxy | [0/90/45/-45/0]s | 0,325 | 0,327 | 0,5 | 88 | 88 | 0,5 |
