"""Write the thesis tables (Turkish, decimal comma) from the CSV files in results/.

Usage:
    python scripts/make_thesis_tables.py [--config configs/thesis.yaml] [--out docs/tez_tablolari.md]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from laminate_surrogate.config import load_config, resolve  # noqa: E402

M = {"mlp": "MLP", "resmlp": "ResMLP", "cnn": "1D-CNN", "physics": "Fizik-bilgili hibrit",
     "linear_regression": "Doğrusal regresyon", "random_forest": "Rastgele orman",
     "gradient_boosting": "Gradyan artırma"}
ORDER = ["linear_regression", "random_forest", "gradient_boosting", "mlp", "resmlp", "cnn",
         "physics"]
DL = ("mlp", "resmlp", "cnn", "physics")
T = {"structural_sf": "Yapısal emniyet katsayısı (SF)", "safety_factor": "Malzeme SF (FPF)",
     "fpf_load": "FPF yükü [N/mm]", "lpf_load": "LPF yükü [N/mm]",
     "buckling_inv": "Ters burkulma yükü 1/N_cr [mm/N] (tüm örnekler)",
     "buckling_load": "Burkulma yükü N_cr [N/mm] (yalnız burkulan)",
     "fi_max": "Maks. hasar indeksi", "Ex": "Ex [MPa]", "Ey": "Ey [MPa]", "Gxy": "Gxy [MPa]",
     "A11": "A11 [N/mm]", "D11": "D11 [N·mm]", "max_displacement": "Maks. yer değiştirme [mm]",
     "max_abs_strain": "Maks. birim şekil değiştirme",
     "collapse_sf": "Göçme SF (burkulma-sonrası izinli)",
     "delam_inv": "Ters delaminasyon yükü 1/N_d [mm/N] (tüm örnekler)",
     "delamination_load": "Delaminasyon yükü N_d [N/mm] (oluşan örnekler)"}
TARGETS = ["structural_sf", "collapse_sf", "safety_factor", "fpf_load", "lpf_load",
           "buckling_inv", "buckling_load", "delam_inv", "fi_max", "Ex", "Gxy", "D11",
           "max_displacement", "max_abs_strain"]
MODES = {"buckling": "burkulma", "material": "malzeme hasarı", "delamination": "delaminasyon"}
LOADS = {"combined": "birleşik", "uniaxial_x": "tek eksenli x", "uniaxial_y": "tek eksenli y",
         "biaxial": "iki eksenli", "shear": "kayma", "random": "rastgele",
         "design": "tasarım (optimizasyon)"}
SOURCES = {"random_v1": "rastgele tasarım", "adaptive_opt_r1": "uyarlamalı, optimizasyon (1. tur)",
           "adaptive_opt_r2": "uyarlamalı, optimizasyon (2. tur)",
           "adaptive_coupled_r1": "uyarlamalı, kuplajlı (1. tur)",
           "adaptive_coupled_r2": "uyarlamalı, kuplajlı (2. tur)",
           "targeted_opt": "hedefli, optimizasyon popülasyonları",
           "targeted_random": "hedefli, tasarım uzayından rastgele"}
CASES = {"Quasi-isotropic skin, uniaxial tension": "Yarı-izotropik kaplama, tek eksenli çekme",
         "Cross-ply, biaxial load": "Çapraz katmanlı (0/90), iki eksenli yük",
         "Torsion tube wall (±45), shear": "Burulma tüpü duvarı (±45), kayma",
         "FS monocoque side panel, combined": "FS monokok yan paneli, birleşik yük",
         "E-glass fairing, compression + shear": "E-camı kaporta, basma + kayma",
         "Kevlar impact layer, tension": "Kevlar darbe katmanı, çekme",
         "Kevlar impact layer, tension (21 °C, 1 % moisture)":
             "Kevlar darbe katmanı, çekme (21 °C, %1 nem)"}


def f(x, d=3):
    try:
        if x is None or pd.isna(x):
            return "–"
    except TypeError:
        pass
    if x == float("inf"):
        return "∞"
    return f"{x:.{d}f}".replace(".", ",")


def thousands(n):
    return f"{int(n):,}".replace(",", ".")


def table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "|".join(["---"] * len(head)) + "|\n"
    return s + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows)


def stage_name(s):
    if s.startswith("round 0"):
        return "0. tur (yalnız rastgele veri)"
    if "fine-tuned" in s:
        return f"{s.split()[1]}. tur (ince ayar)"
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="docs/tez_tablolari.md")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    R = resolve(cfg["paths"]["results"])
    best = (R / "best_model.txt").read_text().strip()
    with open(resolve(cfg["paths"]["splits"])) as fh:
        n = {k: len(v) for k, v in json.load(fh).items()}
    n_stress = len(pd.read_csv(resolve(cfg["paths"]["stress_test"]), usecols=["group"]))

    md = ["# Tez Tabloları\n\n",
          "Tüm değerler `results/` klasöründeki CSV dosyalarından "
          "`scripts/make_thesis_tables.py` ile otomatik üretilmiştir. Ondalık ayırıcı virgüldür. "
          f"Test kümesi {thousands(n['test'])} örnektir (eğitimde görülmemiş istifleme dizileri), "
          f"zorlama testi {thousands(n_stress)} örnektir. Derin öğrenme modelleri 3 üyeli "
          "topluluk (ensemble) ortalamasıdır.\n"]

    # 1 dataset
    src = pd.read_csv(R / "dataset_source.csv")
    mat = pd.read_csv(R / "dataset_material.csv")
    lt = pd.read_csv(R / "dataset_load_type.csv")
    gm = pd.read_csv(R / "dataset_governing_mode.csv")
    cm = pd.read_csv(R / "dataset_critical_mode.csv")
    tot = mat["count"].sum()
    pct = lambda b: f"{thousands(b)} (%{f(100 * b / tot, 1)})"  # noqa: E731
    rows = [["Toplam örnek", thousands(tot)],
            ["Eğitim / doğrulama / test",
             f"{thousands(n['train'])} / {thousands(n['val'])} / {thousands(n['test'])}"],
            ["Zorlama testi (ayrı)", thousands(n_stress)]]
    rows += [[f"Kaynak: {SOURCES.get(a, a)}", pct(b)] for a, b in src.values]
    rows += [[f"Malzeme: {a}", pct(b)] for a, b in mat.values]
    rows += [[f"Yük tipi: {LOADS.get(a, a)}", pct(b)] for a, b in lt.values]
    rows += [[f"Belirleyici mod: {MODES.get(a, a)}", pct(b)] for a, b in gm.values]
    rows += [[f"Kritik hasar modu: {'matris' if a == 'matrix' else 'lif'}", pct(b)]
             for a, b in cm.values]
    md += ["\n## Tablo 1. Veri seti özeti\n\n", table(["Özellik", "Değer"], rows)]

    # 2 R2 physical
    tm = pd.read_csv(R / "test_metrics.csv")
    r2 = tm.pivot(index="target", columns="model", values="R2")
    r2t = tm.pivot(index="target", columns="model", values="R2_transformed")
    tg = [t for t in TARGETS if t in r2.index]
    nb = int(tm[(tm.target == "buckling_load")]["n"].iloc[0]) if "n" in tm else None
    md += ["\n## Tablo 2. Test kümesi R² (fiziksel birimlerde)\n\n",
           table(["Çıktı"] + [M[m] for m in ORDER],
                 [[T[t]] + [f(r2.loc[t, m]) for m in ORDER] for t in tg]),
           "\nNot: Burkulma, ters burkulma yükü 1/N_cr ≥ 0 olarak öğrenilir; çekme gibi plağı "
           "burkutamayan yüklerde 1/N_cr = 0'dır (yapay tavan değeri yoktur). N_cr satırı yalnız "
           f"gerçekte burkulabilen {thousands(nb) if nb else ''} test örneği üzerinden hesaplanır.\n"]
    gov = "buckling_load_governing" in r2.index
    md += ["\n## Tablo 3. Burkulma: ters yük, burkulan örnekler ve burkulmanın belirleyici olduğu örnekler\n\n",
           table(["Model", "R² 1/N_cr (tüm örnekler)", "R² N_cr (burkulan)",
                  "R² log N_cr (burkulan)", "Medyan bağıl hata N_cr [%]",
                  "R² N_cr (burkulma belirleyici)"],
                 [[M[m], f(r2.loc["buckling_inv", m]), f(r2.loc["buckling_load", m]),
                   f(r2t.loc["buckling_load", m]),
                   f(100 * tm[(tm.model == m) & (tm.target == "buckling_load")]
                     ["median_rel_err"].iloc[0], 1),
                   f(r2.loc["buckling_load_governing", m]) if gov else "–"] for m in ORDER]),
           "\nNot: N_cr çok geniş bir aralığa yayılır (birkaç N/mm'den 10⁵ N/mm'nin üzerine). "
           "Tüm burkulan örneklerde fiziksel ölçekteki R², tasarımı etkilemeyen çok büyük N_cr "
           "değerlerindeki mutlak hatalarca belirlenir ve negatif çıkabilir. Tasarım açısından "
           "anlamlı olanlar log ölçekteki R², bağıl hata ve yapısal emniyet katsayısını "
           "burkulmanın belirlediği örneklerdeki R²'dir.\n"]

    # 4 error metrics
    rows = []
    for m in ORDER:
        for t in ("structural_sf", "fpf_load"):
            r = tm[(tm.model == m) & (tm.target == t)].iloc[0]
            d = 3 if t == "structural_sf" else 1
            rows.append([M[m], T[t], f(r.R2), f(r.MAE, d), f(r.RMSE, d),
                         f(100 * r.median_rel_err, 1), f(100 * r.p95_rel_err, 1)])
    md += ["\n## Tablo 4. Ana çıktılar için hata metrikleri (test)\n\n",
           table(["Model", "Çıktı", "R²", "MAE", "RMSE", "Medyan bağıl hata [%]",
                  "%95 bağıl hata [%]"], rows)]

    # 5 median rel err
    me = 100 * tm.pivot(index="target", columns="model", values="median_rel_err")
    tg5 = [t for t in tg if t != "buckling_inv"]
    md += ["\n## Tablo 5. Medyan bağıl hata [%] (test)\n\n",
           table(["Çıktı"] + [M[m] for m in ORDER],
                 [[T[t]] + [f(me.loc[t, m], 1) for m in ORDER] for t in tg5])]

    # 6 ply level / critical ply
    ms = pd.read_csv(R / "model_summary.csv").set_index("model")
    rows = [[M[m], f(ms.loc[m, "s1_R2"]), f(ms.loc[m, "s1_MAE_MPa"], 1), f(ms.loc[m, "s2_R2"]),
             f(ms.loc[m, "t12_R2"]), f(100 * ms.loc[m, "critical_orientation_accuracy"], 1),
             f(100 * ms.loc[m, "critical_ply_accuracy"], 1),
             f(100 * ms.loc[m, "critical_ply_acc_tol5"], 1)] for m in DL]
    md += ["\n## Tablo 6. Tabaka düzeyi gerilmeler ve kritik tabaka tahmini (test)\n\n",
           table(["Model", "σ1 R²", "σ1 MAE [MPa]", "σ2 R²", "τ12 R²", "Kritik oryantasyon [%]",
                  "Kritik tabaka (tam) [%]", "Kritik tabaka (%5 tolerans) [%]"], rows),
           "\nNot: Gizli üretim değişkenliği (numune saçılımı) nedeniyle tam kritik tabaka indeksi "
           "nominal girdilerden belirlenemez; açı bazında (oryantasyon) doğruluk asıl metriktir.\n"]

    # 7 ensemble vs single
    rows = []
    for m in DL:
        for k, lab in ((f"{m} (single)", "Tek model"), (m, "3'lü topluluk")):
            r = ms.loc[k]
            rows.append([M[m], lab, thousands(r.n_params), f(r.train_time_s / 60, 1),
                         f(r.s1_R2), f(100 * r.critical_orientation_accuracy, 1)])
    md += ["\n## Tablo 7. Tek model ve topluluk karşılaştırması\n\n",
           table(["Model", "Tür", "Parametre sayısı (üye başına)", "Eğitim süresi [dk]", "σ1 R²",
                  "Kritik oryantasyon [%]"], rows),
           "\nNot: Topluluk için eğitim süresi üyelerin sürelerinin toplamıdır (CPU süresi); "
           "üyeler paralel eğitilmiştir. Süre, ana eğitim ile kürlenme-çatlaklı satırlar "
           "çıkarıldıktan sonraki ince ayarı (en çok 20 epoch) kapsar; hedefli örnekleme "
           "ince ayarının (30 epoch) süresi ayrıca kaydedilmediği için dâhil değildir "
           "(tüm hedefli örnekleme turu, etiketleme dâhil 43 dk sürmüştür).\n"]

    # 8 consistency
    pc = pd.read_csv(R / "physics_consistency_metrics.csv").set_index("model")
    names = {"ground truth (specimen CLT)": "Referans (numune CLT)", **M}
    rows = []
    for k in ["ground truth (specimen CLT)"] + ORDER:
        r = pc.loc[k]
        rows.append([names[k], f(r.equilibrium_error_pct, 2), f(r.z_symmetry_error_MPa, 2),
                     f(r.lpf_lt_fpf_rate, 2), f(r.voigt_violation_rate, 2),
                     f(r.fi_sf_inconsistency_rate, 2), f(r.get("residual_force_MPa"), 4),
                     f(r.sf_fpf_inconsistency_pct, 4), f(r.load_scaling_drift_pct, 2)])
    md += ["\n## Tablo 8. Fiziksel tutarlılık metrikleri (test)\n\n",
           table(["Model", "Denge hatası [%]", "z-simetri hatası [MPa]", "LPF < FPF [%]",
                  "Voigt sınırı ihlali [%]", "FI–SF çelişkisi [%]",
                  "Artık gerilme net kuvveti [MPa]", "SF–FPF tutarsızlığı [%]",
                  "Yük ölçekleme sapması [%]"], rows),
           "\nTanımlar: *FI–SF çelişkisi*: modelin aynı örnekte hem “hasar var” (SF < 1) hem "
           "“hasar yok” (fi_max < 1) dediği ya da tersini söylediği örneklerin oranı. *Artık "
           "gerilme net kuvveti*: öğrenilen kürlenme artık gerilmelerinin kalınlık boyunca "
           "toplamı ‖Σ σ_res,k t_k‖ / h; kendi içinde dengeli bir alan için 0'dır. *Denge hatası*: "
           "‖Σ σ_k t_k − N‖ / ‖N‖ (nominal kalınlıklarla).\n\n"
           "Not: Klasik modeller tabaka gerilmesi üretmediği için denge, z-simetri ve artık "
           "gerilme metrikleri tanımsızdır (–). Referanstaki küçük denge hatası, gizli numune "
           "değişkenliğinden (nominal ile gerçek kalınlık farkı) kaynaklanır. Hibrit modelde "
           "denge hatası sıfır değildir; mekanik gerilmeler öğrenilen esneklik matrisinden "
           "kapalı formda hesaplanır, ancak bu matris verinin (gizli değişkenlikli) "
           "rijitliğine yaklaşık olarak uyar.\n"]

    # 9 stress test
    st = pd.read_csv(R / "stress_test_metrics.csv").set_index("model")
    rows = [[M[m], f(st.loc[m, "SF_median_err_pct"], 1), f(st.loc[m, "SF_p95_err_pct"], 1),
             f(st.loc[m, "SF_frac_err_gt10_pct"], 1),
             f(st.loc[m].get("structural_SF_median_err_pct"), 1),
             f(st.loc[m, "fpf_load_R2_log"]), f(st.loc[m, "critical_orientation_pct"], 1)]
            for m in ORDER]
    md += [f"\n## Tablo 9. Zorlama testi (dağılım dışı tasarımlar, n = {thousands(n_stress)})\n\n",
           table(["Model", "SF medyan hata [%]", "SF %95 hata [%]", "SF hatası >%10 olan [%]",
                  "Yapısal SF medyan hata [%]", "FPF R² (log)", "Kritik oryantasyon [%]"], rows)]

    # 10 adaptive sampling
    ad = pd.read_csv(R / "adaptive" / "adaptive_log.csv")
    rows = [[stage_name(r.stage), "zorlama testi" if r.set == "stress_test" else "test",
             thousands(r.n_train_rows), f(r.SF_median_err_pct, 1),
             f(r.structural_SF_median_err_pct, 1), f(r.SF_p95_err_pct, 1),
             f(r.SF_frac_err_gt10_pct, 1), f(r.fpf_load_R2_log)] for r in ad.itertuples()]
    md += ["\n## Tablo 10. Uyarlamalı örnekleme (fizik-bilgili hibrit, 3'lü topluluk)\n\n",
           table(["Aşama", "Küme", "Eğitim örneği", "SF medyan hata [%]",
                  "Yapısal SF medyan hata [%]", "SF %95 hata [%]", "SF hatası >%10 [%]",
                  "FPF R² (log)"], rows),
           "\nNot: Zayıf noktalar, nihai modellerle aynı yer gerçeğiyle (Hashin, kürlenme artık "
           "gerilmeleri, burkulma, gizli üretim değişkenliği) eğitilen model kullanılarak "
           "aranmış ve aday tasarımlar aynı çözücüyle etiketlenmiştir. Test ve zorlama testi "
           "tasarımları adaylardan çıkarılmıştır. Bu tablo, kürlenme sırasında çatlayan "
           "satırlar (%1,5) veriden çıkarılmadan önceki v5 koşusuna aittir; eğilimi "
           "göstermek içindir, sayılar nihai modellerinkiyle doğrudan karşılaştırılmamalıdır.\n"]

    # 11 generalisation
    gb = pd.read_csv(R / f"generalisation_breakdown_{best}.csv")
    by = {"material": "Malzeme", "n_plies": "Tabaka sayısı", "load_type": "Yük tipi"}
    rows = [[by.get(r.by, r.by), LOADS.get(r.value, r.value) if r.by == "load_type" else r.value,
             thousands(r.n), f(100 * r.structural_sf_median_rel_err, 1), f(r.structural_sf_R2),
             f(r.fpf_load_R2), f(r.fi_max_R2)] for r in gb.itertuples()]
    md += [f"\n## Tablo 11. {M[best]} alt grup başarımı (test)\n\n",
           table(["Gruplama", "Değer", "n", "Yapısal SF medyan hata [%]", "Yapısal SF R²",
                  "FPF R²", "FI R²"], rows)]

    # 12 speed
    sp = pd.read_csv(R / "speed_benchmark.csv")
    tr = {"CLT: FPF (5 criteria) + buckling": "CLT çözücü: FPF (5 kriter) + burkulma",
          "CLT: FPF + progressive LPF": "CLT çözücü: FPF + ilerlemeli LPF"}
    rows = []
    for r in sp.itertuples():
        lab = tr.get(r.method)
        if lab is None:
            m = r.method.split(" ")[1]
            lab = (f"Vekil {M[m]} "
                   f"({'toplu, 10.000 tasarım' if 'batch' in r.method else 'tek tasarım'})")
        rows.append([lab, f(r.us_per_design / 1000, 3), f(r.speedup_vs_CLT_progressive, 1) + "×"])
    md += ["\n## Tablo 12. Hesaplama süresi\n\n",
           table(["Yöntem", "Tasarım başına süre [ms]", "Hızlanma (ilerlemeli CLT'ye göre)"],
                 rows)]

    # 13 optimisation
    o = json.load(open(R / "optimization" / "optimization_summary.json"))
    e = o["mean_abs_rel_err_pct"]
    rows = [["Fonksiyon değerlendirmesi", thousands(o["n_evaluations"]), "–"],
            ["Çalışma süresi [s]", f(o["runtime_s"], 1), f(o["clt_driven_runtime_s"], 1)],
            ["Pareto çözüm sayısı", o["n_pareto"], o["clt_driven_n_pareto"]],
            ["CLT ile doğrulanmış uygun çözüm", f"{o['n_feasible_after_clt']} / {o['n_pareto']}",
             "–"],
            ["En hafif uygun tasarım [kg/m²]", f(o["lightest_feasible_surrogate_run_kg_m2"], 2),
             f(o["lightest_feasible_clt_run_kg_m2"], 2)]]
    md += [f"\n## Tablo 13. NSGA-II optimizasyonu: vekil model ({M[best]}) ve CLT güdümlü\n\n",
           table(["Metrik", f"Vekil güdümlü ({M[best]})", "CLT güdümlü"], rows),
           "\n**Pareto çözümlerinde vekil–CLT ortalama mutlak bağıl hata [%]:** "
           f"rijitlik {f(e['stiffness_rel_err'], 1)}, hasar yükü {f(e['failure_load_rel_err'], 1)}, "
           f"hasar indeksi {f(e['failure_index_rel_err'], 1)}, emniyet katsayısı "
           f"{f(e['safety_factor_rel_err'], 1)}, yer değiştirme {f(e['displacement_rel_err'], 1)}.\n"]

    # 14 example cases
    ex = pd.read_csv(R / "example_cases.csv")
    rows = [[CASES.get(r["case"], r["case"]), r["material"], r["stacking"],
             f(r["structural SF CLT"]), f(r["structural SF surrogate"]),
             f(r["structural SF err %"], 1), f(r["FPF load CLT"], 0),
             f(r["FPF load surrogate"], 0), f(r["FPF load err %"], 1)]
            for _, r in ex.iterrows()]
    md += ["\n## Tablo 14. Doğrulama örnekleri (vekil model ve CLT)\n\n",
           table(["Durum", "Malzeme", "İstifleme", "Yapısal SF (CLT)", "Yapısal SF (vekil)",
                  "SF hata [%]", "FPF (CLT) [N/mm]", "FPF (vekil) [N/mm]", "FPF hata [%]"], rows)]

    # 15 delamination
    if "delam_inv" in r2.index:
        dg = "delamination_load_governing" in r2.index
        rows = [[M[m], f(r2.loc["delam_inv", m]),
                 f(r2t.loc["delamination_load", m]) if "delamination_load" in r2t.index else "–",
                 f(100 * tm[(tm.model == m) & (tm.target == "delamination_load")]
                   ["median_rel_err"].iloc[0], 1)
                 if ((tm.model == m) & (tm.target == "delamination_load")).any() else "–",
                 f(r2.loc["delamination_load_governing", m]) if dg else "–",
                 f(r2.loc["collapse_sf", m]) if "collapse_sf" in r2.index else "–"]
                for m in ORDER]
        md += ["\n## Tablo 15. Serbest kenar delaminasyonu ve burkulma-sonrası göçme (test)\n\n",
               table(["Model", "R² 1/N_d (tüm örnekler)", "R² log N_d (oluşan)",
                      "Medyan bağıl hata N_d [%]", "R² N_d (delaminasyon belirleyici)",
                      "R² göçme SF"], rows),
               "\nN_d: serbest kenar delaminasyon başlangıç yükü (Kim-Soni ortalama gerilme, "
               "kuadratik kriter). Göçme SF: burkulma-sonrası taşıma kapasitesi (etkin genişlik) "
               "ile delaminasyonun küçüğü.\n"]
    # 16 experiments
    ev = R / "experimental_validation.csv"
    if ev.exists():
        e = pd.read_csv(ev)
        QTY = {"delamination onset strain": "Delaminasyon başlangıç birim şekil değiştirmesi",
               "final failure Nxy [N/mm]": "Son hasar Nxy [N/mm]",
               "buckling load |Nx| [N/mm]": "Burkulma yükü |Nx| [N/mm]",
               "collapse load |Nx| [N/mm]": "Göçme yükü |Nx| [N/mm]"}
        ROLE = {"calibration": "kalibrasyon", "validation": "doğrulama",
                "validation (exp. read from figure)": "doğrulama (deney değeri grafikten)"}
        dig = lambda v: f(v, 4) if abs(v) < 1 else f(v, 1)  # noqa: E731
        rows = [[r["case"], QTY.get(r["quantity"], r["quantity"]), dig(r["experiment"]),
                 dig(r["solver"]), f(r["solver_err_pct"], 1),
                 dig(r["surrogate"]) if "surrogate" in e and pd.notna(r.get("surrogate")) else "–",
                 f(r["surrogate_err_pct"], 1)
                 if "surrogate_err_pct" in e and pd.notna(r.get("surrogate_err_pct")) else "–",
                 ROLE.get(r["role"], r["role"])] for _, r in e.iterrows()]
        md += ["\n## Tablo 16. Yayımlanmış deneylerle karşılaştırma\n\n",
               table(["Deney", "Büyüklük", "Deney", "Çözücü", "Hata [%]", "Vekil model",
                      "Hata [%]", "Rol"], rows),
               "\nKaynaklar: O'Brien, NASA TM-84592 (1983); Sleight, Knight & Wang, "
               "AIAA-97-1187 (Shahid ray-kesme deneyi; Starnes & Rouse C4 paneli). "
               "Ayrıntılar `data/experimental/benchmarks.json` dosyasındadır. C4 panelinin "
               "boyutu eğitim verisinin dışında olduğundan vekil model için değerlendirilmemiştir.\n"]

    # 17 targeted sampling vs. control
    ts = R / "optimization" / "targeted_sampling_study.csv"
    if ts.exists():
        t = pd.read_csv(ts)
        NAME = {"before targeted sampling": "hedefli örneklemeden önce",
                "control: same extra training, no targeted rows":
                    "kontrol: aynı ek eğitim, hedefli veri yok",
                "after targeted sampling": "hedefli örneklemeden sonra",
                "solver-driven NSGA-II (reference)": "çözücü güdümlü NSGA-II (referans)"}
        rows = [[NAME.get(r["surrogate"], r["surrogate"]), f(r["test_structural_sf_r2"]),
                 f(r["test_structural_sf_median_err_pct"], 1),
                 f(r["stress_test_sf_p95_err_pct"], 1),
                 "–" if pd.isna(r["pareto_clt_feasible"]) else
                 f"{int(r['pareto_clt_feasible'])} / {int(r['surrogate_pareto'])}",
                 "–" if pd.isna(r["population_clt_feasible"]) else
                 f"{int(r['population_clt_feasible'])} / 160",
                 f(r["lightest_verified_kg_m2"], 3)] for _, r in t.iterrows()]
        md += ["\n## Tablo 17. Optimizasyon problemine hedefli örnekleme ve kontrol deneyi\n\n",
               table(["Vekil model", "Test R² yapısal SF", "Test medyan hata [%]",
                      "Stres testi SF p95 hata [%]", "CLT-uygun Pareto", "CLT-uygun son popülasyon",
                      "En hafif doğrulanmış tasarım [kg/m²]"], rows),
               "\nIM7/8552, N = (600, 200, 100) N/mm, yapısal SF ≥ 1,5. Kontrol: aynı başlangıç "
               "modeli aynı epoch sayısıyla hedefli satırlar olmadan ince ayarlanmıştır. Test "
               "doğruluğu aynıdır; optimizasyondaki kazanç hedefli veriden gelir.\n"]

    out = resolve(args.out)
    out.write_text("".join(md), encoding="utf-8")
    print(f"{out}: {sum(s.count('## Tablo') for s in md)} tables")


if __name__ == "__main__":
    main()
