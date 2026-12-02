"""Build the Big Data report (French): figures from reports/ and data/analytics/, then HTML -> PDF.

    python report/build_report.py --author "Prénom Nom"     (needs pandas, pyarrow, matplotlib)
"""
import argparse
import html
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP, A, FIG = ROOT / "reports", ROOT / "data" / "analytics", ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"]
DOW = ["Dim", "Lun", "Mar", "Mer", "Jeu", "Ven", "Sam"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY = "#2f62ae", "#e09a3b", "#9aa6b8"


def f(x, d=1):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def n(x):
    return f"{int(x):,}".replace(",", " ")


def pct(x, d=1):
    return f"{100 * x:.{d}f} %".replace(".", ",")


def tbl(head, rows, cap, num=(), best=None):
    h = "".join(f"<th class='n'>{c}</th>" if i in num else f"<th>{c}</th>" for i, c in enumerate(head))
    b = "".join(f"<tr{' class=best' if k == best else ''}>" + "".join(f"<td class='n'>{v}</td>" if i in num else f"<td>{v}</td>"
                for i, v in enumerate(r)) + "</tr>" for k, r in enumerate(rows))
    return f"<table><tr>{h}</tr>{b}</table><div class='caption'>{cap}</div>"


def fig(name, cap, w=100):
    return f"<figure><img src='figures/{name}' style='width:{w}%'><div class='caption'>{cap}</div></figure>"


def figures(q, ml, bench):
    d = pd.read_parquet(A / "daily_kpis").assign(pickup_date=lambda x: pd.to_datetime(x.pickup_date)).sort_values("pickup_date")
    fig_, ax = plt.subplots(1, 2, figsize=(11, 3.2))
    ax[0].plot(d.pickup_date, d.trips / 1000, color=BLUE, lw=1)
    ax[0].plot(d.pickup_date, (d.trips / 1000).rolling(7, center=True).mean(), color=ORANGE, lw=2, label="moyenne sur 7 jours")
    ax[0].set(title="Courses par jour (milliers)", ylabel="milliers")
    ax[0].legend(frameon=False)
    ax[1].plot(d.pickup_date, d.avg_speed_mph, color=BLUE, lw=1)
    ax[1].set(title="Vitesse moyenne quotidienne (mph)")
    fig_.tight_layout()
    fig_.savefig(FIG / "daily.png", dpi=170)
    plt.close(fig_)

    h = pd.read_parquet(A / "hourly_demand")
    fig_, ax = plt.subplots(1, 2, figsize=(11, 3.0))
    for a, col, title, cmap in [(ax[0], "trips", "Courses (total sur 6 mois)", "Blues"), (ax[1], "avg_speed_mph", "Vitesse moyenne (mph)", "RdYlGn")]:
        m = h.pivot(index="pickup_dow", columns="pickup_hour", values=col).sort_index()
        im = a.imshow(m.values, aspect="auto", cmap=cmap)
        a.set_yticks(range(7), DOW)
        a.set_xticks(range(0, 24, 3), range(0, 24, 3))
        a.set(title=title, xlabel="Heure de prise en charge")
        plt.colorbar(im, ax=a, fraction=0.03)
    fig_.tight_layout()
    fig_.savefig(FIG / "hourly.png", dpi=170)
    plt.close(fig_)

    rv = pd.Series(q["rule_violations"]).sort_values()
    fig_, ax = plt.subplots(figsize=(7, 2.8))
    ax.barh(rv.index, rv.values / 1000, color=BLUE)
    for i, v in enumerate(rv.values):
        ax.text(v / 1000, i, f" {v:,}".replace(",", " "), va="center", fontsize=8)
    ax.set(title="Lignes signalées par règle de qualité (milliers ; une ligne peut violer plusieurs règles)", xlabel="milliers")
    fig_.tight_layout()
    fig_.savefig(FIG / "quality.png", dpi=170)
    plt.close(fig_)

    res = {k: v["test"] for k, v in ml["results"].items()}
    names = list(res)
    fig_, ax = plt.subplots(1, 2, figsize=(11, 3.0))
    colors = [GREY, GREY, BLUE, "#c0504d"]
    ax[0].barh(names, [res[k]["mae"] for k in names], color=colors)
    for i, k in enumerate(names):
        ax[0].text(res[k]["mae"], i, f" {res[k]['mae']:.2f}", va="center", fontsize=8)
    ax[0].set(title="Erreur absolue moyenne sur juin (minutes)")
    ax[0].invert_yaxis()
    imp = pd.Series(ml["feature_importances"]).sort_values()
    lab = {"pu_idx": "zone de départ", "do_idx": "zone d'arrivée", "trip_distance": "distance prévue", "pickup_hour": "heure",
           "pickup_dow": "jour de la semaine", "is_weekend_i": "week-end", "is_airport_i": "aéroport", "passenger_count_f": "passagers"}
    ax[1].barh([lab[i] for i in imp.index], imp.values, color=BLUE)
    ax[1].set(title="Importance des variables (gradient boosting)")
    fig_.tight_layout()
    fig_.savefig(FIG / "ml.png", dpi=170)
    plt.close(fig_)

    s = pd.read_csv(REP / "phase4_benchmark.csv")
    med = s.groupby(["rows", "engine"])[["read_s", "process_s", "total_s"]].median().reset_index()
    fig_, ax = plt.subplots(1, 3, figsize=(11, 2.9))
    for a, col, title in zip(ax, ["read_s", "process_s", "total_s"], ["Lecture", "Traitement", "Total"]):
        for eng, c in [("pandas", ORANGE), ("spark", BLUE)]:
            m = med[med.engine == eng]
            a.plot(m.rows / 1e6, m[col], "o-", color=c, label=eng.capitalize())
        a.set(title=f"{title} (s, médiane de 3)", xlabel="millions de lignes")
    ax[0].legend(frameon=False)
    fig_.tight_layout()
    fig_.savefig(FIG / "benchmark.png", dpi=170)
    plt.close(fig_)
    return med


ARCH = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 150" width="660" font-family="Segoe UI, Arial" font-size="11">
<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#5a6475"/></marker></defs>
<style>.b{fill:#e4ecf8;stroke:#2f62ae}.g{fill:#f3f5f9;stroke:#9aa6b8}.t{text-anchor:middle;fill:#1c2433}.s{text-anchor:middle;fill:#5a6475;font-size:9.5px}.l{stroke:#5a6475;stroke-width:1.2;fill:none;marker-end:url(#a)}</style>
<rect x="5" y="40" width="110" height="64" rx="6" class="g"/><text x="60" y="62" class="t">Données brutes</text><text x="60" y="77" class="s">6 Parquet TLC</text><text x="60" y="90" class="s">+ zones (CSV)</text>
<rect x="140" y="40" width="120" height="64" rx="6" class="b"/><text x="200" y="58" class="t">1. Ingestion</text><text x="200" y="73" class="s">contrat de schéma</text><text x="200" y="85" class="s">8 règles de qualité</text><text x="200" y="97" class="s">Parquet partitionné</text>
<rect x="285" y="40" width="120" height="64" rx="6" class="b"/><text x="345" y="58" class="t">2. ETL</text><text x="345" y="73" class="s">jointures broadcast</text><text x="345" y="85" class="s">7 tables analytiques</text><text x="345" y="97" class="s">contrôle Spark SQL</text>
<rect x="430" y="5" width="130" height="58" rx="6" class="b"/><text x="495" y="25" class="t">3. MLlib</text><text x="495" y="40" class="s">durée de course,</text><text x="495" y="52" class="s">audit des fuites</text>
<rect x="430" y="82" width="130" height="58" rx="6" class="b"/><text x="495" y="102" class="t">4. Benchmark</text><text x="495" y="117" class="s">Spark contre Pandas</text><text x="495" y="129" class="s">1 à 19,5 M lignes</text>
<rect x="590" y="40" width="125" height="64" rx="6" class="g"/><text x="652" y="62" class="t">Tableau de bord</text><text x="652" y="77" class="s">Streamlit + rapports</text><text x="652" y="90" class="s">JSON par phase</text>
<path d="M115 72H138" class="l"/><path d="M260 72H283" class="l"/><path d="M405 65C418 65 418 34 428 34" class="l"/><path d="M405 80C418 80 418 111 428 111" class="l"/>
<path d="M560 34C575 34 575 60 588 60" class="l"/><path d="M560 111C575 111 575 86 588 86" class="l"/><path d="M405 72H588" class="l" stroke-dasharray="3 3"/>
<text x="360" y="148" class="s">Tout le traitement Spark tourne dans un conteneur Linux (Docker) : Python 3.12, OpenJDK 17, PySpark 4.0.1</text></svg>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", default="[Nom de l'étudiant]")
    ap.add_argument("--repo", default="")
    a = ap.parse_args()
    q = json.loads((REP / "phase1_quality.json").read_text(encoding="utf-8"))
    e = json.loads((REP / "phase2_etl.json").read_text(encoding="utf-8"))
    ml = json.loads((REP / "phase3_ml.json").read_text(encoding="utf-8"))
    bench = json.loads((REP / "phase4_benchmark.json").read_text(encoding="utf-8"))
    med = figures(q, ml, bench)
    d = date.today()

    contract_rows = [[c["file"], n(c["rows"]), "conforme" if c["contract_ok"] else "NON conforme"] for c in q["contract"]]
    rules_desc = {
        "pickup_outside_file_month": "prise en charge hors du mois du fichier",
        "non_positive_duration": "dépose avant ou au même instant que la prise en charge",
        "duration_over_6h": "course de plus de 6 heures (compteur oublié)",
        "bad_distance": "distance nulle, négative ou supérieure à 100 miles",
        "bad_fare": "tarif ≤ 0 (remboursement, annulation) ou > 1 000 $",
        "negative_total": "montant total négatif",
        "implausible_speed": "vitesse moyenne supérieure à 80 mph",
        "unknown_zone": "zone 264/265 (inconnue ou hors de New York)",
    }
    rule_rows = [[k, rules_desc[k], n(v), pct(v / q["rows_raw"], 2)] for k, v in q["rule_violations"].items()]
    pm_rows = [[m, n(v["rows"]), n(v["valid"]), pct(v["valid"] / v["rows"])] for m, v in sorted(q["per_month"].items())]
    tab_rows = [[k, n(v["rows_written"]), "oui" if v["match"] else "NON", f"{v['max_abs_diff']:.1e}", f(e['timings_s'][k], 1) + " s"]
                for k, v in e["tables"].items()]
    res = ml["results"]
    ml_rows = [[k, f(v["val"]["mae"], 2), f(v["test"]["mae"], 2), f(v["test"]["rmse"], 2), f(v["test"]["r2"], 3)] for k, v in res.items()]
    best_key = next(k for k in res if k.startswith("Gradient"))
    base_key = next(k for k in res if k.startswith("Médiane"))
    leak_key = next(k for k in res if k.startswith("Avec fuite"))
    gain = 1 - res[best_key]["test"]["mae"] / res[base_key]["test"]["mae"]
    grid_rows = [[g["maxDepth"], g["maxIter"], f(g["val_mae"], 3), f(g["val_rmse"], 3), f(g["val_r2"], 3)] for g in ml["gbt_grid"]]
    b_rows = [[n(r["rows"]), r["engine"].capitalize(), f(r["read_s"], 2), f(r["process_s"], 2), f(r["total_s"], 2)] for r in bench["summary_median_s"]]
    full = med[med.rows == med.rows.max()].set_index("engine")
    small = med[med.rows == med.rows.min()].set_index("engine")

    zones = pd.read_parquet(A / "zone_pickups").sort_values("revenue", ascending=False).head(5)
    zone_rows = [[z.pu_zone, z.pu_borough, n(z.trips), f(z.revenue / 1e6, 1) + " M$", f(z.avg_tip_pct, 1) + " %"] for z in zones.itertuples()]
    flows = pd.read_parquet(A / "borough_flows")
    mm = flows[(flows.pu_borough == "Manhattan") & (flows.do_borough == "Manhattan")].trips.iloc[0]
    tips = pd.read_parquet(A / "payment_tips")
    cc = tips[tips.payment_name == "Credit card"]
    tip_avg = (cc.avg_tip_pct * cc.trips).sum() / cc.trips.sum()
    pay = tips.groupby("payment_name").trips.sum()
    hd = pd.read_parquet(A / "hourly_demand")
    sp = hd.groupby("pickup_hour").avg_speed_mph.mean()
    daily = pd.read_parquet(A / "daily_kpis")
    vp = q["valid_profile"]

    body = f"""
<section class="cover"><div class="kicker">Master DSSD · Big Data</div>
<h1>TaxiFlow : pipeline Spark d'ETL, d'analyse et d'apprentissage sur 20 millions de courses de taxi new-yorkaises</h1>
<div class="sub">Ingestion et qualité, ETL et tables analytiques contrôlées par SQL, MLlib avec audit des fuites, comparaison Spark/Pandas</div>
<table><tr><td>Étudiant</td><td>{html.escape(a.author)}</td></tr><tr><td>Établissement</td><td>ESEN, Université de la Manouba</td></tr>
<tr><td>Date</td><td>{d.day} {MOIS[d.month - 1]} {d.year}</td></tr>{f"<tr><td>Dépôt</td><td>{html.escape(a.repo)}</td></tr>" if a.repo else ""}</table></section>

<h2>1. Objectif et données</h2>
<p>Le projet reprend la démarche d'un pipeline Big Data de référence (ingestion contrôlée, ETL avec Apache Spark, tables analytiques vérifiées, apprentissage avec MLlib, mesure des performances) et l'applique à un autre jeu de données, plus volumineux : les <b>enregistrements officiels des courses de taxis jaunes de New York</b> publiés par la Taxi &amp; Limousine Commission (TLC), de janvier à juin 2024. Chaque course y est décrite par 19 colonnes : horodatages de prise en charge et de dépose, zones de départ et d'arrivée (263 zones), distance, nombre de passagers, mode de paiement et détail du prix (tarif, suppléments, pourboire, péages).</p>
<div class="kpis"><div class="kpi"><b>{n(q['rows_raw'])}</b><span>courses brutes (6 fichiers Parquet)</span></div>
<div class="kpi"><b>{n(q['rows_clean'])}</b><span>courses valides après contrôle qualité</span></div>
<div class="kpi"><b>{f(daily.revenue.sum() / 1e6, 0)} M$</b><span>chiffre d'affaires analysé</span></div>
<div class="kpi"><b>{len(e['tables'])}</b><span>tables analytiques contrôlées par SQL</span></div></div>
<figure>{ARCH}<div class="caption">Figure 1. Architecture du pipeline. Chaque phase écrit ses résultats en Parquet et un rapport JSON.</div></figure>
<h3>Choix techniques</h3>
<ul><li><b>Apache Spark 4.0.1</b> (PySpark) en mode local sur 12 cœurs : DataFrames, Spark SQL, fonctions de fenêtre et MLlib.</li>
<li><b>Parquet</b> à tous les étages : format en colonnes, compressé, qui permet de ne lire que les colonnes utiles.</li>
<li><b>Docker.</b> Sous Windows, Spark exige des binaires Hadoop natifs (<code>winutils.exe</code>, <code>hadoop.dll</code>) diffusés uniquement par des tiers, et son lanceur échoue sur les chemins contenant un espace. Le pipeline tourne donc dans un conteneur Linux (Python 3.12, OpenJDK 17, PySpark 4.0.1) qui monte le dossier du projet : l'environnement est reproductible sur n'importe quelle machine.</li></ul>

<h2>2. Phase 1 : ingestion et qualité des données</h2>
<h3>2.1 Contrat de schéma</h3>
<p>Avant toute lecture, le schéma de chaque fichier (noms, ordre et types des 19 colonnes) est comparé à un contrat fixe. Un fichier dont le format a changé est refusé au lieu d'être chargé silencieusement avec des colonnes décalées ou mal typées.</p>
{tbl(["Fichier", "Lignes", "Contrat"], contract_rows, "Tableau 1. Vérification du contrat de schéma.", (1,))}
<h3>2.2 Règles de qualité</h3>
<p>Huit règles, documentées et testées, signalent les enregistrements invalides. Une ligne est rejetée dès qu'elle en viole une. Les règles sont calculées en une seule passe par des colonnes booléennes, ce qui permet de compter chaque type de problème.</p>
{tbl(["Règle", "Description", "Lignes", "Part"], rule_rows, "Tableau 2. Lignes signalées par règle (une ligne peut violer plusieurs règles).", (2, 3))}
{fig("quality.png", "Figure 2. Volume de lignes signalées par règle.", 80)}
<p>Au total, <b>{n(q['invalid_total'])} lignes ({pct(q['invalid_total'] / q['rows_raw'])})</b> sont rejetées ; on retrouve des défauts connus des données TLC : distances nulles ou aberrantes, tarifs négatifs (remboursements et annulations), courses de plusieurs jours (compteur oublié) et même {q['rule_violations']['pickup_outside_file_month']} courses datées hors du mois du fichier. Un échantillon de 2 % des lignes rejetées est conservé avec la règle responsable, pour audit. Le profilage révèle aussi une particularité : {n(q['nulls']['null_passenger_count'])} lignes ont simultanément le nombre de passagers, le code tarifaire et les suppléments vides. Elles correspondent au mode de paiement 0 (« Flex fare », courses réservées par une plateforme), ce qui illustre qu'une valeur manquante peut être structurelle et non une erreur : ces lignes sont conservées.</p>
{tbl(["Mois", "Lignes brutes", "Lignes valides", "Part valide"], pm_rows, "Tableau 3. Bilan par mois.", (1, 2, 3))}
<p>Les courses valides sont écrites en Parquet <b>partitionné par mois</b> (seuls les mois utiles sont lus ensuite), après suppression des doublons exacts. Une relecture vérifie que le nombre de lignes écrites est exactement celui attendu ({n(q['rows_clean'])}). Profil des courses valides : durée médiane {f(vp['dur_p50_p95'][0])} min (95<sup>e</sup> centile {f(vp['dur_p50_p95'][1])} min), distance médiane {f(vp['dist_p50_p95'][0], 2)} miles, tarif médian {f(vp['fare_p50_p95'][0], 2)} $. Durée de la phase : {f(sum(q['timings_s'].values()), 0)} s pour 20 millions de lignes.</p>

<h2>3. Phase 2 : ETL et tables analytiques</h2>
<p>Les courses sont enrichies par la table des zones (arrondissement et nom de quartier pour le départ et l'arrivée) grâce à des <b>jointures diffusées</b> (<i>broadcast</i>) : la petite table est copiée sur chaque exécuteur, ce qui évite de redistribuer les 19,5 millions de lignes. Des variables dérivées sont ajoutées : date, heure, jour, week-end, pourcentage de pourboire (uniquement pour les paiements par carte, les pourboires en espèces n'étant pas enregistrés) et aéroport concerné. Toutes les courses trouvent leur zone ({n(e['rows_without_zone'])} sans correspondance).</p>
<p>Sept tables analytiques sont produites. Chacune est calculée deux fois, avec l'API DataFrame puis par une <b>requête Spark SQL indépendante</b>, et les deux résultats sont comparés ligne à ligne avant l'écriture ; on vérifie aussi que la somme des courses quotidiennes égale le total. La dernière table utilise une <b>fonction de fenêtre</b> (<code>ROW_NUMBER() OVER (PARTITION BY borough ORDER BY revenue DESC)</code>) pour garder les trois zones les plus rentables de chaque arrondissement.</p>
{tbl(["Table", "Lignes", "Identique en SQL", "Écart max.", "Temps"], tab_rows, "Tableau 4. Tables analytiques et contrôle croisé DataFrame / SQL.", (1, 3, 4))}
<h3>Ce que montrent les données</h3>
{fig("daily.png", "Figure 3. Courses et vitesse moyenne par jour, janvier à juin 2024.")}
{fig("hourly.png", "Figure 4. Demande et vitesse moyenne selon le jour et l'heure (somme ou moyenne sur 6 mois).")}
<ul><li><b>Saisonnalité.</b> L'activité varie de {n(daily.trips.min())} à {n(daily.trips.max())} courses par jour et augmente du creux de janvier au printemps (figure 3) ; la semaine dessine un cycle régulier.</li>
<li><b>Congestion.</b> La vitesse moyenne tombe à {f(sp.min())} mph en milieu d'après-midi ({sp.idxmin()} h) contre {f(sp.max())} mph au petit matin : la vitesse est un bon indicateur de congestion (figure 4).</li>
<li><b>Manhattan domine.</b> {pct(mm / q['rows_clean'], 0)} des courses commencent et finissent à Manhattan.</li>
<li><b>Les aéroports rapportent le plus.</b> JFK et LaGuardia sont les deux premières zones par chiffre d'affaires (tableau 5), avec des courses longues et chères.</li>
<li><b>Paiements et pourboires.</b> {pct(pay.get('Credit card', 0) / pay.sum(), 0)} des courses sont payées par carte, avec un pourboire moyen de {f(tip_avg)} % du tarif ; {pct(pay.get('Cash', 0) / pay.sum(), 0)} en espèces.</li></ul>
{tbl(["Zone", "Arrondissement", "Courses", "Chiffre d'affaires", "Pourboire moyen"], zone_rows, "Tableau 5. Les cinq zones de départ les plus rentables (6 mois).", (2, 3, 4))}

<h2>4. Phase 3 : apprentissage automatique avec MLlib</h2>
<h3>4.1 Problème et audit des fuites</h3>
<p><b>Objectif :</b> prédire la durée d'une course au moment de la prise en charge, pour annoncer un temps de trajet au client ou aider à la répartition des véhicules. Seules les informations connues à cet instant sont autorisées : zones de départ et d'arrivée (la destination est donnée à la réservation), distance prévue de l'itinéraire, heure, jour, aéroport, nombre de passagers.</p>
<p><b>Variables interdites</b> (fuite de la cible) : l'heure de dépose (elle définit la durée), le tarif et le montant total (le compteur calcule le tarif à partir du temps et de la distance), le pourboire, les péages et la vitesse moyenne. Le découpage est <b>temporel</b> : janvier à avril pour l'apprentissage, mai pour la validation, juin pour le test, ce qui reproduit l'usage réel (prédire le futur à partir du passé) et évite qu'une même journée serve à apprendre et à évaluer. L'audit vérifie automatiquement l'absence de variable interdite et l'ordre des périodes (dernière course d'apprentissage : {ml['leakage_audit']['train_max_pickup']}).</p>
<p>Pour tenir dans les ressources d'un ordinateur portable, on entraîne sur un échantillon aléatoire de 15 % des mois d'apprentissage ({n(ml['sizes']['train'])} courses) et on évalue sur 10 % de mai et de juin ({n(ml['sizes']['val'])} et {n(ml['sizes']['test'])} courses). Les courses de moins d'une minute ou de plus de trois heures sont exclues.</p>
<h3>4.2 Modèles et résultats</h3>
<ul><li><b>Référence</b> : durée médiane observée en apprentissage pour la même paire de zones (départ, arrivée).</li>
<li><b>Régression linéaire</b> : zones, heure et jour encodés en indicatrices (<i>one-hot</i>), plus distance et variables binaires.</li>
<li><b>Gradient boosting</b> (<code>GBTRegressor</code>, 40 arbres) : zones indexées, distance, heure, jour ; profondeur choisie sur la validation de mai.</li>
<li><b>Démonstration de fuite</b> : le même gradient boosting auquel on ajoute le tarif et le montant total.</li></ul>
{tbl(["Profondeur", "Arbres", "MAE val.", "RMSE val.", "R² val."], grid_rows, "Tableau 6. Choix de la profondeur sur la validation (critère : MAE).", (0, 1, 2, 3, 4))}
{tbl(["Modèle", "MAE validation (min)", "MAE test (min)", "RMSE test (min)", "R² test"], ml_rows, "Tableau 7. Prévision de la durée sur la validation (mai) et le test (juin).", (1, 2, 3, 4), 2)}
{fig("ml.png", "Figure 5. Erreur des modèles sur juin et importance des variables du gradient boosting.")}
<p>Le gradient boosting réduit l'erreur moyenne de <b>{pct(gain, 0)}</b> par rapport à la référence ({f(res[best_key]['test']['mae'], 2)} contre {f(res[base_key]['test']['mae'], 2)} minutes en juin) et fait nettement mieux que la régression linéaire, qui ne peut pas représenter les interactions (une même distance ne prend pas le même temps à 8 h et à 3 h, ni dans Midtown et dans le Queens). Les performances de mai et de juin sont proches : le modèle généralise à un mois qu'il n'a jamais vu. La distance prévue est la variable la plus importante, suivie des zones d'arrivée et de départ puis de l'heure. L'erreur est deux fois plus forte pour les courses liées aux aéroports ({f(ml['test_mae_by_airport']['1'], 1)} contre {f(ml['test_mae_by_airport']['0'], 1)} minutes) : elles sont longues et très sensibles aux embouteillages des voies rapides.</p>
<p>Le modèle « avec fuite » paraît bien meilleur ({f(res[leak_key]['test']['mae'], 2)} minutes, R² de {f(res[leak_key]['test']['r2'], 2)}), mais il est inutilisable : le tarif n'est connu qu'à l'arrivée et il est lui-même calculé à partir de la durée. Cette comparaison montre concrètement pourquoi l'audit des fuites est indispensable : sans lui, on publierait un modèle dont les performances s'effondreraient en production.</p>

<h2>5. Phase 4 : Spark contre Pandas</h2>
<p>Le même traitement (lecture de 5 colonnes, filtre, variable dérivée, agrégation par heure et zone) est exécuté par Spark et par Pandas sur des fichiers identiques de 1, 5, 10 et 19,5 millions de lignes, dans le même conteneur. Les résultats des deux moteurs sont comparés et identiques à toutes les tailles ; chaque mesure est la médiane de 3 répétitions après un échauffement, l'ordre des moteurs étant alterné.</p>
{tbl(["Lignes", "Moteur", "Lecture (s)", "Traitement (s)", "Total (s)"], b_rows, "Tableau 8. Temps médians.", (0, 2, 3, 4))}
{fig("benchmark.png", "Figure 6. Temps de lecture, de traitement et total selon la taille des données.")}
<p>Sur une seule machine, avec des données qui tiennent en mémoire, <b>Pandas est plus rapide au total</b> à toutes les tailles ({f(full.loc['pandas', 'total_s'], 2)} s contre {f(full.loc['spark', 'total_s'], 2)} s pour 19,5 millions de lignes) : Spark paie le coût de sa machine virtuelle Java, de la planification des tâches et de sa lecture distribuée. En revanche, le <b>temps de traitement</b> de Pandas croît linéairement avec le volume ({f(small.loc['pandas', 'process_s'], 2)} s à 1 million de lignes, {f(full.loc['pandas', 'process_s'], 2)} s à 19,5 millions), alors que celui de Spark, réparti sur les 12 cœurs, reste presque stable et devient inférieur à celui de Pandas sur le jeu complet ({f(full.loc['spark', 'process_s'], 2)} s). Conclusion pratique : Pandas suffit tant que les données tiennent dans la mémoire d'une machine ; Spark devient indispensable quand elles la dépassent ou quand le calcul doit être réparti sur un cluster, ce que Pandas ne sait pas faire. Ces mesures caractérisent un ordinateur portable et un traitement précis.</p>

<h2>6. Tests et tableau de bord</h2>
<p>Une suite <b>pytest</b> exécutée dans le conteneur vérifie : chaque règle de qualité sur des lignes synthétiques construites pour la violer, le contrat de schéma des fichiers bruts, la cohérence des sorties des phases 1 et 2 (relecture, réconciliation SQL, somme des courses quotidiennes) et l'absence de fuite dans la phase 3. Les 6 tests passent. Un <b>tableau de bord Streamlit</b> présente les tendances, les cartes de chaleur jour/heure, les zones et les flux entre arrondissements, ainsi que les résultats de qualité, du modèle et du benchmark ; il lit uniquement les fichiers Parquet produits par le pipeline.</p>

<h2>7. Limites et perspectives</h2>
<ul><li><b>Un seul nœud.</b> Spark tourne en mode local ; le même code s'exécuterait sans modification sur un cluster (YARN, Kubernetes, Databricks) en changeant le paramètre <code>master</code>.</li>
<li><b>Échantillonnage pour MLlib.</b> L'apprentissage utilise 15 % des données d'apprentissage pour rester dans la mémoire disponible ; avec plus de ressources, entraîner sur tout le jeu et explorer davantage d'hyperparamètres (validation croisée) améliorerait probablement le modèle.</li>
<li><b>Distance « prévue ».</b> La distance utilisée est celle réellement parcourue ; en production, il faudrait la remplacer par la distance d'un calculateur d'itinéraire, légèrement différente.</li>
<li><b>Variables manquantes.</b> Météo, événements et travaux expliqueraient une partie de l'erreur restante, en particulier pour les aéroports.</li>
<li><b>Perspectives.</b> Stockage objet (S3/MinIO) et format de table transactionnel (Delta Lake ou Apache Iceberg), traitement en flux avec Spark Structured Streaming, et ajout des taxis verts et des VTC (Uber, Lyft) publiés par la TLC.</li></ul>

<h2>Annexe : exécution</h2>
<pre>docker compose build
docker compose run --rm spark python -m taxiflow.ingest
docker compose run --rm spark python -m taxiflow.etl
docker compose run --rm spark python -m taxiflow.ml
docker compose run --rm spark python -m taxiflow.benchmark
docker compose run --rm spark python -m pytest -q tests
streamlit run dashboard/app.py</pre>
<p>Version de Spark : {q['spark_version']} ; {bench['cpu_count']} cœurs ; maître <code>{bench['spark_master']}</code>.</p>
"""
    css = (ROOT / "report" / "style.css").read_text(encoding="utf-8")
    css += " pre { font-family: Consolas, monospace; font-size: 8.5pt; background: #f3f5f9; border: 1px solid #d9dee7; padding: 6pt 8pt; white-space: pre-wrap; }"
    out = ROOT / "report" / "rapport.html"
    out.write_text(f"<!doctype html><html lang='fr'><head><meta charset='utf-8'><title>TaxiFlow</title><style>{css}</style></head><body>{body}</body></html>", encoding="utf-8")
    browser = next(b for b in [shutil.which("chrome"), r"C:\Program Files\Google\Chrome\Application\chrome.exe"] if b and Path(b).exists())
    pdf = ROOT / "report" / "rapport.pdf"
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", out.as_uri()], check=True, capture_output=True)
    print("PDF:", pdf)


if __name__ == "__main__":
    main()
