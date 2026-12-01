# CLAUDE.md

Kontext für Claude Code in diesem Repo. Ausführliche Doku: `README.md`. Stand: 2026-12-01.

## Projekt

Bachelorprojekt HSG: "Learning to Forecast Time Series with Multiple Experts". Mehrere Experten (Foundation Models + klassische Modelle) prognostizieren eine Zeitreihe; ein Gate `w = softmax(b + W x)` mischt Mittelwert und 21 Quantile. Frage: Wann schlägt eine gelernte Kombination das beste Einzelmodell bzw. gleiche Gewichte?

Kommunikation mit dem User auf **Deutsch**. Code-Kommentare und Notebooks sind deutsch.

### Zusammenarbeit
- Team von Studierenden; mehrere Personen pushen parallel auf `main` und rechnen FM-Läufe auf Kaggle/Colab bzw. eigenen Rechnern. Neue Notebooks/Ergebnisse kommen oft per Pull, danach fragt der User "was hat sich geändert / ist das korrekt gelaufen?".
- Der User will **Intuition und Einordnung**, nicht nur Tabellen: Warum klappt etwas (Strom) und warum nicht (Volatilität), was ist der Mehrwert für die Arbeit. Ergebnisse immer in Bezug auf die Forschungsfrage und das Betreuer-Feedback setzen.
- Texte von aussen (Betreuer, andere KI) werden oft als Paste geschickt ("verstehst du das & was soll ich tun?"): erst am echten Code/Daten prüfen, dann umsetzen.
- `README.md` ist die ausführliche Doku (17 Abschnitte, Ergebnisse in Abschnitt 16, Domänen 06–09 in Abschnitt 11). Bei neuen Ergebnissen oder Notebooks README und diese Datei mit aktualisieren.

### Betreuer-Feedback (Leitlinie für alles Weitere)
- neuer Datensatz mit allgemeinen Features
- weitere Foundation Models
- kein Feature Engineering, nur auf den Zeitreihen selbst
- Forecast Combination Puzzle als mögliches Finding

## Kernergebnis (nach Quantil-Cap, Nov. 2026)

- **Mechanismus:** Kombinationsgewinn hängt von der Fehlerkorrelation der FMs ab. Spearman(Korrelation, ex-post-Gewinn fester Gewichte) = **−0.82** über 30 Serie×Horizont-Punkte inkl. Wind (08; ohne Wind −0.77 über 22).
- **Volatilität:** FM-Fehlerkorrelation 0.93–0.98, gemeinsamer Fehler 58–84 %, modellspezifischer Anteil nur 2–5 %. Ex-post-Obergrenze 0–1.7 %. Keine gelernte Kombination signifikant besser als Auswahl/Gleichgewicht → Puzzle gilt.
  - BTC/ETH/SOL (04/05, Pool Chronos+TimesFM): Gating linear vs. Gleichgewicht h=1 −0.94 % (p=0.114), h=24 +2.75 % (p=0.27). Forecast-only-Gate [disagree+recent] ≈ Gleichgewicht.
  - 08 Haupttest Gate linear vs. Auswahl (Holm): h=1 −2.4 % (p_Holm 0.148), h=24 +0.6 % (0.744).
- **Wind (09):** h=1 FM-Korrelation 0.78–0.93, gemeinsamer Fehler 6.5 %, modellspezifisch 11 % → Statisch/Gate vs. Auswahl −1.5 %/−1.4 % (p<0.001, in allen 4 Ländern signifikant), Gate ≈ Statisch. h=24 Korrelation 0.98–0.99, gemeinsamer Fehler 66 % → −0.2 % (p=0.8), wie Volatilität. sMAE h=1 TiRex 3.70 %, FlowState 3.91, TimesFM 4.03, Chronos 4.21, SeasReg 5.6, RW 5.8; h=24 alle FMs ≈ 41.5–42.3 %, nur knapp besser als 30-Tage-Mittel (44–57 %): Wind ist ohne Wetterdaten einen Tag voraus kaum vorhersagbar. Statisch h=1 TiRex 58 / FlowState 17 / Chronos 15 / TimesFM 10; h=24 TiRex 80 %. **Stärkster Beleg:** gleiche Domäne, anderer Horizont → andere Korrelation → anderer Gewinn.
- 08 Haupttest mit Wind (6 Tests, Holm): Strom h=1 −11.8 % (p<0.001), h=24 −2.4 % (p_Holm 0.033); Wind h=1 −1.4 % (p<0.001), h=24 −0.2 % (1.0); Volatilität h=1 −2.5 % (0.223), h=24 +0.6 % (1.0).
- **Strom (07):** FM-Fehlerkorrelation 0.55–0.85. Gate linear vs. Auswahl h=1 −11.8 % (p<0.001), h=24 −2.4 % (p_Holm 0.024). Gate ≈ Statisch → Gewinn kommt vom Mischen, nicht vom Routing. Klassische Modelle (SNaive, SeasReg) bekommen ~0 Gewicht; Gleichgewicht mit ihnen im Pool explodiert (+127 %).
- **Bates-Granger (08, letzte Zellen):** Mischen hilft nur bei ρ < σ_best/σ_other. BG-Gewinn (min w′Σw, w≥0, Log-Fehler) vs. Ex-post-Gewinn Spearman 0.66; Strom h=1 16–22 %, Vola 0–1.4 %. Vola-FMs liegen auf der Diagonalen (ρ ≈ σ-Verhältnis ≈ 0.95–0.99), Strom-FMs klar darunter. Klassische Modelle liegen fast exakt auf der Diagonalen = „bestes FM + Zusatzrauschen“ → Gewicht 0 (Diversität ohne Genauigkeit). SLSQP braucht normierte Σ (Strom-Log-Fehler ~1 %, sonst bleibt es bei 25/25/25/25 hängen).
- **10/11 (Teammate, 01.12.2026):** 11 = Rauschen: 1−R² des besten FMs vs. Gewinn Spearman −0.74, spektrale Entropie −0.66 (Vola 0.74–0.78, Strom 0.45–0.49, Wind 0.50–0.55); RV-Messfehler nur 8–16 % des Fehlers (BTC/ETH/SOL; 1-Min-Rohdaten der neuen Coins fehlen lokal). Gespeichert ohne Outputs. 10 = Experimente A–F, Kaggle-Prognosen (B/C/E/F) am 01.12.2026 lokal, 10 lokal als Kopie im Scratchpad gelaufen (Repo-Notebook ohne Outputs). 4 FMs Korr./Ex-post-Gewinn: Basis 0.97/0.7 %; A Schocks 8 % der Stunden = 37–54 % QLIKE, ruhig ebenfalls 0.97; B Volumen 0.98/~0 (aber sMAE); C Tages-RV 0.85/5.6 % (nur ~120 Tage); D Loss nicht Ursache; E Chronos-2+cov/+r2 ±4 % je Serie, Korr. 0.96; F Simulation HAR ohne Sprünge schon 0.99 → Sprünge nicht Ursache, sondern fehlende Struktur über Rauschen hinaus. Übersicht-Spearman 0.51. Ergebnistexte zu B/C/E/F, Gesamtfazit und Export-Warnung am 01.12.2026 in 10 ergänzt (englisch, wie der Rest von 10).
- **Warum:** Volatilität = strukturloses Rauschen, FMs irren gemeinsam (+ mögliche Kontamination). Strom = starke Saisonalität, verschiedene Architekturen (TiRex xLSTM, FlowState SSM, Chronos Transformer) machen verschiedene Fehler; TiRex/FlowState besser bei h=1, Chronos bei h=24.

### Weitere Zahlen (für Rückfragen)
- BTC/ETH/SOL rel. QLIKE vs. RW (h=1 / h=24): Chronos 0.731/0.769, TimesFM 0.752/0.736, Gleichgewicht 0.730/0.735, Statisch 0.732/0.734, Gating linear 0.723/0.755, MLP 0.721/0.760, [volume] 0.727/0.728. Statisch-Gewichte nach Cap h=1 41 % Chronos / 59 % TimesFM (vorher 0/100).
- 06, Pool 4 FMs, Δ QLIKE vs. bester Experte (h=1 TiRex, h=24 Chronos): Gleichgewicht +0.7/+0.4 %, Statisch −0.7/0.0 % (h=24: 100 % Chronos), Gate linear −0.2/+0.6 %. Ausreisser BNB h=24 (−4 bis −6.5 % vs. bestes FM) = Auswahlrisiko, kein Bug.
- 07 MAPE h=1: TiRex 0.77 %, FlowState ~0.78, Chronos ~0.95, SeasReg 3.4, SNaive 7; h=24 Chronos 3.30 %. Statisch-Gewichte h=1 TiRex 35 / FlowState 40 / Chronos 22 / TimesFM 3; h=24 Chronos 72 %. Oracle h=1 −53 %, feste Gewichte ex post −10.3 % ≈ Walk-Forward.
- 08: Fehlerzerlegung Strom gemeinsamer Fehler 1 % (h=1) / 5 % (h=24), modellspezifischer Anteil 20–32 %; FMs bei Volatilität absolut uneiniger (8–19 % vs. 0.7–2.5 %), aber gemeinsamer Fehler dominiert.

### Domänenwahl (Entscheidungen)
- Ziel: Domänen mit anderer FM-Fehlerstruktur, um mehr Punkte für die Korrelation-vs.-Gewinn-Analyse zu bekommen. Mehrwert von Strom ist nicht "Last ist vorhersagbar", sondern der **Kontrast** zur Volatilität.
- **Temperatur verworfen:** negative Werte → kein Log, Pipeline (Experten, Quantile, Mittelwert) rechnet auf Log-Skala; MAPE sinnlos.
- **Wind gewählt:** positiv, gleiche Quelle wie Strom (Energy-Charts, `"Wind onshore"`), Cache `data/raw/energy_charts/` geteilt. PL statt IT (wenig Onshore-Wind). sMAE statt MAPE. Daten (Juli 24–Feb 26) liegen lokal in `data/wind_1h/`: praktisch keine Stunden mit Wind ≤ 0 (nur FR 39 h Lücken = 0.3 %), Minimum 19–271 MW.
- Weitere Kandidaten, falls nötig: Gaspreise, Verkehr (positiv, stündlich).

## Struktur

- `src/01–05`: Hauptpipeline auf `DATASET = "binance_1h"` (stündliche RV aus 1-Min-Kerzen, BTC/ETH/SOL). Pool in 03: Chronos-2-full + TimesFM-2.5. 04 = Walk-Forward (monatlich, λ auf letzten 90 Tagen), schreibt `results/runs/binance_1h_walkforward/`.
- `src/06_new_models_and_TS`: `binance_1h_neu` (PAXG, EURUSDT, XRP, BNB), FMs Chronos-2-full, TimesFM-2.5, TiRex, FlowState + RW/HAR/GARCH. Gate nur `raw_0..23` (24h log-RV) + disagree. Pools "2 FMs (alt)", "4 FMs", "4 FMs + HAR/GARCH". Ergebnisse `results/forecasts/06_res.parquet`, `06_wts.parquet`.
- `src/07_electricity`: `strom_1h`, Last DE/FR/IT/ES (Energy-Charts API), Experten RW, SNaive, SeasReg + 4 FMs. Loss: quadratischer Fehler / Niveau + Pinball, Metrik MAPE. `07_res/07_wts.parquet`.
- `src/08_correlation_vs_win`: Analyse über alle Datensätze (Korrelation vs. Gewinn, OOS vs. Obergrenze, Fehlerzerlegung, Haupttest mit Holm, Statisch-Diagnose, Quantil-Check).
- `src/09_wind`: `wind_1h`, Wind onshore DE/FR/ES/PL, Metrik skalierter MAE (|y−ŷ|/E[y], nicht MAPE wegen kleiner Werte). Am 26.11.2026 auf Kaggle gerechnet (Teammitglied), `09_res/09_wts.parquet` lokal; im Notebook sind keine Outputs gespeichert, Zahlen stehen in 08. Teammitglied hat in a009 eine lokale `cap_quantiles` eingebaut, die den Mittelwert für **alle** Zeilen neu aus den Quantilen rechnet (FMs unverändert, RW/SNaive leicht anders), und die Kaggle-Export-Zelle entfernt.
- `src/pipeline/`: gemeinsamer Code (common, experts, features, combine, exo, live). Auch von `app/app.py` (Streamlit, jetzt ebenfalls `binance_1h`) genutzt. Tab «Strom & Wind» (`app/results_view.py`) ist eine reine Ergebnis-Ansicht aus 07/09_res und 07/09_wts (+ 06_res für den Vergleich Korrelation vs. Gewinn), rechnet Metriken und DM-Tests wie 08; `0X_wts` hat dieselbe Zeilenfolge wie die Kombinationszeilen in `0X_res`. Start: `.claude/launch.json`, Konfig `streamlit-app` (Port 8501).
- `src/archiv/`: alte Notebooks (Tagesdaten), nicht anfassen.
- Gitignored: `src/data/`, `src/results/panels/`, `src/results/forecasts/` (Expertenprognosen + 06/07_res liegen nur lokal!). `results/runs/` ist in Git.

## Wichtige Konventionen

- **Splits:** train ≤ 2025-10-31, val/Eval 2025-11-01–2026-02-28, **Test ab 2026-03-01 gesperrt** (`ALLOW_TEST = False`). Grund: FM-Releases (Chronos-2 ~Okt 25, TimesFM-2.5 ~Sep 25, Moirai-2 ~Aug 25) → Kontamination. Testperiode nie ohne ausdrückliche Anweisung öffnen.
- `common.py`: `HORIZONS=[1,24]` (Stunden), `MIN_HISTORY=24*60`, `EST_WINDOW=24*90`, `CONTEXT=1024`, `ORIGIN_START="2025-01-01"`. Änderungen invalidieren gecachte Prognosen.
- **`cap_quantiles(fc, k=8)`** in `common.py` muss beim Laden von Expertenprognosen immer angewendet werden. Grund: Chronos-2 (bis q99 = e⁴²·Median) und TiRex (bis e¹³) liefern auf Volatilität absurde Quantile; sie haben den Pinball-Term im Gate-Loss gesprengt (Chronos-Pinball im Training 1.5e12 statt ~0.7) und Chronos auf Gewicht 0 gedrückt ("Statisch-Pathologie"). k=8 trifft nur Chronos/TiRex, nicht RW/HAR/GARCH (max ~e⁷). QLIKE ändert sich durch den Cap kaum. Strom: keine Ausreißer. Die App nutzt ihn ebenfalls (`live.CAP_K`, in `assemble` und `latest`); Monatsmodelle ohne passendes `cap_k` werden neu trainiert.
- **⚠ EURUSDT-GARCH (`binance_1h_neu`) – für alle im Team:** Die alte Datei `results/forecasts/binance_1h_neu/EURUSDT__GARCH.parquet` ist kaputt (explodierte Prognosen Jan. 25 und 07.02.26, q50 ≈ 326, R² −11, Pinball/Niveau 355'843). Korrekt ist die am 01.12.2026 lokal neu gerechnete Version (R² −0.8, QLIKE h=1 0.41). **Ursache ist die Umgebung, nicht ein alter Cache:** Der Kaggle-Lauf von 10 hat GARCH mit dem aktuellen Code frisch gerechnet und exakt die kaputte Datei erzeugt (byte-identisch); lokal (arch 8.0.0, scipy 1.11.4, numpy 1.26.4) kommt die saubere heraus. Der GARCH-Fit auf EURUSDT (10 % Stunden ohne Kursänderung, α+β am IGARCH-Rand) ist numerisch instabil und hängt von den Bibliotheksversionen ab → **Seit 01.12.2026 abgesichert in `experts.GARCH`:** Bei jedem Refit konkurrieren Kaltstart, Warmstart und die alten Parameter, Gewinner = höchste Log-Likelihood unter den plausiblen (Parameter endlich, ω>0, α+β≤1 – stündlich oft genau 1 = IGARCH, normal –, ν>2, Prognose max. e^6 vom In-Sample-Median); zwischen Refits wird nur auf ±e^6 begrenzt. Test: Kalt- und Warmstart künstlich kaputt → Abweichung e^0.05 statt e^0.74 ohne Schutz; auf allen 4 Serien QLIKE gleich wie die sauberen Caches (EURUSDT eval h=1 0.409 vs 0.410), daher Caches behalten, 06 nicht neu. Doppelt so viele Fits (~30 s/Serie). Trotzdem nach Kaggle-Läufen den MD5 prüfen. Prüfen: MD5 `2074c2ae6523a63d2e14c03ec3cd67d7` = richtig, `4f66f6cc6359760fcb59d8c77ba4aef9` = alt/kaputt. Die Datei ist gitignored → per ZIP weitergeben; **die korrekte Datei als Kaggle-Input-Cache (Dataset für 10) hochladen**, sonst rechnet Kaggle sie neu (kaputt) und der Export von 10 (enthält `binance_1h_neu`) überschreibt beim Entpacken die lokale (am 01.12.2026 passiert). Die gespeicherten Outputs in 10 stammen deshalb aus dem lokalen Lauf, nicht aus Kaggle. Wer die alte Datei hat, bekommt in 06 (Pool „4 FMs + HAR/GARCH“), 10 (HAR/GARCH-Zeilen) und 11 falsche Zahlen; Pools nur mit FMs sind nicht betroffen.
- Expertenprognosen werden nie lokal neu gerechnet (kein GPU; `ONLY_CACHE` in 06/07/09). FM-Läufe passieren auf Kaggle/Colab, Ergebnisse kommen als ZIP/Pull zurück.
- `FeatureConfig.forecast_only()` = Gruppen `disagree` + `recent` (keine Marktdaten); Ablation `["disagree", "recent"]` in 04.
- Neue Notebooks für Domänen: Vorlage 07 (Daten laden → Experten mit Cache → Gate-Loss per `cb.comb_loss_torch` / `cb.qlike` überschreiben → Walk-Forward → DM-Tests → Oracle).

## Arbeitsumgebung (Windows)

- Python immer aus der venv: `.venv/Scripts/python.exe` (System-Python hat kein pyarrow). Notebooks aus `src/` starten (relative Pfade).
- Notebooks headless ausführen: venv vor den PATH setzen, sonst startet der Jupyter-Kernel System-Python:
  `export PATH="$(cd .venv/Scripts && pwd):$PATH"; cd src; python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 X.ipynb`
- Laufzeiten lokal: 03 ~15 s, 04 ~30 min, 05 ~10 s, 06 (Gates neu) ~25 min, 08 ~1 min.
- Notebooks editieren: `NotebookEdit` (braucht vorher Read) oder kleines Python-Skript mit exakten String-Ersetzungen pro Zell-ID (json, `indent=1, ensure_ascii=False`). Edit-Tool funktioniert nicht auf .ipynb.
- In PowerShell-Here-Strings keine Python-f-Strings mit `{x:.2f}`; lieber Bash-Heredoc mit `PYTHONIOENCODING=utf-8`.
- In 08 Zelle 0 wird `C` als Korrelationsmatrix überschrieben → dort `pipeline.common` nicht als `C` importieren.
- `git push` scheitert aus Claude heraus (SSH-Key mit Passphrase). User pusht selbst; vorher oft `git pull --rebase origin main` nötig (Remote wird parallel von Teammitgliedern geändert). `forecasts.parquet` im Run-Ordner ist ~60 MB (GitHub-Warnung, kein Fehler).

## Offene Punkte

- **08 Markdown-Zellen** enthalten teils noch Zahlen von vor dem Cap (z.B. "Volatility: −0.7 % / +0.8 %"); Code-Outputs sind aktuell. Bei Gelegenheit Texte angleichen.
- **GARCH EURUSDT** (`binance_1h_neu`): Cache explodiert (Jan. 25, 07.02.26; R² −11), mit aktuellem Code neu gerechnet sauber (R² −0.8, QLIKE h=1 0.67→0.41), Cache am 01.12.2026 lokal ersetzt (gitignored, Teammitglieder haben noch die alte Datei), 08 neu gelaufen. 06 am 01.12.2026 neu gelaufen (alte 06_res/06_wts nur im Scratchpad). Pool „4 FMs + HAR/GARCH“ Δ QLIKE vs. bestes FM h=1/h=24: Gleichgewicht +10.9/+2.5 % (vorher +36.9/+10.6), Gate linear +3.7/+2.6 (vorher +13.6/+2.5), Statisch +21.1/+5.6, Auswahl +55.5/+74.1; Pools ohne GARCH exakt gleich. **Achtung Kaggle-Export von 10** (ZIP enthält `binance_1h_neu`) überschreibt den GARCH wieder mit der kaputten Kaggle-Version (am 01.12.2026 passiert, MD5 kaputt 4f66f6cc…, gut 2074c2ae…) → nach jedem Entpacken prüfen. Nicht als `EURUSDT__GARCH_neu.parquet` in den Forecast-Ordner legen: 08/11 globben `*__*.parquet` und würden ein Modell „GARCH_neu“ einlesen.
- **GARCH-Pinball auf `binance_1h_neu` (früher „Mittel 27“) erklärt:** kam allein vom alten EURUSDT-GARCH-Cache (Pinball/Niveau 355'843, neu 0.76). Alle anderen Experten × Serien geprüft (Pinball/22-Tage-Niveau wie im Gate-Loss): 0.28–0.56, PAXG-GARCH 0.43 unauffällig (hohe Werte relativ zu y nur wegen Stunden mit RV ≈ 1e-10). Einzelne Stunden mit Pinball 400–2600 haben **alle** Modelle gleichzeitig = echte Schocks, kein Bug.
- **Auswahl/Statisch** im Pool "4 FMs + HAR/GARCH": Auswahl wählt HAR bzw. GARCH (bester Trainings-QLIKE), im Eval viel schlechter; Statisch h=1 54 % HAR → Regimewechsel, unabhängig vom GARCH-Bug.
- **App-Abschnitt im README** (Abschnitt 14) beschreibt Details und die Kursspannen-Kalibrierung noch aus der Tagesversion; die App selbst läuft auf `binance_1h`. Bei Gelegenheit nachführen.
- `requirements.txt` fehlen u.a. `timesfm`, `tirex-ts`, `granite-tsfm`, `psutil`.
- `results/runs/binance_1h_walkforward/coef 2.parquet` ist eine versehentliche Kopie (von Teammitglied committet).
- Testperiode erst ganz am Schluss öffnen.
- Mögliche Erweiterungen: A-priori-Vorhersage des Kombinationsgewinns aus Trainings-Korrelation; Kontaminations-Hypothese testen; Moirai-2 als weiteres FM.
