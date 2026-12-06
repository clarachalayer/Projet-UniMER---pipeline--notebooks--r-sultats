# ===== EXPÉRIENCE : données artificielles (paraphrases) au lieu des poids de classes =====
# À coller dans une nouvelle cellule À LA FIN du notebook TP_UniMER_MELD_CPU_CLARA.ipynb,
# après l'étape 6 (les fonctions train_model, predict, scores et les variables full_texts, y_full doivent exister).
#
# Même protocole que l'étape 6 (variante prototypes, graines 42 / 123 / 456, arrêt anticipé sur le dev),
# seule la façon de traiter le déséquilibre change :
#   (a) « rien »               : données d'origine, SANS poids de classes
#   (b) « poids »              : données d'origine, AVEC les poids β = 0,9999 (perte corrigée)
#   (c) « paraphrases »        : données d'origine + 208 paraphrases des répliques rares, SANS poids
# Les paraphrases ne concernent QUE l'entraînement : la validation et les tests restent les vraies données de MELD.
import os

AUG_CSV = "paraphrases_rares.csv"
if not os.path.exists(AUG_CSV):                     # sur Colab : on demande le fichier s'il n'est pas là
    from google.colab import files
    print("Choisis le fichier paraphrases_rares.csv :")
    files.upload()
aug = pd.read_csv(AUG_CSV)
assert set(aug["Emotion"]) <= set(LABELS), "émotion inconnue dans le fichier"
assert not set(aug["text"]) & set(test_texts), "une paraphrase est identique à un exemple de test"
print("Paraphrases ajoutées :", aug["Emotion"].value_counts().to_dict())

_orig = (train_texts, y_train, class_weights)        # on restaure tout à la fin
y_aug = aug["Emotion"].map(label2id).values
METHODES = [
    ("rien",        list(_orig[0]),                          _orig[1],                           torch.ones(7)),
    ("poids",       list(_orig[0]),                          _orig[1],                           _orig[2]),
    ("paraphrases", list(_orig[0]) + aug["text"].tolist(),  np.concatenate([_orig[1], y_aug]),  torch.ones(7)),
]

rows_aug = []
try:
    for nom, textes, ys, poids in METHODES:
        train_texts, y_train, class_weights = textes, ys, poids    # train_model lit ces variables globales
        print(f"\n== {nom} : {len(train_texts)} exemples |",
              dict(pd.Series([LABELS[i] for i in y_train]).value_counts()))
        for seed in SEEDS:
            t0 = time.time()
            model, hist = train_model("prototype", seed, verbose=False)
            pred, _ = predict(model, test_texts)
            r = {"méthode": nom, "graine": seed, "macro_F1_validation": max(hist["dev_macro_F1"]),
                 **scores(y_test, pred)}
            if EVAL_FULL:
                pred_full, _ = predict(model, full_texts)
                r.update({f"{k} (test complet)": v for k, v in scores(y_full, pred_full).items()})
                per = f1_score(y_full, pred_full, average=None, labels=list(range(7)), zero_division=0)
                r.update({f"F1 {l} (test complet)": v for l, v in zip(LABELS, per)})
                r["part prédite fear+disgust (test complet)"] = np.isin(pred_full, [label2id["fear"], label2id["disgust"]]).mean()
            rows_aug.append(r)
            print(f"  graine {seed} : macro-F1 test complet {r.get('macro_F1 (test complet)', float('nan')):.3f} | "
                  f"exactitude {r.get('exactitude (test complet)', float('nan')):.3f} ({time.time() - t0:.0f} s)")
            del model
            if DEVICE == "cuda": torch.cuda.empty_cache()
finally:
    train_texts, y_train, class_weights = _orig      # le reste du notebook retrouve ses données d'origine

runs_aug = pd.DataFrame(rows_aug)
runs_aug.to_csv(f"{OUT_DIR}/paraphrases_toutes_les_graines.csv", index=False)

# Tableau : moyenne ± écart-type sur les 3 graines
cols = [c for c in runs_aug.columns if c not in ("méthode", "graine")]
agg = runs_aug.groupby("méthode", sort=False)[cols].agg(["mean", "std"])
tab = pd.DataFrame({c: [f"{100 * agg.loc[m, (c, 'mean')]:.1f} ± {100 * agg.loc[m, (c, 'std')]:.1f}" for m in agg.index]
                    for c in cols}, index=agg.index)
tab.to_csv(f"{OUT_DIR}/paraphrases_tableau.csv")
cles = [c for c in ["exactitude (test complet)", "F1_pondere (test complet)", "macro_F1 (test complet)",
                    "F1 fear (test complet)", "F1 disgust (test complet)", "F1 sadness (test complet)",
                    "part prédite fear+disgust (test complet)"] if c in tab.columns]
tab[cles] if cles else tab
