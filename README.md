# UniMER à petite échelle : reconnaissance d'émotions dans les conversations

Projet Deep Learning. Nous reproduisons à petite échelle la méthode **UniMER** (Qin & Anastasiu, EMNLP 2026) sur **MELD** (dialogues de *Friends*, 7 émotions), et nous testons ce qu'elle devient quand on change de modèle, de langue (M3ED, chinois) ou de stratégie contre le déséquilibre des classes.

## 1. L'idée d'UniMER

Un LLM **gelé**, adapté par **LoRA**, lit une réplique avec ses répliques précédentes et prédit l'émotion. Trois idées :

1. **Le texte comme interface** : tout est ramené à du texte (nous : texte seul).
2. **Une tête d'attention par émotion** (*prototype-guided attention pooling*) : chaque classe a un vecteur prototype qui décide sur quels tokens elle regarde.
3. **Le déséquilibre dans la perte** : poids par « nombre effectif d'exemples » (β = 0,9999), lissage des étiquettes (0,15) et terme KL vers l'uniforme (0,02).

## 2. Notre protocole

| Réglage | Valeur |
|---|---|
| Données | MELD, 800 répliques d'entraînement tirées avec la graine 42, 200 de dev |
| Entrée | réplique + 3 répliques de contexte (`[CTX] … [UTT] …`) |
| LoRA | r = 8, α = 16, sur q, k, v, o |
| Entraînement | jusqu'à 8 époques, arrêt anticipé (patience 3) sur le dev, lr 1e-4 (LoRA) / 5e-4 (tête) |
| Évaluation | **test complet de MELD (2 610 répliques)**, 3 graines (42, 123, 456), exactitude et macro-F1 |
| Modèles | Gemma-3-270M-it, Qwen2.5-0.5B-Instruct, Llama-3.2-1B-Instruct |

Seul le modèle change d'une colonne à l'autre : les notebooks `03a/b/c` sont le notebook commun `02_…` avec `MODEL_NAME` modifié et la cellule des paraphrases ajoutée (sorties vidées ; les résultats sont dans `resultats/`).

**Pourquoi le test complet ?** Le sous-test de 200 répliques ne contient que 2 exemples de peur et 2 de dégoût : un seul exemple bien classé fait bouger la macro-F1 d'environ 10 points.

## 3. Le bug de la perte (point clé)

`nn.CrossEntropyLoss(weight=w, label_smoothing=0.15)` de PyTorch multiplie **la partie lissage par le poids de chaque classe cible du lissage**, donc par les poids de *toutes* les classes. Pour un exemple neutre, les mauvaises classes (peur, dégoût, avec des poids ~20× plus grands) pèsent plus que la bonne : le modèle est poussé à prédire peur et dégoût partout. Résultat : 23,5 % d'exactitude, sous la référence gelée.

Correction (dans `src/unimer_pipeline.py`, fonction `unimer_loss_fn`) : on calcule une entropie croisée lissée par exemple, puis on pondère **chaque exemple par le poids de sa propre classe** :

```python
soft = torch.full_like(logp, eps / K)
soft.scatter_(1, y.unsqueeze(1), 1 - eps + eps / K)
per_ex = -(soft * logp).sum(-1)
ce = (w_all[y] * per_ex).sum() / w_all[y].sum()
loss = ce + lambda_kl * KL(p || uniforme)
```

Avec la correction, UniMER (Gemma) passe de 23,5 % à **46,0 %** d'exactitude et bat la référence gelée (0,286 contre 0,213 de macro-F1).

## 4. Résultats finaux (`resultats/resultats_finaux_3_modeles.csv`)

Macro-F1 · exactitude, test complet MELD, moyenne de 3 graines.

| Modèle | Rien (sans correction) | Poids (UniMER) | Paraphrases | Tête unique |
|---|---|---|---|---|
| Gemma-3-270M | 0,320 · 55,4 % | 0,286 · 46,0 % | 0,296 · 52,4 % | 0,282 · 40,7 % |
| Qwen2.5-0.5B | 0,330 · 57,1 % | 0,316 · 53,5 % | 0,308 · 55,2 % | 0,315 · 48,4 % |
| Llama-3.2-1B | **0,342 · 59,2 %** | 0,312 · 55,5 % | 0,327 · 57,9 % | 0,336 · 55,4 % |

- **Rien** : pas de poids de classe (tous à 1).
- **Poids** : la perte UniMER corrigée, avec poids par nombre effectif.
- **Paraphrases** : pas de poids, mais 208 répliques synthétiques ajoutées pour les classes rares (4 par exemple de peur et de dégoût, 1 par exemple de tristesse ; `data/paraphrases_rares.csv`).
- **Tête unique** : une seule tête d'attention au lieu d'une par classe (avec poids).

### Ce qu'on en conclut

1. **La taille aide** : Gemma < Qwen < Llama pour chaque méthode, mais l'écart reste modeste (≈ 2 points de macro-F1).
2. **Ne rien corriger donne le meilleur score pour les 3 modèles.** Avec 18 exemples de peur et 21 de dégoût, ni les poids ni les paraphrases ne créent l'information manquante ; ils font surtout perdre sur les classes fréquentes.
3. **Les paraphrases font mieux que les poids** pour Gemma et Llama, sans jamais battre « rien ». Poids et paraphrases font bien monter un peu la peur (Gemma : F1 de 0 à 4,8 avec les poids, 3,2 avec les paraphrases), mais ce gain ne compense pas les pertes sur les classes fréquentes.
4. **Les prototypes ne battent pas la tête unique.** Leur attention est presque uniforme (entropie relative ≈ 0,95) et les 7 têtes regardent les mêmes tokens (surtout les marqueurs `[CTX]`, `[UTT]`) : elles ne se spécialisent pas à cette échelle.
5. **Les classes rares restent un échec** : F1 de la peur ≈ 0, du dégoût < 10 %. Seule la tristesse progresse avec Llama (≈ 27 %).
6. **Plus de vraies données aide nettement** : avec 4 000 exemples au lieu de 800 (Gemma, graine 0, ancienne perte), la macro-F1 passe de 0,19 à 0,41 (`resultats/autres_resultats_perte_buggee.csv`).

## 5. Limites

- **Q2/Q3 (M3ED, chinois) et Q4 (genre, âge)** n'ont tourné qu'avec la perte buggée ; la relance avec la perte corrigée (cellule 36 du notebook `04_…`) n'a pas pu s'exécuter faute de quota GPU. Leurs chiffres LoRA sont donc sous-estimés et non concluants. Avec l'ancienne perte, entraîner sur le même groupe de genre ou d'âge ne change rien de significatif (Wilcoxon p = 0,44 pour le genre, 0,09 pour l'âge).
- **Hypothèse** : dans une série, l'émotion dépend plus du personnage et de son rôle que de son genre ou de son âge. Testable en ajoutant le nom du locuteur dans l'entrée.
- 800 exemples, texte seul, contexte de 3 répliques, modèles 12 à 45 fois plus petits que dans l'article : on teste la méthode, pas les chiffres de l'article (71,1 % / 58,7 avec Gemma-3-12B sur tout MELD).
- Le notebook `04_…` utilise d'autres réglages (3 époques, lr 2e-4 / 1e-3) que le protocole commun : ses chiffres ne se comparent pas directement au tableau final.
- Les paraphrases ont été écrites par un grand modèle de langue : elles peuvent être plus « propres » que de vraies répliques.
- Gemma-3-1B n'a pas tenu en mémoire sur le GPU T4 de Colab (OOM).

## 6. Contenu du dépôt

```
src/unimer_pipeline.py          pipeline complet (chargement MELD/M3ED, entrée avec contexte,
                                LoRA, 3 poolings, perte corrigée, métriques)
scripts/make_paraphrases.py     construit data/paraphrases_rares.csv à partir du sous-ensemble de 800
scripts/cellule_paraphrases.py  cellule de notebook : compare rien / poids / paraphrases
data/paraphrases_rares.csv      208 paraphrases (peur, dégoût, tristesse)
notebooks/
  00_enonce_UniMER_CPU_demo.ipynb                  énoncé
  01_partie1_donnees_pipeline.ipynb                exploration des données, première pipeline
  02_TP_UniMER_MELD_protocole_commun_Gemma.ipynb   protocole commun (base des 3 modèles)
  03a_TP_UniMER_MELD_Gemma-3-270M.ipynb            version Gemma  + paraphrases
  03b_TP_UniMER_MELD_Qwen2.5-0.5B.ipynb            version Qwen   + paraphrases
  03c_TP_UniMER_MELD_Llama-3.2-1B.ipynb            version Llama  + paraphrases (+ libération mémoire)
  04_ProjetDeeplearning_MELD_M3ED_Q1-Q4.ipynb      Q1–Q4, diagnostic 4 000, changer de LLM, multilingue
  05_essai_Llama-3.1-8B_QLoRA_perte_buggee.ipynb   premier essai Llama 8B (4 bits), perte buggée
docs/FICHE_ORAL.md               fiche pour expliquer la démarche à l'oral
resultats/
  resultats_finaux_3_modeles.csv     tableau final (moyenne ± écart-type, F1 par classe)
  autres_resultats_perte_buggee.csv  M3ED, Q4, diagnostic, multilingue (ancienne perte)
  gemma3_270m/ qwen25_05b/ llama32_1b/
                                     sorties brutes de chaque modèle : CSV par graine,
                                     paraphrases, étape 6 (prototype vs tête unique),
                                     matrices de confusion, courbes de perte, cartes d'attention
```

## 7. Relancer

Les notebooks sont prévus pour **Google Colab avec GPU (T4)**.

1. Ouvrir `notebooks/03a_…`, `03b_…` ou `03c_…` dans Colab, choisir un GPU.
2. Ajouter un secret Colab `HF_TOKEN` (jeton Hugging Face commençant par `hf_`) et accepter la licence du modèle sur sa page Hugging Face (obligatoire pour Gemma et Llama).
3. (Le modèle est déjà réglé dans chaque notebook ; pour en tester un autre, changer `MODEL_NAME` et `FALLBACK_MODEL`.)
4. Pour l'expérience des paraphrases, déposer `data/paraphrases_rares.csv` dans `/content` (sinon la cellule le demande).
5. Tout exécuter ; les résultats sont regroupés dans un zip téléchargé à la fin.

En local (VS Code) : `pip install -r requirements.txt`, puis `import src.unimer_pipeline as U` ; un GPU est fortement conseillé (environ 20 min par modèle et par graine sur T4).
