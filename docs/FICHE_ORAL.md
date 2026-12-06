# Fiche d'oral : expliquer la démarche

## Le fil en 6 étapes (≈ 1 min)

1. **Lire l'article** : UniMER = LLM gelé + LoRA, une tête d'attention par émotion (prototypes), perte qui corrige le déséquilibre.
2. **Réduire l'échelle** : 800 répliques de MELD, 3 de contexte, petits modèles, Colab gratuit.
3. **Premiers résultats décevants** : UniMER sous la référence gelée (23,5 % contre 38,4 %).
4. **Trouver la cause** : un bug d'usage de PyTorch (lissage pondéré par toutes les classes), pas la méthode.
5. **Protocole commun corrigé** sur 3 modèles et 3 graines, évalué sur le test complet (2 610).
6. **Tester des variantes** : sans correction, poids, paraphrases synthétiques, tête unique ; plus de données.

## Les messages à retenir

- La perte corrigée fait passer UniMER de 23,5 % à 46,0 % d'exactitude.
- Plus le modèle est gros, mieux c'est (Gemma < Qwen < Llama), mais l'écart est faible.
- À 800 exemples, **ne rien corriger est le meilleur choix** pour les 3 modèles.
- Les prototypes ne se spécialisent pas : une seule tête fait aussi bien.
- Plus de vraies données (4 000) aide beaucoup plus que n'importe quelle correction.

## Questions probables

**Pourquoi pas les chiffres de l'article (71 %) ?**
Modèle 12 à 45 fois plus petit, 8 % des données, texte seul (pas de vidéo ni d'audio). On teste si la méthode tient, pas les chiffres.

**C'est quoi LoRA ?**
On gèle les poids du LLM et on apprend, pour les matrices d'attention q, k, v, o, une petite correction de rang 8 (deux matrices fines A et B, ΔW = B·A). Moins de 1 % des paramètres sont entraînés.

**Expliquez le bug.**
Avec `weight` et `label_smoothing`, PyTorch répartit le lissage sur toutes les classes *et* multiplie chaque part par le poids de cette classe. Les classes rares ont des poids ~20× plus grands, donc même un exemple neutre est tiré vers la peur et le dégoût. On a réécrit la perte : chaque exemple est pondéré par le poids de sa propre classe.

**Pourquoi le test complet et pas le test de 200 ?**
Il contient 2 exemples de peur et 2 de dégoût : un exemple bien classé change la macro-F1 d'environ 10 points.

**Pourquoi « rien » gagne-t-il ?**
Avec 18 exemples de peur, le modèle n'a pas assez d'information pour la reconnaître ; les poids le forcent à la prédire plus souvent, ce qui coûte des erreurs sur les classes fréquentes (neutre, joie) sans gagner sur la peur.

**Pourquoi des paraphrases plutôt que des poids ?**
Les poids répètent artificiellement les mêmes exemples ; les paraphrases apportent des formulations nouvelles. Elles font mieux que les poids pour Gemma et Llama, mais ne remplacent pas de vraies données.

**Pourquoi les prototypes ne marchent pas ?**
Avec si peu de données, les 7 têtes apprennent la même attention, presque uniforme, centrée sur les marqueurs `[CTX]` et `[UTT]`. Elles ont 2,5× plus de paramètres sans gain.

**Et le chinois, le genre, l'âge ?**
Lancés seulement avec l'ancienne perte ; la relance corrigée n'a pas pu tourner (quota GPU). Non concluants. Hypothèse : dans *Friends*, le personnage et son rôle comptent plus que le genre ou l'âge ; on le testerait en ajoutant le nom du locuteur.

**Que feriez-vous avec plus de moyens ?**
Tout MELD, un modèle plus gros (Gemma-3-12B comme l'article), relancer M3ED et Q4 avec la perte corrigée, ajouter le locuteur, entraîner sur anglais + chinois ensemble.
