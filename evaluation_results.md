# Évaluation RAG — Course Tutor "Culture Digitale"

Rapport de l'exécution (`python evaluate.py --course "culture digitale" --generate --judge`)
modèle LLM : **qwen3:8b (Ollama local)** | embeddings : `paraphrase-multilingual-MiniLM-L12-v2`  
Date : 2026-12-10 | 30 questions répondables + 3 hors-sujet

---

## 1. Résumé exécutif

Le pipeline RAG fonctionne de bout en bout sur un LLM local (aucune clé API externe, aucun quota). La recherche retrouve le bon passage dans le top 5 pour **90 %** des questions, et le juge considère **83 %** des réponses comme pleinement correctes.

Les points faibles sont concentrés sur seulement 3 questions de recherche (Q06, Q07, Q11) et 3 réponses incomplètes (Q15, Q17, Q21).

---

## 2. Métriques globales

| Métrique | Valeur | Interprétation |
|----------|--------|----------------|
| Questions testées | 30 | Répondables uniquement |
| **Hit@1** | 60 % | Le bon passage est premier pour 18/30 |
| **Hit@3** | 83 % | ...dans le top 3 pour 25/30 |
| **Hit@5** | 90 % | ...dans le top 5 pour 27/30 |
| **Hit@10** | 93 % | ...dans le top 10 pour 28/30 |
| **Page recall@5** | 88 % | Pour les réponses multi-pages, 88 % des pages d'or couvertes |
| **MRR** | 0,73 | 1,0 = toujours premier ; 0,5 = deuxième en moyenne |
| Temps de recherche moyen | 0,29 s | Recherche vectorielle quasi-instantanée |
| Temps de génération moyen | 135 s | qwen3:8b sur CPU local est lent |
| Temps de jugement moyen | 177 s | Le juge LLM est plus lent que le générateur |
| Temps total LLM | ~2,6 h | Pour 30 questions avec génération + jugement |

### Qualité des réponses (juge LLM)

| Métrique | Valeur | Interprétation |
|----------|--------|----------------|
| Réponses avec citation | 97 % | 29/30 citent au moins une source |
| Citation sur la bonne page | 90 % | 27/30 citent une page qui contient vraiment la réponse |
| Correctité moyenne (0-2) | 1,76 | Proche de 2 (parfait) |
| Pleinement correctes (score 2) | 83 % | 24/29 notées |
| Fondée sur le contexte | 93 % | Peu d'hallucinations hors contexte |
| Hors-sujet refusées | 67 % | 2/3 (U1, U3 refusés ; U2 a reçu une réponse à tort) |

---

## 3. Hit@K (graphique)

```mermaid
xychart-beta
    title "Part de questions où le bon passage est retrouvé (Hit@K)"
    x-axis [1, 3, 5, 10]
    y-axis "Taux de succès" 0 --> 1
    bar [0.60, 0.83, 0.90, 0.93]
```

**Lecture** : la recherche est efficace dès le top 3 (83 %). Gagner les derniers 7 % (Q06, Q07) demanderait une meilleure découpe ou une expansion de requête.

---

## 4. Où se classe le bon passage ?

```mermaid
xychart-beta
    title "Rang du premier chunk pertinent"
    x-axis ["Rang 1", "Rang 2-5", "Rang 6-10", "Non trouvé"]
    y-axis "Nombre de questions" 0 --> 15
    bar [18, 9, 1, 2]
```

*Calcul à partir des `first_rank` : 18 questions classées 1re, 9 classées 2e-5e, 1 classée 8e (Q11), 2 non trouvées (Q06, Q07).*

---

## 5. Ces 3 questions de recherche manquent le coup

| ID | Question | Type | Rang du bon passage | Hit@5 | Cause probable |
|----|----------|------|---------------------|-------|----------------|
| **Q06** | Différence SaaS / PaaS / IaaS | comparaison | non trouvé (null) | ❌ | La page 22 existe mais l'embedding ne la matche pas à la question |
| **Q07** | Qu'est-ce que le phishing ? | définition | non trouvé (null) | ❌ | Le mot "phishing" est peut-être sur une page image-only (OCR manquant) |
| **Q11** | Formules Excel (somme, moyenne, SI) | tableau | rang 8 | ❌ | Présent au rang 8 (page 53), juste en dehors du top 5 |

**Q07 est le plus préoccupant** : c'est le même échec que lors de l'évaluation précédente avec un autre modèle. Cela suggère un problème de données (page scannée sans texte extractable) plutôt qu'un problème de modèle.

**Q11 est un near-miss** : le bon passage est au rang 8, donc on le trouve avec `k=10` mais pas avec `k=5` (la valeur par défaut envoyée au LLM).

---

## 6. Réponses partiellement correctes (score < 2)

| ID | Question | Score | Pourquoi le juge n'a pas mis 2 |
|----|----------|-------|-------------------------------|
| Q15 | Étapes de création d'un site web | 1 | Omet développement, tests, déploiement, maintenance, évolution |
| Q17 | Commandes SQL | 1 | Omet `ALTER TABLE` et `DROP TABLE` de la liste principale |
| Q21 | Sécuriser WordPress | 1 | Ajoute un point (hébergement/performance) absent de la référence |

Ces 3 ont **le bon passage en top 5** : le problème est dans la génération/le prompt, pas dans la recherche.

---

## 7. Hors-sujet (3 questions)

| ID | Question | Refusé ? | Correct ? |
|----|----------|----------|-----------|
| U1 | Syntaxe DAX "Total Ventes" | ✅ oui | ✅ |
| U2 | Prix abonnement Microsoft 365 | ❌ non | ❌ (a répondu au lieu de refuser) |
| U3 | Vainqueur Coupe du monde 2022 | ✅ oui | ✅ |

Le taux de refus est de 67 %. **U2 est un faux négatif** : le modèle a tenté de répondre à une question hors du cours. Le prompt système pourrait être durci sur ce point.

---

## 8. Temps par étape

```mermaid
xychart-beta
    title "Temps moyen par étape (secondes)"
    x-axis ["Recherche", "Génération", "Jugement"]
    y-axis "Secondes" 0 --> 200
    bar [0.29, 135.1, 177.4]
```

La recherche vectorielle est négligeable (0,3 s). Le goulot d'étranglement est l'inférence LLM locale sur CPU. Si vous avez un GPU, `ollama ps` vous le confirmera ; sinon un modèle plus petit (`qwen3:4b` ou `qwen3:1.7b`) divisera ces temps par 2 à 4.

---

## 9. Reproduire l'évaluation

```bash
# 1. Indexer le cours dans l'UI (ou en CLI)
streamlit run app.py
# puis sidebar → "culture digitale" → "Index PDFs"

# 2. Lancer l'évaluation (recherche seule, rapide, sans quota LLM)
python evaluate.py --course "culture digitale"

# 3. Avec génération de réponses + jugement (lent, consomme le quota LLM local)
python evaluate.py --course "culture digitale" --generate --judge --sleep 5

# 4. Ouvrir le dashboard dans l'onglet "Évaluation" de l'appli Streamlit
```

Les rapports horodatés sont sauvegardés dans `eval_results/` (gitignoré, ne pas committer).

---

## 10. Fichiers sources

- `rag.py` — pipeline RAG (PDF → chunks → embeddings → ChromaDB → réponse)
- `evaluate.py` — CLI d'évaluation (Hit@K, MRR, page recall, justesse, ancrage, refus, temps)
- `pages/Evaluation.py` — dashboard Streamlit avec graphiques Altair et comparaison de runs
- `eval_questions.json` — jeu de 30 questions + 3 hors-sujet avec réponses de référence et pages d'or
- `app.py` — interface chat (Streamlit)