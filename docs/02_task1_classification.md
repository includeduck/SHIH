# Section 3 · Task 1 · Classification, explained

> **In one sentence:** we train three models (a do-nothing Baseline, a Decision Tree and K-Nearest Neighbours) to predict **hero or villain** from the six ability scores, tune them fairly on train.csv, and test them **once** on test.csv. **KNN wins** with a test Macro-F1 of **0.526**.

Read [01_data_preparation.md](01_data_preparation.md) first: this task uses **Clean Set B**.

---

## 1. The setup

| | |
|---|---|
| Data | Clean Set B: 916 train rows, 225 test rows |
| Inputs (`X`) | the 6 scores: INT, STR, SPD, DUR, POW, COM |
| Target (`y`) | 0 = Good (Hero), 1 = Bad (Villain) |
| Tuning | 5-fold stratified cross-validation **inside train.csv** |
| Final test | test.csv, **once**, at the end |
| Main metric | **Macro-F1** |
| Models | Baseline · Decision Tree · KNN |

**Not allowed by the brief:** class weights, over- or under-sampling, extra features, or tuning anything on test.csv.

---

## 2. Why Macro-F1 and not accuracy?

Heroes outnumber villains about 3 : 2 (Table T3, Graph G1):

| | train.csv | test.csv |
|---|---|---|
| Good (Hero, 0) | 588 (64.2 %) | 137 (60.9 %) |
| Bad (Villain, 1) | 328 (35.8 %) | 88 (39.1 %) |

A model that always answers "Hero" is right **60.9 %** of the time on test.csv without learning anything. Accuracy would make that useless model look decent.

**F1** for one class combines two questions:
- **Precision:** of the characters I *called* villains, how many really are?
- **Recall:** of the *real* villains, how many did I find?
- F1 = 2 × precision × recall / (precision + recall).

**Macro-F1** is the plain average of the Hero F1 and the Villain F1, so both classes count equally. Saying "Hero" for everyone gives Hero F1 0.757 and Villain F1 0, so Macro-F1 = **0.378**. Ignoring the minority class gets punished.

![G1 · Class counts](../figures/G01_class_counts.png)

---

## 3. The three models

### Baseline: `DummyClassifier(strategy="most_frequent")`
It always predicts the most common class in training (Hero). It is the "floor": any real model must beat it to be called **useful**.

### Decision Tree: `DecisionTreeClassifier(criterion="gini")`
A tree of yes/no questions such as *"is strength ≤ 42?"*. Each question is chosen to split the characters into purer groups (measured by Gini impurity). A leaf predicts its majority class.
- Trees compare one score at a time against a threshold, so **scaling doesn't matter**. The Pipeline is just *median imputer → tree*.
- Main risk: a deep tree memorises the training data (**overfitting**). The settings we tune control that.

### KNN: `KNeighborsClassifier(metric="euclidean")`
To classify a character, find the **k** most similar training characters (smallest straight-line distance across the six scores) and take a vote.
- KNN works on distances, so every score must be on the same scale. The Pipeline is *median imputer → `StandardScaler` → KNN*. The scaler turns each score into "standard deviations from the mean".
- `weights="uniform"` gives every neighbour one vote; `"distance"` gives closer neighbours more say.

---

## 4. Tuning fairly: Pipelines, grid search and cross-validation

### Why a Pipeline?
A `Pipeline` bundles the preprocessing with the model, so during cross-validation the imputer and scaler are **re-fitted on each training fold only**. Nothing from the validation fold leaks into the medians or the scaling.

### The grids searched

| Model | Settings tried | Count |
|---|---|---|
| Decision Tree | `max_depth` ∈ {3, 5, 7, 10, None} × `min_samples_leaf` ∈ {1, 5, 10} | 15 |
| KNN | `n_neighbors` ∈ {3, 5, 7, 9, 11, 15} × `weights` ∈ {uniform, distance} | 12 |

- `max_depth` limits how many questions deep the tree can go.
- `min_samples_leaf` forces every leaf to contain at least that many characters, which stops the tree from making rules for one or two characters.

### How each setting is scored
`GridSearchCV` with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `scoring="f1_macro"`:

1. Split train.csv into 5 equal folds, each with the same hero/villain ratio ("stratified").
2. For each setting: train on 4 folds, score Macro-F1 on the 5th, and repeat 5 times.
3. The setting with the best **average** wins.
4. `refit=True` then retrains that best setting on **all** of train.csv.

test.csv is not touched at any point in this process.

### Table T4 · Best settings

| Model | Best settings | CV Macro-F1 (mean ± std) |
|---|---|---|
| Baseline | most_frequent (no search) | 0.391 ± 0.001 |
| Decision Tree | `max_depth=5`, `min_samples_leaf=10` | **0.540** ± 0.050 |
| KNN | `n_neighbors=3`, `weights=uniform` | 0.517 ± 0.027 |

Reading it: the best tree is **shallow and cautious**. Both real models beat the Baseline in cross-validation, but only by 0.13–0.15. That's the first hint that the six scores carry limited information about alignment. The notebook also lists every setting's CV score, best first, as a supporting table.

---

## 5. Testing once (Table T5)

The three refitted models predict test.csv **a single time**:

| Model | Train Macro-F1 | Accuracy | Hero P / R / F1 | Villain P / R / F1 | **Test Macro-F1** |
|---|---|---|---|---|---|
| Baseline | 0.391 | **0.609** | 0.609 / 1.000 / 0.757 | 0.000 / 0.000 / 0.000 | 0.378 |
| Decision Tree | 0.563 | 0.560 | 0.594 / 0.876 / 0.708 | 0.261 / 0.068 / 0.108 | 0.408 |
| KNN | 0.739 | 0.573 | 0.629 / 0.730 / 0.676 | 0.439 / 0.330 / 0.377 | **0.526** |

(P = precision, R = recall.)

**The accuracy trap:** the Baseline has the *highest* accuracy (0.609) while finding **zero** villains. If we had used accuracy, we would have picked the worst model.

### Confusion matrices (G2, G3)
Rows are the **actual** class, columns the **predicted** class.

| Decision Tree (G2) | predicted Hero | predicted Villain |
|---|---|---|
| actual Hero (137) | 120 | 17 |
| actual Villain (88) | 82 | **6** |

| KNN (G3) | predicted Hero | predicted Villain |
|---|---|---|
| actual Hero (137) | 100 | 37 |
| actual Villain (88) | 59 | **29** |

The tree says "Hero" for almost everyone and catches only 6 of 88 villains. KNN is more balanced and catches 29, still only about one in three.

![G2](../figures/G02_confusion_decision_tree.png) ![G3](../figures/G03_confusion_knn.png)

### G4 · Side-by-side comparison
Bars for Accuracy, Macro-Precision, Macro-Recall and Macro-F1 per model. The Baseline wins only on accuracy. KNN is best on every macro metric, and the tree's Macro-Recall (0.472) is even *below* the Baseline's 0.500.

![G4](../figures/G04_model_comparison.png)

---

## 6. The comparison rules (fixed in advance)

1. **Winner:** highest test Macro-F1.
2. **Tie-break:** if the gap is < 0.01, the higher Villain recall wins.
3. **Useful?** Only if test Macro-F1 > Baseline's (0.378).
4. **Overfitting?** If Train Macro-F1 − Test Macro-F1 > 0.10.

| Model | Train F1 | Test F1 | Gain over Baseline | Useful? | Train − Test gap | Overfits? |
|---|---|---|---|---|---|---|
| Baseline | 0.391 | 0.378 | — | — | 0.013 | no |
| Decision Tree | 0.563 | 0.408 | +0.030 | yes | 0.155 | **yes** |
| KNN | 0.739 | 0.526 | **+0.148** | yes | 0.213 | **yes** |

The Macro-F1 gap between KNN and the tree is **0.118**, so no tie-break is needed. **KNN wins.**

---

## 7. The answers (Q1–Q4), in short

**Q1 · Who wins?** KNN (k = 3, uniform): 0.526 vs 0.408. The gap of 0.118 is far above 0.01. KNN would also win the tie-break (villain recall 0.330 vs 0.068).

**Q2 · Did both beat the Baseline?** Yes. KNN by **+0.148**, the tree by only **+0.030**. The tree's accuracy (0.560) is actually *below* the Baseline's 0.609.

**Q3 · Which class is harder?** **Villains.** The tree finds 6 of 88 (recall 0.068), KNN 29 of 88 (0.330). Villains are the minority, and their scores overlap heavily with heroes', so both models lean towards "Hero".

**Q4 · Does either overfit?** By the rule, **both**. The tree: 0.563 → 0.408 (gap 0.155). KNN: 0.739 → 0.526 (gap 0.213). With k = 3, every training character is one of its *own* three nearest neighbours, so KNN's training score is inflated by design. The tree's test score also falls well below its CV score (0.540), so its splits didn't generalise.

---

## 8. What gets saved

The test results for all three models are written to `results/task1_test.json`. Task 3 reads that file to rank all five models together (Table T11, Graph G16).

---

## 9. Key ideas to remember

- **Accuracy lies under class imbalance.** Use Macro-F1 and look at villain recall.
- **Pipelines prevent leakage.** Preprocessing is re-fitted inside each CV fold.
- **Scale for distance-based models** (KNN), not for trees.
- **Cross-validate on train, test once.** test.csv is never used for choosing settings.
- **The signal is weak.** Even the best model finds only a third of villains.

---

## 10. Running it yourself

Open `notebooks/02_task1_classification.ipynb` (or the full `superhero_project.ipynb`) in VS Code, choose the `.venv` kernel and click **Run All**.

**Expect slightly different numbers on Windows.** The submitted report was produced in WSL/Linux. 38 training characters share an identical score profile with another character, so KNN meets exact ties in distance, and Windows breaks those ties differently. In the Windows `.venv`, KNN picks k = 9 and scores about 0.501 instead of 0.526. For the exact report numbers, open the folder through VS Code's WSL extension and use the `shih` kernel. Don't overwrite the submitted notebook with a Windows run.
