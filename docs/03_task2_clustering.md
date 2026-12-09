# Section 4 · Task 2 · Clustering, explained

> **In one sentence:** with **no labels at all**, we let two clustering algorithms (K-Means and Agglomerative/Ward) group all 1072 cleaned characters by their six scores. Both find **two groups split by physical power**, not by good vs evil.

Read [01_data_preparation.md](01_data_preparation.md) first: this task uses **Clean Set A**.

---

## 1. What clustering is (and how it differs from Tasks 1 and 3)

In Tasks 1 and 3 we *tell* the model who is a hero and who is a villain, and it learns to copy that (supervised learning). In clustering we give the algorithm **only the scores** and ask: *which characters look alike?* (unsupervised learning).

| | |
|---|---|
| Data | Clean Set A: **1072** characters from train.csv (Good, Bad, Neutral and blank) |
| Inputs | exactly the 6 scores |
| `name` | only to show example members |
| `alignment` | **held back.** Looked at only at the very end, to describe the finished clusters |
| test.csv | **not used** |

Alignment is never an input, never used to pick k, and never used to fit anything. If it were, we would be cheating: the question is whether the groups appear *on their own*.

---

## 2. Step 1 · Prepare the scores

```python
X_imputed = SimpleImputer(strategy="median").fit_transform(set_a[FEATURES])
X_scaled  = StandardScaler().fit_transform(X_imputed)
```

- **Median imputation** fills the **9** remaining missing score cells.
- **Standardising** puts every score on the same scale (mean 0, standard deviation 1). Clustering is based on distances, and without scaling a score with a wide spread would dominate.
- We keep **two versions**: `X_scaled` for the algorithms and metrics, and `X_imputed` (original 0–100 scale) for describing the clusters in plain numbers.

There's no train/test split here, so fitting the imputer and scaler on all of Set A is fine.

---

## 3. Step 2 · Choosing k, the number of clusters

### K-Means in one paragraph
K-Means places **k** centre points, assigns every character to its nearest centre, moves each centre to the average of its members, and repeats until nothing changes. We use `n_init=10` (try 10 random starts and keep the best) and `random_state=42`. We ran it for **k = 2, 3, …, 8**.

### Two ways to judge k

**Inertia (the Elbow, G5):** the total squared distance from each character to its centre. It *always* falls as k grows (more centres means closer centres), so we look for a bend, the "elbow", where adding clusters stops helping much.

**Silhouette (G6), the rule that picks k:** for each character, compare how close it is to its own cluster (*a*) with how close it is to the nearest other cluster (*b*): `s = (b − a) / max(a, b)`. The average runs from −1 to 1, and higher means better separated. **The highest silhouette chooses k; a tie at 3 decimals goes to the smaller k.**

| k | Inertia | Silhouette |
|---|---|---|
| **2** | 4154.1 | **0.307** |
| 3 | 3525.9 | 0.237 |
| 4 | 3041.3 | 0.240 |
| 5 | 2727.5 | 0.228 |
| 6 | 2539.6 | 0.222 |
| 7 | 2383.1 | 0.222 |
| 8 | 2253.9 | 0.221 |

- **Silhouette picks k = 2** (0.307), well ahead of k = 4 (0.240), so no tie-break is needed.
- **The Elbow is soft.** The biggest inertia drops are 2→3 (628) and 3→4 (485); after k = 5 each extra cluster removes less than 200. There's a gentle bend around k = 4–5 but no sharp elbow. The Elbow is descriptive only and doesn't change the choice.
- **How good is 0.307?** The usual bands are: ≥ 0.71 strong, 0.51–0.70 reasonable, 0.26–0.50 **weak**, < 0.26 no real structure. So the two groups are real but **loose**: they overlap at the edges.

![G5](../figures/G05_elbow.png) ![G6](../figures/G06_silhouette.png)

---

## 4. Step 3 · A second algorithm: Agglomerative clustering (Ward)

### How it works
Start with every character as its own cluster. Repeatedly **merge the two clusters whose merger increases the total within-cluster variance the least** (that's Ward linkage), until only k clusters remain. The full merge history forms a tree, the **dendrogram**.

We use `AgglomerativeClustering(n_clusters=2, linkage="ward")`, with the same k as K-Means so the two are directly comparable.

### G7 · The dendrogram
The plot shows the last 30 merges. The height of each join is the Ward distance at which those groups merged.
- The **final merge happens at 62.2**, far above the one before it (33.9). A big jump at the top means two well-defined groups were forced together, so cutting the tree at **48.1** into 2 groups is natural.
- Branches are coloured by cluster: the smaller left branch is Cluster 2 (**334** high-power characters) and the larger right branch is Cluster 1.
- A code check (`assert`) confirms that cutting the dendrogram gives exactly the same groups as `AgglomerativeClustering`.

![G7](../figures/G07_dendrogram.png)

### Table T6 · Comparing the two algorithms

| Metric | What it means | K-Means | Agglomerative | Better |
|---|---|---|---|---|
| Silhouette ↑ | own cluster vs nearest other cluster | **0.307** | 0.278 | K-Means |
| Davies–Bouldin ↓ | how much clusters resemble each other (lower = more distinct) | **1.274** | 1.290 | K-Means |
| Calinski–Harabasz ↑ | between-cluster spread ÷ within-cluster spread | **586.8** | 460.9 | K-Means |
| ARI (between the two) | agreement of the two labelings, ignoring label names | **0.483** | | moderate |

**K-Means wins all 3 separation metrics.**

**ARI (Adjusted Rand Index)** measures how often the two algorithms agree about whether a pair of characters belongs together, corrected for chance: 1 = identical groupings, 0 = no better than random. Bands: ≥ 0.70 high, 0.40–0.69 **moderate**, < 0.40 low. 0.483 is **moderate**.

---

## 5. Step 4 · Renumbering and profiling the clusters

### Why renumber?
Algorithms hand out cluster IDs (0, 1) arbitrarily, so "cluster 0" in one run might be "cluster 1" in another. We relabel **each algorithm separately by average score**: the cluster with the **lowest** mean across the six (original-scale) scores becomes **Cluster 1**. Now "Cluster 2" always means "the stronger group", and colours stay consistent (tab10: Cluster 1 blue, Cluster 2 orange).

### Table T7 · Cluster profiles (mean scores, 0–100)

**K-Means**

| | Size | INT | STR | SPD | DUR | POW | COM | Name |
|---|---|---|---|---|---|---|---|---|
| Cluster 1 | 579 | 84.5 | 20.6 | 33.1 | 40.9 | 54.0 | 67.4 | Skilled street-level fighters |
| Cluster 2 | 493 | 86.3 | 69.5 | 71.1 | 83.5 | 93.3 | 81.6 | Super-powered heavy-hitters |

**Agglomerative**

| | Size | INT | STR | SPD | DUR | POW | COM | Name |
|---|---|---|---|---|---|---|---|---|
| Cluster 1 | 738 | 85.7 | 24.5 | 40.1 | 47.5 | 61.7 | 70.2 | Street-level to mid-tier |
| Cluster 2 | 334 | 84.5 | 84.3 | 73.7 | 89.1 | 95.0 | 82.1 | Cosmic-level powerhouses |

**The key observation:** intelligence is about **85 in every cluster**. The split is entirely about **physical power** (strength, speed, durability, power), not brains.

The names were chosen *after* reading these profiles and the **typical members**: the four characters closest to each cluster centre (e.g. K-Means Cluster 1: Dagger, Adam Strange, Hellcat, Nite Owl II; K-Means Cluster 2: X-23 (FOX), Gorilla Grodd (CW), Green Lantern (New 52), Ocean Master).

### G10, G11 · Profile bar charts
- **K-Means (G10):** Cluster 2 is higher on every physical score: STR +49, DUR +43, POW +39, SPD +38. INT differs by only 2.
- **Agglomerative (G11):** same shape, but the strength gap is bigger (**+60**) while the SPD (+34), POW (+33) and COM (+12) gaps are smaller, because its broad Cluster 1 also contains mid-tier characters.

![G10](../figures/G10_profiles_kmeans.png) ![G11](../figures/G11_profiles_agglo.png)

---

## 6. Step 5 · Seeing it in 2-D with PCA (G8, G9)

Six dimensions can't be drawn, so **PCA (Principal Component Analysis)** finds the two directions along which the data varies most and projects every character onto them. It's a **picture only**: the clusters were found in all 6 dimensions and PCA doesn't change them. One PCA is fitted and used for both plots, so they're directly comparable.

- **PC1 explains 49.9 %** of the variance and is an overall **physical-power axis** (STR, SPD, DUR, POW load 0.44–0.51; INT only 0.10).
- **PC2 explains 18.9 %** and is mostly intelligence and combat.

**G8 (K-Means):** the cloud is cut roughly straight down PC1, with Cluster 1 on the low-power side (mean PC1 −1.34) and Cluster 2 on the high-power side (+1.57). There's **no empty gap** between them, which matches the weak silhouette.

**G9 (Agglomerative):** same axis, but the line is drawn **further right**. Its Cluster 2 keeps only the 334 most powerful characters (mean PC1 +1.95), and **161** characters that K-Means calls high-power fall into its Cluster 1.

![G8](../figures/G08_pca_kmeans.png) ![G9](../figures/G09_pca_agglo.png)

---

## 7. Step 6 · Only now: what about alignment? (Table T8)

With the clusters fixed, we finally look at how heroes and villains are spread across them, as a **description only**:

| Algorithm | Cluster | Good % | Bad % | Neutral % | blank % |
|---|---|---|---|---|---|
| K-Means | 1 | 60.6 | 27.3 | 6.4 | 5.7 |
| K-Means | 2 | 48.1 | 34.5 | 11.4 | 6.1 |
| Agglomerative | 1 | 59.9 | 27.4 | 6.9 | 5.8 |
| Agglomerative | 2 | 43.7 | **37.7** | 12.6 | 6.0 |

- The high-power cluster has **somewhat more villains** (34.5 % and 37.7 % vs about 27 %).
- But **heroes are the largest group in every cluster**, and **no cluster is mostly villains**.
- Conclusion: the six scores group characters by **power level, not alignment**. That fits the modest hero-vs-villain results in Tasks 1 and 3.

---

## 8. The answers (Q5–Q8), in short

**Q5 · Which k, and what does the Elbow say?** k = 2, by the highest silhouette (0.307 vs 0.240 for k = 4). The Elbow shows only a soft bend around k = 4–5 and is descriptive only. 0.307 is in the **weak** band: real but loose groups.

**Q6 · Did the two algorithms agree?** **Moderately (ARI 0.483).** Both split along physical power, but at a different point. 332 of Agglomerative's 334 Cluster 2 members are also in K-Means' Cluster 2, but K-Means adds 161 more (493 in total). Agglomerative's top group is an **elite subset** of K-Means'.

**Q7 · Better separated? Easier to interpret?** **Better separated: K-Means**, which wins all 3 metrics. **Easier to interpret: K-Means, by a small margin.** Its profiles differ by 30.8 points on average (vs 30.2), its centres are 2.925 vs 2.902 standard deviations apart, the gaps are spread evenly over STR/SPD/DUR/POW (38–49 points), and the groups are similar in size (579 / 493). That gives one clean low-power vs high-power story. Agglomerative's split is driven mostly by strength and leaves one broad, mixed group of 738.

**Q8 · Describe the clusters. Is any mostly villains?**
- *K-Means 1 · Skilled street-level fighters (579):* clever, decent fighters, but weak, slow and fragile (e.g. Nite Owl II, Hellcat, Adam Strange, Lex Luthor).
- *K-Means 2 · Super-powered heavy-hitters (493):* high on everything (e.g. Thanos, Hulk, Iron Man, Wolverine).
- *Agglomerative 1 · Street-level to mid-tier (738):* K-Means 1 plus 161 mid-power characters such as Wolverine, Venom, The Flash and Deathstroke.
- *Agglomerative 2 · Cosmic-level powerhouses (334):* the very strongest (e.g. Thanos, Hulk, Cosmic Hulk, Apocalypse (FOX)).
- **No cluster is mostly villains.** The highest villain share is 37.7 %.

---

## 9. Key ideas to remember

- **Unsupervised = no labels.** Alignment is only used *after* clustering, to describe.
- **Scale before clustering**, because clusters are defined by distances.
- **Silhouette picks k; the Elbow only describes.**
- **Renumber clusters by average score** so "Cluster 2" means the same thing everywhere.
- **PCA is for pictures**, not for finding the clusters.
- **The structure is about power, not morality.**

---

## 10. Running it yourself

Open `notebooks/03_task2_clustering.ipynb` (or the full `superhero_project.ipynb`) in VS Code, choose the `.venv` kernel and click **Run All**. The clustering results (k = 2, silhouette 0.307, ARI 0.483) are the same on Windows and in WSL.
