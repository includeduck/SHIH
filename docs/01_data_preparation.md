# Section 2 · Data Preparation, explained

> **In one sentence:** we take two messy CSV files of superheroes, clean them with five fixed rules, and produce two tidy datasets: **Clean Set A** (for clustering) and **Clean Set B** (for the hero-vs-villain classifiers).

This guide walks through the data preparation step by step: what each rule does, why it exists, and what it changed in our data. All numbers come from the submitted notebook (`superhero_project.ipynb`).

---

## 1. The big picture

The whole project asks one question: **can six ability scores tell a hero from a villain?**

| Where it's used | Dataset | What's in it |
|---|---|---|
| Task 1 (Decision Tree, KNN) and Task 3 (neural networks) | **Clean Set B** | Only *Good* and *Bad* characters, with a 0/1 target |
| Task 2 (clustering) | **Clean Set A** | *Every* cleaned training character, whatever its alignment |

Both sets are built by the same code (`src/prep.py`, copied into the "Shared code" section of the final notebook), so every task cleans the data in exactly the same way.

```
data/train.csv ──┐                         ┌── Clean Set A  (train only, all alignments)  → Task 2
                 ├─ steps 1–4 (same rules) ┤
data/test.csv  ──┘                         └── Clean Set B  (train + test, Good/Bad only) → Tasks 1 & 3
                                                     │
                                       step 5 (fill gaps) happens later,
                                       inside each model's Pipeline
```

---

## 2. The raw data

The data comes from the Hugging Face dataset `jrtec/Superheroes`, already split into two files:

| File | Rows | Columns |
|---|---|---|
| `data/train.csv` | 1158 | 83 |
| `data/test.csv` | 290 | 83 |

Of the 83 columns we use only **seven**:

| Column | Role | Short name used in plots |
|---|---|---|
| `intelligence_score` | input | INT |
| `strength_score` | input | STR |
| `speed_score` | input | SPD |
| `durability_score` | input | DUR |
| `power_score` | input | POW |
| `combat_score` | input | COM |
| `alignment` | target (Good / Bad / Neutral / blank) | — |

`name` is also kept, but only to show example characters, never as an input.

**Columns we deliberately never use:**
- `overall_score`: the brief forbids it. It is essentially a summary of the other scores, so it adds nothing honest.
- The text columns (history, powers), physical traits (height, eye colour …) and the `has_…` power flags are not part of the assignment's input set.

### Two rules that apply everywhere

1. **The two files are never merged.** We read them separately (`pd.read_csv("data/train.csv")`, `pd.read_csv("data/test.csv")`) and never make our own train/test split of the combined data.
2. **test.csv is touched only once**, at the very end of Task 1 and Task 3, to get the final scores. Nothing is ever *fitted* on it: no medians, no scaling, no model training, no tuning.

Why so strict? If any information from the test file leaks into training, the final test score stops being an honest estimate of how the model would do on new characters.

---

## 3. The five cleaning steps

| # | Step | What it does | Applies to |
|---|---|---|---|
| 1 | **Inspect** | Look at shape, columns, data types, missing counts (Table T1) | both files |
| 2 | **Remove duplicates** | Same name twice in a file → keep the first. Name in *both* files → drop it from train.csv | both files |
| 3 | **Mark missing** | Make the six scores numeric; turn blanks **and 0s** into `NaN` | both files |
| 4 | **Remove weak rows** | Drop any character with 3 or more of the 6 scores missing | both files |
| 5 | **Fill the gaps** | Replace the remaining `NaN`s with the *training* median, inside each model's Pipeline | training data only |

### Step 1 · Inspect (Table T1)

`inspect()` builds Table T1: every column's data type and how many values are missing, side by side for both files.

What we learned:
- Both files have the **same 83 columns**.
- **None of the six score columns has a blank cell.** They look complete, but that is misleading (see step 3).
- `alignment` is blank for **66** train rows and **14** test rows.
- All the other missing values are in columns we never use.

### Step 2 · Remove duplicates

`remove_duplicates()` applies two rules:
- **Same name twice in one file:** keep the first row.
- **Name appears in both files:** remove it from **train.csv** and leave test.csv untouched. Otherwise the model could "remember" a character it is later tested on.

Names are compared **exactly**, so `"Captain X"` and `"Captain X (Film)"` count as different characters. Different film/TV versions of a hero really do have different scores.

**Result:** no duplicates were found, so this step removed **0 rows** (still 1158 / 290). The check is still needed: it proves there is no overlap between train and test.

### Step 3 · Mark missing (Table T1, continued)

This is the most important cleaning step. In this dataset an **unknown score is stored as 0**, not as a blank. A score of 0 doesn't mean "has no strength"; it means "nobody recorded it".

If we left those 0s in, the models would believe dozens of characters are genuinely powerless. So `mark_missing()`:
1. converts each score column to numbers (`pd.to_numeric`; any stray text would also become `NaN`), and
2. turns every **0** and every **blank** into `NaN`.

How many 0s became `NaN`:

| Score | train.csv | test.csv |
|---|---|---|
| intelligence | 85 | 20 |
| strength | 91 | 22 |
| speed | 86 | 20 |
| durability | 87 | 20 |
| power | 57 | 14 |
| combat | 85 | 20 |

There were no blanks and no text values: every unknown was a 0.

### Step 4 · Remove weak rows

A character with most of its scores unknown carries almost no information, and filling 3+ of 6 values with medians would basically invent the character. So `remove_weak_rows()` keeps a row only if **at most 2** of its 6 scores are missing (`MAX_MISSING = 2`).

The unknowns come in whole blocks (a character usually has *all* scores recorded or *none*), so this step removes exactly the empty profiles:

- train.csv: 1158 → **1072** (86 removed)
- test.csv: 290 → **270** (20 removed)

### Building Clean Set A and Clean Set B (Table T2)

First `alignment` is tidied: spaces stripped, and empty text becomes `NaN` ("blank").

- **Clean Set A** = cleaned train.csv, **every** character (Good, Bad, Neutral or blank), with `name`, the 6 scores and `alignment`. Alignment is kept only so Task 2 can *describe* the clusters afterwards. It is never an input.
- **Clean Set B** = cleaned train.csv **and** test.csv, **Good and Bad only**, plus a target column `y`:
  - Good → **0** (Hero)
  - Bad → **1** (Villain)

**Table T2 · rows left after every step**

| Step | train.csv | test.csv |
|---|---|---|
| Loaded | 1158 | 290 |
| After step 2 (duplicates) | 1158 | 290 |
| After step 3 (mark missing) | 1158 | 290 |
| After step 4 (weak rows) | 1072 | 270 |
| **Clean Set A** | **1072** | not used |
| **Clean Set B** | **916** | **225** |

Rows dropped to build Set B: **93 Neutral + 63 blank** from train, **31 Neutral + 14 blank** from test.

**Class balance in Set B:**

| | train.csv | test.csv |
|---|---|---|
| Good (Hero, 0) | 588 (64.2 %) | 137 (60.9 %) |
| Bad (Villain, 1) | 328 (35.8 %) | 88 (39.1 %) |

Heroes outnumber villains about **3 : 2**. That imbalance is why **Macro-F1**, not accuracy, is the main metric in Tasks 1 and 3 (see the Task 1 guide).

### Step 5 · Fill the gaps (inside each Pipeline)

After step 4 a few `NaN`s are left on purpose:

| Missing scores per row | Set A | Set B train | Set B test |
|---|---|---|---|
| 0 | 1064 | 910 | 223 |
| 1 | 7 | 5 | 2 |
| 2 | 1 | 1 | 0 |

They are filled with the **median** of each score, but **not here**. Each task puts `SimpleImputer(strategy="median")` as the first step of its scikit-learn `Pipeline`. This guarantees:

- the medians are **learned from training data only** (`fit`), and
- test.csv is only ever **transformed** with those training medians.

If we filled the gaps before splitting, the test file's values would influence the medians, which is a small but real leak.

Medians learned from Set B (train), for reference:

| INT | STR | SPD | DUR | POW | COM |
|---|---|---|---|---|---|
| 85 | 30 | 45 | 60 | 75 | 80 |

Why the median and not the mean? Scores are skewed (lots of weak characters, a few cosmic ones), and the median isn't pulled around by extreme values.

---

## 4. Sanity checks

The section ends with `assert` statements that would stop the notebook if any rule were broken:

- no test.csv name appears in Clean Set A (no leak);
- every row has fewer than 3 missing scores (step 4 held);
- no 0s are left in any score column (step 3 held);
- every name is unique;
- Set B's target contains exactly the classes {0, 1} in both files;
- Set A's size matches Table T2.

The notebook prints **"All checks passed."**

---

## 5. Where it lives in the code

| Function in `src/prep.py` | Step |
|---|---|
| `load_raw()` | reads both CSVs separately |
| `inspect()`, `shapes()` | step 1, Table T1 |
| `remove_duplicates()` | step 2 |
| `mark_missing()` | step 3, Table T1 (continued) |
| `remove_weak_rows()` | step 4 |
| `clean(train_raw, test_raw)` | runs steps 1–4 and returns a dict: `set_a`, `set_b_train`, `set_b_test`, `t1`, `t2`, `nan_counts`, `set_b_removed`, `shapes` |
| `xy(set_b)` | returns `X` (6 scores, NaNs kept) and `y` (0/1) |

Typical use in every task:

```python
data = clean(*load_raw())
X_train, y_train = xy(data["set_b_train"])
X_test,  y_test  = xy(data["set_b_test"])
```

---

## 6. Key ideas to remember

- **0 means unknown, not weak.** That single fact drives steps 3 and 4.
- **Fit on train, transform test.** Medians and scaling are always learned from training data inside a Pipeline.
- **Set A for clustering, Set B for classification.** Clustering never sees alignment as an input; classification only uses Good/Bad rows.
- **Imbalance (3 : 2) → Macro-F1.**

---

## 7. Running it yourself

1. Open `notebooks/01_data_prep.ipynb` (this section on its own) or `superhero_project.ipynb` (everything) in VS Code.
2. Choose the `.venv` kernel (top right of the notebook).
3. Click **Run All**.

The data preparation numbers come out the same on Windows and in WSL. (Some model scores in Tasks 1 and 3 differ slightly on Windows; those guides explain why.)
