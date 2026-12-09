# Section 5 · Task 3 · Neural Networks, explained

> **In one sentence:** we train two small neural networks, a basic one (**Network A**) and a deeper one (**Network B**), on the same hero-vs-villain problem as Task 1, then rank all five models together. The deeper network does **not** help, and **KNN from Task 1 stays the overall winner**.

Read [01_data_preparation.md](01_data_preparation.md) and [02_task1_classification.md](02_task1_classification.md) first: this task uses **Clean Set B** and the same metric (Macro-F1).

---

## 1. The two networks

Both are **MLPs** (multi-layer perceptrons, i.e. plain feed-forward networks) built with TensorFlow/Keras:

| | Network A · Basic | Network B · Deeper |
|---|---|---|
| Layers | 6 inputs → **8** ReLU → 1 sigmoid | 6 inputs → **16** ReLU → **8** ReLU → 1 sigmoid |
| Trainable parameters | **65** | **257** |

### How a network like this works
- Each **neuron** takes a weighted sum of its inputs, adds a bias, and passes the result through an **activation function**.
- **ReLU** (`max(0, x)`) in the hidden layers lets the network learn non-linear patterns.
- The single **sigmoid** output squeezes the result into 0–1, which we read as the **probability that the character is a Villain**.
- **Decision rule:** probability ≥ 0.5 → Villain (1), otherwise Hero (0).

### Where the parameter counts come from
Each connection is a weight, and each neuron also has a bias.
- **A:** 6×8 + 8 = 56 (hidden layer), plus 8×1 + 1 = 9 (output), giving **65**.
- **B:** 6×16 + 16 = 112, plus 16×8 + 8 = 136, plus 8×1 + 1 = 9, giving **257**, about 4× as many.

![G12 · Architectures](../figures/G12_architectures.png)

G12 is the only graph not made by code; it's a drawn diagram (an SVG version is in `figures/`).

**Not allowed by the brief:** dropout, extra layers or neurons, class weights, resampling, changing the settings, or tuning on test.csv.

---

## 2. Step 1 · Split train.csv into "fit" and "validation"

A network trains for many rounds (**epochs**), and we need to know *when to stop*. That needs data the network isn't learning from but that also isn't test.csv. So train.csv is split once:

```python
X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
```

| Part | Rows | Heroes | Villains | % villains |
|---|---|---|---|---|
| fit (80 % of train.csv) | 732 | 470 | 262 | 35.8 |
| validation (20 % of train.csv) | 184 | 118 | 66 | 35.9 |
| test.csv | 225 | 137 | 88 | 39.1 |

`stratify=y` keeps the hero/villain ratio the same in both parts.

---

## 3. Step 2 · Fill and scale

```python
prep = Pipeline([("imputer", SimpleImputer(strategy="median")),
                 ("scaler", StandardScaler())]).fit(X_fit)
```

The medians and the scaling are **fitted on the 80 % fit part only**, then *applied* to validation and test. Networks train much better when the inputs are on a similar scale (around mean 0, standard deviation 1).

---

## 4. Step 3 · Training settings (Table T9)

Both networks use **exactly the same settings**. Only the hidden layers differ.

| Setting | Value | What it means |
|---|---|---|
| Seed | `tf.keras.utils.set_random_seed(42)` | the same random starting weights every run |
| Loss | binary cross-entropy | punishes confident wrong probabilities heavily |
| Optimizer | Adam, learning rate 0.001 | how the weights are nudged after each batch |
| Batch size | 32 | weights update after every 32 characters |
| Max epochs | 200 | at most 200 passes over the fit data |
| Early stopping | watch `val_loss`, patience 15, restore best weights | stop if validation loss hasn't improved for 15 epochs, then roll back to the best epoch |
| Threshold | 0.5 | probability ≥ 0.5 → Villain |

### Making it repeatable
Neural network training involves randomness: the starting weights and the order of the batches. We:
- call `tf.config.experimental.enable_op_determinism()` so TensorFlow's operations always give the same result, and
- **rebuild each network from seed 42 immediately before it trains**, so both start from the same random state.

Re-running the notebook gives identical numbers (on the same machine and operating system).

### What happened during training

| | Epochs run | Best epoch | Lowest validation loss |
|---|---|---|---|
| Network A | 166 | **151** | **0.621** |
| Network B | 72 | **57** | 0.633 |

Network A kept improving slowly for a long time. Network B peaked much earlier, and its best is *worse* than A's.

---

## 5. Reading the loss curves (G13, G14)

A loss curve plots training loss and validation loss per epoch:

| Pattern | Meaning |
|---|---|
| both fall, then flatten together, and stay high | **underfitting**: the model can't find more signal |
| training keeps falling while validation **rises** | **overfitting**: the model memorises the fit data |
| both fall, flatten together, and stay low | good fit |

**G13 · Network A:** both curves fall fast in the first ~20 epochs, then flatten at about **0.62–0.63** and stay close together, with no rising validation curve. That's a good fit with **mild underfitting**: the network learned what little the six scores offer. For scale, a model that always predicts the 36 % villain rate scores about 0.65.

**G14 · Network B:** after epoch 57, training loss keeps falling (0.619 → 0.610) while validation loss creeps **up** (0.633 → 0.635), a small sign of overfitting. Early stopping caught it and restored the epoch-57 weights.

![G13](../figures/G13_loss_network_a.png) ![G14](../figures/G14_loss_network_b.png)

---

## 6. Step 5 · Results (Table T10)

| Network | Split | Accuracy | Macro-F1 | Log loss |
|---|---|---|---|---|
| A | train (fit part) | 0.653 | 0.494 | — |
| A | validation | 0.636 | 0.460 | 0.621 |
| A | **test** | 0.618 | **0.455** | 0.682 |
| B | train (fit part) | 0.661 | 0.485 | — |
| B | validation | 0.625 | 0.422 | 0.633 |
| B | **test** | 0.600 | **0.421** | 0.675 |

**What log loss tells us:** it scores the *probabilities*, not just the 0/1 predictions. The reference is a "no-information" model that always predicts the fit part's villain rate (0.358): it gets **0.653** on validation and **0.672** on test. Both networks are only slightly better on validation and slightly **worse** on test, so their probabilities carry very little information.

### Per class on test.csv

| Network | Class | Precision | Recall | F1 |
|---|---|---|---|---|
| A | Hero | 0.621 | 0.956 | 0.753 |
| A | Villain | 0.571 | **0.091** | 0.157 |
| B | Hero | 0.610 | 0.949 | 0.743 |
| B | Villain | 0.417 | **0.057** | 0.100 |

### G15 · Confusion matrices

| | Heroes correct (of 137) | Villains caught (of 88) |
|---|---|---|
| Network A | 131 | **8** |
| Network B | 130 | **5** |

Both networks call nearly everyone a hero. Like the Decision Tree, they mostly fall back on the majority class.

![G15](../figures/G15_confusion_networks.png)

---

## 7. Step 6 · Comparing

### Network A vs Network B
Rule: B "improves results" only if its test Macro-F1 is **at least 0.01 higher**. Overfitting means train − test Macro-F1 > 0.10, or validation loss rising while training loss falls.

| | Train Macro-F1 | Test Macro-F1 | Gap | Overfits by gap rule? |
|---|---|---|---|---|
| Network A | 0.494 | 0.455 | 0.040 | no |
| Network B | 0.485 | 0.421 | 0.064 | no |

B − A = **−0.033**, so **the deeper network did NOT improve results.**

### All five models on test.csv (Table T11, G16)
Rank by test Macro-F1; a gap under 0.01 would be broken by villain recall (it never was).

| Rank | Model | Test accuracy | **Test Macro-F1** | Villain recall | Beats Baseline? |
|---|---|---|---|---|---|
| 1 | **KNN** | 0.573 | **0.526** | 0.330 | yes |
| 2 | Network A | 0.618 | 0.455 | 0.091 | yes |
| 3 | Network B | 0.600 | 0.421 | 0.057 | yes |
| 4 | Decision Tree | 0.560 | 0.408 | 0.068 | yes |
| 5 | Baseline | 0.609 | 0.378 | 0.000 | — |

On **accuracy** all five sit within 0.06 of each other (0.56–0.62), and the Baseline and networks look good just by saying "Hero". **Macro-F1** separates them clearly, and KNN is the only model noticeably better than guessing at finding villains.

![G16](../figures/G16_final_comparison.png)

Fairness note: the Decision Tree and KNN learned from all 916 rows of train.csv, while the networks learned from 732 (the other 184 were needed for early stopping).

---

## 8. The answers (Q9–Q12), in short

**Q9 · Did B beat A by ≥ 0.01?** **No.** 0.421 vs 0.455, which is 0.033 *lower*. The scores carry little signal, so extra capacity has nothing more to learn. With 257 weights and 732 rows, B starts fitting noise sooner (training loss falls after epoch 57 while validation loss rises).

**Q10 · Over- or underfitting? Best epoch?** Neither overfits by the Macro-F1 rule (gaps 0.040 and 0.064). The curves show **mild underfitting**: both losses flatten around 0.62–0.63, only a little below the 0.65 no-information level. B has a small overfitting tail that early stopping removed. Best epochs: **151 (A)** and **57 (B)**.

**Q11 · Did either network beat the Tree and KNN?** Both beat the **Decision Tree** (0.408): A by +0.047, B by +0.013. Neither beat **KNN** (0.526): A is 0.071 behind and B 0.105 behind.

**Q12 · Two limitations**
1. **The six scores are weak, noisy evidence of alignment.** Being a hero or villain comes from the story, not from power level, and many unknown scores were recorded as 0 (86 train characters were dropped). Even the best model finds only a third of villains.
2. **The data is small and imbalanced.** There are 916 training and 225 test characters, with only 88 test villains, so a few changed predictions move the scores noticeably. The networks are judged on one 80/20 split and one seed, and with no class weights or resampling allowed, every model leans towards "Hero".

---

## 9. Key ideas to remember

- **Validation data decides when to stop; test data is only for the final score.**
- **Early stopping** keeps the best epoch and prevents runaway overfitting.
- **More capacity doesn't help when the inputs carry little signal.**
- **Look at log loss and villain recall**, not just accuracy.
- **Reproducibility needs effort:** seeds, op determinism, and rebuilding right before training.

---

## 10. Running it yourself

Open `notebooks/04_task3_neural_net.ipynb` (or the full `superhero_project.ipynb`) in VS Code, choose the `.venv` kernel and click **Run All**. Task 3 reads `results/task1_test.json`, so run Task 1 first if that file is missing.

**Expect slightly different numbers on Windows.** TensorFlow's arithmetic differs a little between Windows and Linux, so the training path and best epochs change. In the Windows `.venv`, Network A scores about 0.442 and Network B about 0.498 (vs 0.455 and 0.421 in the report). The report was produced in WSL with the `shih` kernel; use that for the exact numbers, and don't overwrite the submitted notebook with a Windows run.
