# BOPIS Final Defense Q&A Scriptsheet

> **How to use this during the defense:** Read the **"Say This:"** block out loud in natural plain English—every spoken script includes an everyday analogy for IT panelists. Only look at **Backup Proof** underneath if a panelist specifically asks for formulas, exact decimals, or RRL authors.

---

## Quick Question Finder

### Part A — System Basics
1. [What is your thesis in 30 seconds?](#q1)
2. [How does BOPIS optimize energy without changing the LLM?](#q2)
3. [In live chat, does BOPIS re-search on new prompts or "drift"?](#q3)

### Part B — Statement of the Problem: "How Did You Get Those Numbers?"
4. [Energy: How did you measure Joules (J) and Joules per Token (J/tok)?](#q4)
5. [Speed: How did you measure Inference Speed (tokens/sec)?](#q5)
6. [Quality: How did you measure BERTScore F1—and why are scores around 0.14?](#q6)
7. [Resources: How did you get CPU%, GPU%, Memory MB (and Appendix N/A)?](#q7)
8. [SOP 2 Formulas: How did you compute EIR, SRR, QRR, SER, and 19 Prompts?](#q8)
9. [SOP 3 Stats & Precision: Why Wilcoxon + Effect Size r, and F16 vs Q8_0 vs Q4_K_M?](#q9)

### Part C — "Why Didn't You...?" & Results Pushback
10. [Why Random Search as baseline, and where exactly did BOPIS beat it?](#q10)
11. [Why didn't you hit the 98% QRR guardrail (95.05% / Partial)?](#q11)
12. [Why didn't you swap x* to Q8_0 or 256 tokens after seeing 95.05%?](#q12)
13. [Why 5 datasets & 500 prompts—and why not add more evals?](#q13)
14. [Why does BOPIS cost more computation upfront?](#q14)
15. [Why didn't you test bigger 7B+ models, cloud AI, or image generation?](#q15)

### Part D — Weaknesses, Audit Trail & Scrutiny Defense
16. [What are BOPIS's weaknesses and Chapter 5 recommendations?](#q16)
17. [Why GP error 14.48% vs. 7.51%—and didn't GPU offloading slow down?](#q17)
18. [If a panelist asks: "Did you make up these numbers, or can you prove they came from real runs?"](#q18)
19. [If a panelist asks: "Didn't BOPIS only save energy by writing shorter replies at 128 tokens?"](#q19)
20. [If a panelist asks: "How did you come up with cutoffs like 33.49 tok/s and 77.09 J vs. 78.95 J?"](#q20)

---

## Part A: System Basics

<a id="q1"></a>
### 1. "In 30 seconds, what is your thesis?"

* **Say This:**
  > *"Our thesis solves a practical problem: people want to run AI locally on their own computers for privacy, but default settings waste electricity and run slowly. So we built **BOPIS**, an automatic setup tuner. Before you start chatting, BOPIS searches hardware settings once and locks in the best configuration. On a regular GTX 1660 SUPER PC, BOPIS cut GPU energy by nearly **75%**, ran **2.66 times faster**, and kept answer quality practically the same. Think of it like tuning a car once before a trip so every kilometer afterward uses a quarter of the fuel and goes twice as fast."*
* **Backup Proof:** `74.63%` energy reduction (`311.15 J → 78.95 J`), `2.66×` speedup (`35.25 → 93.70 tok/s`), `95.05%` quality retention (`p = 0.329` vs. default), `19`-prompt break-even.

---

<a id="q2"></a>
### 2. "How does BOPIS optimize energy without changing the LLM?" *(Sir Violeta)*

* **Say This:**
  > *"BOPIS never touches or retrains the AI's weights. Instead, it optimizes **how the computer runs the AI** across six runtime knobs—model size, precision, GPU layers, response token cap, batch size, and CPU threads. Simply put, imagine adjusting the graphics and thread settings in a PC game menu before playing—you aren't reprogramming the game, just finding the sweet spot where your PC runs smoothly without wasting electricity. Instead of guessing all 192 combinations, BOPIS runs 10 starter trials, builds a Gaussian Process map to zoom in on low-energy settings, screens bad setups with a Safety Gate, and picks the lowest-energy winner passing our speed and quality rules."*
* **Backup Proof:** `192` feasible configs fit inside `6.0 GB` VRAM / `15.3 GB` RAM; `30` trials (`10` seeds + `20` BO steps) converged at Iter `13`; **RRL:** Jones et al. (1998), Snoek et al. (2012), Shahriari et al. (2016), Bast et al. (2024), Zhou et al. (2024).

---

<a id="q3"></a>
### 3. "In live chat, does BOPIS re-search on new prompts or 'drift'?" *(Sir Violeta, Sir Leo, Sir Nino)*

* **Say This:**
  > *"No weight drifting happens at all because BOPIS never edits the model itself. Also, all optimization happens **once offline before deployment**, so when a human types any free-form prompt in our live UI, it answers immediately using the winning setup with zero extra waiting. It's like tuning a sound system once before a concert—anyone can step up to the mic right away. When our dashboard scores a live chat without an answer key, it matches the prompt against our Q&A pool and honestly flags out-of-context inputs as low-confidence instead of faking a score."*
* **Backup Proof:** Offline calibration (**Wilkins et al., 2024**); `ReferenceRetriever` in `ui_server.py` matches `prompt.strip()` and flags low-similarity inputs.

---

## Part B: Statement of the Problem — "How Did You Get Those Numbers?"

<a id="q4"></a>
### 4. "Energy: How did you measure Joules (`J`) and Joules per Token (`J/tok`)?" *(SOP 1 & SOP 2)*

* **Say This:**
  > *"We read energy straight from the graphics card's built-in hardware energy counter using **NVIDIA NVML**—not a software guess. First, we load the AI server once before the timer starts so one-time startup loading never taints prompt measurements. Then, for every single prompt, we read the GPU's exact millijoule odometer right before sending the prompt and right after the last word finishes, and take the difference in Joules.*
  >
  > *For **Joules per Token**, we simply divide that prompt's total Joules by how many tokens the AI wrote. Think of it like checking your electric sub-meter before and after cooking one meal for Total Energy, and then dividing by the number of servings for Energy per Token."*
* **Backup Proof:** `nvmlDeviceGetTotalEnergyConsumption` (`energy_method = "nvml_energy_counter"`, `(end_mJ - start_mJ) / 1000.0` in `sampler.py`), cross-checked by 100 ms trapezoidal `(P_t - P_idle)` integration with 60 s idle baseline; `J/token = E_prompt / n_generated_tokens` (`metrics.py`). **RRL:** Niu et al. (2025 — *TokenPowerBench*), Schwartz et al. (2020), Yan et al. (2025).

---

<a id="q5"></a>
### 5. "Speed: How did you measure Inference Speed (`tokens/sec`)?" *(SOP 1 & SOP 2)*

* **Say This:**
  > *"Once the AI server is warmed up, we send one prompt at a time over local HTTP with greedy deterministic decoding and prompt caching turned off—so no prompt gets an unfair shortcut from an earlier prompt. We start a high-precision stopwatch when the prompt goes out, stop it the millisecond the full reply finishes, and divide **total generated tokens by elapsed seconds**. Simply put, it's a strict stopwatch measuring words produced per second from the moment you hit Enter until the reply completes."*
* **Backup Proof:** `tokens_per_s = n_generated_tokens / wall_s` using `time.perf_counter()` around `llama-server` `/completion` (`temperature=0.0`, `top_k=1`, `seed=0`, `cache_prompt=False` in `llama_server.py` & `measure.py`).

---

<a id="q6"></a>
### 6. "Quality: How did you measure `BERTScore F1`—and why are numbers around `0.14` (or even negative)?" *(SOP 1 & SOP 2)*

* **Say This:**
  > *"We ran quality scoring completely **offline after all energy tests finished**, so the scoring model never added extra CPU or GPU power to our energy results. For each prompt, we compared the AI's reply against the dataset's reference answer using **BERTScore F1** (`roberta-large`), which compares meaning rather than requiring word-for-word matches.*
  >
  > *Now, why do those F1 scores sit around `0.14` instead of `0.85`, and why are a few trivia answers slightly negative? Because raw BERTScore gives even unrelated sentences around `0.80`—making it way too easy to pass a 98% quality rule. So we turned on **baseline rescaling**, which shifts random-chance wording down to `0.0` and stretches true quality differences clearly around `0.14 to 0.30`. Think of grading on a strict curve where copying words by luck gets zero, so any real drop in meaning immediately stands out."*
* **Backup Proof:** Offline `bert_score` (`roberta-large`, layer `17`, `rescale_with_baseline=True`, CPU, in `bertscore.py`); Default mean `0.1508`, BOPIS `0.1433`, RS `0.1406`. **RRL:** Zhang et al. (2020 — *BERTScore*).

---

<a id="q7"></a>
### 7. "Resources: How did you get `CPU%`, `GPU%`, `Memory MB`—and why do Appendix B.1 search rows say `N/A`?" *(SOP 1 & SOP 2)*

* **Say This:**
  > *"While each prompt was running, a background telemetry thread snapped a system reading **every 100 milliseconds—10 times per second**. For **GPU utilization**, we averaged NVIDIA NVML's active GPU percentage across those snapshots. For **CPU utilization**, we measured Windows kernel processor times before and after each reply. And for **Memory**, we averaged the system RAM used in megabytes across those 100-millisecond snapshots—just like recording Task Manager 10 times a second during the run.*
  >
  > *As for why Appendix B.1's 30 search rows say `N/A` for CPU, GPU, and RAM: during quick tuning search, BOPIS only needs Energy, Speed, and Quality to rank candidates. Complete 7-metric resource logging ran across all 500 final validation prompts, and we left search rows honestly blank rather than fabricating values."*
* **Backup Proof:** `TelemetrySampler` (`DEFAULT_INTERVAL_S = 0.1`, `sampler.py`); NVML `utilization()` (`gpu%`), Windows `kernel32` `cpu_times` (`cpu%`) & `memory_info().used_mib` (`MB`); proxy `evaluate_on_proxy` vs. `B1_performance_comparison.csv`.

---

<a id="q8"></a>
### 8. "SOP 2 Formulas: How did you compute `EIR`, `SRR`, `QRR`, `SER`, and `19` Prompts?"

* **Say This:**
  > *"Every SOP 2 indicator compares BOPIS directly against the unoptimized `F16` default (`311.15 J` and `35.25 tok/s`):*
  > * ***EIR (Energy Improvement):*** *How much energy we saved—`(311.15 - 78.95) ÷ 311.15`, which equals **74.63% reduction**.*
  > * ***SRR (Speed Retention):*** *How fast we are compared to default—`93.70 ÷ 35.25`, which equals **265.79%** (2.66 times faster).*
  > * ***QRR (Quality Retention):*** *How much quality we kept—`0.1433 ÷ 0.1508`, which equals **95.05%**.*
  > * ***SER (Sample Efficiency):*** *Random Search took 16 steps to find its best pick while BOPIS took 13, so `16 ÷ 13 = 1.23` (23% faster discovery).*
  > * ***Break-Even (`19` prompts):*** *We divided total upfront search energy (`4,401.5 J`) by the energy saved per question (`232.2 J`), giving **19 prompts** to completely pay back setup cost.*
  >
  > *Think of those five numbers as: 75% electricity discount, 2.66× faster delivery, 95% of original quality, 23% faster shopping, and paying back your membership fee on your 19th order."*
* **Backup Proof:** Exact formulas in `metrics.py` (`energy_improvement_ratio`, `speed_retention_ratio`, `quality_retention_ratio`, `sample_efficiency_ratio`, `amortization`).

---

<a id="q9"></a>
### 9. "SOP 3 Stats & Precision: Why Wilcoxon + Effect Size `r`, and how did you compare `F16`, `Q8_0`, `Q4_K_M`?"

* **Say This:**
  > *"For comparing Random Search vs. BOPIS, we used the **Wilcoxon Signed-Rank Test** instead of a standard t-test for two reasons: first, energy and prompt lengths are skewed—not a clean bell curve—and second, **both methods answered the exact same 500 prompts**, making them matched pairs (`N = 1,000` observations). When `p < 0.05`, the difference isn't luck; and **effect size `r`** shows how large that improvement really is in practice—big for speed (`0.46`) and CPU use (`0.61`), modest for energy (`0.20`), and negligible for quality (`0.05`, `p = 0.1256`).*
  >
  > *For **F16, Q8_0, and Q4_K_M** precision scaling, remember neither BOPIS nor Random Search picked `Q8_0` for the 500-prompt final round—so to compare all three precisions fairly on the exact same hardware basis (`1.5B, batch 1, 4 CPU threads, full GPU offload`), we plotted them on the matched 50-prompt calibration set (`356.8 J` → `102.3 J` → `77.1 J`), alongside our 500-prompt F16 vs. Q4_K_M validation."*
* **Backup Proof:** `stats.py` (`wilcoxon`, `alpha = 0.05`, tie-corrected `z`, `r = |z| / sqrt(1000)`): Energy `p = 2.60e-10`, J/tok `p = 6.85e-12`, Speed `p = 4.87e-48`, Quality `p = 0.1256`, CPU `p = 1.85e-83`, GPU `p = 4.93e-13`, RAM `p = 6.87e-15`; precision rows in `B2_configuration_evaluation.csv` & `search_reference`. **RRL:** Field (2018), Carrasco et al. (2020).

---

## Part C: "Why Didn't You...?" & Results Pushback

<a id="q10"></a>
### 10. "Why Random Search as baseline, and where exactly did BOPIS beat it?" *(Sir Violeta & Ma'am Alet)*

* **Say This:**
  > *"Random Search is the impartial gold standard—same 30-trial budget and same hardware rules, just without BOPIS's prediction map. Think of Random Search as throwing 30 darts blindfolded, while BOPIS uses a heat map. Both found 4-bit compression (`Q4_K_M`) and full GPU offloading, but Random Search stopped at only **2 CPU threads**, leaving the CPU under-used at 20.56% and stalling prompt preparation. BOPIS found **4 CPU threads with batch size 1**, converging faster at Iteration 13 vs. 16 and statistically beating Random Search in energy, speed, and RAM with tied quality."*
* **Backup Proof:** `78.95 vs 81.05 J` (`-2.59%`), `0.99 vs 1.03 J/tok` (`-3.72%`), `93.70 vs 91.64 tok/s` (`+2.25%`), `11,547 vs 11,658 MB` (`-110 MB`). **RRL:** Bergstra & Bengio (2012), Bast et al. (2024).

---

<a id="q11"></a>
### 11. "Why didn't you hit the 98% QRR guardrail (`95.05%` / `Partial`)?" *(Sir Violeta & Ma'am Alet)*

* **Say This:**
  > *"Strictly against our pre-set 98% cutoff, BOPIS landed at **95.05%**—about 3 points shy—so our system honestly labels it **Partial Optimization** rather than hiding the gap. In plain terms, across **70% of our test**—normal chat (Dolly) and news summaries (CNN/DailyMail)—BOPIS actually scored **higher than default at 103.36%**. The small dip came solely from the 30% short 1-to-3-word trivia questions (`SQuAD, NQ, TriviaQA`), because capping replies at 128 tokens kept answers concise—like answering in a tweet instead of a paragraph—which automated matching scores lower. Crucially, paired statistical testing vs. default showed **no significant quality loss (`p = 0.329`)**."*
* **Backup Proof:** Search QRR `114.15%`; 500-prompt QRR `95.05%` (95% CI `88.70%–101.65%`); Dolly+CNN `n=350` = `103.36%`, Factoid QA `n=150` = `-0.0372 vs +0.0044`; `37.0%` (`185/500`) truncated at `t=128` vs `1.0%` at `t=1024`. **RRL:** Chen et al. (2022 — *BAMBO*), Husom et al. (2024).

---

<a id="q12"></a>
### 12. "Why didn't you swap `x*` to `Q8_0` or `256` tokens after seeing `95.05%`?"

* **Say This:**
  > *"Because changing our winning setup after peeking at the final 500-prompt test would be **moving the goalposts—or data leakage**. You lock in your settings after offline search and report unseen test results honestly. Still, our Pareto table already lists **8-bit `Q8_0` at 128 tokens** as a ready-made runner-up for teams who care more about strict trivia facts than peak energy savings."*
* **Backup Proof:** `B9_xstar_selection.csv` Ranks 4–6 (`Q8_0, t=128`: proxy F1 `0.1443–0.1495` at `97.7–102.5 J`).

---

<a id="q13"></a>
### 13. "Why 5 datasets & `500` prompts—and why not add more evals?" *(Sir Violeta, Ma'am Alet, Sir Nino)*

* **Say This:**
  > *"We actually **already upgraded from 1 dataset to 5 diverse benchmarks**: 300 Databricks Dolly prompts plus 200 unseen prompts from Natural Questions, TriviaQA, CNN/DailyMail, and SQuAD 2.0—keeping **90% of all 500 prompts untouched during tuning**. And why not expand from 500 to 750 or 1,000? Two clear reasons: First, because every condition tested the exact same 500 prompts, our statistical tests already reached extreme certainty—so adding more prompts from the same mix still averages ~95% and changes nothing. Second, this wasn't a simulation: our single physical run executed **4,350 real GPU inferences** and took **3 hours and 21 minutes** straight on a consumer PC."*
* **Backup Proof:** `sample_500.csv` (`300` Dolly, `60` NQ, `60` Trivia, `50` CNN, `30` SQuAD); proxy `50` (`29` Dolly, `21` external) leaves `450` unseen; `wall_seconds = 12,050.77` (`3.35 h`). **RRL:** Demšar (2006), Abu-Shaira & Shi (2025).

---

<a id="q14"></a>
### 14. "Why does BOPIS cost more computation upfront?" *(Sir Nino)*

* **Say This:**
  > *"That extra work happens **once during setup**, never during live chat. Think of it like buying a tiny ₱0.02 coffee for your setup mechanic—our 30-step calibration spent `4,401.5 J` upfront (under two centavos of electricity) and saves `232.2 J` on every question afterward, completely paying back its setup energy after just **19 prompts**."*
* **Backup Proof:** `4,401.49 J` (`₱0.018` at ₱14.35/kWh); break-even = `19` prompts (`metrics.json`). **RRL:** Wang et al. (2023), Wilkins et al. (2024).

---

<a id="q15"></a>
### 15. "Why didn't you test bigger 7B+ models, cloud AI, or image generation?"

* **Say This:**
  > *"Our thesis focuses on **text AI running on everyday consumer PCs**. Our test machine has 6 GB of GPU memory, so hardware limits keep local tests to compact 0.5B and 1.5B models that run natively inside 6 GB without choking into slow RAM. We excluded cloud AI because we can't plug hardware energy counters into external cloud servers, and excluded image generation because comparing words-per-second text writers to pixel painters mixes completely different engines—making both great Chapter 5 Future Work."*
* **Backup Proof:** `manifest.json` (`GTX 1660 SUPER 6.0 GB VRAM`, `15.3 GB RAM`, `qwen2.5-0.5b` & `1.5b`, `192` feasible setups). **RRL:** Dettmers et al. (2022), Zhou et al. (2024).

---

## Part D: Weaknesses, Audit Trail & Scrutiny Defense

<a id="q16"></a>
### 16. "What are BOPIS's weaknesses and Chapter 5 recommendations?" *(Ma'am Alet)*

* **Say This:**
  > *"We report four honest limitations in Chapter 5: First, 128-token capping and 4-bit compression dipped on brief factual trivia—so adding Exact Match checks or `Q8_0` helps factoid tasks. Second, at 3.35 hours per physical run, we used one search seed (`seed 0`), so multi-seed repeats are recommended next. Third, NVML reads GPU energy directly rather than whole-PC wall power. And fourth, expanding device support to AMD GPUs and Apple Silicon would generalize BOPIS further."*
* **Backup Proof:** Slide 11 (*Recommendations*) and `metrics.json` (`repeats: n=1`, `wall_seconds = 12,050.77`, `energy_scope = "gpu_only"`).

---

<a id="q17"></a>
### 17. "Why GP error `14.48%` vs. `7.51%`—and didn't GPU offloading slow down?"

* **Say This:**
  > *"Two quick teammate clarifications: First, `14.48%` only scores the 20 **blind exploration probes** where BOPIS tested uncharted spots—guessing blind spots naturally looks noisier. Under standard **Leave-One-Out validation** across all 30 tested points, our predictor achieved **`7.51%` error** (passing our `<10%` goal) and **`93.66%` fit accuracy**, while our Safety Gate blocked **23 out of 24 failing runs**. Second, that old `0.28×` slow speed note came from an outdated 2 GB laptop proposal—on our real **6 GB GTX 1660 SUPER**, GPU offloading ran **2.66× faster** (`35.25 → 93.70 tok/s`)."*
* **Backup Proof:** `surrogate_loo` (`NPE = 7.51%`, `R² = 0.9366`, `reliable = true`) vs. `surrogate_reliability` (`n = 20`, `NPE = 14.48%`, `UCR = 100%`) in `metrics.json`.

---

<a id="q18"></a>
### 18. If a panelist scrutinizes: "How do we know these outputs aren't made up or estimated?"

* **Say This:**
  > *"We actually expect and welcome that check, Sir/Ma'am! We did **not** type or estimate any summary number by hand. Our workstation logged **4,350 real AI replies**—every prompt's actual generated text alongside its hardware energy counter reading, response time, and CPU/GPU/RAM snapshots—inside `raw/generations.jsonl` and `docs/chapter4_data/`.*
  >
  > *When our tables say **78.95 Joules** or **93.70 tokens/sec**, Python simply averaged all 500 measured rows for that setting. In fact, if you'd like to verify live right now, we can open **Appendix Tables B.3 through B.6** and trace Prompt #1 (`93.77 J`, `112.02 tok/s`) straight up to the slide summary!"*
* **Backup Proof:** Open `runs/20261107T125343Z_real-full/raw/generations.jsonl` (`4,350` logged completions, each tagged `"energy_method": "nvml_energy_counter"`), or `docs/chapter4_data/B3_energy_per_prompt.csv` (`500` rows averaged cleanly into `B8_summary_comparison.csv`).

---

<a id="q19"></a>
### 19. If a panelist scrutinizes: "Didn't BOPIS cheat energy down just by capping replies shorter (`128` vs `1,024` tokens)?"

* **Say This:**
  > *"That's a great question—and our **per-token energy** proves BOPIS didn't cheat by just writing fewer words. While average reply length dropped by **1.6 times** (from `133` tokens to `83` tokens), total energy dropped nearly **4 times**! Why? Because BOPIS cut the energy cost **of every single word generated** by **three-fold**—from `3.00` Joules per token down to `0.99` Joules per token.*
  >
  > *Better yet, even when we keep the **exact same 128-token cap** on both settings in Table B.2, 16-bit `F16` still burns `209 Joules` at `35.7 tokens/sec`, whereas BOPIS drops to `77 Joules` at `97.5 tokens/sec`. So compressing memory traffic with `Q4_K_M`, full GPU offloading, and 4 CPU threads did the real heavy lifting!"*
* **Backup Proof:** `tidy/B3_per_prompt_energy.csv`: Default `mean_tokens = 133.34` (`3.0022 J/tok`, `311.15 J`) vs. BOPIS `mean_tokens = 83.08` (`0.9902 J/tok`, `78.95 J`); `B2_configuration_evaluation.csv` matched `t=128` `F16` (`209.37 J`, `35.74 tok/s`) vs. `Q4_K_M` (`77.09 J`, `97.51 tok/s`).

---

<a id="q20"></a>
### 20. If a panelist scrutinizes: "Where did cutoffs like `S_min = 33.49`, `Q_min`, and `77.09 J vs. 78.95 J` come from?"

* **Say This:**
  > *"Nothing was picked arbitrarily:*
  > * *First, why do you see **77.09 J** on the convergence chart and **78.95 J** in the final results table? Because **77.09 J** was BOPIS's average on the 50-prompt calibration search, while **78.95 J** is that exact same winning config tested across **all 500 prompts** (including 450 unseen ones). Notice Random Search shows the same tiny honest shift: `81.45 J` on 50 prompts vs. `81.05 J` on 500.*
  > * *Second, `S_min` (**33.49 tokens/sec**) is literally just **95% of our measured Default Speed** (`35.25 × 0.95`), and every `Q_min` cutoff in Appendix B.5 is literally **98% of Default's score on that same task type**. Every single cutoff is mechanically calculated straight from Chapter 3's rules!"*
* **Backup Proof:** `metrics.py` (`s_min(default_tps) = default_tps * 0.95 = 33.4918`; `q_min(task) = default_task_f1 * 0.98`); `metrics.json` (`search` vs `500`-prompt `descriptives`).

---

## Part E: Live Demo & Emergency Number Lookup

* **2-Minute Demo Checklist:**
  1. [dashboard/index.html](file:///C:/Aaron/4thyear1stsem/Thesis/bopis/dashboard/index.html) → **Convergence** (Iter 13 vs. 16), **Pareto Front** (`x*` star), and **Wilcoxon table**.
  2. [bopis.html](file:///C:/Aaron/4thyear1stsem/Thesis/bopis/bopis.html) → Run live prompt on `x*`, click **Replay Search**, and test an out-of-context input to show the **low-confidence warning**.
  3. [docs/chapter4_data/](file:///C:/Aaron/4thyear1stsem/Thesis/bopis/docs/chapter4_data/) → Open `B8_summary_comparison.csv` or `B5_quality_per_prompt.csv` if panelists ask to inspect raw logs.

| Quick Number Lookup | Default (`F16, t1024, c4`) | Random Search (`Q4_K_M, t128, b2, c2`) | **BOPIS x* (`Q4_K_M, t128, b1, c4`)** |
| :--- | :---: | :---: | :---: |
| **Energy / Prompt** | `311.15 J` | `81.05 J` | **`78.95 J` (`-74.63%`)** |
| **Energy / Token** | `3.00 J/tok` | `1.03 J/tok` | **`0.99 J/tok`** |
| **Speed** | `35.25 tok/s` | `91.64 tok/s` | **`93.70 tok/s` (`2.66×`)** |
| **Quality (F1)** | `0.1508` | `0.1406` | **`0.1433` (`95.05% QRR`)** |
| **CPU / GPU / RAM** | `34.46% / 84.90% / 14,111 MB` | `20.56% / 78.22% / 11,658 MB` | **`39.01% / 78.96% / 11,547 MB`** |
| **Convergence** | — | Iter `16` | **Iter `13` (`SER = 1.23`)** |
