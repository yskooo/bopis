# Aaron's Presenter Script — Implementation Procedure & Chapter 4

> **How to use this script:** Keep the slides clean on screen (no bottom note clutter) while you deliver these exact explanations out loud. Total speaking time is roughly **3 to 3.5 minutes** across Slides 5–9.

---

## Slide 5: Implementation Procedure *(~55 seconds)*

> *"Thank you. Moving into our Implementation Procedure, this slide summarizes how we ran our experiment in five clear steps—and importantly, all tuning happens **once offline before deployment**, so live users chatting with the AI experience zero extra waiting overhead.*
>
> *First, in Step 1, we profiled our workstation—an AMD Ryzen 5 5600G with an NVIDIA GTX 1660 SUPER 6 GB GPU and 16 GB RAM running Qwen2.5-1.5B-Instruct locally via `llama.cpp`—filtering our search space down to **192 valid configurations** that fit safely inside 6 GB of VRAM and RAM. We calibrated idle GPU power directly using NVIDIA NVML hardware counters—meaning our energy values are real physical measurements, not software estimates.*
>
> *For our evaluation workload of 500 prompts, it is a balanced combination of **Databricks Dolly 15k** and four other independent NLP datasets. Specifically, 60% (300 prompts) come from Dolly 15k covering eight task types, while the remaining 40% (200 prompts) expand into four unseen public benchmarks—**Natural Questions** (60), **TriviaQA** (60), **CNN/DailyMail** (50), and **SQuAD 2.0** (30)—to prevent single-dataset bias.*
>
> *In Step 2, we ran the unoptimized `F16` default configuration across all 500 prompts as our reference baseline. Then, in Steps 3 and 4, we gave both BOPIS and Random Search an equal budget of 30 evaluations on a 50-prompt Dolly subset—meaning those 200 external prompts were never touched during search. Instead of guessing blindly, BOPIS combines 10 random seeds with 20 surrogate-guided steps, a Safety Gate to block risky setups, and Pareto filtering to protect speed and quality while lowering energy. Finally, in Step 5, both winning setups were tested across all 500 prompts and evaluated using paired Wilcoxon Signed-Rank tests."*

---

## Slide 6: Results & Discussion (SOP 1) — Random Search Baseline *(~40 seconds)*

> *"Now let's move into **Chapter 4: Results and Discussion**, strictly following our three Statement of the Problem questions.*
>
> *Starting with **SOP 1**, here is the performance profile of the Random Search baseline across all 500 prompts. Out of its 30 blind trials, Random Search found its best pick at Iteration 16—selecting `Q4_K_M` 4-bit quantization and offloading all 28 layers to the GPU. This brought energy down to **81.05 Joules** per prompt (`1.03 J/token`), generation speed to **91.64 tokens/sec**, and BERTScore F1 to **0.1406**.*
>
> *However, look closely at the highlighted row and the chart on the right: because Random Search samples blindly without modeling parameter interactions, it allocated only **2 CPU threads** and batch size 2. That left our 6-core Ryzen processor severely under-used at just **20.56% utilization**, bottlenecking prompt preparation before tokens could stream on the GPU."*

---

## Slide 7: Results & Discussion (SOP 2) — BOPIS Performance & Indicators *(~45 seconds)*

> *"Moving to **SOP 2**, BOPIS resolved that hardware bottleneck. At Iteration 13, it discovered our winning configuration `x*`, pairing 4-bit `Q4_K_M` quantization with **4 CPU threads** and batch size 1.*
>
> *As shown in the bar charts on the left and the scorecard on the right, relative to the unoptimized `F16` default (`311.15 J` and `35.25 tok/s`):*
> * *First, BOPIS slashed energy consumption by **74.63%** down to **78.95 Joules**—nearly a 4-fold reduction, easily passing our 15% goal.*
> * *Second, speed jumped **2.66 times faster** to **93.70 tokens/sec**, surpassing our 95% retention target.*
> * *Third, semantic quality retained **95.05%** (`0.1433` vs `0.1508` F1).*
>
> *Notice that `95.05%` is 2.95 points shy of our strict `98%` engineering cutoff, which is why we transparently classify the formal verdict as **Partial Optimization** (2 of 3 strict targets met). However, running a paired Wilcoxon check against the default gave **`p = 0.329`**, confirming there is no statistically significant drop in overall answer quality."*

---

## Slide 8: Results & Discussion (SOP 2 Process) — Convergence, ROI & Safety *(~40 seconds)*

> *"Looking deeper at how BOPIS searched on Figure 4.1: note that this convergence curve tracks **feasible configurations only**, filtering out smaller 0.5B models below 75 Joules that failed the quality floor.*
>
> *Visually, the teal BOPIS curve dropped steadily and locked onto its optimal feasible setting by **Iteration 13** (`77.09 J` on the calibration set), whereas orange Random Search wandered and didn't settle until **Iteration 16** (`81.45 J`)—giving BOPIS a **23% Sample Efficiency gain (`SER = 1.23`)**.*
>
> *On the right, three practical takeaways for IT deployment: First, all upfront energy spent on calibration (`4,401.5 J`) pays itself back after serving just **19 user prompts**. Second, Leave-One-Out validation confirmed our Gaussian Process accurately mapped the energy surface with an **$R^2$ of `0.9366`** and **`7.51%` error**, beating our 10% limit. And third, our Safety Gate screened out risky setups with **`93.3%` accuracy**—blocking 23 out of 24 failing runs."*

---

## Slide 9: Results & Discussion (SOP 3) — Comparison & Precision Variants *(~50 seconds)*

> *"Finally, for **SOP 3**, this table shows our inferential Wilcoxon Signed-Rank test comparing BOPIS against Random Search across all seven variables over the 500 paired prompts.*
>
> *BOPIS outperformed Random Search with high statistical significance (`p < 0.001`) in **Total Energy** (`-2.6%`), **Energy per Token** (`-3.7%`), **Inference Speed** (`+2.2%`), and **Memory Footprint** (`110 MB lighter`). Crucially, **BERTScore Quality stayed statistically tied (`p = 0.1256`)**—proving zero significant quality loss.*
>
> *Why did BOPIS win both energy and speed simultaneously? Assigning **4 CPU threads with Batch 1** increased CPU engagement (`39.01%` vs `20.56%`) to digest incoming prompts faster and cut GPU idle waiting time. Because **Energy equals Power times Time**, finishing queries faster directly reduced total energy while accelerating output.*
>
> *And on the right chart, looking across precision variants on the 50-prompt same-basis set: stepping down from heavy 16-bit `F16` (`356.8 J`) to 8-bit `Q8_0` (`102.3 J`) and 4-bit `Q4_K_M` (`77.1 J` at `97.5 tok/s`) reduced subset energy by **78.4%** while boosting speed **2.54×**, because smaller quantized weights drastically reduce VRAM memory-bus traffic on a 6 GB GPU. Thank you, I will now pass the floor for Chapter 5."*
