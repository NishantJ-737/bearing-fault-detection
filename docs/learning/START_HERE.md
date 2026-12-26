# Start Here — Complete Learning Package (Bearing Fault Detection)

Welcome! This learning package teaches you **everything** you need to understand, reproduce, modify, and confidently defend **this exact bearing fault detection repository** — starting from absolute beginner level in mechanical engineering, signal processing, statistics, and machine learning.

> **Integrity & Honesty Rule:** Never memorize scripts blindly or invent personal stories about how code was written. Use this package to *genuinely understand* the physics, math, code, bugs, and experimental results. If an interviewer asks how you built or verified something, be transparent about your learning process and tools used.

---

## Learning Map

| # | Document | What You Learn | Time |
|---|---|---|---|
| **01** | [01_foundations.md](01_foundations.md) | Bearings, fault types, accelerometers, sampling rate, Nyquist, time vs frequency domain | 25 min |
| **02** | [02_signal_processing.md](02_signal_processing.md) | Windows, overlap, RMS, kurtosis, FFT, filtering, resampling, Hilbert envelope, SK, BPFO/BPFI/BSF/FTF, order normalization | 45 min |
| **03** | [03_machine_learning.md](03_machine_learning.md) | Dummy, Random Forest, RBF SVM, scaling, pipelines, CV, calibration, metrics, Wilson CI, data leakage, distribution shift | 45 min |
| **04** | [04_code_walkthrough.md](04_code_walkthrough.md) | Exact directory/module map, line-numbered functions, full journey of `108.mat`, design decisions, major bugs & fixes | 45 min |
| **05** | [05_experimental_results.md](05_experimental_results.md) | Every experiment, confusion matrix, graph, ablation, negative result, test coverage vs ML accuracy, lab vs industry | 35 min |
| **06** | [06_interview_questions.md](06_interview_questions.md) | 30-sec, 2-min, and 5-min pitches + **105 project-specific Q&As** + follow-up traps + realistic mock interview | 60–90 min |
| **07** | [07_practical_exercises.md](07_practical_exercises.md) | 11 hands-on exercises (math, plots, code edits, tests, leakage hunting, CLI runs) with **separate solutions** | 60–120 min |
| **08** | [08_quick_revision.md](08_quick_revision.md) | 1-page cheat sheet: numbers, formulas, bugs, limitations, commands (read 15 min before an interview!) | 10 min |

---

## Study Plans

### 2-Hour Crash Plan (Interview Soon!)
1. **0:00–0:20** — Read [01_foundations.md](01_foundations.md) (focus on bearing parts + 4 fault types + Nyquist).
2. **0:20–0:45** — Skim [02_signal_processing.md](02_signal_processing.md) (RMS, excess kurtosis, FFT, Hilbert envelope, fixed-RPM vs tachometer order tracking).
3. **0:45–1:10** — Read [03_machine_learning.md](03_machine_learning.md) (RF vs SVM, why scaling matters, Protocol A/B/C, leakage).
4. **1:10–1:35** — Read [05_experimental_results.md](05_experimental_results.md) (memorize **why** Protocol C is fake, `0.494` vs `0.757`/`0.773`, `0.014"`, NTN `0%`, negative results).
5. **1:35–1:50** — Practice the **30-sec** & **2-min** pitches in [06_interview_questions.md](06_interview_questions.md) aloud!
6. **1:50–2:00** — Review [08_quick_revision.md](08_quick_revision.md).

### 1-Day Solid Plan (Research Internship Prep)
- **Morning (3 hrs):** Read `01` → `02` → `03` slowly; do Exercises 1–4 from [07_practical_exercises.md](07_practical_exercises.md) on paper without peeking at solutions.
- **Midday (2 hrs):** Open the actual code files alongside [04_code_walkthrough.md](04_code_walkthrough.md) and trace `108.mat` end-to-end; launch `streamlit run app.py` and run `Normal_3` (`100.mat`) + `IR007_3` (`108.mat`).
- **Afternoon (2 hrs):** Study [05_experimental_results.md](05_experimental_results.md) with the PNG charts open in `reports/` and `reports/phase6/figures/`; complete Exercises 5–9.
- **Evening (1 hr):** Do 30 Q&As from [06_interview_questions.md](06_interview_questions.md) + read the Mock Interview aloud; close with [08_quick_revision.md](08_quick_revision.md).

### 3-Day Mastery Plan
- **Day 1 — Physics, Signal Processing & Math:** Deep read of `01_foundations.md` and `02_signal_processing.md`. Run the Python snippets, draw the bearing diagram from memory, complete Exercises 1–3, and inspect `envelope_spectrum_comparison.png` and `sk_profile_training.png`.
- **Day 2 — ML, Codebase & Debugging:** Deep read of `03_machine_learning.md` and `04_code_walkthrough.md`. Read `features.py`, `envelope.py`, `physics_features.py`, `splitting.py`, `models.py`, `persistence.py`, and `predict.py`. Complete Exercises 4–10 (including writing a real unit test and spotting a leakage bug).
- **Day 3 — Results, Defending Limitations & Mock Interview:** Deep read of `05_experimental_results.md`. Complete Exercise 11. Practice the 30-sec, 2-min, and 5-min walkthroughs and answer ALL 105 Q&As in [06_interview_questions.md](06_interview_questions.md) **before** checking answers. Finish with the live CLI + Streamlit demo and [08_quick_revision.md](08_quick_revision.md).

---

## Companion Repository Docs
- Overview & commands: [../../README.md](../../README.md)
- Reproducibility steps: [../reproducibility.md](../reproducibility.md)
- Technical audit: [../audit_report.md](../audit_report.md)
- Scientific validity review: [../research_validity_report.md](../research_validity_report.md)
- Phase 6 ablation report: [../scientific_improvement_report.md](../scientific_improvement_report.md)
- Final principal-engineer verification: [../final_verification_report.md](../final_verification_report.md)
