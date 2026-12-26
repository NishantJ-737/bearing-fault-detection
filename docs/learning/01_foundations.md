# 01 — Foundations (Absolute Beginner Guide)

No mechanical engineering or signal processing background needed! By the end of this guide, you will understand *what* our system listens to and *why* bearing faults show up in numbers.

---

## 1. What Is a Bearing and Why Does It Matter?

Imagine a spinning metal shaft inside an electric motor, fan, car wheel, or wind turbine. If the metal shaft rubbed directly against the stationary metal frame (housing), friction would quickly generate heat and destroy both parts.

A **rolling-element bearing** sits between the spinning shaft and the stationary frame so the shaft rolls smoothly on hard steel balls instead of sliding.

```text
          Outer Race (stationary, fixed to housing)
         +-----------------------------------------+
         |    (o)            (o)            (o)    |  <-- Balls (rolling elements)
         |         [ Cage holds spacing ]          |
         |         +---------------------+         |
         |         |     Inner Race      |         |  <-- Spins WITH the shaft
         |         |   [  MOTOR SHAFT  ] |         |
         +---------+---------------------+---------+
```

### The 4 Components
1. **Inner race:** the inner ring glued/press-fitted onto the spinning shaft. It spins at shaft speed.
2. **Outer race:** the outer ring held fixed inside the motor housing. It does *not* spin.
3. **Balls (rolling elements):** polished steel spheres rolling between the two races.
4. **Cage (train):** a light frame that keeps the balls evenly spaced so they don't bump into each other.

**Why bearings fail:** After millions of rotations under heavy load, dust, poor lubrication, or misalignment, microscopic cracks grow into tiny chips or pits (called **spalls**) on a raceway or ball. If ignored, a tiny `0.007"` pit grows until the bearing overheats, seizes, and shuts down the entire machine.

---

## 2. The 4 Conditions Our Project Classifies

In this project (`configs/default.yaml`: `models.classes`), every vibration recording belongs to one of four classes:

| Class | Meaning | What Happens Physically | Easy or Hard? |
|---|---|---|---|
| **Normal** | Healthy bearing | Smooth rolling; gentle steady hum + background rig noise | Only `4` recordings exist in CWRU (`Normal_0..3`) |
| **InnerRace** (`IR`) | Pit on the inner ring | Pit spins **into and out of** the heavy bottom load zone once per revolution → repeating sharp impacts whose loudness rises and falls | Moderate (`IR014` is sneaky: lower RMS, very spiky!) |
| **OuterRace** (`OR`) | Pit on the outer ring | Pit stays **stationary**. When centered in the load zone (`@6:00`), every ball slams it hard → super clear periodic spikes! Off-center (`@3:00`, `@12:00`), impacts are weaker | Easy at `@6:00` for `0.007"`/`0.021"`, **very hard** for `0.014"` & off-center! |
| **Ball** (`B`) | Pit on one rolling ball | Ball both spins and orbits! The pit sometimes strikes the inner race, sometimes the outer race, sometimes misses contact → weak, messy, shifting signal | **Hardest fault physically** (well-known in literature!) |

*Analogy:* Think of driving a bicycle wheel over a tiny pebble glued to the road (**OuterRace** — steady *thump, thump, thump* at the exact same strength), a pebble stuck inside the spinning rim (**InnerRace** — louder when your weight presses on it), or a pebble stuck to a loose marble inside the hub (**Ball** — irregular, quieter rattle).

---

## 3. What Are Vibration and Accelerometers?

Every time a ball rolls over a tiny pit, it makes a microscopic *hammer tap* on the bearing metal. You cannot always hear it over a loud motor, **but the metal housing shakes slightly**.

An **accelerometer** is a tiny sensor bolted onto the motor housing (just like the chip inside your phone that detects screen rotation!). It outputs a voltage proportional to **acceleration**, measured in **`g`** (multiples of Earth's gravity, `9.81 m/s²`).
- On CWRU's test stand, sensors were mounted at **Drive End (`DE`)** (the end driving the load — our primary dataset) and **Fan End (`FE`)** (the cooling-fan end — used in Phase 6 as an untouched cross-bearing-model test).

What does a raw recording look like? **Just a long 1-D Python list of numbers!**
```python
signal = [0.042, 0.118, -0.095, 0.031, -0.214, ...]   # ~121,000 to ~485,000 numbers!
```
Positive means housing accelerated one way; negative means the opposite way.

---

## 4. Sampling Frequency (`f_s`), Nyquist, and Aliasing

A sensor cannot record infinitely fast — it takes snapshots at a fixed rhythm called the **sampling frequency (`f_s`)**, measured in **Hertz (Hz)** = samples per second.

- CWRU Drive-End **fault** files (`105–261.mat`, `3001–3008.mat`): **`f_s = 12,000 Hz`** (12,000 numbers every second → ~10 seconds = ~121,000 samples).
- CWRU **Normal baseline** files (`97–100.mat`): **`f_s = 48,000 Hz`** (4× faster! ~10 seconds = ~485,000 samples, except `97.mat` = 243,938 ≈ 5 seconds).

### Small Numerical Example
Suppose a recording has `N = 120,000` samples taken at `f_s = 12,000 Hz`.
- Duration = `120,000 / 12,000 = 10.0 seconds`.
- Time gap between adjacent samples = `1 / 12,000 = 0.0000833 s = 83.3 microseconds`.

### The Nyquist Limit (`f_s / 2`)
To accurately capture a back-and-forth wave, you need **at least 2 samples per full cycle** (one near the top, one near the bottom). Therefore, the highest frequency a signal sampled at `f_s` can represent truthfully is:

$$\text{Nyquist frequency} = \frac{f_s}{2}$$

- At `12,000 Hz`: Nyquist = **`6,000 Hz`**.
- At `48,000 Hz`: Nyquist = **`24,000 Hz`**.

### What Is Aliasing? (The Wagon-Wheel Effect!)
Have you ever watched a movie where a car wheel spins so fast it appears to spin **backward** or stand still? The camera's frame rate was too slow! That illusion is **aliasing**: high frequencies fold down and disguise themselves as fake lower frequencies.

**Why this mattered hugely in our project:**
We could NOT simply drop 3 out of every 4 samples from `48 kHz` Normal files (`signal[::4]`). Any vibration between `6 kHz` and `24 kHz` would fold down and corrupt the `0–6 kHz` Normal signal! Instead, `preprocessing.py` calls **`scipy.signal.resample_poly(signal, up=1, down=4)`**, which **first removes everything above `6 kHz` with a smooth low-pass filter**, and *only then* keeps 1 out of 4 samples.

---

## 5. Time Domain vs. Frequency Domain

```mermaid
flowchart LR
    T["Time Domain: x(t)<br/>Amplitude (g) vs Time (s)<br/>Answers: WHEN did spikes hit?<br/>HOW LOUD were they?"]
    F["Frequency Domain: |X(f)|<br/>Amplitude (g) vs Frequency (Hz)<br/>Answers: WHICH repetition rates<br/>are inside the signal?"]
    T -- "FFT (Fast Fourier Transform)" --> F
```

Think of a musical chord played on a piano:
- **Time domain** shows the messy squiggly air-pressure wave over time — hard for a human eye to tell which notes were pressed.
- **Frequency domain** splits that squiggly wave into pure spikes: *"there is a C (261 Hz), an E (329 Hz), and a G (392 Hz)!"*

### Tiny Numerical Comparison
Suppose you record two signals for 1 second:
- **Signal A (Healthy hum):** smooth low wobble repeating 30 times/sec → tiny spikes in time, one peak at `30 Hz` in frequency.
- **Signal B (Faulty bearing):** mostly quiet, **plus** a sharp tiny click `107` times every second → spiky peaks in time (`high kurtosis`), and energy showing up around structural resonances modulated at `107 Hz`!

**That's the entire foundation of our project:** turn raw vibration numbers into clean, scientifically meaningful **time-domain** and **frequency-domain** summary numbers (features), and let `Random Forest` and `SVM` learn to separate the four bearing conditions *without cheating*.

---

## Quick Self-Check (Before Moving to `02`)
1. Which bearing race stays stationary, and why does `@3:00` vs `@6:00` matter for it?
2. If `f_s = 12,000 Hz`, what is the maximum truthful frequency we can measure?
3. Why would taking every 4th sample (`signal[::4]`) from a `48 kHz` file corrupt the signal?

*(Next: [02_signal_processing.md](02_signal_processing.md))*
