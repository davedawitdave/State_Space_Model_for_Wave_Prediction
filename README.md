# Space State Model for Sine-wave Forcasting with a 16-hidden states

## Intro about the project

A model reads one number of a sine wave at each time step and predicts the next one.

```math
h[t] = \bar A\,h[t-1] + \bar B\,x[t], \qquad \hat x[t+1] = C\,h[t] + D\,x[t], \qquad h[-1] = 0, \qquad \bar A = \mathrm{diag}(\sigma(\theta))
```

| Symbol | Shape              | In code                 | Meaning                                      |
| ------ | ------------------ | ----------------------- | -------------------------------------------- |
| x      | [batch, T]         | `x`                   | input wave                                   |
| h[t]   | [batch, 16]        | `h`                   | hidden state: the only memory of the past    |
| Ā     | 16 × 16, diagonal | `theta` → `a` [16] | share of each state kept per step, in (0, 1) |
| B̄    | [16]               | `b`                   | how the input is written into the state      |
| C      | [16]               | `c`                   | how the state is read out                    |
| D      | scalar             | `d`                   | direct path from input to output             |
| ŷ     | [batch, T]         |                         | prediction, one per input step               |

The trainable tensors are θ, B̄, C and D: **49 numbers**, the same at every time step.

### One cell

```mermaid
flowchart LR
    xin["x[t]"] -->|"times b"| add(("+"))
    past["h[t-1]"] -->|"times a, with 0 < a < 1"| add
    add --> h["h[t] = a h[t-1] + b x[t]"]
    h -.->|"next step"| past
```

By hand, with a = b = 0.5 and input `[1, 0, 0]`: the states are 0.5, 0.25, 0.125.

### One full step, with shapes

```mermaid
flowchart LR
    xt["x[t] : scalar"] -->|"B_bar [16]"| add(("+"))
    prev["h[t-1] : [16]"] -->|"A_bar = diag(a) [16]"| add
    add --> ht["h[t] : [16]"]
    ht -->|"C [16]"| out(("+"))
    xt -->|"D : scalar"| out
    out --> yhat["y_hat[t+1] : scalar"]
    ht -.->|"becomes h[t-1]"| prev
```

### Unrolled in time: the recurrence view

```mermaid
flowchart LR
    h0["h[-1] = 0"] --> h1["h[0]"] --> h2["h[1]"] --> dots["..."] --> hT["h[T-1]"]
    x0["x[0]"] --> h1
    x1["x[1]"] --> h2
    xT["x[T-1]"] --> hT
    h1 --> y1["y_hat[1]"]
    h2 --> y2["y_hat[2]"]
    hT --> yT["y_hat[T]"]
```

T can be any length: each step reuses the same four tensors. With fixed parameters and a zero start the same outputs are a convolution, ŷ[t+1] = Σₖ₌₀ᵗ g[k] x[t−k], with g[0] = C B̄ + D and g[k] = C Āᵏ B̄ for k ≥ 1.

### From data to checkpoint

```mermaid
flowchart TD
    wave["sine generator: amplitude, omega, phase"] --> raw["raw waves [N, 65]"]
    raw --> shift["inputs x[0..63] [N, 64] and targets x[1..64] [N, 64]"]
    shift --> train["training split: 1000 sequences"]
    shift --> val["validation split: 200 sequences"]
    shift --> test["test split: 200 sequences"]
    train --> batch["batch [64, 64]"]
    batch --> loop["recurrence over t, state [64, 16]"]
    loop --> pred["predictions [64, 64]"]
    pred --> mse["MSE against targets [64, 64]"]
    mse --> back["backpropagation through time, SGD"]
    back -->|"update theta [16], B [16], C [16], D [1]"| loop
    val --> pick["keep the epoch with the lowest validation MSE"]
    back --> pick
    pick --> ckpt["results/best_ssm.pt"]
    ckpt --> final["score once on the test split"]
    test --> final
```

## Setup

Python 3.12. A CPU is enough.

```bash
pip install -r requirements.txt
```

## Reproduce

```bash
python -m pytest -q          # checks data, model, rollout and checkpoint selection
python train.py              # trains; writes results/best_ssm.pt and results/history.json
python evaluate.py           # writes results/metrics.json and every figure
python evaluate.py --demo    # no training: prints the test numbers, writes results/forecast.gif
python train.py --compare    # optimizer x learning-rate comparison, a few minutes
```

`train.py` with the recorded seeds gives the same checkpoint again on the same machine and PyTorch version. [`results.ipynb`](results.ipynb) walks through the figures.

| File            | Responsibility                          |
| --------------- | --------------------------------------- |
| `data.py`     | sine law, splits, seeds, one-step shift |
| `model.py`    | the 16-state diagonal SSM               |
| `train.py`    | training and checkpoint selection       |
| `evaluate.py` | test metrics, baselines, forecasts      |
| `plots.py`    | drawing                                 |

## Configuration and seeds

x[t] = amplitude · sin(ω t + φ), with amplitude ~ U(0.5, 1.5), ω ~ U(0.05, 0.25), φ ~ U(0, 2π).

| Split      | Sequences | Input steps | Seed |
| ---------- | --------: | ----------: | ---: |
| Training   |      1000 |          64 |  101 |
| Validation |       200 |          64 |  202 |
| Test       |       200 |          64 |  303 |
| Length 32  |       200 |          32 |  404 |
| Length 96  |       200 |          96 |  505 |

| Setting                      | Value                                      |
| ---------------------------- | ------------------------------------------ |
| Loss                         | MSE between ŷ[t+1] and x[t+1]             |
| Optimizer                    | SGD, momentum 0.9, learning rate 0.03      |
| Batch, epochs, gradient clip | 64, 100, 1.0                               |
| Model seed, shuffle seed     | 42, 77                                     |
| Initial retentions           | evenly spaced from 0.10 to 0.95            |
| Selection                    | minimum validation one-step MSE (epoch 64) |

The learning rate and optimizer come from a validation comparison. Over five seeds, SGD at 0.03 averages 0.00279 and Adam at 0.01 averages 0.00280, which is a tie, so the optimizer choice is not a finding.

![validation comparison](results/validation_comparison.png)

## Results

All signal plots show **input x[t]**, **target x[t+1]** and **prediction ŷ[t+1] = C h[t] + D x[t]** on the same time index t.

| Test MSE, all 64 steps     |         |
| -------------------------- | ------: |
| SSM                        | 0.00242 |
| Persistence (predict x[t]) | 0.01326 |

| Input steps (same checkpoint) |      32 |      96 |
| ----------------------------- | ------: | ------: |
| MSE                           | 0.00455 | 0.00212 |

| MSE on x[32]..x[47] | One-step | Rollout |
| ------------------- | -------: | ------: |
| SSM                 |  0.00084 |   0.155 |
| Persistence         |  0.01324 |   0.741 |

One-step receives the true previous value at every index. Rollout sees x[0]..x[31] only, then receives its own predictions. Persistence predicts x[t+1] = x[t] in one-step, and repeats x[31] in the 16-step forecast.

### Data

![data](results/data.png)

### One memory cell

![sample memory cell](results/memory_cell.png)

### One-step prediction

Three test sequences chosen by ω (slow, middle, fast):

![one-step test](results/one_step.png)

Constructed waves, changing one setting per row:

![settings](results/one_step_settings.png)

The model has no bias term, so doubling the input doubles the output and the MSE grows with amplitude². Over the 200 test sequences:

![MSE by setting](results/mse_by_setting.png)

### Lengths 32 and 96

![lengths](results/lengths.png)

### Forecast of x[32]..x[47]

The time indexes 32 to 47 are forecast horizons 1 to 16. The right panel enlarges the two one-step curves.

![forecast error](results/forecast_error.png)

![forecast examples](results/forecast_examples.png)

![animation](results/forecast.gif)

### Inside the model

![inside](results/inside.png)

### Eigenvalues and eigenvectors

Ā is diagonal, so its eigenvalues are the 16 retentions and its eigenvectors are the coordinate axes: with observed inputs the states do not mix, and only C combines them. During rollout the output is fed back and z = [h; x] follows

### Training curves

![loss](results/loss.png)

## Why the errors differ

**The start.** The state is zero, so the first prediction is just g[0]·x[0], with g[0] = 1.25. That weight suits a running wave better than a starting one. The first 4 of 64 steps hold 63% of the squared error; from step 8 onward the test MSE is 0.00089.

**Phase.** It matters through the start. A wave that begins by heading towards zero (φ in quadrants 2 and 4) gets about twice the MSE (0.0031–0.0032 against 0.0016–0.0018). From step 8 onward the four phase bands are close (0.0008–0.0011).

**Length 32 against 96.** The same 16 numbers serve both, because `forward` does not depend on T. The start-up error is averaged over fewer steps at length 32. The length here is a number of steps; the model learns discrete parameters directly, so there is no step size Δ to change.

**Rollout.** Each prediction becomes the next input, so errors carry forward. The two strongest closed-loop eigenvalues have magnitude 0.980 and 0.977, below 1, so the free-running forecast loses amplitude. Fitting a sine to each rollout (175 of 200 can be fitted) gives a median amplitude of 80% of the truth, a phase error of 0.23 rad and a frequency error of 0.038 rad/step. These are estimates from less than one period.

## Limits

- **Slow waves.** For ω below 0.10, rollout MSE is 0.288 and persistence is 0.232: repeating x[31] is better. Overall the rollout beats persistence on 166 of 200 sequences.
- **One shared kernel.** A single sine of known ω obeys x[t+1] = 2 cos(ω) x[t] − x[t−1], but ω differs per sequence.
- **Context from fitted filters** (training split only, rollout MSE): two weights 0.199, eight weights 0.0003, against 0.155 for the SSM. Eight weights are also one shared filter, so sharing is not the whole explanation. A straight line through x[30] and x[31] gives 1.48.
- **Fixed retention and fixed memory.** The states forget at rates that never depend on the input, and 16 numbers cannot keep an unlimited past.

## Other models

A vanilla RNN applies a nonlinearity to the state and input, usually with a dense transition. An LSTM uses input-dependent gates to decide what to keep.

S4 is an SSM with a structured state matrix whose kernel can be computed efficiently. Mamba makes its step size, B and C depend on the current input. Neither is implemented here; the end of the [notebook](results.ipynb) explains both with diagrams.

## Credit

iCog Labs, *State-Space Models: Intern Project Guide* (trainer: Sitotaw Ashagre); [The Annotated S4](https://srush.github.io/annotated-s4/).  I used AI Assistant while coding.
