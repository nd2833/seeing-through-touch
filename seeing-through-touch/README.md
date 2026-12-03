# Seeing Through Touch

Simulation code for the manuscript **"Seeing Through Touch: A Lost Sense Can Keep Teaching a Learning Machine"** (Ido N. Damari, Teachers College, Columbia University), submitted to *Biological Cybernetics*.

A simulated learner senses objects through vision and touch. Before vision is lost, touch learns to predict the visual input. After vision is lost permanently, touch generates an "imagined" visual input that is passed through the intact vision pathway. The code compares this model with learners that never had vision, matched for parameters, data and training steps.

## Requirements

- Python 3.10 or later
- CPU only; no GPU needed

```bash
pip install -r requirements.txt
```

## Reproduce every result

```bash
bash reproduce.sh
```

This reruns all six cells (about 20 minutes on a laptop CPU), writes `results/*.json`, and prints Table 1 and every statistical test reported in the manuscript, and redraws Fig. 1. To print the table and tests from the included results without rerunning:

```bash
python analyze.py
```

Runs are deterministic: each script fixes NumPy and PyTorch seeds and uses a single CPU thread. Results were produced with the package versions in `requirements.txt`; other versions may give small numerical differences.

## Files

| File | Contents |
| --- | --- |
| `sim.py` | World, sensors, network, training loop and all experimental conditions |
| `run_study.py` | Runs one cell (one label level and one noise level, 10 seeds) and saves a JSON file |
| `analyze.py` | Builds Table 1 and runs the paired t-tests with Holm correction |
| `make_figure.py` | Draws Fig. 1 (EPS, TIFF and PNG) |
| `reproduce.sh` | Runs every cell and the analysis |
| `results/` | Raw results used in the manuscript |

## Code and manuscript

| Manuscript | Code |
| --- | --- |
| Generative model of z, v and t | `make_world`, `sample` in `sim.py` |
| Encoders f_V and f_T, readout W_o, predictor P | `Net` in `sim.py` (`encV`, `encT`, `head`, `Pv`) |
| Cross-modal prediction loss (lambda = 1) | `train_phase(..., teacher=True)` |
| Imagined vision after loss | `Net.forward(..., mode="imagine")` |
| R-SSL: second touch pathway f_V(A t) and denoising loss | `mode="realloc"`, `train_phase(..., ssl=True)` |
| "At loss" accuracy | Phase 2 learning curve at step 0 (`curves["Plasticity"]["0"]`) |

## Studies

| Study | Seeds | Touch noise (sigma) | Labeled examples per class |
| --- | --- | --- | --- |
| Study 1 | 100 to 109 | 0.3 | 1, 3 |
| Study 2 (preregistered) | 200 to 209 | 0.3, 0.6 | 1, 3 |

## License

MIT License (see `LICENSE`).

## Citation

See `CITATION.cff`. Please cite the article once it is published.
