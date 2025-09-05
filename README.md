# QBCI (Anonymous Artifact)

Minimal reproducible implementation of Quantum Bloch Color Imaging (QBCI).

## Install
```bash
pip install -e .
```

## Simulation
```bash
python -m qbci.simulation
```

## License
MIT License.


## Hardware Validation (Aer / IBM)
Install extras:
```bash
pip install -e .[qiskit]
```

Run with Aer simulator:
```bash
qbci-hw --backend simulator --shots 200 --out results_hw.json
```

Run on IBM backend (requires local IBM account configured):
```bash
qbci-hw --backend ibm_oslo --shots 200 --out results_hw.json
```
