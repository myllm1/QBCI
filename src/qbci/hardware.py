import argparse, json, numpy as np
from .mapping import rgb_to_bloch, angles_from_u
from .circuits import chromaticity_circuit, pauli_twirled_variants
from .decoding import estimate_expectation, reconstruct_rgb, fidelity_bloch, mse

def _backend(name):
    if name == "simulator":
        from qiskit_aer import Aer
        return Aer.get_backend("aer_simulator")
    else:
        # Requires user to have IBM account configured locally
        from qiskit_ibm_runtime import QiskitRuntimeService
        svc = QiskitRuntimeService()
        return svc.backend(name)

def run_color(backend, color_name, RGB, shots=200):
    (rx,ry,rz), rho_true, u = rgb_to_bloch(*RGB)
    # angles
    ux,uy,uz = u
    uz = max(min(uz,1.0),-1.0)
    theta = float(np.arccos(uz)); phi = float(np.arctan2(uy,ux))
    qc_chrom = chromaticity_circuit(theta, phi)

    ex=ey=ez=0.0
    for basis in ["X","Y","Z"]:
        circuits, weights = pauli_twirled_variants(qc_chrom, rho_true, basis)
        weights = np.array(weights, dtype=float); weights /= weights.sum()
        alloc = np.maximum(1, np.round(weights*shots)).astype(int)
        alloc[-1] += shots - alloc.sum()
        counts_list = []
        for qc, sh in zip(circuits, alloc):
            job = backend.run(qc, shots=int(sh))
            res = job.result()
            counts_list.append(res.get_counts())
        e = estimate_expectation(counts_list)
        if basis == "X": ex = e
        elif basis == "Y": ey = e
        else: ez = e

    # Uncalibrated reconstruction
    rgb_uncal, rho_uncal, rhat = reconstruct_rgb(ex,ey,ez, 1.0, 0.0)
    return {
        "name": color_name,
        "RGB_true": RGB,
        "bloch_true": [rx,ry,rz],
        "rhat": rhat.tolist(),
        "ex": ex, "ey": ey, "ez": ez,
        "RGB_uncal": rgb_uncal.tolist(),
        "rho_uncal": rho_uncal
    }

def main_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", type=str, default="simulator",
                    help="simulator or IBM backend name, e.g., ibm_oslo")
    ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--out", type=str, default="results_hw.json")
    args = ap.parse_args()

    backend = _backend(args.backend)

    colors = {
        "white": (1.0, 1.0, 1.0),
        "gray":  (0.5, 0.5, 0.5),
        "red":   (1.0, 0.0, 0.0),
    }

    results = {}
    for name, RGB in colors.items():
        results[name] = run_color(backend, name, RGB, shots=args.shots)

    # Fit calibration alpha,beta from white + gray
    rhat_white = np.linalg.norm(results["white"]["rhat"])
    rhat_gray  = np.linalg.norm(results["gray"]["rhat"])
    rho_white  = rgb_to_bloch(*colors["white"])[1]
    rho_gray   = rgb_to_bloch(*colors["gray"])[1]
    A = np.array([[rhat_white, 1.0], [rhat_gray, 1.0]])
    b = np.array([rho_white, rho_gray])
    a, b0 = np.linalg.lstsq(A, b, rcond=None)[0]
    alpha = 1.0/max(a,1e-12); beta = -b0*alpha

    # Apply calibration to red
    ex,ey,ez = results["red"]["ex"], results["red"]["ey"], results["red"]["ez"]
    rgb_cal, rho_cal, rhat = reconstruct_rgb(ex,ey,ez, alpha, beta)
    results["calibration"] = {"alpha": float(alpha), "beta": float(beta)}
    results["red"]["RGB_cal"] = rgb_cal.tolist()
    results["red"]["rho_cal"] = float(rho_cal)

    # Metrics
    white_F = fidelity_bloch(results["white"]["bloch_true"], results["white"]["rhat"])
    gray_F  = fidelity_bloch(results["gray"]["bloch_true"],  results["gray"]["rhat"])
    red_MSE = mse(colors["red"], results["red"]["RGB_cal"])
    out = {"backend": args.backend, "shots": args.shots, "results": results,
           "metrics": {"white_fidelity": white_F, "gray_fidelity": gray_F, "red_mse_cal": red_MSE}}

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.out}")
