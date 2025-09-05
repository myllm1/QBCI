from qiskit import QuantumCircuit

def chromaticity_circuit(theta: float, phi: float) -> QuantumCircuit:
    qc = QuantumCircuit(1)
    qc.ry(theta, 0)
    qc.rz(phi, 0)
    return qc

def basis_rotation(basis: str) -> QuantumCircuit:
    b = basis.upper()
    qc = QuantumCircuit(1)
    if b == "X":
        qc.h(0)
    elif b == "Y":
        qc.sdg(0); qc.h(0)
    elif b == "Z":
        pass
    else:
        raise ValueError(f"Unknown basis: {basis}")
    return qc

def pauli_twirled_variants(qc_base: QuantumCircuit, rho: float, basis: str):
    """Return (circuits, weights) to approximate depolarizing mix with radius rho.
    Mix: I with prob rho, X/Y/Z each with prob (1-rho)/3, then basis rotation, then measure.
    """
    from qiskit import QuantumCircuit
    ops = [("I", rho), ("X", (1-rho)/3), ("Y", (1-rho)/3), ("Z", (1-rho)/3)]
    circuits, weights = [], []
    for pauli, w in ops:
        if w <= 0: continue
        qc = QuantumCircuit(1)
        qc.compose(qc_base, inplace=True)
        if pauli == "X": qc.x(0)
        elif pauli == "Y": qc.y(0)
        elif pauli == "Z": qc.z(0)
        qc.compose(basis_rotation(basis), inplace=True)
        qc.measure_all()
        circuits.append(qc); weights.append(w)
    return circuits, weights
