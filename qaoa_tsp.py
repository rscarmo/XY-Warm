from qiskit_optimization import QuadraticProgram
from qiskit import *
from qiskit_algorithms.utils import algorithm_globals
from qiskit.circuit import ParameterVector, Parameter
import pulp

import itertools
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import random

from qiskit.visualization import circuit_drawer
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.synthesis import LieTrotter
import numpy as np
from qiskit.visualization import plot_histogram
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import SamplerV2, EstimatorV2, QiskitRuntimeService
from qiskit.circuit.library import QAOAAnsatz
from scipy.optimize import minimize
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_algorithms.optimizers import COBYLA
from qiskit.quantum_info import Pauli


from collections import Counter
import cvxpy as cp
from scipy.linalg import eigh
import pandas as pd
import csv
import config

import sys


cost_total = 0

def qp_tsp(G, num_nodes, mixer=None):

    qp = QuadraticProgram()

    num_cities = num_nodes

    for i in range(1, num_cities):
        for p in range(1, num_cities):
            qp.binary_var(f'x_{i}_{p}')

    # 2) Defining the objective function
    linear_terms = {}
    quadratic_terms = {}

    # 2.1) Sum of all edges between all cities except city 0 (fixed)
    for i in range(1, num_cities):
        for j in range(1, num_cities):
            if i != j:
                for p in range(1, num_cities - 1):
                    quadratic_terms[(f'x_{i}_{p}', f'x_{j}_{p+1}')] = G[i][j]['weight']
                    
    # 2.2) Contribution of the city designated as both initial and final.
    for i in range(1, num_cities):
        linear_terms[f'x_{i}_1'] = G[0][i]['weight']   # x_i_1 * 1
        linear_terms[f'x_{i}_{num_cities - 1}'] = G[0][i]['weight']   # x_i_{num_cities-1} * 1

    qp.minimize(linear=linear_terms, quadratic=quadratic_terms)

    # 3) Adding constraints

    # 3.1) Each city is visited only once
    if (mixer != 'XY') and (mixer != 'RS'):
        for i in range(1, num_cities):
            coeffs = {f"x_{i}_{p}": 1 for p in range(1, num_cities)}
            qp.linear_constraint(
                linear = coeffs,
                sense = '==',
                rhs = 1,
                name = f"constraint_{i}_{p}"
            )

    # 3.2) Each position is occupied by only one city
    if mixer != 'RS':
        for p in range(1, num_cities):
            # Build a dict of variable names -> coefficient 1
            coeffs = {f"x_{i}_{p}": 1 for i in range(1, num_cities)}
            # Create a linear constraint with sense='==', rhs=1
            qp.linear_constraint(
                linear=coeffs,
                sense='==',
                rhs=1,
                name=f"constraint_i_{p}"
            )

    print(qp.prettyprint())

    return qp

def create_mixer_XY(dist_matrix):
    pauli_labels = []
    coeffs = []
    N = len(dist_matrix)
    num_qubits = (N - 1)**2

    # Construct XY mixer Hamiltonian explicitly
    for i in range(1, N):
        for t in range(1, N):
            current_qubit = (i - 1) * (N - 1) + (t - 1)
            next_position = (t % (N - 1)) + 1
            next_qubit = (i - 1) * (N - 1) + (next_position - 1)
            print(f'current qubit:{current_qubit}, next_qubit:{next_qubit}')

            # X_i X_j term
            pauli_x = ['I'] * num_qubits
            pauli_x[current_qubit] = 'X'
            pauli_x[next_qubit] = 'X'
            pauli_labels.append(''.join(pauli_x))
            coeffs.append(1.0)

            # Y_i Y_j term
            pauli_y = ['I'] * num_qubits
            pauli_y[current_qubit] = 'Y'
            pauli_y[next_qubit] = 'Y'
            pauli_labels.append(''.join(pauli_y))
            coeffs.append(1.0)

    mixer_op = SparsePauliOp(pauli_labels, coeffs)
    print(mixer_op)
    return mixer_op

def create_mixer_XY_chain(dist_matrix):
    pauli_labels = []
    coeffs = []
    N = len(dist_matrix)
    num_qubits = (N - 1)**2

    # Construct XY mixer Hamiltonian explicitly
    for i in range(1, N):
        for t in range(1, N-1):
            current_qubit = (i - 1) * (N - 1) + (t - 1)
            next_position = t+1
            next_qubit = (i - 1) * (N - 1) + (next_position - 1)
            print(f'current qubit:{current_qubit}, next_qubit:{next_qubit}')

            # X_i X_j term
            pauli_x = ['I'] * num_qubits
            pauli_x[current_qubit] = 'X'
            pauli_x[next_qubit] = 'X'
            pauli_labels.append(''.join(pauli_x))
            coeffs.append(1.0)

            # Y_i Y_j term
            pauli_y = ['I'] * num_qubits
            pauli_y[current_qubit] = 'Y'
            pauli_y[next_qubit] = 'Y'
            pauli_labels.append(''.join(pauli_y))
            coeffs.append(1.0)

    mixer_op = SparsePauliOp(pauli_labels, coeffs)
    print(mixer_op)
    return mixer_op


def prepare_superposition(qc, valid_states, qubit_indices):
    """
    Prepara uma superposição uniforme dos estados válidos usando Qiskit.

    Parâmetros:
    qc (QuantumCircuit): O circuito quântico onde a superposição será preparada.
    valid_states (list of str): Lista de estados válidos no formato binário (e.g., ["000", "001"]).
    qubit_indices (list of int): Índices dos qubits no circuito onde os estados serão aplicados.

    Retorna:
    QuantumCircuit: O circuito com a superposição preparada.
    """
    n_qubits = len(qubit_indices)
    n_states = len(valid_states)

    amplitude = 1 / np.sqrt(n_states)
    state_vector = np.zeros(2**n_qubits, dtype=complex)

    for state in valid_states:
        index = int(state, 2)  
        print(f'index:{index}')
        state_vector[index] = amplitude

    qc.initialize(state_vector, qubit_indices)

    return qc


def initial_state_XY(num_cities):
    qc = QuantumCircuit((num_cities-1)**2)
    
    w_state_groups = {}

    w_state = [bin(1 << i)[2:].zfill(num_cities-1) for i in range(num_cities-1)]
    print(w_state)
    
    for city in range(num_cities - 1):
        wires = []
        for position in range(num_cities - 1):
            qubit_index = city * (num_cities - 1) + position
            wires.append(qubit_index)
        w_state_groups[position] = wires
        print(w_state_groups)
        qc = prepare_superposition(qc, w_state, wires)
        
    return qc


def cost_func_estimator(params, ansatz, hamiltonian, estimator, offset=0.0):

    global cost_total

    # transform the observable defined on virtual qubits to
    # an observable defined on all physical qubits
    isa_hamiltonian = hamiltonian.apply_layout(ansatz.layout)

    pub = (ansatz, isa_hamiltonian, params)
    job = estimator.run([pub])

    results = job.result()[0]
    cost = results.data.evs

    cost_total = cost + offset

    return cost_total

def solve_qubo(operator, offset, p, mixer=None, initial_state=None, seed=42, 
               init_params=None, method='statevector', device='CPU', bound_dimension = 8,
               fakebackend = False):
    if not fakebackend:
        if method == 'statevector':
            if device == 'CPU':
                simulador = AerSimulator(method='statevector', seed_simulator=seed)
            else:
                simulador = AerSimulator(method='statevector', device='GPU', seed_simulator=seed)
        else:
            simulador = AerSimulator(
                method='matrix_product_state',
                matrix_product_state_max_bond_dimension=bound_dimension,
                # matrix_product_state_truncation_threshold=1e-5,
                seed_simulator=seed
             )
    else:
        print("Proceeding with simulation in Fake IBM_Brisbane using AerSimulator...")
        service = QiskitRuntimeService(
            channel="ibm_quantum", token=config.QXToken
        )                
        real_backend = service.backend("ibm_brisbane")
        
        simulador = AerSimulator.from_backend(real_backend)
                        
        if device == 'CPU':
            simulador.set_options(seed_simulator=seed)
        else:
            simulador.set_options(device='GPU', seed_simulator=seed)      

    estimator = EstimatorV2(mode=simulador)

    step = [0]
    
    def callback(params):
        step[0] += 1
        # Assume cost_total is updated inside cost_func_estimator (or you can update accordingly)
        print(f"Step {step[0]}: Cost = {cost_total}, params = {params}")

    qaoa_circuit = QAOAAnsatz(
        cost_operator=operator,
        reps=p,
        mixer_operator=mixer,
        initial_state=initial_state,
    )
    
    qaoa_circuit.measure_all()  
    
    pm = generate_preset_pass_manager(optimization_level=0, backend=simulador, basis_gates=["cz", "id", "rx", "rz", "rzz", "sx", "x"], seed_transpiler=seed)
    # pm = generate_preset_pass_manager(optimization_level=0, backend=simulador, seed_transpiler=seed)
    qaoa_circuit_transpiled = pm.run(qaoa_circuit)

    # Circuit depht and number of layers of 1 and 2 qubits.
    depth = qaoa_circuit_transpiled.depth()
    num_qubits = qaoa_circuit_transpiled.num_qubits

    IGNORE = {"measure","barrier","delay"}
    n_1q = sum(1 for inst, *_ in qaoa_circuit_transpiled.data if inst.name not in IGNORE and inst.num_qubits == 1)
    n_2q = sum(1 for inst, *_ in qaoa_circuit_transpiled.data if inst.name not in IGNORE and inst.num_qubits == 2)


    print(f"Circuit depth: {depth}")
    print(f"Number of Qubits: {num_qubits}")
    print(f"Single-qubit gates: {n_1q}")
    print(f"Double-qubit gates: {n_2q}")    

    circuit_drawer(qaoa_circuit_transpiled, output="mpl", fold=120, filename="circuit.png")

    # If no initial guess is provided, generate random parameters
    np.random.seed(seed)
    if init_params is None:
        initial_params = np.random.uniform(0, 2 * np.pi, 2 * p)
    else:
        # Ensure that the provided initial parameters has length matching 2*p.
        # If not, pad with additional random values.
        if len(init_params) < 2 * p:
            pad_length = 2 * p - len(init_params)
            extra = np.random.uniform(0, 2 * np.pi, pad_length)
            initial_params = np.concatenate([init_params, extra])
        else:
            initial_params = init_params[:2 * p]

    # Run classical minimization (using COBYLA in this example)
    from scipy.optimize import minimize
    qaoa_result = minimize(
        cost_func_estimator,
        initial_params,
        args=(qaoa_circuit_transpiled, operator, estimator, offset),
        method="COBYLA",
        options={
            'maxiter': 5000,
            'disp': False,
            'rhobeg': 0.1,  # Initial step size
            'tol': 1e-6
        },
        callback=callback,
    )
    
    return qaoa_result.x, qaoa_circuit_transpiled


def sampler(circuit, optimal_params, method='statevector', device='CPU', bound_dimension=8, shots = 1000, seed=42):
    if method == 'statevector':
        if device == 'CPU':
            simulador = AerSimulator(method='statevector', seed_simulator=seed)
        else:
            simulador = AerSimulator(method='statevector', device='GPU', seed_simulator=seed)
    else:
        simulador = AerSimulator(
            method='matrix_product_state',
            matrix_product_state_max_bond_dimension=bound_dimension
            # matrix_product_state_truncation_threshold=1e-5,
             )
    sampler = SamplerV2(mode=simulador)
    sampler.options.default_shots = shots
    optimized_circuit = circuit.assign_parameters(optimal_params)
    job = sampler.run([(optimized_circuit)])
    result = job.result()
    counts = result[0].data.meas.get_counts()

    return counts

def evaluate_qubo(qubo: QuadraticProgram, binary_string: str) -> float:

    x_values = [int(bit) for bit in binary_string]

    quadratic_terms = qubo.objective.quadratic.to_dict()
    linear_terms = qubo.objective.linear.to_dict()

    constant_term = qubo.objective.constant

    objective_value = constant_term

    for i, coeff in linear_terms.items():
        objective_value += coeff * x_values[i]

    for (i, j), coeff in quadratic_terms.items():
        objective_value += coeff * x_values[i] * x_values[j]

    return objective_value

def compute_theta(epsilon, c_star):
    """
    Compute the theta value based on c_star and epsilon.

    Parameters:
    - c_star: The c_i^* value for a specific variable.
    - epsilon: The threshold value (default is 0.25).

    Returns:
    - theta: The computed theta value.
    """
    if epsilon <= c_star <= 1 - epsilon:
        theta = 2 * np.arcsin(np.sqrt(c_star))
    elif c_star < epsilon:
        theta = 2 * np.arcsin(np.sqrt(epsilon))
    else:  # c_star > 1 - epsilon
        theta = 2 * np.arcsin(np.sqrt(1 - epsilon))
    return theta

def initial_state_RY(num_qubits, thetas):
    init_qc = QuantumCircuit(num_qubits)
    for idx, theta in enumerate(thetas):
        init_qc.ry(theta, idx)

    # init_qc.draw(output="mpl", style="clifford")

    return init_qc

def mixer_warm(num_qubits, thetas):
    beta = Parameter("β")

    ws_mixer = QuantumCircuit(num_qubits)
    for idx, theta in enumerate(thetas):
        ws_mixer.ry(-theta, idx)
        ws_mixer.rz(-2 * beta, idx)
        ws_mixer.ry(theta, idx)

    # ws_mixer.draw(output="mpl", style="clifford")

    return ws_mixer

def mixer_warm_modified(num_qubits, thetas):
    beta = Parameter("β")

    ws_mixer = QuantumCircuit(num_qubits)
    for idx, theta in enumerate(thetas):
        ws_mixer.ry(theta, idx)
        ws_mixer.rz(-2 * beta, idx)
        ws_mixer.ry(-theta, idx)

    # ws_mixer.draw(output="mpl", style="clifford")

    return ws_mixer

def prepare_superposition_warm(qc, valid_states, qubit_indices, c_stars):

    c_stars = np.array(c_stars)

    n_qubits = len(qubit_indices)
    
    state_vector = np.zeros(2**n_qubits, dtype=complex)

    c_star_dominante = np.max(c_stars)

    dominantes = (c_stars == c_star_dominante)
    restantes = ~dominantes

    n_dominantes = np.sum(dominantes)
    n_restantes = np.sum(restantes)

    prob_dominantes_total = c_star_dominante * n_dominantes

    prob_dominante_individual = prob_dominantes_total / n_dominantes
    prob_restantes_total = 1 - prob_dominantes_total

    if n_restantes > 0:
        probabilidade_restante_individual = prob_restantes_total / n_restantes
    

    for state in valid_states:
        i = state.index('1')
        # Reverse that index (so that i=0 => leftmost)
        i_rev = (n_qubits - 1) - i
        
        index = int(state, 2)

        if np.min(c_stars) != np.max(c_stars):
            if c_star_dominante == c_stars[i_rev]:
                prob_i = prob_dominante_individual
            else:
                prob_i = probabilidade_restante_individual
        else:
            prob_i = 1/len(c_stars)

        state_vector[index] = np.sqrt(prob_i)

        print(state, prob_i)

    qc.initialize(state_vector, qubit_indices)
    return qc

def initial_state_XY_warm(num_cities, c_stars):
    qc = QuantumCircuit((num_cities-1)**2)
    
    w_state_groups = {}

    w_state = [bin(1 << i)[2:].zfill(num_cities-1) for i in range(num_cities-1)]
    print(w_state)
    
    for city in range(num_cities - 1):
        wires = []
        c_stars_group = []
        for position in range(num_cities - 1):
            qubit_index = city * (num_cities - 1) + position
            wires.append(qubit_index)
            c_stars_group.append(c_stars[qubit_index])
            # print(c_stars_group)
        w_state_groups[city] = wires
        qc = prepare_superposition_warm(qc, w_state, wires, c_stars_group)
        
    return qc


def regularization_parameter(epsilon, c_star):
    """
    Compute the theta value based on c_star and epsilon.

    Parameters:
    - c_star: The c_i^* value for a specific variable.
    - epsilon: The threshold value (default is 0.25).

    Returns:
    - theta: The computed theta value.
    """
    if epsilon <= float(c_star) <= 1 - epsilon:
        c_star_regularized = int(c_star)
    elif float(c_star) < epsilon:
        c_star_regularized = epsilon
    else:  # c_star > 1 - epsilon
        c_star_regularized = 1 - epsilon
    return c_star_regularized 

def generate_candidate_from_groups(groups, group_size):
    """
    Build a single candidate (a permutation of indices for each group) without repeating an index.
    For each group, if there is at least one index with a 1 (the "preferred" indices), pick one
    randomly among those that have not been used yet. Otherwise, pick randomly among all available indices.
    """
    used = set()
    candidate = []
    for group in groups:
        # Get preferred indices in the group: positions where the bit equals 1.
        preferred = [i for i, bit in enumerate(group) if bit == 1]
        # Filter them to those not yet used.
        available_preferred = [i for i in preferred if i not in used]
        # All indices available (from 0 to group_size-1)
        available_all = [i for i in range(group_size) if i not in used]
        if available_preferred:
            choice = random.choice(available_preferred)
        elif available_all:
            choice = random.choice(available_all)
        else:
            # Should not happen because available_all should always be non-empty.
            choice = None  
        candidate.append(choice)
        used.add(choice)
    return candidate

def create_initial_state_warm_candidates(N, c_stars, qubo, num_candidates=10, seed=42):
    """
    Generate up to num_candidates candidate tours (as bitstrings) for a TSP instance.
    
    The input c_stars is assumed to be a binary vector of length (N-1)^2 (the GW output),
    which is divided into num_groups = N-1 groups, each of size group_size = N-1.
    
    For each group, we determine a GW "preferred" value: the smallest index with a 1, or -1 if none.
    Then, for each candidate, we generate a permutation by, for each group, randomly choosing
    one of the preferred indices (if available) or else a random index from the remaining options.
    
    Finally, candidates are sorted by their Hamming distance to the GW vector and converted to a one-hot bitstring.
    """
    random.seed(seed)
    np.random.seed(seed)
    
    group_size = N - 1  # number of qubits per group
    num_groups = N - 1  # number of groups (positions 1 to N-1)
    
    # Divide c_stars into groups (each group is a list of length group_size)
    groups = [c_stars[i*group_size:(i+1)*group_size] for i in range(num_groups)]
    print(f'groups: {groups}')
    
    # Generate candidate permutations without enumerating all possibilities.
    candidates = []
    candidate_set = set()  # to avoid duplicate candidates (using tuple representation)
    for _ in range(num_candidates):
        cand = generate_candidate_from_groups(groups, group_size)
        cand_tuple = tuple(cand)
        if cand_tuple not in candidate_set:
            candidate_set.add(cand_tuple)
            candidates.append(cand)
    
    # Convert each candidate permutation to a bitstring using one-hot encoding per group.
    candidate_bitstrings = []
    for comb in candidates:
        bitstring = ""
        for candidate in comb:
            # Create one-hot string of length group_size: '1' at the chosen position, '0' elsewhere.
            group_str = "".join('1' if i == candidate else '0' for i in range(group_size))
            bitstring += group_str
        candidate_bitstrings.append(bitstring)

    candidate_bitstrings.sort(key=lambda comb: evaluate_qubo(qubo, comb))    
    
    return candidate_bitstrings

def create_mixer_RS(dist_matrix):
    """
    Reproduces in Qiskit the same Row-Swap (RS) mixer
    that the PennyLane code 'create_hamiltonian_mixer_RS' builds.

    This means, for each pair of cities i < j, we construct:

      0.5 * Π_{t=1 to N-1} [ X_i(t) X_j(t) + Y_i(t) Y_j(t) + Z_i(t) Z_j(t) + I_i(t) I_j(t) ]

    and sum these product-terms over all i,j.

    Returns:
      SparsePauliOp representing the full RS mixer.
    """
    N = len(dist_matrix)
    num_positions = N - 1
    num_cities   = N - 1
    num_qubits   = num_positions * num_cities

    # Helper: build [X_iX_j + Y_iY_j + Z_iZ_j + I_iI_j] acting on wire_i, wire_j
    def single_t_operator(num_qubits, wire_i, wire_j):
        """Returns a SparsePauliOp = (X_iX_j + Y_iY_j + Z_iZ_j + I_iI_j) for given wires."""
        labels = []
        coeffs = []

        # X_i X_j
        px = ["I"] * num_qubits
        px[wire_i] = "X"
        px[wire_j] = "X"
        labels.append("".join(px))
        coeffs.append(1.0)

        # Y_i Y_j
        py = ["I"] * num_qubits
        py[wire_i] = "Y"
        py[wire_j] = "Y"
        labels.append("".join(py))
        coeffs.append(1.0)

        # Z_i Z_j
        pz = ["I"] * num_qubits
        pz[wire_i] = "Z"
        pz[wire_j] = "Z"
        labels.append("".join(pz))
        coeffs.append(1.0)

        # I_i I_j
        pi = ["I"] * num_qubits
        # (No change needed)
        labels.append("".join(pi))
        coeffs.append(1.0)

        data = list(zip(labels, coeffs))
        return SparsePauliOp.from_list(data)

    # Start our total Hamiltonian as the zero operator
    # (use an identity with 0.0 coefficient)
    zero_op = SparsePauliOp.from_list([("I"*num_qubits, 0.0)])
    H_mixer = zero_op

    # Loop over all pairs (i, j) with i < j
    for i in range(1, num_cities):
        for j in range(i+1, num_cities+1):

            # Build the product over t of single_t_operator
            product_op = None
            for t in range(1, num_positions+1):
                wire_i = (i - 1) * num_positions + (t - 1)
                wire_j = (j - 1) * num_positions + (t - 1)

                term_t = single_t_operator(num_qubits, wire_i, wire_j)
                if product_op is None:
                    product_op = term_t
                else:
                    # 'compose' in Qiskit multiplies operators
                    # (i.e., O1.compose(O2) = O1 * O2 as matrices)
                    product_op = product_op.compose(term_t)

            # Multiply final product by 0.5 (as in PennyLane)
            product_op = product_op * 0.5

            # Add to the global mixer
            H_mixer = H_mixer + product_op

    return H_mixer

def create_initial_state_from_candidate(candidate_bitstring):
    """
    Cria um QuantumCircuit que prepara o estado inicial a partir de uma bitstring candidata.
    A bitstring deve ter comprimento igual a (N-1)^2, onde cada grupo de (N-1) bits representa
    uma posição na rota com codificação one-hot.

    Parâmetros:
      - candidate_bitstring (str): Bitstring candidata, ex: "001010100".

    Retorna:
      - circuit (QuantumCircuit): Circuito com portas X aplicadas conforme a bitstring.
      - qubits_to_flip (list[int]): Lista dos índices dos qubits onde foi aplicada a porta X.
      - num_qubits (int): Número total de qubits (comprimento da bitstring).
    """
    num_qubits = len(candidate_bitstring)
    circuit = QuantumCircuit(num_qubits)
    qubits_to_flip = []
    
    # Para cada posição na bitstring, se o bit for '1', aplica a porta X
    for idx, bit in enumerate(candidate_bitstring):
        if bit == '1':
            circuit.x(idx)
            qubits_to_flip.append(idx)
    
    return circuit