from qiskit_algorithms.utils import algorithm_globals
from qiskit_algorithms.optimizers import COBYLA
from qiskit_optimization.converters import QuadraticProgramToQubo
from qiskit_optimization.algorithms import GoemansWilliamsonOptimizer
import numpy as np

from graph_tsp import *
from qaoa_tsp import qp_tsp, create_mixer_XY, initial_state_XY, solve_qubo, sampler, \
        evaluate_qubo, mixer_warm_modified, initial_state_RY, regularization_parameter, \
        compute_theta, mixer_warm
import csv
from qubo_to_maxcut import qubo_to_maxcut


def main():
        for seed_sample in range(10): # Number of examples
            seed = 51 + seed_sample              
            for p in range(1,4): # Number of layers

                for i in range(5): # Number of initializations

                    # Configurations -------------------------------------------------------

                    num_nodes = 5  # Number of cities
                    weight_range = (10, 100)  # Weight range for edges
                    initialization_seed = 5 + i

                    # Generate and draw the random complete graph
                    G = generate_random_complete_graph(num_nodes, weight_range, seed)
                    # pos = draw_complete_graph(G)

                    # Create distance matrix from graph
                    adj_matrix = np.zeros((num_nodes, num_nodes), dtype=int)
                    for (u, v, data) in G.edges(data=True):
                        adj_matrix[u][v] = data['weight']
                        adj_matrix[v][u] = data['weight']  # Ensure symmetry

                    # Solve TSP using brute force
                    route, distance, bitstring_solution = brute_force_tsp(adj_matrix)
                    print("Shortest Route:", route)
                    print("Bitstring:", bitstring_solution)
                    print("Total Distance:", distance)

                    qp = qp_tsp(G, num_nodes)

                    converter = QuadraticProgramToQubo()
                    qubo = converter.convert(qp)

                    operator, offset = qubo.to_ising()

                    # Convertendo para Maxcut e resolvendo pelo GW --------------------------------------------------------

                    maxcut_problem = qubo_to_maxcut(G, qubo, False)

                    qp_maxcut = maxcut_problem.qp_maxcut
                    print(qp_maxcut.prettyprint())  

                    operador_maxcut, offset_maxcut = maxcut_problem.qubo_maxcut.to_ising()

                    optimizer = GoemansWilliamsonOptimizer(num_cuts=100, seed=2)
                    optimizer.is_compatible(qp_maxcut)    
                    cuts = optimizer.solve(qp_maxcut)
                    print(cuts)                

                    epsilon = 0.25
                    bitstring_GW = [bit for bit in cuts]
                    # if bitstring_GW[-1] == 0:
                    #     bitstring_GW = [1-bit for bit in bitstring_GW]
                    bitstring_GW = ''.join(map(str, bitstring_GW))
                    # bitstring_GW = bitstring_GW[:-1]
                    c_stars = [regularization_parameter(epsilon, c_star) for c_star in bitstring_GW]            

                    print('c_stars:', c_stars)  
                    print(f'bitstring_GW:{bitstring_GW}') 

                    thetas = [compute_theta(epsilon, c_star) for c_star in c_stars]
                    print(f'Thetas: {thetas}')

                    num_qubits = (num_nodes-1)**2 + 1
                    mixer = mixer_warm_modified(num_qubits, thetas)               
                    initial_state = initial_state_RY(num_qubits, thetas)
                    optimal_params, circuit = solve_qubo(operador_maxcut, offset_maxcut, p=p, mixer=mixer, 
                                                         initial_state=initial_state, seed=initialization_seed)
                    
                    samples = sampler(circuit, optimal_params)
  
                    with open(f"qaoa_tsp_results_{num_nodes}_warm_complete_3.csv", mode="a", newline="") as file:
                        writer = csv.writer(file)
                        
                        # Escrever o cabeçalho se o arquivo está vazio
                        if file.tell() == 0:
                            writer.writerow(["mixer", "seed_grafo", "num_layer", "initialization", 
                                            "Num_Nos", "bitstring", "frequence", "cost_result", "rank",
                                            "correct_solution", "correct_cost", "bitstring_GW", "cost_GW", "optimal_params"])
                            
                        sorted_samples = sorted(samples.items(), key=lambda x: x[1], reverse=True)
                            
                        for rank, (key, value) in enumerate(sorted_samples, start=1):                            
                            key_reversed = key[::-1]
                            if key_reversed[-1] == '0':
                                key_reversed = [1-int(bit) for bit in key_reversed]
                            key_reversed = ''.join(map(str, key_reversed))                            
                            cost_result = evaluate_qubo(qubo, key_reversed)
                            cost_GW = evaluate_qubo(qubo, bitstring_GW)
                            writer.writerow(['warm', seed, p, i, num_nodes, key_reversed, value, cost_result, rank, 
                                                bitstring_solution, distance, bitstring_GW, cost_GW, optimal_params]) 


if __name__ == "__main__":
    main()