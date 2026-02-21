from qiskit_algorithms.utils import algorithm_globals
from qiskit_algorithms.optimizers import COBYLA
from qiskit_optimization.converters import QuadraticProgramToQubo
from qiskit_optimization.algorithms import GoemansWilliamsonOptimizer
import numpy as np

from graph_tsp import *
from qaoa_tsp import qp_tsp, create_mixer_XY, initial_state_XY, initial_state_RY, solve_qubo, sampler, regularization_parameter, initial_state_XY_warm, evaluate_qubo, create_mixer_RS, create_initial_state_from_candidate, mixer_warm_modified, compute_theta
import csv
from qubo_to_maxcut import qubo_to_maxcut

import numpy as np

def radial_perturbations(optimal_params, n_radii=10, n_points=10, eps_param=0.1, seed=None):
    """
    Retorna:
      radii: (n_radii,)
      dirs:  (n_points, d) direções unitárias
      perturbed: (n_radii*n_points, d)
      meta: arrays (rid, pid, r) alinhados com perturbed
    """
    rng = np.random.default_rng(seed)

    theta = np.asarray(optimal_params, dtype=float)
    d = theta.size

    # 10 raios em [0,1] (inclui 0 e 1). Se não quiser r=0, use np.linspace(..., endpoint=True)[1:]
    radii = np.linspace(0.0, 1.0, n_radii + 1, endpoint=True)[1:]

    # 10 direções aleatórias e normaliza (amostragem uniforme em "ângulo" via Gaussiana)
    dirs = rng.normal(size=(n_points, d))
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = dirs / np.maximum(norms, 1e-12)

    # Combina raio x direção
    scales = (radii * eps_param)[:, None, None]          # multiplicar por [:, None, None] gera (n_radii,1,1)
    perturbed = theta[None, None, :] + scales * dirs[None, :, :]  # (n_radii, n_points, d)
    perturbed = perturbed.reshape(n_radii * n_points, d)

    # meta pra salvar no csv
    rid = np.repeat(np.arange(n_radii), n_points)
    pid = np.tile(np.arange(n_points), n_radii)
    r  = np.repeat(radii, n_points)

    return radii, dirs, perturbed, rid, pid, r


def main():
    for seed_sample in range(5): # Number of examples
        seed = 51 + seed_sample     
        p = 2       
        # for p in range(1,4): # Number of layers

        # Configurations -------------------------------------------------------

        num_nodes = 5  # Number of cities
        weight_range = (10, 100)  # Weight range for edges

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

        print(qubo.prettyprint())

        operator, offset = qubo.to_ising()

        # Convertendo para Maxcut e resolvendo pelo GW --------------------------------------------------------

        maxcut_problem = qubo_to_maxcut(G, qubo, False)

        qp_maxcut = maxcut_problem.qp_maxcut
        print(qp_maxcut.prettyprint())  

        optimizer = GoemansWilliamsonOptimizer(num_cuts=100, seed=2)
        optimizer.is_compatible(qp_maxcut)    
        cuts = optimizer.solve(qp_maxcut)
        print(cuts)                

        epsilon = 0.25
        bitstring_GW = [bit for bit in cuts]
        if bitstring_GW[-1] == 0:
            bitstring_GW = [1-bit for bit in bitstring_GW]
        bitstring_GW = ''.join(map(str, bitstring_GW))
        c_stars = [regularization_parameter(epsilon, c_star) for c_star in bitstring_GW]            

        print('c_stars:', c_stars)  
        print(f'bitstring_GW:{bitstring_GW}')                    

        # --------------------------------------Mixer X------------------------------------------
        # name = 'X'
        # mixer = None
        # initial_state = None        
        # ---------------------------------------------------------------------------------------                

    
        # -----------------------------------Mixer Warm -----------------------------------------
        # name = 'Warm'
        # operator, offset = maxcut_problem.qubo_maxcut.to_ising()
        # thetas = [compute_theta(epsilon, c_star) for c_star in c_stars]
        # num_qubits = (num_nodes-1)**2 + 1
        # mixer = mixer_warm_modified(num_qubits, thetas)
        # initial_state = initial_state_RY(num_qubits, thetas)  
        # ---------------------------------------------------------------------------------------                

        # ---------------------------------------Mixer XY----------------------------------------
        # name = 'XY'
        # mixer = create_mixer_XY(adj_matrix)
        # initial_state = initial_state_XY(num_nodes)  

        # qp = qp_tsp(G, num_nodes, mixer='XY')

        # converter = QuadraticProgramToQubo()
        # qubo = converter.convert(qp)

        # print(qubo.prettyprint())

        # operator, offset = qubo.to_ising()     
        # ---------------------------------------------------------------------------------------                


        # --------------------------------Mixer XY with Warm-starting----------------------------
        name = 'XY_warm'
        mixer = create_mixer_XY(adj_matrix)
        initial_state = initial_state_XY_warm(num_nodes, c_stars)       

        qp = qp_tsp(G, num_nodes, mixer='XY')

        converter = QuadraticProgramToQubo()
        qubo = converter.convert(qp)

        print(qubo.prettyprint())

        operator, offset = qubo.to_ising()          
        # ----------------------------------------------------------------------------------------            


        # ----------------------------------------Mixer RS----------------------------------------
        # name = 'RS'
        # mixer = create_mixer_RS(adj_matrix)
        # initial_state = initial_state = create_initial_state_from_candidate('0001001001001000') 
        # qp = qp_tsp(G, num_nodes, mixer='RS')

        # converter = QuadraticProgramToQubo()
        # qubo = converter.convert(qp)

        # print(qubo.prettyprint())

        # operator, offset = qubo.to_ising()               
        # ---------------------------------------------------------------------------------------                

        # escolha o tamanho máximo da perturbação nos parâmetros (em radianos, por ex)
        eps_param = 0.10  # ajuste: 0.05, 0.1, 0.2... depende da sensibilidade do seu QAOA

        for i in range(5):  # Number of initializations
            initialization_seed = 5 + i

            optimal_params, circuit = solve_qubo(
                operator, offset, p=p, mixer=mixer,
                initial_state=initial_state, seed=initialization_seed, device='GPU'
            )

            print('Terminou')

            # -------------------------
            # (1) CSV original: ótimo
            # -------------------------
            samples_opt = sampler(circuit, optimal_params)

            out_opt = f"qaoa_tsp_results_{name}_{num_nodes}_{epsilon}.csv"
            with open(out_opt, mode="a", newline="") as file:
                writer = csv.writer(file)

                if file.tell() == 0:
                    writer.writerow([
                        "mixer","seed_grafo","initialization","num_layer",
                        "Num_Nos","bitstring","frequence","rank","cost_result",
                        "correct_solution","correct_cost","bitstring_GW","cost_GW",
                        "optimal_params"
                    ])

                sorted_samples = sorted(samples_opt.items(), key=lambda x: x[1], reverse=True)
                for rank, (key, value) in enumerate(sorted_samples, start=1):
                    key = key[::-1]
                    cost_result = evaluate_qubo(qubo, key)
                    cost_GW = evaluate_qubo(qubo, bitstring_GW)
                    writer.writerow([
                        'XY_warm', seed, i, p, num_nodes, key, value, rank, cost_result,
                        bitstring_solution, distance, bitstring_GW, cost_GW, optimal_params
                    ])

            # -----------------------------------------
            # (2) CSV novo: perturbações radiais (10x10)
            # -----------------------------------------
            radii, dirs, perturbed_params, rid, pid, rvals = radial_perturbations(
                optimal_params,
                n_radii=10,
                n_points=10,
                eps_param=eps_param,
                seed=1000 + initialization_seed  # só pra reprodutibilidade
            )

            out_rad = f"qaoa_tsp_results_{name}_{num_nodes}_{epsilon}_radial.csv"
            with open(out_rad, mode="a", newline="") as file:
                writer = csv.writer(file)

                if file.tell() == 0:
                    writer.writerow([
                        "mixer","seed_grafo","initialization","num_layer",
                        "Num_Nos","r_id","p_id","r","eps_param",
                        "bitstring","frequence","rank","cost_result",
                        "correct_solution","correct_cost","bitstring_GW","cost_GW",
                        "optimal_params","perturbed_params"
                    ])

                # Para cada perturbação, amostra o circuito e salva os resultados
                for j, params_j in enumerate(perturbed_params):
                    samples = sampler(circuit, params_j)
                    sorted_samples = sorted(samples.items(), key=lambda x: x[1], reverse=True)

                    for rank, (key, value) in enumerate(sorted_samples, start=1):
                        key = key[::-1]
                        cost_result = evaluate_qubo(qubo, key)
                        cost_GW = evaluate_qubo(qubo, bitstring_GW)

                        writer.writerow([
                            'XY_warm', seed, i, p, num_nodes,
                            int(rid[j]), int(pid[j]), float(rvals[j]), float(eps_param),
                            key, value, rank, cost_result,
                            bitstring_solution, distance, bitstring_GW, cost_GW,
                            optimal_params, params_j
                        ])


if __name__ == "__main__":
    main()