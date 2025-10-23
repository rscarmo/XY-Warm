import itertools
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import random


def calculate_total_distance(route, adj_matrix):
    total_distance = 0
    num_cities = len(route)
    for i in range(num_cities):
        from_city = route[i]
        to_city = route[(i + 1) % num_cities]
        total_distance += adj_matrix[from_city][to_city]
    return total_distance

def route_to_bitstring(route, num_cities):
    """
    Gera o bitstring (one-hot) correspondente a 'route' (ignorando a primeira cidade).
    - route: lista com as cidades na ordem visitada, ex: [0, 1, 4, 2, 3]
    - num_cities: total de cidades (ex: 5)
    
    Exemplo:
       rota = [0,1,4,2,3] => ignora o primeiro '0' => [1,4,2,3]
       Cada posição é um bloco de (num_cities-1) bits, 
       com bit '1' exatamente na posição (cidade - 1).
       Ex: 1 -> 1000, 4 -> 0001, 2 -> 0100, 3 -> 0010 
       => bitstring final: 1000000101000010
    """
    chunk_size = num_cities - 1
    subroute = route[1:]  # Ignora a cidade inicial (ex: [1,4,2,3])
    bitstring_parts = []
    
    for city in subroute:
        # vetor de zeros, exceto na posição (city - 1)
        chunk = ['0'] * chunk_size
        chunk[city - 1] = '1'
        bitstring_parts.append("".join(chunk))
    
    return "".join(bitstring_parts)

def brute_force_tsp(adj_matrix):
    """
    Faz a busca exaustiva para encontrar a melhor rota (partindo da cidade 0),
    retorna (rota, distância_min, bitstring).
    """
    num_cities = len(adj_matrix)
    cities = list(range(num_cities))
    starting_city = cities[0]
    other_cities = cities[1:]
    
    shortest_route = None
    minimal_distance = np.inf
    
    for perm in itertools.permutations(other_cities):
        current_route = [starting_city] + list(perm)
        current_distance = calculate_total_distance(current_route, adj_matrix)
        
        if current_distance < minimal_distance:
            minimal_distance = current_distance
            shortest_route = current_route
    
    # Gera o bitstring correspondente (ignorando a cidade inicial 0)
    best_bitstring = route_to_bitstring(shortest_route, num_cities)
    
    return shortest_route, minimal_distance, best_bitstring

def generate_random_complete_graph(num_nodes, weight_range=(1, 100), seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    
    G = nx.complete_graph(num_nodes)
    
    for (u, v) in G.edges():
        G.edges[u, v]['weight'] = random.randint(weight_range[0], weight_range[1])
    
    return G

def draw_complete_graph(G, pos=None, with_labels=True, node_color='lightblue', 
                       edge_color='gray', node_size=500, font_size=12):
    if pos is None:
        pos = nx.spring_layout(G, seed=42)
    
    plt.figure(figsize=(8, 6))
    nx.draw_networkx_nodes(G, pos, node_color=node_color, node_size=node_size)
    nx.draw_networkx_edges(G, pos, edge_color=edge_color, width=1.5)
    
    if with_labels:
        nx.draw_networkx_labels(G, pos, font_size=font_size, font_color='black')
    
    edge_labels = nx.get_edge_attributes(G, 'weight')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='red', font_size=10)
    
    plt.title("Random Complete Graph with Weighted Edges")
    plt.axis('off')
    plt.show()
    
    return pos  # Return positions for plotting the TSP route

def plot_tsp_route(G, route, pos=None, node_color='lightblue', edge_color='gray', 
                  node_size=500, font_size=12, route_color='green', route_width=2):
    if pos is None:
        pos = nx.spring_layout(G, seed=42)
    
    plt.figure(figsize=(8, 6))
    nx.draw_networkx_nodes(G, pos, node_color=node_color, node_size=node_size)
    nx.draw_networkx_edges(G, pos, edge_color=edge_color, width=1.5)
    nx.draw_networkx_labels(G, pos, font_size=font_size, font_color='black')
    
    # Draw the TSP route
    route_edges = []
    for i in range(len(route)):
        from_city = route[i]
        to_city = route[(i + 1) % len(route)]
        route_edges.append((from_city, to_city))
    
    nx.draw_networkx_edges(G, pos, edgelist=route_edges, edge_color=route_color, width=route_width)
    
    plt.title("TSP Shortest Route")
    plt.axis('off')
    plt.show()