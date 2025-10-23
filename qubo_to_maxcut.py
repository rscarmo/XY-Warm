import networkx as nx
import matplotlib.pyplot as plt

from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo


class qubo_to_maxcut:
    def __init__(
        self,
        G,
        qubo,
        variavel_aux_fixa = True
    ):
        self.G = G
        self.variavel_aux_fixa = variavel_aux_fixa
        # Monto o grafo na versão Maxcut
        self.G_maxcut, self.variables = self.convert_tsp_to_maxcut(qubo)
        # self.draw_maxcut_graph(self.G_maxcut)
        self.variables_maxcut = None
        
        # Construo o qubo do Maxcut
        self.qp_maxcut = QuadraticProgram()
        self.variable_to_index = {var: idx for idx, var in enumerate(self.G_maxcut.nodes)}        
        
        self._configure_variables()
        self._define_objective_function()
        self._convert_qb_to_qubo()

    
    def convert_tsp_to_maxcut(self, qubo):
        """
        Converte TSP -> QUBO -> Grafo MaxCut, retorna (G_maxcut, variables).
        """
        G_maxcut, aux_node, variables = self.create_maxcut_graph(qubo) # retorna o G_maxcut sem os pesos
        G_maxcut = self.add_edges_maxcut(qubo, G_maxcut, aux_node, variables) # retorna o G_maxcut com os pesos
        return G_maxcut, variables
    
    def create_maxcut_graph(self, qubo):
        G_maxcut = nx.Graph()
        variables = [v.name for v in qubo.variables]
    
        for var in variables:
            G_maxcut.add_node(var)
        aux_node = "aux"
        G_maxcut.add_node(aux_node)
        return G_maxcut, aux_node, variables
    
    def add_edges_maxcut(self, qubo, G_maxcut, aux_node, variables):
        quadratic_dict = qubo.objective.quadratic.to_dict()
        linear_dict = qubo.objective.linear.to_dict()
    
        for (i_idx, j_idx), q_val in quadratic_dict.items():
            if q_val == 0:
                continue
            var1 = variables[i_idx]
            var2 = variables[j_idx]

    
            if var1 != var2:
                if G_maxcut.has_edge(var1, var2):
                    G_maxcut[var1][var2]["weight"] += q_val/4
                else:
                    G_maxcut.add_edge(var1, var2, weight = q_val/4)
            else:
                # Termos diagonais são tratados com os termos lineares
                if G_maxcut.has_edge(aux_node, var1):
                    G_maxcut[aux_node][var1]["weight"] += q_val/2 
                else:
                    G_maxcut.add_edge(aux_node, var1, weight = q_val/2)
    
        for i_idx, c_val in linear_dict.items():
            if c_val == 0:
                continue
            var_name = variables[i_idx]
    
            # Inicializa o peso com o termo linear
            weight = c_val/2  
    
            # Soma todas as conexões que a variável possui no QUBO
            for j_idx, q_val in quadratic_dict.items():
                if j_idx[0] == i_idx or j_idx[1] == i_idx and (j_idx[0] != j_idx[1]):  # Se a variável i interage com j
                    weight += q_val/4
    
            # Adiciona ou atualiza a aresta do nó auxiliar
            if G_maxcut.has_edge(aux_node, var_name):
                G_maxcut[aux_node][var_name]["weight"] += weight
            else:
                G_maxcut.add_edge(aux_node, var_name, weight = weight)
    
        return G_maxcut  
    
    def maxcut_solution_to_tsp(self, bitstring):
        """
        Serve apenas para o caso em que aux é não fixa
        Interpreta bitstring (0/1) indexada pela 'variables' no formato 'x_{i}_{p}'.
        Ignora 'aux', ela só serve para decidir se as arestas que compõe a rota serão dadas por '0' ou '1'.
        """
    
        if bitstring[-1] == '0':
            flipped_bitstring = ''.join('1' if b == '0' else '0' for b in bitstring)
        else:
            flipped_bitstring = bitstring

    
        return flipped_bitstring

    def draw_maxcut_graph(self, G_maxcut):
        """ Desenha o grafo MaxCut, mostrando os rótulos das variáveis explicitamente """
    
        plt.figure(figsize=(10, 7))
        
        # Layout para organização visual
        pos = nx.spring_layout(G_maxcut, seed=42)  # Usa layout de força para distribuir os nós
        
        # Destacar o nó auxiliar se existir
        aux_node = "aux" if "aux" in G_maxcut.nodes else None
    
        # Definir cores diferentes para o nó auxiliar e as variáveis
        node_colors = ["red" if node == aux_node else "lightblue" for node in G_maxcut.nodes]
    
        # Desenhar os nós
        nx.draw(G_maxcut, pos, with_labels=True, node_color=node_colors, node_size=2000, font_size=10, edge_color="gray")
        
        # Adicionar os pesos das arestas como rótulos
        edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in G_maxcut.edges(data=True)}
        nx.draw_networkx_edge_labels(G_maxcut, pos, edge_labels=edge_labels, font_size=8)
        
        # Título e exibição
        plt.title("Grafo MaxCut para o Problema TSP (QUBO -> MaxCut)", fontsize=12)
        plt.show()

    def _configure_variables(self):
        # Criar x0, x1, x2... para cada nó
        for i in self.G_maxcut.nodes:
            if i != 'aux' or not self.variavel_aux_fixa:
                i_idx = self.variable_to_index[i]
                self.qp_maxcut.binary_var(f"x{i_idx}")
        self.variables_maxcut = self.qp_maxcut.variables    
    
    def _define_objective_function(self):
        offset = 0.0
        linear_terms = {}
        quadratic_terms = {}
        
        for i, j, w in self.G_maxcut.edges(data="weight"):
            # Se a aresta envolve 'aux' e outro nó 'node_i'
            if i == "aux" and j != "aux" and self.variavel_aux_fixa:
                # Como x_aux = 1, adicionamos offset + linear em x_i
                offset += w
                i_idx = self.variable_to_index[j]
                xi = f"x{i_idx}"
                # Subtrai w de x_i
                linear_terms[xi] = linear_terms.get(xi, 0.0) - w
        
            elif j == "aux" and i != "aux" and self.variavel_aux_fixa:
                offset += w
                i_idx = self.variable_to_index[i]
                xi = f"x{i_idx}"
                linear_terms[xi] = linear_terms.get(xi, 0.0) - w
        
            else:
                # aresta normal (i != aux, j != aux)
                i_idx = self.variable_to_index[i]
                j_idx = self.variable_to_index[j]
                xi, xj = f"x{i_idx}", f"x{j_idx}"
        
                # soma w em x_i e x_j
                linear_terms[xi] = linear_terms.get(xi, 0) + w
                linear_terms[xj] = linear_terms.get(xj, 0) + w
        
                # termo quadratico -2 w * x_i x_j
                key = (xi, xj)
                quadratic_terms[key] = quadratic_terms.get(key, 0) - 2.0*w


        self.qp_maxcut.maximize(
            constant=offset,
            linear=linear_terms,
            quadratic=quadratic_terms
        )          

    def _convert_qb_to_qubo(self):

        converter = QuadraticProgramToQubo()
        self.qubo_maxcut = converter.convert(self.qp_maxcut)