import math
import random
import copy
import numpy as np
import operator as op


class Function:
    def __init__(self, f, arity, name=None):
        self.f = f
        self.arity = arity
        self.name = f.__name__ if name is None else name

    def __call__(self, *args):
        return self.f(*args)


# --- Function Set ---
def protected_div(a, b):
    return a / b if b != 0 else 1.0


def max_ab(a, b):
    return max(a, b)


def min_ab(a, b):
    return min(a, b)


fs = [
    Function(op.add, 2), Function(op.sub, 2),
    Function(op.mul, 2), Function(protected_div, 2),
    Function(op.neg, 1), Function(max_ab, 2),
    Function(min_ab, 2)
]


class Node:
    def __init__(self, max_arity):
        self.i_func = None
        self.i_inputs = [None] * max_arity
        self.weights = [None] * max_arity
        self.output = None
        self.active = False


class Individual:
    def __init__(self, feature_dim, action_dim, rows_num, cols_num, level_back, fs):
        self.n_inputs = feature_dim
        self.n_outputs = action_dim
        self.n_cols = cols_num
        self.n_rows = rows_num
        self.level_back = level_back
        self.function_set = fs
        self.max_arity = max(f.arity for f in fs)
        self.weight_range = [-1.0, 1.0]
        self.feature_list = list(range(-self.n_inputs, 0))
        self.nodes = []
        for col in range(self.n_cols):
            for row in range(self.n_rows):
                self.nodes.append(self._create_random_node(col))

        self.fitness = None
        self._active_determined = False
        self.output = np.zeros(self.n_outputs)

    def _create_random_node(self, col):
        node = Node(self.max_arity)
        prev_nodes_idx = list(range(0, col * self.n_rows))
        admissible_inputs = self.feature_list + prev_nodes_idx

        node.i_func = random.randint(0, len(self.function_set) - 1)
        for i in range(self.max_arity):
            node.i_inputs[i] = random.choice(admissible_inputs)
            node.weights[i] = random.uniform(self.weight_range[0], self.weight_range[1])
        return node

    def _determine_active_nodes(self):
        for node in self.nodes:
            node.active = False

        for i in range(1, self.n_outputs + 1):
            self.nodes[-i].active = True

        self.n_active = 0
        self.active_input_indices = set()

        for i in range(len(self.nodes) - 1, -1, -1):
            node = self.nodes[i]
            if node.active:
                self.n_active += 1
                arity = self.function_set[node.i_func].arity
                for j in range(arity):
                    inp = node.i_inputs[j]
                    if inp >= 0:
                        self.nodes[inp].active = True
                    else:
                        self.active_input_indices.add(inp)

    def judge_active(self):
        if not self._active_determined:
            self._determine_active_nodes()
            self._active_determined = True
        return len(self.active_input_indices) > 0

    def eval(self, data_row):
        if not self._active_determined:
            self.judge_active()

        for node in self.nodes:
            node.output = None

        for idx, node in enumerate(self.nodes):
            if node.active:
                arity = self.function_set[node.i_func].arity
                inputs = []
                for i in range(arity):
                    inp_idx = node.i_inputs[i]
                    w = node.weights[i]

                    if inp_idx < 0:
                        val = data_row[-inp_idx - 1]
                    else:
                        val = self.nodes[inp_idx].output

                    inputs.append(float(val if val is not None else 0.0) * w)

                node.output = self.function_set[node.i_func](*inputs)

        if self.n_outputs == 1:
            return self.nodes[-1].output
        else:
            results = [self.nodes[-(i + 1)].output for i in range(self.n_outputs)]
            return np.array(results[::-1])

    def mutate_aasm(self, rng=np.random, r_m=0.3, alpha=0.2, r_a=0.2, K_min=2, K_max=10):
        offspring = copy.deepcopy(self)
        N = len(offspring.nodes)

        active_idx = [i for i, node in enumerate(offspring.nodes) if node.active]
        inactive_idx = [i for i in range(N) if i not in active_idx]

        K_act = max(K_min, min(int(np.ceil(r_a * len(active_idx))), K_max)) if active_idx else K_min
        K_in = max(0, min(K_max - K_act, len(inactive_idx)))

        pick = []
        if active_idx:
            pick += rng.choice(active_idx, size=min(K_act, len(active_idx)), replace=False).tolist()
        if inactive_idx:
            pick += rng.choice(inactive_idx, size=min(K_in, len(inactive_idx)), replace=False).tolist()

        for pos in pick:
            node = offspring.nodes[pos]
            col = pos // offspring.n_rows

            admissible = offspring.feature_list + list(range(0, col * offspring.n_rows))

            if rng.random() < r_m:
                node.i_func = rng.choice(len(offspring.function_set))

            arity = self.function_set[node.i_func].arity

            for i in range(arity):
                if node.i_inputs[i] is None or rng.random() < r_m:
                    node.i_inputs[i] = int(rng.choice(admissible))

                if node.weights[i] is None or rng.random() < r_m:
                    w = node.weights[i] + alpha * rng.normal(0, 1.0)
                    node.weights[i] = float(np.clip(w, self.weight_range[0], self.weight_range[1]))
        offspring.fitness = None
        offspring._active_determined = False
        return offspring


# --- Evolution Logic ---
def evolve(pop, r_e, r_m=0.3, r_a=0.2):
    pop_num = len(pop)
    mu = max(1, math.ceil(pop_num * r_e))
    lambda_ = pop_num - mu

    pop.sort(key=lambda ind: ind.fitness if ind.fitness is not None else float('inf'))
    parents = pop[:mu]

    offspring = []
    for _ in range(lambda_):
        parent = random.choice(parents)
        child = parent.mutate_aasm(r_m=r_m, r_a=r_a)
        offspring.append(child)
    return parents + offspring


def create_population(pop_size, feature_dim, action_dim, rows_num, cols_num, level_back, fs):
    pop_list = []
    attempts = 0
    while len(pop_list) < pop_size and attempts < pop_size * 10:
        ind = Individual(feature_dim, action_dim, rows_num, cols_num, level_back, fs)
        if ind.judge_active():
            pop_list.append(ind)
        attempts += 1
    return pop_list