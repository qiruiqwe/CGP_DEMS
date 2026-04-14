import argparse
import os
import pickle
import random
import shutil
import sys
import time
import numpy as np
from tqdm import tqdm
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from cgp_utility_row_cols import fs, create_population, evolve
from rl_adn.DRL_algorithms.Agent import AgentDDPG
from rl_adn.DRL_algorithms.utility import Config
from concurrent.futures import ProcessPoolExecutor
from rl_adn.environments.env import PowerNetEnv, env_config

SEED = 1
random.seed(SEED)
np.random.seed(SEED)

WORKER_ENV = None


def process(individual, env):
    time_split_num = env.time_split_num * env.long_term_eval_days
    state = env.reset()
    episode_return = 0.0
    temp = np.empty((len(env.operator), state.size + 1))
    all_actions = []
    rewards = np.zeros(time_split_num)
    for step in range(time_split_num):
        origin_feature = state
        op_values = env.operator
        temp[:, :-1] = origin_feature
        temp[:, -1] = env.operator
        action_values = np.zeros([len(env.operator), env.action_dim])
        actions = np.zeros(env.action_dim)
        for i in range(len(env.operator)):
            action_values[i, :] = individual.eval(temp[i, :])
        for j in range(env.action_dim):
            actions[j] = op_values[np.argmin(action_values[:, j])]

        all_actions.append(actions.copy())

        next_state, reward, done, _ = env.step(actions)
        rewards[step] = reward
        episode_return += reward
        state = next_state
        if done:
            break

    if env.train == -1:
        with open(env.actions_file, 'a') as f:
            Instance_name = env.data_manager.test_dates[env.idx]
            f.write(f"Instances {env.idx}: {Instance_name}\n")
            for step_actions in all_actions:
                actions_str = ' '.join(map(str, step_actions))
                f.write(f"{actions_str}\n")
            f.write(f"Fitness: {episode_return}\n")
        with open(env.fitness_file, 'a') as f:
            f.write(f"{episode_return}\n")

    return episode_return


def evaluate_with_env(individual, env):
    env.train = 1
    sample_nums = env.sample_num
    all_rewards = np.zeros(sample_nums)

    for i in range(sample_nums):
        all_rewards[i] = process(individual, env)

    return np.mean(all_rewards)


def evaluate(individual):
    global WORKER_ENV
    env = WORKER_ENV
    return evaluate_with_env(individual, env)


def evaluate_test(individual, env):
    sample_nums = env.test_day_num
    env.train = -1
    all_rewards = np.zeros(sample_nums)

    log_dir = env.log_dir
    actions_file = os.path.join(log_dir, 'instances_actions_longterm.txt')
    fitness_file = os.path.join(log_dir, 'fitness_test.txt')
    env.actions_file = actions_file
    env.fitness_file = fitness_file

    if os.path.exists(actions_file):
        os.remove(actions_file)
    if os.path.exists(fitness_file):
        os.remove(fitness_file)

    for idx in tqdm(range(sample_nums), desc="Processing samples"):
        env.idx = idx
        day_cost = process(individual, env)
        all_rewards[idx] = day_cost
    return np.mean(all_rewards), np.std(all_rewards)


def evaluate_individual(individual):
    global WORKER_ENV
    env = WORKER_ENV

    train_day_num = env.train_day_num
    day_costs = np.zeros(train_day_num)
    for idx in range(train_day_num):
        env.idx = idx
        day_costs[idx] = process(individual, env)
    return np.mean(day_costs)


def init_worker(env_cfg, shared_params):
    global WORKER_ENV

    pid = os.getpid()
    urand = int.from_bytes(os.urandom(4), byteorder='big')
    seed = (urand + pid) % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)

    env = PowerNetEnv(env_cfg)
    env.time_split_num = shared_params['time_split_num']
    env.sample_num = shared_params['sample_num']
    env.operator = shared_params['operator']
    env.operator_num = len(env.operator)
    env.action_dim = shared_params['action_dim']
    env.population = shared_params['population']

    train_day_num = shared_params.get('train_day_num', None)
    if train_day_num is not None:
        env.train_day_num = train_day_num

    long_term_eval_days = shared_params.get('long_term_eval_days', None)
    if long_term_eval_days is not None:
        env.long_term_eval_days = long_term_eval_days

    WORKER_ENV = env


def evaluate_population_parallel(env, population, max_workers):
    env.train = 1

    env_cfg = env.env_config

    shared_params = {
        'time_split_num': env.time_split_num,
        'sample_num': env.sample_num,
        'operator': env.operator,
        'action_dim': env.action_dim,
        'population': env.population,
        'train_day_num': getattr(env, 'train_day_num', None),
        'long_term_eval_days': getattr(env, 'long_term_eval_days', None),
    }

    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=init_worker,
        initargs=(env_cfg, shared_params)
    ) as executor:
        individual_fitness = list(executor.map(evaluate, population))

    for index, individual in enumerate(population):
        individual.fitness = individual_fitness[index]

    fitness = np.array(individual_fitness)
    max_index = np.argmax(fitness)
    max_fitness = population[max_index].fitness
    mean_fitness = np.mean(fitness)
    std_fitness = np.std(fitness)
    return max_fitness, mean_fitness, std_fitness, max_index


def find_best_individual_parallel(env, population, max_workers):
    env.train = 0
    env_cfg = env.env_config

    shared_params = {
        'time_split_num': env.time_split_num,
        'sample_num': env.sample_num,
        'operator': env.operator,
        'action_dim': env.action_dim,
        'population': env.population,
        'train_day_num': getattr(env, 'train_day_num', None),
        'long_term_eval_days': getattr(env, 'long_term_eval_days', None),
    }

    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=init_worker,
        initargs=(env_cfg, shared_params)
    ) as executor:
        individual_means = list(executor.map(evaluate_individual, population))

    row_means = np.array(individual_means)
    max_index = np.argmax(row_means)
    return population[max_index]


def main(args_input):
    '''Load dataset'''
    parent_dir = os.getcwd()
    node_count = args_input.node_count
    env_config['network_info']['bus_info_file'] = os.path.join(
        parent_dir,
        'rl_adn/data_sources/network_data/node_{}/Nodes_{}.csv'.format(node_count, node_count)
    )
    # print(env_config['network_info']['bus_info_file'])
    env_config['network_info']['branch_info_file'] = os.path.join(
        parent_dir,
        'rl_adn/data_sources/network_data/node_{}/Lines_{}.csv'.format(node_count, node_count)
    )
    env_config['network_info']['time_series_data_path'] = os.path.join(
        parent_dir,
        'rl_adn/data_sources/time_series_data/{}_node_time_series.csv'.format(node_count)
    )
    env_config['time_series_data_path'] = os.path.join(
        parent_dir,
        'rl_adn/data_sources/time_series_data/{}_node_time_series.csv'.format(node_count)
    )
    env_config['seed'] = 512
    env_config['long_term_eval_days'] = args_input.long_term_eval_days
    env_config['node_count'] = node_count
    env_config['Discrete_value'] = np.array([-1, 0, 1])
    if node_count == 25:
        env_config['battery_list'] = [4, 8, 10, 13, 14, 16, 22, 24]
    elif node_count == 34:
        env_config['battery_list'] = [11, 15, 26, 29, 33]
    data_path = 'node_{}'.format(node_count)
    env_config['is_split'] = args_input.is_split

    env = PowerNetEnv(env_config)

    env.env_config = env_config

    env_args = {
        'env_name': 'PowerNetEnv',
        'state_dim': env.state_space.shape[0],
        'action_dim': env.action_space.shape[0],
        'if_discrete': False,
        'data_path': data_path
    }
    args = Config(agent_class=AgentDDPG, env_class=None, env_args=env_args)
    args.random_seed = 521
    if args_input.isEncoding:
        if args_input.is_long_term_eval:
            env_args['env_name'] = 'Encoding-7days/PowerNetEnv'
        else:
            env_args['env_name'] = 'Encoding_result/PowerNetEnv'
    else:
        if args_input.is_long_term_eval:
            env_args['env_name'] = 'PowerNetEnv_7days'

    args.agent_name = args_input.agent_class
    args.run_name = args_input.run_name
    args.num_episode = args_input.num_episode
    args.time_limit = args_input.time_limit
    args.population = args_input.population_num

    env.population = args.population
    env.time_split_num = args_input.time_split_num
    env.sample_num = args_input.sample_num
    env.operator_num = 3
    env.operator = np.array([-1, 0, 1])
    env.action_dim = env_args['action_dim']
    args.train = args_input.train

    feature_dim = env.state_length + 1
    action_dim = env.action_dim
    cols_num = args_input.cols_num
    rows_num = args_input.rows_num
    pop_num = args_input.population_num
    rm = args_input.mutate
    ra = args_input.active_intensity
    level_back = args_input.level_back

    if args.train:
        args.if_remove = True
        args.cwd = f"./{env_args['env_name']}/{data_path}/{args_input.agent_class}/{args_input.run_name}_{rows_num}_{cols_num}_{level_back}"
        args.init_before_training()
        args.cwd = f"./{env_args['env_name']}/{data_path}/{args_input.agent_class}/{args_input.run_name}_{rows_num}_{cols_num}_{level_back}"
    else:
        args.if_remove = False
        args.cwd = f"./{env_args['env_name']}/{data_path}/{args_input.agent_class}/{args_input.run_name}_{rows_num}_{cols_num}_{level_back}"
        args.init_before_training()
        args.cwd = f"./{env_args['env_name']}/{data_path}/{args_input.agent_class}/{args_input.run_name}_{rows_num}_{cols_num}_{level_back}"
    args.print()


    log_dir = args.cwd
    env.log_dir = log_dir
    max_workers = args_input.max_workers

    if args.train:
        time_limit = args.time_limit * 3600
        start_time_laurent = time.time()

        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)
        os.makedirs(log_dir, exist_ok=True)
        print(f"{log_dir}")


        pop = create_population(pop_num, feature_dim, action_dim, rows_num, cols_num, level_back, fs)

        log_dir = env.log_dir
        fitness_file = os.path.join(log_dir, 'training_log.txt')
        env.fitness_file = fitness_file
        if os.path.exists(fitness_file):
            os.remove(fitness_file)

        start = time.time()
        max_fitness, mean_fitness, std_fitness, max_index = (
            evaluate_population_parallel(env, pop, max_workers))
        end = time.time()
        print(f'time: {end-start}s')

        if env.train == 1:
            with open(env.fitness_file, 'a') as f:
                f.write(
                    f"Iteration 0, best fitness: {max_fitness}, mean:{mean_fitness}, std:{std_fitness}, max index:{max_index}\n")
        print(
            f"Iteration 0, best fitness: {max_fitness}, mean:{mean_fitness}, std:{std_fitness}, max index:{max_index}")

        for i in range(args.num_episode):
            elapsed_time = time.time() - start_time_laurent
            if elapsed_time > time_limit:
                print(f"Time limit of {time_limit / 3600} hours reached. Stopping training.")
                break

            pop = evolve(pop, r_e=0.1, r_m=rm, r_a=ra)

            start = time.time()
            max_fitness, mean_fitness, std_fitness, max_index = (
                evaluate_population_parallel(env, pop, max_workers))
            end = time.time()
            print(f'time: {end - start}s')

            if env.train == 1:
                with open(env.fitness_file, 'a') as f:
                    f.write(
                        f"Iteration {i + 1}, best fitness: {max_fitness}, mean:{mean_fitness}, std:{std_fitness}, max index:{max_index}\n")
            print(
                f"Iteration {i + 1}, best fitness: {max_fitness}, mean:{mean_fitness}, std:{std_fitness}, max_index:{max_index}")

        best_individuals_file = os.path.join(log_dir, "best_individuals.pkl")
        best_individual = find_best_individual_parallel(env, pop, max_workers)
        test_mean_fitness, test_std_fitness = evaluate_test(best_individual, env)
        print(f"Find the best individual, test fitness:{test_mean_fitness}, std_reward: {test_std_fitness}")
        with open(best_individuals_file, "wb") as f:
            pickle.dump(best_individual, f)
    else:
        loaded_best_individuals_file = os.path.join(log_dir, "best_individuals.pkl")

        with open(loaded_best_individuals_file, "rb") as f:
            loaded_best_individual = pickle.load(f)

        print("Loaded best individuals:")
        mean_reward, std_reward = evaluate_test(loaded_best_individual, env)
        print(f"Test reward: {mean_reward}, std_reward: {std_reward}")
    return


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def parse_args():
    parser = argparse.ArgumentParser(description='Training Script')
    parser.add_argument('--node_count', type=int, default=25)
    parser.add_argument('--agent_class', type=str, default='CGP', help='Agent class name')
    parser.add_argument('--run_name', type=str, default='ADN-ESS-Remote-TEST', help='Name of the run')
    parser.add_argument('--num_episode', type=int, default=3)
    parser.add_argument('--population_num', type=int, default=100)
    parser.add_argument('--mutate', type=float, default=0.4)
    parser.add_argument('--active_intensity', type=float, default=0.1)
    parser.add_argument('--train', type=str2bool, default=True)
    parser.add_argument('--time_split_num', type=int, default=96)
    parser.add_argument('--sample_num', type=int, default=20)
    parser.add_argument('--GPU_ID', type=int, default=0)
    parser.add_argument('--time_limit', type=int, default=48)
    parser.add_argument('--long_term_eval_days', type=int, default=1)
    parser.add_argument('--isEncoding', type=str2bool, default=False)
    parser.add_argument('--max_workers', type=int, default=2)
    parser.add_argument('--is_split', type=str2bool, default=False)
    parser.add_argument('--is_long_term_eval', type=str2bool, default=False)
    parser.add_argument('--cols_num', type=int, default=60)
    parser.add_argument('--rows_num', type=int, default=1)
    parser.add_argument('--level_back', type=int, default=60)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.train = True
    args.run_name = 'ADN-EES-Grid-Structure'
    args.node_count = 34
    args.population_num = 4
    args.rows_num = 2
    args.cols_num = 30
    args.level_back = 30
    args.num_episode = 3
    args.max_workers = 50
    print(f"Run name: {args.run_name}")
    main(args)