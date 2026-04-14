import os
import pickle
import shutil
import sys
import time

import numpy as np
from numpy import random
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from cgp_utility_row_cols import fs, create_population, evolve
from rl_adn.DRL_algorithms.Agent import AgentDDPG
from rl_adn.DRL_algorithms.utility import Config
from concurrent.futures import ProcessPoolExecutor
from rl_adn.environments.env import IESEnv, MEMG_config
import argparse

'''Define new functions'''
SEED = 521
random.seed(SEED)
np.random.seed(SEED)


def process(individual, env):
    time_split_num = env.time_step_length

    state = env.reset()
    episode_return = 0.0
    info_steps = [None] * time_split_num
    actions_buffer = np.zeros((time_split_num, env.action_length))

    operator = env.operator
    action_length = env.action_length
    combine_feature = np.zeros((len(operator), state.size + 1))
    combine_feature[:, -1] = operator  

    op_values = operator

    for step in range(time_split_num):
        combine_feature[:, :-1] = state
        actions = np.zeros(env.action_length)
        action_values = np.zeros([len(operator), action_length])
        for i in range(len(operator)):
            action_values[i, :] = individual.eval(combine_feature[i, :])

        for j in range(action_length):
            actions[j] = op_values[np.argmin(action_values[:, j])]

        actions_buffer[step] = actions
        state, reward, done, info = env.step(actions)  # 执行动作
        info_steps[step] = info
        episode_return += reward

        if done:
            break

    if env.train == -1:
        with open(env.info_file, 'a') as f:
            Instance_name = env.test_data_date[env.day * 24]
            f.write(f"Instances {env.day}: {Instance_name}\n")
            for info in info_steps:
                elec_info = ' '.join(map(str, info[0]))
                thermal_info = ' '.join(map(str, info[1]))
                f.write(f"{elec_info} {thermal_info}\n")
            f.write(f"Fitness: {episode_return}\n")

        with open(env.action_file, 'a') as f:
            Instance_name = env.test_data_date[env.day * 24]
            f.write(f"Instances {env.day}: {Instance_name}\n")
            for step_actions in actions_buffer:
                actions_str = ' '.join(map(str, step_actions))
                f.write(f"{actions_str}\n")
            f.write(f"Fitness: {episode_return}\n")

        with open(env.fitness, 'a') as f:
            f.write(f"{episode_return}\n")
    return episode_return


def evaluate(individual, env):
    env.train = 1
    sample_nums = env.sample_num
    all_rewards = np.zeros(sample_nums)

    for i in range(sample_nums):
        all_rewards[i] = process(individual, env)

    return np.mean(all_rewards)


def evaluate_test(individual, env):
    env.train = -1
    sample_nums = env.test_day_num
    all_rewards = np.zeros(sample_nums)

    info_file = os.path.join(env.log_dir, 'infor_longterm.txt')
    fitness_file = os.path.join(env.log_dir, 'fitness_longterm.txt')
    action_file = os.path.join(env.log_dir, 'action_longterm.txt')

    env.info_file = info_file
    env.fitness = fitness_file
    env.action_file = action_file

    if os.path.exists(info_file):
        os.remove(info_file)
    if os.path.exists(fitness_file):
        os.remove(fitness_file)
    if os.path.exists(action_file):
        os.remove(action_file)
    for i in tqdm(range(sample_nums), desc="Processing days", unit="day"):
        env.day = i
        day_cost = process(individual, env)
        all_rewards[i] = day_cost
    return np.mean(all_rewards), np.std(all_rewards)


def init_worker():
    pid = os.getpid()
    urand = int.from_bytes(os.urandom(4), byteorder='big')
    seed = (urand + pid) % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def evaluate_population_parallel(env, population, max_workers):
    population_num = env.population
    env.train = 1

    with ProcessPoolExecutor(max_workers=max_workers, initializer=init_worker) as executor:
        individual_fitness = list(
            executor.map(evaluate, population, population_num * [env]))

    for index, individual in enumerate(population):
        individual.fitness = individual_fitness[index]

    fitness = np.array(individual_fitness)
    max_index = np.argmax(fitness)
    max_fitness = population[max_index].fitness
    mean_fitness = np.mean(fitness)
    std_fitness = np.std(fitness)
    return max_fitness, mean_fitness, std_fitness, max_index


def evaluate_individual(args):
    """Helper function to evaluate a single individual"""
    individual, env, train_day_num = args
    day_costs = np.zeros(train_day_num)
    for idx in range(train_day_num):
        env.idx = idx
        day_costs[idx] = process(individual, env)
    individual.fitness = np.mean(day_costs)
    return np.mean(day_costs)


def find_best_individual_parallel(env, population, max_workers):
    env.train = 0
    train_day_num = env.train_day_num

    args = [(individual, env, train_day_num) for individual in population]
    with ProcessPoolExecutor(max_workers=max_workers, initializer=init_worker) as executor:
        individual_means = list(executor.map(evaluate_individual, args))
    row_means = np.array(individual_means)
    max_index = np.argmax(row_means)
    return population[max_index]


def main(args_input):
    MEMG_config['seed'] = 521
    MEMG_config['long_term_eval_days'] = args_input.long_term_eval_days
    MEMG_config['train'] = True
    MEMG_config['intervel'] = args_input.time_split_num
    MEMG_config['MEMG_data'] = os.path.join('../data_sources/MEMG', args_input.data_path)
    MEMG_config['Discrete_value'] = np.array([-1, 0, 1])
    MEMG_config['is_split'] = args_input.is_split
    env = IESEnv(MEMG_config)
    env_args = {
        'env_name': 'MEMG',
        'state_dim': env.state_space.shape[0],
        'action_dim': env.action_space.shape[0],
        'if_discrete': False,
        'num_envs': 1,
        'max_step': 24,
        'data_path': args_input.data_path[:-4]
    }
    if args_input.isEncoding:
        if args_input.is_long_term_eval:
            env_args['env_name'] = 'Encoding-7days/MEMG'
        else:
            env_args['env_name'] = 'Encoding_result/MEMG'
    else:
        if args_input.is_long_term_eval:
            env_args['env_name'] = 'MEMG_7days'
    args = Config(agent_class=AgentDDPG, env_class=None, env_args=env_args)
    args.random_seed = 521
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)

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

    if args.train:
        args.if_remove = True
        args.cwd = f"./{env_args['env_name']}/{env_args['data_path']}/{args_input.agent_class}/{args_input.run_name}"
        args.init_before_training()
        args.cwd = f"./{env_args['env_name']}/{env_args['data_path']}/{args_input.agent_class}/{args_input.run_name}"
    else:
        args.if_remove = False
        args.cwd = f"./{env_args['env_name']}/{env_args['data_path']}/{args_input.agent_class}/{args_input.run_name}"
        args.init_before_training()
        args.cwd = f"./{env_args['env_name']}/{env_args['data_path']}/{args_input.agent_class}/{args_input.run_name}"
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

        '''Parameters of CGP'''
        feature_dim = env.state_length + 1
        action_dim = env.action_dim
        cols_num = args_input.cols_num
        pop_num = args_input.population_num
        rm = args_input.mutate
        ra = args_input.active_intensity
        level_back = args_input.level_back

        '''Initialization population'''
        pop = create_population(pop_num, feature_dim, action_dim, 1, cols_num, level_back, fs)

        log_dir = env.log_dir
        fitness_file = os.path.join(log_dir, 'training_log.txt')
        env.fitness_file = fitness_file
        if os.path.exists(fitness_file):
            os.remove(fitness_file)

        max_fitness, mean_fitness, std_fitness, max_index = (
            evaluate_population_parallel(env, pop, max_workers))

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

            pop = evolve(pop, r_e=0.2, r_m=rm, r_a=ra)
            max_fitness, mean_fitness, std_fitness, max_index = (
                evaluate_population_parallel(env, pop, max_workers))

            if env.train == 1:
                with open(env.fitness_file, 'a') as f:
                    f.write(
                        f"Iteration {i + 1}, best fitness: {max_fitness}, mean:{mean_fitness}, std:{std_fitness}, max index:{max_index}\n")
            print(
                f"Iteration {i + 1}, best fitness: {max_fitness}, mean:{mean_fitness}, std:{std_fitness}, max index:{max_index}")

        best_individuals_file = os.path.join(log_dir, "best_individuals.pkl")
        best_individual = find_best_individual_parallel(env, pop, max_workers)
        test_mean_fitness, test_std_fitness = evaluate_test(best_individual, env)
        print(f"Test the individual, tne mean fitness:{test_mean_fitness}, the std fitness: {test_std_fitness}")
        with open(best_individuals_file, "wb") as f:
            pickle.dump(best_individual, f)
    else:
        loaded_best_individuals_file = os.path.join(log_dir, "best_individuals.pkl")

        with open(loaded_best_individuals_file, "rb") as f:
            loaded_best_individual = pickle.load(f)

        print("Loaded best individuals:")
        print(f"Rank 1: {loaded_best_individual}\nFitness: {loaded_best_individual.fitness}\n")
        mean_reward, std_reward = evaluate_test(loaded_best_individual, env)
        print(f"Test reward: {mean_reward},std_reward: {std_reward}")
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
    parser.add_argument('--agent_class', type=str, default='CGP', help='Agent class name')
    parser.add_argument('--run_name', type=str, default='MEMG-TEST', help='Name of the run')
    parser.add_argument('--num_episode', type=int, default=5)
    parser.add_argument('--population_num', type=int, default=3)
    parser.add_argument('--mutate', type=float, default=0.2)
    parser.add_argument('--active_intensity', type=float, default=0.2)
    parser.add_argument('--train', type=str2bool, default=True)
    parser.add_argument('--time_split_num', type=int, default=24)
    parser.add_argument('--sample_num', type=int, default=20)
    parser.add_argument('--time_limit', type=int, default=12)
    parser.add_argument('--data_path', type=str, default='american_data.csv')
    parser.add_argument('--isEncoding', type=str2bool, default=False)
    parser.add_argument('--long_term_eval_days', type=int, default=1)
    parser.add_argument('--is_split', type=str2bool, default=False)
    parser.add_argument('--is_long_term_eval', type=str2bool, default=False)
    parser.add_argument('--max_workers', type=int, default=3)
    parser.add_argument('--cols_num', type=int, default=60)
    parser.add_argument('--level_back', type=int, default=60)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    args.train = True
    args.run_name = 'MEMG_test'
    args.data_path = 'american_data.csv'
    print(f"Run name: {args.run_name}")  # 输出运行名称
    main(args)
