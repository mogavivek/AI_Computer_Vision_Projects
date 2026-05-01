import gym

env = gym.make("MountainCar-v0", render_mode='human')
env.reset()
goal_steps = 5


def random_game_first_for_understanding():
    for step_index in range(goal_steps):
        env.render()
        action = env.action_space.sample()
        observation, reward, done, info = env.step(action)
        print("Step {}:".format(step_index))
        print("action: {}".format(action))
        print("observation: {}".format(observation))
        print("reward: {}".format(reward))
        print("done: {}".format(done))
        if done:
            break
    env.reset()


