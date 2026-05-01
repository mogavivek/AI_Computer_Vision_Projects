# Importing require libraries
import gym
import numpy as np
import random
import pandas as pd
from keras import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
from keras.activations import relu, linear

# Creating the environment and initialize the variables
env = gym.make("MountainCar-v0", render_mode='human')
env.reset()

# This is reward function use, according to reinforcement learning
def get_reward(state):
    if state[0] >= 0.5:
        print("Car has reached the goal")
        return 10
    if state[0] > -0.4:
        return (1+state[0])**2
    return 0


def model_train_data():
    #initialized training_data and accepted_scores arrays
    score_requirement = -250    # this I choose nearer to the hand gesture output
    episode = 20000
    # Importing the output data from the real-time hand gesture recognition
    data = pd.read_csv("C:/Users/vivek/PycharmProjects/pythonProject/Vivekcode/Computer-Vision/MotorAIProject/hand_gesture_output.csv")
    goal_steps = data['x'].astype(int)
    training_data = []
    accepted_scores = []
    # play 5000 times so that we get a decent amount of data for further prediction model
    for game_index in range(episode):

        score = 0
        game_memory = []
        previous_observation = []

        # The below loop run as a if car reach to the top at 0.5 then it will close otherwise it will eun up to the given output values
        for step_index in goal_steps:
            # giving actions as recorded in csv format
            action = step_index
            #print("the action number is: ", action)
            observation, reward, done, truncated, info = env.step(action)

            if len(previous_observation) > 0:
                game_memory.append([previous_observation, action])

             # I decide the reward value -0.2 because it is the top hill position.
            previous_observation = observation
            reward = get_reward(observation)
            score += reward
            if done:
                break
            print("the score is: ", score)

        # We will check whether this game fulfilling our minimum requirement or not means are we able to got score more than or equal to goal_step or not
        if score >= score_requirement:
            accepted_scores.append(score)
            for data in game_memory:
                if data[1] == 1:
                    output = [0, 1, 0]
                elif data[1] == 0:
                    output = [1, 0, 0]
                elif data[1] == 2:
                    output = [0, 0, 1]
                training_data.append([data[0], output])

    #print(accepted_scores)
    return training_data


if __name__ == '__main__':
    # Calling the train data
    train_data = model_train_data()
    #print(train_data)

    # The below model depends on what is the criteria and how big is the data, hence layers and filter values depends upon the data
    def build_model(input_size, output_size):
        model = Sequential()
        model.add(Dense(64, input_dim=input_size, activation='relu'))
        model.add(Dense(52, activation='relu'))
        model.add(Dense(32, activation='relu'))
        model.add(Dense(output_size, activation='linear'))
        model.compile(loss='mse', optimizer=Adam())
        return model


    def train_model(train_data):
        # In input variable data is being store, position and velocity
        X = np.array([i[0] for i in train_data]).reshape(-1, len(train_data[0][0]))
        # y the direction will be stored and this will be target attribute to use of further in predictions
        y = np.array([i[1] for i in train_data]).reshape(-1, len(train_data[0][1]))
        model = build_model(input_size=len(X[0]), output_size=len(y[0]))

        # epoch depends on the, how big our model data is,
        model.fit(X, y, epochs=5)
        return model

    final_model = train_model(train_data)


