import torch
import random
import numpy as np
from collections import deque
from game import SnakeGameAI, Direction, Point, BLOCK_SIZE
from model import Linear_QNet, QTrainer
from helper import plot
import matplotlib.pyplot as plt
import os

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001  # Learning rate for the optimizer


class Agent:
    def __init__(self):
        self.n_games = 0
        self.epsilon = 0  # Epsilon for the epsilon-greedy exploration strategy
        self.initial_epsilon = 100
        self.min_epsilon = 0
        self.decay_factor = 1
        self.gamma = 0.9  # Discount rate for future rewards

        self.memory = deque(
            maxlen=MAX_MEMORY
        )  # Double-ended queue for storing experiences (state, action, reward, next_state, done)

        # Initialize the Q-learning model and load a pre-trained model if available
        self.model = Linear_QNet(33, 256, 3).load()

        # Initialize the Q-learning trainer
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)

    def get_state(self, game):
        head = game.snake[0]  # Get the head of the snake

        # Define points around the snake's head to check for danger and food/special food
        point_l = Point(head.x - BLOCK_SIZE, head.y)
        point_r = Point(head.x + BLOCK_SIZE, head.y)
        point_u = Point(head.x, head.y - BLOCK_SIZE)
        point_d = Point(head.x, head.y + BLOCK_SIZE)

        # Define points two blocks away
        point_ll = Point(head.x - 2 * BLOCK_SIZE, head.y)
        point_rr = Point(head.x + 2 * BLOCK_SIZE, head.y)
        point_uu = Point(head.x, head.y - 2 * BLOCK_SIZE)
        point_dd = Point(head.x, head.y + 2 * BLOCK_SIZE)

        # Define diagonal points
        point_lr = Point(head.x + BLOCK_SIZE, head.y - BLOCK_SIZE)
        point_rl = Point(head.x - BLOCK_SIZE, head.y + BLOCK_SIZE)
        point_ur = Point(head.x + BLOCK_SIZE, head.y - BLOCK_SIZE)
        point_dr = Point(head.x - BLOCK_SIZE, head.y + BLOCK_SIZE)

        # Determine the current direction of the snake
        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        # Check if special food is on the board
        special_food_on_board = game.special_food.x != Point(-1, -1)

        # Create the state representation (list of boolean values)
        state = [
            # Danger straight, right, up, down (one block away)
            game.is_collision(point_l),
            game.is_collision(point_r),
            game.is_collision(point_u),
            game.is_collision(point_d),

            # Danger two blocks away
            game.is_collision(point_ll),
            game.is_collision(point_rr),
            game.is_collision(point_uu),
            game.is_collision(point_dd),

            # Danger diagonal
            game.is_collision(point_lr),
            game.is_collision(point_rl),
            game.is_collision(point_ur),
            game.is_collision(point_dr),

            # Current direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,

            # Food location relative to the head
            game.food.x < game.head.x,  # Food left
            game.food.x > game.head.x,  # Food right
            game.food.y < game.head.y,  # Food up
            game.food.y > game.head.y,  # Food down

            # Special food information
            special_food_on_board,  # Is special food on the board
            game.special_food.x < game.head.x
            and special_food_on_board,  # Special food left
            game.special_food.x > game.head.x
            and special_food_on_board,  # Special food right
            game.special_food.y < game.head.y
            and special_food_on_board,  # Special food up
            game.special_food.y > game.head.y
            and special_food_on_board,  # Special food down
            
            # Additional game state information
            game.proximity_reward > 0,  # Is the snake moving towards food
            game.hunger_penalty >= 0,  # Is there a hunger penalty
            game.spinning_penalty >= 0,  # Is there a spinning penalty
            game.special_food_is_far,  # Is special food effectively farther than regular food
        ]

        # Get normalized distance and angle to food/special food
        norm_dist_to_food = getattr(game, "norm_dist_to_food", 0.0)
        norm_dist_to_special = getattr(game, "norm_dist_to_special", 1.0)
        angle_to_food = getattr(game, "angle_to_food", 0.0)
        angle_to_special = getattr(game, "angle_to_special", 0.0)

        
        state.extend(
            [norm_dist_to_food, norm_dist_to_special, angle_to_food, angle_to_special]
        ) # Extend the state

        return np.array(state, dtype=float)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        # Sample a batch from memory if enough samples exist, otherwise use all memory
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)  # list of tuples
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        final_move = [0, 0, 0]

        # Apply epsilon-greedy exploration: explore randomly with probability epsilon
        # The epsilon value decreases over time, favoring exploration initially and exploitation later
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            # Exploit: choose the action with the highest predicted Q value
            with torch.no_grad():
                state0 = torch.from_numpy(np.array(state, dtype=np.float32))
                prediction = self.model(state0) # Get the predicted Q values from the model
                move = torch.argmax(prediction).item() # Get the index of the action with the maximum predicted Q value
                final_move[move] = 1 # Set the corresponding element in final_move to 1
                # Clean up tensors from memory (optional but good practice)
                del state0
                del prediction
                (
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                )  # Clear CUDA cache if using GPU

        return final_move


def train():
    plot_scores = []
    plot_mean_scores = []
    record = 0 
    agent = Agent()
    game = SnakeGameAI()
    agent.epsilon = agent.initial_epsilon

    # Create plots directory if it doesn't exist
    if not os.path.exists("plots"):
        os.makedirs("plots")

    while True:
        try:
            state_old = agent.get_state(game) # Get the current state of the game
            final_move = agent.get_action(state_old)
            reward, done, score = game.play_step(final_move) # Perform a step in the game based on the chosen action
            state_new = agent.get_state(game) # Get the new state after the game step

            agent.train_short_memory(state_old, final_move, reward, state_new, done)
            agent.remember(state_old, final_move, reward, state_new, done)

            # If the game is done
            if done:
                game.reset()
                agent.n_games += 1
                agent.train_long_memory()

                is_new_record = score > record
                if score >= record:
                    record = score
                    agent.model.save()

                # Print the game statistics
                print(
                    "Game: {} Score: {} Record: {} \nEpsilon: {}\n".format(
                        agent.n_games, score, record, agent.epsilon
                    )
                )

                plot_scores.append(score)
                past10_scores = plot_scores[-10:]
                mean_score = sum(past10_scores) / len(past10_scores)
                plot_mean_scores.append(mean_score)
                plot(plot_scores, plot_mean_scores)

                # Save the plot periodically (every 128 games) or when a new record is hit
                if agent.n_games % 100 == 0 or is_new_record:
                    plt.savefig(
                        f"plots/game_{agent.n_games}.png"
                    )  # Save the figure to the plots directory

                # Decay epsilon to reduce exploration over time, but not below min_epsilon
                agent.epsilon = max(
                    agent.min_epsilon, agent.epsilon - agent.decay_factor
                )

                # Increase epsilon if performance is significantly below average and record
                if (
                    score < record * 0.64
                    and score < mean_score * 0.35
                    and agent.epsilon < 5
                ):
                    increase_amount = 5  # Amount to increase epsilon
                    old_epsilon = agent.epsilon 
                    agent.epsilon = min(
                        agent.epsilon + increase_amount, 20
                    )
                    print(
                        f"Performance below threshold! Increasing epsilon: {old_epsilon} -> {agent.epsilon}"
                    )

                # Clear CUDA cache to free up GPU memory (if using CUDA)
                torch.cuda.empty_cache() if torch.cuda.is_available() else None

        # Handle exceptions during training (e.g., user interruption)
        except Exception as e:
            print(f"Error occurred: {e}")
            break


if __name__ == "__main__":
    train()
