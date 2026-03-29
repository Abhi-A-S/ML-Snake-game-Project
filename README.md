# Reinforcement Learning Snake Game

This project implements a Snake game using Pygame and trains an AI agent to play it using reinforcement learning with a Q-learning approach. 

## Project Structure

-   `agent.py`: Contains the implementation of the AI agent, including the Q-learning algorithm and the training loop.
-   `game.py`: Implements the Snake game environment using Pygame.
-   `model.py`: Defines the neural network model used by the agent and the training step.
-   `helper.py`: Contains utility function for plotting the training progress.
-   `arial.ttf`: Font file used in the game.
-   `plots/`: Directory where training plots are saved.

## Setup

1.  **Clone the repository:**

    ```
    git clone <repository_url>
    cd <repository_directory>
    ```

2.  **Install dependencies:**

    Make sure you have Python installed. Then install the required libraries using pip:

    ```
    pip install pygame torch matplotlib numpy
    ```

## How to Run

To train the AI agent, run the `agent.py` script:

```
python agent.py
```

The training progress, including the game number, score, current record, and epsilon value, will be printed to the console. Plots of the scores and mean scores will be displayed during training and saved in the `plots/` directory periodically and when a new record is hit.

## Saved Models

The trained model's state dictionary is saved as `model/model.pth` when a new record score is achieved during training.

**Note:** The model is pretrained on 4000 games. If you want to retrain from scratch, delete the `model` and `plots` folders before running the training script.