 Intelligent Hangman Assistant (HMM + DQN)

 1. Project Overview

This project is an advanced Hangman-solving agent that learns the contextual patterns of English to make strategic, informed guesses. The goal is to move beyond simple letter-frequency guessing and build an intelligent agent that can solve puzzles with maximum efficiency.

This is a hybrid system as mandated by the project requirements:

 Part 1: The "Oracle" (Hidden Markov Model): A character-level HMM (Cells 8-10) is trained on a 50,000-word corpus. Its job is to act as a probabilistic oracle, using the Forward-Backward algorithm to calculate the probability of each letter appearing in each blank.

 Part 2: The "Brain" (Reinforcement Learning): A Deep Q-Network (DQN) (Cell 15), built in PyTorch, serves as the agent's brain. It is trained to take the game state and decide the optimal letter to guess next.

The agent is trained using Reinforcement Learning to optimize a reward function directly tied to the final evaluation score, which heavily penalizes wrong and repeated guesses.


 2. Requirements

This project is designed to run in a GPU-accelerated environment. Google Colab is the recommended platform.

 Python 3.9+
 PyTorch (`torch`)
 NumPy
 Pandas (for data loading/splitting)
 Matplotlib (for analysis)


 3. Project Files

You must have the following files in your project directory:

 `ML_Hackathon_AM910_AM918_AM916_AM084.ipynb`: The main Jupyter/Colab notebook containing all code.
 `corpus.txt`: The 50,000-word corpus file for training.
 `test.txt`: The 2,000-word test file for evaluation.


 4. How to Use

Follow these steps to run the complete training and evaluation pipeline.

 Step 1: Set Up the Environment
1.  Open the `.ipynb` notebook in Google Colab.
2.  Enable the GPU accelerator by navigating to Runtime > Change runtime type > Hardware accelerator and selecting T4 GPU.

 Step 2: Upload Data
1.  Run the second code cell (begins with `from google.colab import files`).
2.  Click the "Choose Files" button that appears.
3.  Select and upload both `corpus.txt` and `test.txt`.
4.  Wait for the cell to confirm the files are saved.

 Step 3: Run the Notebook
Run all subsequent cells in order from top to bottom. The notebook is divided into several key sections:

1.  Cells 1-7 (Setup & Analysis):
     Imports libraries, checks the GPU, and loads/cleans the corpus and test files.
     Splits the corpus into `train_words` and `val_words`.

2.  Cells 8-11 (HMM Training):
     This is Part 1 (The Oracle).
     It trains the HMM's parameters on the `train_words`.
     `hmm_letter_probs` (Cell 10) is the main oracle function.

3.  Cells 12-18 (RL Agent & Environment):
     This is Part 2 (The Brain).
     `build_state` (Cell 12): Defines the state vector.
     `HangmanEnv` (Cell 13): The custom game environment and reward function.
     `DQN` (Cell 15): The PyTorch MLP model architecture.
     `select_action` (Cell 16): The "smart" exploration/exploitation logic.
     `ReplayBuffer` (Cell 17): The agent's memory.

4.  Cells 19-21 (Main Training):
     `train_dqn` (Cell 19): A 300-episode "warm-up" run.
     `train_dqn_full` (Cell 20): The main training loop.
     Cell 21: This cell runs the full training. It will take a long time (1+ hours) and print the `Avg Reward` as it learns.

 Step 4: Evaluate the Agent
1.  Cells 22-23 (Evaluation):
     This is the final step.
     Note: This evaluation cell only tests the HMM oracle, not the trained DQN agent. It is intended as a baseline.
     It runs the HMM-only agent against the `test.txt` words.
     It prints the final `Success Rate`, `Avg Wrong per word`, and the `FINAL SCORE`.