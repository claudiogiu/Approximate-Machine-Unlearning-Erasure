# Approximate Machine Unlearning for the Erasure of Training Data

## Introduction  
This repository is designed for the erasure of training data from a neural image classifier through approximate machine unlearning, assessed against exact retraining on Fashion-MNIST. The addressed problem corresponds to machine unlearning, originally introduced by CAO Y. and YANG J. (2015) in their paper *"Towards Making Systems Forget with Machine Unlearning"* (2015 IEEE Symposium on Security and Privacy, pp. 463–480, DOI: [10.1109/SP.2015.35](https://doi.org/10.1109/SP.2015.35)).

Machine unlearning removes from a trained model the influence of the data whose erasure is requested, and is exact only when the model is retrained from scratch without them. Rather than retraining, approximate methods such as fine-tuning, gradient ascent, and random labels update the original model, and are compared here with exact retraining in terms of forget-set accuracy, test-set accuracy, and membership inference attack efficacy.

## Getting Started
To set up the repository properly, follow these steps:

**1.** **Set Up the Python Environment**  
- To create and activate the virtual environment defined in `pyproject.toml` and `uv.lock`, execute the following command:

   ```bash
  uv sync
  source .venv/bin/activate  # On Windows use: .venv\Scripts\activate 
  ```

**2.** **Run the Approximate Machine Unlearning Implementation**  
- The `src/` folder contains the modular components of the approximate machine unlearning implementation:
  - `config/`: Declares the paths of the project and loads the parameters of `config.toml`.
  - `services/`: Downloads the open dataset, the font of the figure, and the stored network weights.
  - `ingestion/`: Collects the pinned Fashion-MNIST archives and decodes them into normalised arrays.
  - `features/`: Draws the training subset and the random forget set of every independent run.
  - `modeling/`: Defines the classifier, the exact retraining with its independent replica, and the fine-tuning, gradient ascent, and random labels methods.
  - `evaluation/`: Computes the forget-set accuracy, the test-set accuracy, and the membership inference attack efficacy, and tests the paired differences from retraining.
  - `plotting/`: Renders the deviations of the approximate methods from exact retraining.
  - `main.py`: Runs the approximate machine unlearning implementation, stores the trained and unlearned weights in the `models/` directory, and saves the figure in the `figures/` directory.
- The `config.toml` file holds every parameter of the project, and when `reuse_checkpoints` is enabled the weights in `models/` are restored instead of recomputed.
- Run the following command to execute the full workflow:

   ```bash
  python -m src.main
  ```

## License  
This project is licensed under the **MIT License**, which allows for open-source use, modification, and distribution with minimal restrictions. For more details, refer to the file included in this repository.
