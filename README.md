# Reinforcement-Learning---Bipedal-Walker-v3-class
This notebook demonstrates the implementation, evaluation, and analysis of three reinforcement learning (RL) algorithms—**SAC**, **DDPG**, and **TD3**—on the `Pendulum-v1` environment using **Gymnasium** and **Stable-Baselines3**, with hyperparameter tuning via **Optuna**.

# 🧠 Reinforcement Learning: SAC vs TD3 vs DDPG on Pendulum-v1

This project compares the performance of three actor-critic reinforcement learning algorithms — **Soft Actor-Critic (SAC)**, **Twin Delayed Deep Deterministic Policy Gradient (TD3)**, and **Deep Deterministic Policy Gradient (DDPG)** — using the `Pendulum-v1` environment from **Gymnasium**. Evaluation is based on:

- Average rewards  
- Reward variance  
- Reward progression  
- Top episode behaviors

---

## 🔧 Setup Instructions

1. **Create and activate a virtual environment**

2. **Use GPU with PyTorch**:

   Ensure that appropriate CUDA drivers are installed for GPU acceleration.
   You can check if PyTorch is using GPU with:
   ```python
   import torch
   print(torch.cuda.is_available())  # Should return True if GPU is enabled

## 📦 Libraries Used

- `gymnasium` — Pendulum-v1 environment  
- `numpy` — numerical operations  
- `matplotlib` — plotting and visualization  
- `stable-baselines3` — RL algorithms (SAC, TD3, DDPG)  
- `optuna` — hyperparameter tuning  
- `tqdm` — training progress bars  
- `ipywidgets` — interactive sliders in Jupyter (optional)  
- `IPython.display`, `base64` — video display in Jupyter

## 🚀 How to Reproduce Results

### 1. ✅ Train the models  
Use the same setup across all models:

- Environment: `Pendulum-v1`  
- Timesteps: `100,000`  
- Seed: `42`  
- Device: `"cuda"` (if available)

```python
model = SAC("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100_000)
model.save("SAC_Pendulum-v1")
```

### 2. 🧪 Run Optuna Tuning *(Optional)*

- Modify the number of trials as needed (e.g. `n_trials=30`)
- Automatically identifies the best hyperparameters per model

### 3. 📊 Evaluate the Models

- Run the evaluation script or notebook

- Measures captured:
  - Total reward across 20 episodes
  - Reward variance
  - Reward progression line plots
  - Render and record top episodes (videos)

### 4. 📈 Generate Visualizations

- Ensure `matplotlib` is installed

- Output includes:
  - Reward comparison bar chart
  - Variance (consistency) chart
  - Inline videos of agent performance

## 📂 Folder Structure

```
.
├── models/         # Trained model files (.zip)
├── videos/         # Recorded top-performing episodes
├── README.md
```

## 📌 Notes

- All models use identical environment setup, seed, and timesteps.  
- `"cuda"` is preferred for faster training if GPU is available.  
- Optuna random search with 30 trials was used for tuning.  

---

## 📈 Results Summary

- **SAC**: Best average and peak reward; most consistent across runs  
- **TD3**: High peak reward but unstable and prone to overfitting  
- **DDPG**: Fairly stable, but consistently poor performance  





