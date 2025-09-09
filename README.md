# Stock Trading Agent with Deep Q-Learning

A reinforcement learning project that implements a Deep Q-Network (DQN) agent for automated stock trading using historical price data and technical indicators.

## Overview

This project builds an intelligent trading agent that learns to make buy, sell, and hold decisions on stock data using deep reinforcement learning. The agent uses historical price data along with Bollinger Bands as technical indicators to maximize trading profits through experience replay and Q-learning.

## Features

- **Deep Q-Network Architecture**: Multi-layer neural network for Q-value approximation
- **Technical Indicators**: Utilizes 20-day Bollinger Bands for market signals
- **Experience Replay**: Implements memory buffer to prevent catastrophic forgetting
- **Epsilon-Greedy Policy**: Balances exploration vs exploitation during training
- **Data Normalization**: StandardScaler for consistent feature scaling
- **Visual Analytics**: Comprehensive plotting of trading signals and performance metrics

## Project Structure

```
reinforcement-learning-project.ipynb
├── Data Loading & Preprocessing
├── Exploratory Data Analysis
├── Feature Engineering (Bollinger Bands)
├── Data Normalization
├── Train/Test Split
├── DQN Model Definition
├── Agent Implementation
├── Training Loop
└── Model Testing & Evaluation
```

## Technical Details

### Model Architecture
- **Input Layer**: State size = window_size × number of features (Close, Upper Band, Lower Band)
- **Hidden Layers**: 
  - Layer 1: 64 neurons (ReLU activation)
  - Layer 2: 32 neurons (ReLU activation)
  - Layer 3: 8 neurons (ReLU activation)
- **Output Layer**: 3 neurons (Linear activation) for actions [Hold, Buy, Sell]
- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam (learning rate = 0.001)

### Agent Hyperparameters
- **Gamma (γ)**: 0.95 (discount factor)
- **Epsilon (ε)**: 1.0 → 0.01 (exploration rate with decay)
- **Epsilon Decay**: 0.995
- **Memory Buffer**: 1000 experiences
- **Batch Size**: 32
- **Window Size**: 1 (configurable)

### Trading Strategy
The agent learns to:
1. **Buy**: When predicted future rewards justify purchasing stock
2. **Sell**: When holding inventory and profit opportunity exists
3. **Hold**: When neither buying nor selling maximizes expected returns

## Dataset

The project uses Google (GOOG) stock data from 2009-2010 with the following features:
- Date
- Open, High, Low, Close prices
- Adjusted Close
- Volume
- Calculated 20-day Bollinger Bands

## Dependencies

```python
- keras/tensorflow
- pandas
- numpy
- matplotlib
- scikit-learn
- tqdm
```

## Usage

1. **Data Preparation**: Load and clean stock price data
2. **Feature Engineering**: Calculate technical indicators (Bollinger Bands)
3. **Normalization**: Scale features using StandardScaler
4. **Training**: Run the training loop for specified episodes
5. **Testing**: Evaluate the trained model on unseen test data

## Key Components

### State Representation
States are constructed using a sliding window approach, incorporating:
- Normalized close prices
- Upper Bollinger Band values
- Lower Bollinger Band values
- Sigmoid transformation for bounded values

### Reward System
- **Profitable Sell**: Positive reward equal to profit
- **Unprofitable Sell**: Zero reward
- **Buy/Hold Actions**: Zero immediate reward

### Experience Replay
Maintains a memory buffer of (state, action, reward, next_state, done) tuples for:
- Breaking correlation between sequential experiences
- Enabling batch training on diverse experiences
- Improving sample efficiency

## Results

The agent learns to identify profitable trading opportunities, with performance metrics including:
- Total profit/loss tracking
- Win/loss trade analysis
- Visual representation of buy/sell signals
- Training loss convergence monitoring

## Model Persistence

Trained models are saved after each episode as `model_ep{episode_number}.keras` for later evaluation and deployment.

## Visualization

The project includes comprehensive visualization tools:
- Price charts with Bollinger Bands
- Buy/sell signal markers
- Training loss curves
- Profit tracking displays

## Future Improvements

Potential enhancements could include:
- Multiple stock portfolio management
- Additional technical indicators (RSI, MACD, etc.)
- Different reward shaping strategies
- Advanced architectures (LSTM, Attention mechanisms)
- Risk management features (stop-loss, position sizing)
- Real-time trading capabilities

## License

This project is for educational purposes as part of reinforcement learning studies.

## Acknowledgments

Developed as part of Udacity AI program focusing on deep reinforcement learning applications in financial markets.