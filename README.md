# DL- Developing a Recurrent Neural Network Model for Stock Prediction

## AIM
To develop a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data.

## Problem Statement and Dataset

The objective is to develop an RNN model that learns patterns from historical stock closing prices and predicts future stock prices. The dataset contains historical stock market information, including date and closing price. The closing price is used as the input feature for training and testing the model.

## DESIGN STEPS

### STEP 1: 

Import the required Python libraries such as NumPy, Pandas, Matplotlib, Scikit-learn and PyTorch.

### STEP 2: 

Load the historical stock price dataset and extract the closing price column.

### STEP 3: 

Normalize the closing prices using MinMaxScaler to scale the values between 0 and 1.

### STEP 4: 

Create time sequences using the previous 60 days of stock prices as input and the next day's closing price as the target.

### STEP 5: 

Define the RNN model using PyTorch with an RNN layer and a fully connected output layer.

### STEP 6: 

Train the model using Mean Squared Error (MSE) loss and the Adam optimizer. Evaluate the model on test data and visualize the actual and predicted stock prices.

## PROGRAM

### Name: Vignesh S

### Register Number: 212224110061

```python
# Define RNN Model
## Step 2: Define RNN Model
class RNNModel(nn.Module):

    def __init__(self, input_size=1, hidden_size=64,
                 num_layers=2, output_size=1):
        super(RNNModel, self).__init__()

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, hidden = self.rnn(x)

        out = out[:, -1, :]

        out = self.fc(out)

        return out




# Train the Model

epochs = 50
train_losses = []

for epoch in range(epochs):

    model.train()
    running_loss = 0.0

    for inputs, targets in train_loader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        # Forward propagation
        outputs = model(inputs)

        # Calculate loss
        loss = criterion(outputs, targets)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()

        # Update weights
        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)
    train_losses.append(epoch_loss)

    print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.6f}")


```

### OUTPUT

## Training Loss Over Epochs Plot

<img width="897" height="608" alt="image" src="https://github.com/user-attachments/assets/7622a6fb-b0c9-458c-bf5a-5683149683e0" />

## True Stock Price, Predicted Stock Price vs time

<img width="1232" height="727" alt="image" src="https://github.com/user-attachments/assets/87360949-967e-43db-8025-6e28a8c45115" />

### Predictions

<img width="1292" height="83" alt="image" src="https://github.com/user-attachments/assets/46cd491d-98e4-4208-abd9-67aeaf35d717" />


## RESULT

Thus, the Recurrent Neural Network model was successfully developed and trained using historical stock closing price data. The model predicted stock prices on the test dataset, and its performance was visualized using training loss and actual-versus-predicted price graphs.
