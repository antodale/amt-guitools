# getting the splits
# create the dataloader
# create the model
# prepare the data for the specific model: compute the cqt
# call the model 
# create the optimizer (that effectively changes the weights)
###########TRAINING LOOP###########
# for epoch in epochs:
#     reset count for batches
#     set the model to train()
#     for windows, labels in traindata:
#         clear gradients
#         move the data to the GPU()
#         compute the loss
#         backpropagate
#         optimizer (for changing the weights)
#         increase batch count
# save the model 

def train(model, _loss, n_epochs, train_data, optimizer, device):
    for epoch in range(n_epochs):
        total = 0
        model.train()
        for windows, labels in train_data:
            optimizer.zero_grad()
            windows, labels = windows.to(device), labels.to(device)
            loss = _loss(model(windows), labels)
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(epoch, total / len(train_data))
