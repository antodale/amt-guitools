import torch
import torch.nn.functional as F
def cross_entropy_loss(estimated: torch.Tensor, reference: torch.Tensor):
    # Check the input format

    B = estimated.size(0)
    T = estimated.size(1)

    estimated = estimated.reshape(-1, 21)
    reference = reference.reshape(-1)
    

    loss = F.cross_entropy(estimated, reference, reduction = "none")

    loss = loss.reshape(B*T, 6)
    loss = torch.sum(loss, -1)
    loss = torch.mean(loss)
    
    return loss
