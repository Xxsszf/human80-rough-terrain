import torch
from torch import nn
class Normalize(nn.Module):
    def __init__(self,mean,scale):
        super().__init__()
        self.register_buffer('_mean',mean)
        self.register_buffer('_std',scale)
        self.eps=0.0
    def forward(self,x:torch.Tensor)->torch.Tensor:
        normalized=(x[:,:511]-self._mean)/self._std
        return torch.cat((normalized,x[:,511:]),1).nan_to_num().clamp(-8,8).float()
class Policy(nn.Module):
    def __init__(self,state):
        super().__init__()
        self.obs_normalizer=Normalize(state['mean'],state['scale'])
        self.mlp=nn.Sequential(nn.Linear(519,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),nn.Linear(256,80))
        self.load_state_dict({('obs_normalizer._mean' if k=='mean' else 'obs_normalizer._std' if k=='scale' else k):v for k,v in state.items()})
    def forward(self,x:torch.Tensor)->torch.Tensor:
        return self.mlp(self.obs_normalizer(x))
