"""Shared WDL Transformer architecture used by training and evaluation."""
import torch
from torch import nn

MODEL_SPECS={
    "full":(64,4,256,3,151811),
    "pilot_40k":(32,4,128,3,39043),
}


class WDL(nn.Module):
    def __init__(self,model_size="full",history_length=15):
        super().__init__()
        if model_size not in MODEL_SPECS:
            raise ValueError("unknown model size "+str(model_size))
        if history_length not in (0,5,10,15):
            raise ValueError("history_length must be one of 0, 5, 10, 15")
        width,heads,hidden,layers,_=MODEL_SPECS[model_size]
        self.model_size=model_size
        self.history_length=int(history_length)
        self.proj=nn.Linear(7,width)
        self.pos=nn.Parameter(torch.randn(1,16,width)*0.02)
        self.blocks=nn.ModuleList([
            nn.TransformerEncoderLayer(width,heads,hidden,dropout=0.1,activation="gelu",
                batch_first=True,norm_first=True) for _ in range(layers)])
        self.norm=nn.LayerNorm(width)
        self.head=nn.Linear(width,3)

    def forward(self,x):
        if x.ndim!=3 or x.shape[1:]!=(16,7):
            raise ValueError("expected [batch, 16, 7] full-window input")
        first=15-self.history_length
        x=x[:,first:,:]
        h=self.proj(x)+self.pos[:,first:,:]
        for layer in self.blocks: h=layer(h)
        return self.head(self.norm(h[:,-1]))
