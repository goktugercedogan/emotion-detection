import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence

def mask_pool(x,lengths):
    mask=torch.arange(x.shape[1],device=x.device)[None,:]<lengths[:,None]
    n=mask.sum(1,keepdim=True).clamp_min(1)
    mean=(x.float()*mask[:,:,None]).sum(1)/n
    var=((x.float()-mean[:,None])**2*mask[:,:,None]).sum(1)/n
    return torch.cat([mean,torch.sqrt(var+1e-6)],-1)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,24,3,padding=1),nn.GroupNorm(4,24),nn.GELU(),nn.MaxPool2d((2,1)),
            nn.Conv2d(24,48,3,padding=1),nn.GroupNorm(8,48),nn.GELU(),nn.MaxPool2d((2,1)),
            nn.Conv2d(48,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU())
        self.head=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,6))
    def forward(self,x,lengths):
        x=self.net(x[:,None]).mean(2).transpose(1,2)
        return self.head(mask_pool(x,lengths))

class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__();self.rnn=nn.LSTM(40,96,num_layers=2,batch_first=True,bidirectional=True,dropout=.2)
        self.head=nn.Sequential(nn.Linear(384,128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,6))
    def forward(self,x,lengths):
        seq=pack_padded_sequence(x.transpose(1,2),lengths.cpu(),batch_first=True,enforce_sorted=False)
        seq,_=self.rnn(seq);seq,_=pad_packed_sequence(seq,batch_first=True)
        return self.head(mask_pool(seq,lengths))

class WLSHead(nn.Module):
    def __init__(self,layers,dim):
        super().__init__();self.weights=nn.Parameter(torch.zeros(layers));self.layers=layers;self.dim=dim
        self.head=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,256),nn.GELU(),nn.Dropout(.3),nn.Linear(256,6))
    def forward(self,x,lengths=None):
        return self.head((x.float()*self.weights.softmax(0)[None,:,None]).sum(1))

class WavLM(nn.Module):
    def __init__(self,model_id,revision,mode):
        super().__init__()
        from transformers import WavLMModel
        self.backbone=WavLMModel.from_pretrained(model_id,revision=revision)
        # Waveform augmentation is controlled explicitly by Records; disable native hidden masking.
        self.backbone.config.apply_spec_augment=False
        self.mode=mode;self.head=WLSHead(self.backbone.config.num_hidden_layers+1,self.backbone.config.hidden_size*2)
        self.backbone.requires_grad_(mode=='full')
        if mode=='partial':
            for layer in self.backbone.encoder.layers[-2:]:layer.requires_grad_(True)
        if mode in ['partial','full']:self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    def pooled(self,x,lengths):
        if self.mode=='frozen':self.backbone.eval()
        mask=torch.arange(x.shape[1],device=x.device)[None,:]<lengths[:,None]
        out=self.backbone(x,attention_mask=mask.long(),output_hidden_states=True)
        lens=self.backbone._get_feat_extract_output_lengths(lengths)
        return torch.stack([mask_pool(s,lens) for s in out.hidden_states],1)
    def forward(self,x,lengths):
        return self.head(self.pooled(x,lengths))
