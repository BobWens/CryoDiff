import torch
from torch import nn
from torch.nn import functional as F
from attention import SelfAttention
import sys, os
class TimeEmbedding(nn.Module):
    def __init__(self, n_emd) -> None:
        super().__init__()
        self.n_emd = n_emd
        self.linear_1 = nn.Linear(self.n_emd, 4*self.n_emd)
        self.linear_2 = nn.Linear(4*self.n_emd, 4*self.n_emd)

    def forward(self, x: torch.Tensor):
        x = self.linear_1(x)
        x = F.silu(x)
        x = self.linear_2(x)
        return x
    
class UNET_ResidualBlock(nn.Module):
    def __init__(self,in_channels,out_channels,n_time=128) -> None:
        super().__init__()
        #self.groupnorm_feature = nn.GroupNorm(32,in_channels)
        self.groupnorm_feature = nn.GroupNorm(4,in_channels)
        self.conv_feature = nn.Conv3d(in_channels,out_channels,kernel_size=3,padding=1)
        self.linear_time = nn.Linear(n_time,out_channels)

        #self.groupnorm_merged = nn.GroupNorm(32,out_channels)
        self.groupnorm_merged = nn.GroupNorm(4,out_channels)
        self.conv_merged = nn.Conv3d(out_channels,out_channels,kernel_size=3,padding=1)

        if in_channels==out_channels:
            self.residual_layer = nn.Identity()
        else:
            self.residual_layer = nn.Conv3d(in_channels,out_channels,kernel_size=1,padding=0)
    
    def forward(self,feature:torch.Tensor, time:torch.Tensor):
        residue = feature

        feature = self.groupnorm_feature(feature)
        feature = F.silu(feature)
        feature = self.conv_feature(feature)

        time = F.silu(time)
        time = self.linear_time(time)

        merged = feature + time.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        merged = self.groupnorm_merged(merged)
        merged = F.silu(merged)
        merged = self.conv_merged(merged)
        return merged + self.residual_layer(residue)

class UNET_AttentionBlock(nn.Module):
    def __init__(self, n_head:int, n_emdb:int) -> None:
        super().__init__()
        channels = n_head * n_emdb
        #self.groupnorm = nn.GroupNorm(32,channels,eps = 1e-6)
        self.groupnorm = nn.GroupNorm(4,channels,eps = 1e-6)
        self.conv_input = nn.Conv3d(channels,channels,kernel_size=1,padding=0)
        self.layernorm_1 = nn.LayerNorm(channels)
        self.attention_1 = SelfAttention(n_head,channels,in_proj_bias=False)
        #self.layernorm_2 = nn.LayerNorm(channels)
        self.layernorm_3 = nn.LayerNorm(channels)
        self.linear_geglu_1  = nn.Linear(channels, 4 * channels * 2)
        self.linear_geglu_2 = nn.Linear(4 * channels, channels)
        self.conv_output = nn.Conv3d(channels, channels, kernel_size=1, padding=0)
    
    def forward(self,x):
        residue_long = x
        x = self.groupnorm(x)
        x = self.conv_input(x)
        n, c, l, w, h = x.shape
        x = x.view((n, c, l * h * w))
        x = x.transpose(-1, -2)

        residue_short = x
        x = self.layernorm_1(x)
        x = self.attention_1(x)
        x += residue_short

        residue_short = x
        x = self.layernorm_3(x)
        x, gate = self.linear_geglu_1(x).chunk(2, dim=-1) 
        x = x * F.gelu(gate)
        x = self.linear_geglu_2(x)
        x += residue_short

        x = x.transpose(-1, -2)
        x = x.view((n, c, l, h, w))
        return self.conv_output(x) + residue_long


class Upsample(nn.Module):
    def __init__(self,channels) -> None:
        super().__init__()
        self.conv = nn.Conv3d(channels,channels,kernel_size=3,padding=1)

    def forward(self,x):
        x = F.interpolate(x,scale_factor=2,mode='nearest')
        return self.conv(x)


class SwitchSequential(nn.Sequential):
    def forward(self, x, time):
        for layer in self:
            if isinstance(layer, UNET_ResidualBlock):
                x = layer(x, time)
            else:
                x = layer(x)
        return x


class UNET(nn.Module):
    def __init__(self,
                 number_of_heads=4,
                 n_emd=32,
                 disperse=False,
                 tao=0.1,):
        super().__init__()
        self.nh = number_of_heads
        self.n_emd = n_emd
        self.nch = [n_emd, 2*n_emd, 4*n_emd]
        assert n_emd % number_of_heads== 0, "n_emd should be divisible by number_of_heads"
        self.disperse = disperse
        # if self.disperse:
        #     self.disperse_loss = Disperse_Loss()
        self.tao = tao

        self.encoders = nn.ModuleList([
            SwitchSequential(nn.Conv3d(2, self.n_emd, kernel_size=3, padding=1)),
            SwitchSequential(UNET_ResidualBlock(self.nch[0], self.nch[0], 4*self.n_emd)),
            SwitchSequential(UNET_ResidualBlock(self.nch[0], self.nch[0], 4*self.n_emd)),

            SwitchSequential(nn.Conv3d(self.nch[0], self.nch[0], kernel_size=3, stride=2, padding=1)),
            SwitchSequential(UNET_ResidualBlock(self.nch[0], self.nch[1], 4*self.n_emd)),
            SwitchSequential(UNET_ResidualBlock(self.nch[1], self.nch[1], 4*self.n_emd)),

            SwitchSequential(nn.Conv3d(self.nch[1], self.nch[1], kernel_size=3, stride=2, padding=1)),
            SwitchSequential(UNET_ResidualBlock(self.nch[1], self.nch[2], 4*self.n_emd), UNET_AttentionBlock(self.nh, self.nch[2]//self.nh)),
            SwitchSequential(UNET_ResidualBlock(self.nch[2], self.nch[2], 4*self.n_emd), UNET_AttentionBlock(self.nh, self.nch[2]//self.nh)),

            SwitchSequential(nn.Conv3d(self.nch[2], self.nch[2], kernel_size=3, stride=2, padding=1)),
            SwitchSequential(UNET_ResidualBlock(self.nch[2], self.nch[2], 4*self.n_emd)),
            SwitchSequential(UNET_ResidualBlock(self.nch[2], self.nch[2], 4*self.n_emd)),
        ])
        self.bottleneck = SwitchSequential(
            UNET_ResidualBlock(self.nch[2], self.nch[2], 4*self.n_emd),
            UNET_AttentionBlock(self.nh, self.nch[2]//self.nh), 
            UNET_ResidualBlock(self.nch[2], self.nch[2], 4*self.n_emd),
        )
        self.decoders = nn.ModuleList([
            SwitchSequential(UNET_ResidualBlock(2*self.nch[2], self.nch[2], 4*self.n_emd)),
            SwitchSequential(UNET_ResidualBlock(2*self.nch[2], self.nch[2], 4*self.n_emd)),
            SwitchSequential(UNET_ResidualBlock(2*self.nch[2], self.nch[2], 4*self.n_emd), Upsample(self.nch[2])),

            SwitchSequential(UNET_ResidualBlock(2*self.nch[2], self.nch[2], 4*self.n_emd), UNET_AttentionBlock(self.nh, self.nch[2]//self.nh)),
            SwitchSequential(UNET_ResidualBlock(2*self.nch[2], self.nch[2], 4*self.n_emd), UNET_AttentionBlock(self.nh, self.nch[2]//self.nh)),
            SwitchSequential(UNET_ResidualBlock(self.nch[2] + self.nch[1], self.nch[2], 4*self.n_emd), UNET_AttentionBlock(self.nh, self.nch[2]//self.nh), Upsample(self.nch[2])),

            SwitchSequential(UNET_ResidualBlock(self.nch[2] + self.nch[1], self.nch[1], 4*self.n_emd)),
            SwitchSequential(UNET_ResidualBlock(self.nch[2], self.nch[1], 4*self.n_emd)),
            SwitchSequential(UNET_ResidualBlock(self.nch[1] + self.nch[0], self.nch[1], 4*self.n_emd),Upsample(self.nch[1])),

            SwitchSequential(UNET_ResidualBlock(self.nch[1] + self.nch[0], self.nch[0], 4*self.n_emd)),
            SwitchSequential(UNET_ResidualBlock(self.nch[1], self.nch[0], 4*self.n_emd)),
            SwitchSequential(UNET_ResidualBlock(self.nch[1], self.nch[0], 4*self.n_emd)),
        ])

    def forward(self,x,time):
        skip_connections = []
        for layers in self.encoders:

            x = layers(x,time)
            skip_connections.append(x)
        x = self.bottleneck(x, time)
        z = x.clone()
        # if self.disperse:
        #     dis_loss = self.disperse_loss(x, 0.1)
        for layers in self.decoders:
            # Since we always concat with the skip connection of the encoder, the number of features increases before being sent to the decoder's layer
            x = torch.cat((x, skip_connections.pop()), dim=1) 
            x = layers(x, time)

        if self.disperse:
            # return x, dis_loss
            return x, z
        return x
    

    
# from scipy.spatial.distance import pdist
import numpy as np
import torch.nn.functional as F
class Disperse_Loss(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, z, tao):
        z = z.view(z.shape[0], -1)
        z = F.normalize(z, p=2, dim=1)
        D = torch.pdist(z, 2)**2
        D = D/z.shape[1]
        return torch.log(torch.mean(torch.exp(-1*D/tao)))
    
    
class UNET_OutputLayer(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.groupnorm = nn.GroupNorm(4, in_channels)
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
    def forward(self,x):
        x =self.groupnorm(x)
        x = F.silu(x)
        x =self.conv(x)
        return x
    
class UNET_MapqLayer(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__()

        self.block_list = nn.ModuleList()
        for _ in range(4):
            self.block_list.append(nn.Sequential(
            nn.GroupNorm(4, in_channels),
            nn.SiLU(),
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1),
        ))
            self.last_layer = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self,x):
        for block in self.block_list:
            res = x
            x = block(x)
            x = x + res
        return self.last_layer(x)
    
class UNET_MapqLayer2(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__()

        self.block_list = nn.ModuleList()

        for _ in range(4):
            self.block_list.append(nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(),
            
        ))
            self.last_layer = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self,x):
        for block in self.block_list:
            res = x
            x = block(x)
            x = x + res
        return self.last_layer(x)
    
class Diffusion(nn.Module):
    def __init__(self,
                 num_heads,
                 n_emd,
                 mapq = False,
                 disperse = False,
                 tao = 0.5,
                 device = 'cuda',):
        super().__init__()
        self.device = device
        self.num_heads = num_heads
        self.n_emd = n_emd
        self.disperse = disperse
        self.tao = tao
        self.mapq = mapq

        self.time_embedding = TimeEmbedding(n_emd = self.n_emd)
        self.unet = UNET(self.num_heads, self.n_emd, self.disperse, self.tao)
        # self.mapq_layer = UNET_MapqLayer2(self.n_emd, 1)

        self.final = UNET_OutputLayer(self.n_emd, 1)

    def forward(self,latent,time) -> torch.Tensor:
        #print(latent.shape)
        #print (time.shape)
        #print(self.time_embedding.device)
        time = time.to(self.device)
        time = self.time_embedding(time)
        if self.disperse:
            output, dis_loss = self.unet(latent, time)
            output = self.final(output)
            return output, dis_loss
        elif self.mapq:
            x = self.unet(latent, time)
            mapq_map = self.mapq_layer(x)
            x = self.final(x)
            return x, mapq_map
        else:
            output = self.unet(latent, time)
            output = self.final(output)
            return output
        


