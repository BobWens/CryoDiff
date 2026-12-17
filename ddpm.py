import torch
import numpy as np
from torch.cuda.amp import autocast, GradScaler
import logging, os



def get_time_embedding(timestep):
    freqs = torch.pow(10000, -torch.arange(start=0, end=16, dtype=torch.float32) / 16) 
    x = torch.tensor([timestep], dtype=torch.float32)[:, None] * freqs[None]
    #timestep = timestep.float()[:, None]  
    #x = timestep * freqs[None]  
    return torch.cat([torch.cos(x), torch.sin(x)], dim=-1)

class DDPMSampler:
    def __init__(self,num_training_steps = 500,beta_start: float = 0.00085,beta_end: float = 0.0120):
        self.device = torch.device("cuda")
        self.betas = torch.linspace(beta_start ** 0.5,beta_end ** 0.5,num_training_steps,dtype=torch.float32)**2
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas,dim=0)
        self.one = torch.tensor(1.0)
        self.eta = torch.tensor(0.0)
        #self.generator = generator
        self.num_train_timesteps = num_training_steps
        #self.timesteps = torch.from_numpy(np.arange(0,num_training_steps)[::-1].copy())
        self.timesteps = torch.arange(num_training_steps - 1, -1, step=-1)


    def set_inference_timesteps(self,num_inference_steps=50):
        self.num_inference_steps = num_inference_steps
        step_ratio = self.num_train_timesteps // self.num_inference_steps
        timesteps = (np.arange(0,num_inference_steps) * step_ratio).round()[::-1].copy().astype(np.int64)
        self.timesteps = torch.from_numpy(timesteps)
        
        self.sub_timesteps = self.timesteps

        

    def _get_previous_timestep(self,timestep:int)->int:
        prev_t = timestep - self.num_train_timesteps // self.num_inference_steps
        return prev_t

    def _get_variance(self,timestep:int)->torch.Tensor:
        prev_t = self._get_previous_timestep(timestep)
        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = self.alphas_cumprod[prev_t]
        current_beta = 1 - alpha_prod_t / alpha_prod_t_prev
        variance = (1 - alpha_prod_t_prev) / (1-alpha_prod_t)*current_beta
        variance = torch.clamp(variance,min = 1e-20)
        return variance
    
    def set_strength(self,strength = 1):
        start_step = self.num_inference_steps - int(self.num_inference_steps * strength)
        self.timesteps = self.timesteps[start_step:]
        self.start_step = start_step
        
    def _step(self,timestep: int,
            latents:torch.Tensor,
            epsilon:torch.Tensor,
            device,):
        
        t = timestep
        prev_t = self._get_previous_timestep(t)
        # 1. compute alphas, betas
        alpha_prod_t = self.alphas_cumprod[t]
        alpha_prod_t_prev = self.alphas_cumprod[prev_t] if prev_t >= 0 else self.one
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        current_alpha_t = alpha_prod_t / alpha_prod_t_prev
        current_beta_t = 1 - current_alpha_t

        # # 2. compute predicted original sample from predicted noise also called
        # pred_original_sample = (latents - beta_prod_t ** (0.5)*epsilon)/alpha_prod_t**0.5
        # # 3. Compute coefficients for pred_original_sample x_0 and current sample x_t
        # pred_original_sample_coeff = (alpha_prod_t_prev ** (0.5)*current_beta_t) / beta_prod_t
        # current_sample_coeff = current_alpha_t **(0.5) * beta_prod_t_prev / beta_prod_t
        
        # 3'. Compute coefficients for latents and epsilon
        lantent_coff = (alpha_prod_t_prev ** 0.5)/(alpha_prod_t**0.5)
        epsilon_coeff = -1*(beta_prod_t**0.5 * alpha_prod_t_prev ** 0.5)/(alpha_prod_t**0.5) + (beta_prod_t_prev - self.eta*self._get_variance(t))**0.5
        # 4. Compute predicted previous sample µ_t
        # pred_prev_sample = pred_original_sample_coeff * pred_original_sample + current_sample_coeff*latents
        pred_prev_sample = lantent_coff * latents + epsilon_coeff * epsilon

        
        # 5. Add noise
        variance = 0
        if t>0 and self.eta != 0:
            device = epsilon.device
            noise = torch.randn(epsilon.shape,device=device,dtype=epsilon.dtype)
            variance = self.eta * (self._get_variance(t)**0.5)*noise
            pred_prev_sample = pred_prev_sample + variance
        
        return pred_prev_sample
    

    def step(self,timestep: int,
             latents:torch.Tensor,
             epsilon:torch.Tensor,
             device,):
        
        t = timestep
        prev_t = self._get_previous_timestep(t)
        # 1. compute alphas, betas
        alpha_prod_t = self.alphas_cumprod[t]
        alpha_prod_t_prev = self.alphas_cumprod[prev_t] if prev_t >= 0 else self.one
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        current_alpha_t = alpha_prod_t / alpha_prod_t_prev
        current_beta_t = 1 - current_alpha_t

        # # 2. compute predicted original sample from predicted noise also called
        # pred_original_sample = (latents - beta_prod_t ** (0.5)*epsilon)/alpha_prod_t**0.5
        # # 3. Compute coefficients for pred_original_sample x_0 and current sample x_t
        # pred_original_sample_coeff = (alpha_prod_t_prev ** (0.5)*current_beta_t) / beta_prod_t
        # current_sample_coeff = current_alpha_t **(0.5) * beta_prod_t_prev / beta_prod_t
        
        # 3'. Compute coefficients for latents and epsilon
        lantent_coff = ((alpha_prod_t_prev ** (0.5)*current_beta_t) / (beta_prod_t * alpha_prod_t**0.5)) + (current_alpha_t **(0.5) * beta_prod_t_prev / beta_prod_t)
        epsilon_coeff = (-1 * alpha_prod_t_prev ** (0.5) * current_beta_t)/(alpha_prod_t**0.5 * beta_prod_t**0.5)
        # 4. Compute predicted previous sample µ_t
        # pred_prev_sample = pred_original_sample_coeff * pred_original_sample + current_sample_coeff*latents
        pred_prev_sample = lantent_coff * latents + epsilon_coeff * epsilon

        
        # 5. Add noise
        variance = 0
        if t>0:
            device = epsilon.device
            noise = torch.randn(epsilon.shape,device=device,dtype=epsilon.dtype)
            variance = (self._get_variance(t)**0.5)*noise
        pred_prev_sample = pred_prev_sample + variance
        
        return pred_prev_sample
    


    
    def add_noise(self,original_samples:torch.FloatTensor,timesteps: torch.IntTensor)->torch.FloatTensor:

        alphas_cumprod = self.alphas_cumprod.to(device=original_samples.device, dtype=original_samples.dtype)
        timesteps = timesteps.to(original_samples.device)
        sqrt_alpha_prod = alphas_cumprod[timesteps]**0.5
        sqrt_alpha_prod = sqrt_alpha_prod.flatten()
        while len(sqrt_alpha_prod.shape) < len(original_samples.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
        sqrt_one_minus_alpha_prod = (1 - alphas_cumprod[timesteps]) ** 0.5
        sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.flatten()
        while len(sqrt_one_minus_alpha_prod.shape) < len(original_samples.shape):
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
        noise = torch.randn(original_samples.shape, device=original_samples.device, dtype=original_samples.dtype)

        noisy_samples = sqrt_alpha_prod * original_samples + sqrt_one_minus_alpha_prod * noise

        return noisy_samples, noise

    def _get_coeff(self, t):
        prev_t = self._get_previous_timestep(t)
        alpha_prod_t = self.alphas_cumprod[t]
        alpha_prod_t_prev = self.alphas_cumprod[prev_t] if prev_t >= 0 else self.one
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        current_alpha_t = alpha_prod_t / alpha_prod_t_prev
        lantent_coff = (alpha_prod_t_prev ** 0.5)/(alpha_prod_t**0.5)
        epsilon_coeff = -1*(beta_prod_t**0.5 * alpha_prod_t_prev ** 0.5)/(alpha_prod_t**0.5) + (beta_prod_t_prev - self.eta*self._get_variance(t))**0.5
        return lantent_coff, epsilon_coeff



    