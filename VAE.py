"""
Implements a convolutional VAE with optional posterior flows:
- Planar flows
- Radial flows
- Inverse Autoregressive Flow (IAF) via nflows
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
# IAF via nflows
from nflows.transforms.autoregressive import MaskedAffineAutoregressiveTransform
from nflows.transforms.permutations import ReversePermutation
from nflows.transforms.base import CompositeTransform


class Model(nn.Module):
    def __init__(self, latent_dim,device,use_flow=True, flow_type='planar'):
        """Convolutional VAE with optional posterior flows.

        Args:
            latent_dim: dimension of embedding
            device: run on cpu or gpu
            use_flow: whether to use normalizing flows in the posterior
            low_type: One of {'planar', 'radial', 'iaf'}.
        """
        super(Model, self).__init__()
        self.device = device
        self.latent_dim = latent_dim
        self.use_flow = use_flow
        self.flow_type = flow_type

        # Build the flow stack
        if self.use_flow:
            self.num_flows = 12  # used 12 for planar/radial, 4 autoregressive layers for IAF below
            if self.flow_type == 'planar':
                self.flows = nn.ModuleList([PlanarFlow(latent_dim) for _ in range(self.num_flows)])
            elif self.flow_type == 'radial':
                self.flows = nn.ModuleList([RadialFlow(latent_dim) for _ in range(self.num_flows)])
            elif self.flow_type == 'iaf':
                self.flows = nn.ModuleList([IAFFlow(latent_dim, hidden=2*latent_dim, num_layers=4, context_dim=512)])
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, 1, 2),  # B,  32, 28, 28
            nn.ReLU(True),
            nn.Conv2d(32, 32, 4, 2, 1),  # B,  32, 14, 14
            nn.ReLU(True),
            nn.Conv2d(32, 64, 4, 2, 1),  # B,  64,  7, 7
        )

        self.enc_fc = nn.Linear(64 * 7 * 7, 512)  # context for IAF
        self.mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.logvar = nn.Linear(64 * 7 * 7, latent_dim)

        self.upsample = nn.Linear(latent_dim, 64 * 7 * 7)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1),  # B,  64,  14,  14
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 32, 4, 2, 1, 1),  # B,  32, 28, 28
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 1, 4, 1, 2),  # B, 1, 28, 28
            nn.Sigmoid()
        )


    def sample(self,sample_size,mu=None,logvar=None):
        '''
        Generate images either from the prior p(z)=N(0,I) (if mu/logvar None)
        or from the approximate posterior q(z|x) by reparameterization.

        :param sample_size: Number of samples
        :param mu: z mean, None for prior (init with zeros)
        :param logvar: z logstd, None for prior (init with zeros)
        '''
        if (mu is None) and (logvar is None):
            # Unconditional generation (prior)
            z = torch.randn(sample_size, self.latent_dim, device=self.device)
        else:
            # Conditional: sample z0 ~ q(z0|x) and pass through flows if any
            _, z, _ = self.z_sample(mu, logvar, h=None)
        #TODO
        unsampled = self.upsample(z)
        unsampled = unsampled.view(-1, 64, 7, 7)
        samples = self.decoder(unsampled)

        return samples


    def z_sample(self, mu, logvar, h=None):
        # Reparameterize z0 ~ q(z0|x) and (optionally) transform via flows to zK.
        #TODO
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z0 = mu + std * eps
        z = z0
        if not self.use_flow:
            return z0, z, None

        sum_log_abs_det_jacobians = torch.zeros(z.size(0)).to(self.device)

        for flow in self.flows:
            if isinstance(flow, IAFFlow):
                z, log_det_i = flow(z, context=h)
            else:
                z, log_det_i = flow(z)
            sum_log_abs_det_jacobians += log_det_i.view(-1)

        return z0, z, sum_log_abs_det_jacobians

    def loss(self,x,recon,mu,logvar, zK, log_det=None, z0=None, return_parts=False):
        """
        Negative ELBO:
            L = BCE(x || recon) + KL(q(zK|x) || p(z))
        With flows:
            log q(zK|x) = log q(z0|x) - sum log|det J|
            KL = E_q [ log q(zK|x) - log p(zK) ]
        """
        #TODO
        bce = F.binary_cross_entropy(recon, x, reduction='sum')

        if log_det is None:
            kl_div = -0.5 * torch.sum(1 + logvar - torch.pow(mu,2) - torch.exp(logvar))
        else:
            if z0 is None:
                std = torch.exp(0.5 * logvar)
                z0 = mu + std * torch.randn_like(std)
            log_q_z0 = -0.5 * torch.sum(logvar + torch.pow((z0 - mu), 2) / torch.exp(logvar), dim=1)
            log_p_zk = -0.5 * torch.sum(zK ** 2, dim=1)
            kl_div = torch.sum(log_q_z0 - log_p_zk - log_det)
        ELBO = bce + kl_div
        if return_parts:
            return bce, kl_div
        return ELBO

    def forward(self, x):
        # Full forward pass: encode -> sample (with flows) -> decode.
        #TODO
        encoded = self.encoder(x)
        encoded = encoded.view(encoded.size(0), -1)
        h = torch.relu(self.enc_fc(encoded))
        mu = self.mu(encoded)
        logvar = self.logvar(encoded)

        z0, zK, log_det = self.z_sample(mu, logvar, h)

        unsampled = self.upsample(zK)
        unsampled = unsampled.view(-1, 64, 7, 7)
        recon = self.decoder(unsampled)

        return recon, mu, logvar, log_det, z0, zK

class PlanarFlow(nn.Module):
    # Planar flow: f(z) = z + û * tanh(w^T z + b)
    def __init__(self, latent_dim):
        super().__init__()
        self.u = nn.Parameter(torch.randn(1, latent_dim)*0.01)
        self.w = nn.Parameter(torch.randn(1, latent_dim)*0.01)
        self.b = nn.Parameter(torch.zeros(1))
        self.a = nn.Parameter(torch.tensor(0.0))

    def forward(self, z):
        # compute u_hat to guarantee 1 + w^T u_hat > 0
        wu = (self.w @ self.u.t()).squeeze()
        m = -1.0 + F.softplus(self.a)
        u_hat = self.u + ((m - wu) * self.w) / (self.w @ self.w.t() + 1e-8)

        linear = z @ self.w.t() + self.b
        h = torch.tanh(linear)
        z_new = z + u_hat * h

        psi = (1 - torch.tanh(linear) ** 2) * self.w
        det_term = psi @ u_hat.t()
        log_det = torch.log(1 + det_term + 1e-8).view(-1)

        return z_new, log_det


class RadialFlow(nn.Module):
    # Radial flow: f(z) = z + β h(α, r) (z - z0), with r = ||z - z0||,  h(α, r) = 1 / (α + r)
    def __init__(self, latent_dim):
        super().__init__()
        self.z0 = nn.Parameter(torch.randn(1, latent_dim)*0.01)
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.beta = nn.Parameter(torch.tensor(0.0))

    def forward(self, z):
        diff = z - self.z0
        r = torch.norm(diff, dim=1, keepdim=True)
        alpha = F.softplus(self.alpha)
        beta  = -alpha + F.softplus(self.beta)

        h = 1.0 / (alpha + r)
        z_new = z + beta * h * diff

        d = z.size(1)

        term1 = (d - 1) * torch.log1p(beta * h).view(-1)
        term2 = torch.log1p((beta * h).view(-1) - (beta * h.pow(2) * r).view(-1))
        log_det = term1 + term2
        return z_new, log_det

class IAFFlow(nn.Module):
    # Inverse Autoregressive Flow (IAF) using nflows.
    def __init__(self, latent_dim, hidden=None, num_layers=3, context_dim=512):
        super().__init__()
        if hidden is None:
            hidden = latent_dim * 2

        blocks = []
        for _ in range(num_layers):
            blocks.append(ReversePermutation(features=latent_dim))
            blocks.append(MaskedAffineAutoregressiveTransform(
                features=latent_dim,
                hidden_features=hidden,
                context_features=context_dim
            ))
        
        self.transform = CompositeTransform(blocks)

    def forward(self, z, context):
        # Apply the composite IAF transform.
        z_k, log_abs_det = self.transform.forward(z, context=context)
        return z_k, log_abs_det