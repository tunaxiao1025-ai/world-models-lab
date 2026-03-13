"""
Simple RSSM (Recurrent State Space Model) for latent dynamics.
Educational implementation inspired by Dreamer.
"""
import torch
import torch.nn as nn


class RSSM(nn.Module):
    """
    RSSM: Recurrent State Space Model
    
    Has two components:
    - Deterministic hidden state h_t (GRU)
    - Stochastic latent state z_t (sampled from distribution)
    
    Prior: p(z_t | h_t) - predicted before seeing observation
    Posterior: q(z_t | h_t, x_t) - updated with observation
    """
    
    def __init__(
        self,
        latent_dim: int = 32,
        action_dim: int = 3,
        hidden_dim: int = 200,
        num_categories: int = 32,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_categories = num_categories  # for discrete latent
        
        # GRU for deterministic hidden state
        # Input: latent (one-hot or embed) + action
        self.gru = nn.GRUCell(latent_dim + action_dim, hidden_dim)
        
        # Prior network: predict latent distribution from hidden state
        self.prior_fc = nn.Sequential(
            nn.Linear(hidden_dim, num_categories * latent_dim),
        )
        
        # Posterior network: infer latent from hidden + image embedding
        self.posterior_fc = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim * 2, num_categories * latent_dim),
        )
        
        # Output model: predict next latent and reward
        self.output_fc = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim + 1),  # next latent + reward
        )
    
    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Initialize hidden state."""
        return torch.zeros(batch_size, self.hidden_dim, device=device)
    
    def get_prior(self, h: torch.Tensor) -> torch.Tensor:
        """Get prior distribution over latent (before observing)."""
        logits = self.prior_fc(h)
        logits = logits.view(-1, self.num_categories, self.latent_dim)
        return logits  # [B, num_categories, latent_dim]
    
    def get_posterior(self, h: torch.Tensor, z_prev: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:
        """Get posterior distribution over latent (after observing)."""
        # Combine hidden, previous latent, and image embedding
        h_combined = torch.cat([h, z_prev, embed], dim=-1)
        logits = self.posterior_fc(h_combined)
        logits = logits.view(-1, self.num_categories, self.latent_dim)
        return logits
    
    def sample_latent(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample from categorical distribution."""
        # Gumbel-softmax sampling
        temperature = 1.0
        gumbel = -torch.log(-torch.log(torch.rand_like(logits) + 1e-20) + 1e-20)
        soft = torch.softmax((logits + gumbel) / temperature, dim=1)
        # Straight-through estimator
        index = soft.max(dim=1, keepdim=True)[1]
        one_hot = torch.zeros_like(soft).scatter_(1, index, 1.0)
        z = one_hot + (soft - soft.detach())
        # Expected latent
        z_expanded = (z * torch.arange(self.latent_dim, device=z.device)).sum(dim=1)
        return z_expanded, z
    
    def forward(
        self,
        h: torch.Tensor,
        z_prev: torch.Tensor,
        action: torch.Tensor,
        embed: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        One step of RSSM.
        
        Args:
            h: hidden state [B, hidden_dim]
            z_prev: previous latent [B, latent_dim]
            action: action taken [B, action_dim]
            embed: image embedding (for posterior) [B, embed_dim] or None
            
        Returns:
            dict with keys: h, z, prior_logits, posterior_logits (if embed given)
        """
        # Update hidden state
        z_action = torch.cat([z_prev, action], dim=-1)
        h = self.gru(z_action, h)
        
        # Get prior (predicted latent distribution)
        prior_logits = self.get_prior(h)
        
        # Sample from prior
        z, _ = self.sample_latent(prior_logits)
        
        result = {"h": h, "z": z, "prior_logits": prior_logits}
        
        # If we have embedding, compute posterior
        if embed is not None:
            posterior_logits = self.get_posterior(h, z_prev, embed)
            z_post, _ = self.sample_latent(posterior_logits)
            result["z"] = z_post  # use posterior sample
            result["posterior_logits"] = posterior_logits
        
        return result


class RSSMTrainer:
    """Helper for training RSSM."""
    
    def __init__(self, model: RSSM, optimizer: torch.optim.Optimizer, device: torch.device):
        self.model = model
        self.optimizer = optimizer
        self.device = device
    
    def step(self, batch: dict) -> dict[str, float]:
        """One training step."""
        # Unpack batch
        h = batch["h"].to(self.device)          # [T, B, hidden]
        z = batch["z"].to(self.device)          # [T, B, latent]
        action = batch["action"].to(self.device)  # [T, B, action]
        embed = batch["embed"].to(self.device)    # [T, B, embed]
        
        T, B = z.shape[:2]
        
        # Initialize
        h_t = self.model.init_hidden(B, self.device)
        
        total_kl = 0.0
        
        for t in range(T):
            z_prev = z[t - 1] if t > 0 else torch.zeros(B, self.latent_dim, device=self.device)
            action_t = action[t]
            embed_t = embed[t]
            
            result = self.model(h_t, z_prev, action_t, embed_t)
            h_t = result["h"]
            
            # KL between prior and posterior
            if "posterior_logits" in result:
                kl = kl_divergence(result["prior_logits"], result["posterior_logits"])
                total_kl += kl
        
        # Dummy loss for now (in practice, you'd have reconstruction loss too)
        loss = total_kl / T
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return {"loss": loss.item(), "kl": total_kl.item() / T}


def kl_divergence(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """KL divergence between two categorical distributions (logits)."""
    p = torch.softmax(logits_p, dim=1)
    log_p = torch.log_softmax(logits_p, dim=1)
    log_q = torch.log_softmax(logits_q, dim=1)
    return (p * (log_p - log_q)).sum(dim=1).mean()


if __name__ == "__main__":
    # Quick test
    model = RSSM(latent_dim=32, action_dim=3)
    h = model.init_hidden(4, torch.device("cpu"))
    z = torch.randn(4, 32)
    action = torch.randn(4, 3)
    embed = torch.randn(4, 256)
    
    result = model(h, z, action, embed)
    print(f"Hidden: {result['h'].shape}")
    print(f"Latent: {result['z'].shape}")
    print("RSSM test passed!")
