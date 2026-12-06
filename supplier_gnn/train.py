"""Training loop for the supplier-selection GNN."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .config import TrainConfig
from .models import DGIDiscriminator, SupplierGNN
from .utils import set_seed


class GNNTrainer:
    """Fit ``SupplierGNN`` on a graph and return criterion scores.

    The trainer optimises a lightweight combination of criterion regression
    and a DGI-style contrastive term so the example can run without any extra
    dependencies or labels.
    """

    def __init__(self, model: SupplierGNN, epochs: int = 200, lr: float = 1e-3,
                 weight_decay: float = 5e-4, dgi_loss_weight: float = 0.5,
                 seed: int = 42, verbose_every: int = 50):
        self.model = model
        self.cfg = TrainConfig(epochs=epochs, lr=lr, weight_decay=weight_decay,
                                dgi_loss_weight=dgi_loss_weight, seed=seed,
                                verbose_every=verbose_every)

    def fit_predict(self, graph) -> np.ndarray:
        set_seed(self.cfg.seed)
        device = next(self.model.parameters()).device
        x = graph.x.to(device)
        adj = graph.adj.to(device)
        target = graph.criterion_y.to(device)

        self.model.train()
        discriminator = DGIDiscriminator(self.model.hidden_dim).to(device)
        optimizer = torch.optim.Adam(
            list(self.model.parameters()) + list(discriminator.parameters()),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )

        for epoch in range(1, self.cfg.epochs + 1):
            optimizer.zero_grad()
            embeddings, predicted = self.model(x, adj)
            criterion_loss = F.mse_loss(predicted, target)

            summary = torch.sigmoid(embeddings.mean(dim=0, keepdim=True))
            permutation = torch.randperm(x.size(0), device=device)
            corrupted_embeddings = self.model.encode(x[permutation], adj)

            positive_logits = discriminator(embeddings, summary)
            negative_logits = discriminator(corrupted_embeddings, summary)
            logits = torch.cat([positive_logits, negative_logits], dim=0)
            labels = torch.cat([
                torch.ones_like(positive_logits),
                torch.zeros_like(negative_logits),
            ], dim=0)
            dgi_loss = F.binary_cross_entropy_with_logits(logits, labels)

            loss = criterion_loss + self.cfg.dgi_loss_weight * dgi_loss
            loss.backward()
            optimizer.step()

            if self.cfg.verbose_every and epoch % self.cfg.verbose_every == 0:
                print(f"epoch {epoch:03d} loss={loss.item():.4f}")

        self.model.eval()
        with torch.no_grad():
            _, scores = self.model(x, adj)
        return scores.detach().cpu().numpy()
