"""
Training Losses

Implements loss functions for the player embedding pipeline:
1. InfoNCE contrastive loss (primary)
2. Reliability-weighted losses
3. Auxiliary losses (role classification, consistency, etc.)
4. Multi-task learning heads (position prediction, event prediction)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, List


class InfoNCELoss(nn.Module):
    """
    InfoNCE contrastive loss for player embeddings.
    
    Pulls together embeddings of the same player (positives) and
    pushes apart embeddings of different players (negatives).
    
    For a batch of player embeddings:
    - Positives: Same player, different match/time (via data augmentation or sampling)
    - Negatives: Different players in the batch
    
    Loss = -log(exp(sim(z_i, z_j) / τ) / Σ_k exp(sim(z_i, z_k) / τ))
    
    Args:
        temperature: Softmax temperature (lower = sharper distribution)
        reduction: Loss reduction ('mean', 'sum', 'none')
    """
    
    def __init__(
        self,
        temperature: float = 0.07,
        reduction: str = "mean",
    ):
        super().__init__()
        
        self.temperature = temperature
        self.reduction = reduction
    
    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss.
        
        Args:
            embeddings: [B, D] L2-normalized embeddings
            labels: [B] player IDs (same ID = positive pair)
            mask: [B] optional mask for valid samples
            
        Returns:
            Scalar loss
        """
        device = embeddings.device
        batch_size = embeddings.shape[0]
        
        # Compute similarity matrix
        # [B, B] = [B, D] @ [D, B]
        sim_matrix = torch.matmul(embeddings, embeddings.t()) / self.temperature
        
        # Create positive mask (same player = 1)
        labels = labels.view(-1, 1)
        positive_mask = torch.eq(labels, labels.t()).float()  # [B, B]
        
        # Remove self-similarity from positives
        self_mask = torch.eye(batch_size, device=device)
        positive_mask = positive_mask - self_mask
        
        # For numerical stability, subtract max
        logits_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        logits = sim_matrix - logits_max.detach()
        
        # Compute log_sum_exp for denominator (exclude self)
        exp_logits = torch.exp(logits) * (1 - self_mask)
        log_sum_exp = torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)
        
        # Compute loss for each positive pair
        # Sum over all positives for each anchor
        n_positives = positive_mask.sum(dim=1)
        
        # Handle case with no positives
        has_positive = n_positives > 0
        
        # Log probability of positives
        log_prob = logits - log_sum_exp  # [B, B]
        
        # Mean log prob over positives for each anchor
        # Masked sum / count
        pos_log_prob = (positive_mask * log_prob).sum(dim=1)
        pos_log_prob = pos_log_prob / n_positives.clamp(min=1)
        
        # Loss is negative log prob
        loss = -pos_log_prob
        
        # Zero out loss for anchors without positives
        loss = loss * has_positive.float()
        
        # Apply sample mask
        if mask is not None:
            loss = loss * mask.float()
            valid_count = mask.sum().clamp(min=1)
        else:
            valid_count = has_positive.sum().clamp(min=1)
        
        # Reduce
        if self.reduction == "mean":
            return loss.sum() / valid_count
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss.
    
    Extension of InfoNCE that handles multiple positives per anchor
    more elegantly by treating each positive pair independently.
    
    Reference: Khosla et al., "Supervised Contrastive Learning"
    """
    
    def __init__(
        self,
        temperature: float = 0.07,
        base_temperature: float = 0.07,
    ):
        super().__init__()
        
        self.temperature = temperature
        self.base_temperature = base_temperature
    
    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute SupCon loss.
        
        Args:
            features: [B, D] L2-normalized embeddings
            labels: [B] player IDs
            mask: [B] optional validity mask
            
        Returns:
            Scalar loss
        """
        device = features.device
        batch_size = features.shape[0]
        
        # Mask for same class (excluding self)
        labels = labels.contiguous().view(-1, 1)
        class_mask = torch.eq(labels, labels.T).float().to(device)
        
        # Self mask
        self_mask = torch.eye(batch_size, device=device)
        
        # Positive mask: same class, not self
        positive_mask = class_mask - self_mask
        
        # Negative mask: different class
        negative_mask = 1 - class_mask
        
        # Compute logits
        anchor_dot_contrast = torch.matmul(features, features.T) / self.temperature
        
        # For numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        
        # Compute log_softmax
        exp_logits = torch.exp(logits) * (1 - self_mask)
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)
        
        # Compute mean of log-likelihood over positives
        n_positives = positive_mask.sum(dim=1)
        mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1) / n_positives.clamp(min=1)
        
        # Loss
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        
        # Only include samples with at least one positive
        has_positive = n_positives > 0
        loss = loss * has_positive.float()
        
        if mask is not None:
            loss = loss * mask.float()
            return loss.sum() / mask.sum().clamp(min=1)
        
        return loss.sum() / has_positive.sum().clamp(min=1)


class ReliabilityWeightedLoss(nn.Module):
    """
    Wrapper that weights any loss by reliability scores.
    
    Players with higher reliability (more data) contribute more to the loss.
    This prevents noisy gradients from low-data players.
    
    weighted_loss = (reliability * base_loss).mean() / reliability.mean()
    """
    
    def __init__(
        self,
        base_loss: nn.Module,
        min_weight: float = 0.1,
    ):
        super().__init__()
        
        self.base_loss = base_loss
        self.min_weight = min_weight
    
    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        reliability: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Compute reliability-weighted loss.
        
        Args:
            embeddings: [B, D] embeddings
            labels: [B] labels
            reliability: [B] or [B, 1] reliability scores in [0, 1]
            
        Returns:
            Weighted scalar loss
        """
        # Get per-sample loss
        base_loss_fn = self.base_loss
        base_loss_fn.reduction = "none"
        
        per_sample_loss = base_loss_fn(embeddings, labels, **kwargs)  # [B]
        
        # Flatten reliability
        if reliability.dim() > 1:
            reliability = reliability.squeeze(-1)
        
        # Clamp minimum weight
        weights = reliability.clamp(min=self.min_weight)
        
        # Weighted average
        weighted_loss = (weights * per_sample_loss).sum() / weights.sum().clamp(min=1e-8)
        
        return weighted_loss


class AuxiliaryLosses(nn.Module):
    """
    Collection of auxiliary losses for multi-task training:
    
    1. Role classification loss
    2. Event type prediction loss (reconstructive)
    3. Global consistency loss
    4. Triplet loss (optional alternative to InfoNCE)
    """
    
    def __init__(
        self,
        n_roles: int = 10,
        n_event_types: int = 30,
        consistency_weight: float = 0.1,
        role_weight: float = 0.1,
        event_pred_weight: float = 0.05,
    ):
        super().__init__()
        
        self.consistency_weight = consistency_weight
        self.role_weight = role_weight
        self.event_pred_weight = event_pred_weight
        
        # Role classification
        self.role_loss = nn.CrossEntropyLoss(reduction="mean")
        
        # Event type prediction
        self.event_loss = nn.CrossEntropyLoss(reduction="mean")
    
    def role_classification_loss(
        self,
        role_logits: torch.Tensor,
        role_labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute role classification loss.
        
        Args:
            role_logits: [B, n_roles] predicted logits
            role_labels: [B] ground truth role indices
            mask: [B] optional validity mask
        """
        if mask is not None:
            role_logits = role_logits[mask]
            role_labels = role_labels[mask]
        
        if role_labels.numel() == 0:
            return torch.tensor(0.0, device=role_logits.device)
        
        return self.role_loss(role_logits, role_labels)
    
    def event_prediction_loss(
        self,
        event_logits: torch.Tensor,
        event_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute event type prediction loss.
        
        Args:
            event_logits: [B, n_events] predicted logits
            event_labels: [B] ground truth event type indices
        """
        return self.event_loss(event_logits, event_labels)
    
    def consistency_loss(
        self,
        data_embeddings: torch.Tensor,
        global_embeddings: torch.Tensor,
        reliability: Optional[torch.Tensor] = None,
        margin: float = 0.1,
    ) -> torch.Tensor:
        """
        Compute consistency loss between data and global embeddings.
        
        Encourages data embeddings to stay close to global priors,
        especially for low-data players.
        
        Args:
            data_embeddings: [B, D] from event GNN + Transformer
            global_embeddings: [B, D] from global player graph
            reliability: [B] reliability scores
            margin: Only penalize if distance > margin
        """
        # Cosine distance
        cos_sim = F.cosine_similarity(data_embeddings, global_embeddings, dim=-1)
        distance = 1 - cos_sim  # [B]
        
        # Margin loss
        loss = F.relu(distance - margin)
        
        # Weight by inverse reliability (more regularization for low-data)
        if reliability is not None:
            if reliability.dim() > 1:
                reliability = reliability.squeeze(-1)
            weights = 1 - reliability  # High reliability = low weight
            loss = loss * weights
        
        return loss.mean()
    
    def forward(
        self,
        role_logits: Optional[torch.Tensor] = None,
        role_labels: Optional[torch.Tensor] = None,
        event_logits: Optional[torch.Tensor] = None,
        event_labels: Optional[torch.Tensor] = None,
        data_embeddings: Optional[torch.Tensor] = None,
        global_embeddings: Optional[torch.Tensor] = None,
        reliability: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all auxiliary losses.
        
        Returns:
            Dict with individual losses and total weighted sum
        """
        losses = {}
        total = 0.0
        
        # Role classification
        if role_logits is not None and role_labels is not None:
            role_loss = self.role_classification_loss(role_logits, role_labels)
            losses["role_loss"] = role_loss
            total = total + self.role_weight * role_loss
        
        # Event prediction
        if event_logits is not None and event_labels is not None:
            event_loss = self.event_prediction_loss(event_logits, event_labels)
            losses["event_loss"] = event_loss
            total = total + self.event_pred_weight * event_loss
        
        # Consistency
        if data_embeddings is not None and global_embeddings is not None:
            consistency = self.consistency_loss(
                data_embeddings, global_embeddings, reliability
            )
            losses["consistency_loss"] = consistency
            total = total + self.consistency_weight * consistency
        
        losses["aux_total"] = total
        return losses


class FocalLoss(nn.Module):
    """
    Focal Loss for action type prediction with heavy class imbalance.

    StatsBomb event distributions are dominated by Pass (~38%) and Carry (~33%).
    Standard CrossEntropy lets the model achieve low loss by predicting these
    common classes well while ignoring rare but important actions (Shot, Dribble,
    Interception). Focal Loss adds a modulating factor (1-p_t)^gamma that
    reduces the contribution of easy, well-predicted examples, focusing training
    on hard/rare ones.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: Focusing parameter. 0 = standard CE. Typically 1.0-2.5.
               gamma=2.0 reduces easy-example loss by ~4x when p_t=0.9.
        alpha: Optional [C] per-class weight tensor (same semantics as
               CrossEntropyLoss weight). If None, no class weighting is applied.
        label_smoothing: Label smoothing applied before computing CE component.
        reduction: 'mean', 'sum', or 'none'.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha)
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            logits: [B, C] unnormalized class scores
            labels: [B] integer class indices

        Returns:
            Focal loss (scalar if reduction != 'none', else [B])
        """
        # Standard log-softmax
        log_probs = F.log_softmax(logits, dim=-1)   # [B, C]

        # Apply label smoothing to the log-prob target if requested
        if self.label_smoothing > 0:
            n_classes = logits.size(-1)
            smooth_val = self.label_smoothing / (n_classes - 1)
            # Build soft target
            with torch.no_grad():
                soft_targets = torch.full_like(log_probs, smooth_val)
                soft_targets.scatter_(1, labels.unsqueeze(1), 1.0 - self.label_smoothing)
            ce = -(soft_targets * log_probs).sum(dim=-1)  # [B]
        else:
            ce = F.nll_loss(log_probs, labels, reduction="none")  # [B]

        # p_t: probability assigned to the correct class
        with torch.no_grad():
            probs = log_probs.exp()
            # Gather p_t for the true class (uses hard label for modulation)
            p_t = probs.gather(1, labels.unsqueeze(1)).squeeze(1)  # [B]
            modulating = (1.0 - p_t) ** self.gamma

        loss = modulating * ce  # [B]

        # Optional per-class alpha weighting
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, labels)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class UniformityLoss(nn.Module):
    """
    Uniformity loss on the unit hypersphere.

    Reference: Wang & Isola (2020), "Understanding Contrastive Representation
    Learning through Alignment and Uniformity on the Hypersphere."

    InfoNCE only compares embeddings *within a batch*, so with a batch size of
    32 it sees at most 31 negatives per anchor.  Nothing stops the full 2,034-
    player embedding matrix from quietly collapsing into a tight cluster where
    every pairwise similarity sits in the 0.94-0.99 band.  When that happens
    cosine similarity loses its discriminative power -- everyone looks similar
    to everyone.

    Uniformity loss fixes this by directly measuring how crowded the embeddings
    are on the unit sphere:

        L_u = log( mean_{i!=j} exp(-2 * ||z_i - z_j||^2) )

    This is the log of the average Gaussian kernel between all pairs.  When
    embeddings are spread uniformly, the Gaussian kernel is small (far-apart
    pairs), so the loss is low.  When embeddings collapse into a cluster, the
    kernel is large (nearby pairs), so the loss is high.

    Because z_i is L2-normalised:
        ||z_i - z_j||^2 = 2 - 2 * z_i.z_j
    so the kernel simplifies to:
        exp(-2 * (2 - 2*sim)) = exp(-4 * (1 - sim))

    A target value around -2 to -3 indicates healthy spread.

    Args:
        t: Gaussian kernel bandwidth (default 2.0, from the original paper).
           Smaller values make the kernel decay faster; larger values are more
           sensitive to globally spread-out embeddings.
    """

    def __init__(self, t: float = 2.0):
        super().__init__()
        self.t = t

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute uniformity loss.

        Args:
            z: [N, D] L2-normalised embeddings.  Any batch size works -- the
               loss is computed over all N*(N-1)/2 unique pairs.

        Returns:
            Scalar uniformity loss (lower = more uniformly spread).
        """
        # Pairwise squared Euclidean distance via ||a-b||^2 = 2 - 2*a.b
        # z @ z.T gives [N, N] cosine similarities (z is already L2-norm'd)
        sim = torch.mm(z, z.T)              # [N, N], values in [-1, 1]
        sq_dist = 2.0 - 2.0 * sim          # [N, N], values in [0, 4]

        # Mask out diagonal (self-pairs)
        n = z.size(0)
        mask = ~torch.eye(n, dtype=torch.bool, device=z.device)
        sq_dist_off = sq_dist[mask]         # [N*(N-1)]

        # Gaussian kernel, then log-mean
        return torch.log(torch.exp(-self.t * sq_dist_off).mean())


class TripletLoss(nn.Module):
    """
    Alternative to InfoNCE using triplet margin loss.
    
    For each anchor, pulls positive closer and pushes negative farther.
    """
    
    def __init__(
        self,
        margin: float = 0.3,
        distance: str = "cosine",
    ):
        super().__init__()
        
        self.margin = margin
        self.distance = distance
    
    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute triplet loss.
        
        Args:
            anchor: [B, D] anchor embeddings
            positive: [B, D] positive embeddings (same player)
            negative: [B, D] negative embeddings (different player)
        """
        if self.distance == "cosine":
            pos_dist = 1 - F.cosine_similarity(anchor, positive)
            neg_dist = 1 - F.cosine_similarity(anchor, negative)
        else:  # euclidean
            pos_dist = F.pairwise_distance(anchor, positive)
            neg_dist = F.pairwise_distance(anchor, negative)
        
        loss = F.relu(pos_dist - neg_dist + self.margin)
        return loss.mean()


def compute_reliability_weights(
    n_events: torch.Tensor,
    k: float = 50.0,
    min_weight: float = 0.1,
) -> torch.Tensor:
    """
    Compute reliability weights using formula: r = n / (n + k)
    
    Args:
        n_events: [B] number of events per player
        k: Smoothing constant
        min_weight: Minimum weight
        
    Returns:
        [B] reliability weights
    """
    weights = n_events.float() / (n_events.float() + k)
    return weights.clamp(min=min_weight)


# =============================================================================
# Multi-Task Learning Components
# =============================================================================

class PositionPredictionHead(nn.Module):
    """
    Auxiliary task: Predict player's position from their embedding.
    
    This encourages the embedding to encode position-relevant information
    while still being flexible enough for similarity search.
    
    Args:
        input_dim: Input embedding dimension
        hidden_dim: Hidden layer dimension
        n_positions: Number of position classes (25 in StatsBomb)
    """
    
    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 64,
        n_positions: int = 26,  # 25 positions + 1 unknown
    ):
        super().__init__()
        
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_positions),
        )
    
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Predict position logits.
        
        Args:
            embeddings: [B, D] player embeddings
            
        Returns:
            [B, n_positions] position logits
        """
        return self.head(embeddings)


class EventTypePredictionHead(nn.Module):
    """
    Auxiliary task: Predict distribution of event types for a player.
    
    Instead of single-label classification, predicts a distribution over
    event types based on the player's typical actions.
    
    Args:
        input_dim: Input embedding dimension
        hidden_dim: Hidden layer dimension
        n_event_types: Number of event type classes
    """
    
    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 64,
        n_event_types: int = 35,  # 34 types + 1 unknown
    ):
        super().__init__()
        
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_event_types),
        )
    
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Predict event type distribution logits.
        
        Args:
            embeddings: [B, D] player embeddings
            
        Returns:
            [B, n_event_types] event type logits
        """
        return self.head(embeddings)


class NextActionPredictionHead(nn.Module):
    """
    Auxiliary task: Predict what action a player will do NEXT given current context.
    
    This is much more useful than position prediction because it captures:
    - Decision-making patterns (Messi tends to dribble, defenders tend to clear)
    - Situational awareness (what does this player do in this situation?)
    - Playing style (aggressive vs conservative, direct vs patient)
    
    The input is the player embedding which encodes their past actions.
    The output is a distribution over possible next actions.
    
    Football context:
    - Messi: High probability for Dribble, Shot, Through Pass
    - Van Dijk: High probability for Clearance, Long Pass, Aerial Duel
    - Busquets: High probability for Short Pass, Ball Recovery, Interception
    
    Args:
        input_dim: Input embedding dimension  
        hidden_dim: Hidden layer dimension
        n_action_types: Number of action classes (Pass, Shot, Dribble, etc.)
    """
    
    def __init__(
        self,
        input_dim: int = 128,
        hidden_dim: int = 64,
        n_action_types: int = 35,  # Based on EVENT_TYPE_CATEGORIES
    ):
        super().__init__()
        
        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_action_types),
        )
        
        self.n_action_types = n_action_types
    
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Predict next action logits.
        
        Args:
            embeddings: [B, D] player embeddings representing their style/context
            
        Returns:
            [B, n_action_types] logits for each possible next action
        """
        return self.head(embeddings)


class NextActionPredictionLoss(nn.Module):
    """
    Loss for next action prediction.
    
    Given the player's embedding (which represents their playing style/context),
    predict what action they will perform next.
    
    This teaches the embedding to capture:
    - What type of player is this? (attacker who shoots vs creator who passes)
    - What is their decision-making pattern?
    
    Args:
        label_smoothing: Smoothing applied inside the loss (default 0.1).
        class_weights: Optional [C] per-class weight tensor for alpha weighting.
        use_focal: If True (default), use FocalLoss instead of CrossEntropyLoss.
                   Focal loss is preferred because Pass (~38%) and Carry (~33%)
                   heavily dominate StatsBomb data, causing CrossEntropy to ignore
                   rare but informative actions (Shots, Dribbles, Interceptions).
        focal_gamma: Focusing exponent for FocalLoss (default 2.0). Higher values
                     focus more aggressively on rare/hard classes.
    """

    def __init__(
        self,
        label_smoothing: float = 0.1,
        class_weights: Optional[torch.Tensor] = None,
        use_focal: bool = True,
        focal_gamma: float = 2.0,
    ):
        super().__init__()

        self.use_focal = use_focal
        if use_focal:
            self.loss_fn = FocalLoss(
                gamma=focal_gamma,
                alpha=class_weights,
                label_smoothing=label_smoothing,
                reduction="mean",
            )
        else:
            self.loss_fn = nn.CrossEntropyLoss(
                reduction="mean",
                label_smoothing=label_smoothing,
                weight=class_weights,
            )
    
    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute next action prediction loss.
        
        Args:
            logits: [B, n_actions] predicted action logits
            labels: [B] ground truth next action indices
            mask: [B] optional validity mask
            
        Returns:
            Tuple of (loss, accuracy)
        """
        if mask is not None:
            logits = logits[mask]
            labels = labels[mask]
        
        if labels.numel() == 0:
            return torch.tensor(0.0, device=logits.device), torch.tensor(0.0)
        
        loss = self.loss_fn(logits, labels)
        
        # Compute accuracy
        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            accuracy = (preds == labels).float().mean()
        
        return loss, accuracy


class PositionPredictionLoss(nn.Module):
    """
    Loss for position prediction auxiliary task.
    
    Uses cross-entropy for single-label or KL divergence for soft labels.
    
    Args:
        label_smoothing: Amount of label smoothing (0 for hard labels)
    """
    
    def __init__(self, label_smoothing: float = 0.1):
        super().__init__()
        
        self.loss_fn = nn.CrossEntropyLoss(
            reduction="mean",
            label_smoothing=label_smoothing,
        )
    
    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute position prediction loss.
        
        Args:
            logits: [B, n_positions] predicted logits
            labels: [B] ground truth position indices
            mask: [B] optional validity mask
            
        Returns:
            Scalar loss
        """
        if mask is not None:
            logits = logits[mask]
            labels = labels[mask]
        
        if labels.numel() == 0:
            return torch.tensor(0.0, device=logits.device)
        
        return self.loss_fn(logits, labels)


class EventDistributionLoss(nn.Module):
    """
    Loss for event type distribution prediction.
    
    Uses KL divergence to match predicted distribution with actual
    event type distribution for the player.
    
    Args:
        temperature: Softmax temperature for smoothing
    """
    
    def __init__(self, temperature: float = 1.0):
        super().__init__()
        
        self.temperature = temperature
    
    def forward(
        self,
        logits: torch.Tensor,
        target_distribution: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute event distribution KL divergence loss.
        
        Args:
            logits: [B, n_event_types] predicted logits
            target_distribution: [B, n_event_types] actual distribution (counts or probs)
            mask: [B] optional validity mask
            
        Returns:
            Scalar loss
        """
        # Normalize target to probability distribution
        target_sum = target_distribution.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        target_probs = target_distribution / target_sum
        
        # Apply temperature and softmax to predictions
        pred_log_probs = F.log_softmax(logits / self.temperature, dim=-1)
        
        # KL divergence: target * (log(target) - log(pred))
        # = target * log(target) - target * log(pred)
        # Since target * log(target) is constant, minimize -target * log(pred)
        loss = -torch.sum(target_probs * pred_log_probs, dim=-1)  # [B]
        
        if mask is not None:
            loss = loss[mask]
        
        if loss.numel() == 0:
            return torch.tensor(0.0, device=logits.device)
        
        return loss.mean()


# ═══════════════════════════════════════════════════════════════════════════════
#               GAME-STATE CONDITIONED ACTION PREDICTION
#
# Implements the paper's trait–state decomposition:
#     P_θ(y | state, trait)
#
# The *state* is a frozen GNN event embedding capturing "what the
# situation affords".  The *trait* is the learned player embedding
# capturing "how this specific player responds".
#
# FiLM conditioning (already in our codebase) modulates state features
# with the player trait so the model must explain individual behavioural
# variation.
#
# Multi-Attribute targets (richer than single action-type):
#   0  action_type      — 34-class categorical
#   1  direction_zone   — 6-class: Forward-L, Forward-C, Forward-R, Lateral, Back, Static
#   2  distance_zone    — 4-class: Short (<10 yd), Medium (10-25), Long (25-50), Very Long (50+)
#   3  height_zone      — 3-class: Ground, Low, High
#   4  pressure_flag    — 2-class: Under pressure, Open
#   5  progression_zone — 3-class: Regressive (Δx < -5), Neutral, Progressive (Δx > 5)
# ═══════════════════════════════════════════════════════════════════════════════

class GameStateConditionedHead(nn.Module):
    """
    FiLM-conditioned action prediction head.

    Takes a *state* vector (event GNN embedding) and a *trait* vector
    (player temporal embedding) and predicts multiple action attributes.

    The key insight from the paper: the trait z_p is forced to encode
    decision-making *style* because the state already explains what the
    situation affords.  Simple concatenation lets the model ignore trait
    dimensions; FiLM enforces multiplicative dependence so every trait
    dimension is load-bearing.

    Architecture::

        state  ─► LayerNorm ─► shared_body ─► FiLM(trait) ─► head_i ─► logits_i
        trait  ─► FiLM γ,β ──────────────────┘

    Args:
        state_dim:       Dimension of event GNN embeddings (default 128)
        trait_dim:       Dimension of player temporal embeddings (default 64)
        hidden_dim:      Shared trunk hidden width
        n_action_types:  Classes for action-type head
        n_direction:     Classes for direction-zone head
        n_distance:      Classes for distance-zone head
        n_height:        Classes for height-zone head
        n_pressure:      Classes for pressure head
        n_progression:   Classes for progression-zone head
        dropout:         Dropout rate
    """

    # Class-level constants so the notebook can reference them
    ATTRIBUTE_NAMES = [
        "action_type",
        "direction_zone",
        "distance_zone",
        "height_zone",
        "pressure_flag",
        "progression_zone",
    ]

    def __init__(
        self,
        state_dim: int = 128,
        trait_dim: int = 64,
        hidden_dim: int = 128,
        n_action_types: int = 35,
        n_direction: int = 6,
        n_distance: int = 4,
        n_height: int = 3,
        n_pressure: int = 2,
        n_progression: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.n_classes = {
            "action_type": n_action_types,
            "direction_zone": n_direction,
            "distance_zone": n_distance,
            "height_zone": n_height,
            "pressure_flag": n_pressure,
            "progression_zone": n_progression,
        }

        # ── Shared trunk ──
        self.state_norm = nn.LayerNorm(state_dim)
        self.shared_body = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # ── FiLM generator: trait → (γ, β) for the shared trunk output ──
        self.film_gamma_linear = nn.Linear(trait_dim, hidden_dim)
        self.film_gamma_act = nn.Tanh()
        self.film_beta = nn.Linear(trait_dim, hidden_dim)
        # Init near identity: γ≈0 (so 1+γ≈1), β≈0
        nn.init.zeros_(self.film_gamma_linear.weight)
        nn.init.zeros_(self.film_gamma_linear.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)

        # ── Per-attribute prediction heads ──
        self.heads = nn.ModuleDict()
        for name, n_cls in self.n_classes.items():
            self.heads[name] = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, n_cls),
            )

    def forward(
        self,
        state: torch.Tensor,
        trait: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            state: [B, state_dim]  — event GNN embeddings (frozen)
            trait: [B, trait_dim]  — player temporal embeddings

        Returns:
            Dict[attr_name → [B, n_classes]] logits per attribute.
        """
        h = self.state_norm(state)
        h = self.shared_body(h)  # [B, hidden]

        # FiLM conditioning: (1 + γ) ⊙ h + β
        gamma = self.film_gamma_act(self.film_gamma_linear(trait))  # [B, hidden]
        beta = self.film_beta(trait)     # [B, hidden]
        h = (1.0 + gamma) * h + beta    # [B, hidden]

        return {name: head(h) for name, head in self.heads.items()}


class GameStateConditionedLoss(nn.Module):
    """
    Multi-attribute loss for game-state conditioned head.

    Each attribute uses FocalLoss to handle class imbalance
    (Pass/Carry dominate action_type; Ground dominates height; etc.).

    The per-attribute losses are averaged (equal weight) and returned
    alongside per-attribute accuracies for monitoring.

    Args:
        n_classes:       Dict mapping attribute name → number of classes.
        focal_gamma:     Focal loss focusing parameter.
        label_smoothing: Label smoothing for Focal loss.
    """

    def __init__(
        self,
        n_classes: Optional[Dict[str, int]] = None,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1,
    ):
        super().__init__()

        if n_classes is None:
            n_classes = {
                "action_type": 35,
                "direction_zone": 6,
                "distance_zone": 4,
                "height_zone": 3,
                "pressure_flag": 2,
                "progression_zone": 3,
            }

        self.losses = nn.ModuleDict()
        for name in n_classes:
            self.losses[name] = FocalLoss(
                gamma=focal_gamma,
                label_smoothing=label_smoothing,
                reduction="mean",
            )

    def forward(
        self,
        logits_dict: Dict[str, torch.Tensor],
        labels_dict: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            logits_dict: {attr_name: [B, n_classes]}
            labels_dict: {attr_name: [B]} integer targets
            mask:        [B] optional validity mask

        Returns:
            Dict with:
              - ``{attr}_loss``   per-attribute scalar loss
              - ``{attr}_acc``    per-attribute accuracy
              - ``gamestate_loss``  mean across all attributes
              - ``gamestate_acc``   mean across all attribute accuracies
        """
        out: Dict[str, torch.Tensor] = {}
        losses_sum = torch.tensor(0.0, device=next(iter(logits_dict.values())).device)
        acc_sum = 0.0
        n_attrs = 0

        for name, loss_fn in self.losses.items():
            if name not in logits_dict or name not in labels_dict:
                continue

            lg = logits_dict[name]
            lb = labels_dict[name]

            if mask is not None:
                lg = lg[mask]
                lb = lb[mask]

            if lb.numel() == 0:
                out[f"{name}_loss"] = torch.tensor(0.0, device=lg.device)
                out[f"{name}_acc"] = torch.tensor(0.0)
                continue

            attr_loss = loss_fn(lg, lb)
            with torch.no_grad():
                attr_acc = (lg.argmax(dim=-1) == lb).float().mean()

            out[f"{name}_loss"] = attr_loss
            out[f"{name}_acc"] = attr_acc
            losses_sum = losses_sum + attr_loss
            acc_sum += attr_acc.item()
            n_attrs += 1

        if n_attrs > 0:
            out["gamestate_loss"] = losses_sum / n_attrs
            out["gamestate_acc"] = torch.tensor(acc_sum / n_attrs)
        else:
            dev = next(iter(logits_dict.values())).device
            out["gamestate_loss"] = torch.tensor(0.0, device=dev)
            out["gamestate_acc"] = torch.tensor(0.0)

        return out


class MultiTaskLoss(nn.Module):
    """
    Combined multi-task loss for player embedding training.
    
    Combines:
    1. Primary loss: InfoNCE contrastive loss
    2. Uniformity regularisation (recommended) — prevents embedding collapse
    3. Next Action prediction auxiliary loss (recommended)
    4. Position prediction auxiliary loss (optional, less useful)
    5. Event distribution prediction loss (optional)

    Next Action Prediction is the BEST auxiliary task because:
    - It captures decision-making: "What would this player do in this situation?"
    - It differentiates playing styles: Messi -> dribble/shot, Busquets -> pass/recover
    - It's directly related to how scouts evaluate players

    Uniformity loss is recommended alongside InfoNCE because InfoNCE only sees
    batch-local negatives (batch_size=32 -> 31 negatives per anchor).  Nothing
    prevents the full embedding matrix from collapsing to a tight cluster where
    all pairwise similarities sit in the 0.94-0.99 band, which destroys the
    discriminative power of cosine similarity.  See UniformityLoss docstring.

    Args:
        temperature: InfoNCE temperature
        uniformity_weight: Weight for the uniformity regularisation term.
            0.1-0.5 is a sensible range.  Start at 0.1 and increase if
            similarities remain bunched near 1.0 after training.
        uniformity_t: Gaussian kernel bandwidth for UniformityLoss (default 2.0).
        position_weight: Weight for position prediction loss (recommend 0.01 or off)
        action_weight: Weight for next action prediction loss (recommend 0.1)
        event_weight: Weight for event distribution loss
        use_uniformity_loss: Whether to apply uniformity regularisation (RECOMMENDED)
        use_position_loss: Whether to use position prediction
        use_action_loss: Whether to use next action prediction (RECOMMENDED)
        use_event_loss: Whether to use event distribution prediction
        n_positions: Number of position classes
        n_action_types: Number of action type classes
        n_event_types: Number of event type classes
        embedding_dim: Embedding dimension for auxiliary heads
    """

    def __init__(
        self,
        temperature: float = 0.07,
        uniformity_weight: float = 0.1,   # weight for uniformity regularisation
        uniformity_t: float = 2.0,        # Gaussian kernel bandwidth
        position_weight: float = 0.01,    # Reduced from 0.1
        action_weight: float = 0.1,       # next action prediction
        event_weight: float = 0.05,
        gamestate_weight: float = 0.15,   # game-state conditioned prediction
        use_uniformity_loss: bool = True,  # RECOMMENDED: prevent embedding collapse
        use_position_loss: bool = False,   # Disabled by default
        use_action_loss: bool = True,      # enabled by default
        use_event_loss: bool = False,
        use_gamestate_loss: bool = False,  # Trait-State conditioned heads
        n_positions: int = 26,
        n_action_types: int = 35,
        n_event_types: int = 35,
        embedding_dim: int = 64,
        state_dim: int = 128,             # dimension of GNN event embeddings
        gamestate_head_kwargs: Optional[Dict] = None,
    ):
        super().__init__()

        self.uniformity_weight = uniformity_weight
        self.use_uniformity_loss = use_uniformity_loss
        self.position_weight = position_weight
        self.action_weight = action_weight
        self.event_weight = event_weight
        self.gamestate_weight = gamestate_weight
        self.use_position_loss = use_position_loss
        self.use_action_loss = use_action_loss
        self.use_event_loss = use_event_loss
        self.use_gamestate_loss = use_gamestate_loss

        # Primary contrastive loss
        self.contrastive_loss = InfoNCELoss(temperature=temperature)

        # Uniformity regularisation
        if use_uniformity_loss:
            self.uniformity_loss = UniformityLoss(t=uniformity_t)

        # Auxiliary heads and losses
        if use_position_loss:
            self.position_head = PositionPredictionHead(
                input_dim=embedding_dim,
                n_positions=n_positions,
            )
            self.position_loss = PositionPredictionLoss()
        
        # Next Action Prediction (legacy — single attribute)
        if use_action_loss:
            self.action_head = NextActionPredictionHead(
                input_dim=embedding_dim,
                n_action_types=n_action_types,
            )
            self.action_loss = NextActionPredictionLoss(label_smoothing=0.1)
        
        if use_event_loss:
            self.event_head = EventTypePredictionHead(
                input_dim=embedding_dim,
                n_event_types=n_event_types,
            )
            self.event_loss = EventDistributionLoss()

        # Game-State Conditioned multi-attribute prediction (paper's trait–state)
        if use_gamestate_loss:
            gs_kwargs = dict(
                state_dim=state_dim,
                trait_dim=embedding_dim,
                hidden_dim=state_dim,
                n_action_types=n_action_types,
            )
            if gamestate_head_kwargs:
                gs_kwargs.update(gamestate_head_kwargs)
            self.gamestate_head = GameStateConditionedHead(**gs_kwargs)
            self.gamestate_loss = GameStateConditionedLoss(
                n_classes=self.gamestate_head.n_classes,
            )
    
    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        position_labels: Optional[torch.Tensor] = None,
        next_action_labels: Optional[torch.Tensor] = None,  # NEW
        event_distributions: Optional[torch.Tensor] = None,
        state_embeddings: Optional[torch.Tensor] = None,     # GNN event embeddings
        gamestate_labels: Optional[Dict[str, torch.Tensor]] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute multi-task loss.
        
        Args:
            embeddings: [B, D] L2-normalized player embeddings (trait z_p)
            labels: [B] player IDs for contrastive loss
            position_labels: [B] position indices for position prediction (optional)
            next_action_labels: [B] next action indices (Pass, Shot, Dribble, etc.)
            event_distributions: [B, n_event_types] event type distributions
            state_embeddings: [B, state_dim] frozen GNN event embeddings (state s)
            gamestate_labels: Dict[attr_name → [B]] multi-attribute labels
            mask: [B] validity mask
            
        Returns:
            Dict with individual losses and total
        """
        losses = {}
        
        # Primary contrastive loss
        contrastive = self.contrastive_loss(embeddings, labels, mask)
        losses["contrastive_loss"] = contrastive
        total = contrastive

        # Uniformity regularisation — spread embeddings across the hypersphere.
        # Applied directly to the full batch of L2-normalised embeddings so it
        # acts as a global signal complementing the batch-local InfoNCE.
        if self.use_uniformity_loss:
            uniformity = self.uniformity_loss(embeddings)
            losses["uniformity_loss"] = uniformity
            total = total + self.uniformity_weight * uniformity

        # NEW: Next Action Prediction auxiliary loss (RECOMMENDED)
        if self.use_action_loss and next_action_labels is not None:
            action_logits = self.action_head(embeddings)
            action_loss, action_acc = self.action_loss(action_logits, next_action_labels, mask)
            losses["action_loss"] = action_loss
            losses["action_accuracy"] = action_acc
            total = total + self.action_weight * action_loss
        
        # Position prediction auxiliary loss (less recommended)
        if self.use_position_loss and position_labels is not None:
            pos_logits = self.position_head(embeddings)
            pos_loss = self.position_loss(pos_logits, position_labels, mask)
            losses["position_loss"] = pos_loss
            total = total + self.position_weight * pos_loss
            
            # Add position accuracy for monitoring
            with torch.no_grad():
                pos_preds = pos_logits.argmax(dim=-1)
                if mask is not None:
                    pos_acc = (pos_preds[mask] == position_labels[mask]).float().mean()
                else:
                    pos_acc = (pos_preds == position_labels).float().mean()
                losses["position_accuracy"] = pos_acc
        
        # Event distribution auxiliary loss
        if self.use_event_loss and event_distributions is not None:
            event_logits = self.event_head(embeddings)
            event_loss = self.event_loss(event_logits, event_distributions, mask)
            losses["event_loss"] = event_loss
            total = total + self.event_weight * event_loss

        # Game-State Conditioned multi-attribute prediction (trait–state)
        if (
            self.use_gamestate_loss
            and state_embeddings is not None
            and gamestate_labels is not None
        ):
            gs_logits = self.gamestate_head(state_embeddings, embeddings)
            gs_losses = self.gamestate_loss(gs_logits, gamestate_labels, mask)
            losses["gamestate_loss"] = gs_losses["gamestate_loss"]
            losses["gamestate_acc"] = gs_losses["gamestate_acc"]
            # Also expose per-attribute metrics
            for k, v in gs_losses.items():
                if k not in ("gamestate_loss", "gamestate_acc"):
                    losses[k] = v
            total = total + self.gamestate_weight * gs_losses["gamestate_loss"]
        
        losses["total_loss"] = total
        return losses
    
    def get_auxiliary_heads(self) -> Dict[str, nn.Module]:
        """Get auxiliary prediction heads for inference."""
        heads = {}
        if self.use_position_loss:
            heads["position"] = self.position_head
        if self.use_action_loss:
            heads["action"] = self.action_head
        if self.use_event_loss:
            heads["event"] = self.event_head
        if self.use_gamestate_loss:
            heads["gamestate"] = self.gamestate_head
        return heads


class HardNegativeMiningLoss(nn.Module):
    """
    InfoNCE loss with hard negative mining.
    
    Instead of using all negatives in the batch, focuses on the hardest
    negatives (most similar different players). This can improve learning
    for fine-grained similarity distinctions.
    
    Args:
        temperature: Softmax temperature
        n_hard_negatives: Number of hard negatives to use per anchor
        use_semi_hard: Use semi-hard negatives (harder than positive but not too hard)
    """
    
    def __init__(
        self,
        temperature: float = 0.07,
        n_hard_negatives: int = 16,
        use_semi_hard: bool = True,
    ):
        super().__init__()
        
        self.temperature = temperature
        self.n_hard_negatives = n_hard_negatives
        self.use_semi_hard = use_semi_hard
    
    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute InfoNCE with hard negative mining.
        
        Args:
            embeddings: [B, D] L2-normalized embeddings
            labels: [B] player IDs
            mask: [B] optional validity mask
            
        Returns:
            Scalar loss
        """
        device = embeddings.device
        batch_size = embeddings.shape[0]
        
        # Compute similarity matrix
        sim_matrix = torch.matmul(embeddings, embeddings.t())  # [B, B]
        
        # Create masks
        labels_col = labels.view(-1, 1)
        positive_mask = torch.eq(labels_col, labels_col.t()).float()
        self_mask = torch.eye(batch_size, device=device)
        positive_mask = positive_mask - self_mask
        negative_mask = 1 - positive_mask - self_mask
        
        losses = []
        
        for i in range(batch_size):
            # Skip if no positives
            pos_indices = torch.where(positive_mask[i] > 0)[0]
            if len(pos_indices) == 0:
                continue
            
            # Get negative indices and similarities
            neg_indices = torch.where(negative_mask[i] > 0)[0]
            if len(neg_indices) == 0:
                continue
            
            neg_sims = sim_matrix[i, neg_indices]
            
            # Select hard negatives
            if self.use_semi_hard:
                # Semi-hard: harder than easiest positive but not too hard
                pos_sim = sim_matrix[i, pos_indices].min()
                semi_hard_mask = neg_sims < pos_sim
                if semi_hard_mask.any():
                    hard_neg_sims, _ = neg_sims[semi_hard_mask].topk(
                        min(self.n_hard_negatives, semi_hard_mask.sum()),
                        largest=True,
                    )
                else:
                    hard_neg_sims, _ = neg_sims.topk(
                        min(self.n_hard_negatives, len(neg_sims)),
                        largest=True,
                    )
            else:
                # Just take hardest negatives
                hard_neg_sims, _ = neg_sims.topk(
                    min(self.n_hard_negatives, len(neg_sims)),
                    largest=True,
                )
            
            # Compute loss for this anchor
            pos_sim = sim_matrix[i, pos_indices].mean() / self.temperature
            neg_logsumexp = torch.logsumexp(hard_neg_sims / self.temperature, dim=0)
            
            loss_i = -pos_sim + neg_logsumexp
            losses.append(loss_i)
        
        if len(losses) == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        return torch.stack(losses).mean()

