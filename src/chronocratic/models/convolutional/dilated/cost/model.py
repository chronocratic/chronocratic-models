__all__ = ["CoST"]

import itertools
from typing import cast

import lightning.pytorch as pl
import torch
from torch import fft, nn
import torch.nn.functional as F  # noqa: N812
from torch.optim import SGD

from chronocratic.models.augmentation.base import AugmentationProducer, ViewPair
from chronocratic.models.augmentation.producers import IndependentPairProducer
from chronocratic.models.convolutional.dilated._mixin.encoding import DecompositionEncodingMixin
from chronocratic.models.convolutional.dilated.cost.utils import compute_amplitude_and_phase
from chronocratic.models.convolutional.dilated.encoders.encoders import CoSTTimeSeriesEncoder
from chronocratic.models.convolutional.dilated.encoders.masking import MaskMode
from chronocratic.models.enums.encoding import EncodingOutputShape
from chronocratic.models.losses import instance_contrastive_loss
from chronocratic.models.utils import (
    extract_features_from_batch,
    process_sample_length,
    split_into_sections,
)


class CoST(pl.LightningModule, DecompositionEncodingMixin):
    """CoST model.

    Performs seasonal-trend decomposition via DWT-based multi-scale
    convolutions and learns representations through instance-level
    contrastive learning with a memory queue.

    Args:
        input_dim: Number of input features (channels).
        sequence_length: Length of each input time series sample.
        kernel_sizes: DWT decomposition levels as kernel sizes.
        augmentation: Custom augmentation producer. Defaults to
            CosTRandomFunctionAugmentation.
        max_train_length: Maximum sequence length for training samples. The batch-filling
            multiplier of upstream is not ported.
        hidden_dim: Number of hidden units in each encoder layer.
        representation_dim: Number of output features produced by the encoder.
        depth: Number of encoder layers.
        dropout_rate: Dropout probability applied after each encoder layer.
        conv_kernel_size: Convolutional kernel size in the dilated encoder.
        mask_mode: Stored on the encoders but not applied in training: the encoder
            ``forward`` defaults to ``ALL_TRUE``, as upstream CoST does, so no mask is
            drawn. Kept for parity with the upstream constructor.
        learning_rate: Base learning rate for the optimizer.
        seasonal_loss_weight: Weight for the seasonal contrastive loss term.
        queue_size: Size of the memory queue for contrastive learning.
        momentum: Momentum coefficient for the key encoder update.
        temperature: Temperature scaling for the contrastive loss.
        sync_dist: Whether to synchronize metrics across distributed
            processes.

    Code source: https://github.com/salesforce/CoST
    """

    supported_outputs: frozenset[EncodingOutputShape] = frozenset(
        {EncodingOutputShape.VECTOR, EncodingOutputShape.SEQUENCE}
    )

    def __init__(
        self,
        *,
        input_dim: int,
        sequence_length: int,
        kernel_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128),
        augmentation: AugmentationProducer[ViewPair] | None = None,
        max_train_length: int = 201,
        hidden_dim: int = 64,
        representation_dim: int = 320,
        depth: int = 10,
        dropout_rate: float = 0.1,
        conv_kernel_size: int = 3,
        mask_mode: MaskMode = MaskMode.BINOMIAL,
        learning_rate: float = 1e-3,
        seasonal_loss_weight: float = 0.0005,
        queue_size: int = 256,
        momentum: float = 0.999,
        temperature: float = 0.07,
        sync_dist: bool = False,
    ) -> None:
        super().__init__()

        self.save_hyperparameters(ignore=["augmentation"])

        self._input_dim = input_dim
        self._hidden_dim = hidden_dim
        self._representation_dim = representation_dim
        self._learning_rate = learning_rate
        self._max_train_length = max_train_length
        self._sync_dist = sync_dist

        if augmentation is None:
            from chronocratic.models.augmentation.base import AugmentationProducer  # noqa: PLC0415
            from chronocratic.models.convolutional.dilated.cost.augmentation import (  # noqa: PLC0415
                CosTRandomFunctionAugmentation,
            )

            self._augmentation: AugmentationProducer[ViewPair] = IndependentPairProducer(
                aug=CosTRandomFunctionAugmentation()
            )
        else:
            self._augmentation = augmentation

        self.automatic_optimization = False

        length = min(max_train_length, sequence_length)

        self.query_encoder = CoSTTimeSeriesEncoder(
            input_dim=input_dim,
            representation_dim=representation_dim,
            hidden_dim=hidden_dim,
            feature_extractor_depth=depth,
            dropout_rate=dropout_rate,
            kernel_sizes=kernel_sizes,
            length=length,
            conv_kernel_size=conv_kernel_size,
            mask_mode=mask_mode,
        )

        component_dim = self.query_encoder.component_dim

        self.query_projection_head = nn.Sequential(
            nn.Linear(component_dim, component_dim),
            nn.ReLU(),
            nn.Linear(component_dim, component_dim),
        )

        self.key_encoder = CoSTTimeSeriesEncoder(
            input_dim=input_dim,
            representation_dim=representation_dim,
            hidden_dim=hidden_dim,
            feature_extractor_depth=depth,
            dropout_rate=dropout_rate,
            kernel_sizes=kernel_sizes,
            length=length,
            conv_kernel_size=conv_kernel_size,
            mask_mode=mask_mode,
        )

        self.key_projection_head = nn.Sequential(
            nn.Linear(component_dim, component_dim),
            nn.ReLU(),
            nn.Linear(component_dim, component_dim),
        )

        for param_query_encoder, param_key_encoder in zip(
            self.query_encoder.parameters(), self.key_encoder.parameters(), strict=True
        ):
            param_key_encoder.data.copy_(param_query_encoder.data)  # initialize
            param_key_encoder.requires_grad = False  # not update by gradient
        for param_query_projection_head, param_key_projection_head in zip(
            self.query_projection_head.parameters(),
            self.key_projection_head.parameters(),
            strict=True,
        ):
            param_key_projection_head.data.copy_(param_query_projection_head.data)  # initialize
            param_key_projection_head.requires_grad = False  # not update by gradient

        self.queue: torch.Tensor
        self.queue_insert_index: torch.Tensor

        self.register_buffer("queue", F.normalize(torch.randn(component_dim, queue_size), dim=0))
        self.register_buffer("queue_insert_index", torch.zeros(1, dtype=torch.long))

        self.queue_size = queue_size
        self.momentum = momentum
        self.temperature = temperature
        self.seasonal_loss_weight = seasonal_loss_weight

    @property
    def representation_dim(self) -> int:
        """Return the full width of the encode() representation.

        For CoST, this is the representation_dim config value (trend + season
        concatenated internally), not component_dim.
        """
        return self._representation_dim

    @property
    def encoder(self) -> nn.Module:
        """Return the query encoder for inspection and checkpointing."""
        return self.query_encoder

    def configure_optimizers(self) -> SGD:
        """Return SGD optimizer over trainable query encoder and projection head parameters."""
        model_params = itertools.chain(
            self.query_encoder.parameters(), self.query_projection_head.parameters()
        )

        model_params = filter(lambda p: p.requires_grad, model_params)

        optimizer = SGD(model_params, lr=self._learning_rate, momentum=0.9, weight_decay=1e-4)
        return optimizer

    def _compute_contrastive_loss(
        self,
        query_embeddings: torch.Tensor,
        key_embeddings: torch.Tensor,
        negative_key_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        # positive logits: Nx1
        positive_logits = torch.einsum("nc,nc->n", [query_embeddings, key_embeddings]).unsqueeze(-1)
        # negative logits: NxK
        negative_logits = torch.einsum("nc,ck->nk", [query_embeddings, negative_key_embeddings])

        # logits: Nx(1+K) ## noqa: ERA001
        logits = torch.cat([positive_logits, negative_logits], dim=1)

        # apply temperature
        logits /= self.temperature

        # labels: positive key indicators - first dim of each batch
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits, labels)

        return loss

    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        """Momentum update for key encoder."""
        for param_query_encoder, param_key_encoder in zip(
            self.query_encoder.parameters(), self.key_encoder.parameters(), strict=True
        ):
            param_key_encoder.data = (
                param_key_encoder.data * self.momentum
                + param_query_encoder.data * (1 - self.momentum)
            )
        for param_query_projection_head, param_key_projection_head in zip(
            self.query_projection_head.parameters(),
            self.key_projection_head.parameters(),
            strict=True,
        ):
            param_key_projection_head.data = (
                param_key_projection_head.data * self.momentum
                + param_query_projection_head.data * (1 - self.momentum)
            )

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor) -> None:
        batch_size = keys.shape[0]
        ptr = int(self.queue_insert_index.item())
        if batch_size > self.queue_size:
            # More keys than slots: this write would overwrite its own oldest keys; keep the newest.
            ptr = (ptr + batch_size - self.queue_size) % self.queue_size
            keys = keys[-self.queue_size :]
            batch_size = self.queue_size

        # replace keys at ptr (dequeue and enqueue)
        if ptr + batch_size <= self.queue_size:
            self.queue[:, ptr : ptr + batch_size] = keys.T
        else:
            first_chunk = self.queue_size - ptr
            self.queue[:, ptr:] = keys.T[:, :first_chunk]
            self.queue[:, : batch_size - first_chunk] = keys.T[:, first_chunk:]

        ptr = (ptr + batch_size) % self.queue_size
        self.queue_insert_index[0] = ptr

    def _compute_total_loss(
        self, query: torch.Tensor, key: torch.Tensor, *, update_key_encoder: bool = True
    ) -> torch.Tensor:
        # compute query features
        # Global torch CPU generator, so ``seed_everything`` makes it repeatable.
        random_index = int(torch.randint(low=0, high=query.shape[1], size=(1,)))

        query_trend, query_seasonality = self.query_encoder(query)
        if query_trend is not None:
            query_trend = F.normalize(
                self.query_projection_head(query_trend[:, random_index]), dim=-1
            )

        # compute key features
        with torch.no_grad():  # no gradient for keys
            if update_key_encoder:
                self._momentum_update_key_encoder()  # update key encoder
            key_trend, key_seasonality = self.key_encoder(key)
            if key_trend is not None:
                key_trend = F.normalize(
                    self.key_projection_head(key_trend[:, random_index]), dim=-1
                )

        loss = self._compute_contrastive_loss(query_trend, key_trend, self.queue.detach().clone())
        if update_key_encoder:
            self._dequeue_and_enqueue(key_trend)

        query_seasonality = F.normalize(query_seasonality, dim=-1)
        _, key_seasonality = self.query_encoder(key)
        key_seasonality = F.normalize(key_seasonality, dim=-1)

        query_seasonality_freq = fft.rfft(query_seasonality, dim=1)
        key_seasonality_freq = fft.rfft(key_seasonality, dim=1)
        query_seasonality_amplitude, query_seasonality_phase = compute_amplitude_and_phase(
            query_seasonality_freq
        )
        key_seasonality_amplitude, key_seasonality_phase = compute_amplitude_and_phase(
            key_seasonality_freq
        )

        seasonal_loss = instance_contrastive_loss(
            instance_1=query_seasonality_amplitude, instance_2=key_seasonality_amplitude
        ) + instance_contrastive_loss(
            instance_1=query_seasonality_phase, instance_2=key_seasonality_phase
        )

        loss += self.seasonal_loss_weight * (seasonal_loss / 2)

        return loss

    def training_step(
        self,
        batch: torch.Tensor | tuple[torch.Tensor, ...],
        batch_idx: int,  ## noqa: ARG002
    ) -> torch.Tensor:
        """Augment the batch twice, compute the contrastive loss, perform a manual update step."""
        x = extract_features_from_batch(batch)
        # Upstream does this once on the dataset in ``fit()``; Lightning owns the loop here,
        # so it runs per batch and sections of a series stay in the same batch.
        x = split_into_sections(x, max_train_length=self._max_train_length)

        optimizer = cast("torch.optim.Optimizer", self.optimizers())

        x = process_sample_length(sample=x, max_sample_length=self._max_train_length)

        pair = self._augmentation.produce(x)
        query, key = pair.first, pair.second

        train_loss = self._compute_total_loss(query, key, update_key_encoder=True)

        self.log(
            "train_loss",
            train_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=self._sync_dist,
        )

        optimizer.zero_grad()
        self.manual_backward(train_loss)
        optimizer.step()

        return train_loss

    def validation_step(
        self,
        batch: torch.Tensor | tuple[torch.Tensor, ...],
        batch_idx: int,  ## noqa: ARG002
    ) -> torch.Tensor:
        """Compute and log the contrastive validation loss without updating model parameters."""
        x = extract_features_from_batch(batch)
        # Upstream does this once on the dataset in ``fit()``; Lightning owns the loop here,
        # so it runs per batch and sections of a series stay in the same batch.
        x = split_into_sections(x, max_train_length=self._max_train_length)

        pair = self._augmentation.produce(x)
        query, key = pair.first, pair.second

        with torch.no_grad():
            val_loss = self._compute_total_loss(query, key, update_key_encoder=False)

        self.log(
            "val_loss",
            val_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=self._sync_dist,
        )

        return val_loss
