"""Key queue of CoST accepts any number of rows per step (upstream assumes a fixed batch size)."""

import pytest
import torch

from chronocratic.models import CoST

QUEUE_SIZE = 8


def _cost() -> CoST:
    return CoST(
        input_dim=3,
        sequence_length=64,
        hidden_dim=8,
        representation_dim=16,
        depth=2,
        queue_size=QUEUE_SIZE,
    )


@pytest.mark.parametrize(
    "row_counts",
    [[3] * 6, [3, 5, 7, 1, 2], [12, 3, 12], [5, 20, 3, 17]],
    ids=["not_dividing", "varying", "above_queue", "above_twice_queue"],
)
def test_enqueue_any_row_count(row_counts: list[int]) -> None:
    model = _cost()
    feature_dim = model.queue.shape[0]
    total = 0
    for rows in row_counts:
        indices = torch.arange(total, total + rows, dtype=model.queue.dtype)
        model._dequeue_and_enqueue(keys=indices[:, None].expand(rows, feature_dim).contiguous())
        total += rows
        assert int(model.queue_insert_index.item()) == total % QUEUE_SIZE
    for j in range(total - QUEUE_SIZE, total):
        assert torch.all(model.queue[:, j % QUEUE_SIZE] == j)
