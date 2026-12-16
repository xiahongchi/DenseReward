import math
import unittest

try:
    import numpy as np
    import torch

    from densereward.trainer import (
        btt_loss_from_rewards,
        btt_three_class_predictions,
        compute_multi_attr_accuracy,
    )
    STACK_IMPORT_ERROR = None
except ModuleNotFoundError as error:
    STACK_IMPORT_ERROR = error


@unittest.skipIf(STACK_IMPORT_ERROR is not None, f"DenseReward training stack unavailable: {STACK_IMPORT_ERROR}")
class BTTLossTest(unittest.TestCase):
    def test_zero_delta_probabilities(self):
        rewards_a = torch.zeros((1, 2), requires_grad=True)
        rewards_b = torch.zeros((1, 2), requires_grad=True)
        labels = torch.tensor([[1, 0]])
        loss = btt_loss_from_rewards(rewards_a, rewards_b, labels, theta=5.0)
        expected = (math.log(6.0) - math.log(2.0 / 3.0)) / 2.0
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        self.assertIsNotNone(rewards_a.grad)

    def test_invalid_dimensions_do_not_dilute_loss(self):
        rewards_a = torch.tensor([[0.0, 100.0]], requires_grad=True)
        rewards_b = torch.tensor([[0.0, -100.0]], requires_grad=True)
        labels = torch.tensor([[1, 22]])
        loss = btt_loss_from_rewards(rewards_a, rewards_b, labels, theta=5.0)
        self.assertAlmostEqual(loss.item(), math.log(6.0), places=6)

    def test_three_class_metrics(self):
        predictions = np.asarray(
            [
                [[4.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ]
        )
        labels = np.asarray([[1, 22, 22], [-1, 22, 22], [0, 22, 22]])
        metrics = compute_multi_attr_accuracy(
            (predictions, labels), eval_dims=["VQ", "MQ", "TA"], btt_theta=5.0
        )
        self.assertEqual(metrics["pairwise_accuracy_nontie_VQ"], 1.0)
        self.assertEqual(metrics["three_class_accuracy_VQ"], 1.0)
        self.assertEqual(metrics["three_class_macro_f1_VQ"], 1.0)
        np.testing.assert_array_equal(
            btt_three_class_predictions(np.asarray([-4.0, 0.0, 4.0])),
            np.asarray([-1, 0, 1]),
        )


if __name__ == "__main__":
    unittest.main()
