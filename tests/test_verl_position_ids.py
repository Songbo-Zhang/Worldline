import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("verl"), "install the pinned verl integration environment")
class VerlPositionIdsTest(unittest.TestCase):
    def test_multimodal_positions_preserve_exact_values_for_equal_and_unequal_lengths(self):
        import torch
        from tensordict import TensorDict

        from worldline.learning.verl_positions import restore_position_layout

        for lengths in [(10, 10, 10), (10, 12, 11)]:
            with self.subTest(lengths=lengths):
                samples = [
                    torch.arange(4 * length).reshape(4, length) + 100 * index for index, length in enumerate(lengths)
                ]
                batch = TensorDict(
                    {
                        "input_ids": torch.nested.as_nested_tensor(
                            [torch.arange(length) for length in lengths], layout=torch.jagged
                        ),
                        "position_ids": torch.nested.as_nested_tensor(samples, layout=torch.jagged),
                    },
                    batch_size=[3],
                )
                for _ in range(2):
                    restore_position_layout(batch)
                    for actual, expected in zip(batch["position_ids"].unbind(), samples, strict=True):
                        torch.testing.assert_close(actual, expected)
