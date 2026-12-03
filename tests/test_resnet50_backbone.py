import unittest
from unittest.mock import patch

import torch
from torchvision import models as torchvision_models

from novel_discovery.models import build_model


class ResNet50BackboneTests(unittest.TestCase):
    def test_resnet50_builds_and_propagates_gradients(self):
        model = build_model(7, backbone="resnet50", pretrained=False)
        self.assertEqual(model.encoder.out_dim, 2048)

        output = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(tuple(output["features"].shape), (2, 2048))
        self.assertEqual(tuple(output["logits"].shape), (2, 7))
        output["logits"].sum().backward()
        self.assertIsNotNone(model.encoder.features[0].weight.grad)
        self.assertIsNotNone(model.classifier.weight.grad)

    def test_resnet50_pretrained_option_selects_official_default_weights(self):
        original_factory = torchvision_models.resnet50
        with patch(
            "novel_discovery.models.models.resnet50",
            side_effect=lambda **_kwargs: original_factory(weights=None),
        ) as factory:
            build_model(3, backbone="resnet50", pretrained=True)
        factory.assert_called_once_with(weights=torchvision_models.ResNet50_Weights.DEFAULT)


if __name__ == "__main__":
    unittest.main()
