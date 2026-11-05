"""Scene embeddings from a YOLO26 classifier.

The input is a list of RGB photos at JPEG size. The constructor selects
the checkpoint, the network input size, and the feature width. The
default checkpoint is yolo26n-cls. The vector is the pooled feature the
1000-way layer reads. Constructing the class downloads those weights.
"""

from __future__ import annotations

import torch
from PIL import Image


def _classifier_linear(
    loaded: object, embedding_dim: int, model_name: str
) -> torch.nn.Linear:
    """Return the 1000-way layer of a YOLO classifier.

    Args:
        loaded: A constructed ultralytics YOLO model.
        embedding_dim: Features that layer must read.
        model_name: Checkpoint passed to the constructor.

    Returns:
        The linear layer whose input is the pooled scene feature.

    Raises:
        ValueError: The checkpoint is not a classifier with that
            feature width going into the last layer.
    """
    network = getattr(loaded, "model", None)
    layers = getattr(network, "model", None)
    head = layers[-1] if layers else None
    linear = getattr(head, "linear", None)
    if (
        not isinstance(linear, torch.nn.Linear)
        or linear.in_features != embedding_dim
    ):
        raise ValueError(
            "Scene embeddings need a YOLO classifier whose last layer "
            f"reads {embedding_dim} features. {model_name} does not."
        )
    return linear


class Yolo26SceneEmbedder:
    """YOLO26 scene embedder for the edge pipeline.

    The constructor selects the checkpoint. Constructing this class
    downloads the weights. ultralytics is imported here so importing
    this module does not require it.

    Each photo stays at its JPEG size. Ultralytics resizes it to the
    constructor's image size inside the forward. The returned vector is
    the pooled feature read by the 1000-way layer. The class scores are
    not returned.

    Attributes:
        device: cuda or cpu.
        model_name: Classification checkpoint that was loaded.
        embedding_dim: Length of each returned row.
        image_size: Square size passed to the classifier.
        model: The loaded ultralytics classifier.
    """

    def __init__(
        self,
        device: str | None = None,
        model_name: str = "yolo26n-cls.pt",
        embedding_dim: int = 1280,
        image_size: int = 224,
    ) -> None:
        """Load a YOLO26 classification checkpoint.

        Args:
            device: cuda or cpu. The GPU is used when this is omitted
                and CUDA is available.
            model_name: Classification weights file, such as
                yolo26n-cls.pt or yolo26s-cls.pt. A segmentation
                checkpoint does not expose this feature width and is
                rejected.
            embedding_dim: Features the 1000-way layer must read.
                Defaults to 1280.
            image_size: Square input passed to the classifier.
                Defaults to 224.
        """
        from ultralytics import YOLO

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.image_size = image_size
        self.model = YOLO(model_name)
        _classifier_linear(self.model, embedding_dim, model_name)

    def __call__(self, images: list[Image.Image]) -> torch.Tensor:
        """Embed one batch of inpainted scenes.

        Args:
            images: RGB photos at JPEG size. Sizes may differ. Each photo
                is resized to this embedder's image size inside this call.

        Returns:
            Pooled features on CPU, one row per photo. Each row has
            length embedding_dim.

        Raises:
            ValueError: The forward did not produce one row of
                embedding_dim per photo.
        """
        if not images:
            return torch.empty(0, self.embedding_dim)
        # predict copies the network the first time it runs, so a hook on
        # the original module is not the layer that runs. On GPU that
        # first call also forwards the batch once to warm up, then again.
        # Warm up first, then hook the copy that actually runs.
        predictor = self.model.predictor
        if predictor is None or not predictor.done_warmup:
            self.model.predict(
                images[:1],
                imgsz=self.image_size,
                device=self.device,
                verbose=False,
                batch=1,
            )
        linear = _classifier_linear(
            self.model.predictor.model, self.embedding_dim, self.model_name
        )
        caught: list[torch.Tensor] = []

        def _capture(
            _module: torch.nn.Module,
            inputs: tuple[torch.Tensor, ...],
            _output: torch.Tensor,
        ) -> None:
            # This input is the 1280-d feature. The layer output is 1000
            # class scores, which retrieval does not use.
            caught.append(inputs[0].detach().clone())

        handle = linear.register_forward_hook(_capture)
        try:
            self.model.predict(
                images,
                imgsz=self.image_size,
                device=self.device,
                verbose=False,
                batch=len(images),
            )
        finally:
            handle.remove()
        if not caught:
            raise ValueError("The classifier did not run its linear layer.")
        rows = torch.cat(caught, dim=0)
        if rows.shape != (len(images), self.embedding_dim):
            raise ValueError(
                "The classifier must expose one "
                f"{self.embedding_dim}-d feature per photo. "
                f"Got shape {tuple(rows.shape)} for {len(images)} photos."
            )
        return rows.detach().to(dtype=torch.float32, device="cpu")
