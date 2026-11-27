
import torch.nn.functional as F


class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model

        self.target_layer = target_layer

        self.activations = None

        self.gradients = None

        self.hook = target_layer.register_forward_hook(
            self.save_activations
        )

        self.gradient_hook = (
            target_layer.register_full_backward_hook(
                self.save_gradients
            )
        )

    def save_activations(
        self,
        module,
        inputs,
        output,
    ):

        self.activations = output

    def save_gradients(
        self,
        module,
        grad_input,
        grad_output,
    ):

        self.gradients = grad_output[0]

    def generate(
        self,
        image,
        target_class=None,
    ):

        self.model.eval()

        self.model.zero_grad(set_to_none=True)

        logits = self.model(image)

        if target_class is None:

            target_class = int(
                logits.argmax(dim=1).item()
            )

        score = logits[:, target_class].sum()

        score.backward()

        weights = self.gradients.mean( # type: ignore
            dim=(2, 3),
            keepdim=True,
        )

        cam = (
            weights * self.activations
        ).sum(dim=1, keepdim=True)

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0]

        cam = (
            cam - cam.min()
        ) / (
            cam.max() - cam.min() + 1e-8
        )

        return cam.detach().cpu().numpy()

    def close(self):

        self.hook.remove()

        self.gradient_hook.remove()