import torch
from torch import nn
from transformers import Trainer


class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, label_smoothing=0.0, **kw):
        super().__init__(**kw)
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        labels = inputs.pop("labels")
        outputs = model(**inputs)

        w = None
        if self.class_weights is not None:
            w = torch.tensor(self.class_weights, dtype=torch.float, device=outputs.logits.device)

        num_labels = (model.module.config if hasattr(model, "module") else model.config).num_labels
        loss_fct = nn.CrossEntropyLoss(weight=w, label_smoothing=self.label_smoothing)
        loss = loss_fct(outputs.logits.view(-1, num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss
