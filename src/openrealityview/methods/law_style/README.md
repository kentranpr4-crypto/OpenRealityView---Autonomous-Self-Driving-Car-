# Baseline: LAW-style (world model as an auxiliary loss for an end-to-end policy)

* **Policy**: the BC policy (`worldmodel/bc.py`): own projector -> attention pooling + nav -> MLP -> tanh action.
* **Auxiliary loss** (`law.py`): a 2-layer transformer predicts the projected tokens of frame t+1 from those of frame t
  and the executed action; target detached. `loss = BC + w_aux * prediction` (`law.w_aux`, default 1.0). The gradient of
  the prediction term shapes BC's projector.
* **Saved and evaluated as BC**: only the policy is checkpointed (mode "bc"); `--resume` is refused.
* **Question it answers**: is a world model more useful for planning (main method) or as a training signal for the
  policy? Report row "WM - LAW".
* **Approximation**: single-step latent prediction on cached frozen features; LAW's view-latent decoder is not used.
