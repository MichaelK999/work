# Architecture & training walkthrough

A step-by-step of what happens in `train.py` and `test.py`.

---

## 1. Load image + trimap → 4-channel input

Each sample is the RGB pet image **stacked** with its trimap (segmentation mask).
Trimap pixels: foreground → 1.0, background → 0.0, boundary → 0.5.
So the model sees a 4-channel tensor (H × W × 4) instead of just RGB.

```python
trimap = (trimap * 255).round()
trimap[trimap == 1] = 255   # foreground → 1.0
trimap[trimap == 2] = 0     # background → 0.0
trimap[trimap == 3] = 128   # boundary   → 0.5
trimap = trimap / 255.0
combined = torch.cat([image, trimap], dim=0)   # 4 channels
```

Idea: the trimap tells the model "the pet is here, the background is there," giving it a strong spatial prior so it can focus on breed features rather than learning to segment.

---

## 2. Split trainval 80/20 (test split stays sealed)

```python
indices = torch.randperm(base_n).tolist()
split = int(0.8 * base_n)
train_indices, val_indices = indices[:split], indices[split:]
```

Train = 80% of trainval. Val = 20%. Test is never touched during training.

---

## 3. Offline augmentation: pre-generate a 3.5× cached training set

```python
N_AUG = int(3.5 * len(train_indices))
offline_samples = []
for k in range(N_AUG):
    i = train_indices[k % len(train_indices)]
    offline_samples.append(trainval_train[i])
```

Each fetch from `trainval_train` applies random crop / flip / affine / colour-jitter (see transforms), and we collect 3.5× the train size into a fixed in-memory pool. This grows the effective dataset.

---

## 4. Online augmentation on top: light rotation per fetch

```python
def __getitem__(self, idx):
    x, y = self.samples[idx]
    angle = (torch.rand(1).item() - 0.5) * 20   # ±10°
    x = TF.rotate(x, angle, fill=0)
    return x, y
```

Every time the dataloader fetches a sample, it gets a slightly different rotation of the cached tensor. This prevents the model from memorising the fixed offline set and forces it to learn rotation-invariant features.

---

## 5. Convolutional stem

```python
self.conv1   = nn.Conv2d(4, 64, 7, stride=2, padding=3, bias=False)
self.bn1     = nn.BatchNorm2d(64)
self.relu    = nn.ReLU(inplace=True)
self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
```

Input: (B, 4, 224, 224) → Output: (B, 64, 56, 56).
Big 7×7 kernel for a wide receptive field early, then aggressive downsampling (stride-2 conv + maxpool).

---

## 6. Residual block (the core building block)

```python
class BasicBlock(nn.Module):
    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)        # skip connection
        return self.relu(out)
```

Two 3×3 convolutions, each followed by BatchNorm. The crucial line is `out += self.shortcut(x)` — the input is **added back** to the output. This skip connection lets gradients flow directly backwards even through deep stacks, which is what makes deeper networks trainable.

`shortcut` is either `Identity()` (if shapes match) or a 1×1 conv (if channels/stride change).

---

## 7. Four stages, doubling channels & halving spatial size each time

```python
self.layer1 = self._make_layer(64,  64,  2, stride=1)   # 56×56, 64 ch
self.layer2 = self._make_layer(64,  128, 2, stride=2)   # 28×28, 128 ch
self.layer3 = self._make_layer(128, 256, 2, stride=2)   # 14×14, 256 ch
self.layer4 = self._make_layer(256, 512, 2, stride=2)   # 7×7,   512 ch
```

8 BasicBlocks total (2 per stage × 4 stages). Each stage doubles channel depth (richer features) and halves spatial size (broader receptive field).

---

## 8. Head: global pool → dropout → linear

```python
self.avgpool = nn.AdaptiveAvgPool2d(1)   # (B, 512, 7, 7) → (B, 512, 1, 1)
self.dropout = nn.Dropout(0.3)
self.fc      = nn.Linear(512, 37)        # 37 breed classes
```

Spatial dimensions collapse to a single 512-dim feature vector per image. Dropout zeroes 30% of these features at random during training (regularisation). Final linear layer maps to 37 class logits.

---

## 9. He / Kaiming initialisation

```python
nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
```

Conv weights initialised with the Kaiming normal scheme designed for ReLU networks — keeps activation variance stable across layers, prevents vanishing/exploding gradients early in training.

---

## 10. Loss: cross-entropy with label smoothing

```python
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
```

Standard cross-entropy, but with label smoothing: instead of training toward a one-hot target (1.0 for the true class, 0.0 for others), targets are slightly softened (0.9 for true class, ~0.003 for the 36 others). Discourages overconfident predictions and improves generalisation.

---

## 11. Optimiser: SGD with momentum + weight decay

```python
optimizer = torch.optim.SGD(model.parameters(),
                            lr=0.01, momentum=0.9, weight_decay=1e-4)
```

Vanilla SGD with momentum (accelerates along consistent gradient directions) and L2 weight decay (penalises large weights → regularisation).

---

## 12. Cosine learning rate schedule

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
```

LR follows half a cosine curve from `0.01` down to `0` over 30 epochs. Large steps early to escape bad regions, tiny steps late to settle into a good minimum.

---

## 13. Training loop

```python
for epoch in range(30):
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    scheduler.step()

    # evaluate on val, save best checkpoint
    val_acc = evaluate(model, val_loader)
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), "best_model.pth")
```

Standard supervised loop. The key bit is **saving the best-val checkpoint** — at the end of 30 epochs we keep whichever weights scored highest on the val set, not the final-epoch weights.

---

## 14. Test-time inference with 10-crop TTA (`test.py`)

```python
crops = [
    images[..., off:off+s, off:off+s],   # center
    images[..., :s, :s],                  # top-left
    images[..., :s, -s:],                 # top-right
    images[..., -s:, :s],                 # bottom-left
    images[..., -s:, -s:],                # bottom-right
]
outputs = sum(model(c) + model(torch.flip(c, dims=[-1])) for c in crops)
```

For each test image: take the 256×256 resized version, generate 5 crops of 224×224 (center + four corners), plus the horizontal flip of each → 10 views. Run the model on all 10, sum the logits, take the argmax. The model votes 10 ways on the same image, which smooths out single-view confusions.

---

## Summary of the pipeline end-to-end

```
PIL image + trimap PNG
  → stack into 4-channel tensor
  → offline augmentation (random crop/flip/affine/jitter, ×3.5 cached)
  → online rotation per fetch (±10°)
  → ResNet-18 (stem → 4 residual stages → global pool → dropout → FC)
  → cross-entropy + label smoothing
  → SGD-momentum + cosine LR over 30 epochs
  → save best-val checkpoint
  → at test time: 10-crop TTA on the held-out test set
```

Final result: ~69% val, ~65% test on the official Oxford-IIIT Pet test split.
